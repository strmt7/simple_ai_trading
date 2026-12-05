"""Automatic market eligibility and diversification checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from fractions import Fraction
from typing import Iterable, Mapping

from .api import BinanceAPIError, BinanceClient
from .assets import (
    DEFAULT_QUOTE_ASSET,
    is_supported_major_symbol,
)
from .execution_simulation import SymbolExecutionProfile
from .market_data import parse_market_amount, parse_market_integer
from .types import StrategyConfig
from .universe_contract import normalize_universe_quote, normalize_universe_symbols

_DANGEROUS_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")
_AUTO_VOLUME_FLOOR_USDC = 10_000_000.0
_AUTO_TRADE_COUNT_FLOOR = 5_000
_AUTO_RELATIVE_VOLUME_FRACTION = 0.35
_AUTO_RELATIVE_TRADE_FRACTION = Fraction(1, 4)
_AUTO_MIN_LIQUIDITY_SCORE = 0.70
_PEGGED_PRICE_MIN = 0.98
_PEGGED_PRICE_MAX = 1.02
_PEGGED_MAX_RANGE_BPS = 150.0


@dataclass(frozen=True)
class _LiquidityThresholds:
    min_quote_volume_usdc: float
    min_trade_count_24h: int
    min_liquidity_score: float
    max_spread_bps: float


@dataclass(frozen=True)
class MarketEligibility:
    symbol: str
    eligible: bool
    status: str
    quote_volume: float
    trade_count: int
    spread_bps: float
    liquidity_score: float
    reasons: tuple[str, ...]

    def asdict(self) -> dict[str, object]:
        """Serialize measured eligibility without nonstandard JSON numbers.

        Returns:
            Market identity, observed amounts, gate reasons and finite
            metrics. Unavailable observations are represented by None.
        """
        payload = asdict(self)
        if "invalid_quote_volume" in self.reasons or not math.isfinite(
            self.quote_volume
        ):
            payload["quote_volume"] = None
        if "invalid_trade_count" in self.reasons:
            payload["trade_count"] = None
        if not math.isfinite(self.spread_bps):
            payload["spread_bps"] = None
        if not math.isfinite(self.liquidity_score):
            payload["liquidity_score"] = None
        return payload

    def execution_profile(self, *, latency_ms: int, liquidity_haircut: float) -> SymbolExecutionProfile:
        """Project the observed liquidity into the execution simulator.

        Args:
            latency_ms: Added latency assumption in milliseconds.
            liquidity_haircut: Fraction of observed liquidity admitted by simulation.

        Returns:
            Symbol execution profile carrying the original observations.
        """
        return SymbolExecutionProfile(
            symbol=self.symbol,
            spread_bps=self.spread_bps,
            quote_volume=self.quote_volume,
            trade_count=self.trade_count,
            liquidity_score=self.liquidity_score,
            latency_ms=latency_ms,
            liquidity_haircut=liquidity_haircut,
        )


@dataclass(frozen=True)
class UniverseSelection:
    quote_asset: str
    requested: tuple[str, ...]
    eligible: tuple[MarketEligibility, ...]
    rejected: tuple[MarketEligibility, ...]
    min_required: int

    @property
    def allowed(self) -> bool:
        """Whether the eligible universe satisfies the diversification gate.

        Returns:
            True when the required number of distinct eligible symbols is met.
        """
        return len(self.eligible) >= self.min_required

    @property
    def symbols(self) -> tuple[str, ...]:
        """List eligible symbols in their selected order.

        Returns:
            Native symbols admitted by the eligibility gate.
        """
        return tuple(item.symbol for item in self.eligible)

    def execution_profiles(self, strategy: StrategyConfig) -> tuple[SymbolExecutionProfile, ...]:
        """Build execution assumptions for each admitted symbol.

        Args:
            strategy: Latency and liquidity haircut policy.

        Returns:
            Profiles in the same order as the eligible universe.
        """
        return tuple(
            item.execution_profile(
                latency_ms=strategy.latency_buffer_ms,
                liquidity_haircut=strategy.testnet_liquidity_haircut,
            )
            for item in self.eligible
        )

    def asdict(self) -> dict[str, object]:
        """Serialize the complete requested and rejected universe.

        Returns:
            Selection identities, measured eligibility and diversification result.
        """
        return {
            "quote_asset": self.quote_asset,
            "requested": list(self.requested),
            "eligible": [item.asdict() for item in self.eligible],
            "rejected": [item.asdict() for item in self.rejected],
            "min_required": self.min_required,
            "allowed": self.allowed,
        }


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return parse_market_amount(value)
    except ValueError:
        return default


def _safe_int(value: object, default: int = 0) -> int:
    """Retain the shared legacy integer adapter without floating conversion.

    Args:
        value: Native integer or numeric text.
        default: Fallback for an invalid observation.

    Returns:
        Exact storage-range integer or the supplied fallback.
    """
    try:
        return parse_market_integer(value)
    except ValueError:
        return default


def _liquidity_amounts(
    ticker: Mapping[str, object],
) -> tuple[float, int, tuple[str, ...]]:
    """Read exact volume and trade-count observations for liquidity gates.

    Args:
        ticker: Public 24-hour ticker carrying native quoteVolume and count.

    Returns:
        Finite nonnegative quote volume, exact nonnegative trade count and
        explicit reason codes for unavailable amounts. Invalid fields use
        zero only for internal threshold arithmetic.
    """
    reasons: list[str] = []
    try:
        volume = parse_market_amount(ticker.get("quoteVolume"))
        if volume < 0:
            raise ValueError("negative quote volume")
    except ValueError:
        volume = 0.0
        reasons.append("invalid_quote_volume")
    try:
        count = parse_market_integer(ticker.get("count"), field="trade count")
        if count < 0:
            raise ValueError("negative trade count")
    except ValueError:
        count = 0
        reasons.append("invalid_trade_count")
    return volume, count, tuple(reasons)


def _base_symbol(symbol: str, quote_asset: str) -> str:
    return symbol[: -len(quote_asset)] if quote_asset and symbol.endswith(quote_asset) else symbol


def _looks_structurally_dangerous(symbol: str, quote_asset: str) -> bool:
    base = _base_symbol(symbol, quote_asset)
    return any(base.endswith(suffix) for suffix in _DANGEROUS_SUFFIXES)


def _looks_price_pegged(ticker: Mapping[str, object]) -> bool:
    last = _safe_float(ticker.get("lastPrice") or ticker.get("weightedAvgPrice"))
    high = _safe_float(ticker.get("highPrice"))
    low = _safe_float(ticker.get("lowPrice"))
    if last <= 0.0 or high < low or low <= 0.0:
        return False
    mid = low + (high - low) / 2.0
    if mid <= 0.0:
        return False
    range_bps = ((high - low) / mid) * 10_000.0
    return (
        _PEGGED_PRICE_MIN <= last <= _PEGGED_PRICE_MAX
        and _PEGGED_PRICE_MIN <= mid <= _PEGGED_PRICE_MAX
        and 0.0 <= range_bps <= _PEGGED_MAX_RANGE_BPS
    )


def _spread_bps(book: Mapping[str, object]) -> float:
    """Measure an ordered best bid and ask relative to their midpoint.

    Args:
        book: Public book ticker with best bidPrice and askPrice fields.

    Returns:
        Spread in basis points, or positive infinity for an unusable book.
    """
    try:
        bid = parse_market_amount(book.get("bidPrice"))
        ask = parse_market_amount(book.get("askPrice"))
    except ValueError:
        return float("inf")
    if bid <= 0.0 or ask < bid:
        return float("inf")
    spread = ask - bid
    mid = bid + spread / 2.0
    return (spread / mid) * 10_000.0


def _score_liquidity_with_thresholds(
    *,
    quote_volume: float,
    trade_count: int,
    spread_bps: float,
    thresholds: _LiquidityThresholds,
) -> float:
    volume_score = min(1.0, quote_volume / max(1.0, thresholds.min_quote_volume_usdc))
    trade_score = min(1.0, trade_count / max(1, thresholds.min_trade_count_24h))
    spread_score = 1.0 if spread_bps <= 0 else min(1.0, max(0.0, thresholds.max_spread_bps / spread_bps))
    return max(0.0, min(1.0, 0.50 * volume_score + 0.30 * trade_score + 0.20 * spread_score))


def _static_thresholds(strategy: StrategyConfig) -> _LiquidityThresholds:
    return _LiquidityThresholds(
        min_quote_volume_usdc=strategy.min_quote_volume_usdc,
        min_trade_count_24h=strategy.min_trade_count_24h,
        min_liquidity_score=strategy.min_liquidity_score,
        max_spread_bps=strategy.max_spread_bps,
    )


def _score_liquidity(*, quote_volume: float, trade_count: int, spread_bps: float, strategy: StrategyConfig) -> float:
    return _score_liquidity_with_thresholds(
        quote_volume=quote_volume,
        trade_count=trade_count,
        spread_bps=spread_bps,
        thresholds=_static_thresholds(strategy),
    )


def _automatic_thresholds(
    strategy: StrategyConfig,
    measurements: Iterable[tuple[float, int]],
) -> _LiquidityThresholds:
    rows = tuple((max(0.0, volume), max(0, count)) for volume, count in measurements)
    top_volume = max((volume for volume, _count in rows), default=0.0)
    top_count = max((count for _volume, count in rows), default=0)
    volume_floor = max(_AUTO_VOLUME_FLOOR_USDC, top_volume * _AUTO_RELATIVE_VOLUME_FRACTION)
    trade_floor = max(_AUTO_TRADE_COUNT_FLOOR, int(round(top_count * _AUTO_RELATIVE_TRADE_FRACTION)))
    return _LiquidityThresholds(
        min_quote_volume_usdc=min(strategy.min_quote_volume_usdc, volume_floor) if top_volume > 0 else strategy.min_quote_volume_usdc,
        min_trade_count_24h=min(strategy.min_trade_count_24h, trade_floor) if top_count > 0 else strategy.min_trade_count_24h,
        min_liquidity_score=min(strategy.min_liquidity_score, _AUTO_MIN_LIQUIDITY_SCORE) if rows else strategy.min_liquidity_score,
        max_spread_bps=strategy.max_spread_bps,
    )


def _exchange_symbol_map(client: BinanceClient) -> dict[str, Mapping[str, object]]:
    info = client.get_exchange_info()
    symbols = info.get("symbols") if isinstance(info, Mapping) else None
    if not isinstance(symbols, list):
        raise BinanceAPIError("Unexpected exchangeInfo symbols payload")
    return {
        str(item.get("symbol") or "").upper(): item
        for item in symbols
        if isinstance(item, Mapping) and item.get("symbol")
    }


def _load_liquidity_observations(
    client: BinanceClient,
) -> tuple[
    dict[str, Mapping[str, object]],
    dict[str, Mapping[str, object]],
    dict[str, Mapping[str, object]],
]:
    """Read the three public listing and liquidity views for the same market.

    Args:
        client: Public market client configured for the intended market.

    Returns:
        Exchange listings, 24-hour tickers and book tickers keyed by symbol.
    """
    exchange_symbols = _exchange_symbol_map(client)
    tickers = {
        str(item.get("symbol") or "").upper(): item
        for item in client.get_all_tickers_24h()
        if isinstance(item, Mapping) and item.get("symbol")
    }
    books = {
        str(item.get("symbol") or "").upper(): item
        for item in client.get_all_book_tickers()
        if isinstance(item, Mapping) and item.get("symbol")
    }
    return exchange_symbols, tickers, books


def assess_symbol_liquidity(
    client: BinanceClient,
    symbol: str,
    strategy: StrategyConfig,
    *,
    quote_asset: str = DEFAULT_QUOTE_ASSET,
    exchange_symbols: Mapping[str, Mapping[str, object]] | None = None,
) -> MarketEligibility:
    """Assess one symbol against exchange metadata and observed liquidity.

    Args:
        client: Public market client configured for the intended market.
        symbol: Exchange symbol to normalize and assess.
        strategy: Quote volume, trade count, spread and liquidity limits.
        quote_asset: Required asset in which the symbol is quoted.
        exchange_symbols: Optional nonempty exchange metadata keyed by symbol.

    Returns:
        Eligibility, observed measurements and reason codes for the symbol.
    """

    (normalized,) = normalize_universe_symbols((symbol,))
    quote_asset = normalize_universe_quote(quote_asset)
    reasons: list[str] = []
    if exchange_symbols is None:
        exchange_symbols = _exchange_symbol_map(client)
    symbol_info = exchange_symbols.get(normalized)
    status = str(symbol_info.get("status") if symbol_info else "MISSING")
    if not symbol_info:
        reasons.append("missing_exchange_info")
    elif status != "TRADING":
        reasons.append(f"status_{status.lower()}")
    if not normalized.endswith(quote_asset):
        reasons.append(f"quote_not_{quote_asset}")
    if not is_supported_major_symbol(normalized, quote_asset):
        reasons.append("unsupported_non_major_asset")
    if _looks_structurally_dangerous(normalized, quote_asset):
        reasons.append("leveraged_or_inverse_token_pattern")

    quote_volume = 0.0
    trade_count = 0
    spread_bps = float("inf")
    ticker_read = False
    try:
        ticker = client.get_ticker_24h(normalized)
        quote_volume, trade_count, amount_reasons = _liquidity_amounts(ticker)
        reasons.extend(amount_reasons)
        ticker_read = True
        if _looks_price_pegged(ticker):
            reasons.append("stable_or_pegged_pair_pattern")
        spread_bps = _spread_bps(client.get_book_ticker(normalized))
    except BinanceAPIError as exc:
        if not ticker_read:
            reasons.extend(("invalid_quote_volume", "invalid_trade_count"))
        reasons.append(f"market_data_unavailable:{exc}")

    if quote_volume < strategy.min_quote_volume_usdc:
        reasons.append("quote_volume_below_threshold")
    if trade_count < strategy.min_trade_count_24h:
        reasons.append("trade_count_below_threshold")
    if spread_bps > strategy.max_spread_bps:
        reasons.append("spread_above_threshold")

    liquidity_score = _score_liquidity(
        quote_volume=quote_volume,
        trade_count=trade_count,
        spread_bps=spread_bps,
        strategy=strategy,
    )
    if liquidity_score < strategy.min_liquidity_score:
        reasons.append("liquidity_score_below_threshold")

    return MarketEligibility(
        symbol=normalized,
        eligible=not reasons,
        status=status,
        quote_volume=quote_volume,
        trade_count=trade_count,
        spread_bps=spread_bps,
        liquidity_score=liquidity_score,
        reasons=tuple(dict.fromkeys(reasons)),
    )


def select_tradeable_universe(
    client: BinanceClient,
    requested_symbols: Iterable[str],
    strategy: StrategyConfig,
    *,
    quote_asset: str = DEFAULT_QUOTE_ASSET,
) -> UniverseSelection:
    """Assess the requested symbols and apply the diversification threshold.

    Args:
        client: Public market client configured for the intended market.
        requested_symbols: Symbol candidates to normalize and deduplicate.
        strategy: Eligibility limits and minimum number of eligible symbols.
        quote_asset: Required asset in which each symbol is quoted.

    Returns:
        The requested, eligible and rejected symbols with their measurements.
    """

    requested = normalize_universe_symbols(requested_symbols)
    quote_asset = normalize_universe_quote(quote_asset)
    exchange_symbols = _exchange_symbol_map(client)
    assessed = [
        assess_symbol_liquidity(
            client,
            symbol,
            strategy,
            quote_asset=quote_asset,
            exchange_symbols=exchange_symbols,
        )
        for symbol in requested
    ]
    eligible = tuple(item for item in assessed if item.eligible)
    rejected = tuple(item for item in assessed if not item.eligible)
    return UniverseSelection(
        quote_asset=quote_asset,
        requested=requested,
        eligible=eligible,
        rejected=rejected,
        min_required=max(1, strategy.min_diversified_assets),
    )


def rank_high_liquidity_universe(
    client: BinanceClient,
    strategy: StrategyConfig,
    *,
    quote_asset: str = DEFAULT_QUOTE_ASSET,
    max_symbols: int = 12,
    max_scan: int = 250,
) -> UniverseSelection:
    """Rank supported exchange symbols by measured relative liquidity.

    Args:
        client: Public market client configured for the intended market.
        strategy: Eligibility limits and minimum number of eligible symbols.
        quote_asset: Required asset in which each symbol is quoted.
        max_symbols: Maximum number of eligible symbols selected.
        max_scan: Maximum eligible entries kept in the reported request scope;
            must be at least max_symbols.

    Returns:
        The ranked eligible symbols and rejection measurements.

    Raises:
        ValueError: The quote or selection bounds are invalid.
    """

    quote_asset = normalize_universe_quote(quote_asset)
    if (
        type(max_symbols) is not int
        or max_symbols <= 0
        or type(max_scan) is not int
        or max_scan < max_symbols
    ):
        raise ValueError(
            "market universe scan must cover the positive selected symbol limit"
        )
    exchange_symbols, tickers, books = _load_liquidity_observations(client)
    amounts = {
        symbol: _liquidity_amounts(ticker)
        for symbol, ticker in tickers.items()
        if symbol.endswith(quote_asset)
    }
    measurements: list[tuple[float, int]] = []
    for symbol, symbol_info in exchange_symbols.items():
        if not symbol.endswith(quote_asset):
            continue
        ticker = tickers.get(symbol)
        if ticker is None:
            continue
        status = str(symbol_info.get("status") if symbol_info else "MISSING")
        if (
            status != "TRADING"
            or not is_supported_major_symbol(symbol, quote_asset)
            or _looks_structurally_dangerous(symbol, quote_asset)
        ):
            continue
        if _looks_price_pegged(ticker):
            continue
        spread_bps = _spread_bps(books.get(symbol, {}))
        if spread_bps > strategy.max_spread_bps:
            continue
        volume, count, amount_reasons = amounts[symbol]
        if not amount_reasons:
            measurements.append((volume, count))

    thresholds = _automatic_thresholds(strategy, measurements)
    candidates: list[tuple[float, str, MarketEligibility]] = []
    rejected: list[MarketEligibility] = []
    for symbol, symbol_info in exchange_symbols.items():
        if not symbol.endswith(quote_asset):
            continue
        ticker = tickers.get(symbol)
        if ticker is None:
            continue
        quote_volume, trade_count, amount_reasons = amounts[symbol]
        rank = quote_volume + (trade_count * 1000.0)
        status = str(symbol_info.get("status") if symbol_info else "MISSING")
        reasons: list[str] = list(amount_reasons)
        if status != "TRADING":
            reasons.append(f"status_{status.lower()}")
        if not is_supported_major_symbol(symbol, quote_asset):
            reasons.append("unsupported_non_major_asset")
        if _looks_structurally_dangerous(symbol, quote_asset):
            reasons.append("leveraged_or_inverse_token_pattern")
        if _looks_price_pegged(ticker):
            reasons.append("stable_or_pegged_pair_pattern")
        spread_bps = _spread_bps(books.get(symbol, {}))
        if quote_volume < thresholds.min_quote_volume_usdc:
            reasons.append("quote_volume_below_threshold")
        if trade_count < thresholds.min_trade_count_24h:
            reasons.append("trade_count_below_threshold")
        if spread_bps > thresholds.max_spread_bps:
            reasons.append("spread_above_threshold")
        liquidity_score = _score_liquidity_with_thresholds(
            quote_volume=quote_volume,
            trade_count=trade_count,
            spread_bps=spread_bps,
            thresholds=thresholds,
        )
        if liquidity_score < thresholds.min_liquidity_score:
            reasons.append("liquidity_score_below_threshold")
        item = MarketEligibility(
            symbol=symbol,
            eligible=not reasons,
            status=status,
            quote_volume=quote_volume,
            trade_count=trade_count,
            spread_bps=spread_bps,
            liquidity_score=liquidity_score,
            reasons=tuple(dict.fromkeys(reasons)),
        )
        if item.eligible:
            candidates.append((rank, symbol, item))
        else:
            rejected.append(item)
    candidates.sort(key=lambda entry: (entry[0], entry[2].liquidity_score), reverse=True)
    rejected.sort(key=lambda item: (item.quote_volume, item.trade_count), reverse=True)
    selected = tuple(item for _rank, _symbol, item in candidates[:max_symbols])
    requested = tuple(item.symbol for _rank, _symbol, item in candidates[:max_scan])
    return UniverseSelection(
        quote_asset=quote_asset,
        requested=requested or tuple(item.symbol for item in selected),
        eligible=selected,
        rejected=tuple(rejected[:max_scan]),
        min_required=max(1, min(strategy.min_diversified_assets, max_symbols)),
    )
