"""Pessimistic execution realism for day-trading simulations."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import SupportsFloat, SupportsIndex

from .market_data import parse_market_amount, parse_market_integer
from .types import StrategyConfig


EXECUTION_MODEL_VERSION = "causal-adv-square-root-fixed-base-v3"
EXECUTION_ACTIVITY_ESTIMATOR = (
    "causal-trailing-24h-volume; annualized-after-5m; no-future-data"
)


@dataclass(frozen=True)
class SymbolExecutionProfile:
    """Retained symbol liquidity and execution assumptions."""

    symbol: str
    spread_bps: float
    quote_volume: float
    trade_count: int
    liquidity_score: float
    latency_ms: int
    liquidity_haircut: float

    def asdict(self) -> dict[str, object]:
        """Serialize the recorded fields.

        Returns:
            A fresh mapping of the dataclass observations.
        """
        return asdict(self)


@dataclass(frozen=True)
class ExecutionAssumptions:
    """Adverse fill cost assumptions in basis points and milliseconds."""

    spread_bps: float
    latency_ms: int
    liquidity_haircut: float
    impact_coefficient: float
    volatility_buffer_bps: float
    testnet_to_live_buffer_bps: float

    def __post_init__(self) -> None:
        # Cost assumptions are immutable and may be reused for many fills.
        # Validate them at construction instead of re-parsing each component
        # on every simulated order.
        for field in (
            "spread_bps",
            "liquidity_haircut",
            "impact_coefficient",
            "volatility_buffer_bps",
            "testnet_to_live_buffer_bps",
        ):
            value = getattr(self, field)
            if type(value) is float and math.isfinite(value) and value >= 0.0:
                continue
            object.__setattr__(self, field, _nonnegative_setting(value, field))
        latency = parse_market_integer(self.latency_ms, field="fill latency")
        if latency < 0 or self.liquidity_haircut > 1.0:
            raise ValueError("fill latency or liquidity haircut is outside its range")
        if type(self.latency_ms) is not int:
            object.__setattr__(self, "latency_ms", latency)

    def asdict(self) -> dict[str, object]:
        """Serialize the recorded fields.

        Returns:
            A fresh mapping of the dataclass observations.
        """
        return asdict(self)


@dataclass(frozen=True)
class SimulatedFill:
    """Simulated directional price and its component costs."""

    reference_price: float
    fill_price: float
    side_sign: int
    total_cost_bps: float
    spread_cost_bps: float
    latency_cost_bps: float
    impact_cost_bps: float
    testnet_buffer_bps: float

    def asdict(self) -> dict[str, object]:
        """Serialize the recorded fields.

        Returns:
            A fresh mapping of the dataclass observations.
        """
        return asdict(self)


def _finite_setting(value: object, name: str) -> float:
    if type(value) is float and math.isfinite(value):
        return value
    try:
        return parse_market_amount(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be finite and numeric") from None


def _nonnegative_setting(value: object, name: str) -> float:
    amount = _finite_setting(value, name)
    if amount < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return amount


def execution_assumptions_from_strategy(cfg: StrategyConfig) -> ExecutionAssumptions:
    """Build pessimistic assumptions from strategy settings.

    Sources used for the model are documented in docs/LIVE_MARKET_SIMULATION.md:
    bid/ask spread, order-book liquidity, latency drift, fees, and testnet/live
    drift are modeled as additive adverse bps costs unless better L2 replay data
    is available.

    Args:
        cfg: Strategy containing spread, latency and liquidity settings.

    Returns:
        Pessimistic execution assumptions in basis points and milliseconds.

    Raises:
        ValueError: An input or derived cost is not finite or a count is invalid.
    """
    spread = max(
        0.0,
        _finite_setting(cfg.slippage_bps, "configured slippage"),
        _finite_setting(cfg.max_spread_bps, "configured spread"),
    )
    latency_ms = max(
        0, parse_market_integer(cfg.latency_buffer_ms, field="configured latency")
    )
    liquidity_haircut = min(
        1.0,
        max(0.0, _finite_setting(cfg.testnet_liquidity_haircut, "liquidity haircut")),
    )
    live_buffer = max(2.0, spread * (1.0 + liquidity_haircut))
    return ExecutionAssumptions(
        spread_bps=spread,
        latency_ms=latency_ms,
        liquidity_haircut=liquidity_haircut,
        impact_coefficient=18.0,
        volatility_buffer_bps=max(1.0, spread * 0.50),
        testnet_to_live_buffer_bps=live_buffer,
    )


def configured_round_trip_cost_floor_bps(cfg: StrategyConfig) -> float:
    """Return the deterministic fee-plus-spread hurdle for one round trip.

    Dynamic latency, impact, and testnet-to-live stress remain additional
    backtest costs. This floor is the minimum gross move a training label must
    clear before a trade can have positive net value under configured costs.

    Args:
        cfg: Strategy containing taker fee and execution settings.

    Returns:
        Finite round-trip cost floor in basis points.
    """
    assumptions = execution_assumptions_from_strategy(cfg)
    taker_fee_bps = max(0.0, _finite_setting(cfg.taker_fee_bps, "taker fee"))
    return _nonnegative_setting(
        2.0 * taker_fee_bps + assumptions.spread_bps, "round-trip cost floor"
    )


def execution_assumptions_for_symbol(
    cfg: StrategyConfig,
    profile: SymbolExecutionProfile | None = None,
) -> ExecutionAssumptions:
    """Combine configured and observed symbol liquidity assumptions.

    Args:
        cfg: Strategy providing fallback costs.
        profile: Optional observed symbol spread, liquidity and latency profile.

    Returns:
        Finite adverse cost assumptions for the selected symbol.
    """
    base = execution_assumptions_from_strategy(cfg)
    if profile is None:
        return base
    liquidity_score = min(
        1.0,
        max(0.0, _finite_setting(profile.liquidity_score, "symbol liquidity score")),
    )
    liquidity_penalty = 1.0 + max(0.0, 1.0 - liquidity_score)
    observed_spread = (
        max(0.0, _finite_setting(profile.spread_bps, "symbol spread"))
        * liquidity_penalty
    )
    configured_spread = max(0.0, float(base.spread_bps))
    # If a real symbol profile exists, use it.  The generic strategy spread is a
    # fallback floor for unknown/weak liquidity, not a hard floor over highly
    # liquid BTC/ETH/SOL books with observed sub-bps spreads.
    liquidity_floor = configured_spread * max(0.0, 1.0 - liquidity_score)
    microstructure_floor = min(configured_spread, 0.50)
    spread = max(observed_spread, liquidity_floor, microstructure_floor)
    haircut = min(
        1.0,
        max(
            base.liquidity_haircut,
            _finite_setting(profile.liquidity_haircut, "symbol haircut"),
        ),
    )
    live_buffer = max(
        2.0,
        spread * (1.0 + haircut),
        base.testnet_to_live_buffer_bps * max(0.0, 1.0 - liquidity_score),
    )
    return ExecutionAssumptions(
        spread_bps=spread,
        latency_ms=max(
            base.latency_ms,
            parse_market_integer(profile.latency_ms, field="symbol latency"),
        ),
        liquidity_haircut=haircut,
        impact_coefficient=base.impact_coefficient * liquidity_penalty,
        volatility_buffer_bps=max(base.volatility_buffer_bps, spread * 0.50),
        testnet_to_live_buffer_bps=_nonnegative_setting(
            live_buffer, "symbol live buffer"
        ),
    )


def _safe_positive(value: float, default: float = 0.0) -> float:
    if type(value) is float:
        return value if math.isfinite(value) and value > 0.0 else default
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if math.isfinite(parsed) and parsed > 0 else default


def _safe_finite(value: object, default: float = 0.0) -> float:
    if type(value) is float:
        return value if math.isfinite(value) else float(default)
    if isinstance(value, bool) or not isinstance(
        value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)
    ):
        return float(default)
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return parsed if math.isfinite(parsed) else float(default)


def market_row_quote_volume_notional(row: object, price: float | None = None) -> float:
    """Read observed quote notional, or estimate it from base volume.

    Args:
        row: Market row with quote volume, base volume and close.
        price: Optional reference price replacing the row close.

    Returns:
        Nonnegative finite quote notional, or zero when unavailable.
    """

    quote_volume = _safe_finite(getattr(row, "quote_volume", 0.0), 0.0)
    if quote_volume > 0.0:
        return float(quote_volume)
    reference_price = _safe_finite(
        getattr(row, "close", 0.0) if price is None else price,
        0.0,
    )
    base_volume = _safe_finite(getattr(row, "volume", 0.0), 0.0)
    estimated = max(0.0, base_volume) * max(0.0, reference_price)
    return estimated if math.isfinite(estimated) else 0.0


def market_row_reported_quote_volume_notional(row: object) -> float:
    """Read only exchange-reported quote notional.

    Args:
        row: Market row with optional quote volume.

    Returns:
        Nonnegative finite quote notional, or zero when unavailable.
    """

    return float(max(0.0, _safe_finite(getattr(row, "quote_volume", 0.0), 0.0)))


def market_row_trailing_quote_volume_24h_estimate(row: object) -> float:
    """Read the causal trailing-24-hour quote-volume estimate.

    Args:
        row: Market row carrying the optional causal estimate.

    Returns:
        Nonnegative finite quote notional, or zero when unavailable.
    """

    return float(
        max(
            0.0,
            _safe_finite(getattr(row, "trailing_quote_volume_24h_estimate", 0.0), 0.0),
        )
    )


def market_row_trade_count(row: object) -> int:
    """Read a native trade count without passing through binary64.

    Args:
        row: Market row with an optional exact trade count.

    Returns:
        Nonnegative exact count, or zero when the observation is unavailable.
    """
    try:
        count = parse_market_integer(
            getattr(row, "trade_count", 0), field="trade count"
        )
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(0, count)


def market_row_range_bps(row: object, price: float | None = None) -> float:
    """Estimate the observed price range relative to its midpoint.

    Args:
        row: Market row with close and optional high and low.
        price: Optional reference price replacing the row close.

    Returns:
        Range in basis points, bounded between zero and 10,000.
    """
    reference_price = max(
        0.0,
        _safe_finite(getattr(row, "close", 0.0) if price is None else price, 0.0),
    )
    high = _safe_finite(getattr(row, "high", reference_price), reference_price)
    low = _safe_finite(getattr(row, "low", reference_price), reference_price)
    upper = max(high, low, reference_price)
    lower = min(high, low, reference_price)
    total = upper + lower
    midpoint = max(
        1e-12, total / 2.0 if math.isfinite(total) else upper / 2.0 + lower / 2.0
    )
    return float(max(0.0, min(10_000.0, (upper - lower) / midpoint * 10_000.0)))


def market_row_execution_assumptions(
    row: object,
    cfg: StrategyConfig,
    *,
    symbol_profile: SymbolExecutionProfile | None = None,
    include_range: bool = True,
) -> ExecutionAssumptions:
    """Build adverse assumptions from the same row evidence used by replay.

    This remains a candle/L1 proxy rather than an order-book queue simulator.
    Keeping it in the execution layer prevents training labels and backtests
    from silently assigning different spread, volatility, and impact costs.

    Args:
        row: Causal market row with price and activity observations.
        cfg: Strategy defining fallback execution assumptions.
        symbol_profile: Optional observed symbol liquidity.
        include_range: Include the observed price range in the cost proxy.

    Returns:
        Adverse execution assumptions for the row.
    """
    price = max(0.0, _safe_finite(getattr(row, "close", 0.0), 0.0))
    base = execution_assumptions_for_symbol(cfg, symbol_profile)
    trade_count = market_row_trade_count(row)
    has_activity_evidence = (
        _safe_finite(getattr(row, "quote_volume", 0.0), 0.0) > 0.0 or trade_count > 0
    )
    range_bps = (
        market_row_range_bps(row, price)
        if include_range and has_activity_evidence and price > 0.0
        else 0.0
    )
    if range_bps <= 0.0 and not has_activity_evidence:
        return base

    if not has_activity_evidence:
        sparse_trade_multiplier = 1.0
    elif trade_count <= 0:
        sparse_trade_multiplier = 2.0
    else:
        sparse_trade_multiplier = 1.0 + min(1.0, 1.0 / math.sqrt(float(trade_count)))

    spread_bps = max(base.spread_bps, min(250.0, range_bps * 0.12))
    volatility_buffer_bps = max(
        base.volatility_buffer_bps, min(500.0, range_bps * 0.35)
    )
    liquidity_haircut = max(
        base.liquidity_haircut,
        min(
            1.0, base.liquidity_haircut + max(0.0, sparse_trade_multiplier - 1.0) * 0.25
        ),
    )
    impact_coefficient = max(
        base.impact_coefficient, base.impact_coefficient * sparse_trade_multiplier
    )
    testnet_to_live_buffer_bps = max(
        base.testnet_to_live_buffer_bps,
        spread_bps * (1.0 + liquidity_haircut),
    )
    return ExecutionAssumptions(
        spread_bps=float(spread_bps),
        latency_ms=int(base.latency_ms),
        liquidity_haircut=float(liquidity_haircut),
        impact_coefficient=float(impact_coefficient),
        volatility_buffer_bps=float(volatility_buffer_bps),
        testnet_to_live_buffer_bps=float(testnet_to_live_buffer_bps),
    )


def fixed_base_quote_notional(quantity: float, reference_price: float) -> float:
    """Value an existing signed base quantity at a positive quote reference.

    Args:
        quantity: Held base quantity, whose magnitude is valued.
        reference_price: Current positive quote price per unit.

    Returns:
        Finite positive quote notional.

    Raises:
        ValueError: Quantity, price or derived notional cannot be admitted.
    """
    if isinstance(quantity, bool) or isinstance(reference_price, bool):
        raise ValueError("Fixed-base quantity and reference must be finite numbers")
    try:
        quantity = float(quantity)
        reference = float(reference_price)
        notional = abs(quantity) * reference
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "Fixed-base quantity and reference must be finite numbers"
        ) from None
    if (
        not math.isfinite(quantity)
        or quantity == 0.0
        or not math.isfinite(reference)
        or reference <= 0.0
        or not math.isfinite(notional)
        or notional <= 0.0
    ):
        raise ValueError("Fixed-base quote notional must be finite and positive")
    return notional


def simulate_market_fill(
    price: float,
    side_sign: int,
    notional: float,
    cfg: StrategyConfig,
    *,
    bar_volume_notional: float | None = None,
    daily_volume_notional: float | None = None,
    assumptions: ExecutionAssumptions | None = None,
    symbol_profile: SymbolExecutionProfile | None = None,
) -> SimulatedFill:
    """Simulate an adverse directional fill from causal liquidity evidence.

    Args:
        price: Positive reference price in quote currency.
        side_sign: Exact direction, +1 for buy or -1 for sell.
        notional: Finite signed quote notional, using its magnitude.
        cfg: Strategy supplying fallback execution assumptions.
        bar_volume_notional: Observed bar volume in quote currency.
        daily_volume_notional: Causal daily quote-volume estimate, preferred.
        assumptions: Optional explicit adverse cost assumptions.
        symbol_profile: Optional symbol profile for the fallback assumptions.

    Returns:
        The directional fill and component costs; zero price denotes an
        unavailable or impossible fill.

    Raises:
        ValueError: Direction, notional or adverse cost assumptions are invalid.
    """
    direction = parse_market_integer(side_sign, field="fill direction")
    if direction not in (-1, 1):
        raise ValueError("fill direction must be -1 or 1")
    reference = _safe_positive(price)
    if reference <= 0:
        return SimulatedFill(reference, 0.0, direction, 0.0, 0.0, 0.0, 0.0, 0.0)
    amount = abs(_finite_setting(notional, "fill notional"))
    if assumptions is None:
        assumptions = execution_assumptions_for_symbol(cfg, symbol_profile)
    elif not isinstance(assumptions, ExecutionAssumptions):
        raise ValueError("fill assumptions must be an ExecutionAssumptions record")
    spread = assumptions.spread_bps
    latency = assumptions.latency_ms
    haircut = assumptions.liquidity_haircut
    impact = assumptions.impact_coefficient
    volatility = assumptions.volatility_buffer_bps
    live_buffer = assumptions.testnet_to_live_buffer_bps
    daily_volume = _safe_positive(daily_volume_notional or 0.0)
    executable_daily_volume = daily_volume * max(0.05, 1.0 - haircut)
    if executable_daily_volume > 0.0:
        # Square-root impact is scaled by participation in causally observed ADV.
        participation = min(1.0, amount / executable_daily_volume)
    else:
        bar_volume = _safe_positive(bar_volume_notional or 0.0)
        participation = min(1.0, amount / bar_volume) if bar_volume > 0 else 1.0
    impact_cost = impact * (participation**0.5)
    latency_cost = volatility * min(10.0, latency / 1000.0)
    spread_cost = spread / 2.0
    total = spread_cost + latency_cost + impact_cost + live_buffer
    if not math.isfinite(total):
        raise ValueError("total fill cost must be finite")
    fill = reference * (1.0 + direction * (total / 10_000.0))
    return SimulatedFill(
        reference_price=reference,
        fill_price=fill if math.isfinite(fill) and fill > 0.0 else 0.0,
        side_sign=direction,
        total_cost_bps=total,
        spread_cost_bps=spread_cost,
        latency_cost_bps=latency_cost,
        impact_cost_bps=impact_cost,
        testnet_buffer_bps=live_buffer,
    )
