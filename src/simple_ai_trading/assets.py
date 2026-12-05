"""Asset-universe helpers shared by trading, risk, and UI surfaces."""

from __future__ import annotations

import re
from dataclasses import dataclass
from collections.abc import Iterable, Mapping, Set

DEFAULT_QUOTE_ASSET = "USDC"
SUPPORTED_MAJOR_BASE_ASSETS = ("BTC", "ETH", "SOL")
SUPPORTED_MAJOR_QUOTE_ASSETS = ("USDC", "USDT")
_MAJOR_SYMBOLS_BY_QUOTE = {
    quote: tuple(f"{base}{quote}" for base in SUPPORTED_MAJOR_BASE_ASSETS)
    for quote in SUPPORTED_MAJOR_QUOTE_ASSETS
}
_MAJOR_QUOTE_SUFFIXES = tuple(
    sorted(SUPPORTED_MAJOR_QUOTE_ASSETS, key=len, reverse=True)
)
DEFAULT_SYMBOLS = _MAJOR_SYMBOLS_BY_QUOTE[DEFAULT_QUOTE_ASSET]
DEFAULT_SYMBOL = DEFAULT_SYMBOLS[0]
DEFAULT_MIN_DIVERSIFIED_ASSETS = 3
MAX_AUTONOMOUS_LEVERAGE = 20.0
DEFAULT_CONSERVATIVE_LEVERAGE = 5.0
DEFAULT_REGULAR_LEVERAGE = 10.0
DEFAULT_AGGRESSIVE_LEVERAGE = 15.0
DEFAULT_LEVERAGE_BY_RISK_LEVEL = {
    "conservative": DEFAULT_CONSERVATIVE_LEVERAGE,
    "regular": DEFAULT_REGULAR_LEVERAGE,
    "aggressive": DEFAULT_AGGRESSIVE_LEVERAGE,
}

_SYMBOL_RE = re.compile(r"^[A-Z0-9]{3,30}$")


def normalize_symbol(value: object, *, default: str = DEFAULT_SYMBOL) -> str:
    """Normalize an ASCII exchange symbol with at most one pair separator.

    Args:
        value: Symbol text; non-text and malformed inputs use the default.
        default: Literal value to use when the symbol format is invalid.

    Returns:
        The normalized symbol or the supplied default.
    """

    if not isinstance(value, str):
        return default
    raw = value.strip()
    if (
        not raw
        or not raw.isascii()
        or raw.count("-") + raw.count("/") > 1
        or raw[0] in "-/"
        or raw[-1] in "-/"
    ):
        return default
    candidate = raw.upper().replace("-", "").replace("/", "")
    if not _SYMBOL_RE.fullmatch(candidate):
        return default
    return candidate


def symbol_base_for_supported_quote(
    symbol: object, quote_asset: object | None = None
) -> str:
    """Resolve the base asset of a symbol with a supported quote.

    Args:
        symbol: Exchange symbol, optionally with slash or hyphen separators.
        quote_asset: Required quote asset, or None to admit any supported quote.

    Returns:
        The normalized base text or an empty string when no quote matches.
    """

    normalized = normalize_symbol(symbol, default="")
    if not normalized:
        return ""
    if quote_asset is not None:
        quote = str(quote_asset or "").strip().upper()
        if quote not in SUPPORTED_MAJOR_QUOTE_ASSETS or not normalized.endswith(quote):
            return ""
        return normalized[: -len(quote)]
    for quote in _MAJOR_QUOTE_SUFFIXES:
        if normalized.endswith(quote):
            return normalized[: -len(quote)]
    return ""


def is_supported_major_symbol(
    symbol: object, quote_asset: object | None = None
) -> bool:
    """Check whether a symbol is in the supported major-asset universe.

    Args:
        symbol: Exchange symbol to evaluate.
        quote_asset: Required quote asset, or None to admit USDC and USDT.

    Returns:
        True for an admitted BTC, ETH or SOL pair.
    """

    base = symbol_base_for_supported_quote(symbol, quote_asset=quote_asset)
    return base in SUPPORTED_MAJOR_BASE_ASSETS


def major_symbols_for_quote(
    quote_asset: object = DEFAULT_QUOTE_ASSET,
) -> tuple[str, ...]:
    """Look up the supported major pairs for a quote asset.

    Args:
        quote_asset: Quote value to normalize. Unknown values use USDC.

    Returns:
        The immutable ordered BTC, ETH and SOL universe for that quote.
    """

    quote = str(quote_asset or DEFAULT_QUOTE_ASSET).strip().upper()
    return _MAJOR_SYMBOLS_BY_QUOTE.get(quote, DEFAULT_SYMBOLS)


def _normalized_symbol_values(values: object) -> tuple[str, ...]:
    if isinstance(values, str):
        raw_values: Iterable[object] = values.split(",")
    elif isinstance(values, Iterable) and not isinstance(
        values, (Mapping, bytes, bytearray)
    ):
        raw_values = values
    else:
        return ()
    seen: set[str] = set()
    normalized: list[str] = []
    for value in raw_values:
        symbol = normalize_symbol(value, default="")
        if symbol and symbol not in seen:
            seen.add(symbol)
            normalized.append(symbol)
    if isinstance(values, Set):
        normalized.sort()
    return tuple(normalized)


def normalize_symbols(
    values: object, *, default: Iterable[str] = DEFAULT_SYMBOLS
) -> tuple[str, ...]:
    """Normalize and deduplicate a universe without inventing pair identities.

    Args:
        values: Ordered iterable of symbols or comma-separated text. Unordered
            sets are normalized into canonical lexical order.
        default: Fallback iterable when no input symbol has a valid format.
            Invalid fallback entries are omitted.

    Returns:
        Unique uppercase symbols in first-occurrence or canonical set order,
        or the normalized fallback. Mappings and binary values are not symbol
        collections.
    """
    return _normalized_symbol_values(values) or _normalized_symbol_values(default)


def default_leverage_for_risk_level(risk_level: object) -> float:
    """Resolve the shared futures leverage default for a risk level.

    Args:
        risk_level: Conservative, regular or aggressive risk setting.

    Returns:
        The leverage multiple. Unknown risk values use the conservative default.
    """

    key = str(risk_level or "conservative").strip().lower()
    return float(DEFAULT_LEVERAGE_BY_RISK_LEVEL.get(key, DEFAULT_CONSERVATIVE_LEVERAGE))


def base_asset(symbol: str, quote_asset: str = DEFAULT_QUOTE_ASSET) -> str:
    """Remove an explicitly supplied quote suffix from a symbol when present.

    Args:
        symbol: Exchange symbol to normalize.
        quote_asset: Quote asset to remove when it matches the suffix.

    Returns:
        The base symbol, or the full normalized symbol when the suffix differs.
    """
    normalized_symbol = normalize_symbol(symbol)
    quote = str(quote_asset or DEFAULT_QUOTE_ASSET).strip().upper()
    if quote and normalized_symbol.endswith(quote):
        return normalized_symbol[: -len(quote)]
    return normalized_symbol


def default_history_path(symbol: str = DEFAULT_SYMBOL) -> str:
    """Locate the application's conventional JSON candle history.

    Args:
        symbol: Exchange symbol for the candle series.

    Returns:
        A path relative to the application working directory.
    """
    return f"data/historical_{normalize_symbol(symbol).lower()}.json"


def safe_symbol_stem(symbol: str) -> str:
    """Normalize a symbol for use as a lowercase filename stem.

    Args:
        symbol: Exchange symbol to normalize.

    Returns:
        A lowercase alphanumeric stem using the default pair for invalid input.
    """
    return normalize_symbol(symbol).lower()


@dataclass(frozen=True)
class AssetAllocation:
    """One normalized symbol and its fractional portfolio allocation."""

    symbol: str
    weight: float

    def asdict(self) -> dict[str, object]:
        """Serialize the asset and its portfolio weight.

        Returns:
            A fresh mapping with the exchange symbol and fractional weight.
        """
        return {"symbol": self.symbol, "weight": self.weight}


def equal_weight_allocations(symbols: Iterable[str]) -> tuple[AssetAllocation, ...]:
    """Allocate one equal portfolio share to each unique normalized symbol.

    Args:
        symbols: Ordered symbols, comma-separated text or an unordered set.
            Empty or invalid inputs use the default universe.

    Returns:
        Ordered allocations with weights expressed as fractions of one.
    """
    normalized = normalize_symbols(symbols)
    weight = 1.0 / len(normalized) if normalized else 0.0
    return tuple(AssetAllocation(symbol=symbol, weight=weight) for symbol in normalized)
