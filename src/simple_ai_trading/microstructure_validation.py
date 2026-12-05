"""Shared native identity and level validation for capture and normalization."""

from __future__ import annotations

import math
from typing import Mapping, Sequence
import threading

from .assets import is_supported_major_symbol, normalize_symbol
from .market_data import parse_market_amount

MAX_CAPTURE_DURATION_SECONDS = 23 * 60 * 60
_MAX_NATIVE_INTEGER = (1 << 63) - 1


def positive_native_integer(value: object, field: str) -> int:
    """Keep native clock and sequence identities exact.

    Args:
        value: Original provider integer.
        field: Provider field name for diagnostics.

    Returns:
        The original positive signed 64-bit integer.

    Raises:
        ValueError: The value is not an exact positive signed 64-bit integer.
    """
    if type(value) is not int or not 0 < value <= _MAX_NATIVE_INTEGER:
        raise ValueError(f"{field} must be a positive native integer in int64 range")
    return value


def nonnegative_native_integer(value: object, field: str) -> int:
    """Validate an exact nonnegative provider integer.

    Args:
        value: Original provider integer.
        field: Provider field name for diagnostics.

    Returns:
        The original nonnegative signed 64-bit integer.

    Raises:
        ValueError: The value is not an exact nonnegative signed 64-bit integer.
    """
    if type(value) is not int or not 0 <= value <= _MAX_NATIVE_INTEGER:
        raise ValueError(f"{field} must be a nonnegative native integer in int64 range")
    return value


def require_usdm_event(data: Mapping[str, object]) -> None:
    """Qualify an explicit USD-M product discriminator.

    Args:
        data: Native futures stream event, not its combined envelope.

    Raises:
        ValueError: A present symbol type is not the native integer one.

    Older captures may omit the field; their selected symbol and stream
    scope remain independently required by the caller.
    """
    if "st" in data and (type(data["st"]) is not int or data["st"] != 1):
        raise ValueError("stream symbol type must identify USD-M futures")


def depth_update_ids(data: Mapping[str, object]) -> tuple[int, int, int]:
    """Read ordered native identifiers from a USD-M depth update.

    Args:
        data: Original provider depth message containing U, u and pu.

    Returns:
        First, final and preceding final update identities.

    Raises:
        ValueError: An identity is invalid or the range is reversed.
    """
    first = positive_native_integer(data.get("U"), "U")
    final = positive_native_integer(data.get("u"), "u")
    previous = positive_native_integer(data.get("pu"), "pu")
    if final < first:
        raise ValueError("invalid depth update identifiers")
    return first, final, previous


def validate_price_levels(levels: object) -> int:
    """Validate native price and quantity pairs.

    Args:
        levels: Provider array containing price and quantity values.

    Returns:
        Number of validated levels, including zero-quantity updates.

    Raises:
        ValueError: A level is malformed or its economics are invalid.
    """
    if not isinstance(levels, list):
        raise ValueError("depth levels must be a list")
    for level in levels:
        if not isinstance(level, list) or len(level) < 2:
            raise ValueError("invalid depth level")
        if isinstance(level[0], bool) or isinstance(level[1], bool):
            raise ValueError("depth economics must not be booleans")
        price = float(level[0])
        quantity = float(level[1])
        if (
            not math.isfinite(price)
            or price <= 0.0
            or not math.isfinite(quantity)
            or quantity < 0.0
        ):
            raise ValueError("non-finite or negative depth level")
    return len(levels)


def normalize_capture_symbols(symbols: Sequence[str]) -> tuple[str, ...]:
    """Validate the selected USD-M public capture universe.

    Args:
        symbols: Requested native symbols, in selection order.

    Returns:
        Supported normalized BTC, ETH and SOL symbols with duplicates removed.

    Raises:
        ValueError: Any symbol is unsupported or the selection is empty.
    """
    output: list[str] = []
    for value in symbols:
        symbol = normalize_symbol(value, default="")
        if not is_supported_major_symbol(symbol):
            raise ValueError(f"unsupported futures microstructure symbol: {value}")
        if symbol not in output:
            output.append(symbol)
    if not output:
        raise ValueError("at least one BTC, ETH, or SOL USDC/USDT symbol is required")
    return tuple(output)


def validate_capture_window(duration: object, timeout: object) -> tuple[float, float]:
    """Validate public streaming duration and the operational request timeout.

    Args:
        duration: Requested capture duration in seconds.
        timeout: Per-request timeout in seconds.

    Returns:
        Finite normalized capture duration and timeout, in seconds.

    Raises:
        ValueError: The duration exceeds the venue session bounds, or the
            timeout cannot be represented by the host's timed waits.
    """
    try:
        duration_seconds = parse_market_amount(duration)
    except ValueError as exc:
        raise ValueError("duration_seconds must be between 1 and 82800") from exc
    if not 1.0 <= duration_seconds <= MAX_CAPTURE_DURATION_SECONDS:
        raise ValueError(
            "duration_seconds must be between 1 and 82800; "
            "Binance disconnects each WebSocket at 24 hours"
        )
    try:
        timeout_seconds = parse_market_amount(timeout)
    except ValueError as exc:
        raise ValueError("timeout_seconds must be finite and positive") from exc
    if not 0 < timeout_seconds <= threading.TIMEOUT_MAX - 1:
        raise ValueError("timeout_seconds must be finite, positive and representable")
    return duration_seconds, timeout_seconds
