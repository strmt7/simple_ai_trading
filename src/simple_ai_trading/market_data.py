"""Market-data normalization shared by training, backtests, and live signals."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from numbers import Integral

_MIN_MARKET_INTEGER = -(1 << 63)
_MAX_MARKET_INTEGER = (1 << 63) - 1


@dataclass(frozen=True)
class Candle:
    """An OHLCV interval with UTC millisecond bounds and native volume units."""

    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int
    quote_volume: float = 0.0
    trade_count: int = 0
    taker_buy_base_volume: float = 0.0
    taker_buy_quote_volume: float = 0.0


def parse_market_integer(value: object, *, field: str = "market integer") -> int:
    """Read an exact integer compatible with SQLite storage.

    Args:
        value: Market-data field containing an integer or its numeric text.
        field: Field name used in validation errors.

    Returns:
        The signed 64-bit integer encoded by the field.

    Raises:
        ValueError: The field is malformed, fractional, or outside the storage range.
    """
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric")
    token = str(value).strip()
    try:
        numeric: int | Decimal = int(token)
    except ValueError:
        try:
            numeric = Decimal(token)
        except InvalidOperation as exc:
            raise ValueError(f"{field} must be numeric") from exc
        if not numeric.is_finite() or numeric != numeric.to_integral_value():
            raise ValueError(f"{field} must be a finite integer")
    if not _MIN_MARKET_INTEGER <= numeric <= _MAX_MARKET_INTEGER:
        raise ValueError(f"{field} exceeds the signed 64-bit storage range")
    return int(numeric)


def _is_valid_ohlcv(candle: Candle) -> bool:
    """Check the clock, prices, volumes and trade count of a candle.

    Args:
        candle: Candle proposed for market-data normalization.

    Returns:
        True when every stored field is valid for a retained candle.
    """
    open_time, close_time, trade_count = (
        candle.open_time,
        candle.close_time,
        candle.trade_count,
    )
    if not (
        type(open_time) is int and type(close_time) is int and type(trade_count) is int
    ):
        if any(
            isinstance(value, bool) or not isinstance(value, Integral)
            for value in (open_time, close_time, trade_count)
        ):
            return False
    if (
        not 0 <= open_time <= close_time <= _MAX_MARKET_INTEGER
        or not 0 <= trade_count <= _MAX_MARKET_INTEGER
    ):
        return False
    prices = (candle.open, candle.high, candle.low, candle.close)
    volumes = (
        candle.volume,
        candle.quote_volume,
        candle.taker_buy_base_volume,
        candle.taker_buy_quote_volume,
    )
    try:
        values = prices + volumes
        if bool in map(type, values) or not all(map(math.isfinite, values)):
            return False
        return (
            0.0 < candle.low <= candle.open <= candle.high
            and candle.low <= candle.close <= candle.high
            and min(volumes) >= 0.0
        )
    except (TypeError, ValueError, OverflowError):
        return False


def clean_candles(
    candles: Iterable[Candle],
    *,
    now_ms: int | None = None,
    drop_unclosed: bool = True,
) -> list[Candle]:
    """Return sorted, deduplicated candles with valid market-data fields.

    Duplicate open times can appear when pages overlap or a live fetch includes
    a mutable in-progress kline. Keeping the last valid row for each open time
    mirrors exchange pagination while still making downstream feature rows
    deterministic.

    Args:
        candles: OHLCV records with UTC millisecond open and close times.
        now_ms: UTC milliseconds used to decide whether an interval is
            closed. None uses the current wall clock.
        drop_unclosed: Whether to discard intervals closing after now_ms.

    Returns:
        Valid candles in ascending open time. Duplicate intervals keep the
        last valid row and the input iterable is left unchanged.
    """

    if now_ms is None:
        now_ms = int(time.time() * 1000)

    by_open_time: dict[int, Candle] = {}
    for candle in candles:
        if not isinstance(candle, Candle):
            continue
        if not _is_valid_ohlcv(candle):
            continue
        if drop_unclosed and candle.close_time > now_ms:
            continue
        by_open_time[int(candle.open_time)] = candle
    return [by_open_time[key] for key in sorted(by_open_time)]
