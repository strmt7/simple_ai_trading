"""Binance candle intervals and time-window planning.

The ordered millisecond registry supplies the Spot and USD-M interval lists.
Monthly candles use calendar boundaries for coverage and 30 days for nominal
duration estimates.
"""

from __future__ import annotations

from calendar import monthrange
from datetime import date
from typing import Iterable

_UNIX_EPOCH = date(1970, 1, 1)
_UNIX_EPOCH_ORDINAL = _UNIX_EPOCH.toordinal()
_LAST_DATE_ORDINAL = date.max.toordinal()
_MS_PER_DAY = 86_400_000

_MILLISECONDS_BY_INTERVAL: dict[str, int] = {
    "1s": 1_000,
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
    "3d": 259_200_000,
    "1w": 604_800_000,
    "1M": 2_592_000_000,
}

SPOT_INTERVALS: tuple[str, ...] = tuple(_MILLISECONDS_BY_INTERVAL)
FUTURES_INTERVALS: tuple[str, ...] = tuple(
    interval for interval in SPOT_INTERVALS if interval != "1s"
)

MAX_LIMIT_SPOT = 1000
MAX_LIMIT_FUTURES = 1500


def supported_intervals(market_type: str) -> tuple[str, ...]:
    """Return the native intervals available for the selected market.

    Args:
        market_type: Binance spot or futures product.

    Returns:
        Supported case-sensitive interval names in registry order.
    """

    return SPOT_INTERVALS if market_type == "spot" else FUTURES_INTERVALS


def describe_supported_intervals(market_type: str) -> str:
    """Format the supported candle intervals for a Binance market.

    Args:
        market_type: The selected spot or futures product.

    Returns:
        Comma-separated native intervals in the registry's order.
    """
    return ", ".join(supported_intervals(market_type))


def is_supported(interval: str, market_type: str) -> bool:
    """Check a candle interval against the native registry.

    Args:
        interval: Case-sensitive Binance candle interval.
        market_type: Binance spot or futures product.

    Returns:
        True when the product supports the requested interval.
    """

    return interval in supported_intervals(market_type)


def validate_interval(interval: str, market_type: str) -> str:
    """Validate a Binance candle interval for the selected product.

    Args:
        interval: Case-sensitive Binance candle interval.
        market_type: Binance spot or futures product.

    Returns:
        The validated interval.

    Raises:
        ValueError: The product cannot use the interval. The error lists
            the accepted values.
    """

    if is_supported(interval, market_type):
        return interval
    allowed = ", ".join(supported_intervals(market_type))
    raise ValueError(
        f"Interval {interval!r} is not supported on {market_type}. "
        f"Allowed intervals: {allowed}"
    )


def max_limit(market_type: str) -> int:
    """Read the row cap for a single Binance kline request.

    Args:
        market_type: Binance spot or futures product.

    Returns:
        The maximum number of rows allowed per request.
    """

    return MAX_LIMIT_SPOT if market_type == "spot" else MAX_LIMIT_FUTURES


def interval_minutes(interval: str) -> int:
    """Return the historical whole-minute duration for an interval.

    Args:
        interval: Case-sensitive Binance candle interval.

    Returns:
        Nominal whole minutes, rounded up to one for a one-second interval.

    Raises:
        ValueError: The interval is unknown.
    """
    return max(1, interval_milliseconds(interval) // 60_000)


def interval_milliseconds(interval: str) -> int:
    """Return the nominal duration of a Binance candle interval.

    Args:
        interval: Case-sensitive Binance candle interval.

    Returns:
        Milliseconds per interval. Monthly candles use 30 days for planning.

    Raises:
        ValueError: The interval is unknown.
    """

    if interval not in _MILLISECONDS_BY_INTERVAL:
        raise ValueError(f"Unknown interval: {interval!r}")
    return _MILLISECONDS_BY_INTERVAL[interval]


def fixed_candle_window_edges(
    first_ms: int,
    last_ms: int,
    *,
    interval_ms: int,
    start_ms: int | None,
    end_ms: int | None,
) -> tuple[int, int]:
    """Count complete candle steps between observations and request bounds.

    Args:
        first_ms: Earliest observed timestamp in the window's clock.
        last_ms: Latest observed timestamp in the same clock.
        interval_ms: Positive fixed candle cadence in milliseconds.
        start_ms: Inclusive lower bound in that clock, if supplied.
        end_ms: Inclusive upper bound in that clock, if supplied.

    Returns:
        The numbers of missing candles at the leading and trailing edges.
    """
    leading = 0 if start_ms is None else max(0, (first_ms - start_ms) // interval_ms)
    trailing = 0 if end_ms is None else max(0, (end_ms - last_ms) // interval_ms)
    return leading, trailing


def utc_month_index(timestamp_ms: int) -> int:
    """Identify the Gregorian UTC month that contains an epoch timestamp.

    Args:
        timestamp_ms: Epoch milliseconds in the supported date range.

    Returns:
        A consecutive month index suitable for counting calendar slots.

    Raises:
        ValueError: The timestamp falls outside Gregorian years 1 through 9999.
    """
    ordinal = _UNIX_EPOCH_ORDINAL + timestamp_ms // _MS_PER_DAY
    if not 1 <= ordinal <= _LAST_DATE_ORDINAL:
        raise ValueError(
            "monthly UTC timestamps must fall in Gregorian years 1 through 9999"
        )
    day = date.fromordinal(ordinal)
    return day.year * 12 + day.month - 1


def utc_month_timestamp(month_index: int, *, on_close: bool) -> int:
    """Return the boundary timestamp for a UTC monthly candle slot.

    Args:
        month_index: Consecutive month index from utc_month_index.
        on_close: Choose the last millisecond instead of the first millisecond.

    Returns:
        The requested month's open or inclusive close in epoch milliseconds.
    """
    year, month0 = divmod(month_index, 12)
    month = month0 + 1
    open_ms = (date(year, month, 1) - _UNIX_EPOCH).days * _MS_PER_DAY
    return (
        open_ms + monthrange(year, month)[1] * _MS_PER_DAY - 1 if on_close else open_ms
    )


def utc_month_window(
    start_ms: int | None, end_ms: int | None, *, on_close: bool
) -> tuple[int | None, int | None]:
    """Project a timestamp window onto its included UTC monthly candle slots.

    Args:
        start_ms: Inclusive lower bound in epoch milliseconds, if supplied.
        end_ms: Inclusive upper bound in epoch milliseconds, if supplied.
        on_close: Use inclusive close timestamps when selecting slots.

    Returns:
        The first and last eligible month indexes. An omitted bound stays None.
        If the last index precedes the first, the bounded window has no slot.
    """
    first = last = None
    if start_ms is not None:
        first = utc_month_index(start_ms)
        first += utc_month_timestamp(first, on_close=on_close) < start_ms
    if end_ms is not None:
        last = utc_month_index(end_ms)
        last -= utc_month_timestamp(last, on_close=on_close) > end_ms
    return first, last


def minutes_between(start_ms: int, end_ms: int) -> int:
    """Count complete minutes in an elapsed time window.

    Args:
        start_ms: Beginning of the window in epoch milliseconds.
        end_ms: End of the window in epoch milliseconds.

    Returns:
        Elapsed whole minutes, or zero when the window does not advance.
    """

    if end_ms <= start_ms:
        return 0
    return (int(end_ms) - int(start_ms)) // 60_000


def estimate_candle_count(interval: str, start_ms: int, end_ms: int) -> int:
    """Estimate the number of complete candle periods in a time window.

    Args:
        interval: Case-sensitive Binance candle interval.
        start_ms: Beginning of the window in epoch milliseconds.
        end_ms: End of the window in epoch milliseconds.

    Returns:
        Complete intervals in the elapsed span. Monthly estimates use 30 days.

    Raises:
        ValueError: The interval is unknown.
    """
    step_ms = interval_milliseconds(interval)
    return max(0, int(end_ms) - int(start_ms)) // step_ms


def describe(intervals: Iterable[str]) -> str:
    """Render a sequence of interval names for help output.

    Args:
        intervals: Candle intervals in display order.

    Returns:
        Comma-separated interval names, or an empty string when none are supplied.
    """

    return ", ".join(intervals)
