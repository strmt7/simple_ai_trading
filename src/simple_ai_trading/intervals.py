"""Canonical Binance-supported kline intervals and duration helpers.

The tuples in this module are the source of truth used by every user-facing
interval prompt — CLI arguments, the backtest panel, the autonomous loop, and
the TUI dropdowns.  Updating an interval here is the only change required to
expose or retire an interval across the app.

Interval strings mirror Binance's REST documentation verbatim (case-sensitive):

    spot klines      (/api/v3/klines)   — includes ``1s`` and max limit 1000
    usd-m futures    (/fapi/v1/klines)  — max limit 1500

Both sets share the minute/hour/day/week/month cadence; only ``1s`` is spot-only.
Do not introduce an interval that is not on the exchange; requests would fail
with ``-1120`` (invalid interval) and that is not a contract we want to tolerate.
"""

from __future__ import annotations

from calendar import monthrange
from datetime import date
from typing import Iterable

_UNIX_EPOCH = date(1970, 1, 1)
_UNIX_EPOCH_ORDINAL = _UNIX_EPOCH.toordinal()
_LAST_DATE_ORDINAL = date.max.toordinal()
_MS_PER_DAY = 86_400_000

SPOT_INTERVALS: tuple[str, ...] = (
    "1s",
    "1m",
    "3m",
    "5m",
    "15m",
    "30m",
    "1h",
    "2h",
    "4h",
    "6h",
    "8h",
    "12h",
    "1d",
    "3d",
    "1w",
    "1M",
)

FUTURES_INTERVALS: tuple[str, ...] = (
    "1m",
    "3m",
    "5m",
    "15m",
    "30m",
    "1h",
    "2h",
    "4h",
    "6h",
    "8h",
    "12h",
    "1d",
    "3d",
    "1w",
    "1M",
)

MAX_LIMIT_SPOT = 1000
MAX_LIMIT_FUTURES = 1500

# canonical minute durations — used by fetch planning and P&L stat rollups
_MINUTES_BY_INTERVAL: dict[str, int] = {
    "1s": 1,  # stored as "1 minute equivalent" for budgeting; not a true minute
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "2h": 120,
    "4h": 240,
    "6h": 360,
    "8h": 480,
    "12h": 720,
    "1d": 1440,
    "3d": 4320,
    "1w": 10080,
    "1M": 43200,
}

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


def supported_intervals(market_type: str) -> tuple[str, ...]:
    """Return the intervals Binance actually accepts for ``market_type``."""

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
    """Return True when ``interval`` is valid on the given ``market_type``."""

    return interval in supported_intervals(market_type)


def validate_interval(interval: str, market_type: str) -> str:
    """Return ``interval`` if valid, otherwise raise ``ValueError``.

    The error message names the full allowed set so operators never have to
    guess a spelling.
    """

    if is_supported(interval, market_type):
        return interval
    allowed = ", ".join(supported_intervals(market_type))
    raise ValueError(
        f"Interval {interval!r} is not supported on {market_type}. "
        f"Allowed intervals: {allowed}"
    )


def max_limit(market_type: str) -> int:
    """Exchange cap on `limit` for a single klines request."""

    return MAX_LIMIT_SPOT if market_type == "spot" else MAX_LIMIT_FUTURES


def interval_minutes(interval: str) -> int:
    """Approximate minute duration for ``interval`` — used for range planning.

    ``1s`` is reported as 1 minute for budgeting purposes because the caller
    uses this value to estimate how many candles a time window will produce;
    over-budgeting by a factor of 60 for 1-second feeds is the less-bad
    approximation compared to rounding to zero.
    """

    if interval not in _MINUTES_BY_INTERVAL:
        raise ValueError(f"Unknown interval: {interval!r}")
    return _MINUTES_BY_INTERVAL[interval]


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
    """Return the whole-minute span between two epoch-millisecond markers."""

    if end_ms <= start_ms:
        return 0
    return (int(end_ms) - int(start_ms)) // 60_000


def estimate_candle_count(interval: str, start_ms: int, end_ms: int) -> int:
    """Estimate how many candles exist in a time window — for fetch planning."""

    step = interval_minutes(interval)
    if step <= 0:
        return 0
    spans = minutes_between(start_ms, end_ms)
    return max(0, spans // step)


def describe(intervals: Iterable[str]) -> str:
    """Render an interval list as a human-readable string for help output."""

    return ", ".join(intervals)
