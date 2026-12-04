"""Data-span and resolution evidence for financial backtests."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import pairwise
from typing import Literal, Sequence

from .api import Candle
from .intervals import (
    interval_milliseconds,
    utc_month_index,
    utc_month_timestamp,
    utc_month_window,
)

_MS_PER_DAY = 24 * 60 * 60 * 1000
_MS_PER_YEAR = int(365.25 * _MS_PER_DAY)


@dataclass(frozen=True)
class DataCoverageReport:
    symbol: str
    market_type: str
    interval: str
    source_scope: str
    expected_interval_ms: int
    integrity_status: str
    integrity_warnings: tuple[str, ...]
    truth_basis: tuple[str, ...]
    full_history_requested: bool
    full_available_history_used: bool
    candles_available: int
    candles_used: int
    rows_used: int
    requested_start_ms: int | None
    requested_end_ms: int | None
    available_start_ms: int | None
    available_end_ms: int | None
    used_start_ms: int | None
    used_end_ms: int | None
    available_start_utc: str | None
    available_end_utc: str | None
    used_start_utc: str | None
    used_end_utc: str | None
    used_duration_days: float
    used_duration_years: float
    gap_count: int
    largest_gap_ms: int
    largest_gap_intervals: float
    coverage_ratio: float
    notes: tuple[str, ...] = ()

    def asdict(self) -> dict[str, object]:
        return asdict(self)


def iso_utc(ts_ms: int | None) -> str | None:
    if ts_ms is None:
        return None
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _span(candles: Sequence[Candle]) -> tuple[int | None, int | None]:
    closes = (int(candle.close_time) for candle in candles)
    first = next(closes, None)
    if first is None:
        return None, None
    start = end = first
    for timestamp in closes:
        if timestamp < start:
            start = timestamp
        if timestamp > end:
            end = timestamp
    return start, end


def _gap_stats(
    candles: Sequence[Candle],
    expected_ms: int,
    *,
    requested_start_ms: int | None,
    requested_end_ms: int | None,
    requested_window_clock: Literal["open_time", "close_time"],
) -> tuple[int, int, float, float]:
    """Measure close-time cadence and missing fixed-cadence window edges.

    Args:
        candles: Candles retained for evaluation inside the requested window.
        expected_ms: Positive nominal candle cadence in milliseconds.
        requested_start_ms: Optional inclusive lower bound for edge counting.
        requested_end_ms: Optional inclusive upper bound for edge counting.
        requested_window_clock: Candle timestamp used to select the window.

    Returns:
        The gap count, largest gap in milliseconds and cadence steps, and coverage fraction.
    """
    if not candles:
        return 0, 0, 0.0, 0.0
    closes = sorted(int(candle.close_time) for candle in candles)
    start, end = closes[0], closes[-1]
    first_in_window, last_in_window = start, end
    if requested_window_clock == "open_time":
        if requested_start_ms is not None:
            first_in_window = min(int(candle.open_time) for candle in candles)
        if requested_end_ms is not None:
            last_in_window = max(int(candle.open_time) for candle in candles)
    leading = (
        0
        if requested_start_ms is None
        else max(0, (first_in_window - requested_start_ms) // expected_ms)
    )
    trailing = (
        0
        if requested_end_ms is None
        else max(0, (requested_end_ms - last_in_window) // expected_ms)
    )
    gap_count = int(leading > 0) + int(trailing > 0)
    largest_gap = max(leading, trailing) * expected_ms
    observed_points = 1
    gap_threshold = 3 * expected_ms // 2
    for left, right in pairwise(closes):
        gap = right - left
        largest_gap = max(largest_gap, gap)
        gap_count += gap > gap_threshold
        observed_points += gap > 0
    expected_points = (end - start) // expected_ms + 1 + leading + trailing
    coverage_ratio = min(1.0, observed_points / expected_points)
    return gap_count, largest_gap, largest_gap / expected_ms, coverage_ratio


def _monthly_gap_stats(
    candles: Sequence[Candle],
    *,
    requested_start_ms: int | None,
    requested_end_ms: int | None,
    requested_window_clock: Literal["open_time", "close_time"],
) -> tuple[int, int, float, float]:
    """Measure calendar coverage and elapsed time for one UTC monthly series.

    Args:
        candles: Monthly candles retained for evaluation inside the window.
        requested_start_ms: Optional inclusive lower bound for edge counting.
        requested_end_ms: Optional inclusive upper bound for edge counting.
        requested_window_clock: Candle timestamp used to select the window.

    Returns:
        The gap count, largest gap in milliseconds and months, and coverage fraction.
    """
    if not candles:
        return 0, 0, 0.0, 0.0
    closes_by_month: dict[int, int] = {}
    for candle in candles:
        month = utc_month_index(int(candle.open_time))
        close = int(candle.close_time)
        closes_by_month[month] = max(closes_by_month.get(month, close), close)
    months = sorted(closes_by_month)
    first, last = months[0], months[-1]
    on_close = requested_window_clock == "close_time"
    if on_close and all(
        close == utc_month_timestamp(month, on_close=True) + 1
        for month, close in closes_by_month.items()
    ):
        # Some local candle files represent each close by the next month's open.
        if requested_start_ms is not None:
            requested_start_ms -= 1
        if requested_end_ms is not None:
            requested_end_ms -= 1
    first_requested, last_requested = utc_month_window(
        requested_start_ms, requested_end_ms, on_close=on_close
    )
    start = first if first_requested is None else min(first, first_requested)
    end = last if last_requested is None else max(last, last_requested)
    gap_count = int(start < first) + int(end > last)
    longest_months = max(first - start, end - last)
    longest_ms = max(
        utc_month_timestamp(first, on_close=on_close)
        - utc_month_timestamp(start, on_close=on_close),
        utc_month_timestamp(end, on_close=on_close)
        - utc_month_timestamp(last, on_close=on_close),
    )
    for left, right in pairwise(months):
        distance = right - left
        gap_count += distance > 1
        longest_months = max(longest_months, distance)
        longest_ms = max(longest_ms, closes_by_month[right] - closes_by_month[left])
    return gap_count, longest_ms, float(longest_months), len(months) / (end - start + 1)


def describe_candle_coverage(
    *,
    symbol: str,
    market_type: str,
    interval: str,
    available_candles: Sequence[Candle],
    used_candles: Sequence[Candle],
    rows_used: int,
    requested_start_ms: int | None = None,
    requested_end_ms: int | None = None,
    source_scope: str = "loaded_candles",
    requested_window_clock: Literal["open_time", "close_time"] = "close_time",
) -> DataCoverageReport:
    """Describe the candle evidence retained for a financial evaluation.

    Args:
        symbol: Exchange market symbol.
        market_type: Market type associated with the candles.
        interval: Binance candle interval.
        available_candles: Candle population made available before filtering.
        used_candles: Candles supplied to the evaluation after filtering.
        rows_used: Number of model rows supplied to the evaluation.
        requested_start_ms: Optional inclusive start of the requested window.
        requested_end_ms: Optional inclusive end of the requested window.
        source_scope: Provenance label for the available candle population.
        requested_window_clock: Candle time field used to apply the bounds.

    Returns:
        Coverage, observed UTC spans, row counts, and integrity findings.
    """
    expected_ms = interval_milliseconds(interval)
    scope = str(source_scope or "loaded_candles")
    recent_limited_scope = scope in {
        "binance_recent_limit",
        "api_recent_limit",
        "recent_limit",
    }
    used_start, used_end = _span(used_candles)
    available_start, available_end = (
        (used_start, used_end)
        if available_candles is used_candles
        else _span(available_candles)
    )
    full_requested = requested_start_ms is None and requested_end_ms is None
    full_used = bool(
        full_requested
        and not recent_limited_scope
        and available_start == used_start
        and available_end == used_end
        and len(available_candles) == len(used_candles)
    )
    duration_ms = max(0, int((used_end or 0) - (used_start or 0))) if used_start is not None and used_end is not None else 0
    if interval == "1M":
        gap_count, largest_gap_ms, largest_gap_intervals, coverage_ratio = (
            _monthly_gap_stats(
                used_candles,
                requested_start_ms=requested_start_ms,
                requested_end_ms=requested_end_ms,
                requested_window_clock=requested_window_clock,
            )
        )
    else:
        gap_count, largest_gap_ms, largest_gap_intervals, coverage_ratio = _gap_stats(
            used_candles,
            expected_ms,
            requested_start_ms=requested_start_ms,
            requested_end_ms=requested_end_ms,
            requested_window_clock=requested_window_clock,
        )
    notes: list[str] = []
    if not used_candles:
        notes.append("no_candles_used")
    if rows_used <= 0:
        notes.append("no_model_rows_used")
    if full_requested and not full_used:
        notes.append("full_requested_but_filtered_data_did_not_cover_all_available_candles")
    if not full_requested:
        notes.append("operator_requested_bounded_window")
    if gap_count:
        notes.append("coverage_gaps_detected")
    if coverage_ratio < 0.995 and used_candles:
        notes.append("coverage_ratio_below_99_5_percent")
    if duration_ms and duration_ms < _MS_PER_YEAR:
        notes.append("less_than_one_year_of_used_history")
    if recent_limited_scope:
        notes.append("recent_api_limit_not_full_history")
    hard_failures = {
        "no_candles_used",
        "no_model_rows_used",
        "coverage_gaps_detected",
        "coverage_ratio_below_99_5_percent",
    }
    integrity_warnings = tuple(dict.fromkeys(notes))
    if any(item in hard_failures for item in integrity_warnings):
        integrity_status = "fail"
    elif integrity_warnings:
        integrity_status = "warn"
    else:
        integrity_status = "ok"
    truth_basis = (
        "prices_from_timestamped_closed_candles",
        "coverage_measured_from_candle_close_time",
        "execution_results_are_simulated_not_exchange_fills",
    )
    if not full_requested:
        truth_basis += (f"requested_window_applied_to_candle_{requested_window_clock}",)
    if interval == "1M":
        truth_basis += ("monthly_coverage_counted_from_utc_candle_open_month",)
    return DataCoverageReport(
        symbol=str(symbol or "").upper(),
        market_type=str(market_type or "").lower(),
        interval=str(interval),
        source_scope=scope,
        expected_interval_ms=int(expected_ms),
        integrity_status=integrity_status,
        integrity_warnings=integrity_warnings,
        truth_basis=truth_basis,
        full_history_requested=full_requested,
        full_available_history_used=full_used,
        candles_available=len(available_candles),
        candles_used=len(used_candles),
        rows_used=int(rows_used),
        requested_start_ms=requested_start_ms,
        requested_end_ms=requested_end_ms,
        available_start_ms=available_start,
        available_end_ms=available_end,
        used_start_ms=used_start,
        used_end_ms=used_end,
        available_start_utc=iso_utc(available_start),
        available_end_utc=iso_utc(available_end),
        used_start_utc=iso_utc(used_start),
        used_end_utc=iso_utc(used_end),
        used_duration_days=duration_ms / _MS_PER_DAY,
        used_duration_years=duration_ms / _MS_PER_YEAR,
        gap_count=int(gap_count),
        largest_gap_ms=int(largest_gap_ms),
        largest_gap_intervals=float(largest_gap_intervals),
        coverage_ratio=float(coverage_ratio),
        notes=tuple(notes),
    )
