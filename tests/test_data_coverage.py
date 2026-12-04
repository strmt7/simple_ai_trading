from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

import pytest

from simple_ai_trading.api import Candle
from simple_ai_trading.data_coverage import describe_candle_coverage, iso_utc


def _candle(open_time: int, close_time: int) -> Candle:
    return Candle(
        open_time=open_time,
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.5,
        volume=1.0,
        close_time=close_time,
    )


@pytest.mark.parametrize(
    ("timestamp_ms", "expected"),
    [
        (-62_135_596_800_000, "0001-01-01T00:00:00Z"),
        (253_402_300_799_997, "9999-12-31T23:59:59Z"),
        (2**63 - 1, None),
        (None, None),
    ],
)
def test_iso_utc_renders_representable_whole_seconds(
    timestamp_ms: int | None,
    expected: str | None,
) -> None:
    assert iso_utc(timestamp_ms) == expected


def test_describe_candle_coverage_records_full_history_span_and_gaps() -> None:
    candles = [
        _candle(0, 60_000),
        _candle(60_000, 120_000),
        _candle(240_000, 300_000),
    ]

    report = describe_candle_coverage(
        symbol="btcusdc",
        market_type="spot",
        interval="1m",
        available_candles=candles,
        used_candles=candles,
        rows_used=2,
    )

    assert report.symbol == "BTCUSDC"
    assert report.full_history_requested is True
    assert report.full_available_history_used is True
    assert report.candles_available == 3
    assert report.rows_used == 2
    assert report.gap_count == 1
    assert report.largest_gap_intervals == 3.0
    assert report.integrity_status == "fail"
    assert "prices_from_timestamped_closed_candles" in report.truth_basis
    assert "coverage_gaps_detected" in report.notes


@pytest.mark.parametrize(
    ("interval", "spacing_ms", "expects_warning"),
    [
        ("15m", 60_000, True),
        ("1m", 60_000, False),
        ("1m", 30_000, False),
        ("1m", 29_999, True),
        ("1m", 0, False),
    ],
)
def test_coverage_identifies_spacing_below_interval_tolerance(
    interval: str, spacing_ms: int, expects_warning: bool
) -> None:
    candles = [
        _candle(index * spacing_ms, (index + 1) * spacing_ms) for index in range(5)
    ]

    report = describe_candle_coverage(
        symbol="BTCUSDC",
        market_type="spot",
        interval=interval,
        available_candles=candles,
        used_candles=candles,
        rows_used=3,
    )

    assert (
        "candle_spacing_below_interval_tolerance" in report.integrity_warnings
    ) == expects_warning
    assert report.coverage_ratio == 1.0
    assert report.gap_count == 0


def test_describe_candle_coverage_marks_bounded_window() -> None:
    available = [_candle(0, 60_000), _candle(60_000, 120_000), _candle(120_000, 180_000)]
    used = available[1:]

    report = describe_candle_coverage(
        symbol="ETHUSDC",
        market_type="futures",
        interval="1m",
        available_candles=available,
        used_candles=used,
        rows_used=1,
        requested_start_ms=120_000,
        requested_end_ms=180_000,
    )

    assert report.full_history_requested is False
    assert report.full_available_history_used is False
    assert report.candles_used == 2
    assert report.used_start_utc == iso_utc(120_000)
    assert report.integrity_status == "warn"
    assert "operator_requested_bounded_window" in report.notes


def test_describe_candle_coverage_counts_both_missing_window_edges() -> None:
    candles = [
        _candle(180_000, 240_000),
        _candle(60_000, 120_000),
        _candle(120_000, 180_000),
    ]

    report = describe_candle_coverage(
        symbol="ETHUSDC",
        market_type="spot",
        interval="1m",
        available_candles=candles,
        used_candles=candles,
        rows_used=2,
        requested_start_ms=0,
        requested_end_ms=360_000,
    )

    assert report.gap_count == 2
    assert report.coverage_ratio == 3 / 7
    assert report.largest_gap_ms == 120_000
    assert report.integrity_status == "fail"
    assert "requested_window_applied_to_candle_close_time" in report.truth_basis


def test_describe_candle_coverage_uses_open_time_for_open_filtered_windows() -> None:
    candles = [
        _candle(60_000, 119_999),
        _candle(120_000, 179_999),
        _candle(180_000, 239_999),
    ]

    report = describe_candle_coverage(
        symbol="ETHUSDC",
        market_type="futures",
        interval="1m",
        available_candles=candles,
        used_candles=candles,
        rows_used=2,
        requested_start_ms=0,
        requested_end_ms=240_000,
        requested_window_clock="open_time",
    )

    assert report.gap_count == 2
    assert report.coverage_ratio == 3 / 5
    assert report.used_start_ms == 119_999
    assert report.used_end_ms == 239_999
    assert "requested_window_applied_to_candle_open_time" in report.truth_basis


def test_describe_candle_coverage_counts_unique_closes_and_complete_edge_steps() -> (
    None
):
    candle = _candle(60_000, 120_000)
    candles = [candle, candle]

    report = describe_candle_coverage(
        symbol="BTCUSDC",
        market_type="spot",
        interval="1m",
        available_candles=candles,
        used_candles=candles,
        rows_used=1,
        requested_start_ms=60_001,
        requested_end_ms=180_000,
    )

    assert report.candles_used == 2
    assert report.gap_count == 1
    assert report.coverage_ratio == 0.5


def test_describe_candle_coverage_blocks_an_empty_window() -> None:
    report = describe_candle_coverage(
        symbol="BTCUSDC",
        market_type="spot",
        interval="1m",
        available_candles=[_candle(0, 60_000)],
        used_candles=[],
        rows_used=0,
        requested_start_ms=120_000,
        requested_end_ms=180_000,
    )

    assert report.coverage_ratio == 0.0
    assert report.used_start_ms is None
    assert report.integrity_status == "fail"
    assert "no_candles_used" in report.integrity_warnings


def test_describe_candle_coverage_marks_recent_api_limit_as_not_full_history() -> None:
    candles = [_candle(0, 60_000), _candle(60_000, 120_000)]

    report = describe_candle_coverage(
        symbol="BTCUSDC",
        market_type="spot",
        interval="1m",
        available_candles=candles,
        used_candles=candles,
        rows_used=1,
        source_scope="binance_recent_limit",
    )

    assert report.source_scope == "binance_recent_limit"
    assert report.full_available_history_used is False
    assert "recent_api_limit_not_full_history" in report.integrity_warnings


def _utc_ms(year: int, month: int, day: int = 1) -> int:
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp() * 1000)


def _monthly_candle(year: int, month: int, *, exclusive_close: bool = False) -> Candle:
    next_year, next_month = divmod(year * 12 + month, 12)
    return _candle(
        _utc_ms(year, month),
        _utc_ms(next_year, next_month + 1) - int(not exclusive_close),
    )


def test_describe_monthly_coverage_counts_february_as_a_missing_slot() -> None:
    candles = [_monthly_candle(2023, 3), _monthly_candle(2023, 1)]

    report = describe_candle_coverage(
        symbol="BTCUSDC",
        market_type="spot",
        interval="1M",
        available_candles=candles,
        used_candles=candles,
        rows_used=1,
    )

    assert report.coverage_ratio == 2 / 3
    assert report.gap_count == 1
    assert report.largest_gap_intervals == 2.0
    assert report.integrity_status == "fail"
    assert "monthly_coverage_counted_from_utc_candle_open_month" in report.truth_basis


def test_describe_monthly_coverage_blocks_an_empty_window() -> None:
    report = describe_candle_coverage(
        symbol="BTCUSDC",
        market_type="spot",
        interval="1M",
        available_candles=[_monthly_candle(2024, 1)],
        used_candles=[],
        rows_used=0,
        requested_start_ms=_utc_ms(2024, 2),
        requested_end_ms=_utc_ms(2024, 3) - 1,
    )

    assert report.coverage_ratio == 0.0
    assert report.integrity_status == "fail"


@pytest.mark.parametrize(
    ("clock", "start", "end", "exclusive_close", "expected_gaps", "expected_ratio"),
    [
        ("close_time", _utc_ms(2024, 2), _utc_ms(2024, 5) - 1, False, 2, 1 / 3),
        ("close_time", _utc_ms(2024, 3), _utc_ms(2024, 4) - 1, False, 0, 1.0),
        ("open_time", _utc_ms(2024, 2, 2), _utc_ms(2024, 4), False, 1, 0.5),
        ("close_time", _utc_ms(2024, 3), _utc_ms(2024, 4), True, 1, 0.5),
    ],
)
def test_describe_monthly_coverage_counts_calendar_window_edges(
    clock: Literal["open_time", "close_time"],
    start: int,
    end: int,
    exclusive_close: bool,
    expected_gaps: int,
    expected_ratio: float,
) -> None:
    candles = [_monthly_candle(2024, 3, exclusive_close=exclusive_close)]

    report = describe_candle_coverage(
        symbol="ETHUSDC",
        market_type="spot",
        interval="1M",
        available_candles=candles,
        used_candles=candles,
        rows_used=1,
        requested_start_ms=start,
        requested_end_ms=end,
        requested_window_clock=clock,
    )

    assert report.gap_count == expected_gaps
    assert report.coverage_ratio == expected_ratio
    assert report.used_end_ms == candles[0].close_time
