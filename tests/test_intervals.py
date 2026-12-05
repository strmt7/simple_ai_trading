from __future__ import annotations

import pytest

from simple_ai_trading import intervals


def test_supported_intervals_spot_includes_one_second():
    out = intervals.supported_intervals("spot")
    assert "1s" in out
    assert out is intervals.SPOT_INTERVALS


def test_supported_intervals_futures_excludes_one_second():
    out = intervals.supported_intervals("futures")
    assert "1s" not in out
    assert out is intervals.FUTURES_INTERVALS


def test_is_supported_true_and_false():
    assert intervals.is_supported("1m", "spot") is True
    assert intervals.is_supported("1s", "futures") is False
    assert intervals.is_supported("99h", "spot") is False


def test_validate_interval_valid_returns_interval():
    assert intervals.validate_interval("5m", "spot") == "5m"
    assert intervals.validate_interval("5m", "futures") == "5m"


def test_validate_interval_invalid_error_mentions_allowed_list():
    with pytest.raises(ValueError) as excinfo:
        intervals.validate_interval("7m", "spot")
    msg = str(excinfo.value)
    assert "7m" in msg
    assert "spot" in msg
    # make sure allowed list appears
    assert "1m" in msg
    assert "1M" in msg


def test_validate_interval_invalid_for_futures_mentions_market():
    with pytest.raises(ValueError) as excinfo:
        intervals.validate_interval("1s", "futures")
    assert "futures" in str(excinfo.value)


def test_max_limit_spot_and_futures():
    assert intervals.max_limit("spot") == intervals.MAX_LIMIT_SPOT == 1000
    assert intervals.max_limit("futures") == intervals.MAX_LIMIT_FUTURES == 1500


def test_interval_minutes_unknown_raises():
    with pytest.raises(ValueError) as excinfo:
        intervals.interval_minutes("banana")
    assert "banana" in str(excinfo.value)


def test_interval_minutes_known_values():
    assert intervals.interval_minutes("1m") == 1
    assert intervals.interval_minutes("1h") == 60
    assert intervals.interval_minutes("1d") == 1440
    assert intervals.interval_minutes("1s") == 1  # the special "budgeting" value


def test_interval_milliseconds_uses_exact_exchange_cadence():
    assert intervals.interval_milliseconds("1s") == 1_000
    assert intervals.interval_milliseconds("1m") == 60_000
    assert intervals.interval_milliseconds("15m") == 900_000
    assert intervals.interval_milliseconds("1M") == 2_592_000_000
    with pytest.raises(ValueError, match="banana"):
        intervals.interval_milliseconds("banana")


def test_minutes_between_end_leq_start_returns_zero():
    assert intervals.minutes_between(1000, 1000) == 0
    assert intervals.minutes_between(2000, 1000) == 0


def test_minutes_between_end_greater_than_start():
    # 5 minutes = 300_000 ms
    assert intervals.minutes_between(0, 300_000) == 5
    # partial minute floored
    assert intervals.minutes_between(0, 330_000) == 5


def test_estimate_candle_count_zero_span():
    assert intervals.estimate_candle_count("1m", 1000, 1000) == 0


def test_estimate_candle_count_reasonable_span():
    # 1 hour span with 5m interval -> 12 candles
    span_ms = 60 * 60 * 1000
    assert intervals.estimate_candle_count("5m", 0, span_ms) == 12


def test_estimate_candle_count_uses_second_cadence():
    assert intervals.estimate_candle_count("1s", 10_000, 13_999) == 3
    assert intervals.estimate_candle_count("1s", 0, 60_000) == 60
    assert intervals.estimate_candle_count("1s", 10_000, 9_000) == 0


def test_estimate_candle_count_rejects_unknown_intervals():
    with pytest.raises(ValueError, match="0x"):
        intervals.estimate_candle_count("0x", 0, 10 * 60_000)


def test_describe_returns_comma_separated_string():
    rendered = intervals.describe(["1m", "5m", "1h"])
    assert rendered == "1m, 5m, 1h"
    # also works for an empty iterable
    assert intervals.describe([]) == ""


@pytest.mark.parametrize("market", ["unknown", "demo", "SPOT", "", None, True, []])
def test_unrecognized_market_cannot_inherit_futures_intervals_or_limit(market):
    assert not intervals.is_supported("1m", market)
    for reader in (
        intervals.supported_intervals,
        intervals.describe_supported_intervals,
        intervals.max_limit,
    ):
        with pytest.raises(ValueError, match="spot or futures"):
            reader(market)
    with pytest.raises(ValueError, match="spot or futures"):
        intervals.validate_interval("1m", market)


@pytest.mark.parametrize("invalid", [True, 1, [], None])
def test_cadence_rejects_nonstring_interval(invalid):
    assert not intervals.is_supported(invalid, "spot")
    with pytest.raises(ValueError, match="Unknown interval"):
        intervals.interval_milliseconds(invalid)


@pytest.mark.parametrize("clock", [True, 1.5, float("nan"), float("inf"), 1 << 63])
@pytest.mark.parametrize("position", ["start", "end"])
def test_elapsed_and_estimated_candles_reject_unqualified_clock(clock, position):
    start, end = (clock, 100_000) if position == "start" else (0, clock)
    with pytest.raises(ValueError):
        intervals.minutes_between(start, end)
    with pytest.raises(ValueError):
        intervals.estimate_candle_count("1s", start, end)


def test_elapsed_windows_retain_exact_large_clocks_and_numeric_text():
    clock = 9_007_199_254_740_993
    assert intervals.estimate_candle_count("1s", str(clock), clock + 1999) == 1
    assert intervals.minutes_between(str(clock), str(clock + 60_000)) == 1
    assert intervals.minutes_between("1000", "900") == 0
    assert intervals.estimate_candle_count("1s", clock, clock - 1) == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("first_ms", True),
        ("last_ms", 1.5),
        ("interval_ms", 0),
        ("interval_ms", -1),
        ("interval_ms", False),
        ("interval_ms", 1.5),
        ("start_ms", float("nan")),
        ("end_ms", 1 << 63),
    ],
)
def test_fixed_edges_reject_unqualified_bounds(field, value):
    fields = dict(
        first_ms=2000, last_ms=4000, interval_ms=1000, start_ms=0, end_ms=5000
    )
    fields[field] = value
    with pytest.raises(ValueError):
        intervals.fixed_candle_window_edges(**fields)


def test_fixed_edges_keep_exact_complete_steps_and_reject_reversed_observations():
    clock = 9_007_199_254_740_993
    assert intervals.fixed_candle_window_edges(
        str(clock + 2000),
        clock + 4000,
        interval_ms="1000",
        start_ms=clock,
        end_ms=clock + 5999,
    ) == (2, 1)
    assert intervals.fixed_candle_window_edges(
        clock, clock, interval_ms=1, start_ms=None, end_ms=None
    ) == (0, 0)
    with pytest.raises(ValueError, match="ordered"):
        intervals.fixed_candle_window_edges(
            clock + 1, clock, interval_ms=1, start_ms=None, end_ms=None
        )


@pytest.mark.parametrize("clock", [True, 0.5, float("nan"), float("inf"), 1 << 63])
def test_month_index_and_window_require_exact_clocks(clock):
    with pytest.raises(ValueError):
        intervals.utc_month_index(clock)
    with pytest.raises(ValueError):
        intervals.utc_month_window(clock, None, on_close=False)
    with pytest.raises(ValueError):
        intervals.utc_month_window(None, clock, on_close=True)


@pytest.mark.parametrize("month", [True, 12.5, float("inf"), 0, 120000, (1 << 63) - 1])
def test_month_timestamp_rejects_invalid_indexes(month):
    with pytest.raises(ValueError):
        intervals.utc_month_timestamp(month, on_close=False)


@pytest.mark.parametrize("flag", [0, 1, "false", None])
def test_month_boundaries_require_boolean_clock_selector(flag):
    with pytest.raises(ValueError, match="boolean"):
        intervals.utc_month_timestamp(12, on_close=flag)
    with pytest.raises(ValueError, match="boolean"):
        intervals.utc_month_window(None, None, on_close=flag)


def test_month_slot_exact_boundaries_include_leap_and_endpoint_years():
    first = intervals.utc_month_timestamp(12, on_close=False)
    assert intervals.utc_month_index(first) == 12
    with pytest.raises(ValueError):
        intervals.utc_month_index(first - 1)
    feb2024 = 2024 * 12 + 1
    opening = intervals.utc_month_timestamp(str(feb2024), on_close=False)
    closing = intervals.utc_month_timestamp(feb2024, on_close=True)
    assert closing - opening + 1 == 29 * 86_400_000
    assert intervals.utc_month_window(str(opening), closing, on_close=False) == (
        feb2024,
        feb2024,
    )
    assert intervals.utc_month_window(opening + 1, closing, on_close=False) == (
        feb2024 + 1,
        feb2024,
    )
    assert intervals.utc_month_window(opening, closing - 1, on_close=True) == (
        feb2024,
        feb2024 - 1,
    )
    last = intervals.utc_month_timestamp(9999 * 12 + 11, on_close=True)
    assert intervals.utc_month_index(last) == 9999 * 12 + 11
    with pytest.raises(ValueError):
        intervals.utc_month_index(last + 1)


def test_interval_predicate_does_not_coerce_untyped_market_or_interval():
    class Invalid:
        def __eq__(self, _other):
            pytest.fail("an untyped field reached interval comparison")

    assert not intervals.is_supported("1m", Invalid())
    assert not intervals.is_supported(Invalid(), "spot")
    with pytest.raises(ValueError):
        intervals.validate_interval(Invalid(), "spot")
