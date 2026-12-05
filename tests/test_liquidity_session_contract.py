"""Exact causal parity and observation admission for rolling liquidity guards."""

from datetime import datetime, timezone
import random
from statistics import median
from types import SimpleNamespace

import pytest

from simple_ai_trading import backtest, liquidity_session as liquidity
from simple_ai_trading.meta_label import MetaLabelDecision
from simple_ai_trading.types import StrategyConfig


def _reference(rows, index, cfg, threshold):
    """Retain the original direct trailing-window formulas for valid fixtures."""
    if not cfg.liquidity_risk_enabled or index < cfg.liquidity_lookback_bars:
        return liquidity.LiquiditySessionAdjustment(
            max(0.0, min(1.0, threshold)), 1.0, False, False
        )
    trailing = rows[index - cfg.liquidity_lookback_bars : index]
    current = rows[index].volume
    volumes = [row.volume for row in trailing]
    typical = median(volumes)
    low = typical > 0 and current < typical * cfg.low_liquidity_volume_ratio
    low_session = False
    if cfg.dynamic_liquidity_session_enabled:

        def bucket(row):
            instant = datetime.fromtimestamp(row.timestamp / 1000.0, tz=timezone.utc)
            return (
                instant.weekday(),
                instant.hour,
                instant.minute // cfg.dynamic_liquidity_bucket_minutes,
            )

        selected = [
            row.volume for row in trailing if bucket(row) == bucket(rows[index])
        ]
        if len(selected) >= cfg.dynamic_liquidity_session_min_samples:
            typical_session = median(selected)
            low_session = (
                typical_session > 0
                and current < typical_session * cfg.low_session_liquidity_volume_ratio
            )
    multiplier = 1.0
    if low:
        threshold += cfg.low_liquidity_signal_threshold_add
        multiplier *= cfg.low_liquidity_size_multiplier
    if low_session:
        threshold += cfg.low_session_signal_threshold_add
        multiplier *= cfg.low_session_size_multiplier
    return liquidity.LiquiditySessionAdjustment(
        max(0.0, min(1.0, threshold)), multiplier, low, low_session
    )


@pytest.mark.parametrize("lookback", [8, 32, 96])
@pytest.mark.parametrize("bucket_minutes", [7, 15, 60])
@pytest.mark.parametrize("dynamic", [False, True])
def test_rolling_liquidity_matches_direct_causal_reference(
    lookback, bucket_minutes, dynamic
):
    rng = random.Random(21)
    start = 1_700_000_000_000
    rows = [
        SimpleNamespace(
            timestamp=start + i * 30_000,
            volume=rng.choice([0.0, 1.0, 2.0, 10.0, 100.0]),
        )
        for i in range(300)
    ]
    cfg = StrategyConfig(
        liquidity_lookback_bars=lookback,
        dynamic_liquidity_bucket_minutes=bucket_minutes,
        dynamic_liquidity_session_enabled=dynamic,
        dynamic_liquidity_session_min_samples=3,
    )
    expected = [_reference(rows, i, cfg, 0.58) for i in range(len(rows))]
    assert (
        list(liquidity.iter_liquidity_session_adjustments(rows, cfg, 0.58)) == expected
    )
    assert [
        liquidity.liquidity_session_adjustment(rows, i, cfg, 0.58)
        for i in range(len(rows))
    ] == expected
    baseline = [_reference(rows, i, cfg, 0.5) for i in range(len(rows))]
    assert backtest.precompute_backtest_liquidity_adjustments(rows, cfg) == [
        (
            result.threshold - 0.5,
            result.size_multiplier,
            result.low_liquidity,
            result.low_dynamic_session,
        )
        for result in baseline
    ]


def test_rolling_liquidity_reads_each_row_once_without_future_access():
    class Row:
        def __init__(self, index):
            self.index = index
            self.volume_reads = self.clock_reads = 0

        @property
        def volume(self):
            self.volume_reads += 1
            return 1.0 if self.index % 3 else 10.0

        @property
        def timestamp(self):
            self.clock_reads += 1
            return 1_700_000_000_000 + self.index * 30_000

    rows = [Row(i) for i in range(40)]
    cfg = StrategyConfig(liquidity_lookback_bars=8)
    iterator = liquidity.iter_liquidity_session_adjustments(rows, cfg, 0.5)
    for index in range(len(rows)):
        next(iterator)
        assert rows[index].volume_reads == rows[index].clock_reads == 1
        assert all(
            row.volume_reads == row.clock_reads == 0 for row in rows[index + 1 :]
        )
    with pytest.raises(StopIteration):
        next(iterator)
    assert all(row.volume_reads == row.clock_reads == 1 for row in rows)


@pytest.mark.parametrize("enabled,count", [(False, 20), (True, 8), (True, 0)])
def test_rolling_disabled_or_warmup_only_does_not_read_observations(enabled, count):
    class Unavailable:
        @property
        def volume(self):
            pytest.fail("inactive guard read a volume")

        @property
        def timestamp(self):
            pytest.fail("inactive guard read a clock")

    rows = [Unavailable() for _ in range(count)]
    cfg = StrategyConfig(liquidity_risk_enabled=enabled, liquidity_lookback_bars=8)
    assert (
        list(liquidity.iter_liquidity_session_adjustments(rows, cfg, 0.5))
        == [liquidity.LiquiditySessionAdjustment(0.5, 1.0, False, False)] * count
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("liquidity_risk_enabled", 1),
        ("dynamic_liquidity_session_enabled", "false"),
        ("liquidity_lookback_bars", 8.5),
        ("dynamic_liquidity_bucket_minutes", 0),
        ("dynamic_liquidity_session_min_samples", True),
        ("low_liquidity_volume_ratio", float("nan")),
        ("low_liquidity_signal_threshold_add", -0.1),
        ("low_liquidity_size_multiplier", 1.1),
        ("low_session_liquidity_volume_ratio", float("inf")),
        ("low_session_signal_threshold_add", -0.1),
        ("low_session_size_multiplier", True),
    ],
)
def test_liquidity_policy_rejects_invalid_mutated_settings(field, value):
    cfg = StrategyConfig(liquidity_lookback_bars=8)
    setattr(cfg, field, value)
    rows = [SimpleNamespace(timestamp=i, volume=1.0) for i in range(10)]
    with pytest.raises(ValueError):
        liquidity.liquidity_session_adjustment(rows, 9, cfg, 0.5)
    with pytest.raises(ValueError):
        list(liquidity.iter_liquidity_session_adjustments(rows, cfg, 0.5))


@pytest.mark.parametrize(
    "invalid", [True, -1.0, float("nan"), float("inf"), "not-a-volume"]
)
def test_liquidity_does_not_treat_invalid_volume_as_an_observed_zero(invalid):
    rows = [SimpleNamespace(timestamp=i, volume=10.0) for i in range(10)]
    cfg = StrategyConfig(liquidity_lookback_bars=8)
    rows[-1].volume = invalid
    with pytest.raises(ValueError):
        liquidity.liquidity_session_adjustment(rows, 9, cfg, 0.5)
    with pytest.raises(ValueError):
        list(liquidity.iter_liquidity_session_adjustments(rows, cfg, 0.5))


@pytest.mark.parametrize("invalid", [True, 9.5, float("nan")])
def test_liquidity_rejects_invalid_index(invalid):
    rows = [SimpleNamespace(timestamp=i, volume=10.0) for i in range(10)]
    with pytest.raises(ValueError):
        liquidity.liquidity_session_adjustment(
            rows, invalid, StrategyConfig(liquidity_lookback_bars=8), 0.5
        )


def test_session_bucket_preserves_exact_boundary_and_rejects_invalid_clocks():
    assert liquidity._utc_liquidity_bucket(14 * 60_000 + 59_999, 15) == (3, 0, 0)
    assert liquidity._utc_liquidity_bucket(15 * 60_000, 15) == (3, 0, 1)
    assert liquidity._utc_liquidity_bucket(-1, 15) == (2, 23, 3)
    assert liquidity._utc_liquidity_bucket(253402300799999, 15) == (4, 23, 3)
    assert liquidity._utc_liquidity_bucket(253402300800000, 15) is None
    for value in (True, 15 * 60_000 - 0.5, float("nan"), 1 << 63):
        assert liquidity._utc_liquidity_bucket(value, 15) is None


def test_rolling_medians_remain_finite_for_large_positive_volumes():
    assert liquidity._median_sorted([]) == 0.0
    assert liquidity._median_sorted([1e308, 1e308]) == 1e308
    rows = [SimpleNamespace(timestamp=i, volume=1e308) for i in range(9)]
    rows[-1].volume = 1e307
    cfg = StrategyConfig(
        liquidity_lookback_bars=8, dynamic_liquidity_session_min_samples=3
    )
    results = list(liquidity.iter_liquidity_session_adjustments(rows, cfg, 0.5))
    assert results[-1].low_liquidity and results[-1].low_dynamic_session


@pytest.mark.parametrize("multiplier", [True, float("nan"), float("inf"), -0.1, 1.1])
def test_active_liquidity_meta_cannot_admit_invalid_size_multiplier(multiplier):
    base = MetaLabelDecision(True, "take", 1.0, 0.8, "qualified")
    adjustment = liquidity.LiquiditySessionAdjustment(0.7, multiplier, True, False)
    with pytest.raises(ValueError):
        liquidity.apply_liquidity_session_meta(base, adjustment)


def test_disabled_dynamic_session_does_not_read_clocks_and_admits_optional_zero_volume():
    class Row:
        volume = None

        @property
        def timestamp(self):
            pytest.fail("disabled session guard read a clock")

    rows = [Row() for _ in range(12)]
    rows[-1].volume = "5.0"
    cfg = StrategyConfig(
        liquidity_lookback_bars=8, dynamic_liquidity_session_enabled=False
    )
    expected = [liquidity.LiquiditySessionAdjustment(0.5, 1.0, False, False)] * 12
    assert (
        list(liquidity.iter_liquidity_session_adjustments(rows, cfg, 0.5)) == expected
    )
    assert liquidity.liquidity_session_adjustment(rows, 11, cfg, 0.5) == expected[-1]


def test_liquidity_meta_skip_and_inactive_preserve_original_evidence():
    base = MetaLabelDecision(
        True, "take", 1.0, 0.8, "observed", validation_sample_count=20
    )
    inactive = liquidity.LiquiditySessionAdjustment(0.5, 1.0, False, False)
    assert liquidity.apply_liquidity_session_meta(base, inactive) is base
    blocked = liquidity.apply_liquidity_session_meta(
        base, liquidity.LiquiditySessionAdjustment(0.7, 0.0, True, True)
    )
    assert blocked.action == "skip"
    assert blocked.size_multiplier == 0.0 and blocked.validation_sample_count == 20
    assert (
        "low_liquidity_requires" in blocked.reason and "data_probed" in blocked.reason
    )
