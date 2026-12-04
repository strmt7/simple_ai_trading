from __future__ import annotations

from dataclasses import replace
import math

import pytest
from simple_ai_trading.api import Candle
from simple_ai_trading.features import (
    FEATURE_NAMES,
    FeatureAccelerationError,
    feature_signature,
    make_inference_rows,
    make_rows,
    make_rows_legacy,
    normalize_enabled_features,
    _safe_div,
    _sma,
    _prefix_sum,
    _rolling_mean,
    _window_mean,
    _ema,
    _rsi,
    _true_range,
)
from simple_ai_trading.compute import resolve_backend
from simple_ai_trading import features as features_mod
from simple_ai_trading.features import _safe_features


def _fake_candles() -> list[Candle]:
    data = [
        (10000 + i * 2 + (i % 3) * 0.2, 10000 + i * 2 + (i % 3) * 0.2)
        for i in range(120)
    ]
    rows: list[Candle] = []
    for i, (close, o) in enumerate(data):
        rows.append(
            Candle(
                open_time=i * 60000,
                open=o,
                high=o * 1.001,
                low=o * 0.999,
                close=close,
                volume=1.0,
                close_time=i * 60000 + 60000,
            )
        )
    return rows


def _volatile_candles(n: int = 1000) -> list[Candle]:
    rows: list[Candle] = []
    close = 100.0
    for i in range(n):
        close *= 1.0 + math.sin(i * 0.37) * 0.004 + math.cos(i * 0.11) * 0.002
        high = close * (1.001 + (i % 7) * 0.0001)
        low = close * (0.999 - (i % 5) * 0.0001)
        rows.append(
            Candle(
                open_time=i * 60_000,
                open=close,
                high=high,
                low=low,
                close=close,
                volume=1000.0 + (i % 31) * 17.0,
                close_time=i * 60_000 + 60_000,
            )
        )
    return rows


def test_make_rows_shapes() -> None:
    rows = make_rows(_fake_candles(), short_window=10, long_window=30)
    assert rows
    first = rows[0]
    assert len(first.features) == 13
    assert first.label in (0, 1)


def test_make_rows_preserves_execution_activity_fields() -> None:
    candles = _fake_candles()
    for index, candle in enumerate(candles):
        candles[index] = replace(
            candle,
            quote_volume=10_000.0 + index,
            trade_count=20 + index,
        )

    rows = make_rows(candles, short_window=10, long_window=30)

    assert rows
    source = {candle.close_time: candle for candle in candles}
    first = rows[0]
    assert first.quote_volume == pytest.approx(source[first.timestamp].quote_volume)
    assert first.trade_count == source[first.timestamp].trade_count
    assert first.trailing_quote_volume_24h_estimate > first.quote_volume
    assert first.trailing_trade_count_24h_estimate > first.trade_count
    assert first.trailing_activity_observed_ms >= 5 * 60 * 1000


def test_trailing_activity_estimate_is_causal() -> None:
    candles = [
        replace(candle, quote_volume=1_000.0 + index, trade_count=10 + index)
        for index, candle in enumerate(_fake_candles())
    ]
    original = make_rows(candles, short_window=10, long_window=30)
    changed_future = list(candles)
    pivot_timestamp = original[0].timestamp
    changed_future = [
        replace(candle, quote_volume=1_000_000_000.0, trade_count=1_000_000)
        if candle.close_time > pivot_timestamp
        else candle
        for candle in changed_future
    ]
    modified = make_rows(changed_future, short_window=10, long_window=30)

    assert modified[0].timestamp == original[0].timestamp
    assert modified[0].trailing_quote_volume_24h_estimate == pytest.approx(
        original[0].trailing_quote_volume_24h_estimate
    )
    assert (
        modified[0].trailing_trade_count_24h_estimate
        == original[0].trailing_trade_count_24h_estimate
    )


def test_make_rows_respects_enabled_feature_subset() -> None:
    selected = ("momentum_1", "rsi", "volume_ratio")
    rows = make_rows(
        _fake_candles(), short_window=10, long_window=30, enabled_features=selected
    )
    assert rows
    assert len(rows[0].features) == 3


def test_make_rows_directml_matches_cpu_when_available() -> None:
    if resolve_backend("directml").kind != "directml":
        pytest.skip("DirectML backend is not available on this host")

    candles = _fake_candles()
    cpu_rows = make_rows(candles, short_window=10, long_window=30, lookahead=3)
    gpu_rows = make_rows(
        candles,
        short_window=10,
        long_window=30,
        lookahead=3,
        compute_backend="directml",
    )
    cpu_inference = make_inference_rows(candles, short_window=10, long_window=30)
    gpu_inference = make_inference_rows(
        candles, short_window=10, long_window=30, compute_backend="directml"
    )

    assert len(gpu_rows) == len(cpu_rows)
    assert len(gpu_inference) == len(cpu_inference)
    for left, right in zip(cpu_rows, gpu_rows, strict=True):
        assert right.timestamp == left.timestamp
        assert right.label == left.label
        assert right.features == pytest.approx(left.features, abs=1e-5)
    for left, right in zip(cpu_inference, gpu_inference, strict=True):
        assert right.timestamp == left.timestamp
        assert right.label == left.label
        assert right.features == pytest.approx(left.features, abs=1e-5)


def test_make_rows_directml_matches_cpu_on_long_series_when_available() -> None:
    if resolve_backend("directml").kind != "directml":
        pytest.skip("DirectML backend is not available on this host")

    candles = _volatile_candles()
    cpu_rows = make_rows(candles, short_window=10, long_window=40, lookahead=3)
    gpu_rows = make_rows(
        candles,
        short_window=10,
        long_window=40,
        lookahead=3,
        compute_backend="directml",
    )
    cpu_inference = make_inference_rows(candles, short_window=10, long_window=40)
    gpu_inference = make_inference_rows(
        candles, short_window=10, long_window=40, compute_backend="directml"
    )

    assert len(gpu_rows) == len(cpu_rows)
    assert len(gpu_inference) == len(cpu_inference)
    for left, right in zip(cpu_rows, gpu_rows, strict=True):
        assert right.timestamp == left.timestamp
        assert right.label == left.label
        assert right.features == pytest.approx(left.features, abs=5e-5)
    assert gpu_inference[-1].features == pytest.approx(
        cpu_inference[-1].features, abs=5e-5
    )


def test_make_rows_directml_matches_cpu_for_small_windows_when_available() -> None:
    if resolve_backend("directml").kind != "directml":
        pytest.skip("DirectML backend is not available on this host")

    candles = _fake_candles()
    cpu_rows = make_rows(candles, short_window=2, long_window=5, lookahead=1)
    gpu_rows = make_rows(
        candles, short_window=2, long_window=5, lookahead=1, compute_backend="directml"
    )

    assert len(gpu_rows) == len(cpu_rows)
    assert gpu_rows[0].timestamp == cpu_rows[0].timestamp
    assert gpu_rows[0].features == pytest.approx(cpu_rows[0].features, abs=1e-5)


def test_make_rows_accelerated_path_falls_back_to_cpu(monkeypatch) -> None:
    def fail_tensor(*_args, **_kwargs):
        raise RuntimeError("accelerator unavailable in test")

    monkeypatch.setattr(features_mod, "_make_rows_tensor", fail_tensor)
    monkeypatch.setattr(
        features_mod,
        "resolve_backend",
        lambda _requested: features_mod.BackendInfo(
            "auto", "directml", "privateuseone:0", "Test DirectML", ""
        ),
    )
    cpu_rows = make_rows(_fake_candles(), short_window=10, long_window=30)
    fallback_rows = make_rows(
        _fake_candles(), short_window=10, long_window=30, compute_backend="auto"
    )

    assert fallback_rows == cpu_rows


def test_make_rows_require_accelerated_rejects_cpu_backend() -> None:
    with pytest.raises(FeatureAccelerationError, match="backend_resolved_to_cpu"):
        make_rows(
            _fake_candles(),
            short_window=10,
            long_window=30,
            compute_backend="cpu",
            require_accelerated=True,
        )


def test_make_rows_require_accelerated_rejects_tensor_failure(monkeypatch) -> None:
    def fail_tensor(*_args, **_kwargs):
        raise RuntimeError("accelerator unavailable in test")

    monkeypatch.setattr(
        features_mod,
        "resolve_backend",
        lambda requested: features_mod.BackendInfo(
            requested, "directml", "privateuseone:0", "Test DirectML", ""
        ),
    )
    monkeypatch.setattr(features_mod, "_make_rows_tensor", fail_tensor)

    with pytest.raises(FeatureAccelerationError, match="feature_generation_failed"):
        make_rows(
            _fake_candles(),
            short_window=10,
            long_window=30,
            compute_backend="directml",
            require_accelerated=True,
        )


def test_make_rows_preserves_candle_execution_bounds() -> None:
    candles = [
        replace(
            candle,
            high=candle.close * 1.01,
            low=candle.close * 0.99,
            volume=10.0 + index,
        )
        for index, candle in enumerate(_fake_candles())
    ]
    rows = make_rows(candles, short_window=10, long_window=30)
    inference_rows = make_inference_rows(candles, short_window=10, long_window=30)
    candle_by_timestamp = {candle.close_time: candle for candle in candles}

    assert rows
    assert inference_rows
    assert rows[0].volume == pytest.approx(
        candle_by_timestamp[rows[0].timestamp].volume
    )
    assert rows[0].high == pytest.approx(candle_by_timestamp[rows[0].timestamp].high)
    assert rows[0].low == pytest.approx(candle_by_timestamp[rows[0].timestamp].low)
    assert inference_rows[-1].volume == pytest.approx(
        candle_by_timestamp[inference_rows[-1].timestamp].volume
    )
    assert inference_rows[-1].high == pytest.approx(
        candle_by_timestamp[inference_rows[-1].timestamp].high
    )
    assert inference_rows[-1].low == pytest.approx(
        candle_by_timestamp[inference_rows[-1].timestamp].low
    )


def test_normalize_enabled_features_validates_input() -> None:
    assert normalize_enabled_features(["momentum_1", "rsi"]) == ("momentum_1", "rsi")
    assert normalize_enabled_features() == FEATURE_NAMES
    with pytest.raises(ValueError, match="Unknown feature"):
        normalize_enabled_features(["not-real"])
    with pytest.raises(ValueError, match="At least one feature"):
        normalize_enabled_features([])


def test_feature_utilities() -> None:
    assert _safe_div(10.0, 0.0) == 0.0
    assert math.isnan(_sma([1.0, 2.0], 3))
    assert _sma([1.0, 2.0], 2) == 1.5
    prefix = _prefix_sum([1.0, 2.0, 3.0])
    assert _window_mean(prefix, 1, 2) == 2.5
    assert math.isnan(_window_mean(prefix, 2, 1))
    assert _rolling_mean(prefix, 2, 2) == 2.5
    assert math.isnan(_rolling_mean(prefix, 0, 2))
    assert _ema([1.0, 2.0, 3.0], 3) == 2.25
    assert _rsi([1.0, 1.0], 1) == 100.0
    assert _rsi([1.0], 5) != _rsi([1.0, 2.0, 3.0], 1)


def test_make_rows_returns_empty_without_data() -> None:
    assert make_rows([], short_window=5, long_window=10) == []


def test_make_rows_filters_invalid_candles_and_stable_signature() -> None:
    candles = [
        Candle(
            open_time=0,
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1.0,
            close_time=60_000,
        ),
        Candle(
            open_time=60_000,
            open=100.0,
            high=0.0,
            low=99.0,
            close=100.0,
            volume=1.0,
            close_time=120_000,
        ),
    ]
    rows = make_rows(candles, short_window=5, long_window=10)
    assert rows == []
    assert (
        feature_signature(10, 20, 0.001)
        == "feature_version=v1|feature_count=13|feature_names=momentum_1,momentum_3,momentum_10,momentum_20,ema_spread,rsi,ema_gap,relative_atr,volatility_20,volume_ratio,trend_acceleration,gap_to_vwap,volume_trend|short_window=10|long_window=20|label_threshold=0.001"
    )


def test_make_rows_rejects_invalid_windows() -> None:
    candle = Candle(
        open_time=0,
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.0,
        volume=1.0,
        close_time=60_000,
    )
    with pytest.raises(ValueError, match="short_window"):
        make_rows([candle], short_window=0, long_window=10)
    with pytest.raises(ValueError, match="long_window"):
        make_rows([candle], short_window=20, long_window=10)


def test_make_inference_rows_rejects_invalid_windows_and_skips_missing_features(
    monkeypatch,
) -> None:
    candle = Candle(
        open_time=0,
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.0,
        volume=1.0,
        close_time=60_000,
    )
    with pytest.raises(ValueError, match="short_window"):
        make_inference_rows([candle], short_window=0, long_window=10)
    with pytest.raises(ValueError, match="long_window"):
        make_inference_rows([candle], short_window=20, long_window=10)

    monkeypatch.setattr(
        features_mod, "_build_full_features", lambda *_args, **_kwargs: None
    )
    assert make_inference_rows(_fake_candles(), short_window=10, long_window=30) == []


def test_true_range_with_non_positive_prev_close() -> None:
    candles = [
        Candle(
            open_time=0,
            open=10.0,
            high=11.0,
            low=9.0,
            close=0.0,
            volume=1.0,
            close_time=60_000,
        ),
        Candle(
            open_time=60_000,
            open=10.0,
            high=12.0,
            low=8.0,
            close=10.0,
            volume=1.0,
            close_time=120_000,
        ),
    ]
    assert _true_range(candles, 1) == 0.0


def test_feature_edge_helpers_cover_short_and_nonfinite_inputs() -> None:
    assert math.isnan(_ema([1.0], 3))
    assert _safe_features([1.0, float("nan"), float("inf"), 2.0]) == [
        1.0,
        0.0,
        0.0,
        2.0,
    ]


def test_feature_rows_discard_invalid_candles_before_deduplication() -> None:
    candles = _fake_candles()
    source = candles[60]
    invalid = [
        replace(source, open=math.nan),
        replace(source, low=source.high + 1.0),
        replace(source, open=-1.0),
        replace(source, volume=-1.0),
        replace(source, open=source.low - 1.0),
        replace(source, close=source.high + 1.0),
        replace(source, close_time=source.open_time - 1),
    ]
    clean = make_inference_rows(candles, short_window=10, long_window=30)
    mixed = make_inference_rows([*candles, *invalid], short_window=10, long_window=30)

    assert any(row.timestamp == source.close_time for row in clean)
    assert mixed == clean


def test_make_rows_sorts_input_and_applies_label_threshold() -> None:
    candles = list(reversed(_fake_candles()))
    rows_low_threshold = make_rows(
        candles, short_window=10, long_window=30, label_threshold=0.0
    )
    rows_high_threshold = make_rows(
        candles, short_window=10, long_window=30, label_threshold=0.5
    )
    assert rows_low_threshold
    assert rows_low_threshold == sorted(
        rows_low_threshold, key=lambda row: row.timestamp
    )
    assert sum(row.label for row in rows_low_threshold) >= sum(
        row.label for row in rows_high_threshold
    )


def test_make_rows_legacy_matches_default_feature_shape() -> None:
    candles = _fake_candles()
    legacy_rows = make_rows_legacy(candles, short_window=10, long_window=30)
    default_rows = make_rows(
        candles, short_window=10, long_window=30, label_threshold=0.001
    )
    assert len(legacy_rows) == len(default_rows)
    assert legacy_rows[0].features == default_rows[0].features
    assert legacy_rows[0].label == default_rows[0].label


def test_latest_features_are_stable_across_cache_depths() -> None:
    candles = _fake_candles()
    full = make_rows(candles, short_window=10, long_window=30)
    tail = make_rows(candles[-90:], short_window=10, long_window=30)

    assert full
    assert tail
    assert full[-1].timestamp == tail[-1].timestamp
    assert full[-1].features == pytest.approx(tail[-1].features)


def test_candle_type_is_shared_with_the_legacy_api_import():
    from simple_ai_trading import market_data
    from simple_ai_trading.api import Candle

    assert Candle is market_data.Candle
