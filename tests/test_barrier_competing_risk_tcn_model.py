from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from simple_ai_trading.barrier_competing_risk_analysis import (
    replay_fixed_trades,
    select_fixed_policy_trades,
)
from simple_ai_trading.barrier_competing_risk_tcn_model import (
    EVENT_CLASSES,
    EventTemperatureCalibration,
    _event_log_loss_numpy,
    BarrierCompetingRiskForecastBundle,
    barrier_event_classes,
    barrier_risk_targets,
    cpu_barrier_competing_risk_preflight,
    fit_barrier_feature_scaler,
    fit_barrier_target_baselines,
    fit_event_temperature,
)
from simple_ai_trading.barrier_payoff_data import (
    STOP_EVENT,
    TAKE_PROFIT_EVENT,
    TIMEOUT_EVENT,
    BarrierPayoffDataset,
    BarrierSpecification,
)
from simple_ai_trading.cross_asset_cost_data import SYMBOLS
from simple_ai_trading.minute_logistic_mixture_tcn_model import (
    FEATURE_COUNT,
    MinuteTemporalDataset,
    RobustFeatureScaler,
    fit_robust_feature_scaler,
)


def _barrier_dataset(timestamps: int = EVENT_CLASSES) -> BarrierPayoffDataset:
    shape = (timestamps, len(SYMBOLS), 2)
    event_code = np.empty(shape, dtype=np.int8)
    event_minute = np.empty(shape, dtype=np.int16)
    base_codes = np.concatenate(
        (
            np.full(60, STOP_EVENT, dtype=np.int8),
            np.full(60, TAKE_PROFIT_EVENT, dtype=np.int8),
            np.asarray([TIMEOUT_EVENT], dtype=np.int8),
        )
    )
    base_minutes = np.concatenate(
        (
            np.arange(1, 61, dtype=np.int16),
            np.arange(1, 61, dtype=np.int16),
            np.asarray([60], dtype=np.int16),
        )
    )
    for symbol_index in range(len(SYMBOLS)):
        for side_index in range(2):
            event_code[:, symbol_index, side_index] = np.resize(base_codes, timestamps)
            event_minute[:, symbol_index, side_index] = np.resize(
                base_minutes, timestamps
            )
    stop = np.full((timestamps, len(SYMBOLS)), 50.0, dtype=np.float32)
    take = np.full_like(stop, 100.0)
    net = np.empty(shape, dtype=np.float32)
    net[event_code == STOP_EVENT] = -62.0
    net[event_code == TAKE_PROFIT_EVENT] = 88.0
    net[event_code == TIMEOUT_EVENT] = 13.0
    for symbol_index in (0, 2):
        timeout = event_code[:, symbol_index] == TIMEOUT_EVENT
        net[:, symbol_index][timeout] = -13.0
    roles = {
        "training": np.ones(timestamps, dtype=bool),
        "early_stop": np.zeros(timestamps, dtype=bool),
        "calibration": np.zeros(timestamps, dtype=bool),
        "viability": np.ones(timestamps, dtype=bool),
    }
    return BarrierPayoffDataset(
        timestamps_ms=np.arange(timestamps, dtype=np.int64) * 300_000,
        stop_bps=stop,
        take_profit_bps=take,
        event_code=event_code,
        event_minute=event_minute,
        price_return_bps=net + 12.0,
        funding_cash_flow_bps=np.zeros(shape, dtype=np.float32),
        net_payoff_bps=net,
        gap_through_slippage_bps=np.zeros(shape, dtype=np.float32),
        ambiguous_stop_first=np.zeros(shape, dtype=bool),
        role_masks=roles,
        specification=BarrierSpecification(
            horizon_minutes=60,
            stop_volatility_multiple=1.0,
            take_profit_to_stop_ratio=2.0,
            minimum_stop_bps=24.0,
            maximum_stop_bps=80.0,
            round_trip_execution_charge_bps=12.0,
        ),
        dataset_sha256="a" * 64,
    )


def _temporal(timestamps: int) -> MinuteTemporalDataset:
    return MinuteTemporalDataset(
        feature_names=tuple(f"feature-{index}" for index in range(FEATURE_COUNT)),
        timestamps_ms=np.arange(timestamps, dtype=np.int64) * 300_000,
        features=np.zeros((timestamps, len(SYMBOLS), FEATURE_COUNT), dtype=np.float32),
        signed_target_bps=np.zeros((timestamps, len(SYMBOLS), 4), dtype=np.float32),
        role_masks={},
        feature_stream_sha256="b" * 64,
        target_stream_sha256="c" * 64,
        dataset_sha256="d" * 64,
        source_evidence={},
    )


def test_exact_event_classes_and_training_residual_baselines() -> None:
    dataset = _barrier_dataset()
    classes = barrier_event_classes(dataset)
    targets = barrier_risk_targets(dataset)
    baselines = fit_barrier_target_baselines(dataset, classes, targets)

    assert classes[:, 0, 0].tolist() == list(range(EVENT_CLASSES))
    assert np.allclose(baselines.stop_residual_mean_risk_units, 0.0)
    assert np.allclose(baselines.take_residual_mean_risk_units, 0.0)
    assert np.allclose(baselines.event_class_probability, 1.0 / EVENT_CLASSES)
    assert targets[0, 0, 0] == pytest.approx(-1.24)
    assert targets[60, 0, 0] == pytest.approx(1.76)


def test_event_temperature_is_bounded_and_nonworsening() -> None:
    labels = np.arange(EVENT_CLASSES, dtype=np.int64)
    logits = np.zeros((EVENT_CLASSES, EVENT_CLASSES), dtype=np.float64)
    logits[np.arange(EVENT_CLASSES), labels] = 3.0

    calibration = fit_event_temperature(logits, labels)

    assert 0.5 <= calibration.temperature <= 3.0
    assert (
        calibration.multinomial_log_loss_after
        <= calibration.multinomial_log_loss_before
    )


def test_cpu_preflight_updates_all_financial_heads_without_warnings() -> None:
    _, report = cpu_barrier_competing_risk_preflight()

    assert report["cpu_fallback_warnings"] == 0
    assert [item["candidate_id"] for item in report["candidates"]] == [
        "direct_barrier_mean_tcn",
        "competing_risk_barrier_tcn",
    ]
    for candidate in report["candidates"]:
        assert min(candidate["parameter_changes"].values()) > 0.0


def test_fixed_policy_does_not_overlap_a_still_open_symbol_position() -> None:
    timestamps = 4
    barrier = _barrier_dataset(timestamps)
    barrier.event_code[:, 0, 1] = TIMEOUT_EVENT
    barrier.event_minute[:, 0, 1] = 60
    temporal = _temporal(timestamps)
    classes = barrier_event_classes(_barrier_dataset())
    full = _barrier_dataset()
    baselines = fit_barrier_target_baselines(full, classes, barrier_risk_targets(full))
    actions = np.full((3, timestamps, len(SYMBOLS), 2), -1.0, dtype=np.float32)
    actions[:, :, 0, 1] = 5.0
    bundle = BarrierCompetingRiskForecastBundle(
        candidate_id="direct_barrier_mean_tcn",
        global_indices=np.arange(timestamps, dtype=np.int64),
        seed_event_true_probabilities=np.ones_like(actions),
        seed_event_probability_square_sums=np.ones_like(actions),
        seed_event_group_probabilities=np.zeros(
            (3, timestamps, len(SYMBOLS), 2, 3), dtype=np.float32
        ),
        seed_event_expected_minutes=np.full_like(actions, 60.0),
        seed_timeout_profit_probabilities=np.full_like(actions, 0.5),
        seed_timeout_mean_risk_units=np.zeros_like(actions),
        seed_action_values_bps=actions,
        artifacts=(),
        feature_scaler=RobustFeatureScaler(
            median=np.zeros(FEATURE_COUNT), scaled_iqr=np.ones(FEATURE_COUNT)
        ),
        target_baselines=baselines,
        backend_kind="cpu",
        backend_device="cpu",
        training_history=(),
    )

    trades = select_fixed_policy_trades(bundle, temporal, barrier)
    replay = replay_fixed_trades(trades, temporal, barrier, candidate_index=0)

    assert len(trades) == 1
    assert trades[0]["symbol"] == "BTCUSDT"
    assert replay["scenarios"]["base"]["closed_trades"] == 1
    assert replay["scenarios"]["stress"]["mean_net_payoff_bps"] == pytest.approx(
        float(trades[0]["base_net_payoff_bps"]) - 4.0
    )


def test_barrier_feature_scaler_matches_shared_training_formula() -> None:
    barrier = _barrier_dataset(8)
    temporal = _temporal(8)
    rng = np.random.default_rng(50)
    temporal.features[:] = rng.normal(size=temporal.features.shape)
    training = np.arange(8) < 5
    barrier = replace(barrier, role_masks={"training": training})
    temporal = replace(temporal, role_masks={"training": training})
    # Other chronological rows must not affect fitted statistics.
    temporal.features[~training] = np.nan
    fitted = fit_barrier_feature_scaler(temporal, barrier)
    shared = fit_robust_feature_scaler(temporal)
    selected = temporal.features[training].reshape(-1, FEATURE_COUNT)
    quartiles = np.quantile(selected, (0.25, 0.5, 0.75), axis=0)
    np.testing.assert_array_equal(fitted.median, quartiles[1])
    np.testing.assert_array_equal(
        fitted.scaled_iqr, np.maximum((quartiles[2] - quartiles[0]) / 1.349, 1e-6)
    )
    np.testing.assert_array_equal(fitted.median, shared.median)
    np.testing.assert_array_equal(fitted.scaled_iqr, shared.scaled_iqr)


def test_barrier_feature_scaler_requires_actual_aligned_training_mask() -> None:
    temporal = _temporal(8)
    barrier = _barrier_dataset(8)
    for mask in (
        np.ones(8, dtype=np.int64),
        np.zeros(8, dtype=bool),
        np.ones(7, dtype=bool),
        np.ma.array(np.ones(8, dtype=bool), mask=np.ones(8, dtype=bool)),
    ):
        with pytest.raises(ValueError, match="Round 50 training scaler evidence"):
            fit_barrier_feature_scaler(
                temporal, replace(barrier, role_masks={"training": mask})
            )
    temporal.features[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Round 50 training scaler evidence"):
        fit_barrier_feature_scaler(temporal, barrier)


def test_barrier_feature_scaler_rejects_unrepresentable_fitted_range() -> None:
    temporal = _temporal(8)
    features = np.full(temporal.features.shape, -1e308, dtype=np.float64)
    features[4:] = 1e308
    temporal = replace(temporal, features=features)
    with pytest.raises(ValueError, match="Round 50 feature scaler is nonfinite"):
        fit_barrier_feature_scaler(temporal, _barrier_dataset(8))


def test_barrier_event_classes_preserve_exact_native_clock_and_code() -> None:
    dataset = _barrier_dataset()
    expected = barrier_event_classes(dataset)
    for dtype in (np.int8, np.int16, np.uint8, np.uint64):
        admitted = replace(dataset, event_minute=dataset.event_minute.astype(dtype))
        np.testing.assert_array_equal(barrier_event_classes(admitted), expected)
    for invalid in (
        dataset.event_minute.astype(float) + 0.5,
        dataset.event_minute.astype(bool),
        dataset.event_minute[..., :1],
        np.ma.array(
            dataset.event_minute, mask=np.ones_like(dataset.event_minute, dtype=bool)
        ),
    ):
        with pytest.raises(ValueError, match="event tensors"):
            barrier_event_classes(replace(dataset, event_minute=invalid))
    with pytest.raises(ValueError, match="event tensors"):
        barrier_event_classes(
            replace(dataset, event_code=dataset.event_code.astype(float))
        )
    bad_clock = dataset.event_minute.copy()
    bad_clock[0, 0, 0] = 0
    with pytest.raises(ValueError, match="outside the horizon"):
        barrier_event_classes(replace(dataset, event_minute=bad_clock))
    bad_code = dataset.event_code.copy()
    bad_code[0, 0, 0] = 99
    with pytest.raises(ValueError, match="event code"):
        barrier_event_classes(replace(dataset, event_code=bad_code))
    bad_clock = dataset.event_minute.copy()
    bad_clock[-1, 0, 0] = 59
    with pytest.raises(ValueError, match="timeout"):
        barrier_event_classes(replace(dataset, event_minute=bad_clock))


def test_barrier_risk_targets_require_exact_shapes_and_finite_positive_stops() -> None:
    dataset = _barrier_dataset()
    np.testing.assert_array_equal(
        barrier_risk_targets(dataset),
        (
            dataset.net_payoff_bps.astype(np.float64)
            / dataset.stop_bps.astype(np.float64)[..., None]
        ).astype(np.float32),
    )
    for invalid in (
        dataset.stop_bps[..., :1],
        dataset.stop_bps.astype(bool),
        np.ma.array(dataset.stop_bps, mask=np.ones_like(dataset.stop_bps, dtype=bool)),
    ):
        with pytest.raises(ValueError, match="dimensions or types"):
            barrier_risk_targets(replace(dataset, stop_bps=invalid))
    for value in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="stop distances"):
            barrier_risk_targets(
                replace(dataset, stop_bps=np.full_like(dataset.stop_bps, value))
            )
    for value in (np.nan, np.inf, 1e100):
        with pytest.raises(ValueError, match="risk-unit targets are nonfinite"):
            barrier_risk_targets(
                replace(
                    dataset, net_payoff_bps=np.full(dataset.net_payoff_bps.shape, value)
                )
            )


def test_event_temperature_requires_exact_class_and_calibration_evidence() -> None:
    logits = np.zeros((3, EVENT_CLASSES), dtype=np.float32)
    labels = np.arange(3, dtype=np.int64)
    calibration = fit_event_temperature(logits, labels)
    assert (
        calibration.multinomial_log_loss_before
        == calibration.multinomial_log_loss_after
    )
    for bad_logits, bad_labels in (
        (logits.tolist(), labels),
        (logits.astype(bool), labels),
        (logits, labels.astype(float)),
        (logits, labels.astype(bool)),
        (logits, np.ma.array(labels, mask=np.ones(3, dtype=bool))),
        (logits[:, :3], labels),
        (logits[:0], labels[:0]),
        (np.full_like(logits, np.inf), labels),
        (logits, np.full(3, EVENT_CLASSES, dtype=np.int64)),
    ):
        with pytest.raises(ValueError, match="event calibration"):
            fit_event_temperature(bad_logits, bad_labels)
    for values in (
        (True, 1.0, 1.0),
        (0.4, 1.0, 1.0),
        (1.0, np.nan, 1.0),
        (1.0, 1.0, np.inf),
        (1.0, 1.0, 1.1),
    ):
        with pytest.raises(ValueError, match="temperature evidence"):
            EventTemperatureCalibration(*values)


def test_event_temperature_preserves_finite_extreme_equal_logits() -> None:
    logits = np.full((3, EVENT_CLASSES), 1e308, dtype=np.float64)
    labels = np.arange(3, dtype=np.int64)
    expected = np.log(EVENT_CLASSES)
    assert _event_log_loss_numpy(logits, labels, 0.5) == pytest.approx(expected)
    logits[:] = -1e308
    assert _event_log_loss_numpy(logits, labels, 0.5) == pytest.approx(expected)
    calibration = fit_event_temperature(logits, labels)
    assert calibration.multinomial_log_loss_after == pytest.approx(expected)
    logits32 = np.full((3, EVENT_CLASSES), np.finfo(np.float32).max, dtype=np.float32)
    assert _event_log_loss_numpy(logits32, labels, 0.5) == pytest.approx(expected)


def test_event_temperature_qualifies_optimizer_result_and_reverts_worsening(
    monkeypatch,
) -> None:
    import simple_ai_trading.barrier_competing_risk_tcn_model as model

    logits = np.zeros((3, EVENT_CLASSES), dtype=np.float64)
    labels = np.arange(3, dtype=np.int64)
    logits[np.arange(3), labels] = 3.0
    monkeypatch.setattr(
        model, "minimize_scalar", lambda *a, **kw: SimpleNamespace(success=True, x=4.0)
    )
    with pytest.raises(RuntimeError, match="calibration failed"):
        fit_event_temperature(logits, labels)
    monkeypatch.setattr(
        model, "minimize_scalar", lambda *a, **kw: SimpleNamespace(success=True, x=3.0)
    )
    result = fit_event_temperature(logits, labels)
    assert result.temperature == 1.0
    assert result.multinomial_log_loss_before == result.multinomial_log_loss_after


def _owned_barrier_event(
    barrier: BarrierPayoffDataset, row: int = 0
) -> dict[str, object]:
    decision = int(barrier.timestamps_ms[row])
    event_code = int(barrier.event_code[row, 0, 1])
    holding = int(barrier.event_minute[row, 0, 1])
    base = float(barrier.net_payoff_bps[row, 0, 1])
    return {
        "trade_id": f"direct_barrier_mean_tcn:BTCUSDT:{decision}:1",
        "candidate_id": "direct_barrier_mean_tcn",
        "symbol": "BTCUSDT",
        "symbol_index": 0,
        "decision_index": row,
        "decision_time_ms": decision,
        "entry_time_ms": decision + 60_000,
        "exit_time_ms": decision + (holding + 1) * 60_000,
        "side": 1,
        "side_name": "long",
        "event_code": event_code,
        "event_name": ("stop_loss", "timeout", "take_profit")[event_code],
        "holding_minutes": holding,
        "stop_bps": float(barrier.stop_bps[row, 0]),
        "take_profit_bps": float(barrier.take_profit_bps[row, 0]),
        "worst_seed_expected_payoff_bps": 1.0,
        "mean_seed_expected_payoff_bps": 2.0,
        "base_net_payoff_bps": base,
        "stress_net_payoff_bps": base - 4.0,
    }


def test_barrier_replay_binds_event_and_payoff_to_original_source() -> None:
    barrier = _barrier_dataset(4)
    temporal = _temporal(4)
    trade = _owned_barrier_event(barrier)
    assert replay_fixed_trades([trade], temporal, barrier, candidate_index=0)[
        "trades"
    ] == [trade]
    for changes, reason in (
        ({"candidate_id": "other"}, "ownership"),
        ({"side": True}, "ownership"),
        ({"decision_index": 4}, "ownership"),
        ({"symbol": "ETHUSDT"}, "ownership"),
        ({"trade_id": "other"}, "clock, event or overlap"),
        ({"exit_time_ms": 3 * 60_000}, "clock, event or overlap"),
        ({"event_name": "timeout"}, "clock, event or overlap"),
        ({"base_net_payoff_bps": 88.0}, "payoff source"),
        ({"stress_net_payoff_bps": 88.0}, "payoff source"),
        ({"stop_bps": 51.0}, "payoff source"),
    ):
        with pytest.raises(RuntimeError, match=reason):
            replay_fixed_trades([trade | changes], temporal, barrier, candidate_index=0)
    with pytest.raises(RuntimeError, match="ownership"):
        replay_fixed_trades([trade, trade], temporal, barrier, candidate_index=0)
    with pytest.raises(RuntimeError, match="ownership"):
        replay_fixed_trades([None], temporal, barrier, candidate_index=0)


def test_barrier_replay_requires_qualified_source_grid_and_candidate() -> None:
    barrier = _barrier_dataset(4)
    temporal = _temporal(4)
    with pytest.raises(ValueError, match="candidate index"):
        replay_fixed_trades([], temporal, barrier, candidate_index=True)
    with pytest.raises(ValueError, match="ordered sequence"):
        replay_fixed_trades(iter(()), temporal, barrier, candidate_index=0)
    with pytest.raises(ValueError, match="source evidence"):
        replay_fixed_trades(
            [],
            replace(temporal, timestamps_ms=temporal.timestamps_ms + 1),
            barrier,
            candidate_index=0,
        )
    with pytest.raises(ValueError, match="source evidence"):
        replay_fixed_trades(
            [],
            temporal,
            replace(barrier, stop_bps=barrier.stop_bps[..., :1]),
            candidate_index=0,
        )
    with pytest.raises(ValueError, match="no evaluation timeline"):
        replay_fixed_trades(
            [],
            temporal,
            replace(barrier, role_masks={"viability": np.zeros(4, dtype=bool)}),
            candidate_index=0,
        )
    with pytest.raises(ValueError, match="cost or horizon"):
        replay_fixed_trades(
            [],
            temporal,
            replace(
                barrier,
                specification=replace(
                    barrier.specification, round_trip_execution_charge_bps=20.0
                ),
            ),
            candidate_index=0,
        )


def test_barrier_replay_books_valid_exit_after_last_viability_date() -> None:
    barrier = _barrier_dataset(4)
    temporal = _temporal(4)
    shift = 23 * 60 * 60 * 1000
    barrier = replace(barrier, timestamps_ms=barrier.timestamps_ms + shift)
    temporal = replace(temporal, timestamps_ms=temporal.timestamps_ms + shift)
    barrier.event_code[0, 0, 1] = TIMEOUT_EVENT
    barrier.event_minute[0, 0, 1] = 60
    trade = _owned_barrier_event(barrier)
    result = replay_fixed_trades([trade], temporal, barrier, candidate_index=0)
    base = result["scenarios"]["base"]
    assert [row["date"] for row in base["daily"]] == ["1970-01-01", "1970-01-02"]
    assert base["daily"][0]["return_fraction"] == 0.0
    assert base["daily"][1]["return_fraction"] == pytest.approx(
        trade["base_net_payoff_bps"] / 30_000.0
    )
