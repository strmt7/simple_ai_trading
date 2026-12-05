from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from simple_ai_trading.microstructure_architecture import GrossActionScoreBatch
from simple_ai_trading.microstructure_features import (
    MICROSTRUCTURE_FEATURE_NAMES,
    MICROSTRUCTURE_FEATURE_VERSION,
    MicrostructureDataset,
)
from simple_ai_trading.microstructure_walkforward import (
    WalkForwardFitSpec,
    plan_walk_forward_day,
    recency_weighted_uniqueness,
    select_calibrated_threshold,
    simulate_action_trace,
)


DAY_MS = 86_400_000


def _dataset(days: int = 30, rows_per_day: int = 300):
    rows = days * rows_per_day
    within_day = np.arange(rows_per_day, dtype=np.int64) * 5_000
    times = np.concatenate([day * DAY_MS + within_day for day in range(days)]) + 10_000
    gross = np.resize(np.asarray([20.0, -20.0, 18.0, -18.0]), rows)
    long_net = gross - 12.0
    short_net = -gross - 12.0
    entry_mid = np.full(rows, 100.0)
    exit_mid = entry_mid * np.exp(gross / 10_000.0)
    features = np.ones(
        (rows, len(MICROSTRUCTURE_FEATURE_NAMES)),
        dtype=np.float32,
    )
    dataset = MicrostructureDataset(
        symbol="BTCUSDT",
        feature_version=MICROSTRUCTURE_FEATURE_VERSION,
        feature_names=MICROSTRUCTURE_FEATURE_NAMES,
        horizon_seconds=300,
        total_latency_ms=750,
        taker_fee_bps=5.0,
        additional_slippage_bps_per_side=1.0,
        reference_order_notional_quote=1_000.0,
        max_l1_participation=1.0,
        max_quote_age_ms=1_000,
        decision_cadence_seconds=5,
        target_mode="fixed_horizon",
        stop_loss_bps=None,
        take_profit_bps=None,
        trigger_execution_slippage_bps=None,
        path_resolution_ms=None,
        decision_time_ms=times,
        long_exit_time_ms=times + 300_750,
        short_exit_time_ms=times + 300_750,
        features=features,
        long_net_bps=long_net,
        short_net_bps=short_net,
        entry_spread_bps=np.full(rows, 2.0),
        exit_spread_bps=np.full(rows, 2.0),
        entry_quote_age_ms=np.full(rows, 10, dtype=np.int64),
        exit_quote_age_ms=np.full(rows, 10, dtype=np.int64),
        entry_bid_price=entry_mid - 0.01,
        entry_ask_price=entry_mid + 0.01,
        fixed_exit_bid_price=exit_mid - 0.01,
        fixed_exit_ask_price=exit_mid + 0.01,
        entry_bid_qty=np.full(rows, 1_000.0),
        entry_ask_qty=np.full(rows, 1_000.0),
        fixed_exit_bid_qty=np.full(rows, 1_000.0),
        fixed_exit_ask_qty=np.full(rows, 1_000.0),
        long_l1_participation=np.full(rows, 0.01),
        short_l1_participation=np.full(rows, 0.01),
        long_liquidity_eligible=np.ones(rows, dtype=bool),
        short_liquidity_eligible=np.ones(rows, dtype=bool),
        source_evidence=None,
    )
    return dataset, gross


def test_daily_plan_is_contiguous_purged_and_prior_only() -> None:
    dataset, _gross = _dataset()
    spec = WalkForwardFitSpec("rolling", 10, 2, 2, None)
    plan = plan_walk_forward_day(
        dataset,
        np.ones(dataset.rows, dtype=bool),
        evaluation_day_id=20,
        corpus_start_day_id=0,
        spec=spec,
    )

    assert plan.evidence["train_start_day_id"] == 6
    assert plan.evidence["early_stop_start_day_id"] == 16
    assert plan.evidence["calibration_start_day_id"] == 18
    assert plan.evidence["evaluation_start_day_id"] == 20
    assert np.max(dataset.long_exit_time_ms[plan.train_indexes]) < 16 * DAY_MS
    assert np.max(dataset.long_exit_time_ms[plan.early_stop_indexes]) < 18 * DAY_MS
    assert np.max(dataset.long_exit_time_ms[plan.calibration_indexes]) < 20 * DAY_MS
    assert np.min(dataset.decision_time_ms[plan.evaluation_indexes]) >= 20 * DAY_MS


def test_expanding_plan_and_recency_weights_are_causal() -> None:
    dataset, _gross = _dataset()
    spec = WalkForwardFitSpec("expanding", 0, 2, 2, 3.0)
    plan = plan_walk_forward_day(
        dataset,
        np.ones(dataset.rows, dtype=bool),
        evaluation_day_id=20,
        corpus_start_day_id=0,
        spec=spec,
    )
    indexes = plan.train_indexes
    base = np.ones(len(indexes), dtype=np.float32)
    weights = recency_weighted_uniqueness(
        dataset,
        indexes,
        base,
        half_life_days=3.0,
    )

    assert plan.evidence["train_start_day_id"] == 0
    assert np.mean(weights) == pytest.approx(1.0)
    assert weights[-1] > weights[0]
    np.testing.assert_array_equal(
        recency_weighted_uniqueness(
            dataset,
            indexes,
            base,
            half_life_days=None,
        ),
        base,
    )


def test_trace_is_non_overlapping_and_flat_by_utc_day() -> None:
    dataset, gross = _dataset(days=2, rows_per_day=100)
    endpoints = np.arange(dataset.rows, dtype=np.int64)
    score = GrossActionScoreBatch(
        endpoint_indexes=endpoints,
        side=np.where(gross > 0.0, 1, -1).astype(np.int8),
        strength=np.full(dataset.rows, 1.0),
        method="direction_magnitude",
        strength_units="confidence_weighted_basis_points",
    )
    trace = simulate_action_trace(dataset, gross, score, strength_threshold=0.5)

    assert trace.metrics.trades > 0
    assert trace.metrics.active_days == 2
    assert trace.metrics.total_net_bps > 0.0
    assert all(
        right - left >= 300_750 or right // DAY_MS != left // DAY_MS
        for left, right in zip(
            trace.timestamps_ms,
            trace.timestamps_ms[1:],
        )
    )
    assert trace.portfolio_claim is False
    assert trace.trading_authority is False


def test_threshold_selection_can_accept_or_force_abstention() -> None:
    dataset, gross = _dataset(days=2, rows_per_day=100)
    endpoints = np.arange(dataset.rows, dtype=np.int64)
    profitable = GrossActionScoreBatch(
        endpoint_indexes=endpoints,
        side=np.where(gross > 0.0, 1, -1).astype(np.int8),
        strength=np.linspace(0.1, 1.0, dataset.rows),
        method="direction_magnitude",
        strength_units="confidence_weighted_basis_points",
    )
    accepted = select_calibrated_threshold(
        dataset,
        gross,
        profitable,
        quantiles=(0.5, 0.8),
        minimum_trades=2,
        maximum_drawdown_bps=50.0,
        minimum_positive_day_ratio=0.5,
        drawdown_penalty=0.25,
    )
    rejected = select_calibrated_threshold(
        replace(
            dataset,
            long_net_bps=-np.abs(dataset.long_net_bps),
            short_net_bps=-np.abs(dataset.short_net_bps),
        ),
        gross,
        profitable,
        quantiles=(0.5, 0.8),
        minimum_trades=2,
        maximum_drawdown_bps=50.0,
        minimum_positive_day_ratio=0.5,
        drawdown_penalty=0.25,
    )

    assert accepted.accepted is True
    assert accepted.threshold is not None
    assert accepted.selected_trace.metrics.total_net_bps > 0.0
    assert rejected.accepted is False
    assert rejected.threshold is None
    assert rejected.selected_trace.metrics.trades == 0
    assert rejected.rejection_reasons == ("no_calibration_threshold_passed_risk_gates",)


def test_trace_rejects_unsorted_or_forged_scores() -> None:
    dataset, gross = _dataset(days=2, rows_per_day=100)
    score = GrossActionScoreBatch(
        endpoint_indexes=np.asarray([1, 0], dtype=np.int64),
        side=np.asarray([1, -1], dtype=np.int8),
        strength=np.ones(2),
        method="direction_magnitude",
        strength_units="confidence_weighted_basis_points",
    )
    with pytest.raises(ValueError, match="trace contract"):
        simulate_action_trace(dataset, gross, score, strength_threshold=0.5)

    forged = replace(
        score,
        endpoint_indexes=np.asarray([0, 1], dtype=np.int64),
        side=np.asarray([0, 1], dtype=np.int8),
    )
    with pytest.raises(ValueError, match="trace contract"):
        simulate_action_trace(dataset, gross, forged, strength_threshold=0.5)


@pytest.mark.parametrize(
    "values",
    [
        ("", 10, 2, 2, None),
        ("bad-window", 5, 2, 2, None),
        ("bad-stop", 10, 0, 2, None),
        ("bad-calibration", 10, 2, 0, None),
        ("bad-half-life", 10, 2, 2, 0.5),
    ],
)
def test_walk_forward_spec_rejects_invalid_contract(values) -> None:
    with pytest.raises(ValueError, match="walk-forward"):
        WalkForwardFitSpec(*values)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("candidate_id", None),
        ("candidate_id", 1),
        ("training_window_days", 10.5),
        ("training_window_days", True),
        ("training_window_days", 36601),
        ("training_window_days", "10"),
        ("early_stop_days", 2.5),
        ("early_stop_days", True),
        ("calibration_days", np.int64(2)),
        ("calibration_days", "2"),
        ("recency_half_life_days", True),
        ("recency_half_life_days", "3"),
        ("recency_half_life_days", float("inf")),
        ("recency_half_life_days", 10**400),
        ("recency_half_life_days", 0.5),
    ],
)
def test_walkforward_fit_spec_requires_native_calendar_and_real_half_life(field, value):
    from dataclasses import replace

    with pytest.raises(ValueError, match="walk-forward"):
        replace(WalkForwardFitSpec("rolling", 10, 2, 2, None), **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evaluation_day_id", 20.5),
        ("evaluation_day_id", "20"),
        ("evaluation_day_id", True),
        ("evaluation_day_id", 2**63),
        ("evaluation_day_id", int(np.iinfo(np.int64).max) // DAY_MS),
        ("corpus_start_day_id", -1),
        ("corpus_start_day_id", False),
        ("minimum_rows", 32.9),
        ("minimum_rows", True),
        ("minimum_rows", "32"),
        ("minimum_rows", 31),
        ("spec", None),
    ],
)
def test_walkforward_plan_rejects_coerced_or_unrepresentable_day_contract(field, value):
    dataset, _ = _dataset()
    args = {
        "evaluation_day_id": 20,
        "corpus_start_day_id": 0,
        "spec": WalkForwardFitSpec("rolling", 10, 2, 2, None),
        "minimum_rows": 32,
    }
    with pytest.raises(ValueError, match="walk-forward"):
        plan_walk_forward_day(
            dataset, np.ones(dataset.rows, dtype=bool), **(args | {field: value})
        )


@pytest.mark.parametrize("kind", [int, float, str, object])
def test_walkforward_event_mask_is_actual_boolean_array(kind):
    dataset, _ = _dataset()
    with pytest.raises(ValueError, match="event mask"):
        plan_walk_forward_day(
            dataset,
            np.ones(dataset.rows, dtype=kind),
            evaluation_day_id=20,
            corpus_start_day_id=0,
            spec=WalkForwardFitSpec("rolling", 10, 2, 2, None),
            minimum_rows=32,
        )


def test_walkforward_role_slices_match_exact_original_masks():
    dataset, _ = _dataset()
    mask = np.arange(dataset.rows) % 3 != 0
    plan = plan_walk_forward_day(
        dataset,
        mask,
        evaluation_day_id=20,
        corpus_start_day_id=0,
        spec=WalkForwardFitSpec("rolling", 10, 2, 2, None),
        minimum_rows=32,
    )
    for field, start, end in (
        ("train_indexes", 6, 16),
        ("early_stop_indexes", 16, 18),
        ("calibration_indexes", 18, 20),
        ("evaluation_indexes", 20, 21),
    ):
        expected = np.flatnonzero(
            mask
            & (dataset.decision_time_ms >= start * DAY_MS)
            & (dataset.decision_time_ms < end * DAY_MS)
            & (dataset.long_exit_time_ms < end * DAY_MS)
            & (dataset.short_exit_time_ms < end * DAY_MS)
        )
        np.testing.assert_array_equal(getattr(plan, field), expected)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("indexes", np.array([0.0, 1.0, 2.0])),
        ("indexes", np.array([0, 2, 1], dtype=np.uint64)),
        ("indexes", np.array([-1, 0, 1])),
        ("indexes", np.array([0, 1, 2**63], dtype=np.uint64)),
        ("indexes", np.array([0, 0, 1])),
        ("indexes", np.array([], dtype=np.int64)),
        ("uniqueness", np.array([True, True, True])),
        ("uniqueness", np.array(["1", "1", "1"])),
        ("uniqueness", np.array([1, 1, 1], dtype=object)),
        ("uniqueness", np.array([1, 0, 1])),
        ("uniqueness", np.array([1, 2, np.inf])),
        ("uniqueness", np.array([1, 2])),
        ("half_life_days", True),
        ("half_life_days", "3"),
        ("half_life_days", 0.5),
        ("half_life_days", np.inf),
        ("half_life_days", 10**400),
    ],
)
def test_recency_weights_require_exact_indexes_and_real_positive_weights(field, value):
    dataset, _ = _dataset()
    kwargs = {
        "indexes": np.array([0, 1, 2], dtype=np.int64),
        "uniqueness": np.ones(3),
        "half_life_days": 3.0,
    }
    with pytest.raises(ValueError, match="walk-forward"):
        recency_weighted_uniqueness(dataset, **(kwargs | {field: value}))


def test_recency_weights_reject_invalid_source_clock_vectors_and_underflow():
    dataset, _ = _dataset()
    indexes = np.array([0, 1, 2], dtype=np.int64)
    with pytest.raises(ValueError, match="uniqueness weights"):
        recency_weighted_uniqueness(
            replace(dataset, decision_time_ms=dataset.decision_time_ms.astype(float)),
            indexes,
            np.ones(3),
            half_life_days=3.0,
        )
    extreme = dataset.decision_time_ms.copy()
    extreme[1:] += 10_000 * DAY_MS
    with pytest.raises(ValueError, match="recency weights are not representable"):
        recency_weighted_uniqueness(
            replace(dataset, decision_time_ms=extreme),
            indexes,
            np.ones(3),
            half_life_days=1.0,
        )
    with pytest.raises(ValueError, match="normalized weights are not representable"):
        recency_weighted_uniqueness(
            dataset, indexes, np.array([1e-150, 1.0, 1.0]), half_life_days=None
        )


def test_recency_weights_preserve_valid_integer_width_and_normalize_large_finite_baseline():
    dataset, _ = _dataset()
    indexes = np.array([0, 1, 2], dtype=np.int64)
    weights = recency_weighted_uniqueness(
        dataset, indexes, np.array([1.0, 2.0, 3.0]), half_life_days=3.0
    )
    np.testing.assert_array_equal(
        weights,
        recency_weighted_uniqueness(
            dataset,
            indexes.astype(np.uint16),
            np.array([1.0, 2.0, 3.0]),
            half_life_days=np.float32(3.0),
        ),
    )
    np.testing.assert_array_equal(
        recency_weighted_uniqueness(
            dataset, indexes, np.full(3, 1e308), half_life_days=None
        ),
        np.ones(3, dtype=np.float32),
    )


def _score_admission_fixture():
    dataset, gross = _dataset(days=2, rows_per_day=100)
    score = GrossActionScoreBatch(
        np.array([0, 1, 2], dtype=np.int64),
        np.array([1, -1, 1], dtype=np.int8),
        np.array([1.0, 2.0, 3.0]),
        "mean",
        "basis_points",
    )
    controls = {
        "quantiles": (0.5, 0.8),
        "minimum_trades": 1,
        "maximum_drawdown_bps": 50.0,
        "minimum_positive_day_ratio": 0.5,
        "drawdown_penalty": 0.25,
    }
    return dataset, gross, score, controls


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("endpoint_indexes", np.array([0.0, 1.0, 2.0])),
        ("endpoint_indexes", np.array([], dtype=np.int64)),
        ("endpoint_indexes", np.array([0, 1, 2**63], dtype=np.uint64)),
        ("endpoint_indexes", np.array([0, 1, 200])),
        ("side", np.array([1.0, -1.0, 1.0])),
        ("side", np.array([True, True, True])),
        ("side", np.array([1, 255, 1], dtype=np.uint16)),
        ("side", np.array([1, 257, 1], dtype=np.uint16)),
        ("side", [1, -1, 1]),
        ("strength", np.array([1, 2, 3], dtype=object)),
        ("strength", np.array([True, True, True])),
        ("strength", np.array([1.0, np.nan, 3.0])),
        ("strength", np.array([1.0, -2.0, 3.0])),
        ("strength", np.array([1.0, 0.0, 3.0])),
        ("strength", np.array([1.0, 2.0])),
        ("method", "invented"),
        ("strength_units", "probability_margin"),
    ],
)
def test_trace_and_calibration_share_exact_score_admission(field, value):
    dataset, gross, score, controls = _score_admission_fixture()
    malformed = replace(score, **{field: value})
    with pytest.raises(ValueError, match="walk-forward action trace contract"):
        simulate_action_trace(dataset, gross, malformed, strength_threshold=0.5)
    with pytest.raises(ValueError, match="walk-forward threshold score contract"):
        select_calibrated_threshold(dataset, gross, malformed, **controls)


@pytest.mark.parametrize("kind", ["str", "bool", "nan", "shape"])
def test_trace_and_calibration_require_finite_real_gross_labels(kind):
    dataset, gross, score, controls = _score_admission_fixture()
    invalid = {
        "str": gross.astype(str),
        "bool": gross.astype(bool),
        "nan": np.full(dataset.rows, np.nan),
        "shape": gross[:-1],
    }[kind]
    with pytest.raises(ValueError, match="walk-forward action trace contract"):
        simulate_action_trace(dataset, invalid, score, strength_threshold=0.5)
    with pytest.raises(ValueError, match="walk-forward threshold score contract"):
        select_calibrated_threshold(dataset, invalid, score, **controls)


@pytest.mark.parametrize("threshold", [True, "0.5", -1, np.inf, 10**400])
def test_trace_requires_actual_finite_nonnegative_threshold(threshold):
    dataset, gross, score, _ = _score_admission_fixture()
    with pytest.raises(ValueError, match="walk-forward action trace contract"):
        simulate_action_trace(dataset, gross, score, strength_threshold=threshold)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("quantiles", "0.5"),
        ("quantiles", {0.5}),
        ("quantiles", np.array(0.5)),
        ("quantiles", ("0.5",)),
        ("quantiles", (True,)),
        ("quantiles", (np.nan,)),
        ("quantiles", ()),
        ("quantiles", (0.5, 0.5)),
        ("quantiles", (0.0,)),
        ("quantiles", (1.0,)),
        ("minimum_trades", 0),
        ("minimum_trades", True),
        ("minimum_trades", 1.5),
        ("minimum_trades", "1"),
        ("maximum_drawdown_bps", True),
        ("maximum_drawdown_bps", "50"),
        ("maximum_drawdown_bps", 0),
        ("minimum_positive_day_ratio", True),
        ("minimum_positive_day_ratio", 1.5),
        ("minimum_positive_day_ratio", np.nan),
        ("drawdown_penalty", True),
        ("drawdown_penalty", -0.1),
        ("drawdown_penalty", np.inf),
    ],
)
def test_calibration_validates_controls_even_for_inactive_scores(name, bad):
    dataset, gross, score, controls = _score_admission_fixture()
    inactive = replace(score, side=np.zeros(3, dtype=np.int8), strength=np.zeros(3))
    for candidate in (score, inactive):
        with pytest.raises(ValueError, match="walk-forward threshold policy"):
            select_calibrated_threshold(
                dataset, gross, candidate, **(controls | {name: bad})
            )


def test_trace_and_calibration_preserve_valid_widths_and_inactive_reason():
    dataset, gross, score, controls = _score_admission_fixture()
    widened = replace(
        score,
        endpoint_indexes=score.endpoint_indexes.astype(np.uint16),
        side=score.side.astype(np.int64),
        strength=score.strength.astype(np.float32),
    )
    assert simulate_action_trace(dataset, gross, score, strength_threshold=0.5) == (
        simulate_action_trace(
            dataset, gross.astype(np.int64), widened, strength_threshold=np.float32(0.5)
        )
    )
    assert select_calibrated_threshold(dataset, gross, score, **controls) == (
        select_calibrated_threshold(
            dataset,
            gross,
            widened,
            **(controls | {"quantiles": np.array(controls["quantiles"])}),
        )
    )
    inactive = replace(score, side=np.zeros(3, dtype=np.int8), strength=np.zeros(3))
    result = select_calibrated_threshold(dataset, gross, inactive, **controls)
    assert not result.accepted
    assert result.rejection_reasons == ("calibration_has_no_active_scores",)
    invalid = replace(dataset, decision_time_ms=dataset.decision_time_ms.astype(float))
    with pytest.raises(ValueError):
        select_calibrated_threshold(invalid, gross, inactive, **controls)


def test_threshold_calibration_reuses_prepared_source_and_matches_individual_traces(
    monkeypatch,
):
    from simple_ai_trading import microstructure_walkforward as walkforward

    dataset, gross = _dataset(days=4, rows_per_day=120)
    endpoints = np.arange(0, dataset.rows, 2, dtype=np.int64)
    side = np.where(gross[endpoints] > 0.0, 1, -1).astype(np.int8)
    side[1::5] = -1
    side[::7] = 0
    strength = np.where(side != 0, np.resize([0.4, 0.8, 1.2, 1.6, 2.0], len(side)), 0.0)
    score = GrossActionScoreBatch(endpoints, side, strength, "mean", "basis_points")
    requested = (0.2, 0.4, 0.6, 0.8)
    controls = {
        "quantiles": requested,
        "minimum_trades": 1,
        "maximum_drawdown_bps": 500.0,
        "minimum_positive_day_ratio": 0.0,
        "drawdown_penalty": 0.25,
    }
    original = walkforward.validate_microstructure_dataset
    validated = []

    def count_validation(source):
        validated.append(source.rows)
        return original(source)

    monkeypatch.setattr(
        walkforward, "validate_microstructure_dataset", count_validation
    )
    result = select_calibrated_threshold(dataset, gross, score, **controls)
    assert validated == [dataset.rows]
    assert len(result.candidates) == len(requested)
    for candidate in result.candidates:
        individual = simulate_action_trace(
            dataset, gross, score, strength_threshold=candidate["threshold"]
        )
        assert individual.asdict()["metrics"] == candidate["metrics"]
        expected_indexes = tuple(
            int(np.searchsorted(dataset.decision_time_ms, timestamp))
            for timestamp in individual.timestamps_ms
        )
        assert individual.source_endpoint_indexes == expected_indexes
        assert individual.gross_bps == tuple(
            float(gross[index]) * side
            for index, side in zip(expected_indexes, individual.sides, strict=True)
        )
    assert result.accepted
    assert result.selected_trace == simulate_action_trace(
        dataset, gross, score, strength_threshold=result.threshold
    )
    empty = simulate_action_trace(dataset, gross, score, strength_threshold=3.0)
    assert empty.metrics.trades == 0
    assert empty.source_endpoint_indexes == empty.gross_bps == ()
