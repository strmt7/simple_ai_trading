"""Tests for causal gross-return architecture research."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import sys

import numpy as np
import pytest

import simple_ai_trading.microstructure_architecture as architecture
from simple_ai_trading.compute import BackendInfo
from simple_ai_trading.microstructure_architecture import (
    GROSS_TARGET_MODE,
    GrossArchitectureSpec,
    GrossPredictionBatch,
    average_label_uniqueness,
    causal_cusum_event_mask,
    derive_gross_action_scores,
    evaluate_gross_action_scores,
    evaluate_gross_forecast,
    gross_midpoint_log_returns_bps,
    predict_lightgbm_gross_model,
    predict_torch_gross_model,
    train_lightgbm_gross_baseline,
    train_torch_gross_model,
    valid_sequence_endpoints,
)
from simple_ai_trading.microstructure_features import (
    MICROSTRUCTURE_FEATURE_NAMES,
    MICROSTRUCTURE_FEATURE_VERSION,
    MicrostructureDataset,
)


def _dataset(rows: int = 1_024) -> tuple[MicrostructureDataset, np.ndarray]:
    rng = np.random.default_rng(31)
    features = rng.normal(
        0.0,
        1.0,
        (rows, len(MICROSTRUCTURE_FEATURE_NAMES)),
    ).astype(np.float32)
    gross = (
        3.0 * features[:, 0]
        - 1.5 * features[:, MICROSTRUCTURE_FEATURE_NAMES.index("l1_imbalance")]
        + rng.normal(0.0, 0.2, rows)
    )
    features[:, MICROSTRUCTURE_FEATURE_NAMES.index("return_5s_bps")] = gross
    features[
        :,
        MICROSTRUCTURE_FEATURE_NAMES.index("realized_volatility_60s_bps"),
    ] = 0.25
    entry_mid = np.full(rows, 100.0)
    exit_mid = entry_mid * np.exp(gross / 10_000.0)
    entry_bid = entry_mid - 0.01
    entry_ask = entry_mid + 0.01
    exit_bid = exit_mid - 0.01
    exit_ask = exit_mid + 0.01
    decisions = np.arange(rows, dtype=np.int64) * 5_000 + 10_000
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
        decision_time_ms=decisions,
        long_exit_time_ms=decisions + 300_750,
        short_exit_time_ms=decisions + 300_750,
        features=features,
        long_net_bps=gross - 12.0,
        short_net_bps=-gross - 12.0,
        entry_spread_bps=np.full(rows, 2.0),
        exit_spread_bps=np.full(rows, 2.0),
        entry_quote_age_ms=np.full(rows, 10, dtype=np.int64),
        exit_quote_age_ms=np.full(rows, 10, dtype=np.int64),
        entry_bid_price=entry_bid,
        entry_ask_price=entry_ask,
        fixed_exit_bid_price=exit_bid,
        fixed_exit_ask_price=exit_ask,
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
    return dataset, gross.astype(np.float64)


@pytest.fixture(scope="module")
def torch_model_bundle():
    pytest.importorskip("torch")
    dataset, actual = _dataset()
    train = np.arange(0, 700, dtype=np.int64)
    tuning = np.arange(700, 1_024, dtype=np.int64)
    spec = GrossArchitectureSpec(
        candidate_id="mlp-smoke",
        family="tabular_mlp",
        sequence_length=1,
        hidden_dim=8,
        residual_blocks=1,
        dropout=0.0,
        gmadl_weight=0.2,
    )
    progress: list[tuple[int, int, float, float]] = []
    model = train_torch_gross_model(
        dataset,
        actual,
        train_endpoints=train,
        tuning_endpoints=tuning,
        spec=spec,
        compute_backend="cpu",
        seed=7,
        batch_size=256,
        max_epochs=1,
        patience=1,
        progress=lambda *values: progress.append(values),
    )
    return dataset, actual, model, progress


@pytest.fixture(scope="module")
def lightgbm_model_bundle():
    dataset, actual = _dataset()
    train = np.arange(0, 600, dtype=np.int64)
    tuning = np.arange(600, 900, dtype=np.int64)
    train_uniqueness = average_label_uniqueness(
        dataset.decision_time_ms,
        dataset.long_exit_time_ms,
        train,
    )
    tuning_uniqueness = average_label_uniqueness(
        dataset.decision_time_ms,
        dataset.long_exit_time_ms,
        tuning,
    )
    model = train_lightgbm_gross_baseline(
        dataset,
        actual,
        train_endpoints=train,
        tuning_endpoints=tuning,
        train_uniqueness=train_uniqueness,
        tuning_uniqueness=tuning_uniqueness,
        compute_backend="cpu",
        seed=11,
    )
    return dataset, actual, model


def test_gross_target_uses_latency_aligned_midpoint_log_return() -> None:
    dataset, expected = _dataset(32)
    np.testing.assert_allclose(
        gross_midpoint_log_returns_bps(dataset),
        expected,
        rtol=0.0,
        atol=1.0e-10,
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"candidate_id": ""}, "candidate_id"),
        ({"family": "lstm"}, "family"),
        ({"sequence_length": 2}, "sequence_length=1"),
        (
            {"family": "causal_tcn", "sequence_length": 0},
            "sequence length",
        ),
        ({"hidden_dim": 4}, "hidden dimension"),
        ({"residual_blocks": 0}, "residual block"),
        ({"dropout": float("nan")}, "must be finite"),
        ({"gmadl_weight": 3.0}, "outside bounds"),
        ({"head_coherence_weight": 3.0}, "outside bounds"),
    ],
)
def test_gross_architecture_spec_rejects_invalid_contract(changes, message) -> None:
    values = {
        "candidate_id": "candidate",
        "family": "tabular_mlp",
        "sequence_length": 1,
        "hidden_dim": 8,
        "residual_blocks": 1,
        "dropout": 0.0,
        "gmadl_weight": 0.0,
    }
    values.update(changes)
    with pytest.raises(ValueError, match=message):
        GrossArchitectureSpec(**values)


def test_gross_target_rejects_path_dependent_dataset() -> None:
    dataset, _actual = _dataset(32)
    with pytest.raises(ValueError, match="fixed-horizon"):
        gross_midpoint_log_returns_bps(
            replace(dataset, target_mode="exchange_trigger_market_exit")
        )
    with pytest.raises(ValueError, match="execution prices must be positive"):
        gross_midpoint_log_returns_bps(
            replace(dataset, entry_bid_price=-dataset.entry_bid_price)
        )


def test_sequence_endpoints_reject_gaps_without_future_lookahead() -> None:
    times = np.asarray([0, 5_000, 10_000, 20_000, 25_000], dtype=np.int64)
    endpoints = np.asarray([2, 3, 4], dtype=np.int64)
    np.testing.assert_array_equal(
        valid_sequence_endpoints(
            times,
            endpoints,
            sequence_length=3,
            cadence_seconds=5,
        ),
        np.asarray([2], dtype=np.int64),
    )


@pytest.mark.parametrize(
    ("times", "endpoints", "length", "cadence", "message"),
    [
        ([0, 0], [1], 1, 5, "timestamps"),
        ([0, 5_000], [1, 1], 1, 5, "endpoints"),
        ([0, 5_000], [1], 0, 5, "contract"),
        ([0, 5_000], [2], 1, 5, "outside"),
    ],
)
def test_sequence_endpoint_contract_rejects_invalid_inputs(
    times,
    endpoints,
    length,
    cadence,
    message,
) -> None:
    with pytest.raises(ValueError, match=message):
        valid_sequence_endpoints(
            np.asarray(times, dtype=np.int64),
            np.asarray(endpoints, dtype=np.int64),
            sequence_length=length,
            cadence_seconds=cadence,
        )


def test_average_label_uniqueness_downweights_overlap() -> None:
    times = np.arange(8, dtype=np.int64) * 5_000
    exits = times + 15_000
    weights = average_label_uniqueness(
        times,
        exits,
        np.asarray([0, 1, 7], dtype=np.int64),
    )
    assert weights.shape == (3,)
    assert np.mean(weights) == pytest.approx(1.0)
    assert weights[1] < weights[2]


@pytest.mark.parametrize(
    "endpoints",
    [
        np.asarray([], dtype=np.int64),
        np.asarray([-1], dtype=np.int64),
        np.asarray([3], dtype=np.int64),
        np.asarray([1, 1], dtype=np.int64),
    ],
)
def test_average_label_uniqueness_rejects_invalid_endpoints(endpoints) -> None:
    times = np.asarray([0, 5_000, 10_000], dtype=np.int64)
    exits = times + 5_000
    with pytest.raises(ValueError, match="inputs are invalid"):
        average_label_uniqueness(times, exits, endpoints)


def test_cusum_events_reset_at_utc_day_boundary() -> None:
    feature_names = ("return_5s_bps", "realized_volatility_60s_bps")
    dataset = SimpleNamespace(
        feature_names=feature_names,
        features=np.asarray(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            dtype=np.float32,
        ),
        decision_time_ms=np.asarray(
            [0, 5_000, 86_399_000, 86_400_000],
            dtype=np.int64,
        ),
        rows=4,
    )
    np.testing.assert_array_equal(
        causal_cusum_event_mask(
            dataset,
            volatility_multiplier=1.0,
            minimum_threshold_bps=2.0,
        ),
        np.asarray([False, True, False, False]),
    )


@pytest.mark.parametrize(
    ("multiplier", "floor", "message"),
    [
        (float("nan"), 1.0, "finite"),
        (0.0, 1.0, "positive"),
    ],
)
def test_cusum_rejects_invalid_thresholds(multiplier, floor, message) -> None:
    dataset, _actual = _dataset(8)
    with pytest.raises(ValueError, match=message):
        causal_cusum_event_mask(
            dataset,
            volatility_multiplier=multiplier,
            minimum_threshold_bps=floor,
        )


def test_cusum_rejects_missing_and_nonfinite_features() -> None:
    missing = SimpleNamespace(
        feature_names=("other",),
        features=np.zeros((2, 1), dtype=np.float32),
        decision_time_ms=np.asarray([0, 5_000]),
        rows=2,
    )
    with pytest.raises(ValueError, match="features are missing"):
        causal_cusum_event_mask(
            missing,
            volatility_multiplier=1.0,
            minimum_threshold_bps=1.0,
        )
    nonfinite = SimpleNamespace(
        feature_names=("return_5s_bps", "realized_volatility_60s_bps"),
        features=np.asarray([[np.nan, 1.0], [1.0, 1.0]], dtype=np.float32),
        decision_time_ms=np.asarray([0, 5_000]),
        rows=2,
    )
    with pytest.raises(ValueError, match="non-finite"):
        causal_cusum_event_mask(
            nonfinite,
            volatility_multiplier=1.0,
            minimum_threshold_bps=1.0,
        )


def test_gross_metrics_keep_top_rows_distinct_from_portfolio_claims() -> None:
    dataset, actual = _dataset(128)
    endpoints = np.arange(128, dtype=np.int64)
    probability = np.where(actual > 0.0, 0.9, 0.1)
    prediction = GrossPredictionBatch(
        endpoint_indexes=endpoints,
        mean_prediction_bps=actual.copy(),
        direction_probability=probability,
        lower_prediction_bps=actual - 1.0,
        upper_prediction_bps=actual + 1.0,
    )
    metrics = evaluate_gross_forecast(dataset, actual, prediction)
    assert metrics.direction_auc == pytest.approx(1.0)
    assert metrics.spearman_information_coefficient == pytest.approx(1.0)
    assert metrics.top_rows[0]["portfolio_claim"] is False
    assert metrics.top_rows[0]["rows"] == 100
    assert metrics.asdict()["rows"] == 128


def test_gross_metrics_reject_invalid_endpoints_arrays_and_top_count() -> None:
    dataset, actual = _dataset(16)
    base = GrossPredictionBatch(
        endpoint_indexes=np.arange(16, dtype=np.int64),
        mean_prediction_bps=actual,
        direction_probability=np.full(16, 0.5),
        lower_prediction_bps=actual - 1.0,
        upper_prediction_bps=actual + 1.0,
    )
    with pytest.raises(ValueError, match="endpoints are invalid"):
        evaluate_gross_forecast(
            dataset,
            actual,
            replace(base, endpoint_indexes=np.asarray([16], dtype=np.int64)),
        )
    with pytest.raises(ValueError, match="arrays are invalid"):
        evaluate_gross_forecast(
            dataset,
            actual,
            replace(base, direction_probability=np.full(16, 2.0)),
        )
    with pytest.raises(ValueError, match="top-row count"):
        evaluate_gross_forecast(dataset, actual, base, requested_top_rows=(0,))


def test_gross_metrics_cover_constant_baselines_and_crossed_intervals() -> None:
    dataset, _actual = _dataset(16)
    actual = np.ones(16, dtype=np.float64)
    prediction = GrossPredictionBatch(
        endpoint_indexes=np.arange(16, dtype=np.int64),
        mean_prediction_bps=np.ones(16),
        direction_probability=np.ones(16),
        lower_prediction_bps=np.full(16, 2.0),
        upper_prediction_bps=np.zeros(16),
    )
    metrics = evaluate_gross_forecast(dataset, actual, prediction)
    assert metrics.direction_auc == 0.5
    assert metrics.pearson_information_coefficient == 0.0
    assert metrics.interval_crossing_rate == 1.0


def test_gross_metrics_exclude_ineligible_model_selected_sides() -> None:
    dataset, actual = _dataset(16)
    dataset = replace(
        dataset,
        long_liquidity_eligible=np.asarray([False] * 8 + [True] * 8),
    )
    prediction = GrossPredictionBatch(
        endpoint_indexes=np.arange(16, dtype=np.int64),
        mean_prediction_bps=np.arange(16, 0, -1, dtype=np.float64),
        direction_probability=np.full(16, 0.75),
        lower_prediction_bps=np.full(16, -1.0),
        upper_prediction_bps=np.full(16, 1.0),
    )
    metrics = evaluate_gross_forecast(
        dataset,
        actual,
        prediction,
        requested_top_rows=(16,),
    )
    assert metrics.exact_after_cost_eligible_rows == 8
    assert metrics.exact_after_cost_eligible_ratio == 0.5
    assert metrics.top_rows[0]["rows"] == 8

    with pytest.raises(ValueError, match="no exact after-cost eligible"):
        evaluate_gross_forecast(
            replace(
                dataset,
                long_liquidity_eligible=np.zeros(16, dtype=bool),
            ),
            actual,
            prediction,
        )


def test_action_scores_keep_side_strength_and_economics_explicit() -> None:
    dataset, actual = _dataset(6)
    prediction = GrossPredictionBatch(
        endpoint_indexes=np.arange(6, dtype=np.int64),
        mean_prediction_bps=np.asarray([2.0, -3.0, 4.0, -5.0, 0.0, 1.0]),
        direction_probability=np.asarray([0.9, 0.8, 0.2, 0.1, 0.5, 0.4]),
        lower_prediction_bps=np.asarray([1.0, -3.0, -2.0, -5.0, -1.0, -2.0]),
        upper_prediction_bps=np.asarray([3.0, -1.0, 4.0, -2.0, 1.0, -1.0]),
    )
    expected_sides = {
        "mean": [1, -1, 1, -1, 0, 1],
        "direction_confidence": [1, 1, -1, -1, 0, -1],
        "direction_magnitude": [1, 1, -1, -1, 0, -1],
        "head_consensus": [1, 0, 0, -1, 0, 0],
        "conservative_quantile": [1, -1, 0, -1, 0, -1],
    }

    for method, expected in expected_sides.items():
        score = derive_gross_action_scores(prediction, method=method)
        np.testing.assert_array_equal(score.side, np.asarray(expected))
        assert np.all(score.strength >= 0.0)
        assert np.array_equal(score.side == 0, score.strength == 0.0)

    consensus = derive_gross_action_scores(prediction, method="head_consensus")
    diagnostics = evaluate_gross_action_scores(
        dataset,
        actual,
        prediction,
        consensus,
        requested_top_rows=(2, 4),
    )
    assert diagnostics.active_rows == 2
    assert diagnostics.mean_direction_head_agreement_ratio == pytest.approx(0.4)
    assert diagnostics.top_rows[0]["overlapping_forecasts"] is True
    assert diagnostics.top_rows[0]["portfolio_claim"] is False
    assert diagnostics.top_rows[1]["rows"] == 2
    assert diagnostics.trading_authority is False


def test_action_scores_reject_unknown_methods_and_inactive_evidence() -> None:
    dataset, actual = _dataset(8)
    prediction = GrossPredictionBatch(
        endpoint_indexes=np.arange(8, dtype=np.int64),
        mean_prediction_bps=np.zeros(8),
        direction_probability=np.full(8, 0.5),
        lower_prediction_bps=np.full(8, -1.0),
        upper_prediction_bps=np.full(8, 1.0),
    )
    with pytest.raises(ValueError, match="unsupported"):
        derive_gross_action_scores(prediction, method="invented")
    score = derive_gross_action_scores(prediction, method="head_consensus")
    with pytest.raises(ValueError, match="no eligible active rows"):
        evaluate_gross_action_scores(dataset, actual, prediction, score)


def test_head_coherence_loss_penalizes_disagreement() -> None:
    torch = pytest.importorskip("torch")
    output = torch.tensor(
        [[2.0, -2.0, -1.0, 1.0], [-2.0, 2.0, -1.0, 1.0]],
        dtype=torch.float32,
    )
    target = torch.tensor([1.0, -1.0], dtype=torch.float32)
    weight = torch.ones(2, dtype=torch.float32)
    base = GrossArchitectureSpec(
        candidate_id="coherence-base",
        family="tabular_mlp",
        sequence_length=1,
        hidden_dim=8,
        residual_blocks=1,
        dropout=0.0,
        gmadl_weight=0.0,
        head_coherence_weight=0.0,
    )
    coherent = replace(base, head_coherence_weight=0.5)

    base_loss = architecture._torch_loss(output, target, weight, base)
    coherent_loss = architecture._torch_loss(output, target, weight, coherent)

    assert coherent_loss > base_loss


def test_tcn_network_executes_causal_residual_path() -> None:
    torch = pytest.importorskip("torch")
    spec = GrossArchitectureSpec(
        candidate_id="tcn-forward",
        family="causal_tcn",
        sequence_length=8,
        hidden_dim=8,
        residual_blocks=2,
        dropout=0.0,
        gmadl_weight=0.2,
    )
    network = architecture._network(spec, len(MICROSTRUCTURE_FEATURE_NAMES))
    output = network(torch.zeros(4, 8, len(MICROSTRUCTURE_FEATURE_NAMES)))
    assert tuple(output.shape) == (4, 4)


def test_network_does_not_repeat_normalization_on_raw_feature_axis() -> None:
    torch = pytest.importorskip("torch")
    spec = GrossArchitectureSpec(
        candidate_id="directml-portability",
        family="tabular_mlp",
        sequence_length=1,
        hidden_dim=64,
        residual_blocks=1,
        dropout=0.0,
        gmadl_weight=0.0,
    )
    network = architecture._network(spec, len(MICROSTRUCTURE_FEATURE_NAMES))
    normalized_shapes = {
        tuple(module.normalized_shape)
        for module in network.modules()
        if isinstance(module, torch.nn.LayerNorm)
    }
    assert (len(MICROSTRUCTURE_FEATURE_NAMES),) not in normalized_shapes
    assert (spec.hidden_dim,) in normalized_shapes


def test_feature_scaler_handles_constant_columns_and_rejects_nonfinite() -> None:
    features = np.ones((8, 3), dtype=np.float32)
    center, scale = architecture._feature_scaler(features, np.arange(8))
    np.testing.assert_array_equal(center, np.ones(3, dtype=np.float32))
    np.testing.assert_array_equal(scale, np.ones(3, dtype=np.float32))
    features[0, 0] = np.nan
    with pytest.raises(ValueError, match="scaler is non-finite"):
        architecture._feature_scaler(features, np.arange(8))


def test_torch_gross_model_trains_and_reloads_on_cpu(torch_model_bundle) -> None:
    dataset, _actual, model, progress = torch_model_bundle
    assert model.trading_authority is False
    assert model.target_mode == GROSS_TARGET_MODE
    assert model.optimizer_kind == "manual_adam_tensor_native_v1"
    assert model.optimizer_hyperparameters == {
        "learning_rate": 8.0e-4,
        "beta_1": 0.9,
        "beta_2": 0.99,
        "epsilon": 1.0e-7,
    }
    assert model.training_data_mode == "device_preloaded"
    assert 0 < model.training_preload_bytes < 2_000_000
    assert len(progress) == 1
    prediction = predict_torch_gross_model(
        model,
        dataset,
        np.arange(900, 1_024, dtype=np.int64),
        compute_backend="cpu",
        batch_size=128,
    )
    assert prediction.rows == 124
    assert np.all(np.isfinite(prediction.mean_prediction_bps))


def test_torch_training_and_prediction_reject_invalid_contracts(
    torch_model_bundle,
) -> None:
    dataset, actual, model, _progress = torch_model_bundle
    spec = model.spec
    with pytest.raises(ValueError, match="targets are invalid"):
        train_torch_gross_model(
            dataset,
            actual[:-1],
            train_endpoints=np.arange(700),
            tuning_endpoints=np.arange(700, 1_024),
            spec=spec,
            compute_backend="cpu",
            seed=1,
            batch_size=256,
            max_epochs=1,
            patience=1,
        )
    with pytest.raises(ValueError, match="insufficient contiguous rows"):
        train_torch_gross_model(
            dataset,
            actual,
            train_endpoints=np.arange(511),
            tuning_endpoints=np.arange(700, 1_024),
            spec=spec,
            compute_backend="cpu",
            seed=1,
            batch_size=256,
            max_epochs=1,
            patience=1,
        )
    with pytest.raises(ValueError, match="training budget"):
        train_torch_gross_model(
            dataset,
            actual,
            train_endpoints=np.arange(700),
            tuning_endpoints=np.arange(700, 1_024),
            spec=spec,
            compute_backend="cpu",
            seed=1,
            batch_size=1,
            max_epochs=1,
            patience=1,
        )
    with pytest.raises(ValueError, match="sample weights"):
        train_torch_gross_model(
            dataset,
            actual,
            train_endpoints=np.arange(700),
            tuning_endpoints=np.arange(700, 1_024),
            spec=spec,
            compute_backend="cpu",
            seed=1,
            batch_size=256,
            max_epochs=1,
            patience=1,
            train_sample_weights=np.zeros(700, dtype=np.float32),
        )
    with pytest.raises(ValueError, match="model contract"):
        predict_torch_gross_model(
            replace(model, trading_authority=True),
            dataset,
            np.arange(900, 1_024),
            compute_backend="cpu",
            batch_size=128,
        )
    with pytest.raises(ValueError, match="batch size"):
        predict_torch_gross_model(
            model,
            dataset,
            np.arange(900, 1_024),
            compute_backend="cpu",
            batch_size=0,
        )
    with pytest.raises(ValueError, match="no contiguous endpoints"):
        predict_torch_gross_model(
            replace(model, sequence_length=256),
            dataset,
            np.asarray([1], dtype=np.int64),
            compute_backend="cpu",
            batch_size=128,
        )


def test_directml_device_and_seed_paths_are_vendor_agnostic(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    seeded: list[int] = []
    fake_directml = SimpleNamespace(
        device=lambda: "privateuseone:0",
        default_generator=SimpleNamespace(
            manual_seed=lambda value: seeded.append(value)
        ),
    )
    monkeypatch.setitem(sys.modules, "torch_directml", fake_directml)
    backend = BackendInfo(
        requested="directml",
        kind="directml",
        device="privateuseone:0",
        vendor="DirectML",
        reason="",
    )
    assert architecture._torch_device(backend) == "privateuseone:0"
    architecture._seed_torch(torch, 19, backend)
    assert seeded == [19]


def test_manual_adam_matches_reference_adam_on_cpu() -> None:
    torch = pytest.importorskip("torch")
    initial = torch.tensor([0.75, -0.25, 1.5], dtype=torch.float32)
    manual_parameter = initial.clone().requires_grad_()
    reference_parameter = initial.clone().requires_grad_()
    manual = architecture._ManualAdam(
        torch,
        [manual_parameter],
        learning_rate=8.0e-4,
        beta_1=0.9,
        beta_2=0.99,
        epsilon=1.0e-7,
    )
    reference = torch.optim.Adam(
        [reference_parameter],
        lr=8.0e-4,
        betas=(0.9, 0.99),
        eps=1.0e-7,
        foreach=False,
    )

    for _step in range(5):
        manual.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        manual_parameter.square().sum().backward()
        reference_parameter.square().sum().backward()
        manual.step()
        reference.step()

    torch.testing.assert_close(manual_parameter, reference_parameter)


def test_lightgbm_gross_baseline_trains_and_reloads(lightgbm_model_bundle) -> None:
    dataset, _actual, model = lightgbm_model_bundle
    assert model.trading_authority is False
    prediction = predict_lightgbm_gross_model(
        model,
        dataset,
        np.arange(900, 1_024, dtype=np.int64),
    )
    assert prediction.rows == 124
    assert np.all(np.isfinite(prediction.direction_probability))


def test_lightgbm_baseline_rejects_invalid_contracts(lightgbm_model_bundle) -> None:
    dataset, actual, model = lightgbm_model_bundle
    with pytest.raises(ValueError, match="split is invalid"):
        train_lightgbm_gross_baseline(
            dataset,
            actual,
            train_endpoints=np.arange(511),
            tuning_endpoints=np.arange(600, 900),
            train_uniqueness=np.ones(511),
            tuning_uniqueness=np.ones(300),
            compute_backend="cpu",
            seed=1,
        )
    with pytest.raises(ValueError, match="model contract"):
        predict_lightgbm_gross_model(
            replace(model, execution_claim=True),
            dataset,
            np.arange(900, 1_024),
        )
    with pytest.raises(ValueError, match="endpoints are invalid"):
        predict_lightgbm_gross_model(model, dataset, np.asarray([], dtype=np.int64))
    with pytest.raises(ValueError, match="cannot be reloaded"):
        predict_lightgbm_gross_model(
            replace(model, mean_model="not a LightGBM model"),
            dataset,
            np.arange(900, 1_024),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("decision_time_ms", np.array([0.0, 5000.0, 10000.0]), "timestamps"),
        ("decision_time_ms", np.array([0, 5000, 2**63], dtype=np.uint64), "timestamps"),
        ("decision_time_ms", np.array([0, 10000, 5000], dtype=np.uint64), "timestamps"),
        ("decision_time_ms", np.array([-1, 5000, 10000]), "timestamps"),
        ("decision_time_ms", np.array([[0, 5000, 10000]]), "timestamps"),
        ("endpoints", np.array([0.0, 1.1]), "endpoints"),
        ("endpoints", np.array([0, 2**63], dtype=np.uint64), "endpoints"),
        ("endpoints", np.array([2, 1], dtype=np.uint64), "endpoints"),
        ("endpoints", np.array([False, True]), "endpoints"),
        ("endpoints", [0, 1], "endpoints"),
        ("endpoints", np.array([-1, 0]), "endpoints"),
        ("sequence_length", 1.9, "contract"),
        ("sequence_length", "1", "contract"),
        ("sequence_length", True, "contract"),
        ("sequence_length", 2**63, "contract"),
        ("cadence_seconds", 5.1, "contract"),
        ("cadence_seconds", True, "contract"),
        ("cadence_seconds", 2**63, "contract"),
    ],
)
def test_causal_sequence_rejects_coerced_integer_identity(field, value, message):
    args = {
        "decision_time_ms": np.array([0, 5000, 10000], dtype=np.int64),
        "endpoints": np.array([0, 1], dtype=np.int64),
        "sequence_length": 1,
        "cadence_seconds": 5,
    }
    with pytest.raises(ValueError, match=message):
        valid_sequence_endpoints(**(args | {field: value}))


def test_causal_sequence_preserves_unsigned_width_empty_and_long_context():
    times = np.array([0, 5000, 10000], dtype=np.uint32)
    endpoints = np.array([0, 1, 2], dtype=np.uint8)
    np.testing.assert_array_equal(
        valid_sequence_endpoints(
            times, endpoints, sequence_length=2, cadence_seconds=5
        ),
        [1, 2],
    )
    assert (
        valid_sequence_endpoints(
            times, endpoints, sequence_length=2**62, cadence_seconds=5
        ).size
        == 0
    )
    assert (
        valid_sequence_endpoints(
            times, endpoints[:0], sequence_length=1, cadence_seconds=5
        ).size
        == 0
    )
    assert (
        valid_sequence_endpoints(
            times[:0], endpoints[:0], sequence_length=1, cadence_seconds=5
        ).size
        == 0
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("decision_time_ms", np.array([0.0, 5000.0, 10000.0])),
        ("decision_time_ms", np.array([0, 10000, 5000], dtype=np.uint64)),
        ("decision_time_ms", np.array([-1, 5000, 10000])),
        ("target_exit_time_ms", np.array([5000.0, 10000.0, 15000.0])),
        ("target_exit_time_ms", np.array([5000, 10000, 2**63], dtype=np.uint64)),
        ("target_exit_time_ms", np.array([5000, -2, 15000])),
        ("target_exit_time_ms", np.array([5000, 10000])),
        ("target_exit_time_ms", np.array([0, 10000, 15000])),
        ("endpoints", np.array([0.0, 2.0])),
        ("endpoints", np.array([2, 0], dtype=np.uint64)),
        ("endpoints", np.array([False, True])),
    ],
)
def test_label_uniqueness_rejects_coerced_integer_identity(field, value):
    args = {
        "decision_time_ms": np.array([0, 5000, 10000], dtype=np.int64),
        "target_exit_time_ms": np.array([5000, 10000, 15000], dtype=np.int64),
        "endpoints": np.array([0, 2], dtype=np.int64),
    }
    with pytest.raises(ValueError, match="label uniqueness inputs"):
        average_label_uniqueness(**(args | {field: value}))


def test_label_uniqueness_preserves_unselected_missing_sentinel_and_integer_width():
    times = np.array([0, 5000, 10000], dtype=np.int64)
    exits = np.array([5000, -1, 15000], dtype=np.int64)
    endpoints = np.array([0, 2], dtype=np.int64)
    weights = average_label_uniqueness(times, exits, endpoints)
    np.testing.assert_array_equal(
        weights,
        average_label_uniqueness(
            times.astype(np.uint32), exits.astype(np.int32), endpoints.astype(np.uint8)
        ),
    )
    with pytest.raises(ValueError, match="label uniqueness inputs"):
        average_label_uniqueness(times, exits, np.array([1]))


def test_neural_training_rejects_coerced_role_indexes_before_backend_access(
    monkeypatch,
):
    dataset, actual = _dataset()
    spec = GrossArchitectureSpec(
        candidate_id="admission",
        family="tabular_mlp",
        sequence_length=1,
        hidden_dim=8,
        residual_blocks=1,
        dropout=0.0,
        gmadl_weight=0.2,
    )
    monkeypatch.setattr(
        architecture,
        "resolve_backend",
        lambda *_args: pytest.fail("Malformed source role reached backend resolution"),
    )
    with pytest.raises(ValueError, match="sequence endpoints"):
        train_torch_gross_model(
            dataset,
            actual,
            train_endpoints=np.arange(700, dtype=np.float64),
            tuning_endpoints=np.arange(700, 1024, dtype=np.int64),
            spec=spec,
            compute_backend="cpu",
            seed=1,
            batch_size=128,
            max_epochs=1,
            patience=1,
        )


def test_gross_midpoint_preserves_ordinary_float64_calculation_exactly():
    dataset, _ = _dataset(32)
    expected = (
        np.log(
            ((dataset.fixed_exit_bid_price + dataset.fixed_exit_ask_price) / 2.0)
            / ((dataset.entry_bid_price + dataset.entry_ask_price) / 2.0)
        )
        * 10_000.0
    )
    np.testing.assert_array_equal(gross_midpoint_log_returns_bps(dataset), expected)


def test_gross_midpoint_handles_large_prices_and_extreme_ratios_without_infinity():
    dataset, _ = _dataset(3)
    entry_bid = np.array([1e308, 1e-300, 1e300])
    entry_ask = np.array([1.1e308, 2e-300, 2e300])
    exit_bid = np.array([1.3e308, 1e300, 1e-300])
    exit_ask = np.array([1.4e308, 2e300, 2e-300])
    replaced = replace(
        dataset,
        entry_bid_price=entry_bid,
        entry_ask_price=entry_ask,
        fixed_exit_bid_price=exit_bid,
        fixed_exit_ask_price=exit_ask,
    )
    actual = gross_midpoint_log_returns_bps(replaced)
    expected = (
        np.log(exit_bid / 2 + exit_ask / 2) - np.log(entry_bid / 2 + entry_ask / 2)
    ) * 10000
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-7)


def test_gross_midpoint_handles_integer_price_sum_and_rejects_crossed_quotes():
    dataset, _ = _dataset(3)
    value = 2**62
    entry_bid = np.full(3, value, dtype=np.int64)
    entry_ask = np.full(3, value + 1024, dtype=np.int64)
    exit_bid = np.full(3, value + 2048, dtype=np.int64)
    exit_ask = np.full(3, value + 4096, dtype=np.int64)
    replaced = replace(
        dataset,
        entry_bid_price=entry_bid,
        entry_ask_price=entry_ask,
        fixed_exit_bid_price=exit_bid,
        fixed_exit_ask_price=exit_ask,
    )
    assert np.all(np.isfinite(gross_midpoint_log_returns_bps(replaced)))
    with pytest.raises(ValueError, match="execution quote is crossed"):
        gross_midpoint_log_returns_bps(
            replace(dataset, entry_bid_price=dataset.entry_ask_price * 2)
        )


@pytest.mark.parametrize("field", ["volatility_multiplier", "minimum_threshold_bps"])
@pytest.mark.parametrize("value", [True, np.bool_(False), "1.0", 10**400, np.inf])
def test_cusum_requires_actual_finite_numeric_settings(field, value):
    dataset, _ = _dataset(8)
    params = {"volatility_multiplier": 1.0, "minimum_threshold_bps": 1.0}
    with pytest.raises(ValueError, match="CUSUM settings"):
        causal_cusum_event_mask(dataset, **(params | {field: value}))


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("decision_time_ms", np.array([0.0, 5000.0, 10000.0])),
        ("decision_time_ms", np.array([0, 10000, 5000], dtype=np.uint64)),
        ("decision_time_ms", np.array([-1, 5000, 10000])),
        ("decision_time_ms", np.array([0, 5000, 2**63], dtype=np.uint64)),
        ("decision_time_ms", np.array([0, 5000], dtype=np.int64)),
        ("features", np.array([[1, 1], [1, 1], [1, 1]], dtype=bool)),
        ("features", np.array([[1, 1], [1, 1], [1, 1]], dtype=complex)),
        ("features", np.array([[1, 1], [1, 1], [1, 1]], dtype=object)),
        ("features", np.array([[1.0, -1.0], [1.0, 1.0], [1.0, 1.0]])),
        ("features", np.array([[1.0, np.inf], [1.0, 1.0], [1.0, 1.0]])),
        ("features", np.ones((3, 1))),
    ],
)
def test_cusum_requires_exact_clock_and_real_feature_arrays(field, replacement):
    data = {
        "feature_names": ("return_5s_bps", "realized_volatility_60s_bps"),
        "features": np.ones((3, 2)),
        "decision_time_ms": np.array([0, 5000, 10000], dtype=np.int64),
        "rows": 3,
    }
    with pytest.raises(ValueError, match="CUSUM"):
        causal_cusum_event_mask(
            SimpleNamespace(**(data | {field: replacement})),
            volatility_multiplier=1.0,
            minimum_threshold_bps=1.0,
        )


def test_cusum_rejects_unrepresentable_threshold_and_keeps_empty_population():
    dataset, _ = _dataset(8)
    with pytest.raises(ValueError, match="non-finite"):
        causal_cusum_event_mask(
            dataset, volatility_multiplier=1e308, minimum_threshold_bps=1.0
        )
    data = SimpleNamespace(
        feature_names=("return_5s_bps", "realized_volatility_60s_bps"),
        features=np.empty((0, 2)),
        decision_time_ms=np.empty(0, dtype=np.int64),
        rows=0,
    )
    assert (
        causal_cusum_event_mask(
            data, volatility_multiplier=1.0, minimum_threshold_bps=1.0
        ).size
        == 0
    )


def _gross_contract_prediction(actual):
    return GrossPredictionBatch(
        endpoint_indexes=np.arange(len(actual), dtype=np.int64),
        mean_prediction_bps=actual.copy(),
        direction_probability=np.where(actual > 0.0, 0.8, 0.2),
        lower_prediction_bps=actual - 1.0,
        upper_prediction_bps=actual + 1.0,
    )


@pytest.mark.parametrize(
    ("field", "kind"),
    [
        ("endpoint_indexes", "float"),
        ("endpoint_indexes", "bool"),
        ("mean_prediction_bps", "object"),
        ("mean_prediction_bps", "text"),
        ("mean_prediction_bps", "complex"),
        ("direction_probability", "bool"),
        ("lower_prediction_bps", "text"),
        ("upper_prediction_bps", "complex"),
    ],
)
def test_gross_forecast_and_action_score_require_exact_prediction_array_types(
    field, kind
):
    dataset, actual = _dataset(8)
    prediction = _gross_contract_prediction(actual)
    score = derive_gross_action_scores(prediction, method="mean")
    types = {
        "float": float,
        "bool": bool,
        "object": object,
        "text": str,
        "complex": complex,
    }
    malformed = replace(
        prediction, **{field: getattr(prediction, field).astype(types[kind])}
    )
    with pytest.raises(ValueError, match="gross forecast evaluation"):
        evaluate_gross_forecast(dataset, actual, malformed)
    with pytest.raises(ValueError, match="gross action score"):
        derive_gross_action_scores(malformed, method="mean")
    with pytest.raises(ValueError, match="gross action diagnostics"):
        evaluate_gross_action_scores(dataset, actual, malformed, score)


@pytest.mark.parametrize(
    "counts",
    [(True,), (1.5,), ("1",), (0,), (-1,), (2**63,), "3", np.array(3), {3}],
)
def test_gross_diagnostic_top_counts_require_exact_positive_integers(counts):
    dataset, actual = _dataset(8)
    prediction = _gross_contract_prediction(actual)
    score = derive_gross_action_scores(prediction, method="mean")
    with pytest.raises(ValueError, match="top-row count"):
        evaluate_gross_forecast(dataset, actual, prediction, requested_top_rows=counts)
    with pytest.raises(ValueError, match="diagnostic rows"):
        evaluate_gross_action_scores(
            dataset, actual, prediction, score, requested_top_rows=counts
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("endpoint_indexes", np.arange(8, dtype=float)),
        ("side", np.ones(8, dtype=float)),
        ("side", np.ones(8, dtype=bool)),
        ("side", np.full(8, 257, dtype=np.int64)),
        ("side", [1] * 8),
        ("strength", np.ones(8, dtype=bool)),
        ("strength", np.ones(8, dtype=object)),
        ("strength", np.full(8, np.nan)),
        ("strength_units", "incorrect_units"),
        ("strength_units", None),
        ("method", None),
    ],
)
def test_gross_action_diagnostics_requires_exact_score_arrays_and_units(field, value):
    dataset, actual = _dataset(8)
    prediction = _gross_contract_prediction(actual)
    score = derive_gross_action_scores(prediction, method="mean")
    malformed = replace(score, **{field: value})
    with pytest.raises(ValueError, match="gross action diagnostics"):
        evaluate_gross_action_scores(dataset, actual, prediction, malformed)


def test_gross_diagnostics_rejects_invalid_actual_and_preserves_valid_count_widths():
    dataset, actual = _dataset(8)
    prediction = _gross_contract_prediction(actual)
    score = derive_gross_action_scores(prediction, method="mean")
    for invalid in (actual.astype(str), np.full(8, np.nan), actual.astype(bool)):
        with pytest.raises(ValueError, match="gross forecast evaluation"):
            evaluate_gross_forecast(dataset, invalid, prediction)
        with pytest.raises(ValueError, match="gross action diagnostics"):
            evaluate_gross_action_scores(dataset, invalid, prediction, score)
    with pytest.raises(ValueError, match="method is unsupported"):
        derive_gross_action_scores(prediction, method=1)
    expected = evaluate_gross_forecast(
        dataset, actual, prediction, requested_top_rows=(2, 4)
    )
    assert (
        evaluate_gross_forecast(
            dataset,
            actual,
            prediction,
            requested_top_rows=np.array([2, 4], dtype=np.uint8),
        )
        == expected
    )
    expected_action = evaluate_gross_action_scores(
        dataset, actual, prediction, score, requested_top_rows=(2, 4)
    )
    assert (
        evaluate_gross_action_scores(
            dataset,
            actual,
            prediction,
            score,
            requested_top_rows=np.array([2, 4], dtype=np.uint8),
        )
        == expected_action
    )


def test_gross_midpoint_widens_only_unrepresentable_low_precision_return():
    dataset, _ = _dataset(3)
    entry_bid = np.full(3, 0.001, dtype=np.float16)
    entry_ask = np.full(3, 0.002, dtype=np.float16)
    exit_bid = np.full(3, 1000.0, dtype=np.float16)
    exit_ask = np.full(3, 1001.0, dtype=np.float16)
    modified = replace(
        dataset,
        entry_bid_price=entry_bid,
        entry_ask_price=entry_ask,
        fixed_exit_bid_price=exit_bid,
        fixed_exit_ask_price=exit_ask,
    )
    result = gross_midpoint_log_returns_bps(modified)
    assert result.dtype == np.float64
    assert np.all(np.isfinite(result))
    expected = (
        np.log(1000.5 / float((entry_bid[0] + entry_ask[0]) / np.float16(2.0)))
        * 10000.0
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_gross_midpoint_helper_rejects_nonpositive_result():
    with pytest.raises(ValueError, match="midpoint is not representable"):
        architecture._execution_midpoint(np.array([-2.0]), np.array([-1.0]))


@pytest.mark.parametrize(
    "values",
    [
        np.array([]),
        np.array([1.0]),
        np.array([2.0, 1.0, 3.0]),
        np.array([2.0, 1.0, 2.0, 1.0, 3.0, 3.0]),
        np.ones(7),
        np.array([0.0, -0.0, -2.0, -2.0, 3.0, 1.0]),
        np.random.default_rng(33).integers(-20, 21, size=1000).astype(float),
    ],
)
def test_vectorized_gross_rank_preserves_exact_average_tie_positions(values):
    expected = np.array(
        [
            np.count_nonzero(values < value)
            + (np.count_nonzero(values == value) - 1) / 2.0
            for value in values
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(architecture._rank(values), expected)


def test_gross_forecast_extreme_finite_values_keep_finite_summary_metrics():
    dataset, _ = _dataset(8)
    actual = np.array([1e308, 8e307, 6e307, 4e307, 2e307, 1e307, 5e306, 1e306])
    prediction = _gross_contract_prediction(actual)
    dataset = replace(dataset, long_net_bps=np.full(8, 1e308))
    metrics = evaluate_gross_forecast(
        dataset, actual, prediction, requested_top_rows=(8,)
    )
    expected_mean = float(np.mean(actual / 1e308) * 1e308)
    expected_rms = float(np.sqrt(np.mean((actual / 1e308) ** 2)) * 1e308)
    assert metrics.mean_actual_bps == pytest.approx(expected_mean)
    assert metrics.zero_baseline_rmse_bps == pytest.approx(expected_rms)
    assert metrics.root_mean_squared_error_bps == 0.0
    assert metrics.pearson_information_coefficient == pytest.approx(1.0)
    assert metrics.top_rows[0]["mean_exact_after_cost_bps"] == pytest.approx(1e308)
    score = derive_gross_action_scores(prediction, method="mean")
    outcome = evaluate_gross_action_scores(
        dataset, actual, prediction, score, requested_top_rows=(8,)
    )
    assert outcome.top_rows[0]["mean_action_strength"] == pytest.approx(expected_mean)
    assert outcome.top_rows[0]["mean_exact_after_cost_bps"] == pytest.approx(1e308)


def test_gross_summary_preserves_tiny_nonzero_rmse_and_correlation():
    values = np.array([1e-300, 2e-300, 3e-300], dtype=np.float64)
    assert architecture._finite_rmse(values) > 0.0
    assert architecture._finite_rmse(values) == pytest.approx(
        np.sqrt(np.mean(np.array([1.0, 2.0, 3.0]) ** 2)) * 1e-300, rel=1e-12, abs=0.0
    )
    assert architecture._correlation(values, values[::-1]) == pytest.approx(-1.0)
    assert architecture._correlation(np.array([1.0]), np.array([1.0])) == 0.0


def test_gross_forecast_rejects_individually_unrepresentable_signed_error():
    dataset, _ = _dataset(8)
    actual = np.full(8, -1e308)
    prediction = replace(
        _gross_contract_prediction(actual), mean_prediction_bps=np.full(8, 1e308)
    )
    with pytest.raises(ValueError, match="gross forecast error is not representable"):
        evaluate_gross_forecast(dataset, actual, prediction)
