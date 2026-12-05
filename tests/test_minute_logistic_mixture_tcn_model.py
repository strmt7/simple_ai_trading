from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from simple_ai_trading.cross_asset_cost_data import SYMBOLS
from simple_ai_trading.minute_logistic_mixture_analysis import (
    MinuteMixtureTrade,
    replay_fixed_trades,
)
from simple_ai_trading.minute_logistic_mixture_tcn_model import (
    FEATURE_COUNT,
    HORIZONS_MINUTES,
    RECEPTIVE_FIELD_STEPS,
    SUPERVISED_STEPS,
    WINDOW_STEPS,
    LogisticMixtureTCN,
    MinuteTemporalDataset,
    RobustFeatureScaler,
    RobustTargetScaler,
    build_minute_temporal_dataset,
    fit_robust_feature_scaler,
    fit_robust_target_scaler,
    logistic_mixture_log_density,
    numpy_hurdle_probabilities,
    numpy_logistic_mixture_log_density,
    pairwise_expected_return_rank_loss,
)


def test_round48_window_contract_matches_large_kernel_receptive_field() -> None:
    assert RECEPTIVE_FIELD_STEPS == 361
    assert WINDOW_STEPS == 576
    assert SUPERVISED_STEPS == 216


def test_logistic_mixture_head_is_ordered_and_probability_coherent() -> None:
    generator = np.random.default_rng(48)
    model = LogisticMixtureTCN(components=3)
    values = torch.from_numpy(
        generator.normal(size=(2, FEATURE_COUNT, 48)).astype(np.float32)
    )
    weights, locations, scales = model(values)

    assert weights.shape == (2, len(HORIZONS_MINUTES), 3, 48)
    torch.testing.assert_close(
        torch.sum(weights, dim=2), torch.ones((2, len(HORIZONS_MINUTES), 48))
    )
    assert torch.all(locations[:, :, 1:] >= locations[:, :, :-1])
    assert torch.all(scales > 0.0)


def test_torch_and_numpy_logistic_density_match() -> None:
    generator = np.random.default_rng(4801)
    model = LogisticMixtureTCN(components=3)
    values = torch.from_numpy(
        generator.normal(size=(2, FEATURE_COUNT, 32)).astype(np.float32)
    )
    targets = torch.from_numpy(
        generator.normal(size=(2, len(HORIZONS_MINUTES), 32)).astype(np.float32)
    )
    weights, locations, scales = model(values)
    torch_density = (
        logistic_mixture_log_density(weights, locations, scales, targets)
        .detach()
        .numpy()
        .transpose(0, 2, 1)
    )
    numpy_weights = weights.detach().numpy().transpose(0, 3, 1, 2)
    numpy_locations = locations.detach().numpy().transpose(0, 3, 1, 2)
    numpy_scales = scales.detach().numpy().transpose(0, 3, 1, 2)
    numpy_targets = targets.numpy().transpose(0, 2, 1)
    numpy_density = numpy_logistic_mixture_log_density(
        numpy_weights,
        numpy_locations,
        numpy_scales,
        numpy_targets,
    )

    np.testing.assert_allclose(torch_density, numpy_density, atol=5e-7, rtol=0.0)
    probabilities = numpy_hurdle_probabilities(
        numpy_weights,
        numpy_locations,
        numpy_scales,
        np.full(len(HORIZONS_MINUTES), -0.5),
        np.full(len(HORIZONS_MINUTES), 0.5),
    )
    np.testing.assert_allclose(
        np.sum(probabilities, axis=-1), 1.0, atol=1e-7, rtol=0.0
    )


def test_logistic_density_has_finite_extreme_tail_gradients() -> None:
    logits = torch.zeros((2, 4, 3, 8), requires_grad=True)
    locations = torch.zeros((2, 4, 3, 8), requires_grad=True)
    raw_scales = torch.zeros((2, 4, 3, 8), requires_grad=True)
    weights = torch.softmax(logits, dim=2)
    scales = 0.05 + 5.95 * torch.sigmoid(raw_scales)
    targets = torch.full((2, 4, 8), 500.0)
    targets[..., ::2] = -500.0

    loss = -logistic_mixture_log_density(
        weights, locations, scales, targets
    ).mean()
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert locations.grad is not None and torch.isfinite(locations.grad).all()
    assert raw_scales.grad is not None and torch.isfinite(raw_scales.grad).all()


def test_pairwise_loss_prefers_the_correct_temporal_order() -> None:
    target = torch.arange(40, dtype=torch.float32).reshape(1, 1, -1)
    correct = target.clone()
    reversed_prediction = torch.flip(target, dims=(-1,))

    assert pairwise_expected_return_rank_loss(
        correct, target, offset=4
    ) < pairwise_expected_return_rank_loss(
        reversed_prediction, target, offset=4
    )


def _replay_dataset() -> MinuteTemporalDataset:
    timestamps = 16
    targets = np.zeros(
        (timestamps, len(SYMBOLS), len(HORIZONS_MINUTES)), dtype=np.float32
    )
    targets[0, 0, 0] = 20.0
    masks = {
        "training": np.zeros(timestamps, dtype=bool),
        "early_stop": np.zeros(timestamps, dtype=bool),
        "calibration": np.zeros(timestamps, dtype=bool),
        "viability": np.ones(timestamps, dtype=bool),
    }
    return MinuteTemporalDataset(
        feature_names=tuple(f"feature_{index}" for index in range(FEATURE_COUNT)),
        timestamps_ms=np.arange(timestamps, dtype=np.int64) * 300_000,
        features=np.zeros(
            (timestamps, len(SYMBOLS), FEATURE_COUNT), dtype=np.float32
        ),
        signed_target_bps=targets,
        role_masks=masks,
        feature_stream_sha256="a" * 64,
        target_stream_sha256="b" * 64,
        dataset_sha256="c" * 64,
        source_evidence={},
    )


def _trade(*, realized_target_bps: float = 20.0) -> MinuteMixtureTrade:
    return MinuteMixtureTrade(
        trade_id="round48-test-trade",
        candidate_id="single_logistic_tcn",
        symbol="BTCUSDT",
        symbol_index=0,
        decision_index=0,
        decision_time_ms=0,
        exit_time_ms=16 * 60_000,
        side=1,
        horizon_minutes=15,
        worst_seed_profit_probability=0.6,
        worst_seed_expected_net_bps=8.0,
        predicted_ensemble_mean_bps=20.0,
        realized_signed_target_bps=realized_target_bps,
    )


def test_replay_reloads_target_and_applies_base_and_stress_costs() -> None:
    dataset = _replay_dataset()
    base = replay_fixed_trades(
        dataset,
        (_trade(),),
        candidate_id="single_logistic_tcn",
        scenario="base",
        execution_charge_bps=12.0,
    )
    stress = replay_fixed_trades(
        dataset,
        (_trade(),),
        candidate_id="single_logistic_tcn",
        scenario="stress",
        execution_charge_bps=16.0,
    )

    assert base.trade_outcomes[0]["realized_net_bps"] == 8.0
    assert stress.trade_outcomes[0]["realized_net_bps"] == 4.0
    with pytest.raises(RuntimeError, match="target or overlap"):
        replay_fixed_trades(
            dataset,
            (_trade(realized_target_bps=21.0),),
            candidate_id="single_logistic_tcn",
            scenario="base",
            execution_charge_bps=12.0,
        )


def test_temporal_scalers_preserve_exact_ordinary_operations() -> None:
    rng = np.random.default_rng(481)
    features = rng.normal(size=(8, 3, FEATURE_COUNT)).astype(np.float32)
    targets = rng.normal(size=(8, 3, len(HORIZONS_MINUTES))).astype(np.float32)
    components = rng.normal(size=(8, 3, len(HORIZONS_MINUTES), 3)).astype(np.float32)
    dataset = _replay_dataset()
    dataset = replace(
        dataset,
        timestamps_ms=dataset.timestamps_ms[:8],
        features=features,
        signed_target_bps=targets,
        role_masks={"training": np.arange(8) < 4},
    )
    feature = fit_robust_feature_scaler(dataset)
    target = fit_robust_target_scaler(dataset)
    med, scale = feature.median, feature.scaled_iqr
    tmed, tscale = target.median_bps, target.scaled_iqr_bps
    np.testing.assert_array_equal(
        feature.transform(features),
        np.clip(
            (features.astype(np.float64) - med.reshape(1, 1, -1))
            / scale.reshape(1, 1, -1),
            -12.0,
            12.0,
        ).astype(np.float32),
    )
    np.testing.assert_array_equal(
        target.normalize(targets),
        ((targets - tmed.reshape(1, 1, -1)) / tscale.reshape(1, 1, -1)).astype(
            np.float32
        ),
    )
    np.testing.assert_array_equal(
        target.denormalize_locations(components),
        (components * tscale.reshape(1, 1, -1, 1) + tmed.reshape(1, 1, -1, 1)).astype(
            np.float32
        ),
    )
    positive = np.abs(components) + 0.1
    np.testing.assert_array_equal(
        target.denormalize_scales(positive),
        (positive * tscale.reshape(1, 1, -1, 1)).astype(np.float32),
    )
    short, long = target.normalized_thresholds(12.0)
    np.testing.assert_array_equal(short, ((-12.0 - tmed) / tscale).astype(np.float32))
    np.testing.assert_array_equal(long, ((12.0 - tmed) / tscale).astype(np.float32))


def test_temporal_scaler_rejects_unqualified_feature_evidence() -> None:
    scaler = RobustFeatureScaler(np.zeros(2), np.ones(2))
    values = np.ones((2, 3, 2))
    for bad in (
        values.tolist(),
        values.astype(bool),
        values[..., 0],
        values[..., :1],
        np.full_like(values, np.inf),
        np.ma.array(values, mask=values == 1.0),
    ):
        with pytest.raises(ValueError, match="standardized features"):
            scaler.transform(bad)
    for invalid in (
        RobustFeatureScaler(np.zeros(1), np.ones(2)),
        RobustFeatureScaler(np.zeros(2), np.zeros(2)),
        RobustFeatureScaler(np.full(2, np.nan), np.ones(2)),
        RobustFeatureScaler(np.zeros(2), np.full(2, np.inf)),
        RobustFeatureScaler(np.zeros(2, dtype=int), np.ones(2)),
    ):
        with pytest.raises(ValueError, match="scaler parameters"):
            invalid.transform(values)
    # Finite extreme values still have a representable clipped feature result.
    clipped = RobustFeatureScaler(np.array([-1e308]), np.ones(1)).transform(
        np.full((1, 1, 1), 1e308)
    )
    np.testing.assert_array_equal(clipped, np.full((1, 1, 1), 12.0, dtype=np.float32))


def test_temporal_scaler_rejects_unqualified_target_evidence() -> None:
    horizons = len(HORIZONS_MINUTES)
    scaler = RobustTargetScaler(np.zeros(horizons), np.ones(horizons))
    targets = np.ones((2, 3, horizons))
    components = np.ones((2, 3, horizons, 3))
    for bad in (
        targets[..., :1],
        np.full_like(targets, np.nan),
        np.full_like(targets, 1e100),
    ):
        with pytest.raises(ValueError, match="target"):
            scaler.normalize(bad)
    for bad in (
        components[:, :, :1],
        np.full_like(components, np.inf),
        np.full_like(components, 1e100),
    ):
        with pytest.raises(ValueError, match="locations"):
            scaler.denormalize_locations(bad)
    for bad in (
        components[:, :, :1],
        np.full_like(components, np.inf),
        np.full_like(components, 1e100),
        np.zeros_like(components),
        np.full_like(components, 1e-100),
    ):
        with pytest.raises(ValueError, match="scales"):
            scaler.denormalize_scales(bad)
    for bad in (-1.0, True, np.nan, 1e100):
        with pytest.raises(ValueError, match="threshold"):
            scaler.normalized_thresholds(bad)


def test_temporal_scaler_fits_only_actual_nonempty_training_support() -> None:
    dataset = _replay_dataset()
    mask = np.arange(dataset.timestamps) < 4
    dataset = replace(dataset, role_masks={"training": mask})
    # Untouched later rows do not contribute to either fitted scaler.
    dataset.features[~mask] = np.nan
    dataset.signed_target_bps[~mask] = np.nan
    assert np.isfinite(fit_robust_feature_scaler(dataset).median).all()
    assert np.isfinite(fit_robust_target_scaler(dataset).median_bps).all()
    for invalid in (
        mask.astype(int),
        np.zeros_like(mask),
        mask[:-1],
        np.ma.array(mask, mask=np.ones_like(mask)),
    ):
        bad = replace(dataset, role_masks={"training": invalid})
        with pytest.raises(ValueError, match="training scaler"):
            fit_robust_feature_scaler(bad)
        with pytest.raises(ValueError, match="training scaler"):
            fit_robust_target_scaler(bad)
    dataset.features[0, 0, 0] = np.inf
    dataset.signed_target_bps[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="training scaler"):
        fit_robust_feature_scaler(dataset)
    with pytest.raises(ValueError, match="training scaler"):
        fit_robust_target_scaler(dataset)


def test_minute_replay_requires_exact_shared_source_admission() -> None:
    dataset = _replay_dataset()
    trade = _trade()
    kwargs = {
        "candidate_id": "single_logistic_tcn",
        "scenario": "base",
        "execution_charge_bps": 12.0,
    }
    for changes, reason in (
        ({"trade_id": ""}, "ownership"),
        ({"side": True}, "ownership"),
        ({"horizon_minutes": 20}, "ownership"),
        ({"realized_signed_target_bps": float("nan")}, "target or overlap"),
        ({"exit_time_ms": 17 * 60_000}, "target or overlap"),
    ):
        with pytest.raises(RuntimeError, match=reason):
            replay_fixed_trades(dataset, (replace(trade, **changes),), **kwargs)
    with pytest.raises(RuntimeError, match="ownership"):
        replay_fixed_trades(dataset, (trade, trade), **kwargs)
    for changes, reason in (
        ({"candidate_id": ""}, "candidate identity"),
        ({"scenario": "unknown"}, "scenario"),
        ({"scenario": []}, "scenario"),
        ({"execution_charge_bps": True}, "execution charge"),
    ):
        with pytest.raises(ValueError, match=reason):
            replay_fixed_trades(dataset, (), **(kwargs | changes))
    with pytest.raises(RuntimeError, match="target-to-replay identity"):
        replay_fixed_trades(dataset, (), **(kwargs | {"execution_charge_bps": 16.0}))
    with pytest.raises(ValueError, match="ordered sequence"):
        replay_fixed_trades(dataset, iter((trade,)), **kwargs)
    with pytest.raises(ValueError, match="no evaluation timeline"):
        replay_fixed_trades(
            replace(
                dataset,
                role_masks={"viability": np.zeros(dataset.timestamps, dtype=bool)},
            ),
            (),
            **kwargs,
        )


def test_minute_replay_binds_each_horizon_and_exact_booking_clock() -> None:
    dataset = _replay_dataset()
    dataset.signed_target_bps[0, 0, 1] = 30.0
    trade = replace(
        _trade(),
        horizon_minutes=30,
        exit_time_ms=31 * 60_000,
        realized_signed_target_bps=30.0,
    )
    kwargs = {
        "candidate_id": "single_logistic_tcn",
        "scenario": "base",
        "execution_charge_bps": 12.0,
    }
    result = replay_fixed_trades(dataset, (trade,), **kwargs)
    assert result.trade_outcomes[0]["realized_net_bps"] == 18.0
    assert result.trade_outcomes[0]["booked_time_ms"] == 35 * 60_000
    shifted = replace(dataset, timestamps_ms=dataset.timestamps_ms + 60_000)
    with pytest.raises(RuntimeError, match="books outside"):
        replay_fixed_trades(
            shifted,
            (replace(trade, decision_time_ms=60_000, exit_time_ms=32 * 60_000),),
            **kwargs,
        )


def test_minute_replay_checks_derived_base_identity_at_float_boundary() -> None:
    dataset = _replay_dataset()
    signed = dataset.signed_target_bps.astype(np.float64)
    signed[0, 0, 0] = 1e7
    with pytest.raises(RuntimeError, match="target-to-replay identity"):
        replay_fixed_trades(
            replace(dataset, signed_target_bps=signed),
            (_trade(realized_target_bps=1e7),),
            candidate_id="single_logistic_tcn",
            scenario="base",
            execution_charge_bps=12.0 + 1e-6,
        )


def test_minute_temporal_stream_digest_retains_the_nul_header() -> None:
    import hashlib
    from simple_ai_trading.minute_logistic_mixture_tcn_model import _stream_array_sha256

    array = np.arange(120, dtype=np.float32).reshape(5, 4, 6).transpose(1, 0, 2)
    digest = hashlib.sha256(b"retained\0")
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes(order="C"))
    assert (
        _stream_array_sha256(array, label="retained", chunk_rows=1)
        == digest.hexdigest()
    )
    assert (
        _stream_array_sha256(array, label="retained", chunk_rows=3)
        == digest.hexdigest()
    )
    with pytest.raises(ValueError, match="chunk row count"):
        _stream_array_sha256(array, label="retained", chunk_rows=-1)
    with pytest.raises(ValueError, match="stream identity"):
        _stream_array_sha256(np.array(1), label="retained")


def _temporal_source_fixture():
    from simple_ai_trading.derivatives_hurdle_data import DerivativesHurdleDataset

    timestamps = 4
    rows = timestamps * len(SYMBOLS)
    masks = {
        role: np.tile(np.arange(timestamps) == index, len(SYMBOLS))
        for index, role in enumerate(
            ("training", "early_stop", "calibration", "viability")
        )
    }
    return DerivativesHurdleDataset(
        feature_names=tuple(f"feature-{index}" for index in range(FEATURE_COUNT)),
        price_flow_feature_count=FEATURE_COUNT,
        features=np.arange(rows * FEATURE_COUNT, dtype=np.float32).reshape(
            rows, FEATURE_COUNT
        ),
        decision_time_ms=np.tile(
            np.arange(timestamps, dtype=np.int64) * 300_000, len(SYMBOLS)
        ),
        symbol_index=np.repeat(np.arange(len(SYMBOLS), dtype=np.int8), timestamps),
        target_class={},
        long_net_utility_bps={
            horizon: np.full(rows, horizon, dtype=np.float32)
            for horizon in HORIZONS_MINUTES
        },
        short_net_utility_bps={},
        funding_cash_flow_bps={},
        role_masks={max(HORIZONS_MINUTES): masks},
        source_evidence=SimpleNamespace(
            asdict=lambda: {"source_certificate_sha256": "a" * 64}
        ),
        source_exclusions={},
    )


def test_minute_source_grid_preserves_exact_temporal_view_and_labels() -> None:
    source = _temporal_source_fixture()
    result = build_minute_temporal_dataset(source)
    assert np.shares_memory(result.features, source.features)
    np.testing.assert_array_equal(result.timestamps_ms, np.arange(4) * 300_000)
    np.testing.assert_array_equal(
        result.features, source.features.reshape(3, 4, FEATURE_COUNT).transpose(1, 0, 2)
    )
    np.testing.assert_array_equal(
        result.signed_target_bps[0, 0], np.asarray(HORIZONS_MINUTES) + 12.0
    )
    assert result.dataset_sha256 == build_minute_temporal_dataset(source).dataset_sha256


def test_minute_source_grid_rejects_inexact_clock_symbol_and_feature_evidence() -> None:
    source = _temporal_source_fixture()
    shifted = source.decision_time_ms.copy()
    shifted[-1] += 1
    unordered = np.tile(np.array([0, 600_000, 300_000, 900_000]), 3)
    for changes, reason in (
        ({"features": source.features.ravel()}, "feature dimensions"),
        ({"features": source.features[:0]}, "rows do not divide"),
        (
            {"decision_time_ms": source.decision_time_ms.astype(float)},
            "clock or symbol",
        ),
        ({"decision_time_ms": shifted}, "timestamps differ"),
        ({"decision_time_ms": unordered}, "decision clock"),
        ({"symbol_index": np.zeros_like(source.symbol_index)}, "symbol blocks"),
        ({"feature_names": ("duplicate",) * FEATURE_COUNT}, "feature count or names"),
        ({"features": np.full_like(source.features, np.nan)}, "features are nonfinite"),
    ):
        with pytest.raises(ValueError, match=reason):
            build_minute_temporal_dataset(replace(source, **changes))


def test_minute_source_grid_rejects_inexact_targets_roles_and_certificate() -> None:
    source = _temporal_source_fixture()
    horizon = HORIZONS_MINUTES[0]
    for bad, reason in (
        (np.ones(source.rows, dtype=bool), "source targets"),
        (np.ones(source.rows - 1), "target dimensions"),
        (np.full(source.rows, np.inf), "signed targets"),
    ):
        with pytest.raises(ValueError, match=reason):
            build_minute_temporal_dataset(
                replace(
                    source,
                    long_net_utility_bps=source.long_net_utility_bps | {horizon: bad},
                )
            )
    key = max(HORIZONS_MINUTES)
    masks = source.role_masks[key]
    differing = masks["training"].copy()
    differing[-1] = True
    for bad, reason in (
        (masks["training"].astype(int), "role mask evidence"),
        (differing, "differs across symbols"),
        (np.zeros(source.rows, dtype=bool), "role mask is empty"),
        (masks["early_stop"], "roles overlap"),
    ):
        with pytest.raises(ValueError, match=reason):
            build_minute_temporal_dataset(
                replace(source, role_masks={key: masks | {"training": bad}})
            )
    with pytest.raises(ValueError, match="certificate digest"):
        build_minute_temporal_dataset(
            replace(
                source,
                source_evidence=SimpleNamespace(
                    asdict=lambda: {"source_certificate_sha256": "g" * 64}
                ),
            )
        )
