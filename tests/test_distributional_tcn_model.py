from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest
import torch

from simple_ai_trading.cross_asset_cost_data import SYMBOLS
from simple_ai_trading.distributional_tcn_model import (
    BASE_ONE_WAY_COST_BPS,
    HORIZONS,
    QUANTILES,
    STRESS_ONE_WAY_COST_BPS,
    DistributionalDataset,
    DistributionalTCN,
    ExplicitAdamW,
    FeatureScaler,
    TargetScaler,
    build_distributional_dataset,
    compounded_forward_returns,
    economic_gate,
    fit_feature_scaler,
    fit_target_scaler,
    pinball_loss,
    replay_planned_trades,
    role_mask,
    select_planned_trades,
)
from simple_ai_trading.stateful_turnover_model import StatefulHourlyDataset


def _timestamp_ms(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() * 1_000)


def _evaluation_dataset(hours: int = 120, hourly_bps: float = 20.0) -> DistributionalDataset:
    timestamps = _timestamp_ms("2024-10-01T00:00:00") + np.arange(
        hours, dtype=np.int64
    ) * 3_600_000
    hourly = np.full((hours, len(SYMBOLS)), hourly_bps, dtype=np.float32)
    forward = compounded_forward_returns(hourly)
    features = np.zeros((hours, len(SYMBOLS), 71), dtype=np.float32)
    return DistributionalDataset(
        feature_names=tuple(f"feature_{index}" for index in range(71)),
        timestamps_ms=timestamps,
        features=features,
        hourly_return_bps=hourly,
        forward_return_bps=forward,
        dataset_sha256="a" * 64,
    )


def test_compounded_forward_returns_are_exact_and_past_independent() -> None:
    hourly = np.asarray(
        [
            [100.0, 0.0, -50.0],
            [200.0, 100.0, 50.0],
            [-100.0, 200.0, 25.0],
            [50.0, -100.0, 10.0],
        ]
    )
    result = compounded_forward_returns(hourly, horizons=(1, 4))
    assert result.shape == (4, 3, 2)
    assert np.array_equal(result[:, :, 0], hourly.astype(np.float32))
    expected = 10_000.0 * (np.prod(1.0 + hourly[:, 0] / 10_000.0) - 1.0)
    assert result[0, 0, 1] == pytest.approx(expected, abs=1e-5)
    assert np.isnan(result[1:, :, 1]).all()


def test_compounded_forward_returns_reject_invalid_wealth_path() -> None:
    hourly = np.zeros((4, len(SYMBOLS)), dtype=np.float64)
    hourly[0, 0] = -10_000.0
    with pytest.raises(ValueError, match="cannot be compounded"):
        compounded_forward_returns(hourly, horizons=(1,))


def _stateful_source(hours=30) -> StatefulHourlyDataset:
    times = _timestamp_ms("2024-10-01T00:00:00") + np.arange(
        hours, dtype=np.int64
    ) * 3_600_000
    features = np.arange(hours * len(SYMBOLS) * 71, dtype=np.float32).reshape(
        hours * len(SYMBOLS), 71
    )
    target = np.arange(hours * len(SYMBOLS), dtype=np.float32)
    source = StatefulHourlyDataset(
        feature_names=tuple(f"feature_{index}" for index in range(71)),
        baseline_features=features,
        augmented_features=np.column_stack(
            (features, np.zeros((features.shape[0], 6), dtype=np.float32))
        ),
        decision_time_ms=np.repeat(times, len(SYMBOLS)),
        symbol_index=np.tile(np.arange(len(SYMBOLS), dtype=np.int8), hours),
        signed_pre_transition_utility_bps=target,
        funding_cash_flow_bps=np.zeros(target.size, dtype=np.float32),
        source_evidence=None,  # type: ignore[arg-type]
        dataset_sha256="b" * 64,
    )
    return source


def test_stateful_source_is_reshaped_without_symbol_or_time_drift() -> None:
    source = _stateful_source()
    dataset = build_distributional_dataset(source)
    assert dataset.features.shape == (30, len(SYMBOLS), 71)
    assert np.array_equal(
        dataset.features.reshape(source.baseline_features.shape),
        source.baseline_features,
    )
    assert np.array_equal(
        dataset.hourly_return_bps.ravel(), source.signed_pre_transition_utility_bps
    )
    assert len(dataset.dataset_sha256) == 64


def test_scalers_use_selected_rows_and_preserve_horizon_axis() -> None:
    dataset = _evaluation_dataset()
    dataset.features[:60] = 2.0
    mask = np.zeros(dataset.timestamps, dtype=bool)
    mask[:60] = True
    feature_scaler = fit_feature_scaler(dataset, mask)
    assert np.allclose(feature_scaler.mean, 2.0)
    transformed = feature_scaler.transform(dataset.features)
    assert np.allclose(transformed[:60], 0.0)

    target_scaler = fit_target_scaler(dataset, mask)
    normalized = target_scaler.normalize(dataset.forward_return_bps[:20])
    predictions = np.repeat(normalized[..., None], len(QUANTILES), axis=-1)
    restored = target_scaler.denormalize(predictions)
    assert restored.shape == predictions.shape
    assert np.allclose(
        restored,
        np.repeat(dataset.forward_return_bps[:20, ..., None], len(QUANTILES), axis=-1),
        equal_nan=True,
    )


def test_tcn_is_causal_and_quantiles_cannot_cross() -> None:
    torch.manual_seed(44)
    model = DistributionalTCN(dropout=0.0).eval()
    left = torch.randn(2, 71, 180)
    right = left.clone()
    right[:, :, 121:] += 100.0
    with torch.no_grad():
        left_prediction = model(left)
        right_prediction = model(right)
    assert left_prediction.shape == (2, len(HORIZONS), len(QUANTILES), 180)
    assert torch.equal(left_prediction[..., :121], right_prediction[..., :121])
    assert bool(torch.all(torch.diff(left_prediction, dim=2) >= 0.0))


def test_pinball_loss_is_zero_for_exact_quantiles() -> None:
    targets = torch.zeros(3, len(HORIZONS), 20)
    predictions = torch.zeros(3, len(HORIZONS), len(QUANTILES), 20)
    assert pinball_loss(predictions, targets).item() == 0.0


def test_explicit_adamw_matches_torch_non_foreach_update() -> None:
    left = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
    right = torch.nn.Parameter(left.detach().clone())
    explicit = ExplicitAdamW(
        (left,),
        learning_rate=1e-3,
        weight_decay=1e-4,
    )
    reference = torch.optim.AdamW(
        (right,),
        lr=1e-3,
        weight_decay=1e-4,
        foreach=False,
    )
    for gradient in (
        torch.tensor([0.25, -0.5]),
        torch.tensor([-0.75, 0.125]),
        torch.tensor([0.5, 0.5]),
    ):
        left.grad = gradient.clone()
        right.grad = gradient.clone()
        explicit.step()
        reference.step()
        explicit.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
    assert torch.allclose(left, right, rtol=1e-6, atol=1e-7)


def test_planned_ledger_is_nonoverlapping_and_stress_only_reprices() -> None:
    dataset = _evaluation_dataset()
    predictions = np.empty(
        (
            dataset.timestamps,
            len(SYMBOLS),
            len(HORIZONS),
            len(QUANTILES),
        ),
        dtype=np.float32,
    )
    predictions[..., 0] = 15.0
    predictions[..., 1] = 20.0
    predictions[..., 2] = 25.0
    predictions[..., 3] = 30.0
    predictions[..., 4] = 40.0
    trades = select_planned_trades(dataset, predictions)
    assert trades
    assert all(trade.side == 1 and trade.horizon_hours == 1 for trade in trades)
    by_symbol: dict[str, list[int]] = {symbol: [] for symbol in SYMBOLS}
    for trade in trades:
        by_symbol[trade.symbol].append(trade.decision_index)
    assert all(len(values) == len(set(values)) for values in by_symbol.values())

    base = replay_planned_trades(
        dataset,
        trades,
        scenario="base",
        one_way_cost_bps=BASE_ONE_WAY_COST_BPS,
    )
    stress = replay_planned_trades(
        dataset,
        trades,
        scenario="stress",
        one_way_cost_bps=STRESS_ONE_WAY_COST_BPS,
    )
    assert [trade.trade_id for trade in base.trades] == [
        trade.trade_id for trade in stress.trades
    ]
    expected_delta = (
        2.0
        * (STRESS_ONE_WAY_COST_BPS - BASE_ONE_WAY_COST_BPS)
        * len(trades)
        * (1.0 / len(SYMBOLS))
    )
    assert np.sum(base.portfolio_return_bps - stress.portfolio_return_bps) == pytest.approx(
        expected_delta
    )
    assert stress.metrics["total_net_return_fraction"] < base.metrics[
        "total_net_return_fraction"
    ]


def test_planner_abstains_when_lower_quartile_cannot_cover_cost() -> None:
    dataset = _evaluation_dataset()
    predictions = np.zeros(
        (
            dataset.timestamps,
            len(SYMBOLS),
            len(HORIZONS),
            len(QUANTILES),
        ),
        dtype=np.float32,
    )
    predictions[..., 0] = -5.0
    predictions[..., 1] = 5.0
    predictions[..., 2] = 6.0
    predictions[..., 3] = 7.0
    predictions[..., 4] = 8.0
    assert select_planned_trades(dataset, predictions) == ()


def test_role_mask_purges_incomplete_twenty_four_hour_targets() -> None:
    dataset = _evaluation_dataset(hours=72)
    mask = role_mask(dataset, "evaluation")
    assert np.count_nonzero(mask) == 49
    assert np.flatnonzero(mask)[-1] == 48


def test_economic_gate_remains_fail_closed_after_forecast_failure() -> None:
    dataset = _evaluation_dataset()
    stress = replay_planned_trades(
        dataset,
        (),
        scenario="stress",
        one_way_cost_bps=STRESS_ONE_WAY_COST_BPS,
    )
    gate = economic_gate(forecast_gate_passed=False, stress=stress)
    assert gate["passed"] is False
    assert gate["promotion_permitted"] is False
    assert "forecast_gate_failed" in gate["reasons"]


def test_target_scaler_rejects_wrong_axes() -> None:
    scaler = TargetScaler(
        center_bps=np.zeros(len(HORIZONS)),
        scale_bps=np.ones(len(HORIZONS)),
    )
    with pytest.raises(ValueError, match="normalization dimensions"):
        scaler.normalize(np.zeros((10, 3)))
    with pytest.raises(ValueError, match="denormalization dimensions"):
        scaler.denormalize(np.zeros((10, len(QUANTILES), len(HORIZONS))))


def test_distributional_source_requires_actual_complete_native_grid():
    source = _stateful_source()
    for changed in (
        {"decision_time_ms": source.decision_time_ms.astype(np.float64)},
        {"decision_time_ms": source.decision_time_ms.tolist()},
        {"symbol_index": np.ma.array(source.symbol_index, mask=True)},
        {"symbol_index": source.symbol_index.astype(bool)},
        {"baseline_features": np.ma.array(source.baseline_features, mask=True)},
        {
            "signed_pre_transition_utility_bps": source.signed_pre_transition_utility_bps[
                :, None
            ]
        },
        {"feature_names": ("duplicated",) * 71},
        {"feature_names": tuple(range(71))},
        {"feature_names": source.feature_names[:-1]},
        {"decision_time_ms": source.decision_time_ms[:-1]},
        {
            "decision_time_ms": source.decision_time_ms
            + (2**63 - 1 - int(source.decision_time_ms[-1]))
        },
        {"baseline_features": np.full(source.baseline_features.shape, 1e100)},
    ):
        with pytest.raises(ValueError):
            build_distributional_dataset(replace(source, **changed))
    with pytest.raises(ValueError):
        build_distributional_dataset(object())
    with pytest.raises(ValueError):
        build_distributional_dataset(_stateful_source(hours=1))
    native_clock = replace(
        source, decision_time_ms=source.decision_time_ms.astype(np.uint64)
    )
    result = build_distributional_dataset(native_clock)
    assert result.timestamps_ms.dtype == np.uint64
    assert np.array_equal(
        result.timestamps_ms, source.decision_time_ms[:: len(SYMBOLS)]
    )


def test_compounded_targets_require_actual_native_inputs_and_finite_storage():
    hourly = np.zeros((4, len(SYMBOLS)), dtype=np.float64)
    for invalid in (
        hourly.tolist(),
        np.ma.array(hourly, mask=True),
        hourly.astype(bool),
        hourly.astype(complex),
        np.empty((0, len(SYMBOLS))),
        np.zeros((4, 1)),
        np.full(hourly.shape, 2**60 + 1, dtype=np.int64),
        np.full(hourly.shape, np.inf),
        np.full(hourly.shape, 1e30),
    ):
        with pytest.raises(ValueError):
            compounded_forward_returns(invalid, horizons=(4,))
    for invalid in ((), (True,), (1.0,), (-1,), (5,), "1", np.array([1])):
        with pytest.raises(ValueError):
            compounded_forward_returns(hourly, horizons=invalid)
    values = np.arange(12, dtype=np.float32).reshape(3, 4).T
    result = compounded_forward_returns(values, horizons=[4, 1, 1])
    expected = compounded_forward_returns(values.astype(np.float64), horizons=(4, 1, 1))
    np.testing.assert_array_equal(result, expected)


def test_distributional_roles_require_exact_clock_and_target_grid():
    dataset = _evaluation_dataset()
    expected = role_mask(dataset, "evaluation")
    assert np.array_equal(
        role_mask(
            replace(dataset, timestamps_ms=dataset.timestamps_ms.astype(np.uint64)),
            "evaluation",
        ),
        expected,
    )
    for changes in (
        {"timestamps_ms": dataset.timestamps_ms.tolist()},
        {"timestamps_ms": dataset.timestamps_ms.astype(np.float64)},
        {"timestamps_ms": np.ma.array(dataset.timestamps_ms, mask=True)},
        {
            "timestamps_ms": dataset.timestamps_ms
            + (2**63 - 1 - int(dataset.timestamps_ms[-1]))
        },
        {"timestamps_ms": dataset.timestamps_ms + np.arange(dataset.timestamps)},
        {"forward_return_bps": np.ma.array(dataset.forward_return_bps, mask=True)},
        {"forward_return_bps": dataset.forward_return_bps[..., :-1]},
        {"forward_return_bps": np.full(dataset.forward_return_bps.shape, np.nan)},
    ):
        with pytest.raises(ValueError):
            role_mask(replace(dataset, **changes), "evaluation")
    with pytest.raises(KeyError):
        role_mask(dataset, "unknown")
    with pytest.raises(KeyError):
        role_mask(dataset, np.array(["evaluation"]))
    with pytest.raises(ValueError):
        role_mask(object(), "evaluation")


def test_distributional_scalers_reject_malformed_parameters_and_values():
    shape = (2, len(HORIZONS))
    values = np.ones(shape)
    valid = np.ones(len(HORIZONS))
    for mean, scale in (
        (valid.tolist(), valid),
        (np.array([]), np.array([])),
        (valid, valid[:-1]),
        (np.full(valid.shape, np.inf), valid),
        (valid, np.zeros_like(valid)),
        (valid, np.full(valid.shape, np.nan)),
    ):
        with pytest.raises(ValueError):
            FeatureScaler(mean, scale).transform(values)
        with pytest.raises(ValueError):
            TargetScaler(mean, scale).normalize(values)
        with pytest.raises(ValueError):
            TargetScaler(mean, scale).denormalize(values[..., None])
    with pytest.raises(ValueError):
        TargetScaler(valid[:-1], valid[:-1]).normalize(values)
    feature = FeatureScaler(valid, valid)
    target = TargetScaler(valid, valid)
    for item in (
        values.tolist(),
        np.array(1),
        np.ma.array(values, mask=True),
        values.astype(bool),
        np.full(shape, np.inf),
    ):
        with pytest.raises(ValueError):
            feature.transform(item)
        with pytest.raises(ValueError):
            target.normalize(item)
    with pytest.raises(ValueError):
        feature.transform(values[:, :-1])
    with pytest.raises(ValueError):
        target.denormalize(values[0])
    with pytest.raises(ValueError):
        target.denormalize(np.full((*shape, 1), np.inf))
    with pytest.raises(ValueError):
        FeatureScaler(-np.full(valid.shape, 1e308), valid).transform(
            np.full(shape, 1e308)
        )
    with pytest.raises(ValueError):
        target.normalize(np.full(shape, 1e100))
    with pytest.raises(ValueError):
        TargetScaler(valid, np.full(valid.shape, 1e308)).denormalize(
            np.full((*shape, 1), 2.0)
        )
    with pytest.raises(ValueError):
        target.normalize(np.full(shape, -np.inf))
    integer = TargetScaler(
        np.zeros(len(HORIZONS), dtype=np.int64), np.ones(len(HORIZONS), dtype=np.int64)
    )
    assert np.array_equal(integer.normalize(values), values.astype(np.float32))
    with pytest.raises(ValueError):
        FeatureScaler(np.full(valid.shape, 2**60 + 1, dtype=np.int64), valid).transform(
            values
        )
    nan_values = values.copy()
    nan_values[0, 0] = np.nan
    assert np.isnan(target.normalize(nan_values)[0, 0])
    assert np.isnan(target.denormalize(nan_values[..., None])[0, 0, 0])


def test_distributional_scaler_fits_only_actual_finite_selected_rows():
    dataset = _evaluation_dataset()
    mask = np.arange(dataset.timestamps) < 20
    for fit in (fit_feature_scaler, fit_target_scaler):
        for invalid in (
            mask.tolist(),
            mask.astype(int),
            mask[:-1],
            np.zeros_like(mask),
            np.ma.array(mask, mask=True),
        ):
            with pytest.raises(ValueError):
                fit(dataset, invalid)
        with pytest.raises(ValueError):
            fit(object(), mask)
        with pytest.raises(ValueError):
            fit(
                replace(dataset, timestamps_ms=dataset.timestamps_ms.astype(float)),
                mask,
            )
    for changes in (
        {"features": dataset.features[:, :1]},
        {"features": dataset.features[..., :0]},
        {"features": np.ma.array(dataset.features, mask=True)},
        {"features": np.full(dataset.features.shape, np.inf)},
        {"features": np.full(dataset.features.shape, 1e308)},
    ):
        with pytest.raises(ValueError):
            fit_feature_scaler(replace(dataset, **changes), mask)
    for changes in (
        {"forward_return_bps": dataset.forward_return_bps[..., :-1]},
        {"forward_return_bps": np.ma.array(dataset.forward_return_bps, mask=True)},
        {"forward_return_bps": np.full(dataset.forward_return_bps.shape, np.nan)},
        {"forward_return_bps": np.full(dataset.forward_return_bps.shape, 1e308)},
    ):
        with pytest.raises(ValueError):
            fit_target_scaler(replace(dataset, **changes), mask)
    dataset.features[20:] = np.nan
    dataset.forward_return_bps[20:] = np.nan
    assert np.isfinite(fit_feature_scaler(dataset, mask).mean).all()
    assert np.isfinite(fit_target_scaler(dataset, mask).center_bps).all()


def _qualified_synthetic_forecasts(dataset):
    predictions = np.empty(
        (dataset.timestamps, len(SYMBOLS), len(HORIZONS), len(QUANTILES)),
        dtype=np.float32,
    )
    predictions[...] = [15.0, 20.0, 25.0, 30.0, 40.0]
    return predictions


def test_distributional_planner_requires_contiguous_exact_forecast_grid():
    dataset = _evaluation_dataset()
    predictions = _qualified_synthetic_forecasts(dataset)
    expected = select_planned_trades(dataset, predictions)
    assert expected == select_planned_trades(dataset, predictions.astype(float))
    for values in (
        predictions.tolist(),
        predictions[..., :-1],
        predictions.astype(bool),
        np.ma.array(predictions, mask=True),
        np.full(predictions.shape, np.nan),
        np.full(predictions.shape, 2**60 + 1, dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            select_planned_trades(dataset, values)
    cutoff = np.flatnonzero(role_mask(dataset, "evaluation"))[-1] + 1
    predictions[cutoff:] = np.nan
    assert expected == select_planned_trades(dataset, predictions)
    dataset.forward_return_bps[10] = np.nan
    with pytest.raises(ValueError, match="contiguous"):
        select_planned_trades(dataset, predictions)
    with pytest.raises(ValueError, match="contiguous"):
        replay_planned_trades(dataset, expected, scenario="stress", one_way_cost_bps=8)


def test_distributional_replay_requires_exact_bound_trade_and_source():
    dataset = _evaluation_dataset()
    trades = select_planned_trades(dataset, _qualified_synthetic_forecasts(dataset))
    trade = trades[0]
    for changes in (
        {"symbol_index": True},
        {"symbol_index": len(SYMBOLS)},
        {"symbol": SYMBOLS[1]},
        {"decision_index": -1},
        {"decision_index": True},
        {"decision_time_ms": trade.decision_time_ms + 1},
        {"decision_time_ms": float(trade.decision_time_ms)},
        {"side": True},
        {"side": 0},
        {"horizon_hours": True},
        {"horizon_hours": 2},
        {"selected_lower_quartile_bps": np.inf},
        {"selected_lower_quartile_bps": -1},
        {"expected_after_cost_bps": 1.0},
        {"expected_after_cost_bps": True},
        {"trade_id": "0" * 64},
    ):
        with pytest.raises(ValueError):
            replay_planned_trades(
                dataset,
                (replace(trade, **changes),),
                scenario="stress",
                one_way_cost_bps=8,
            )
    for invalid in ("ledger", iter(trades), (object(),), (trade, trade)):
        with pytest.raises(ValueError):
            replay_planned_trades(
                dataset, invalid, scenario="stress", one_way_cost_bps=8
            )
    for scenario, cost in (
        ("", 8),
        (True, 8),
        ("stress", True),
        ("stress", -1),
        ("stress", np.inf),
        ("stress", 1e308),
    ):
        with pytest.raises(ValueError):
            replay_planned_trades(
                dataset, trades, scenario=scenario, one_way_cost_bps=cost
            )
    for hourly in (
        dataset.hourly_return_bps[:, :1],
        dataset.hourly_return_bps.tolist(),
        np.ma.array(dataset.hourly_return_bps, mask=True),
        np.full(dataset.hourly_return_bps.shape, np.inf),
        np.full(dataset.hourly_return_bps.shape, 2**60 + 1, dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            replay_planned_trades(
                replace(dataset, hourly_return_bps=hourly),
                trades,
                scenario="stress",
                one_way_cost_bps=8,
            )
    with pytest.raises(ValueError, match="nonfinite trade cash"):
        replay_planned_trades(
            replace(
                dataset,
                hourly_return_bps=np.full(dataset.hourly_return_bps.shape, -1e308),
            ),
            (trade,),
            scenario="stress",
            one_way_cost_bps=8e307,
        )
    last = trades[-1]
    import hashlib

    identity = hashlib.sha256(
        f"{last.symbol}|{last.decision_time_ms}|{last.side}|24".encode("ascii")
    ).hexdigest()
    with pytest.raises(ValueError, match="extends beyond evaluation"):
        replay_planned_trades(
            dataset,
            (replace(last, horizon_hours=24, trade_id=identity),),
            scenario="stress",
            one_way_cost_bps=8,
        )
    result = replay_planned_trades(
        dataset, list(trades), scenario="stress", one_way_cost_bps=0
    )
    assert result.trades == trades


def test_shared_pinball_preserves_nonzero_losses_and_rejects_broadcasting():
    from simple_ai_trading.stable_distributional_tcn_model import pinball_components

    generator = torch.Generator().manual_seed(44)
    predictions = torch.randn(
        2, len(HORIZONS), len(QUANTILES), 7, generator=generator, requires_grad=True
    )
    targets = torch.randn(2, len(HORIZONS), 7, generator=generator)
    quantiles = torch.tensor(QUANTILES).reshape(1, 1, -1, 1)
    errors = targets.unsqueeze(2) - predictions
    reference = torch.maximum(quantiles * errors, (quantiles - 1.0) * errors)
    scalar = pinball_loss(predictions, targets)
    assert torch.equal(scalar, reference.mean())
    assert torch.equal(
        pinball_components(predictions, targets), reference.mean(dim=(0, 3))
    )
    assert torch.equal(
        torch.autograd.grad(scalar, predictions)[0],
        torch.autograd.grad(reference.mean(), predictions)[0],
    )
    for loss in (pinball_loss, pinball_components):
        for forecast, target in (
            (predictions, targets[:1]),
            (predictions[:, :1], targets[:, :1]),
            (predictions[:, :, :1], targets),
            (predictions[..., :0], targets[..., :0]),
            (predictions[:0], targets[:0]),
            (predictions.detach().to(torch.int64), targets),
            (predictions, targets.to(torch.int64)),
            (predictions.detach().numpy(), targets),
            (predictions, targets.numpy()),
            (predictions, torch.empty_like(targets, device="meta")),
        ):
            with pytest.raises(ValueError):
                loss(forecast, target)


def test_shared_monotone_quantile_head_preserves_exact_widths_and_gradients():
    from simple_ai_trading.distributional_tcn_model import _monotone_quantile_stack

    generator = torch.Generator().manual_seed(579)
    for shape, axis in (((2, 4, 7), 2), ((2, 3, 4, 7), 3)):
        raw = [
            torch.randn(shape, generator=generator, requires_grad=True)
            for _ in range(5)
        ]
        median, lower_near, lower_far, upper_near, upper_far = raw
        lower = median - torch.nn.functional.softplus(lower_near)
        upper = median + torch.nn.functional.softplus(upper_near)
        expected = torch.stack(
            (
                lower - torch.nn.functional.softplus(lower_far),
                lower,
                median,
                upper,
                upper + torch.nn.functional.softplus(upper_far),
            ),
            dim=axis,
        )
        actual = _monotone_quantile_stack(*raw, dim=axis)
        assert torch.equal(actual, expected)
        assert bool(torch.all(torch.diff(actual, dim=axis) >= 0))
        for left, right in zip(
            torch.autograd.grad(actual.square().mean(), raw),
            torch.autograd.grad(expected.square().mean(), raw),
            strict=True,
        ):
            assert torch.equal(left, right)
