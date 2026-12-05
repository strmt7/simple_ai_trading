from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest
import torch

import simple_ai_trading.joint_distributional_tcn_model as joint_module
from simple_ai_trading.cross_asset_cost_data import SYMBOLS
from simple_ai_trading.distributional_tcn_model import (
    BASE_ONE_WAY_COST_BPS,
    HORIZONS,
    QUANTILES,
    STRESS_ONE_WAY_COST_BPS,
    DistributionalDataset,
    ExplicitAdamW,
    FeatureScaler,
    TargetScaler,
    compounded_forward_returns,
)
from simple_ai_trading.joint_distributional_tcn_model import (
    CANDIDATES,
    SEEDS,
    JointDistributionalTCN,
    JointForecastBundle,
    JointTCNArtifact,
    adamw_training_step,
    joint_economic_gate,
    joint_forecast_diagnostics,
    joint_pinball_loss,
    optimizer_ablation_gate,
    replay_consensus_trades,
    sam_training_step,
    select_consensus_trades,
)


def _timestamp_ms(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() * 1_000)


def _evaluation_dataset(
    hours: int = 120,
    hourly_bps: float = 20.0,
) -> DistributionalDataset:
    timestamps = (
        _timestamp_ms("2024-10-01T00:00:00")
        + np.arange(hours, dtype=np.int64) * 3_600_000
    )
    hourly = np.full((hours, len(SYMBOLS)), hourly_bps, dtype=np.float32)
    return DistributionalDataset(
        feature_names=tuple(f"feature_{index}" for index in range(71)),
        timestamps_ms=timestamps,
        features=np.zeros((hours, len(SYMBOLS), 71), dtype=np.float32),
        hourly_return_bps=hourly,
        forward_return_bps=compounded_forward_returns(hourly),
        dataset_sha256="c" * 64,
    )


def _bundle(
    dataset: DistributionalDataset,
    *,
    candidate_id: str = CANDIDATES[0],
    median_bps: float = 20.0,
) -> JointForecastBundle:
    predictions = np.empty(
        (
            len(SEEDS),
            dataset.timestamps,
            len(SYMBOLS),
            len(HORIZONS),
            len(QUANTILES),
        ),
        dtype=np.float32,
    )
    for quantile_index, offset in enumerate((-20.0, -10.0, 0.0, 10.0, 20.0)):
        predictions[..., quantile_index] = median_bps + offset
    return JointForecastBundle(
        candidate_id=candidate_id,
        seed_predictions_bps=predictions,
        ensemble_predictions_bps=np.median(predictions, axis=0),
        artifacts=(),
        feature_scaler=FeatureScaler(mean=np.zeros(71), standard_deviation=np.ones(71)),
        target_scaler=TargetScaler(
            center_bps=np.zeros(len(HORIZONS)),
            scale_bps=np.ones(len(HORIZONS)),
        ),
        backend_kind="cpu",
        backend_device="cpu",
    )


def _artifact(candidate_id: str, seed: int, validation: float) -> JointTCNArtifact:
    return JointTCNArtifact(
        candidate_id=candidate_id,
        seed=seed,
        epochs=4,
        best_epoch=3,
        best_early_stop_pinball=validation,
        parameter_count=1,
        backend_kind="cpu",
        backend_device="cpu",
        path="model.pt",
        bytes=1,
        sha256="d" * 64,
        reload_max_abs_prediction_error=0.0,
        warning_count=0,
    )


def test_joint_tcn_is_causal_and_quantiles_cannot_cross() -> None:
    torch.manual_seed(45)
    model = JointDistributionalTCN(dropout=0.0).eval()
    left = torch.randn(2, 213, 180)
    right = left.clone()
    right[:, :, 121:] += 100.0
    with torch.no_grad():
        left_prediction = model(left)
        right_prediction = model(right)
    assert left_prediction.shape == (
        2,
        len(SYMBOLS),
        len(HORIZONS),
        len(QUANTILES),
        180,
    )
    assert torch.equal(left_prediction[..., :121], right_prediction[..., :121])
    assert bool(torch.all(torch.diff(left_prediction, dim=3) >= 0.0))


def test_joint_pinball_loss_is_zero_for_exact_quantiles() -> None:
    targets = torch.zeros(3, len(SYMBOLS), len(HORIZONS), 20)
    predictions = torch.zeros(3, len(SYMBOLS), len(HORIZONS), len(QUANTILES), 20)
    assert joint_pinball_loss(predictions, targets).item() == 0.0


def test_sam_step_restores_perturbation_before_adamw_update() -> None:
    torch.manual_seed(4501)
    model = JointDistributionalTCN(dropout=0.0)
    optimizer = ExplicitAdamW(
        tuple(model.parameters()), learning_rate=1e-3, weight_decay=1e-4
    )
    before = model.projection.weight.detach().clone()
    values = torch.randn(2, 213, 140)
    targets = torch.randn(2, len(SYMBOLS), len(HORIZONS), 100)
    first_loss, second_loss = sam_training_step(model, optimizer, values, targets)
    assert np.isfinite(first_loss)
    assert np.isfinite(second_loss)
    assert second_loss >= 0.0
    assert not torch.equal(before, model.projection.weight)


def test_consensus_policy_requires_every_seed_to_cover_cost() -> None:
    dataset = _evaluation_dataset()
    bundle = _bundle(dataset)
    bundle.seed_predictions_bps[0, ..., 2] = 11.0
    assert select_consensus_trades(dataset, bundle) == ()


def test_consensus_ledger_is_fixed_under_stress() -> None:
    dataset = _evaluation_dataset()
    bundle = _bundle(dataset)
    trades = select_consensus_trades(dataset, bundle)
    assert trades
    assert all(trade.side == 1 and trade.horizon_hours == 1 for trade in trades)
    base = replay_consensus_trades(
        dataset,
        trades,
        candidate_id=bundle.candidate_id,
        scenario="base",
        one_way_cost_bps=BASE_ONE_WAY_COST_BPS,
    )
    stress = replay_consensus_trades(
        dataset,
        trades,
        candidate_id=bundle.candidate_id,
        scenario="stress",
        one_way_cost_bps=STRESS_ONE_WAY_COST_BPS,
    )
    assert [trade.trade_id for trade in base.trades] == [
        trade.trade_id for trade in stress.trades
    ]
    assert np.array_equal(base.positions, stress.positions)
    expected_delta = (
        2.0
        * (STRESS_ONE_WAY_COST_BPS - BASE_ONE_WAY_COST_BPS)
        * len(trades)
        / len(SYMBOLS)
    )
    assert np.sum(
        base.portfolio_return_bps - stress.portfolio_return_bps
    ) == pytest.approx(expected_delta)
    assert stress.metrics["bootstrap_mean_hourly_portfolio_bps"][
        "lower_quantile"
    ] == pytest.approx(0.0125)


def test_consensus_replay_accepts_a_bound_seed_for_future_candidates() -> None:
    dataset = _evaluation_dataset()
    bundle = _bundle(dataset, candidate_id="wavebound_ema")
    trades = select_consensus_trades(dataset, bundle)
    replay = replay_consensus_trades(
        dataset,
        trades,
        candidate_id=bundle.candidate_id,
        scenario="base",
        one_way_cost_bps=BASE_ONE_WAY_COST_BPS,
        bootstrap_seed=4601,
    )
    assert replay.metrics["candidate_id"] == "wavebound_ema"
    assert replay.metrics["trades"] == len(trades)


def test_forecast_diagnostics_use_bundle_artifact_seed_ids(monkeypatch) -> None:
    dataset = _evaluation_dataset(hours=120)
    dataset.forward_return_bps[:] += np.arange(120, dtype=np.float32)[:, None, None]
    bundle = _bundle(dataset)
    bound_seeds = (4601, 4602, 4603)
    object.__setattr__(
        bundle,
        "artifacts",
        tuple(_artifact(bundle.candidate_id, seed, 0.37) for seed in bound_seeds),
    )

    def selected_role(_dataset, role_name: str) -> np.ndarray:
        indexes = np.arange(dataset.timestamps)
        return indexes < 60 if role_name == "training" else indexes >= 60

    monkeypatch.setattr(joint_module, "role_mask", selected_role)
    _, stability, _ = joint_forecast_diagnostics(dataset, bundle)
    assert {(row["left_seed"], row["right_seed"]) for row in stability} == {
        (4601, 4602),
        (4601, 4603),
        (4602, 4603),
    }


def test_economic_gate_requires_forecast_and_capacity() -> None:
    dataset = _evaluation_dataset()
    stress = replay_consensus_trades(
        dataset,
        (),
        candidate_id=CANDIDATES[0],
        scenario="stress",
        one_way_cost_bps=STRESS_ONE_WAY_COST_BPS,
    )
    gate = joint_economic_gate(forecast_gate_passed=False, stress=stress)
    assert gate["passed"] is False
    assert "forecast_gate_failed" in gate["reasons"]
    assert "fewer_than_one_hundred_eighty_closed_trades" in gate["reasons"]


def test_optimizer_ablation_requires_stability_and_validation_non_degradation() -> None:
    dataset = _evaluation_dataset()
    adam = _bundle(dataset, candidate_id="joint_adamw")
    sam = _bundle(dataset, candidate_id="joint_sam")
    object.__setattr__(
        adam,
        "artifacts",
        tuple(_artifact("joint_adamw", seed, 0.370) for seed in SEEDS),
    )
    object.__setattr__(
        sam,
        "artifacts",
        tuple(_artifact("joint_sam", seed, 0.368) for seed in SEEDS),
    )
    adam_diagnostics = {
        "gate": {
            "passed": True,
            "minimum_pairwise_seed_median_prediction_spearman": 0.51,
        }
    }
    sam_diagnostics = {
        "gate": {
            "passed": True,
            "minimum_pairwise_seed_median_prediction_spearman": 0.55,
        }
    }
    gate = optimizer_ablation_gate(adam, adam_diagnostics, sam, sam_diagnostics)
    assert gate["passed"] is True
    assert gate["sam_seed_stability_delta"] == pytest.approx(0.04)


def test_joint_residual_reuses_shared_causal_kernel_and_exact_state():
    from simple_ai_trading.distributional_tcn_model import CausalResidualBlock

    assert issubclass(joint_module.JointCausalResidualBlock, CausalResidualBlock)
    base = CausalResidualBlock(4, 2, 0.0)
    joint = joint_module.JointCausalResidualBlock(4, 2, 0.0)
    assert tuple(base.state_dict()) == tuple(joint.state_dict())
    joint.load_state_dict(base.state_dict(), strict=True)
    values = torch.randn(2, 4, 17, generator=torch.Generator().manual_seed(45))
    assert torch.equal(base(values), joint(values))


def test_joint_pinball_preserves_exact_nonzero_loss_and_rejects_implicit_axes():
    generator = torch.Generator().manual_seed(45)
    predictions = torch.randn(
        2,
        len(SYMBOLS),
        len(HORIZONS),
        len(QUANTILES),
        7,
        generator=generator,
        requires_grad=True,
    )
    targets = torch.randn(2, len(SYMBOLS), len(HORIZONS), 7, generator=generator)
    quantiles = torch.tensor(QUANTILES).reshape(1, 1, 1, -1, 1)
    errors = targets.unsqueeze(3) - predictions
    reference = torch.maximum(quantiles * errors, (quantiles - 1.0) * errors).mean()
    actual = joint_pinball_loss(predictions, targets)
    assert torch.equal(actual, reference)
    assert torch.equal(
        torch.autograd.grad(actual, predictions)[0],
        torch.autograd.grad(reference, predictions)[0],
    )
    for forecast, target in (
        (predictions, targets[:1]),
        (predictions.transpose(1, 2), targets.transpose(1, 2)),
        (predictions, targets[..., :1]),
        (predictions.detach().numpy(), targets),
        (predictions, targets.numpy()),
        (predictions[:0], targets[:0]),
    ):
        with pytest.raises(ValueError):
            joint_pinball_loss(forecast, target)


def test_joint_consensus_requires_actual_aligned_candidate_forecasts():
    dataset = _evaluation_dataset()
    bundle = _bundle(dataset)
    expected = select_consensus_trades(dataset, bundle)
    for bad in (
        bundle.seed_predictions_bps.tolist(),
        bundle.seed_predictions_bps[:1],
        bundle.seed_predictions_bps[..., :2],
        np.ma.array(bundle.seed_predictions_bps, mask=True),
        np.full(bundle.seed_predictions_bps.shape, np.nan),
        np.full(bundle.seed_predictions_bps.shape, 2**60 + 1, dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            select_consensus_trades(dataset, replace(bundle, seed_predictions_bps=bad))
    with pytest.raises(ValueError):
        select_consensus_trades(
            dataset, replace(bundle, candidate_id="invalid|identifier")
        )
    with pytest.raises(ValueError):
        select_consensus_trades(dataset, object())
    bundle.seed_predictions_bps[..., 0] = np.nan
    assert select_consensus_trades(dataset, bundle) == expected
    dataset.forward_return_bps[10] = np.nan
    with pytest.raises(ValueError, match="contiguous"):
        select_consensus_trades(dataset, bundle)


def test_joint_replay_retains_exact_candidate_and_source_bound_trade():
    dataset = _evaluation_dataset()
    bundle = _bundle(dataset)
    trades = select_consensus_trades(dataset, bundle)
    trade = trades[0]
    kwargs = dict(
        candidate_id=bundle.candidate_id, scenario="stress", one_way_cost_bps=8
    )
    for changes in (
        {"candidate_id": "unknown"},
        {"symbol": SYMBOLS[1]},
        {"decision_time_ms": trade.decision_time_ms + 1},
        {"side": True},
        {"horizon_hours": 2},
        {"worst_seed_median_bps": np.inf},
        {"expected_after_cost_bps": 1.0},
        {"trade_id": "0" * 64},
    ):
        with pytest.raises(ValueError):
            replay_consensus_trades(dataset, (replace(trade, **changes),), **kwargs)
    for invalid in (iter(trades), (object(),), (trade, trade)):
        with pytest.raises(ValueError):
            replay_consensus_trades(dataset, invalid, **kwargs)
    for invalid in (
        {"candidate_id": "unknown"},
        {"bootstrap_seed": -1},
        {"bootstrap_seed": True},
        {"one_way_cost_bps": True},
        {"scenario": ""},
    ):
        with pytest.raises(ValueError):
            replay_consensus_trades(dataset, trades, **{**kwargs, **invalid})
    with pytest.raises(ValueError):
        replay_consensus_trades(
            replace(
                dataset,
                hourly_return_bps=np.full(dataset.hourly_return_bps.shape, np.nan),
            ),
            trades,
            **kwargs,
        )
    with pytest.raises(ValueError, match="nonfinite trade cash"):
        replay_consensus_trades(
            replace(
                dataset,
                hourly_return_bps=np.full(dataset.hourly_return_bps.shape, -1e308),
            ),
            (trade,),
            **{**kwargs, "one_way_cost_bps": 8e307},
        )
    result = replay_consensus_trades(dataset, list(trades), **kwargs, bootstrap_seed=12)
    assert result.trades == trades


@pytest.mark.parametrize("failure", ["forward", "nonfinite", "clip"])
def test_sam_restores_exact_parameters_and_clears_gradients_on_failed_second_pass(
    monkeypatch, failure
):
    torch.manual_seed(584)
    model = JointDistributionalTCN(features_per_symbol=4, dropout=0)
    optimizer = ExplicitAdamW(
        tuple(model.parameters()), learning_rate=1e-3, weight_decay=1e-4
    )
    values = torch.randn(2, 12, 24)
    targets = torch.randn(2, len(SYMBOLS), len(HORIZONS), 12)
    before = tuple(p.detach().clone() for p in model.parameters())
    before_moments = tuple(
        p.detach().clone() for p in (*optimizer.first_moment, *optimizer.second_moment)
    )
    forward = model.forward
    calls = 0

    def observed(value):
        nonlocal calls
        calls += 1
        result = forward(value)
        if calls == 2 and failure == "forward":
            raise RuntimeError("synthetic second pass fault")
        if calls == 2 and failure == "nonfinite":
            return result * float("nan")
        return result

    monkeypatch.setattr(model, "forward", observed)
    if failure == "clip":

        def fault(*args, **kwargs):
            raise RuntimeError("synthetic clipping fault")

        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", fault)
    with pytest.raises(RuntimeError):
        sam_training_step(model, optimizer, values, targets)
    assert calls == 2
    assert optimizer.iteration == 0
    assert all(
        torch.equal(old, new)
        for old, new in zip(before, model.parameters(), strict=True)
    )
    assert all(
        torch.equal(old, new)
        for old, new in zip(
            before_moments,
            (*optimizer.first_moment, *optimizer.second_moment),
            strict=True,
        )
    )
    assert all(p.grad is None for p in model.parameters())


def test_joint_optimizers_reject_nonfinite_initial_loss_before_update():
    torch.manual_seed(584)
    model = JointDistributionalTCN(features_per_symbol=4, dropout=0)
    unused = torch.nn.Parameter(torch.ones(1))
    optimizer = ExplicitAdamW(
        (*model.parameters(), unused), learning_rate=1e-3, weight_decay=1e-4
    )
    values = torch.randn(2, 12, 24)
    targets = torch.full((2, len(SYMBOLS), len(HORIZONS), 24), float("nan"))
    before = tuple(p.detach().clone() for p in model.parameters())
    for step in (sam_training_step, adamw_training_step):
        with pytest.raises(RuntimeError, match="loss is nonfinite"):
            step(model, optimizer, values, targets)
        assert optimizer.iteration == 0
        assert all(
            torch.equal(old, new)
            for old, new in zip(before, model.parameters(), strict=True)
        )
    finite = torch.zeros_like(targets)
    first, second = adamw_training_step(model, optimizer, values, finite)
    assert first == second and np.isfinite(first) and optimizer.iteration == 1
    sam_training_step(model, optimizer, values, finite)
    assert optimizer.iteration == 2
    assert torch.equal(unused, torch.ones_like(unused))
