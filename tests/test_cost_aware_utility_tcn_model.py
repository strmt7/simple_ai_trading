from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest
import torch

from simple_ai_trading.cost_aware_utility_tcn_model import (
    CANDIDATES,
    SEEDS,
    CostAwareUtilityTCN,
    UtilityForecastBundle,
    UtilityScaler,
    action_labels,
    additive_forward_utility_bps,
    binary_logistic_loss,
    fit_utility_scaler,
    multitask_objective,
    pairwise_utility_rank_loss,
    rank_ablation_gate,
    select_utility_trades,
)
from tools.publish_cost_aware_utility_tcn_viability import _progress_rows
from simple_ai_trading.cross_asset_cost_data import SYMBOLS
from simple_ai_trading.distributional_tcn_model import (
    HORIZONS,
    QUANTILES,
    DistributionalDataset,
    FeatureScaler,
    TargetScaler,
    compounded_forward_returns,
    role_mask,
)


def _timestamp_ms(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() * 1_000)


def _dataset(hours: int = 120, hourly_bps: float = 20.0) -> DistributionalDataset:
    hourly = np.full((hours, len(SYMBOLS)), hourly_bps, dtype=np.float32)
    return DistributionalDataset(
        feature_names=tuple(f"feature_{index}" for index in range(71)),
        timestamps_ms=(
            _timestamp_ms("2024-10-01T00:00:00")
            + np.arange(hours, dtype=np.int64) * 3_600_000
        ),
        features=np.zeros((hours, len(SYMBOLS), 71), dtype=np.float32),
        hourly_return_bps=hourly,
        forward_return_bps=compounded_forward_returns(hourly),
        dataset_sha256="a" * 64,
    )


def _bundle(dataset: DistributionalDataset) -> UtilityForecastBundle:
    shape = (len(SEEDS), dataset.timestamps, len(SYMBOLS), len(HORIZONS))
    utility = np.full(shape, 20.0, dtype=np.float32)
    quantiles = np.zeros((*shape, len(QUANTILES)), dtype=np.float32)
    logits = np.zeros((*shape, 2), dtype=np.float32)
    probabilities = np.full((*shape, 2), 0.4, dtype=np.float32)
    probabilities[..., 1] = 0.6
    return UtilityForecastBundle(
        candidate_id=CANDIDATES[0],
        seed_predictions_bps=quantiles,
        ensemble_predictions_bps=np.median(quantiles, axis=0),
        seed_utility_bps=utility,
        ensemble_utility_bps=np.median(utility, axis=0),
        seed_action_logits=logits,
        seed_action_probabilities=probabilities,
        ensemble_action_probabilities=np.median(probabilities, axis=0),
        artifacts=(),
        feature_scaler=FeatureScaler(mean=np.zeros(71), standard_deviation=np.ones(71)),
        target_scaler=TargetScaler(
            center_bps=np.zeros(len(HORIZONS)),
            scale_bps=np.ones(len(HORIZONS)),
        ),
        utility_scaler=UtilityScaler(
            mean_bps=np.zeros(len(HORIZONS)),
            scale_bps=np.ones(len(HORIZONS)),
        ),
        backend_kind="cpu",
        backend_device="cpu",
        training_history=(),
    )


def test_round47_progress_publication_replaces_existing_terminal_row(
    tmp_path,
) -> None:
    progress_path = tmp_path / "progress.csv"
    report = {
        "candidates": [
            {
                "candidate_id": CANDIDATES[0],
                "trade_count": 153,
                "base": {
                    "trades": 153,
                    "total_net_return_fraction": 0.31,
                    "mean_hourly_portfolio_bps": 0.45,
                    "maximum_drawdown_fraction": 0.19,
                    "profit_factor": 1.12,
                },
                "action_diagnostics": {"utility_horizons": [{"spearman": 0.04}]},
            }
        ],
        "claims": {"candidate_action_gate_pass_count": 0},
    }
    progress_path.write_text(
        "round\n" + "".join(f"{round_number}\n" for round_number in range(1, 47)),
        encoding="utf-8",
    )
    fields, first = _progress_rows(progress_path, report)
    progress_path.write_text(
        "round\n" + "".join(f"{round_number}\n" for round_number in range(1, 48)),
        encoding="utf-8",
    )
    repeated_fields, repeated = _progress_rows(progress_path, report)

    assert repeated_fields == fields
    assert repeated == first
    assert [int(row["round"]) for row in repeated] == list(range(1, 48))


def test_additive_forward_utility_matches_every_exact_window() -> None:
    hourly = np.arange(1, 121, dtype=np.float32).reshape(40, len(SYMBOLS))
    forward = additive_forward_utility_bps(hourly)
    for horizon_index, horizon in enumerate(HORIZONS):
        for start in range(hourly.shape[0] - horizon + 1):
            np.testing.assert_allclose(
                forward[start, :, horizon_index],
                np.sum(hourly[start : start + horizon], axis=0),
                rtol=0.0,
                atol=1e-5,
            )
        assert np.isnan(
            forward[hourly.shape[0] - horizon + 1 :, :, horizon_index]
        ).all()


def test_action_labels_encode_the_exact_twelve_bps_no_trade_region() -> None:
    utility = np.asarray([-13.0, -12.0, 0.0, 12.0, 13.0], dtype=np.float32)
    labels = action_labels(utility)
    np.testing.assert_array_equal(labels[:, 0], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(labels[:, 1], [0, 0, 0, 0, 1])


def test_utility_scaler_uses_training_mean_and_population_standard_deviation() -> None:
    values = np.arange(96, dtype=np.float32).reshape(8, 3, 4)
    mask = np.asarray([True, True, True, True, False, False, False, False])
    scaler = fit_utility_scaler(values, mask)
    selected = values[mask].reshape(-1, len(HORIZONS))
    np.testing.assert_allclose(scaler.mean_bps, np.mean(selected, axis=0))
    np.testing.assert_allclose(scaler.scale_bps, np.std(selected, axis=0))
    normalized = scaler.normalize(values[mask])
    np.testing.assert_allclose(np.mean(normalized, axis=(0, 1)), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.std(normalized, axis=(0, 1)), 1.0, atol=1e-6)
    np.testing.assert_allclose(scaler.denormalize(normalized), values[mask], atol=1e-5)


def test_cost_aware_tcn_is_causal_and_quantiles_are_monotone() -> None:
    torch.manual_seed(47)
    model = CostAwareUtilityTCN(dropout=0.0).eval()
    left = torch.randn(2, 71, 180)
    right = left.clone()
    right[:, :, 121:] += 100.0
    with torch.no_grad():
        left_outputs = model(left)
        right_outputs = model(right)
    assert left_outputs[0].shape == (2, len(HORIZONS), len(QUANTILES), 180)
    assert left_outputs[1].shape == (2, len(HORIZONS), 180)
    assert left_outputs[2].shape == (2, len(HORIZONS), 2, 180)
    for left_value, right_value in zip(left_outputs, right_outputs, strict=True):
        torch.testing.assert_close(left_value[..., :121], right_value[..., :121])
    assert torch.all(torch.diff(left_outputs[0], dim=2) >= 0.0)


def test_pairwise_rank_loss_rewards_correct_utility_ordering() -> None:
    target = torch.arange(64, dtype=torch.float32).reshape(1, 1, 64)
    correct = target.clone().requires_grad_(True)
    reversed_score = (-target).clone().requires_grad_(True)
    correct_loss = pairwise_utility_rank_loss(correct, target)
    reversed_loss = pairwise_utility_rank_loss(reversed_score, target)
    assert correct_loss.item() < reversed_loss.item()
    correct_loss.backward()
    assert correct.grad is not None
    assert torch.isfinite(correct.grad).all()


def test_directml_native_logistic_loss_matches_pytorch_reference() -> None:
    logits = torch.linspace(-20.0, 20.0, 81)
    labels = (torch.arange(81) % 3 == 0).float()
    observed = binary_logistic_loss(logits, labels)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    assert observed.item() == pytest.approx(expected.item(), rel=1e-7)


def test_multitask_objective_updates_every_output_head() -> None:
    models = []
    outputs = []
    values = torch.randn(4, 71, 160)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = CostAwareUtilityTCN(dropout=0.0)
        models.append(model)
        outputs.append(model(values))
    quantile_target = torch.randn(4, len(HORIZONS), 160)
    utility_target = torch.randn(4, len(HORIZONS), 160)
    labels = torch.randint(0, 2, (4, len(HORIZONS), 2, 160)).float()
    objective, components = multitask_objective(
        outputs,
        quantile_target,
        utility_target,
        labels,
        rank_weight=0.05,
    )
    objective.backward()
    assert objective.item() > 0.0
    assert components["ranking"].shape == (len(SEEDS),)
    for model in models:
        assert model.quantile_head.weight.grad is not None
        assert model.utility_head.weight.grad is not None
        assert model.action_head.weight.grad is not None
        assert torch.count_nonzero(model.quantile_head.weight.grad).item() > 0
        assert torch.count_nonzero(model.utility_head.weight.grad).item() > 0
        assert torch.count_nonzero(model.action_head.weight.grad).item() > 0


def test_fixed_policy_uses_probability_and_expected_net_consensus() -> None:
    dataset = _dataset()
    utility = additive_forward_utility_bps(dataset.hourly_return_bps)
    trades = select_utility_trades(dataset, utility, _bundle(dataset))
    assert trades
    assert all(trade.side == 1 for trade in trades)
    assert all(trade.horizon_hours == 1 for trade in trades)
    assert all(trade.worst_seed_probability == pytest.approx(0.6) for trade in trades)
    assert all(
        trade.worst_seed_expected_net_bps == pytest.approx(8.0) for trade in trades
    )
    assert all(
        utility[trade.decision_index, trade.symbol_index, 0] - 12.0
        == pytest.approx(8.0)
        for trade in trades
    )


def test_rank_ablation_gate_requires_ordering_gain_without_log_loss_damage() -> None:
    control = {
        "utility_horizons": [{"spearman": 0.01}] * 4,
        "action_side_horizons": [{"log_loss": 0.50}] * 8,
    }
    passed = rank_ablation_gate(
        control,
        {
            "utility_horizons": [{"spearman": 0.02}] * 4,
            "action_side_horizons": [{"log_loss": 0.502}] * 8,
        },
    )
    assert passed["passed"] is True
    failed = rank_ablation_gate(
        control,
        {
            "utility_horizons": [{"spearman": 0.011}] * 4,
            "action_side_horizons": [{"log_loss": 0.52}] * 8,
        },
    )
    assert failed["passed"] is False
    assert len(failed["reasons"]) == 2


def test_additive_utility_targets_preserve_actual_native_and_finite_storage():
    hourly = np.arange(120, dtype=np.float32).reshape(3, 40).T
    expected = additive_forward_utility_bps(hourly)
    np.testing.assert_array_equal(
        expected, additive_forward_utility_bps(hourly.astype(np.float64))
    )
    for invalid in (
        hourly.tolist(),
        hourly[:10],
        hourly[:, :1],
        np.ma.array(hourly, mask=True),
        hourly.astype(bool),
        np.full(hourly.shape, np.inf),
        np.full(hourly.shape, 2**60 + 1, dtype=np.int64),
        np.full(hourly.shape, 1e100),
    ):
        with pytest.raises(ValueError):
            additive_forward_utility_bps(invalid)
    for invalid in (
        hourly.tolist(),
        np.ma.array(hourly, mask=True),
        np.full(hourly.shape, np.inf),
    ):
        with pytest.raises(ValueError):
            action_labels(invalid)
    np.testing.assert_array_equal(action_labels(np.array([np.nan])), [[0, 0]])


def test_utility_scaler_requires_actual_selected_rows_and_positive_finite_scales():
    values = np.arange(96, dtype=np.float32).reshape(8, 3, 4)
    mask = np.arange(values.shape[0]) < 4
    for invalid in (
        mask.tolist(),
        mask.astype(int),
        mask[:-1],
        np.zeros_like(mask),
        np.ma.array(mask, mask=True),
    ):
        with pytest.raises(ValueError):
            fit_utility_scaler(values, invalid)
    for invalid in (
        values.tolist(),
        values[..., :-1],
        values[:, :1],
        np.ma.array(values, mask=True),
        np.full(values.shape, np.inf),
        np.full(values.shape, 1e308),
    ):
        with pytest.raises(ValueError):
            fit_utility_scaler(invalid, mask)
    values[4:] = np.nan
    scaler = fit_utility_scaler(values, mask)
    assert np.isnan(scaler.normalize(values)[4:]).all()
    assert np.isnan(scaler.denormalize(scaler.normalize(values))[4:]).all()
    for invalid in (
        values.tolist(),
        values[:, :1],
        values[..., :-1],
        np.ma.array(values, mask=True),
        np.full(values.shape, np.inf),
        np.full(values.shape, 1e100),
    ):
        with pytest.raises(ValueError):
            scaler.normalize(invalid)
    for invalid in (
        values.tolist(),
        values[..., :-1],
        np.full(values.shape, np.inf),
        np.full(values.shape, 1e100),
    ):
        with pytest.raises(ValueError):
            scaler.denormalize(invalid)
    for bad in (
        UtilityScaler(np.zeros(3), np.ones(3)),
        UtilityScaler(np.zeros(4), np.zeros(4)),
        UtilityScaler(np.full(4, np.nan), np.ones(4)),
    ):
        with pytest.raises(ValueError):
            bad.normalize(values)
        with pytest.raises(ValueError):
            bad.denormalize(values)


def test_utility_ledger_requires_actual_contiguous_source_and_probability_evidence():
    dataset = _dataset()
    utility = additive_forward_utility_bps(dataset.hourly_return_bps)
    bundle = _bundle(dataset)
    expected = select_utility_trades(dataset, utility, bundle)
    for changes in (
        {"candidate_id": ""},
        {"candidate_id": "invalid|identifier"},
        {"seed_utility_bps": bundle.seed_utility_bps.tolist()},
        {"seed_utility_bps": bundle.seed_utility_bps[:1]},
        {"seed_utility_bps": np.full(bundle.seed_utility_bps.shape, np.nan)},
        {
            "seed_utility_bps": np.full(
                bundle.seed_utility_bps.shape, 2**60 + 1, dtype=np.int64
            )
        },
        {"seed_action_probabilities": bundle.seed_action_probabilities[..., 0]},
        {
            "seed_action_probabilities": np.ma.array(
                bundle.seed_action_probabilities, mask=True
            )
        },
        {
            "seed_action_probabilities": np.full(
                bundle.seed_action_probabilities.shape, 1.1
            )
        },
        {
            "seed_action_probabilities": np.full(
                bundle.seed_action_probabilities.shape, -0.1
            )
        },
        {
            "seed_action_probabilities": np.full(
                bundle.seed_action_probabilities.shape, np.inf
            )
        },
    ):
        with pytest.raises(ValueError):
            select_utility_trades(dataset, utility, replace(bundle, **changes))
    for values in (
        utility.tolist(),
        utility[..., :1],
        np.ma.array(utility, mask=True),
        np.full(utility.shape, np.nan),
    ):
        with pytest.raises(ValueError):
            select_utility_trades(dataset, values, bundle)
    for hourly in (
        dataset.hourly_return_bps[:, :1],
        np.ma.array(dataset.hourly_return_bps, mask=True),
        np.full(dataset.hourly_return_bps.shape, np.inf),
    ):
        with pytest.raises(ValueError):
            select_utility_trades(
                replace(dataset, hourly_return_bps=hourly), utility, bundle
            )
    with pytest.raises(ValueError):
        select_utility_trades(dataset, utility, object())
    changed = utility.copy()
    changed[0, 0, 0] += 1
    with pytest.raises(RuntimeError, match="differs from replay"):
        select_utility_trades(dataset, changed, bundle)
    cutoff = np.flatnonzero(role_mask(dataset, "evaluation"))[-1] + 1
    bundle.seed_utility_bps[:, cutoff:] = np.nan
    bundle.seed_action_probabilities[:, cutoff:] = np.nan
    assert select_utility_trades(dataset, utility, bundle) == expected
    dataset.forward_return_bps[10] = np.nan
    with pytest.raises(ValueError, match="contiguous"):
        select_utility_trades(dataset, utility, bundle)


def test_utility_losses_require_aligned_native_tensor_contracts():
    values = torch.randn(
        2, len(HORIZONS), 64, generator=torch.Generator().manual_seed(47)
    )
    targets = torch.zeros_like(values)
    for first, second in (
        (values.numpy(), targets),
        (values, targets.numpy()),
        (values, targets[:1]),
        (values[:0], targets[:0]),
        (values.to(torch.int64), targets),
        (values, targets.to(torch.int64)),
        (values, torch.empty_like(targets, device="meta")),
    ):
        with pytest.raises(ValueError):
            pairwise_utility_rank_loss(first, second)
        with pytest.raises(ValueError):
            binary_logistic_loss(first, second)
    with pytest.raises(ValueError):
        pairwise_utility_rank_loss(values[0], targets[0])
    for invalid in (True, 0, -1, 1.0, values.shape[-1]):
        with pytest.raises(ValueError):
            pairwise_utility_rank_loss(values, targets, offset=invalid)
    labels = torch.zeros(2, len(HORIZONS), 2, 64)
    quantiles = torch.zeros(2, len(HORIZONS), len(QUANTILES), 64)
    peers = tuple((quantiles.clone(), values.clone(), labels.clone()) for _ in range(3))
    for invalid in (
        iter(peers),
        peers[:2],
        (peers[0][:2], *peers[1:]),
        (list(peers[0]), *peers[1:]),
        ((quantiles, values[:1], labels), *peers[1:]),
        ((quantiles, values, labels[..., :1]), *peers[1:]),
    ):
        with pytest.raises(ValueError):
            multitask_objective(invalid, targets, targets, labels, rank_weight=0.05)
    for first, second, third in (
        (targets[:1], targets, labels),
        (targets, targets, labels[:1]),
        (targets, targets, labels.to(torch.int64)),
        (targets, targets, torch.empty_like(labels, device="meta")),
        (targets, targets, labels.numpy()),
    ):
        with pytest.raises(ValueError):
            multitask_objective(peers, first, second, third, rank_weight=0.05)
    for invalid in (True, np.nan, np.inf, 1.0):
        with pytest.raises(ValueError):
            multitask_objective(peers, targets, targets, labels, rank_weight=invalid)
    objective, components = multitask_objective(
        peers, targets, targets, labels, rank_weight=0.05
    )
    assert torch.isfinite(objective)
    assert components["utility_mse"].shape == (3,)
