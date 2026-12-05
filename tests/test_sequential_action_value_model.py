from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import torch

from simple_ai_trading.distributional_tcn_model import DistributionalDataset
from simple_ai_trading.sequential_action_value_model import (
    DEFAULT_SPEC,
    DuelingDistributionalQTCN,
    SequentialQSpec,
    bellman_quantile_targets,
    consensus_policy_actions,
    fit_reward_scale_bps,
    pairwise_seed_score_spearman,
    policy_score,
    quantile_huber_loss,
    replay_consensus_actions,
    transition_reward_bps,
)


def test_transition_reward_accounts_for_position_change_units() -> None:
    rewards = transition_reward_bps(np.asarray([10.0]), one_way_cost_bps=2.0)

    assert rewards.shape == (1, 3, 3)
    assert rewards[0, 1, 2] == pytest.approx(8.0)
    assert rewards[0, 2, 2] == pytest.approx(10.0)
    assert rewards[0, 2, 0] == pytest.approx(-14.0)


def test_distributional_q_network_is_monotone_and_position_conditioned() -> None:
    model = DuelingDistributionalQTCN(input_channels=71)
    values = torch.zeros((2, 71, 64), dtype=torch.float32)

    output = model(values).detach().numpy()

    assert output.shape == (2, 3, 3, 5, 64)
    assert np.all(np.diff(output, axis=3) >= 0.0)


def test_quantile_huber_loss_is_zero_for_equal_degenerate_distributions() -> None:
    values = torch.zeros((2, 3, 3, 5, 7), dtype=torch.float32)

    assert float(quantile_huber_loss(values, values)) == pytest.approx(0.0)


def test_bellman_target_uses_next_action_for_current_action_position() -> None:
    returns = torch.zeros((1, 2), dtype=torch.float32)
    online = torch.zeros((1, 3, 3, 5, 2), dtype=torch.float32)
    target = torch.zeros_like(online)
    online[:, :, 2] = 2.0
    target[:, 0, 2] = 3.0
    target[:, 1, 2] = 4.0
    target[:, 2, 2] = 5.0

    result = bellman_quantile_targets(
        returns,
        online,
        target,
        normalized_one_way_cost=1.0,
        discount_factor=0.5,
    )

    assert result.shape == (1, 3, 3, 5, 2)
    assert result[0, 1, 2, 2, 0].item() == pytest.approx(1.5)
    assert result[0, 1, 0, 2, 0].item() == pytest.approx(0.5)


def test_all_seed_consensus_changes_once_then_holds() -> None:
    seed_q = np.zeros((3, 2, 3, 3, 3, 5), dtype=np.float32)
    seed_q[..., 2, :] = 1.0

    actions, diagnostics = consensus_policy_actions(
        seed_q,
        np.asarray([True, True]),
        "median_q_all_seed_consensus",
    )

    assert np.array_equal(actions, np.ones((2, 3), dtype=np.int8))
    assert diagnostics["position_changes"] == 3
    assert diagnostics["unanimous_fraction"] == pytest.approx(1.0)


def _sequential_dataset() -> DistributionalDataset:
    start = datetime(2025, 1, 1, tzinfo=UTC)
    timestamps = np.asarray(
        [int((start + timedelta(hours=index)).timestamp() * 1_000) for index in range(3)],
        dtype=np.int64,
    )
    return DistributionalDataset(
        feature_names=tuple(f"feature_{index}" for index in range(71)),
        timestamps_ms=timestamps,
        features=np.zeros((3, 3, 71), dtype=np.float32),
        hourly_return_bps=np.full((3, 3), 100.0, dtype=np.float32),
        forward_return_bps=np.zeros((3, 3, 4), dtype=np.float32),
        dataset_sha256="test",
    )


def test_replay_charges_entry_and_forced_terminal_close() -> None:
    dataset = _sequential_dataset()
    actions = np.ones((3, 3), dtype=np.int8)
    spec = SequentialQSpec(bootstrap_samples=20, bootstrap_block_hours=2)

    replay = replay_consensus_actions(
        dataset,
        actions,
        np.ones(3, dtype=bool),
        policy_id="median_q_all_seed_consensus",
        role="test",
        scenario="base",
        one_way_cost_bps=6.0,
        bootstrap_seed=7,
        spec=spec,
    )

    assert np.sum(replay.symbol_net_bps[:, 0]) == pytest.approx(288.0)
    assert replay.metrics["transition_units"] == 6
    assert replay.metrics["closed_trades"] == 3
    assert replay.metrics["symbol_closed_trades"] == {
        "BTCUSDT": 1,
        "ETHUSDT": 1,
        "SOLUSDT": 1,
    }


def test_default_spec_matches_frozen_receptive_field() -> None:
    assert DEFAULT_SPEC.receptive_field == 127
    assert DEFAULT_SPEC.supervised_start == 126


def test_sequential_scores_require_actual_exact_grid_and_boolean_role():
    seed_q = np.zeros((3, 3, 3, 3, 3, 5), dtype=np.float32)
    seed_q[..., 2, :] = 1.0
    policy = "median_q_all_seed_consensus"
    mask = np.ones(3, dtype=bool)
    for invalid in (
        seed_q.tolist(),
        seed_q.astype(bool),
        np.ma.array(seed_q, mask=True),
        seed_q[..., :4],
        seed_q[:0],
        np.full(seed_q.shape, np.nan),
        np.full(seed_q.shape, 2**60 + 1, dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            policy_score(invalid, policy)
    with pytest.raises(ValueError):
        policy_score(np.full(seed_q.shape, 1e308), "lower_tail_q_all_seed_consensus")
    with pytest.raises(KeyError):
        policy_score(seed_q, np.array([policy]))
    with pytest.raises(KeyError):
        policy_score(seed_q, "unknown")
    for invalid in (
        mask.tolist(),
        mask.astype(int),
        mask[:-1],
        np.zeros_like(mask),
        np.ma.array(mask, mask=True),
    ):
        with pytest.raises(ValueError):
            consensus_policy_actions(seed_q, invalid, policy)
        with pytest.raises(ValueError):
            pairwise_seed_score_spearman(seed_q, invalid, policy)
    with pytest.raises(ValueError):
        consensus_policy_actions(seed_q, np.array([True, False, True]), policy)
    with pytest.raises(ValueError):
        consensus_policy_actions(seed_q[:1], mask, policy)
    with pytest.raises(ValueError):
        consensus_policy_actions(seed_q[:, :, :1], mask, policy)
    overflow = np.full(seed_q.shape, -1e308)
    overflow[..., 2, :] = 1e308
    with pytest.raises(ValueError, match="advantage"):
        consensus_policy_actions(overflow, mask, policy)
    np.testing.assert_array_equal(
        policy_score(seed_q, policy), policy_score(seed_q.astype(np.float64), policy)
    )
    np.testing.assert_array_equal(
        policy_score(seed_q, "lower_tail_q_all_seed_consensus"),
        seed_q[..., :2].mean(axis=-1),
    )
    assert pairwise_seed_score_spearman(seed_q, mask, policy) == pytest.approx(1)
    assert pairwise_seed_score_spearman(np.zeros_like(seed_q), mask, policy) == 0


def test_sequential_replay_rejects_narrowing_and_unqualified_source():
    dataset = _sequential_dataset()
    actions = np.ones((3, 3), dtype=np.int8)
    mask = np.ones(3, dtype=bool)
    kwargs = dict(
        policy_id="median_q_all_seed_consensus",
        role="test",
        scenario="base",
        one_way_cost_bps=6,
        bootstrap_seed=7,
        spec=SequentialQSpec(bootstrap_samples=20, bootstrap_block_hours=2),
    )
    expected = replay_consensus_actions(dataset, actions, mask, **kwargs)
    for invalid in (
        actions.tolist(),
        actions.astype(float),
        actions.astype(bool),
        np.ma.array(actions, mask=True),
        actions[:, :1],
        np.full(actions.shape, 256, dtype=np.int16),
        np.full(actions.shape, 2**64 - 1, dtype=np.uint64),
    ):
        with pytest.raises(ValueError):
            replay_consensus_actions(dataset, invalid, mask, **kwargs)
    for invalid in (
        mask.tolist(),
        mask.astype(int),
        mask[:-1],
        np.array([True, False, True]),
        np.zeros_like(mask),
        np.ma.array(mask, mask=True),
    ):
        with pytest.raises(ValueError):
            replay_consensus_actions(dataset, actions, invalid, **kwargs)
    for changes in (
        {"timestamps_ms": dataset.timestamps_ms.astype(float)},
        {"timestamps_ms": dataset.timestamps_ms + np.arange(3)},
        {
            "timestamps_ms": dataset.timestamps_ms
            + (2**63 - 1 - int(dataset.timestamps_ms[-1]))
        },
        {"hourly_return_bps": dataset.hourly_return_bps[:, :1]},
        {"hourly_return_bps": np.ma.array(dataset.hourly_return_bps, mask=True)},
        {"hourly_return_bps": np.full(actions.shape, np.inf)},
        {"hourly_return_bps": np.full(actions.shape, 2**60 + 1, dtype=np.int64)},
    ):
        with pytest.raises(ValueError):
            replay_consensus_actions(
                replace(dataset, **changes), actions, mask, **kwargs
            )
    for invalid in (
        {"policy_id": "unknown"},
        {"role": ""},
        {"scenario": ""},
        {"bootstrap_seed": True},
        {"bootstrap_seed": -1},
        {"one_way_cost_bps": True},
        {"one_way_cost_bps": np.inf},
        {"one_way_cost_bps": -1},
        {"spec": replace(kwargs["spec"], bootstrap_samples=0)},
        {"spec": replace(kwargs["spec"], bootstrap_block_hours=0)},
        {"spec": replace(kwargs["spec"], bootstrap_lower_quantile=0.5)},
        {"spec": object()},
    ):
        with pytest.raises(ValueError):
            replay_consensus_actions(dataset, actions, mask, **{**kwargs, **invalid})
    with pytest.raises(RuntimeError, match="invalid portfolio returns"):
        replay_consensus_actions(
            replace(dataset, hourly_return_bps=np.full(actions.shape, -20_000.0)),
            actions,
            mask,
            **kwargs,
        )
    with pytest.raises(RuntimeError, match="invalid equity"):
        replay_consensus_actions(
            replace(dataset, hourly_return_bps=np.full(actions.shape, 1e150)),
            actions,
            mask,
            **kwargs,
        )
    candidate = replay_consensus_actions(
        dataset, actions.astype(np.int64), mask, **kwargs
    )
    assert candidate.metrics == expected.metrics
    np.testing.assert_array_equal(candidate.actions, expected.actions)


def test_sequential_spec_validates_actual_training_optimizer_and_bootstrap_parameters():
    DEFAULT_SPEC.validate()
    SequentialQSpec(bootstrap_samples=20, bootstrap_block_hours=2).validate()
    for changes in (
        {"hidden_channels": True},
        {"hidden_channels": 0},
        {"dilations": ()},
        {"dilations": [1, 2]},
        {"dilations": (1, 0)},
        {"dilations": (1, True)},
        {"kernel_size": 3.0},
        {"kernel_size": 5},
        {"window_hours": 2},
        {"window_stride_hours": 0},
        {"batch_size": 0},
        {"maximum_epochs": 0},
        {"early_stopping_patience": False},
        {"discount_factor": True},
        {"discount_factor": np.nan},
        {"discount_factor": 1.0},
        {"base_one_way_cost_bps": 0},
        {"stress_one_way_cost_bps": 6},
        {"stress_one_way_cost_bps": 1e308},
        {"learning_rate": 0},
        {"learning_rate": np.inf},
        {"weight_decay": -1},
        {"weight_decay": 1e8},
        {"minimum_improvement": -1},
        {"target_polyak_rate": 0},
        {"target_polyak_rate": 1.1},
        {"seeds": [1, 2, 3]},
        {"seeds": (1, 2)},
        {"seeds": (1, 1, 2)},
        {"seeds": (1, 2, -1)},
        {"seeds": (1, 2, 2**63)},
        {"seeds": (True, 2, 3)},
        {"bootstrap_samples": 0},
        {"bootstrap_block_hours": True},
        {"bootstrap_lower_quantile": 0.5},
        {"bootstrap_lower_quantile": np.nan},
    ):
        with pytest.raises(ValueError):
            replace(DEFAULT_SPEC, **changes).validate()


def test_sequential_reward_scale_and_transition_require_exact_native_values():
    dataset = _sequential_dataset()
    mask = np.array([True, True, False])
    assert fit_reward_scale_bps(dataset, mask) == 1.0
    for invalid in (
        mask.tolist(),
        mask.astype(int),
        mask[:-1],
        np.zeros_like(mask),
        np.ma.array(mask, mask=True),
    ):
        with pytest.raises(ValueError):
            fit_reward_scale_bps(dataset, invalid)
    for changes in (
        {"timestamps_ms": dataset.timestamps_ms.astype(float)},
        {"hourly_return_bps": dataset.hourly_return_bps[:, :1]},
        {"hourly_return_bps": np.ma.array(dataset.hourly_return_bps, mask=True)},
        {"hourly_return_bps": np.full(dataset.hourly_return_bps.shape, np.nan)},
        {
            "hourly_return_bps": np.full(
                dataset.hourly_return_bps.shape, 2**60 + 1, dtype=np.int64
            )
        },
        {"hourly_return_bps": np.full(dataset.hourly_return_bps.shape, 1e308)},
    ):
        with pytest.raises(ValueError):
            fit_reward_scale_bps(replace(dataset, **changes), mask)
    with pytest.raises(ValueError):
        fit_reward_scale_bps(object(), mask)
    dataset.hourly_return_bps[2] = np.nan
    assert fit_reward_scale_bps(dataset, mask) == 1.0
    values = np.array([13, -13, 0], dtype=np.int32)
    np.testing.assert_array_equal(
        transition_reward_bps(values, 6), transition_reward_bps(values.astype(float), 6)
    )
    for invalid in (
        values.tolist(),
        np.array(3),
        np.array([]),
        np.ma.array(values, mask=True),
        values.astype(bool),
        np.array([np.inf]),
        np.array([2**60 + 1], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            transition_reward_bps(invalid, 6)
    for invalid in (True, -1, np.inf, 10**400, 1e308):
        with pytest.raises(ValueError):
            transition_reward_bps(values, invalid)
    with pytest.raises(ValueError):
        transition_reward_bps(np.array([-1e308]), 8e307)


def test_sequential_quantile_and_bellman_tensor_admission_precedes_arithmetic():
    predictions = torch.zeros(2, 3, 3, 5, 4)
    targets = torch.ones_like(predictions)
    for first, second in (
        (predictions.numpy(), targets),
        (predictions, targets.numpy()),
        (predictions[:, :, :, :, 0], targets[:, :, :, :, 0]),
        (predictions, targets[:1]),
        (predictions[:, :1], targets[:, :1]),
        (predictions[:0], targets[:0]),
        (predictions[..., :0], targets[..., :0]),
        (predictions.to(torch.int64), targets),
        (predictions, targets.to(torch.int64)),
        (predictions, torch.empty_like(targets, device="meta")),
    ):
        with pytest.raises(ValueError):
            quantile_huber_loss(first, second)
    for invalid in (True, 0, -1, np.nan, np.inf, 1e-100, 1e100):
        with pytest.raises(ValueError):
            quantile_huber_loss(predictions, targets, kappa=invalid)
    assert quantile_huber_loss(predictions, targets, kappa=1).item() > 0
    returns = torch.zeros(2, 4)
    kwargs = dict(normalized_one_way_cost=0.1, discount_factor=0.95)
    for first, second, third in (
        (returns.numpy(), predictions, targets),
        (returns[0], predictions, targets),
        (returns[:0], predictions[:0], targets[:0]),
        (returns.to(torch.int64), predictions, targets),
        (returns, predictions.numpy(), targets),
        (returns, predictions, targets.numpy()),
        (returns, predictions.to(torch.int64), targets),
        (returns, predictions, targets.to(torch.int64)),
        (returns, torch.empty_like(predictions, device="meta"), targets),
        (returns, predictions, torch.empty_like(targets, device="meta")),
        (returns, predictions[:1], targets),
        (returns, predictions, targets[..., :1]),
    ):
        with pytest.raises(ValueError):
            bellman_quantile_targets(first, second, third, **kwargs)
    for invalid in (True, -1, np.nan, np.inf, 1e100):
        with pytest.raises(ValueError):
            bellman_quantile_targets(
                returns,
                predictions,
                targets,
                **{**kwargs, "normalized_one_way_cost": invalid},
            )
    for invalid in (True, 0, 1, np.nan, np.inf):
        with pytest.raises(ValueError):
            bellman_quantile_targets(
                returns, predictions, targets, **{**kwargs, "discount_factor": invalid}
            )
    assert (
        bellman_quantile_targets(returns, predictions, targets, **kwargs).shape
        == predictions.shape
    )
