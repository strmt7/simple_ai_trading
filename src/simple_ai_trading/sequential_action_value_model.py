"""Distributional Bellman model for stateful cost-aware trading research."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import hashlib
import math
import sys
from pathlib import Path
from typing import Callable, Mapping, Sequence
import warnings

import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn
from torch.nn import functional as F

from .array_contract import (
    _boolean_row_mask,
    _exact_float64_vector,
    _ordered_millisecond_clock,
    _real_numeric_array,
    _require_finite_values,
)
from .compute import require_backend, resolve_backend, torch_device_for_backend
from .cross_asset_cost_data import SYMBOLS
from .distributional_tcn_model import (
    CausalResidualBlock,
    DistributionalDataset,
    ExplicitAdamW,
    FeatureScaler,
    fit_feature_scaler,
    role_mask,
)


ROUND = 54
ACTIONS = (-1, 0, 1)
QUANTILE_LEVELS = (0.10, 0.30, 0.50, 0.70, 0.90)
POLICY_IDS = (
    "median_q_all_seed_consensus",
    "lower_tail_q_all_seed_consensus",
)
ProgressCallback = Callable[[str, Mapping[str, object]], None]


def _finite_native_scalar(value: object) -> bool:
    return (
        type(value) in (int, float)
        and -sys.float_info.max <= value <= sys.float_info.max
    )


@dataclass(frozen=True)
class SequentialQSpec:
    hidden_channels: int = 64
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    kernel_size: int = 3
    window_hours: int = 256
    window_stride_hours: int = 24
    batch_size: int = 32
    discount_factor: float = 0.95
    base_one_way_cost_bps: float = 6.0
    stress_one_way_cost_bps: float = 8.0
    maximum_epochs: int = 30
    early_stopping_patience: int = 6
    minimum_improvement: float = 1e-5
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    target_polyak_rate: float = 0.01
    seeds: tuple[int, ...] = (5401, 5402, 5403)
    bootstrap_samples: int = 2_000
    bootstrap_block_hours: int = 168
    bootstrap_lower_quantile: float = 0.025

    @property
    def receptive_field(self) -> int:
        """Compute the causal receptive field of the registered dilated encoder.

        Returns:
            Number of hourly observations spanned by the convolution stack.
        """
        return 1 + (self.kernel_size - 1) * sum(self.dilations)

    @property
    def supervised_start(self) -> int:
        """Locate the first fully supported causal output.

        Returns:
            Zero-based supervised start offset in hours.
        """
        return self.receptive_field - 1

    def validate(self) -> None:
        """Validate the retained sequential model and reward specification.

        Raises:
            ValueError: Model geometry, window, discount, costs or seed population
                violate the frozen contract.
        """
        dimensions = (
            self.hidden_channels,
            self.window_hours,
            self.window_stride_hours,
            self.batch_size,
            self.maximum_epochs,
            self.early_stopping_patience,
        )
        if (
            any(type(value) is not int or value <= 0 for value in dimensions)
            or type(self.dilations) is not tuple
            or not self.dilations
            or any(type(value) is not int or value <= 0 for value in self.dilations)
        ):
            raise ValueError(
                "Round 54 model geometry and training counts must be positive native integers"
            )
        if type(self.kernel_size) is not int or self.kernel_size != 3:
            raise ValueError("Round 54 frozen kernel size differs from three")
        if self.window_hours <= self.receptive_field + 1:
            raise ValueError("Round 54 window does not contain supervised transitions")
        scalars = (
            self.discount_factor,
            self.base_one_way_cost_bps,
            self.stress_one_way_cost_bps,
            self.minimum_improvement,
            self.learning_rate,
            self.weight_decay,
            self.target_polyak_rate,
        )
        if not all(_finite_native_scalar(value) for value in scalars):
            raise ValueError(
                "Round 54 scalar specification must contain finite native numbers"
            )
        if not 0.0 < self.discount_factor < 1.0:
            raise ValueError("Round 54 discount factor must lie strictly inside (0, 1)")
        if (
            not 0
            < self.base_one_way_cost_bps
            < self.stress_one_way_cost_bps
            <= sys.float_info.max / 2
        ):
            raise ValueError(
                "Round 54 costs must be positive, ordered and representable"
            )
        if (
            self.minimum_improvement < 0
            or self.learning_rate <= 0
            or self.weight_decay < 0
            or not 0 <= self.learning_rate * self.weight_decay < 1
            or not 0 < self.target_polyak_rate <= 1
        ):
            raise ValueError(
                "Round 54 optimizer and early-stop specification is invalid"
            )
        if (
            type(self.seeds) is not tuple
            or len(self.seeds) != 3
            or any(
                type(seed) is not int or not 0 <= seed < 2**63 for seed in self.seeds
            )
            or len(set(self.seeds)) != 3
        ):
            raise ValueError("Round 54 requires three distinct native seeds")
        if not _valid_bootstrap_spec(self):
            raise ValueError("Round 54 bootstrap specification is invalid")


def _valid_bootstrap_spec(spec: SequentialQSpec) -> bool:
    return (
        type(spec.bootstrap_samples) is int
        and spec.bootstrap_samples > 0
        and type(spec.bootstrap_block_hours) is int
        and spec.bootstrap_block_hours > 0
        and _finite_native_scalar(spec.bootstrap_lower_quantile)
        and 0 < spec.bootstrap_lower_quantile < 0.5
    )


DEFAULT_SPEC = SequentialQSpec()


@dataclass(frozen=True)
class SequentialQArtifact:
    seed: int
    epochs: int
    best_epoch: int
    optimizer_updates: int
    best_early_stop_td_loss: float
    zero_q_early_stop_td_loss: float
    early_stop_td_skill: float
    reward_scale_bps: float
    parameter_count: int
    backend_kind: str
    backend_device: str
    path: str
    bytes: int
    sha256: str
    reload_max_abs_q_error: float
    warning_count: int

    def asdict(self) -> dict[str, object]:
        """Serialize the retained sequential model and reload evidence.

        Returns:
            A new dictionary of artifact fields.
        """
        return asdict(self)


@dataclass(frozen=True)
class SequentialQEnsemble:
    seed_q_bps: np.ndarray
    artifacts: tuple[SequentialQArtifact, ...]
    feature_scaler: FeatureScaler
    reward_scale_bps: float
    backend_kind: str
    backend_device: str
    preflight: Mapping[str, object]
    training_history: tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class SequentialReplay:
    policy_id: str
    role: str
    scenario: str
    one_way_cost_bps: float
    timestamps_ms: np.ndarray
    actions: np.ndarray
    symbol_net_bps: np.ndarray
    portfolio_return_bps: np.ndarray
    metrics: Mapping[str, object]


class DuelingDistributionalQTCN(nn.Module):
    """Causal dueling network over prior position, action, and value quantile."""

    def __init__(
        self,
        *,
        input_channels: int,
        spec: SequentialQSpec = DEFAULT_SPEC,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        spec.validate()
        self.input_channels = input_channels
        self.spec = spec
        self.projection = nn.Conv1d(
            input_channels,
            spec.hidden_channels,
            kernel_size=1,
        )
        self.blocks = nn.ModuleList(
            CausalResidualBlock(spec.hidden_channels, dilation, dropout)
            for dilation in spec.dilations
        )
        output_quantiles = len(ACTIONS) * len(QUANTILE_LEVELS)
        self.value_head = nn.Conv1d(
            spec.hidden_channels,
            output_quantiles,
            kernel_size=1,
        )
        self.advantage_head = nn.Conv1d(
            spec.hidden_channels,
            len(ACTIONS) * output_quantiles,
            kernel_size=1,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Predict ordered Q quantiles for every prior-position and action pair.

        Args:
            values: Batch-by-feature-by-time input tensor with configured channels.

        Returns:
            Batch-by-prior-position-by-action-by-quantile-by-time tensor.

        Raises:
            ValueError: Input rank or channel count is invalid.
        """
        if values.ndim != 3 or values.shape[1] != self.input_channels:
            raise ValueError("Round 54 model input dimensions are invalid")
        encoded = F.gelu(self.projection(values))
        for block in self.blocks:
            encoded = block(encoded)
        value = self.value_head(encoded).reshape(
            values.shape[0],
            len(ACTIONS),
            1,
            len(QUANTILE_LEVELS),
            values.shape[-1],
        )
        advantage = self.advantage_head(encoded).reshape(
            values.shape[0],
            len(ACTIONS),
            len(ACTIONS),
            len(QUANTILE_LEVELS),
            values.shape[-1],
        )
        raw = value + advantage - advantage.mean(dim=2, keepdim=True)
        median = raw[:, :, :, 0, :]
        q30 = median - F.softplus(raw[:, :, :, 1, :])
        q10 = q30 - F.softplus(raw[:, :, :, 2, :])
        q70 = median + F.softplus(raw[:, :, :, 3, :])
        q90 = q70 + F.softplus(raw[:, :, :, 4, :])
        return torch.stack((q10, q30, median, q70, q90), dim=3)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def fit_reward_scale_bps(
    dataset: DistributionalDataset,
    training_mask: np.ndarray,
) -> float:
    """Fit robust reward scale from the selected training role.

    Args:
        dataset: Retained distributional source with hourly signed utility.
        training_mask: Timestamp mask selecting training rows.

    Returns:
        Scaled median absolute deviation with one-basis-point floor.

    Raises:
        ValueError: Selected returns or fitted scale are empty or nonfinite.
    """
    label = "Round 54 reward scale input is empty or nonfinite"
    if not isinstance(dataset, DistributionalDataset):
        raise ValueError(label)
    clock = _ordered_millisecond_clock(dataset.timestamps_ms, label)
    hourly = _real_numeric_array(dataset.hourly_return_bps, 2, label)
    if hourly.shape != (clock.size, len(SYMBOLS)):
        raise ValueError(label)
    mask = _boolean_row_mask(training_mask, clock.size, label)
    selected = _exact_float64_vector(hourly[mask].ravel(), label)
    with np.errstate(over="ignore", invalid="ignore"):
        center = float(np.median(selected))
        scale = max(1.4826 * float(np.median(np.abs(selected - center))), 1.0)
    if not math.isfinite(center) or not math.isfinite(scale):
        raise ValueError("Round 54 reward scale is nonfinite")
    return scale


def transition_reward_bps(
    hourly_return_bps: np.ndarray,
    one_way_cost_bps: float,
) -> np.ndarray:
    """Return the full-information reward for every prior/action pair.

    Args:
        hourly_return_bps: Aligned hourly signed utility array in basis points.
        one_way_cost_bps: Nonnegative one-way transition cost in basis points.

    Returns:
        Float64 reward array with prior-position and action axes appended.

    Raises:
        ValueError: Return, transition cost or finite reward storage is invalid.
    """

    label = "Round 54 transition returns are invalid"
    if (
        not isinstance(hourly_return_bps, np.ndarray)
        or hourly_return_bps.ndim < 1
        or hourly_return_bps.size == 0
    ):
        raise ValueError(label)
    values = _real_numeric_array(hourly_return_bps, hourly_return_bps.ndim, label)
    values = _exact_float64_vector(values.ravel(), label).reshape(values.shape)
    if (
        not _finite_native_scalar(one_way_cost_bps)
        or not 0 <= one_way_cost_bps <= sys.float_info.max / 2
    ):
        raise ValueError("Round 54 transition cost is invalid")
    previous = np.asarray(ACTIONS, dtype=np.float64).reshape(
        *((1,) * values.ndim), len(ACTIONS), 1
    )
    action = np.asarray(ACTIONS, dtype=np.float64).reshape(
        *((1,) * values.ndim), 1, len(ACTIONS)
    )
    expanded = values.reshape(*values.shape, 1, 1)
    with np.errstate(over="ignore", invalid="ignore"):
        reward = action * expanded - one_way_cost_bps * np.abs(action - previous)
    _require_finite_values(reward, label)
    return reward


def quantile_huber_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Pairwise quantile-regression Huber loss used by QR-DQN.

    Args:
        predictions: Batch-by-prior-position-by-action-by-quantile-by-time
            predictions.
        targets: Aligned distributional Bellman target tensor.
        kappa: Positive Huber transition threshold.

    Returns:
        Scalar mean pairwise quantile Huber loss.

    Raises:
        ValueError: Tensor dimensions, quantile count or Huber threshold are
            invalid.
    """

    if (
        not isinstance(predictions, torch.Tensor)
        or not isinstance(targets, torch.Tensor)
        or predictions.ndim != 5
        or predictions.shape != targets.shape
        or predictions.shape[1:4] != (len(ACTIONS), len(ACTIONS), len(QUANTILE_LEVELS))
        or predictions.shape[0] == 0
        or predictions.shape[-1] == 0
        or not predictions.is_floating_point()
        or not targets.is_floating_point()
        or predictions.device != targets.device
    ):
        raise ValueError("Round 54 quantile tensors have invalid dimensions or dtypes")
    if (
        not _finite_native_scalar(kappa)
        or not torch.finfo(predictions.dtype).tiny
        <= kappa
        <= torch.finfo(predictions.dtype).max
    ):
        raise ValueError("Round 54 quantile loss contract is invalid")
    levels = torch.tensor(
        QUANTILE_LEVELS,
        dtype=predictions.dtype,
        device=predictions.device,
    ).reshape(1, 1, 1, len(QUANTILE_LEVELS), 1)
    levels = levels.expand_as(predictions).contiguous()
    losses: list[torch.Tensor] = []
    for target_index in range(len(QUANTILE_LEVELS)):
        target_values = targets[:, :, :, target_index, :].unsqueeze(3)
        target_values = target_values.expand_as(predictions).contiguous()
        delta = target_values - predictions
        absolute = torch.abs(delta)
        huber = torch.where(
            absolute <= kappa,
            0.5 * delta * delta,
            kappa * (absolute - 0.5 * kappa),
        )
        weight = torch.abs(
            levels - (delta.detach() < 0.0).to(predictions.dtype)
        )
        losses.append((weight * huber / kappa).mean())
    return torch.stack(losses).mean()


def bellman_quantile_targets(
    normalized_returns: torch.Tensor,
    online_next_q: torch.Tensor,
    target_next_q: torch.Tensor,
    *,
    normalized_one_way_cost: float,
    discount_factor: float,
) -> torch.Tensor:
    """Build full-information double-Q targets for every transition action.

    Args:
        normalized_returns: Batch-by-time signed hourly utility after reward
            normalization.
        online_next_q: Next-step online Q tensor used to choose each action.
        target_next_q: Aligned target-network Q tensor supplying selected
            quantiles.
        normalized_one_way_cost: Transition cost divided by the training reward
            scale.
        discount_factor: Future reward discount strictly between zero and one.

    Returns:
        Batch-by-prior-position-by-action-by-quantile-by-time target tensor.

    Raises:
        ValueError: Return and next-Q tensor axes, dtypes, devices, discount or
            cost are invalid.
    """

    if (
        not isinstance(normalized_returns, torch.Tensor)
        or normalized_returns.ndim != 2
        or min(normalized_returns.shape) <= 0
        or not normalized_returns.is_floating_point()
        or not isinstance(online_next_q, torch.Tensor)
        or not isinstance(target_next_q, torch.Tensor)
        or not online_next_q.is_floating_point()
        or not target_next_q.is_floating_point()
        or online_next_q.device != normalized_returns.device
        or target_next_q.device != normalized_returns.device
    ):
        raise ValueError("Round 54 next-Q tensors have invalid dimensions or dtypes")
    expected = (
        normalized_returns.shape[0],
        len(ACTIONS),
        len(ACTIONS),
        len(QUANTILE_LEVELS),
        normalized_returns.shape[1],
    )
    if online_next_q.shape != expected or target_next_q.shape != expected:
        raise ValueError("Round 54 next-Q tensors have invalid dimensions")
    if not _finite_native_scalar(discount_factor) or not 0.0 < discount_factor < 1.0:
        raise ValueError("Round 54 Bellman discount is invalid")
    if (
        not _finite_native_scalar(normalized_one_way_cost)
        or not 0
        <= normalized_one_way_cost
        <= torch.finfo(normalized_returns.dtype).max / 2
    ):
        raise ValueError("Round 54 Bellman transition cost is invalid")
    positions = torch.tensor(
        ACTIONS,
        dtype=normalized_returns.dtype,
        device=normalized_returns.device,
    )
    previous = positions.reshape(1, len(ACTIONS), 1, 1)
    action = positions.reshape(1, 1, len(ACTIONS), 1)
    rewards = (
        action * normalized_returns[:, None, None, :]
        - normalized_one_way_cost * torch.abs(action - previous)
    )
    next_action = online_next_q.mean(dim=3).argmax(dim=2)
    gather_index = next_action[:, :, None, None, :].expand(
        -1,
        -1,
        1,
        len(QUANTILE_LEVELS),
        -1,
    )
    selected_next = target_next_q.gather(2, gather_index).squeeze(2)
    return rewards[:, :, :, None, :] + discount_factor * selected_next[:, None]


def _fallback_messages(messages: Sequence[str]) -> list[str]:
    return [
        item
        for item in messages
        if "not currently supported on the DML backend" in item
        or "fall back to run on the CPU" in item
    ]


def _run_preflight(
    device: object,
    metadata: Mapping[str, object],
    spec: SequentialQSpec,
) -> dict[str, object]:
    generator = np.random.default_rng(spec.seeds[0])
    values = torch.from_numpy(
        generator.normal(size=(4, 71, spec.window_hours)).astype(np.float32)
    ).to(device)
    returns = torch.from_numpy(
        generator.normal(size=(4, spec.window_hours - 1)).astype(np.float32)
    ).to(device)
    torch.manual_seed(spec.seeds[0])
    model = DuelingDistributionalQTCN(input_channels=71, spec=spec).to(device)
    target = DuelingDistributionalQTCN(input_channels=71, spec=spec).to(device)
    target.load_state_dict(model.state_dict())
    optimizer = ExplicitAdamW(
        tuple(model.parameters()),
        learning_rate=spec.learning_rate,
        weight_decay=spec.weight_decay,
    )
    before = model.advantage_head.weight.detach().cpu().clone()
    messages: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        optimizer.zero_grad(set_to_none=True)
        output = model(values)
        with torch.no_grad():
            target_output = target(values)
            targets = bellman_quantile_targets(
                returns,
                output[..., 1:].detach(),
                target_output[..., 1:],
                normalized_one_way_cost=0.1,
                discount_factor=spec.discount_factor,
            )
        loss = quantile_huber_loss(output[..., :-1], targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        optimizer.step()
    messages.extend(str(item.message) for item in caught)
    fallback = _fallback_messages(messages)
    if fallback:
        raise RuntimeError(f"Round 54 compute preflight used CPU fallback: {fallback}")
    change = float(
        torch.max(
            torch.abs(model.advantage_head.weight.detach().cpu() - before)
        )
    )
    loss_value = float(loss.detach().cpu())
    if not math.isfinite(loss_value) or not math.isfinite(change) or change <= 0.0:
        raise RuntimeError("Round 54 compute preflight did not produce a valid update")
    return {
        **metadata,
        "loss": loss_value,
        "head_parameter_max_abs_change": change,
        "warning_count": len(messages),
        "cpu_fallback_warning_count": 0,
    }


def sequential_q_preflight(
    compute_backend: str = "auto",
    spec: SequentialQSpec = DEFAULT_SPEC,
) -> tuple[object, dict[str, object]]:
    """Run synthetic sequential Bellman forward and backward backend checks.

    Args:
        compute_backend: Requested registered compute backend identifier.
        spec: Frozen sequential model and reward specification.

    Returns:
        Resolved Torch device and recorded synthetic preflight evidence.

    Raises:
        ValueError: Model specification is invalid.
    """
    spec.validate()
    backend = require_backend(resolve_backend(compute_backend))
    device = torch_device_for_backend(backend)
    return device, _run_preflight(
        device,
        {
            "backend_kind": backend.kind,
            "backend_device": str(device),
            "torch_version": str(torch.__version__),
        },
        spec,
    )


def _contiguous_window_pairs(
    mask: np.ndarray,
    *,
    window_hours: int,
    stride_hours: int,
) -> np.ndarray:
    indexes = np.flatnonzero(mask)
    if indexes.size < window_hours:
        raise ValueError("Round 54 role is too short for a training window")
    breakpoints = np.flatnonzero(np.diff(indexes) != 1) + 1
    runs = np.split(indexes, breakpoints)
    starts: list[int] = []
    for run in runs:
        if run.size < window_hours:
            continue
        last_start = int(run[-1]) - window_hours + 1
        starts.extend(range(int(run[0]), last_start + 1, stride_hours))
    if not starts:
        raise ValueError("Round 54 role produced no contiguous windows")
    return np.asarray(
        [(symbol_index, start) for start in starts for symbol_index in range(3)],
        dtype=np.int64,
    )


def _batch_arrays(
    normalized_features: np.ndarray,
    normalized_returns: np.ndarray,
    pairs: np.ndarray,
    window_hours: int,
) -> tuple[np.ndarray, np.ndarray]:
    features = np.stack(
        [
            normalized_features[
                start : start + window_hours,
                symbol_index,
            ].T
            for symbol_index, start in pairs
        ]
    ).astype(np.float32, copy=False)
    returns = np.stack(
        [
            normalized_returns[
                start : start + window_hours,
                symbol_index,
            ]
            for symbol_index, start in pairs
        ]
    ).astype(np.float32, copy=False)
    return np.ascontiguousarray(features), np.ascontiguousarray(returns)


@torch.no_grad()
def _polyak_update(
    target: nn.Module,
    source: nn.Module,
    rate: float,
) -> None:
    for target_value, source_value in zip(
        target.parameters(), source.parameters(), strict=True
    ):
        target_value.mul_(1.0 - rate).add_(source_value, alpha=rate)


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


@torch.no_grad()
def _role_td_loss(
    model: DuelingDistributionalQTCN,
    target: DuelingDistributionalQTCN,
    normalized_features: np.ndarray,
    normalized_returns: np.ndarray,
    pairs: np.ndarray,
    *,
    reward_scale_bps: float,
    device: object,
    spec: SequentialQSpec,
) -> tuple[float, float]:
    model.eval()
    target.eval()
    model_losses: list[float] = []
    baseline_losses: list[float] = []
    normalized_cost = spec.base_one_way_cost_bps / reward_scale_bps
    for offset in range(0, pairs.shape[0], spec.batch_size):
        batch_pairs = pairs[offset : offset + spec.batch_size]
        feature_values, return_values = _batch_arrays(
            normalized_features,
            normalized_returns,
            batch_pairs,
            spec.window_hours,
        )
        values = torch.from_numpy(feature_values).to(device)
        returns = torch.from_numpy(return_values).to(device)
        output = model(values)
        target_output = target(values)
        current = output[..., spec.supervised_start : -1]
        next_online = output[..., spec.supervised_start + 1 :]
        next_target = target_output[..., spec.supervised_start + 1 :]
        selected_returns = returns[:, spec.supervised_start : -1]
        targets = bellman_quantile_targets(
            selected_returns,
            next_online,
            next_target,
            normalized_one_way_cost=normalized_cost,
            discount_factor=spec.discount_factor,
        )
        model_losses.append(float(quantile_huber_loss(current, targets).cpu()))
        zero = torch.zeros_like(current)
        baseline_losses.append(float(quantile_huber_loss(zero, targets).cpu()))
    return float(np.mean(model_losses)), float(np.mean(baseline_losses))


@torch.no_grad()
def _predict_dataset(
    model: DuelingDistributionalQTCN,
    normalized_features: np.ndarray,
    *,
    device: object,
    spec: SequentialQSpec,
    chunk_hours: int = 4_096,
) -> np.ndarray:
    model.eval()
    timestamps, symbols, _ = normalized_features.shape
    output = np.empty(
        (
            timestamps,
            symbols,
            len(ACTIONS),
            len(ACTIONS),
            len(QUANTILE_LEVELS),
        ),
        dtype=np.float32,
    )
    context_hours = spec.receptive_field - 1
    for symbol_index in range(symbols):
        for start in range(0, timestamps, chunk_hours):
            end = min(start + chunk_hours, timestamps)
            context_start = max(0, start - context_hours)
            feature_values = np.ascontiguousarray(
                normalized_features[context_start:end, symbol_index].T[None]
            )
            values = torch.from_numpy(feature_values).to(device)
            prediction = model(values)[0].detach().cpu().numpy()
            prediction = np.transpose(prediction, (3, 0, 1, 2))
            output[start:end, symbol_index] = prediction[start - context_start :]
    if not np.isfinite(output).all() or np.any(np.diff(output, axis=-1) < -1e-6):
        raise RuntimeError("Round 54 predictions are nonfinite or quantile-crossed")
    return output


def _train_seed(
    dataset: DistributionalDataset,
    normalized_features: np.ndarray,
    normalized_returns: np.ndarray,
    feature_scaler: FeatureScaler,
    reward_scale_bps: float,
    *,
    seed: int,
    model_dir: Path,
    device: object,
    backend_kind: str,
    backend_device: str,
    spec: SequentialQSpec,
    progress: ProgressCallback | None,
) -> tuple[SequentialQArtifact, np.ndarray, tuple[Mapping[str, object], ...]]:
    del feature_scaler
    torch.manual_seed(seed)
    model = DuelingDistributionalQTCN(
        input_channels=normalized_features.shape[-1], spec=spec
    ).to(device)
    target = DuelingDistributionalQTCN(
        input_channels=normalized_features.shape[-1], spec=spec
    ).to(device)
    target.load_state_dict(model.state_dict())
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    optimizer = ExplicitAdamW(
        tuple(model.parameters()),
        learning_rate=spec.learning_rate,
        weight_decay=spec.weight_decay,
    )
    training_pairs = _contiguous_window_pairs(
        role_mask(dataset, "training"),
        window_hours=spec.window_hours,
        stride_hours=spec.window_stride_hours,
    )
    validation_pairs = _contiguous_window_pairs(
        role_mask(dataset, "early_stop"),
        window_hours=spec.window_hours,
        stride_hours=spec.window_stride_hours,
    )
    generator = np.random.default_rng(seed)
    normalized_cost = spec.base_one_way_cost_bps / reward_scale_bps
    best_loss = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_target_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    optimizer_updates = 0
    epochs_run = 0
    history: list[Mapping[str, object]] = []
    warning_messages: list[str] = []
    for epoch in range(1, spec.maximum_epochs + 1):
        epochs_run = epoch
        order = generator.permutation(training_pairs.shape[0])
        model.train()
        batch_losses: list[float] = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for offset in range(0, order.size, spec.batch_size):
                selected = training_pairs[order[offset : offset + spec.batch_size]]
                feature_values, return_values = _batch_arrays(
                    normalized_features,
                    normalized_returns,
                    selected,
                    spec.window_hours,
                )
                values = torch.from_numpy(feature_values).to(device)
                returns = torch.from_numpy(return_values).to(device)
                optimizer.zero_grad(set_to_none=True)
                output = model(values)
                with torch.no_grad():
                    target_output = target(values)
                    targets = bellman_quantile_targets(
                        returns[:, spec.supervised_start : -1],
                        output[..., spec.supervised_start + 1 :].detach(),
                        target_output[..., spec.supervised_start + 1 :],
                        normalized_one_way_cost=normalized_cost,
                        discount_factor=spec.discount_factor,
                    )
                current = output[..., spec.supervised_start : -1]
                loss = quantile_huber_loss(current, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, foreach=False
                )
                optimizer.step()
                _polyak_update(target, model, spec.target_polyak_rate)
                optimizer_updates += 1
                batch_losses.append(float(loss.detach().cpu()))
        warning_messages.extend(str(item.message) for item in caught)
        validation_loss, zero_loss = _role_td_loss(
            model,
            target,
            normalized_features,
            normalized_returns,
            validation_pairs,
            reward_scale_bps=reward_scale_bps,
            device=device,
            spec=spec,
        )
        improved = validation_loss < best_loss - spec.minimum_improvement
        if improved:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = _clone_state(model)
            best_target_state = _clone_state(target)
            stale_epochs = 0
        else:
            stale_epochs += 1
        row = {
            "seed": seed,
            "epoch": epoch,
            "optimizer_updates": optimizer_updates,
            "training_td_loss": float(np.mean(batch_losses)),
            "early_stop_td_loss": validation_loss,
            "zero_q_early_stop_td_loss": zero_loss,
            "early_stop_td_skill": 1.0 - validation_loss / zero_loss,
            "best_early_stop_td_loss": best_loss,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
        }
        if not all(
            math.isfinite(float(value))
            for value in row.values()
            if isinstance(value, (float, int))
        ):
            raise RuntimeError("Round 54 training produced nonfinite diagnostics")
        history.append(row)
        if progress is not None:
            progress("round54_epoch", row)
        if stale_epochs >= spec.early_stopping_patience:
            break
    fallback = _fallback_messages(warning_messages)
    if fallback:
        raise RuntimeError(f"Round 54 training used CPU fallback: {fallback}")
    if best_state is None or best_target_state is None:
        raise RuntimeError("Round 54 training did not retain a best state")
    model.load_state_dict(best_state)
    target.load_state_dict(best_target_state)
    final_loss, final_zero_loss = _role_td_loss(
        model,
        target,
        normalized_features,
        normalized_returns,
        validation_pairs,
        reward_scale_bps=reward_scale_bps,
        device=device,
        spec=spec,
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / f"round54_sequential_q_seed_{seed}.pt"
    torch.save(best_state, artifact_path)
    predictions = _predict_dataset(
        model,
        normalized_features,
        device=device,
        spec=spec,
    )
    probe_features = normalized_features[: spec.window_hours * 2]
    original_probe = _predict_dataset(
        model,
        probe_features,
        device=device,
        spec=spec,
        chunk_hours=spec.window_hours * 2,
    )
    reloaded = DuelingDistributionalQTCN(
        input_channels=normalized_features.shape[-1], spec=spec
    ).to(device)
    reloaded.load_state_dict(
        torch.load(artifact_path, map_location="cpu", weights_only=True)
    )
    reloaded_predictions = _predict_dataset(
        reloaded,
        probe_features,
        device=device,
        spec=spec,
        chunk_hours=spec.window_hours * 2,
    )
    reload_error = float(
        np.max(
            np.abs(
                reloaded_predictions
                - original_probe
            )
        )
    )
    artifact = SequentialQArtifact(
        seed=seed,
        epochs=epochs_run,
        best_epoch=best_epoch,
        optimizer_updates=optimizer_updates,
        best_early_stop_td_loss=final_loss,
        zero_q_early_stop_td_loss=final_zero_loss,
        early_stop_td_skill=1.0 - final_loss / final_zero_loss,
        reward_scale_bps=reward_scale_bps,
        parameter_count=sum(value.numel() for value in model.parameters()),
        backend_kind=backend_kind,
        backend_device=backend_device,
        path=str(artifact_path),
        bytes=artifact_path.stat().st_size,
        sha256=_file_sha256(artifact_path),
        reload_max_abs_q_error=reload_error,
        warning_count=len(warning_messages),
    )
    return artifact, predictions * reward_scale_bps, tuple(history)


def train_sequential_q_ensemble(
    dataset: DistributionalDataset,
    *,
    model_dir: Path,
    compute_backend: str = "auto",
    spec: SequentialQSpec = DEFAULT_SPEC,
    progress: ProgressCallback | None = None,
) -> SequentialQEnsemble:
    """Train three independently initialized distributional Bellman models.

    Args:
        dataset: Retained chronological source dataset.
        model_dir: Directory for persisted per-seed model states.
        compute_backend: Requested registered compute backend identifier.
        spec: Frozen sequential model and reward specification.
        progress: Optional callback receiving phase and progress mapping.

    Returns:
        Per-seed sequential Q forecasts, artifacts, scalers and backend
        qualification evidence.

    Raises:
        ValueError: Specification or selected training data is invalid.
    """

    spec.validate()
    training_mask = role_mask(dataset, "training")
    feature_scaler = fit_feature_scaler(dataset, training_mask)
    reward_scale_bps = fit_reward_scale_bps(dataset, training_mask)
    normalized_features = feature_scaler.transform(dataset.features)
    normalized_returns = (
        dataset.hourly_return_bps.astype(np.float64) / reward_scale_bps
    ).astype(np.float32)
    device, preflight = sequential_q_preflight(compute_backend, spec)
    artifacts: list[SequentialQArtifact] = []
    predictions: list[np.ndarray] = []
    history: list[Mapping[str, object]] = []
    for seed in spec.seeds:
        if progress is not None:
            progress("round54_seed", {"seed": seed, "status": "started"})
        artifact, seed_predictions, seed_history = _train_seed(
            dataset,
            normalized_features,
            normalized_returns,
            feature_scaler,
            reward_scale_bps,
            seed=seed,
            model_dir=model_dir,
            device=device,
            backend_kind=str(preflight["backend_kind"]),
            backend_device=str(preflight["backend_device"]),
            spec=spec,
            progress=progress,
        )
        artifacts.append(artifact)
        predictions.append(seed_predictions)
        history.extend(seed_history)
        if progress is not None:
            progress(
                "round54_seed",
                {
                    "seed": seed,
                    "status": "complete",
                    "best_epoch": artifact.best_epoch,
                    "early_stop_td_skill": artifact.early_stop_td_skill,
                },
            )
    stacked = np.stack(predictions).astype(np.float32)
    return SequentialQEnsemble(
        seed_q_bps=stacked,
        artifacts=tuple(artifacts),
        feature_scaler=feature_scaler,
        reward_scale_bps=reward_scale_bps,
        backend_kind=str(preflight["backend_kind"]),
        backend_device=str(preflight["backend_device"]),
        preflight=preflight,
        training_history=tuple(history),
    )


def policy_score(seed_q_bps: np.ndarray, policy_id: str) -> np.ndarray:
    """Select the registered scalar scoring view of Q quantiles.

    Args:
        seed_q_bps: Seed-by-time-by-symbol-by-prior-position-by-action-by-
            quantile grid in basis points.
        policy_id: Registered median or lower-tail scoring policy identifier.

    Returns:
        Float64 score grid without the quantile axis.

    Raises:
        ValueError: Q tensor dimensions or exact finite values are invalid.
        KeyError: The policy is not registered.
    """
    label = "Round 54 seed-Q tensor has invalid dimensions or values"
    values = _real_numeric_array(seed_q_bps, 6, label)
    if min(values.shape[:3]) <= 0 or values.shape[-3:] != (
        len(ACTIONS),
        len(ACTIONS),
        len(QUANTILE_LEVELS),
    ):
        raise ValueError(label)
    values = _exact_float64_vector(values.ravel(), label).reshape(values.shape)
    if type(policy_id) is not str:
        raise KeyError(policy_id)
    if policy_id == POLICY_IDS[0]:
        return values[..., 2]
    if policy_id == POLICY_IDS[1]:
        with np.errstate(over="ignore", invalid="ignore"):
            scores = np.mean(values[..., :2], axis=-1)
        _require_finite_values(scores, label)
        return scores
    raise KeyError(policy_id)


def pairwise_seed_score_spearman(
    seed_q_bps: np.ndarray,
    mask: np.ndarray,
    policy_id: str,
) -> float:
    """Measure minimum pairwise seed score rank association.

    Args:
        seed_q_bps: Aligned per-seed sequential Q quantile grid.
        mask: Timestamp selection mask for the compared role.
        policy_id: Registered scalar scoring policy identifier.

    Returns:
        Minimum finite pairwise Spearman statistic, with undefined associations
        treated as zero.

    Raises:
        ValueError: Q score values or selected row mask are invalid.
        KeyError: The policy is not registered.
    """
    scores = policy_score(seed_q_bps, policy_id)
    mask = _boolean_row_mask(
        mask, scores.shape[1], "Round 54 comparison mask is invalid"
    )
    scores = scores[:, mask]
    rows: list[float] = []
    for left in range(scores.shape[0]):
        for right in range(left + 1, scores.shape[0]):
            left_values, right_values = scores[left].ravel(), scores[right].ravel()
            if np.min(left_values) == np.max(left_values) or np.min(
                right_values
            ) == np.max(right_values):
                rows.append(0.0)
                continue
            result = spearmanr(left_values, right_values)
            value = float(result.statistic)
            rows.append(value if math.isfinite(value) else 0.0)
    return min(rows) if rows else 0.0


def consensus_policy_actions(
    seed_q_bps: np.ndarray,
    mask: np.ndarray,
    policy_id: str,
) -> tuple[np.ndarray, dict[str, object]]:
    """Generate one deterministic stateful action ledger with all-seed consensus.

    Args:
        seed_q_bps: Aligned per-seed Q quantiles in basis points.
        mask: Nonempty contiguous timestamp selection mask.
        policy_id: Registered scalar scoring policy identifier.

    Returns:
        Time-by-symbol int8 stateful position ledger and decision-agreement
        metrics.

    Raises:
        ValueError: Q score grid or selected role is invalid.
    """

    scores = policy_score(seed_q_bps, policy_id)
    if scores.shape[0] != len(DEFAULT_SPEC.seeds) or scores.shape[2] != len(SYMBOLS):
        raise ValueError("Round 54 policy score grid differs from the role mask")
    mask = _boolean_row_mask(
        mask, scores.shape[1], "Round 54 policy role mask is invalid"
    )
    indexes = np.flatnonzero(mask)
    if indexes.size == 0 or not np.all(np.diff(indexes) == 1):
        raise ValueError("Round 54 policy role must be one contiguous nonempty interval")
    actions = np.zeros((mask.size, len(SYMBOLS)), dtype=np.int8)
    positions = np.zeros(len(SYMBOLS), dtype=np.int8)
    unanimous_decisions = 0
    changed_decisions = 0
    considered = 0
    for index in indexes:
        for symbol_index in range(len(SYMBOLS)):
            considered += 1
            previous_index = int(positions[symbol_index]) + 1
            seed_scores = scores[:, index, symbol_index, previous_index, :]
            seed_choices = np.argmax(seed_scores, axis=1)
            ensemble_choice = int(np.argmax(np.median(seed_scores, axis=0)))
            unanimous = bool(np.all(seed_choices == ensemble_choice))
            with np.errstate(over="ignore", invalid="ignore"):
                advantages = (
                    seed_scores[:, ensemble_choice] - seed_scores[:, previous_index]
                )
            if not np.isfinite(advantages).all():
                raise ValueError("Round 54 policy advantage is nonfinite")
            if unanimous:
                unanimous_decisions += 1
            if unanimous and float(np.min(advantages)) > 0.0:
                selected_position = ACTIONS[ensemble_choice]
                if selected_position != int(positions[symbol_index]):
                    changed_decisions += 1
                positions[symbol_index] = selected_position
            actions[index, symbol_index] = positions[symbol_index]
    return actions, {
        "policy_id": policy_id,
        "considered_symbol_hours": considered,
        "unanimous_symbol_hours": unanimous_decisions,
        "unanimous_fraction": unanimous_decisions / considered,
        "position_changes": changed_decisions,
    }


def _maximum_drawdown(equity: np.ndarray) -> float:
    peaks = np.maximum.accumulate(equity)
    return float(np.max(1.0 - equity / peaks))


def _block_bootstrap_mean(
    values: np.ndarray,
    *,
    seed: int,
    samples: int,
    block_hours: int,
    lower_quantile: float,
) -> dict[str, object]:
    rows = np.asarray(values, dtype=np.float64)
    if rows.ndim != 1 or rows.size == 0 or not np.isfinite(rows).all():
        raise ValueError("Round 54 bootstrap returns are invalid")
    block = min(block_hours, rows.size)
    blocks = int(math.ceil(rows.size / block))
    generator = np.random.default_rng(seed)
    output = np.empty(samples, dtype=np.float64)
    for sample in range(samples):
        starts = generator.integers(0, rows.size, size=blocks)
        indexes = np.concatenate(
            [(np.arange(block, dtype=np.int64) + start) % rows.size for start in starts]
        )[: rows.size]
        output[sample] = float(np.mean(rows[indexes]))
    return {
        "samples": samples,
        "block_hours": block,
        "lower_quantile": lower_quantile,
        "lower_bps": float(np.quantile(output, lower_quantile)),
        "median_bps": float(np.median(output)),
        "upper_bps": float(np.quantile(output, 1.0 - lower_quantile)),
    }


def replay_consensus_actions(
    dataset: DistributionalDataset,
    actions: np.ndarray,
    mask: np.ndarray,
    *,
    policy_id: str,
    role: str,
    scenario: str,
    one_way_cost_bps: float,
    bootstrap_seed: int,
    spec: SequentialQSpec = DEFAULT_SPEC,
) -> SequentialReplay:
    """Replay a fixed action ledger and force-close every terminal position.

    Args:
        dataset: Retained hourly source returns and clock.
        actions: Time-by-symbol fixed position ledger.
        mask: Nonempty contiguous timestamp selection mask.
        policy_id: Label for the registered scoring policy.
        role: Label for the retained chronological role.
        scenario: Label for the repricing scenario.
        one_way_cost_bps: One-way transition cost in basis points.
        bootstrap_seed: Seed for the conditional replay bootstrap.
        spec: Frozen sequential model and replay specification.

    Returns:
        Conditional position, transition, return and equity arrays with fixed-
        ledger metrics.

    Raises:
        ValueError: Actual action, clock, role, cost or bootstrap inputs
            are invalid.
        RuntimeError: Conditional portfolio returns or equity are invalid.
    """

    label = "Round 54 replay inputs are invalid"
    if (
        not isinstance(dataset, DistributionalDataset)
        or not isinstance(spec, SequentialQSpec)
        or type(policy_id) is not str
        or policy_id not in POLICY_IDS
        or type(role) is not str
        or not role
        or type(scenario) is not str
        or not scenario
        or type(one_way_cost_bps) not in (int, float)
        or not 0 <= one_way_cost_bps <= sys.float_info.max / 2
        or type(bootstrap_seed) is not int
        or bootstrap_seed < 0
        or not _valid_bootstrap_spec(spec)
    ):
        raise ValueError(label)
    clock = _ordered_millisecond_clock(dataset.timestamps_ms, "Round 54 replay")
    hourly = _real_numeric_array(dataset.hourly_return_bps, 2, label)
    if (
        hourly.shape != (clock.size, len(SYMBOLS))
        or np.any(np.diff(clock) != 3_600_000)
        or clock[-1] > 253_402_300_799_999  # Last UTC millisecond in year 9999.
        or not isinstance(actions, np.ndarray)
        or actions.shape != hourly.shape
        or actions.dtype.kind not in "iu"
        or np.ma.is_masked(actions)
    ):
        raise ValueError(label)
    mask = _boolean_row_mask(mask, clock.size, label)
    indexes = np.flatnonzero(mask)
    if not np.all(np.diff(indexes) == 1):
        raise ValueError("Round 54 replay role must be contiguous")
    selected = np.asarray(actions)[indexes]
    if not np.isin(selected, ACTIONS).all():
        raise ValueError("Round 54 action ledger contains an invalid position")
    selected_actions = selected.astype(np.int8, copy=True)
    selected_hourly = _exact_float64_vector(hourly[indexes].ravel(), label).reshape(
        selected_actions.shape
    )
    previous = np.vstack(
        (np.zeros((1, len(SYMBOLS)), dtype=np.int8), selected_actions[:-1])
    )
    transition_units = np.abs(selected_actions - previous).astype(np.int8)
    with np.errstate(over="ignore", invalid="ignore"):
        symbol_net_bps = (
            selected_actions.astype(np.float64) * selected_hourly
            - one_way_cost_bps * transition_units
        )
        terminal_units = np.abs(selected_actions[-1]).astype(np.int8)
        symbol_net_bps[-1] -= one_way_cost_bps * terminal_units
        portfolio_bps = np.mean(symbol_net_bps, axis=1)
        fractions = portfolio_bps / 10_000.0
        equity = np.cumprod(1.0 + fractions)
    if np.any(fractions <= -1.0) or not np.isfinite(fractions).all():
        raise RuntimeError("Round 54 replay produced invalid portfolio returns")
    if not np.isfinite(equity).all() or np.any(equity <= 0.0):
        raise RuntimeError("Round 54 replay produced invalid equity")
    positive = float(np.sum(portfolio_bps[portfolio_bps > 0.0]))
    negative = float(-np.sum(portfolio_bps[portfolio_bps < 0.0]))
    changes = selected_actions != previous
    entries = (previous == 0) & (selected_actions != 0)
    exits = (previous != 0) & (selected_actions == 0)
    flips = (
        (previous != 0)
        & (selected_actions != 0)
        & (previous != selected_actions)
    )
    closed_trades = int(np.count_nonzero(exits) + np.count_nonzero(flips))
    closed_trades += int(np.count_nonzero(terminal_units))
    timestamps = dataset.timestamps_ms[indexes]
    day_labels = np.asarray(
        [datetime.fromtimestamp(int(value) / 1_000, tz=UTC).date() for value in timestamps]
    )
    month_labels = np.asarray(
        [datetime.fromtimestamp(int(value) / 1_000, tz=UTC).strftime("%Y-%m") for value in timestamps]
    )
    active_days = len(
        {
            day_labels[row]
            for row in range(day_labels.size)
            if bool(np.any(changes[row]))
        }
    )
    monthly: list[dict[str, object]] = []
    for month in np.unique(month_labels):
        month_mask = month_labels == month
        month_equity = float(np.prod(1.0 + fractions[month_mask]))
        monthly.append(
            {
                "month": str(month),
                "hours": int(np.count_nonzero(month_mask)),
                "active_hours": int(np.count_nonzero(np.any(changes[month_mask], axis=1))),
                "total_net_return_fraction": month_equity - 1.0,
            }
        )
    symbol_totals = np.sum(symbol_net_bps, axis=0)
    absolute_total = float(np.sum(np.abs(symbol_totals)))
    metrics: dict[str, object] = {
        "policy_id": policy_id,
        "role": role,
        "scenario": scenario,
        "one_way_cost_bps": one_way_cost_bps,
        "hours": int(indexes.size),
        "total_net_return_fraction": float(equity[-1] - 1.0),
        "maximum_drawdown_fraction": _maximum_drawdown(equity),
        "mean_hourly_portfolio_bps": float(np.mean(portfolio_bps)),
        "profit_factor": positive / negative if negative > 0.0 else None,
        "position_change_events": int(np.count_nonzero(changes)),
        "transition_units": int(np.sum(transition_units) + np.sum(terminal_units)),
        "entries": int(np.count_nonzero(entries) + np.count_nonzero(flips)),
        "exits": int(np.count_nonzero(exits) + np.count_nonzero(flips) + np.count_nonzero(terminal_units)),
        "flips": int(np.count_nonzero(flips)),
        "closed_trades": closed_trades,
        "active_days": active_days,
        "positive_months": int(
            sum(float(row["total_net_return_fraction"]) > 0.0 for row in monthly)
        ),
        "symbol_net_bps": {
            symbol: float(symbol_totals[index])
            for index, symbol in enumerate(SYMBOLS)
        },
        "symbol_closed_trades": {
            symbol: int(
                np.count_nonzero(exits[:, index])
                + np.count_nonzero(flips[:, index])
                + terminal_units[index]
            )
            for index, symbol in enumerate(SYMBOLS)
        },
        "symbols_with_activity": int(
            sum(np.any(changes[:, index]) for index in range(len(SYMBOLS)))
        ),
        "maximum_single_symbol_fraction_of_absolute_net_pnl": (
            float(np.max(np.abs(symbol_totals)) / absolute_total)
            if absolute_total > 0.0
            else 1.0
        ),
        "monthly": monthly,
        "bootstrap_mean_hourly_portfolio_bps": _block_bootstrap_mean(
            portfolio_bps,
            seed=bootstrap_seed,
            samples=spec.bootstrap_samples,
            block_hours=spec.bootstrap_block_hours,
            lower_quantile=spec.bootstrap_lower_quantile,
        ),
    }
    return SequentialReplay(
        policy_id=policy_id,
        role=role,
        scenario=scenario,
        one_way_cost_bps=one_way_cost_bps,
        timestamps_ms=timestamps.copy(),
        actions=selected_actions,
        symbol_net_bps=symbol_net_bps,
        portfolio_return_bps=portfolio_bps,
        metrics=metrics,
    )


__all__ = [
    "ACTIONS",
    "DEFAULT_SPEC",
    "DuelingDistributionalQTCN",
    "POLICY_IDS",
    "QUANTILE_LEVELS",
    "ROUND",
    "SequentialQArtifact",
    "SequentialQEnsemble",
    "SequentialQSpec",
    "SequentialReplay",
    "bellman_quantile_targets",
    "consensus_policy_actions",
    "fit_reward_scale_bps",
    "pairwise_seed_score_spearman",
    "policy_score",
    "quantile_huber_loss",
    "replay_consensus_actions",
    "sequential_q_preflight",
    "train_sequential_q_ensemble",
    "transition_reward_bps",
]
