"""Causal daily refit and abstaining policy utilities for gross models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np

from .microstructure_architecture import (
    GrossActionScoreBatch,
    _exact_index_clock_vector,
    _finite_mean,
    _gross_real_vector,
    _gross_score_arrays,
)
from .microstructure_features import (
    MicrostructureDataset,
    _dataset_real_scalar,
    validate_microstructure_dataset,
)
from .microstructure_model import TradingMetrics, _simulate_non_overlapping_trace
from .microstructure_validation import nonnegative_native_integer


WALK_FORWARD_SCHEMA_VERSION = "gross-daily-walk-forward-v1"
_DAY_MS = 86_400_000


@dataclass(frozen=True)
class WalkForwardFitSpec:
    candidate_id: str
    training_window_days: int
    early_stop_days: int
    calibration_days: int
    recency_half_life_days: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("walk-forward candidate_id cannot be empty")
        for field in ("training_window_days", "early_stop_days", "calibration_days"):
            nonnegative_native_integer(getattr(self, field), f"walk-forward {field}")
        if self.training_window_days > 36_600:
            raise ValueError("walk-forward training window exceeds 36,600 days")
        if self.training_window_days != 0 and self.training_window_days < 10:
            raise ValueError(
                "walk-forward training window must be zero or at least 10 days"
            )
        if not 1 <= self.early_stop_days <= 10:
            raise ValueError("walk-forward early-stop window is invalid")
        if not 1 <= self.calibration_days <= 10:
            raise ValueError("walk-forward calibration window is invalid")
        if self.recency_half_life_days is not None:
            half_life = _dataset_real_scalar(
                self.recency_half_life_days, "walk-forward recency half-life"
            )
            if half_life < 1.0:
                raise ValueError("walk-forward recency half-life is invalid")


@dataclass(frozen=True)
class WalkForwardDayPlan:
    evaluation_day_id: int
    train_indexes: np.ndarray
    early_stop_indexes: np.ndarray
    calibration_indexes: np.ndarray
    evaluation_indexes: np.ndarray
    evidence: Mapping[str, object]


@dataclass(frozen=True)
class ActionTrace:
    metrics: TradingMetrics
    gross_bps: tuple[float, ...]
    net_bps: tuple[float, ...]
    sides: tuple[int, ...]
    timestamps_ms: tuple[int, ...]
    source_endpoint_indexes: tuple[int, ...]
    portfolio_claim: bool = False
    trading_authority: bool = False

    @property
    def mean_gross_bps(self) -> float:
        """Summarize retained signed gross outcomes.

        Returns:
            Arithmetic mean in basis points, or zero when the trace is empty.
        """
        return float(np.mean(self.gross_bps)) if self.gross_bps else 0.0

    @property
    def total_gross_bps(self) -> float:
        """Sum retained signed gross outcomes.

        Returns:
            Total gross basis points, or zero when the trace is empty.
        """
        return float(np.sum(self.gross_bps)) if self.gross_bps else 0.0

    def asdict(self) -> dict[str, object]:
        """Materialize the research-only non-overlapping trace.

        Returns:
            Metrics, exact endpoint and time identities, outcomes and authority flags.
        """
        output = asdict(self)
        output["mean_gross_bps"] = self.mean_gross_bps
        output["total_gross_bps"] = self.total_gross_bps
        return output


@dataclass(frozen=True)
class ThresholdSelection:
    accepted: bool
    threshold: float | None
    quantile: float | None
    selected_trace: ActionTrace
    candidates: tuple[Mapping[str, object], ...]
    rejection_reasons: tuple[str, ...]
    trading_authority: bool = False

    def asdict(self) -> dict[str, object]:
        """Materialize calibration-only threshold selection evidence.

        Returns:
            Selected threshold or abstention, trace, candidate diagnostics and reasons.
        """
        return {
            "accepted": self.accepted,
            "threshold": self.threshold,
            "quantile": self.quantile,
            "selected_trace": self.selected_trace.asdict(),
            "candidates": [dict(value) for value in self.candidates],
            "rejection_reasons": list(self.rejection_reasons),
            "trading_authority": self.trading_authority,
        }


def _window_indexes(
    times: np.ndarray,
    latest_exit: np.ndarray,
    event_mask: np.ndarray,
    *,
    first_ms: int,
    end_exclusive_ms: int,
    next_role_start_ms: int | None,
) -> np.ndarray:
    first = int(np.searchsorted(times, first_ms, side="left"))
    end = int(np.searchsorted(times, end_exclusive_ms, side="left"))
    selected = event_mask[first:end]
    if next_role_start_ms is not None:
        selected = selected & (latest_exit[first:end] < next_role_start_ms)
    return first + np.flatnonzero(selected).astype(np.int64, copy=False)


def plan_walk_forward_day(
    dataset: MicrostructureDataset,
    event_mask: np.ndarray,
    *,
    evaluation_day_id: int,
    corpus_start_day_id: int,
    spec: WalkForwardFitSpec,
    minimum_rows: int = 256,
) -> WalkForwardDayPlan:
    """Build purged train/stop/calibration/evaluation roles for one day.

    Args:
        dataset: Source causal features and exact decision and exit clocks.
        event_mask: Aligned mask selecting the experiment's causal event rows.
        evaluation_day_id: UTC epoch day of the forward evaluation.
        corpus_start_day_id: First UTC epoch day available to the training role.
        spec: Frozen rolling or expanding training and calibration settings.
        minimum_rows: Minimum required population of each selected role.

    Returns:
        Source indexes in each chronological role and retained purge evidence.

    Raises:
        ValueError: Source, window, population or lifecycle contract is invalid.
    """

    validate_microstructure_dataset(dataset)
    if (
        not isinstance(event_mask, np.ndarray)
        or event_mask.shape != (dataset.rows,)
        or event_mask.dtype.kind != "b"
    ):
        raise ValueError("walk-forward event mask shape or type is invalid")
    mask = event_mask
    evaluation_day = nonnegative_native_integer(
        evaluation_day_id, "walk-forward evaluation_day_id"
    )
    corpus_day = nonnegative_native_integer(
        corpus_start_day_id, "walk-forward corpus_start_day_id"
    )
    minimum = nonnegative_native_integer(minimum_rows, "walk-forward minimum_rows")
    if (
        evaluation_day <= corpus_day
        or minimum < 32
        or (evaluation_day + 1) * _DAY_MS > np.iinfo(np.int64).max
        or not isinstance(spec, WalkForwardFitSpec)
    ):
        raise ValueError("walk-forward day planning inputs are invalid")
    times = dataset.decision_time_ms.astype(np.int64, copy=False)
    latest_exit = np.maximum(
        dataset.long_exit_time_ms.astype(np.int64, copy=False),
        dataset.short_exit_time_ms.astype(np.int64, copy=False),
    )
    evaluation_start = evaluation_day * _DAY_MS
    calibration_start = (evaluation_day - int(spec.calibration_days)) * _DAY_MS
    early_stop_start = (
        evaluation_day - int(spec.calibration_days) - int(spec.early_stop_days)
    ) * _DAY_MS
    if spec.training_window_days == 0:
        train_start = corpus_day * _DAY_MS
    else:
        train_start = (
            max(
                corpus_day,
                evaluation_day
                - int(spec.calibration_days)
                - int(spec.early_stop_days)
                - int(spec.training_window_days),
            )
            * _DAY_MS
        )
    train = _window_indexes(
        times,
        latest_exit,
        mask,
        first_ms=train_start,
        end_exclusive_ms=early_stop_start,
        next_role_start_ms=early_stop_start,
    )
    early_stop = _window_indexes(
        times,
        latest_exit,
        mask,
        first_ms=early_stop_start,
        end_exclusive_ms=calibration_start,
        next_role_start_ms=calibration_start,
    )
    calibration = _window_indexes(
        times,
        latest_exit,
        mask,
        first_ms=calibration_start,
        end_exclusive_ms=evaluation_start,
        next_role_start_ms=evaluation_start,
    )
    evaluation = _window_indexes(
        times,
        latest_exit,
        mask,
        first_ms=evaluation_start,
        end_exclusive_ms=evaluation_start + _DAY_MS,
        next_role_start_ms=evaluation_start + _DAY_MS,
    )
    roles = {
        "train": train,
        "early_stop": early_stop,
        "calibration": calibration,
        "evaluation": evaluation,
    }
    insufficient = {
        name: len(indexes) for name, indexes in roles.items() if len(indexes) < minimum
    }
    if insufficient:
        raise ValueError(f"walk-forward role support is insufficient: {insufficient}")
    evidence = {
        "schema_version": WALK_FORWARD_SCHEMA_VERSION,
        "evaluation_day_id": evaluation_day,
        "train_start_day_id": train_start // _DAY_MS,
        "early_stop_start_day_id": early_stop_start // _DAY_MS,
        "calibration_start_day_id": calibration_start // _DAY_MS,
        "evaluation_start_day_id": evaluation_day,
        "training_rows": len(train),
        "early_stop_rows": len(early_stop),
        "calibration_rows": len(calibration),
        "evaluation_rows": len(evaluation),
        "train_last_exit_ms": int(
            max(
                np.max(dataset.long_exit_time_ms[train]),
                np.max(dataset.short_exit_time_ms[train]),
            )
        ),
        "early_stop_last_exit_ms": int(
            max(
                np.max(dataset.long_exit_time_ms[early_stop]),
                np.max(dataset.short_exit_time_ms[early_stop]),
            )
        ),
        "calibration_last_exit_ms": int(
            max(
                np.max(dataset.long_exit_time_ms[calibration]),
                np.max(dataset.short_exit_time_ms[calibration]),
            )
        ),
        "terminal_holdout_accessed": False,
    }
    if (
        int(evidence["train_last_exit_ms"]) >= early_stop_start
        or int(evidence["early_stop_last_exit_ms"]) >= calibration_start
        or int(evidence["calibration_last_exit_ms"]) >= evaluation_start
    ):
        raise ValueError("walk-forward purge contract failed")
    return WalkForwardDayPlan(
        evaluation_day_id=evaluation_day,
        train_indexes=train,
        early_stop_indexes=early_stop,
        calibration_indexes=calibration,
        evaluation_indexes=evaluation,
        evidence=evidence,
    )


def recency_weighted_uniqueness(
    dataset: MicrostructureDataset,
    indexes: np.ndarray,
    uniqueness: np.ndarray,
    *,
    half_life_days: float | None,
) -> np.ndarray:
    """Normalize label uniqueness with optional causal recency decay.

    Args:
        dataset: Source decision clocks defining the selected role's age.
        indexes: Selected source row identities.
        uniqueness: Positive weights aligned to those selected rows.
        half_life_days: Optional decay half-life in UTC days; None disables decay.

    Returns:
        Positive normalized float32 weights for the selected role.

    Raises:
        ValueError: Weights or recency setting are invalid.
    """
    label = "walk-forward uniqueness weights are invalid"
    selected = _exact_index_clock_vector(indexes, label)
    base = _gross_real_vector(uniqueness, label)
    times = _exact_index_clock_vector(dataset.decision_time_ms, label)
    if (
        len(times) != dataset.rows
        or np.any(times[1:] <= times[:-1])
        or base.shape != selected.shape
        or selected.size == 0
        or selected[-1] >= len(times)
        or np.any(selected[1:] <= selected[:-1])
        or np.any(base <= 0.0)
    ):
        raise ValueError(label)
    if half_life_days is None:
        output = base
    else:
        half_life = _dataset_real_scalar(half_life_days, "walk-forward half-life")
        if half_life < 1.0:
            raise ValueError("walk-forward half-life is invalid")
        age_days = (int(times[selected[-1]]) - times[selected]) / _DAY_MS
        with np.errstate(under="ignore"):
            output = base * np.exp2(-age_days / half_life)
    if np.any(output <= 0.0):
        raise ValueError("walk-forward recency weights are not representable")
    mean = _finite_mean(output)
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        normalized = (output / mean).astype(np.float32)
    if not np.all(np.isfinite(normalized)) or np.any(normalized <= 0.0):
        raise ValueError("walk-forward normalized weights are not representable")
    return normalized


def _empty_trace() -> ActionTrace:
    metrics = TradingMetrics(
        trades=0,
        total_net_bps=0.0,
        mean_net_bps=0.0,
        median_net_bps=0.0,
        win_rate=0.0,
        profit_factor=None,
        max_drawdown_bps=0.0,
        worst_trade_bps=0.0,
        best_trade_bps=0.0,
        long_trades=0,
        short_trades=0,
        active_days=0,
        trades_per_active_day=0.0,
    )
    return ActionTrace(metrics, (), (), (), (), ())


@dataclass(frozen=True)
class _PreparedActionTrace:
    endpoints: np.ndarray
    timestamps: np.ndarray
    gross: np.ndarray
    strength: np.ndarray
    long_exit_times: np.ndarray
    short_exit_times: np.ndarray
    long_targets: np.ndarray
    short_targets: np.ndarray
    long_edge: np.ndarray
    short_edge: np.ndarray
    probability: np.ndarray
    long_eligible: np.ndarray
    short_eligible: np.ndarray


def _prepare_action_trace(
    dataset: MicrostructureDataset,
    actual_gross_bps: np.ndarray,
    score: GrossActionScoreBatch,
    label: str,
) -> _PreparedActionTrace:
    validate_microstructure_dataset(dataset)
    endpoints, side, strength = _gross_score_arrays(score, label, max_rows=dataset.rows)
    gross = _gross_real_vector(actual_gross_bps, label)
    if gross.shape != (dataset.rows,):
        raise ValueError(label)
    timestamps = dataset.decision_time_ms[endpoints]
    decision_day = timestamps // _DAY_MS
    long_exit_times = dataset.long_exit_time_ms[endpoints]
    short_exit_times = dataset.short_exit_time_ms[endpoints]
    long_eligible = (
        (side == 1)
        & (long_exit_times // _DAY_MS == decision_day)
        & dataset.long_liquidity_eligible[endpoints]
    )
    short_eligible = (
        (side == -1)
        & (short_exit_times // _DAY_MS == decision_day)
        & dataset.short_liquidity_eligible[endpoints]
    )
    return _PreparedActionTrace(
        endpoints=endpoints,
        timestamps=timestamps,
        gross=gross[endpoints],
        strength=strength,
        long_exit_times=long_exit_times,
        short_exit_times=short_exit_times,
        long_targets=dataset.long_net_bps[endpoints],
        short_targets=dataset.short_net_bps[endpoints],
        long_edge=np.where(side == 1, strength, -1.0),
        short_edge=np.where(side == -1, strength, -1.0),
        probability=np.ones(len(endpoints), dtype=np.float64),
        long_eligible=long_eligible,
        short_eligible=short_eligible,
    )


def _simulate_prepared_action_trace(
    prepared: _PreparedActionTrace, threshold: float
) -> ActionTrace:
    trace = _simulate_non_overlapping_trace(
        timestamps=prepared.timestamps,
        long_exit_times=prepared.long_exit_times,
        short_exit_times=prepared.short_exit_times,
        long_targets=prepared.long_targets,
        short_targets=prepared.short_targets,
        long_edge=prepared.long_edge,
        short_edge=prepared.short_edge,
        long_probability=prepared.probability,
        short_probability=prepared.probability,
        edge_threshold=threshold,
        probability_threshold=1.0,
        long_eligible=prepared.long_eligible,
        short_eligible=prepared.short_eligible,
    )
    positions = np.searchsorted(
        prepared.timestamps, np.asarray(trace.timestamps, dtype=np.int64)
    )
    gross_values = tuple(
        float(side) * float(prepared.gross[position])
        for position, side in zip(positions, trace.sides, strict=True)
    )
    return ActionTrace(
        metrics=trace.metrics,
        gross_bps=gross_values,
        net_bps=trace.pnls,
        sides=trace.sides,
        timestamps_ms=trace.timestamps,
        source_endpoint_indexes=tuple(
            int(prepared.endpoints[position]) for position in positions
        ),
    )


def simulate_action_trace(
    dataset: MicrostructureDataset,
    actual_gross_bps: np.ndarray,
    score: GrossActionScoreBatch,
    *,
    strength_threshold: float,
) -> ActionTrace:
    """Simulate one position at a time with same-UTC-day fixed-horizon exits.

    Args:
        dataset: Source decision, exit, liquidity and after-cost outcome evidence.
        actual_gross_bps: Aligned gross returns for all source rows.
        score: Endpoint-aligned research sides and ranking strengths.
        strength_threshold: Nonnegative minimum selected strength.

    Returns:
        Hypothetical non-overlapping trace with retained gross and net outcomes.

    Raises:
        ValueError: Source, score or threshold contract is invalid.
    """

    label = "walk-forward action trace contract is invalid"
    threshold = _dataset_real_scalar(strength_threshold, label)
    if threshold < 0.0:
        raise ValueError(label)
    prepared = _prepare_action_trace(dataset, actual_gross_bps, score, label)
    return _simulate_prepared_action_trace(prepared, threshold)


def _positive_day_ratio(trace: ActionTrace) -> float:
    if not trace.timestamps_ms:
        return 0.0
    daily: dict[int, float] = {}
    for timestamp, value in zip(trace.timestamps_ms, trace.net_bps, strict=True):
        day = int(timestamp) // _DAY_MS
        daily[day] = daily.get(day, 0.0) + float(value)
    return float(np.mean(np.asarray(list(daily.values())) > 0.0))


def select_calibrated_threshold(
    dataset: MicrostructureDataset,
    actual_gross_bps: np.ndarray,
    score: GrossActionScoreBatch,
    *,
    quantiles: Sequence[float],
    minimum_trades: int,
    maximum_drawdown_bps: float,
    minimum_positive_day_ratio: float,
    drawdown_penalty: float,
) -> ThresholdSelection:
    """Select a prior-only threshold or return a mandatory abstention.

    Args:
        dataset: Source causal rows and exact after-cost outcome evidence.
        actual_gross_bps: Source-aligned gross return labels.
        score: Research-only scores in the calibration population.
        quantiles: Candidate strength quantiles strictly between zero and one.
        minimum_trades: Minimum eligible simulated trade count.
        maximum_drawdown_bps: Positive adverse drawdown limit in basis points.
        minimum_positive_day_ratio: Minimum fraction of positive represented UTC days.
        drawdown_penalty: Nonnegative adverse drawdown utility penalty.

    Returns:
        Selected calibration threshold and trace, or explicit abstention evidence.

    Raises:
        ValueError: Score or threshold policy contract is invalid.
    """

    label = "walk-forward threshold score contract is invalid"
    policy_label = "walk-forward threshold policy is invalid"
    if (
        isinstance(quantiles, (str, bytes))
        or not isinstance(quantiles, (Sequence, np.ndarray))
        or isinstance(quantiles, np.ndarray)
        and quantiles.ndim != 1
    ):
        raise ValueError(policy_label)
    requested = tuple(_dataset_real_scalar(value, policy_label) for value in quantiles)
    minimum_trades = nonnegative_native_integer(minimum_trades, policy_label)
    maximum_drawdown_bps = _dataset_real_scalar(maximum_drawdown_bps, policy_label)
    minimum_positive_day_ratio = _dataset_real_scalar(
        minimum_positive_day_ratio, policy_label
    )
    drawdown_penalty = _dataset_real_scalar(drawdown_penalty, policy_label)
    if (
        not requested
        or len(set(requested)) != len(requested)
        or any(not 0.0 < value < 1.0 for value in requested)
        or minimum_trades < 1
        or maximum_drawdown_bps <= 0.0
        or not 0.0 <= minimum_positive_day_ratio <= 1.0
        or drawdown_penalty < 0.0
    ):
        raise ValueError(policy_label)
    prepared = _prepare_action_trace(dataset, actual_gross_bps, score, label)
    active_values = prepared.strength[prepared.long_eligible | prepared.short_eligible]
    if not active_values.size:
        return ThresholdSelection(
            accepted=False,
            threshold=None,
            quantile=None,
            selected_trace=_empty_trace(),
            candidates=(),
            rejection_reasons=("calibration_has_no_active_scores",),
        )
    candidates: list[dict[str, object]] = []
    accepted: list[tuple[tuple[float, float, int], float, float, ActionTrace]] = []
    for quantile in requested:
        threshold = float(np.quantile(active_values, quantile))
        trace = _simulate_prepared_action_trace(prepared, threshold)
        positive_day_ratio = _positive_day_ratio(trace)
        reasons: list[str] = []
        if trace.metrics.trades < minimum_trades:
            reasons.append("minimum_calibration_trades_not_met")
        if trace.metrics.total_net_bps <= 0.0:
            reasons.append("calibration_total_net_not_positive")
        if trace.metrics.max_drawdown_bps > maximum_drawdown_bps:
            reasons.append("calibration_drawdown_limit_exceeded")
        if positive_day_ratio < minimum_positive_day_ratio:
            reasons.append("calibration_positive_day_ratio_not_met")
        utility = float(
            trace.metrics.total_net_bps
            - drawdown_penalty * trace.metrics.max_drawdown_bps
        )
        candidate = {
            "quantile": quantile,
            "threshold": threshold,
            "utility_bps": utility,
            "positive_day_ratio": positive_day_ratio,
            "metrics": asdict(trace.metrics),
            "accepted": not reasons,
            "rejection_reasons": reasons,
            "trading_authority": False,
        }
        candidates.append(candidate)
        if not reasons:
            accepted.append(
                (
                    (utility, trace.metrics.mean_net_bps, trace.metrics.trades),
                    quantile,
                    threshold,
                    trace,
                )
            )
    if not accepted:
        return ThresholdSelection(
            accepted=False,
            threshold=None,
            quantile=None,
            selected_trace=_empty_trace(),
            candidates=tuple(candidates),
            rejection_reasons=("no_calibration_threshold_passed_risk_gates",),
        )
    _rank, quantile, threshold, trace = max(accepted, key=lambda value: value[0])
    return ThresholdSelection(
        accepted=True,
        threshold=threshold,
        quantile=quantile,
        selected_trace=trace,
        candidates=tuple(candidates),
        rejection_reasons=(),
    )


__all__ = [
    "WALK_FORWARD_SCHEMA_VERSION",
    "ActionTrace",
    "ThresholdSelection",
    "WalkForwardDayPlan",
    "WalkForwardFitSpec",
    "plan_walk_forward_day",
    "recency_weighted_uniqueness",
    "select_calibrated_threshold",
    "simulate_action_trace",
]
