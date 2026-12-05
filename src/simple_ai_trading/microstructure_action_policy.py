"""Selective, research-only policy evaluation for adaptive barrier forecasts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from .microstructure_action_architecture import ActionValueEnsembleBatch
from .microstructure_barriers import (
    AdaptiveBarrierTargets,
    validate_adaptive_barrier_targets,
)
from .microstructure_features import (
    MicrostructureDataset,
)
from .microstructure_model import (
    TradingMetrics,
    _simulate_non_overlapping_trace,
)


ACTION_POLICY_SCHEMA_VERSION = "adaptive-action-policy-v1"
_DAY_MS = 86_400_000
_NO_TRADE_THRESHOLD = np.finfo(float).max
_PROFILES = {"conservative", "regular", "aggressive"}
_GATE_FIELDS = {
    "minimum_trades",
    "minimum_total_net_bps",
    "maximum_drawdown_bps",
    "minimum_positive_day_ratio",
    "minimum_worst_trade_bps",
    "minimum_profit_factor",
}


def _finite_policy_scalar(value: object, label: str) -> float:
    if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(
        value, (bool, np.bool_)
    ):
        raise ValueError(f"adaptive action {label} must be finite real numbers")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"adaptive action {label} must be finite real numbers"
        ) from exc
    if not math.isfinite(number):
        raise ValueError(f"adaptive action {label} must be finite real numbers")
    return number


def _policy_integer(value: object, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"adaptive action {label} is invalid")
    number = int(value)
    if not 0 <= number <= np.iinfo(np.int64).max:
        raise ValueError(f"adaptive action {label} is invalid")
    return number


@dataclass(frozen=True)
class ActionPolicySpec:
    profile: str
    epistemic_penalty: float
    minimum_profitable_probability: float
    minimum_member_agreement: float
    maximum_epistemic_std_bps: float
    minimum_lower_bound_bps: float

    def __post_init__(self) -> None:
        values = (
            self.epistemic_penalty,
            self.minimum_profitable_probability,
            self.minimum_member_agreement,
            self.maximum_epistemic_std_bps,
            self.minimum_lower_bound_bps,
        )
        if not isinstance(self.profile, str) or self.profile not in _PROFILES:
            raise ValueError("adaptive action policy profile is unsupported")
        for value in values:
            _finite_policy_scalar(value, "policy values")
        if (
            not 0.0 <= self.epistemic_penalty <= 5.0
            or not 0.5 <= self.minimum_profitable_probability < 1.0
            or not 0.5 <= self.minimum_member_agreement <= 1.0
            or self.maximum_epistemic_std_bps <= 0.0
            or self.minimum_lower_bound_bps >= 0.0
        ):
            raise ValueError("adaptive action policy values are outside bounds")


@dataclass(frozen=True)
class ActionScoreBatch:
    endpoint_indexes: np.ndarray
    side: np.ndarray
    strength_bps: np.ndarray
    eligible: np.ndarray
    profile: str
    trading_authority: bool = False
    execution_claim: bool = False
    profitability_claim: bool = False
    portfolio_claim: bool = False
    leverage_applied: bool = False

    @property
    def rows(self) -> int:
        """Count the original decision endpoints.

        Returns:
            Number of rows in the score batch.
        """
        return int(len(self.endpoint_indexes))


@dataclass(frozen=True)
class BarrierActionTrace:
    scenario: str
    metrics: TradingMetrics
    net_bps: tuple[float, ...]
    sides: tuple[int, ...]
    timestamps_ms: tuple[int, ...]
    exit_times_ms: tuple[int, ...]
    source_endpoint_indexes: tuple[int, ...]
    trading_authority: bool = False
    execution_claim: bool = False
    profitability_claim: bool = False
    portfolio_claim: bool = False
    leverage_applied: bool = False

    def asdict(self) -> dict[str, object]:
        """Materialize the retained scenario trace as a structured mapping.

        Returns:
            Metrics, source position identities, outcomes and research-only flags.
        """
        return asdict(self)


@dataclass(frozen=True)
class BarrierThresholdSelection:
    accepted: bool
    threshold_bps: float | None
    quantile: float | None
    base_trace: BarrierActionTrace
    stress_trace: BarrierActionTrace
    candidates: tuple[Mapping[str, object], ...]
    rejection_reasons: tuple[str, ...]
    trading_authority: bool = False
    execution_claim: bool = False
    profitability_claim: bool = False
    portfolio_claim: bool = False
    leverage_applied: bool = False

    def asdict(self) -> dict[str, object]:
        """Materialize the threshold-search evidence without changing its authority.

        Returns:
            Acceptance, threshold, base and stress traces, candidates and reasons.
        """
        return {
            "accepted": self.accepted,
            "threshold_bps": self.threshold_bps,
            "quantile": self.quantile,
            "base_trace": self.base_trace.asdict(),
            "stress_trace": self.stress_trace.asdict(),
            "candidates": [dict(value) for value in self.candidates],
            "rejection_reasons": list(self.rejection_reasons),
            "trading_authority": False,
            "execution_claim": False,
            "profitability_claim": False,
            "portfolio_claim": False,
            "leverage_applied": False,
        }


def _ordered_policy_endpoints(values: np.ndarray, label: str) -> np.ndarray:
    if (
        not isinstance(values, np.ndarray)
        or values.ndim != 1
        or not values.size
        or values.dtype.kind not in "iu"
        or values[0] < 0
        or int(values[-1]) > np.iinfo(np.int64).max
        or np.any(values[1:] <= values[:-1])
    ):
        raise ValueError(f"adaptive action {label} contract is invalid")
    return values.astype(np.int64, copy=False)


def _finite_policy_array(values: np.ndarray, label: str) -> np.ndarray:
    if not isinstance(values, np.ndarray) or values.dtype.kind not in "fiu":
        raise ValueError(f"adaptive action {label} contract is invalid")
    with np.errstate(over="ignore", invalid="ignore"):
        numeric = values.astype(np.float64, copy=False)
    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"adaptive action {label} contract is invalid")
    return numeric


def _only_research_claims(record: object) -> bool:
    return all(
        getattr(record, name) is False
        for name in (
            "trading_authority",
            "execution_claim",
            "profitability_claim",
            "portfolio_claim",
            "leverage_applied",
        )
    )


def _ensemble_arrays(ensemble: ActionValueEnsembleBatch) -> tuple[np.ndarray, ...]:
    endpoints = _ordered_policy_endpoints(ensemble.endpoint_indexes, "ensemble")
    arrays = tuple(
        _finite_policy_array(values, "ensemble")
        for values in (
            ensemble.long_mean_bps,
            ensemble.short_mean_bps,
            ensemble.long_epistemic_std_bps,
            ensemble.short_epistemic_std_bps,
            ensemble.long_profitable_probability,
            ensemble.short_profitable_probability,
            ensemble.long_lower_bps,
            ensemble.short_lower_bps,
            ensemble.long_upper_bps,
            ensemble.short_upper_bps,
            ensemble.long_positive_member_ratio,
            ensemble.short_positive_member_ratio,
        )
    )
    if (
        type(ensemble.member_count) is not int
        or ensemble.member_count < 2
        or not _only_research_claims(ensemble)
        or any(values.shape != endpoints.shape for values in arrays)
        or any(np.any(values < 0.0) for values in arrays[2:4])
        or any(
            np.any((values < 0.0) | (values > 1.0))
            for values in (*arrays[4:6], *arrays[10:12])
        )
        or np.any(arrays[6] > arrays[8])
        or np.any(arrays[7] > arrays[9])
    ):
        raise ValueError("adaptive action ensemble contract is invalid")
    return endpoints, *arrays


def derive_action_scores(
    ensemble: ActionValueEnsembleBatch,
    spec: ActionPolicySpec,
) -> ActionScoreBatch:
    """Select a side only when mean, class, tail and ensemble gates agree.

    Args:
        ensemble: Aligned action-value ensemble over selected source endpoints.
        spec: Frozen research policy specifying uncertainty and agreement limits.

    Returns:
        Endpoint-aligned signed sides, strengths, eligibility and profile.

    Raises:
        ValueError: The input ensemble contract is inconsistent.
    """

    (
        endpoints,
        long_mean,
        short_mean,
        long_std,
        short_std,
        long_probability,
        short_probability,
        long_lower,
        short_lower,
        _long_upper,
        _short_upper,
        long_agreement,
        short_agreement,
    ) = _ensemble_arrays(ensemble)
    with np.errstate(over="ignore", invalid="ignore"):
        long_strength = long_mean - spec.epistemic_penalty * long_std
        short_strength = short_mean - spec.epistemic_penalty * short_std
    if not np.all(np.isfinite(long_strength)) or not np.all(
        np.isfinite(short_strength)
    ):
        raise ValueError("adaptive action ensemble contract is invalid")
    long_eligible = (
        (long_strength > 0.0)
        & (long_probability >= spec.minimum_profitable_probability)
        & (long_agreement >= spec.minimum_member_agreement)
        & (long_std <= spec.maximum_epistemic_std_bps)
        & (long_lower >= spec.minimum_lower_bound_bps)
    )
    short_eligible = (
        (short_strength > 0.0)
        & (short_probability >= spec.minimum_profitable_probability)
        & (short_agreement >= spec.minimum_member_agreement)
        & (short_std <= spec.maximum_epistemic_std_bps)
        & (short_lower >= spec.minimum_lower_bound_bps)
    )
    choose_long = long_eligible & (~short_eligible | (long_strength >= short_strength))
    choose_short = short_eligible & ~choose_long
    side = np.zeros(len(endpoints), dtype=np.int8)
    side[choose_long] = 1
    side[choose_short] = -1
    strength = np.zeros(len(endpoints), dtype=np.float64)
    strength[choose_long] = long_strength[choose_long]
    strength[choose_short] = short_strength[choose_short]
    return ActionScoreBatch(
        endpoint_indexes=endpoints.copy(),
        side=side,
        strength_bps=strength,
        eligible=side != 0,
        profile=spec.profile,
    )


def _target_positions(
    targets: AdaptiveBarrierTargets,
    endpoints: np.ndarray,
) -> np.ndarray:
    positions = np.searchsorted(targets.source_indexes, endpoints)
    if np.any(positions >= targets.rows):
        raise ValueError("adaptive action endpoint is absent from barrier targets")
    if not np.array_equal(targets.source_indexes[positions], endpoints) or not np.all(
        targets.valid[positions]
    ):
        raise ValueError("adaptive action endpoint is not a valid barrier target")
    return positions


def _scenario_arrays(
    targets: AdaptiveBarrierTargets,
    scenario: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if scenario == "base":
        return (
            targets.base_long_net_bps,
            targets.base_short_net_bps,
            targets.base_long_exit_time_ms,
            targets.base_short_exit_time_ms,
        )
    if scenario == "stress":
        return (
            targets.stress_long_net_bps,
            targets.stress_short_net_bps,
            targets.stress_long_exit_time_ms,
            targets.stress_short_exit_time_ms,
        )
    raise ValueError("adaptive action target scenario is unsupported")


@dataclass(frozen=True)
class _PreparedBarrierInputs:
    endpoints: np.ndarray
    positions: np.ndarray
    timestamps: np.ndarray
    decision_days: np.ndarray
    strength: np.ndarray
    eligible: np.ndarray
    long_edge: np.ndarray
    short_edge: np.ndarray
    long_liquid: np.ndarray
    short_liquid: np.ndarray
    unit_probability: np.ndarray


@dataclass(frozen=True)
class _PreparedBarrierScenario:
    scenario: str
    long_values: np.ndarray
    short_values: np.ndarray
    long_exits: np.ndarray
    short_exits: np.ndarray
    long_eligible: np.ndarray
    short_eligible: np.ndarray


def _prepare_barrier_inputs(
    dataset: MicrostructureDataset,
    targets: AdaptiveBarrierTargets,
    score: ActionScoreBatch,
) -> _PreparedBarrierInputs:
    # The target validator also validates the entire source dataset.
    validate_adaptive_barrier_targets(dataset, targets)
    endpoints = _ordered_policy_endpoints(score.endpoint_indexes, "score")
    side = score.side
    strength = _finite_policy_array(score.strength_bps, "score")
    eligible = score.eligible
    if (
        endpoints[-1] >= dataset.rows
        or not isinstance(side, np.ndarray)
        or side.dtype.kind not in "iu"
        or side.shape != endpoints.shape
        or strength.shape != endpoints.shape
        or not isinstance(eligible, np.ndarray)
        or eligible.dtype.kind != "b"
        or eligible.shape != endpoints.shape
        or np.any(~np.isin(side, (-1, 0, 1)))
        or np.any(strength < 0.0)
        or np.any(eligible != (side != 0))
        or np.any((side == 0) != (strength == 0.0))
        or score.profile not in _PROFILES
        or not _only_research_claims(score)
    ):
        raise ValueError("adaptive action score contract is invalid")
    positions = _target_positions(targets, endpoints)
    timestamps = dataset.decision_time_ms[endpoints]
    long_side = side == 1
    short_side = side == -1
    return _PreparedBarrierInputs(
        endpoints=endpoints,
        positions=positions,
        timestamps=timestamps,
        decision_days=timestamps // _DAY_MS,
        strength=strength,
        eligible=eligible,
        long_edge=np.where(long_side, strength, -1.0),
        short_edge=np.where(short_side, strength, -1.0),
        long_liquid=long_side & eligible & dataset.long_liquidity_eligible[endpoints],
        short_liquid=short_side
        & eligible
        & dataset.short_liquidity_eligible[endpoints],
        unit_probability=np.ones(len(endpoints), dtype=np.float64),
    )


def _prepare_barrier_scenario(
    inputs: _PreparedBarrierInputs,
    targets: AdaptiveBarrierTargets,
    scenario: str,
) -> _PreparedBarrierScenario:
    long_target, short_target, long_exit, short_exit = _scenario_arrays(
        targets, scenario
    )
    positions = inputs.positions
    long_exits = np.asarray(long_exit[positions], dtype=np.int64)
    short_exits = np.asarray(short_exit[positions], dtype=np.int64)
    return _PreparedBarrierScenario(
        scenario=scenario,
        long_values=np.asarray(long_target[positions], dtype=np.float64),
        short_values=np.asarray(short_target[positions], dtype=np.float64),
        long_exits=long_exits,
        short_exits=short_exits,
        long_eligible=inputs.long_liquid
        & (long_exits // _DAY_MS == inputs.decision_days),
        short_eligible=inputs.short_liquid
        & (short_exits // _DAY_MS == inputs.decision_days),
    )


def _simulate_prepared_barrier_trace(
    inputs: _PreparedBarrierInputs,
    scenario: _PreparedBarrierScenario,
    threshold: float,
) -> BarrierActionTrace:
    trace = _simulate_non_overlapping_trace(
        timestamps=inputs.timestamps,
        long_exit_times=scenario.long_exits,
        short_exit_times=scenario.short_exits,
        long_targets=scenario.long_values,
        short_targets=scenario.short_values,
        long_edge=inputs.long_edge,
        short_edge=inputs.short_edge,
        long_probability=inputs.unit_probability,
        short_probability=inputs.unit_probability,
        edge_threshold=threshold,
        probability_threshold=1.0,
        long_eligible=scenario.long_eligible,
        short_eligible=scenario.short_eligible,
    )
    positions = np.searchsorted(inputs.timestamps, trace.timestamps)
    exit_times = tuple(
        int(
            scenario.long_exits[position]
            if side == 1
            else scenario.short_exits[position]
        )
        for position, side in zip(positions, trace.sides, strict=True)
    )
    return BarrierActionTrace(
        scenario=scenario.scenario,
        metrics=trace.metrics,
        net_bps=trace.pnls,
        sides=trace.sides,
        timestamps_ms=trace.timestamps,
        exit_times_ms=exit_times,
        source_endpoint_indexes=tuple(map(int, inputs.endpoints[positions])),
    )


def simulate_barrier_action_trace(
    dataset: MicrostructureDataset,
    targets: AdaptiveBarrierTargets,
    score: ActionScoreBatch,
    *,
    scenario: str,
    strength_threshold_bps: float,
) -> BarrierActionTrace:
    """Replay one position at a time against exact scenario-specific exits.

    Args:
        dataset: Source causal features, decision clocks and liquidity flags.
        targets: Adaptive barrier outcomes and exit clocks aligned to source rows.
        score: Research-only endpoint decisions and strengths.
        scenario: Either base or stress outcome population.
        strength_threshold_bps: Nonnegative minimum selected strength in bps.

    Returns:
        Counterfactual outcome trace with exact source rows and exit timestamps.

    Raises:
        ValueError: Input contracts, scenario or threshold are invalid.
    """

    inputs = _prepare_barrier_inputs(dataset, targets, score)
    threshold = _finite_policy_scalar(strength_threshold_bps, "score threshold")
    if threshold < 0.0:
        raise ValueError("adaptive action score contract is invalid")
    prepared = _prepare_barrier_scenario(inputs, targets, scenario)
    return _simulate_prepared_barrier_trace(inputs, prepared, threshold)


def _positive_day_ratio(
    trace: BarrierActionTrace,
    expected_days: Sequence[int],
) -> float:
    if (
        isinstance(expected_days, (str, bytes))
        or not isinstance(expected_days, (Sequence, np.ndarray))
        or isinstance(expected_days, np.ndarray)
        and expected_days.ndim != 1
    ):
        raise ValueError("adaptive action expected days are invalid")
    days = tuple(_policy_integer(value, "expected days") for value in expected_days)
    if not days or len(set(days)) != len(days):
        raise ValueError("adaptive action expected days are invalid")
    daily = {day: 0.0 for day in days}
    for timestamp, pnl in zip(trace.timestamps_ms, trace.net_bps, strict=True):
        day = int(timestamp) // _DAY_MS
        if day not in daily:
            raise ValueError("adaptive action trace lies outside expected days")
        daily[day] += float(pnl)
    return float(np.mean(np.asarray(tuple(daily.values())) > 0.0))


def barrier_trace_gate_reasons(
    trace: BarrierActionTrace,
    *,
    expected_days: Sequence[int],
    gates: Mapping[str, object],
) -> list[str]:
    """Evaluate the complete precommitted trace-level risk limits.

    Args:
        trace: Retained hypothetical scenario outcomes and aggregate metrics.
        expected_days: UTC epoch days in the full evaluation population.
        gates: Complete mapping of the six required risk threshold fields.

    Returns:
        Ordered reasons for failed gates; empty when none fail.

    Raises:
        ValueError: The risk gate mapping is incomplete or invalid.
    """
    if set(gates) != _GATE_FIELDS:
        raise ValueError("adaptive action risk controls are incomplete")
    minimum_trades = _policy_integer(gates["minimum_trades"], "risk controls")
    minimum_total_net = _finite_policy_scalar(
        gates["minimum_total_net_bps"], "risk controls"
    )
    maximum_drawdown = _finite_policy_scalar(
        gates["maximum_drawdown_bps"], "risk controls"
    )
    minimum_positive_ratio = _finite_policy_scalar(
        gates["minimum_positive_day_ratio"], "risk controls"
    )
    minimum_worst_trade = _finite_policy_scalar(
        gates["minimum_worst_trade_bps"], "risk controls"
    )
    minimum_profit_factor = _finite_policy_scalar(
        gates["minimum_profit_factor"], "risk controls"
    )
    if (
        minimum_trades < 1
        or minimum_total_net < 0.0
        or maximum_drawdown <= 0.0
        or not 0.0 <= minimum_positive_ratio <= 1.0
        or minimum_worst_trade >= 0.0
        or minimum_profit_factor < 1.0
    ):
        raise ValueError("adaptive action risk controls are invalid")
    metrics = trace.metrics
    reasons: list[str] = []
    if metrics.trades < minimum_trades:
        reasons.append("minimum_trades_not_met")
    if metrics.total_net_bps <= minimum_total_net:
        reasons.append("total_net_gate_failed")
    if metrics.max_drawdown_bps > maximum_drawdown:
        reasons.append("drawdown_gate_failed")
    if _positive_day_ratio(trace, expected_days) < minimum_positive_ratio:
        reasons.append("positive_day_ratio_gate_failed")
    if metrics.trades and metrics.worst_trade_bps < minimum_worst_trade:
        reasons.append("worst_trade_gate_failed")
    if metrics.profit_factor is None or metrics.profit_factor < minimum_profit_factor:
        reasons.append("profit_factor_gate_failed")
    return reasons


def select_barrier_threshold(
    dataset: MicrostructureDataset,
    targets: AdaptiveBarrierTargets,
    score: ActionScoreBatch,
    *,
    quantiles: Sequence[float],
    expected_days: Sequence[int],
    gates: Mapping[str, object],
    drawdown_penalty: float,
) -> BarrierThresholdSelection:
    """Choose one threshold on prior adverse-stress outcomes or abstain.

    Args:
        dataset: Source causal features, clocks and liquidity eligibility.
        targets: Aligned adaptive base and stress outcomes.
        score: Prior population's research-only endpoint scores.
        quantiles: Distinct candidate strength quantiles between zero and one.
        expected_days: UTC epoch days covering the prior selection population.
        gates: Precommitted trace-level risk limit mapping.
        drawdown_penalty: Nonnegative adverse drawdown utility penalty.

    Returns:
        Selected threshold and both scenario traces, or an explicit abstention.

    Raises:
        ValueError: Threshold, score, trace or risk contracts are invalid.
    """

    if (
        isinstance(quantiles, (str, bytes))
        or not isinstance(quantiles, (Sequence, np.ndarray))
        or isinstance(quantiles, np.ndarray)
        and quantiles.ndim != 1
    ):
        raise ValueError("adaptive action threshold policy is invalid")
    requested = tuple(
        _finite_policy_scalar(value, "threshold policy") for value in quantiles
    )
    penalty = _finite_policy_scalar(drawdown_penalty, "threshold policy")
    if (
        not requested
        or len(set(requested)) != len(requested)
        or any(not 0.0 < value < 1.0 for value in requested)
        or penalty < 0.0
    ):
        raise ValueError("adaptive action threshold policy is invalid")
    inputs = _prepare_barrier_inputs(dataset, targets, score)
    base = _prepare_barrier_scenario(inputs, targets, "base")
    stress = _prepare_barrier_scenario(inputs, targets, "stress")
    empty_base = _simulate_prepared_barrier_trace(inputs, base, _NO_TRADE_THRESHOLD)
    empty_stress = _simulate_prepared_barrier_trace(inputs, stress, _NO_TRADE_THRESHOLD)
    barrier_trace_gate_reasons(
        empty_stress,
        expected_days=expected_days,
        gates=gates,
    )
    active_strengths = inputs.strength[inputs.eligible]
    if not active_strengths.size:
        return BarrierThresholdSelection(
            accepted=False,
            threshold_bps=None,
            quantile=None,
            base_trace=empty_base,
            stress_trace=empty_stress,
            candidates=(),
            rejection_reasons=("calibration_has_no_eligible_scores",),
        )
    candidates: list[dict[str, object]] = []
    accepted: list[
        tuple[
            tuple[float, float, float, int],
            float,
            float,
            BarrierActionTrace,
            BarrierActionTrace,
        ]
    ] = []
    for quantile in requested:
        threshold = float(np.quantile(active_strengths, quantile))
        base_trace = _simulate_prepared_barrier_trace(inputs, base, threshold)
        stress_trace = _simulate_prepared_barrier_trace(inputs, stress, threshold)
        reasons = barrier_trace_gate_reasons(
            stress_trace,
            expected_days=expected_days,
            gates=gates,
        )
        utility = float(
            stress_trace.metrics.total_net_bps
            - penalty * stress_trace.metrics.max_drawdown_bps
        )
        candidates.append(
            {
                "quantile": quantile,
                "threshold_bps": threshold,
                "utility_bps": utility,
                "base_metrics": asdict(base_trace.metrics),
                "stress_metrics": asdict(stress_trace.metrics),
                "stress_positive_day_ratio": _positive_day_ratio(
                    stress_trace, expected_days
                ),
                "accepted": not reasons,
                "rejection_reasons": reasons,
                "trading_authority": False,
                "execution_claim": False,
                "profitability_claim": False,
                "portfolio_claim": False,
                "leverage_applied": False,
            }
        )
        if not reasons:
            accepted.append(
                (
                    (
                        utility,
                        stress_trace.metrics.mean_net_bps,
                        base_trace.metrics.total_net_bps,
                        stress_trace.metrics.trades,
                    ),
                    quantile,
                    threshold,
                    base_trace,
                    stress_trace,
                )
            )
    if not accepted:
        return BarrierThresholdSelection(
            accepted=False,
            threshold_bps=None,
            quantile=None,
            base_trace=empty_base,
            stress_trace=empty_stress,
            candidates=tuple(candidates),
            rejection_reasons=("no_calibration_threshold_passed_stress_gates",),
        )
    _rank, quantile, threshold, base_trace, stress_trace = max(
        accepted, key=lambda value: value[0]
    )
    return BarrierThresholdSelection(
        accepted=True,
        threshold_bps=threshold,
        quantile=quantile,
        base_trace=base_trace,
        stress_trace=stress_trace,
        candidates=tuple(candidates),
        rejection_reasons=(),
    )


__all__ = [
    "ACTION_POLICY_SCHEMA_VERSION",
    "ActionPolicySpec",
    "ActionScoreBatch",
    "BarrierActionTrace",
    "BarrierThresholdSelection",
    "barrier_trace_gate_reasons",
    "derive_action_scores",
    "select_barrier_threshold",
    "simulate_barrier_action_trace",
]
