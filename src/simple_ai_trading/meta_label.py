"""Meta-label policy evidence trained from simulated trade outcomes."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Sequence, cast

from .features import ModelRow
from .market_data import parse_market_amount, parse_market_integer
from .model import TrainedModel, confidence_adjusted_probability, model_decision_threshold, model_direction_thresholds
from .statistical_resampling import moving_block_bootstrap_mean
from .types import StrategyConfig

if TYPE_CHECKING:
    from .backtest import BacktestResult


META_LABEL_EVIDENCE_SCHEMA_VERSION = "meta-label-after-cost-v3"
META_LABEL_SPLIT_SCHEMA_VERSION = "meta-label-chronological-split-v1"
META_LABEL_MINIMUM_ACTION_SAMPLES = 30
META_LABEL_BOOTSTRAP_SAMPLES = 2_000
META_LABEL_BOOTSTRAP_CONFIDENCE = 0.95
META_LABEL_VALIDATION_FRACTION = 0.40


@dataclass(frozen=True)
class MetaLabelSample:
    """One simulated outcome and its causal model signal."""

    opened_at: int
    closed_at: int
    side: int
    probability: float
    adjusted_probability: float
    signal_strength: float
    net_pnl: float
    return_pct: float
    profitable: bool

    def asdict(self) -> dict[str, object]:
        """Serialize the recorded fields.

        Returns:
            A fresh mapping of the retained observations.
        """
        return asdict(self)


@dataclass(frozen=True)
class MetaLabelChronologicalSplit:
    """Disjoint calibration, purged and validation sample populations."""

    calibration: tuple[MetaLabelSample, ...]
    purged: tuple[MetaLabelSample, ...]
    validation: tuple[MetaLabelSample, ...]
    validation_start_opened_at: int
    calibration_sha256: str
    purged_sha256: str
    validation_sha256: str


@dataclass(frozen=True)
class MetaLabelReport:
    """Meta-label qualification report and retained executable policy."""

    status: str
    reason: str | None
    objective: str
    sample_count: int
    profitable_count: int
    target_precision: float
    take_threshold: float | None
    downsize_threshold: float | None
    take_count: int
    downsize_count: int
    skip_count: int
    take_precision: float
    take_mean_return: float
    take_net_pnl: float
    downsize_precision: float
    downsize_mean_return: float
    skipped_loss_avoided: float
    skipped_profit_missed: float
    policy: dict[str, object]

    def asdict(self) -> dict[str, object]:
        """Serialize the recorded fields.

        Returns:
            A fresh mapping of the retained observations.
        """
        return asdict(self)


@dataclass(frozen=True)
class MetaLabelDecision:
    """One local meta-label decision and its qualified after-cost evidence."""

    enabled: bool
    action: str
    size_multiplier: float
    signal_strength: float
    reason: str
    validation_minimum_sample_count: int = 0
    validation_minimum_precision: float = 0.0
    validation_sample_count: int = 0
    validation_precision: float = 0.0
    expected_after_cost_return: float = 0.0
    expected_after_cost_pnl: float = 0.0
    validation_bootstrap_samples: int = 0
    validation_bootstrap_confidence: float = 0.0
    validation_bootstrap_block_length: int = 0
    validation_bootstrap_lower_after_cost_return: float = 0.0

    def asdict(self) -> dict[str, object]:
        """Serialize the recorded fields.

        Returns:
            A fresh mapping of the retained observations.
        """
        return asdict(self)


def _finite_or_none(value: object) -> float | None:
    if type(value) is float:
        return value if math.isfinite(value) else None
    try:
        return parse_market_amount(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _integer_or_none(value: object) -> int | None:
    try:
        return parse_market_integer(value, field="meta-label evidence count or clock")
    except (TypeError, ValueError, OverflowError):
        return None


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return len(value) == 64 and all(
        character in "0123456789abcdefABCDEF" for character in value
    )


def _precision(samples: Sequence[MetaLabelSample]) -> float:
    if not samples:
        return 0.0
    return sum(1 for sample in samples if sample.profitable) / len(samples)


def _mean_return(samples: Sequence[MetaLabelSample]) -> float:
    if not samples:
        return 0.0
    return sum(sample.return_pct for sample in samples) / len(samples)


def _sample_digest(samples: Sequence[MetaLabelSample]) -> str:
    binding = hashlib.sha256()
    for sample in sorted(
        samples,
        key=lambda item: (item.opened_at, item.closed_at, item.side),
    ):
        binding.update(
            (
                f"{sample.opened_at}:{sample.closed_at}:{sample.side}:"
                f"{sample.signal_strength:.17g}:{sample.return_pct:.17g}:"
                f"{sample.net_pnl:.17g};"
            ).encode("ascii")
        )
    return binding.hexdigest()


def _chronological_split(
    samples: Sequence[MetaLabelSample],
    *,
    minimum_samples: int,
) -> MetaLabelChronologicalSplit | None:
    ordered = tuple(
        sorted(
            samples,
            key=lambda sample: (
                sample.opened_at,
                sample.closed_at,
                sample.side,
            ),
        )
    )
    if len(ordered) < minimum_samples * 2:
        return None
    requested_validation = max(
        minimum_samples,
        int(math.floor(len(ordered) * META_LABEL_VALIDATION_FRACTION)),
    )
    boundary_index = len(ordered) - requested_validation
    validation_start = ordered[boundary_index].opened_at
    validation = tuple(
        sample for sample in ordered if sample.opened_at >= validation_start
    )
    before_validation = tuple(
        sample for sample in ordered if sample.opened_at < validation_start
    )
    calibration = tuple(
        sample
        for sample in before_validation
        if sample.closed_at < validation_start
    )
    purged = tuple(
        sample
        for sample in before_validation
        if sample.closed_at >= validation_start
    )
    if len(calibration) < minimum_samples or len(validation) < minimum_samples:
        return None
    return MetaLabelChronologicalSplit(
        calibration=calibration,
        purged=purged,
        validation=validation,
        validation_start_opened_at=int(validation_start),
        calibration_sha256=_sample_digest(calibration),
        purged_sha256=_sample_digest(purged),
        validation_sha256=_sample_digest(validation),
    )


def _bucket_bootstrap(
    samples: Sequence[MetaLabelSample],
    *,
    objective: str,
    action: str,
) -> dict[str, object]:
    ordered = sorted(
        samples,
        key=lambda sample: (sample.opened_at, sample.closed_at, sample.side),
    )
    binding = hashlib.sha256()
    binding.update(f"meta-label:{objective}:{action}:".encode("ascii"))
    for sample in ordered:
        binding.update(f"{sample.return_pct:.17g};".encode("ascii"))
    return moving_block_bootstrap_mean(
        tuple(sample.return_pct for sample in ordered),
        samples=META_LABEL_BOOTSTRAP_SAMPLES,
        confidence=META_LABEL_BOOTSTRAP_CONFIDENCE,
        seed_material=binding.hexdigest(),
    )


def _target_precision(objective_name: str) -> float:
    from .objective import get_objective

    objective = get_objective(objective_name).name
    if objective == "conservative":
        return 0.70
    if objective == "aggressive":
        return 0.52
    return 0.60


def _signal_strength(adjusted_probability: float, threshold: float, side: int, market_type: str) -> float:
    if str(market_type).lower() == "futures" and side < 0:
        boundary = 1.0 - threshold
        return max(0.0, boundary - adjusted_probability)
    return max(0.0, adjusted_probability - threshold)


@dataclass(frozen=True)
class _PolicySplit:
    minimum_samples: int
    target_precision: float
    validation_count: int


@dataclass(frozen=True)
class _ActionEvidence:
    minimum_samples: int
    minimum_precision: float
    samples: int
    precision: float
    mean_return: float
    net_pnl: float
    bootstrap_samples: int
    bootstrap_confidence: float
    block_length: int
    bootstrap_lower_return: float


@dataclass(frozen=True)
class _EnabledPolicy:
    take_threshold: float
    downsize_threshold: float
    downsize_fraction: float
    take: _ActionEvidence
    downsize: _ActionEvidence | None


def _policy_action_evidence(
    policy: dict[str, object], action: str, split: _PolicySplit
) -> _ActionEvidence | None:
    prefix = "take" if action == "take" else "downsize"
    minimum_precision = split.target_precision if action == "take" else 0.0
    samples = _integer_or_none(policy.get(f"{prefix}_sample_count"))
    precision = _finite_or_none(policy.get(f"{prefix}_precision"))
    mean_return = _finite_or_none(policy.get(f"{prefix}_mean_return"))
    net_pnl = _finite_or_none(policy.get(f"{prefix}_net_pnl"))
    bootstrap_samples = _integer_or_none(policy.get(f"{prefix}_bootstrap_samples"))
    bootstrap_confidence = _finite_or_none(policy.get(f"{prefix}_bootstrap_confidence"))
    block_length = _integer_or_none(policy.get(f"{prefix}_bootstrap_block_length"))
    bootstrap_lower = _finite_or_none(
        policy.get(f"{prefix}_bootstrap_mean_return_lower")
    )
    if not (
        samples is not None
        and samples >= split.minimum_samples
        and precision is not None
        and minimum_precision <= precision <= 1.0
        and mean_return is not None
        and mean_return > 0.0
        and net_pnl is not None
        and net_pnl > 0.0
        and bootstrap_samples is not None
        and bootstrap_samples >= META_LABEL_BOOTSTRAP_SAMPLES
        and bootstrap_confidence is not None
        and META_LABEL_BOOTSTRAP_CONFIDENCE <= bootstrap_confidence < 1.0
        and block_length is not None
        and 0 < block_length <= samples
        and bootstrap_lower is not None
        and bootstrap_lower > 0.0
    ):
        return None
    return _ActionEvidence(
        split.minimum_samples,
        minimum_precision,
        samples,
        precision,
        mean_return,
        net_pnl,
        bootstrap_samples,
        bootstrap_confidence,
        block_length,
        bootstrap_lower,
    )


def _policy_split_evidence(policy: dict[str, object]) -> _PolicySplit | None:
    source_count = _integer_or_none(policy.get("source_sample_count"))
    calibration_count = _integer_or_none(
        policy.get("calibration_sample_count")
    )
    purged_count = _integer_or_none(policy.get("purged_sample_count"))
    validation_count = _integer_or_none(
        policy.get("policy_validation_sample_count")
    )
    calibration_end = _integer_or_none(
        policy.get("calibration_end_closed_at")
    )
    validation_start = _integer_or_none(
        policy.get("validation_start_opened_at")
    )
    validation_end = _integer_or_none(
        policy.get("validation_end_closed_at")
    )
    minimum_samples = _integer_or_none(policy.get("minimum_action_samples"))
    target_precision = _finite_or_none(policy.get("target_precision"))
    calibration_take_count = _integer_or_none(
        policy.get("calibration_take_sample_count")
    )
    calibration_take_precision = _finite_or_none(
        policy.get("calibration_take_precision")
    )
    calibration_take_mean_return = _finite_or_none(
        policy.get("calibration_take_mean_return")
    )
    calibration_take_net_pnl = _finite_or_none(
        policy.get("calibration_take_net_pnl")
    )
    valid = bool(
        policy.get("split_schema_version") == META_LABEL_SPLIT_SCHEMA_VERSION
        and isinstance(source_count, int)
        and isinstance(minimum_samples, int)
        and minimum_samples >= META_LABEL_MINIMUM_ACTION_SAMPLES
        and isinstance(calibration_count, int)
        and calibration_count >= minimum_samples
        and isinstance(purged_count, int)
        and purged_count >= 0
        and isinstance(validation_count, int)
        and validation_count >= minimum_samples
        and source_count == calibration_count + purged_count + validation_count
        and isinstance(target_precision, float)
        and 0.0 <= target_precision <= 1.0
        and isinstance(calibration_take_count, int)
        and minimum_samples <= calibration_take_count <= calibration_count
        and isinstance(calibration_take_precision, float)
        and target_precision <= calibration_take_precision <= 1.0
        and isinstance(calibration_take_mean_return, float)
        and calibration_take_mean_return > 0.0
        and isinstance(calibration_take_net_pnl, float)
        and calibration_take_net_pnl > 0.0
        and isinstance(calibration_end, int)
        and isinstance(validation_start, int)
        and isinstance(validation_end, int)
        and 0 <= calibration_end < validation_start <= validation_end
        and _is_sha256(policy.get("source_samples_sha256"))
        and _is_sha256(policy.get("calibration_samples_sha256"))
        and _is_sha256(policy.get("purged_samples_sha256"))
        and _is_sha256(policy.get("validation_samples_sha256"))
    )
    if not valid:
        return None
    return _PolicySplit(
        cast(int, minimum_samples),
        cast(float, target_precision),
        cast(int, validation_count),
    )


def _admit_enabled_policy(policy: object) -> tuple[_EnabledPolicy | None, str]:
    if not isinstance(policy, dict) or policy.get("enabled") is not True:
        return None, "meta_label_policy_not_enabled"
    if policy.get("evidence_schema_version") != META_LABEL_EVIDENCE_SCHEMA_VERSION:
        return None, "invalid_meta_label_evidence_schema"
    if policy.get("mode") != "take_downsize_skip":
        return None, "invalid_meta_label_mode"
    split = _policy_split_evidence(policy)
    if split is None:
        return None, "invalid_meta_label_split_evidence"
    take_threshold = _finite_or_none(policy.get("take_threshold"))
    downsize_threshold = _finite_or_none(policy.get("downsize_threshold"))
    downsize_fraction = _finite_or_none(policy.get("downsize_fraction"))
    if (
        take_threshold is None
        or downsize_threshold is None
        or take_threshold < 0.0
        or downsize_threshold < 0.0
        or downsize_threshold > take_threshold
    ):
        return None, "invalid_meta_label_thresholds"
    if downsize_fraction is None or not 0.05 <= downsize_fraction <= 1.0:
        return None, "invalid_meta_label_downsize_fraction"
    take = _policy_action_evidence(policy, "take", split)
    if take is None:
        return None, "invalid_meta_label_take_evidence"
    if take.samples > split.validation_count:
        return None, "invalid_meta_label_action_partition"
    downsize = None
    if downsize_threshold < take_threshold:
        downsize = _policy_action_evidence(policy, "downsize", split)
        if downsize is None:
            return None, "invalid_meta_label_downsize_evidence"
        if take.samples + downsize.samples > split.validation_count:
            return None, "invalid_meta_label_action_partition"
    return _EnabledPolicy(
        take_threshold, downsize_threshold, downsize_fraction, take, downsize
    ), "meta_label_policy_valid"


def validate_enabled_meta_label_policy(policy: object) -> tuple[bool, str]:
    """Validate every executable branch of an enabled persisted policy.

    Args:
        policy: Retained policy including chronological split and action evidence.

    Returns:
        Whether the complete policy qualifies and its stable reason label.
    """
    admitted, reason = _admit_enabled_policy(policy)
    return admitted is not None, reason


def _action_decision(
    action: str, multiplier: float, strength: float, evidence: _ActionEvidence
) -> MetaLabelDecision:
    return MetaLabelDecision(
        True,
        action,
        multiplier,
        strength,
        f"meta_label_{action}",
        validation_minimum_sample_count=evidence.minimum_samples,
        validation_minimum_precision=evidence.minimum_precision,
        validation_sample_count=evidence.samples,
        validation_precision=evidence.precision,
        expected_after_cost_return=evidence.mean_return,
        expected_after_cost_pnl=evidence.net_pnl,
        validation_bootstrap_samples=evidence.bootstrap_samples,
        validation_bootstrap_confidence=evidence.bootstrap_confidence,
        validation_bootstrap_block_length=evidence.block_length,
        validation_bootstrap_lower_after_cost_return=evidence.bootstrap_lower_return,
    )


def apply_meta_label_policy(
    policy: object,
    *,
    adjusted_probability: float,
    threshold: float,
    side: int,
    market_type: str,
) -> MetaLabelDecision:
    """Return take/downsize/skip behavior for a persisted meta-label policy.

    Missing or user-disabled policies preserve valid primary-model behavior.
    Explicit observe-only and malformed enabled policies skip the entry.

    Args:
        policy: Optional retained meta-label policy and its qualification evidence.
        adjusted_probability: Admitted probability between zero and one.
        threshold: Admitted signal threshold between zero and one.
        side: Exact signal direction, -1, 0 or 1.
        market_type: Spot or futures market for the signal-strength calculation.

    Returns:
        Local sizing decision and the same normalized evidence used to admit
        its selected branch. Invalid signal observations skip the entry.
    """
    direction = _integer_or_none(side)
    probability = _finite_or_none(adjusted_probability)
    selected_threshold = _finite_or_none(threshold)
    market = market_type.strip().lower() if isinstance(market_type, str) else ""
    if (
        direction not in (-1, 0, 1)
        or probability is None
        or selected_threshold is None
        or not 0.0 <= probability <= 1.0
        or not 0.0 <= selected_threshold <= 1.0
        or market not in ("spot", "futures")
    ):
        return MetaLabelDecision(
            True, "skip", 0.0, 0.0, "invalid_meta_label_signal_observation"
        )
    strength = _signal_strength(probability, selected_threshold, direction, market)
    if direction == 0:
        return MetaLabelDecision(
            False, "no_signal", 0.0, strength, "no_actionable_signal"
        )
    if not isinstance(policy, dict):
        return MetaLabelDecision(
            False, "take", 1.0, strength, "meta_label_policy_disabled"
        )
    if "enabled" in policy and type(policy["enabled"]) is not bool:
        return MetaLabelDecision(
            True, "skip", 0.0, strength, "invalid_meta_label_enabled_flag"
        )
    if policy.get("enabled") is not True:
        if policy.get("mode") == "observe_only":
            return MetaLabelDecision(
                True, "skip", 0.0, strength, "meta_label_observe_only"
            )
        return MetaLabelDecision(
            False, "take", 1.0, strength, "meta_label_policy_disabled"
        )
    admitted, reason = _admit_enabled_policy(policy)
    if admitted is None:
        return MetaLabelDecision(True, "skip", 0.0, strength, reason)
    if strength >= admitted.take_threshold:
        return _action_decision("take", 1.0, strength, admitted.take)
    if admitted.downsize is not None and strength >= admitted.downsize_threshold:
        return _action_decision(
            "downsize", admitted.downsize_fraction, strength, admitted.downsize
        )
    return MetaLabelDecision(True, "skip", 0.0, strength, "meta_label_skip")


def _sample_clock(value: object, field: str) -> int:
    if type(value) is not int or not 0 <= value <= (1 << 63) - 1:
        raise ValueError(f"meta-label {field} must be a nonnegative int64")
    return value


def extract_meta_label_samples(
    rows: Sequence[ModelRow],
    model: TrainedModel,
    strategy: StrategyConfig,
    result: BacktestResult,
    *,
    market_type: str,
) -> list[MetaLabelSample]:
    """Build meta-label samples from the same simulated trades used by gates.

    Args:
        rows: Available model rows corresponding to replay observations.
        model: Model supplying the entry-time primary probability.
        strategy: Selected confidence and signal settings.
        result: Replay result with retained closed trade records.
        market_type: Spot or futures market for directional thresholds.

    Returns:
        Complete matched simulated outcome samples in replay trade order.

    Raises:
        ValueError: The retained closed population, exact clocks, market
            side, after-cost economics or primary signal is invalid.
    """

    if not isinstance(market_type, str) or market_type.lower() not in {
        "spot",
        "futures",
    }:
        raise ValueError("meta-label samples require a recognized market")
    market = market_type.lower()
    trade_log = result.trade_log
    if (
        not isinstance(trade_log, (tuple, list))
        or type(result.closed_trades) is not int
        or result.closed_trades != len(trade_log)
    ):
        raise ValueError("meta-label closed trade count differs from retained outcomes")
    if not trade_log:
        return []
    rows_by_time: dict[int, ModelRow] = {}
    for row in rows:
        timestamp = _sample_clock(row.timestamp, "row timestamp")
        if timestamp in rows_by_time:
            raise ValueError("duplicate meta-label row timestamp")
        rows_by_time[timestamp] = row
    threshold = model_decision_threshold(model, strategy.signal_threshold)
    long_threshold, short_threshold = model_direction_thresholds(
        model, strategy.signal_threshold, market_type=market
    )
    samples: list[MetaLabelSample] = []
    for trade in trade_log:
        if not isinstance(trade, dict):
            raise ValueError("meta-label trade record must be an object")
        opened_at = _sample_clock(trade.get("opened_at"), "opened_at")
        closed_at = _sample_clock(trade.get("closed_at"), "closed_at")
        row = rows_by_time.get(opened_at)
        if row is None or closed_at < opened_at:
            raise ValueError("meta-label trade lacks a matched ordered observation")
        side = trade.get("side")
        if (
            type(side) is not int
            or side not in (1, -1)
            or (market == "spot" and side < 0)
        ):
            raise ValueError("meta-label trade has an invalid market side")
        net_pnl = _finite_or_none(trade.get("net_pnl"))
        return_pct = _finite_or_none(trade.get("return_pct"))
        if net_pnl is None or return_pct is None:
            raise ValueError("meta-label trade has unavailable after-cost economics")
        probability = _finite_or_none(model.predict_proba(row.features))
        if probability is None or not 0.0 <= probability <= 1.0:
            raise ValueError("meta-label primary probability is unavailable")
        adjusted = confidence_adjusted_probability(probability, strategy.confidence_beta)
        side_threshold = threshold
        if market == "futures":
            if side > 0 and long_threshold is not None:
                side_threshold = long_threshold
            elif side < 0 and short_threshold is not None:
                side_threshold = 1.0 - short_threshold
        samples.append(
            MetaLabelSample(
                opened_at=opened_at,
                closed_at=closed_at,
                side=side,
                probability=probability,
                adjusted_probability=adjusted,
                signal_strength=_signal_strength(
                    adjusted, side_threshold, side, market
                ),
                net_pnl=net_pnl,
                return_pct=return_pct,
                profitable=net_pnl > 0.0 and return_pct > 0.0,
            )
        )
    return samples


def _candidate_thresholds(samples: Sequence[MetaLabelSample]) -> list[float]:
    strengths = [
        max(0.0, float(sample.signal_strength))
        for sample in samples
        if math.isfinite(sample.signal_strength)
    ]
    if not strengths:
        return []
    buckets: dict[float, float] = {}
    for strength in strengths:
        key = round(strength, 12)
        buckets[key] = min(strength, buckets.get(key, strength))
    values = sorted(set(buckets.values()))
    values.append(math.nextafter(max(strengths), math.inf))
    return values


def build_meta_label_report(
    rows: Sequence[ModelRow],
    model: TrainedModel,
    strategy: StrategyConfig,
    result: BacktestResult,
    *,
    objective_name: str,
    market_type: str,
) -> MetaLabelReport:
    """Train a compact take/downsize/skip policy from simulated trade outcomes.

    Args:
        rows: Available model rows corresponding to replay observations.
        model: Primary model supplying the causal signal observations.
        strategy: Selected feature and confidence settings.
        result: Replay result supplying the retained closed trade records.
        objective_name: Registered objective defining qualification requirements.
        market_type: Spot or futures market for directional scoring.

    Returns:
        Chronologically qualified policy and its after-cost evidence report.

    Raises:
        ValueError: Retained outcome evidence cannot qualify a complete
            meta-label sample population.
    """

    from .objective import get_objective

    objective = get_objective(objective_name)
    samples = extract_meta_label_samples(rows, model, strategy, result, market_type=market_type)
    target = _target_precision(objective.name)
    minimum_samples = max(
        META_LABEL_MINIMUM_ACTION_SAMPLES,
        int(objective.min_closed_trades),
    )
    split = _chronological_split(samples, minimum_samples=minimum_samples)
    if split is None:
        policy = {
            "evidence_schema_version": META_LABEL_EVIDENCE_SCHEMA_VERSION,
            "enabled": False,
            "mode": "observe_only",
            "reason": "insufficient_chronological_meta_label_split",
            "target_precision": target,
            "split_schema_version": META_LABEL_SPLIT_SCHEMA_VERSION,
            "source_sample_count": len(samples),
            "minimum_action_samples": int(minimum_samples),
        }
        return MetaLabelReport(
            status="insufficient",
            reason="insufficient_chronological_meta_label_split",
            objective=objective.name,
            sample_count=len(samples),
            profitable_count=sum(1 for sample in samples if sample.profitable),
            target_precision=target,
            take_threshold=None,
            downsize_threshold=None,
            take_count=0,
            downsize_count=0,
            skip_count=len(samples),
            take_precision=0.0,
            take_mean_return=0.0,
            take_net_pnl=0.0,
            downsize_precision=0.0,
            downsize_mean_return=0.0,
            skipped_loss_avoided=sum(-sample.net_pnl for sample in samples if sample.net_pnl < 0.0),
            skipped_profit_missed=sum(sample.net_pnl for sample in samples if sample.net_pnl > 0.0),
            policy=policy,
        )

    calibration_samples = split.calibration
    validation_samples = split.validation
    best_threshold: float | None = None
    best_rank = (float("-inf"), float("-inf"), float("-inf"), float("-inf"))
    for threshold in _candidate_thresholds(calibration_samples):
        kept = [
            sample
            for sample in calibration_samples
            if sample.signal_strength >= threshold
        ]
        if len(kept) < minimum_samples:
            continue
        precision = _precision(kept)
        mean_return = _mean_return(kept)
        net_pnl = sum(sample.net_pnl for sample in kept)
        if precision < target or mean_return <= 0.0 or net_pnl <= 0.0:
            continue
        skipped = [
            sample
            for sample in calibration_samples
            if sample.signal_strength < threshold
        ]
        avoided_loss = sum(-sample.net_pnl for sample in skipped if sample.net_pnl < 0.0)
        missed_profit = sum(sample.net_pnl for sample in skipped if sample.net_pnl > 0.0)
        rank = (net_pnl + avoided_loss - missed_profit, precision, mean_return, -float(len(kept)))
        if rank > best_rank:
            best_rank = rank
            best_threshold = float(threshold)

    if best_threshold is None:
        best_threshold = math.nextafter(
            max(sample.signal_strength for sample in calibration_samples),
            math.inf,
        )
        status = "observe_only"
        reason = "no_profitable_precision_threshold"
    else:
        status = "trained"
        reason = None

    calibration_take_samples = [
        sample
        for sample in calibration_samples
        if sample.signal_strength >= best_threshold
    ]
    take_samples = [
        sample
        for sample in validation_samples
        if sample.signal_strength >= best_threshold
    ]
    take_bootstrap = _bucket_bootstrap(
        take_samples,
        objective=objective.name,
        action="take",
    )
    take_bootstrap_lower = float(take_bootstrap["mean_ci_lower"])
    if status == "trained":
        if len(take_samples) < minimum_samples:
            status = "observe_only"
            reason = "take_validation_samples_insufficient"
        elif _precision(take_samples) < target:
            status = "observe_only"
            reason = "take_validation_precision_below_target"
        elif _mean_return(take_samples) <= 0.0:
            status = "observe_only"
            reason = "take_validation_expectancy_not_positive"
        elif sum(sample.net_pnl for sample in take_samples) <= 0.0:
            status = "observe_only"
            reason = "take_validation_pnl_not_positive"
        elif take_bootstrap_lower <= 0.0:
            status = "observe_only"
            reason = "take_bootstrap_lower_not_positive"
    proposed_downsize_floor = max(0.0, best_threshold * 0.50)
    proposed_downsize_samples = [
        sample
        for sample in validation_samples
        if proposed_downsize_floor <= sample.signal_strength < best_threshold
    ]
    proposed_downsize_net_pnl = sum(
        sample.net_pnl for sample in proposed_downsize_samples
    )
    proposed_downsize_bootstrap = _bucket_bootstrap(
        proposed_downsize_samples,
        objective=objective.name,
        action="downsize",
    )
    proposed_downsize_bootstrap_lower = float(
        proposed_downsize_bootstrap["mean_ci_lower"]
    )
    downsize_evidence_accepted = bool(
        status == "trained"
        and proposed_downsize_bootstrap_lower > 0.0
        and len(proposed_downsize_samples) >= minimum_samples
        and _mean_return(proposed_downsize_samples) > 0.0
        and proposed_downsize_net_pnl > 0.0
    )
    downsize_floor = (
        proposed_downsize_floor
        if downsize_evidence_accepted
        else float(best_threshold)
    )
    downsize_samples = (
        proposed_downsize_samples
        if downsize_evidence_accepted
        else []
    )
    skip_samples = [
        sample
        for sample in validation_samples
        if sample.signal_strength < downsize_floor
    ]
    skipped_loss = sum(-sample.net_pnl for sample in skip_samples if sample.net_pnl < 0.0)
    skipped_profit = sum(sample.net_pnl for sample in skip_samples if sample.net_pnl > 0.0)
    take_precision = _precision(take_samples)
    take_mean_return = _mean_return(take_samples)
    take_net_pnl = sum(sample.net_pnl for sample in take_samples)
    downsize_precision = _precision(downsize_samples)
    downsize_mean_return = _mean_return(downsize_samples)
    downsize_net_pnl = sum(sample.net_pnl for sample in downsize_samples)
    policy = {
        "evidence_schema_version": META_LABEL_EVIDENCE_SCHEMA_VERSION,
        "enabled": status == "trained",
        "mode": "take_downsize_skip" if status == "trained" else "observe_only",
        "reason": reason,
        "objective": objective.name,
        "target_precision": target,
        "take_threshold": best_threshold,
        "downsize_threshold": downsize_floor,
        "downsize_fraction": 0.5,
        "sample_count": len(samples),
        "split_schema_version": META_LABEL_SPLIT_SCHEMA_VERSION,
        "source_sample_count": len(samples),
        "source_samples_sha256": _sample_digest(
            tuple(split.calibration) + tuple(split.purged) + tuple(split.validation)
        ),
        "calibration_sample_count": len(calibration_samples),
        "purged_sample_count": len(split.purged),
        "policy_validation_sample_count": len(validation_samples),
        "calibration_end_closed_at": max(
            sample.closed_at for sample in calibration_samples
        ),
        "validation_start_opened_at": split.validation_start_opened_at,
        "validation_end_closed_at": max(
            sample.closed_at for sample in validation_samples
        ),
        "calibration_samples_sha256": split.calibration_sha256,
        "purged_samples_sha256": split.purged_sha256,
        "validation_samples_sha256": split.validation_sha256,
        "minimum_action_samples": int(minimum_samples),
        "calibration_take_sample_count": len(calibration_take_samples),
        "calibration_take_precision": float(
            _precision(calibration_take_samples)
        ),
        "calibration_take_mean_return": float(
            _mean_return(calibration_take_samples)
        ),
        "calibration_take_net_pnl": float(
            sum(sample.net_pnl for sample in calibration_take_samples)
        ),
        "take_sample_count": len(take_samples),
        "take_precision": float(take_precision),
        "take_mean_return": float(take_mean_return),
        "take_net_pnl": float(take_net_pnl),
        "take_bootstrap_samples": int(take_bootstrap["samples"]),
        "take_bootstrap_confidence": float(take_bootstrap["confidence"]),
        "take_bootstrap_block_length": int(take_bootstrap["block_length"]),
        "take_bootstrap_mean_return_lower": take_bootstrap_lower,
        "take_bootstrap_mean_return_upper": float(
            take_bootstrap["mean_ci_upper"]
        ),
        "take_bootstrap_positive_mean_probability": float(
            take_bootstrap["positive_mean_probability"]
        ),
        "downsize_evidence_accepted": downsize_evidence_accepted,
        "downsize_sample_count": len(downsize_samples),
        "downsize_precision": float(downsize_precision),
        "downsize_mean_return": float(downsize_mean_return),
        "downsize_net_pnl": float(downsize_net_pnl),
        "downsize_bootstrap_samples": (
            int(proposed_downsize_bootstrap["samples"])
            if downsize_evidence_accepted
            else 0
        ),
        "downsize_bootstrap_confidence": (
            float(proposed_downsize_bootstrap["confidence"])
            if downsize_evidence_accepted
            else 0.0
        ),
        "downsize_bootstrap_block_length": (
            int(proposed_downsize_bootstrap["block_length"])
            if downsize_evidence_accepted
            else 0
        ),
        "downsize_bootstrap_mean_return_lower": (
            proposed_downsize_bootstrap_lower
            if downsize_evidence_accepted
            else 0.0
        ),
        "downsize_bootstrap_mean_return_upper": (
            float(proposed_downsize_bootstrap["mean_ci_upper"])
            if downsize_evidence_accepted
            else 0.0
        ),
        "downsize_bootstrap_positive_mean_probability": (
            float(proposed_downsize_bootstrap["positive_mean_probability"])
            if downsize_evidence_accepted
            else 0.0
        ),
        "proposed_downsize_bootstrap_mean_return_lower": (
            proposed_downsize_bootstrap_lower
        ),
    }
    return MetaLabelReport(
        status=status,
        reason=reason,
        objective=objective.name,
        sample_count=len(samples),
        profitable_count=sum(1 for sample in samples if sample.profitable),
        target_precision=target,
        take_threshold=float(best_threshold),
        downsize_threshold=float(downsize_floor),
        take_count=len(take_samples),
        downsize_count=len(downsize_samples),
        skip_count=len(skip_samples),
        take_precision=take_precision,
        take_mean_return=take_mean_return,
        take_net_pnl=take_net_pnl,
        downsize_precision=downsize_precision,
        downsize_mean_return=downsize_mean_return,
        skipped_loss_avoided=float(skipped_loss),
        skipped_profit_missed=float(skipped_profit),
        policy=policy,
    )
