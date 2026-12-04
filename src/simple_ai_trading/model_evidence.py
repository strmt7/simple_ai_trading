"""Typed values and walk-forward summaries used to qualify models."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

_MIN_EVIDENCE_INTEGER = -(1 << 63)
_MAX_EVIDENCE_INTEGER = (1 << 63) - 1


def evidence_integer(value: object) -> int | None:
    """Read an exact integer from persisted model evidence.

    Args:
        value: Timestamp or count recorded in a report or receipt.

    Returns:
        The integer as recorded if it fits signed 64-bit storage, otherwise None.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if _MIN_EVIDENCE_INTEGER <= value <= _MAX_EVIDENCE_INTEGER else None


def evidence_number(value: object) -> float | None:
    """Read a finite numeric metric from persisted model evidence.

    Args:
        value: Recorded JSON numeric value.

    Returns:
        The finite number as a float, or None if the value is invalid.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


@dataclass(frozen=True)
class WalkForwardEvidence:
    """Typed summary of a reported purged walk-forward gate."""

    passed: bool | None
    reason: object
    fold_count: int | None
    accepted_folds: int | None
    worst_score: float | None
    worst_realized_pnl: float | None
    worst_max_drawdown: float | None

    @classmethod
    def from_report(cls, raw: Mapping[str, object]) -> WalkForwardEvidence:
        """Read the summary fields used by promotion and review.

        Args:
            raw: Purged walk-forward report for one objective.

        Returns:
            The typed summary with invalid numeric fields represented by None.
        """
        passed = raw.get("passed")
        return cls(
            passed=passed if isinstance(passed, bool) else None,
            reason=raw.get("reason"),
            fold_count=evidence_integer(raw.get("fold_count")),
            accepted_folds=evidence_integer(raw.get("accepted_folds")),
            worst_score=evidence_number(raw.get("worst_score")),
            worst_realized_pnl=evidence_number(raw.get("worst_realized_pnl")),
            worst_max_drawdown=evidence_number(raw.get("worst_max_drawdown")),
        )

    @property
    def accepted_folds_match(self) -> bool:
        """Check that the accepted count accounts for every reported fold."""
        return (
            self.accepted_folds is not None
            and self.accepted_folds >= 0
            and self.accepted_folds == self.fold_count
        )

    @property
    def accepted(self) -> bool:
        """Check that the summary supports model promotion."""
        return (
            self.passed is True
            and self.reason in (None, "")
            and self.fold_count is not None
            and self.fold_count > 0
            and self.accepted_folds_match
            and self.worst_score is not None
            and self.worst_score > 0.0
            and self.worst_realized_pnl is not None
            and self.worst_realized_pnl > 0.0
            and self.worst_max_drawdown is not None
            and 0.0 <= self.worst_max_drawdown <= 1.0
        )


def walk_forward_gate_passed(raw: object) -> bool:
    """Check a walk-forward report at a model admission boundary.

    Args:
        raw: Candidate report for one model objective.

    Returns:
        True when the report establishes accepted folds and valid performance.
    """
    return isinstance(raw, Mapping) and WalkForwardEvidence.from_report(raw).accepted
