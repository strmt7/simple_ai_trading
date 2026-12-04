"""Typed evidence used to qualify models across training and review."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

_MIN_EVIDENCE_INTEGER = -(1 << 63)
_MAX_EVIDENCE_INTEGER = (1 << 63) - 1
SELECTION_RISK_METHOD = "monotone_search_score_guard_v1"
SELECTION_OVERFIT_METHOD = "two_panel_distinct_score_pair_proxy_v1"
MIN_SELECTION_OVERFIT_CANDIDATES = 3
MAX_SELECTION_OVERFIT_PROBABILITY = 0.50
_OVERFIT_DIRECTIONS = (
    (["selection"], ["validation"]),
    (["validation"], ["selection"]),
)
_NO_FOLD_DETAILS = object()
_FOLD_WINDOW_FIELDS = (
    "train_start",
    "train_end",
    "test_start",
    "test_end",
    "purge_gap",
    "train_rows",
    "test_rows",
)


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


def result_is_liquidation_free(result: object) -> bool:
    """Check the liquidation evidence of an evaluated backtest result.

    Args:
        result: Backtest result payload to inspect.

    Returns:
        True when the result records a false stop flag and an integer zero count.
    """
    return (
        isinstance(result, Mapping)
        and result.get("stopped_by_liquidation") is False
        and evidence_integer(result.get("liquidation_events")) == 0
    )


def _fold_test_start(fold: Mapping[str, object]) -> int | None:
    indexes = []
    for field in _FOLD_WINDOW_FIELDS:
        number = evidence_integer(fold.get(field))
        if number is None:
            return None
        indexes.append(number)
    train_start, train_end, test_start, test_end, gap, train_rows, test_rows = indexes
    if not (
        0 <= train_start < train_end
        and gap > 0
        and train_end + gap == test_start < test_end
        and train_end - train_start == train_rows
        and test_end - test_start == test_rows
    ):
        return None
    return test_start


def _fold_result_metrics(result: object) -> tuple[float, float] | None:
    if not isinstance(result, Mapping):
        return None
    if (
        result.get("accepted", True) is not True
        or result.get("stopped_by_drawdown") is not False
    ):
        return None
    if (
        "stopped_by_liquidation" in result or "liquidation_events" in result
    ) and not result_is_liquidation_free(result):
        return None
    pnl = evidence_number(result.get("realized_pnl"))
    drawdown = evidence_number(result.get("max_drawdown"))
    if pnl is None or pnl <= 0.0 or drawdown is None or not 0.0 <= drawdown <= 1.0:
        return None
    return pnl, drawdown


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
    folds: object = _NO_FOLD_DETAILS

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
            folds=raw.get("folds", _NO_FOLD_DETAILS),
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
    def fold_details_error(self) -> str | None:
        """Return the first inconsistency in the supplied fold records."""
        folds = self.folds
        if folds is _NO_FOLD_DETAILS:
            return None
        if not isinstance(folds, list) or len(folds) != self.fold_count:
            return "fold details do not match the reported fold count"
        if not folds:
            return None

        worst_score = math.inf
        worst_pnl = math.inf
        worst_drawdown = 0.0
        windows = 0
        results = 0
        previous_test_start = -1
        for index, fold in enumerate(folds):
            if (
                not isinstance(fold, Mapping)
                or evidence_integer(fold.get("index")) != index
            ):
                return "fold records must have consecutive indexes"
            score = evidence_number(fold.get("score"))
            if fold.get("accepted") is not True or score is None or score <= 0.0:
                return "a retained fold failed or lacks a positive finite score"
            worst_score = min(worst_score, score)
            if any(field in fold for field in _FOLD_WINDOW_FIELDS):
                test_start = _fold_test_start(fold)
                if test_start is None or test_start <= previous_test_start:
                    return "fold windows must preserve the purge gap and move forward"
                previous_test_start = test_start
                windows += 1
            if "result" in fold:
                metrics = _fold_result_metrics(fold["result"])
                if metrics is None:
                    return "a retained fold has invalid performance or stop evidence"
                pnl, drawdown = metrics
                worst_pnl = min(worst_pnl, pnl)
                worst_drawdown = max(worst_drawdown, drawdown)
                results += 1

        if windows not in (0, len(folds)) or results not in (0, len(folds)):
            return "retained fold windows or results are incomplete"
        if worst_score != self.worst_score or (
            results
            and (
                worst_pnl != self.worst_realized_pnl
                or worst_drawdown != self.worst_max_drawdown
            )
        ):
            return "retained fold metrics do not match the reported worst values"
        return None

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
            and self.fold_details_error is None
        )


def walk_forward_gate_passed(raw: object) -> bool:
    """Check a walk-forward report at a model admission boundary.

    Args:
        raw: Candidate report for one model objective.

    Returns:
        True when the report establishes accepted folds and valid performance.
    """
    return isinstance(raw, Mapping) and WalkForwardEvidence.from_report(raw).accepted


@dataclass(frozen=True)
class SelectionRiskEvidence:
    """Typed selection-risk summary used to qualify a selected candidate."""

    passed: bool | None
    reason: object
    reasons: object
    effective_trials: int | None
    selected_score: float | None
    deflated_score: float | None

    @classmethod
    def from_report(cls, raw: Mapping[str, object]) -> SelectionRiskEvidence:
        """Read the admission fields of a selection-risk report.

        Args:
            raw: Selection-risk report for one training objective.

        Returns:
            The summary with unavailable or invalid numeric values set to None.
        """
        passed = raw.get("passed")
        return cls(
            passed=passed if isinstance(passed, bool) else None,
            reason=raw.get("reason"),
            reasons=raw.get("reasons"),
            effective_trials=evidence_integer(raw.get("effective_trials")),
            selected_score=evidence_number(raw.get("selected_score")),
            deflated_score=evidence_number(raw.get("deflated_score")),
        )

    @property
    def reasons_clear(self) -> bool:
        """Allow the empty rejection lists used by original and current reports."""
        return self.reasons is None or self.reasons == []

    @property
    def selected_score_valid(self) -> bool:
        """Check that the selection starts from a positive finite score."""
        return self.selected_score is not None and self.selected_score > 0.0

    @property
    def deflated_score_valid(self) -> bool:
        """Check the score remains positive after a nonnegative penalty."""
        return (
            self.deflated_score is not None
            and self.selected_score is not None
            and 0.0 < self.deflated_score <= self.selected_score
        )

    @property
    def trial_count_valid(self) -> bool:
        """Check that the report accounts for at least one trial."""
        return self.effective_trials is not None and self.effective_trials > 0

    @property
    def accepted(self) -> bool:
        """Check that the reported verdict agrees with the summary fields."""
        return (
            self.passed is True
            and self.reason in (None, "")
            and self.reasons_clear
            and self.trial_count_valid
            and self.deflated_score_valid
        )

    def recorded_details_error(
        self, raw: Mapping[str, object]
    ) -> tuple[str, str] | None:
        """Reconcile recorded candidate counts and terminal score caps.

        Args:
            raw: Original report used to construct the typed summary.

        Returns:
            The first inconsistent field and its explanation, or None.
        """
        if "finite_candidate_scores" in raw:
            finite_scores = evidence_integer(raw["finite_candidate_scores"])
            if (
                finite_scores is None
                or finite_scores <= 0
                or (
                    self.effective_trials is not None
                    and finite_scores > self.effective_trials
                )
            ):
                return (
                    "finite_candidate_scores",
                    "finite candidate count must be a positive integer within the trial count",
                )

        has_development_score = "development_selected_score" in raw
        if not has_development_score and "trial_penalty" not in raw:
            return None
        penalty = evidence_number(raw.get("trial_penalty"))
        if penalty is None or penalty < 0.0:
            return "trial_penalty", "trial penalty must be finite and nonnegative"
        if not has_development_score:
            return None

        development_score = evidence_number(raw.get("development_selected_score"))
        if development_score is None or development_score <= 0.0:
            return (
                "development_selected_score",
                "development score must be finite and positive",
            )
        terminal = raw.get("terminal_holdout")
        terminal_score = (
            evidence_number(terminal.get("score"))
            if isinstance(terminal, Mapping)
            else None
        )
        if terminal_score is None or terminal_score <= 0.0:
            return (
                "terminal_holdout.score",
                "terminal score is required to verify the reported cap",
            )
        if self.selected_score != min(development_score, terminal_score):
            return (
                "selected_score",
                "selected score does not match the recorded terminal cap",
            )
        if self.deflated_score != min(development_score - penalty, terminal_score):
            return (
                "deflated_score",
                "deflated score does not match the recorded penalty and terminal cap",
            )
        return None


def _recorded_overfit_error(
    diagnostic: Mapping[str, object],
    *,
    probability: float,
    effective_trials: int | None,
    require_detail: bool,
) -> tuple[str, str] | None:
    """Reconcile the observed fraction with counts and retained directions.

    Args:
        diagnostic: Available overfit diagnostic for one objective.
        probability: Finite observed fraction from its summary.
        effective_trials: Counted trials for the parent report, when available.
        require_detail: Require the full split evidence emitted by current training.

    Returns:
        The first inconsistent field and its explanation, or None.
    """
    candidate_count = evidence_integer(diagnostic.get("candidate_count"))
    if require_detail or "candidate_count" in diagnostic:
        if (
            candidate_count is None
            or candidate_count < MIN_SELECTION_OVERFIT_CANDIDATES
            or (
                require_detail
                and effective_trials is not None
                and candidate_count > effective_trials
            )
        ):
            return (
                "candidate_count",
                "overfit candidate count is outside its trial bounds",
            )

    if not require_detail and not any(
        field in diagnostic for field in ("split_count", "overfit_splits", "splits")
    ):
        return None

    split_count = len(_OVERFIT_DIRECTIONS)
    if evidence_integer(diagnostic.get("split_count")) != split_count:
        return "split_count", "overfit diagnostics require both directions"
    overfit_splits = evidence_integer(diagnostic.get("overfit_splits"))
    if overfit_splits is None or not 0 <= overfit_splits <= split_count:
        return "overfit_splits", "overfit split count is outside the measured total"
    if probability != overfit_splits / split_count:
        return (
            "probability_backtest_overfit",
            "overfit fraction disagrees with recorded counts",
        )

    if "splits" not in diagnostic and not require_detail:
        return None
    splits = diagnostic.get("splits")
    if not isinstance(splits, list) or len(splits) != split_count:
        return "splits", "retained overfit rows disagree with split count"
    return _overfit_split_rows_error(splits, candidate_count, overfit_splits)


def _overfit_split_rows_error(
    splits: list[object], candidate_count: int | None, overfit_splits: int
) -> tuple[str, str] | None:
    """Check that the two measured directions support the recorded total.

    Args:
        splits: Retained split rows, already checked against the split count.
        candidate_count: Number of comparable candidates, when available.
        overfit_splits: Recorded number of rank reversals.

    Returns:
        The inconsistent row field and its explanation, or None.
    """
    seen: list[tuple[object, object]] = []
    reversals = 0
    for split in splits:
        if not isinstance(split, Mapping):
            return "splits", "retained overfit row must be an object"
        direction = (split.get("in_sample_panels"), split.get("out_sample_panels"))
        if direction not in _OVERFIT_DIRECTIONS or direction in seen:
            return "splits", "retained overfit rows must use both distinct directions"
        seen.append(direction)
        winner = evidence_integer(split.get("winner_index"))
        rank = evidence_number(split.get("winner_out_sample_rank_percentile"))
        overfit = split.get("overfit")
        if (
            winner is None
            or winner < 0
            or (candidate_count is not None and winner >= candidate_count)
        ):
            return (
                "splits",
                "retained overfit winner index is outside the candidate bounds",
            )
        if rank is None or not 0.0 <= rank <= 1.0 or overfit is not (rank < 0.5):
            return "splits", "retained overfit verdict disagrees with the winner rank"
        reversals += overfit is True
    if reversals != overfit_splits:
        return "splits", "retained overfit verdicts disagree with the split total"
    return None


def selection_overfit_issues(
    report: Mapping[str, object], *, require_diagnostics: bool = False
) -> Iterator[tuple[str, str, float | str | None, float | str]]:
    """Validate the overfit proxy embedded in a selection-risk report.

    Args:
        report: Selection-risk report for one training objective.
        require_diagnostics: Require a diagnostic even in older reports.

    Yields:
        The relative field path, diagnosis, reported metric and allowed limit.
    """
    current_report = report.get("method") == SELECTION_RISK_METHOD
    field = "overfit_diagnostics"
    if field not in report and not (current_report or require_diagnostics):
        return
    diagnostic = report.get(field)
    if not isinstance(diagnostic, Mapping):
        yield (
            field,
            "missing or invalid overfit diagnostics",
            "missing",
            "passed diagnostics",
        )
        return

    passed = diagnostic.get("passed")
    if passed is not True:
        yield (
            f"{field}.passed",
            "overfit diagnostics failed",
            (passed if isinstance(passed, bool) else "missing or invalid"),
            True,
        )

    status = diagnostic.get("status")
    reason = diagnostic.get("reason")
    require_detail = (
        current_report or diagnostic.get("method") == SELECTION_OVERFIT_METHOD
    )
    raw_probability = diagnostic.get("probability_backtest_overfit")
    raw_limit = diagnostic.get("max_probability_backtest_overfit")
    if status == "available":
        probability = evidence_number(raw_probability)
        limit = evidence_number(raw_limit)
        if limit is None or not 0.0 <= limit <= MAX_SELECTION_OVERFIT_PROBABILITY:
            yield (
                f"{field}.max_probability_backtest_overfit",
                "overfit diagnostics PBO limit must be finite and within policy",
                limit if limit is not None else "missing or invalid",
                f"0 to {MAX_SELECTION_OVERFIT_PROBABILITY:.2f}",
            )
        if (
            probability is None
            or not 0.0 <= probability <= 1.0
            or (limit is not None and probability > limit)
        ):
            yield (
                f"{field}.probability_backtest_overfit",
                "overfit diagnostics PBO must be finite, nonnegative and within its limit",
                probability if probability is not None else "missing or invalid",
                limit if limit is not None else MAX_SELECTION_OVERFIT_PROBABILITY,
            )
        if passed is True and reason not in (None, ""):
            yield (
                f"{field}.reason",
                "passed overfit diagnostics include a rejection reason",
                "present",
                "empty",
            )
        if passed is True and probability is not None:
            details_error = _recorded_overfit_error(
                diagnostic,
                probability=probability,
                effective_trials=evidence_integer(report.get("effective_trials")),
                require_detail=require_detail,
            )
            if details_error is not None:
                details_field, detail = details_error
                yield (
                    f"{field}.{details_field}",
                    detail,
                    None,
                    "consistent measured splits",
                )
    elif status == "skipped":
        legacy_skip = (
            not require_detail
            and diagnostic.get("method") in (None, "", "two_panel_cscv_proxy")
            and reason
            in (
                None,
                "",
                "requires_selection_and_validation_scores",
                "no_comparable_cscv_splits",
            )
            and raw_probability is None
            and raw_limit is None
        )
        if not legacy_skip:
            yield (
                f"{field}.status",
                "overfit diagnostics must be measured",
                status,
                "available",
            )
    else:
        yield (
            f"{field}.status",
            "overfit diagnostics has unknown status",
            (status if isinstance(status, str) else "missing or invalid"),
            "available|skipped",
        )


def selection_risk_report_passed(raw: Mapping[str, object]) -> bool:
    """Check a complete selection-risk report at a model admission boundary.

    Args:
        raw: Selection-risk report for one training objective.

    Returns:
        True when the accepted summary and recorded details agree.
    """
    evidence = SelectionRiskEvidence.from_report(raw)
    return (
        evidence.accepted
        and evidence.recorded_details_error(raw) is None
        and next(selection_overfit_issues(raw), None) is None
    )
