"""Selection-risk evidence shared by training, admission and review."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from .model_evidence import evidence_integer, evidence_number

SELECTION_RISK_METHOD = "monotone_search_score_guard_v1"
SELECTION_OVERFIT_METHOD = "two_panel_distinct_score_pair_proxy_v1"
MIN_SELECTION_OVERFIT_CANDIDATES = 3
MAX_SELECTION_OVERFIT_PROBABILITY = 0.50
_OVERFIT_DIRECTIONS = (
    (["selection"], ["validation"]),
    (["validation"], ["selection"]),
)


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
