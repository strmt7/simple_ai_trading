"""Checkpointed orchestration for precommitted tape/depth screening designs."""

from __future__ import annotations

from datetime import UTC, datetime
import hashlib
from pathlib import Path
from typing import Callable, Mapping, Sequence, TypedDict

from .json_contract import canonical_json_text, decode_strict_json
from .model_experiment import validate_experiment_design_payload
from .storage import write_json_atomic
from .tape_depth_comparison import load_and_select_tape_depth_reports
from .tape_depth_features import _admit_tape_depth_controls
from .tape_depth_model import _admit_tape_model_profiles
from .tape_depth_prequential import (
    _admit_tape_compute_backend,
    _admit_tape_plan_controls,
    _admit_tape_symbols,
    _sha256_file,
    run_tape_depth_prequential,
    verify_tape_depth_prequential_report,
)


TAPE_DEPTH_STUDY_SCHEMA_VERSION = "tape-depth-screening-study-v1"
_MAX_DESIGN_BYTES = 16 * 1024 * 1024
_MAX_REPORT_BYTES = 64 * 1024 * 1024
StudyProgress = Callable[[str, int, int], None]


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_json_object(
    path: Path,
    *,
    description: str,
    maximum_bytes: int,
) -> tuple[dict[str, object], bytes]:
    try:
        with path.open("rb") as handle:
            raw = handle.read(maximum_bytes + 1)
    except OSError as exc:
        raise ValueError(f"{description} is unreadable: {path}") from exc
    if len(raw) > maximum_bytes:
        raise ValueError(f"{description} exceeds its size limit: {path}")
    try:
        payload = decode_strict_json(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{description} is unreadable: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{description} must be a JSON object: {path}")
    return payload, raw


class _ScreeningCandidateOptions(TypedDict):
    risk_level: str
    horizon_seconds: int
    decision_cadence_seconds: int
    maximum_depth_age_ms: int
    model_profile: str
    feature_set: str


def _candidate_options(
    candidate: Mapping[str, object], *, total_latency_ms: int
) -> _ScreeningCandidateOptions:
    """Admit exact registered parameters without altering design identity.

    Args:
        candidate: Validated serialized experiment candidate.
        total_latency_ms: Shared native decision-to-entry latency.

    Returns:
        Exact registered native parameters forwarded to the rolling evaluator.

    Raises:
        ValueError: Candidate parameters differ from the supported native contract.
    """
    parameters = candidate.get("parameters")
    if not isinstance(parameters, Mapping) or set(parameters) != set(
        _ScreeningCandidateOptions.__annotations__
    ):
        raise ValueError("experiment candidate parameters are invalid")
    risk = parameters["risk_level"]
    profile = parameters["model_profile"]
    features = parameters["feature_set"]
    horizon = parameters["horizon_seconds"]
    cadence = parameters["decision_cadence_seconds"]
    depth_age = parameters["maximum_depth_age_ms"]
    if any(type(value) is not str for value in (risk, profile, features)):
        raise ValueError("experiment candidate profiles must be native strings")
    if any(type(value) is not int for value in (horizon, cadence, depth_age)):
        raise ValueError("experiment candidate controls must be native integers")
    if (risk, profile, features) != _admit_tape_model_profiles(risk, profile, features):
        raise ValueError("experiment candidate profiles must use canonical identifiers")
    _admit_tape_depth_controls(horizon, total_latency_ms, cadence, depth_age)
    if 60 % cadence:
        raise ValueError("experiment candidate decision_cadence_seconds must divide 60")
    return {
        "risk_level": risk,
        "horizon_seconds": horizon,
        "decision_cadence_seconds": cadence,
        "maximum_depth_age_ms": depth_age,
        "model_profile": profile,
        "feature_set": features,
    }


def _expected_report_config(
    *,
    symbols: Sequence[str],
    candidate_options: _ScreeningCandidateOptions,
    training_window_days: int,
    tuning_window_days: int,
    calibration_window_days: int,
    evaluation_window_days: int,
    total_latency_ms: int,
    maximum_rows: int,
    maximum_cached_rows: int,
    dataset_cache: bool,
    max_folds: int,
    compute_backend: str,
    minimum_segment_rows: int,
) -> dict[str, object]:
    return {
        "symbols": list(symbols),
        "training_window_days": training_window_days,
        "tuning_window_days": tuning_window_days,
        "calibration_window_days": calibration_window_days,
        "evaluation_window_days": evaluation_window_days,
        **candidate_options,
        "total_latency_ms": total_latency_ms,
        "maximum_rows": maximum_rows,
        "maximum_cached_rows": maximum_cached_rows,
        "dataset_cache": dataset_cache,
        "study_stage": "screening",
        "fold_start": 0,
        "max_folds": max_folds,
        "compute_backend": compute_backend,
        "minimum_segment_rows": minimum_segment_rows,
        "selection_lock_sha256": None,
    }


def _load_verified_resume_report(
    path: Path,
    *,
    expected_config: Mapping[str, object],
) -> tuple[object, str]:
    """Verify a retained report and retain only its status and exact file digest.

    Args:
        path: Local candidate screening report.
        expected_config: Exact native configuration for this candidate.

    Returns:
        Verified status and original report file digest.

    Raises:
        ValueError: Report configuration, completeness or authority differs.
    """
    report, raw = _read_json_object(
        path,
        description="screening resume report",
        maximum_bytes=_MAX_REPORT_BYTES,
    )
    verify_tape_depth_prequential_report(path, report)
    if canonical_json_text(report.get("config")) != canonical_json_text(
        dict(expected_config)
    ):
        raise ValueError(f"screening resume report configuration changed: {path}")
    completed_folds = report.get("completed_folds")
    total_folds = report.get("total_folds")
    if (
        report.get("trading_authority") is not False
        or report.get("execution_claim") is not False
        or report.get("profitability_claim") is not False
        or type(completed_folds) is not int
        or type(total_folds) is not int
        or total_folds <= 0
        or completed_folds != total_folds
    ):
        raise ValueError(f"screening resume report is incomplete or unsafe: {path}")
    return report.get("status"), _sha256_bytes(raw)


def _validate_screening_destination(destination: Path, *, resume: bool) -> None:
    """Admit local study output without replacing another run's evidence.

    Args:
        destination: Intended local study directory.
        resume: Whether verified existing outputs may be reused.

    Raises:
        ValueError: The destination is not a directory or contains prior evidence.
    """
    if not destination.exists():
        return
    if not destination.is_dir():
        raise ValueError("screening study output must be a directory")
    if not resume and any(
        path.name != "study-plan.json" for path in destination.iterdir()
    ):
        raise ValueError("screening study output contains prior evidence")


def run_tape_depth_screening_study(
    warehouse: object,
    *,
    symbols: Sequence[str],
    design_path: str | Path,
    output_dir: str | Path,
    training_window_days: int = 730,
    tuning_window_days: int = 30,
    calibration_window_days: int = 30,
    evaluation_window_days: int = 90,
    total_latency_ms: int = 750,
    maximum_rows: int = 5_000_000,
    maximum_cached_rows: int = 15_000_000,
    dataset_cache: bool = True,
    max_folds: int = 4,
    compute_backend: str = "auto",
    minimum_segment_rows: int = 10_000,
    resume: bool = False,
    plan_only: bool = False,
    progress: StudyProgress | None = None,
) -> dict[str, object]:
    """Run every design candidate without accessing the confirmation suffix.

    Args:
        warehouse: Local verified warehouse used by the tape/depth evaluation.
        symbols: Unique supported market symbols.
        design_path: Registered candidate experiment design JSON.
        output_dir: Directory for local candidate plans and screening reports.
        training_window_days: Rolling training window in calendar days.
        tuning_window_days: Early-stopping window in calendar days.
        calibration_window_days: Calibration window in calendar days.
        evaluation_window_days: Screening evaluation window in calendar days.
        total_latency_ms: Configured decision-to-entry latency in milliseconds.
        maximum_rows: Per-fold dataset row budget.
        maximum_cached_rows: Prefetched dataset row budget.
        dataset_cache: Enable source-bound local cache reuse.
        max_folds: Registered screening fold count of 4, 6, 8 or 10.
        compute_backend: Requested compute backend.
        minimum_segment_rows: Minimum retained rows per purged role.
        resume: Reuse only verified retained candidate evidence.
        plan_only: Persist the candidate plan without fitting models.
        progress: Optional study progress callback.

    Returns:
        Source-bound screening study plan or report, with the confirmation
        suffix untouched and no trading authority.

    Raises:
        ValueError: Design, symbols, controls or retained candidate evidence differs.
    """

    normalized_symbols = _admit_tape_symbols(symbols)
    if type(max_folds) is not int or max_folds not in {4, 6, 8, 10}:
        raise ValueError("screening study max_folds must be a native 4, 6, 8, or 10")
    if any(type(value) is not bool for value in (dataset_cache, resume, plan_only)):
        raise ValueError("screening study switches must be native booleans")
    if plan_only and resume:
        raise ValueError("screening study plan_only cannot be combined with resume")
    if (
        type(maximum_cached_rows) is not int
        or maximum_cached_rows < 1
        or type(minimum_segment_rows) is not int
        or minimum_segment_rows < 128
    ):
        raise ValueError("screening study row controls must be bounded native integers")
    if progress is not None and not callable(progress):
        raise ValueError("screening study progress must be callable")
    compute_backend = _admit_tape_compute_backend(compute_backend)
    _admit_tape_plan_controls(
        training_window_days=training_window_days,
        tuning_window_days=tuning_window_days,
        calibration_window_days=calibration_window_days,
        evaluation_window_days=evaluation_window_days,
        total_latency_ms=total_latency_ms,
        maximum_rows=maximum_rows,
        max_folds=max_folds,
    )
    folds = max_folds
    resolved_design = Path(design_path).resolve()
    design_payload, design_raw = _read_json_object(
        resolved_design,
        description="experiment design",
        maximum_bytes=_MAX_DESIGN_BYTES,
    )
    design = validate_experiment_design_payload(design_payload)
    candidates = tuple(dict(candidate) for candidate in design["candidates"])  # type: ignore[arg-type]
    admitted_options = tuple(
        _candidate_options(candidate, total_latency_ms=total_latency_ms)
        for candidate in candidates
    )
    destination = Path(output_dir).resolve()
    _validate_screening_destination(destination, resume=resume)
    candidate_plan: list[dict[str, object]] = []
    for candidate in candidates:
        candidate_id = candidate["candidate_id"]
        candidate_plan.append(
            {
                "candidate_id": candidate_id,
                "source": candidate["source"],
                "design_index": candidate["design_index"],
                "parameters": candidate["parameters"],
                "output_dir": str(destination / "candidates" / candidate_id),
            }
        )
    base_payload: dict[str, object] = {
        "schema_version": TAPE_DEPTH_STUDY_SCHEMA_VERSION,
        "trading_authority": False,
        "execution_claim": False,
        "profitability_claim": False,
        "terminal_holdout_consumed": False,
        "symbols": list(normalized_symbols),
        "design": {
            "path": str(resolved_design),
            "file_sha256": _sha256_bytes(design_raw),
            "design_sha256": design["design_sha256"],
            "trial_burden": design["trial_burden"],
        },
        "max_folds": folds,
        "candidate_plan": candidate_plan,
    }
    if plan_only:
        destination.mkdir(parents=True, exist_ok=True)
        _validate_screening_destination(destination, resume=False)
        payload = {
            **base_payload,
            "status": "planned_research_only",
            "completed_candidates": 0,
            "selection": None,
        }
        write_json_atomic(
            destination / "study-plan.json",
            payload,
            indent=2,
            sort_keys=True,
        )
        return payload

    status_path = destination / "study-status.json"
    started_at = datetime.now(tz=UTC).isoformat()
    report_paths: list[Path] = []
    candidate_results: list[dict[str, object]] = []

    def persist(state: str, **extra: object) -> None:
        write_json_atomic(
            status_path,
            {
                **base_payload,
                "state": state,
                "started_at": started_at,
                "updated_at": datetime.now(tz=UTC).isoformat(),
                "completed_candidates": len(candidate_results),
                "candidate_results": candidate_results,
                **extra,
            },
            indent=2,
            sort_keys=True,
        )

    candidate_configs = tuple(
        _expected_report_config(
            symbols=normalized_symbols,
            candidate_options=options,
            training_window_days=training_window_days,
            tuning_window_days=tuning_window_days,
            calibration_window_days=calibration_window_days,
            evaluation_window_days=evaluation_window_days,
            total_latency_ms=total_latency_ms,
            maximum_rows=maximum_rows,
            maximum_cached_rows=maximum_cached_rows,
            dataset_cache=dataset_cache,
            max_folds=folds,
            compute_backend=compute_backend,
            minimum_segment_rows=minimum_segment_rows,
        )
        for options in admitted_options
    )
    retained: dict[str, tuple[object, str]] = {}
    if resume:
        for candidate, expected_config in zip(
            candidates, candidate_configs, strict=True
        ):
            candidate_id = candidate["candidate_id"]
            report_path = destination / "candidates" / candidate_id / "report.json"
            if report_path.is_file():
                retained[candidate_id] = _load_verified_resume_report(
                    report_path, expected_config=expected_config
                )

    destination.mkdir(parents=True, exist_ok=True)
    _validate_screening_destination(destination, resume=resume)
    persist("running")
    for candidate_index, (candidate, options, expected_config) in enumerate(
        zip(candidates, admitted_options, candidate_configs, strict=True), start=1
    ):
        candidate_id = candidate["candidate_id"]
        candidate_dir = destination / "candidates" / candidate_id
        report_path = candidate_dir / "report.json"
        if progress is not None:
            progress("candidate_started", candidate_index - 1, len(candidates))
        reused = candidate_id in retained
        if reused:
            status, digest = retained[candidate_id]
            if not report_path.is_file() or _sha256_file(report_path) != digest:
                raise ValueError(
                    "retained screening candidate changed after verification"
                )
        else:
            if resume and report_path.exists():
                raise ValueError(
                    "screening candidate evidence appeared after verification"
                )
            report = run_tape_depth_prequential(
                warehouse,  # type: ignore[arg-type]
                symbols=normalized_symbols,
                output_dir=candidate_dir,
                training_window_days=training_window_days,
                tuning_window_days=tuning_window_days,
                calibration_window_days=calibration_window_days,
                evaluation_window_days=evaluation_window_days,
                horizon_seconds=options["horizon_seconds"],
                total_latency_ms=total_latency_ms,
                decision_cadence_seconds=options["decision_cadence_seconds"],
                maximum_depth_age_ms=options["maximum_depth_age_ms"],
                maximum_rows=maximum_rows,
                maximum_cached_rows=maximum_cached_rows,
                dataset_cache=dataset_cache,
                study_stage="screening",
                max_folds=folds,
                risk_level=options["risk_level"],
                model_profile=options["model_profile"],
                feature_set=options["feature_set"],
                compute_backend=compute_backend,
                minimum_segment_rows=minimum_segment_rows,
                resume=resume,
                progress=(
                    None
                    if progress is None
                    else lambda phase, completed, total: progress(
                        f"candidate:{candidate_id[:12]}:{phase}",
                        completed,
                        total,
                    )
                ),
            )
            verify_tape_depth_prequential_report(report_path, report)
            if canonical_json_text(report.get("config")) != canonical_json_text(
                expected_config
            ):
                raise ValueError(
                    "completed screening report differs from its design candidate"
                )
            status = report.get("status")
        report_paths.append(report_path)
        candidate_results.append(
            {
                "candidate_id": candidate_id,
                "report_path": str(report_path),
                "status": status,
                "reused": reused,
            }
        )
        persist("running", current_candidate_id=candidate_id)
        if progress is not None:
            progress("candidate_complete", candidate_index, len(candidates))

    selection_path = destination / "selection.json"
    selection = load_and_select_tape_depth_reports(
        report_paths,
        output=selection_path,
        design_path=resolved_design,
    )
    payload = {
        **base_payload,
        "status": selection["status"],
        "completed_candidates": len(candidate_results),
        "candidate_results": candidate_results,
        "selection_path": str(selection_path),
        "selection": selection,
    }
    write_json_atomic(
        destination / "study-report.json",
        payload,
        indent=2,
        sort_keys=True,
    )
    persist("complete", selection_path=str(selection_path), status=selection["status"])
    return payload


__all__ = [
    "TAPE_DEPTH_STUDY_SCHEMA_VERSION",
    "run_tape_depth_screening_study",
]
