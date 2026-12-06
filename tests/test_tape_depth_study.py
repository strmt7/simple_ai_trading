from __future__ import annotations

import json
from pathlib import Path

import pytest

from simple_ai_trading.model_experiment import ChoiceDomain, generate_latin_hypercube_design
from simple_ai_trading import tape_depth_study as study
from simple_ai_trading.tape_depth_study import run_tape_depth_screening_study


def _design():
    return generate_latin_hypercube_design(
        (
            ChoiceDomain("risk_level", ("conservative",)),
            ChoiceDomain("horizon_seconds", (15, 300)),
            ChoiceDomain("decision_cadence_seconds", (1, 5)),
            ChoiceDomain("maximum_depth_age_ms", (15_000, 60_000)),
            ChoiceDomain("model_profile", ("regularized", "expressive")),
            ChoiceDomain("feature_set", ("core", "full")),
        ),
        sampled_count=2,
        seed=101,
    )


def test_screening_study_plan_is_design_bound_and_has_no_authority(tmp_path) -> None:
    design = _design()
    design_path = tmp_path / "design.json"
    design_path.write_text(json.dumps(design.asdict()), encoding="utf-8")

    report = run_tape_depth_screening_study(
        object(),
        symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
        design_path=design_path,
        output_dir=tmp_path / "study",
        plan_only=True,
    )

    assert report["status"] == "planned_research_only"
    assert report["completed_candidates"] == 0
    assert report["trading_authority"] is False
    assert report["terminal_holdout_consumed"] is False
    assert len(report["candidate_plan"]) == design.trial_burden
    assert (tmp_path / "study" / "study-plan.json").is_file()


def test_screening_study_runs_sequentially_and_resumes_verified_reports(
    tmp_path,
    monkeypatch,
) -> None:
    design = _design()
    design_path = tmp_path / "design.json"
    design_path.write_text(json.dumps(design.asdict()), encoding="utf-8")
    calls: list[dict[str, object]] = []
    selection_calls: list[dict[str, object]] = []

    def run(_warehouse, **options):
        config = {
            key: value
            for key, value in options.items()
            if key
            in {
                "symbols",
                "training_window_days",
                "tuning_window_days",
                "calibration_window_days",
                "evaluation_window_days",
                "horizon_seconds",
                "total_latency_ms",
                "decision_cadence_seconds",
                "maximum_depth_age_ms",
                "maximum_rows",
                "maximum_cached_rows",
                "dataset_cache",
                "study_stage",
                "max_folds",
                "risk_level",
                "model_profile",
                "feature_set",
                "compute_backend",
                "minimum_segment_rows",
            }
        }
        config["symbols"] = list(config["symbols"])
        config["fold_start"] = 0
        config["selection_lock_sha256"] = None
        report = {
            "status": "research_candidate",
            "trading_authority": False,
            "execution_claim": False,
            "profitability_claim": False,
            "completed_folds": 12,
            "total_folds": 12,
            "config": config,
        }
        destination = Path(options["output_dir"])
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "report.json").write_text(json.dumps(report), encoding="utf-8")
        calls.append(options)
        return report

    def select(paths, **options):
        selection_calls.append({"paths": tuple(paths), **options})
        selection = {
            "status": "winner_frozen",
            "selected_trial": "candidate",
        }
        Path(options["output"]).write_text(json.dumps(selection), encoding="utf-8")
        return selection

    monkeypatch.setattr("simple_ai_trading.tape_depth_study.run_tape_depth_prequential", run)
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_study.verify_tape_depth_prequential_report",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_study.load_and_select_tape_depth_reports",
        select,
    )
    output_dir = tmp_path / "study"
    first = run_tape_depth_screening_study(
        object(),
        symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
        design_path=design_path,
        output_dir=output_dir,
        compute_backend=" DIRECTML ",
    )

    assert first["status"] == "winner_frozen"
    assert first["completed_candidates"] == design.trial_burden
    assert len(calls) == design.trial_burden
    assert all(call["study_stage"] == "screening" for call in calls)
    assert all(call["max_folds"] == 4 for call in calls)
    assert all(call["compute_backend"] == "directml" for call in calls)
    assert selection_calls[0]["design_path"] == design_path.resolve()

    calls.clear()
    status_path = output_dir / "study-status.json"
    original_status = status_path.read_bytes()
    retained_report = Path(first["candidate_results"][-1]["report_path"])
    original_report = retained_report.read_bytes()
    retained_report.write_bytes(b'{"config": {}, "config": {}}')
    with pytest.raises(ValueError, match="unreadable"):
        run_tape_depth_screening_study(
            None,
            symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
            design_path=design_path,
            output_dir=output_dir,
            compute_backend="directml",
            resume=True,
        )
    assert status_path.read_bytes() == original_status
    assert calls == []
    retained_report.write_bytes(original_report)
    resumed = run_tape_depth_screening_study(
        object(),
        symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
        design_path=design_path,
        output_dir=output_dir,
        compute_backend="directml",
        resume=True,
    )

    assert resumed["status"] == "winner_frozen"
    assert calls == []
    assert all(item["reused"] is True for item in resumed["candidate_results"])

    first_report = Path(first["candidate_results"][0]["report_path"])
    original = first_report.read_bytes()

    def drift(phase, completed, total):
        if phase == "candidate_started":
            first_report.write_bytes(original + b" ")

    with pytest.raises(ValueError, match="changed after verification"):
        run_tape_depth_screening_study(
            None,
            symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
            design_path=design_path,
            output_dir=output_dir,
            compute_backend="directml",
            resume=True,
            progress=drift,
        )
    assert calls == []
    first_report.write_bytes(original)



@pytest.mark.parametrize(
    "change, message",
    [
        ({"symbols": "BTCUSDT"}, "symbol sequence"),
        ({"symbols": ("BTCUSDT", True)}, "native string"),
        ({"symbols": ("BTCUSDT", "btcusdt")}, "duplicated"),
        ({"symbols": ("UNKNOWN",)}, "unsupported"),
        ({"max_folds": 4.0}, "native 4"),
        ({"max_folds": "4"}, "native 4"),
        ({"dataset_cache": 1}, "native booleans"),
        ({"resume": "yes"}, "native booleans"),
        ({"plan_only": 1}, "native booleans"),
        ({"resume": True}, "cannot be combined"),
        ({"maximum_cached_rows": 0}, "row controls"),
        ({"minimum_segment_rows": 128.0}, "row controls"),
        ({"training_window_days": "730"}, "native integers"),
        ({"maximum_rows": 0}, "maximum_rows"),
        ({"total_latency_ms": True}, "native integers"),
        ({"compute_backend": "unknown"}, "compute_backend"),
        ({"progress": True}, "callable"),
    ],
)
def test_screening_study_admits_controls_before_io(tmp_path, change, message):
    design_path = tmp_path / "design.json"
    design_path.write_text(json.dumps(_design().asdict()), encoding="utf-8")
    destination = tmp_path / "study"
    options = dict(
        symbols=("BTCUSDT",),
        design_path=design_path,
        output_dir=destination,
        plan_only=True,
    )
    with pytest.raises(ValueError, match=message):
        run_tape_depth_screening_study(None, **(options | change))
    assert not destination.exists()


@pytest.mark.parametrize(
    "name, value, message",
    [
        ("extra", 1, "parameters are invalid"),
        ("risk_level", 1, "native strings"),
        ("model_profile", "REGULARIZED", "canonical identifiers"),
        ("feature_set", "invalid", "feature_set"),
        ("horizon_seconds", 15.5, "native integers"),
        ("horizon_seconds", -1, "horizon_seconds"),
        ("decision_cadence_seconds", 7, "divide 60"),
        ("maximum_depth_age_ms", 999, "maximum_depth_age_ms"),
    ],
)
def test_screening_study_validates_all_candidate_parameters_before_output(
    tmp_path, name, value, message
):
    parameters = dict(_design().candidates[0].parameters)
    parameters[name] = value
    design = generate_latin_hypercube_design(
        tuple(ChoiceDomain(key, (item,)) for key, item in parameters.items()),
        sampled_count=1,
        seed=101,
    )
    design_path = tmp_path / "design.json"
    design_path.write_text(json.dumps(design.asdict()), encoding="utf-8")
    destination = tmp_path / "study"
    with pytest.raises(ValueError, match=message):
        run_tape_depth_screening_study(
            None,
            symbols=("BTCUSDT",),
            design_path=design_path,
            output_dir=destination,
            plan_only=True,
        )
    assert not destination.exists()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"completed_folds": "12"}, "incomplete"),
        ({"completed_folds": 12.5}, "incomplete"),
        ({"completed_folds": False, "total_folds": False}, "incomplete"),
        ({"completed_folds": 0, "total_folds": 0}, "incomplete"),
        ({"config": {"dataset_cache": 1}}, "configuration changed"),
    ],
)
def test_screening_resume_requires_exact_native_report_fields(
    tmp_path, monkeypatch, change, message
):
    config = {"dataset_cache": True}
    report = {
        "config": config,
        "completed_folds": 12,
        "total_folds": 12,
        "trading_authority": False,
        "execution_claim": False,
        "profitability_claim": False,
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report | change), encoding="utf-8")
    monkeypatch.setattr(study, "verify_tape_depth_prequential_report", lambda *a: None)
    with pytest.raises(ValueError, match=message):
        study._load_verified_resume_report(path, expected_config=config)


def test_screening_study_refuses_prior_destination_without_resume(tmp_path):
    design_path = tmp_path / "design.json"
    design_path.write_text(json.dumps(_design().asdict()), encoding="utf-8")
    destination = tmp_path / "study"
    destination.mkdir()
    retained = destination / "study-status.json"
    retained.write_bytes(b"retained study evidence")
    with pytest.raises(ValueError, match="prior evidence"):
        run_tape_depth_screening_study(
            None,
            symbols=("BTCUSDT",),
            design_path=design_path,
            output_dir=destination,
            plan_only=True,
        )
    assert retained.read_bytes() == b"retained study evidence"
    assert not (destination / "study-plan.json").exists()
    with pytest.raises(ValueError, match="must be a directory"):
        run_tape_depth_screening_study(
            None,
            symbols=("BTCUSDT",),
            design_path=design_path,
            output_dir=retained,
            plan_only=True,
        )


def test_screening_study_refuses_report_appearing_after_resume_preflight(tmp_path):
    design = _design()
    design_path = tmp_path / "design.json"
    design_path.write_text(json.dumps(design.asdict()), encoding="utf-8")
    destination = tmp_path / "study"
    report = (
        destination / "candidates" / design.candidates[0].candidate_id / "report.json"
    )

    def appear(phase, completed, total):
        if phase == "candidate_started":
            report.parent.mkdir(parents=True)
            report.write_bytes(b"competing evidence")

    with pytest.raises(ValueError, match="appeared after verification"):
        run_tape_depth_screening_study(
            None,
            symbols=("BTCUSDT",),
            design_path=design_path,
            output_dir=destination,
            resume=True,
            progress=appear,
        )
    assert report.read_bytes() == b"competing evidence"


def test_screening_study_rejects_completed_report_with_coercive_config(
    tmp_path, monkeypatch
):
    design_path = tmp_path / "design.json"
    design_path.write_text(json.dumps(_design().asdict()), encoding="utf-8")

    def run(_warehouse, **options):
        config = {
            key: value
            for key, value in options.items()
            if key not in {"output_dir", "resume", "progress"}
        }
        config["symbols"] = list(config["symbols"])
        config["fold_start"] = 0
        config["selection_lock_sha256"] = None
        config["dataset_cache"] = 1
        return {"config": config}

    monkeypatch.setattr(study, "run_tape_depth_prequential", run)
    monkeypatch.setattr(study, "verify_tape_depth_prequential_report", lambda *a: None)
    with pytest.raises(ValueError, match="differs from its design candidate"):
        run_tape_depth_screening_study(
            None,
            symbols=("BTCUSDT",),
            design_path=design_path,
            output_dir=tmp_path / "study",
        )
