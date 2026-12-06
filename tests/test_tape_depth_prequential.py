from __future__ import annotations

import csv
from dataclasses import replace
from datetime import UTC, datetime
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from simple_ai_trading.tape_depth_features import (
    TAPE_DEPTH_FEATURE_NAMES,
    TAPE_DEPTH_FEATURE_VERSION,
    TAPE_DEPTH_TARGET_MODE,
    TapeDepthForecastDataset,
)
from simple_ai_trading.tape_depth_model import (
    TapeDepthPredictionBatch,
    TapeDepthSignalPolicy,
    save_tape_depth_model_artifact,
    score_tape_depth_evaluation,
    train_tape_depth_forecaster,
)
from simple_ai_trading import tape_depth_prequential as prequential
from simple_ai_trading.tape_depth_prequential import (
    TapeDepthFoldEvaluation,
    TapeDepthFoldPlan,
    TapeDepthSymbolPlan,
    plan_tape_depth_folds,
    read_tape_depth_predictions,
    render_tape_depth_prequential_svg,
    run_tape_depth_prequential,
    write_tape_depth_predictions,
)


def _ms(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() * 1_000)


def test_tape_depth_plan_uses_two_year_training_and_nonoverlapping_evaluation() -> None:
    plan = plan_tape_depth_folds(
        symbol="BTCUSDT",
        source_first_second_ms=_ms("2020-01-01T00:00:00"),
        source_last_second_ms=_ms("2024-12-31T23:59:59"),
    )

    assert plan.training_window_days == 730
    assert len(plan.folds) > 7
    first = plan.folds[0]
    assert first.tuning_start_ms - first.dataset_start_ms == 730 * 86_400_000
    assert first.calibration_start_ms - first.tuning_start_ms == 30 * 86_400_000
    assert first.evaluation_start_ms - first.calibration_start_ms == 30 * 86_400_000
    assert first.estimated_dataset_rows == 880 * 24 * 60 * 3
    assert first.estimated_evaluation_rows == 90 * 24 * 60 * 3
    assert all(
        right.evaluation_start_ms == left.evaluation_end_ms + 20_000
        for left, right in zip(plan.folds, plan.folds[1:])
    )
    assert plan.fold_start == 0
    assert plan.available_fold_count == len(plan.folds)
    assert len(plan.coverage_fingerprint) == 64
    assert len(plan.plan_fingerprint) == 64


def test_tape_depth_plan_is_deterministic_and_contract_sensitive() -> None:
    options = {
        "symbol": "ETHUSDT",
        "source_first_second_ms": _ms("2019-11-27T00:00:00"),
        "source_last_second_ms": _ms("2026-07-09T23:59:59"),
        "max_folds": 2,
    }
    first = plan_tape_depth_folds(**options)
    second = plan_tape_depth_folds(**options)
    changed = plan_tape_depth_folds(**options, horizon_seconds=120)

    assert first == second
    assert len(first.folds) == 2
    assert first.plan_fingerprint != changed.plan_fingerprint


def test_tape_depth_plan_preserves_full_coverage_identity_across_fold_windows() -> None:
    options = {
        "symbol": "BTCUSDT",
        "source_first_second_ms": _ms("2019-01-01T00:00:00"),
        "source_last_second_ms": _ms("2026-07-09T23:59:59"),
    }
    full = plan_tape_depth_folds(**options)
    screening = plan_tape_depth_folds(**options, max_folds=3)
    confirmation = plan_tape_depth_folds(**options, fold_start=3)

    assert [fold.fold_index for fold in screening.folds] == [0, 1, 2]
    assert [fold.fold_index for fold in confirmation.folds] == list(
        range(3, full.available_fold_count)
    )
    assert screening.available_fold_count == confirmation.available_fold_count
    assert screening.coverage_fingerprint == confirmation.coverage_fingerprint
    assert screening.plan_fingerprint != confirmation.plan_fingerprint


def test_tape_depth_plan_rejects_a_fold_above_memory_bound() -> None:
    with pytest.raises(ValueError, match="maximum_rows=100000"):
        plan_tape_depth_folds(
            symbol="SOLUSDT",
            source_first_second_ms=_ms("2020-09-14T00:00:00"),
            source_last_second_ms=_ms("2026-07-09T23:59:59"),
            maximum_rows=100_000,
        )


def test_tape_depth_plan_rejects_negative_fold_window() -> None:
    with pytest.raises(ValueError, match="fold_start and max_folds"):
        plan_tape_depth_folds(
            symbol="BTCUSDT",
            source_first_second_ms=_ms("2020-01-01T00:00:00"),
            source_last_second_ms=_ms("2024-12-31T23:59:59"),
            fold_start=-1,
        )


@pytest.mark.parametrize("cadence", [0, 7, 61])
def test_tape_depth_plan_requires_clock_aligned_cadence(cadence: int) -> None:
    with pytest.raises(ValueError, match="must divide 60"):
        plan_tape_depth_folds(
            symbol="BTCUSDT",
            source_first_second_ms=_ms("2020-01-01T00:00:00"),
            source_last_second_ms=_ms("2024-12-31T23:59:59"),
            decision_cadence_seconds=cadence,
        )


def test_tape_depth_study_stages_fail_before_accessing_unsealed_data(tmp_path) -> None:
    with pytest.raises(ValueError, match="4, 6, 8, or 10 folds"):
        run_tape_depth_prequential(
            object(),  # type: ignore[arg-type]
            symbols=("BTCUSDT",),
            output_dir=tmp_path / "screening",
            study_stage="screening",
            max_folds=1,
        )
    with pytest.raises(ValueError, match="verified selection lock"):
        run_tape_depth_prequential(
            object(),  # type: ignore[arg-type]
            symbols=("BTCUSDT",),
            output_dir=tmp_path / "confirmation",
            study_stage="confirmation",
        )

    with pytest.raises(ValueError, match="study_stage"):
        run_tape_depth_prequential(
            object(),  # type: ignore[arg-type]
            symbols=("BTCUSDT",),
            output_dir=tmp_path / "invalid-stage",
            study_stage="invalid",
        )
    with pytest.raises(ValueError, match="only for confirmation"):
        run_tape_depth_prequential(
            object(),  # type: ignore[arg-type]
            symbols=("BTCUSDT",),
            output_dir=tmp_path / "development-lock",
            selection_lock="selection.json",
        )
    with pytest.raises(ValueError, match="boundaries come only"):
        run_tape_depth_prequential(
            object(),  # type: ignore[arg-type]
            symbols=("BTCUSDT",),
            output_dir=tmp_path / "manual-confirmation-window",
            study_stage="confirmation",
            selection_lock="selection.json",
            max_folds=1,
        )


def test_tape_depth_confirmation_derives_frozen_winner_and_suffix(
    tmp_path,
    monkeypatch,
) -> None:
    plan = plan_tape_depth_folds(
        symbol="BTCUSDT",
        source_first_second_ms=_ms("2019-01-01T00:00:00"),
        source_last_second_ms=_ms("2026-07-09T23:59:59"),
        fold_start=4,
    )
    selection = {
        "selected_horizon_seconds": 300,
        "selected_decision_cadence_seconds": 5,
        "selected_maximum_depth_age_ms": 30_000,
        "selected_model_profile": "expressive",
        "selected_feature_set": "cross_asset",
        "confirmation_fold_start": 4,
    }
    calls: dict[str, object] = {}

    def planned(_warehouse, **options):
        calls["plan_options"] = options
        return (plan,)

    def validated(payload, **options):
        calls["selection"] = payload
        calls["validation"] = options

    monkeypatch.setattr(prequential, "plan_tape_depth_warehouse", planned)
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_verified_tape_depth_selection",
        lambda _path: (selection, "a" * 64),
    )
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.validate_tape_depth_confirmation_request",
        validated,
    )

    report = run_tape_depth_prequential(
        object(),  # type: ignore[arg-type]
        symbols=("BTCUSDT",),
        output_dir=tmp_path / "confirmation-plan",
        study_stage="confirmation",
        selection_lock="selection.json",
        plan_only=True,
    )

    plan_options = calls["plan_options"]
    assert isinstance(plan_options, dict)
    assert plan_options["fold_start"] == 4
    assert plan_options["max_folds"] == 0
    assert plan_options["horizon_seconds"] == 300
    assert plan_options["decision_cadence_seconds"] == 5
    assert report["config"]["maximum_depth_age_ms"] == 30_000  # type: ignore[index]
    assert report["config"]["model_profile"] == "expressive"  # type: ignore[index]
    assert report["config"]["feature_set"] == "cross_asset"  # type: ignore[index]
    assert report["config"]["selection_lock_sha256"] == "a" * 64  # type: ignore[index]
    assert calls["selection"] == selection


@pytest.mark.parametrize(
    ("model_profile", "feature_set", "message"),
    [
        ("balanced", None, "model profile differs"),
        (None, "core", "feature set differs"),
    ],
)
def test_tape_depth_confirmation_rejects_manual_winner_override(
    tmp_path,
    monkeypatch,
    model_profile: str | None,
    feature_set: str | None,
    message: str,
) -> None:
    selection = {
        "selected_horizon_seconds": 60,
        "selected_decision_cadence_seconds": 20,
        "selected_maximum_depth_age_ms": 60_000,
        "selected_model_profile": "expressive",
        "selected_feature_set": "full",
        "confirmation_fold_start": 4,
    }
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_verified_tape_depth_selection",
        lambda _path: (selection, "b" * 64),
    )

    with pytest.raises(ValueError, match=message):
        run_tape_depth_prequential(
            object(),  # type: ignore[arg-type]
            symbols=("BTCUSDT",),
            output_dir=tmp_path / message.replace(" ", "-"),
            study_stage="confirmation",
            selection_lock="selection.json",
            model_profile=model_profile,
            feature_set=feature_set,
            plan_only=True,
        )


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"horizon_seconds": 60}, "horizon differs"),
        ({"decision_cadence_seconds": 20}, "cadence differs"),
        ({"maximum_depth_age_ms": 60_000}, "depth age differs"),
    ],
)
def test_tape_depth_confirmation_rejects_manual_timing_override(
    tmp_path,
    monkeypatch,
    override: dict[str, int],
    message: str,
) -> None:
    selection = {
        "selected_horizon_seconds": 300,
        "selected_decision_cadence_seconds": 5,
        "selected_maximum_depth_age_ms": 30_000,
        "selected_model_profile": "regularized",
        "selected_feature_set": "full",
        "confirmation_fold_start": 4,
    }
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_verified_tape_depth_selection",
        lambda _path: (selection, "b" * 64),
    )

    with pytest.raises(ValueError, match=message):
        run_tape_depth_prequential(
            object(),  # type: ignore[arg-type]
            symbols=("BTCUSDT",),
            output_dir=tmp_path / message.replace(" ", "-"),
            study_stage="confirmation",
            selection_lock="selection.json",
            plan_only=True,
            **override,
        )


def test_tape_depth_study_rejects_insufficient_screening_and_confirmation_plans(
    tmp_path,
    monkeypatch,
) -> None:
    base = plan_tape_depth_folds(
        symbol="BTCUSDT",
        source_first_second_ms=_ms("2019-01-01T00:00:00"),
        source_last_second_ms=_ms("2026-07-09T23:59:59"),
        max_folds=4,
    )
    shallow_screening = replace(base, available_fold_count=5)
    monkeypatch.setattr(
        prequential,
        "plan_tape_depth_warehouse",
        lambda *_args, **_kwargs: (shallow_screening,),
    )
    with pytest.raises(ValueError, match="at least two sealed folds"):
        run_tape_depth_prequential(
            object(),  # type: ignore[arg-type]
            symbols=("BTCUSDT",),
            output_dir=tmp_path / "shallow-screening",
            study_stage="screening",
            max_folds=4,
            plan_only=True,
        )

    one_fold = replace(
        base,
        fold_start=4,
        max_folds=0,
        available_fold_count=5,
        folds=(replace(base.folds[0], fold_index=4),),
    )
    selection = {
        "selected_horizon_seconds": 60,
        "selected_decision_cadence_seconds": 20,
        "selected_maximum_depth_age_ms": 60_000,
        "selected_model_profile": "regularized",
        "selected_feature_set": "full",
        "confirmation_fold_start": 4,
    }
    monkeypatch.setattr(
        prequential,
        "plan_tape_depth_warehouse",
        lambda *_args, **_kwargs: (one_fold,),
    )
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_verified_tape_depth_selection",
        lambda _path: (selection, "c" * 64),
    )
    with pytest.raises(ValueError, match="at least two untouched folds"):
        run_tape_depth_prequential(
            object(),  # type: ignore[arg-type]
            symbols=("BTCUSDT",),
            output_dir=tmp_path / "shallow-confirmation",
            study_stage="confirmation",
            selection_lock="selection.json",
            plan_only=True,
        )


def test_tape_depth_prediction_table_is_complete_and_deterministic(tmp_path) -> None:
    batch = TapeDepthPredictionBatch(
        decision_time_ms=np.asarray([1_000, 2_000], dtype=np.int64),
        target_entry_time_ms=np.asarray([2_000, 3_000], dtype=np.int64),
        target_exit_time_ms=np.asarray([62_000, 63_000], dtype=np.int64),
        actual_gross_return_bps=np.asarray([1.25, -0.75]),
        direction_probability=np.asarray([0.8, 0.2]),
        mean_prediction_bps=np.asarray([1.1, -0.5]),
        lower_prediction_bps=np.asarray([-0.2, -1.4]),
        upper_prediction_bps=np.asarray([2.2, 0.3]),
        signal_policy=TapeDepthSignalPolicy(
            risk_level="conservative",
            magnitude_quantile=0.95,
            direction_confidence_quantile=0.95,
            minimum_direction_probability=0.60,
            interval_width_quantile=0.75,
            signal_threshold_bps=1.0,
            maximum_interval_width_bps=3.0,
            direction_baseline_probability=0.5,
        ),
    )
    path = tmp_path / "predictions.csv.gz"

    first_hash = write_tape_depth_predictions(batch, path)
    first_bytes = path.read_bytes()
    second_hash = write_tape_depth_predictions(batch, path)

    assert first_hash == second_hash
    assert first_bytes == path.read_bytes()
    assert read_tape_depth_predictions(path).fingerprint() == batch.fingerprint()
    with gzip.open(path, "rt", encoding="ascii", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["decision_time_ms"] == "1000"
    assert rows[1]["actual_gross_return_bps"] == "-0.75"
    assert rows[0]["signal_threshold_bps"] == "1"

    rows[1]["minimum_direction_probability"] = "0.61"
    tampered = tmp_path / "tampered-predictions.csv.gz"
    with gzip.open(tampered, "wt", encoding="ascii", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="numeric contract"):
        read_tape_depth_predictions(tampered)


def test_dataset_range_source_evidence_uses_exact_causal_boundaries(monkeypatch) -> None:
    class Connection:
        prior = (9_098_000,)

        def execute(self, _query, _parameters):
            return self

        def fetchone(self):
            return self.prior

    class Warehouse:
        connection = Connection()

        def connect(self):
            return self.connection

    captured: dict[str, object] = {}

    def source_evidence(_warehouse, symbol, **kwargs):
        captured["symbol"] = symbol
        captured.update(kwargs)
        return {"verified": True, "manifest_fingerprint": "a" * 64}

    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_features.tape_depth_dataset_source_evidence",
        source_evidence,
    )
    warehouse = Warehouse()
    evidence = prequential._dataset_range_source_evidence(
        warehouse,
        symbol="BTCUSDT",
        start_ms=10_000_000,
        end_ms=20_000_000,
        horizon_seconds=60,
        total_latency_ms=750,
    )

    assert evidence["verified"] is True
    assert captured == {
        "symbol": "BTCUSDT",
        "required_start_ms": 9_098_000,
        "required_end_ms": 20_060_000,
        "peer_feature_start_ms": 9_999_000,
        "peer_feature_end_ms": 19_999_000,
    }
    warehouse.connection.prior = (None,)
    with pytest.raises(ValueError, match="no prior verified trade"):
        prequential._dataset_range_source_evidence(
            warehouse,
            symbol="BTCUSDT",
            start_ms=10_000_000,
            end_ms=20_000_000,
            horizon_seconds=60,
            total_latency_ms=750,
        )


def test_tape_depth_prequential_plan_only_writes_no_model_claim(tmp_path) -> None:
    class Result:
        def fetchone(self):
            return (_ms("2020-01-01T00:00:00"), _ms("2024-12-31T23:59:59"))

    class Connection:
        def execute(self, _query, _parameters):
            return Result()

    class Warehouse:
        def connect(self):
            return Connection()

    report = run_tape_depth_prequential(
        Warehouse(),
        symbols=("BTCUSDT",),
        output_dir=tmp_path,
        max_folds=2,
        plan_only=True,
    )

    assert report["plan_only"] is True
    assert report["trading_authority"] is False
    assert report["execution_claim"] is False
    assert report["total_folds"] == 2
    assert (tmp_path / "plan.json").is_file()
    assert not (tmp_path / "report.json").exists()


def test_tape_depth_diagnostics_chart_uses_real_utc_axis_and_caveat(tmp_path) -> None:
    folds = []
    for symbol_index, symbol in enumerate(("BTCUSDT", "ETHUSDT")):
        for fold_index, date in enumerate(("2025-01-31T00:00:00", "2025-03-02T00:00:00")):
            folds.append(
                {
                    "symbol": symbol,
                    "fold_index": fold_index,
                    "evaluation_end_ms": _ms(date),
                    "metrics": {
                        "direction_auc": 0.52 + 0.01 * symbol_index + 0.005 * fold_index,
                        "spearman_information_coefficient": 0.02 + 0.01 * fold_index,
                        "calibration_threshold_mean_signed_gross_bps": 0.3
                        + 0.1 * symbol_index,
                    },
                }
            )
    path = tmp_path / "diagnostics.svg"

    first_hash = render_tape_depth_prequential_svg(folds, path)
    first_text = path.read_text(encoding="ascii")
    second_hash = render_tape_depth_prequential_svg(folds, path)

    assert first_hash == second_hash
    assert first_text == path.read_text(encoding="ascii")
    assert "2025-01-31" in first_text
    assert "2025-03-02" in first_text
    assert "no spread, fees, fills, or ROI" in first_text
    assert "BTCUSDT" in first_text
    assert "ETHUSDT" in first_text


def _resume_dataset(rows: int = 3_000) -> TapeDepthForecastDataset:
    rng = np.random.default_rng(73)
    features = rng.normal(
        size=(rows, len(TAPE_DEPTH_FEATURE_NAMES))
    ).astype(np.float32)
    signal = features[:, 0] + 0.4 * features[:, 1]
    targets = 2.5 * signal + rng.normal(0.0, 0.25, size=rows)
    base_ms = 1_700_000_000_000
    decision_times = base_ms + np.arange(rows, dtype=np.int64) * 20_000
    prices = 100.0 + np.arange(rows, dtype=np.float64) * 0.001
    return TapeDepthForecastDataset(
        symbol="BTCUSDT",
        feature_version=TAPE_DEPTH_FEATURE_VERSION,
        feature_names=TAPE_DEPTH_FEATURE_NAMES,
        target_mode=TAPE_DEPTH_TARGET_MODE,
        horizon_seconds=60,
        total_latency_ms=750,
        decision_cadence_seconds=20,
        maximum_depth_age_ms=60_000,
        decision_time_ms=decision_times,
        target_entry_time_ms=decision_times + 1_000,
        target_exit_time_ms=decision_times + 61_000,
        target_entry_price=prices,
        target_exit_price=prices * (1.0 + targets / 10_000.0),
        gross_return_bps=targets,
        features=features,
        source_evidence={
            "verified": True,
            "schema_version": "binance-usdm-tick-v6",
            "manifest_fingerprint": "d" * 64,
        },
    )


def test_tape_depth_resume_rejects_path_escape_and_skips_verified_fold(
    tmp_path,
    monkeypatch,
) -> None:
    dataset = _resume_dataset()
    artifact = train_tape_depth_forecaster(
        dataset,
        compute_backend="cpu",
        minimum_segment_rows=128,
    )
    predictions = score_tape_depth_evaluation(artifact, dataset)
    fold = TapeDepthFoldPlan(
        symbol="BTCUSDT",
        fold_index=0,
        dataset_start_ms=int(dataset.decision_time_ms[0]),
        tuning_start_ms=artifact.split.tuning_start_ms,
        calibration_start_ms=artifact.split.calibration_start_ms,
        evaluation_start_ms=artifact.split.evaluation_start_ms,
        evaluation_end_ms=int(predictions.decision_time_ms[-1]),
        estimated_dataset_rows=dataset.rows,
        estimated_evaluation_rows=predictions.rows,
    )
    symbol_plan = TapeDepthSymbolPlan(
        schema_version=prequential.TAPE_DEPTH_PREQUENTIAL_SCHEMA_VERSION,
        symbol="BTCUSDT",
        source_first_second_ms=int(dataset.decision_time_ms[0] - 901_000),
        source_last_second_ms=int(dataset.target_exit_time_ms[-1]),
        first_eligible_decision_ms=int(dataset.decision_time_ms[0]),
        last_eligible_decision_ms=int(dataset.decision_time_ms[-1]),
        training_window_days=730,
        tuning_window_days=30,
        calibration_window_days=30,
        evaluation_window_days=90,
        horizon_seconds=60,
        total_latency_ms=750,
            decision_cadence_seconds=20,
            maximum_rows=5_000_000,
            fold_start=0,
            max_folds=1,
            available_fold_count=1,
            folds=(fold,),
            coverage_fingerprint="d" * 64,
            plan_fingerprint="e" * 64,
    )
    monkeypatch.setattr(
        prequential,
        "plan_tape_depth_warehouse",
        lambda *_args, **_kwargs: (symbol_plan,),
    )
    prequential.run_tape_depth_prequential(
        object(),
        symbols=("BTCUSDT",),
        output_dir=tmp_path,
        max_folds=1,
        plan_only=True,
    )
    cache_events_path = tmp_path / "dataset-cache-events.json"
    cache_events_path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="cache events are unreadable"):
        prequential.run_tape_depth_prequential(
            object(),
            symbols=("BTCUSDT",),
            output_dir=tmp_path,
            max_folds=1,
            resume=True,
        )
    cache_events_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid contract"):
        prequential.run_tape_depth_prequential(
            object(),
            symbols=("BTCUSDT",),
            output_dir=tmp_path,
            max_folds=1,
            resume=True,
        )
    cache_events_path.unlink()
    artifact_relative = Path("models") / "btcusdt-fold-0000.json"
    predictions_relative = Path("predictions") / "btcusdt-fold-0000.csv.gz"
    artifact_path = tmp_path / artifact_relative
    predictions_path = tmp_path / predictions_relative
    save_tape_depth_model_artifact(artifact, artifact_path)
    prediction_hash = write_tape_depth_predictions(predictions, predictions_path)
    evaluation = TapeDepthFoldEvaluation(
        plan=fold,
        artifact=artifact,
        predictions=predictions,
    )
    summary = prequential._fold_summary(
        evaluation,
        artifact_path=artifact_relative,
        artifact_sha256=prequential._sha256_file(artifact_path),
        predictions_path=predictions_relative,
        predictions_sha256=prediction_hash,
    )
    summaries_path = tmp_path / "fold-summaries.json"
    escaped = {**summary, "artifact_path": "../outside.json"}
    summaries_path.write_text(json.dumps([escaped]), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid artifact_path"):
        prequential.run_tape_depth_prequential(
            object(),
            symbols=("BTCUSDT",),
            output_dir=tmp_path,
            max_folds=1,
            resume=True,
        )

    summaries_path.write_text(json.dumps([summary]), encoding="utf-8")
    monkeypatch.setattr(
        prequential,
        "evaluate_tape_depth_fold",
        lambda *_args, **_kwargs: pytest.fail("verified resume retrained a fold"),
    )
    progress: list[str] = []
    report = prequential.run_tape_depth_prequential(
        object(),
        symbols=("BTCUSDT",),
        output_dir=tmp_path,
        max_folds=1,
        resume=True,
        progress=lambda phase, _completed, _total: progress.append(phase),
    )

    assert report["completed_folds"] == 1
    assert progress == ["resume-verified"]
    report_path = tmp_path / "report.json"
    assert report_path.is_file()
    prequential.verify_tape_depth_prequential_report(report_path, report)
    drifted = json.loads(json.dumps(report))
    drifted["folds"][0]["metrics"]["direction_auc"] += 0.01
    with pytest.raises(ValueError, match="binding differs"):
        prequential.verify_tape_depth_prequential_report(report_path, drifted)
    escaped_report = json.loads(json.dumps(report))
    escaped_report["folds"][0]["artifact_path"] = "../outside.json"
    with pytest.raises(ValueError, match="invalid artifact_path"):
        prequential.verify_tape_depth_prequential_report(report_path, escaped_report)
    aggregate_drift = json.loads(json.dumps(report))
    aggregate_drift["aggregate_forecast_metrics"]["rows"] = 0
    with pytest.raises(ValueError, match="aggregate replay differs"):
        prequential.verify_tape_depth_prequential_report(report_path, aggregate_drift)
    plan_path = tmp_path / "plan.json"
    plan_text = plan_path.read_text(encoding="utf-8")
    plan_path.write_text("{}", encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="plan evidence differs"):
            prequential.verify_tape_depth_prequential_report(report_path, report)
    finally:
        plan_path.write_text(plan_text, encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be resumed"):
        prequential.run_tape_depth_prequential(
            object(),
            symbols=("BTCUSDT",),
            output_dir=tmp_path,
            max_folds=1,
            resume=True,
        )


def test_tape_depth_prequential_reuses_verified_dataset_cache(
    tmp_path,
    monkeypatch,
) -> None:
    dataset = _resume_dataset()
    artifact = train_tape_depth_forecaster(
        dataset,
        compute_backend="cpu",
        minimum_segment_rows=128,
    )
    predictions = score_tape_depth_evaluation(artifact, dataset)
    fold = TapeDepthFoldPlan(
        symbol="BTCUSDT",
        fold_index=0,
        dataset_start_ms=int(dataset.decision_time_ms[0]),
        tuning_start_ms=artifact.split.tuning_start_ms,
        calibration_start_ms=artifact.split.calibration_start_ms,
        evaluation_start_ms=artifact.split.evaluation_start_ms,
        evaluation_end_ms=int(predictions.decision_time_ms[-1]),
        estimated_dataset_rows=dataset.rows,
        estimated_evaluation_rows=predictions.rows,
    )
    symbol_plan = TapeDepthSymbolPlan(
        schema_version=prequential.TAPE_DEPTH_PREQUENTIAL_SCHEMA_VERSION,
        symbol="BTCUSDT",
        source_first_second_ms=int(dataset.decision_time_ms[0] - 901_000),
        source_last_second_ms=int(dataset.target_exit_time_ms[-1]),
        first_eligible_decision_ms=int(dataset.decision_time_ms[0]),
        last_eligible_decision_ms=int(dataset.decision_time_ms[-1]),
        training_window_days=730,
        tuning_window_days=30,
        calibration_window_days=30,
        evaluation_window_days=90,
        horizon_seconds=60,
        total_latency_ms=750,
            decision_cadence_seconds=20,
            maximum_rows=dataset.rows,
            fold_start=0,
            max_folds=1,
            available_fold_count=1,
            folds=(fold,),
            coverage_fingerprint="d" * 64,
            plan_fingerprint="e" * 64,
    )
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        prequential,
        "plan_tape_depth_warehouse",
        lambda *_args, **_kwargs: (symbol_plan,),
    )
    monkeypatch.setattr(
        prequential,
        "_dataset_range_source_evidence",
        lambda *_args, **_kwargs: dict(dataset.source_evidence),
    )
    monkeypatch.setattr(
        prequential,
        "train_tape_depth_forecaster",
        lambda *_args, **_kwargs: artifact,
    )
    monkeypatch.setattr(
        prequential,
        "score_tape_depth_evaluation",
        lambda *_args, **_kwargs: predictions,
    )
    direct = prequential.evaluate_tape_depth_fold(
        object(),
        plan=fold,
        horizon_seconds=60,
        total_latency_ms=750,
        decision_cadence_seconds=20,
        maximum_depth_age_ms=60_000,
        maximum_rows=dataset.rows,
        risk_level="conservative",
        model_profile="regularized",
        feature_set="full",
        compute_backend="cpu",
        minimum_segment_rows=128,
        prefetched_dataset=dataset,
    )
    assert direct.artifact is artifact

    def load_cache(_warehouse, **kwargs):
        captured["cache_load"] = kwargs
        return dataset

    def evaluate(_warehouse, **kwargs):
        captured["prefetched"] = kwargs["prefetched_dataset"]
        return TapeDepthFoldEvaluation(
            plan=fold,
            artifact=artifact,
            predictions=predictions,
        )

    monkeypatch.setattr(prequential, "load_tape_depth_dataset_cache", load_cache)
    monkeypatch.setattr(
        prequential,
        "tape_depth_dataset_cache_key",
        lambda **_kwargs: "f" * 64,
    )
    monkeypatch.setattr(
        prequential,
        "build_tape_depth_forecast_dataset",
        lambda *_args, **_kwargs: pytest.fail("cache hit rebuilt feature matrix"),
    )
    monkeypatch.setattr(
        prequential,
        "save_tape_depth_dataset_cache",
        lambda *_args, **_kwargs: pytest.fail("cache hit rewrote feature matrix"),
    )
    monkeypatch.setattr(prequential, "evaluate_tape_depth_fold", evaluate)

    report = prequential.run_tape_depth_prequential(
        object(),
        symbols=("BTCUSDT",),
        output_dir=tmp_path,
        maximum_cached_rows=dataset.rows,
        max_folds=1,
        dataset_cache=True,
    )

    assert captured["prefetched"] is dataset
    assert captured["cache_load"]["source_evidence"] == dataset.source_evidence  # type: ignore[index]
    assert report["dataset_cache"]["enabled"] is True  # type: ignore[index]
    cache_event = report["dataset_cache"]["events"][0]  # type: ignore[index]
    assert cache_event["state"] == "hit"
    assert cache_event["cache_key"] == "f" * 64
    assert (tmp_path / "dataset-cache-events.json").is_file()

    def build_cache_miss(_warehouse, **kwargs):
        captured["cache_build"] = kwargs
        return dataset

    def save_cache_miss(_warehouse, cached_dataset):
        captured["cache_save"] = cached_dataset
        return "a" * 64

    monkeypatch.setattr(
        prequential,
        "load_tape_depth_dataset_cache",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        prequential,
        "build_tape_depth_forecast_dataset",
        build_cache_miss,
    )
    monkeypatch.setattr(
        prequential,
        "save_tape_depth_dataset_cache",
        save_cache_miss,
    )
    miss_report = prequential.run_tape_depth_prequential(
        object(),
        symbols=("BTCUSDT",),
        output_dir=tmp_path / "cache-miss",
        maximum_cached_rows=dataset.rows,
        max_folds=1,
        dataset_cache=True,
    )

    assert captured["cache_save"] is dataset
    assert captured["cache_build"]["maximum_rows"] == dataset.rows  # type: ignore[index]
    miss_event = miss_report["dataset_cache"]["events"][0]  # type: ignore[index]
    assert miss_event["state"] == "written"
    assert miss_event["cache_key"] == "a" * 64

    bad_times = dataset.decision_time_ms.copy()
    bad_times[-1] += 20_000
    bad_dataset = replace(dataset, decision_time_ms=bad_times)
    monkeypatch.setattr(
        prequential,
        "load_tape_depth_dataset_cache",
        lambda *_args, **_kwargs: bad_dataset,
    )
    with pytest.raises(ValueError, match="planned row/time interval"):
        prequential.run_tape_depth_prequential(
            object(),
            symbols=("BTCUSDT",),
            output_dir=tmp_path / "bad-cache-hit",
            maximum_cached_rows=dataset.rows,
            max_folds=1,
            dataset_cache=True,
        )

    drifted_dataset = replace(
        dataset,
        source_evidence={
            **dataset.source_evidence,
            "manifest_fingerprint": "b" * 64,
        },
    )
    monkeypatch.setattr(
        prequential,
        "load_tape_depth_dataset_cache",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        prequential,
        "build_tape_depth_forecast_dataset",
        lambda *_args, **_kwargs: drifted_dataset,
    )
    with pytest.raises(ValueError, match="source evidence drifted"):
        prequential.run_tape_depth_prequential(
            object(),
            symbols=("BTCUSDT",),
            output_dir=tmp_path / "drifted-build",
            maximum_cached_rows=dataset.rows,
            max_folds=1,
            dataset_cache=True,
        )


@pytest.mark.parametrize(
    "change",
    [
        {"symbol": True},
        {"source_first_second_ms": True},
        {"source_first_second_ms": 1000.5},
        {"source_last_second_ms": "2000000"},
        {"source_last_second_ms": 253402300800000},
        {"source_first_second_ms": 1001},
        {"training_window_days": "730"},
        {"tuning_window_days": 30.5},
        {"calibration_window_days": True},
        {"evaluation_window_days": np.int64(90)},
        {"horizon_seconds": 60.5},
        {"total_latency_ms": False},
        {"decision_cadence_seconds": 20.0},
        {"maximum_rows": "5000000"},
        {"fold_start": 0.5},
        {"max_folds": True},
    ],
)
def test_tape_depth_plan_requires_native_source_and_calendar_controls(change):
    options = {
        "symbol": "BTCUSDT",
        "source_first_second_ms": _ms("2020-01-01T00:00:00"),
        "source_last_second_ms": _ms("2024-12-31T23:59:59"),
    }
    with pytest.raises(ValueError, match="native|whole seconds"):
        plan_tape_depth_folds(**(options | change))


def test_tape_depth_warehouse_plan_validates_complete_request_before_access():
    for symbols, options in (
        ([], {}),
        ("BTCUSDT", {}),
        (("BTCUSDT", "btcusdt"), {}),
        (("BTCUSDT", "UNKNOWN"), {}),
        (("BTCUSDT", False), {}),
        (("BTCUSDT",), {"training_window_days": "730"}),
        (("BTCUSDT",), {"max_folds": True}),
    ):
        with pytest.raises(ValueError, match="tape/depth"):
            prequential.plan_tape_depth_warehouse(None, symbols=symbols, **options)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"training_window_days": 364}, "training_window_days"),
        ({"evaluation_window_days": 181}, "tuning, calibration, and evaluation"),
    ],
)
def test_tape_depth_warehouse_plan_enforces_calendar_bounds_before_access(
    change, message
):
    with pytest.raises(ValueError, match=message):
        prequential.plan_tape_depth_warehouse(None, symbols=("BTCUSDT",), **change)


def test_tape_depth_warehouse_and_direct_plan_share_exact_controls():
    import inspect

    direct = inspect.signature(plan_tape_depth_folds)
    admitted = inspect.signature(prequential._admit_tape_plan_controls)
    for name, parameter in admitted.parameters.items():
        assert direct.parameters[name].default == parameter.default

    first = _ms("2020-01-01T00:00:00")
    last = _ms("2024-12-31T23:59:59")

    class Warehouse:
        def __init__(self, first_second):
            self.first_second = first_second
            self.symbols = []

        def connect(self):
            return self

        def execute(self, statement, parameters):
            self.symbols.extend(parameters)
            return self

        def fetchone(self):
            return self.first_second, last

    warehouse = Warehouse(first)
    result = prequential.plan_tape_depth_warehouse(
        warehouse, symbols=("btcusdt", "ETHUSDT"), max_folds=2
    )
    assert warehouse.symbols == ["BTCUSDT", "ETHUSDT"]
    assert result == tuple(
        plan_tape_depth_folds(
            symbol=symbol,
            source_first_second_ms=first,
            source_last_second_ms=last,
            max_folds=2,
        )
        for symbol in warehouse.symbols
    )
    with pytest.raises(ValueError, match="native UTC millisecond"):
        prequential.plan_tape_depth_warehouse(
            Warehouse(first + 0.5), symbols=("BTCUSDT",)
        )


@pytest.mark.parametrize(
    "change",
    [
        {"study_stage": True},
        {"dataset_cache": 1},
        {"resume": "yes"},
        {"plan_only": 1},
        {"plan_only": True, "resume": True},
        {"max_folds": 1.5},
        {"maximum_cached_rows": 0},
        {"minimum_segment_rows": 127},
        {"horizon_seconds": "60"},
        {"decision_cadence_seconds": 20.0},
        {"maximum_depth_age_ms": 999},
        {"risk_level": []},
        {"risk_level": "unknown"},
        {"model_profile": ""},
        {"feature_set": []},
        {"feature_set": "unknown"},
        {"compute_backend": "unknown"},
        {"selection_lock": True},
        {"training_window_days": "730"},
    ],
)
def test_tape_depth_run_admits_controls_before_warehouse_or_output(
    tmp_path, monkeypatch, change
):
    destination = tmp_path / "not-created"

    def unexpected_plan(*args, **kwargs):
        pytest.fail("Invalid run reached warehouse planning")

    monkeypatch.setattr(prequential, "plan_tape_depth_warehouse", unexpected_plan)
    with pytest.raises(ValueError):
        run_tape_depth_prequential(
            None, symbols=("BTCUSDT",), output_dir=destination, **change
        )
    assert not destination.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"selected_horizon_seconds": True},
        {"selected_decision_cadence_seconds": "20"},
        {"selected_maximum_depth_age_ms": 60000.0},
        {"selected_model_profile": "REGULARIZED"},
        {"selected_feature_set": []},
        {"confirmation_fold_start": "4"},
    ],
)
def test_tape_depth_run_requires_native_locked_winner_fields(
    tmp_path, monkeypatch, change
):
    selection = {
        "selected_horizon_seconds": 60,
        "selected_decision_cadence_seconds": 20,
        "selected_maximum_depth_age_ms": 60_000,
        "selected_model_profile": "regularized",
        "selected_feature_set": "full",
        "confirmation_fold_start": 4,
    }
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_verified_tape_depth_selection",
        lambda _path: (selection | change, "b" * 64),
    )
    destination = tmp_path / "not-created"
    with pytest.raises(ValueError):
        run_tape_depth_prequential(
            None,
            symbols=("BTCUSDT",),
            output_dir=destination,
            study_stage="confirmation",
            selection_lock="selection.json",
        )
    assert not destination.exists()


def test_tape_depth_run_requires_complete_locked_winner(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_verified_tape_depth_selection",
        lambda _path: ({}, "b" * 64),
    )
    destination = tmp_path / "not-created"
    with pytest.raises(ValueError, match="selection lock fields are incomplete"):
        run_tape_depth_prequential(
            None,
            symbols=("BTCUSDT",),
            output_dir=destination,
            study_stage="confirmation",
            selection_lock="selection.json",
        )
    assert not destination.exists()


def test_tape_depth_run_checks_existing_and_competing_evidence_before_writes(
    tmp_path, monkeypatch
):
    destination = tmp_path / "existing"
    destination.mkdir()
    retained = destination / "report.json"
    retained.write_bytes(b"original evidence")

    def unexpected_plan(*args, **kwargs):
        pytest.fail("Occupied directory reached warehouse planning")

    monkeypatch.setattr(prequential, "plan_tape_depth_warehouse", unexpected_plan)
    for resume, message in ((False, "prior evidence"), (True, "cannot be resumed")):
        with pytest.raises(ValueError, match=message):
            run_tape_depth_prequential(
                None, symbols=("BTCUSDT",), output_dir=destination, resume=resume
            )
    assert retained.read_bytes() == b"original evidence"
    assert not (destination / "plan.json").exists()

    competing = tmp_path / "competing"
    plan = plan_tape_depth_folds(
        symbol="BTCUSDT",
        source_first_second_ms=_ms("2020-01-01T00:00:00"),
        source_last_second_ms=_ms("2024-12-31T23:59:59"),
        max_folds=1,
    )

    def create_competing_evidence(*args, **kwargs):
        competing.mkdir()
        (competing / "report.json").write_bytes(b"competing evidence")
        return (plan,)

    monkeypatch.setattr(
        prequential, "plan_tape_depth_warehouse", create_competing_evidence
    )
    with pytest.raises(ValueError, match="prior evidence"):
        run_tape_depth_prequential(
            None,
            symbols=("BTCUSDT",),
            output_dir=competing,
            max_folds=1,
            plan_only=True,
        )
    assert (competing / "report.json").read_bytes() == b"competing evidence"
    assert not (competing / "plan.json").exists()


def _prediction_batch_for_table_contract() -> TapeDepthPredictionBatch:
    times = np.asarray([1000, 2000], dtype=np.int64)
    policy = TapeDepthSignalPolicy("regular", 0.90, 0.90, 0.56, 0.90, 0.5, 2.0, 0.5)
    return TapeDepthPredictionBatch(
        times,
        times + 1000,
        times + 61000,
        np.array([1.25, -0.75]),
        np.array([0.8, 0.2]),
        np.array([1.1, -0.5]),
        np.array([-0.2, -1.4]),
        np.array([2.2, 0.3]),
        policy,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"decision_time_ms": np.array([1000.5, 2000.5])},
        {"decision_time_ms": np.array([2000, 1000], dtype=np.uint64)},
        {"decision_time_ms": np.array([-1, 2000], dtype=np.int64)},
        {"target_entry_time_ms": np.array([[2000], [3000]])},
        {"target_exit_time_ms": np.array([1000, 2000])},
        {"target_exit_time_ms": np.array(["62000", "63000"])},
        {"actual_gross_return_bps": np.array([True, False])},
        {"mean_prediction_bps": np.array([2**60 + 1, 0], dtype=np.int64)},
        {"upper_prediction_bps": np.ma.array([2.2, 0.3], mask=[True, False])},
        {"direction_probability": np.array([1.1, 0.2])},
        {"signal_policy": object()},
    ],
)
def test_tape_depth_prediction_table_admits_batch_before_output(change, tmp_path):
    invalid = replace(_prediction_batch_for_table_contract(), **change)
    destination = tmp_path / "missing" / "predictions.csv.gz"
    with pytest.raises(ValueError, match="prediction batch|signal policy"):
        write_tape_depth_predictions(invalid, destination)
    assert not destination.parent.exists()
    destination.parent.mkdir()
    destination.write_bytes(b"retained evidence")
    with pytest.raises(ValueError, match="prediction batch|signal policy"):
        write_tape_depth_predictions(invalid, destination)
    assert destination.read_bytes() == b"retained evidence"


def test_tape_depth_prediction_table_rejects_inexact_csv_rows(tmp_path):
    destination = tmp_path / "valid.csv.gz"
    write_tape_depth_predictions(_prediction_batch_for_table_contract(), destination)
    with gzip.open(destination, "rt", encoding="ascii", newline="") as handle:
        original = list(csv.reader(handle))
    for index, change in enumerate(
        (
            lambda row: row + ["unexpected"],
            lambda row: row[:-1],
            lambda row: [str(2**63), *row[1:]],
            lambda row: ["-1", *row[1:]],
            lambda row: [*row[:4], "nan", *row[5:]],
        )
    ):
        malformed = tmp_path / f"invalid-{index}.csv.gz"
        with gzip.open(malformed, "wt", encoding="ascii", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerows([original[0], change(original[1]), original[2]])
        with pytest.raises(ValueError, match="prediction table"):
            read_tape_depth_predictions(malformed)
    empty = tmp_path / "empty.csv.gz"
    with gzip.open(empty, "wt", encoding="ascii", newline="") as handle:
        csv.writer(handle).writerow(original[0])
    with pytest.raises(ValueError, match="inconsistent rows"):
        read_tape_depth_predictions(empty)


def test_tape_depth_prediction_write_retains_original_on_publication_failure(
    tmp_path, monkeypatch
):
    destination = tmp_path / "predictions.csv.gz"
    destination.write_bytes(b"retained evidence")

    def fail_replace(source, target):
        assert Path(source).parent == destination.parent
        assert Path(source) != destination
        assert Path(target) == destination
        raise OSError("simulated local replacement failure")

    monkeypatch.setattr(prequential.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated local replacement failure"):
        write_tape_depth_predictions(
            _prediction_batch_for_table_contract(), destination
        )
    assert destination.read_bytes() == b"retained evidence"
    assert list(tmp_path.iterdir()) == [destination]


def _fold_admission_options():
    first = 1_700_000_000_000
    plan = TapeDepthFoldPlan(
        symbol="BTCUSDT",
        fold_index=0,
        dataset_start_ms=first,
        tuning_start_ms=first + 20000 * 500,
        calibration_start_ms=first + 20000 * 1000,
        evaluation_start_ms=first + 20000 * 1500,
        evaluation_end_ms=first + 20000 * 1999,
        estimated_dataset_rows=2000,
        estimated_evaluation_rows=500,
    )
    return {
        "plan": plan,
        "horizon_seconds": 60,
        "total_latency_ms": 750,
        "decision_cadence_seconds": 20,
        "maximum_depth_age_ms": 60_000,
        "maximum_rows": 2000,
        "risk_level": "conservative",
        "model_profile": "regularized",
        "feature_set": "full",
        "compute_backend": "cpu",
        "minimum_segment_rows": 128,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"horizon_seconds": 60.0},
        {"total_latency_ms": True},
        {"decision_cadence_seconds": "20"},
        {"maximum_depth_age_ms": 999},
        {"maximum_rows": 1999},
        {"maximum_rows": True},
        {"minimum_segment_rows": 127},
        {"minimum_segment_rows": "128"},
        {"risk_level": []},
        {"model_profile": "unknown"},
        {"feature_set": "unknown"},
        {"compute_backend": "invalid"},
        {"progress": 1},
        {"plan": {}},
    ],
)
def test_tape_depth_fold_admits_controls_before_build(monkeypatch, change):
    monkeypatch.setattr(
        prequential,
        "build_tape_depth_forecast_dataset",
        lambda *a, **k: pytest.fail("invalid fold reached source build"),
    )
    with pytest.raises(ValueError):
        prequential.evaluate_tape_depth_fold(
            None, **(_fold_admission_options() | change)
        )


@pytest.mark.parametrize(
    "change",
    [
        {"symbol": "btcusdt"},
        {"fold_index": False},
        {"fold_index": -1},
        {"tuning_start_ms": 1_700_000_000_000},
        {"calibration_start_ms": 1_700_020_000_001},
        {"evaluation_start_ms": "1700030000000"},
        {"evaluation_end_ms": 1_700_039_980_000.0},
        {"estimated_dataset_rows": "2000"},
        {"estimated_dataset_rows": 2001},
        {"estimated_evaluation_rows": 500.0},
        {"estimated_evaluation_rows": 499},
    ],
)
def test_tape_depth_fold_admits_native_plan_before_build(monkeypatch, change):
    monkeypatch.setattr(
        prequential,
        "build_tape_depth_forecast_dataset",
        lambda *a, **k: pytest.fail("invalid plan reached source build"),
    )
    options = _fold_admission_options()
    options["plan"] = replace(options["plan"], **change)
    with pytest.raises(ValueError):
        prequential.evaluate_tape_depth_fold(None, **options)


@pytest.mark.parametrize(
    "change",
    [
        {"horizon_seconds": 60.0},
        {"total_latency_ms": True},
        {"decision_cadence_seconds": 20.0},
        {"maximum_depth_age_ms": 60_000.0},
        {"symbol": "ETHUSDT"},
        {"horizon_seconds": 61},
    ],
)
def test_tape_depth_fold_admits_prefetched_contract_before_source(monkeypatch, change):
    monkeypatch.setattr(
        prequential,
        "_dataset_range_source_evidence",
        lambda *a, **k: pytest.fail("invalid prefetched dataset reached source query"),
    )
    with pytest.raises(ValueError):
        prequential.evaluate_tape_depth_fold(
            None,
            prefetched_dataset=replace(_resume_dataset(2000), **change),
            **_fold_admission_options(),
        )


def test_tape_depth_fold_rejects_non_dataset_prefetch():
    with pytest.raises(ValueError, match="forecast dataset"):
        prequential.evaluate_tape_depth_fold(
            None, prefetched_dataset={}, **_fold_admission_options()
        )


@pytest.mark.parametrize(
    "change",
    [
        {"symbol": True},
        {"symbol": "UNKNOWN"},
        {"start_ms": 10_000_000.0},
        {"end_ms": "20000000"},
        {"start_ms": 900_000},
        {"start_ms": 21_000_000},
        {"end_ms": 253_402_300_799_000},
        {"horizon_seconds": 60.5},
        {"total_latency_ms": False},
    ],
)
def test_tape_depth_range_admits_interval_before_prior_query(change):
    options = {
        "symbol": "BTCUSDT",
        "start_ms": 10_000_000,
        "end_ms": 20_000_000,
        "horizon_seconds": 60,
        "total_latency_ms": 750,
    }
    with pytest.raises(ValueError):
        prequential._dataset_range_source_evidence(None, **(options | change))


@pytest.mark.parametrize("reference", [9_098_000.0, True, 9_100_000, 9_098_001])
def test_tape_depth_range_requires_native_prior_trade_reference(reference):
    class Warehouse:
        def connect(self):
            return self

        def execute(self, query, parameters):
            return self

        def fetchone(self):
            return (reference,)

    with pytest.raises(ValueError, match="prior trade reference"):
        prequential._dataset_range_source_evidence(
            Warehouse(),
            symbol="BTCUSDT",
            start_ms=10_000_000,
            end_ms=20_000_000,
            horizon_seconds=60,
            total_latency_ms=750,
        )
