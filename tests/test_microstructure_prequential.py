from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from simple_ai_trading.microstructure_features import MicrostructureDataset
from simple_ai_trading.microstructure_model import (
    MICROSTRUCTURE_MODEL_SCHEMA_VERSION,
    MicrostructureModelArtifact,
    PerformanceConfidence,
    PrequentialValidationEvidence,
    PurgedSplitEvidence,
    ThresholdPolicy,
    ThresholdSearchEvidence,
    TradingMetrics,
    _purged_split,
    evaluate_microstructure_model_terminal,
    microstructure_candidate_sha256,
)
from simple_ai_trading import microstructure_prequential as prequential
from simple_ai_trading.microstructure_prequential import (
    PrequentialConfig,
    attach_verified_prequential_evidence,
    evaluate_prequential_microstructure_model,
    evaluate_terminal_prequential_protocol,
    plan_prequential_folds,
    prequential_protocol_sha256,
)
from simple_ai_trading.microstructure_warehouse import (
    BOOK_TICKER_FEATURE_BUILD_VERSION,
    TICK_WAREHOUSE_SCHEMA_VERSION,
)


_DAY_MS = 86_400_000


def _dataset_and_artifact() -> tuple[MicrostructureDataset, MicrostructureModelArtifact]:
    days = 280
    rows_per_day = 80
    first_day = 20_000
    timestamps = np.concatenate(
        [
            (first_day + day) * _DAY_MS
            + np.arange(rows_per_day, dtype=np.int64) * 1_000
            for day in range(days)
        ]
    )
    rows = len(timestamps)
    alternating = np.where(np.arange(rows) % 2 == 0, 2.0, -2.0)
    ones = np.ones(rows, dtype=np.float64)
    source = {
        "build_id": "a" * 64,
        "schema_version": TICK_WAREHOUSE_SCHEMA_VERSION,
        "feature_build_version": BOOK_TICKER_FEATURE_BUILD_VERSION,
        "availability_clock": "event_time_ms",
        "symbol": "BTCUSDT",
        "status": "complete",
        "is_current": True,
        "manifest_fingerprint": "b" * 64,
        "source_archive_count": days,
        "source_manifest_rows": rows * 2,
        "source_raw_rows": rows * 2,
        "feature_rows": rows,
        "first_feature_second_ms": int(timestamps[0]),
        "last_feature_second_ms": int(timestamps[-1]),
        "duplicate_seconds": 0,
        "invalid_feature_rows": 0,
        "quote_update_sum": rows * 2,
        "verified": True,
        "manifest_current": True,
        "corpus_certificate": {
            "contract": "official-binance-corpus-certificate-v3",
            "status": "pass",
            "verified": True,
            "schema_version": TICK_WAREHOUSE_SCHEMA_VERSION,
            "symbol": "BTCUSDT",
            "required_data_types": ["bookTicker", "trades"],
            "certificate_sha256": "c" * 64,
        },
    }
    dataset = MicrostructureDataset(
        symbol="BTCUSDT",
        feature_version="fixture-v1",
        feature_names=("x", "y"),
        horizon_seconds=1,
        total_latency_ms=0,
        taker_fee_bps=5.0,
        additional_slippage_bps_per_side=1.0,
        reference_order_notional_quote=1_000.0,
        max_l1_participation=0.05,
        max_quote_age_ms=1_000,
        decision_cadence_seconds=1,
        target_mode="exchange_trigger_market_exit_1s_adverse_first",
        stop_loss_bps=25.0,
        take_profit_bps=40.0,
        trigger_execution_slippage_bps=1.0,
        path_resolution_ms=1_000,
        decision_time_ms=timestamps,
        long_exit_time_ms=timestamps + 1_000,
        short_exit_time_ms=timestamps + 1_000,
        features=np.column_stack(
            (
                (alternating > 0.0).astype(np.float32),
                (alternating < 0.0).astype(np.float32),
            )
        ),
        long_net_bps=alternating,
        short_net_bps=-alternating,
        entry_spread_bps=ones,
        exit_spread_bps=ones,
        entry_quote_age_ms=np.zeros(rows, dtype=np.int64),
        exit_quote_age_ms=np.zeros(rows, dtype=np.int64),
        entry_bid_price=50_000.0 * ones,
        entry_ask_price=50_001.0 * ones,
        fixed_exit_bid_price=50_000.0 * ones,
        fixed_exit_ask_price=50_001.0 * ones,
        entry_bid_qty=ones,
        entry_ask_qty=ones,
        fixed_exit_bid_qty=ones,
        fixed_exit_ask_qty=ones,
        long_l1_participation=0.01 * ones,
        short_l1_participation=0.01 * ones,
        long_liquidity_eligible=np.ones(rows, dtype=bool),
        short_liquidity_eligible=np.ones(rows, dtype=bool),
        source_evidence=source,
    )
    empty_metrics = TradingMetrics(
        0, 0.0, 0.0, 0.0, 0.0, None, 0.0, 0.0, 0.0, 0, 0, 0, 0.0
    )
    confidence = PerformanceConfidence(
        10, 0, 3, 2_000, 0.0, 0.0, 0.0, 0.0, None, -1.0, 1.0, 0.5
    )
    names = {
        f"{side}_{component}": 1
        for side in ("long", "short")
        for component in ("probability", "win_magnitude", "loss_magnitude")
    }
    selection_start_ms = (first_day + 220) * _DAY_MS
    terminal_start_ms = (first_day + 250) * _DAY_MS
    artifact = MicrostructureModelArtifact(
        schema_version=MICROSTRUCTURE_MODEL_SCHEMA_VERSION,
        model_family="side_specific_hurdle_expected_value",
        status="candidate",
        rejection_reasons=(),
        symbol=dataset.symbol,
        feature_version=dataset.feature_version,
        feature_names=dataset.feature_names,
        risk_level="conservative",
        horizon_seconds=dataset.horizon_seconds,
        total_latency_ms=dataset.total_latency_ms,
        taker_fee_bps=dataset.taker_fee_bps,
        additional_slippage_bps_per_side=(
            dataset.additional_slippage_bps_per_side
        ),
        reference_order_notional_quote=dataset.reference_order_notional_quote,
        max_l1_participation=dataset.max_l1_participation,
        max_quote_age_ms=dataset.max_quote_age_ms,
        decision_cadence_seconds=dataset.decision_cadence_seconds,
        target_mode=dataset.target_mode,
        stop_loss_bps=dataset.stop_loss_bps,
        take_profit_bps=dataset.take_profit_bps,
        trigger_execution_slippage_bps=dataset.trigger_execution_slippage_bps,
        path_resolution_ms=dataset.path_resolution_ms,
        training_backend_kind="cpu",
        training_backend_device="cpu",
        lightgbm_version=str(lgb.__version__),
        seed=17,
        unique_utc_days=days,
        calendar_span_days=days,
        calendar_day_coverage_ratio=1.0,
        minimum_rows_per_utc_day=rows_per_day,
        daily_rows_p10=float(rows_per_day),
        median_rows_per_utc_day=float(rows_per_day),
        minimum_promotion_days=1,
        deployment_calibration_days=2,
        maximum_model_age_seconds=3_600,
        split=PurgedSplitEvidence(
            train_rows=10_000,
            tuning_rows=2_000,
            policy_rows=2_000,
            selection_rows=2_400,
            terminal_rows=(days - 250) * rows_per_day,
            train_end_ms=(first_day + 149) * _DAY_MS,
            tuning_start_ms=(first_day + 150) * _DAY_MS,
            policy_start_ms=(first_day + 190) * _DAY_MS,
            selection_start_ms=selection_start_ms,
            terminal_start_ms=terminal_start_ms,
            purge_ms=2_000,
            purged_rows=0,
            tuning_early_stop_rows=200,
            tuning_calibration_rows=200,
            tuning_calibration_start_ms=(first_day + 170) * _DAY_MS,
            tuning_internal_purged_rows=0,
        ),
        best_iterations=names,
        probability_calibration={"long": (1.0, 0.0), "short": (1.0, 0.0)},
        threshold_policy=ThresholdPolicy(1.0, 0.6, 0.0),
        policy_search=ThresholdSearchEvidence(400, 200, 200, 20, 1, 1, 0.0, None),
        tuning_auc={"long": 0.5, "short": 0.5},
        tuning_brier={"long": 0.25, "short": 0.25},
        selection_auc={"long": 0.5, "short": 0.5},
        selection_brier={"long": 0.25, "short": 0.25},
        terminal_auc=None,
        terminal_brier=None,
        policy_metrics=empty_metrics,
        selection_metrics=empty_metrics,
        terminal_metrics=None,
        selection_confidence=confidence,
        terminal_confidence=None,
        selection_baselines={"no_trade": empty_metrics},
        terminal_baselines=None,
        model_strings={name: name for name in names},
        deployment_model_strings=None,
        deployment_refit=None,
        dataset_summary=dataset.summary(),
        trained_at="2026-07-10T00:00:00+00:00",
        terminal_evaluated_at=None,
    )
    return dataset, artifact


def _config() -> PrequentialConfig:
    return PrequentialConfig()


def test_fold_plan_is_causal_complete_and_terminal_sealed() -> None:
    dataset, artifact = _dataset_and_artifact()
    plans = plan_prequential_folds(artifact, dataset, _config())
    available = np.maximum(dataset.long_exit_time_ms, dataset.short_exit_time_ms) + int(
        dataset.trade_feature_embargo_ms
    )

    assert len(plans) == 5
    for plan in plans:
        assert np.max(available[plan.training_indexes]) < plan.calibration_start_ms
        assert np.max(available[plan.calibration_indexes]) < plan.policy_start_ms
        assert np.max(available[plan.policy_indexes]) < plan.evaluation_start_ms
        assert np.max(available[plan.evaluation_indexes]) < artifact.split.terminal_start_ms
        assert np.min(dataset.decision_time_ms[plan.evaluation_indexes]) >= plan.evaluation_start_ms
        assert (
            np.max(dataset.decision_time_ms[plan.evaluation_indexes])
            < plan.evaluation_end_exclusive_ms
        )
    evaluated = np.concatenate([plan.evaluation_indexes for plan in plans])
    expected = np.flatnonzero(
        (dataset.decision_time_ms >= artifact.split.selection_start_ms)
        & (dataset.decision_time_ms < artifact.split.terminal_start_ms)
        & (available < artifact.split.terminal_start_ms)
    )
    assert np.array_equal(evaluated, expected)
    assert len(np.unique(evaluated)) == len(evaluated)


def test_fold_plan_preserves_exact_non_midnight_split_boundaries() -> None:
    dataset, artifact = _dataset_and_artifact()
    shifted = replace(
        artifact,
        split=replace(
            artifact.split,
            selection_start_ms=artifact.split.selection_start_ms + 500,
            terminal_start_ms=artifact.split.terminal_start_ms + 500,
        ),
    )
    plans = plan_prequential_folds(shifted, dataset, _config())
    evaluated = np.concatenate([plan.evaluation_indexes for plan in plans])
    available = np.maximum(dataset.long_exit_time_ms, dataset.short_exit_time_ms) + int(
        dataset.trade_feature_embargo_ms
    )
    expected = np.flatnonzero(
        (dataset.decision_time_ms >= shifted.split.selection_start_ms)
        & (dataset.decision_time_ms < shifted.split.terminal_start_ms)
        & (available < shifted.split.terminal_start_ms)
    )

    assert plans[0].evaluation_start_ms == shifted.split.selection_start_ms
    assert plans[-1].evaluation_end_exclusive_ms == shifted.split.terminal_start_ms
    assert np.array_equal(evaluated, expected)


def test_terminal_evaluation_cannot_bypass_prequential_binding() -> None:
    dataset, artifact = _dataset_and_artifact()

    with pytest.raises(ValueError, match="prequential validation evidence"):
        evaluate_microstructure_model_terminal(artifact, dataset)


def test_real_lightgbm_prequential_fold_executes_as_diagnostic(
    tmp_path: Path,
) -> None:
    dataset, artifact = _dataset_and_artifact()
    diagnostic = PrequentialConfig(
        training_window_days=10,
        minimum_training_days=5,
        calibration_days=2,
        policy_days=2,
        evaluation_block_days=2,
        minimum_segment_rows=32,
        minimum_class_rows=16,
        bootstrap_samples=1_000,
        max_folds=1,
    )

    report = evaluate_prequential_microstructure_model(
        artifact,
        dataset,
        config=diagnostic,
        compute_backend="cpu",
        predictions_path=tmp_path / "diagnostic-predictions.csv",
        chart_path=tmp_path / "diagnostic.svg",
        report_path=tmp_path / "diagnostic.json",
    )

    assert report.passed is False
    assert report.coverage["complete_folds"] == 1
    assert report.coverage["failed_folds"] == 0
    assert report.folds[0]["backend_kind"] == "cpu"
    assert len(str(report.folds[0]["model_sha256"])) == 64
    assert "max_folds_truncated_selection_coverage" in report.reasons
    assert "prequential_protocol_deviates_from_locked_promotion_config" in report.reasons


def test_terminal_protocol_retrains_sequentially_over_every_terminal_row(
    monkeypatch,
) -> None:
    dataset, artifact = _dataset_and_artifact()

    def fake_fit(_artifact, _dataset, plan, _config, **_kwargs):
        return prequential._FoldModels(
            models={},
            calibration={"long": (1.0, 0.0), "short": (1.0, 0.0)},
            model_sha256=hashlib.sha256(str(plan.fold).encode("ascii")).hexdigest(),
            backend_kind="cpu",
            backend_device="cpu",
            side_training_rows={
                "long": len(plan.training_indexes),
                "short": len(plan.training_indexes),
            },
            side_calibration_rows={
                "long": len(plan.calibration_indexes),
                "short": len(plan.calibration_indexes),
            },
        )

    def fake_predict(_artifact, source, _fitted, indexes):
        long_wins = source.long_net_bps[indexes] > 0.0
        return prequential._PredictionBatch(
            long_edge=np.where(long_wins, 3.0, -1.0),
            short_edge=np.where(long_wins, -1.0, 3.0),
            long_probability=np.where(long_wins, 0.90, 0.10),
            short_probability=np.where(long_wins, 0.10, 0.90),
        )

    monkeypatch.setattr(prequential, "_fit_fold_models", fake_fit)
    monkeypatch.setattr(prequential, "_predict_models", fake_predict)
    result = evaluate_terminal_prequential_protocol(
        artifact,
        dataset,
        compute_backend="cpu",
    )
    expected = np.flatnonzero(
        dataset.decision_time_ms >= artifact.split.terminal_start_ms
    )

    assert result.planned_folds == 5
    assert result.complete_folds == result.planned_folds
    assert result.expected_rows == len(expected)
    assert result.evaluated_rows == len(expected)
    assert result.first_evaluation_ms == int(dataset.decision_time_ms[expected[0]])
    assert result.last_evaluation_ms == int(dataset.decision_time_ms[expected[-1]])
    assert result.metrics.total_net_bps > 0.0
    assert all(fold["status"] == "complete" for fold in result.folds)
    assert int(result.folds[0]["evaluation_start_ms"]) == artifact.split.terminal_start_ms
    assert all(
        int(current["evaluation_end_exclusive_ms"])
        == int(following["evaluation_start_ms"])
        for current, following in zip(result.folds, result.folds[1:])
    )


def test_terminal_model_evaluation_persists_adaptive_protocol_evidence(
    monkeypatch,
) -> None:
    dataset, artifact = _dataset_and_artifact()
    _splits, split = _purged_split(dataset)
    artifact = replace(artifact, split=split)
    candidate_sha = microstructure_candidate_sha256(artifact)
    artifact = replace(
        artifact,
        prequential_validation=PrequentialValidationEvidence(
            version=prequential.PREQUENTIAL_EVIDENCE_VERSION,
            report_sha256="c" * 64,
            predictions_sha256="d" * 64,
            chart_sha256="e" * 64,
            candidate_sha256=candidate_sha,
            protocol_sha256=prequential_protocol_sha256(PrequentialConfig()),
            fold_models_sha256="f" * 64,
            source_feature_build_id="a" * 64,
            source_manifest_fingerprint="b" * 64,
            generated_at_ms=1_800_000_000_000,
            planned_folds=5,
            complete_folds=5,
            evaluated_rows=split.selection_rows,
            selection_coverage_ratio=1.0,
            total_net_bps=100.0,
            profit_factor=1.5,
            max_drawdown_bps=20.0,
            mean_daily_net_bps_ci_lower=0.5,
            attached_at="2027-01-01T00:00:00+00:00",
        ),
    )

    def fake_fit(_artifact, _dataset, plan, _config, **_kwargs):
        return prequential._FoldModels(
            models={},
            calibration={"long": (1.0, 0.0), "short": (1.0, 0.0)},
            model_sha256=hashlib.sha256(str(plan.fold).encode("ascii")).hexdigest(),
            backend_kind="cpu",
            backend_device="cpu",
            side_training_rows={
                "long": len(plan.training_indexes),
                "short": len(plan.training_indexes),
            },
            side_calibration_rows={
                "long": len(plan.calibration_indexes),
                "short": len(plan.calibration_indexes),
            },
        )

    def fake_predict(_artifact, source, _fitted, indexes):
        long_wins = source.long_net_bps[indexes] > 0.0
        return prequential._PredictionBatch(
            long_edge=np.where(long_wins, 3.0, -1.0),
            short_edge=np.where(long_wins, -1.0, 3.0),
            long_probability=np.where(long_wins, 0.90, 0.10),
            short_probability=np.where(long_wins, 0.10, 0.90),
        )

    monkeypatch.setattr(prequential, "_fit_fold_models", fake_fit)
    monkeypatch.setattr(prequential, "_predict_models", fake_predict)
    evaluated = evaluate_microstructure_model_terminal(
        artifact,
        dataset,
        compute_backend="cpu",
    )

    assert evaluated.status == "rejected"
    assert evaluated.terminal_prequential is not None
    assert evaluated.terminal_prequential.complete_folds >= 3
    assert evaluated.terminal_prequential.expected_rows == split.terminal_rows
    assert evaluated.terminal_metrics is not None
    assert evaluated.terminal_metrics.total_net_bps > 0.0
    assert any("daily_rows_p10" in reason for reason in evaluated.rejection_reasons)


def test_prequential_evaluation_persists_truthful_no_order_evidence(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset, artifact = _dataset_and_artifact()

    def fake_fit(_artifact, _dataset, plan, _config, **_kwargs):
        return prequential._FoldModels(
            models={},
            calibration={"long": (1.0, 0.0), "short": (1.0, 0.0)},
            model_sha256=hashlib.sha256(str(plan.fold).encode("ascii")).hexdigest(),
            backend_kind="cpu",
            backend_device="cpu",
            side_training_rows={"long": len(plan.training_indexes), "short": len(plan.training_indexes)},
            side_calibration_rows={
                "long": len(plan.calibration_indexes),
                "short": len(plan.calibration_indexes),
            },
        )

    def fake_predict(_artifact, source, _fitted, indexes):
        long_wins = source.long_net_bps[indexes] > 0.0
        return prequential._PredictionBatch(
            long_edge=np.where(long_wins, 3.0, -1.0),
            short_edge=np.where(long_wins, -1.0, 3.0),
            long_probability=np.where(long_wins, 0.90, 0.10),
            short_probability=np.where(long_wins, 0.10, 0.90),
        )

    monkeypatch.setattr(prequential, "_fit_fold_models", fake_fit)
    monkeypatch.setattr(prequential, "_predict_models", fake_predict)
    predictions = tmp_path / "predictions.csv"
    chart = tmp_path / "prequential.svg"
    report_path = tmp_path / "report.json"

    report = evaluate_prequential_microstructure_model(
        artifact,
        dataset,
        config=_config(),
        compute_backend="cpu",
        predictions_path=predictions,
        chart_path=chart,
        report_path=report_path,
    )

    assert report.passed is True
    assert report.trading_authority is False
    assert report.data_contract["terminal_holdout"] == "not accessed"
    assert report.coverage["selection_coverage_ratio"] == 1.0
    assert report.coverage["failed_folds"] == 0
    assert report.aggregate["metrics"]["total_net_bps"] > 0.0
    assert report.aggregate["profitable_fold_ratio"] == 1.0
    assert all(fold["status"] == "complete" for fold in report.folds)
    assert report.predictions_sha256 == hashlib.sha256(predictions.read_bytes()).hexdigest()
    assert report.chart_sha256 == hashlib.sha256(chart.read_bytes()).hexdigest()
    assert b"\r\n" not in predictions.read_bytes()
    assert b"terminal holdout sealed" in chart.read_bytes()
    attached = attach_verified_prequential_evidence(
        artifact,
        dataset,
        report_path=report_path,
        predictions_path=predictions,
        chart_path=chart,
    )
    assert attached.prequential_validation is not None
    assert attached.prequential_validation.candidate_sha256 == report.candidate_sha256
    assert attached.prequential_validation.report_sha256 == hashlib.sha256(
        report_path.read_bytes()
    ).hexdigest()

    original_report = report_path.read_bytes()
    payload = json.loads(original_report)
    for invalid in (True, str(report.generated_at_ms), report.generated_at_ms + 0.5):
        payload["generated_at_ms"] = invalid
        report_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        with pytest.raises(ValueError, match="prequential report generation time"):
            attach_verified_prequential_evidence(
                artifact,
                dataset,
                report_path=report_path,
                predictions_path=predictions,
                chart_path=chart,
            )
    for section, key, edit, label in (
        ("data_contract", "selection_start_ms", float, "data contract"),
        ("data_contract", "terminal_start_ms", float, "data contract"),
        (
            "data_contract",
            "taker_fee_bps",
            lambda value: np.nextafter(value, np.inf),
            "data contract",
        ),
        ("data_contract", "orders_allowed", lambda _: 0, "data contract"),
        (
            "data_contract",
            "feature_names",
            lambda value: ",".join(value),
            "data contract",
        ),
        ("config", "training_window_days", float, "locked promotion protocol"),
        ("config", "max_folds", lambda _: False, "locked promotion protocol"),
        ("aggregate", "complete_folds", float, "aggregate gate evidence"),
        (
            "aggregate",
            "profitable_fold_ratio",
            lambda _: True,
            "aggregate gate evidence",
        ),
        ("aggregate", "minimum_required_trades", str, "aggregate gate evidence"),
        ("folds", "cross_boundary_suppressed_actions", float, "suppression evidence"),
        ("coverage", "evaluated_rows", float, "coverage"),
        ("coverage", "failed_folds", lambda _: False, "coverage"),
        ("coverage", "selection_coverage_ratio", lambda _: True, "coverage"),
        ("coverage", "selection_coverage_ratio", lambda _: 0.9, "coverage"),
        ("folds", "training_rows", float, "fold plan"),
        ("folds", "fold", lambda _: True, "fold plan"),
        ("folds", "model_sha256", lambda _: 10**63, "fold contract"),
    ):
        changed = json.loads(original_report)
        record = changed[section][0] if section == "folds" else changed[section]
        record[key] = edit(record[key])
        report_path.write_text(
            json.dumps(changed, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        with pytest.raises(ValueError, match=label):
            attach_verified_prequential_evidence(
                artifact,
                dataset,
                report_path=report_path,
                predictions_path=predictions,
                chart_path=chart,
            )

    for key in (
        "minimum_predicted_edge_bps",
        "minimum_profitable_probability",
        "selection_utility_bps",
    ):
        changed = json.loads(original_report)
        policy = changed["folds"][0]["policy"]
        policy[key] = str(policy[key])
        report_path.write_text(
            json.dumps(changed, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        with pytest.raises(ValueError, match="fold policy"):
            attach_verified_prequential_evidence(
                artifact,
                dataset,
                report_path=report_path,
                predictions_path=predictions,
                chart_path=chart,
            )

    changed = json.loads(original_report)
    changed["config"].pop("max_folds")
    report_path.write_text(
        json.dumps(changed, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError, match="locked promotion protocol"):
        attach_verified_prequential_evidence(
            artifact,
            dataset,
            report_path=report_path,
            predictions_path=predictions,
            chart_path=chart,
        )
    payload = json.loads(original_report)
    payload["coverage"]["evaluated_rows"] -= 1
    report_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError, match="coverage"):
        attach_verified_prequential_evidence(
            artifact,
            dataset,
            report_path=report_path,
            predictions_path=predictions,
            chart_path=chart,
        )


@pytest.mark.parametrize(
    "field",
    [
        "training_window_days",
        "minimum_training_days",
        "calibration_days",
        "policy_days",
        "evaluation_block_days",
        "minimum_segment_rows",
        "minimum_class_rows",
        "bootstrap_samples",
        "max_folds",
    ],
)
@pytest.mark.parametrize("value", [True, 180.5, "180", np.int64(180), -1, 2**63])
def test_prequential_config_requires_native_integer_fields(field, value):
    with pytest.raises(ValueError, match=field):
        replace(PrequentialConfig(), **{field: value}).validated()


@pytest.mark.parametrize(
    "field",
    [
        "training_window_days",
        "minimum_training_days",
        "calibration_days",
        "policy_days",
        "evaluation_block_days",
        "max_folds",
    ],
)
def test_prequential_config_bounds_calendar_scope(field):
    with pytest.raises(ValueError, match="36,600 days"):
        replace(PrequentialConfig(), **{field: 36601}).validated()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("selection_start_ms", 1.5),
        ("selection_start_ms", True),
        ("selection_start_ms", "1728000000000"),
        ("selection_start_ms", -1),
        ("terminal_start_ms", 2**63),
        ("terminal_start_ms", 1.5),
    ],
)
def test_prequential_plan_requires_exact_selected_interval(field, value):
    dataset, artifact = _dataset_and_artifact()
    changed = replace(artifact, split=replace(artifact.split, **{field: value}))
    with pytest.raises(ValueError, match="prequential evaluation"):
        plan_prequential_folds(changed, dataset, _config())


def test_prequential_plan_rejects_unbounded_calendar_and_label_availability_overflow():
    dataset, artifact = _dataset_and_artifact()
    large = replace(
        artifact,
        split=replace(
            artifact.split, selection_start_ms=0, terminal_start_ms=36601 * _DAY_MS
        ),
    )
    with pytest.raises(ValueError, match="36,600 days"):
        plan_prequential_folds(large, dataset, _config())
    limit = int(np.iinfo(np.int64).max)
    decisions = np.arange(dataset.rows, dtype=np.int64) * 1000
    decisions += limit - 2000 - int(decisions[-1])
    modified = replace(
        dataset,
        decision_time_ms=decisions,
        long_exit_time_ms=decisions + 2000,
        short_exit_time_ms=decisions + 2000,
    )
    with pytest.raises(ValueError, match="label availability exceeds"):
        plan_prequential_folds(artifact, modified, _config())


def test_prequential_plan_validates_dataset_before_fold_selection():
    dataset, artifact = _dataset_and_artifact()
    for changes in (
        {"decision_time_ms": dataset.decision_time_ms.astype(float)},
        {"features": dataset.features.astype(bool)},
        {"entry_quote_age_ms": np.full(dataset.rows, -1)},
    ):
        with pytest.raises(ValueError):
            plan_prequential_folds(artifact, replace(dataset, **changes), _config())
    malformed = replace(
        artifact,
        best_iterations={
            **artifact.best_iterations,
            next(iter(artifact.best_iterations)): 1.9,
        },
    )
    with pytest.raises(ValueError, match="iteration contract"):
        plan_prequential_folds(malformed, dataset, _config())


def test_prequential_plan_materializes_only_requested_fold_prefix(monkeypatch):
    import simple_ai_trading.microstructure_prequential as prequential

    dataset, artifact = _dataset_and_artifact()
    all_plans = plan_prequential_folds(artifact, dataset, _config())
    original = np.flatnonzero
    calls = []

    def counted(value):
        calls.append(len(value))
        return original(value)

    monkeypatch.setattr(prequential.np, "flatnonzero", counted)
    prefix = plan_prequential_folds(artifact, dataset, replace(_config(), max_folds=1))
    assert len(prefix) == 1
    assert prefix[0].summary() == all_plans[0].summary()
    for field in (
        "training_indexes",
        "calibration_indexes",
        "policy_indexes",
        "evaluation_indexes",
    ):
        np.testing.assert_array_equal(
            getattr(prefix[0], field), getattr(all_plans[0], field)
        )
    assert len(calls) == 4
    assert all(0 <= length < dataset.rows for length in calls)


@pytest.mark.parametrize("cutoff", [None, 0, 8_000, 20_000])
@pytest.mark.parametrize(
    "bounds", [(0, 10000), (2000, 8000), (6000, 10000), (-1, 1), (20000, 30000)]
)
def test_prequential_role_slices_match_exact_original_full_masks(cutoff, bounds):
    import simple_ai_trading.microstructure_prequential as prequential

    times = np.array([0, 1000, 4000, 8000, 9000], dtype=np.int64)
    available = np.array([2000, 10000, 7000, 10000, 11000], dtype=np.int64)
    start, end = bounds
    mask = (times >= start) & (times < end)
    if cutoff is not None:
        mask &= available < cutoff
    expected = np.flatnonzero(mask).astype(np.int64)
    actual = prequential._prequential_role_indexes(times, available, start, end, cutoff)
    np.testing.assert_array_equal(actual, expected)


def test_prequential_config_requires_minimum_bootstrap_support():
    with pytest.raises(ValueError, match="1,000 bootstrap samples"):
        replace(PrequentialConfig(), bootstrap_samples=999).validated()


def test_prequential_plan_rejects_empty_source_without_clock_reduction():
    dataset, artifact = _dataset_and_artifact()
    from dataclasses import fields

    empty = replace(
        dataset,
        **{
            field.name: getattr(dataset, field.name)[:0]
            for field in fields(dataset)
            if isinstance(getattr(dataset, field.name), np.ndarray)
        },
    )
    with pytest.raises(ValueError, match="prequential dataset is empty"):
        plan_prequential_folds(artifact, empty, _config())


@pytest.mark.parametrize(
    "generated", [True, 1_800_000_000_000.0, "1800000000000", None, 0, -1, 2**63]
)
def test_retained_generation_time_requires_native_positive_milliseconds(generated):
    with pytest.raises(ValueError, match="prequential report generation time"):
        prequential._prequential_generation_time_ms(
            generated, "2026-07-10T00:00:00Z", 1_800_000_000_000
        )


@pytest.mark.parametrize(
    "trained_at", [None, "invalid", "2026-07-10T00:00:00", "1969-12-31T23:59:59Z"]
)
def test_retained_training_time_requires_explicit_post_epoch_instant(trained_at):
    with pytest.raises(ValueError, match="candidate training time"):
        prequential._prequential_generation_time_ms(
            1_800_000_000_000, trained_at, 1_800_000_000_000
        )


def test_retained_generation_time_exact_millisecond_boundaries_and_display():
    trained = "2026-07-10T02:00:00.001999+02:00"
    trained_ms = 1_783_641_600_001
    assert (
        prequential._prequential_generation_time_ms(trained_ms, trained, trained_ms)
        == trained_ms
    )
    with pytest.raises(ValueError, match="prequential report generation time"):
        prequential._prequential_generation_time_ms(trained_ms - 1, trained, trained_ms)
    assert (
        prequential._prequential_generation_time_ms(
            trained_ms + 300_000, trained, trained_ms
        )
        == trained_ms + 300_000
    )
    with pytest.raises(ValueError, match="prequential report generation time"):
        prequential._prequential_generation_time_ms(
            trained_ms + 300_001, trained, trained_ms
        )
    assert prequential._iso_utc(trained_ms) == "2026-07-10T00:00:00.001000Z"
    assert prequential._iso_utc(253_402_300_799_999) == "9999-12-31T23:59:59.999000Z"


@pytest.mark.parametrize(
    ("expected", "observed"),
    [
        (1, True),
        (1, 1.0),
        (1, "1"),
        (1, None),
        (True, 1),
        (0.25, "0.25"),
        (1.0, True),
        (0.25, None),
        (0.25, 10**400),
        (0.25, np.inf),
        (0.25, 0.5),
        (None, 0),
        ("cpu", 1),
    ],
)
def test_retained_scalar_record_comparison_requires_typed_finite_values(
    expected, observed
):
    with pytest.raises(ValueError, match="prequential report receipt"):
        prequential._assert_record_matches(
            {"value": observed}, {"value": expected}, label="receipt"
        )


def test_retained_scalar_record_comparison_preserves_exact_types_and_real_tolerance():
    expected = {"count": 1, "flag": True, "value": 0.25, "missing": None, "name": "cpu"}
    prequential._assert_record_matches(
        expected | {"value": 0.2500000000001}, expected, label="receipt"
    )
    prequential._assert_record_matches({"value": 1}, {"value": 1.0}, label="receipt")
    with pytest.raises(ValueError, match="receipt"):
        prequential._assert_record_matches({}, expected, label="receipt")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("minimum_predicted_edge_bps", -0.1),
        ("minimum_predicted_edge_bps", True),
        ("minimum_predicted_edge_bps", np.inf),
        ("minimum_profitable_probability", 1.1),
        ("minimum_profitable_probability", -0.1),
        ("minimum_profitable_probability", "0.5"),
        ("selection_utility_bps", None),
        ("selection_utility_bps", 10**400),
    ],
)
def test_retained_policy_admits_only_finite_real_thresholds(field, value):
    policy = {
        "minimum_predicted_edge_bps": 1.0,
        "minimum_profitable_probability": 0.5,
        "selection_utility_bps": 2.0,
    }
    with pytest.raises(ValueError, match="fold policy"):
        prequential._retained_policy_thresholds(policy | {field: value})


def test_retained_policy_thresholds_accept_valid_boundaries_and_require_record():
    policy = {
        "minimum_predicted_edge_bps": 0,
        "minimum_profitable_probability": 1,
        "selection_utility_bps": -1,
    }
    assert prequential._retained_policy_thresholds(policy) == (0.0, 1.0)
    with pytest.raises(ValueError, match="missing its policy"):
        prequential._retained_policy_thresholds(None)
