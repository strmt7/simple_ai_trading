from __future__ import annotations

import json

import pytest

from simple_ai_trading.model import TrainedModel, serialize_model
from simple_ai_trading.model_readiness import (
    ModelPromotionError,
    assert_model_promoted,
    build_model_readiness_report,
    load_model_readiness_report,
)
from simple_ai_trading.terminal_holdout_ledger import (
    TerminalHoldoutLedger,
    terminal_model_fingerprint,
    terminal_result_fingerprint,
)


def _live_data_coverage(symbol: str = "BTCUSDC", *, interval: str = "1s", years: float = 2.0) -> dict[str, object]:
    rows = int(365.25 * 24 * 60 * 60 * max(0.1, years))
    return {
        "symbol": symbol,
        "market_type": "futures",
        "interval": interval,
        "source_scope": "sqlite_market_data",
        "expected_interval_ms": 1000 if interval == "1s" else 60_000,
        "integrity_status": "ok",
        "integrity_warnings": [],
        "truth_basis": [
            "prices_from_timestamped_closed_candles",
            "coverage_measured_from_candle_close_time",
            "execution_results_are_simulated_not_exchange_fills",
        ],
        "full_history_requested": True,
        "full_available_history_used": True,
        "candles_available": rows,
        "candles_used": rows,
        "rows_used": rows - 100,
        "requested_start_ms": None,
        "requested_end_ms": None,
        "available_start_ms": 0,
        "available_end_ms": rows * 1000,
        "used_start_ms": 0,
        "used_end_ms": rows * 1000,
        "available_start_utc": "2024-01-01T00:00:00Z",
        "available_end_utc": "2026-01-01T00:00:00Z",
        "used_start_utc": "2024-01-01T00:00:00Z",
        "used_end_utc": "2026-01-01T00:00:00Z",
        "used_duration_days": years * 365.25,
        "used_duration_years": years,
        "gap_count": 0,
        "largest_gap_ms": 1000,
        "largest_gap_intervals": 1.0,
        "coverage_ratio": 1.0,
        "notes": [],
    }


def _model(*, promoted: bool = True, deflated_score: float = 0.12) -> TrainedModel:
    model = TrainedModel(
        weights=[0.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        selection_risk={},
        execution_validation={
            "passed": True,
            "symbol": "BTCUSDC",
            "walk_forward_gate": {
                "passed": True,
                "reason": None,
                "fold_count": 3,
                "accepted_folds": 3,
                "worst_score": 0.08,
                "worst_realized_pnl": 1.2,
                "worst_max_drawdown": 0.025,
            },
            "stress": {"accepted": True},
            "temporal_robustness": {"accepted": True},
            "portfolio": {"accepted": True},
            "data_coverage": _live_data_coverage(),
        } if promoted else {},
        meta_label_policy={
            "enabled": True,
            "evidence_schema_version": "meta-label-after-cost-v3",
            "split_schema_version": "meta-label-chronological-split-v1",
            "source_sample_count": 105,
            "source_samples_sha256": "d" * 64,
            "calibration_sample_count": 30,
            "purged_sample_count": 0,
            "policy_validation_sample_count": 75,
            "calibration_end_closed_at": 1_770_000,
            "validation_start_opened_at": 1_800_000,
            "validation_end_closed_at": 6_270_000,
            "calibration_samples_sha256": "a" * 64,
            "purged_samples_sha256": "b" * 64,
            "validation_samples_sha256": "c" * 64,
            "mode": "take_downsize_skip",
            "take_threshold": 0.03,
            "downsize_threshold": 0.01,
            "downsize_fraction": 0.5,
            "minimum_action_samples": 30,
            "target_precision": 0.70,
            "calibration_take_sample_count": 30,
            "calibration_take_precision": 0.75,
            "calibration_take_mean_return": 0.002,
            "calibration_take_net_pnl": 20.0,
            "take_sample_count": 40,
            "take_precision": 0.75,
            "take_mean_return": 0.002,
            "take_net_pnl": 20.0,
            "take_bootstrap_samples": 2_000,
            "take_bootstrap_confidence": 0.95,
            "take_bootstrap_block_length": 6,
            "take_bootstrap_mean_return_lower": 0.0005,
            "downsize_sample_count": 35,
            "downsize_precision": 0.60,
            "downsize_mean_return": 0.001,
            "downsize_net_pnl": 8.0,
            "downsize_bootstrap_samples": 2_000,
            "downsize_bootstrap_confidence": 0.95,
            "downsize_bootstrap_block_length": 6,
            "downsize_bootstrap_mean_return_lower": 0.0002,
        },
        probability_calibration_size=128,
        probability_log_loss_before=0.62,
        probability_log_loss_after=0.58,
        probability_brier_before=0.24,
        probability_brier_after=0.22,
        probability_ece_before=0.10,
        probability_ece_after=0.08,
        probability_calibration_backend_requested="directml",
        probability_calibration_backend_kind="directml",
        probability_calibration_backend_device="privateuseone:0",
        training_backend_requested="directml",
        training_backend_kind="directml",
        training_backend_device="privateuseone:0",
        training_backend_vendor="DirectML",
        model_candidate_count=3,
        model_selected_candidate="triple_barrier_base",
        model_selection_score=0.42,
    )
    if promoted or deflated_score <= 0.0:
        model_sha = terminal_model_fingerprint(model)
        model.selection_risk = {
            "objective": "conservative",
            "passed": promoted,
            "effective_trials": 20,
            "selected_score": 0.15,
            "trial_penalty": 0.03,
            "deflated_score": deflated_score,
            "terminal_holdout": {
                "schema_version": "terminal-holdout-v1",
                "passed": True,
                "reason": None,
                "evaluation_count": 1,
                "rows": 100,
                "start_timestamp": 1_000,
                "end_timestamp": 2_000,
                "score": 0.10,
                "dataset_fingerprint": "a" * 64,
                "reservation": {
                    "schema_version": "terminal-holdout-reservation-v1",
                    "reservation_id": "1" * 64,
                    "ledger_id": "2" * 64,
                    "symbol": "BTCUSDC",
                    "market_type": "futures",
                    "objective": "conservative",
                    "first_timestamp": 1_000,
                    "last_timestamp": 2_000,
                    "rows": 100,
                    "dataset_fingerprint": "a" * 64,
                    "model_fingerprint": model_sha,
                    "result_fingerprint": "b" * 64,
                    "status": "complete",
                    "result_status": "accepted",
                    "error": "",
                    "reserved_at_ms": 1_000,
                    "completed_at_ms": 2_000,
                },
                "result": {
                    "accepted": True,
                    "realized_pnl": 10.0,
                    "stopped_by_liquidation": False,
                    "liquidation_events": 0,
                },
            },
        }
        terminal = model.selection_risk["terminal_holdout"]
        terminal["reservation"]["result_fingerprint"] = terminal_result_fingerprint(terminal)
    return model


def test_model_readiness_allows_promoted_model_and_round_trips_from_path(tmp_path) -> None:
    model = _model()
    report = build_model_readiness_report(
        model,
        model_path=tmp_path / "model.json",
        require_model_candidate_search=True,
        require_accelerator_evidence=True,
    )

    assert report.allowed is True
    assert report.block_count == 0
    assert any(check.label == "selection risk" and check.status == "ok" for check in report.checks)
    assert any(check.label == "model candidate search" and check.status == "ok" for check in report.checks)
    assert any(check.label == "training accelerator" and check.status == "ok" for check in report.checks)
    assert any(check.label == "probability calibration accelerator" and check.status == "ok" for check in report.checks)
    assert report.asdict()["allowed"] is True

    path = tmp_path / "model.json"
    serialize_model(model, path)
    loaded_report = load_model_readiness_report(
        path,
        require_model_candidate_search=True,
        require_accelerator_evidence=True,
    )

    assert loaded_report.allowed is True
    assert loaded_report.model_path == str(path)
    assert any("triple_barrier_base" in check.detail for check in loaded_report.checks)


@pytest.mark.parametrize("raw_window", [False, True])
def test_model_readiness_can_require_authoritative_local_terminal_ledger(
    tmp_path, raw_window
) -> None:
    model = _model()
    ledger_path = tmp_path / "terminal.sqlite3"
    ledger = TerminalHoldoutLedger(ledger_path)
    terminal = model.selection_risk["terminal_holdout"]
    source_interval = (
        {"start_timestamp": 900, "end_timestamp": 2_100} if raw_window else None
    )
    if source_interval is not None:
        terminal["source_interval"] = source_interval
    reserved = ledger.reserve(
        symbol="BTCUSDC",
        market_type="futures",
        objective="conservative",
        first_timestamp=1_000,
        last_timestamp=2_000,
        rows=100,
        dataset_fingerprint="a" * 64,
        model_fingerprint=terminal_model_fingerprint(model),
        source_interval=source_interval,
    )
    terminal["reservation"] = ledger.finalize(
        str(reserved["reservation_id"]),
        result_status="accepted",
        result_fingerprint=terminal_result_fingerprint(terminal),
    )

    report = build_model_readiness_report(
        model,
        expected_symbol="BTCUSDC",
        expected_market_type="futures",
        require_terminal_ledger_record=True,
        terminal_ledger_path=ledger_path,
    )

    assert report.allowed is True
    assert any(
        check.label == "terminal holdout ledger" and check.status == "ok"
        for check in report.checks
    )

    absent_ledger = tmp_path / "absent profile 100%" / "terminal.sqlite3"
    absent = build_model_readiness_report(
        model,
        require_terminal_ledger_record=True,
        terminal_ledger_path=absent_ledger,
    )
    assert absent.allowed is False
    assert any(
        check.label == "terminal holdout ledger"
        and check.status == "block"
        and "unavailable in the selected ledger" in check.detail
        for check in absent.checks
    )
    assert not absent_ledger.parent.exists()

    if source_interval is not None:
        terminal["reservation"]["source_interval"] = source_interval | {
            "end_timestamp": 2_120
        }
        assert build_model_readiness_report(model).allowed is False
        terminal["reservation"]["source_interval"] = source_interval

    terminal["reservation"]["ledger_id"] = "f" * 64
    tampered = build_model_readiness_report(
        model,
        expected_symbol="BTCUSDC",
        expected_market_type="futures",
        require_terminal_ledger_record=True,
        terminal_ledger_path=ledger_path,
    )
    assert tampered.allowed is False


def test_model_readiness_warns_on_single_candidate_evidence() -> None:
    model = _model()
    model.model_candidate_count = 1
    model.model_selected_candidate = "default"
    model.model_selection_score = None
    reservation = model.selection_risk["terminal_holdout"]["reservation"]
    assert isinstance(reservation, dict)
    reservation["model_fingerprint"] = terminal_model_fingerprint(model)

    report = build_model_readiness_report(model)

    assert report.allowed is True
    assert any(
        check.label == "model candidate search" and check.status == "warn"
        for check in report.checks
    )


def test_model_readiness_can_require_multi_candidate_evidence() -> None:
    model = _model()
    model.model_candidate_count = 1
    model.model_selected_candidate = "default"
    model.model_selection_score = None

    report = build_model_readiness_report(
        model,
        require_model_candidate_search=True,
        min_model_candidates=2,
    )

    assert report.allowed is False
    assert any(
        check.label == "model candidate search" and check.status == "block"
        for check in report.checks
    )
    with pytest.raises(ModelPromotionError, match="model candidate search"):
        assert_model_promoted(model, require_model_candidate_search=True, min_model_candidates=2)


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize(
    ("field", "valid", "malformed"),
    [
        ("model_candidate_count", 3, 3.5),
        ("model_candidate_count", 3, "3"),
        ("model_selected_candidate", "17", 17),
        ("model_selection_score", 1.0, True),
        ("model_selection_score", 0.4, "0.4"),
    ],
)
def test_required_candidate_search_preserves_evidence_types(
    tmp_path, saved, field, valid, malformed
) -> None:
    model = _model()
    setattr(model, field, valid)
    terminal = model.selection_risk["terminal_holdout"]
    terminal["reservation"]["model_fingerprint"] = terminal_model_fingerprint(model)
    if saved:
        path = tmp_path / "model.json"
        serialize_model(model, path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload[field] = malformed
        path.write_text(json.dumps(payload), encoding="utf-8")
        report = load_model_readiness_report(path, require_model_candidate_search=True)
    else:
        setattr(model, field, malformed)
        report = build_model_readiness_report(
            model, require_model_candidate_search=True
        )

    assert not report.allowed
    assert any(
        check.label == "model candidate search" and check.status == "block"
        for check in report.checks
    )


def test_legacy_model_with_no_candidate_search_loads_with_a_warning(tmp_path) -> None:
    path = tmp_path / "model.json"
    serialize_model(_model(promoted=False), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    for field in (
        "model_candidate_count",
        "model_selected_candidate",
        "model_selection_score",
    ):
        del payload[field]
    path.write_text(json.dumps(payload), encoding="utf-8")

    report = load_model_readiness_report(
        path, require_selection_risk=False, require_execution_validation=False
    )

    assert report.allowed
    assert any(
        check.label == "model candidate search" and check.status == "warn"
        for check in report.checks
    )


def test_model_readiness_can_require_accelerator_evidence() -> None:
    model = _model()
    model.training_backend_kind = "cpu"
    model.training_backend_device = "cpu"
    model.training_backend_reason = "DirectML unavailable in test"
    model.probability_calibration_backend_kind = "cpu"
    model.probability_calibration_backend_device = "cpu"
    model.probability_calibration_backend_reason = "calibration fell back in test"

    report = build_model_readiness_report(model, require_accelerator_evidence=True)

    assert report.allowed is False
    assert any(check.label == "training accelerator" and check.status == "block" for check in report.checks)
    assert any(
        check.label == "probability calibration accelerator" and check.status == "block"
        for check in report.checks
    )
    with pytest.raises(ModelPromotionError, match="training accelerator"):
        assert_model_promoted(model, require_accelerator_evidence=True)


def test_model_readiness_can_require_live_data_evidence() -> None:
    model = _model()

    report = build_model_readiness_report(
        model,
        require_live_data_evidence=True,
        expected_symbol="BTCUSDC",
        expected_market_type="futures",
        expected_interval="1s",
        min_live_data_years=1.0,
    )

    assert report.allowed is True
    assert any(check.label == "live data evidence" and check.status == "ok" for check in report.checks)


def _microstructure_replay() -> dict[str, object]:
    return {
        "passed": True,
        "strategy_replay_passed": True,
        "replay_smoke_passed": True,
        "artifact_hashes_verified": True,
        "immutable_market_data": True,
        "engine": "hftbacktest",
        "engine_version": "2.4.4",
        "schema_version": "binance-usdm-l2-v4",
        "symbol": "BTCUSDC",
        "queue_model": "risk_adverse_queue_model",
        "latency_model": "empirical_feed_and_order_latency",
        "captured_seconds": 20 * 86_400,
        "span_days": 400,
        "unique_days": 20,
        "normalized_rows": 20_000_000,
        "sequence_gap_count": 0,
        "crossed_book_count": 0,
        "invalid_event_count": 0,
        "clock_sync_samples": 100,
    }


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("expected_interval_ms", "1000"),
        ("expected_interval_ms", 1000.0),
        ("rows_used", True),
        ("candles_used", 2.5),
        ("coverage_ratio", "1.0"),
        ("coverage_ratio", True),
        ("coverage_ratio", 1.01),
        ("gap_count", 0.9),
        ("gap_count", "0"),
        ("gap_count", False),
        ("gap_count", -1),
        ("used_duration_years", "2.0"),
        ("integrity_warnings", 7),
        ("integrity_warnings", "coverage_gaps_detected"),
        ("integrity_warnings", [False]),
    ],
)
def test_model_readiness_blocks_malformed_live_data_evidence(
    field: str, invalid: object
) -> None:
    model = _model()
    model.execution_validation["data_coverage"][field] = invalid

    report = build_model_readiness_report(model, require_live_data_evidence=True)

    check = next(
        check for check in report.checks if check.label == "live data evidence"
    )
    assert check.status == "block"
    assert field in check.detail


@pytest.mark.parametrize(
    ("warnings", "status"),
    [(None, "ok"), ((), "ok"), (("coverage_gaps_detected",), "block")],
)
def test_model_readiness_reports_live_data_warnings(
    warnings: object, status: str
) -> None:
    model = _model()
    model.execution_validation["data_coverage"]["integrity_warnings"] = warnings

    report = build_model_readiness_report(model, require_live_data_evidence=True)

    check = next(
        check for check in report.checks if check.label == "live data evidence"
    )
    assert check.status == status


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("captured_seconds", "1728000"),
        ("span_days", "400"),
        ("unique_days", 20.25),
        ("normalized_rows", 20_000_000.5),
        ("sequence_gap_count", 0.75),
        ("crossed_book_count", 0.5),
        ("invalid_event_count", False),
        ("clock_sync_samples", 3.5),
        ("clock_sync_samples", "3"),
    ],
)
def test_model_readiness_blocks_malformed_l2_replay_evidence(
    field: str, invalid: object
) -> None:
    model = _model()
    model.execution_validation["microstructure_replay"] = {
        **_microstructure_replay(),
        field: invalid,
    }

    report = build_model_readiness_report(model, require_microstructure_evidence=True)

    check = next(
        check for check in report.checks if check.label == "microstructure replay"
    )
    assert check.status == "block"
    assert field in check.detail


def test_model_readiness_requires_substantial_hftbacktest_evidence_for_live_promotion() -> (
    None
):
    model = _model()
    model.execution_validation["microstructure_replay"] = _microstructure_replay()

    report = build_model_readiness_report(
        model,
        require_microstructure_evidence=True,
        expected_symbol="BTCUSDC",
    )

    assert report.allowed is True
    assert any(check.label == "microstructure replay" and check.status == "ok" for check in report.checks)

    evidence = model.execution_validation["microstructure_replay"]
    evidence["strategy_replay_passed"] = False
    smoke_only = build_model_readiness_report(
        model, require_microstructure_evidence=True, expected_symbol="BTCUSDC"
    )
    assert not smoke_only.allowed
    assert any(
        check.label == "microstructure replay" and "strategy_replay_passed=false" in check.detail
        for check in smoke_only.checks
    )
    evidence["strategy_replay_passed"] = True
    evidence["schema_version"] = "binance-usdm-l2-v3"
    legacy = build_model_readiness_report(
        model, require_microstructure_evidence=True, expected_symbol="BTCUSDC"
    )
    assert not legacy.allowed
    assert any(
        check.label == "microstructure replay" and "schema=" in check.detail
        for check in legacy.checks
    )
    evidence["schema_version"] = "binance-usdm-l2-v4"

    model.execution_validation["microstructure_replay"]["captured_seconds"] = 6
    failed = build_model_readiness_report(
        model,
        require_microstructure_evidence=True,
        expected_symbol="BTCUSDC",
    )
    assert failed.allowed is False
    assert any(
        check.label == "microstructure replay" and "captured_seconds=6.0<1728000" in check.detail
        for check in failed.checks
    )
    with pytest.raises(ModelPromotionError, match="microstructure replay"):
        assert_model_promoted(
            model,
            require_microstructure_evidence=True,
            expected_symbol="BTCUSDC",
        )


@pytest.mark.parametrize(
    ("mutator", "match_text"),
    [
        (lambda payload: payload.pop("data_coverage"), "missing data_coverage"),
        (lambda payload: payload.__setitem__("data_coverage", _live_data_coverage(interval="1m")), "interval=1m"),
        (lambda payload: payload.__setitem__("data_coverage", _live_data_coverage(years=0.5)), "used_duration_years=0.5<1.00"),
        (lambda payload: payload.__setitem__("data_coverage", _live_data_coverage(symbol="ETHUSDC")), "symbol=ETHUSDC!=BTCUSDC"),
    ],
)
def test_model_readiness_blocks_failed_live_data_evidence(mutator, match_text: str) -> None:
    model = _model()
    mutator(model.execution_validation)

    report = build_model_readiness_report(
        model,
        require_live_data_evidence=True,
        expected_symbol="BTCUSDC",
        expected_market_type="futures",
        expected_interval="1s",
    )

    assert report.allowed is False
    assert any(check.label == "live data evidence" and match_text in check.detail for check in report.checks)
    with pytest.raises(ModelPromotionError, match="live data evidence"):
        assert_model_promoted(
            model,
            require_live_data_evidence=True,
            expected_symbol="BTCUSDC",
            expected_market_type="futures",
            expected_interval="1s",
        )


def test_model_readiness_blocks_non_second_runtime_interval() -> None:
    report = build_model_readiness_report(
        _model(),
        require_live_data_evidence=True,
        expected_symbol="BTCUSDC",
        expected_market_type="futures",
        expected_interval="15m",
    )

    assert report.allowed is False
    assert any("runtime_interval=15m!=1s" in check.detail for check in report.checks)


def test_model_readiness_blocks_missing_or_failed_selection_risk() -> None:
    missing = TrainedModel(
        weights=[0.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )
    missing_report = build_model_readiness_report(missing)
    assert missing_report.allowed is False
    assert "missing promotion evidence" in missing_report.checks[0].detail

    failed = _model(promoted=False, deflated_score=-0.01)
    failed_report = build_model_readiness_report(failed)
    assert failed_report.allowed is False
    assert failed_report.checks[0].status == "block"

    with pytest.raises(ModelPromotionError, match="selection risk"):
        assert_model_promoted(failed)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("deflated_score", True),
        ("deflated_score", "0.12"),
        ("effective_trials", 1.75),
        ("selected_score", "0.15"),
        ("deflated_score", 0.16),
        ("reason", "selection_risk_failed"),
        ("reasons", ["overfit"]),
    ],
)
def test_model_readiness_rejects_invalid_selection_risk_summary(
    field: str, value: object
) -> None:
    model = _model()
    model.selection_risk[field] = value

    with pytest.raises(ModelPromotionError, match="selection risk"):
        assert_model_promoted(model)


@pytest.mark.parametrize(
    ("field", "value", "allowed"),
    [
        ("finite_candidate_scores", 20, True),
        ("finite_candidate_scores", 21, False),
        ("trial_penalty", -0.08, False),
        ("trial_penalty", None, False),
        ("development_selected_score", "0.15", False),
        ("terminal_holdout", None, False),
        ("selected_score", 0.09, False),
        ("deflated_score", 0.08, False),
    ],
)
def test_model_readiness_reconciles_recorded_selection_risk_details(
    field: str, value: object, allowed: bool
) -> None:
    model = _model()
    model.selection_risk.update(
        development_selected_score=0.15,
        selected_score=0.10,
        trial_penalty=0.08,
        deflated_score=0.15 - 0.08,
    )
    model.selection_risk[field] = value

    report = build_model_readiness_report(model)

    assert report.allowed is allowed
    assert any(
        check.label == "selection risk"
        and check.status == ("ok" if allowed else "block")
        for check in report.checks
    )


@pytest.mark.parametrize(
    ("diagnostics", "allowed"),
    [
        (None, False),
        ({"status": "available", "passed": False}, False),
        (
            {
                "status": "available",
                "passed": True,
                "probability_backtest_overfit": 0.5,
                "max_probability_backtest_overfit": 0.5,
            },
            True,
        ),
        (
            {
                "status": "skipped",
                "passed": True,
                "method": "two_panel_cscv_proxy",
                "reason": "no_comparable_cscv_splits",
            },
            True,
        ),
        (
            {
                "status": "skipped",
                "passed": True,
                "method": "two_panel_distinct_score_pair_proxy_v1",
            },
            False,
        ),
    ],
)
def test_model_readiness_checks_recorded_selection_overfit(
    diagnostics: object, allowed: bool
) -> None:
    model = _model()
    model.selection_risk["overfit_diagnostics"] = diagnostics

    report = build_model_readiness_report(model)

    assert report.allowed is allowed
    if not allowed:
        assert "overfit diagnostics" in report.checks[0].detail


def test_model_readiness_blocks_missing_or_tampered_terminal_holdout() -> None:
    missing = _model()
    del missing.selection_risk["terminal_holdout"]
    missing_report = build_model_readiness_report(missing)
    assert missing_report.allowed is False
    assert "terminal=False" in missing_report.checks[0].detail

    tampered = _model()
    tampered.selection_risk["terminal_holdout"]["dataset_fingerprint"] = "not-a-sha256"
    tampered_report = build_model_readiness_report(tampered)
    assert tampered_report.allowed is False
    assert "terminal=False" in tampered_report.checks[0].detail

    malformed = _model()
    malformed.selection_risk["terminal_holdout"]["rows"] = object()
    malformed_report = build_model_readiness_report(malformed)
    assert malformed_report.allowed is False
    assert "terminal=False" in malformed_report.checks[0].detail

    result_tampered = _model()
    result_tampered.selection_risk["terminal_holdout"]["result"]["realized_pnl"] = 999.0
    result_tampered_report = build_model_readiness_report(result_tampered)
    assert result_tampered_report.allowed is False
    assert "terminal=False" in result_tampered_report.checks[0].detail


@pytest.mark.parametrize(
    ("field", "value"),
    [("rows", 100.75), ("start_timestamp", "1000"), ("evaluation_count", True)],
)
def test_model_readiness_rejects_noninteger_terminal_evidence_even_with_matching_digest(
    field: str, value: object
) -> None:
    model = _model()
    terminal = model.selection_risk["terminal_holdout"]
    terminal[field] = value
    terminal["reservation"]["result_fingerprint"] = terminal_result_fingerprint(terminal)

    report = build_model_readiness_report(model)

    assert not report.allowed
    assert "terminal=False" in report.checks[0].detail


@pytest.mark.parametrize("count", [False, "0", 0.75, None])
def test_model_readiness_requires_an_explicit_integer_liquidation_count(count: object) -> None:
    model = _model()
    terminal = model.selection_risk["terminal_holdout"]
    result = terminal["result"]
    if count is None:
        del result["liquidation_events"]
    else:
        result["liquidation_events"] = count
    terminal["reservation"]["result_fingerprint"] = terminal_result_fingerprint(terminal)

    report = build_model_readiness_report(model)

    assert not report.allowed
    assert "terminal=False" in report.checks[0].detail


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("score", "inf"),
        ("realized_pnl", "inf"),
        ("realized_pnl", True),
        ("score", 10**400),
        ("result", None),
    ],
)
def test_model_readiness_requires_finite_terminal_economics(field: str, value: object) -> None:
    model = _model()
    terminal = model.selection_risk["terminal_holdout"]
    target = terminal["result"] if field == "realized_pnl" else terminal
    target[field] = value
    terminal["reservation"]["result_fingerprint"] = terminal_result_fingerprint(terminal)

    report = build_model_readiness_report(model)

    assert not report.allowed
    assert "terminal=False" in report.checks[0].detail


def test_model_readiness_blocks_missing_or_failed_execution_validation() -> None:
    missing = _model()
    missing.execution_validation = {}
    report = build_model_readiness_report(missing)
    assert report.allowed is False
    assert any(check.label == "execution validation" and check.status == "block" for check in report.checks)

    failed = _model()
    failed.execution_validation = {
        "passed": True,
        "symbol": "BTCUSDC",
        "walk_forward_gate": {
            "passed": True,
            "reason": None,
            "fold_count": 3,
            "accepted_folds": 3,
            "worst_score": 0.08,
            "worst_realized_pnl": 1.2,
            "worst_max_drawdown": 0.025,
        },
        "stress": {"accepted": True},
        "temporal_robustness": {"accepted": False},
        "portfolio": {"accepted": True},
    }
    with pytest.raises(ModelPromotionError, match="execution validation"):
        assert_model_promoted(failed)

    failed_portfolio = _model()
    failed_portfolio.execution_validation = {
        "passed": True,
        "symbol": "BTCUSDC",
        "walk_forward_gate": {
            "passed": True,
            "reason": None,
            "fold_count": 3,
            "accepted_folds": 3,
            "worst_score": 0.08,
            "worst_realized_pnl": 1.2,
            "worst_max_drawdown": 0.025,
        },
        "stress": {"accepted": True},
        "temporal_robustness": {"accepted": True},
        "portfolio": {"accepted": False},
    }
    report = build_model_readiness_report(failed_portfolio)
    assert any("portfolio=False" in check.detail for check in report.checks if check.label == "execution validation")


def test_model_readiness_blocks_missing_or_skipped_walk_forward_validation() -> None:
    missing = _model()
    del missing.execution_validation["walk_forward_gate"]
    report = build_model_readiness_report(missing)
    assert report.allowed is False
    assert any("walk_forward=False" in check.detail for check in report.checks)

    skipped = _model()
    skipped.execution_validation["walk_forward_gate"] = {
        "passed": True,
        "reason": "insufficient_rows_for_purged_walk_forward",
        "fold_count": 0,
        "accepted_folds": 0,
        "worst_score": None,
        "worst_realized_pnl": None,
    }
    with pytest.raises(ModelPromotionError, match="walk_forward=False"):
        assert_model_promoted(skipped)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("worst_score", "inf"),
        ("worst_realized_pnl", "inf"),
        ("fold_count", 3.75),
        ("accepted_folds", "3"),
        ("worst_max_drawdown", None),
    ],
)
def test_model_readiness_rejects_malformed_walk_forward_evidence(
    field: str, value: object
) -> None:
    model = _model()
    model.execution_validation["walk_forward_gate"][field] = value

    with pytest.raises(ModelPromotionError, match="walk_forward=False"):
        assert_model_promoted(model)


def _retained_fold_result(**changes: object) -> dict[str, object]:
    return {
        "realized_pnl": 1.2,
        "max_drawdown": 0.025,
        "stopped_by_drawdown": False,
        **changes,
    }


@pytest.mark.parametrize(
    ("fold_change", "allowed"),
    [
        ({}, True),
        ({"accepted": False}, False),
        ({"index": 1}, False),
        ({"test_start": 80}, False),
        ({"test_start": "82"}, False),
        ({"train_rows": 79}, False),
        ({"result": None}, False),
        ({"result": _retained_fold_result(stopped_by_drawdown=True)}, False),
        ({"result": _retained_fold_result(liquidation_events=1, stopped_by_liquidation=True)}, False),
        ({"result": _retained_fold_result(max_drawdown="0.025")}, False),
        ({"result": _retained_fold_result(realized_pnl=0.9)}, False),
    ],
)
def test_model_readiness_reconciles_walk_forward_fold_details(
    fold_change: dict[str, object], allowed: bool
) -> None:
    model = _model()
    report = model.execution_validation["walk_forward_gate"]
    folds: list[dict[str, object]] = [
        {
            "index": index,
            "accepted": True,
            "score": 0.08,
            "train_start": 30 * index,
            "train_end": 30 * index + 80,
            "test_start": 30 * index + 82,
            "test_end": 30 * index + 122,
            "purge_gap": 2,
            "train_rows": 80,
            "test_rows": 40,
            "result": _retained_fold_result(),
        }
        for index in range(3)
    ]
    folds[0].update(fold_change)
    report["folds"] = folds

    readiness = build_model_readiness_report(model)

    assert readiness.allowed is allowed
    assert any(
        check.label == "execution validation"
        and check.status == ("ok" if allowed else "block")
        for check in readiness.checks
    )


def test_model_readiness_blocks_legacy_and_observe_only_meta_policies() -> None:
    legacy = _model()
    legacy.meta_label_policy["evidence_schema_version"] = (
        "meta-label-after-cost-v2"
    )
    legacy_report = build_model_readiness_report(legacy)
    assert any(
        check.label == "meta-label policy" and check.status == "block"
        for check in legacy_report.checks
    )

    observe_only = _model()
    observe_only.meta_label_policy = {
        "enabled": False,
        "mode": "observe_only",
        "reason": "take_bootstrap_lower_not_positive",
    }
    observe_report = build_model_readiness_report(observe_only)
    assert any(
        check.label == "meta-label policy"
        and check.status == "block"
        and "bootstrap" in check.detail
        for check in observe_report.checks
    )


def test_model_readiness_reports_quality_warning_variants() -> None:
    unavailable = _model()
    unavailable.quality_warnings = ["meta_label_policy_unavailable"]
    report = build_model_readiness_report(unavailable)
    assert any(check.label == "model quality warnings" and "unavailable" in check.detail for check in report.checks)

    generic = _model()
    generic.quality_warnings = ["calibration_sparse"]
    report = build_model_readiness_report(generic)
    assert any(check.label == "model quality warnings" and "calibration_sparse" in check.detail for check in report.checks)


def test_model_readiness_blocks_financially_unsound_artifact() -> None:
    bad = _model()
    bad.weights = [0.0, 1.0]
    bad.learning_rate = 2.0

    report = build_model_readiness_report(bad)

    assert report.allowed is False
    assert any(check.label.startswith("financial sanity") for check in report.checks)


def test_model_readiness_blocks_promoted_bad_probability_calibration() -> None:
    bad = _model()
    bad.probability_log_loss_after = 0.90
    bad.probability_brier_after = 0.42
    bad.probability_ece_after = 0.24

    report = build_model_readiness_report(bad)

    assert report.allowed is False
    assert any(
        check.label == "financial sanity: probability Brier score" and check.status == "block"
        for check in report.checks
    )
    with pytest.raises(ModelPromotionError, match="probability Brier score"):
        assert_model_promoted(bad)
