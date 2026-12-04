from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math

import pytest

from simple_ai_trading.financial_sanity import (
    FinancialSanityReport,
    build_backtest_financial_sanity_report,
    build_model_financial_sanity_report,
    build_model_lab_financial_sanity_report,
)
from simple_ai_trading.backtest import BacktestResult
from simple_ai_trading.model import TrainedModel
from simple_ai_trading.terminal_holdout_ledger import terminal_result_fingerprint


def _backtest_result(**overrides) -> BacktestResult:
    payload = dict(
        starting_cash=1000.0,
        ending_cash=1005.0,
        realized_pnl=5.0,
        win_rate=0.5,
        trades=2,
        max_drawdown=0.02,
        closed_trades=2,
        gross_exposure=500.0,
        total_fees=3.0,
        stopped_by_drawdown=False,
        max_exposure=500.0,
        trades_per_day_cap_hit=0,
        buy_hold_pnl=2.0,
        edge_vs_buy_hold=3.0,
        gross_profit=10.0,
        gross_loss=5.0,
        profit_factor=2.0,
        expectancy=2.5,
        average_trade_return=0.0025,
        trade_return_stdev=math.sqrt(0.0001125),
        max_consecutive_losses=1,
        trade_pnls=(10.0, -5.0),
        trade_returns=(0.01, -0.005),
        trade_log=(
            {
                "opened_at": 1000,
                "closed_at": 2000,
                "side": 1,
                "gross_notional": 500.0,
                "entry_price": 100.0,
                "exit_mark_price": 102.4,
                "realized_pnl": 12.0,
                "net_pnl": 10.0,
                "return_pct": 0.01,
                "entry_fee": 1.0,
                "exit_fee": 1.0,
                "exit_reason": "take_profit_close",
            },
            {
                "opened_at": 3000,
                "closed_at": 4000,
                "side": -1,
                "gross_notional": 500.0,
                "entry_price": 100.0,
                "exit_mark_price": 100.8,
                "realized_pnl": -4.0,
                "net_pnl": -5.0,
                "return_pct": -0.005,
                "entry_fee": 0.5,
                "exit_fee": 0.5,
                "exit_reason": "stop_loss_close",
            },
        ),
    )
    payload.update(overrides)
    return BacktestResult(**payload)


def _report_has_check(
    report: FinancialSanityReport,
    *,
    path: str,
    status: str,
) -> bool:
    return any(check.path == path and check.status == status for check in report.checks)


def test_backtest_financial_sanity_accepts_consistent_accounting() -> None:
    report = build_backtest_financial_sanity_report(_backtest_result())

    assert report.allowed is True
    assert report.block_count == 0
    assert any(
        check.label == "backtest cash identity" and check.status == "ok"
        for check in report.checks
    )
    assert any(
        check.label == "win rate identity" and check.status == "ok"
        for check in report.checks
    )


def test_backtest_financial_sanity_blocks_inconsistent_accounting() -> None:
    bad_trade_log = (
        {
            "realized_pnl": 12.0,
            "net_pnl": 9.0,
            "entry_fee": 1.0,
            "exit_fee": 1.0,
            "exit_reason": "",
        },
    )
    report = build_backtest_financial_sanity_report(
        _backtest_result(
            ending_cash=1007.0,
            win_rate=1.0,
            total_fees=0.0,
            trade_log=bad_trade_log,
            trade_pnls=(10.0,),
            trade_returns=(0.01,),
        )
    )

    labels = {check.label for check in report.checks if check.status == "block"}
    assert report.allowed is False
    assert "backtest cash identity" in labels
    assert "trade log length" in labels
    assert "trade exit reason" in labels
    assert "trade net PnL identity" in labels
    assert "fee identity" in labels


def test_backtest_financial_sanity_blocks_liquidation_evidence() -> None:
    result = _backtest_result(
        ending_cash=995.0,
        realized_pnl=-5.0,
        win_rate=0.0,
        trades=1,
        closed_trades=1,
        total_fees=1.0,
        buy_hold_pnl=-1.0,
        edge_vs_buy_hold=-4.0,
        stopped_by_liquidation=True,
        liquidation_events=1,
        liquidation_loss=20.0,
        gross_profit=0.0,
        gross_loss=5.0,
        profit_factor=0.0,
        expectancy=-5.0,
        average_trade_return=-0.005,
        trade_return_stdev=0.0,
        max_consecutive_losses=1,
        trade_pnls=(-5.0,),
        trade_returns=(-0.005,),
        trade_log=(
            {
                "opened_at": 1000,
                "closed_at": 2000,
                "side": 1,
                "gross_notional": 500.0,
                "entry_price": 100.0,
                "exit_mark_price": 99.0,
                "realized_pnl": -4.0,
                "net_pnl": -5.0,
                "return_pct": -0.005,
                "entry_fee": 0.5,
                "exit_fee": 0.5,
                "exit_reason": "liquidation",
            },
        ),
    )
    report = build_backtest_financial_sanity_report(result)

    assert report.allowed is False
    blocked = {
        (check.label, check.path) for check in report.checks if check.status == "block"
    }
    assert ("liquidation evidence", "stopped_by_liquidation") in blocked
    assert ("liquidation evidence", "liquidation_events") in blocked
    assert ("liquidation evidence", "liquidation_loss") in blocked
    assert ("liquidation evidence", "trade_log[0].exit_reason") in blocked
    assert not any(
        check.label == "backtest cash identity" and check.status == "block"
        for check in report.checks
    )
    assert not any(
        check.label == "trade PnL identity" and check.status == "block"
        for check in report.checks
    )

    accounting_only = build_backtest_financial_sanity_report(
        result, reject_liquidation=False
    )
    assert accounting_only.allowed is True
    assert any(
        check.label == "liquidation evidence" and check.status == "warn"
        for check in accounting_only.checks
    )


def test_backtest_financial_sanity_blocks_inconsistent_liquidation_counters() -> None:
    bad_events = build_backtest_financial_sanity_report(
        _backtest_result(liquidation_events=-1)
    )
    bad_loss = build_backtest_financial_sanity_report(
        _backtest_result(liquidation_loss=-1.0)
    )

    assert bad_events.allowed is False
    assert any(
        check.label == "liquidation events" and check.status == "block"
        for check in bad_events.checks
    )
    assert bad_loss.allowed is False
    assert any(
        check.label == "liquidation loss" and check.status == "block"
        for check in bad_loss.checks
    )


def test_backtest_financial_sanity_blocks_path_metric_drift() -> None:
    report = build_backtest_financial_sanity_report(
        _backtest_result(
            gross_profit=999.0,
            gross_loss=0.0,
            profit_factor=999.0,
            expectancy=999.0,
            average_trade_return=999.0,
            trade_return_stdev=999.0,
            max_consecutive_losses=0,
        )
    )

    labels = {check.label for check in report.checks if check.status == "block"}
    assert "gross profit identity" in labels
    assert "gross loss identity" in labels
    assert "profit factor identity" in labels
    assert "expectancy identity" in labels
    assert "average return identity" in labels
    assert "return stdev identity" in labels
    assert "loss streak identity" in labels


def test_backtest_financial_sanity_blocks_equity_curve_drift() -> None:
    report = build_backtest_financial_sanity_report(
        _backtest_result(
            max_drawdown=0.02,
            equity_curve=(
                {
                    "timestamp": 1000,
                    "equity": 1000.0,
                    "drawdown": 0.0,
                    "position_side": 0,
                },
                {
                    "timestamp": 2000,
                    "equity": 1010.0,
                    "drawdown": 0.0,
                    "position_side": 0,
                },
                {
                    "timestamp": 3000,
                    "equity": 1005.0,
                    "drawdown": 0.01,
                    "position_side": 0,
                },
            ),
        )
    )

    labels = {check.label for check in report.checks if check.status == "block"}
    assert "equity curve drawdown identity" in labels
    assert "max drawdown identity" in labels


def test_backtest_financial_sanity_blocks_trade_level_math_omissions() -> None:
    report = build_backtest_financial_sanity_report(
        _backtest_result(
            trade_log=(
                {
                    "realized_pnl": 12.0,
                    "net_pnl": 10.0,
                    "entry_fee": 1.0,
                    "exit_fee": 1.0,
                    "exit_reason": "take_profit_close",
                },
                {
                    "realized_pnl": -4.0,
                    "net_pnl": -5.0,
                    "entry_fee": 0.5,
                    "exit_fee": 0.5,
                    "exit_reason": "stop_loss_close",
                },
            ),
        )
    )

    labels = {check.label for check in report.checks if check.status == "block"}
    assert "trade timestamp" in labels
    assert "trade side" in labels
    assert "trade notional/price" in labels
    assert "trade return" in labels


def test_backtest_financial_sanity_blocks_malformed_optional_evidence() -> None:
    malformed_entries = build_backtest_financial_sanity_report(
        _backtest_result(
            liquidation_events=None,
            liquidation_loss=None,
            trade_pnls=None,
            trade_returns=None,
            trade_log=("not-a-trade",),
            equity_curve=(
                "not-an-equity-point",
                {
                    "timestamp": None,
                    "equity": 1000.0,
                    "drawdown": 0.0,
                    "position_side": 0,
                },
            ),
        )
    )
    malformed_curve = build_backtest_financial_sanity_report(
        _backtest_result(equity_curve="not-an-equity-curve")
    )

    blocked_paths = {
        check.path for check in malformed_entries.checks if check.status == "block"
    }
    assert malformed_entries.allowed is False
    assert "liquidation_events" in blocked_paths
    assert "liquidation_loss" in blocked_paths
    assert "trade_log[0]" in blocked_paths
    assert "equity_curve[0]" in blocked_paths
    assert "equity_curve[1]" in blocked_paths
    assert malformed_curve.allowed is False
    assert any(
        check.path == "equity_curve" and check.status == "block"
        for check in malformed_curve.checks
    )


def test_backtest_financial_sanity_skips_fee_identity_without_total_fee_evidence() -> (
    None
):
    report = build_backtest_financial_sanity_report(_backtest_result(total_fees=None))

    assert report.allowed is False
    assert not any(check.label == "fee identity" for check in report.checks)


def test_model_financial_sanity_blocks_malformed_parameters() -> None:
    model = TrainedModel(
        weights=[0.0, float("inf")],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        learning_rate=2.0,
        probability_temperature=0.0,
    )

    report = build_model_financial_sanity_report(model)

    assert report.allowed is False
    assert report.block_count >= 3
    assert any(
        check.path == "weights" and check.status == "block" for check in report.checks
    )
    assert any(
        check.path == "learning_rate" and check.status == "block"
        for check in report.checks
    )


def test_model_financial_sanity_gates_promoted_probability_calibration() -> None:
    good = TrainedModel(
        weights=[0.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        selection_risk={"passed": True},
        execution_validation={"passed": True},
        probability_calibration_size=128,
        probability_log_loss_before=0.62,
        probability_log_loss_after=0.58,
        probability_brier_before=0.24,
        probability_brier_after=0.22,
        probability_ece_before=0.10,
        probability_ece_after=0.08,
    )
    missing = TrainedModel(
        weights=[0.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        selection_risk={"passed": True},
        execution_validation={"passed": True},
    )
    bad = TrainedModel(
        weights=[0.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        selection_risk={"passed": True},
        execution_validation={"passed": True},
        probability_calibration_size=64,
        probability_log_loss_before=0.61,
        probability_log_loss_after=0.90,
        probability_brier_before=0.22,
        probability_brier_after=0.42,
        probability_ece_before=0.09,
        probability_ece_after=0.24,
    )

    good_report = build_model_financial_sanity_report(good)
    missing_report = build_model_financial_sanity_report(missing)
    bad_report = build_model_financial_sanity_report(bad)
    worse_ece_report = build_model_financial_sanity_report(
        replace(good, probability_ece_before=0.08, probability_ece_after=0.12)
    )
    failed_coverage_report = build_model_financial_sanity_report(
        replace(
            good,
            execution_validation={
                "passed": True,
                "data_coverage": {"integrity_status": "fail"},
            },
        )
    )

    assert good_report.allowed is True
    assert _report_has_check(
        good_report,
        path="probability_brier_after",
        status="ok",
    )
    assert missing_report.allowed is False
    assert _report_has_check(
        missing_report,
        path="probability_brier_after",
        status="block",
    )
    assert _report_has_check(
        missing_report,
        path="probability_ece_after",
        status="block",
    )
    assert bad_report.allowed is False
    assert _report_has_check(
        bad_report,
        path="probability_brier_after",
        status="block",
    )
    assert _report_has_check(
        bad_report,
        path="probability_ece_after",
        status="block",
    )
    assert _report_has_check(
        bad_report,
        path="probability_log_loss_after",
        status="block",
    )
    assert worse_ece_report.allowed is False
    assert any(
        check.detail == "calibration increased expected calibration error"
        for check in worse_ece_report.checks
    )
    assert failed_coverage_report.allowed is False
    assert _report_has_check(
        failed_coverage_report,
        path="execution_validation.data_coverage",
        status="block",
    )


def _model_lab_payload_with_symbols(
    symbols: list[str] | None = None,
) -> dict[str, object]:
    accepted_symbols = list(symbols or ["AAAUSDC", "BBBUSDC"])
    outcomes = [
        {
            "symbol": symbol,
            "accepted": True,
            "rows": 500,
            "objective_scores": {"regular": 0.15},
            "walk_forward_gate": {"regular": _accepted_walk_forward_gate()},
            "selection_risk": {"regular": _accepted_selection_risk()},
            "data_coverage": _accepted_data_coverage(symbol),
            "stress_validation": _accepted_stress_validation(),
            "robustness_validation": _accepted_robustness_validation(),
        }
        for symbol in accepted_symbols
    ]
    return {
        "accepted_symbols": accepted_symbols,
        "portfolio_risk": {
            "accepted": True,
            "accepted_symbols": accepted_symbols,
            "effective_symbol_count": float(len(accepted_symbols)),
            "correlation_adjusted_effective_symbol_count": max(
                1.0, float(len(accepted_symbols)) - 0.25
            ),
            "portfolio_cvar_95": 0.01,
            "portfolio_max_drawdown": 0.02,
            "deployed_weight": min(1.0, 0.20 * len(accepted_symbols)),
            "max_pairwise_correlation": 0.10,
            "max_cluster_weight": 0.40,
        },
        "outcomes": outcomes,
    }


def _accepted_walk_forward_gate() -> dict[str, object]:
    return {
        "passed": True,
        "reason": None,
        "fold_count": 3,
        "accepted_folds": 3,
        "worst_score": 0.08,
        "worst_realized_pnl": 1.25,
        "worst_max_drawdown": 0.025,
        "folds": [
            {"index": 0, "accepted": True, "score": 0.11},
            {"index": 1, "accepted": True, "score": 0.08},
            {"index": 2, "accepted": True, "score": 0.10},
        ],
    }


def _accepted_data_coverage(symbol: str = "BTCUSDT") -> dict[str, object]:
    return {
        "symbol": symbol,
        "market_type": "spot",
        "interval": "1m",
        "source_scope": "binance_full_history",
        "expected_interval_ms": 60_000,
        "integrity_status": "ok",
        "integrity_warnings": [],
        "truth_basis": [
            "prices_from_timestamped_closed_candles",
            "coverage_measured_from_candle_close_time",
            "execution_results_are_simulated_not_exchange_fills",
        ],
        "full_history_requested": True,
        "full_available_history_used": True,
        "candles_available": 70080,
        "candles_used": 70080,
        "rows_used": 500,
        "available_start_utc": "2024-01-01T00:00:00Z",
        "available_end_utc": "2024-02-18T16:00:00Z",
        "used_start_utc": "2024-01-01T00:00:00Z",
        "used_end_utc": "2024-02-18T16:00:00Z",
        "used_duration_days": 48.67,
        "used_duration_years": 0.13,
        "gap_count": 0,
        "largest_gap_ms": 60_000,
        "largest_gap_intervals": 1.0,
        "coverage_ratio": 1.0,
        "notes": [],
    }


def _accepted_selection_risk() -> dict[str, object]:
    payload: dict[str, object] = {
        "objective": "regular",
        "passed": True,
        "reason": None,
        "reasons": [],
        "effective_trials": 24,
        "finite_candidate_scores": 12,
        "selected_score": 0.15,
        "trial_penalty": 0.04,
        "deflated_score": 0.11,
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
                "symbol": "BTCUSDT",
                "market_type": "futures",
                "objective": "regular",
                "first_timestamp": 1_000,
                "last_timestamp": 2_000,
                "rows": 100,
                "dataset_fingerprint": "a" * 64,
                "model_fingerprint": "b" * 64,
                "result_fingerprint": "c" * 64,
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
        "overfit_diagnostics": {
            "status": "skipped",
            "reason": "requires_selection_and_validation_scores",
            "passed": True,
        },
    }
    terminal = payload["terminal_holdout"]
    assert isinstance(terminal, dict)
    reservation = terminal["reservation"]
    assert isinstance(reservation, dict)
    reservation["result_fingerprint"] = terminal_result_fingerprint(terminal)
    return payload


def _accepted_stress_validation() -> dict[str, object]:
    return {
        "accepted": True,
        "objective_count": 1,
        "accepted_objectives": 1,
        "scenario_count": 4,
        "worst_realized_pnl": 2.0,
        "worst_max_drawdown": 0.01,
    }


def _accepted_robustness_validation() -> dict[str, object]:
    return {
        "accepted": True,
        "objective_count": 1,
        "accepted_objectives": 1,
        "window_count": 5,
        "accepted_windows": 5,
        "accepted_window_rate": 1.0,
        "worst_realized_pnl": 1.0,
        "worst_max_drawdown": 0.02,
        "statistical_edge_accepted": True,
        "worst_sign_test_p_value": 0.03125,
        "worst_bootstrap_lower_mean_return": 0.002,
    }


def _accepted_ai_uplift() -> dict[str, object]:
    baseline = {
        "realized_pnl": 10.0,
        "roi_pct": 0.10,
        "max_drawdown": 0.04,
        "expectancy": 0.50,
        "profit_factor": 1.45,
        "closed_trades": 12,
        "win_rate": 0.58,
        "liquidation_events": 0,
        "max_consecutive_losses": 2,
        "downside_return_risk_ratio": 1.20,
    }
    ai = {
        "realized_pnl": 13.0,
        "roi_pct": 0.13,
        "max_drawdown": 0.035,
        "expectancy": 0.70,
        "profit_factor": 1.70,
        "closed_trades": 13,
        "win_rate": 0.62,
        "liquidation_events": 0,
        "max_consecutive_losses": 1,
        "downside_return_risk_ratio": 1.45,
    }
    deltas = {key: float(ai[key]) - float(baseline[key]) for key in baseline}
    metric_sources = {key: key for key in baseline}
    paired_samples_sha256 = "e" * 64
    first_period_ms = 1_700_000_000_000
    period_duration_ms = 3 * 86_400_000
    return {
        "schema_version": "ai-uplift-v5",
        "accepted": True,
        "advisory_only": False,
        "trading_authority": False,
        "profitability_claim": False,
        "model_name": "qwen2.5:7b",
        "model_parameters_b": 7.0,
        "evidence_binding": {
            "accepted": True,
            "reasons": [],
            "dataset_fingerprint": "d" * 64,
            "baseline_evidence_sha256": "b" * 64,
            "ai_evidence_sha256": "a" * 64,
            "model_artifact_sha256": "c" * 64,
            "paired_samples_sha256": paired_samples_sha256,
            "baseline_metric_sources": metric_sources,
            "ai_metric_sources": metric_sources.copy(),
        },
        "baseline": baseline,
        "ai": ai,
        "deltas": deltas,
        "statistical_evidence": {
            "accepted": True,
            "reasons": [],
            "evidence_unit": "matched_fixed_period_return_delta",
            "scope": "BTCUSDT",
            "sample_count": 30,
            "effective_sample_count": 30,
            "min_effective_sample_count": 30,
            "positive_delta_count": 30,
            "negative_delta_count": 0,
            "tie_count": 0,
            "positive_delta_rate": 1.0,
            "min_positive_delta_rate": 0.55,
            "sign_test_p_value": 2**-30,
            "max_sign_test_p_value": 0.05,
            "mean_delta": 0.0025,
            "median_delta": 0.002,
            "min_mean_sample_delta": 0.0,
            "paired_sample_length_mismatch": False,
            "period_duration_ms": period_duration_ms,
            "first_period_start_ms": first_period_ms,
            "last_period_end_ms": first_period_ms + 30 * period_duration_ms,
            "paired_samples_sha256": paired_samples_sha256,
            "block_bootstrap_samples": 2_000,
            "block_bootstrap_confidence": 0.95,
            "block_length": 5,
            "mean_delta_ci_lower": 0.001,
            "mean_delta_ci_upper": 0.004,
            "positive_mean_probability": 1.0,
            "min_bootstrap_mean_delta_lower": 0.0,
            "evaluation_span_ms": 30 * period_duration_ms,
            "min_evaluation_span_ms": 90 * 86_400_000,
        },
        "reasons": [],
        "policy": {
            "min_model_parameters_b": 2.0,
            "min_ai_closed_trades": 5,
            "min_paired_samples": 30,
            "min_positive_delta_rate": 0.55,
            "max_sign_test_p_value": 0.05,
            "min_pnl_delta": 0.0,
            "min_roi_delta": 0.0,
            "min_expectancy_delta": 0.0,
            "max_drawdown_delta": 0.0,
            "min_mean_sample_delta": 0.0,
            "block_bootstrap_samples": 2_000,
            "block_bootstrap_confidence": 0.95,
            "min_bootstrap_mean_delta_lower": 0.0,
            "min_evaluation_span_days": 90,
        },
    }


def test_model_lab_financial_sanity_accepts_consistent_portfolio_symbol_evidence() -> (
    None
):
    report = build_model_lab_financial_sanity_report(_model_lab_payload_with_symbols())

    assert report.allowed is True
    assert all(check.status != "block" for check in report.checks)


def test_model_lab_financial_sanity_blocks_missing_data_coverage_evidence() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    del payload["outcomes"][0]["data_coverage"]  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "data coverage" and check.path.endswith(".data_coverage")
        for check in report.checks
        if check.status == "block"
    )


def test_model_lab_financial_sanity_blocks_unproven_data_source_scope() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    coverage = _accepted_data_coverage("BTCUSDT")
    coverage["source_scope"] = "synthetic_fixture"
    payload["outcomes"][0]["data_coverage"] = coverage  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "data source" and check.path.endswith(".source_scope")
        for check in report.checks
        if check.status == "block"
    )


def test_model_lab_financial_sanity_blocks_missing_truth_basis() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    coverage = _accepted_data_coverage("BTCUSDT")
    coverage["truth_basis"] = ["prices_from_timestamped_closed_candles"]
    payload["outcomes"][0]["data_coverage"] = coverage  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "data truth basis" and check.path.endswith(".truth_basis")
        for check in report.checks
        if check.status == "block"
    )


def test_model_lab_financial_sanity_blocks_nonpositive_data_row_counts() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    coverage = _accepted_data_coverage("BTCUSDT")
    coverage["candles_used"] = 0
    coverage["rows_used"] = 0
    payload["outcomes"][0]["data_coverage"] = coverage  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    blocked_paths = {check.path for check in report.checks if check.status == "block"}
    assert "outcomes[0].data_coverage.candles_used" in blocked_paths
    assert "outcomes[0].data_coverage.rows_used" in blocked_paths


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("source_scope", ["binance_full_history"]),
        ("candles_used", 70080.25),
        ("candles_used", "70080"),
        ("rows_used", True),
        ("rows_used", 500.0),
        ("coverage_ratio", "1.0"),
        ("coverage_ratio", True),
        ("gap_count", "0"),
        ("gap_count", False),
    ],
)
def test_model_lab_financial_sanity_blocks_malformed_data_coverage(
    field: str, invalid: object
) -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    coverage = _accepted_data_coverage()
    coverage[field] = invalid
    payload["outcomes"][0]["data_coverage"] = coverage  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert not report.allowed
    assert any(
        check.status == "block" and check.path == f"outcomes[0].data_coverage.{field}"
        for check in report.checks
    )


def test_model_lab_financial_sanity_preserves_exact_coverage_count() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    coverage = _accepted_data_coverage()
    coverage["candles_used"] = 2**53 + 1
    payload["outcomes"][0]["data_coverage"] = coverage  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    count = next(
        check
        for check in report.checks
        if check.path == "outcomes[0].data_coverage.candles_used"
    )
    assert count.status == "ok"
    assert count.metric == 2**53 + 1


def test_model_lab_financial_sanity_blocks_missing_selection_risk_evidence() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    del payload["outcomes"][0]["selection_risk"]  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "selection risk" and check.path.endswith(".selection_risk")
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_missing_walk_forward_evidence() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    del payload["outcomes"][0]["walk_forward_gate"]  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "purged walk-forward"
        and check.path.endswith(".walk_forward_gate")
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_skipped_walk_forward_evidence() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    payload["outcomes"][0]["walk_forward_gate"] = {  # type: ignore[index]
        "regular": {
            "passed": True,
            "reason": "insufficient_rows_for_purged_walk_forward",
            "fold_count": 0,
            "accepted_folds": 0,
            "worst_score": None,
            "worst_realized_pnl": None,
            "worst_max_drawdown": None,
            "folds": [],
        }
    }

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    blocked_paths = {check.path for check in report.checks if check.status == "block"}
    assert "outcomes[0].walk_forward_gate.regular.reason" in blocked_paths
    assert "outcomes[0].walk_forward_gate.regular.fold_count" in blocked_paths
    assert "outcomes[0].walk_forward_gate.regular.folds" not in blocked_paths


def test_model_lab_financial_sanity_blocks_failed_walk_forward_fold_counts() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    gate = _accepted_walk_forward_gate()
    gate["passed"] = False
    gate["reason"] = "purged_walk_forward_fold_failed"
    gate["accepted_folds"] = 2
    gate["worst_realized_pnl"] = -1.0
    payload["outcomes"][0]["walk_forward_gate"] = {"regular": gate}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    blocked_paths = {check.path for check in report.checks if check.status == "block"}
    assert "outcomes[0].walk_forward_gate.regular.passed" in blocked_paths
    assert "outcomes[0].walk_forward_gate.regular.accepted_folds" in blocked_paths
    assert "outcomes[0].walk_forward_gate.regular.worst_realized_pnl" in blocked_paths


@pytest.mark.parametrize(
    ("field", "value"),
    [("fold_count", "3"), ("worst_score", True), ("worst_max_drawdown", "0.025")],
)
def test_model_lab_financial_sanity_rejects_coerced_walk_forward_evidence(
    field: str, value: object
) -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    gate = _accepted_walk_forward_gate()
    gate[field] = value
    payload["outcomes"][0]["walk_forward_gate"] = {"regular": gate}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert not report.allowed
    assert any(
        check.status == "block" and check.path == f"outcomes[0].walk_forward_gate.regular.{field}"
        for check in report.checks
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [("folds", []), ("folds", "unavailable"), ("worst_score", 0.09)],
)
def test_model_lab_financial_sanity_blocks_inconsistent_walk_forward_folds(
    field: str, value: object
) -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    gate = _accepted_walk_forward_gate()
    gate[field] = value
    payload["outcomes"][0]["walk_forward_gate"] = {"regular": gate}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert not report.allowed
    assert any(
        check.status == "block" and check.path == "outcomes[0].walk_forward_gate.regular.folds"
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_failed_selection_risk_evidence() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    risk["passed"] = False
    risk["reason"] = "selection_risk_deflated_score<=0"
    risk["reasons"] = ["selection_risk_deflated_score<=0"]
    risk["deflated_score"] = -0.01
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "selection risk" and check.path.endswith(".deflated_score")
        for check in report.checks
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("deflated_score", True),
        ("deflated_score", 0.16),
        ("effective_trials", 1.75),
        ("selected_score", None),
        ("reasons", "overfit"),
    ],
)
def test_model_lab_financial_sanity_blocks_invalid_selection_risk_summary(
    field: str, value: object
) -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    risk[field] = value
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert not report.allowed
    assert any(
        check.status == "block"
        and check.path == f"outcomes[0].selection_risk.regular.{field}"
        for check in report.checks
    )


def test_model_lab_financial_sanity_preserves_exact_large_selection_trial_count() -> (
    None
):
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    trials = 2**53 + 1
    risk["effective_trials"] = trials
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)
    count_check = next(
        check
        for check in report.checks
        if check.path == "outcomes[0].selection_risk.regular.effective_trials"
    )

    assert report.allowed
    assert count_check.metric == trials


@pytest.mark.parametrize(
    ("field", "value", "blocked_field"),
    [
        ("finite_candidate_scores", 25, "finite_candidate_scores"),
        ("finite_candidate_scores", 1.5, "finite_candidate_scores"),
        ("trial_penalty", -0.04, "trial_penalty"),
        ("trial_penalty", "0.04", "trial_penalty"),
        ("development_selected_score", 0.15, "selected_score"),
    ],
)
def test_model_lab_financial_sanity_rejects_inconsistent_selection_details(
    field: str, value: object, blocked_field: str
) -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    risk[field] = value
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert not report.allowed
    assert any(
        check.status == "block"
        and check.path == f"outcomes[0].selection_risk.regular.{blocked_field}"
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_missing_terminal_holdout() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    del risk["terminal_holdout"]
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "sealed terminal holdout" and check.status == "block"
        for check in report.checks
    )


@pytest.mark.parametrize(
    ("first", "stored_first", "allowed"),
    [(1_000.25, 1_000, False), (2**53 + 1, 2**53 + 1, True)],
)
def test_model_lab_financial_sanity_compares_exact_terminal_bounds(
    first: int | float, stored_first: int, allowed: bool
) -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    terminal = risk["terminal_holdout"]
    assert isinstance(terminal, dict)
    last = stored_first + 1_000
    terminal.update(start_timestamp=first, end_timestamp=last)
    terminal["reservation"].update(
        first_timestamp=stored_first,
        last_timestamp=last,
        result_fingerprint=terminal_result_fingerprint(terminal),
    )
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is allowed
    assert any(
        check.label == "sealed terminal holdout"
        and check.status == ("ok" if allowed else "block")
        for check in report.checks
    )


@pytest.mark.parametrize("count", [False, "0", 0.75, None])
def test_model_lab_financial_sanity_rejects_invalid_terminal_liquidation_counts(
    count: object,
) -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    terminal = risk["terminal_holdout"]
    assert isinstance(terminal, dict)
    terminal["result"]["liquidation_events"] = count
    terminal["reservation"]["result_fingerprint"] = terminal_result_fingerprint(terminal)
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert not report.allowed
    assert any(
        check.label == "sealed terminal holdout" and check.status == "block"
        for check in report.checks
    )


@pytest.mark.parametrize(("field", "value"), [("score", True), ("realized_pnl", "1.25")])
def test_model_lab_financial_sanity_requires_numeric_terminal_economics(
    field: str, value: object
) -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    terminal = risk["terminal_holdout"]
    assert isinstance(terminal, dict)
    target = terminal if field == "score" else terminal["result"]
    target[field] = value
    terminal["reservation"]["result_fingerprint"] = terminal_result_fingerprint(terminal)
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert not report.allowed
    assert any(
        check.label == "sealed terminal holdout" and check.status == "block"
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_failed_selection_overfit_evidence() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    risk["overfit_diagnostics"] = {
        "status": "available",
        "passed": False,
        "probability_backtest_overfit": 0.75,
        "max_probability_backtest_overfit": 0.50,
    }
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "selection risk" and "PBO" in check.detail
        for check in report.checks
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("probability_backtest_overfit", -0.01),
        ("probability_backtest_overfit", "0.25"),
        ("probability_backtest_overfit", False),
        ("max_probability_backtest_overfit", 0.75),
        ("max_probability_backtest_overfit", 1.01),
        ("max_probability_backtest_overfit", "0.50"),
        ("reason", "selection_risk_pbo>0.50"),
    ],
)
def test_model_lab_financial_sanity_checks_selection_overfit_values(
    field: str, value: object
) -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    risk["overfit_diagnostics"] = {
        "status": "available",
        "passed": True,
        "probability_backtest_overfit": 0.25,
        "max_probability_backtest_overfit": 0.50,
        field: value,
    }
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert not report.allowed
    assert any(
        check.status == "block" and check.path.endswith(f".overfit_diagnostics.{field}")
        for check in report.checks
    )


def test_model_lab_financial_sanity_requires_selection_overfit_record() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    del risk["overfit_diagnostics"]
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert not report.allowed
    assert any(
        check.status == "block" and check.path.endswith(".overfit_diagnostics")
        for check in report.checks
    )


def test_model_lab_financial_sanity_reconciles_historical_overfit_ratio() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    risk = _accepted_selection_risk()
    diagnostic = {
        "status": "available",
        "method": "two_panel_cscv_proxy",
        "passed": True,
        "probability_backtest_overfit": 0.5,
        "max_probability_backtest_overfit": 0.5,
        "split_count": 2,
        "overfit_splits": 1,
    }
    risk["overfit_diagnostics"] = diagnostic
    payload["outcomes"][0]["selection_risk"] = {"regular": risk}  # type: ignore[index]
    assert build_model_lab_financial_sanity_report(payload).allowed

    diagnostic["overfit_splits"] = 2
    report = build_model_lab_financial_sanity_report(payload)

    assert not report.allowed
    assert any(
        check.status == "block"
        and check.path.endswith(".overfit_diagnostics.probability_backtest_overfit")
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_accepted_stress_without_scenarios() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    payload["outcomes"][0]["stress_validation"] = {  # type: ignore[index]
        "accepted": True,
        "worst_realized_pnl": 1.0,
        "worst_max_drawdown": 0.01,
    }

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "stress validation" and check.path.endswith(".scenario_count")
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_accepted_temporal_without_statistical_edge() -> (
    None
):
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    robustness = _accepted_robustness_validation()
    del robustness["statistical_edge_accepted"]
    payload["outcomes"][0]["robustness_validation"] = robustness  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "temporal robustness"
        and check.path.endswith(".statistical_edge_accepted")
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_inconsistent_temporal_window_counts() -> (
    None
):
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    robustness = _accepted_robustness_validation()
    robustness["accepted_windows"] = 6
    robustness["window_count"] = 5
    payload["outcomes"][0]["robustness_validation"] = robustness  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "temporal robustness" and "within window count" in check.detail
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_missing_portfolio_symbol_evidence() -> None:
    payload = _model_lab_payload_with_symbols()
    portfolio = payload["portfolio_risk"]
    assert isinstance(portfolio, dict)
    del portfolio["accepted_symbols"]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.path == "portfolio_risk.accepted_symbols" and check.status == "block"
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_mismatched_accepted_symbol_evidence() -> (
    None
):
    payload = _model_lab_payload_with_symbols()
    payload["portfolio_risk"]["accepted_symbols"] = ["AAAUSDC", "CCCUSDC"]  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "portfolio symbols"
        and "differ" in check.detail
        and check.status == "block"
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_duplicate_portfolio_symbols() -> None:
    payload = _model_lab_payload_with_symbols()
    payload["accepted_symbols"] = ["AAAUSDC", "AAAUSDC"]
    payload["portfolio_risk"]["accepted_symbols"] = ["AAAUSDC", "AAAUSDC"]  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "portfolio symbols"
        and "duplicate" in check.detail
        and check.status == "block"
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_accepted_portfolio_without_accepted_outcomes() -> (
    None
):
    payload = _model_lab_payload_with_symbols()
    payload["outcomes"] = []

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "accepted outcomes" and check.status == "block"
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_accepted_outcome_without_portfolio_risk() -> (
    None
):
    payload = _model_lab_payload_with_symbols()
    del payload["portfolio_risk"]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "portfolio risk"
        and check.path == "portfolio_risk"
        and check.status == "block"
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_accepted_outcome_with_failed_portfolio_risk() -> (
    None
):
    payload = _model_lab_payload_with_symbols()
    payload["portfolio_risk"]["accepted"] = False  # type: ignore[index]
    payload["portfolio_risk"]["reason"] = "cvar95>0.0100"  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "portfolio risk"
        and check.path == "portfolio_risk.accepted"
        and check.status == "block"
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_top_level_symbols_without_accepted_outcomes() -> (
    None
):
    payload = _model_lab_payload_with_symbols()
    payload["portfolio_risk"]["accepted"] = False  # type: ignore[index]
    payload["outcomes"] = []

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "accepted symbols"
        and "no accepted outcome" in check.detail
        and check.status == "block"
        for check in report.checks
    )


def test_model_lab_financial_sanity_accepts_complete_ai_uplift_contract() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    payload["outcomes"][0]["ai_uplift"] = _accepted_ai_uplift()  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is True
    assert not any(
        check.label == "AI uplift evidence" and check.status == "block"
        for check in report.checks
    )


def test_model_lab_financial_sanity_recomputes_ai_uplift_roi_delta() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    uplift = _accepted_ai_uplift()
    uplift["deltas"]["roi_pct"] = 0.5  # type: ignore[index]
    payload["outcomes"][0]["ai_uplift"] = uplift  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "AI uplift delta"
        and check.path.endswith(".deltas.roi_pct")
        and "does not match" in check.detail
        for check in report.checks
    )


def test_model_lab_financial_sanity_requires_strict_roi_uplift() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    uplift = _accepted_ai_uplift()
    uplift["ai"]["roi_pct"] = uplift["baseline"]["roi_pct"]  # type: ignore[index]
    uplift["deltas"]["roi_pct"] = 0.0  # type: ignore[index]
    payload["outcomes"][0]["ai_uplift"] = uplift  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "AI uplift delta"
        and check.path.endswith(".deltas.roi_pct")
        and "strictly improve" in check.detail
        for check in report.checks
    )


def test_model_lab_financial_sanity_rejects_metric_unit_mismatch() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    uplift = _accepted_ai_uplift()
    uplift["evidence_binding"]["ai_metric_sources"][  # type: ignore[index]
        "max_drawdown"
    ] = "max_drawdown_pct"
    payload["outcomes"][0]["ai_uplift"] = uplift  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "AI uplift evidence binding"
        and check.path.endswith(".ai_metric_sources.max_drawdown")
        and "different units" in check.detail
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_accepted_ai_uplift_missing_contract_metrics() -> (
    None
):
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    uplift = _accepted_ai_uplift()
    baseline = uplift["baseline"]
    deltas = uplift["deltas"]
    assert isinstance(baseline, dict)
    assert isinstance(deltas, dict)
    del baseline["profit_factor"]
    del deltas["downside_return_risk_ratio"]
    payload["outcomes"][0]["ai_uplift"] = uplift  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "AI uplift evidence"
        and check.path.endswith(".baseline.profit_factor")
        for check in report.checks
    )
    assert any(
        check.label == "AI uplift evidence"
        and check.path.endswith(".deltas.downside_return_risk_ratio")
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_accepted_ai_uplift_without_model_size_evidence() -> (
    None
):
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    uplift = _accepted_ai_uplift()
    uplift["model_parameters_b"] = 1.0
    payload["outcomes"][0]["ai_uplift"] = uplift  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "AI uplift evidence"
        and check.path.endswith(".model_parameters_b")
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_ai_uplift_without_hash_binding() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    uplift = _accepted_ai_uplift()
    del uplift["evidence_binding"]
    payload["outcomes"][0]["ai_uplift"] = uplift  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "AI uplift evidence binding"
        and check.path.endswith(".evidence_binding")
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_accepted_ai_uplift_without_statistical_evidence() -> (
    None
):
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    uplift = _accepted_ai_uplift()
    del uplift["statistical_evidence"]
    payload["outcomes"][0]["ai_uplift"] = uplift  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "AI uplift statistical evidence"
        and check.path.endswith(".statistical_evidence")
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_accepted_ai_uplift_with_weak_sign_test() -> (
    None
):
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    uplift = _accepted_ai_uplift()
    uplift["statistical_evidence"]["positive_delta_rate"] = 0.50  # type: ignore[index]
    uplift["statistical_evidence"]["sign_test_p_value"] = 0.62  # type: ignore[index]
    payload["outcomes"][0]["ai_uplift"] = uplift  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    blocked_paths = {check.path for check in report.checks if check.status == "block"}
    assert (
        "outcomes[0].ai_uplift.statistical_evidence.positive_delta_rate"
        in blocked_paths
    )
    assert (
        "outcomes[0].ai_uplift.statistical_evidence.sign_test_p_value" in blocked_paths
    )


def test_model_lab_financial_sanity_blocks_weak_ai_uplift_bootstrap() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    uplift = _accepted_ai_uplift()
    uplift["statistical_evidence"]["mean_delta_ci_lower"] = 0.0  # type: ignore[index]
    uplift["statistical_evidence"]["positive_mean_probability"] = 0.7  # type: ignore[index]
    payload["outcomes"][0]["ai_uplift"] = uplift  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    blocked_paths = {check.path for check in report.checks if check.status == "block"}
    assert (
        "outcomes[0].ai_uplift.statistical_evidence.mean_delta_ci_lower"
        in blocked_paths
    )
    assert (
        "outcomes[0].ai_uplift.statistical_evidence.positive_mean_probability"
        in blocked_paths
    )


def test_model_lab_financial_sanity_blocks_accepted_ai_uplift_with_inconsistent_statistics() -> (
    None
):
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    uplift = _accepted_ai_uplift()
    statistical = uplift["statistical_evidence"]  # type: ignore[index]
    statistical["paired_sample_length_mismatch"] = True  # type: ignore[index]
    statistical["sign_test_p_value"] = 0.001  # type: ignore[index]
    payload["outcomes"][0]["ai_uplift"] = uplift  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    blocked_paths = {check.path for check in report.checks if check.status == "block"}
    assert (
        "outcomes[0].ai_uplift.statistical_evidence.paired_sample_length_mismatch"
        in blocked_paths
    )
    assert (
        "outcomes[0].ai_uplift.statistical_evidence.sign_test_p_value" in blocked_paths
    )


def test_model_lab_financial_sanity_blocks_forged_ai_uplift_tie_counts() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    uplift = _accepted_ai_uplift()
    statistical = uplift["statistical_evidence"]  # type: ignore[index]
    statistical["effective_sample_count"] = 29  # type: ignore[index]
    statistical["tie_count"] = 1  # type: ignore[index]
    payload["outcomes"][0]["ai_uplift"] = uplift  # type: ignore[index]

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.status == "block"
        and check.path.endswith(".statistical_evidence.effective_sample_count")
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_impossible_accepted_report() -> None:
    payload = {
        "accepted_symbols": ["AAAUSDC"],
        "portfolio_risk": {
            "accepted": True,
            "portfolio_cvar_95": 0.01,
            "portfolio_max_drawdown": 0.02,
            "deployed_weight": 0.4,
            "max_pairwise_correlation": 0.1,
            "max_cluster_weight": 0.4,
        },
        "outcomes": [
            {
                "symbol": "AAAUSDC",
                "accepted": True,
                "rows": 0,
                "objective_scores": {"regular": 0.15},
                "walk_forward_gate": {"regular": _accepted_walk_forward_gate()},
                "selection_risk": {"regular": _accepted_selection_risk()},
                "data_coverage": _accepted_data_coverage("AAAUSDC"),
                "stress_validation": _accepted_stress_validation(),
                "robustness_validation": _accepted_robustness_validation(),
            }
        ],
    }

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        "rows=0" in check.detail for check in report.checks if check.status == "block"
    )


def test_model_lab_financial_sanity_blocks_failed_market_edge_evidence() -> None:
    payload = {
        "accepted_symbols": ["AAAUSDC"],
        "portfolio_risk": {
            "accepted": True,
            "portfolio_cvar_95": 0.01,
            "portfolio_max_drawdown": 0.02,
            "deployed_weight": 0.4,
            "max_pairwise_correlation": 0.1,
            "max_cluster_weight": 0.4,
        },
        "outcomes": [
            {
                "symbol": "AAAUSDC",
                "accepted": True,
                "rows": 500,
                "objective_scores": {"regular": 0.15},
                "walk_forward_gate": {"regular": _accepted_walk_forward_gate()},
                "selection_risk": {"regular": _accepted_selection_risk()},
                "data_coverage": _accepted_data_coverage("AAAUSDC"),
                "stress_validation": {
                    **_accepted_stress_validation(),
                    "objectives": [
                        {
                            "objective": "regular",
                            "accepted": True,
                            "results": [
                                {
                                    "result": {
                                        "market_edge": {
                                            "accepted": False,
                                            "reason": "net_edge_pct<0.003000",
                                            "net_edge_pct": 0.001,
                                            "min_net_edge_pct": 0.003,
                                        }
                                    }
                                }
                            ],
                        }
                    ],
                },
                "robustness_validation": _accepted_robustness_validation(),
            }
        ],
    }

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "market edge" and check.status == "block"
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_incomplete_liquidated_market_edge() -> None:
    payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    stress = payload["outcomes"][0]["stress_validation"]  # type: ignore[index]
    assert isinstance(stress, dict)
    stress["market_edge"] = {
        "accepted": True,
        "reason": None,
        "min_net_edge_pct": 0.002,
        "liquidation_events": 1,
    }

    report = build_model_lab_financial_sanity_report(payload)
    blocked = {
        (check.label, check.path) for check in report.checks if check.status == "block"
    }

    assert (
        "market edge pct",
        "outcomes[0].stress_validation.market_edge.net_edge_pct",
    ) in blocked
    assert (
        "liquidation evidence",
        "outcomes[0].stress_validation.market_edge.liquidation_events",
    ) in blocked


def test_model_lab_financial_sanity_blocks_accepted_market_edge_with_bad_downside_risk() -> (
    None
):
    payload = {
        "accepted_symbols": ["BTCUSDT"],
        "portfolio_risk": {
            "accepted": True,
            "portfolio_cvar_95": 0.01,
            "portfolio_max_drawdown": 0.02,
            "deployed_weight": 0.4,
            "max_pairwise_correlation": 0.1,
            "max_cluster_weight": 0.4,
        },
        "outcomes": [
            {
                "symbol": "BTCUSDT",
                "accepted": True,
                "rows": 500,
                "objective_scores": {"conservative": 0.15},
                "walk_forward_gate": {"conservative": _accepted_walk_forward_gate()},
                "selection_risk": {"conservative": _accepted_selection_risk()},
                "data_coverage": _accepted_data_coverage("BTCUSDT"),
                "stress_validation": {
                    **_accepted_stress_validation(),
                    "objectives": [
                        {
                            "objective": "conservative",
                            "accepted": True,
                            "results": [
                                {
                                    "result": {
                                        "market_edge": {
                                            "accepted": True,
                                            "reason": None,
                                            "net_edge_pct": 0.01,
                                            "min_net_edge_pct": 0.002,
                                            "downside_return_risk_ratio": 0.10,
                                            "min_downside_return_risk_ratio": 0.45,
                                        }
                                    }
                                }
                            ],
                        }
                    ],
                },
                "robustness_validation": _accepted_robustness_validation(),
            }
        ],
    }

    report = build_model_lab_financial_sanity_report(payload)

    assert report.allowed is False
    assert any(
        check.label == "market edge downside risk" and check.status == "block"
        for check in report.checks
    )


def test_model_lab_financial_sanity_blocks_accepted_ai_uplift_tail_risk() -> None:
    payload = {
        "accepted_symbols": ["BTCUSDT"],
        "portfolio_risk": {
            "accepted": True,
            "portfolio_cvar_95": 0.01,
            "portfolio_max_drawdown": 0.02,
            "deployed_weight": 0.4,
            "max_pairwise_correlation": 0.1,
            "max_cluster_weight": 0.4,
        },
        "outcomes": [
            {
                "symbol": "BTCUSDT",
                "accepted": True,
                "rows": 500,
                "objective_scores": {"conservative": 0.15},
                "walk_forward_gate": {"conservative": _accepted_walk_forward_gate()},
                "selection_risk": {"conservative": _accepted_selection_risk()},
                "data_coverage": _accepted_data_coverage("BTCUSDT"),
                "ai_uplift": {
                    "accepted": True,
                    "reasons": ["should_not_be_accepted"],
                    "ai": {"liquidation_events": 1},
                    "deltas": {
                        "realized_pnl": 5.0,
                        "profit_factor": -0.2,
                        "win_rate": -0.05,
                        "max_consecutive_losses": 2,
                        "downside_return_risk_ratio": -0.1,
                    },
                },
                "stress_validation": {
                    **_accepted_stress_validation(),
                    "market_edge": {
                        "accepted": True,
                        "reason": None,
                        "net_edge_pct": 0.01,
                        "min_net_edge_pct": 0.002,
                        "downside_return_risk_ratio": 0.60,
                        "min_downside_return_risk_ratio": 0.45,
                    },
                },
                "robustness_validation": {
                    **_accepted_robustness_validation(),
                    "market_edge": {
                        "accepted": True,
                        "reason": None,
                        "net_edge_pct": 0.008,
                        "min_net_edge_pct": 0.002,
                    },
                },
            }
        ],
    }

    report = build_model_lab_financial_sanity_report(payload)
    labels = {check.label for check in report.checks if check.status == "block"}

    assert report.allowed is False
    assert "AI uplift" in labels
    assert "AI uplift tail risk" in labels
    assert "AI uplift liquidation risk" in labels


def _report_fingerprint(report: FinancialSanityReport) -> str:
    encoded = json.dumps(
        report.asdict(),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def test_financial_sanity_full_report_contracts_are_stable() -> None:
    good_model = build_model_financial_sanity_report(
        TrainedModel(
            weights=[0.0],
            bias=0.0,
            feature_dim=1,
            epochs=1,
            feature_means=[0.0],
            feature_stds=[1.0],
            selection_risk={"passed": True},
            execution_validation={"passed": True},
            probability_calibration_size=128,
            probability_log_loss_before=0.62,
            probability_log_loss_after=0.58,
            probability_brier_before=0.24,
            probability_brier_after=0.22,
            probability_ece_before=0.10,
            probability_ece_after=0.08,
        )
    )
    bad_model = build_model_financial_sanity_report(
        TrainedModel(
            weights=[0.0, float("inf")],
            bias=0.0,
            feature_dim=1,
            epochs=1,
            feature_means=[0.0],
            feature_stds=[1.0],
            learning_rate=2.0,
            probability_temperature=0.0,
        )
    )
    good_backtest = build_backtest_financial_sanity_report(_backtest_result())
    bad_backtest = build_backtest_financial_sanity_report(
        _backtest_result(
            ending_cash=1007.0,
            win_rate=1.0,
            total_fees=0.0,
            trade_pnls=(10.0,),
            trade_returns=(0.01,),
            trade_log=(
                {
                    "realized_pnl": 12.0,
                    "net_pnl": 9.0,
                    "entry_fee": 1.0,
                    "exit_fee": 1.0,
                    "exit_reason": "",
                },
            ),
        )
    )
    good_lab = build_model_lab_financial_sanity_report(
        _model_lab_payload_with_symbols(["BTCUSDT"])
    )
    bad_lab_payload = _model_lab_payload_with_symbols(["BTCUSDT"])
    bad_ai_uplift = _accepted_ai_uplift()
    statistical = bad_ai_uplift["statistical_evidence"]
    assert isinstance(statistical, dict)
    statistical["tie_count"] = 1
    bad_lab_payload["outcomes"][0]["ai_uplift"] = bad_ai_uplift  # type: ignore[index]
    bad_lab = build_model_lab_financial_sanity_report(bad_lab_payload)

    assert _report_fingerprint(good_model) == (
        "77a505b3904724da4df72a9ddf340db05f32216bc9be0c64e49370cebf1e883c"
    )
    assert _report_fingerprint(bad_model) == (
        "4b3c1cab8619fd5a9d65f20338b26ab3d263fd1484dff6017f0256ef3abed96c"
    )
    assert _report_fingerprint(good_backtest) == (
        "4cf4e751e6c377b1e0982669e9b229ecdde30f69df4686fce65371dd3bd393cb"
    )
    assert _report_fingerprint(bad_backtest) == (
        "6e297ee0d0e7a375a581fba7a585c8a5954545dc9b1e7732be53de55b56bc490"
    )
    assert _report_fingerprint(good_lab) == (
        "a79b58c1abead462e1409de313673d856922251f303a597e550ca49184bb14f4"
    )
    assert _report_fingerprint(bad_lab) == (
        "ef21c86b4204e5d331fafe59fb51b7fa262cf9df7110ed2766fdc286515871e6"
    )
