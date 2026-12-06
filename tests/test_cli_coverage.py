from __future__ import annotations

import asyncio
import json
import argparse
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from simple_ai_trading import api_budget_cli, cli
from simple_ai_trading.advanced_model import (
    advanced_feature_signature,
    default_config_for,
    make_advanced_rows,
)
from simple_ai_trading.api import (
    BinanceAPIError,
    BinanceClient,
    Candle,
    CommissionRates,
    SymbolConstraints,
)
from simple_ai_trading.assets import DEFAULT_AGGRESSIVE_LEVERAGE
from simple_ai_trading.autonomous import AutonomousControl, STATE_RUNNING
from simple_ai_trading.config import (
    RuntimeConfig,
    load_runtime,
    load_strategy,
    save_runtime,
    save_strategy,
)
from simple_ai_trading.compute import BackendInfo
from simple_ai_trading.model import (
    ModelFeatureMismatchError,
    ModelLoadError,
    TemporalValidationSplit,
    TrainedModel,
    serialize_model,
)
from simple_ai_trading.features import ModelRow, feature_signature
from simple_ai_trading.market_store import MarketDataStore
from simple_ai_trading.positions import (
    OpenPosition,
    PositionsStore,
    bot_client_order_id,
)
from simple_ai_trading.terminal_holdout_ledger import (
    terminal_model_fingerprint,
    terminal_result_fingerprint,
)
from simple_ai_trading.types import StrategyConfig


@pytest.fixture(autouse=True)
def _isolate_repo_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _exchange_account(usdc: str = "1000") -> dict[str, object]:
    return {
        "updateTime": 123,
        "canTrade": True,
        "accountType": "MARGIN",
        "positions": [],
        "balances": [{"asset": "USDC", "free": usdc, "locked": "0"}],
        "assets": [{"asset": "USDC", "availableBalance": usdc}],
    }


def _live_data_coverage(
    symbol: str = "BTCUSDC",
    *,
    market_type: str = "spot",
    interval: str = "1s",
    years: float = 2.0,
) -> dict[str, object]:
    rows = int(365.25 * 24 * 60 * 60 * max(0.1, years))
    return {
        "symbol": symbol,
        "market_type": market_type,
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


def _promoted_execution_validation(
    symbol: str = "BTCUSDC",
    *,
    market_type: str = "spot",
    interval: str = "1s",
) -> dict[str, object]:
    payload: dict[str, object] = {
        "passed": True,
        "symbol": symbol,
        "market_type": market_type,
        "interval": interval,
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
        "data_coverage": _live_data_coverage(
            symbol, market_type=market_type, interval=interval
        ),
    }
    if market_type == "futures":
        payload["microstructure_replay"] = {
            "passed": True,
            "strategy_replay_passed": True,
            "replay_smoke_passed": True,
            "artifact_hashes_verified": True,
            "immutable_market_data": True,
            "engine": "hftbacktest",
            "engine_version": "2.4.4",
            "schema_version": "binance-usdm-l2-v4",
            "symbol": symbol,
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
    return payload


def _promoted_selection_risk(
    *,
    effective_trials: int = 12,
    selected_score: float = 0.12,
    trial_penalty: float = 0.03,
    deflated_score: float = 0.09,
) -> dict[str, object]:
    return {
        "objective": "conservative",
        "passed": True,
        "effective_trials": effective_trials,
        "selected_score": selected_score,
        "trial_penalty": trial_penalty,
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
    }


def _bind_promoted_selection_risk(model: TrainedModel) -> TrainedModel:
    terminal = model.selection_risk["terminal_holdout"]
    assert isinstance(terminal, dict)
    reservation = terminal["reservation"]
    assert isinstance(reservation, dict)
    validation = model.execution_validation
    reservation["symbol"] = str(validation.get("symbol") or "BTCUSDC")
    reservation["market_type"] = str(validation.get("market_type") or "futures")
    reservation["model_fingerprint"] = terminal_model_fingerprint(model)
    reservation["result_fingerprint"] = terminal_result_fingerprint(terminal)
    return model


def _native_cli_ack(
    symbol,
    side,
    quantity,
    client_order_id,
    *,
    price=100.0,
    order_id="101",
    reduce_only=False,
    status="FILLED",
):
    from decimal import Decimal

    runtime = load_runtime()
    quote = str(Decimal(str(quantity)) * Decimal(str(price)))
    value = {
        "symbol": symbol,
        "side": side,
        "type": "MARKET",
        "status": status,
        "orderId": order_id,
        "clientOrderId": client_order_id,
        "origQty": str(quantity),
        "executedQty": str(quantity),
        "avgPrice": str(price),
    }
    if runtime.market_type == "futures":
        value.update(reduceOnly=reduce_only, positionSide="BOTH", cumQuote=quote)
    else:
        value["cummulativeQuoteQty"] = quote
        value["fills"] = [
            {
                "price": str(price),
                "qty": str(quantity),
                "commission": "0",
                "commissionAsset": runtime.symbol[3:],
            }
        ]
    return value


class _SignedCommissionClientEvidence:
    def execution_scope(self):
        from simple_ai_trading.api import _default_base_url
        from simple_ai_trading.binance_execution_scope import BinanceExecutionScope

        runtime = load_runtime()
        origin, _ = _default_base_url(
            runtime.testnet, runtime.market_type, demo=runtime.demo
        )
        return BinanceExecutionScope.from_api_key(
            origin, runtime.market_type, runtime.api_key
        )

    def get_order(
        self,
        symbol,
        *,
        orig_client_order_id,
        expected_order_binding=None,
        expected_scope=None,
    ):
        assert expected_scope == self.execution_scope()
        raise BinanceAPIError("synthetic exact-order recovery remains unresolved")

    def get_commission_rates(self, symbol: str):
        return CommissionRates(
            symbol=symbol,
            market_type="futures",
            maker_rate=0.0002,
            taker_rate=0.0004,
            source="test_fixture",
        )


class _FakeClient(_SignedCommissionClientEvidence):
    def __init__(self) -> None:
        self.base_url = "https://api.testnet.binance.vision"
        self.orders = []
        self.session = SimpleNamespace(close=lambda: None)

    def ping(self):
        return {"ok": True}

    def ensure_btcusdc(self):
        return {"symbol": "BTCUSDC"}

    def get_exchange_time(self):
        return {"serverTime": 123}

    def get_account(self):
        return _exchange_account()

    def get_max_leverage(self, symbol: str) -> int:
        return 10

    def get_symbol_constraints(self, symbol: str):
        return SimpleNamespace()  # placeholder unused in tests

    def get_klines(
        self,
        symbol: str,
        interval: str,
        limit: int = 500,
        start_time=None,
        end_time=None,
    ):
        return []

    def place_order(
        self,
        symbol,
        side,
        size,
        *,
        dry_run,
        leverage=1.0,
        reduce_only=False,
        client_order_id=None,
        expected_scope=None,
        before_dispatch=None,
    ):
        if before_dispatch is not None:
            before_dispatch()
        self.orders.append((symbol, side, size, dry_run, leverage))
        if dry_run:
            return {
                "symbol": symbol,
                "side": side,
                "size": size,
                "dry_run": True,
                "leverage": leverage,
            }
        assert expected_scope == self.execution_scope()
        return _native_cli_ack(
            symbol, side, size, client_order_id, reduce_only=reduce_only
        )


class _SignedFeeModelEvidence:
    hybrid_experts = []
    strategy_overrides = {"taker_fee_bps": 4.0}


def _simple_candles(n: int = 320) -> list[Candle]:
    out: list[Candle] = []
    for i in range(n):
        base = 100.0 + i
        out.append(
            Candle(
                open_time=i * 60_000,
                open=base,
                high=base * 1.001,
                low=base * 0.999,
                close=base,
                volume=1.0,
                close_time=(i + 1) * 60_000,
            )
        )
    return out


def _live_args(tmp_path: Path, **overrides: object) -> argparse.Namespace:
    payload: dict[str, object] = {
        "steps": 1,
        "sleep": 0,
        "paper": True,
        "live": False,
        "model": str(tmp_path / "missing-model.json"),
        "leverage": None,
        "retrain_interval": 0,
        "retrain_window": 300,
        "retrain_min_rows": 240,
        "external_signals": None,
    }
    payload.update(overrides)
    return argparse.Namespace(**payload)


def test_threshold_classification_guard_modes() -> None:
    baseline = SimpleNamespace(accuracy=0.50, precision=0.40, f1=0.40)
    stable = SimpleNamespace(accuracy=0.49, precision=0.39, f1=0.36)
    conservative = SimpleNamespace(accuracy=0.55, precision=0.39, f1=0.10)
    rejected = SimpleNamespace(accuracy=0.45, precision=0.20, f1=0.10)

    assert cli._threshold_classification_guard(baseline, stable)["mode"] == "f1_stable"
    assert (
        cli._threshold_classification_guard(baseline, conservative)["mode"]
        == "accuracy_precision"
    )
    zero_hit = SimpleNamespace(
        accuracy=0.90, precision=0.00, f1=0.00, true_positive=0, false_negative=3
    )
    assert (
        cli._threshold_classification_guard(baseline, zero_hit)["mode"]
        == "zero_true_positive"
    )
    guard = cli._threshold_classification_guard(baseline, rejected)
    assert guard["mode"] == "rejected"
    assert guard["passed"] is False
    assert guard["precision_floor"] == 0.38


def test_threshold_capital_preservation_guard_modes() -> None:
    accepted = SimpleNamespace(
        accepted=True,
        best_score=0.10,
        baseline_score=-0.90,
        realized_pnl=0.02,
        baseline_realized_pnl=-0.50,
        closed_trades=1,
        baseline_closed_trades=30,
    )
    guard = cli._threshold_capital_preservation_guard(accepted)
    assert guard["passed"] is True
    assert guard["mode"] == "capital_preservation"
    assert guard["closed_trades"] == 1

    weak = SimpleNamespace(
        accepted=True,
        best_score=-0.88,
        baseline_score=-0.90,
        realized_pnl=-0.49,
        baseline_realized_pnl=-0.50,
        closed_trades=1,
        baseline_closed_trades=30,
    )
    rejected = cli._threshold_capital_preservation_guard(weak)
    assert rejected["passed"] is False
    assert rejected["mode"] == "rejected"

    zero_hit = SimpleNamespace(
        accepted=True,
        best_score=0.20,
        baseline_score=-0.90,
        realized_pnl=0.20,
        baseline_realized_pnl=-0.50,
        closed_trades=1,
        baseline_closed_trades=30,
    )
    candidate = SimpleNamespace(true_positive=0, false_negative=2)
    zero_guard = cli._threshold_capital_preservation_guard(zero_hit, candidate)
    assert zero_guard["passed"] is False
    assert zero_guard["mode"] == "zero_true_positive"


def test_parse_args_and_main_dispatch(monkeypatch) -> None:
    args = cli._parse_args(["status"])
    assert callable(args.func)
    doctor_args = cli._parse_args(
        ["doctor", "--input", "i.json", "--model", "m.json", "--online"]
    )
    assert doctor_args.input == "i.json"
    assert doctor_args.model == "m.json"
    assert doctor_args.online is True
    audit_args = cli._parse_args(["audit", "--input", "i.json", "--model", "m.json"])
    assert audit_args.input == "i.json"
    assert audit_args.model == "m.json"
    roundtrip_args = cli._parse_args(
        ["spot-roundtrip", "--quantity", "0.0002", "--mode", "sell-buy", "--yes"]
    )
    assert roundtrip_args.quantity == "0.0002"
    assert roundtrip_args.mode == "sell-buy"
    assert roundtrip_args.yes is True
    train_args = cli._parse_args(
        [
            "train",
            "--preset",
            "quick",
            "--compute-backend",
            "directml",
            "--batch-size",
            "128",
        ]
    )
    assert train_args.preset == "quick"
    assert train_args.compute_backend == "directml"
    assert train_args.batch_size == 128
    compute_args = cli._parse_args(["compute", "--backend", "auto"])
    assert compute_args.backend == "auto"
    micro_candidate = cli._parse_args(["microstructure-train"])
    assert micro_candidate.evaluate_terminal is False
    assert micro_candidate.deployment_calibration_days == 14
    assert micro_candidate.maximum_model_age_seconds == 86_400
    micro_terminal = cli._parse_args(["microstructure-train", "--evaluate-terminal"])
    assert micro_terminal.evaluate_terminal is True
    micro_prequential = cli._parse_args(
        ["microstructure-prequential", "--max-folds", "2"]
    )
    assert micro_prequential.training_window_days == 180
    assert micro_prequential.evaluation_block_days == 7
    assert micro_prequential.max_folds == 2
    micro_promote = cli._parse_args(
        ["microstructure-promote", "--input", "candidate.json"]
    )
    assert micro_promote.input == "candidate.json"
    assert micro_promote.output is None
    assert micro_promote.prequential_report == "data/microstructure-prequential.json"
    micro_refit = cli._parse_args(["microstructure-refit", "--input", "validated.json"])
    assert micro_refit.input == "validated.json"
    assert micro_refit.output is None
    micro_shadow = cli._parse_args(
        ["microstructure-shadow", "--input", "shadow-candidate.json"]
    )
    assert micro_shadow.input == "shadow-candidate.json"
    assert micro_shadow.output is None
    assert micro_shadow.seconds == 25_260.0
    tick_plan = cli._parse_args(["tick-archive-sync", "--full-history", "--plan-only"])
    assert tick_plan.full_history is True
    assert tick_plan.plan_only is True
    assert tick_plan.start_date is None
    assert tick_plan.end_date is None
    tape_train = cli._parse_args(
        [
            "tape-depth-train",
            "--window-days",
            "365",
            "--feature-set",
            "cross_asset",
        ]
    )
    assert tape_train.window_days == 365
    assert tape_train.horizon_seconds == 60
    assert tape_train.compute_backend == "auto"
    assert tape_train.model_profile == "regularized"
    assert tape_train.feature_set == "cross_asset"
    tape_prequential = cli._parse_args(
        ["tape-depth-prequential", "--max-folds", "2", "--plan-only"]
    )
    assert tape_prequential.training_window_days == 730
    assert tape_prequential.horizon_seconds is None
    assert tape_prequential.decision_cadence_seconds is None
    assert tape_prequential.maximum_depth_age_ms is None
    assert tape_prequential.max_folds == 2
    assert tape_prequential.plan_only is True
    assert tape_prequential.resume is False
    assert tape_prequential.model_profile is None
    assert tape_prequential.feature_set is None
    assert tape_prequential.study_stage == "development"
    assert tape_prequential.selection_lock is None
    assert tape_prequential.maximum_cached_rows == 15_000_000
    assert tape_prequential.dataset_cache is True
    assert (
        cli._parse_args(["tape-depth-prequential", "--no-dataset-cache"]).dataset_cache
        is False
    )
    tape_select = cli._parse_args(
        [
            "tape-depth-select",
            "--design",
            "design.json",
            "--report",
            "regularized.json",
            "--report",
            "balanced.json",
        ]
    )
    assert tape_select.report == ["regularized.json", "balanced.json"]
    assert tape_select.design == "design.json"
    assert tape_select.output == "data/tape-depth-selection.json"
    assert tape_select.func is cli.command_tape_depth_select
    tape_confirm = cli._parse_args(
        [
            "tape-depth-confirm",
            "--selection",
            "selection.json",
            "--report",
            "confirmation.json",
        ]
    )
    assert tape_confirm.selection == "selection.json"
    assert tape_confirm.report == "confirmation.json"
    assert tape_confirm.func is cli.command_tape_depth_confirm
    signals_args = cli._parse_args(
        [
            "signals",
            "--compute-backend",
            "directml",
            "--short-reaction-refresh",
            "5",
            "--min-providers",
            "7",
            "--news-provider-limit",
            "30",
            "--provider-parallelism",
            "6",
            "--provider-jitter",
            "0.2",
            "--ollama-news",
        ]
    )
    assert signals_args.compute_backend == "directml"
    assert signals_args.short_reaction_refresh == 5
    assert signals_args.min_providers == 7
    assert signals_args.news_provider_limit == 30
    assert signals_args.provider_parallelism == 6
    assert signals_args.provider_jitter == 0.2
    assert signals_args.ollama_news is True
    grade_args = cli._parse_args(
        ["source-grades", "--window-hours", "12", "--no-ollama"]
    )
    assert grade_args.window_hours == 12
    assert grade_args.ollama is False
    benchmark_args = cli._parse_args(
        ["signals-benchmark", "--provider-limit", "30", "--parallelism", "8"]
    )
    assert benchmark_args.provider_limit == [30]
    assert benchmark_args.parallelism == [8]
    suite_args = cli._parse_args(
        [
            "train-suite",
            "--max-workers",
            "2",
            "--compute-backend",
            "auto",
            "--batch-size",
            "64",
            "--symbol",
            "ETHUSDT",
        ]
    )
    assert suite_args.max_workers == 2
    assert suite_args.compute_backend == "auto"
    assert suite_args.batch_size == 64
    assert suite_args.symbol == "ETHUSDT"
    report_default = cli._parse_args(["report"])
    assert report_default.doctor is True
    report_no_doctor = cli._parse_args(["report", "--no-doctor"])
    assert report_no_doctor.doctor is False
    report_args = cli._parse_args(["report", "--account", "--doctor", "--online"])
    assert report_args.account is True
    assert report_args.doctor is True
    prepare_args = cli._parse_args(
        [
            "prepare",
            "--preset",
            "thorough",
            "--epochs",
            "77",
            "--learning-rate",
            "0.02",
            "--l2-penalty",
            "0.002",
            "--batch-size",
            "250",
            "--no-walk-forward",
            "--walk-forward-train",
            "120",
            "--walk-forward-test",
            "30",
            "--walk-forward-step",
            "10",
            "--no-calibrate-threshold",
            "--online-doctor",
        ]
    )
    assert prepare_args.preset == "thorough"
    assert prepare_args.epochs == 77
    assert prepare_args.learning_rate == 0.02
    assert prepare_args.l2_penalty == 0.002
    assert prepare_args.batch_size == 250
    assert prepare_args.walk_forward is False
    assert prepare_args.walk_forward_train == 120
    assert prepare_args.calibrate_threshold is False
    assert prepare_args.online_doctor is True
    strategy_args = cli._parse_args(["strategy", "--profile", "active"])
    assert strategy_args.profile == "active"

    marker = []

    def fake_status(ns: argparse.Namespace) -> int:
        marker.append("status")
        return 9

    monkeypatch.setattr(cli, "command_status", fake_status)
    assert cli.main(["status"]) == 9
    assert marker == ["status"]

    live = cli._parse_args(["live", "--steps", "3"])
    assert live.model == "data/model.json"
    assert live.retrain_interval == 0
    assert live.retrain_window == 300
    assert live.retrain_min_rows == 240
    assert live.paper is False


def test_microstructure_terminal_evaluation_requires_protective_exits(capsys) -> None:
    result = cli.command_microstructure_train(
        argparse.Namespace(
            evaluate_terminal=True,
            stop_loss_bps=None,
            take_profit_bps=None,
            risk_level="conservative",
            max_l1_participation=None,
            json=False,
        )
    )

    assert result == 2
    assert "requires explicit path-aware" in capsys.readouterr().err


def test_command_microstructure_prequential_rebuilds_exact_candidate_contract(
    monkeypatch,
    capsys,
) -> None:
    from types import SimpleNamespace

    artifact = SimpleNamespace(
        status="candidate",
        rejection_reasons=(),
        symbol="BTCUSDT",
        horizon_seconds=60,
        total_latency_ms=250,
        taker_fee_bps=5.0,
        additional_slippage_bps_per_side=1.0,
        max_quote_age_ms=1_000,
        reference_order_notional_quote=1_000.0,
        max_l1_participation=0.05,
        decision_cadence_seconds=5,
        stop_loss_bps=None,
        take_profit_bps=None,
        trigger_execution_slippage_bps=None,
    )
    dataset = object()
    calls: dict[str, object] = {}

    class Warehouse:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def rebuild_causal_feature_bars(self, symbol: str) -> None:
            calls["rebuild"] = symbol

    def build(_warehouse, **kwargs):
        calls["build"] = kwargs
        return dataset

    report = SimpleNamespace(
        status="passed",
        passed=True,
        reasons=(),
        aggregate={
            "metrics": {"trades": 10, "total_net_bps": 20.0, "max_drawdown_bps": 2.0},
            "confidence": {
                "mean_daily_net_bps_ci_lower": 0.1,
                "mean_daily_net_bps_ci_upper": 1.0,
            },
        },
        coverage={
            "complete_folds": 3,
            "planned_folds": 3,
            "evaluated_rows": 100,
        },
        predictions_path="predictions.csv",
        chart_path="chart.svg",
        asdict=lambda: {"status": "passed"},
    )

    def evaluate(candidate, source, **kwargs):
        calls["evaluate"] = (candidate, source, kwargs)
        return report

    monkeypatch.setattr(
        "simple_ai_trading.microstructure_model.load_microstructure_model_artifact",
        lambda _path: artifact,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_warehouse.MicrostructureWarehouse",
        Warehouse,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_features.build_executable_microstructure_dataset",
        build,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_prequential.evaluate_prequential_microstructure_model",
        evaluate,
    )

    result = cli.command_microstructure_prequential(
        argparse.Namespace(
            input="candidate.json",
            warehouse="warehouse.duckdb",
            cache_root="cache",
            output="report.json",
            predictions="predictions.csv",
            chart="chart.svg",
            compute_backend="cpu",
            training_window_days=30,
            minimum_training_days=10,
            calibration_days=3,
            policy_days=3,
            evaluation_block_days=2,
            minimum_segment_rows=32,
            minimum_class_rows=16,
            bootstrap_samples=1_000,
            max_folds=0,
            memory_limit="1GB",
            threads=1,
            json=False,
        )
    )

    assert result == 0
    assert calls["rebuild"] == "BTCUSDT"
    assert calls["build"]["reference_order_notional_quote"] == 1_000.0  # type: ignore[index]
    assert calls["evaluate"][0] is artifact  # type: ignore[index]
    assert calls["evaluate"][1] is dataset  # type: ignore[index]
    assert (
        "terminal_holdout=not_accessed trading_authority=false"
        in capsys.readouterr().out
    )


def test_command_microstructure_promote_binds_evidence_before_terminal_and_refit(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from types import SimpleNamespace

    split = SimpleNamespace(terminal_start_ms=200 * 86_400_000)
    candidate = SimpleNamespace(
        status="candidate",
        rejection_reasons=(),
        prequential_validation=None,
        symbol="BTCUSDT",
        horizon_seconds=60,
        total_latency_ms=250,
        taker_fee_bps=5.0,
        additional_slippage_bps_per_side=1.0,
        max_quote_age_ms=1_000,
        reference_order_notional_quote=1_000.0,
        max_l1_participation=0.05,
        decision_cadence_seconds=5,
        stop_loss_bps=25.0,
        take_profit_bps=40.0,
        trigger_execution_slippage_bps=1.0,
        feature_version="fixture-v1",
        schema_version="fixture-model-v1",
        split=split,
    )
    attached = SimpleNamespace(
        **{
            **vars(candidate),
            "prequential_validation": SimpleNamespace(report_sha256="e" * 64),
        }
    )
    terminal_metrics = SimpleNamespace(trades=40, total_net_bps=120.0)
    validated = SimpleNamespace(
        **{
            **vars(attached),
            "status": "validated",
            "terminal_metrics": terminal_metrics,
            "rejection_reasons": (),
        }
    )
    shadow_candidate = SimpleNamespace(
        **{
            **vars(validated),
            "status": "shadow_candidate",
            "asdict": lambda: {
                "status": "shadow_candidate",
                "model_strings": {"hidden": "value"},
                "deployment_model_strings": {"hidden": "value"},
            },
        }
    )
    dataset = SimpleNamespace(
        symbol="BTCUSDT",
        decision_time_ms=np.asarray([200 * 86_400_000, 201 * 86_400_000]),
        source_evidence={"manifest_fingerprint": "a" * 64, "build_id": "b" * 64},
    )
    calls: list[tuple[str, object]] = []

    class Warehouse:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def require_causal_feature_bars(self, symbol: str) -> None:
            calls.append(("require", symbol))

        def reserve_terminal_holdout(self, **kwargs):
            calls.append(("reserve", kwargs))
            return {"reservation_id": "f" * 64, "status": "reserved"}

        def finalize_terminal_holdout(self, reservation_id: str, **kwargs):
            calls.append(("finalize", (reservation_id, kwargs)))
            return {"status": "complete", "result_status": kwargs["result_status"]}

    def save(artifact, path):
        calls.append(("save", (artifact.status, Path(path))))
        return "9" * 64

    monkeypatch.setattr(
        "simple_ai_trading.microstructure_model.load_microstructure_model_artifact",
        lambda _path: candidate,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_model.microstructure_candidate_sha256",
        lambda _artifact: "c" * 64,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_model.evaluate_microstructure_model_terminal",
        lambda _artifact, _dataset, **_kwargs: validated,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_model.refit_validated_microstructure_model",
        lambda _artifact, _dataset, **_kwargs: shadow_candidate,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_model.save_microstructure_model_artifact",
        save,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_warehouse.MicrostructureWarehouse",
        Warehouse,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_features.build_executable_microstructure_dataset",
        lambda *_args, **_kwargs: dataset,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_features.apply_path_aware_lifecycle_targets",
        lambda _warehouse, value, **_kwargs: (value, SimpleNamespace()),
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_prequential.attach_verified_prequential_evidence",
        lambda _artifact, _dataset, **_kwargs: attached,
    )
    output = tmp_path / "shadow-candidate.json"

    result = cli.command_microstructure_promote(
        argparse.Namespace(
            input="candidate.json",
            output=str(output),
            prequential_report="report.json",
            prequential_predictions="predictions.csv",
            prequential_chart="chart.svg",
            warehouse="warehouse.duckdb",
            cache_root="cache",
            compute_backend="cpu",
            memory_limit="1GB",
            threads=1,
            json=False,
        )
    )

    assert result == 0
    reserve = next(value for name, value in calls if name == "reserve")
    assert reserve["candidate_sha256"] == "c" * 64
    assert reserve["prequential_report_sha256"] == "e" * 64
    finalize = next(value for name, value in calls if name == "finalize")
    assert finalize[1]["result_status"] == "validated"
    saved_statuses = [value[0] for name, value in calls if name == "save"]
    assert saved_statuses == [
        "candidate",
        "validated",
        "shadow_candidate",
        "shadow_candidate",
    ]
    output_text = capsys.readouterr().out
    assert "status=shadow_candidate" in output_text
    assert "trading_authority=false" in output_text
    assert "shadow_required=true" in output_text


def test_command_microstructure_shadow_is_no_order_and_saves_only_acceptance(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    refit = SimpleNamespace(expires_at_ms=9_999_999_999_999)
    artifact = SimpleNamespace(
        status="shadow_candidate",
        rejection_reasons=(),
        deployment_refit=refit,
        symbol="BTCUSDT",
    )
    accepted = SimpleNamespace(status="accepted")
    capture = SimpleNamespace(asdict=lambda: {"capture_id": "fixture"})
    report = SimpleNamespace(
        status="passed",
        symbol="BTCUSDT",
        replay={"decisions": 150, "orders_submitted": 0},
        metrics={"trades": 20, "total_net_bps": 25.0},
        trading_authority=True,
        reasons=(),
        passed=True,
        asdict=lambda: {
            "status": "passed",
            "trading_authority": True,
            "orders_submitted": 0,
        },
    )
    calls: dict[str, object] = {}

    class Store:
        def __init__(self, path: str) -> None:
            calls["db"] = path

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def record_microstructure_capture(self, payload) -> int:
            calls["catalog_payload"] = payload
            return 1

    def capture_feed(symbols, **kwargs):
        calls["symbols"] = symbols
        calls["capture_kwargs"] = kwargs
        return capture

    def evaluate(candidate, artifact_path, captured, **kwargs):
        calls["evaluate"] = (candidate, artifact_path, captured, kwargs)
        return report, accepted

    monkeypatch.setattr(
        "simple_ai_trading.microstructure_model.load_microstructure_model_artifact",
        lambda _path: artifact,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_model.save_microstructure_model_artifact",
        lambda value, path: calls.update({"saved": (value, Path(path))}) or "a" * 64,
    )
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_shadow.evaluate_shadow_capture",
        evaluate,
    )
    monkeypatch.setattr(cli, "capture_binance_futures_microstructure", capture_feed)
    monkeypatch.setattr(cli, "MarketDataStore", Store)
    output = tmp_path / "accepted.json"

    result = cli.command_microstructure_shadow(
        argparse.Namespace(
            input="shadow-candidate.json",
            output=str(output),
            seconds=25_260.0,
            output_root=str(tmp_path / "captures"),
            report=str(tmp_path / "report.json"),
            trades=str(tmp_path / "trades.csv"),
            db=str(tmp_path / "catalog.sqlite"),
            timeout=10.0,
            json=False,
        )
    )

    assert result == 0
    assert calls["symbols"] == ("BTCUSDT",)
    capture_kwargs = calls["capture_kwargs"]
    assert capture_kwargs["convert"] is False  # type: ignore[index]
    assert capture_kwargs["duration_seconds"] == 25_260.0  # type: ignore[index]
    assert "orders" not in capture_kwargs  # type: ignore[operator]
    assert calls["saved"] == (accepted, output)
    rendered = capsys.readouterr().out
    assert "trading_authority=true" in rendered
    assert "net_bps=+25.0000" in rendered


@pytest.mark.parametrize(
    ("field", "value", "diagnostic"),
    [
        ("timeout", float("nan"), "--timeout"),
        ("timeout", float("inf"), "--timeout"),
        ("timeout", 0, "--timeout"),
        ("timeout", True, "--timeout"),
        ("max_planned_gb", float("nan"), "--max-planned-gb"),
        ("max_planned_gb", float("inf"), "--max-planned-gb"),
        ("max_planned_gb", -1.0, "--max-planned-gb"),
        ("max_planned_gb", 1e308, "--max-planned-gb"),
    ],
)
def test_tick_archive_rejects_invalid_budgets_before_listing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    field: str,
    value: object,
    diagnostic: str,
) -> None:
    monkeypatch.setattr(
        cli,
        "list_archive_items",
        lambda **_kwargs: pytest.fail("invalid budget reached listing"),
    )
    args = dict(
        symbols="BTCUSDT",
        data_types="trades",
        full_history=True,
        plan_only=True,
        warehouse=str(tmp_path / "warehouse.duckdb"),
        timeout=10.0,
        max_planned_gb=1.0,
    )
    args[field] = value
    assert cli.command_tick_archive_sync(argparse.Namespace(**args)) == 2
    assert diagnostic in capsys.readouterr().err
    assert not (tmp_path / "warehouse.duckdb").exists()


@pytest.mark.parametrize(
    "alias",
    ["warehouse", "hardlink", ".wal", ".writer.lock", ".writer.lock.recovery", ".tmp"],
)
def test_tick_archive_plan_output_preserves_warehouse_and_companions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    alias: str,
) -> None:
    warehouse = tmp_path / "warehouse.duckdb"
    warehouse.write_bytes(b"retained warehouse")
    if alias == "warehouse":
        output = warehouse
    elif alias == "hardlink":
        output = tmp_path / "alias.json"
        try:
            output.hardlink_to(warehouse)
        except OSError as exc:
            pytest.skip(f"hard links unavailable: {exc}")
    elif alias == ".tmp":
        directory = Path(str(warehouse) + alias)
        directory.mkdir()
        output = directory / "spill.json"
        output.write_bytes(b"retained spill")
    else:
        output = Path(str(warehouse) + alias)
        output.write_bytes(b"retained companion")
    retained = output.read_bytes()
    monkeypatch.setattr(
        cli,
        "list_archive_items",
        lambda **_kwargs: pytest.fail("overlapping output reached listing"),
    )
    assert (
        cli.command_tick_archive_sync(
            argparse.Namespace(
                symbols="BTCUSDT",
                data_types="trades",
                full_history=True,
                plan_only=True,
                warehouse=str(warehouse),
                plan_output=str(output),
                timeout=10.0,
            )
        )
        == 2
    )
    assert "plan output must not overwrite the warehouse" in capsys.readouterr().err
    assert warehouse.read_bytes() == b"retained warehouse"
    assert output.read_bytes() == retained


def _tick_listing_fixture(**changes):
    values = dict(
        period="2026-01-01",
        size_bytes=123,
        last_modified="2026-01-01T01:00:00Z",
        etag="a" * 32,
        checksum_size_bytes=12,
        checksum_last_modified="2026-01-01T01:00:00Z",
        checksum_etag="b" * 32,
        url="https://data.binance.vision/data/futures/um/daily/trades/BTCUSDT/BTCUSDT-trades-2026-01-01.zip",
    )
    values.update(changes)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "field,value",
    [
        ("size_bytes", 0.5),
        ("size_bytes", True),
        ("size_bytes", 2**63),
        ("checksum_size_bytes", float("inf")),
        ("checksum_size_bytes", 0),
    ],
)
def test_tick_archive_rejects_invalid_listing_size_without_opening_warehouse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    field: str,
    value: object,
) -> None:
    path = tmp_path / "warehouse.duckdb"
    monkeypatch.setattr(
        cli,
        "list_archive_items",
        lambda **_kwargs: [_tick_listing_fixture(**{field: value})],
    )
    assert (
        cli.command_tick_archive_sync(
            argparse.Namespace(
                symbols="BTCUSDT",
                data_types="trades",
                full_history=True,
                plan_only=True,
                warehouse=str(path),
                timeout=10.0,
            )
        )
        == 2
    )
    assert "official listing lacks ZIP/CHECKSUM metadata" in capsys.readouterr().err
    assert not path.exists()


@pytest.mark.parametrize("plan_only", [False, True])
def test_tick_archive_plan_deduplicates_scope_and_bounds_publication_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    plan_only: bool,
) -> None:
    events = []

    def listing(**kwargs):
        events.append((kwargs["symbol"], kwargs["data_type"]))
        assert kwargs["remember_items"] is False
        return [_tick_listing_fixture()]

    def fail_write(*_args, **_kwargs):
        raise OSError("synthetic plan publication failure")

    monkeypatch.setattr(cli, "list_archive_items", listing)
    monkeypatch.setattr(cli, "write_json_atomic", fail_write)
    warehouse = tmp_path / "warehouse.duckdb"
    output = tmp_path / "existing.json"
    output.write_bytes(b"prior plan")
    assert (
        cli.command_tick_archive_sync(
            argparse.Namespace(
                symbols="BTCUSDT,btcusdt",
                data_types="trades,trades",
                start_date="2026-01-01",
                end_date="2026-01-01",
                plan_only=plan_only,
                full_history=False,
                warehouse=str(warehouse),
                plan_output=str(output),
                timeout=10.0,
            )
        )
        == 2
    )
    assert events == [("BTCUSDT", "trades")]
    assert "plan publication failed" in capsys.readouterr().err
    assert output.read_bytes() == b"prior plan"
    assert not warehouse.exists()


def test_tick_archive_bounds_missing_profile_before_listing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def invalid_runtime():
        raise ValueError("synthetic tick profile failure")

    monkeypatch.setattr(cli, "load_runtime", invalid_runtime)
    monkeypatch.setattr(
        cli,
        "list_archive_items",
        lambda **_kwargs: pytest.fail("invalid profile reached listing"),
    )
    assert (
        cli.command_tick_archive_sync(
            argparse.Namespace(data_types="trades", full_history=True, plan_only=True)
        )
        == 2
    )
    assert "synthetic tick profile failure" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("changes", "diagnostic"),
    [
        ({"symbols": "ALTUSDT"}, "requires supported"),
        (
            {"full_history": True, "start_date": "2026-01-01"},
            "--full-history cannot be combined",
        ),
        ({"start_date": None}, "provide both"),
        ({"start_date": "invalid"}, "start-date must be YYYY-MM-DD"),
        ({"start_date": "2026-01-02"}, "start-date must not be after end-date"),
        ({"data_types": "unknown"}, "unsupported data types"),
    ],
)
def test_tick_archive_validates_scope_before_listing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    changes: dict[str, object],
    diagnostic: str,
) -> None:
    args = dict(
        symbols="BTCUSDT",
        data_types="trades",
        start_date="2026-01-01",
        end_date="2026-01-01",
        plan_only=True,
    )
    args.update(changes)
    monkeypatch.setattr(
        cli,
        "list_archive_items",
        lambda **_kwargs: pytest.fail("invalid scope reached listing"),
    )
    assert cli.command_tick_archive_sync(argparse.Namespace(**args)) == 2
    assert diagnostic in capsys.readouterr().err


def test_tick_archive_human_plan_reports_missing_selected_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        cli, "list_archive_items", lambda **_kwargs: [_tick_listing_fixture()]
    )
    assert (
        cli.command_tick_archive_sync(
            argparse.Namespace(
                symbols="BTCUSDT",
                data_types="trades",
                start_date="2026-01-01",
                end_date="2026-01-02",
                warehouse=str(tmp_path / "warehouse.duckdb"),
                plan_only=True,
            )
        )
        == 2
    )
    output = capsys.readouterr().out
    assert "status=incomplete files=1" in output and "missing=1" in output
    assert "BTCUSDT trades" in output


@pytest.mark.parametrize("mode", ["changed", "warehouse_error", "nonfinite"])
def test_tick_archive_full_history_plan_preserves_inventory_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    from simple_ai_trading import microstructure_warehouse

    calls = []
    monkeypatch.setattr(
        cli, "list_archive_items", lambda **_kwargs: [_tick_listing_fixture()]
    )

    class Warehouse:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def record_official_archive_inventory(self, **_kwargs):
            calls.append("inventory")
            if mode == "warehouse_error":
                raise OSError("synthetic inventory failure")
            result = {"snapshot_id": str(len(calls)) if mode == "changed" else "stable"}
            if mode == "nonfinite":
                result["invalid"] = float("inf")
            return result

    monkeypatch.setattr(microstructure_warehouse, "MicrostructureWarehouse", Warehouse)
    assert (
        cli.command_tick_archive_sync(
            argparse.Namespace(
                symbols="BTCUSDT",
                data_types="trades",
                full_history=True,
                plan_only=True,
                warehouse=str(tmp_path / "warehouse.duckdb"),
                json=True,
            )
        )
        == 2
    )
    output = capsys.readouterr()
    if mode == "changed":
        report = json.loads(output.out)
        assert report["status"] == "incomplete"
        assert (
            report["inventory_errors"][0]["error"]
            == "official_inventory_changed_during_plan"
        )
    else:
        assert output.out == ""
        assert (
            "inventory plan failed" if mode == "warehouse_error" else "report failed"
        ) in output.err


def test_tick_archive_blocks_over_budget_before_warehouse_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from simple_ai_trading import microstructure_warehouse

    monkeypatch.setattr(
        cli, "list_archive_items", lambda **_kwargs: [_tick_listing_fixture()]
    )
    monkeypatch.setattr(
        microstructure_warehouse,
        "MicrostructureWarehouse",
        lambda *_a, **_k: pytest.fail("budget reached warehouse"),
    )
    assert (
        cli.command_tick_archive_sync(
            argparse.Namespace(
                symbols="BTCUSDT",
                data_types="trades",
                start_date="2026-01-01",
                end_date="2026-01-01",
                warehouse=str(tmp_path / "warehouse.duckdb"),
                max_planned_gb=1e-12,
            )
        )
        == 2
    )
    assert "official compressed-byte plan exceeds" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["human", "certificate", "outer", "nonfinite"])
def test_tick_archive_ingestion_preserves_reuse_failures_and_corpus_verdict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    from contextlib import nullcontext
    from simple_ai_trading import microstructure_warehouse

    items = [
        _tick_listing_fixture(
            period=f"2026-01-0{i}", url=f"https://data.binance.vision/x/{i}.zip"
        )
        for i in (1, 2, 3)
    ]
    events = []
    monkeypatch.setattr(cli, "list_archive_items", lambda **_kwargs: items)
    monkeypatch.setattr(
        microstructure_warehouse,
        "create_archive_http_session",
        lambda: nullcontext(object()),
    )

    def result(status, period):
        payload = {"status": status, "period": period}
        if mode == "nonfinite" and status == "complete":
            payload["invalid"] = float("inf")
        return SimpleNamespace(status=status, rows_read=1, asdict=lambda: payload)

    class Warehouse:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            if mode == "outer":
                raise OSError("synthetic warehouse failure")
            return self

        def __exit__(self, *_args):
            return False

        def record_official_archive_inventory(self, **_kwargs):
            return {"snapshot_id": "stable"}

        def reusable_official_archives(self, **_kwargs):
            return {"2026-01-01": result("skipped_verified_unchanged", "2026-01-01")}

        def ingest_public_archive(self, **kwargs):
            period = kwargs["period"]
            events.append(period)
            kwargs["progress"]("fixture", 1, None)
            if mode == "human" and period == "2026-01-02":
                raise OSError("synthetic individual archive failure")
            return result("complete", period)

        def corpus_certificate(self, symbol, **_kwargs):
            return {
                "symbol": symbol,
                "status": "fail",
                "reasons": ["synthetic certificate failure"],
            }

    monkeypatch.setattr(microstructure_warehouse, "MicrostructureWarehouse", Warehouse)
    full = mode == "certificate"
    assert (
        cli.command_tick_archive_sync(
            argparse.Namespace(
                symbols="BTCUSDT",
                data_types="trades",
                full_history=full,
                start_date=None if full else "2026-01-01",
                end_date=None if full else "2026-01-03",
                warehouse=str(tmp_path / "warehouse.duckdb"),
                json=mode != "human",
            )
        )
        == 2
    )
    output = capsys.readouterr()
    if mode == "outer":
        assert events == [] and "warehouse failed" in output.err
    else:
        assert events == ["2026-01-02", "2026-01-03"]
        if mode == "human":
            assert (
                "skipped_verified_unchanged" in output.out
                and "fixture: 1/?" in output.out
            )
            assert (
                "status=incomplete" in output.out
                and "synthetic individual archive failure" in output.err
            )
        elif mode == "certificate":
            report = json.loads(output.out)
            assert report["status"] == "incomplete"
            assert report["errors"][0]["error"] == "synthetic certificate failure"
        else:
            assert output.out == "" and "report failed" in output.err


def test_tick_archive_full_history_plan_uses_independent_official_coverage(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    def item(data_type: str, period: str, size: int):
        return SimpleNamespace(
            period=period,
            size_bytes=size,
            last_modified=f"{period}T01:00:00Z",
            etag="a" * 32,
            checksum_size_bytes=100,
            checksum_last_modified=f"{period}T01:00:00Z",
            checksum_etag="b" * 32,
            url=(
                "https://data.binance.vision/data/futures/um/daily/"
                f"{data_type}/BTCUSDT/BTCUSDT-{data_type}-{period}.zip"
            ),
        )

    listings = {
        "bookTicker": [
            item("bookTicker", "2023-05-16", 100),
            item("bookTicker", "2024-03-30", 200),
        ],
        "trades": [
            item("trades", "2019-09-08", 300),
            item("trades", "2026-07-09", 400),
        ],
    }
    monkeypatch.setattr(
        cli,
        "list_archive_items",
        lambda **kwargs: listings[kwargs["data_type"]],
    )

    result = cli.command_tick_archive_sync(
        argparse.Namespace(
            symbols="BTCUSDT",
            data_types="bookTicker,trades",
            start_date=None,
            end_date=None,
            full_history=True,
            available_only=False,
            plan_only=True,
            max_planned_gb=500.0,
            warehouse=str(tmp_path / "inventory.duckdb"),
            cache_root=str(tmp_path / "cache"),
            memory_limit="1GB",
            threads=1,
            timeout=10.0,
            no_retain_archive=True,
            json=True,
        )
    )

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["full_history"] is True
    assert payload["available_only"] is True
    assert payload["inventory_identity_verified"] is True
    assert payload["inventory_errors"] == []
    assert len(payload["inventory_snapshots"]) == 4
    assert [
        snapshot["verification_phase"] for snapshot in payload["inventory_snapshots"]
    ] == ["initial", "initial", "verification_refresh", "verification_refresh"]
    assert payload["planned_files"] == 4
    assert payload["missing"] == []
    by_type = {item["data_type"]: item for item in payload["coverage"]}
    assert by_type["bookTicker"]["selected_last_period"] == "2024-03-30"
    assert by_type["trades"]["selected_last_period"] == "2026-07-09"


def test_tick_corpus_audit_missing_warehouse_does_not_create_storage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "absent" / "warehouse.duckdb"
    previous = tmp_path / "audit.json"
    previous.write_bytes(b"prior audit")
    status = cli.command_tick_corpus_audit(
        argparse.Namespace(
            warehouse=str(path),
            symbols="BTCUSDT",
            data_types="trades",
            output=str(previous),
            json=True,
        )
    )
    output = capsys.readouterr()
    assert status == 2 and output.out == ""
    assert "read-only warehouse does not exist" in output.err
    assert not path.parent.exists()
    assert previous.read_bytes() == b"prior audit"


def test_tick_corpus_audit_reads_existing_warehouse_without_mutation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from simple_ai_trading.microstructure_warehouse import MicrostructureWarehouse

    path = tmp_path / "warehouse.duckdb"
    with MicrostructureWarehouse(path, memory_limit="1GB", threads=1):
        pass
    original = path.read_bytes()
    output_file = tmp_path / "audit.json"
    status = cli.command_tick_corpus_audit(
        argparse.Namespace(
            warehouse=str(path),
            symbols="BTCUSDT",
            data_types="trades",
            output=str(output_file),
            memory_limit="1GB",
            threads=1,
            json=True,
        )
    )
    report = json.loads(capsys.readouterr().out)
    assert status == 2 and report["status"] == "fail"
    assert report == json.loads(output_file.read_text(encoding="utf-8"))
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "alias",
    ["warehouse", "hardlink", ".wal", ".writer.lock", ".writer.lock.recovery", ".tmp"],
)
def test_tick_corpus_audit_rejects_output_aliases_before_opening_warehouse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    alias: str,
) -> None:
    from simple_ai_trading import microstructure_warehouse

    path = tmp_path / "warehouse.duckdb"
    path.write_bytes(b"warehouse")
    if alias == "warehouse":
        output = path
    elif alias == "hardlink":
        output = tmp_path / "alias.json"
        try:
            output.hardlink_to(path)
        except OSError as exc:
            pytest.skip(f"hard links unavailable: {exc}")
    elif alias == ".tmp":
        folder = Path(str(path) + ".tmp")
        folder.mkdir()
        output = folder / "result.json"
        output.write_bytes(b"temp")
    else:
        output = Path(str(path) + alias)
        output.write_bytes(b"companion")
    original = output.read_bytes()
    monkeypatch.setattr(
        microstructure_warehouse,
        "MicrostructureWarehouse",
        lambda *_a, **_k: pytest.fail("alias opened warehouse"),
    )
    assert (
        cli.command_tick_corpus_audit(
            argparse.Namespace(
                warehouse=str(path),
                symbols="BTCUSDT",
                data_types="trades",
                output=str(output),
            )
        )
        == 2
    )
    assert "output must not overwrite the warehouse" in capsys.readouterr().err
    assert path.read_bytes() == b"warehouse" and output.read_bytes() == original


@pytest.mark.parametrize(
    ("changes", "diagnostic"),
    [
        ({"symbols": "ALTUSDT"}, "requires supported"),
        ({"data_types": "unknown"}, "unsupported or missing data type"),
        ({"start_date": "2026-01-01"}, "provide both"),
        (
            {"start_date": "bad", "end_date": "2026-01-01"},
            "start-date must be YYYY-MM-DD",
        ),
        (
            {"start_date": "2026-01-02", "end_date": "2026-01-01"},
            "start-date must not be after end-date",
        ),
    ],
)
def test_tick_corpus_audit_validates_scope_before_opening_warehouse(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    changes: dict[str, object],
    diagnostic: str,
) -> None:
    from simple_ai_trading import microstructure_warehouse

    monkeypatch.setattr(
        microstructure_warehouse,
        "MicrostructureWarehouse",
        lambda *_a, **_k: pytest.fail("invalid scope opened warehouse"),
    )
    values = dict(symbols="BTCUSDT", data_types="trades")
    values.update(changes)
    assert cli.command_tick_corpus_audit(argparse.Namespace(**values)) == 2
    assert diagnostic in capsys.readouterr().err


@pytest.mark.parametrize(
    "mode", ["read_failure", "publication_failure", "nonfinite", "human_fail"]
)
def test_tick_corpus_audit_preserves_snapshot_and_reports_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    from simple_ai_trading import microstructure_warehouse

    events = []

    class Warehouse:
        def __init__(self, *_args, **kwargs):
            assert kwargs["read_only"] is True

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            events.append("close")

        def connect(self):
            return self

        def execute(self, statement):
            events.append(statement)

        def corpus_certificate(self, symbol, **_kwargs):
            events.append(symbol)
            if mode == "read_failure" and symbol == "ETHUSDT":
                raise OSError("synthetic audit read failure")
            result = dict(
                symbol=symbol,
                status="fail" if mode == "human_fail" else "pass",
                common_first_period=None,
                common_last_period=None,
                common_period_count=0,
                reasons=["synthetic missing evidence"] if mode == "human_fail" else [],
            )
            if mode == "nonfinite":
                result["invalid"] = float("inf")
            return result

    monkeypatch.setattr(microstructure_warehouse, "MicrostructureWarehouse", Warehouse)
    output = tmp_path / "prior.json"
    output.write_bytes(b"prior")
    if mode == "publication_failure":

        def failed(*_a, **_k):
            raise OSError("synthetic audit publication failure")

        monkeypatch.setattr(cli, "write_json_atomic", failed)
    assert (
        cli.command_tick_corpus_audit(
            argparse.Namespace(
                symbols="BTCUSDT,ETHUSDT",
                data_types="trades",
                warehouse=str(tmp_path / "warehouse.duckdb"),
                output=str(output) if mode == "publication_failure" else None,
                json=mode != "human_fail",
            )
        )
        == 2
    )
    capture = capsys.readouterr()
    assert events == ["BEGIN TRANSACTION", "BTCUSDT", "ETHUSDT", "ROLLBACK", "close"]
    if mode == "human_fail":
        assert (
            "status=fail symbols=2" in capture.out
            and "synthetic missing evidence" in capture.out
        )
    else:
        assert capture.out == ""
        assert {
            "read_failure": "synthetic audit read failure",
            "publication_failure": "publication failed",
            "nonfinite": "report failed",
        }[mode] in capture.err
    assert output.read_bytes() == b"prior"


def test_tick_corpus_audit_reports_each_symbol_and_writes_evidence(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    calls: list[
        tuple[str, tuple[str, ...], int | None, int | None, tuple[str, ...]]
    ] = []

    transactions = []

    class Warehouse:
        def __init__(self, *_args, **kwargs) -> None:
            assert kwargs["read_only"] is True

        def connect(self):
            return self

        def execute(self, statement):
            transactions.append(statement)

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def corpus_certificate(self, symbol, **kwargs):
            calls.append(
                (
                    symbol,
                    tuple(kwargs["required_data_types"]),
                    kwargs["required_start_ms"],
                    kwargs["required_end_ms"],
                    tuple(kwargs["allow_official_gap_data_types"]),
                )
            )
            return {
                "symbol": symbol,
                "status": "pass",
                "common_first_period": "2026-07-08",
                "common_last_period": "2026-07-09",
                "common_period_count": 2,
                "reasons": [],
            }

    monkeypatch.setattr(
        "simple_ai_trading.microstructure_warehouse.MicrostructureWarehouse",
        Warehouse,
    )
    output = tmp_path / "corpus-audit.json"
    result = cli.command_tick_corpus_audit(
        argparse.Namespace(
            symbols="BTCUSDT,ETHUSDT,SOLUSDT",
            data_types="bookTicker,trades,bookDepth",
            start_date="2026-07-08",
            end_date="2026-07-09",
            warehouse="warehouse.duckdb",
            cache_root="cache",
            memory_limit="1GB",
            threads=1,
            output=str(output),
            json=False,
        )
    )

    assert result == 0
    assert len(calls) == 3
    assert transactions == ["BEGIN TRANSACTION", "ROLLBACK"]
    assert calls[0][1] == ("bookTicker", "trades", "bookDepth")
    assert calls[0][2:] == (
        1_783_468_800_000,
        1_783_641_599_999,
        ("bookDepth",),
    )
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "pass"
    assert "status=pass symbols=3" in capsys.readouterr().out


def test_tick_archive_full_history_rejects_inventory_change_during_sync(
    monkeypatch,
    capsys,
) -> None:
    listing_calls = 0

    def item(period: str):
        return SimpleNamespace(
            period=period,
            size_bytes=100,
            last_modified=f"{period}T01:00:00Z",
            etag="a" * 32,
            checksum_size_bytes=100,
            checksum_last_modified=f"{period}T01:00:00Z",
            checksum_etag="b" * 32,
            url=(
                "https://data.binance.vision/data/futures/um/daily/trades/"
                f"BTCUSDT/BTCUSDT-trades-{period}.zip"
            ),
        )

    def listing(**_kwargs):
        nonlocal listing_calls
        listing_calls += 1
        return (
            [item("2026-07-08")]
            if listing_calls == 1
            else [
                item("2026-07-08"),
                item("2026-07-09"),
            ]
        )

    class Warehouse:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def record_official_archive_inventory(self, **kwargs):
            periods = tuple(value.period for value in kwargs["items"])
            return {
                "snapshot_id": "snapshot-" + "-".join(periods),
                "symbol": kwargs["symbol"],
                "data_type": kwargs["data_type"],
            }

        def reusable_official_archives(self, **_kwargs):
            return {}

        def ingest_public_archive(self, **kwargs):
            return SimpleNamespace(
                status="complete",
                rows_read=100,
                asdict=lambda: {
                    "status": "complete",
                    "symbol": kwargs["symbol"],
                    "period": kwargs["period"],
                },
            )

        def corpus_certificate(self, symbol, **kwargs):
            assert kwargs["required_data_types"] == ("trades",)
            assert kwargs["allow_official_gap_data_types"] == ()
            return {"symbol": symbol, "status": "pass", "reasons": []}

    monkeypatch.setattr(cli, "list_archive_items", listing)
    monkeypatch.setattr(
        "simple_ai_trading.microstructure_warehouse.MicrostructureWarehouse",
        Warehouse,
    )
    result = cli.command_tick_archive_sync(
        argparse.Namespace(
            symbols="BTCUSDT",
            data_types="trades",
            start_date=None,
            end_date=None,
            full_history=True,
            available_only=False,
            plan_only=False,
            plan_output=None,
            max_planned_gb=1.0,
            warehouse="warehouse.duckdb",
            cache_root="cache",
            memory_limit="1GB",
            threads=1,
            timeout=10.0,
            no_retain_archive=True,
            json=True,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 2
    assert listing_calls == 2
    assert payload["status"] == "incomplete"
    assert payload["errors"][0]["error"] == "official_inventory_changed_during_sync"


def test_tape_depth_train_remains_research_only(tmp_path, monkeypatch, capsys) -> None:
    calls: dict[str, object] = {}
    dataset = SimpleNamespace()
    metrics = SimpleNamespace(
        rows=10_000,
        direction_auc=0.60,
        spearman_information_coefficient=0.10,
        calibration_threshold_rows=100,
        calibration_threshold_long_rows=55,
        calibration_threshold_short_rows=45,
        calibration_threshold_signed_gross_bps=50.0,
    )
    artifact = SimpleNamespace(
        status="research_candidate",
        rejection_reasons=(),
        trading_authority=False,
        execution_claim=False,
        risk_level="conservative",
        model_profile="regularized",
        evaluation_metrics=metrics,
        asdict=lambda: {
            "status": "research_candidate",
            "trading_authority": False,
            "execution_claim": False,
            "model_strings": {"hidden": "value"},
        },
    )

    class Connection:
        def execute(self, _query, parameters):
            calls["latest_symbol"] = parameters[0]
            return self

        def fetchone(self):
            return (1_800_000_000_000,)

    class Warehouse:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def connect(self):
            return Connection()

    def build(_warehouse, **kwargs):
        calls["build"] = kwargs
        return dataset

    def train(value, **kwargs):
        calls["train"] = (value, kwargs)
        return artifact

    def save(value, path):
        calls["save"] = (value, Path(path))
        Path(path).write_text('{"research":true}\n', encoding="utf-8")

    monkeypatch.setattr(
        "simple_ai_trading.microstructure_warehouse.MicrostructureWarehouse",
        Warehouse,
    )
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_features.build_tape_depth_forecast_dataset",
        build,
    )
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_model.train_tape_depth_forecaster",
        train,
    )
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_model.save_tape_depth_model_artifact",
        save,
    )
    output = tmp_path / "tape-depth.json"

    result = cli.command_tape_depth_train(
        argparse.Namespace(
            symbol="BTCUSDT",
            warehouse="ticks.duckdb",
            cache_root="cache",
            output=str(output),
            window_days=180,
            end_date=None,
            horizon_seconds=60,
            total_latency_ms=750,
            decision_cadence_seconds=5,
            maximum_depth_age_ms=60_000,
            risk_level="conservative",
            compute_backend="cpu",
            minimum_segment_rows=2_000,
            maximum_rows=5_000_000,
            memory_limit="1GB",
            threads=1,
            json=False,
        )
    )

    assert result == 0
    assert calls["latest_symbol"] == "BTCUSDT"
    assert calls["build"]["symbol"] == "BTCUSDT"  # type: ignore[index]
    assert calls["train"][0] is dataset  # type: ignore[index]
    assert calls["save"] == (artifact, output)
    rendered = capsys.readouterr().out
    assert "trading_authority=false" in rendered
    assert "execution_claim=false" in rendered


def test_tape_depth_prequential_plan_is_cli_and_windows_ready(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    calls: dict[str, object] = {}

    class Warehouse:
        def __init__(self, *_args, **kwargs) -> None:
            calls["warehouse_options"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

    def run(warehouse, **kwargs):
        calls["run"] = (warehouse, kwargs)
        return {
            "plan_only": True,
            "trading_authority": False,
            "execution_claim": False,
            "total_folds": 6,
        }

    monkeypatch.setattr(
        "simple_ai_trading.microstructure_warehouse.MicrostructureWarehouse",
        Warehouse,
    )
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_prequential.run_tape_depth_prequential",
        run,
    )

    result = cli.command_tape_depth_prequential(
        argparse.Namespace(
            symbols="BTCUSDT,ETHUSDT,SOLUSDT",
            warehouse="ticks.duckdb",
            cache_root="cache",
            output_dir=str(tmp_path),
            training_window_days=730,
            tuning_window_days=30,
            calibration_window_days=30,
            evaluation_window_days=90,
            horizon_seconds=60,
            total_latency_ms=750,
            decision_cadence_seconds=20,
            maximum_depth_age_ms=60_000,
            maximum_rows=5_000_000,
            max_folds=2,
            risk_level="conservative",
            compute_backend="directml",
            minimum_segment_rows=10_000,
            memory_limit="8GB",
            threads=8,
            plan_only=True,
            json=False,
        )
    )

    assert result == 0
    run_options = calls["run"][1]  # type: ignore[index]
    assert run_options["symbols"] == ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    assert run_options["compute_backend"] == "directml"
    assert run_options["maximum_cached_rows"] == 15_000_000
    assert run_options["dataset_cache"] is True
    assert run_options["study_stage"] == "development"
    assert run_options["selection_lock"] is None
    assert run_options["plan_only"] is True
    assert "folds=6" in capsys.readouterr().out


def test_tape_depth_select_command_is_fail_closed(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    calls: dict[str, object] = {}

    def select(paths, **kwargs):
        calls["paths"] = paths
        calls["options"] = kwargs
        return {
            "status": "winner_frozen",
            "declared_trial_count": 2,
            "selected_trial": "regularized/core",
            "profitability_claim": False,
            "trading_authority": False,
        }

    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_and_select_tape_depth_reports",
        select,
    )
    output = tmp_path / "selection.json"
    result = cli.command_tape_depth_select(
        argparse.Namespace(
            report=["regularized.json", "balanced.json"],
            design="design.json",
            output=str(output),
            json=False,
        )
    )

    assert result == 0
    assert calls["paths"] == ("regularized.json", "balanced.json")
    assert calls["options"] == {
        "output": str(output),
        "design_path": "design.json",
    }
    rendered = capsys.readouterr().out
    assert "selected=regularized/core" in rendered
    assert "profitability_claim=false trading_authority=false" in rendered


def test_tape_depth_design_command_writes_precommitted_candidate_set(
    tmp_path,
    capsys,
) -> None:
    output = tmp_path / "design.json"
    result = cli.command_tape_depth_design(
        argparse.Namespace(
            risk_level="conservative",
            sampled_count=6,
            seed=17,
            output=str(output),
            json=False,
        )
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert result == 0
    assert payload["trial_burden"] == 9
    assert payload["anchor_count"] == 3
    assert len(payload["design_sha256"]) == 64
    assert "trials=9" in capsys.readouterr().out


def test_tape_depth_study_command_plans_without_opening_warehouse(
    tmp_path,
    capsys,
) -> None:
    design_path = tmp_path / "design.json"
    assert (
        cli.command_tape_depth_design(
            argparse.Namespace(
                risk_level="conservative",
                sampled_count=4,
                seed=19,
                output=str(design_path),
                json=False,
            )
        )
        == 0
    )
    capsys.readouterr()

    result = cli.command_tape_depth_study(
        argparse.Namespace(
            symbols="BTCUSDT,ETHUSDT,SOLUSDT",
            design=str(design_path),
            output_dir=str(tmp_path / "study"),
            plan_only=True,
            json=False,
        )
    )

    assert result == 0
    payload = json.loads(
        (tmp_path / "study" / "study-plan.json").read_text(encoding="utf-8")
    )
    assert payload["status"] == "planned_research_only"
    assert payload["completed_candidates"] == 0
    assert (
        "profitability_claim=false trading_authority=false" in capsys.readouterr().out
    )


def test_tape_depth_confirm_command_is_fail_closed(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    calls: dict[str, object] = {}

    def confirm(**kwargs):
        calls.update(kwargs)
        return {
            "status": "confirmed_forecast_candidate",
            "selected_trial": "regularized/core",
            "profitability_claim": False,
            "trading_authority": False,
        }

    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_and_confirm_tape_depth_report",
        confirm,
    )
    output = tmp_path / "confirmation.json"
    result = cli.command_tape_depth_confirm(
        argparse.Namespace(
            selection="selection.json",
            report="winner.json",
            output=str(output),
            json=False,
        )
    )

    assert result == 0
    assert calls == {
        "selection_path": "selection.json",
        "report_path": "winner.json",
        "output": str(output),
    }
    rendered = capsys.readouterr().out
    assert "selected=regularized/core" in rendered
    assert "profitability_claim=false trading_authority=false" in rendered


def test_tape_depth_selection_commands_render_json_and_fail_closed(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    def fail(*_args, **_kwargs):
        raise ValueError("invalid evidence")

    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_and_select_tape_depth_reports",
        fail,
    )
    assert (
        cli.command_tape_depth_select(
            argparse.Namespace(
                report=["bad.json"],
                design="design.json",
                output=str(tmp_path / "s"),
                json=False,
            )
        )
        == 2
    )
    assert "invalid evidence" in capsys.readouterr().err

    selection = {
        "status": "winner_frozen",
        "declared_trial_count": 1,
        "selected_trial": "regularized/core",
    }
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_and_select_tape_depth_reports",
        lambda *_args, **_kwargs: selection,
    )
    assert (
        cli.command_tape_depth_select(
            argparse.Namespace(
                report=["ok.json"],
                design="design.json",
                output=str(tmp_path / "s"),
                json=True,
            )
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == selection

    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_and_confirm_tape_depth_report",
        fail,
    )
    confirm_args = argparse.Namespace(
        selection="selection.json",
        report="report.json",
        output=str(tmp_path / "c"),
        json=False,
    )
    assert cli.command_tape_depth_confirm(confirm_args) == 2
    assert "invalid evidence" in capsys.readouterr().err

    confirmation = {
        "status": "confirmed_forecast_candidate",
        "selected_trial": "regularized/core",
    }
    monkeypatch.setattr(
        "simple_ai_trading.tape_depth_comparison.load_and_confirm_tape_depth_report",
        lambda **_kwargs: confirmation,
    )
    confirm_args.json = True
    assert cli.command_tape_depth_confirm(confirm_args) == 0
    assert json.loads(capsys.readouterr().out) == confirmation


def test_command_report_renders_dashboard_and_readiness(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(api_key="secret-key", api_secret="secret-value"))
    save_strategy(StrategyConfig())
    monkeypatch.setattr(
        cli,
        "_readiness_report",
        lambda **_kwargs: (False, ["[fix] training data: missing"]),
    )
    monkeypatch.setattr(
        cli,
        "_account_overview_lines",
        lambda _runtime: ["Account overview", "USDC: free=100 locked=0"],
    )

    assert (
        cli.command_report(
            argparse.Namespace(
                account=True,
                doctor=True,
                online=True,
                input="data/historical_market.json",
                model="data/model.json",
            )
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "Session" in output
    assert "USDC: free=100 locked=0" in output
    assert "Readiness report (fix)" in output
    assert "secret-key" not in output
    assert "secret-value" not in output

    save_runtime(RuntimeConfig())
    assert (
        cli.command_report(
            argparse.Namespace(
                account=True,
                doctor=False,
                online=False,
                input="data/historical_market.json",
                model="data/model.json",
            )
        )
        == 2
    )
    assert (
        "Full report account section requires Binance API key"
        in capsys.readouterr().err
    )

    save_runtime(RuntimeConfig(api_key="secret-key", api_secret="secret-value"))
    monkeypatch.setattr(
        cli,
        "_account_overview_lines",
        lambda _runtime: ["Account balances failed: bad signature"],
    )
    assert (
        cli.command_report(
            argparse.Namespace(
                account=True,
                doctor=False,
                online=False,
                input="data/historical_market.json",
                model="data/model.json",
            )
        )
        == 2
    )
    assert "Account balances failed: bad signature" in capsys.readouterr().out

    plain = cli._render_operator_report(
        with_account=False,
        doctor=False,
        online=False,
        input_path="data/historical_market.json",
        model_path="data/model.json",
    )
    assert "Readiness report" not in plain


def test_command_audit_success_and_load_failure(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())

    class _Report:
        ok = True
        checks = ()
        raw_candles = 0
        clean_candles = 0
        feature_rows = 0
        duplicate_open_times = 0
        gap_count = 0
        max_feature_delta = 0.0

    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: _simple_candles()
    )
    monkeypatch.setattr(
        "simple_ai_trading.audit.build_audit_report",
        lambda *_args, **_kwargs: _Report(),
    )
    monkeypatch.setattr(
        "simple_ai_trading.audit.render_audit_report", lambda _report: "audit ok"
    )

    assert cli.command_audit(argparse.Namespace(input="i.json", model="m.json")) == 0
    assert "audit ok" in capsys.readouterr().out

    class _BadReport(_Report):
        ok = False

    monkeypatch.setattr(
        "simple_ai_trading.audit.build_audit_report",
        lambda *_args, **_kwargs: _BadReport(),
    )
    assert cli.command_audit(argparse.Namespace(input="i.json", model="m.json")) == 2

    monkeypatch.setattr(cli, "_load_rows_for_command", lambda *_args, **_kwargs: None)
    assert cli.command_audit(argparse.Namespace(input="bad.json", model="m.json")) == 2


def test_command_prepare_success_failure_and_validation(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="15m"))
    calls: list[tuple[str, argparse.Namespace]] = []

    def step(name: str, code: int = 0):
        def _step(args: argparse.Namespace) -> int:
            calls.append((name, args))
            return code

        return _step

    monkeypatch.setattr(cli, "command_fetch", step("fetch"))
    monkeypatch.setattr(cli, "command_train", step("train"))
    monkeypatch.setattr(cli, "command_evaluate", step("evaluate"))
    monkeypatch.setattr(cli, "command_backtest", step("backtest"))
    monkeypatch.setattr(cli, "command_audit", step("audit"))
    monkeypatch.setattr(cli, "command_doctor", step("doctor"))

    args = argparse.Namespace(
        historical=str(tmp_path / "history.json"),
        model=str(tmp_path / "model.json"),
        limit=25,
        preset="quick",
        epochs=9,
        seed=3,
        start_cash=500.0,
        online_doctor=True,
    )
    assert cli.command_prepare(args) == 0
    assert [name for name, _args in calls] == [
        "fetch",
        "train",
        "evaluate",
        "backtest",
        "audit",
        "doctor",
    ]
    assert calls[1][1].preset == "custom"
    assert calls[1][1].requested_preset == "quick"
    assert calls[1][1].epochs == 9
    assert calls[1][1].learning_rate == 0.05
    assert calls[1][1].l2_penalty == 1e-4
    assert calls[1][1].walk_forward is False
    assert calls[2][1].calibrate_threshold is False
    assert calls[-2][1].model == str(tmp_path / "model.json")
    assert calls[-1][1].online is True

    calls.clear()
    monkeypatch.setattr(cli, "command_train", step("train", 2))
    assert cli.command_prepare(args) == 2
    assert [name for name, _args in calls] == ["fetch", "train"]
    assert "Prepare stopped at Train AI model" in capsys.readouterr().err

    bad = argparse.Namespace(**{**vars(args), "limit": 0})
    assert cli.command_prepare(bad) == 2
    assert "Prepare settings invalid" in capsys.readouterr().err
    for field, value in (
        ("batch_size", 0),
        ("epochs", 0),
        ("seed", -1),
        ("learning_rate", 0.0),
        ("l2_penalty", -0.1),
        ("start_cash", 0.0),
        ("walk_forward_train", 1),
        ("walk_forward_test", 0),
        ("walk_forward_step", 0),
    ):
        bad = argparse.Namespace(**{**vars(args), field: value})
        assert cli.command_prepare(bad) == 2
        assert "Prepare settings invalid" in capsys.readouterr().err


def test_training_preset_helper_and_invalid_command(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cli._parse_optional_form_bool("") is None
    assert cli._parse_optional_form_bool("yes") is True
    assert cli._parse_optional_form_bool("no") is False
    with pytest.raises(ValueError, match="Expected yes/no/blank"):
        cli._parse_optional_form_bool("maybe")

    custom = cli._apply_training_preset(
        argparse.Namespace(
            preset="custom",
            epochs=999,
            walk_forward=True,
            walk_forward_train=1,
            walk_forward_test=1,
            walk_forward_step=1,
            calibrate_threshold=True,
        )
    )
    assert custom.epochs == 999
    quick = cli._apply_training_preset(
        argparse.Namespace(
            preset="quick", epochs=999, walk_forward=True, calibrate_threshold=True
        )
    )
    assert quick.epochs == 80
    assert quick.walk_forward is False
    balanced = cli._apply_training_preset(argparse.Namespace(preset="balanced"))
    assert balanced.walk_forward is True
    assert balanced.walk_forward_test == 60
    thorough = cli._apply_training_preset(argparse.Namespace(preset="thorough"))
    assert thorough.epochs == 350
    assert thorough.walk_forward_train == 360
    with pytest.raises(ValueError):
        cli._apply_training_preset(argparse.Namespace(preset="wild"))

    assert (
        cli.command_train(argparse.Namespace(input="x", output="y", preset="wild")) == 2
    )
    assert "Training settings invalid" in capsys.readouterr().err


def test_clamp_and_direction_helpers() -> None:
    assert cli._clamp(1.2, 0.0, 1.0) == 1.0
    assert cli._clamp(-0.2, 0.0, 1.0) == 0.0
    cfg = StrategyConfig(signal_threshold=0.55)
    assert cli._score_to_direction(0.60, cfg, "spot") == 1
    assert cli._score_to_direction(0.40, cfg, "spot") == 0
    assert cli._score_to_direction(0.56, cfg, "futures") == 1
    assert cli._score_to_direction(0.40, cfg, "futures") == -1
    assert cli._score_to_direction(0.50, cfg, "futures") == 0
    assert (
        cli._score_to_direction(
            0.50, cfg, "futures", threshold=0.50, short_threshold=0.50
        )
        == 0
    )
    assert cli._score_to_direction(0.10, cfg, "futures") == -1
    assert (
        cli._score_to_direction(
            0.10,
            cfg,
            "futures",
            threshold=0.55,
            short_threshold=None,
            side_thresholds_explicit=True,
        )
        == 0
    )


def test_resolve_futures_leverage(monkeypatch) -> None:
    runtime = RuntimeConfig(
        market_type="futures", api_key="k", api_secret="s", symbol="BTCUSDC"
    )
    cfg = StrategyConfig(leverage=50.0)

    fake = _FakeClient()

    def build_client(_runtime):
        return fake

    monkeypatch.setattr(cli, "_build_client", build_client)
    assert cli._resolve_futures_leverage(runtime, cfg) == 10.0

    runtime_no_key = RuntimeConfig(market_type="futures", api_key="", api_secret="")
    assert cli._resolve_futures_leverage(runtime_no_key, cfg) == 20.0

    runtime_spot = RuntimeConfig(market_type="spot")
    assert cli._resolve_futures_leverage(runtime_spot, cfg) == 1.0


def test_entry_leverage_for_notional_uses_live_notional_bracket() -> None:
    class _BracketClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, float]] = []

        def get_max_leverage_for_notional(self, symbol: str, notional: float) -> int:
            self.calls.append((symbol, notional))
            return 8

    client = _BracketClient()
    runtime = RuntimeConfig(market_type="futures", symbol="BTCUSDC")

    assert (
        cli._entry_leverage_for_notional(
            client, runtime, 20.0, 2_500.0, effective_dry_run=False
        )
        == 8.0
    )
    assert client.calls == [("BTCUSDC", 2_500.0)]
    assert (
        cli._entry_leverage_for_notional(
            client, runtime, 20.0, 2_500.0, effective_dry_run=True
        )
        == 20.0
    )
    assert client.calls == [("BTCUSDC", 2_500.0)]
    assert (
        cli._entry_leverage_for_notional(
            client,
            RuntimeConfig(market_type="spot"),
            20.0,
            2_500.0,
            effective_dry_run=False,
        )
        == 1.0
    )
    with pytest.raises(BinanceAPIError, match="positive entry notional"):
        cli._entry_leverage_for_notional(
            client, runtime, 20.0, 0.0, effective_dry_run=False
        )


def test_build_client_forwards_runtime_request_window(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _Client:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(cli, "BinanceClient", _Client)
    cli._build_client(
        RuntimeConfig(api_key="k", api_secret="s", recv_window_ms=9000, demo=True)
    )
    assert captured["recv_window_ms"] == 9000
    assert captured["max_calls_per_minute"] == 1100
    assert captured["demo"] is True


@pytest.mark.parametrize("clock", ["1000.5", 1_001, str(1 << 63)])
def test_api_budget_rejects_an_invalid_or_future_cache_clock(clock: object) -> None:
    assert (
        api_budget_cli.api_budget_snapshot_age_ms(
            {"generated_at_ms": clock}, now_ms=1_000
        )
        is None
    )
    assert not api_budget_cli.api_budget_snapshot_is_fresh(
        {"generated_at_ms": clock}, now_ms=1_000
    )


def test_api_budget_cache_age_retains_large_exact_clocks() -> None:
    observed = 9_007_199_254_740_993
    assert (
        api_budget_cli.api_budget_snapshot_age_ms(
            {"generated_at_ms": observed}, now_ms=observed + 1
        )
        == 1
    )


def test_api_budget_cache_lookup_preserves_a_missing_database(tmp_path: Path) -> None:
    db = tmp_path / "market.sqlite"
    assert api_budget_cli.read_api_budget_cache(db, "spot") is None
    assert not db.exists()


def test_api_budget_rejects_conflicting_cache_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from simple_ai_trading import entrypoint

    with pytest.raises(SystemExit) as failure:
        entrypoint._parse_args(["api-budget", "--cached-only", "--refresh"])
    assert failure.value.code == 2
    capsys.readouterr()

    def unexpected_client(_runtime):
        pytest.fail("Conflicting API budget arguments created a client")

    monkeypatch.setattr(cli, "_build_client", unexpected_client)
    db = tmp_path / "market.sqlite"
    args = argparse.Namespace(db=db, refresh=True, cached_only=True)
    assert cli.command_api_budget(args) == 2
    assert "--cached-only and --refresh cannot be combined" in capsys.readouterr().err
    assert not db.exists()


@pytest.mark.parametrize("force_refresh", [False, True])
def test_api_budget_refresh_failure_preserves_the_original_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    force_refresh: bool,
) -> None:
    db = tmp_path / "market.sqlite"
    cached = {"status": "ok", "generated_at_ms": 1, "market_type": "spot", "lines": []}
    with MarketDataStore(db) as store:
        assert (
            store.insert_api_rate_limit_snapshot("binance", "spot", cached, ts_ms=1)
            == 1
        )
    monkeypatch.setattr(
        cli, "load_runtime", lambda **_kwargs: RuntimeConfig(market_type="spot")
    )

    def offline(_runtime):
        raise OSError("venue unavailable")

    monkeypatch.setattr(cli, "_build_client", offline)
    args = argparse.Namespace(db=db, refresh=force_refresh, json=True)
    assert cli.command_api_budget(args) == (2 if force_refresh else 0)
    result = capsys.readouterr()
    if force_refresh:
        assert result.out == ""
        assert "API budget refresh failed: venue unavailable" in result.err
    else:
        assert json.loads(result.out) == cached
        assert "using cached sample" in result.err
    with MarketDataStore(db) as store:
        assert store.latest_api_rate_limit_snapshot() == cached


@pytest.mark.parametrize("fail_observation", [False, True])
def test_api_budget_refresh_closes_its_public_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fail_observation: bool,
) -> None:
    operations: list[str] = []

    class PublicBudgetClient:
        def __init__(self) -> None:
            self.session = SimpleNamespace(close=lambda: operations.append("close"))

        def get_exchange_info(self):
            operations.append("observe")
            if fail_observation:
                raise OSError("synthetic observation failure")
            return {"rateLimits": []}

    monkeypatch.setattr(
        cli, "load_runtime", lambda **_kwargs: RuntimeConfig(market_type="spot")
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: PublicBudgetClient())
    db = tmp_path / "market.sqlite"
    args = argparse.Namespace(db=db, refresh=True, json=True)

    assert cli.command_api_budget(args) == (2 if fail_observation else 0)
    assert operations == ["observe", "close"]
    output = capsys.readouterr()
    if fail_observation:
        assert output.out == ""
        assert "synthetic observation failure" in output.err
        assert not db.exists()
    else:
        assert json.loads(output.out)["market_type"] == "spot"
        assert db.is_file()


def test_api_budget_refresh_survives_an_unreadable_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db = tmp_path / "market.sqlite"
    damaged = b"unreadable sqlite data"
    db.write_bytes(damaged)
    monkeypatch.setattr(
        cli, "load_runtime", lambda **_kwargs: RuntimeConfig(market_type="spot")
    )
    requests: list[bool] = []

    class PublicBudgetClient:
        last_request_info = {"rate_limit_headers": {"X-MBX-USED-WEIGHT-1M": "12"}}

        def get_exchange_info(self):
            requests.append(True)
            return {
                "rateLimits": [
                    {
                        "rateLimitType": "REQUEST_WEIGHT",
                        "interval": "MINUTE",
                        "intervalNum": 1,
                        "limit": 1_200,
                    }
                ]
            }

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: PublicBudgetClient())
    assert (
        cli.command_api_budget(argparse.Namespace(db=db, refresh=True, json=True)) == 0
    )
    (line,) = json.loads(capsys.readouterr().out)["lines"]
    assert line["remaining"] == 1_188
    assert requests == [True]
    assert db.read_bytes() == damaged


@pytest.mark.parametrize(
    "broken",
    [
        pytest.param("{broken", id="invalid-json"),
        pytest.param("[" * 20_000 + "null" + "]" * 20_000, id="nested-array"),
        pytest.param('{"retry_after_seconds":NaN}', id="nan"),
        pytest.param('{"lines":[{"remaining":-Infinity}]}', id="infinity"),
        pytest.param('{"retry_after_seconds":1e400}', id="overflow"),
        pytest.param('{"generated_at_ms":2,"generated_at_ms":1}', id="duplicate-clock"),
        pytest.param(
            '{"lines":[{"remaining":1,"remaining":1200}]}', id="duplicate-counter"
        ),
    ],
)
def test_api_budget_cached_only_skips_the_unusable_latest_snapshot(
    tmp_path: Path, monkeypatch, capsys, broken: str
) -> None:
    db = tmp_path / "market.sqlite"
    with MarketDataStore(db) as store:
        store.insert_api_rate_limit_snapshot(
            "binance", "spot", {"generated_at_ms": 1}, ts_ms=1
        )
        store.insert_api_rate_limit_snapshot(
            "binance", "spot", {"generated_at_ms": 2}, ts_ms=2
        )
        conn = store.connect()
        conn.execute(
            "UPDATE api_rate_limit_snapshots SET payload_json = ? WHERE ts_ms = 2",
            (broken,),
        )
        conn.commit()
    monkeypatch.setattr(
        cli, "load_runtime", lambda **_kwargs: RuntimeConfig(market_type="spot")
    )

    def unexpected_refresh(*_args):
        pytest.fail("cached-only budget reporting attempted a refresh")

    monkeypatch.setattr(api_budget_cli, "_refresh_report", unexpected_refresh)
    args = argparse.Namespace(db=db, cached_only=True, json=True)

    assert cli.command_api_budget(args) == 0
    assert json.loads(capsys.readouterr().out) == {}
    with MarketDataStore(db, read_only=True) as store:
        retained = (
            store.connect()
            .execute("SELECT payload_json FROM api_rate_limit_snapshots ORDER BY ts_ms")
            .fetchall()
        )
    assert [row["payload_json"] for row in retained] == [
        '{"generated_at_ms": 1}',
        broken,
    ]


def test_explicit_api_budget_refresh_skips_reading_the_cache(
    tmp_path, monkeypatch, capsys
):
    db = tmp_path / "market.sqlite"
    fresh = {"generated_at_ms": 10, "lines": [], "status": "ok"}
    observations = []

    def unexpected_read(*_args):
        pytest.fail("explicit budget refresh read the old cache")

    def refresh(runtime, market, path):
        observations.append((runtime.market_type, market, path))
        return SimpleNamespace(asdict=lambda: fresh)

    monkeypatch.setattr(
        cli, "load_runtime", lambda **_kwargs: RuntimeConfig(market_type="spot")
    )
    monkeypatch.setattr(api_budget_cli, "read_api_budget_cache", unexpected_read)
    monkeypatch.setattr(api_budget_cli, "_refresh_report", refresh)

    assert (
        cli.command_api_budget(argparse.Namespace(db=db, refresh=True, json=True)) == 0
    )
    assert json.loads(capsys.readouterr().out) == fresh
    assert observations == [("spot", "spot", db)]


def test_command_api_budget_auto_refreshes_stale_cache(
    tmp_path, monkeypatch, capsys
) -> None:
    db = tmp_path / "market.sqlite"
    with MarketDataStore(db) as store:
        store.insert_api_rate_limit_snapshot(
            "binance",
            "spot",
            {
                "status": "ok",
                "generated_at_ms": 1_000,
                "market_type": "spot",
                "lines": [],
            },
            ts_ms=1_000,
        )
    save_runtime(RuntimeConfig(market_type="spot"))

    class BudgetClient:
        last_request_info = {"rate_limit_headers": {"X-MBX-USED-WEIGHT-1M": "12"}}

        def get_exchange_info(self):
            return {
                "rateLimits": [
                    {
                        "rateLimitType": "REQUEST_WEIGHT",
                        "interval": "MINUTE",
                        "intervalNum": 1,
                        "limit": 1200,
                    }
                ]
            }

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: BudgetClient())
    monkeypatch.setattr(cli.time, "time", lambda: 1_000_000.0)

    args = argparse.Namespace(
        db=str(db),
        market=None,
        refresh=False,
        cached_only=False,
        max_age_seconds=90,
        compact=True,
        json=False,
    )
    assert cli.command_api_budget(args) == 0

    assert "remaining=1188/1200" in capsys.readouterr().out
    with MarketDataStore(db) as store:
        latest = store.latest_api_rate_limit_snapshot("binance", "spot")
    assert latest is not None
    assert "1188" in str(latest)


def _supply_archive_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli,
        "archive_listing_items_by_url",
        lambda urls: {url: SimpleNamespace(size_bytes=1) for url in urls},
    )


@pytest.mark.parametrize("budget", [float("nan"), float("inf"), -1.0, 1e308, True])
def test_archive_sync_rejects_invalid_budget_before_listing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    budget: object,
) -> None:
    def unexpected(*_args, **_kwargs):
        pytest.fail("invalid budget reached archive listing or ranking")

    monkeypatch.setattr(cli, "list_archive_urls", unexpected)
    monkeypatch.setattr(cli, "BinanceClient", unexpected)
    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                symbol="BTCUSDC",
                interval="1m",
                market="spot",
                db=str(tmp_path / "market.sqlite"),
                max_planned_gb=budget,
                plan_only=True,
            )
        )
        == 2
    )
    assert "max-planned-gb must be finite and nonnegative" in capsys.readouterr().err
    assert not (tmp_path / "market.sqlite").exists()


@pytest.mark.parametrize("alias", ["database", "hardlink", "-wal", "-shm", "-journal"])
def test_archive_sync_preserves_database_and_companion_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    alias: str,
) -> None:
    db = tmp_path / "market.sqlite"
    db.write_bytes(b"original database")
    if alias == "database":
        progress = db
    elif alias == "hardlink":
        progress = tmp_path / "alias.json"
        try:
            progress.hardlink_to(db)
        except OSError as exc:
            pytest.skip(f"hard links unavailable: {exc}")
    else:
        progress = Path(str(db) + alias)
        progress.write_bytes(b"original companion")
    original = progress.read_bytes()
    monkeypatch.setattr(
        cli,
        "list_archive_urls",
        lambda **_kwargs: pytest.fail("overlapping output reached listing"),
    )
    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                symbol="BTCUSDC",
                interval="1m",
                market="spot",
                db=str(db),
                progress_path=str(progress),
                plan_only=True,
            )
        )
        == 2
    )
    assert "progress path must not overwrite the database" in capsys.readouterr().err
    assert db.read_bytes() == b"original database"
    assert progress.read_bytes() == original


def test_archive_sync_positive_subbyte_limit_never_disables_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    url = "https://data.binance.vision/x/BTCUSDC-1m-2026-01.zip"
    monkeypatch.setattr(cli, "list_archive_urls", lambda **_kwargs: [url])
    monkeypatch.setattr(
        cli,
        "archive_listing_items_by_url",
        lambda _urls: {url: SimpleNamespace(size_bytes=2)},
    )
    monkeypatch.setattr(
        cli,
        "ingest_archive_urls",
        lambda **_kwargs: pytest.fail("byte cap reached ingestion"),
    )
    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                symbol="BTCUSDC",
                interval="1m",
                market="spot",
                db=str(tmp_path / "market.sqlite"),
                max_planned_gb=1e-12,
                json=True,
            )
        )
        == 2
    )
    result = json.loads(capsys.readouterr().out)
    assert result["max_planned_bytes"] == 1
    assert result["errors"] == [
        {"symbol": "*", "error": "planned_bytes_exceeds_max:2/1"}
    ]


@pytest.mark.parametrize("fail", [False, True])
def test_archive_sync_closes_public_ranking_client_before_followup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fail: bool,
) -> None:
    events = []
    client = SimpleNamespace(
        session=SimpleNamespace(close=lambda: events.append("close"))
    )
    monkeypatch.setattr(cli, "BinanceClient", lambda *_args, **_kwargs: client)

    def rank(*_args, **_kwargs):
        events.append("rank")
        if fail:
            raise OSError("synthetic ranking failure")
        return [SimpleNamespace(symbol="BTCUSDC")]

    def list_urls(**_kwargs):
        assert events == ["rank", "close"]
        events.append("list")
        return ["https://data.binance.vision/x/BTCUSDC-1m-2026-01.zip"]

    monkeypatch.setattr(cli, "select_top_liquidity_symbols", rank)
    monkeypatch.setattr(cli, "list_archive_urls", list_urls)
    status = cli.command_archive_sync(
        argparse.Namespace(
            top_symbols=1,
            quote_asset="USDC",
            interval="1m",
            market="spot",
            db=str(tmp_path / "market.sqlite"),
            plan_only=True,
            json=True,
        )
    )
    result = capsys.readouterr()
    assert status == (2 if fail else 0)
    if fail:
        assert events == ["rank", "close"]
        assert "synthetic ranking failure" in result.err
    else:
        assert events == ["rank", "close", "list"]
        assert json.loads(result.out)["symbols"] == ["BTCUSDC"]


def test_archive_sync_bounds_configuration_failure_before_listing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def bad_runtime():
        raise ValueError("synthetic archive profile failure")

    monkeypatch.setattr(cli, "load_runtime", bad_runtime)
    monkeypatch.setattr(
        cli,
        "list_archive_urls",
        lambda **_kwargs: pytest.fail("bad profile reached listing"),
    )
    assert cli.command_archive_sync(argparse.Namespace(symbol="BTCUSDC")) == 2
    assert "synthetic archive profile failure" in capsys.readouterr().err


def test_archive_sync_stops_after_storage_failure_and_reports_partial_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _supply_archive_sizes(monkeypatch)
    import sqlite3

    events = []
    monkeypatch.setattr(
        cli,
        "list_archive_urls",
        lambda **kwargs: [
            f"https://data.binance.vision/x/{kwargs['symbol']}-1m-2026-01.zip"
        ],
    )

    def ingest(**kwargs):
        events.append(kwargs["symbol"])
        raise sqlite3.OperationalError("synthetic database failure")

    monkeypatch.setattr(cli, "ingest_archive_urls", ingest)
    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                symbols="BTCUSDC,ETHUSDC",
                interval="1m",
                market="spot",
                db=str(tmp_path / "market.sqlite"),
                json=True,
            )
        )
        == 2
    )
    result = json.loads(capsys.readouterr().out)
    assert events == ["BTCUSDC"]
    assert result["status"] == "warn"
    assert result["planned_files"] == 2
    assert result["errors"] == [
        {"symbol": "BTCUSDC", "error": "ingest_failed:synthetic database failure"}
    ]


@pytest.mark.parametrize("invalid_size", [None, 0, -1, 0.5, True, 2**63])
@pytest.mark.parametrize("mode", ["plan", "bounded", "unlimited"])
def test_archive_sync_qualifies_unknown_listing_sizes_before_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    invalid_size: object,
    mode: str,
) -> None:
    from simple_ai_trading.binance_archive import ArchiveIngestResult

    first = "https://data.binance.vision/x/BTCUSDC-1m-2026-01.zip"
    second = first.replace("2026-01", "2026-02")
    metadata = {first: SimpleNamespace(size_bytes=123)}
    if invalid_size is not None:
        metadata[second] = SimpleNamespace(size_bytes=invalid_size)
    monkeypatch.setattr(cli, "list_archive_urls", lambda **_kwargs: [first, second])
    monkeypatch.setattr(cli, "archive_listing_items_by_url", lambda _urls: metadata)
    ingested = []

    def ingest(**kwargs):
        ingested.extend(kwargs["urls"])
        return [
            ArchiveIngestResult(
                url,
                "BTCUSDC",
                "spot",
                "1m",
                "klines",
                "fixture",
                "complete",
                1,
                1,
                1,
                "",
            )
            for url in kwargs["urls"]
        ]

    monkeypatch.setattr(cli, "ingest_archive_urls", ingest)
    status = cli.command_archive_sync(
        argparse.Namespace(
            symbol="BTCUSDC",
            interval="1m",
            market="spot",
            db=str(tmp_path / "market.sqlite"),
            plan_only=mode == "plan",
            max_planned_gb=0 if mode == "unlimited" else 1,
            json=True,
        )
    )
    report = json.loads(capsys.readouterr().out)
    assert report["planned_files"] == 2
    assert report["planned_bytes"] == 123
    assert report["unknown_selected_size_files"] == 1
    assert report["archive_plans"][0]["size_metadata_complete"] is False
    if mode == "bounded":
        assert status == 2 and ingested == []
        assert report["errors"] == [
            {"symbol": "*", "error": "planned_bytes_unavailable:1"}
        ]
    else:
        assert status == 0
        assert ingested == ([first, second] if mode == "unlimited" else [])


def test_archive_sync_reports_incompatible_aggregate_interval_before_io(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        cli,
        "list_archive_urls",
        lambda **_kwargs: pytest.fail("invalid interval reached listing"),
    )
    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                symbol="BTCUSDC", interval="1m", market="spot", data_type="aggTrades"
            )
        )
        == 2
    )
    assert "aggTrades ingestion emits 1s candles" in capsys.readouterr().err


@pytest.mark.parametrize("outcome", ["selected", "none", "shortfall"])
def test_archive_sync_reports_ranked_history_rejections_and_shortfalls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    outcome: str,
) -> None:
    def rank(*_args, **_kwargs):
        symbols = (
            ["ALTUSDC", "BTCUSDC"]
            if outcome == "none"
            else ["ALTUSDC", "BTCUSDC", "ETHUSDC", "SOLUSDC"]
        )
        return [SimpleNamespace(symbol=symbol) for symbol in symbols]

    def list_urls(**kwargs):
        if kwargs["symbol"] == "BTCUSDC":
            raise OSError("synthetic listing failure")
        return [f"https://data.binance.vision/x/{kwargs['symbol']}-1m-2026-01.zip"]

    monkeypatch.setattr(cli, "BinanceClient", lambda *_a, **_k: object())
    monkeypatch.setattr(cli, "select_top_liquidity_symbols", rank)
    monkeypatch.setattr(cli, "list_archive_urls", list_urls)
    status = cli.command_archive_sync(
        argparse.Namespace(
            top_symbols=3 if outcome == "shortfall" else 1,
            quote_asset="USDC",
            interval="1m",
            market="spot",
            db=str(tmp_path / "market.sqlite"),
            plan_only=True,
        )
    )
    output = capsys.readouterr()
    assert status == (0 if outcome == "selected" else 2)
    assert "unsupported_non_major_asset" in output.err
    assert "synthetic listing failure" in output.err
    if outcome == "none":
        assert "found no eligible" in output.err
    else:
        assert "archive-sync plan-only" in output.out
        if outcome == "shortfall":
            assert "selected 2/3 symbols" in output.err


def test_archive_sync_preserves_per_symbol_planning_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    eth = "https://data.binance.vision/x/ETHUSDC-1m-2026-01.zip"

    def list_urls(**kwargs):
        symbol = kwargs["symbol"]
        if symbol == "BTCUSDC":
            raise OSError("synthetic list failure")
        return [eth] if symbol == "ETHUSDC" else []

    def filter_urls(urls, **_kwargs):
        if urls:
            raise ValueError("synthetic period failure")
        return []

    monkeypatch.setattr(cli, "list_archive_urls", list_urls)
    monkeypatch.setattr(cli, "filter_archive_urls_by_period", filter_urls)
    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                symbols="BTCUSDC,ETHUSDC,SOLUSDC",
                interval="1m",
                market="spot",
                db=str(tmp_path / "market.sqlite"),
                start_period="2026-01",
                plan_only=True,
            )
        )
        == 2
    )
    output = capsys.readouterr().err
    assert "list_failed:synthetic list failure" in output
    assert "period_filter_failed:synthetic period failure" in output
    assert "no_monthly_archive_files_in_period_window" in output


def test_archive_sync_reports_progress_failure_once_and_retains_archive_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _supply_archive_sizes(monkeypatch)
    from simple_ai_trading.binance_archive import ArchiveIngestResult

    url = "https://data.binance.vision/x/BTCUSDC-1m-2026-01.zip"
    second_url = url.replace("2026-01", "2026-02")
    monkeypatch.setattr(cli, "list_archive_urls", lambda **_kwargs: [url, second_url])

    def ingest(**kwargs):
        kwargs["progress"]("archive_error", {"symbol": "BTCUSDC"})
        kwargs["progress"]("archive_skipped", {"symbol": "BTCUSDC"})
        return [
            ArchiveIngestResult(
                url,
                "BTCUSDC",
                "spot",
                "1m",
                "klines",
                "2026-01",
                "error",
                0,
                0,
                0,
                "",
                error="synthetic archive error",
            ),
            ArchiveIngestResult(
                second_url,
                "BTCUSDC",
                "spot",
                "1m",
                "klines",
                "2026-02",
                "skipped",
                0,
                0,
                0,
                "",
            ),
        ]

    def bad_write(*_args, **_kwargs):
        raise OSError("synthetic sidecar failure")

    monkeypatch.setattr(cli, "ingest_archive_urls", ingest)
    monkeypatch.setattr(cli, "write_json_atomic", bad_write)
    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                symbol="BTCUSDC",
                interval="1m",
                market="spot",
                db=str(tmp_path / "market.sqlite"),
                progress_path=str(tmp_path / "progress.json"),
            )
        )
        == 2
    )
    output = capsys.readouterr().err
    assert output.count("progress sidecar failed") == 1
    assert "overall=1/2" in output and "overall=2/2" in output
    assert "synthetic archive error" in output


def test_archive_sync_rejects_nonfinite_generated_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _supply_archive_sizes(monkeypatch)
    url = "https://data.binance.vision/x/BTCUSDC-1m-2026-01.zip"
    monkeypatch.setattr(cli, "list_archive_urls", lambda **_kwargs: [url])
    result = SimpleNamespace(
        status="complete",
        rows_read=1,
        rows_inserted=1,
        bytes_downloaded=1,
        asdict=lambda: {"value": float("inf")},
    )
    monkeypatch.setattr(cli, "ingest_archive_urls", lambda **_kwargs: [result])
    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                symbol="BTCUSDC",
                interval="1m",
                market="spot",
                db=str(tmp_path / "market.sqlite"),
                json=True,
            )
        )
        == 2
    )
    output = capsys.readouterr()
    assert output.out == ""
    assert "archive-sync failed to render report" in output.err


def test_command_archive_sync_rejects_conflicting_checksum_flags_before_listing(
    monkeypatch, capsys
) -> None:
    def unexpected_listing(*_args, **_kwargs):
        pytest.fail("Conflicting checksum controls reached archive listing")

    monkeypatch.setattr(cli, "list_archive_urls", unexpected_listing)
    args = argparse.Namespace(
        symbols="BTCUSDC",
        interval="1s",
        market="spot",
        require_checksum=True,
        no_verify_checksum=True,
    )

    assert cli.command_archive_sync(args) == 2
    assert "--require-checksum needs checksum verification" in capsys.readouterr().err


def test_command_archive_sync_delegates_archive_listing_and_ingestion(
    tmp_path, monkeypatch, capsys
) -> None:
    _supply_archive_sizes(monkeypatch)
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="1s", market_type="spot"))
    monkeypatch.setattr(
        cli,
        "list_archive_urls",
        lambda **_kwargs: ["https://data.binance.vision/x/BTCUSDC-1s-2026-01.zip"],
    )

    captured: dict[str, object] = {}

    class Result:
        status = "complete"
        rows_read = 2
        rows_inserted = 2
        bytes_downloaded = 123
        url = "https://data.binance.vision/x/BTCUSDC-1s-2026-01.zip"
        error = ""

        def asdict(self):
            return {
                "status": self.status,
                "rows_read": self.rows_read,
                "rows_inserted": self.rows_inserted,
                "bytes_downloaded": self.bytes_downloaded,
                "url": self.url,
            }

    def fake_ingest(**kwargs):
        captured.update(kwargs)
        return [Result()]

    monkeypatch.setattr(cli, "ingest_archive_urls", fake_ingest)
    args = argparse.Namespace(
        db=str(tmp_path / "m.sqlite"),
        symbol=None,
        interval=None,
        market="spot",
        cadence="monthly",
        max_files=None,
        timeout=120,
        force=False,
        json=False,
    )

    assert cli.command_archive_sync(args) == 0

    assert captured["symbol"] == "BTCUSDC"
    assert captured["interval"] == "1s"
    assert captured["data_type"] == "klines"
    assert "rows_inserted=2" in capsys.readouterr().out


def test_archive_sync_raw_trade_storage_requires_explicit_exclusive_opt_in() -> None:
    parser = cli._build_parser()
    enabled = parser.parse_args(
        ["archive-sync", "--store-raw-agg-trades", "--plan-only"]
    )
    assert enabled.store_raw_agg_trades is True
    assert enabled.aggregate_only is False
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "archive-sync",
                "--store-raw-agg-trades",
                "--aggregate-only",
                "--plan-only",
            ]
        )


def test_command_archive_sync_writes_atomic_progress_sidecar(
    tmp_path, monkeypatch, capsys
) -> None:
    _supply_archive_sizes(monkeypatch)
    save_runtime(RuntimeConfig(symbol="BTCUSDT", interval="1s", market_type="futures"))
    monkeypatch.setattr(
        cli,
        "list_archive_urls",
        lambda **_kwargs: [
            "https://data.binance.vision/x/BTCUSDT-aggTrades-2026-01.zip"
        ],
    )

    class Result:
        status = "complete"
        rows_read = 10
        rows_inserted = 10
        bytes_downloaded = 100
        url = "https://data.binance.vision/x/BTCUSDT-aggTrades-2026-01.zip"
        error = ""

        def asdict(self):
            return dict(vars(self))

    def fake_ingest(**kwargs):
        kwargs["progress"](
            "ingesting",
            {
                "symbol": "BTCUSDT",
                "period": "2026-01",
                "file_index": 1,
                "file_count": 1,
                "bytes_downloaded": 100,
                "rows_inserted": 10,
            },
        )
        return [Result()]

    monkeypatch.setattr(cli, "ingest_archive_urls", fake_ingest)
    progress_path = tmp_path / "archive-progress.json"
    args = argparse.Namespace(
        db=str(tmp_path / "market.sqlite"),
        symbol=None,
        interval=None,
        market="futures",
        cadence="monthly",
        max_files=None,
        timeout=120,
        force=False,
        progress_path=str(progress_path),
        json=True,
    )
    assert cli.command_archive_sync(args) == 0
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    assert progress["schema_version"] == "archive-sync-progress-v1"
    assert progress["phase"] == "ingesting"
    assert progress["rows_inserted"] == 10
    assert "archive-sync-progress: phase=ingesting" in capsys.readouterr().err


def test_command_archive_sync_defaults_futures_one_second_to_agg_trades(
    tmp_path, monkeypatch, capsys
) -> None:
    _supply_archive_sizes(monkeypatch)
    save_runtime(
        RuntimeConfig(
            symbol="BTCUSDT", interval="1s", market_type="futures", quote_asset="USDT"
        )
    )
    list_kwargs: dict[str, object] = {}
    ingest_kwargs: dict[str, object] = {}

    class Result:
        status = "complete"
        rows_read = 2
        rows_inserted = 2
        bytes_downloaded = 123
        url = "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-06-01.zip"
        error = ""

        def asdict(self):
            return {
                "status": self.status,
                "rows_read": self.rows_read,
                "rows_inserted": self.rows_inserted,
                "bytes_downloaded": self.bytes_downloaded,
                "url": self.url,
                "data_type": "aggTrades",
            }

    def fake_list(**kwargs):
        list_kwargs.update(kwargs)
        return [Result.url]

    def fake_ingest(**kwargs):
        ingest_kwargs.update(kwargs)
        return [Result()]

    monkeypatch.setattr(cli, "list_archive_urls", fake_list)
    monkeypatch.setattr(cli, "ingest_archive_urls", fake_ingest)

    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                db=str(tmp_path / "m.sqlite"),
                symbol=None,
                symbols=None,
                top_symbols=0,
                quote_asset=None,
                max_scan=250,
                interval=None,
                market="futures",
                cadence="daily",
                data_type=None,
                max_files=1,
                timeout=120,
                force=False,
                json=False,
            )
        )
        == 0
    )

    assert list_kwargs["data_type"] == "aggTrades"
    assert ingest_kwargs["data_type"] == "aggTrades"
    assert ingest_kwargs["store_raw_agg_trades"] is False
    assert "data_type=aggTrades" in capsys.readouterr().out


def test_command_archive_sync_plan_only_filters_period_window(
    tmp_path, monkeypatch, capsys
) -> None:
    save_runtime(
        RuntimeConfig(
            symbol="BTCUSDT", interval="1s", market_type="futures", quote_asset="USDT"
        )
    )
    listed = [
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-05-31.zip",
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-06-01.zip",
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-06-02.zip",
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-07-01.zip",
    ]
    sizes = {url: (index + 1) * 100 for index, url in enumerate(listed)}
    monkeypatch.setattr(cli, "list_archive_urls", lambda **_kwargs: listed)
    monkeypatch.setattr(
        cli,
        "archive_listing_items_by_url",
        lambda urls: {
            url: SimpleNamespace(size_bytes=sizes[url]) for url in urls if url in sizes
        },
    )
    monkeypatch.setattr(
        cli,
        "ingest_archive_urls",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("plan-only should not ingest")
        ),
    )

    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                db=str(tmp_path / "m.sqlite"),
                symbol=None,
                symbols=None,
                top_symbols=0,
                quote_asset=None,
                max_scan=250,
                interval=None,
                market="futures",
                cadence="daily",
                data_type=None,
                max_files=None,
                start_period="2024-06-01",
                end_period="2024-06-30",
                plan_only=True,
                timeout=120,
                force=False,
                json=True,
            )
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["plan_only"] is True
    assert payload["planned_files"] == 2
    assert payload["planned_bytes"] == 500
    assert payload["files"] == 0
    assert payload["archive_plans"][0]["listed_files"] == 4
    assert payload["archive_plans"][0]["listed_bytes"] == 1000
    assert payload["archive_plans"][0]["filtered_files"] == 2
    assert payload["archive_plans"][0]["filtered_bytes"] == 500
    assert payload["archive_plans"][0]["selected_bytes"] == 500
    assert payload["archive_plans"][0]["size_metadata_available"] is True
    assert payload["archive_plans"][0]["first_period"] == "2024-06-01"
    assert payload["archive_plans"][0]["last_period"] == "2024-06-02"


def test_command_archive_sync_rejects_invalid_period_window_before_listing(
    tmp_path, monkeypatch, capsys
) -> None:
    save_runtime(
        RuntimeConfig(
            symbol="BTCUSDT", interval="1s", market_type="futures", quote_asset="USDT"
        )
    )
    monkeypatch.setattr(
        cli,
        "list_archive_urls",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("invalid window should not list")
        ),
    )

    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                db=str(tmp_path / "m.sqlite"),
                symbol=None,
                symbols=None,
                top_symbols=0,
                quote_asset=None,
                max_scan=250,
                interval=None,
                market="futures",
                cadence="daily",
                data_type=None,
                max_files=None,
                start_period="2024/06/01",
                end_period="2024-06-30",
                plan_only=True,
                timeout=120,
                force=False,
                json=True,
            )
        )
        == 2
    )

    assert "invalid period window" in capsys.readouterr().err


def test_command_archive_sync_blocks_oversized_non_plan_backfill(
    tmp_path, monkeypatch, capsys
) -> None:
    save_runtime(
        RuntimeConfig(
            symbol="BTCUSDT", interval="1s", market_type="futures", quote_asset="USDT"
        )
    )
    listed = [
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-06-01.zip",
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-06-02.zip",
    ]
    sizes = {url: 40_000_000 for url in listed}
    monkeypatch.setattr(cli, "list_archive_urls", lambda **_kwargs: listed)
    monkeypatch.setattr(
        cli,
        "archive_listing_items_by_url",
        lambda urls: {
            url: SimpleNamespace(size_bytes=sizes[url]) for url in urls if url in sizes
        },
    )
    monkeypatch.setattr(
        cli,
        "ingest_archive_urls",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("oversized plan should not ingest")
        ),
    )

    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                db=str(tmp_path / "m.sqlite"),
                symbol=None,
                symbols=None,
                top_symbols=0,
                quote_asset=None,
                max_scan=250,
                interval=None,
                market="futures",
                cadence="daily",
                data_type=None,
                max_files=None,
                start_period="2024-06-01",
                end_period="2024-06-02",
                plan_only=False,
                max_planned_gb=0.05,
                timeout=120,
                force=False,
                json=True,
            )
        )
        == 2
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["planned_bytes"] == 80_000_000
    assert payload["files"] == 0
    assert payload["errors"] == [
        {"symbol": "*", "error": "planned_bytes_exceeds_max:80000000/50000000"}
    ]


def test_command_archive_sync_accepts_explicit_symbol_batch(
    tmp_path, monkeypatch, capsys
) -> None:
    _supply_archive_sizes(monkeypatch)
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="1s", market_type="spot"))
    list_calls: list[str] = []
    ingest_calls: list[str] = []

    class Result:
        status = "complete"
        rows_read = 1
        rows_inserted = 1
        bytes_downloaded = 10
        error = ""

        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            self.url = f"https://data.binance.vision/x/{symbol}-1s-2026-01.zip"

        def asdict(self):
            return {
                "status": self.status,
                "symbol": self.symbol,
                "rows_read": self.rows_read,
                "rows_inserted": self.rows_inserted,
                "bytes_downloaded": self.bytes_downloaded,
                "url": self.url,
            }

    def fake_list(**kwargs):
        list_calls.append(str(kwargs["symbol"]))
        return [f"https://data.binance.vision/x/{kwargs['symbol']}-1s-2026-01.zip"]

    def fake_ingest(**kwargs):
        ingest_calls.append(str(kwargs["symbol"]))
        return [Result(str(kwargs["symbol"]))]

    monkeypatch.setattr(cli, "list_archive_urls", fake_list)
    monkeypatch.setattr(cli, "ingest_archive_urls", fake_ingest)

    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                db=str(tmp_path / "m.sqlite"),
                symbol=None,
                symbols="btcusdc, ethusdc",
                top_symbols=0,
                quote_asset=None,
                max_scan=250,
                interval="1s",
                market="spot",
                cadence="monthly",
                max_files=1,
                timeout=120,
                force=False,
                json=True,
            )
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["symbols"] == ["BTCUSDC", "ETHUSDC"]
    assert payload["symbol_count"] == 2
    assert payload["rows_inserted"] == 2
    assert list_calls == ["BTCUSDC", "ETHUSDC"]
    assert ingest_calls == ["BTCUSDC", "ETHUSDC"]


def test_command_archive_sync_rejects_non_major_symbols(
    tmp_path, monkeypatch, capsys
) -> None:
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="1s", market_type="spot"))
    monkeypatch.setattr(
        cli,
        "list_archive_urls",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("unsupported symbol should not be listed")
        ),
    )

    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                db=str(tmp_path / "m.sqlite"),
                symbol=None,
                symbols="ALTUSDC",
                top_symbols=0,
                quote_asset=None,
                max_scan=250,
                interval="1s",
                market="spot",
                cadence="monthly",
                max_files=1,
                timeout=120,
                force=False,
                json=True,
            )
        )
        == 2
    )

    assert "supports only BTC, ETH, and SOL" in capsys.readouterr().err


def test_command_archive_sync_can_auto_rank_high_liquidity_symbols(
    tmp_path, monkeypatch, capsys
) -> None:
    _supply_archive_sizes(monkeypatch)
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="1s", market_type="spot"))
    ranked: dict[str, object] = {}

    class Result:
        status = "skipped"
        rows_read = 0
        rows_inserted = 0
        bytes_downloaded = 0
        error = ""

        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            self.url = f"https://data.binance.vision/x/{symbol}-1s-2026-01.zip"

        def asdict(self):
            return {"status": self.status, "symbol": self.symbol, "url": self.url}

    def fake_select(client, strategy, *, quote_asset, count, max_scan, strict_only):
        assert client.testnet is False
        assert client.market_type == "spot"
        ranked.update(
            {
                "client": client,
                "risk_level": strategy.risk_level,
                "quote_asset": quote_asset,
                "count": count,
                "max_scan": max_scan,
                "strict_only": strict_only,
            }
        )
        return [SimpleNamespace(symbol="BTCUSDT"), SimpleNamespace(symbol="ETHUSDT")]

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: object())
    monkeypatch.setattr(cli, "select_top_liquidity_symbols", fake_select)
    monkeypatch.setattr(
        cli,
        "list_archive_urls",
        lambda **kwargs: [f"https://data.binance.vision/x/{kwargs['symbol']}.zip"],
    )
    monkeypatch.setattr(
        cli, "ingest_archive_urls", lambda **kwargs: [Result(str(kwargs["symbol"]))]
    )

    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                db=str(tmp_path / "m.sqlite"),
                symbol=None,
                symbols=None,
                top_symbols=2,
                quote_asset="USDT",
                max_scan=50,
                interval="1s",
                market="spot",
                cadence="daily",
                max_files=1,
                timeout=120,
                force=False,
                json=True,
            )
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["symbols"] == ["BTCUSDT", "ETHUSDT"]
    assert payload["files"] == 2
    assert ranked["quote_asset"] == "USDT"
    assert ranked["count"] == 50
    assert ranked["max_scan"] == 50
    assert ranked["strict_only"] is True


def test_command_archive_sync_filters_auto_ranked_symbols_by_history_depth(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    _supply_archive_sizes(monkeypatch)
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="1m", market_type="futures"))
    ingested: list[str] = []

    class Result:
        status = "skipped"
        rows_read = 0
        rows_inserted = 0
        bytes_downloaded = 0
        error = ""

        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            self.url = f"https://data.binance.vision/x/{symbol}.zip"

        def asdict(self):
            return {"status": self.status, "symbol": self.symbol, "url": self.url}

    def fake_select(client, _strategy, *, quote_asset, count, max_scan, strict_only):
        assert client.testnet is False
        assert client.market_type == "futures"
        assert quote_asset == "USDT"
        assert count == 10
        assert max_scan == 10
        assert strict_only is True
        return [
            SimpleNamespace(symbol="BTCUSDT"),
            SimpleNamespace(symbol="SOLUSDT"),
            SimpleNamespace(symbol="ETHUSDT"),
        ]

    def fake_list(**kwargs):
        symbol = str(kwargs["symbol"])
        counts = {"BTCUSDT": 3, "SOLUSDT": 1, "ETHUSDT": 2}
        return [
            f"https://data.binance.vision/x/{symbol}-{index}.zip"
            for index in range(counts[symbol])
        ]

    def fake_ingest(**kwargs):
        symbol = str(kwargs["symbol"])
        ingested.append(symbol)
        return [Result(symbol)]

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: object())
    monkeypatch.setattr(cli, "select_top_liquidity_symbols", fake_select)
    monkeypatch.setattr(cli, "list_archive_urls", fake_list)
    monkeypatch.setattr(cli, "ingest_archive_urls", fake_ingest)

    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                db=str(tmp_path / "m.sqlite"),
                symbol=None,
                symbols=None,
                top_symbols=2,
                quote_asset="USDT",
                max_scan=10,
                min_history_months=2,
                interval="1m",
                market="futures",
                cadence="monthly",
                max_files=None,
                timeout=120,
                force=False,
                json=True,
            )
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["symbols"] == ["BTCUSDT", "ETHUSDT"]
    assert payload["requested_top_symbols"] == 2
    assert payload["history_rejections"] == [
        {"symbol": "SOLUSDT", "error": "history_months_below_min:1/2"}
    ]
    assert ingested == ["BTCUSDT", "ETHUSDT"]


def test_command_archive_sync_max_files_zero_dry_runs_ranked_symbols(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="1m", market_type="futures"))

    def fake_select(client, _strategy, *, quote_asset, count, max_scan, strict_only):
        assert client.testnet is False
        assert client.market_type == "futures"
        assert quote_asset == "USDT"
        assert count == 2
        assert max_scan == 2
        assert strict_only is True
        return [
            SimpleNamespace(symbol="BTCUSDT"),
            SimpleNamespace(symbol="ETHUSDT"),
        ]

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: object())
    monkeypatch.setattr(cli, "select_top_liquidity_symbols", fake_select)
    monkeypatch.setattr(
        cli,
        "list_archive_urls",
        lambda **kwargs: [f"https://data.binance.vision/x/{kwargs['symbol']}.zip"],
    )
    monkeypatch.setattr(
        cli,
        "ingest_archive_urls",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("dry run should not ingest")
        ),
    )

    assert (
        cli.command_archive_sync(
            argparse.Namespace(
                db=str(tmp_path / "m.sqlite"),
                symbol=None,
                symbols=None,
                top_symbols=2,
                quote_asset="USDT",
                max_scan=2,
                min_history_months=1,
                interval="1m",
                market="futures",
                cadence="monthly",
                max_files=0,
                timeout=120,
                force=False,
                json=True,
            )
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["symbols"] == ["BTCUSDT", "ETHUSDT"]
    assert payload["files"] == 0
    assert payload["errors"] == []


@pytest.mark.parametrize(
    (
        "archive_status",
        "rows_inserted",
        "zip_digest",
        "sidecar_digest",
        "expected_status",
    ),
    [
        ("complete", 3, "a" * 64, "A" * 64, "ok"),
        ("error", 3, "a" * 64, "a" * 64, "block"),
        ("complete", 0, "a" * 64, "a" * 64, "block"),
        ("complete", 3, "a" * 64, "b" * 64, "block"),
        ("complete", 3, "invalid", "invalid", "block"),
    ],
)
def test_command_data_health_reports_verified_archive_coverage(
    tmp_path,
    monkeypatch,
    capsys,
    archive_status,
    rows_inserted,
    zip_digest,
    sidecar_digest,
    expected_status,
) -> None:
    db = tmp_path / "market.sqlite"
    candles = [
        Candle(
            open_time=index * 1000,
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1.0,
            close_time=index * 1000 + 999,
        )
        for index in range(3)
    ]
    with MarketDataStore(db) as store:
        store.upsert_candles(
            "BTCUSDC", "spot", "1s", candles, source="binance_public_archive"
        )
        url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip"
        store.begin_archive_file(
            url=url,
            symbol="BTCUSDC",
            market_type="spot",
            interval="1s",
            period="2026-01-01",
        )
        store.complete_archive_file(
            url=url,
            status=archive_status,
            rows_inserted=rows_inserted,
            bytes_downloaded=123,
            sha256=zip_digest,
            checksum_sha256=sidecar_digest,
            checksum_status="verified",
        )
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="1s", market_type="spot"))

    assert (
        cli.command_data_health(
            argparse.Namespace(
                db=str(db),
                symbol=None,
                symbols=None,
                interval="1s",
                market="spot",
                min_rows=3,
                min_coverage_ratio=1.0,
                max_gap_count=0,
                require_verified_checksum=True,
                json=True,
            )
        )
    ) == (0 if expected_status == "ok" else 2)

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == expected_status
    assert payload["items"][0]["checksum_status_counts"] == {"verified": 1}
    assert payload["items"][0]["completed_verified_archive_count"] == int(
        expected_status == "ok"
    )
    assert payload["items"][0]["coverage_ratio"] == 1.0


def test_command_data_health_warns_when_archive_error_is_superseded_by_verified_coverage(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    db = tmp_path / "market.sqlite"
    candles = [
        Candle(
            open_time=index * 1000,
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1.0,
            close_time=index * 1000 + 999,
        )
        for index in range(3)
    ]
    with MarketDataStore(db) as store:
        store.upsert_candles(
            "BTCUSDC", "spot", "1s", candles, source="binance_public_archive"
        )
        good_url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip"
        bad_url = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01.zip"
        store.begin_archive_file(
            url=good_url,
            symbol="BTCUSDC",
            market_type="spot",
            interval="1s",
            period="2026-01-01",
        )
        store.complete_archive_file(
            url=good_url,
            status="complete",
            rows_inserted=3,
            bytes_downloaded=123,
            sha256="a" * 64,
            checksum_sha256="a" * 64,
            checksum_status="verified",
        )
        store.begin_archive_file(
            url=bad_url,
            symbol="BTCUSDC",
            market_type="spot",
            interval="1s",
            period="2026-01",
        )
        store.complete_archive_file(
            url=bad_url,
            status="error",
            rows_inserted=0,
            bytes_downloaded=0,
            sha256="",
            checksum_status="missing",
            error="missing checksum sidecar",
        )
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="1s", market_type="spot"))

    assert (
        cli.command_data_health(
            argparse.Namespace(
                db=str(db),
                symbol="BTCUSDC",
                symbols=None,
                interval="1s",
                market="spot",
                min_rows=3,
                min_coverage_ratio=1.0,
                max_gap_count=0,
                require_verified_checksum=True,
                json=True,
            )
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["items"][0]["reasons"] == []
    assert payload["items"][0]["warnings"] == ["superseded_archive_errors:1"]


@pytest.mark.parametrize("symbols", [None, "BTCUSDC, ETHUSDC, ethusdc"])
def test_data_health_uses_one_view_for_all_selected_symbols(
    tmp_path, monkeypatch, capsys, symbols
):
    db = tmp_path / "market.sqlite"
    first = Candle(
        open_time=0,
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.0,
        volume=1.0,
        close_time=59_999,
    )
    following = replace(first, open_time=60_000, close_time=119_999)
    observed = []
    original = MarketDataStore.coverage_with_archives
    with MarketDataStore(db) as writer:
        for symbol in ("BTCUSDC", "ETHUSDC"):
            writer.upsert_candles(symbol, "spot", "1m", [first], source="synthetic")

        def observe(store, symbol, *args, **kwargs):
            result = original(store, symbol, *args, **kwargs)
            observed.append(symbol)
            if symbol == "BTCUSDC":
                assert (
                    writer.upsert_candles(
                        "ETHUSDC",
                        "spot",
                        "1m",
                        [following],
                        source="synthetic",
                    )
                    == 1
                )
            return result

        monkeypatch.setattr(MarketDataStore, "coverage_with_archives", observe)
        monkeypatch.setattr(
            cli,
            "load_runtime",
            lambda: RuntimeConfig(market_type="spot", interval="1m"),
        )
        args = argparse.Namespace(db=db, symbols=symbols, json=True, min_rows=1)

        assert cli.command_data_health(args) == 0

        payload = json.loads(capsys.readouterr().out)
        assert payload["symbol_count"] == 2
        assert [(item["symbol"], item["rows"]) for item in payload["items"]] == [
            ("BTCUSDC", 1),
            ("ETHUSDC", 1),
        ]
        assert writer.coverage("ETHUSDC", "spot", "1m").count == 2
    assert observed == ["BTCUSDC", "ETHUSDC"]


def test_command_data_health_preserves_an_explicit_zero_floor(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="1m", market_type="spot"))
    db = tmp_path / "market.sqlite"
    first, _, third = _simple_candles(3)
    with MarketDataStore(db) as store:
        store.upsert_candles("BTCUSDC", "spot", "1m", [first, third])

    args = argparse.Namespace(
        db=str(db), min_coverage_ratio=0.0, max_gap_count=1, json=True
    )
    assert cli.command_data_health(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["min_coverage_ratio"] == 0.0
    assert report["items"][0]["coverage_ratio"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("threshold", [math.nan, math.inf, -math.inf])
def test_command_data_health_rejects_nonfinite_coverage_before_opening_database(
    tmp_path, monkeypatch, capsys, threshold
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="1m", market_type="spot"))
    db = tmp_path / "untouched.sqlite"
    args = argparse.Namespace(db=str(db), min_coverage_ratio=threshold, json=True)
    assert cli.command_data_health(args) == 2
    assert "minimum coverage ratio must be finite" in capsys.readouterr().err
    assert not db.exists()


def test_command_data_health_blocks_missing_rows_gaps_and_checksum(
    tmp_path, monkeypatch, capsys
) -> None:
    db = tmp_path / "market.sqlite"
    candles = [
        Candle(
            open_time=0,
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1.0,
            close_time=999,
        ),
        Candle(
            open_time=3000,
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1.0,
            close_time=3999,
        ),
    ]
    with MarketDataStore(db) as store:
        store.upsert_candles(
            "BTCUSDC", "spot", "1s", candles, source="binance_public_archive"
        )
        url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip"
        store.begin_archive_file(
            url=url,
            symbol="BTCUSDC",
            market_type="spot",
            interval="1s",
            period="2026-01-01",
        )
        store.complete_archive_file(
            url=url,
            status="complete",
            rows_inserted=2,
            bytes_downloaded=123,
            sha256="a" * 64,
        )
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(symbol="BTCUSDC", interval="1s", market_type="spot"))

    assert (
        cli.command_data_health(
            argparse.Namespace(
                db=str(db),
                symbol="BTCUSDC",
                symbols=None,
                interval="1s",
                market="spot",
                min_rows=3,
                min_coverage_ratio=1.0,
                max_gap_count=0,
                require_verified_checksum=True,
                json=True,
            )
        )
        == 2
    )

    payload = json.loads(capsys.readouterr().out)
    reasons = payload["items"][0]["reasons"]
    assert "rows_below_min:2/3" in reasons
    assert "gap_count_above_max:2/0" in reasons
    assert "no_verified_archive_checksum" in reasons


def test_live_startup_blocks_when_cached_api_budget_is_over_eighty_percent(
    tmp_path, monkeypatch
) -> None:
    db = tmp_path / "market.sqlite"
    now_ms = 1_000_000
    with MarketDataStore(db) as store:
        store.insert_api_rate_limit_snapshot(
            "binance",
            "spot",
            {
                "status": "critical",
                "generated_at_ms": now_ms,
                "market_type": "spot",
                "retry_after_seconds": None,
                "lines": [
                    {
                        "rate_limit_type": "REQUEST_WEIGHT",
                        "interval_num": 1,
                        "interval_letter": "M",
                        "interval_label": "1M",
                        "interval_ms": 60_000,
                        "used": 960,
                        "limit": 1200,
                        "remaining": 240,
                        "remaining_pct": 0.2,
                        "status": "ok",
                    }
                ],
            },
            ts_ms=now_ms,
        )
    runtime = RuntimeConfig(
        api_key="k", api_secret="s", dry_run=False, testnet=True, market_type="spot"
    )
    client = _FakeClient()
    monkeypatch.setattr(cli.time, "time", lambda: now_ms / 1000.0)

    with pytest.raises(BinanceAPIError, match="blocked startup"):
        cli._ensure_api_budget_startup_safe(runtime, client, db_path=db)


def test_validate_runtime_connection_skips_account_without_keys() -> None:
    class _Client:
        def __init__(self) -> None:
            self.account_calls = 0

        def ping(self):
            return {"ok": True}

        def ensure_btcusdc(self):
            return {"symbol": "BTCUSDC"}

        def get_account(self):  # pragma: no cover - assertion checks it stays unused
            self.account_calls += 1

    client = _Client()
    cli._validate_runtime_connection(RuntimeConfig(api_key="", api_secret=""), client)
    assert client.account_calls == 0


def test_connection_status_line_branches(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    class NoAuthClient(_FakeClient):
        pass

    save_runtime(
        RuntimeConfig(
            api_key="", api_secret="", dry_run=True, testnet=True, market_type="spot"
        )
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: NoAuthClient())
    line = cli._connection_status().text
    assert "public endpoint reachable spot/testnet paper-default" in line
    assert "credentials missing" in line

    save_runtime(
        RuntimeConfig(
            api_key="k",
            api_secret="s",
            dry_run=False,
            testnet=True,
            market_type="futures",
        )
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    line = cli._connection_status().text
    assert "authenticated futures/testnet testnet-live-default" in line

    save_runtime(
        RuntimeConfig(
            api_key="k",
            api_secret="s",
            dry_run=False,
            testnet=False,
            demo=True,
            market_type="spot",
        )
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    assert "authenticated spot/demo demo-live-default" in cli._connection_status().text

    save_runtime(
        RuntimeConfig(
            api_key="k",
            api_secret="s",
            dry_run=False,
            testnet=False,
            demo=False,
            market_type="spot",
        )
    )
    assert "signed validation locked" in cli._connection_status().text

    class OddAuthClient(_FakeClient):
        def get_account(self):
            return "accepted"

    save_runtime(
        RuntimeConfig(
            api_key="k", api_secret="s", dry_run=False, testnet=True, market_type="spot"
        )
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: OddAuthClient())
    odd = cli._connection_status()
    assert "account response unavailable" in odd.text
    assert odd.credentials == "unavailable"

    class OfflineClient(_FakeClient):
        def ping(self):
            raise BinanceAPIError("timeout")

    save_runtime(
        RuntimeConfig(
            api_key="k",
            api_secret="s",
            dry_run=False,
            testnet=True,
            market_type="futures",
        )
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: OfflineClient())
    assert (
        "public endpoint unreachable futures/testnet" in cli._connection_status().text
    )

    class AuthFailClient(_FakeClient):
        def get_account(self):
            raise BinanceAPIError("bad key")

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: AuthFailClient())
    assert "authentication failed futures/testnet" in cli._connection_status().text


def test_readiness_report_and_command_doctor(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(testnet=False, dry_run=False, api_key="", api_secret=""))
    save_strategy(StrategyConfig())
    ok, lines = cli._readiness_report(
        input_path=str(tmp_path / "missing.json"),
        model_path=str(tmp_path / "missing-model.json"),
    )
    assert ok is False
    assert any(line.startswith("[fix] safety target") for line in lines)
    assert any("training data" in line for line in lines)

    data_file = tmp_path / "history.json"
    model_file = tmp_path / "model.json"
    data_file.write_text("[]", encoding="utf-8")
    model_file.write_text("{}", encoding="utf-8")
    save_runtime(RuntimeConfig(testnet=True, dry_run=True, api_key="", api_secret=""))
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: [object()] * 80
    )
    monkeypatch.setattr(
        cli,
        "_load_runtime_model",
        lambda *_args, **_kwargs: SimpleNamespace(feature_dim=3),
    )
    monkeypatch.setattr(
        cli,
        "_connection_status",
        lambda _runtime: cli._ConnectionObservation(
            "Connection 00: public endpoint reachable spot/testnet paper-default; credentials missing",
            "missing",
        ),
    )
    assert (
        cli.command_doctor(
            argparse.Namespace(input=str(data_file), model=str(model_file), online=True)
        )
        == 2
    )
    output = capsys.readouterr().out
    assert "Readiness report" in output
    assert "[fix] exchange connectivity" in output

    monkeypatch.setattr(
        cli,
        "_load_runtime_model",
        lambda *_args, **_kwargs: SimpleNamespace(
            feature_dim=3,
            quality_score=0.30,
            quality_warnings=["weak validation"],
        ),
    )
    ok, lines = cli._readiness_report(
        input_path=str(data_file), model_path=str(model_file), online=False
    )
    assert ok is False
    assert any(
        "[fix] model quality" in line and "weak validation" in line for line in lines
    )

    monkeypatch.setattr(
        cli,
        "_load_runtime_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ModelLoadError("bad model")),
    )
    ok, lines = cli._readiness_report(
        input_path=str(data_file), model_path=str(model_file), online=False
    )
    assert ok is False
    assert any("bad model" in line for line in lines)


def test_readiness_report_includes_feature_drift(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(testnet=True, dry_run=True))
    save_strategy(StrategyConfig())
    data_file = tmp_path / "history.json"
    model_file = tmp_path / "model.json"
    data_file.write_text("[]", encoding="utf-8")
    model_file.write_text("{}", encoding="utf-8")
    drift_row = SimpleNamespace(features=(9.0,), label=1)
    model = TrainedModel(
        weights=[0.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )

    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: [object()] * 80
    )
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: [drift_row])
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_args, **_kwargs: model)

    ok, lines = cli._readiness_report(
        input_path=str(data_file), model_path=str(model_file), online=False
    )

    assert ok is False
    assert any(
        "[fix] feature drift" in line and "hard threshold" in line for line in lines
    )

    monkeypatch.setattr(cli, "_load_rows_for_command", lambda *_args, **_kwargs: None)
    ok, lines = cli._readiness_report(
        input_path=str(data_file), model_path=str(model_file), online=False
    )
    assert ok is False
    assert any("[ok] model artifact" in line for line in lines)
    assert not any("feature drift" in line for line in lines)

    model.probability_brier_after = 0.20
    model.probability_ece_after = 0.12
    ok, lines = cli._readiness_report(
        input_path=str(data_file), model_path=str(model_file), online=False
    )
    assert any(
        "[ok] probability calibration" in line and "ece=0.120" in line for line in lines
    )

    model.probability_brier_after = 0.42
    model.probability_ece_after = None
    ok, lines = cli._readiness_report(
        input_path=str(data_file), model_path=str(model_file), online=False
    )
    assert ok is False
    assert any(
        "[fix] probability calibration" in line and "brier=0.420" in line
        for line in lines
    )

    model.probability_brier_after = 0.20
    model.probability_ece_after = 0.24
    ok, lines = cli._readiness_report(
        input_path=str(data_file), model_path=str(model_file), online=False
    )
    assert ok is False
    assert any(
        "[fix] probability calibration" in line and "ece=0.240" in line
        for line in lines
    )


def test_readiness_report_accepts_train_suite_advanced_model(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(testnet=True, dry_run=True))
    strategy = StrategyConfig()
    save_strategy(strategy)

    candles = _simple_candles(320)
    feature_cfg = default_config_for("default", strategy.enabled_features)
    rows = make_advanced_rows(candles, feature_cfg)
    assert rows
    columns = list(zip(*(row.features for row in rows), strict=True))
    means = [sum(values) / len(values) for values in columns]
    stds = [
        max(1e-6, math.sqrt(sum((value - mean) ** 2 for value in values) / len(values)))
        for values, mean in zip(columns, means, strict=True)
    ]

    model = TrainedModel(
        weights=[0.0] * len(rows[0].features),
        bias=0.0,
        feature_dim=len(rows[0].features),
        epochs=1,
        feature_means=means,
        feature_stds=stds,
        feature_signature=advanced_feature_signature(feature_cfg),
        strategy_overrides={"risk_per_trade": 0.005, "signal_threshold": 0.64},
    )

    data_file = tmp_path / "history.json"
    model_file = tmp_path / "model_default.json"
    data_file.write_text("[]", encoding="utf-8")
    serialize_model(model, model_file)
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: candles
    )

    ok, lines = cli._readiness_report(
        input_path=str(data_file), model_path=str(model_file), online=False
    )

    assert ok is True
    assert any(
        "[ok] model artifact" in line and "kind=advanced:regular" in line
        for line in lines
    )
    assert any(
        "[ok] model strategy overlay" in line and "risk=0.0050" in line
        for line in lines
    )
    assert any("[ok] feature drift" in line for line in lines)


def test_readiness_model_rejects_unknown_advanced_signature(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strategy = StrategyConfig()
    model = TrainedModel(
        weights=[0.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        feature_signature="advanced_version=unknown",
    )
    model_file = tmp_path / "model_unknown.json"
    serialize_model(model, model_file)

    assert cli._advanced_objective_for_model(model, strategy) is None

    monkeypatch.setattr(
        cli,
        "_load_runtime_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ModelFeatureMismatchError("runtime mismatch")
        ),
    )
    with pytest.raises(ModelFeatureMismatchError, match="runtime mismatch"):
        cli._load_readiness_model(model_file, strategy)


def test_cli_recognizes_model_lab_candidate_advanced_signature() -> None:
    strategy = StrategyConfig()
    candles = _simple_candles(320)
    feature_cfg = replace(
        default_config_for("regular", strategy.enabled_features),
        label_lookahead=7,
        label_threshold=0.00168,
        label_stop_threshold=0.00168,
        confluence_windows=(5, 13, 34),
    )
    rows = make_advanced_rows(candles, feature_cfg)
    assert rows
    dim = len(rows[0].features)
    model = TrainedModel(
        weights=[0.0] * dim,
        bias=0.0,
        feature_dim=dim,
        epochs=1,
        feature_means=[0.0] * dim,
        feature_stds=[1.0] * dim,
        feature_signature=advanced_feature_signature(feature_cfg),
    )

    recognized = cli._advanced_objective_for_model(model, strategy)
    backtest_rows = cli._backtest_rows_for_model(candles, strategy, model)

    assert recognized == ("custom", feature_cfg)
    assert backtest_rows
    assert len(backtest_rows[-1].features) == dim


def test_live_helpers_accept_train_suite_advanced_model(tmp_path, monkeypatch) -> None:
    strategy = StrategyConfig()
    candles = _simple_candles(320)
    feature_cfg = default_config_for("default", strategy.enabled_features)
    advanced_rows = make_advanced_rows(candles, feature_cfg)
    assert advanced_rows

    model = _bind_promoted_selection_risk(
        TrainedModel(
            weights=[0.0] * len(advanced_rows[0].features),
            bias=0.0,
            feature_dim=len(advanced_rows[0].features),
            epochs=1,
            feature_means=[0.0] * len(advanced_rows[0].features),
            feature_stds=[1.0] * len(advanced_rows[0].features),
            feature_signature=advanced_feature_signature(feature_cfg),
            selection_risk=_promoted_selection_risk(
                effective_trials=24,
                trial_penalty=0.01,
                deflated_score=0.11,
            ),
            execution_validation=_promoted_execution_validation(
                market_type="spot", interval="1s"
            ),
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
            strategy_overrides={"taker_fee_bps": 4.0},
        )
    )
    model_file = tmp_path / "model_default.json"
    serialize_model(model, model_file)
    monkeypatch.setattr(
        "simple_ai_trading.model_readiness.TerminalHoldoutLedger.evidence_matches",
        lambda *_args, **_kwargs: True,
    )

    loaded, error, notice = cli._load_live_start_model(
        model_file, strategy, effective_dry_run=False
    )

    assert error is None
    assert notice is None
    assert loaded is not None
    assert loaded.feature_signature == model.feature_signature
    live_rows = cli._live_rows_for_model(candles, strategy, loaded)
    assert live_rows
    assert len(live_rows[0].features) == loaded.feature_dim
    assert (
        cli._live_model_feature_signature(loaded, strategy) == model.feature_signature
    )

    base_rows = cli._live_rows_for_model(candles, strategy, None)
    assert base_rows
    assert len(base_rows[0].features) == len(strategy.enabled_features)
    assert cli._live_model_feature_signature(
        None, strategy
    ) == cli._strategy_feature_signature(strategy)


def test_evaluate_and_backtest_accept_train_suite_advanced_model(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    strategy = StrategyConfig()
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(strategy)
    candles = _simple_candles(320)
    feature_cfg = default_config_for("default", strategy.enabled_features)
    rows = make_advanced_rows(candles, feature_cfg)
    assert rows
    data_file = tmp_path / "history.json"
    data_file.write_text(
        json.dumps(
            [
                {
                    "open_time": candle.open_time,
                    "open": candle.open,
                    "high": candle.high,
                    "low": candle.low,
                    "close": candle.close,
                    "volume": candle.volume,
                    "close_time": candle.close_time,
                }
                for candle in candles
            ]
        ),
        encoding="utf-8",
    )
    model_file = tmp_path / "model_default.json"
    serialize_model(
        TrainedModel(
            weights=[0.0] * len(rows[0].features),
            bias=0.0,
            feature_dim=len(rows[0].features),
            epochs=1,
            feature_means=[0.0] * len(rows[0].features),
            feature_stds=[1.0] * len(rows[0].features),
            feature_signature=advanced_feature_signature(feature_cfg),
            strategy_overrides={"risk_per_trade": 0.005, "signal_threshold": 0.64},
        ),
        model_file,
    )

    assert (
        cli.command_evaluate(
            argparse.Namespace(
                input=str(data_file),
                model=str(model_file),
                threshold=None,
                calibrate_threshold=False,
            )
        )
        == 0
    )
    assert (
        cli.command_backtest(
            argparse.Namespace(
                input=str(data_file), model=str(model_file), start_cash=1000.0
            )
        )
        == 0
    )


def test_backtest_rows_include_latest_inference_window() -> None:
    cfg = StrategyConfig(feature_windows=(3, 5))
    candles = _simple_candles(80)
    model = SimpleNamespace(feature_signature="")
    readiness_rows = cli._readiness_model_rows(candles, cfg, model)
    backtest_rows = cli._backtest_rows_for_model(candles, cfg, model)

    assert readiness_rows
    assert backtest_rows
    assert backtest_rows[-1].timestamp > readiness_rows[-1].timestamp
    assert len(backtest_rows) >= len(readiness_rows)


def test_command_evaluate_reports_no_rows_after_model_specific_row_build(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    row = ModelRow(1, 100.0, (0.0,), 1)
    model = TrainedModel(
        weights=[0.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )

    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: [object()]
    )
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(
        cli, "_load_readiness_model", lambda *_args, **_kwargs: (model, "runtime")
    )
    monkeypatch.setattr(cli, "_readiness_model_rows", lambda *_args, **_kwargs: [])

    assert (
        cli.command_evaluate(
            argparse.Namespace(
                input="history.json",
                model=str(model_file),
                threshold=None,
                calibrate_threshold=False,
            )
        )
        == 2
    )
    assert "No rows available" in capsys.readouterr().out


def test_command_live_applies_model_strategy_overrides_before_risk_policy(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(
        StrategyConfig(risk_per_trade=0.02, signal_threshold=0.58, take_profit_pct=0.03)
    )
    model = TrainedModel(
        weights=[0.0] * 13,
        bias=0.0,
        feature_dim=13,
        epochs=1,
        feature_means=[0.0] * 13,
        feature_stds=[1.0] * 13,
        strategy_overrides={
            "risk_per_trade": 0.005,
            "signal_threshold": 0.64,
            "take_profit_pct": 0.04,
        },
    )
    captured: dict[str, float] = {}

    def fake_policy(runtime, strategy, **kwargs):
        captured["risk"] = strategy.risk_per_trade
        captured["threshold"] = strategy.signal_threshold
        captured["take"] = strategy.take_profit_pct
        return SimpleNamespace(allowed=True, warning_count=0)

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    monkeypatch.setattr(
        cli, "_load_live_start_model", lambda *_args, **_kwargs: (model, None, None)
    )
    monkeypatch.setattr(
        cli,
        "_resolve_symbol_constraints",
        lambda *_args, **_kwargs: SymbolConstraints(
            "BTCUSDC", 0.00001, 1.0, 0.00001, 5.0, 1000.0
        ),
    )
    monkeypatch.setattr(cli, "build_risk_policy_report", fake_policy)
    monkeypatch.setattr(cli, "build_live_run_payload", lambda **kwargs: {"events": []})
    monkeypatch.setattr(
        cli, "_persist_run_artifact", lambda *_args, **_kwargs: tmp_path / "live.json"
    )

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=0,
                sleep=0,
                paper=True,
                live=False,
                model=str(tmp_path / "model.json"),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
                external_signals=None,
            )
        )
        == 0
    )

    assert captured == {"risk": 0.005, "threshold": 0.64, "take": 0.04}


def test_load_live_start_model_handles_unexpected_model_loader_failure(
    tmp_path, monkeypatch
) -> None:
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "_load_readiness_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    model, error, notice = cli._load_live_start_model(
        model_file, StrategyConfig(), effective_dry_run=True
    )
    assert model is None
    assert error is None
    assert notice is None

    model, error, notice = cli._load_live_start_model(
        model_file, StrategyConfig(), effective_dry_run=False
    )
    assert model is None
    assert "requires a readable model" in str(error)
    assert notice is None


def test_load_live_start_model_rejects_unpromoted_model_for_signed_mode(
    tmp_path,
) -> None:
    model_file = tmp_path / "model.json"
    serialize_model(
        TrainedModel(
            weights=[0.0],
            bias=0.0,
            feature_dim=1,
            epochs=1,
            feature_means=[0.0],
            feature_stds=[1.0],
            feature_signature=cli._strategy_feature_signature(
                StrategyConfig(enabled_features=("momentum_1",))
            ),
        ),
        model_file,
    )
    strategy = StrategyConfig(enabled_features=("momentum_1",))

    model, error, notice = cli._load_live_start_model(
        model_file, strategy, effective_dry_run=False
    )
    assert model is None
    assert "requires a promoted model" in str(error)
    assert notice is None

    model, error, notice = cli._load_live_start_model(
        model_file, strategy, effective_dry_run=True
    )
    assert model is not None
    assert error is None
    assert "promotion warning" in str(notice)


def test_load_live_start_model_can_require_live_grade_candidate_and_gpu_evidence(
    tmp_path,
) -> None:
    strategy = StrategyConfig(enabled_features=("momentum_1",))
    model_file = tmp_path / "model.json"
    serialize_model(
        _bind_promoted_selection_risk(
            TrainedModel(
                weights=[0.0],
                bias=0.0,
                feature_dim=1,
                epochs=1,
                feature_means=[0.0],
                feature_stds=[1.0],
                feature_signature=cli._strategy_feature_signature(strategy),
                selection_risk=_promoted_selection_risk(),
                execution_validation=_promoted_execution_validation(
                    market_type="futures", interval="1s"
                ),
                probability_calibration_size=128,
                probability_log_loss_before=0.62,
                probability_log_loss_after=0.58,
                probability_brier_before=0.24,
                probability_brier_after=0.22,
                probability_ece_before=0.10,
                probability_ece_after=0.08,
            )
        ),
        model_file,
    )

    model, error, notice = cli._load_live_start_model(
        model_file,
        strategy,
        effective_dry_run=False,
        require_model_candidate_search=True,
        require_accelerator_evidence=True,
    )

    assert model is None
    assert "model candidate search" in str(error)
    assert "training accelerator" in str(error)
    assert notice is None


def test_build_order_notional_paths() -> None:
    cfg = StrategyConfig(
        risk_per_trade=0.1,
        max_position_pct=0.4,
        max_asset_allocation_pct=1.0,
        leverage=3.0,
    )
    client = SimpleNamespace(
        normalize_quantity=lambda symbol, qty: (
            0.0 if qty < 0.001 else qty,
            type(
                "Constraint",
                (),
                {
                    "symbol": "BTCUSDC",
                    "min_qty": 0.001,
                    "step_size": 0.001,
                    "min_notional": 5.0,
                    "max_notional": 300.0,
                },
            )(),
        ),
    )
    notional, qty = cli._build_order_notional(
        1000.0, 10_000.0, cfg, "futures", 3.0, client
    )
    assert math.isclose(notional, 1000.0)
    assert math.isclose(qty, 0.10)

    bad_constraints = type(
        "C",
        (),
        {
            "symbol": "BTCUSDC",
            "min_qty": 10.0,
            "step_size": 1.0,
            "min_notional": 5000.0,
            "max_notional": 0.0,
        },
    )()

    client_too_small = SimpleNamespace(
        normalize_quantity=lambda symbol, qty: (
            0.0 if qty < bad_constraints.min_qty else qty,
            bad_constraints,
        )
    )
    assert cli._build_order_notional(
        1000.0,
        10_000.0,
        cfg,
        "futures",
        3.0,
        client_too_small,
        constraints=bad_constraints,
    ) == (0.0, 0.0)

    assert cli._build_order_notional(0.0, 10000.0, cfg, "futures", 3.0, client) == (
        0.0,
        0.0,
    )
    assert cli._build_order_notional(1000.0, -1.0, cfg, "futures", 3.0, client) == (
        0.0,
        0.0,
    )


def test_live_inference_rows_include_latest_closed_candle() -> None:
    candles = _simple_candles(340)
    strategy = StrategyConfig()
    base_rows = cli._live_rows_for_model(candles, strategy, None)
    assert base_rows[-1].timestamp == candles[-1].close_time

    feature_cfg = default_config_for("default", strategy.enabled_features)
    advanced_model = TrainedModel(
        weights=[0.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        feature_signature=advanced_feature_signature(feature_cfg),
    )
    advanced_rows = cli._live_rows_for_model(candles, strategy, advanced_model)
    labeled_advanced_rows = make_advanced_rows(candles, feature_cfg)
    assert advanced_rows[-1].timestamp == candles[-1].close_time
    assert labeled_advanced_rows[-1].timestamp < candles[-1].close_time


def test_futures_direction_clamps_low_threshold_to_avoid_overlap() -> None:
    cfg = StrategyConfig(signal_threshold=0.40)
    assert cli._score_to_direction(0.45, cfg, "futures", threshold=0.40) == -1
    assert cli._score_to_direction(0.55, cfg, "futures", threshold=0.40) == 1


def test_paper_order_is_logged(tmp_path, monkeypatch, capsys) -> None:
    client = _FakeClient()
    cfg = StrategyConfig()

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())

    cli._paper_or_live_order(
        client, RuntimeConfig(), cfg, side="BUY", size=0.1, dry_run=True, leverage=3.0
    )
    with pytest.raises(BinanceAPIError, match="durable owned execution"):
        cli._paper_or_live_order(
            client,
            RuntimeConfig(),
            cfg,
            side="SELL",
            size=0.2,
            dry_run=False,
            leverage=2.0,
        )
    assert client.orders[0][0] == "BTCUSDC"
    assert len(client.orders) == 1
    assert "paper order:" in capsys.readouterr().out


def test_owned_order_forwards_entry_notional_to_bracket_aware_client(
    tmp_path, monkeypatch, enrolled_binance_runtime
) -> None:
    from simple_ai_trading.binance_owned_execution import submit_durable_open

    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            api_key="k",
            api_secret="s",
        )
    )

    class _BracketAwareClient(_FakeClient):
        def get_max_leverage_for_notional(self, _symbol: str, _notional: float) -> int:
            return 5

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            notional: float | None = None,
            reduce_only=False,
            client_order_id=None,
            expected_scope=None,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            assert expected_scope == self.execution_scope()
            self.orders.append((symbol, side, size, dry_run, leverage, notional))
            return _native_cli_ack(
                symbol,
                side,
                size,
                client_order_id,
                price=12500.0,
                reduce_only=reduce_only,
            )

    client = _BracketAwareClient()

    position = OpenPosition(
        id="bracket-owned-probe",
        symbol="BTCUSDC",
        market_type="futures",
        side="LONG",
        qty=0.2,
        entry_price=12500.0,
        leverage=10.0,
        opened_at_ms=1,
        notional=2500.0,
        dry_run=False,
        open_client_order_id=bot_client_order_id("bracket-owned-probe", "open"),
    )
    store = PositionsStore(tmp_path / "owned")
    enrolled_binance_runtime(
        store, client.execution_scope(), opening_policy_quote="USDC"
    )
    submit_durable_open(client, position, store)

    assert client.orders[-1][-1] == pytest.approx(2_500.0)


def test_roundtrip_helpers_cover_balances_and_sizing() -> None:
    account = {
        "balances": [
            {"asset": "USDC", "free": "10"},
            {"asset": "USDC", "free": "2.5"},
            {"asset": "BTC", "free": "bad"},
        ]
    }
    assert cli._asset_free_balance(account, "USDC") == 12.5
    assert cli._asset_free_balance([], "USDC") == 0.0
    assert cli._order_executed_qty({"executedQty": "0.01"}) == 0.01
    assert cli._order_executed_qty({"origQty": "0.02"}) == 0.0
    assert cli._order_executed_qty(
        {"fills": [{"qty": "0.01"}, {"qty": "0.02"}]}
    ) == pytest.approx(0.03)
    assert cli._order_executed_qty([]) == 0.0
    qty, average, notional = cli._order_fill_details(
        {
            "fills": [
                {"qty": "0.01", "price": "50000"},
                {"qty": "0.02", "price": "51000"},
            ]
        },
        fallback_qty=0.5,
        fallback_price=1.0,
    )
    assert qty == pytest.approx(0.03)
    assert average == pytest.approx((0.01 * 50000 + 0.02 * 51000) / 0.03)
    assert notional == pytest.approx(1520.0)
    assert cli._order_fill_details(
        {"executedQty": "0.1", "cummulativeQuoteQty": "12"},
        fallback_qty=0.0,
        fallback_price=0.0,
    ) == (0.1, 120.0, 12.0)
    assert cli._order_fill_details({}, fallback_qty=0.2, fallback_price=50.0) == (
        0.2,
        50.0,
        10.0,
    )
    assert cli._order_fill_details(
        {"status": "NEW", "origQty": "0.2"},
        fallback_qty=0.2,
        fallback_price=50.0,
        allow_quantity_fallback=False,
    ) == (0.0, 50.0, 0.0)
    assert cli._order_fill_details(
        {
            "fills": [
                object(),
                {"qty": "0", "price": "1"},
                {"qty": "0.1", "price": "0"},
            ],
            "executedQty": "0.2",
            "avgPrice": "77",
        },
        fallback_qty=0.0,
        fallback_price=0.0,
    ) == (0.2, 77.0, 15.4)
    assert cli._order_fill_details(None, fallback_qty=0.3, fallback_price=10.0) == (
        0.3,
        10.0,
        3.0,
    )

    constraints = SymbolConstraints("BTCUSDC", 0.00001, 1.0, 0.00001, 5.0, 1000.0)

    class _Client:
        def normalize_quantity(self, symbol: str, quantity: float):
            assert symbol == "BTCUSDC"
            rounded = math.floor(quantity * 100000) / 100000
            return rounded, constraints

    quantity, parsed, notional = cli._roundtrip_quantity(
        _Client(), "BTCUSDC", 0.00001, 76000.0
    )
    assert parsed == constraints
    assert quantity >= 0.00008
    assert notional >= 5.0
    assert (
        cli._roundtrip_second_quantity(
            _Client(),
            "BTCUSDC",
            "USDC",
            "BTC",
            "SELL",
            0.0002,
            {"balances": [{"asset": "BTC", "free": "0.0001"}]},
            76000.0,
            first_order={
                "symbol": "BTCUSDC",
                "side": "BUY",
                "type": "MARKET",
                "status": "FILLED",
                "executedQty": "0.0002",
                "fills": [
                    {
                        "qty": "0.0002",
                        "price": "76000",
                        "commission": "0",
                        "commissionAsset": "BTC",
                    }
                ],
            },
        )
        == 0.0001
    )
    assert (
        cli._roundtrip_second_quantity(
            _Client(),
            "BTCUSDC",
            "USDC",
            "BTC",
            "BUY",
            0.0002,
            {"balances": [{"asset": "USDC", "free": "5"}]},
            76000.0,
        )
        > 0
    )

    with pytest.raises(ValueError):
        cli._roundtrip_quantity(_Client(), "BTCUSDC", 0.0, 76000.0)
    with pytest.raises(BinanceAPIError, match="positive"):
        cli._roundtrip_quantity(_Client(), "BTCUSDC", 0.0001, 0.0)

    tight = SymbolConstraints("BTCUSDC", 0.00001, 1.0, 0.00001, 0.0, 1.0)

    class _TightClient:
        def normalize_quantity(self, _symbol: str, quantity: float):
            return quantity, tight

    with pytest.raises(BinanceAPIError, match="exceeds"):
        cli._roundtrip_quantity(_TightClient(), "BTCUSDC", 0.1, 76000.0)

    zero = SymbolConstraints("BTCUSDC", 0.00001, 1.0, 0.00001, 0.0, 1000.0)

    class _ZeroClient:
        def normalize_quantity(self, _symbol: str, _quantity: float):
            return 0.0, zero

    with pytest.raises(BinanceAPIError, match="below BTCUSDC exchange filters"):
        cli._roundtrip_quantity(_ZeroClient(), "BTCUSDC", 0.00001, 76000.0)

    class _StickyMinNotionalClient:
        def normalize_quantity(self, _symbol: str, _quantity: float):
            return 0.00001, constraints

    with pytest.raises(BinanceAPIError, match="below exchange minimum"):
        cli._roundtrip_quantity(_StickyMinNotionalClient(), "BTCUSDC", 0.00001, 76000.0)


def test_resolved_order_fill_queries_exchange_when_live_ack_has_no_fill() -> None:
    class _OrderQueryClient:
        def __init__(self) -> None:
            self.queries: list[tuple[str, object, str | None]] = []

        def get_order(
            self,
            symbol: str,
            *,
            order_id=None,
            orig_client_order_id=None,
            expected_order_binding=None,
        ):
            self.queries.append((symbol, order_id, orig_client_order_id))
            return {
                "symbol": symbol,
                "status": "FILLED",
                "executedQty": "0.4",
                "cummulativeQuoteQty": "44",
            }

    client = _OrderQueryClient()
    runtime = RuntimeConfig(symbol="ETHUSDC")
    qty, average, notional, source = cli._resolved_order_fill_details(
        client,  # type: ignore[arg-type]
        runtime,
        {
            "status": "NEW",
            "orderId": 123,
            "clientOrderId": "abc",
            "origQty": "0.4",
            "side": "BUY",
        },
        fallback_qty=0.4,
        fallback_price=100.0,
        dry_run=False,
    )

    assert qty == pytest.approx(0.4)
    assert average == pytest.approx(110.0)
    assert notional == pytest.approx(44.0)
    assert source == "order_query"
    assert client.queries == [("ETHUSDC", 123, "abc")]


def test_resolved_order_fill_does_not_query_or_trust_orig_qty_for_unidentified_live_order() -> (
    None
):
    client = _FakeClient()
    qty, average, notional, source = cli._resolved_order_fill_details(
        client,  # type: ignore[arg-type]
        RuntimeConfig(symbol="BTCUSDC"),
        {"status": "NEW", "origQty": "0.4"},
        fallback_qty=0.4,
        fallback_price=100.0,
        dry_run=False,
    )

    assert qty == 0.0
    assert average == 100.0
    assert notional == 0.0
    assert source == "unresolved_no_order_id"


def test_command_spot_roundtrip_rejects_invalid_authority_before_client_creation(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        cli,
        "_build_client",
        lambda _: pytest.fail("invalid authority must not create a client"),
    )
    configurations = [
        RuntimeConfig(market_type="futures", testnet=True, api_key="k", api_secret="s"),
        RuntimeConfig(
            market_type="spot", testnet=False, demo=False, api_key="k", api_secret="s"
        ),
        RuntimeConfig(market_type="spot", testnet=True, api_key="", api_secret=""),
    ]
    for runtime in configurations:
        monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
        assert (
            cli.command_spot_roundtrip(
                argparse.Namespace(quote_budget="10", mode="auto", yes=True)
            )
            == 2
        )
    monkeypatch.setattr(
        cli, "load_runtime", lambda: RuntimeConfig(market_type="spot", testnet=True)
    )
    assert (
        cli.command_spot_roundtrip(
            argparse.Namespace(quote_budget="10", mode="auto", yes=False)
        )
        == 2
    )
    assert "error" in capsys.readouterr().err


def test_command_status_prints_masked_secret(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(api_key="visible-key", api_secret="super-secret"))
    save_strategy(StrategyConfig())
    assert cli.command_status(argparse.Namespace()) == 0
    output = capsys.readouterr().out
    assert "<redacted>" in output
    assert "super-secret" not in output
    assert "visible-key" not in output


def test_command_status_compact_reports_execution_and_lossless_ledger_state(
    tmp_path, monkeypatch, capsys
) -> None:
    from simple_ai_trading import operator_status_cli

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        operator_status_cli,
        "ai_provider_runtime_status",
        lambda _runtime: ("gpu", {"status": "gpu_resident"}),
    )
    monkeypatch.setattr(
        operator_status_cli,
        "resolve_backend",
        lambda requested: cli.BackendInfo(
            requested=requested,
            kind="directml",
            device="privateuseone:0",
            vendor="DirectML",
            reason="",
        ),
    )
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=True,
            market_type="futures",
            quote_asset="USDT",
            symbol="BTCUSDT",
            symbols=("BTCUSDT",),
        )
    )
    save_strategy(StrategyConfig(risk_level="conservative", leverage=5.0))

    assert cli.command_status(argparse.Namespace(compact=True)) == 0
    line = capsys.readouterr().out.strip()
    assert "environment=testnet" in line
    assert "execution=paper" in line
    assert "ai_model=qwen3:8b" in line
    assert "ai_runtime=gpu" in line
    assert "ai_assist=gated" in line
    assert "compute=directml" in line
    assert "positions=0 ledger=clear" in line
    assert "ui_contract=" in line
    assert len(line.rsplit("ui_contract=", 1)[1]) == 64
    assert "BTCUSDT" in line

    AutonomousControl().write(STATE_RUNNING, execution="live")
    assert cli.command_status(argparse.Namespace(compact=True)) == 0
    assert "execution=live" in capsys.readouterr().out

    open_path = tmp_path / "data" / "autonomous" / "open_positions.json"
    open_path.parent.mkdir(parents=True, exist_ok=True)
    open_path.write_text("{invalid", encoding="utf-8")
    assert cli.command_status(argparse.Namespace(compact=True)) == 0
    assert "positions=0 ledger=invalid" in capsys.readouterr().out


def test_command_compute_shows_and_saves_backend(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    def fake_resolve_backend(requested: str) -> BackendInfo:
        if requested == "directml":
            return BackendInfo(
                requested="directml",
                kind="directml",
                device="privateuseone:0",
                vendor="Test DirectML",
                reason="",
            )
        return BackendInfo(
            requested=requested,
            kind="cpu",
            device="cpu",
            vendor="Test CPU",
            reason="",
        )

    monkeypatch.setattr(cli, "resolve_backend", fake_resolve_backend)
    save_runtime(RuntimeConfig(compute_backend="cpu"))
    assert cli.command_compute(argparse.Namespace(backend=None)) == 0
    assert "compute=cpu" in capsys.readouterr().out

    assert cli.command_compute(argparse.Namespace(backend="directml")) == 0
    assert load_runtime().compute_backend == "directml"
    assert "compute=" in capsys.readouterr().out

    assert cli.command_compute(argparse.Namespace(backend="bad")) == 2
    assert "Unknown compute backend" in capsys.readouterr().err


def test_legacy_compute_setting_preserves_an_unreadable_runtime_profile(capsys):
    from simple_ai_trading.types import config_paths

    path = config_paths()["runtime"]
    path.parent.mkdir(parents=True)
    original = b'{"api_secret":"retained-value",'
    path.write_bytes(original)

    assert cli.command_compute(argparse.Namespace(backend="cpu")) == 2

    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "Local configuration is unavailable.\n"
    assert path.read_bytes() == original


def test_command_configure_validation_failure_returns_nonzero(
    tmp_path, monkeypatch, capsys
) -> None:
    class _BadClient(_FakeClient):
        def ensure_btcusdc(self):
            raise BinanceAPIError("no symbol")

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        cli,
        "prompt_runtime",
        lambda _current: RuntimeConfig(
            api_key="k", api_secret="s", validate_account=True
        ),
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _BadClient())
    assert cli.command_configure(argparse.Namespace()) == 2
    assert "validation failed" in capsys.readouterr().err

    class _BadAccountClient(_FakeClient):
        def get_account(self):
            raise BinanceAPIError("bad key")

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _BadAccountClient())
    assert cli.command_configure(argparse.Namespace()) == 2
    assert "bad key" in capsys.readouterr().err


def test_command_configure_futures_prints_mode_line(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        cli,
        "prompt_runtime",
        lambda _current: RuntimeConfig(market_type="futures", validate_account=False),
    )
    assert cli.command_configure(argparse.Namespace()) == 0
    assert "futures-mode enabled" in capsys.readouterr().out


def test_command_connect_spot_and_futures(tmp_path, monkeypatch, capsys) -> None:
    fake = _FakeClient()
    monkeypatch.setenv("HOME", str(tmp_path))
    runtime = RuntimeConfig(
        api_key="k", api_secret="s", market_type="futures", symbol="BTCUSDC"
    )
    save_runtime(runtime)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: fake)
    assert cli.command_connect(argparse.Namespace()) == 0
    text = capsys.readouterr().out
    assert "exchange: connected" in text
    assert "max leverage on BTCUSDC: 10x" in text


def test_command_connect_failure_returns_nonzero(tmp_path, monkeypatch, capsys) -> None:
    class _BadClient(_FakeClient):
        def get_exchange_time(self):
            raise BinanceAPIError("offline")

    class _BadAccountClient(_FakeClient):
        def get_account(self):
            raise BinanceAPIError("bad key")

    class _MalformedAccountClient(_FakeClient):
        def get_account(self):
            return []

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _BadClient())
    assert cli.command_connect(argparse.Namespace()) == 2
    assert "Connect requires Binance API key" in capsys.readouterr().err

    save_runtime(RuntimeConfig(api_key="fake-api-key", api_secret="fake-secret"))
    assert cli.command_connect(argparse.Namespace()) == 2
    assert "Connection failed: offline" in capsys.readouterr().err

    save_runtime(
        RuntimeConfig(
            api_key="fake-api-key", api_secret="fake-secret", testnet=False, demo=False
        )
    )
    assert cli.command_connect(argparse.Namespace()) == 2
    assert "only on Binance testnet or demo" in capsys.readouterr().err

    save_runtime(RuntimeConfig(api_key="fake-api-key", api_secret="fake-secret"))
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _BadAccountClient())
    assert cli.command_connect(argparse.Namespace()) == 2
    assert "Connect requires valid Binance API credentials" in capsys.readouterr().err
    monkeypatch.setattr(
        cli, "_build_client", lambda _runtime: _MalformedAccountClient()
    )
    assert cli.command_connect(argparse.Namespace()) == 2
    assert "invalid account response" in capsys.readouterr().err


def test_command_risk_reports_json_text_and_conflicting_modes(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    assert (
        cli.command_risk(
            argparse.Namespace(
                model=str(tmp_path / "missing.json"),
                paper=True,
                live=True,
                leverage=None,
                json=False,
            )
        )
        == 2
    )
    assert "Choose either" in capsys.readouterr().out

    assert (
        cli.command_risk(
            argparse.Namespace(
                model=str(tmp_path / "missing.json"),
                paper=True,
                live=False,
                leverage=None,
                json=False,
            )
        )
        == 0
    )
    assert "Risk policy report" in capsys.readouterr().out

    assert (
        cli.command_risk(
            argparse.Namespace(
                model=str(tmp_path / "missing.json"),
                paper=False,
                live=False,
                leverage=3.0,
                json=True,
            )
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["effective_dry_run"] is True
    assert payload["leverage"] == 1.0

    save_runtime(RuntimeConfig(dry_run=False, api_key="", api_secret=""))
    assert (
        cli.command_risk(
            argparse.Namespace(
                model=str(tmp_path / "missing.json"),
                paper=False,
                live=True,
                leverage=3.0,
                json=True,
            )
        )
        == 2
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["allowed"] is False
    assert payload["block_count"] >= 1


@pytest.mark.parametrize(
    "leverage",
    [0.0, -1.0, float("nan"), float("inf"), True, 10**400],
    ids=["zero", "negative", "nan", "infinite", "boolean", "overflow"],
)
def test_command_risk_rejects_an_invalid_futures_leverage_override(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    leverage: object,
) -> None:
    from simple_ai_trading import risk_workflows

    monkeypatch.setattr(
        cli, "load_runtime", lambda: RuntimeConfig(market_type="futures")
    )
    monkeypatch.setattr(cli, "load_strategy", lambda: StrategyConfig())
    monkeypatch.setattr(
        risk_workflows,
        "build_risk_policy_report",
        lambda *_args, **_kwargs: pytest.fail("invalid leverage reached risk policy"),
    )

    assert (
        cli.command_risk(argparse.Namespace(paper=True, leverage=leverage, json=True))
        == 2
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "futures leverage must be finite and at least one" in captured.err


def test_command_risk_uses_a_valid_futures_leverage_override(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from simple_ai_trading import risk_workflows

    runtime = RuntimeConfig(market_type="futures")
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "load_strategy", lambda: StrategyConfig())

    def policy(selected_runtime, _strategy, *, leverage, **_kwargs):
        assert selected_runtime is runtime
        assert isinstance(leverage, float)
        assert leverage == 2.5
        return SimpleNamespace(allowed=True, asdict=lambda: {"leverage": leverage})

    monkeypatch.setattr(risk_workflows, "build_risk_policy_report", policy)
    args = argparse.Namespace(paper=True, leverage="2.5", json=True)
    assert cli.command_risk(args) == 0
    assert json.loads(capsys.readouterr().out) == {"leverage": 2.5}


def test_command_risk_live_requests_strict_model_evidence(
    tmp_path, monkeypatch, capsys
) -> None:
    from simple_ai_trading import risk_workflows

    captured: dict[str, object] = {}

    class _Report:
        allowed = True

        def asdict(self):
            return {"allowed": True}

    def fake_report(*_args, **kwargs):
        captured.update(kwargs)
        return _Report()

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            api_key="k",
            api_secret="s",
            compute_backend="directml",
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(
        risk_workflows,
        "resolve_backend",
        lambda _backend: cli.BackendInfo(
            "directml", "directml", "privateuseone:0", "DirectML", ""
        ),
    )
    monkeypatch.setattr(risk_workflows, "build_risk_policy_report", fake_report)

    assert (
        cli.command_risk(
            argparse.Namespace(
                model=str(tmp_path / "model.json"),
                paper=False,
                live=True,
                leverage=None,
                json=True,
            )
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["allowed"] is True
    assert captured["require_model_candidate_search"] is True
    assert captured["require_accelerator_evidence"] is True
    assert captured["require_live_data_evidence"] is True
    assert captured["require_microstructure_evidence"] is False
    assert captured["expected_symbol"] == "BTCUSDC"
    assert captured["expected_market_type"] == "spot"
    assert captured["expected_interval"] == "15m"


def test_command_live_risk_policy_and_generic_entry_gate(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    save_runtime(
        RuntimeConfig(managed_usdc=0.0, dry_run=False, api_key="k", api_secret="s")
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")

    class _LoadedModel(_SignedFeeModelEvidence):
        feature_signature = "sig"

        def predict_proba(self, _features) -> float:
            return 0.5

    monkeypatch.setattr(
        cli, "_load_runtime_model", lambda *_args, **_kwargs: _LoadedModel()
    )
    args = argparse.Namespace(
        steps=1,
        sleep=0,
        paper=False,
        live=False,
        model=str(model_file),
        leverage=None,
        retrain_interval=0,
        retrain_window=1,
        retrain_min_rows=1,
        external_signals=None,
    )
    assert cli.command_live(args) == 2
    assert "positive USDC trading cap" in capsys.readouterr().err

    class _RiskModel(_SignedFeeModelEvidence):
        feature_signature = "sig"

        def predict_proba(self, _features) -> float:
            return 0.99

    save_runtime(RuntimeConfig(managed_usdc=1000.0, dry_run=True))
    save_strategy(
        StrategyConfig(
            enabled_features=("momentum_1",), max_regime_unpredictability=1.0
        )
    )
    args.paper = True
    monkeypatch.setattr(
        cli,
        "_build_model_rows",
        lambda *_args, **_kwargs: [
            SimpleNamespace(timestamp=1, close=0.0, features=(0.0,))
        ],
    )
    monkeypatch.setattr(
        cli, "_build_live_model", lambda *_args, **_kwargs: _RiskModel()
    )
    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: None)
    assert cli.command_live(args) == 0
    assert "risk gate blocked entry (price)" in capsys.readouterr().out
    artifact = next(tmp_path.glob("live_*.json"))
    events = json.loads(artifact.read_text(encoding="utf-8"))["events"]
    assert any(event["status"] == "skip_risk_price" for event in events)


def test_command_live_requires_exchange_filters_before_signed_loop(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    save_runtime(
        RuntimeConfig(
            managed_usdc=1000.0,
            dry_run=False,
            api_key="k",
            api_secret="s",
            testnet=True,
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    monkeypatch.setattr(
        cli,
        "_load_live_start_model",
        lambda *_args, **_kwargs: (SimpleNamespace(strategy_overrides={}), None, None),
    )
    monkeypatch.setattr(
        cli, "_resolve_symbol_constraints", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        cli,
        "build_risk_policy_report",
        lambda *_args, **_kwargs: SimpleNamespace(allowed=True, warning_count=0),
    )

    assert cli.command_live(_live_args(tmp_path, steps=0, paper=False, live=True)) == 2
    assert "requires BTCUSDC exchange filters" in capsys.readouterr().err


def test_command_fetch_handles_binar_errors(tmp_path, monkeypatch) -> None:
    from simple_ai_trading.api import BinanceAPIError

    class _ErrorClient(_FakeClient):
        def ensure_btcusdc(self):
            raise BinanceAPIError("bad")

    runtime = RuntimeConfig()
    output = tmp_path / "candles.json"
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(runtime)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _ErrorClient())
    assert (
        cli.command_fetch(
            argparse.Namespace(symbol=None, interval=None, limit=10, output=str(output))
        )
        == 2
    )


def test_command_fetch_accepts_non_default_symbol(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    output = tmp_path / "candles.json"
    assert (
        cli.command_fetch(
            argparse.Namespace(
                symbol="ETHUSDC", interval=None, limit=10, output=str(output)
            )
        )
        == 0
    )
    assert output.exists()


def test_command_fetch_rejects_non_major_symbol_before_client_build(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    monkeypatch.setattr(
        cli,
        "_build_client",
        lambda _runtime: (_ for _ in ()).throw(
            AssertionError("unsupported symbol should not build a client")
        ),
    )

    output = tmp_path / "candles.json"
    assert (
        cli.command_fetch(
            argparse.Namespace(
                symbol="ALTUSDC", interval=None, limit=10, output=str(output)
            )
        )
        == 2
    )
    assert "only BTC, ETH, and SOL" in capsys.readouterr().err
    assert not output.exists()


def test_command_train_workflow(tmp_path, monkeypatch) -> None:
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())

    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(320)
    ]
    data_file = tmp_path / "history.json"
    model_file = tmp_path / "model.json"
    data_file.write_text(json.dumps(candles), encoding="utf-8")

    monkeypatch.setenv("HOME", str(tmp_path))
    assert (
        cli.command_train(
            argparse.Namespace(
                input=str(data_file),
                output=str(model_file),
                epochs=12,
                walk_forward=False,
                walk_forward_train=10,
                walk_forward_test=5,
                walk_forward_step=1,
                calibrate_threshold=False,
            )
        )
        == 0
    )


def test_command_train_accepts_profit_threshold_candidate(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(320)
    ]
    data_file = tmp_path / "history.json"
    model_file = tmp_path / "model.json"
    data_file.write_text(json.dumps(candles), encoding="utf-8")

    class _ProfitCalibration:
        accepted = True
        threshold = 0.7
        best_threshold = 0.7
        best_score = 3.0
        baseline_score = 1.0
        realized_pnl = 2.0
        baseline_realized_pnl = -1.0
        closed_trades = 4
        baseline_closed_trades = 18

        def asdict(self) -> dict[str, object]:
            return {
                "score": 3.0,
                "realized_pnl": 2.0,
                "closed_trades": 4,
                "best_threshold": 0.7,
                "best_score": self.best_score,
                "baseline_score": self.baseline_score,
                "baseline_realized_pnl": self.baseline_realized_pnl,
                "baseline_closed_trades": self.baseline_closed_trades,
            }

    reports = [
        SimpleNamespace(
            accuracy=0.50,
            precision=0.40,
            recall=0.60,
            f1=0.48,
            threshold=0.5,
            true_positive=4,
            false_positive=6,
            true_negative=10,
            false_negative=3,
        ),
        SimpleNamespace(
            accuracy=0.55,
            precision=0.42,
            recall=0.50,
            f1=0.46,
            threshold=0.58,
            true_positive=4,
            false_positive=5,
            true_negative=11,
            false_negative=4,
        ),
        SimpleNamespace(
            accuracy=0.80,
            precision=0.50,
            recall=0.20,
            f1=0.29,
            threshold=0.7,
            true_positive=3,
            false_positive=3,
            true_negative=15,
            false_negative=12,
        ),
    ]
    monkeypatch.setattr(
        cli, "calibrate_threshold_for_backtest", lambda *_a, **_k: _ProfitCalibration()
    )
    monkeypatch.setattr(
        cli, "evaluate_classification", lambda *_a, **_k: reports.pop(0)
    )

    assert (
        cli.command_train(
            argparse.Namespace(
                input=str(data_file),
                output=str(model_file),
                epochs=12,
                walk_forward=False,
                walk_forward_train=10,
                walk_forward_test=5,
                walk_forward_step=1,
                calibrate_threshold=True,
            )
        )
        == 0
    )
    output = capsys.readouterr().out
    model_payload = json.loads(model_file.read_text(encoding="utf-8"))
    assert "profit threshold candidate: accepted" in output
    assert model_payload["decision_threshold"] == 0.7
    assert model_payload["threshold_source"] == "profit_backtest"
    assert model_payload["threshold_calibration_score"] == 3.0
    assert model_payload["threshold_calibration_trades"] == 4


def test_command_train_keeps_strategy_threshold_when_profit_candidate_rejected(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig(signal_threshold=0.61))
    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(320)
    ]
    data_file = tmp_path / "history.json"
    model_file = tmp_path / "model.json"
    data_file.write_text(json.dumps(candles), encoding="utf-8")

    class _RejectedProfitCalibration:
        accepted = False
        threshold = 0.2
        best_threshold = 0.2
        best_score = -1.0
        baseline_score = 0.0
        realized_pnl = -4.0
        baseline_realized_pnl = 0.0
        closed_trades = 3
        baseline_closed_trades = 2

        def asdict(self) -> dict[str, object]:
            return {
                "score": -1.0,
                "realized_pnl": -4.0,
                "closed_trades": 3,
                "best_threshold": 0.2,
                "best_score": self.best_score,
                "baseline_score": self.baseline_score,
                "baseline_realized_pnl": self.baseline_realized_pnl,
                "baseline_closed_trades": self.baseline_closed_trades,
            }

    reports = [
        SimpleNamespace(
            accuracy=0.55,
            precision=0.45,
            recall=0.50,
            f1=0.47,
            threshold=0.61,
            true_positive=5,
            false_positive=6,
            true_negative=10,
            false_negative=5,
        ),
        SimpleNamespace(
            accuracy=0.65,
            precision=0.50,
            recall=0.70,
            f1=0.58,
            threshold=0.2,
            true_positive=7,
            false_positive=7,
            true_negative=9,
            false_negative=3,
        ),
        SimpleNamespace(
            accuracy=0.40,
            precision=0.20,
            recall=0.20,
            f1=0.20,
            threshold=0.2,
            true_positive=2,
            false_positive=8,
            true_negative=5,
            false_negative=8,
        ),
    ]
    monkeypatch.setattr(cli, "calibrate_threshold", lambda *_args, **_kwargs: 0.2)
    monkeypatch.setattr(
        cli,
        "calibrate_threshold_for_backtest",
        lambda *_args, **_kwargs: _RejectedProfitCalibration(),
    )
    monkeypatch.setattr(
        cli, "evaluate_classification", lambda *_args, **_kwargs: reports.pop(0)
    )

    assert (
        cli.command_train(
            argparse.Namespace(
                input=str(data_file),
                output=str(model_file),
                epochs=12,
                walk_forward=False,
                walk_forward_train=10,
                walk_forward_test=5,
                walk_forward_step=1,
                calibrate_threshold=True,
            )
        )
        == 0
    )
    output = capsys.readouterr().out
    model_payload = json.loads(model_file.read_text(encoding="utf-8"))
    assert "profit threshold candidate: rejected" in output
    assert model_payload["decision_threshold"] == 0.61
    assert model_payload["threshold_source"] == "strategy"
    assert model_payload["threshold_calibration_score"] == -1.0


def test_command_train_rejects_bad_json_input(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    bad_input = tmp_path / "bad.json"
    bad_input.write_text("{", encoding="utf-8")
    assert (
        cli.command_train(
            argparse.Namespace(
                input=str(bad_input),
                output=str(tmp_path / "model.json"),
                epochs=12,
                walk_forward=False,
                walk_forward_train=10,
                walk_forward_test=5,
                walk_forward_step=1,
                calibrate_threshold=False,
            )
        )
        == 2
    )


def test_command_train_walk_forward_unavailable_still_succeeds(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(260)
    ]
    data_file = tmp_path / "history.json"
    data_file.write_text(json.dumps(candles), encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "walk_forward_report",
        lambda *_a, **_k: (_ for _ in ()).throw(ValueError("not enough rows")),
    )
    assert (
        cli.command_train(
            argparse.Namespace(
                input=str(data_file),
                output=str(tmp_path / "model.json"),
                epochs=12,
                walk_forward=True,
                walk_forward_train=1000,
                walk_forward_test=1000,
                walk_forward_step=10,
                calibrate_threshold=False,
            )
        )
        == 0
    )
    assert "walk-forward unavailable" in capsys.readouterr().out


def test_command_train_rejects_invalid_optimizer_parameters(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: [object()]
    )
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: [object()])

    base = dict(
        input="history.json",
        output=str(tmp_path / "model.json"),
        preset="custom",
        epochs=10,
        seed=7,
        walk_forward=False,
        walk_forward_train=10,
        walk_forward_test=5,
        walk_forward_step=1,
        calibrate_threshold=False,
    )
    assert (
        cli.command_train(argparse.Namespace(**base, learning_rate=0.0, l2_penalty=0.0))
        == 2
    )
    assert "learning_rate must be > 0" in capsys.readouterr().err
    assert (
        cli.command_train(
            argparse.Namespace(**base, learning_rate=0.1, l2_penalty=-0.1)
        )
        == 2
    )
    assert "l2_penalty must be >= 0" in capsys.readouterr().err
    with pytest.raises(ValueError, match="unsupported compute backend"):
        RuntimeConfig(compute_backend="not-real")


def test_command_train_handles_no_calibration_split(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    rows = [
        SimpleNamespace(timestamp=1, close=100.0, features=(0.0,), label=0),
        SimpleNamespace(timestamp=2, close=101.0, features=(1.0,), label=1),
    ]
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: [object()]
    )
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: rows)

    assert (
        cli.command_train(
            argparse.Namespace(
                input="history.json",
                output=str(tmp_path / "model.json"),
                preset="custom",
                epochs=3,
                learning_rate=0.05,
                l2_penalty=0.0,
                seed=7,
                walk_forward=False,
                walk_forward_train=10,
                walk_forward_test=5,
                walk_forward_step=1,
                calibrate_threshold=False,
            )
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "probability calibration: fail" in output


def test_command_train_artifact_includes_signature(tmp_path, monkeypatch) -> None:
    strategy = StrategyConfig(
        feature_windows=(4, 20), label_threshold=0.002, training_epochs=7
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(api_key="secret-key", api_secret="secret-value"))
    save_strategy(strategy)

    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(300)
    ]
    history = tmp_path / "history.json"
    model_file = tmp_path / "model.json"
    history.write_text(json.dumps(candles), encoding="utf-8")

    captured: list[tuple[str, str, dict[str, object]]] = []

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        captured.append((kind, str(output_dir), payload))
        return output_dir / "artifact.json"

    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)

    assert (
        cli.command_train(
            argparse.Namespace(
                input=str(history),
                output=str(model_file),
                epochs=11,
                walk_forward=False,
                walk_forward_train=10,
                walk_forward_test=5,
                walk_forward_step=1,
                calibrate_threshold=False,
            )
        )
        == 0
    )

    assert len(captured) == 1
    kind, _output_dir, payload = captured[0]
    assert kind == "train"
    assert payload["seed"] == 7
    expected_signature = feature_signature(
        strategy.feature_windows[0],
        strategy.feature_windows[1],
        strategy.label_threshold,
        feature_version=strategy.feature_version,
    )
    assert payload["model"]["feature_signature"] == expected_signature
    assert payload["runtime"]["api_key"] == "<redacted>"
    assert payload["runtime"]["api_secret"] == "<redacted>"


def test_command_train_written_artifact_does_not_leak_credentials(
    tmp_path, monkeypatch
) -> None:
    strategy = StrategyConfig()
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(api_key="secret-key", api_secret="secret-value"))
    save_strategy(strategy)
    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(320)
    ]
    data_file = tmp_path / "history.json"
    model_file = tmp_path / "model.json"
    data_file.write_text(json.dumps(candles), encoding="utf-8")

    assert (
        cli.command_train(
            argparse.Namespace(
                input=str(data_file),
                output=str(model_file),
                epochs=12,
                walk_forward=False,
                walk_forward_train=10,
                walk_forward_test=5,
                walk_forward_step=1,
                calibrate_threshold=False,
            )
        )
        == 0
    )

    artifact_text = next(tmp_path.glob("train_run_*.json")).read_text(encoding="utf-8")
    assert "secret-key" not in artifact_text
    assert "secret-value" not in artifact_text
    assert "<redacted>" in artifact_text


def test_command_evaluate_runs_with_model_file(tmp_path, monkeypatch) -> None:
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())

    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(240)
    ]
    data_file = tmp_path / "history.json"
    model_file = tmp_path / "model.json"
    data_file.write_text(json.dumps(candles), encoding="utf-8")
    model_file.write_text(
        json.dumps(
            {
                "weights": [0.1] + [0.0] * 12,
                "bias": 0.01,
                "feature_version": "v1",
                "feature_dim": 13,
                "epochs": 5,
                "feature_means": [1.0] * 13,
                "feature_stds": [1.0] * 13,
                "feature_signature": cli._strategy_feature_signature(StrategyConfig()),
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    assert (
        cli.command_evaluate(
            argparse.Namespace(
                input=str(data_file),
                model=str(model_file),
                threshold=None,
                calibrate_threshold=False,
            )
        )
        == 0
    )


def test_command_evaluate_artifact_is_emitted(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(api_key="secret-key", api_secret="secret-value"))
    save_strategy(StrategyConfig())
    captured: list[tuple[str, str, dict[str, object]]] = []

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        captured.append((kind, str(output_dir), payload))
        return output_dir / "evaluate.json"

    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)

    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(240)
    ]
    data_file = tmp_path / "history.json"
    model_file = tmp_path / "model.json"
    data_file.write_text(json.dumps(candles), encoding="utf-8")
    model_file.write_text(
        json.dumps(
            {
                "weights": [0.1] + [0.0] * 12,
                "bias": 0.01,
                "feature_version": "v1",
                "feature_dim": 13,
                "epochs": 5,
                "feature_means": [1.0] * 13,
                "feature_stds": [1.0] * 13,
                "feature_signature": cli._strategy_feature_signature(StrategyConfig()),
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    assert (
        cli.command_evaluate(
            argparse.Namespace(
                input=str(data_file),
                model=str(model_file),
                threshold=None,
                calibrate_threshold=False,
            )
        )
        == 0
    )

    assert len(captured) == 1
    kind, _output_dir, payload = captured[0]
    assert kind == "evaluate"
    assert payload["command"] == "evaluate"
    assert payload["runtime"]["api_key"] == "<redacted>"
    assert payload["runtime"]["api_secret"] == "<redacted>"


def test_command_evaluate_prints_zero_train_metrics_when_split_has_no_train_rows(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())

    row = SimpleNamespace(timestamp=1, features=(0.0,), label=1)
    model_file = tmp_path / "model.json"
    model_file.write_text(
        json.dumps(
            {
                "weights": [0.0],
                "bias": 0.0,
                "feature_dim": 1,
                "epochs": 1,
                "feature_version": "v1",
                "feature_means": [0.0],
                "feature_stds": [1.0],
                "feature_signature": cli._strategy_feature_signature(StrategyConfig()),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: [object()]
    )
    monkeypatch.setattr(
        cli, "_build_model_rows", lambda _candles, _cfg, **_kwargs: [row]
    )
    monkeypatch.setattr(
        cli,
        "temporal_validation_split",
        lambda _rows: TemporalValidationSplit([], [], [row]),
    )

    assert (
        cli.command_evaluate(
            argparse.Namespace(
                input="x",
                model=str(model_file),
                threshold=None,
                calibrate_threshold=False,
            )
        )
        == 0
    )
    assert (
        "train_accuracy: 0.000 precision=0.000 recall=0.000 f1=0.000"
        in capsys.readouterr().out
    )


def test_command_evaluate_rejects_bad_json_input(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    bad_input = tmp_path / "history.json"
    bad_input.write_text("{", encoding="utf-8")
    assert (
        cli.command_evaluate(
            argparse.Namespace(
                input=str(bad_input),
                model=str(tmp_path / "model.json"),
                threshold=None,
                calibrate_threshold=False,
            )
        )
        == 2
    )


def test_command_evaluate_rejects_invalid_model_payload(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(240)
    ]
    data_file = tmp_path / "history.json"
    data_file.write_text(json.dumps(candles), encoding="utf-8")
    model_file = tmp_path / "model.json"
    model_file.write_text("{", encoding="utf-8")
    assert (
        cli.command_evaluate(
            argparse.Namespace(
                input=str(data_file),
                model=str(model_file),
                threshold=None,
                calibrate_threshold=False,
            )
        )
        == 2
    )


def test_command_backtest_rejects_invalid_model_payload(tmp_path, monkeypatch) -> None:
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    monkeypatch.setenv("HOME", str(tmp_path))
    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(220)
    ]
    input_file = tmp_path / "hist.json"
    model_file = tmp_path / "model.json"
    input_file.write_text(json.dumps(candles), encoding="utf-8")
    model_file.write_text("{", encoding="utf-8")
    assert (
        cli.command_backtest(
            argparse.Namespace(
                input=str(input_file), model=str(model_file), start_cash=1000.0
            )
        )
        == 2
    )


def test_command_backtest_rejects_bad_json_input(tmp_path, monkeypatch) -> None:
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    monkeypatch.setenv("HOME", str(tmp_path))
    input_file = tmp_path / "hist.json"
    model_file = tmp_path / "model.json"
    input_file.write_text("{", encoding="utf-8")
    model_file.write_text("{}", encoding="utf-8")
    assert (
        cli.command_backtest(
            argparse.Namespace(
                input=str(input_file), model=str(model_file), start_cash=1000.0
            )
        )
        == 2
    )


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("data", "Tune data load failed"),
        ("window", "Tune window invalid"),
        ("settings", "Tune settings invalid"),
        ("rows", "Need more data rows"),
    ],
)
def test_tune_checks_local_inputs_before_futures_lookup(
    tmp_path, monkeypatch, capsys, failure: str, message: str
) -> None:
    runtime = RuntimeConfig(
        market_type="futures", api_key="fixture-key", api_secret="fixture-secret"
    )
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    requests = []

    class Client:
        def get_max_leverage(self, symbol):
            requests.append(symbol)
            return 10.0

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: Client())

    history = tmp_path / "history.json"
    history.write_text("{}" if failure == "data" else "[]", encoding="utf-8")
    args = argparse.Namespace(
        input=str(history),
        from_date="invalid" if failure == "window" else None,
        compute_backend="invalid" if failure == "settings" else "cpu",
    )
    assert cli.command_tune(args) == 2
    result = capsys.readouterr()
    assert message in result.err + result.out
    assert requests == []


@pytest.mark.parametrize(("venue_cap", "expected"), [(3.0, 3.0), (None, 5.0)])
def test_tune_uses_futures_leverage_for_eligible_local_data(
    monkeypatch, venue_cap: float | None, expected: float
) -> None:
    runtime = RuntimeConfig(
        market_type="futures", api_key="fixture-key", api_secret="fixture-secret"
    )
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: _simple_candles(240)
    )
    requests = []
    leverage = []

    class Client:
        def get_max_leverage(self, symbol):
            requests.append(symbol)
            if venue_cap is None:
                raise BinanceAPIError("fixture leverage lookup failed")
            return venue_cap

    def backtest(_rows, _model, strategy, **_kwargs):
        leverage.append(strategy.leverage)
        return SimpleNamespace(realized_pnl=1.0, total_fees=0.0, closed_trades=1)

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: Client())
    monkeypatch.setattr(
        cli,
        "train",
        lambda *_args, **_kwargs: SimpleNamespace(predict_proba=lambda _features: 0.5),
    )
    monkeypatch.setattr(cli, "run_backtest", backtest)
    args = argparse.Namespace(
        input="history.json",
        compute_backend="cpu",
        save_best=False,
        steps=1,
        min_risk=0.002,
        max_risk=0.002,
        min_leverage=5.0,
        max_leverage=5.0,
        min_threshold=0.6,
        max_threshold=0.6,
        min_take=0.02,
        max_take=0.02,
        min_stop=0.01,
        max_stop=0.01,
    )

    assert cli.command_tune(args) == 0
    assert requests == [runtime.symbol]
    assert leverage == [expected]


def test_tune_replays_each_effective_setting_once_and_keeps_first_tie(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "load_runtime", RuntimeConfig)
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: _simple_candles(240)
    )
    monkeypatch.setattr(
        cli,
        "train",
        lambda *_args, **_kwargs: SimpleNamespace(predict_proba=lambda _: 0.5),
    )
    replays: list[StrategyConfig] = []
    selected: list[StrategyConfig] = []

    def replay(_rows, _model, cfg, **_kwargs):
        replays.append(cfg)
        return SimpleNamespace(realized_pnl=1.0, total_fees=0.0, closed_trades=1)

    monkeypatch.setattr(cli, "run_backtest", replay)
    monkeypatch.setattr(cli, "save_strategy", selected.append)
    args = argparse.Namespace(
        input="history.json",
        compute_backend="cpu",
        save_best=True,
        steps=3,
        min_risk=0.0,
        max_risk=0.00005,
        min_leverage=21.0,
        max_leverage=23.0,
        min_threshold=-1.0,
        max_threshold=0.0,
        min_take=0.03,
        max_take=0.05,
        min_stop=-0.02,
        max_stop=0.0,
    )

    assert cli.command_tune(args) == 0
    assert [cfg.take_profit_pct for cfg in replays] == pytest.approx([0.03, 0.04, 0.05])
    assert selected == replays[:1]
    assert all(
        (cfg.risk_per_trade, cfg.leverage, cfg.signal_threshold, cfg.stop_loss_pct)
        == (0.0001, 20.0, 0.05, 0.0)
        for cfg in replays
    )


@pytest.mark.parametrize(("steps", "expected_status"), [(0, 2), (2, 0)])
def test_tune_reuses_the_fit_and_scored_rows_for_each_candidate(
    monkeypatch, steps: int, expected_status: int
) -> None:
    monkeypatch.setattr(cli, "load_runtime", RuntimeConfig)
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: _simple_candles(240)
    )
    fits = []
    replays = []
    scored = []

    def predict_proba(features):
        scored.append(features)
        return 0.5

    def train(_rows, *, epochs, **_kwargs):
        model = SimpleNamespace(predict_proba=predict_proba)
        fits.append((model, epochs))
        return model

    def backtest(rows, model, _strategy, **kwargs):
        replays.append((model, len(rows), kwargs))
        return SimpleNamespace(realized_pnl=1.0, total_fees=0.0, closed_trades=1)

    monkeypatch.setattr(cli, "train", train)
    monkeypatch.setattr(cli, "run_backtest", backtest)
    args = argparse.Namespace(
        input="history.json",
        compute_backend="cpu",
        save_best=False,
        steps=steps,
        min_risk=0.002,
        max_risk=0.003,
        min_leverage=1.0,
        max_leverage=2.0,
        min_threshold=0.58,
        max_threshold=0.65,
        min_take=0.02,
        max_take=0.03,
        min_stop=0.01,
        max_stop=0.02,
    )

    assert cli.command_tune(args) == expected_status
    assert len(fits) == int(steps > 0)
    assert len(replays) == steps**5
    if fits:
        assert fits[0][1] == max(50, StrategyConfig().training_epochs // 2)
        assert all(model is fits[0][0] for model, _, _ in replays)
        assert len(scored) == replays[0][1]
        for field in (
            "precomputed_probabilities",
            "precomputed_regime_scores",
            "precomputed_liquidity_adjustments",
        ):
            expected = replays[0][2][field]
            assert len(expected) == len(scored)
            assert all(kwargs[field] is expected for _, _, kwargs in replays)
        assert replays[0][2]["precomputed_score_backend"].kind == "cpu"
    else:
        assert scored == []


@pytest.mark.parametrize(
    ("bounds", "field"),
    [
        ({"min_risk": float("nan")}, "risk"),
        ({"max_leverage": float("inf")}, "leverage"),
        ({"min_take": -1e308, "max_take": 1e308}, "take-profit"),
    ],
)
def test_tune_rejects_nonfinite_grids_before_lookup_or_fit(
    monkeypatch, capsys, bounds: dict[str, float], field: str
) -> None:
    runtime = RuntimeConfig(
        market_type="futures", api_key="fixture-key", api_secret="fixture-secret"
    )
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: _simple_candles(240)
    )
    calls = []

    def build_client(_runtime):
        calls.append("leverage")
        return SimpleNamespace(get_max_leverage=lambda _symbol: 10.0)

    def train(_rows, **_kwargs):
        calls.append("fit")
        return SimpleNamespace(predict_proba=lambda _features: 0.5)

    monkeypatch.setattr(cli, "_build_client", build_client)
    monkeypatch.setattr(cli, "train", train)
    monkeypatch.setattr(
        cli,
        "run_backtest",
        lambda *_args, **_kwargs: SimpleNamespace(
            realized_pnl=1.0, total_fees=0.0, closed_trades=1
        ),
    )
    grid = {
        "min_risk": 0.002,
        "max_risk": 0.003,
        "min_leverage": 1.0,
        "max_leverage": 2.0,
        "min_threshold": 0.58,
        "max_threshold": 0.65,
        "min_take": 0.02,
        "max_take": 0.03,
        "min_stop": 0.01,
        "max_stop": 0.02,
    }
    grid.update(bounds)
    args = argparse.Namespace(
        input="history.json",
        compute_backend="cpu",
        save_best=False,
        steps=2,
        **grid,
    )

    assert cli.command_tune(args) == 2
    assert f"Tune grid invalid: {field} bounds" in capsys.readouterr().err
    assert calls == []


def test_command_tune_needs_more_rows(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(80)
    ]
    data_file = tmp_path / "history.json"
    data_file.write_text(json.dumps(candles), encoding="utf-8")
    assert (
        cli.command_tune(
            argparse.Namespace(
                input=str(data_file),
                save_best=False,
                min_risk=0.002,
                max_risk=0.02,
                steps=2,
                min_leverage=1.0,
                max_leverage=2.0,
                min_threshold=0.52,
                max_threshold=0.6,
                min_take=0.01,
                max_take=0.02,
                min_stop=0.008,
                max_stop=0.02,
            )
        )
        == 2
    )
    assert "Need more data rows" in capsys.readouterr().out


def test_command_tune_uses_fallback_and_can_save_best(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(320)
    ]
    data_file = tmp_path / "history.json"
    data_file.write_text(json.dumps(candles), encoding="utf-8")

    monkeypatch.setattr(
        cli,
        "run_backtest",
        lambda *_a, **_k: SimpleNamespace(
            realized_pnl=-5.0,
            total_fees=1.0,
            max_drawdown=0.1,
            closed_trades=1,
            stopped_by_drawdown=True,
        ),
    )

    assert (
        cli.command_tune(
            argparse.Namespace(
                input=str(data_file),
                save_best=True,
                min_risk=0.002,
                max_risk=0.003,
                steps=1,
                min_leverage=1.0,
                max_leverage=1.0,
                min_threshold=0.52,
                max_threshold=0.52,
                min_take=0.01,
                max_take=0.01,
                min_stop=0.008,
                max_stop=0.008,
            )
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "all tune candidates hit drawdown limit" in output
    assert "Saved tuned strategy." in output


def test_command_live_paper_flag_overrides_runtime_live_without_credentials(
    tmp_path, monkeypatch
) -> None:
    class _LiveClient:
        def ensure_btcusdc(self):
            return {"symbol": "BTCUSDC"}

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            return {"symbol": symbol, "side": side, "size": size, "dry_run": dry_run}

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=5.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.95

        def predict(self, _features: tuple[float, ...], threshold: float) -> int:
            return int(0.95 >= threshold)

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=False, market_type="spot", api_key="", api_secret=""
        )
    )
    save_strategy(StrategyConfig(risk_per_trade=0.001, max_position_pct=0.2))
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _LiveClient())
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)
    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=True,
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 0
    )


def test_command_live_spot_leverage_override_is_inactive(
    tmp_path, monkeypatch, capsys
) -> None:
    class _LiveClient:
        def ensure_btcusdc(self):
            return {"symbol": "BTCUSDC"}

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            return {
                "symbol": symbol,
                "side": side,
                "size": size,
                "dry_run": dry_run,
                "leverage": leverage,
            }

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=5.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.95

        def predict(self, _features: tuple[float, ...], threshold: float) -> int:
            return int(0.95 >= threshold)

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(StrategyConfig(risk_per_trade=0.001, max_position_pct=0.2))
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _LiveClient())
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)
    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=False,
                leverage=20.0,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 0
    )
    assert "Leverage override is spot-inactive" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["backtest", "backtest-chart", "evaluate"])
def test_model_commands_report_non_utf8_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    from dataclasses import asdict

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(compute_backend="cpu"))
    path = tmp_path / "model.json"
    path.write_bytes(b"\xff")
    data = tmp_path / "candles.json"
    data.write_text(
        json.dumps([asdict(candle) for candle in _simple_candles(120)]),
        encoding="utf-8",
    )
    args = [command, "--input", str(data), "--model", str(path)]
    if command != "evaluate":
        args += ["--compute-backend", "cpu"]

    assert cli.main(args) == 2
    diagnostic = capsys.readouterr().err
    assert "Model load failed" in diagnostic and "UTF-8" in diagnostic
    assert path.read_bytes() == b"\xff"
    assert not list(tmp_path.glob("*_run_*.json"))


@pytest.mark.parametrize("command", ["backtest", "backtest-chart"])
@pytest.mark.parametrize("cash", ["nan", "inf", "-inf"])
def test_backtest_cli_rejects_nonfinite_starting_cash_before_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    cash: str,
) -> None:
    def unexpected_reader(*_args, **_kwargs):
        pytest.fail("the command read candles for invalid starting cash")

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli, "_load_rows_for_command", unexpected_reader)
    model = tmp_path / "model.json"
    model.write_text("{}", encoding="utf-8")
    args = [
        command,
        "--model",
        str(model),
        f"--start-cash={cash}",
        "--compute-backend",
        "cpu",
    ]
    output = tmp_path / "chart.svg"
    if command == "backtest-chart":
        args += ["--output", str(output)]

    assert cli.main(args) == 2
    assert "starting cash must be a finite number" in capsys.readouterr().err
    assert not output.exists()
    assert not list(tmp_path.glob("backtest_run_*.json"))


@pytest.mark.parametrize("command", ["backtest", "backtest-chart"])
def test_backtest_cli_rejects_nonfinite_output_before_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(interval="1m"))
    model = TrainedModel(
        weights=[0.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )
    row = cli.ModelRow(timestamp=60_000, close=100.0, features=(0.0,), label=0)
    monkeypatch.setattr(cli, "_load_readiness_model", lambda *_args: (model,))
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: _simple_candles(1)
    )
    monkeypatch.setattr(
        cli, "_backtest_rows_for_model", lambda *_args, **_kwargs: [row]
    )
    simulated = cli.run_backtest([row], model, StrategyConfig(), compute_backend="cpu")
    damaged = replace(
        simulated,
        realized_pnl=math.nan,
        equity_curve=({"timestamp": 60_000, "equity": math.nan, "drawdown": 0.0},),
    )
    monkeypatch.setattr(cli, "run_backtest", lambda *_args, **_kwargs: damaged)
    path = tmp_path / "model.json"
    path.touch()
    output = tmp_path / "chart.svg"
    args = [command, "--model", str(path), "--compute-backend", "cpu"]
    if command == "backtest-chart":
        args += ["--output", str(output)]

    assert cli.main(args) == 2
    assert "publication failed" in capsys.readouterr().err
    assert not output.exists()
    assert not list(tmp_path.glob("backtest_run_*.json"))


@pytest.mark.parametrize(
    ("command", "diagnostic"),
    [("backtest", "Backtest"), ("backtest_chart", "Backtest chart")],
)
def test_backtest_commands_keep_their_invalid_backend_diagnostic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    diagnostic: str,
) -> None:
    monkeypatch.setattr(cli, "load_runtime", RuntimeConfig)
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: _simple_candles(1)
    )
    monkeypatch.setattr(
        cli, "_load_readiness_model", lambda *_args: (object(), "runtime")
    )
    model = tmp_path / "model.json"
    model.touch()

    status = getattr(cli, f"command_{command}")(
        argparse.Namespace(
            input="candles.json", model=str(model), compute_backend="unknown"
        )
    )

    assert status == 2
    assert (
        f"{diagnostic} settings invalid: unknown compute backend 'unknown'."
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("command", ["backtest", "backtest_chart"])
def test_backtest_commands_report_only_closed_unique_candles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    from dataclasses import asdict

    from simple_ai_trading.model import serialize_model

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(interval="1m"))
    strategy = StrategyConfig()
    save_strategy(strategy)
    candles = _simple_candles(n=220)
    last = candles[-1]
    future = replace(last, open_time=4_102_444_800_000, close_time=4_102_444_860_000)
    duplicates = [replace(candles[10], quote_volume=10.0)]
    source = tmp_path / "candles.json"
    source.write_text(
        json.dumps([asdict(c) for c in [future, *duplicates, *candles]]),
        encoding="utf-8",
    )
    model_path = tmp_path / "model.json"
    dimension = len(strategy.enabled_features)
    serialize_model(
        TrainedModel(
            weights=[0.0] * dimension,
            bias=0.0,
            feature_dim=dimension,
            epochs=1,
            feature_means=[0.0] * dimension,
            feature_stds=[1.0] * dimension,
            feature_signature=cli._strategy_feature_signature(strategy),
        ),
        model_path,
    )
    artifact = {}

    def record_artifact(kind, output_dir, payload, *, allow_nan=True):
        assert not allow_nan
        artifact.update(payload)
        return output_dir / f"{kind}.json"

    monkeypatch.setattr(cli, "_persist_run_artifact", record_artifact)
    output = tmp_path / "equity.svg"
    args = argparse.Namespace(
        input=str(source),
        model=str(model_path),
        output=str(output),
        start_cash=1000.0,
        compute_backend="cpu",
        score_batch_size=16,
    )

    assert getattr(cli, f"command_{command}")(args) == 0
    if command == "backtest":
        coverage = artifact["data_coverage"]
        assert coverage["candles_available"] == coverage["candles_used"] == 220
        assert coverage["used_end_ms"] == last.close_time
    else:
        assert output.is_file()
        coverage = next(
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("data_span: ")
        )
        assert " -> 1970-01-01T03:40:00Z interval=1m candles=220 " in coverage
        assert coverage.endswith("coverage=1.0000 gaps=0")


def test_same_instant_cli_artifacts_remain_independently_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.time, "time", lambda: 1_700_000_000.0)
    first = cli._persist_run_artifact("backtest", tmp_path, {"run": 1}, allow_nan=False)
    second = cli._persist_run_artifact(
        "backtest", tmp_path, {"run": 2}, allow_nan=False
    )

    assert set(tmp_path.glob("backtest_run_*.json")) == {first, second}
    assert first != second
    assert json.loads(first.read_text(encoding="utf-8")) == {"run": 1}
    assert json.loads(second.read_text(encoding="utf-8")) == {"run": 2}


def test_command_backtest_artifact_is_emitted(tmp_path, monkeypatch, capsys) -> None:
    from simple_ai_trading.model import serialize_model

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(api_key="secret-key", api_secret="secret-value"))
    save_strategy(StrategyConfig())
    captured: list[tuple[str, str, dict[str, object]]] = []

    def fake_persist(
        kind: str,
        output_dir: Path,
        payload: dict[str, object],
        *,
        allow_nan: bool = True,
    ) -> Path:
        assert not allow_nan
        captured.append((kind, str(output_dir), payload))
        return output_dir / "backtest.json"

    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)

    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(220)
    ]
    input_file = tmp_path / "hist.json"
    model_file = tmp_path / "model.json"
    input_file.write_text(json.dumps(candles), encoding="utf-8")
    serialize_model(
        TrainedModel(
            weights=[0.0] * 13,
            bias=0.0,
            feature_dim=13,
            epochs=5,
            feature_means=[0.0] * 13,
            feature_stds=[1.0] * 13,
            feature_signature=cli._strategy_feature_signature(StrategyConfig()),
        ),
        model_file,
    )

    assert (
        cli.command_backtest(
            argparse.Namespace(
                input=str(input_file),
                model=str(model_file),
                start_cash=1000.0,
                compute_backend="cpu",
                score_batch_size=4,
            )
        )
        == 0
    )

    assert len(captured) == 1
    kind, _output_dir, payload = captured[0]
    assert kind == "backtest"
    assert payload["command"] == "backtest"
    assert payload["runtime"]["api_key"] == "<redacted>"
    assert payload["runtime"]["api_secret"] == "<redacted>"
    assert payload["scoring_backend"]["kind"] == "cpu"
    assert payload["scoring_backend"]["score_batch_size"] == 4

    def fake_run_backtest(*_args, **kwargs):
        assert kwargs["compute_backend"] == "directml"
        assert kwargs["score_batch_size"] == 16
        return SimpleNamespace(
            trades=0,
            win_rate=0.0,
            realized_pnl=0.0,
            total_fees=0.0,
            max_exposure=0.0,
            starting_cash=1000.0,
            ending_cash=1000.0,
            buy_hold_pnl=0.0,
            edge_vs_buy_hold=0.0,
            max_drawdown=0.0,
            stopped_by_drawdown=False,
            trades_per_day_cap_hit=0,
            closed_trades=0,
            gross_exposure=0.0,
            scoring_backend_requested="directml",
            scoring_backend_kind="directml",
            scoring_backend_device="privateuseone:0",
            scoring_backend_reason="",
        )

    original_backtest_rows_for_model = cli._backtest_rows_for_model

    def cpu_prepared_rows(candles_arg, strategy_arg, model_arg, *, compute_backend):
        assert compute_backend == "directml"
        return original_backtest_rows_for_model(
            candles_arg,
            strategy_arg,
            model_arg,
            compute_backend="cpu",
        )

    monkeypatch.setattr(cli, "_backtest_rows_for_model", cpu_prepared_rows)
    monkeypatch.setattr(
        cli,
        "resolve_backend",
        lambda requested: BackendInfo(
            requested=requested,
            kind="directml",
            device="privateuseone:0",
            vendor="Test DirectML",
            reason="",
        ),
    )
    monkeypatch.setattr(cli, "run_backtest", fake_run_backtest)
    assert (
        cli.command_backtest(
            argparse.Namespace(
                input=str(input_file),
                model=str(model_file),
                start_cash=1000.0,
                compute_backend="directml",
                score_batch_size=16,
            )
        )
        == 0
    )
    assert "scoring_backend: directml device=privateuseone:0" in capsys.readouterr().out


def test_command_backtest_uses_top_of_book_execution_db(
    tmp_path, monkeypatch, capsys
) -> None:
    from simple_ai_trading.market_store import MarketDataStore
    from simple_ai_trading.model import serialize_model

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(symbol="ETHUSDC", market_type="spot"))
    save_strategy(StrategyConfig(max_spread_bps=5.0))
    captured: dict[str, object] = {}

    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 10.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(220)
    ]
    input_file = tmp_path / "hist.json"
    model_file = tmp_path / "model.json"
    db_file = tmp_path / "market.sqlite"
    input_file.write_text(json.dumps(candles), encoding="utf-8")
    serialize_model(
        TrainedModel(
            weights=[0.0] * 13,
            bias=0.0,
            feature_dim=13,
            epochs=5,
            feature_means=[0.0] * 13,
            feature_stds=[1.0] * 13,
            feature_signature=cli._strategy_feature_signature(StrategyConfig()),
        ),
        model_file,
    )
    with MarketDataStore(db_file) as store:
        store.insert_top_of_book_snapshot(
            "binance",
            "ETHUSDC",
            "spot",
            {
                "bidPrice": "2500.00",
                "bidQty": "12",
                "askPrice": "2500.50",
                "askQty": "10",
            },
            ts_ms=int(cli.time.time() * 1000),
        )

    def fake_persist(
        kind: str,
        output_dir: Path,
        payload: dict[str, object],
        *,
        allow_nan: bool = True,
    ) -> Path:
        assert not allow_nan
        captured["artifact"] = payload
        return output_dir / f"{kind}.json"

    def fake_run_backtest(*_args, **kwargs):
        captured["profile"] = kwargs.get("symbol_profile")
        return SimpleNamespace(
            trades=0,
            win_rate=0.0,
            realized_pnl=0.0,
            total_fees=0.0,
            max_exposure=0.0,
            starting_cash=1000.0,
            ending_cash=1000.0,
            buy_hold_pnl=0.0,
            edge_vs_buy_hold=0.0,
            max_drawdown=0.0,
            stopped_by_drawdown=False,
            trades_per_day_cap_hit=0,
            closed_trades=0,
            gross_exposure=0.0,
            scoring_backend_requested="cpu",
            scoring_backend_kind="cpu",
            scoring_backend_device="cpu",
            scoring_backend_reason="",
        )

    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli, "run_backtest", fake_run_backtest)

    assert (
        cli.command_backtest(
            argparse.Namespace(
                input=str(input_file),
                model=str(model_file),
                start_cash=1000.0,
                compute_backend="cpu",
                score_batch_size=4,
                execution_db=str(db_file),
            )
        )
        == 0
    )

    profile = captured["profile"]
    assert getattr(profile, "symbol") == "ETHUSDC"
    assert getattr(profile, "spread_bps") > 0.0
    artifact = captured["artifact"]
    assert artifact["execution_profile"]["profile"]["symbol"] == "ETHUSDC"
    assert artifact["execution_profile"]["source"] == "top_of_book:binance"
    assert "execution_profile: top_of_book:binance" in capsys.readouterr().out


def test_command_live_paper_path_runs_a_tick(tmp_path, monkeypatch) -> None:
    class _LiveClient:
        def __init__(self):
            self.calls = 0

        def ensure_btcusdc(self):
            return {"symbol": "BTCUSDC"}

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def set_leverage(self, symbol: str, leverage: int):
            return {"leverage": leverage}

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            self.calls += 1
            return {"side": side, "symbol": symbol, "size": size, "dry_run": dry_run}

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=5.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            normalized = max(constraints.min_qty, round(quantity, 4))
            return normalized, constraints

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(StrategyConfig(risk_per_trade=0.001, max_position_pct=0.2))

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.95

        def predict(self, _features: tuple[float, ...], threshold: float) -> int:
            return int(0.95 >= threshold)

    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _LiveClient())
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)
    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=5,
                paper=False,
                retrain_interval=-1,
                retrain_window=0,
                retrain_min_rows=0,
            )
        )
        == 0
    )


def test_command_live_applies_data_probed_liquidity_guard_to_entry(
    tmp_path, monkeypatch
) -> None:
    captured: list[tuple[str, str, dict[str, object]]] = []

    class _LiveClient:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, float]] = []

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            self.orders.append((symbol, side, size))
            return {"symbol": symbol, "side": side, "size": size, "dry_run": dry_run}

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.95

    base_ts = 1_767_621_600_000
    rows = [
        ModelRow(
            timestamp=base_ts + index * 60_000,
            close=100.0,
            features=(1.0,),
            label=1,
            volume=10.0 if index == 8 else 1000.0,
        )
        for index in range(9)
    ]
    client = _LiveClient()

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        captured.append((kind, str(output_dir), payload))
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(
        StrategyConfig(
            risk_per_trade=0.01,
            max_position_pct=0.50,
            stop_loss_pct=0.01,
            take_profit_pct=0.50,
            signal_threshold=0.70,
            taker_fee_bps=0.0,
            slippage_bps=0.0,
            liquidity_lookback_bars=8,
            low_liquidity_volume_ratio=0.50,
            low_liquidity_size_multiplier=0.25,
            low_liquidity_signal_threshold_add=0.0,
            dynamic_liquidity_session_enabled=False,
            max_regime_unpredictability=1.0,
        )
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    monkeypatch.setattr(cli, "_live_rows_for_model", lambda *_args, **_kwargs: rows)
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: rows)
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert cli.command_live(argparse.Namespace(steps=1, sleep=5, paper=False)) == 0

    assert client.orders == [("BTCUSDC", "BUY", pytest.approx(1.25))]
    assert captured and captured[0][0] == "live"
    statuses = [
        event.get("status")
        for event in captured[0][2]["events"]
        if isinstance(event, dict)
    ]
    assert "liquidity_session_guard" in statuses


def test_command_live_artifact_is_emitted(tmp_path, monkeypatch) -> None:
    captured: list[tuple[str, str, dict[str, object]]] = []

    class _LiveClient:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, float]] = []

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return [
                Candle(
                    open_time=i * 60_000,
                    open=100.0 + i,
                    high=101.0 + i,
                    low=99.0 + i,
                    close=100.0 + i,
                    volume=1.0,
                    close_time=(i + 1) * 60_000,
                )
                for i in range(limit)
            ]

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            self.orders.append((symbol, side, size))
            return {"symbol": symbol, "side": side, "size": size, "dry_run": dry_run}

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.95

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        captured.append((kind, str(output_dir), payload))
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=True,
            market_type="spot",
            api_key="secret-key",
            api_secret="secret-value",
            managed_usdc=2500.0,
        )
    )
    save_strategy(StrategyConfig(risk_per_trade=0.001, max_position_pct=0.2))
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _LiveClient())
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert cli.command_live(argparse.Namespace(steps=1, sleep=5, paper=False)) == 0
    assert len(captured) == 1
    kind, _output_dir, payload = captured[0]
    assert kind == "live"
    assert payload["command"] == "live"
    assert payload["starting_cash"] == 2500.0
    assert payload["runtime"]["api_key"] == "<redacted>"
    assert payload["runtime"]["api_secret"] == "<redacted>"


def test_command_live_retries_market_data_and_observes_before_entry(
    tmp_path, monkeypatch
) -> None:
    captured: list[dict[str, object]] = []

    def candles_for(close: float, n: int = 320) -> list[Candle]:
        return [
            Candle(
                open_time=index * 60_000,
                open=close,
                high=close * 1.001,
                low=close * 0.999,
                close=close,
                volume=1000.0,
                close_time=(index + 1) * 60_000,
            )
            for index in range(n)
        ]

    def rows_from_candles(candles: list[Candle], *_args, **_kwargs) -> list[ModelRow]:
        close = candles[-1].close
        return [
            ModelRow(
                timestamp=index * 60_000,
                close=close,
                features=(0.1,),
                label=1,
                volume=1000.0,
            )
            for index in range(20)
        ]

    class _RecoveringClient:
        def __init__(self) -> None:
            self.kline_calls = 0
            self.orders: list[tuple[str, str, float]] = []

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            self.kline_calls += 1
            if self.kline_calls == 1:
                raise BinanceAPIError("temporary network outage")
            return candles_for(100.0 if self.kline_calls == 2 else 125.0, n=limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            self.orders.append((symbol, side, size))
            return {"symbol": symbol, "side": side, "size": size, "dry_run": dry_run}

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.95

    client = _RecoveringClient()

    def fake_persist(_kind: str, _output_dir: Path, payload: dict[str, object]) -> Path:
        captured.append(payload)
        return _output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(
        StrategyConfig(
            risk_per_trade=0.001,
            max_position_pct=0.2,
            stop_loss_pct=0.01,
            signal_threshold=0.70,
            taker_fee_bps=0.0,
            slippage_bps=0.0,
            cooldown_minutes=0,
            recovery_cooldown_seconds=0,
            max_regime_unpredictability=1.0,
            dynamic_liquidity_session_enabled=False,
        )
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    monkeypatch.setattr(cli, "_live_rows_for_model", rows_from_candles)
    monkeypatch.setattr(cli, "_build_model_rows", rows_from_candles)
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert cli.command_live(_live_args(tmp_path, steps=3, sleep=0)) == 0

    assert client.kline_calls == 3
    assert client.orders == [("BTCUSDC", "BUY", pytest.approx(0.5338, rel=1e-4))]
    statuses = [
        event.get("status")
        for event in captured[0]["events"]
        if isinstance(event, dict)
    ]
    assert "market_error_retry" in statuses
    assert "skip_risk_recovery_pending" in statuses
    assert "recovery_observation" in statuses
    assert captured[0]["result"]["status"] == "completed"


def test_command_live_market_recovery_pending_exits_nonzero(
    tmp_path, monkeypatch
) -> None:
    captured: list[dict[str, object]] = []

    class _OfflineClient:
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            raise BinanceAPIError("offline")

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

    def fake_persist(_kind: str, _output_dir: Path, payload: dict[str, object]) -> Path:
        captured.append(payload)
        return _output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(StrategyConfig(max_network_errors=1, recovery_cooldown_seconds=0))
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _OfflineClient())
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert cli.command_live(_live_args(tmp_path, steps=2, sleep=0)) == 2

    assert captured[0]["result"]["status"] == "market_recovery_pending"
    assert captured[0]["result"]["steps_executed"] == 0
    statuses = [
        event.get("status")
        for event in captured[0]["events"]
        if isinstance(event, dict)
    ]
    assert statuses == ["market_error_retry_limit", "market_error_retry_limit"]


def test_command_live_daily_trade_cap_counts_entries_not_closures(
    tmp_path, monkeypatch
) -> None:
    class _CappedClient:
        def __init__(self) -> None:
            self.iteration = 0
            self.orders: list[tuple[str, str, float, bool]] = []

        def ensure_btcusdc(self):
            return {"symbol": "BTCUSDC"}

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            day = 24 * 60 * 60 * 1000
            closes_by_call = [
                [100.0] * (limit - 1) + [100.0],
                [100.0] * (limit - 1) + [110.0],
                [100.0] * (limit - 1) + [120.0],
            ]
            closes = closes_by_call[min(self.iteration, len(closes_by_call) - 1)]
            candles = []
            base_time = 0 if self.iteration < 2 else day
            for i, close in enumerate(closes):
                candles.append(
                    Candle(
                        open_time=base_time + i * 60_000,
                        open=close,
                        high=close * 1.001,
                        low=close * 0.999,
                        close=close,
                        volume=1.0,
                        close_time=base_time + (i + 1) * 60_000,
                    )
                )
            self.iteration += 1
            return candles

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            self.orders.append((symbol, side, size, dry_run))
            return {"symbol": symbol, "side": side, "size": size, "dry_run": dry_run}

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=5.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

    class _StepModel(_SignedFeeModelEvidence):
        def __init__(self) -> None:
            self.calls = 0

        def predict_proba(self, _features: tuple[float, ...]) -> float:
            scores = [0.95, 0.0, 0.95]
            score = scores[min(self.calls, len(scores) - 1)]
            self.calls += 1
            return score

        def predict(self, _features: tuple[float, ...], threshold: float) -> int:
            return int(self.predict_proba(_features) >= threshold)

    captured: list[dict[str, object]] = []

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        captured.append(payload)
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(
        StrategyConfig(
            risk_per_trade=0.01,
            max_position_pct=0.2,
            max_trades_per_day=1,
            cooldown_minutes=0,
            max_regime_unpredictability=1.0,
        )
    )
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _StepModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _CappedClient())
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)
    assert (
        cli.command_live(
            argparse.Namespace(
                steps=3,
                sleep=0,
                paper=False,
                model=str(tmp_path / "missing-model.json"),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 0
    )
    assert captured[0]["result"]["entries"] == 2


def test_command_live_rejects_non_testnet_runtime(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(testnet=False, dry_run=True, market_type="spot"))
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=False,
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 2
    )
    assert "Real-money execution is disabled" in capsys.readouterr().out


def test_command_live_rejects_missing_credentials_for_live_mode(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=False, market_type="spot", api_key="", api_secret=""
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=False,
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 2
    )
    assert "Authenticated live mode requires Binance API key" in capsys.readouterr().err


def test_command_live_requests_strict_readiness_for_signed_gpu_mode(
    tmp_path, monkeypatch
) -> None:
    captured: dict[str, object] = {}

    def fake_load_live_start_model(model_path, strategy, **kwargs):
        captured.update(kwargs)
        return None, "captured strict readiness", None

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="spot",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(
        cli,
        "_workflow_compute_backend",
        lambda *_args, **_kwargs: (
            "directml",
            cli.BackendInfo("directml", "directml", "privateuseone:0", "DirectML", ""),
        ),
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    monkeypatch.setattr(cli, "_load_live_start_model", fake_load_live_start_model)

    assert (
        cli.command_live(_live_args(tmp_path, steps=1, sleep=1, paper=False, live=True))
        == 2
    )
    assert captured["effective_dry_run"] is False
    assert captured["require_model_candidate_search"] is True
    assert captured["require_accelerator_evidence"] is True
    assert captured["require_live_data_evidence"] is True
    assert captured["require_microstructure_evidence"] is False
    assert captured["expected_symbol"] == "BTCUSDC"
    assert captured["expected_market_type"] == "spot"
    assert captured["expected_interval"] == "15m"


def test_command_live_futures_startup_does_not_call_set_leverage(
    tmp_path, monkeypatch, capsys
) -> None:
    class _NoStartupLeverageClient(_FakeClient):
        def set_leverage(self, symbol: str, leverage: int):
            raise AssertionError("startup must not mutate futures leverage")

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            interval="1s",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    strategy = StrategyConfig(leverage=5.0)
    save_strategy(strategy)
    model_file = tmp_path / "model.json"
    serialize_model(
        _bind_promoted_selection_risk(
            TrainedModel(
                weights=[0.0] * 13,
                bias=0.0,
                feature_dim=13,
                epochs=1,
                feature_means=[0.0] * 13,
                feature_stds=[1.0] * 13,
                feature_signature=cli._strategy_feature_signature(strategy),
                selection_risk=_promoted_selection_risk(),
                execution_validation=_promoted_execution_validation(
                    market_type="futures", interval="1s"
                ),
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
                strategy_overrides={"taker_fee_bps": 4.0},
            )
        ),
        model_file,
    )
    monkeypatch.setattr(
        cli, "_build_client", lambda _runtime: _NoStartupLeverageClient()
    )
    monkeypatch.setattr(cli, "_resolve_futures_leverage", lambda _runtime, _cfg: 5.0)
    monkeypatch.setattr(
        "simple_ai_trading.model_readiness.TerminalHoldoutLedger.evidence_matches",
        lambda *_args, **_kwargs: True,
    )
    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=False,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 0
    )
    assert "Failed to set leverage" not in capsys.readouterr().err


def test_command_live_recovers_from_invalid_saved_model(
    tmp_path, monkeypatch, capsys
) -> None:
    class _LiveClient:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, float, bool]] = []

        def ensure_btcusdc(self):
            return {"symbol": "BTCUSDC"}

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            self.orders.append((symbol, side, size, dry_run))
            return {"symbol": symbol, "side": side, "size": size, "dry_run": dry_run}

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=5.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            normalized = max(constraints.min_qty, round(quantity, 4))
            return normalized, constraints

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=100.0
        )
    )
    save_strategy(StrategyConfig(risk_per_trade=0.001, max_position_pct=0.2))
    model_dir = tmp_path / "data"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.json").write_text("{}", encoding="utf-8")

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.95

        def predict(self, _features: tuple[float, ...], threshold: float) -> int:
            return int(0.95 >= threshold)

    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _LiveClient())
    monkeypatch.setattr(
        cli,
        "_load_runtime_model",
        lambda *_a, **_k: (_ for _ in ()).throw(cli.ModelLoadError("bad model")),
    )
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)
    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=False,
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 0
    )
    captured = capsys.readouterr()
    assert "Model load failed; regenerating" in captured.err


def test_command_live_strictly_requires_valid_model_for_authenticated_live(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="spot",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())

    base_args = {
        "steps": 0,
        "sleep": 0,
        "paper": False,
        "live": False,
        "leverage": None,
        "retrain_interval": 0,
        "retrain_window": 300,
        "retrain_min_rows": 240,
    }

    missing = tmp_path / "missing-model.json"
    assert (
        cli.command_live(argparse.Namespace(**{**base_args, "model": str(missing)}))
        == 2
    )
    assert "Live mode needs model file" in capsys.readouterr().err

    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "_load_runtime_model",
        lambda *_a, **_k: (_ for _ in ()).throw(ModelLoadError("signature mismatch")),
    )
    assert (
        cli.command_live(argparse.Namespace(**{**base_args, "model": str(model_file)}))
        == 2
    )
    assert "Live mode requires a compatible model" in capsys.readouterr().err

    monkeypatch.setattr(
        cli,
        "_load_runtime_model",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("disk unavailable")),
    )
    assert (
        cli.command_live(argparse.Namespace(**{**base_args, "model": str(model_file)}))
        == 2
    )
    assert "Live mode requires a readable model" in capsys.readouterr().err


def test_command_live_loaded_model_signature_and_authenticated_sleep_floor(
    tmp_path, monkeypatch, capsys
) -> None:
    captured: list[dict[str, object]] = []

    class _SignedModel(_SignedFeeModelEvidence):
        feature_signature = "runtime-signature"

        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.5

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        assert kind == "live"
        captured.append(payload)
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="spot",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(StrategyConfig())
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_a, **_k: _SignedModel())
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=0,
                sleep=0,
                paper=False,
                live=True,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 0
    )
    assert "minimum sleep=1s" in capsys.readouterr().out
    assert captured[0]["model_signature"] == "runtime-signature"


def test_command_live_records_feature_drift_warning(
    tmp_path, monkeypatch, capsys
) -> None:
    captured: list[dict[str, object]] = []
    feature_count = 13
    row = SimpleNamespace(
        timestamp=60_000,
        close=100.0,
        features=(5.0,) + (0.0,) * (feature_count - 1),
        label=1,
    )
    model = TrainedModel(
        weights=[0.0] * feature_count,
        bias=0.0,
        feature_dim=feature_count,
        epochs=1,
        feature_means=[0.0] * feature_count,
        feature_stds=[1.0] * feature_count,
    )

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        assert kind == "live"
        captured.append(payload)
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(testnet=True, dry_run=True, market_type="spot"))
    save_strategy(StrategyConfig())
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=True,
                live=False,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 0
    )
    assert "feature drift warning" in capsys.readouterr().out
    drift_events = [
        event for event in captured[0]["events"] if event["status"] == "feature_drift"
    ]
    assert drift_events[0]["drift_status"] == "warn"


def test_command_live_blocks_failed_feature_drift(
    tmp_path, monkeypatch, capsys
) -> None:
    captured: list[dict[str, object]] = []
    feature_count = 13
    row = SimpleNamespace(
        timestamp=60_000,
        close=100.0,
        features=(13.0,) + (0.0,) * (feature_count - 1),
        label=1,
    )
    model = TrainedModel(
        weights=[0.0] * feature_count,
        bias=0.0,
        feature_dim=feature_count,
        epochs=1,
        feature_means=[0.0] * feature_count,
        feature_stds=[1.0] * feature_count,
    )

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        assert kind == "live"
        captured.append(payload)
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(testnet=True, dry_run=True, market_type="spot"))
    save_strategy(StrategyConfig())
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=True,
                live=False,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 0
    )
    assert "feature drift block" in capsys.readouterr().out
    drift_events = [
        event for event in captured[0]["events"] if event["status"] == "feature_drift"
    ]
    assert drift_events[0]["drift_status"] == "fail"
    assert captured[0]["result"]["entries"] == 0


def test_command_live_halts_on_authenticated_feature_drift_check_failure(
    tmp_path, monkeypatch, capsys
) -> None:
    captured: list[dict[str, object]] = []
    row = SimpleNamespace(timestamp=60_000, close=100.0, features=(1.0, 2.0), label=1)
    model = _bind_promoted_selection_risk(
        TrainedModel(
            weights=[0.0],
            bias=0.0,
            feature_dim=1,
            epochs=1,
            feature_means=[0.0],
            feature_stds=[1.0],
            selection_risk=_promoted_selection_risk(),
            execution_validation=_promoted_execution_validation(
                market_type="spot", interval="1s"
            ),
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
            strategy_overrides={"taker_fee_bps": 4.0},
        )
    )

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        assert kind == "live"
        captured.append(payload)
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="spot",
            interval="1s",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(StrategyConfig())
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)
    monkeypatch.setattr(
        "simple_ai_trading.model_readiness.TerminalHoldoutLedger.evidence_matches",
        lambda *_args, **_kwargs: True,
    )

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=False,
                live=True,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 2
    )
    assert "Live feature drift check failed" in capsys.readouterr().err
    assert captured[0]["result"]["status"] == "feature_drift_check_failed"
    assert captured[0]["events"][-1]["status"] == "feature_drift_check_failed"


def test_command_live_paper_recovers_after_feature_drift_check_failure(
    tmp_path, monkeypatch, capsys
) -> None:
    row = SimpleNamespace(timestamp=60_000, close=100.0, features=(1.0, 2.0), label=1)
    incompatible = TrainedModel(
        weights=[0.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )
    recovered = TrainedModel(
        weights=[0.0, 0.0],
        bias=0.0,
        feature_dim=2,
        epochs=1,
        feature_means=[0.0, 0.0],
        feature_stds=[1.0, 1.0],
    )
    train_calls: list[int] = []

    def fake_train(*_args, **_kwargs):
        train_calls.append(1)
        return recovered

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(testnet=True, dry_run=True, market_type="spot"))
    save_strategy(StrategyConfig())
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(
        cli, "_load_runtime_model", lambda *_args, **_kwargs: incompatible
    )
    monkeypatch.setattr(cli, "train", fake_train)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=True,
                live=False,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 0
    )
    assert "paper model incompatible; retraining" in capsys.readouterr().err
    assert train_calls == [1]


def test_paper_helper_rejects_unjournaled_signed_execution(capsys) -> None:
    class Client:
        calls = 0

        def place_order(self, *args, **kwargs):
            self.calls += 1
            raise AssertionError("unjournaled signed request must not dispatch")

    client = Client()
    with pytest.raises(BinanceAPIError, match="durable owned execution"):
        cli._paper_or_live_order(
            client,
            RuntimeConfig(market_type="futures"),
            StrategyConfig(),
            side="SELL",
            size=0.1,
            dry_run=False,
            leverage=2.0,
            reduce_only=True,
        )
    assert client.calls == 0
    assert not capsys.readouterr().out


def test_command_live_detects_existing_positions_and_failures(
    tmp_path, monkeypatch, capsys
) -> None:
    class _SignedModel(_SignedFeeModelEvidence):
        feature_signature = "runtime-signature"

        def predict_proba(self, _features):
            return 0.5

    class _PositionClient(_FakeClient):
        def set_leverage(self, symbol: str, leverage: int):
            return {"leverage": leverage}

        def get_account(self):
            return {
                "positions": [
                    {
                        "symbol": "BTCUSDC",
                        "positionAmt": "0.2",
                        "entryPrice": "50000",
                        "positionInitialMargin": "100",
                    }
                ],
                "assets": [{"asset": "USDC", "availableBalance": "1000"}],
            }

    monkeypatch.setenv("HOME", str(tmp_path))
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_a, **_k: _SignedModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _PositionClient())
    live_args = argparse.Namespace(
        steps=0,
        sleep=1,
        paper=False,
        live=True,
        model=str(model_file),
        leverage=None,
        retrain_interval=0,
        retrain_window=300,
        retrain_min_rows=240,
    )
    assert cli.command_live(live_args) == 2
    assert (
        "exchange exposure does not match the bot-owned local ledger"
        in capsys.readouterr().err
    )

    position_id = "livepos001"
    PositionsStore().record_open(
        OpenPosition(
            id=position_id,
            symbol="BTCUSDC",
            market_type="futures",
            side="LONG",
            qty=0.2,
            entry_price=50_000.0,
            leverage=1.0,
            opened_at_ms=1,
            notional=10_000.0,
            dry_run=False,
            open_client_order_id=bot_client_order_id(position_id, "open"),
            exchange_status="FILLED",
        )
    )
    assert cli.command_live(live_args) == 0
    assert "Resuming bot-owned ledger position: long" in capsys.readouterr().out

    class _FailingPositionClient(_FakeClient):
        def set_leverage(self, symbol: str, leverage: int):
            return {"leverage": leverage}

        def get_account(self):
            raise BinanceAPIError("rate limit")

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FailingPositionClient())
    assert cli.command_live(live_args) == 2
    assert "Account balance check failed: rate limit" in capsys.readouterr().err


@pytest.mark.parametrize("activate_policy", [True, False])
def test_command_live_signed_entry_records_bot_owned_position(
    tmp_path, monkeypatch, activate_policy
) -> None:
    rows = [
        ModelRow(
            timestamp=index * 60_000,
            close=100.0,
            features=(0.1,),
            label=1,
            volume=1000.0,
        )
        for index in range(20)
    ]

    class _SignedModel(_SignedFeeModelEvidence):
        feature_signature = "runtime-signature"

        def predict_proba(self, _features):
            return 0.95

    class _SignedEntryClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.submitted_client_ids: list[str] = []

        def get_max_leverage(self, symbol: str) -> int:
            return 10

        def set_leverage(self, symbol: str, leverage: int):
            return {"leverage": leverage}

        def get_account(self):
            return {
                "positions": [],
                "assets": [{"asset": "USDC", "availableBalance": "1000"}],
            }

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            reduce_only: bool = False,
            client_order_id: str | None = None,
            expected_scope=None,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            assert expected_scope == self.execution_scope()
            assert client_order_id is not None and client_order_id.startswith("sait-o-")
            self.submitted_client_ids.append(client_order_id)
            return _native_cli_ack(
                symbol,
                side,
                size,
                client_order_id,
                price=100.0,
                order_id="101",
                reduce_only=reduce_only,
            )

    client = _SignedEntryClient()
    monkeypatch.setenv("HOME", str(tmp_path))
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            interval="1s",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(
        StrategyConfig(
            risk_per_trade=0.001,
            max_position_pct=0.2,
            stop_loss_pct=0.01,
            signal_threshold=0.70,
            taker_fee_bps=0.0,
            slippage_bps=0.0,
            max_regime_unpredictability=1.0,
            dynamic_liquidity_session_enabled=False,
        )
    )
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_a, **_k: _SignedModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    monkeypatch.setattr(cli, "_live_rows_for_model", lambda *_a, **_k: rows)
    monkeypatch.setattr(cli, "_readiness_model_rows", lambda *_a, **_k: rows)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    _enroll_signed_cli_fixture(monkeypatch, client, opening=activate_policy)

    result = cli.command_live(
        _live_args(
            tmp_path, steps=1, sleep=1, paper=False, live=True, model=str(model_file)
        )
    )
    assert result == (0 if activate_policy else 2)
    if not activate_policy:
        from simple_ai_trading.binance_capital_policy import BinanceCapitalPolicyStore

        assert PositionsStore().load_open(strict=True) == []
        assert client.submitted_client_ids == []
        assert not BinanceCapitalPolicyStore(PositionsStore()).enrollment_path.exists()
        return

    open_positions = PositionsStore().load_open()
    assert len(open_positions) == 1
    assert open_positions[0].dry_run is False
    assert open_positions[0].open_client_order_id == client.submitted_client_ids[0]
    assert open_positions[0].open_client_order_id.startswith("sait-o-")


def test_command_live_signed_close_records_ledger_and_removes_open(
    tmp_path, monkeypatch
) -> None:
    position_id = "ownedclose001"
    open_client_id = bot_client_order_id(position_id, "open")
    seeded = OpenPosition(
        id=position_id,
        symbol="BTCUSDC",
        market_type="futures",
        side="LONG",
        qty=0.2,
        entry_price=100.0,
        leverage=1.0,
        opened_at_ms=1,
        notional=20.0,
        dry_run=False,
        open_client_order_id=open_client_id,
        open_exchange_order_id="101",
        exchange_status="FILLED",
    )
    rows = [
        ModelRow(
            timestamp=index * 60_000,
            close=102.0,
            features=(0.1,),
            label=1,
            volume=1000.0,
        )
        for index in range(20)
    ]

    class _SignedModel(_SignedFeeModelEvidence):
        feature_signature = "runtime-signature"

        def predict_proba(self, _features):
            return 0.95

    class _SignedCloseClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.close_client_id = ""

        def get_max_leverage(self, symbol: str) -> int:
            return 10

        def set_leverage(self, symbol: str, leverage: int):
            return {"leverage": leverage}

        def get_account(self):
            return {
                "positions": [
                    {"symbol": "BTCUSDC", "positionAmt": "0.2", "entryPrice": "100"}
                ],
                "assets": [{"asset": "USDC", "availableBalance": "1000"}],
            }

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            reduce_only: bool = False,
            client_order_id: str | None = None,
            expected_scope=None,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            assert expected_scope == self.execution_scope()
            assert side == "SELL"
            assert reduce_only is True
            assert client_order_id is not None and client_order_id.startswith("sait-c-")
            self.close_client_id = client_order_id
            return _native_cli_ack(
                symbol,
                side,
                size,
                client_order_id,
                price=102.0,
                order_id="202",
                reduce_only=reduce_only,
            )

    client = _SignedCloseClient()
    monkeypatch.setenv("HOME", str(tmp_path))
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            interval="1s",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(
        StrategyConfig(
            take_profit_pct=0.01,
            stop_loss_pct=0.10,
            taker_fee_bps=0.0,
            slippage_bps=0.0,
            max_regime_unpredictability=1.0,
            dynamic_liquidity_session_enabled=False,
        )
    )
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_a, **_k: _SignedModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    monkeypatch.setattr(cli, "_live_rows_for_model", lambda *_a, **_k: rows)
    monkeypatch.setattr(cli, "_readiness_model_rows", lambda *_a, **_k: rows)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    store = _enroll_signed_cli_fixture(monkeypatch, client, opening=False)
    scope = client.execution_scope()
    store.opening_intents.prepare(seeded, scope=scope, create=False)
    store.record_open(seeded, create=False)
    store.opening_intents.record_complete(seeded, seeded, scope=scope)

    assert (
        cli.command_live(
            _live_args(
                tmp_path,
                steps=1,
                sleep=1,
                paper=False,
                live=True,
                model=str(model_file),
            )
        )
        == 0
    )

    store = PositionsStore()
    assert store.load_open() == []
    ledger = store.load_ledger()
    assert len(ledger) == 1
    assert ledger[0].id == position_id
    assert ledger[0].open_client_order_id == open_client_id
    assert ledger[0].close_client_order_id == client.close_client_id
    assert ledger[0].realized_pnl > 0.0


def test_command_live_caps_managed_cash_to_exchange_balance(
    tmp_path, monkeypatch, capsys
) -> None:
    class _SignedModel(_SignedFeeModelEvidence):
        feature_signature = "runtime-signature"

        def predict_proba(self, _features):
            return 0.5

    class _BalanceClient(_FakeClient):
        def set_leverage(self, symbol: str, leverage: int):
            return {"leverage": leverage}

        def get_account(self):
            return {
                "positions": [],
                "assets": [{"asset": "USDC", "availableBalance": "25"}],
            }

    monkeypatch.setenv("HOME", str(tmp_path))
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            api_key="k",
            api_secret="s",
            managed_usdc=100.0,
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_a, **_k: _SignedModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _BalanceClient())
    args = argparse.Namespace(
        steps=0,
        sleep=1,
        paper=False,
        live=True,
        model=str(model_file),
        leverage=None,
        retrain_interval=0,
        retrain_window=300,
        retrain_min_rows=240,
    )

    assert cli.command_live(args) == 0
    assert (
        "Authenticated live cash capped to exchange free USDC=25.00"
        in capsys.readouterr().out
    )


def test_command_live_uses_runtime_quote_asset_for_cash_cap(
    tmp_path, monkeypatch, capsys
) -> None:
    class _SignedModel(_SignedFeeModelEvidence):
        feature_signature = "runtime-signature"

        def predict_proba(self, _features):
            return 0.5

    class _UsdtBalanceClient(_FakeClient):
        def set_leverage(self, symbol: str, leverage: int):
            return {"leverage": leverage}

        def get_account(self):
            return {
                "positions": [],
                "assets": [{"asset": "USDT", "availableBalance": "30"}],
            }

    monkeypatch.setenv("HOME", str(tmp_path))
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    save_runtime(
        RuntimeConfig(
            symbol="ETHUSDT",
            quote_asset="USDT",
            testnet=True,
            dry_run=False,
            market_type="futures",
            api_key="k",
            api_secret="s",
            managed_usdc=100.0,
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_a, **_k: _SignedModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _UsdtBalanceClient())
    args = argparse.Namespace(
        steps=0,
        sleep=1,
        paper=False,
        live=True,
        model=str(model_file),
        leverage=None,
        retrain_interval=0,
        retrain_window=300,
        retrain_min_rows=240,
        external_signals=None,
    )

    assert cli.command_live(args) == 0
    assert (
        "Authenticated live cash capped to exchange free USDT=30.00"
        in capsys.readouterr().out
    )


def test_command_live_blocks_when_exchange_has_no_available_usdc(
    tmp_path, monkeypatch, capsys
) -> None:
    class _SignedModel(_SignedFeeModelEvidence):
        feature_signature = "runtime-signature"

        def predict_proba(self, _features):
            return 0.5

    class _NoBalanceClient(_FakeClient):
        def get_account(self):
            return {
                "positions": [],
                "assets": [{"asset": "USDC", "availableBalance": "0"}],
            }

    monkeypatch.setenv("HOME", str(tmp_path))
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="spot",
            api_key="k",
            api_secret="s",
            managed_usdc=100.0,
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_a, **_k: _SignedModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _NoBalanceClient())

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=0,
                sleep=1,
                paper=False,
                live=True,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
                external_signals=None,
            )
        )
        == 2
    )
    assert "requires available USDC" in capsys.readouterr().err


def test_command_live_reports_risk_policy_after_balance_check(
    tmp_path, monkeypatch, capsys
) -> None:
    class _SignedModel(_SignedFeeModelEvidence):
        feature_signature = "runtime-signature"

        def predict_proba(self, _features):
            return 0.5

    monkeypatch.setenv("HOME", str(tmp_path))
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="spot",
            api_key="k",
            api_secret="s",
            managed_usdc=100.0,
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_a, **_k: _SignedModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FakeClient())
    monkeypatch.setattr(
        cli,
        "build_risk_policy_report",
        lambda *_a, **_k: SimpleNamespace(allowed=False, warning_count=0),
    )
    monkeypatch.setattr(
        cli, "render_risk_policy_report", lambda _report: "Risk policy report denied"
    )

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=0,
                sleep=1,
                paper=False,
                live=True,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
                external_signals=None,
            )
        )
        == 2
    )
    assert "Risk policy report denied" in capsys.readouterr().err


def test_command_live_reconciliation_mismatch_after_balance(
    tmp_path, monkeypatch, capsys
) -> None:
    class _SignedModel(_SignedFeeModelEvidence):
        feature_signature = "runtime-signature"

        def predict_proba(self, _features):
            return 0.5

    class _SignedClient(_FakeClient):
        def set_leverage(self, symbol: str, leverage: int):
            return {"leverage": leverage}

        def get_account(self):
            return {
                "positions": [
                    {
                        "symbol": "BTCUSDC",
                        "positionAmt": "0.1",
                        "entryPrice": "50000",
                        "positionInitialMargin": "100",
                    }
                ],
                "assets": [{"asset": "USDC", "availableBalance": "100"}],
            }

    monkeypatch.setenv("HOME", str(tmp_path))
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            api_key="k",
            api_secret="s",
            managed_usdc=100.0,
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *_a, **_k: _SignedModel())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _SignedClient())
    monkeypatch.setattr(
        cli,
        "_resolve_symbol_constraints",
        lambda *_a, **_k: SymbolConstraints(
            "BTCUSDC", 0.00001, 1.0, 0.00001, 5.0, 1000.0
        ),
    )

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=0,
                sleep=1,
                paper=False,
                live=True,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
                external_signals=None,
            )
        )
        == 2
    )
    assert (
        "exchange exposure does not match the bot-owned local ledger"
        in capsys.readouterr().err
    )


def test_command_tune_saves_candidate(monkeypatch, tmp_path) -> None:
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig(training_epochs=80))

    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(240)
    ]

    data = tmp_path / "history.json"
    data.write_text(json.dumps(candles), encoding="utf-8")

    class _Model(_SignedFeeModelEvidence):
        def __init__(self, score: float) -> None:
            self.score = score

        def predict_proba(
            self, features: tuple[float, ...]
        ) -> float:  # pragma: no cover
            return self.score

    monkeypatch.setattr(
        cli,
        "run_backtest",
        lambda rows, model, cfg, **_kwargs: SimpleNamespace(
            realized_pnl=1.0, total_fees=0.0
        ),
    )
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _Model(0.8))
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)
    monkeypatch.setenv("HOME", str(tmp_path))

    args = argparse.Namespace(
        input=str(data),
        save_best=True,
        min_risk=0.002,
        max_risk=0.003,
        steps=2,
        min_leverage=1.0,
        max_leverage=2.0,
        min_threshold=0.55,
        max_threshold=0.65,
        min_take=0.01,
        max_take=0.02,
        min_stop=0.01,
        max_stop=0.02,
    )
    assert cli.command_tune(args) == 0


def test_loaders_handle_invalid_inputs(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected candle list"):
        cli._rows_from_json(str(bad))

    mixed = tmp_path / "mixed.json"
    mixed.write_text(
        json.dumps(
            [
                {
                    "open_time": 0,
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.0,
                    "volume": 1.0,
                    "close_time": 60_000,
                },
                "bad-entry",
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    rows = cli._rows_from_json(str(mixed))
    assert len(rows) == 1


def test_resolve_symbol_constraints_error_returns_none() -> None:
    runtime = RuntimeConfig(testnet=True)

    class _ErrorClient:
        def get_symbol_constraints(self, symbol: str):
            raise BinanceAPIError("boom")

    assert cli._resolve_symbol_constraints(runtime, _ErrorClient()) is None


def test_resolve_live_retrain_rows() -> None:
    rows = list(range(5))
    assert (
        cli._resolve_live_retrain_rows(rows, retrain_window=10, retrain_min_rows=10)
        == []
    )
    assert (
        cli._resolve_live_retrain_rows(rows, retrain_window=10, retrain_min_rows=3)
        == rows
    )
    assert cli._resolve_live_retrain_rows(
        list(range(15)), retrain_window=10, retrain_min_rows=3
    ) == list(range(5, 15))


def test_build_live_model_retrain_interval(monkeypatch) -> None:
    cfg = StrategyConfig(training_epochs=100)

    calls: list[tuple[int, int, str | None]] = []

    def fake_train(rows, epochs: int = 100, **_kwargs):
        calls.append((len(rows), epochs, _kwargs.get("feature_signature")))
        return f"model-{len(calls)}"

    monkeypatch.setattr(cli, "train", fake_train)

    base_rows = list(range(200))
    model = cli._build_live_model(
        base_rows,
        model=None,
        retrain_every=2,
        step=1,
        cfg=cfg,
        retrain_window=50,
        retrain_min_rows=40,
    )
    assert model == "model-1"
    assert len(calls) == 1
    assert calls[-1][0] == 50
    assert calls[-1][2] == cli._strategy_feature_signature(cfg)

    model = cli._build_live_model(
        base_rows,
        model=model,
        retrain_every=2,
        step=3,
        cfg=cfg,
        retrain_window=50,
        retrain_min_rows=40,
    )
    assert model == "model-1"
    assert len(calls) == 1

    model = cli._build_live_model(
        base_rows,
        model=model,
        retrain_every=2,
        step=4,
        cfg=cfg,
        retrain_window=50,
        retrain_min_rows=40,
    )
    assert model == "model-2"
    assert len(calls) == 2
    assert calls[-1][0] == 50


def test_command_configure_save_and_validation_paths(
    tmp_path, monkeypatch, capsys
) -> None:
    class _ValidClient(_FakeClient):
        def ping(self):
            return {"ok": True}

    class _FailingClient(_FakeClient):
        def ping(self):
            raise BinanceAPIError("bad")

        def ensure_btcusdc(self):
            raise BinanceAPIError("bad")

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        cli,
        "prompt_runtime",
        lambda _current: RuntimeConfig(
            api_key="k", api_secret="s", validate_account=True
        ),
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _ValidClient())
    assert cli.command_configure(argparse.Namespace()) == 0
    first = capsys.readouterr()
    assert "Runtime config saved to" in first.out

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FailingClient())
    assert cli.command_configure(argparse.Namespace()) == 2
    captured = capsys.readouterr()
    assert "Configuration saved, but validation failed" in captured.err


def test_command_connect_paths_for_errors_and_leverage_exception(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            api_key="k", api_secret="s", market_type="futures", symbol="BTCUSDC"
        )
    )

    class _ConnectionClient(_FakeClient):
        def get_exchange_time(self):
            return {"serverTime": 999}

        def get_account(self):
            return super().get_account()

        def get_max_leverage(self, symbol: str) -> int:
            return 10

    class _LeverageFailClient(_ConnectionClient):
        def get_max_leverage(self, symbol: str) -> int:
            raise BinanceAPIError("cant fetch")

    class _ExchangeErrorClient(_ConnectionClient):
        def get_exchange_time(self):
            raise BinanceAPIError("offline")

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _ConnectionClient())
    assert cli.command_connect(argparse.Namespace()) == 0

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _LeverageFailClient())
    assert cli.command_connect(argparse.Namespace()) == 0
    assert "unable to fetch leverage bracket" in capsys.readouterr().err

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _ExchangeErrorClient())
    assert cli.command_connect(argparse.Namespace()) == 2


def test_command_strategy_covers_full_update_path(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(market_type="futures", api_key="k", api_secret="s"))
    save_strategy(StrategyConfig())

    class _LeverageClient(_SignedCommissionClientEvidence):
        def get_max_leverage(self, symbol: str) -> int:
            return 3

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _LeverageClient())
    args = argparse.Namespace(
        leverage=12.0,
        risk=0.0,
        max_position=-1.0,
        stop=-0.5,
        take=99.0,
        max_open=0,
        max_trades_per_day=-5,
        cooldown=-10,
        signal_threshold=2.0,
        max_drawdown=-1.0,
        taker_fee_bps=-1.0,
        slippage_bps=-1.0,
        label_threshold=-1.0,
    )
    assert cli.command_strategy(args) == 0

    updated = load_strategy()
    assert updated.leverage == 3.0
    assert updated.risk_per_trade == 0.0001
    assert updated.max_position_pct == 0.0
    assert updated.stop_loss_pct == 0.0
    assert updated.take_profit_pct == 0.99
    assert updated.max_open_positions == 0
    assert updated.max_trades_per_day == 0
    assert updated.cooldown_minutes == 0
    assert updated.signal_threshold == 0.99
    assert updated.max_drawdown_limit == 0.0
    assert updated.taker_fee_bps == 0.0
    assert updated.slippage_bps == 0.0
    assert updated.label_threshold == 0.0001


def test_command_strategy_profiles_apply_and_explicit_args_override(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(market_type="spot"))
    save_strategy(StrategyConfig())

    def args_for(profile: str, **overrides):
        defaults = {
            "profile": profile,
            "leverage": None,
            "risk": None,
            "max_position": None,
            "stop": None,
            "take": None,
            "cooldown": None,
            "max_open": None,
            "max_trades_per_day": None,
            "signal_threshold": None,
            "max_drawdown": None,
            "taker_fee_bps": None,
            "slippage_bps": None,
            "label_threshold": None,
            "model_lookback": None,
            "training_epochs": None,
            "confidence_beta": None,
            "feature_window_short": None,
            "feature_window_long": None,
            "set_features": None,
            "enable_feature": None,
            "disable_feature": None,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    assert cli.command_strategy(args_for("conservative")) == 0
    conservative = load_strategy()
    assert conservative.risk_per_trade == 0.003
    assert conservative.signal_threshold == 0.66
    assert conservative.training_epochs == 180

    assert (
        cli.command_strategy(args_for("active", risk=0.003, signal_threshold=0.7)) == 0
    )
    active = load_strategy()
    assert active.leverage == pytest.approx(DEFAULT_AGGRESSIVE_LEVERAGE)
    assert active.risk_per_trade == 0.003
    assert active.signal_threshold == 0.7

    assert cli.command_strategy(args_for("bad-profile")) == 2
    assert "Invalid strategy profile" in capsys.readouterr().err


def test_tui_strategy_profile_uses_unchanged_fields_as_profile_defaults(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = StrategyConfig()
    save_strategy(cfg)

    payload = {
        "profile": "active",
        "leverage": str(cfg.leverage),
        "risk": str(cfg.risk_per_trade),
        "max_position": str(cfg.max_position_pct),
        "stop": str(cfg.stop_loss_pct),
        "take": str(cfg.take_profit_pct),
        "cooldown": str(cfg.cooldown_minutes),
        "max_open": str(cfg.max_open_positions),
        "max_trades_per_day": str(cfg.max_trades_per_day),
        "signal_threshold": str(cfg.signal_threshold),
        "max_drawdown": str(cfg.max_drawdown_limit),
        "max_daily_loss": str(cfg.max_daily_loss_pct),
        "max_session_loss": str(cfg.max_session_loss_pct),
        "max_consecutive_losses": str(cfg.max_consecutive_losses),
        "max_network_errors": str(cfg.max_network_errors),
        "recovery_cooldown_seconds": str(cfg.recovery_cooldown_seconds),
        "taker_fee_bps": str(cfg.taker_fee_bps),
        "slippage_bps": str(cfg.slippage_bps),
        "label_threshold": str(cfg.label_threshold),
        "model_lookback": str(cfg.model_lookback),
        "training_epochs": str(cfg.training_epochs),
        "confidence_beta": str(cfg.confidence_beta),
        "feature_window_short": str(cfg.feature_windows[0]),
        "feature_window_long": str(cfg.feature_windows[1]),
        "external_signals": str(cfg.external_signals_enabled),
        "external_signal_max_adjustment": str(cfg.external_signal_max_adjustment),
        "external_signal_min_providers": str(cfg.external_signal_min_providers),
        "external_signal_ttl": str(cfg.external_signal_ttl_seconds),
        "external_signal_timeout": str(cfg.external_signal_timeout_seconds),
        "external_news_ai": str(cfg.external_news_ai_enabled),
        "external_news_ai_model": str(cfg.external_news_ai_model),
        "external_news_provider_limit": str(cfg.external_signal_news_provider_limit),
        "external_provider_parallelism": str(cfg.external_signal_provider_parallelism),
        "external_provider_jitter": str(cfg.external_signal_provider_jitter_seconds),
        "external_poll_jitter": str(cfg.external_signal_poll_jitter_seconds),
        "telemetry_db": str(cfg.telemetry_db_path),
        "source_grading": str(cfg.source_grading_enabled),
        "source_grading_interval": str(cfg.source_grading_interval_seconds),
        "source_grade_max_age_hours": "72",
    }

    class _UI:
        async def multi_select(self, *_args, **_kwargs):
            return ["momentum_1", "rsi"]

        async def form(self, *_args, **_kwargs):
            return payload

    args = asyncio.run(cli._ui_edit_strategy_args(_UI(), StrategyConfig()))
    assert args.profile == "active"
    assert args.leverage is None
    assert args.risk is None
    assert args.feature_window_short is None
    assert args.set_features == "momentum_1,rsi"

    save_runtime(RuntimeConfig(market_type="spot"))
    assert cli.command_strategy(args) == 0
    updated = load_strategy()
    assert updated.leverage == pytest.approx(DEFAULT_AGGRESSIVE_LEVERAGE)
    assert updated.risk_per_trade == 0.010
    assert updated.signal_threshold == 0.55
    assert updated.external_signals_enabled is True
    assert updated.source_grade_max_age_hours == 72.0


def test_existing_position_detection_helpers() -> None:
    assert cli._safe_float("1.25") == 1.25
    assert cli._safe_float(object()) == 0.0
    assert (
        cli._detect_existing_position(RuntimeConfig(), object(), leverage=1.0) is None
    )

    class NonDictAccount:
        def get_account(self):
            return []

    assert (
        cli._detect_existing_position(RuntimeConfig(), NonDictAccount(), leverage=1.0)
        is None
    )

    class FuturesAccount:
        def get_account(self):
            return {
                "positions": [
                    object(),
                    {"symbol": "BTCUSDC", "positionAmt": "0", "entryPrice": "50000"},
                    {"symbol": "ETHUSDC", "positionAmt": "1"},
                    {
                        "symbol": "BTCUSDC",
                        "positionAmt": "-0.2",
                        "entryPrice": "50000",
                        "positionInitialMargin": "100",
                    },
                ]
            }

    futures = cli._detect_existing_position(
        RuntimeConfig(market_type="futures", symbol="BTCUSDC"),
        FuturesAccount(),
        leverage=5.0,
    )
    assert futures == {
        "market": "futures",
        "side": -1,
        "qty": 0.2,
        "entry_price": 50000.0,
        "notional": 10000.0,
        "margin": 100.0,
    }
    assert (
        cli._detect_existing_position(
            RuntimeConfig(market_type="futures", symbol="BTCUSDC"),
            type(
                "FlatFutures",
                (),
                {
                    "get_account": lambda self: {
                        "positions": [{"symbol": "BTCUSDC", "positionAmt": "0"}]
                    }
                },
            )(),
            leverage=5.0,
        )
        is None
    )

    class SpotAccount:
        def get_account(self):
            return {
                "balances": [
                    object(),
                    {"asset": "ETH", "free": "1", "locked": "0"},
                    {"asset": "BTC", "free": "0", "locked": "0"},
                    {"asset": "BTC", "free": "0.01", "locked": "0.02"},
                ]
            }

        def get_symbol_price(self, symbol: str):
            return 60000.0, 123

    assert (
        cli._detect_existing_position(
            RuntimeConfig(market_type="spot"),
            SpotAccount(),
            leverage=1.0,
            reference_price=60000.0,
        )
        is None
    )

    spot = cli._detect_existing_position(
        RuntimeConfig(market_type="spot", managed_btc=0.02),
        SpotAccount(),
        leverage=1.0,
        reference_price=60000.0,
    )
    assert spot["market"] == "spot"
    assert spot["qty"] == 0.02
    assert spot["entry_price"] == 60000.0
    assert (
        cli._detect_existing_position(
            RuntimeConfig(market_type="spot", managed_btc=0.01),
            SpotAccount(),
            leverage=1.0,
        )["entry_price"]
        == 60000.0
    )
    eth_spot = cli._detect_existing_position(
        RuntimeConfig(
            market_type="spot", symbol="ETHUSDT", quote_asset="USDT", managed_btc=0.5
        ),
        SpotAccount(),
        leverage=1.0,
        reference_price=3000.0,
    )
    assert eth_spot["qty"] == 0.5
    assert eth_spot["entry_price"] == 3000.0

    assert (
        cli._detect_existing_position(
            RuntimeConfig(market_type="spot", managed_btc=1.0),
            type(
                "NoBtcAccount",
                (),
                {
                    "get_account": lambda self: {
                        "balances": [{"asset": "BTC", "free": "0", "locked": "0"}]
                    }
                },
            )(),
            leverage=1.0,
        )
        is None
    )


def test_command_fetch_success_path(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())

    class _FetchClient(_FakeClient):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FetchClient())
    out = tmp_path / "history.json"
    assert (
        cli.command_fetch(
            argparse.Namespace(symbol=None, interval=None, limit=10, output=str(out))
        )
        == 0
    )
    assert out.exists()
    assert len(json.loads(out.read_text(encoding="utf-8"))) == 10


def test_command_fetch_retains_valid_duplicates_and_native_fields(
    tmp_path, monkeypatch
) -> None:
    from simple_ai_trading.backtest_panel import load_candles_from_json

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    candle = replace(
        _simple_candles(1)[0],
        quote_volume=100.5,
        trade_count=9_007_199_254_740_993,
        taker_buy_base_volume=0.25,
        taker_buy_quote_volume=25.0,
    )
    client = SimpleNamespace(
        ensure_symbol=lambda _symbol: None,
        get_klines=lambda *_args, **_kwargs: [
            candle,
            replace(candle, quote_volume=math.nan),
        ],
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    output = tmp_path / "native.json"
    assert (
        cli.command_fetch(
            argparse.Namespace(symbol=None, interval=None, limit=2, output=str(output))
        )
        == 0
    )
    assert load_candles_from_json(str(output)) == [candle]


def test_command_fetch_pages_past_invalid_and_open_candles(
    tmp_path, monkeypatch
) -> None:
    from simple_ai_trading import market_data
    from simple_ai_trading.backtest_panel import load_candles_from_json

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    monkeypatch.setattr(market_data.time, "time", lambda: 120.0)
    earlier, later = _simple_candles(2)
    invalid = replace(later, open_time=120_000, close_time=120_000, trade_count=-1)
    unclosed = replace(later, open_time=120_001, close_time=180_000)
    calls = []

    def get_klines(_symbol, _interval, *, limit, end_time):
        calls.append((limit, end_time))
        return [invalid, unclosed] if end_time is None else [earlier, later]

    client = SimpleNamespace(ensure_symbol=lambda _symbol: None, get_klines=get_klines)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    output = tmp_path / "closed.json"
    assert (
        cli.command_fetch(
            argparse.Namespace(symbol=None, interval=None, limit=2, output=str(output))
        )
        == 0
    )
    assert load_candles_from_json(str(output)) == [earlier, later]
    assert calls == [(2, None), (2, 119_999)]


def test_command_fetch_ignores_negative_kline_open_when_paging(
    tmp_path, monkeypatch
) -> None:
    from simple_ai_trading import market_data
    from simple_ai_trading.backtest_panel import load_candles_from_json

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    monkeypatch.setattr(market_data.time, "time", lambda: 180.0)
    earlier, later, latest = _simple_candles(3)

    def kline(candle: Candle) -> list[int | str]:
        return [
            candle.open_time,
            str(candle.open),
            str(candle.high),
            str(candle.low),
            str(candle.close),
            str(candle.volume),
            candle.close_time,
        ]

    calls = []

    def request_list(method, endpoint, *, params, label):
        assert (method, endpoint, label) == ("GET", "/api/v3/klines", "kline")
        end_time = params.get("endTime")
        calls.append((params["limit"], end_time))
        if end_time is None:
            negative = replace(latest, open_time=-1)
            forming = replace(latest, open_time=180_000, close_time=240_000)
            return [kline(negative), kline(latest), kline(forming)]
        return [kline(earlier), kline(later)]

    client = BinanceClient("", "")
    monkeypatch.setattr(client, "ensure_symbol", lambda _symbol: None)
    monkeypatch.setattr(client, "_request_list", request_list)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    output = tmp_path / "closed.json"
    assert (
        cli.command_fetch(
            argparse.Namespace(symbol=None, interval=None, limit=3, output=str(output))
        )
        == 0
    )
    assert load_candles_from_json(str(output)) == [earlier, later, latest]
    assert calls == [(3, None), (2, 119_999)]


def test_command_fetch_batches_large_requests(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())

    class _PagedFetchClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[int, int | None]] = []

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            self.calls.append((limit, end_time))
            latest_index = 1204 if end_time is None else end_time // 60_000
            first_index = max(0, latest_index - limit + 1)
            candles = []
            for index in range(first_index, latest_index + 1):
                candles.append(
                    Candle(
                        open_time=index * 60_000,
                        open=100.0 + index,
                        high=101.0 + index,
                        low=99.0 + index,
                        close=100.0 + index,
                        volume=1.0,
                        close_time=(index + 1) * 60_000,
                    )
                )
            return candles

    client = _PagedFetchClient()
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    out = tmp_path / "history.json"
    assert (
        cli.command_fetch(
            argparse.Namespace(
                symbol=None, interval=None, limit=1205, batch_size=500, output=str(out)
            )
        )
        == 0
    )
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert len(rows) == 1205
    assert [call[0] for call in client.calls] == [500, 500, 205]
    assert client.calls[0][1] is None
    assert client.calls[1][1] == 705 * 60_000 - 1


def test_command_fetch_stops_on_empty_or_short_batches(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())

    class _EmptyFetchClient(_FakeClient):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return []

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _EmptyFetchClient())
    empty_out = tmp_path / "empty.json"
    assert (
        cli.command_fetch(
            argparse.Namespace(
                symbol=None,
                interval=None,
                limit=10,
                batch_size=5,
                output=str(empty_out),
            )
        )
        == 0
    )
    assert json.loads(empty_out.read_text(encoding="utf-8")) == []

    class _ShortFetchClient(_FakeClient):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(2)

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _ShortFetchClient())
    short_out = tmp_path / "short.json"
    assert (
        cli.command_fetch(
            argparse.Namespace(
                symbol=None,
                interval=None,
                limit=10,
                batch_size=5,
                output=str(short_out),
            )
        )
        == 0
    )
    assert len(json.loads(short_out.read_text(encoding="utf-8"))) == 2


def test_command_fetch_stops_when_batch_adds_no_new_candles(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())

    class _DuplicateFetchClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            self.calls += 1
            if self.calls > 2:
                raise AssertionError("fetch did not stop after duplicate page")
            return [
                Candle(
                    open_time=(100 + i) * 60_000,
                    open=100.0 + i,
                    high=101.0 + i,
                    low=99.0 + i,
                    close=100.0 + i,
                    volume=1.0,
                    close_time=(101 + i) * 60_000,
                )
                for i in range(limit)
            ]

    client = _DuplicateFetchClient()
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    out = tmp_path / "duplicate.json"
    assert (
        cli.command_fetch(
            argparse.Namespace(
                symbol=None, interval=None, limit=12, batch_size=6, output=str(out)
            )
        )
        == 0
    )
    assert len(json.loads(out.read_text(encoding="utf-8"))) == 6
    assert client.calls == 2


def test_command_fetch_exits_after_exact_limit_and_after_short_late_page(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())

    class _ExactLimitClient(_FakeClient):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return [
                Candle(
                    open_time=(50 + i) * 60_000,
                    open=100.0,
                    high=101.0,
                    low=99.0,
                    close=100.0,
                    volume=1.0,
                    close_time=(51 + i) * 60_000,
                )
                for i in range(limit)
            ]

    exact_out = tmp_path / "exact.json"
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _ExactLimitClient())
    assert (
        cli.command_fetch(
            argparse.Namespace(
                symbol=None, interval=None, limit=6, batch_size=6, output=str(exact_out)
            )
        )
        == 0
    )
    assert len(json.loads(exact_out.read_text(encoding="utf-8"))) == 6

    class _ShortLateClient(_FakeClient):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return [
                Candle(
                    open_time=(80 + i) * 60_000,
                    open=100.0,
                    high=101.0,
                    low=99.0,
                    close=100.0,
                    volume=1.0,
                    close_time=(81 + i) * 60_000,
                )
                for i in range(2)
            ]

    short_out = tmp_path / "short-late.json"
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _ShortLateClient())
    assert (
        cli.command_fetch(
            argparse.Namespace(
                symbol=None, interval=None, limit=6, batch_size=5, output=str(short_out)
            )
        )
        == 0
    )
    assert len(json.loads(short_out.read_text(encoding="utf-8"))) == 2


def test_command_train_empty_rows_and_walk_forward_path(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())

    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    assert (
        cli.command_train(
            argparse.Namespace(
                input=str(empty),
                output=str(tmp_path / "model.json"),
                epochs=2,
                walk_forward=False,
                walk_forward_train=10,
                walk_forward_test=5,
                walk_forward_step=1,
                calibrate_threshold=False,
            )
        )
        == 2
    )

    candles = []
    for i in range(220):
        candles.append(
            {
                "open_time": i * 60_000,
                "open": 100.0 + i,
                "high": 101.0 + i,
                "low": 99.0 + i,
                "close": 100.0 + i,
                "volume": 1.0,
                "close_time": (i + 1) * 60_000,
            },
        )
    history = tmp_path / "history.json"
    history.write_text(json.dumps(candles), encoding="utf-8")
    model = tmp_path / "model.json"

    wf_calls = []

    def fake_wf(*_args, **_kwargs):
        wf_calls.append(1)
        return {
            "folds": [0.1, 0.2],
            "scores": [0.3, 0.5],
            "average_score": 0.4,
            "train_window": 10,
            "test_window": 5,
            "step": 1,
        }

    monkeypatch.setattr(cli, "walk_forward_report", fake_wf)
    assert (
        cli.command_train(
            argparse.Namespace(
                input=str(history),
                output=str(model),
                epochs=4,
                walk_forward=True,
                walk_forward_train=10,
                walk_forward_test=5,
                walk_forward_step=1,
                calibrate_threshold=True,
            )
        )
        == 0
    )
    assert wf_calls == [1]


def test_command_train_walk_forward_errors_do_not_abort_training(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())

    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(240)
    ]
    history = tmp_path / "history.json"
    history.write_text(json.dumps(candles), encoding="utf-8")

    monkeypatch.setattr(
        cli,
        "walk_forward_report",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("unavailable")),
    )

    assert (
        cli.command_train(
            argparse.Namespace(
                input=str(history),
                output=str(tmp_path / "model.json"),
                epochs=4,
                walk_forward=True,
                walk_forward_train=10,
                walk_forward_test=5,
                walk_forward_step=1,
                calibrate_threshold=True,
            )
        )
        == 0
    )


def test_command_tune_uses_default_leverage_when_no_api_keys(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(market_type="futures", api_key="", api_secret=""))
    save_strategy(StrategyConfig(training_epochs=80))

    candles = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.0 + i,
            "volume": 1.0,
            "close_time": (i + 1) * 60_000,
        }
        for i in range(220)
    ]
    history = tmp_path / "history.json"
    history.write_text(json.dumps(candles), encoding="utf-8")

    class _Model(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.6

    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _Model())
    monkeypatch.setattr(
        cli,
        "run_backtest",
        lambda *a, **k: SimpleNamespace(realized_pnl=0.0, total_fees=0.0),
    )
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    args = argparse.Namespace(
        input=str(history),
        save_best=True,
        min_risk=0.002,
        max_risk=0.003,
        steps=2,
        min_leverage=2.0,
        max_leverage=3.0,
        min_threshold=0.52,
        max_threshold=0.53,
        min_take=0.01,
        max_take=0.02,
        min_stop=0.01,
        max_stop=0.02,
    )

    assert cli.command_tune(args) == 0
    assert "tune best score" in capsys.readouterr().out


def test_tune_score_penalizes_drawdown_stops() -> None:
    bad = SimpleNamespace(
        realized_pnl=200.0,
        total_fees=1.0,
        max_drawdown=0.5,
        stopped_by_drawdown=True,
        closed_trades=1,
    )
    good = SimpleNamespace(
        realized_pnl=120.0,
        total_fees=1.0,
        max_drawdown=0.01,
        stopped_by_drawdown=False,
        closed_trades=2,
    )
    assert cli._tune_score(bad, starting_cash=1000.0) < cli._tune_score(
        good, starting_cash=1000.0
    )


def test_command_tune_falls_back_to_drawdown_fallback(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig(training_epochs=80))

    candles = []
    for i in range(240):
        candles.append(
            {
                "open_time": i * 60_000,
                "open": 100.0 + i,
                "high": 101.0 + i,
                "low": 99.0 + i,
                "close": 100.0 + i,
                "volume": 1.0,
                "close_time": (i + 1) * 60_000,
            },
        )
    history = tmp_path / "history.json"
    history.write_text(json.dumps(candles), encoding="utf-8")

    class _Model(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.6

    calls = []

    def _mock_run_backtest(*_args, **_kwargs):
        calls.append(1)
        return SimpleNamespace(
            realized_pnl=float(len(calls)),
            total_fees=0.0,
            max_drawdown=0.9,
            stopped_by_drawdown=True,
            closed_trades=1,
        )

    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _Model())
    monkeypatch.setattr(cli, "run_backtest", _mock_run_backtest)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    args = argparse.Namespace(
        input=str(history),
        save_best=False,
        min_risk=0.002,
        max_risk=0.004,
        steps=2,
        min_leverage=2.0,
        max_leverage=3.0,
        min_threshold=0.52,
        max_threshold=0.53,
        min_take=0.01,
        max_take=0.02,
        min_stop=0.01,
        max_stop=0.02,
    )
    assert cli.command_tune(args) == 0
    assert len(calls) > 0
    assert "all tune candidates hit drawdown limit" in capsys.readouterr().out


def test_command_live_uses_generated_model_when_saved_model_is_invalid(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=100.0
        )
    )
    save_strategy(StrategyConfig(risk_per_trade=0.002, max_position_pct=0.2))

    model_file = tmp_path / "data" / "model.json"
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.write_text("{invalid-json}", encoding="utf-8")

    class _FlowClient(_SignedCommissionClientEvidence):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return [
                Candle(
                    open_time=i * 60_000,
                    open=100.0 + i,
                    high=101.0 + i,
                    low=99.0 + i,
                    close=100.0 + i,
                    volume=1.0,
                    close_time=(i + 1) * 60_000,
                )
                for i in range(limit)
            ]

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return (
                max(0.0001, round(quantity, 4)),
                self.get_symbol_constraints(symbol),
            )

        def place_order(
            self,
            symbol: str,
            side: str,
            quantity: float,
            dry_run: bool,
            leverage: float,
            *,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            return {
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "dry_run": dry_run,
                "leverage": leverage,
            }

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.99

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FlowClient())
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert cli.command_live(argparse.Namespace(steps=1, sleep=5, paper=False)) == 0


def test_command_live_skips_entry_when_cash_is_insufficient_after_fees(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(testnet=True, dry_run=True, market_type="spot"))
    save_strategy(
        StrategyConfig(risk_per_trade=1.0, max_position_pct=1.0, taker_fee_bps=20000.0)
    )

    class _FlowClient(_SignedCommissionClientEvidence):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return [
                Candle(
                    open_time=0,
                    open=100.0,
                    high=101.0,
                    low=99.0,
                    close=100.0,
                    volume=1.0,
                    close_time=60_000,
                )
                for _ in range(limit)
            ]

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.01,
                max_qty=100.0,
                step_size=0.01,
                min_notional=10.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return (max(0.01, round(quantity, 2)), self.get_symbol_constraints(symbol))

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.99

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FlowClient())
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)
    assert cli.command_live(argparse.Namespace(steps=1, sleep=5, paper=False)) == 0


def test_command_live_persists_model_incompatibility_in_authenticated_live(
    tmp_path, monkeypatch, capsys
) -> None:
    captured: list[dict[str, object]] = []

    class _FlowClient(_SignedCommissionClientEvidence):
        def get_account(self):
            return _exchange_account()

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

    class _BadRuntimeModel(_SignedFeeModelEvidence):
        feature_signature = "test-signature"

        def predict_proba(self, _features: tuple[float, ...]) -> float:
            raise ValueError("feature vector changed")

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        assert kind == "live"
        captured.append(payload)
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="spot",
            interval="1s",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(StrategyConfig())
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FlowClient())
    monkeypatch.setattr(
        cli, "_load_runtime_model", lambda *_a, **_k: _BadRuntimeModel()
    )
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=False,
                live=False,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 2
    )
    assert "Live model incompatible with current rows" in capsys.readouterr().err
    assert captured[0]["result"]["status"] == "model_incompatible"
    assert captured[0]["events"][-1]["status"] == "model_incompatible"


def test_command_live_paper_retrains_incompatible_model(
    tmp_path, monkeypatch, capsys
) -> None:
    class _FlowClient(_SignedCommissionClientEvidence):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

    class _BadRuntimeModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            raise ValueError("feature vector changed")

    class _RecoveredModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.5

    train_calls: list[int] = []

    def fake_train(*_args, **_kwargs):
        train_calls.append(1)
        return _RecoveredModel()

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(testnet=True, dry_run=True, market_type="spot"))
    save_strategy(StrategyConfig())
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FlowClient())
    monkeypatch.setattr(
        cli, "_load_runtime_model", lambda *_a, **_k: _BadRuntimeModel()
    )
    monkeypatch.setattr(cli, "train", fake_train)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=True,
                live=False,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 0
    )
    assert train_calls == [1]
    assert "paper model incompatible; retraining" in capsys.readouterr().err


def test_command_live_reports_no_training_rows_when_model_cannot_be_built(
    tmp_path, monkeypatch, capsys
) -> None:
    class _FlowClient(_SignedCommissionClientEvidence):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

    row = ModelRow(timestamp=60_000, close=100.0, features=(0.1,), label=0)
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FlowClient())
    monkeypatch.setattr(cli, "_live_rows_for_model", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(cli, "_build_live_model", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert cli.command_live(_live_args(tmp_path, steps=1)) == 0
    assert (
        "not enough labeled historical data to train a live model"
        in capsys.readouterr().out
    )


def test_command_live_paper_incompatible_model_without_training_rows_halts(
    tmp_path, monkeypatch, capsys
) -> None:
    class _FlowClient(_SignedCommissionClientEvidence):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

    class _BadRuntimeModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            raise ValueError("feature vector changed")

    row = ModelRow(timestamp=60_000, close=100.0, features=(0.1,), label=0)
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(StrategyConfig())
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FlowClient())
    monkeypatch.setattr(
        cli, "_load_runtime_model", lambda *_args, **_kwargs: _BadRuntimeModel()
    )
    monkeypatch.setattr(cli, "_live_rows_for_model", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(cli, "_readiness_model_rows", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert cli.command_live(_live_args(tmp_path, model=str(model_file), steps=1)) == 2
    captured = capsys.readouterr()
    assert "paper model incompatible; retraining" in captured.err
    assert "not enough labeled historical data to retrain a live model" in captured.err


def test_command_live_persists_entry_order_error(tmp_path, monkeypatch, capsys) -> None:
    captured: list[dict[str, object]] = []

    class _RejectEntryClient(_SignedCommissionClientEvidence):
        def get_account(self):
            return _exchange_account()

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            client_order_id: str | None = None,
            expected_scope=None,
            reduce_only=False,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            assert expected_scope == self.execution_scope()
            raise BinanceAPIError("Filter failure: NOTIONAL")

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.99

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        assert kind == "live"
        captured.append(payload)
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="spot",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(StrategyConfig(risk_per_trade=0.01, max_position_pct=0.2))
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _RejectEntryClient())
    monkeypatch.setattr(
        cli, "_load_runtime_model", lambda *_a, **_k: _AlwaysLongModel()
    )
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=False,
                live=False,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 2
    )
    assert "order error" in capsys.readouterr().err
    assert captured[0]["result"]["status"] == "order_error"
    assert captured[0]["result"]["entries"] == 0
    assert captured[0]["events"][-1]["status"] == "order_error"


def test_command_live_persists_close_order_error(tmp_path, monkeypatch, capsys) -> None:
    captured: list[dict[str, object]] = []

    class _RejectCloseClient(_SignedCommissionClientEvidence):
        def __init__(self) -> None:
            self.order_calls = 0

        def get_account(self):
            return _exchange_account()

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            client_order_id: str | None = None,
            expected_scope=None,
            reduce_only=False,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            assert expected_scope == self.execution_scope()
            self.order_calls += 1
            if self.order_calls == 2:
                raise BinanceAPIError("close rejected")
            return _native_cli_ack(
                symbol, side, size, client_order_id, reduce_only=reduce_only
            )

    class _OpenThenCloseModel(_SignedFeeModelEvidence):
        def __init__(self) -> None:
            self.calls = 0

        def predict_proba(self, _features: tuple[float, ...]) -> float:
            self.calls += 1
            return 0.99 if self.calls == 1 else 0.0

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        assert kind == "live"
        captured.append(payload)
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="spot",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(
        StrategyConfig(risk_per_trade=0.01, max_position_pct=0.2, cooldown_minutes=0)
    )
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _RejectCloseClient())
    monkeypatch.setattr(
        cli, "_load_runtime_model", lambda *_a, **_k: _OpenThenCloseModel()
    )
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    _enroll_signed_cli_fixture(monkeypatch, _RejectCloseClient())

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=2,
                sleep=0,
                paper=False,
                live=False,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 2
    )
    assert "order error" in capsys.readouterr().err
    assert captured[0]["result"]["status"] == "order_error"
    assert captured[0]["result"]["entries"] == 1
    assert captured[0]["result"]["closes"] == 0
    assert captured[0]["events"][-1]["side"] == "SELL"


def test_command_live_persists_emergency_close_order_error(
    tmp_path, monkeypatch, capsys
) -> None:
    captured: list[dict[str, object]] = []

    class _RejectEmergencyCloseClient(_SignedCommissionClientEvidence):
        def __init__(self) -> None:
            self.market_calls = 0
            self.order_calls = 0

        def get_account(self):
            return _exchange_account()

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            close = 100.0 if self.market_calls == 0 else 80.0
            self.market_calls += 1
            return [
                Candle(
                    open_time=i * 60_000,
                    open=close,
                    high=close * 1.001,
                    low=close * 0.999,
                    close=close,
                    volume=1.0,
                    close_time=(i + 1) * 60_000,
                )
                for i in range(limit)
            ]

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            client_order_id: str | None = None,
            expected_scope=None,
            reduce_only=False,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            assert expected_scope == self.execution_scope()
            self.order_calls += 1
            if self.order_calls == 2:
                raise BinanceAPIError("emergency close rejected")
            return _native_cli_ack(
                symbol, side, size, client_order_id, reduce_only=reduce_only
            )

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.99

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        assert kind == "live"
        captured.append(payload)
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="spot",
            interval="1s",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(
        StrategyConfig(
            risk_per_trade=0.5,
            max_position_pct=0.2,
            max_drawdown_limit=0.01,
            stop_loss_pct=0.02,
            cooldown_minutes=0,
            max_regime_unpredictability=1.0,
        )
    )
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        cli, "_build_client", lambda _runtime: _RejectEmergencyCloseClient()
    )
    monkeypatch.setattr(
        cli, "_load_runtime_model", lambda *_a, **_k: _AlwaysLongModel()
    )
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    _enroll_signed_cli_fixture(monkeypatch, _RejectEmergencyCloseClient())

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=2,
                sleep=0,
                paper=False,
                live=False,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 2
    )
    assert "order error" in capsys.readouterr().err
    assert captured[0]["result"]["status"] == "order_error"
    assert captured[0]["result"]["entries"] == 1
    assert captured[0]["events"][-1]["side"] == "SELL"


def test_command_live_records_malformed_entry_fill_response(
    tmp_path, monkeypatch, capsys
) -> None:
    captured: list[dict[str, object]] = []

    class _EntryClient(_FakeClient):
        def get_account(self):
            return _exchange_account()

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            client_order_id: str | None = None,
            expected_scope=None,
            reduce_only=False,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            assert expected_scope == self.execution_scope()
            return {
                "symbol": symbol,
                "side": side,
                "executedQty": str(size),
                "avgPrice": "100",
            }

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.99

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="spot",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(StrategyConfig(risk_per_trade=0.01, max_position_pct=0.2))
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _EntryClient())
    monkeypatch.setattr(
        cli, "_load_runtime_model", lambda *_a, **_k: _AlwaysLongModel()
    )
    monkeypatch.setattr(cli, "_order_fill_details", lambda *_a, **_k: (0.0, 0.0, 0.0))
    monkeypatch.setattr(
        cli,
        "_persist_run_artifact",
        lambda _kind, _output_dir, payload: (
            captured.append(payload) or tmp_path / "live.json"
        ),
    )
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    _enroll_signed_cli_fixture(monkeypatch, _EntryClient())

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=1,
                paper=False,
                live=True,
                model=str(model_file),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
                external_signals=None,
            )
        )
        == 2
    )
    assert (
        "opening acknowledgement identity or status is unresolved"
        in capsys.readouterr().err
    )
    assert captured[0]["result"]["status"] == "order_error"
    assert (
        PositionsStore().opening_intents.entry_block_reason()
        == "unresolved_opening_intents=1"
    )


def test_command_live_records_malformed_regular_close_fill_response(
    tmp_path, monkeypatch, capsys
) -> None:
    captured: list[dict[str, object]] = []

    class _CloseClient(_FakeClient):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            return {
                "symbol": symbol,
                "side": side,
                "executedQty": str(size),
                "avgPrice": "100",
            }

    class _OpenThenFlatModel(_SignedFeeModelEvidence):
        def __init__(self) -> None:
            self.calls = 0

        def predict_proba(self, _features: tuple[float, ...]) -> float:
            self.calls += 1
            return 0.99 if self.calls == 1 else 0.01

    fill_calls = {"count": 0}

    def fake_fill(*_args, **_kwargs):
        fill_calls["count"] += 1
        return (1.0, 100.0, 100.0) if fill_calls["count"] == 1 else (0.0, 0.0, 0.0)

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(
        StrategyConfig(risk_per_trade=0.01, max_position_pct=0.2, cooldown_minutes=0)
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _CloseClient())
    monkeypatch.setattr(cli, "train", lambda *_args, **_kwargs: _OpenThenFlatModel())
    monkeypatch.setattr(cli, "_order_fill_details", fake_fill)
    monkeypatch.setattr(
        cli,
        "_persist_run_artifact",
        lambda _kind, _output_dir, payload: (
            captured.append(payload) or tmp_path / "live.json"
        ),
    )
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert (
        cli.command_live(
            _live_args(
                tmp_path, steps=2, paper=False, model=str(tmp_path / "missing.json")
            )
        )
        == 2
    )
    assert (
        "Close order response did not include executed quantity"
        in capsys.readouterr().err
    )
    assert captured[0]["result"]["status"] == "order_error"


def test_command_live_records_malformed_emergency_close_fill_response(
    tmp_path, monkeypatch, capsys
) -> None:
    captured: list[dict[str, object]] = []

    class _EmergencyClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.market_calls = 0

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            close = 100.0 if self.market_calls == 0 else 10.0
            self.market_calls += 1
            return [
                Candle(
                    open_time=i * 60_000,
                    open=close,
                    high=close,
                    low=close,
                    close=close,
                    volume=1.0,
                    close_time=(i + 1) * 60_000,
                )
                for i in range(limit)
            ]

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            return {
                "symbol": symbol,
                "side": side,
                "executedQty": str(size),
                "avgPrice": "100",
            }

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.99

    fill_calls = {"count": 0}

    def fake_fill(*_args, **_kwargs):
        fill_calls["count"] += 1
        return (1.0, 100.0, 100.0) if fill_calls["count"] == 1 else (0.0, 0.0, 0.0)

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(
        StrategyConfig(
            risk_per_trade=0.5,
            max_position_pct=0.5,
            take_profit_pct=0.95,
            stop_loss_pct=0.99,
            max_drawdown_limit=0.01,
            max_regime_unpredictability=1.0,
        )
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _EmergencyClient())
    monkeypatch.setattr(cli, "train", lambda *_args, **_kwargs: _AlwaysLongModel())
    monkeypatch.setattr(cli, "_order_fill_details", fake_fill)
    monkeypatch.setattr(
        cli,
        "_persist_run_artifact",
        lambda _kind, _output_dir, payload: (
            captured.append(payload) or tmp_path / "live.json"
        ),
    )
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert (
        cli.command_live(
            _live_args(
                tmp_path, steps=2, paper=False, model=str(tmp_path / "missing.json")
            )
        )
        == 2
    )
    assert (
        "Emergency close order response did not include executed quantity"
        in capsys.readouterr().err
    )
    assert captured[0]["result"]["status"] == "order_error"


def test_command_live_handles_partial_regular_close(tmp_path, monkeypatch) -> None:
    captured: list[dict[str, object]] = []

    class _PartialCloseClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.order_calls = 0

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            self.order_calls += 1
            executed = size if self.order_calls == 1 else size / 2.0
            return {
                "symbol": symbol,
                "side": side,
                "executedQty": str(executed),
                "avgPrice": "100",
            }

    class _OpenThenFlatModel(_SignedFeeModelEvidence):
        def __init__(self) -> None:
            self.calls = 0

        def predict_proba(self, _features: tuple[float, ...]) -> float:
            self.calls += 1
            return 0.99 if self.calls == 1 else 0.01

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(
        StrategyConfig(risk_per_trade=0.01, max_position_pct=0.2, cooldown_minutes=0)
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _PartialCloseClient())
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _OpenThenFlatModel())
    monkeypatch.setattr(cli, "_build_order_notional", lambda *_a, **_k: (100.0, 1.0))
    monkeypatch.setattr(cli, "_record_model_telemetry", lambda *_a, **_k: None)
    monkeypatch.setattr(
        cli,
        "_persist_run_artifact",
        lambda _kind, _output_dir, payload: (
            captured.append(payload) or tmp_path / "live.json"
        ),
    )
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=2,
                sleep=0,
                paper=False,
                live=False,
                model=str(tmp_path / "missing.json"),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
                external_signals=None,
            )
        )
        == 0
    )
    close_events = [
        event for event in captured[0]["events"] if event.get("status") == "close"
    ]
    assert close_events
    assert close_events[0]["qty_closed"] == 0.5


def test_command_live_handles_partial_emergency_close(tmp_path, monkeypatch) -> None:
    captured: list[dict[str, object]] = []

    class _PartialEmergencyClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.market_calls = 0
            self.order_calls = 0

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            close = 100.0 if self.market_calls == 0 else 10.0
            self.market_calls += 1
            return [
                Candle(
                    open_time=i * 60_000,
                    open=close,
                    high=close,
                    low=close,
                    close=close,
                    volume=1.0,
                    close_time=(i + 1) * 60_000,
                )
                for i in range(limit)
            ]

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            self.order_calls += 1
            executed = size if self.order_calls == 1 else size / 2.0
            return {
                "symbol": symbol,
                "side": side,
                "executedQty": str(executed),
                "avgPrice": "100",
            }

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.99

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(
        StrategyConfig(
            risk_per_trade=0.01,
            max_position_pct=0.2,
            take_profit_pct=0.95,
            stop_loss_pct=0.99,
            max_drawdown_limit=0.01,
            max_regime_unpredictability=1.0,
        )
    )
    monkeypatch.setattr(
        cli, "_build_client", lambda _runtime: _PartialEmergencyClient()
    )
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    monkeypatch.setattr(cli, "_build_order_notional", lambda *_a, **_k: (100.0, 1.0))
    monkeypatch.setattr(cli, "_record_model_telemetry", lambda *_a, **_k: None)
    monkeypatch.setattr(
        cli,
        "_persist_run_artifact",
        lambda _kind, _output_dir, payload: (
            captured.append(payload) or tmp_path / "live.json"
        ),
    )
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=2,
                sleep=0,
                paper=False,
                live=False,
                model=str(tmp_path / "missing.json"),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
                external_signals=None,
            )
        )
        == 0
    )
    emergency_events = [
        event
        for event in captured[0]["events"]
        if event.get("status") == "emergency_close"
    ]
    assert emergency_events
    assert captured[0]["result"]["drawdown_seen"] >= 0.01


def test_command_live_skips_entry_when_cash_is_insufficient_before_fill(
    tmp_path, monkeypatch, capsys
) -> None:
    captured: list[dict[str, object]] = []

    class _FlowClient(_SignedCommissionClientEvidence):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.99

    def fake_persist(kind: str, output_dir: Path, payload: dict[str, object]) -> Path:
        assert kind == "live"
        captured.append(payload)
        return output_dir / "live.json"

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=100.0
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FlowClient())
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    monkeypatch.setattr(cli, "_build_order_notional", lambda *_a, **_k: (1000.0, 10.0))
    monkeypatch.setattr(cli, "_persist_run_artifact", fake_persist)
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1,
                sleep=0,
                paper=False,
                live=False,
                model=str(tmp_path / "missing-model.json"),
                leverage=None,
                retrain_interval=0,
                retrain_window=300,
                retrain_min_rows=240,
            )
        )
        == 0
    )
    assert "insufficient cash for leverage-adjusted entry" in capsys.readouterr().out
    assert captured[0]["result"]["skipped_entries"] == 1
    assert captured[0]["events"][-1]["status"] == "skip_insufficient_cash_pre_fill"


def test_command_tune_data_insufficient(tmp_path) -> None:
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())

    no_data = Path(tmp_path) / "small.json"
    no_data.write_text("[]", encoding="utf-8")
    args = argparse.Namespace(
        input=str(no_data),
        save_best=False,
        min_risk=0.002,
        max_risk=0.02,
        steps=5,
        min_leverage=1.0,
        max_leverage=2.0,
        min_threshold=0.52,
        max_threshold=0.88,
        min_take=0.01,
        max_take=0.06,
        min_stop=0.008,
        max_stop=0.04,
    )
    assert cli.command_tune(args) == 2


def test_command_live_retrain_interval_rebuilds_model_in_loop(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    class _FlowClient(_SignedCommissionClientEvidence):
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            return {"symbol": symbol, "side": side, "size": size, "dry_run": dry_run}

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def __init__(self):
            self.calls = 0

        def predict_proba(self, _features: tuple[float, ...]) -> float:
            self.calls += 1
            return 0.99

    train_calls = []
    train_signatures = []

    def fake_train(rows, epochs: int, **_kwargs):
        train_calls.append(len(rows))
        train_signatures.append(_kwargs.get("feature_signature"))
        return _AlwaysLongModel()

    save_runtime(RuntimeConfig(testnet=True, dry_run=True, market_type="spot"))
    save_strategy(StrategyConfig(risk_per_trade=0.001, max_position_pct=0.2))

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _FlowClient())
    monkeypatch.setattr(cli, "train", fake_train)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=3,
                sleep=5,
                paper=False,
                model=str(tmp_path / "missing-model.json"),
                retrain_interval=2,
                retrain_window=120,
                retrain_min_rows=100,
            )
        )
        == 0
    )

    # initial build at step 1 + rebuild at step 2 (interval=2), no rebuild at step 3
    assert train_calls == [120, 120]
    assert train_signatures == [cli._strategy_feature_signature(load_strategy())] * 2


def test_command_live_rejects_live_when_not_testnet(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(testnet=False, dry_run=False, api_key="k", api_secret="s")
    )
    assert cli.command_live(argparse.Namespace(steps=1, sleep=5, paper=False)) == 2


def test_command_live_allows_demo_environment(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=False, demo=True, dry_run=False, api_key="k", api_secret="s"
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli, "_resolve_futures_leverage", lambda runtime, cfg: 1.0)
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *args, **kwargs: None)
    assert (
        cli.command_live(
            argparse.Namespace(steps=1, sleep=5, paper=False, live=False, leverage=None)
        )
        == 2
    )


def test_command_live_futures_does_not_set_leverage_before_market_data(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(StrategyConfig(leverage=5.0))

    class _NoStartupLeverageClient:
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            raise BinanceAPIError("market data unavailable")

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.001,
                max_qty=100.0,
                step_size=0.001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            raise AssertionError("should not normalize if leverage fails")

        def set_leverage(self, _symbol: str, _leverage: int):
            raise AssertionError("startup must not mutate futures leverage")

        def get_max_leverage(self, symbol: str) -> int:
            return 10

        def get_account(self):
            return {"assets": [{"asset": "USDC", "availableBalance": "1000"}]}

    monkeypatch.setattr(
        cli, "_build_client", lambda _runtime: _NoStartupLeverageClient()
    )
    assert cli.command_live(argparse.Namespace(steps=1, sleep=5, paper=False)) == 2


def test_command_live_futures_preflight_blocks_before_leverage_mutation(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            api_key="k",
            api_secret="s",
            managed_usdc=0.0,
        )
    )
    save_strategy(StrategyConfig(leverage=5.0))
    calls: list[str] = []

    class _PreflightClient:
        def get_account(self):
            calls.append("get_account")
            return {"assets": [{"asset": "USDC", "availableBalance": "1000"}]}

        def set_leverage(self, _symbol: str, _leverage: int):
            calls.append("set_leverage")
            raise AssertionError(
                "leverage must not be changed before live preflight passes"
            )

        def get_max_leverage(self, symbol: str) -> int:
            return 10

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _PreflightClient())
    assert cli.command_live(argparse.Namespace(steps=1, sleep=5, paper=False)) == 2
    assert calls == ["get_account"]


def test_command_backtest_model_missing_and_success(
    tmp_path, monkeypatch, capsys
) -> None:
    from simple_ai_trading.model import serialize_model

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())

    input_file = tmp_path / "hist.json"
    input_file.write_text("[]", encoding="utf-8")
    missing_model = tmp_path / "missing.json"
    assert (
        cli.command_backtest(
            argparse.Namespace(
                input=str(input_file), model=str(missing_model), start_cash=1000.0
            )
        )
        == 2
    )

    candles = []
    for i in range(120):
        candles.append(
            {
                "open_time": i * 60_000,
                "open": 100.0 + i,
                "high": 101.0 + i,
                "low": 99.0 + i,
                "close": 100.0 + i,
                "volume": 1.0,
                "close_time": (i + 1) * 60_000,
            },
        )
    input_file.write_text(json.dumps(candles), encoding="utf-8")
    model_file = tmp_path / "model.json"
    serialize_model(
        TrainedModel(
            weights=[0.0] * 13,
            bias=0.0,
            feature_dim=13,
            epochs=1,
            feature_means=[0.0] * 13,
            feature_stds=[1.0] * 13,
            feature_signature=cli._strategy_feature_signature(StrategyConfig()),
        ),
        model_file,
    )
    assert (
        cli.command_backtest(
            argparse.Namespace(
                input=str(input_file), model=str(model_file), start_cash=1000.0
            )
        )
        == 0
    )
    assert "trades:" in capsys.readouterr().out


def test_command_live_rejects_non_testnet_and_missing_keys(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_strategy(StrategyConfig())

    save_runtime(RuntimeConfig(testnet=False))
    assert cli.command_live(argparse.Namespace(steps=1, sleep=5, paper=False)) == 2

    save_runtime(RuntimeConfig(testnet=True, dry_run=False, api_key="", api_secret=""))
    assert cli.command_live(argparse.Namespace(steps=1, sleep=5, paper=False)) == 2


def test_command_live_detailed_flow(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    class _FlowClient(_SignedCommissionClientEvidence):
        def __init__(self):
            self.orders = []

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            base = 100.0
            return [
                Candle(
                    open_time=i * 60_000,
                    open=base + i,
                    high=base + i + 1,
                    low=base + i - 1,
                    close=base + i,
                    volume=1.0,
                    close_time=(i + 1) * 60_000,
                )
                for i in range(320)
            ]

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            self.orders.append((side, size))
            return {"symbol": symbol, "side": side, "size": size}

    class _ScoredModel(_SignedFeeModelEvidence):
        def __init__(self):
            self.calls = 0

        def predict_proba(self, _features: tuple[float, ...]) -> float:
            self.calls += 1
            if self.calls == 1:
                return 0.95
            if self.calls == 2:
                return 0.5
            return 0.95

    client = _FlowClient()
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _ScoredModel())

    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", max_rate_calls_per_minute=1
        )
    )
    save_strategy(
        StrategyConfig(
            risk_per_trade=0.001,
            max_position_pct=0.2,
            max_trades_per_day=1,
            training_epochs=40,
            cooldown_minutes=1,
        )
    )
    assert (
        cli.command_live(
            argparse.Namespace(
                steps=3,
                sleep=5,
                paper=False,
                model=str(tmp_path / "missing-model.json"),
            )
        )
        == 0
    )

    # futures startup should not mutate leverage before a fresh entry exists.
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
            max_rate_calls_per_minute=1,
        )
    )

    class _SetLeverageErrorClient(_FlowClient):
        def get_max_leverage(self, symbol: str) -> int:
            return 10

        def get_account(self):
            return {"assets": [{"asset": "USDC", "availableBalance": "1000"}]}

        def set_leverage(self, symbol: str, leverage: int):
            raise AssertionError("startup must not mutate futures leverage")

    monkeypatch.setattr(
        cli, "_build_client", lambda _runtime: _SetLeverageErrorClient()
    )
    assert cli.command_live(argparse.Namespace(steps=1, sleep=5, paper=False)) == 2


def test_command_live_futures_leverage_override(tmp_path, monkeypatch, capsys) -> None:
    class _LeverageClient(_SignedCommissionClientEvidence):
        def __init__(self) -> None:
            self.set_calls: list[int] = []
            self.bracket_queries: list[tuple[str, float]] = []
            self.orders: list[tuple[str, float, bool, float, float | None]] = []

        def get_account(self):
            return _exchange_account()

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return [
                Candle(
                    open_time=i * 60_000,
                    open=100.0 + i,
                    high=101.0 + i,
                    low=99.0 + i,
                    close=100.0 + i,
                    volume=1.0,
                    close_time=(i + 1) * 60_000,
                )
                for i in range(limit)
            ]

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

        def get_max_leverage(self, symbol: str) -> int:
            return 20

        def get_max_leverage_for_notional(self, symbol: str, notional: float) -> int:
            self.bracket_queries.append((symbol, notional))
            return 8

        def set_leverage(self, symbol: str, leverage: int):
            self.set_calls.append(leverage)
            return {"symbol": symbol, "leverage": leverage}

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            notional: float | None = None,
            reduce_only: bool = False,
            client_order_id: str | None = None,
            expected_scope=None,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            assert expected_scope == self.execution_scope()
            self.orders.append((side, size, dry_run, leverage, notional))
            return _native_cli_ack(
                symbol, side, size, client_order_id, reduce_only=reduce_only
            )

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.99

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            api_key="k",
            api_secret="s",
            managed_usdc=1000.0,
        )
    )
    save_strategy(StrategyConfig(risk_per_trade=0.005, max_position_pct=0.5))
    model_file = tmp_path / "model.json"
    model_file.write_text("{}", encoding="utf-8")

    client = _LeverageClient()
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    monkeypatch.setattr(
        cli, "_load_runtime_model", lambda *_a, **_k: _AlwaysLongModel()
    )
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())

    _enroll_signed_cli_fixture(monkeypatch, client)

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=1, sleep=5, paper=False, model=str(model_file), leverage=12.0
            )
        )
        == 0
    )
    assert client.set_calls == []
    assert client.orders
    assert client.bracket_queries
    assert client.orders[0][3] == 8.0
    assert client.orders[0][4] == pytest.approx(client.bracket_queries[0][1])
    open_positions = PositionsStore().load_open()
    assert open_positions
    assert open_positions[0].leverage == pytest.approx(8.0)
    assert "effective leverage" in capsys.readouterr().out


def test_command_live_spot_leverage_override_is_logged(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(StrategyConfig())
    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)

    class _SpotClient:
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return [
                Candle(
                    open_time=i * 60_000,
                    open=100.0 + i,
                    high=101.0 + i,
                    low=99.0 + i,
                    close=100.0 + i,
                    volume=1.0,
                    close_time=(i + 1) * 60_000,
                )
                for i in range(limit)
            ]

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            return {"symbol": symbol, "side": side, "size": size}

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.99

    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _SpotClient())
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())
    assert (
        cli.command_live(
            argparse.Namespace(steps=1, sleep=5, paper=False, leverage=10.0)
        )
        == 0
    )
    assert "Leverage override is spot-inactive" in capsys.readouterr().out


def test_command_live_drawdown_limit_forces_emergency_close(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", managed_usdc=1000.0
        )
    )
    save_strategy(
        StrategyConfig(
            risk_per_trade=0.5,
            max_position_pct=1.0,
            max_asset_allocation_pct=1.0,
            take_profit_pct=0.95,
            stop_loss_pct=0.99,
            max_drawdown_limit=0.20,
            feature_windows=(4, 20),
            max_regime_unpredictability=1.0,
        )
    )

    class _DrawdownClient:
        call_count = 0

        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            if interval != "15m":
                return []

            self.call_count += 1
            if self.call_count == 1:
                close = 100.0
            else:
                close = 10.0

            candles = [
                Candle(
                    open_time=i * 60_000,
                    open=close,
                    high=close,
                    low=close,
                    close=close,
                    volume=1.0,
                    close_time=(i + 1) * 60_000,
                )
                for i in range(60)
            ]
            return candles

        def get_symbol_constraints(self, symbol: str):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=1000.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol: str, quantity: float):
            constraints = self.get_symbol_constraints(symbol)
            return max(constraints.min_qty, round(quantity, 4)), constraints

        def place_order(
            self,
            symbol: str,
            side: str,
            size: float,
            *,
            dry_run: bool,
            leverage: float = 1.0,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            return {
                "symbol": symbol,
                "side": side,
                "size": size,
                "dry_run": dry_run,
                "leverage": leverage,
            }

    class _AlwaysLongModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 1.0

    monkeypatch.setattr(cli.time, "sleep", lambda *_args: None)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _DrawdownClient())
    monkeypatch.setattr(cli, "train", lambda *_a, **_k: _AlwaysLongModel())

    assert (
        cli.command_live(
            argparse.Namespace(
                steps=3,
                sleep=5,
                paper=False,
                model=str(tmp_path / "missing-model.json"),
            )
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "emergency close from drawdown" in output
    assert "drawdown limit reached" in output


def test_build_autonomous_decision_fn_error_and_flat_no_row_paths(
    tmp_path, monkeypatch
) -> None:
    class _Client:
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_price(self, symbol: str):
            return 101.0, 123

    monkeypatch.setattr(
        cli,
        "_load_live_start_model",
        lambda *_args, **_kwargs: (None, "bad model", "notice"),
    )
    decision_fn, error, notice = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "model.json",
        strategy=StrategyConfig(),
        effective_dry_run=True,
    )
    assert decision_fn is None
    assert error == "bad model"
    assert notice == "notice"

    class _Model(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.99

    monkeypatch.setattr(
        cli, "_load_live_start_model", lambda *_args, **_kwargs: (_Model(), None, None)
    )
    monkeypatch.setattr(cli, "_live_rows_for_model", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(cli, "_readiness_model_rows", lambda *_args, **_kwargs: [])
    decision_fn, error, _notice = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "model.json",
        strategy=StrategyConfig(),
        effective_dry_run=True,
    )
    assert error is None and decision_fn is not None
    decision = decision_fn(
        _Client(), RuntimeConfig(testnet=True), StrategyConfig(), None
    )
    assert decision.side == "FLAT"
    assert decision.mark_price == 101.0


def test_build_autonomous_decision_fn_trains_and_applies_external_signals(
    tmp_path, monkeypatch
) -> None:
    class _Client:
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

    class _Model(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.90

        def predict_payoff_evidence(self, _features, *, proposed_side):
            payoff_calls.append(str(proposed_side))
            return {
                "schema_version": "active-after-cost-payoff-evidence-v1",
                "available": True,
                "proposal_side": proposed_side,
                "weighted_proposal_expected_after_cost_bps": 2.0,
            }

    row = ModelRow(timestamp=60_000, close=100.0, features=(0.1,), label=1)
    train_calls: list[int] = []
    signal_calls: list[str] = []
    payoff_calls: list[str] = []
    monkeypatch.setattr(
        cli, "_load_live_start_model", lambda *_args, **_kwargs: (None, None, None)
    )
    monkeypatch.setattr(cli, "_live_rows_for_model", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(
        cli, "train", lambda rows, **_kwargs: train_calls.append(len(rows)) or _Model()
    )
    monkeypatch.setattr(
        cli,
        "collect_external_signals",
        lambda **_kwargs: signal_calls.append(str(_kwargs["symbol"])) or object(),
    )
    monkeypatch.setattr(
        cli,
        "_apply_external_signal_to_score",
        lambda score, strategy, report: (0.99, strategy, 0.09),
    )
    monkeypatch.setattr(cli, "_record_model_telemetry", lambda *_args, **_kwargs: None)

    strategy = StrategyConfig(external_signals_enabled=True)
    decision_fn, error, _notice = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "model.json",
        strategy=strategy,
        effective_dry_run=True,
    )
    assert error is None and decision_fn is not None
    decision = decision_fn(_Client(), RuntimeConfig(testnet=True), strategy, None)

    assert decision.side == "LONG"
    assert decision.confidence == pytest.approx(0.99)
    assert train_calls == [1]
    assert signal_calls == ["BTCUSDC"]
    assert payoff_calls == []
    assert decision.model_features == row.features


def test_build_autonomous_decision_fn_applies_liquidity_guard(
    tmp_path, monkeypatch
) -> None:
    class _Client:
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

    class _Model(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.95

    base_ts = 1_767_621_600_000
    rows = [
        ModelRow(
            timestamp=base_ts + index * 60_000,
            close=100.0,
            features=(0.1,),
            label=1,
            volume=10.0 if index == 8 else 1000.0,
        )
        for index in range(9)
    ]
    monkeypatch.setattr(
        cli, "_load_live_start_model", lambda *_args, **_kwargs: (_Model(), None, None)
    )
    monkeypatch.setattr(cli, "_live_rows_for_model", lambda *_args, **_kwargs: rows)
    monkeypatch.setattr(cli, "_readiness_model_rows", lambda *_args, **_kwargs: rows)
    monkeypatch.setattr(cli, "_record_model_telemetry", lambda *_args, **_kwargs: None)

    strategy = StrategyConfig(
        signal_threshold=0.70,
        liquidity_lookback_bars=8,
        low_liquidity_volume_ratio=0.50,
        low_liquidity_size_multiplier=0.25,
        low_liquidity_signal_threshold_add=0.0,
        dynamic_liquidity_session_enabled=False,
    )
    decision_fn, error, _notice = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "model.json",
        strategy=strategy,
        effective_dry_run=True,
    )
    assert error is None and decision_fn is not None
    decision = decision_fn(_Client(), RuntimeConfig(testnet=True), strategy, None)

    assert decision.side == "LONG"
    assert decision.size_multiplier == pytest.approx(0.25)
    assert decision.meta_label_action == "downsize"
    assert "low_liquidity_requires_stronger_signal" in decision.meta_label_reason


def test_build_autonomous_decision_fn_loaded_model_short_without_external_signals(
    tmp_path, monkeypatch
) -> None:
    class _Client:
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

    class _ShortModel(_SignedFeeModelEvidence):
        def predict_proba(self, _features: tuple[float, ...]) -> float:
            return 0.01

    row = ModelRow(timestamp=60_000, close=100.0, features=(0.1,), label=0)
    monkeypatch.setattr(
        cli,
        "_load_live_start_model",
        lambda *_args, **_kwargs: (_ShortModel(), None, None),
    )
    monkeypatch.setattr(cli, "_live_rows_for_model", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(cli, "_readiness_model_rows", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(cli, "_record_model_telemetry", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        cli,
        "collect_external_signals",
        lambda **_kwargs: pytest.fail("external signals are disabled"),
    )

    decision_fn, error, _notice = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "model.json",
        strategy=StrategyConfig(external_signals_enabled=False),
        effective_dry_run=True,
    )
    assert error is None and decision_fn is not None
    decision = decision_fn(
        _Client(),
        RuntimeConfig(testnet=True, market_type="futures"),
        StrategyConfig(external_signals_enabled=False),
        None,
    )
    assert decision.side == "SHORT"


def test_build_autonomous_decision_fn_returns_flat_without_training_rows(
    tmp_path, monkeypatch
) -> None:
    class _Client:
        def get_klines(
            self,
            symbol: str,
            interval: str,
            limit: int = 500,
            start_time=None,
            end_time=None,
        ):
            return _simple_candles(limit)

        def get_symbol_price(self, symbol: str):
            return 102.0, 123

    row = ModelRow(timestamp=60_000, close=100.0, features=(0.1,), label=1)
    monkeypatch.setattr(
        cli, "_load_live_start_model", lambda *_args, **_kwargs: (None, None, None)
    )
    monkeypatch.setattr(cli, "_live_rows_for_model", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(cli, "_build_model_rows", lambda *_args, **_kwargs: [])

    decision_fn, error, _notice = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "model.json",
        strategy=StrategyConfig(),
        effective_dry_run=True,
    )
    assert error is None and decision_fn is not None
    decision = decision_fn(
        _Client(), RuntimeConfig(testnet=True), StrategyConfig(), None
    )
    assert decision.side == "FLAT"
    assert decision.mark_price == 102.0


def test_command_autonomous_start_success_error_and_client_failure(
    tmp_path, monkeypatch, capsys
) -> None:
    from simple_ai_trading import ai_start_gate, autonomous

    base_args = {
        "action": "start",
        "objective": "default",
        "model": str(tmp_path / "model.json"),
        "live": False,
        "paper": True,
        "poll_seconds": 0.0,
        "iterations": 1,
        "heartbeat_every": 1,
        "starting_cash": 1000.0,
    }
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(testnet=True, dry_run=False, market_type="spot"))
    save_strategy(StrategyConfig())

    def fake_decision(*_args, **_kwargs):
        return autonomous.Decision(side="FLAT", confidence=0.0, mark_price=100.0)

    loop_exit_reason = "max-iterations"

    def fake_run_loop(client, runtime, strategy, cfg, *, decision_fn):
        assert cfg.dry_run is True
        return autonomous.LoopResult(
            iterations=1,
            final_state=autonomous.STATE_STOPPED,
            heartbeats_written=1,
            closed_trades=0,
            opened_trades=0,
            skipped_entries=0,
            exit_reason=loop_exit_reason,
        )

    monkeypatch.setattr(
        cli,
        "_build_autonomous_decision_fn",
        lambda **_kwargs: (fake_decision, None, "Model load failed; regenerating: old"),
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: object())
    monkeypatch.setattr(autonomous, "run_loop", fake_run_loop)

    assert cli.command_autonomous(argparse.Namespace(**base_args)) == 0
    captured = capsys.readouterr()
    assert "Model load failed; regenerating" in captured.err
    assert "autonomous: max-iterations iterations=1" in captured.out

    loop_exit_reason = autonomous.MARKET_RECOVERY_PENDING
    assert cli.command_autonomous(argparse.Namespace(**base_args)) == 2
    assert "autonomous: market-recovery-pending iterations=1" in capsys.readouterr().out

    monkeypatch.setattr(
        cli,
        "_build_autonomous_decision_fn",
        lambda **_kwargs: (None, "model missing", None),
    )
    assert cli.command_autonomous(argparse.Namespace(**base_args)) == 2
    assert "model missing" in capsys.readouterr().err

    monkeypatch.setattr(
        cli,
        "_build_autonomous_decision_fn",
        lambda **_kwargs: (fake_decision, None, None),
    )
    monkeypatch.setattr(
        cli,
        "_build_client",
        lambda _runtime: (_ for _ in ()).throw(BinanceAPIError("startup down")),
    )
    assert cli.command_autonomous(argparse.Namespace(**base_args)) == 2
    assert (
        "Autonomous startup blocked: commission-rate verification failed: startup down"
        in capsys.readouterr().err
    )

    monkeypatch.setattr(
        cli,
        "_build_client",
        lambda _runtime: (_ for _ in ()).throw(
            AssertionError("AI governance must block before exchange setup")
        ),
    )
    monkeypatch.setattr(
        ai_start_gate,
        "evaluate_ai_start_gate",
        lambda *_args, **_kwargs: ai_start_gate.AIStartGateReport(
            status="blocked",
            allowed=False,
            active=False,
            reason="review model differs",
            review_path="review.json",
        ),
    )
    assert cli.command_autonomous(argparse.Namespace(**base_args)) == 2
    assert "blocked by AI governance: review model differs" in capsys.readouterr().err


@pytest.mark.parametrize("custom_profile", [False, True])
def test_autonomous_shadow_audit_uses_the_selected_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom_profile: bool
) -> None:
    from simple_ai_trading import ai_start_gate, autonomous

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli,
        "load_runtime",
        lambda: RuntimeConfig(
            testnet=True, dry_run=True, market_type="spot", interval="1m"
        ),
    )
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(
        cli,
        "_build_autonomous_decision_fn",
        lambda **_kwargs: (lambda *_args: None, None, None),
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: object())
    monkeypatch.setattr(
        ai_start_gate,
        "evaluate_ai_start_gate",
        lambda *_args, **_kwargs: ai_start_gate.AIStartGateReport(
            status="active",
            allowed=True,
            active=True,
            reason="synthetic readiness",
            review_path="review.json",
            review_sha256="b" * 64,
            model="qwen3:8b",
            model_digest="a" * 64,
            model_metadata_sha256="c" * 64,
            model_parameter_count=8_200_000_000,
            model_parameter_size="8.2B",
            terminal_model_fingerprint="d" * 64,
        ),
    )
    selected = tmp_path / "selected" if custom_profile else None
    expected = selected or tmp_path / "data" / "autonomous"
    observed: list[Path] = []

    def fake_run_loop(_client, _runtime, _strategy, config, *, decision_fn):
        assert Path(config.positions_root).resolve() == expected
        observed.append(decision_fn._reviewer._audit.path.resolve())
        assert decision_fn.close()
        return autonomous.LoopResult(
            iterations=1,
            final_state=autonomous.STATE_STOPPED,
            heartbeats_written=0,
            closed_trades=0,
            opened_trades=0,
            skipped_entries=0,
            exit_reason="max-iterations",
        )

    monkeypatch.setattr(autonomous, "run_loop", fake_run_loop)
    args = argparse.Namespace(
        action="start",
        objective="default",
        paper=True,
        data_dir=selected,
        poll_seconds=1.0,
        ai_timeout=0.1,
        iterations=1,
    )
    assert cli.command_autonomous(args) == 0
    assert observed == [expected / "ai-entry-reviews.jsonl"]


def _owned_live_scenario(
    monkeypatch, root: Path, *, mode="open", partial=False, crash=False
):
    """Drive the actual CLI with synthetic models/venue responses and real journals."""
    from contextlib import closing
    from simple_ai_trading.binance_close_intents import unresolved_close_count

    monkeypatch.chdir(root)
    monkeypatch.setenv("HOME", str(root))
    save_runtime(
        RuntimeConfig(
            testnet=True,
            dry_run=False,
            market_type="futures",
            interval="1s",
            api_key="offline-key",
            api_secret="offline-secret",
            managed_usdc=1000.0,
        )
    )
    save_strategy(
        StrategyConfig(
            leverage=1.0,
            risk_per_trade=0.001,
            max_position_pct=0.2,
            stop_loss_pct=0.5,
            take_profit_pct=1.0 if mode == "emergency" else 0.01,
            max_drawdown_limit=0.0001 if mode == "emergency" else 0.5,
            signal_threshold=0.7,
            max_regime_unpredictability=1.0,
            dynamic_liquidity_session_enabled=False,
        )
    )
    store = PositionsStore()
    captured, writes = [], []
    state = {"partial_seen": False}

    class Client(_FakeClient):
        def get_account(self):
            account = _exchange_account()
            if mode != "open":
                account["positions"] = [
                    {"symbol": "BTCUSDC", "positionAmt": "0.2", "entryPrice": "100"}
                ]
            return account

        def get_symbol_constraints(self, symbol):
            return SimpleNamespace(
                symbol=symbol,
                min_qty=0.0001,
                max_qty=100.0,
                step_size=0.0001,
                min_notional=1.0,
                max_notional=0.0,
            )

        def normalize_quantity(self, symbol, quantity):
            return max(0.0001, round(quantity, 4)), self.get_symbol_constraints(symbol)

        def get_klines(self, *args, **kwargs):
            return _simple_candles(kwargs.get("limit", 500))

        def place_order(
            self,
            symbol,
            side,
            size,
            *,
            dry_run,
            leverage=1.0,
            reduce_only=False,
            client_order_id=None,
            expected_scope=None,
            before_dispatch=None,
        ):
            if before_dispatch is not None:
                before_dispatch()
            assert dry_run is False
            scope = self.execution_scope()
            if side == "BUY":
                pending = store.opening_intents.pending_position(scope=scope)
                assert pending is not None, (
                    "opening must be durable before native dispatch"
                )
                assert pending.open_client_order_id == client_order_id
                assert not store.load_open()
            else:
                with closing(store.opening_intents._connect()) as connection:
                    assert unresolved_close_count(connection) == 1, (
                        "closing must be durable before native dispatch"
                    )
                    row = connection.execute(
                        "SELECT client_id FROM close_intent WHERE state='UNKNOWN'"
                    ).fetchone()
                    assert row == (client_order_id,)
                assert store.find_open("owned-cli-probe") is not None
            assert expected_scope == scope
            writes.append((side, size, client_order_id))
            if crash:
                import os

                os._exit(39)
            price = 80.0 if mode == "emergency" else 102.0 if side == "SELL" else 100.0
            response = _native_cli_ack(
                symbol,
                side,
                size,
                client_order_id,
                price=price,
                reduce_only=reduce_only,
            )
            if partial and side == "SELL":
                response["executedQty"] = "0.1999"
                response["cumQuote"] = "20.3898"
                response["status"] = "PARTIALLY_FILLED"
                state["partial_seen"] = True
            return response

    class Model(_SignedFeeModelEvidence):
        feature_signature = "runtime-signature"

        def predict_proba(self, features):
            return 0.95

    client = Client()
    from conftest import enroll_synthetic_binance_runtime
    from simple_ai_trading.binance_runtime_control import BINANCE_RUNTIME_LEASE_ENV

    authority = enroll_synthetic_binance_runtime(
        store, client.execution_scope(), opening_policy_quote="USDC"
    )
    monkeypatch.setenv(BINANCE_RUNTIME_LEASE_ENV, authority.lease_id)
    if mode != "open":
        position = OpenPosition(
            id="owned-cli-probe",
            symbol="BTCUSDC",
            market_type="futures",
            side="LONG",
            qty=0.2,
            entry_price=100.0,
            leverage=1.0,
            opened_at_ms=1,
            notional=20.0,
            dry_run=False,
            open_client_order_id=bot_client_order_id("owned-cli-probe", "open"),
            open_exchange_order_id="100",
            exchange_status="FILLED",
        )
        scope = client.execution_scope()
        store.opening_intents.prepare(position, scope=scope)
        store.record_open(position)
        store.opening_intents.record_complete(position, position, scope=scope)

    def rows_for_model(*args, **kwargs):
        price = (
            100.0
            if state["partial_seen"] or mode == "open"
            else 80.0
            if mode == "emergency"
            else 102.0
        )
        return [
            ModelRow(
                timestamp=i * 60_000,
                close=price,
                features=(0.1,),
                label=1,
                volume=1000.0,
            )
            for i in range(20)
        ]

    model = root / "model.json"
    model.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "_build_client", lambda runtime: client)
    monkeypatch.setattr(cli, "_load_runtime_model", lambda *args, **kwargs: Model())
    monkeypatch.setattr(cli, "_live_rows_for_model", rows_for_model)
    monkeypatch.setattr(cli, "_readiness_model_rows", rows_for_model)
    monkeypatch.setattr(
        cli,
        "_persist_run_artifact",
        lambda kind, path, payload: captured.append(payload) or path / "live.json",
    )
    monkeypatch.setattr(cli.time, "sleep", lambda *args: None)
    code = cli.command_live(
        _live_args(
            root,
            steps=2 if partial else 1,
            sleep=1,
            paper=False,
            live=True,
            model=str(model),
        )
    )
    return code, store, captured, writes


@pytest.mark.parametrize("mode", ["open", "close", "emergency"])
def test_cli_owned_write_is_precommitted_before_native_dispatch(
    tmp_path, monkeypatch, mode
):
    code, store, captured, writes = _owned_live_scenario(
        monkeypatch, tmp_path, mode=mode
    )
    assert code == 0, captured
    assert len(writes) == 1
    assert store.opening_intents.entry_block_reason() is None
    if mode == "open":
        assert len(store.load_open()) == 1 and not store.load_ledger()
    else:
        assert not store.load_open() and len(store.load_ledger()) == 1
        assert store.load_ledger()[0].close_client_order_id == writes[0][2]


def test_cli_near_full_partial_close_retains_residual_and_unknown(
    tmp_path, monkeypatch
):
    code, store, captured, writes = _owned_live_scenario(
        monkeypatch, tmp_path, mode="close", partial=True
    )
    assert code == 0, captured
    assert len(writes) == 1 and writes[0][0] == "SELL"
    assert store.find_open("owned-cli-probe").qty == pytest.approx(0.0001)
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"
    assert captured[0]["result"]["entries"] == 0


def test_cli_process_exit_at_native_dispatch_retains_exact_opening(tmp_path):
    import sys
    from tools.cocoindex_agent_search import run_captured_process
    from simple_ai_trading.api import _default_base_url
    from simple_ai_trading.binance_execution_scope import BinanceExecutionScope

    repo = Path(__file__).resolve().parents[1]
    child_root = tmp_path / "child"
    child_root.mkdir()
    script = """import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(sys.argv[1])/'tests'))
from test_cli_coverage import _owned_live_scenario
with pytest.MonkeyPatch.context() as patch:
    _owned_live_scenario(patch,Path(sys.argv[2]),crash=True)
"""
    result = run_captured_process(
        [sys.executable, "-c", script, str(repo), str(child_root)],
        cwd=repo,
        input_text="",
        timeout=45,
        env={"PYTHONUTF8": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
    )
    assert result.returncode == 39, result.stdout + result.stderr
    store = PositionsStore(child_root / "data" / "autonomous")
    assert store.opening_intents.entry_block_reason() == "unresolved_opening_intents=1"
    origin, _ = _default_base_url(True, "futures", demo=False)
    scope = BinanceExecutionScope.from_api_key(origin, "futures", "offline-key")
    pending = store.opening_intents.pending_position(scope=scope)
    assert pending is not None and pending.open_client_order_id.startswith("sait-o-")
    assert not store.load_open()


def _enroll_signed_cli_fixture(monkeypatch, client, *, opening=True):
    """Explicit isolated account state for CLI transport/recovery fixtures."""
    from conftest import enroll_synthetic_binance_runtime
    from simple_ai_trading.binance_runtime_control import BINANCE_RUNTIME_LEASE_ENV

    store = PositionsStore()
    authority = enroll_synthetic_binance_runtime(
        store,
        client.execution_scope(),
        opening_policy_quote="USDC" if opening else None,
    )
    monkeypatch.setenv(BINANCE_RUNTIME_LEASE_ENV, authority.lease_id)
    return store


@pytest.mark.parametrize("failure_stage", ["configuration", "build", "render"])
def test_command_audit_reports_local_failures(
    monkeypatch, capsys, failure_stage
) -> None:
    def fail(*_args, **_kwargs):
        raise ValueError("invalid local audit state")

    monkeypatch.setattr(
        cli,
        "load_runtime",
        fail if failure_stage == "configuration" else lambda: RuntimeConfig(),
    )
    monkeypatch.setattr(cli, "load_strategy", lambda: StrategyConfig())
    monkeypatch.setattr(
        cli, "_load_rows_for_command", lambda *_args, **_kwargs: _simple_candles()
    )
    monkeypatch.setattr(
        "simple_ai_trading.audit.build_audit_report",
        fail if failure_stage == "build" else lambda *_args, **_kwargs: object(),
    )
    if failure_stage == "render":
        monkeypatch.setattr("simple_ai_trading.audit.render_audit_report", fail)
    assert cli.command_audit(argparse.Namespace(input="i.json", model="m.json")) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert (
        "Local configuration is unavailable."
        if failure_stage == "configuration"
        else "Audit failed: invalid local audit state"
    ) in captured.err


@pytest.mark.parametrize(
    "changes",
    [
        {"seconds": float("nan")},
        {"timeout": 0},
        {"timeout": float("inf")},
        {"symbols": "!"},
        {"symbols": "DOGEUSDT"},
        {"db": "same"},
        {"db": "parent"},
    ],
)
def test_microstructure_capture_rejects_invalid_scope_before_transport(
    tmp_path, monkeypatch, capsys, changes
) -> None:
    def unexpected(*args, **kwargs):
        raise AssertionError("invalid capture started a provider or catalog")

    monkeypatch.setattr(cli, "capture_binance_futures_microstructure", unexpected)
    monkeypatch.setattr(cli, "MarketDataStore", unexpected)
    output = tmp_path / "capture"
    values = {
        "symbols": "BTCUSDT",
        "seconds": 1,
        "timeout": 2,
        "convert": False,
        "output_root": str(output),
        "db": str(tmp_path / "catalog.sqlite"),
        "json": True,
    } | changes
    if values["db"] == "same":
        values["db"] = str(output)
    if values["db"] == "parent":
        values["db"] = str(tmp_path)
    assert cli.command_microstructure_capture(argparse.Namespace(**values)) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "microstructure-capture:" in captured.err
    assert not output.exists()


@pytest.mark.parametrize("stage", ["pass", "fail", "capture", "catalog", "nonfinite"])
@pytest.mark.parametrize("json_mode", [False, True])
def test_microstructure_capture_catalog_and_report_contract(
    tmp_path, monkeypatch, capsys, stage, json_mode
) -> None:
    import sqlite3
    from types import SimpleNamespace

    output = tmp_path / "capture"
    manifest = output / "synthetic" / "manifest.json"
    database = tmp_path / "catalog.sqlite"
    events = []
    status = "fail" if stage == "fail" else "pass"
    evidence = SimpleNamespace(
        symbol="BTCUSDT",
        raw_messages=3,
        depth_messages=1,
        trade_messages=1,
        book_ticker_messages=1,
        sequence_gap_count=0,
        invalid_event_count=0,
        normalized_rows=0,
        replay_smoke_passed=False,
        error="missing replay" if status == "fail" else "",
    )
    payload = {
        "capture_id": "synthetic",
        "provider": "binance",
        "market_type": "futures",
        "status": status,
        "started_at_ms": 1,
        "completed_at_ms": 2,
        "manifest_path": str(manifest),
        "evidence": [vars(evidence)],
        "duration": float("nan") if stage == "nonfinite" else 1.0,
    }

    def capture(symbols, **kwargs):
        events.append("capture")
        assert symbols == ("BTCUSDT",)
        assert kwargs["duration_seconds"] == 1
        assert kwargs["timeout_seconds"] == 2
        assert kwargs["convert"] is False
        if stage == "capture":
            raise OSError("capture unavailable")
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps(payload), encoding="utf-8")
        kwargs["progress"](1, 1)
        return SimpleNamespace(
            **{k: v for k, v in payload.items() if k != "evidence"},
            evidence=(evidence,),
            errors=("incomplete",) if status == "fail" else (),
            asdict=lambda: dict(payload),
        )

    class BrokenCatalog:
        def __init__(self, _path):
            events.append("catalog")
            raise sqlite3.OperationalError("catalog unavailable")

    monkeypatch.setattr(cli, "capture_binance_futures_microstructure", capture)
    if stage == "catalog":
        monkeypatch.setattr(cli, "MarketDataStore", BrokenCatalog)
    result = cli.command_microstructure_capture(
        argparse.Namespace(
            symbols="BTCUSDT,BTCUSDT",
            seconds=1,
            timeout=2,
            convert=False,
            output_root=str(output),
            db=str(database),
            json=json_mode,
        )
    )
    captured = capsys.readouterr()
    assert result == (0 if stage == "pass" else 2)
    if stage == "capture":
        assert "capture unavailable" in captured.err
        assert not manifest.exists()
    elif stage == "catalog":
        assert "catalog unavailable" in captured.err
        assert f"retained manifest={manifest}" in captured.err
        assert manifest.is_file() and events == ["capture", "catalog"]
    elif stage == "nonfinite":
        assert "microstructure-capture failed" in captured.err
        assert not database.exists()
    else:
        assert database.exists()
        if json_mode:
            receipt = json.loads(captured.out)
            assert receipt["capture_id"] == "synthetic"
            assert receipt["catalog_changes"] == 2
            assert receipt["status"] == status
        else:
            assert "microstructure-capture stream: 1/1s" in captured.out
            assert f"status={status}" in captured.out
            assert f"manifest={manifest}" in captured.out
        if status == "fail" and not json_mode:
            assert "missing replay" in captured.err
            assert "incomplete" in captured.err


@pytest.mark.parametrize("version", [(3, 13), (3, 14)])
def test_microstructure_capture_unavailable_conversion_does_not_open_storage(
    tmp_path, monkeypatch, capsys, version
) -> None:
    import sys
    from types import SimpleNamespace

    from simple_ai_trading import microstructure_capture_cli as command

    monkeypatch.setattr(
        command, "sys", SimpleNamespace(version_info=version, stderr=sys.stderr)
    )
    monkeypatch.setattr(command.importlib.util, "find_spec", lambda _name: None)
    output = tmp_path / "capture"

    def unexpected(*args, **kwargs):
        raise AssertionError("unavailable conversion opened storage")

    assert (
        command.command_microstructure_capture(
            argparse.Namespace(
                symbols="BTCUSDT",
                seconds=1,
                timeout=2,
                convert=True,
                output_root=str(output),
                db=str(tmp_path / "catalog.sqlite"),
            ),
            capture_loader=unexpected,
            store_factory=unexpected,
        )
        == 2
    )
    assert not output.exists()
    diagnostic = capsys.readouterr().err
    assert (
        "microstructure extra" if version < (3, 14) else "Use --no-convert"
    ) in diagnostic


def test_microstructure_capture_default_profile_without_legacy_cli(
    tmp_path, monkeypatch, capsys
) -> None:
    from types import SimpleNamespace
    from simple_ai_trading import microstructure_capture_cli as command
    from simple_ai_trading import microstructure_data

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(
            symbol="ETHUSDT", symbols=("ETHUSDT", "BTCUSDT"), quote_asset="USDT"
        )
    )

    def capture(symbols, **kwargs):
        assert symbols == ("ETHUSDT", "BTCUSDT")
        assert kwargs["convert"] is False
        payload = {
            "capture_id": "fixture",
            "provider": "binance",
            "market_type": "futures",
            "status": "fail",
            "started_at_ms": 1,
            "completed_at_ms": 2,
            "manifest_path": str(tmp_path / "manifest.json"),
            "evidence": [],
        }
        return SimpleNamespace(
            status="fail",
            manifest_path=payload["manifest_path"],
            asdict=lambda: dict(payload),
        )

    monkeypatch.setattr(
        microstructure_data, "capture_binance_futures_microstructure", capture
    )
    db = tmp_path / "catalog.sqlite"
    assert (
        command.command_microstructure_capture(
            argparse.Namespace(
                symbols=None,
                seconds=1,
                timeout=2,
                convert=False,
                json=True,
                output_root=str(tmp_path / "captures"),
                db=str(db),
            )
        )
        == 2
    )
    assert db.is_file()
    assert json.loads(capsys.readouterr().out)["catalog_changes"] == 1


def test_legacy_audit_rejects_mixed_invalid_candle_input(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "candles.json"
    path.write_text(
        '[{"open_time":0,"close_time":59999,"open":100,"high":101,"low":99,"close":100,"volume":1},null]',
        encoding="utf-8",
    )
    assert (
        cli.command_audit(
            argparse.Namespace(input=str(path), model=str(tmp_path / "missing.json"))
        )
        == 2
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Invalid candle rows" in captured.err
