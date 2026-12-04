from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from simple_ai_trading import position_transactions
from simple_ai_trading.api import Candle
from simple_ai_trading.market_store import MarketDataStore
from simple_ai_trading.model import TrainedModel, load_model, serialize_model
from simple_ai_trading import model_lab
from simple_ai_trading.data_coverage import describe_candle_coverage
from simple_ai_trading.model_lab import run_model_lab
from simple_ai_trading.positions import ClosedTrade, PositionsStore
from simple_ai_trading.training_suite import TrainingSuiteRejected
from simple_ai_trading.terminal_holdout_ledger import terminal_result_fingerprint
from simple_ai_trading.types import RuntimeConfig, StrategyConfig


class _Client:
    market_type = "spot"

    def get_exchange_info(self):
        return {
            "symbols": [
                {"symbol": "BTCUSDC", "status": "TRADING"},
                {"symbol": "ETHUSDC", "status": "TRADING"},
                {"symbol": "LOWUSDC", "status": "TRADING"},
            ]
        }

    def get_all_tickers_24h(self):
        return [
            {"symbol": "BTCUSDC", "quoteVolume": "1000000", "count": "10000"},
            {"symbol": "ETHUSDC", "quoteVolume": "900000", "count": "9000"},
            {"symbol": "LOWUSDC", "quoteVolume": "1", "count": "1"},
        ]

    def get_all_book_tickers(self):
        return [
            {"symbol": "BTCUSDC", "bidPrice": "99.99", "askPrice": "100.01"},
            {"symbol": "ETHUSDC", "bidPrice": "49.99", "askPrice": "50.01"},
            {"symbol": "LOWUSDC", "bidPrice": "1", "askPrice": "2"},
        ]

    def get_klines(self, symbol: str, interval: str, *, limit: int = 500):
        rows: list[Candle] = []
        for index in range(limit):
            if symbol == "BTCUSDC":
                close = 100.0 + index * 0.01
            else:
                close = 50.0 + index * 0.006 + (((index * 7) % 17) - 8) * 0.002
            rows.append(
                Candle(
                    open_time=index * 60_000,
                    open=close * 0.999,
                    high=close * 1.002,
                    low=close * 0.998,
                    close=close,
                    volume=10.0,
                    close_time=index * 60_000 + 59_000,
                )
            )
        return rows


class _ThreeLiquidClient(_Client):
    def get_exchange_info(self):
        return {
            "symbols": [
                {"symbol": "BTCUSDC", "status": "TRADING"},
                {"symbol": "ETHUSDC", "status": "TRADING"},
                {"symbol": "SOLUSDC", "status": "TRADING"},
            ]
        }

    def get_all_tickers_24h(self):
        return [
            {"symbol": "BTCUSDC", "quoteVolume": "1000000", "count": "10000"},
            {"symbol": "ETHUSDC", "quoteVolume": "900000", "count": "9000"},
            {"symbol": "SOLUSDC", "quoteVolume": "800000", "count": "8000"},
        ]

    def get_all_book_tickers(self):
        return [
            {"symbol": "BTCUSDC", "bidPrice": "99.99", "askPrice": "100.01"},
            {"symbol": "ETHUSDC", "bidPrice": "99.99", "askPrice": "100.01"},
            {"symbol": "SOLUSDC", "bidPrice": "99.99", "askPrice": "100.01"},
        ]


class _PagedHistoryClient(_Client):
    def __init__(self, *, overlap: bool = False, open_latest: bool = False) -> None:
        self.kline_calls: list[int | None] = []
        self.overlap = overlap
        self.open_latest = open_latest

    def get_klines(self, symbol: str, interval: str, *, limit: int = 500, end_time: int | None = None):
        self.kline_calls.append(end_time)
        if end_time is None:
            indexes = [2, 3]
        elif self.overlap:
            indexes = [1, 2] if end_time == 119_999 else [0]
        elif self.open_latest:
            indexes = [1]
        else:
            indexes = [0, 1]
        return [
            Candle(
                open_time=index * 60_000,
                open=100.0,
                high=105.0,
                low=99.0,
                close=100.0 + index,
                volume=10.0,
                close_time=999_999
                if self.open_latest and index == 3
                else index * 60_000 + 59_000,
                quote_volume=(
                    float("nan")
                    if self.overlap and end_time is not None and index == 2
                    else 1000.0
                ),
            )
            for index in indexes[:limit]
        ]


class _NoKlinesClient(_Client):
    def get_klines(self, *_args, **_kwargs):
        raise AssertionError("model-lab should use SQLite market data")


class _Stress:
    def __init__(self, accepted: bool) -> None:
        self.accepted = accepted
        self.objective_count = 1
        self.accepted_objectives = 1 if self.accepted else 0
        self.scenario_count = 4
        self.worst_realized_pnl = 10.0 if self.accepted else -5.0
        self.worst_max_drawdown = 0.01 if self.accepted else 0.20

    def asdict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "objective_count": self.objective_count,
            "accepted_objectives": self.accepted_objectives,
            "scenario_count": self.scenario_count,
            "worst_realized_pnl": self.worst_realized_pnl,
            "worst_max_drawdown": self.worst_max_drawdown,
        }


class _Robustness:
    def __init__(self, accepted: bool) -> None:
        self.accepted = accepted
        self.window_count = 4
        self.accepted_windows = 4 if self.accepted else 2
        self.accepted_window_rate = 1.0 if self.accepted else 0.5
        self.worst_realized_pnl = 8.0 if self.accepted else -3.0
        self.worst_max_drawdown = 0.02 if self.accepted else 0.18
        self.statistical_edge_accepted = accepted
        self.worst_sign_test_p_value = 0.125 if self.accepted else 0.6875
        self.worst_bootstrap_lower_mean_return = 0.003 if self.accepted else -0.006

    def asdict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "window_count": self.window_count,
            "accepted_windows": self.accepted_windows,
            "accepted_window_rate": self.accepted_window_rate,
            "worst_realized_pnl": self.worst_realized_pnl,
            "worst_max_drawdown": self.worst_max_drawdown,
            "statistical_edge_accepted": self.statistical_edge_accepted,
            "worst_sign_test_p_value": self.worst_sign_test_p_value,
            "worst_bootstrap_lower_mean_return": self.worst_bootstrap_lower_mean_return,
            "regime_summary": {
                "window_count": 4,
                "dominant_regime": "trend_up",
                "accepted_regime_count": 1 if self.accepted else 0,
                "concentration_warning": True,
                "by_regime": {"trend_up": {"windows": 4, "accepted_windows": 4 if self.accepted else 2}},
            },
        }


class _WeakAcceptedStress(_Stress):
    def __init__(self) -> None:
        super().__init__(True)
        self.worst_realized_pnl = -1.0


class _WeakAcceptedRobustness(_Robustness):
    def __init__(self) -> None:
        super().__init__(True)
        self.worst_realized_pnl = -0.5


class _ObjectiveReport:
    def __init__(self, *, accepted: bool = True) -> None:
        self.accepted = accepted
        self.scenario_count = 2
        self.accepted_objectives = 1 if accepted else 0
        self.worst_realized_pnl = 4.0 if accepted else -2.0
        self.worst_max_drawdown = 0.02 if accepted else 0.12
        self.window_count = 3
        self.accepted_windows = 3 if accepted else 1
        self.accepted_window_rate = 1.0 if accepted else 1 / 3
        self.statistical_edge_accepted = accepted

    def asdict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "objectives": [
                {"objective": "regular", "accepted": self.accepted, "worst_realized_pnl": self.worst_realized_pnl}
            ],
        }


def _selection_risk(*, passed: bool = True) -> dict[str, object]:
    payload: dict[str, object] = {
        "objective": "regular",
        "passed": bool(passed),
        "reason": None if passed else "selection_risk_deflated_score<=0",
        "reasons": [] if passed else ["selection_risk_deflated_score<=0"],
        "effective_trials": 24 if passed else 900,
        "finite_candidate_scores": 12,
        "selected_score": 0.12,
        "trial_penalty": 0.01 if passed else 0.14,
        "deflated_score": 0.11 if passed else -0.02,
        "terminal_holdout": {
            "schema_version": "terminal-holdout-v1",
            "passed": bool(passed),
            "reason": None if passed else "terminal_holdout_failed",
            "evaluation_count": 1,
            "rows": 100,
            "start_timestamp": 1_000,
            "end_timestamp": 2_000,
            "score": 0.10 if passed else None,
            "dataset_fingerprint": "a" * 64,
            "reservation": {
                "schema_version": "terminal-holdout-reservation-v1",
                "reservation_id": "1" * 64,
                "ledger_id": "2" * 64,
                "symbol": "BTCUSDC",
                "market_type": "spot",
                "objective": "regular",
                "first_timestamp": 1_000,
                "last_timestamp": 2_000,
                "rows": 100,
                "dataset_fingerprint": "a" * 64,
                "model_fingerprint": "b" * 64,
                "result_fingerprint": "c" * 64,
                "status": "complete",
                "result_status": "accepted" if passed else "rejected",
                "error": "",
                "reserved_at_ms": 1_000,
                "completed_at_ms": 2_000,
            },
            "result": {
                "accepted": bool(passed),
                "realized_pnl": 10.0 if passed else -10.0,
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


def _walk_forward_gate(*, passed: bool = True) -> dict[str, object]:
    return {
        "passed": bool(passed),
        "reason": None if passed else "purged_walk_forward_fold_failed",
        "fold_count": 3,
        "accepted_folds": 3 if passed else 2,
        "worst_score": 0.08 if passed else float("-inf"),
        "worst_realized_pnl": 1.2 if passed else -1.0,
        "worst_max_drawdown": 0.025,
    }


def test_model_lab_execution_stamp_helper_handles_edges(tmp_path: Path) -> None:
    assert model_lab._objective_report({"objectives": [{"objective": "regular", "accepted": True}]}, "regular") == {
        "objective": "regular",
        "accepted": True,
    }
    assert model_lab._objective_report({"objectives": [{"objective": "regular"}]}, "aggressive") is None

    valid_path = tmp_path / "model_regular.json"
    serialize_model(
        TrainedModel(
            weights=[0.0],
            bias=0.0,
            feature_dim=1,
            epochs=1,
            feature_means=[0.0],
            feature_stds=[1.0],
        ),
        valid_path,
    )
    invalid_path = tmp_path / "bad.json"
    invalid_path.write_text("{}", encoding="utf-8")
    suite = SimpleNamespace(
        outcomes=[
            SimpleNamespace(objective="", model_path=valid_path),
            SimpleNamespace(objective="regular", model_path=tmp_path / "missing.json"),
            SimpleNamespace(objective="regular", model_path=invalid_path),
            SimpleNamespace(objective="regular", model_path=valid_path, walk_forward_gate=_walk_forward_gate()),
        ]
    )
    liquidity = model_lab.MarketEligibility("BTCUSDC", True, "TRADING", 1_000_000.0, 10_000, 2.0, 0.95, ())
    candles = [
        Candle(
            open_time=index * 60_000,
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=10.0,
            close_time=index * 60_000 + 59_000,
        )
        for index in range(5)
    ]
    data_coverage = describe_candle_coverage(
        symbol="BTCUSDC",
        market_type="spot",
        interval="1m",
        available_candles=candles,
        used_candles=candles,
        rows_used=5,
        source_scope="binance_full_history",
    )

    model_lab._stamp_model_execution_validation(
        suite,
        symbol="BTCUSDC",
        market_type="spot",
        interval="1m",
        liquidity=liquidity,
        stress_profile=object(),
        stress_report=_ObjectiveReport(accepted=True),
        stress_report_path=tmp_path / "stress.json",
        robustness_report=_ObjectiveReport(accepted=True),
        robustness_report_path=tmp_path / "robustness.json",
        portfolio_report=SimpleNamespace(
            accepted=True,
            reason=None,
            accepted_symbols=["BTCUSDC"],
            effective_symbol_count=1.0,
            correlation_adjusted_effective_symbol_count=1.0,
            portfolio_cvar_95=0.01,
            portfolio_max_drawdown=0.02,
            max_pairwise_correlation=0.0,
            max_cluster_weight=0.5,
        ),
        portfolio_report_path=tmp_path / "portfolio.json",
        data_coverage=data_coverage,
    )

    stamped = load_model(valid_path, expected_feature_dim=1)
    assert stamped.execution_validation["passed"] is True
    assert stamped.execution_validation["symbol_execution_profile"] is None
    assert stamped.execution_validation["stress"]["objective"]["objective"] == "regular"
    assert stamped.execution_validation["portfolio"]["accepted"] is True


def test_run_model_lab_ranks_liquid_symbols_and_writes_report(tmp_path: Path, monkeypatch) -> None:
    def fake_suite(candles, strategy, **kwargs):
        assert candles
        assert kwargs["objectives"] == ("regular",)
        assert kwargs["max_candidates"] == 5
        assert kwargs["symbol"] in {"BTCUSDC", "ETHUSDC"}
        model_path = kwargs["output_dir"] / "model_regular.json"
        serialize_model(
            TrainedModel(
                weights=[0.0],
                bias=0.0,
                feature_dim=1,
                epochs=1,
                feature_means=[0.0],
                feature_stds=[1.0],
                selection_risk=_selection_risk(),
            ),
            model_path,
        )
        return SimpleNamespace(
            outcomes=[SimpleNamespace(
                objective="regular",
                model_path=model_path,
                best_score=0.12,
                hybrid_profile="balanced_neighbors",
                walk_forward_gate=_walk_forward_gate(),
                selection_risk=_selection_risk(),
                hybrid_ablation=[{"removed_expert_kind": "lorentzian_knn", "delta_vs_best": -0.03}],
                feature_ablation=[{"removed_group": "technical_confluence", "delta_vs_selected": -0.04}],
                meta_label_report={"status": "trained", "take_precision": 0.75},
            )],
            total_rows=123,
            objectives_run=["regular"],
            summary_path=kwargs["summary_path"],
        )

    monkeypatch.setattr("simple_ai_trading.model_lab.run_training_suite", fake_suite)
    monkeypatch.setattr("simple_ai_trading.model_lab.validate_suite_under_stress", lambda *_a, **_k: _Stress(True))
    monkeypatch.setattr("simple_ai_trading.model_lab.validate_suite_temporal_robustness", lambda *_a, **_k: _Robustness(True))
    runtime = RuntimeConfig(symbols=("BTCUSDC", "ETHUSDC"), quote_asset="USDC", interval="1m")
    strategy = StrategyConfig(
        min_quote_volume_usdc=1000.0,
        min_trade_count_24h=100,
        max_spread_bps=10.0,
        min_liquidity_score=0.1,
        min_diversified_assets=2,
    )
    report = run_model_lab(
        _Client(),
        runtime,
        strategy,
        objectives=("regular",),
        output_dir=tmp_path,
        starting_cash=1000.0,
        max_symbols=2,
        limit=120,
        compute_backend="cpu",
        max_candidates=5,
    )

    assert report.accepted_symbols == ["BTCUSDC", "ETHUSDC"]
    assert (tmp_path / "model_lab_report.json").exists()
    assert (tmp_path / "BTCUSDC" / "stress_validation.json").exists()
    assert (tmp_path / "BTCUSDC" / "temporal_robustness.json").exists()
    assert (tmp_path / "portfolio_risk.json").exists()
    assert report.portfolio_risk is not None
    assert report.portfolio_risk["accepted"] is True
    assert report.outcomes[0].hybrid_profiles["regular"] == "balanced_neighbors"
    assert report.outcomes[0].selection_risk["regular"]["passed"] is True
    assert report.outcomes[0].hybrid_ablation["regular"][0]["removed_expert_kind"] == "lorentzian_knn"
    assert report.outcomes[0].feature_ablation["regular"][0]["removed_group"] == "technical_confluence"
    assert report.outcomes[0].meta_label_validation["regular"]["status"] == "trained"
    assert report.outcomes[0].stress_validation["accepted"] is True
    assert report.outcomes[0].robustness_validation["accepted"] is True
    assert report.outcomes[0].regime_validation["dominant_regime"] == "trend_up"
    assert report.outcomes[0].data_coverage is not None
    assert report.outcomes[0].data_coverage["symbol"] == "BTCUSDC"
    assert report.outcomes[0].data_coverage["interval"] == "1m"
    assert report.outcomes[0].data_coverage["candles_used"] == 120
    assert "used_duration_years" in report.outcomes[0].data_coverage
    stamped = load_model(tmp_path / "BTCUSDC" / "model_regular.json", expected_feature_dim=1)
    assert stamped.execution_validation["passed"] is True
    assert stamped.execution_validation["symbol"] == "BTCUSDC"
    assert stamped.execution_validation["stress"]["accepted"] is True
    assert stamped.execution_validation["temporal_robustness"]["accepted"] is True


@pytest.mark.parametrize("mode", ["full", "overlap", "recent"])
def test_run_model_lab_pages_only_closed_history(
    tmp_path: Path, monkeypatch, mode: str
) -> None:
    from simple_ai_trading import market_data

    training_opens = []

    def fake_suite(candles, strategy, **kwargs):
        training_opens.extend(candle.open_time for candle in candles)
        return SimpleNamespace(
            outcomes=[SimpleNamespace(
                objective="regular",
                best_score=0.12,
                hybrid_profile="base_only",
                walk_forward_gate=_walk_forward_gate(),
            )],
            total_rows=len(candles),
            objectives_run=["regular"],
            summary_path=kwargs["summary_path"],
        )

    full_history = mode != "recent"
    client = _PagedHistoryClient(
        overlap=mode == "overlap", open_latest=not full_history
    )
    monkeypatch.setattr(market_data.time, "time", lambda: 240.0)
    monkeypatch.setattr("simple_ai_trading.model_lab.run_training_suite", fake_suite)
    monkeypatch.setattr("simple_ai_trading.model_lab.validate_suite_under_stress", lambda *_a, **_k: _Stress(True))
    monkeypatch.setattr("simple_ai_trading.model_lab.validate_suite_temporal_robustness", lambda *_a, **_k: _Robustness(True))

    report = run_model_lab(
        client,
        RuntimeConfig(symbols=("BTCUSDC",), quote_asset="USDC", interval="1m"),
        StrategyConfig(
            min_quote_volume_usdc=1000.0,
            min_trade_count_24h=100,
            max_spread_bps=10.0,
            min_liquidity_score=0.1,
            min_diversified_assets=1,
        ),
        objectives=("regular",),
        output_dir=tmp_path,
        starting_cash=1000.0,
        max_symbols=1,
        limit=2,
        compute_backend="cpu",
        full_history=full_history,
    )

    expected_requests = (
        [None, 119_999, 59_999] if mode == "overlap" else [None, 119_999]
    )
    assert client.kline_calls == expected_requests
    expected_opens = (
        [0, 60_000, 120_000, 180_000] if full_history else [60_000, 120_000]
    )
    assert training_opens == expected_opens
    assert report.outcomes[0].data_coverage is not None
    expected_scope = "binance_full_history" if full_history else "binance_recent_limit"
    assert report.outcomes[0].data_coverage["source_scope"] == expected_scope
    assert report.outcomes[0].data_coverage["candles_used"] == len(expected_opens)
    assert (
        report.outcomes[0].data_coverage["full_available_history_used"] is full_history
    )


@pytest.mark.parametrize(
    ("market_type", "exchange_limit"), [("spot", 1000), ("futures", 1500)]
)
def test_model_lab_caps_large_recent_page_requests(
    market_type: str, exchange_limit: int
) -> None:
    calls = []

    def get_klines(_symbol, _interval, *, limit):
        calls.append(limit)
        return []

    client = SimpleNamespace(market_type=market_type, get_klines=get_klines)
    assert model_lab._candles_for_symbol(client, "BTCUSDC", "1m", 2000) == []
    assert calls == [exchange_limit]


def test_run_model_lab_can_train_from_sqlite_second_level_data(tmp_path: Path, monkeypatch) -> None:
    seen: dict[str, object] = {}

    def fake_suite(candles, strategy, **kwargs):
        seen["candles"] = len(candles)
        seen["first_open_time"] = int(candles[0].open_time)
        seen["interval_ms"] = int(candles[1].open_time) - int(candles[0].open_time)
        return SimpleNamespace(
            outcomes=[SimpleNamespace(
                objective="regular",
                best_score=0.12,
                hybrid_profile="base_only",
                walk_forward_gate=_walk_forward_gate(),
            )],
            total_rows=len(candles) - 1,
            objectives_run=["regular"],
            summary_path=kwargs["summary_path"],
        )

    db_path = tmp_path / "market.sqlite"
    with MarketDataStore(db_path) as store:
        store.upsert_candles(
            "BTCUSDC",
            "spot",
            "1s",
            [
                Candle(
                    open_time=index * 1000,
                    open=100.0 + index * 0.01,
                    high=101.0 + index * 0.01,
                    low=99.0 + index * 0.01,
                    close=100.0 + index * 0.01,
                    volume=10.0,
                    close_time=index * 1000 + 999,
                )
                for index in range(120)
            ],
            source="binance_public_archive",
        )

    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("PRAGMA journal_mode=DELETE")
    original = db_path.read_bytes()
    monkeypatch.setattr("simple_ai_trading.model_lab.run_training_suite", fake_suite)
    monkeypatch.setattr("simple_ai_trading.model_lab.validate_suite_under_stress", lambda *_a, **_k: _Stress(True))
    monkeypatch.setattr("simple_ai_trading.model_lab.validate_suite_temporal_robustness", lambda *_a, **_k: _Robustness(True))

    report = run_model_lab(
        _NoKlinesClient(),
        RuntimeConfig(symbols=("BTCUSDC",), quote_asset="USDC", interval="1s"),
        StrategyConfig(
            min_quote_volume_usdc=1000.0,
            min_trade_count_24h=100,
            max_spread_bps=10.0,
            min_liquidity_score=0.1,
            min_diversified_assets=1,
        ),
        objectives=("regular",),
        output_dir=tmp_path / "lab",
        starting_cash=1000.0,
        max_symbols=1,
        limit=2,
        compute_backend="cpu",
        market_db_path=db_path,
        require_db_data=True,
    )

    assert seen == {"candles": 120, "first_open_time": 0, "interval_ms": 1000}
    assert report.data_source == "sqlite_market_data"
    assert report.market_db_path == str(db_path)
    assert report.require_db_data is True
    assert report.outcomes[0].data_coverage is not None
    assert report.outcomes[0].data_coverage["source_scope"] == "sqlite_market_data"
    assert report.outcomes[0].data_coverage["interval"] == "1s"
    assert report.outcomes[0].data_coverage["candles_used"] == 120
    assert db_path.read_bytes() == original


@pytest.mark.parametrize("damaged", [False, True])
def test_model_lab_db_loader_diagnoses_absent_or_unreadable_storage(
    tmp_path: Path,
    damaged: bool,
) -> None:
    db_path = tmp_path / "market.sqlite"
    if damaged:
        db_path.write_bytes(b"invalid SQLite data")
    expected = "unreadable" if damaged else "not found"
    with pytest.raises(ValueError, match=expected):
        model_lab._candles_for_symbol_from_db(
            "BTCUSDC",
            market_type="spot",
            interval="1m",
            db_path=db_path,
        )
    assert db_path.exists() is damaged
    if damaged:
        assert db_path.read_bytes() == b"invalid SQLite data"


def test_run_model_lab_preserves_rejected_training_row_count(tmp_path: Path, monkeypatch) -> None:
    def rejected_suite(candles, strategy, **kwargs):
        assert candles
        raise TrainingSuiteRejected(
            "all candidates rejected",
            row_count=77,
            diagnostics={"top_candidates": [{"validation_score": None, "full_sample_score": None}]},
        )

    monkeypatch.setattr("simple_ai_trading.model_lab.run_training_suite", rejected_suite)
    runtime = RuntimeConfig(symbols=("BTCUSDC",), quote_asset="USDC", interval="1m")
    strategy = StrategyConfig(
        min_quote_volume_usdc=1000.0,
        min_trade_count_24h=100,
        max_spread_bps=10.0,
        min_liquidity_score=0.1,
        min_diversified_assets=1,
    )

    report = run_model_lab(
        _Client(),
        runtime,
        strategy,
        objectives=("regular",),
        output_dir=tmp_path,
        starting_cash=1000.0,
        max_symbols=1,
        limit=120,
        compute_backend="cpu",
    )

    assert report.outcomes[0].accepted is False
    assert report.outcomes[0].rows == 77
    assert report.outcomes[0].error == "all candidates rejected"
    assert report.outcomes[0].diagnostics == {"top_candidates": [{"validation_score": None, "full_sample_score": None}]}


def test_run_model_lab_rejects_positive_suite_when_stress_fails(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_suite(candles, strategy, **kwargs):
        return SimpleNamespace(
            outcomes=[
                SimpleNamespace(
                    objective="regular",
                    best_score=0.12,
                    hybrid_profile="base_only",
                    walk_forward_gate=_walk_forward_gate(),
                    selection_risk=_selection_risk(),
                )
            ],
            total_rows=123,
            objectives_run=["regular"],
            summary_path=kwargs["summary_path"],
        )

    monkeypatch.setattr("simple_ai_trading.model_lab.run_training_suite", fake_suite)
    monkeypatch.setattr(
        "simple_ai_trading.model_lab.validate_suite_under_stress",
        lambda *_a, **_k: _Stress(False),
    )
    monkeypatch.setattr(
        "simple_ai_trading.model_lab.validate_suite_temporal_robustness",
        lambda *_a, **_k: _Robustness(True),
    )
    runtime = RuntimeConfig(symbols=("BTCUSDC",), quote_asset="USDC", interval="1m")
    strategy = StrategyConfig(
        min_quote_volume_usdc=1000.0,
        min_trade_count_24h=100,
        max_spread_bps=10.0,
        min_liquidity_score=0.1,
        min_diversified_assets=1,
    )

    report = run_model_lab(
        _Client(),
        runtime,
        strategy,
        objectives=("regular",),
        output_dir=tmp_path,
        starting_cash=1000.0,
        max_symbols=1,
        limit=120,
        compute_backend="cpu",
    )

    assert report.accepted_symbols == []
    assert report.outcomes[0].accepted is False
    assert report.outcomes[0].error == "stress_validation_failed"


def test_run_model_lab_rejects_positive_suite_when_walk_forward_skipped(tmp_path: Path, monkeypatch) -> None:
    def fake_suite(candles, strategy, **kwargs):
        return SimpleNamespace(
            outcomes=[SimpleNamespace(
                objective="regular",
                best_score=0.12,
                hybrid_profile="base_only",
                walk_forward_gate={
                    "passed": True,
                    "reason": "insufficient_rows_for_purged_walk_forward",
                    "fold_count": 0,
                    "accepted_folds": 0,
                    "worst_score": None,
                    "worst_realized_pnl": None,
                    "worst_max_drawdown": None,
                },
            )],
            total_rows=123,
            objectives_run=["regular"],
            summary_path=kwargs["summary_path"],
        )

    monkeypatch.setattr("simple_ai_trading.model_lab.run_training_suite", fake_suite)
    monkeypatch.setattr("simple_ai_trading.model_lab.validate_suite_under_stress", lambda *_a, **_k: _Stress(True))
    monkeypatch.setattr("simple_ai_trading.model_lab.validate_suite_temporal_robustness", lambda *_a, **_k: _Robustness(True))
    runtime = RuntimeConfig(symbols=("BTCUSDC",), quote_asset="USDC", interval="1m")
    strategy = StrategyConfig(
        min_quote_volume_usdc=1000.0,
        min_trade_count_24h=100,
        max_spread_bps=10.0,
        min_liquidity_score=0.1,
        min_diversified_assets=1,
    )

    report = run_model_lab(
        _Client(),
        runtime,
        strategy,
        objectives=("regular",),
        output_dir=tmp_path,
        starting_cash=1000.0,
        max_symbols=1,
        limit=120,
        compute_backend="cpu",
    )

    assert report.accepted_symbols == []
    assert report.outcomes[0].accepted is False
    assert report.outcomes[0].error == "purged_walk_forward_failed"


def test_run_model_lab_rejects_positive_suite_when_selection_risk_fails(tmp_path: Path, monkeypatch) -> None:
    def fake_suite(candles, strategy, **kwargs):
        return SimpleNamespace(
            outcomes=[SimpleNamespace(
                objective="regular",
                best_score=0.12,
                hybrid_profile="base_only",
                walk_forward_gate=_walk_forward_gate(),
                selection_risk=_selection_risk(passed=False),
            )],
            total_rows=123,
            objectives_run=["regular"],
            summary_path=kwargs["summary_path"],
        )

    monkeypatch.setattr("simple_ai_trading.model_lab.run_training_suite", fake_suite)
    monkeypatch.setattr("simple_ai_trading.model_lab.validate_suite_under_stress", lambda *_a, **_k: _Stress(True))
    monkeypatch.setattr("simple_ai_trading.model_lab.validate_suite_temporal_robustness", lambda *_a, **_k: _Robustness(True))
    runtime = RuntimeConfig(symbols=("BTCUSDC",), quote_asset="USDC", interval="1m")
    strategy = StrategyConfig(
        min_quote_volume_usdc=1000.0,
        min_trade_count_24h=100,
        max_spread_bps=10.0,
        min_liquidity_score=0.1,
        min_diversified_assets=1,
    )

    report = run_model_lab(
        _Client(),
        runtime,
        strategy,
        objectives=("regular",),
        output_dir=tmp_path,
        starting_cash=1000.0,
        max_symbols=1,
        limit=120,
        compute_backend="cpu",
    )

    assert report.accepted_symbols == []
    assert report.outcomes[0].accepted is False
    assert report.outcomes[0].error == "selection_risk_failed"
    assert report.outcomes[0].selection_risk["regular"]["passed"] is False


def test_run_model_lab_rejects_positive_suite_when_temporal_robustness_fails(tmp_path: Path, monkeypatch) -> None:
    def fake_suite(candles, strategy, **kwargs):
        return SimpleNamespace(
            outcomes=[
                SimpleNamespace(
                    objective="regular",
                    best_score=0.12,
                    hybrid_profile="base_only",
                    walk_forward_gate=_walk_forward_gate(),
                    selection_risk=_selection_risk(),
                )
            ],
            total_rows=123,
            objectives_run=["regular"],
            summary_path=kwargs["summary_path"],
        )

    monkeypatch.setattr("simple_ai_trading.model_lab.run_training_suite", fake_suite)
    monkeypatch.setattr(
        "simple_ai_trading.model_lab.validate_suite_under_stress",
        lambda *_a, **_k: _Stress(True),
    )
    monkeypatch.setattr(
        "simple_ai_trading.model_lab.validate_suite_temporal_robustness",
        lambda *_a, **_k: _Robustness(False),
    )
    runtime = RuntimeConfig(symbols=("BTCUSDC",), quote_asset="USDC", interval="1m")
    strategy = StrategyConfig(
        min_quote_volume_usdc=1000.0,
        min_trade_count_24h=100,
        max_spread_bps=10.0,
        min_liquidity_score=0.1,
        min_diversified_assets=1,
    )

    report = run_model_lab(
        _Client(),
        runtime,
        strategy,
        objectives=("regular",),
        output_dir=tmp_path,
        starting_cash=1000.0,
        max_symbols=1,
        limit=120,
        compute_backend="cpu",
    )

    assert report.accepted_symbols == []
    assert report.outcomes[0].accepted is False
    assert report.outcomes[0].error == "temporal_robustness_failed"
    assert report.outcomes[0].robustness_validation["accepted"] is False


def _closed_trade() -> ClosedTrade:
    return ClosedTrade(
        id="winner",
        symbol="BTCUSDC",
        market_type="spot",
        side="LONG",
        qty=1,
        entry_price=100,
        exit_price=110,
        leverage=1,
        opened_at_ms=1,
        closed_at_ms=2,
        realized_pnl=10,
        realized_pnl_pct=0.1,
    )


def test_model_lab_reads_current_closed_trades_without_rewriting_archived_feedback(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    store = PositionsStore()
    win = store.record_close(_closed_trade())
    held = store.learning_feedback_path.read_bytes()
    for index in (3, 4):
        store.record_close(
            replace(
                win,
                id=f"loss-{index}",
                closed_at_ms=index,
                exit_price=90,
                realized_pnl=-10,
                realized_pnl_pct=-0.1,
                reason="auto-stop-loss",
            )
        )
    store.learning_feedback_path.write_bytes(held)
    ledger = store.ledger_path.read_bytes()

    report, source = model_lab._load_model_lab_learning_feedback(None)
    assert source == store.ledger_path
    assert report.closed_trades == 3
    assert report.loss_by_symbol == {"BTCUSDC": 2}
    assert report.promotion_safe is False
    assert report.source_ledger_sha256
    archived, source = model_lab._load_model_lab_learning_feedback(
        store.learning_feedback_path
    )
    assert source == store.learning_feedback_path
    assert archived.closed_trades == 1
    assert store.learning_feedback_path.read_bytes() == held
    assert store.ledger_path.read_bytes() == ledger


def test_model_lab_fails_closed_when_only_nonempty_derived_feedback_survives(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    store = PositionsStore()
    assert model_lab._load_model_lab_learning_feedback(None) == (None, None)
    assert not store.root.exists()

    archived = PositionsStore(tmp_path / "archived")
    archived.record_close(_closed_trade())
    held = archived.learning_feedback_path.read_bytes()
    store.root.mkdir(parents=True)
    store.learning_feedback_path.write_bytes(held)

    with pytest.raises(ValueError, match="closed ledger unavailable"):
        model_lab._load_model_lab_learning_feedback(None)
    assert store.learning_feedback_path.read_bytes() == held
    assert not store.ledger_path.exists()
    assert not store.opening_intents.path.exists()


def test_model_lab_leaves_pending_position_recovery_untouched(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = PositionsStore()
    win = store.record_close(_closed_trade())
    ledger = store.ledger_path.read_bytes()
    feedback = store.learning_feedback_path.read_bytes()

    def interrupt_projection(*_args):
        raise OSError("synthetic projection interruption")

    with monkeypatch.context() as patch:
        patch.setattr(position_transactions, "write_bytes_atomic", interrupt_projection)
        with pytest.raises(ValueError, match="storage is unavailable"):
            store.record_close(replace(win, id="second", closed_at_ms=3))

    with pytest.raises(ValueError, match="pending recovery"):
        model_lab._load_model_lab_learning_feedback(None)
    assert store.ledger_path.read_bytes() == ledger
    assert store.learning_feedback_path.read_bytes() == feedback
    with closing(sqlite3.connect(store.opening_intents.path)) as connection:
        state = connection.execute("SELECT state FROM position_replacement").fetchone()
    assert state == ("PREPARED",)


def test_run_model_lab_blocks_repeated_symbol_losses_without_recovery_evidence(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fake_suite(candles, strategy, **kwargs):
        model_path = kwargs["output_dir"] / "model_regular.json"
        serialize_model(
            TrainedModel(
                weights=[0.0],
                bias=0.0,
                feature_dim=1,
                epochs=1,
                feature_means=[0.0],
                feature_stds=[1.0],
            ),
            model_path,
        )
        return SimpleNamespace(
            outcomes=[
                SimpleNamespace(
                    objective="regular",
                    model_path=model_path,
                    best_score=0.12,
                    hybrid_profile="base_only",
                    walk_forward_gate=_walk_forward_gate(),
                    selection_risk=_selection_risk(),
                )
            ],
            total_rows=123,
            objectives_run=["regular"],
            summary_path=kwargs["summary_path"],
        )

    feedback_path = tmp_path / "learning_feedback.json"
    feedback_path.write_text(
        json.dumps(
            {
                "generated_at_ms": 123,
                "lookback_trades": 100,
                "closed_trades": 4,
                "wins": 1,
                "losses": 3,
                "net_realized_pnl": -7.0,
                "win_rate": 0.25,
                "max_consecutive_losses": 3,
                "worst_trade_pnl": -4.0,
                "recurring_loss_reasons": {"auto-stop-loss": 3},
                "loss_by_symbol": {"BTCUSDC": 3},
                "loss_by_side": {"LONG": 3},
                "recommendations": [
                    "trigger_cooldown_and_replay_recent_loss_streak_before_new_promotion",
                    "review_symbol_specific_edge:BTCUSDC",
                ],
                "promotion_safe": False,
                "notes": [],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("simple_ai_trading.model_lab.run_training_suite", fake_suite)
    monkeypatch.setattr("simple_ai_trading.model_lab.validate_suite_under_stress", lambda *_a, **_k: _WeakAcceptedStress())
    monkeypatch.setattr(
        "simple_ai_trading.model_lab.validate_suite_temporal_robustness",
        lambda *_a, **_k: _WeakAcceptedRobustness(),
    )
    runtime = RuntimeConfig(symbols=("BTCUSDC",), quote_asset="USDC", interval="1m")
    strategy = StrategyConfig(
        min_quote_volume_usdc=1000.0,
        min_trade_count_24h=100,
        max_spread_bps=10.0,
        min_liquidity_score=0.1,
        min_diversified_assets=1,
    )

    report = run_model_lab(
        _Client(),
        runtime,
        strategy,
        objectives=("regular",),
        output_dir=tmp_path,
        starting_cash=1000.0,
        max_symbols=1,
        limit=120,
        compute_backend="cpu",
        learning_feedback_path=feedback_path,
    )

    assert report.accepted_symbols == []
    assert report.learning_feedback is not None
    assert report.learning_feedback["source_path"] == str(feedback_path)
    assert report.outcomes[0].accepted is False
    assert report.outcomes[0].error == "learning_feedback_failed"
    assert report.outcomes[0].learning_feedback is not None
    assert report.outcomes[0].learning_feedback["blocks_promotion"] is True
    assert report.outcomes[0].diagnostics["learning_feedback_symbol_loss_count"] == 3
    stamped = load_model(tmp_path / "BTCUSDC" / "model_regular.json", expected_feature_dim=1)
    assert stamped.execution_validation["passed"] is False
    assert stamped.execution_validation["learning_feedback"]["blocks_promotion"] is True


def test_run_model_lab_rejects_individual_passes_when_portfolio_gate_fails(tmp_path: Path, monkeypatch) -> None:
    def fake_suite(candles, strategy, **kwargs):
        model_path = kwargs["output_dir"] / "model_regular.json"
        serialize_model(
            TrainedModel(
                weights=[0.0],
                bias=0.0,
                feature_dim=1,
                epochs=1,
                feature_means=[0.0],
                feature_stds=[1.0],
                selection_risk=_selection_risk(),
            ),
            model_path,
        )
        return SimpleNamespace(
            outcomes=[
                SimpleNamespace(
                    objective="regular",
                    model_path=model_path,
                    best_score=0.12,
                    hybrid_profile="base_only",
                    walk_forward_gate=_walk_forward_gate(),
                    selection_risk=_selection_risk(),
                )
            ],
            total_rows=len(candles),
            objectives_run=["regular"],
            summary_path=kwargs["summary_path"],
        )

    monkeypatch.setattr("simple_ai_trading.model_lab.run_training_suite", fake_suite)
    monkeypatch.setattr(
        "simple_ai_trading.model_lab.validate_suite_under_stress",
        lambda *_a, **_k: _Stress(True),
    )
    monkeypatch.setattr(
        "simple_ai_trading.model_lab.validate_suite_temporal_robustness",
        lambda *_a, **_k: _Robustness(True),
    )
    runtime = RuntimeConfig(symbols=("BTCUSDC", "ETHUSDC", "SOLUSDC"), quote_asset="USDC", interval="1m")
    strategy = StrategyConfig(
        min_quote_volume_usdc=1000.0,
        min_trade_count_24h=100,
        max_spread_bps=10.0,
        min_liquidity_score=0.1,
        min_diversified_assets=3,
        max_asset_allocation_pct=0.20,
    )

    report = run_model_lab(
        _ThreeLiquidClient(),
        runtime,
        strategy,
        objectives=("regular",),
        output_dir=tmp_path,
        starting_cash=1000.0,
        max_symbols=3,
        limit=120,
        compute_backend="cpu",
    )

    assert report.accepted_symbols == []
    assert report.portfolio_risk is not None
    assert report.portfolio_risk["accepted"] is False
    assert "corr_adjusted_effective_symbols<" in str(report.portfolio_risk["reason"])
    assert report.portfolio_risk["correlation_adjusted_effective_symbol_count"] < 2.25
    assert {outcome.error for outcome in report.outcomes} == {"portfolio_risk_failed"}
    assert all(outcome.diagnostics and "portfolio_risk_reason" in outcome.diagnostics for outcome in report.outcomes)
    stamped = load_model(tmp_path / "BTCUSDC" / "model_regular.json", expected_feature_dim=1)
    assert stamped.execution_validation["passed"] is False
    assert stamped.execution_validation["stress"]["accepted"] is True
    assert stamped.execution_validation["temporal_robustness"]["accepted"] is True
    assert stamped.execution_validation["portfolio"]["accepted"] is False
    assert "corr_adjusted_effective_symbols<" in str(stamped.execution_validation["portfolio"]["reason"])
