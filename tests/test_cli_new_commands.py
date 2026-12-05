"""Coverage tests for the new CLI subcommands added in the UX rework."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from simple_ai_trading import cli
from simple_ai_trading.ai_start_gate import AIStartGateReport
from simple_ai_trading.api import CommissionRates
from simple_ai_trading.binance_execution_scope import (
    BINANCE_FUTURES_TESTNET,
    BinanceExecutionScope,
)
from simple_ai_trading.config import save_runtime
from simple_ai_trading.positions import ClosedTrade, OpenPosition, PositionsStore
from simple_ai_trading.types import RuntimeConfig, StrategyConfig


# --------------------------------------------------------------------------- #
# shell
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    ("python_version", "message"),
    [
        ((3, 13), "requires the microstructure extra"),
        ((3, 14), "Use --no-convert"),
    ],
)
def test_microstructure_capture_reports_compatible_conversion_profile(
    monkeypatch, capsys, python_version, message
):
    def find_spec(name):
        assert name == "hftbacktest"
        return None

    from simple_ai_trading import microstructure_capture_cli

    monkeypatch.setattr(
        microstructure_capture_cli,
        "importlib",
        SimpleNamespace(util=SimpleNamespace(find_spec=find_spec)),
    )
    monkeypatch.setattr(
        microstructure_capture_cli,
        "sys",
        SimpleNamespace(
            version_info=python_version, stderr=microstructure_capture_cli.sys.stderr
        ),
    )
    args = argparse.Namespace(symbols="BTCUSDT", convert=True)

    assert cli.command_microstructure_capture(args) == 2
    assert message in capsys.readouterr().err


def test_command_shell_invokes_run_shell(monkeypatch):
    called = {"argv": None}

    def fake_run(argv):
        called["argv"] = list(argv)
        return 0

    import simple_ai_trading.shell as shell_mod
    monkeypatch.setattr(shell_mod, "run_shell", fake_run)
    assert cli.command_shell(argparse.Namespace()) == 0
    assert called["argv"] == []


# --------------------------------------------------------------------------- #
# objectives
# --------------------------------------------------------------------------- #

def test_command_objectives_lists_three(capsys):
    assert cli.command_objectives(argparse.Namespace()) == 0
    out = capsys.readouterr().out
    assert "conservative" in out
    assert "regular" in out
    assert "aggressive" in out


# --------------------------------------------------------------------------- #
# train-suite
# --------------------------------------------------------------------------- #

def _write_candles(path: Path, count: int = 12) -> None:
    payload = [
        {
            "open_time": i * 60_000,
            "open": 100.0 + i,
            "high": 101.0 + i,
            "low": 99.0 + i,
            "close": 100.5 + i,
            "volume": 1.0,
            "close_time": i * 60_000 + 59_000,
        }
        for i in range(count)
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_command_train_suite_missing_file(tmp_path, capsys):
    args = argparse.Namespace(
        input=str(tmp_path / "missing.json"),
        output_dir=str(tmp_path / "out"),
        starting_cash=1000.0,
        objective=None,
        max_workers=None,
    )
    assert cli.command_train_suite(args) == 2
    err = capsys.readouterr().err
    assert "failed to load candles" in err


def test_command_train_suite_malformed_rows_and_limited_objectives(tmp_path, monkeypatch, capsys):
    input_path = tmp_path / "candles.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "open_time": 0,
                    "open": 1.0,
                    "high": 1.0,
                    "low": 1.0,
                    "close": 1.0,
                    "close_time": 60_000,
                    "trade_count": "9007199254740993",
                },
                {"bad": "entry"},  # skipped
            ]
        ),
        encoding="utf-8",
    )

    class _Fake:
        def __init__(self):
            self.outcomes = []
            self.summary_path = tmp_path / "summary.json"

    def fake_run(
        candles,
        strategy,
        *,
        objectives,
        market_type,
        starting_cash,
        output_dir,
        max_workers,
        compute_backend,
        max_candidates,
        symbol,
    ):
        # assert malformed entries were skipped
        assert len(candles) == 1
        assert candles[0].volume == 0.0
        assert candles[0].trade_count == 9_007_199_254_740_993
        assert objectives == ("regular",)
        assert max_workers == 3
        assert compute_backend == "cpu"
        assert max_candidates == 7
        assert symbol == "BTCUSDC"
        return _Fake()

    monkeypatch.setattr(cli, "run_training_suite", fake_run, raising=False)
    # import path for monkeypatch â€” the function is resolved lazily inside command
    monkeypatch.setattr(
        "simple_ai_trading.training_suite.run_training_suite",
        fake_run,
    )
    args = argparse.Namespace(
        input=str(input_path),
        output_dir=str(tmp_path / "out"),
        starting_cash=1000.0,
        objective=["balanced"],
        max_workers=3,
        compute_backend="cpu",
        batch_size=8192,
        max_candidates=7,
        symbol="BTCUSDC",
    )
    assert cli.command_train_suite(args) == 0
    out = capsys.readouterr().out
    assert "training suite complete" in out


def test_command_train_suite_unknown_objective_is_clean_error(tmp_path, capsys):
    input_path = tmp_path / "candles.json"
    _write_candles(input_path, count=4)
    args = argparse.Namespace(
        input=str(input_path),
        output_dir=str(tmp_path / "out"),
        starting_cash=1000.0,
        objective=["not-real"],
        max_workers=None,
    )
    assert cli.command_train_suite(args) == 2
    err = capsys.readouterr().err
    assert "Unknown objective" in err


def test_command_train_suite_all_objectives(tmp_path, monkeypatch, capsys):
    input_path = tmp_path / "candles.json"
    _write_candles(input_path, count=4)

    class _Outcome:
        def __init__(self, name):
            self.objective = name
            self.best_score = 0.12
            self.model_path = tmp_path / f"{name}.json"
            self.decision_threshold = 0.58
            self.threshold_source = "strategy"
            self.validation_score = 0.13
            self.full_sample_score = 0.11
            self.ensemble_refined = True
            self.ensemble_refinement_candidates = 3
            self.local_refinement_candidates = 10
            self.explored_candidates = 1944
            self.selection_risk = {
                "passed": True,
                "deflated_score": 0.10,
                "trial_penalty": 0.02,
                "effective_trials": 1944,
                "overfit_diagnostics": {
                    "status": "available",
                    "probability_backtest_overfit": 0.0,
                },
            }

    class _Report:
        def __init__(self):
            self.outcomes = [_Outcome("regular")]
            self.summary_path = tmp_path / "summary.json"

    def fake_run(*args, **kwargs):
        assert kwargs["objectives"] == cli.available_objectives() if hasattr(cli, "available_objectives") else True
        return _Report()

    monkeypatch.setattr(
        "simple_ai_trading.training_suite.run_training_suite",
        fake_run,
    )
    args = argparse.Namespace(
        input=str(input_path),
        output_dir=str(tmp_path / "out"),
        starting_cash=1000.0,
        objective=None,
        max_workers=None,
    )
    assert cli.command_train_suite(args) == 0
    out = capsys.readouterr().out
    assert "regular" in out
    assert "ensemble=yes" in out
    assert "local_checks=10" in out
    assert "ensemble_checks=3" in out
    assert "pbo=0.00" in out


def test_command_train_suite_passes_gpu_options(tmp_path, monkeypatch):
    input_path = tmp_path / "candles.json"
    _write_candles(input_path, count=4)
    observed: dict[str, object] = {}

    class _Report:
        outcomes = []
        summary_path = tmp_path / "summary.json"

    def fake_run(*args, **kwargs):
        observed.update(kwargs)
        return _Report()

    monkeypatch.setattr(
        "simple_ai_trading.training_suite.run_training_suite",
        fake_run,
    )
    monkeypatch.setattr(
        cli,
        "_workflow_compute_backend",
        lambda *_args, **_kwargs: ("directml", SimpleNamespace()),
    )
    args = argparse.Namespace(
        input=str(input_path),
        output_dir=str(tmp_path / "out"),
        starting_cash=1000.0,
        objective=None,
        max_workers=None,
        compute_backend="directml",
        batch_size=64,
        symbol="BTCUSDC",
    )
    assert cli.command_train_suite(args) == 0
    assert observed["compute_backend"] == "directml"
    assert observed["batch_size"] == 64
    assert observed["symbol"] == "BTCUSDC"


def test_command_train_suite_uses_saved_compute_backend_without_cli_override(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(compute_backend="directml"))
    input_path = tmp_path / "candles.json"
    _write_candles(input_path, count=4)
    observed: dict[str, object] = {}

    class _Report:
        outcomes = []
        summary_path = tmp_path / "summary.json"

    def fake_run(*args, **kwargs):
        observed.update(kwargs)
        return _Report()

    monkeypatch.setattr(
        "simple_ai_trading.training_suite.run_training_suite",
        fake_run,
    )
    monkeypatch.setattr(
        cli,
        "_workflow_compute_backend",
        lambda *_args, **_kwargs: ("directml", SimpleNamespace()),
    )
    args = argparse.Namespace(
        input=str(input_path),
        output_dir=str(tmp_path / "out"),
        starting_cash=1000.0,
        objective=None,
        max_workers=None,
        compute_backend=None,
        batch_size=8192,
    )
    assert cli.command_train_suite(args) == 0
    assert observed["compute_backend"] == "directml"


# --------------------------------------------------------------------------- #
# model-lab
# --------------------------------------------------------------------------- #

def test_command_model_lab_market_override_is_temporary(monkeypatch, capsys, tmp_path):
    runtime = RuntimeConfig(market_type="spot")
    captured = {}

    def fake_backend(runtime_arg, *_args, **_kwargs):
        captured["backend_market"] = runtime_arg.market_type
        return "directml", object()

    def fake_client(runtime_arg):
        captured["client_market"] = runtime_arg.market_type
        return object()

    def fake_lab(_client, runtime_arg, _strategy, **kwargs):
        captured["lab_market"] = runtime_arg.market_type
        captured["compute_backend"] = kwargs["compute_backend"]
        captured["max_candidates"] = kwargs["max_candidates"]
        return SimpleNamespace(
            accepted_symbols=["BTCUSDC"],
            outcomes=[
                SimpleNamespace(
                    accepted=True,
                    symbol="BTCUSDC",
                    rows=100,
                    objective_scores={"regular": 0.12},
                    hybrid_profiles={},
                    stress_validation=None,
                    error=None,
                )
            ],
            market_type=runtime_arg.market_type,
            report_path=str(tmp_path / "report.json"),
            portfolio_risk={
                "accepted": True,
                "deployed_weight": 0.4,
                "effective_symbol_count": 2.0,
                "correlation_adjusted_effective_symbol_count": 1.8,
                "portfolio_cvar_95": 0.001,
                "max_pairwise_correlation": 0.25,
                "reason": None,
            },
        )

    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(cli, "_workflow_compute_backend", fake_backend)
    monkeypatch.setattr(cli, "_build_client", fake_client)
    monkeypatch.setattr("simple_ai_trading.model_lab.run_model_lab", fake_lab)

    args = argparse.Namespace(
        output_dir=str(tmp_path),
        starting_cash=1000.0,
        objective=["regular"],
        max_symbols=1,
        max_scan=10,
        limit=100,
        market="futures",
        compute_backend=None,
        batch_size=8192,
        score_batch_size=None,
        max_candidates=4,
    )

    assert cli.command_model_lab(args) == 0
    assert captured == {
        "backend_market": "futures",
        "client_market": "futures",
        "lab_market": "futures",
        "compute_backend": "directml",
        "max_candidates": 4,
    }
    assert runtime.market_type == "spot"
    out = capsys.readouterr().out
    assert "market=futures" in out
    assert "portfolio risk: pass" in out


# --------------------------------------------------------------------------- #
# reconcile
# --------------------------------------------------------------------------- #

def test_command_reconcile_requires_credentials(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "load_runtime", lambda: RuntimeConfig(testnet=True, api_key="", api_secret=""))

    assert cli.command_reconcile(argparse.Namespace(json=False, output="data/autonomous/reconciliation.json", quantity_tolerance=1e-8)) == 2
    assert "requires Binance API key and secret" in capsys.readouterr().err


def test_command_reconcile_writes_ok_report(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    closed = []

    class _Client:
        session = SimpleNamespace(close=lambda: closed.append(True))

        def get_account(self):
            return {"positions": [{"symbol": "BTCUSDC", "positionAmt": "0", "entryPrice": "0"}]}

    monkeypatch.setattr(
        cli,
        "load_runtime",
        lambda: RuntimeConfig(testnet=True, market_type="futures", api_key="k", api_secret="s"),
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _Client())

    assert cli.command_reconcile(argparse.Namespace(json=False, output="data/autonomous/reconciliation.json", quantity_tolerance=1e-8)) == 0
    out = capsys.readouterr().out
    assert "reconcile: ok" in out
    assert (tmp_path / "data" / "autonomous" / "reconciliation.json").exists()
    assert closed == [True]


def test_command_reconcile_requires_existing_selected_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_profile = tmp_path / "missing profile"
    output = tmp_path / "reconciliation.json"
    monkeypatch.setattr(
        cli, "load_runtime", lambda: pytest.fail("profile check must run first")
    )
    args = argparse.Namespace(data_dir=missing_profile, json=True, output=output)

    assert cli.command_reconcile(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "No autonomous state in the selected profile" in captured.err
    assert str(missing_profile) in captured.err
    assert not output.exists()


@pytest.mark.parametrize("legacy", [False, True])
def test_reconciliation_reports_configuration_failure_before_observation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    legacy: bool,
) -> None:
    from simple_ai_trading import reconciliation_cli

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "existing.json"
    path.write_bytes(b"retained report")
    args = argparse.Namespace(
        data_dir=None, quantity_tolerance=1e-8, output=str(path), json=True
    )

    def invalid_runtime():
        raise ValueError("synthetic reconciliation profile failure")

    def unexpected_client(*_args, **_kwargs):
        raise AssertionError("invalid configuration opened an account client")

    if legacy:
        monkeypatch.setattr(cli, "load_runtime", invalid_runtime)
        monkeypatch.setattr(cli, "_build_client", unexpected_client)
        status = cli.command_reconcile(args)
    else:
        from simple_ai_trading.entrypoint import main

        monkeypatch.setattr(reconciliation_cli, "load_runtime", invalid_runtime)
        monkeypatch.setattr(
            reconciliation_cli, "build_runtime_client", unexpected_client
        )
        status = main(["reconcile", "--output", str(path), "--json"])

    assert status == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "reconcile failed: synthetic reconciliation profile failure" in result.err
    assert path.read_bytes() == b"retained report"


def test_command_reconcile_preserves_the_previous_report_when_publication_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from simple_ai_trading import storage

    profile = PositionsStore(tmp_path / "profile")
    profile.record_open(
        OpenPosition(
            id="paper-fixture",
            symbol="BTCUSDC",
            market_type="spot",
            side="LONG",
            qty=1,
            entry_price=100,
            leverage=1,
            opened_at_ms=1,
            notional=100,
            dry_run=True,
        )
    )
    position_bytes = profile.open_path.read_bytes()
    target = tmp_path / "reconciliation.json"
    retained = b'{"previous":true}\n'
    target.write_bytes(retained)
    closed = []
    runtime = RuntimeConfig(market_type="spot", api_key="fixture", api_secret="fixture")
    client = SimpleNamespace(
        session=SimpleNamespace(close=lambda: closed.append(True)),
        get_account=lambda: {"balances": []},
    )
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)

    def fail_replace(temporary: Path, destination: Path) -> None:
        assert temporary.is_file()
        assert destination == target
        raise OSError("synthetic replacement failure")

    monkeypatch.setattr(storage, "_replace_with_transient_lock_retries", fail_replace)
    args = argparse.Namespace(
        data_dir=profile.root, json=True, output=target, quantity_tolerance=1e-8
    )

    assert cli.command_reconcile(args) == 2
    described = capsys.readouterr()
    assert described.out == ""
    assert (
        "reconcile failed to publish report: synthetic replacement failure"
        in described.err
    )
    assert closed == [True]
    assert target.read_bytes() == retained
    assert profile.open_path.read_bytes() == position_bytes
    assert not list(tmp_path.glob(".reconciliation.json.*.tmp"))


@pytest.mark.parametrize(
    "name",
    [
        "open_positions.json",
        "ledger.json",
        "state.json",
        "binance_open_intents.sqlite3",
        "binance_open_intents.sqlite3-journal",
        "binance_runtime_control.sqlite3-wal",
    ],
)
@pytest.mark.parametrize("aliased", [False, True])
def test_command_reconcile_rejects_output_aliasing_profile_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    aliased: bool,
) -> None:
    profile = PositionsStore(tmp_path / "profile")
    profile.root.mkdir()
    profile.open_path.write_bytes(b"[]\n")
    destination = profile.root / name
    if name != profile.open_path.name:
        destination.write_bytes(b"retained profile file")
    retained = destination.read_bytes()
    output = destination
    if aliased:
        output = tmp_path / "report.json"
        try:
            output.hardlink_to(destination)
        except OSError as exc:
            pytest.skip(f"hard links unavailable: {exc}")

    reads: list[RuntimeConfig] = []
    runtime = RuntimeConfig(market_type="spot", api_key="fixture", api_secret="fixture")
    client = SimpleNamespace(
        session=SimpleNamespace(close=lambda: None),
        get_account=lambda: {"balances": []},
    )

    def open_client(selected_runtime: RuntimeConfig):
        reads.append(selected_runtime)
        return client

    observed = SimpleNamespace(ok=True, asdict=lambda: {"ok": True})
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_build_client", open_client)
    monkeypatch.setattr(
        "simple_ai_trading.reconciliation.reconcile_account_positions",
        lambda *_args, **_kwargs: observed,
    )
    args = argparse.Namespace(
        data_dir=profile.root, json=True, output=output, quantity_tolerance=1e-8
    )

    assert cli.command_reconcile(args) == 2
    assert reads == []
    assert destination.read_bytes() == output.read_bytes() == retained
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "report path overlaps profile storage" in captured.err


@pytest.mark.parametrize(
    "tolerance",
    [-1.0, float("nan"), float("inf"), True, 10**400],
    ids=["negative", "nan", "infinite", "boolean", "overflow"],
)
def test_command_reconcile_validates_tolerance_before_reading_the_account(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tolerance: object,
) -> None:
    monkeypatch.chdir(tmp_path)
    reads = []
    runtime = RuntimeConfig(market_type="spot", api_key="fixture", api_secret="fixture")
    client = SimpleNamespace(
        session=SimpleNamespace(close=lambda: None),
        get_account=lambda: reads.append("account") or {"balances": []},
    )
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    output = tmp_path / "report.json"
    output.write_bytes(b"retained report")
    args = argparse.Namespace(json=True, output=output, quantity_tolerance=tolerance)

    assert cli.command_reconcile(args) == 2
    assert reads == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "quantity tolerance must be finite and nonnegative" in captured.err
    assert output.read_bytes() == b"retained report"


def test_command_reconcile_preserves_a_prior_report_on_nonfinite_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    closed: list[bool] = []
    runtime = RuntimeConfig(
        market_type="futures", testnet=True, api_key="fixture", api_secret="fixture"
    )
    client = SimpleNamespace(
        session=SimpleNamespace(close=lambda: closed.append(True)),
        get_account=lambda: {"positions": []},
    )
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    outcome = SimpleNamespace(
        ok=False, asdict=lambda: {"ok": False, "notional": float("inf")}
    )
    monkeypatch.setattr(
        "simple_ai_trading.reconciliation.reconcile_account_positions",
        lambda *_args, **_kwargs: outcome,
    )
    output = tmp_path / "reconciliation.json"
    retained = b'{"previous":true}\n'
    output.write_bytes(retained)
    args = argparse.Namespace(json=True, output=output, quantity_tolerance=0.0)

    assert cli.command_reconcile(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "reconcile failed to publish report" in captured.err
    assert closed == [True]
    assert output.read_bytes() == retained
    assert not list(tmp_path.glob(".reconciliation.json.*.tmp"))


def test_command_reconcile_returns_nonzero_on_exchange_mismatch(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)

    class _Client:
        session = SimpleNamespace(close=lambda: None)

        def get_account(self):
            return {"positions": [{"symbol": "BTCUSDC", "positionAmt": "0.25", "entryPrice": "100", "notional": "25"}]}

    monkeypatch.setattr(
        cli,
        "load_runtime",
        lambda: RuntimeConfig(testnet=True, market_type="futures", api_key="k", api_secret="s"),
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _Client())

    assert cli.command_reconcile(argparse.Namespace(json=True, output="data/autonomous/reconciliation.json", quantity_tolerance=1e-8)) == 2
    out = capsys.readouterr().out
    assert '"ok": false' in out
    assert "exchange_exposure_without_local_position" in out


@pytest.mark.parametrize("as_json", [True, False])
def test_command_reconcile_reports_unsupported_spot_quote(
    monkeypatch, capsys, tmp_path, as_json: bool
):
    monkeypatch.chdir(tmp_path)
    closed = []

    class Client:
        session = SimpleNamespace(close=lambda: closed.append(True))

        def get_account(self):
            return {"balances": [{"asset": "BTC", "free": "0.2", "locked": "0.05"}]}

    runtime = RuntimeConfig(
        market_type="spot", quote_asset="EUR", api_key="k", api_secret="s"
    )
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: Client())
    output = tmp_path / "reconciliation.json"
    args = argparse.Namespace(json=as_json, output=output, quantity_tolerance=1e-8)

    assert cli.command_reconcile(args) == 2

    captured = capsys.readouterr()
    visible = json.loads(output.read_text(encoding="utf-8"))
    if as_json:
        assert visible == json.loads(captured.out)
    else:
        assert "reconcile: mismatch market=spot" in captured.out
        assert "spot_reconciliation_quote_unsupported: BTCUSDC" in captured.out
        assert "warning: spot_reconciliation_quote_unsupported" in captured.out
    assert not visible["ok"]
    assert visible["mismatches"][0]["reason"] == "spot_reconciliation_quote_unsupported"
    assert closed == [True]


# --------------------------------------------------------------------------- #
# ai-review
# --------------------------------------------------------------------------- #

def test_command_ai_review_renders_decision(monkeypatch, capsys, tmp_path):
    class _Decision:
        action = "needs_human_review"
        confidence = 0.75
        risk_score = 0.64
        rationale = "Tail risk needs manual review."
        concerns = ["portfolio CVaR is close to policy"]
        required_actions = ["run a longer model-lab window"]

    class _Review:
        status = "review_required"
        approved = False
        decision = _Decision()
        error = None
        output_path = str(tmp_path / "ai_risk_review.json")

        def asdict(self):
            return {"status": self.status, "approved": self.approved}

    observed = {}

    def fake_review(path, runtime, **kwargs):
        observed["path"] = path
        observed["runtime"] = runtime
        observed.update(kwargs)
        return _Review()

    monkeypatch.setattr(cli, "load_runtime", lambda: RuntimeConfig(compute_backend="directml"))
    monkeypatch.setattr("simple_ai_trading.ai_review.run_model_lab_ai_review", fake_review)

    assert cli.command_ai_review(argparse.Namespace(
        report=str(tmp_path / "model_lab_report.json"),
        output=None,
        model="qwen2.5:7b",
        url="http://127.0.0.1:11434",
        timeout=2.0,
        json=False,
    )) == 2
    out = capsys.readouterr().out
    assert "ai-review: status=review_required" in out
    assert "Tail risk needs manual review" in out
    assert observed["model"] == "qwen2.5:7b"


def test_command_ai_review_json_returns_success_for_approved(monkeypatch, capsys, tmp_path):
    class _Decision:
        action = "approve"
        confidence = 0.9
        risk_score = 0.1
        rationale = "Passed."
        concerns = []
        required_actions = []

    class _Review:
        status = "ok"
        approved = True
        decision = _Decision()
        error = None
        output_path = None

        def asdict(self):
            return {"status": self.status, "approved": self.approved}

    monkeypatch.setattr(cli, "load_runtime", lambda: RuntimeConfig(compute_backend="directml"))
    monkeypatch.setattr("simple_ai_trading.ai_review.run_model_lab_ai_review", lambda *_a, **_k: _Review())

    assert cli.command_ai_review(argparse.Namespace(
        report=str(tmp_path / "model_lab_report.json"),
        output=str(tmp_path / "review.json"),
        model=None,
        url="http://127.0.0.1:11434",
        timeout=2.0,
        json=True,
    )) == 0
    assert '"approved": true' in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# backtest-panel
# --------------------------------------------------------------------------- #

def test_command_backtest_panel_invalid_interval(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(
        interval="invalid",
        market=None,
        from_date=None,
        to_date=None,
        input=str(tmp_path / "x.json"),
        model=None,
        objective=None,
        tag="",
        notes="",
        starting_cash=1000.0,
    )
    assert cli.command_backtest_panel(args) == 2
    err = capsys.readouterr().err
    assert "not supported" in err


def test_command_backtest_panel_reports_missing_candle_file(
    tmp_path,
    capsys,
    monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    assert (
        cli.main(
            [
                "backtest-panel",
                "--interval",
                "1m",
                "--market",
                "spot",
                "--compute-backend",
                "cpu",
                "--input",
                "missing.json",
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert "backtest-panel:" in captured.err
    assert "missing.json" in captured.err
    assert "backtest report" not in captured.out
    assert not (tmp_path / "data" / "backtests").exists()


@pytest.mark.parametrize("model_payload", [None, "{}", "[]"])
def test_command_backtest_panel_reports_a_requested_model_fallback(
    tmp_path,
    monkeypatch,
    capsys,
    model_payload,
):
    monkeypatch.chdir(tmp_path)
    candles = tmp_path / "candles.json"
    _write_candles(candles, count=40)
    path = tmp_path / "selected-model.json"
    if model_payload is not None:
        path.write_text(model_payload, encoding="utf-8")

    assert (
        cli.main(
            [
                "backtest-panel",
                "--interval",
                "1m",
                "--market",
                "spot",
                "--compute-backend",
                "cpu",
                "--input",
                "candles.json",
                "--model",
                "selected-model.json",
                "--tag",
                "retained-fallback",
            ]
        )
        == 0
    )

    result = capsys.readouterr()
    assert "model unavailable" in result.err
    assert "selected-model.json" in result.err
    assert "neutral baseline" in result.err
    (report_path,) = (tmp_path / "data" / "backtests").glob("backtest_*.json")
    assert report_path.name in result.out
    report = json.loads(report_path.read_bytes())
    assert report["model_loaded"] is False
    assert report["model_path_resolved"] == "selected-model.json"


def test_command_backtest_panel_reports_incompatible_features(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    _write_candles(tmp_path / "candles.json", count=40)
    count = len(StrategyConfig().enabled_features)
    (tmp_path / "model.json").write_text(
        json.dumps(
            {
                "weights": [0.0] * count,
                "bias": 0.0,
                "feature_dim": count,
                "epochs": 0,
                "feature_version": "v1",
                "feature_signature": "v1",
                "feature_means": [0.0] * count,
                "feature_stds": [1.0] * count,
            }
        ),
        encoding="utf-8",
    )

    assert (
        cli.main(
            [
                "backtest-panel",
                "--interval",
                "1m",
                "--market",
                "spot",
                "--compute-backend",
                "cpu",
                "--input",
                "candles.json",
                "--model",
                "model.json",
            ]
        )
        == 2
    )

    result = capsys.readouterr()
    assert "standard model feature signature" in result.err
    assert "backtest report" not in result.out
    assert not (tmp_path / "data" / "backtests").exists()


def test_command_backtest_panel_success(tmp_path, monkeypatch, capsys):
    input_path = tmp_path / "candles.json"
    _write_candles(input_path, count=10)
    monkeypatch.chdir(tmp_path)

    class _FakeResult:
        closed_trades = 2
        realized_pnl = 1.23
        max_drawdown = 0.05

    class _FakeReport:
        filename = "backtest_ok_spot_1m_20260101000000.json"
        result = _FakeResult()
        objective_score = 0.5

    def fake_run(request, strategy):
        assert request.interval == "1m"
        return _FakeReport()

    monkeypatch.setattr(
        "simple_ai_trading.backtest_panel.run_panel",
        fake_run,
    )
    args = argparse.Namespace(
        interval="1m",
        market="spot",
        from_date="2026-01-01",
        to_date="2026-01-02",
        input=str(input_path),
        model=None,
        objective="regular",
        tag="ok",
        notes="",
        starting_cash=1000.0,
    )
    assert cli.command_backtest_panel(args) == 0
    out = capsys.readouterr().out
    assert "backtest_ok_spot_1m" in out
    assert "objective=regular" in out


def test_command_backtest_panel_success_without_objective(tmp_path, monkeypatch, capsys):
    input_path = tmp_path / "candles.json"
    _write_candles(input_path, count=6)

    class _FakeResult:
        closed_trades = 0
        realized_pnl = 0.0
        max_drawdown = 0.0

    class _FakeReport:
        filename = "backtest_plain_spot_5m_20260101000000.json"
        result = _FakeResult()
        objective_score = None

    monkeypatch.setattr(
        "simple_ai_trading.backtest_panel.run_panel",
        lambda req, strat: _FakeReport(),
    )
    args = argparse.Namespace(
        interval="5m",
        market=None,
        from_date=None,
        to_date=None,
        input=str(input_path),
        model=None,
        objective=None,
        tag="plain",
        notes="",
        starting_cash=1000.0,
    )
    assert cli.command_backtest_panel(args) == 0
    out = capsys.readouterr().out
    assert "backtest_plain" in out


# --------------------------------------------------------------------------- #
# autonomous
# --------------------------------------------------------------------------- #

def _autonomous_control_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path / "data" / "autonomous" / "state.json"


@pytest.mark.parametrize("explicit_scope", [False, True])
def test_command_autonomous_start_stop_status(
    tmp_path, monkeypatch, capsys, explicit_scope
):
    path = _autonomous_control_path(tmp_path, monkeypatch)
    control_args = {}
    if explicit_scope:
        path = tmp_path / "shared profile 100%" / "state.json"
        control_args["data_dir"] = str(path.parent)
    calls = {}

    def fake_decision_fn(**kwargs):
        calls["decision_kwargs"] = kwargs
        def decision_fn(*_args):
            return None

        decision_fn._effective_strategy = StrategyConfig(
            **{**kwargs["strategy"].asdict(), "leverage": 7.0}
        )
        return decision_fn, None, None

    def fake_run_loop(client, runtime, strategy, cfg, *, decision_fn):
        calls["client"] = client
        calls["runtime"] = runtime
        calls["strategy"] = strategy
        calls["cfg"] = cfg
        calls["decision_fn"] = decision_fn
        return type(
            "Result",
            (),
            {
                "exit_reason": "iteration-cap",
                "iterations": 2,
                "opened_trades": 1,
                "closed_trades": 0,
                "skipped_entries": 3,
            },
        )()

    monkeypatch.setattr(cli, "load_runtime", lambda: RuntimeConfig(dry_run=True, testnet=True))
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(cli, "_build_client", lambda runtime: ("client", runtime.symbol))
    monkeypatch.setattr(cli, "_build_autonomous_decision_fn", fake_decision_fn)
    monkeypatch.setattr("simple_ai_trading.autonomous.run_loop", fake_run_loop)
    args = argparse.Namespace(
        action="start",
        objective="balanced",
        model="data/model.json",
        poll_seconds=2.5,
        iterations=2,
        heartbeat_every=3,
        starting_cash=1500.0,
        paper=False,
        live=False,
        **control_args,
    )
    assert cli.command_autonomous(args) == 0
    assert not path.exists()
    assert calls["cfg"].objective == "regular"
    assert calls["cfg"].poll_seconds == 2.5
    assert calls["cfg"].stop_after_iterations == 2
    assert calls["cfg"].heartbeat_every == 3
    assert calls["cfg"].starting_reference_cash == 1500.0
    assert calls["cfg"].dry_run is True
    assert calls["cfg"].positions_root.absolute() == path.parent
    assert calls["cfg"].control_path.absolute() == path
    assert calls["cfg"].heartbeat_path.absolute() == path.parent / "heartbeat.json"
    assert calls["cfg"].log_path.absolute() == path.parent / "autonomous.log"
    assert calls["decision_kwargs"]["model_path"] == Path("data/model.json")
    assert calls["decision_kwargs"]["effective_dry_run"] is True
    assert calls["decision_kwargs"]["strategy"].risk_level == "regular"
    assert calls["decision_kwargs"]["strategy"].leverage == 10.0
    assert calls["strategy"].leverage == 7.0
    assert "autonomous: iteration-cap iterations=2 opened=1 closed=0 skipped=3" in capsys.readouterr().out

    if explicit_scope:
        from simple_ai_trading.autonomous import AutonomousControl, STATE_RUNNING

        AutonomousControl(path).write(STATE_RUNNING, execution="paper")
    args_pause = argparse.Namespace(action="pause", objective="regular", **control_args)
    assert cli.command_autonomous(args_pause) == 0
    assert json.loads(path.read_text())["state"] == "PAUSED"

    args_resume = argparse.Namespace(
        action="resume", objective="regular", **control_args
    )
    assert cli.command_autonomous(args_resume) == 0
    args_stop = argparse.Namespace(action="stop", objective="regular", **control_args)
    assert cli.command_autonomous(args_stop) == 0
    args_status = argparse.Namespace(
        action="status", objective="regular", **control_args
    )
    assert cli.command_autonomous(args_status) == 0
    out = capsys.readouterr().out
    assert "state=STOPPING" in out


def test_cli_targets_the_original_enrolled_profile_from_another_directory(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime
):
    from simple_ai_trading import operator_status_cli
    from simple_ai_trading.autonomous import AutonomousControl, STATE_RUNNING
    from simple_ai_trading.entrypoint import main

    newer = tmp_path / "new version"
    newer.mkdir()
    monkeypatch.chdir(newer)
    monkeypatch.setattr(cli, "load_runtime", lambda: RuntimeConfig(ai_enabled=False))
    monkeypatch.setattr(
        operator_status_cli,
        "load_runtime",
        lambda **_kwargs: RuntimeConfig(ai_enabled=False),
    )
    local = AutonomousControl()
    local.write(STATE_RUNNING, execution="paper")
    local_bytes = local.path.read_bytes()
    store = PositionsStore(tmp_path / "original profile 100%")
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(store, scope)
    original = AutonomousControl(store.root / "state.json")
    original.write(STATE_RUNNING, execution="live")
    selection = ["--data-dir", str(store.root)]

    assert main(["autonomous", "status", *selection]) == 0
    status = capsys.readouterr().out
    assert "state=RUNNING" in status and str(store.root) in status
    original.path.unlink()
    assert main(["autonomous", "status", *selection]) == 0
    status = capsys.readouterr().out
    assert "state=UNAVAILABLE" in status and "Binance runtime state=running" in status
    assert main(["status", "--compact", *selection]) == 0
    compact = capsys.readouterr().out
    assert "bot_state=running" in compact and "execution=live" in compact
    assert not original.path.exists()
    original.write(STATE_RUNNING, execution="live")
    assert main(["autonomous", "pause", *selection]) == 0
    assert authority.control.snapshot().paused
    assert main(["status", "--compact", *selection]) == 0
    assert "bot_state=paused" in capsys.readouterr().out
    assert main(["autonomous", "resume", *selection]) == 0
    assert not authority.control.snapshot().paused
    assert main(["autonomous", "stop", *selection]) == 0
    assert authority.control.snapshot().state == "stop_requested"
    assert main(["status", "--compact", *selection]) == 0
    assert "bot_state=stopping" in capsys.readouterr().out
    assert local.path.read_bytes() == local_bytes
    assert original.state() == "STOPPING"


@pytest.mark.parametrize("path_kind", ["missing", "empty", "blank"])
def test_cli_rejects_an_unobserved_explicit_autonomous_profile(
    tmp_path, monkeypatch, capsys, path_kind
):
    from simple_ai_trading.entrypoint import main

    monkeypatch.chdir(tmp_path)
    target = tmp_path / "wrong profile"
    if path_kind == "empty":
        target.mkdir()
    path = "" if path_kind == "blank" else str(target)
    for action in ("status", "pause", "resume", "stop"):
        assert main(["autonomous", action, "--data-dir", path]) == 2
    for command in (
        ("status", "--compact"),
        ("positions",),
        ("reconcile",),
        ("close", "all"),
        ("live",),
    ):
        assert main([*command, "--data-dir", path]) == 2
    error = capsys.readouterr().err
    assert "must be nonempty" in error or "No autonomous state" in error
    assert not (target / "state.json").exists()
    assert not (tmp_path / "data").exists()


def test_profile_positions_and_reconciliation_share_the_selected_directory(
    tmp_path, monkeypatch, capsys
):
    from simple_ai_trading import reconciliation_cli
    from simple_ai_trading.entrypoint import main

    monkeypatch.chdir(tmp_path)
    selected = PositionsStore(tmp_path / "original profile 100%")
    selected.record_open(
        OpenPosition(
            id="paper-position",
            symbol="ETHUSDC",
            market_type="spot",
            side="LONG",
            qty=1,
            entry_price=20,
            leverage=1,
            opened_at_ms=1,
            notional=20,
            dry_run=True,
        )
    )
    calls = []

    def account():
        calls.append("account")
        return {"balances": []}

    save_runtime(
        RuntimeConfig(
            api_key="fixture-key", api_secret="fixture-secret", market_type="spot"
        )
    )
    client = SimpleNamespace(
        session=SimpleNamespace(close=lambda: calls.append("close")),
        get_account=account,
    )
    def build(runtime):
        assert runtime.market_type == "spot"
        assert runtime.api_key == "fixture-key"
        return client

    monkeypatch.setattr(reconciliation_cli, "build_runtime_client", build)
    selection = ["--data-dir", str(selected.root)]
    assert main(["positions", *selection]) == 0
    assert "paper-position" in capsys.readouterr().out
    assert main(["reconcile", *selection]) == 0
    report = json.loads((selected.root / "reconciliation.json").read_text())
    assert report["local_paper_open_count"] == 1
    assert calls == ["account", "close"]
    assert main(["close", "all", *selection]) == 2
    assert selected.load_open()[0].id == "paper-position"
    assert not (tmp_path / "data").exists()


def test_native_profile_reaches_the_original_session_and_rejects_conflicts(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime
):
    from simple_ai_trading import entrypoint
    from simple_ai_trading import operator_status_cli
    from simple_ai_trading.autonomous import AutonomousControl, STATE_RUNNING

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "load_runtime", lambda: RuntimeConfig(ai_enabled=False))
    monkeypatch.setattr(
        operator_status_cli,
        "load_runtime",
        lambda **_kwargs: RuntimeConfig(ai_enabled=False),
    )
    selected = PositionsStore(tmp_path / "original profile 100%")
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(selected, scope)
    original = AutonomousControl(selected.root / "state.json")
    original.write(STATE_RUNNING, execution="live")
    monkeypatch.setenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", str(selected.root))
    other = tmp_path / "different profile"

    assert entrypoint.main(["status", "--compact"]) == 0
    assert "bot_state=running" in capsys.readouterr().out
    assert entrypoint.main(["autonomous", "stop", "--data-d", str(other)]) == 2
    assert "differs from the native profile" in capsys.readouterr().err
    assert authority.control.snapshot().state == "running"
    assert not other.exists()
    assert (
        entrypoint.main(["autonomous", "stop", "--data-dir", str(selected.root)]) == 0
    )
    assert authority.control.snapshot().state == "stop_requested"
    assert not (tmp_path / "data").exists()


def test_native_profile_supplies_required_scopes_to_recovery_parsers(
    tmp_path, monkeypatch, capsys
):
    from simple_ai_trading import entrypoint

    selected = tmp_path / "original profile 100%"
    monkeypatch.setenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", str(selected))
    parser = entrypoint._parse_args
    scopes = []

    def observe(argv):
        args = parser(argv)

        def inspect(bound):
            scopes.append(
                getattr(bound, "data_dir", getattr(bound, "positions_root", None))
            )
            return 0

        args.func = inspect
        return args

    monkeypatch.setattr(entrypoint, "_parse_args", observe)
    for command in (
        ["recover-open"],
        ["recover-close", "--list-pending"],
        ["capital-policy"],
        ["spot-roundtrip"],
        ["live"],
        ["coordinator"],
    ):
        assert entrypoint.main(command) == 0
    assert scopes == [selected] * 6
    monkeypatch.setenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", "relative")
    assert entrypoint.main(["status", "--compact"]) == 2
    assert "must be absolute" in capsys.readouterr().err


def test_unreadable_autonomous_profile_is_visible(tmp_path, monkeypatch, capsys):
    from simple_ai_trading import autonomous_operator_cli
    from simple_ai_trading.autonomous import AutonomousControl, STATE_RUNNING
    from simple_ai_trading.entrypoint import main

    selected = tmp_path / "unreadable profile"
    option = ["--data-dir", str(selected)]

    def unavailable(*_args, **_kwargs):
        raise PermissionError("profile access denied")

    monkeypatch.setattr(
        autonomous_operator_cli, "binance_control_required", unavailable
    )
    assert main(["autonomous", "stop", *option]) == 2
    assert "Autonomous profile is unreadable" in capsys.readouterr().err
    assert not selected.exists()

    state = AutonomousControl(selected / "state.json")
    state.write(STATE_RUNNING, execution="live")
    before = state.path.read_bytes()
    assert main(["autonomous", "status", *option]) == 2
    assert "Binance runtime status unavailable" in capsys.readouterr().err
    assert main(["status", "--compact", *option]) == 2
    assert "Binance runtime status unavailable" in capsys.readouterr().err
    assert state.path.read_bytes() == before


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (b'{"state":"RUNNING","execution":"live","ts_ms":123}', "RUNNING"),
        (b'{"state":[],"execution":"live","ts_ms":123}', "UNAVAILABLE"),
        (b'{"state":"RUNNING","execution":{},"ts_ms":123}', "UNAVAILABLE"),
        (b'{"state":"RUNNING","note":"\xff"}', "UNAVAILABLE"),
    ],
)
def test_installed_operator_controls_survive_invalid_state_and_missing_model(
    tmp_path, enrolled_binance_runtime, payload, expected
):
    import sys

    from simple_ai_trading import entrypoint
    from tools.cocoindex_agent_search import run_captured_process

    store = PositionsStore(tmp_path / "original profile 100%")
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(store, scope)
    state = store.root / "state.json"
    state.write_bytes(payload)
    before = state.read_bytes()
    script = """
import importlib.abc
import sys

sys.path.insert(0, sys.argv[1])

class UnavailableModel(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'scipy', 'torch'} or fullname in {
            'simple_ai_trading.advanced_model', 'simple_ai_trading.autonomous',
            'simple_ai_trading.cli', 'simple_ai_trading.live_ai_assist',
        }:
            raise ImportError('offline model capability unavailable: ' + fullname)

sys.meta_path.insert(0, UnavailableModel())
from simple_ai_trading.entrypoint import main
raise SystemExit(main(['autonomous', sys.argv[2]]))
"""
    environment = {"SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR": str(store.root)}
    package_root = str(Path(entrypoint.__file__).resolve().parents[1])
    cmd = [sys.executable, "-I", "-c", script, package_root]
    status = run_captured_process(
        [*cmd, "status"], cwd=tmp_path, env=environment, input_text="", timeout=30
    )
    assert status.returncode == 0, status.stderr
    assert f"state={expected}" in status.stdout
    assert "Binance runtime state=running" in status.stdout
    assert state.read_bytes() == before
    stopped = run_captured_process(
        [*cmd, "stop"], cwd=tmp_path, env=environment, input_text="", timeout=30
    )
    assert stopped.returncode == 0, stopped.stderr
    assert "Binance Stop latched at epoch" in stopped.stdout
    assert authority.control.snapshot().state == "stop_requested"
    assert not (tmp_path / "data").exists()


def test_autonomous_start_dispatches_to_the_existing_worker(monkeypatch, tmp_path):
    from simple_ai_trading import entrypoint

    calls = []

    def start(args, *, startup_marker):
        calls.append((args.action, args.data_dir, args.model, startup_marker))
        return 7

    monkeypatch.setattr(cli, "command_autonomous", start)
    model = "model file.json"
    assert (
        entrypoint.main(
            ["autonomous", "start", "--data-dir", str(tmp_path), "--model", model]
        )
        == 7
    )
    assert calls == [
        ("start", str(tmp_path), model, {"state": "STOPPED", "note": "", "ts_ms": 0})
    ]


def test_autonomous_start_rejects_an_empty_explicit_profile(
    monkeypatch, tmp_path, capsys
):
    from simple_ai_trading import entrypoint

    monkeypatch.chdir(tmp_path)
    assert entrypoint.main(["autonomous", "start", "--data-dir", " "]) == 2
    assert "Autonomous data directory must be nonempty" in capsys.readouterr().err
    assert not (tmp_path / "data").exists()


def test_autonomous_stop_latches_before_reporting_an_unreadable_open_ledger(
    tmp_path, enrolled_binance_runtime, capsys
):
    from simple_ai_trading import entrypoint
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_RUNNING

    store = PositionsStore(tmp_path)
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(store, scope)
    AutonomousControl(store.root / "state.json").write(STATE_RUNNING, execution="live")
    damaged = b'{"wrong":"shape"}'
    store.open_path.write_bytes(damaged)

    assert entrypoint.main(["autonomous", "stop", "--data-dir", str(store.root)]) == 2
    assert "close_incomplete ledger_errors=1" in capsys.readouterr().err
    assert authority.control.snapshot().state == "stop_requested"
    assert store.open_path.read_bytes() == damaged


@pytest.mark.parametrize("signed", [False, True], ids=["paper", "enrolled"])
def test_autonomous_stop_reports_a_failed_local_marker_without_losing_durable_stop(
    tmp_path, enrolled_binance_runtime, monkeypatch, capsys, signed
):
    from simple_ai_trading import entrypoint
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_RUNNING

    store = PositionsStore(tmp_path)
    marker = AutonomousControl(store.root / "state.json")
    authority = None
    if signed:
        scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
        authority = enrolled_binance_runtime(store, scope)
    marker.write(STATE_RUNNING, execution="live" if signed else "paper")
    original = marker.path.read_bytes()

    def unavailable(*_args, **_kwargs):
        raise PermissionError("synthetic marker write unavailable")

    monkeypatch.setattr(AutonomousControl, "publish", unavailable)
    args = ["autonomous", "stop", "--data-dir", str(store.root)]

    assert entrypoint.main(args) == (0 if signed else 2)

    output = capsys.readouterr()
    assert marker.path.read_bytes() == original
    if authority is not None:
        assert authority.control.snapshot().state == "stop_requested"
        assert "Binance Stop latched at epoch" in output.out
        assert "Local control state could not be saved" in output.out
    else:
        assert "Stop unavailable" in output.err
        assert "Local control state could not be saved" in output.err
        assert output.out == ""
        assert not store.opening_intents.path.exists()


def test_paper_stop_writes_its_authority_before_reading_positions(
    tmp_path, monkeypatch, capsys
):
    from simple_ai_trading import entrypoint
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_RUNNING

    store = PositionsStore(tmp_path)
    marker = AutonomousControl(store.root / "state.json")
    marker.write(STATE_RUNNING, execution="paper")
    original_read = PositionsStore.load_validated_open

    def observe(selected, *, verify_closed):
        assert marker.state() == "STOPPING"
        assert verify_closed
        return original_read(selected, verify_closed=verify_closed)

    monkeypatch.setattr(PositionsStore, "load_validated_open", observe)

    assert entrypoint.main(["autonomous", "stop", "--data-dir", str(store.root)]) == 0
    assert "STOPPING" in capsys.readouterr().out


@pytest.mark.parametrize("signed", [False, True], ids=["paper", "enrolled"])
@pytest.mark.parametrize("action", ["pause", "resume"])
def test_autonomous_pause_resume_reports_split_authority_after_a_marker_failure(
    tmp_path, enrolled_binance_runtime, monkeypatch, capsys, signed, action
):
    from simple_ai_trading import entrypoint
    from simple_ai_trading.autonomous_control import (
        AutonomousControl,
        STATE_PAUSED,
        STATE_RUNNING,
    )

    store = PositionsStore(tmp_path)
    marker = AutonomousControl(store.root / "state.json")
    authority = None
    if signed:
        scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
        authority = enrolled_binance_runtime(store, scope)
        if action == "resume":
            authority.control.set_paused(True, reason="test")
    marker.write(
        STATE_PAUSED if action == "resume" else STATE_RUNNING,
        execution="live" if signed else "paper",
    )
    original = marker.path.read_bytes()

    def unavailable(*_args, **_kwargs):
        raise PermissionError("synthetic marker write unavailable")

    monkeypatch.setattr(AutonomousControl, "publish", unavailable)

    assert entrypoint.main(["autonomous", action, "--data-dir", str(store.root)]) == 2

    output = capsys.readouterr()
    assert output.out == ""
    assert f"{action} incomplete" in output.err
    assert "Local control state could not be saved" in output.err
    assert marker.path.read_bytes() == original
    if authority is not None:
        assert authority.control.snapshot().paused is (action == "pause")
        assert f"Binance runtime control recorded {action}." in output.err
    else:
        assert "Binance runtime control recorded" not in output.err


def test_paper_stop_reports_when_only_the_final_flat_marker_cannot_be_saved(
    tmp_path, capsys, monkeypatch
):
    from contextlib import closing

    import duckdb
    from simple_ai_trading import entrypoint
    from simple_ai_trading.paper_execution import PaperOrderJournal
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPED

    store = PositionsStore(tmp_path)
    marker = AutonomousControl(store.root / "state.json")
    marker.write(STATE_STOPPED, execution="paper")
    with closing(
        duckdb.connect(str(store.root / "paper_execution.duckdb"))
    ) as connection:
        PaperOrderJournal(connection)
    publish = AutonomousControl.publish

    def reject_flat_state(self, state, **kwargs):
        if state == STATE_STOPPED:
            raise PermissionError("synthetic final state write unavailable")
        return publish(self, state, **kwargs)

    monkeypatch.setattr(AutonomousControl, "publish", reject_flat_state)

    assert entrypoint.main(["autonomous", "stop", "--data-dir", str(store.root)]) == 2

    output = capsys.readouterr()
    assert output.out == ""
    assert "STOPPING" in output.err
    assert "Local control state could not be saved" in output.err
    assert marker.state() == "STOPPING"


def test_stop_reports_when_both_durable_and_legacy_control_are_unavailable(
    tmp_path, monkeypatch, capsys
):
    from simple_ai_trading import entrypoint
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_RUNNING

    store = PositionsStore(tmp_path)
    marker = AutonomousControl(store.root / "state.json")
    marker.write(STATE_RUNNING, execution="live")
    original = marker.path.read_bytes()

    def unavailable(*_args, **_kwargs):
        raise PermissionError("synthetic marker write unavailable")

    monkeypatch.setattr(AutonomousControl, "publish", unavailable)

    assert entrypoint.main(["autonomous", "stop", "--data-dir", str(store.root)]) == 2

    output = capsys.readouterr()
    assert output.out == ""
    assert "Stop unavailable" in output.err
    assert "durable Binance Stop unavailable" in output.err
    assert "Local control state could not be saved" in output.err
    assert marker.path.read_bytes() == original
    assert not store.opening_intents.path.exists()


def test_command_autonomous_stop_signals_single_worker_without_second_order(
    tmp_path,
    monkeypatch,
    capsys,
):
    path = _autonomous_control_path(tmp_path, monkeypatch)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"state": "RUNNING", "note": "worker", "ts_ms": 1}),
        encoding="utf-8",
    )
    store = PositionsStore()
    position = OpenPosition(
        id="owned-live",
        symbol="BTCUSDT",
        market_type="futures",
        side="LONG",
        qty=0.01,
        entry_price=50_000.0,
        leverage=5.0,
        opened_at_ms=1,
        notional=500.0,
        dry_run=False,
        open_client_order_id="sait-o-owned-live",
        open_exchange_order_id="123",
        exchange_status="FILLED",
    )
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    pending = replace(
        position,
        id="pending-live",
        open_client_order_id="sait-o-pending-live",
        open_exchange_order_id="",
        exchange_status="PENDING_OPEN",
    )
    store.opening_intents.prepare(pending, scope=scope)
    store.record_open(position)
    client_calls = {"count": 0}

    def fail_if_client_is_built(_runtime):
        client_calls["count"] += 1
        raise AssertionError("stop controls must not create a competing execution client")

    def fail_on_second_read(_store):
        raise OSError("position ledger became unavailable before the second read")

    monkeypatch.setattr(cli, "_build_client", fail_if_client_is_built)

    with monkeypatch.context() as patch:
        patch.setattr(PositionsStore, "load_open", fail_on_second_read)
        assert cli.command_autonomous(argparse.Namespace(action="stop")) == 0
    assert client_calls["count"] == 0
    assert store.load_open() == [position]
    assert store.opening_intents.pending_position(scope=scope) == pending
    assert json.loads(path.read_text(encoding="utf-8"))["state"] == "STOPPING"
    assert "Stop request recorded" in capsys.readouterr().out


def test_command_autonomous_stop_fails_loudly_without_worker_for_open_position(
    tmp_path,
    monkeypatch,
    capsys,
):
    path = _autonomous_control_path(tmp_path, monkeypatch)
    store = PositionsStore()
    position = OpenPosition(
        id="orphan-paper",
        symbol="BTCUSDT",
        market_type="spot",
        side="LONG",
        qty=0.01,
        entry_price=50_000.0,
        leverage=1.0,
        opened_at_ms=1,
        notional=500.0,
    )
    store.record_open(position)

    assert cli.command_autonomous(argparse.Namespace(action="stop")) == 2
    assert store.load_open() == [position]
    assert json.loads(path.read_text(encoding="utf-8"))["state"] == "STOPPING"
    assert "no active worker acknowledged" in capsys.readouterr().err


def test_command_autonomous_stop_retains_unknown_opening_with_empty_ledger(
    tmp_path, monkeypatch, capsys
):
    path = _autonomous_control_path(tmp_path, monkeypatch)
    store = PositionsStore()
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    pending = OpenPosition(
        id="pending-opening",
        symbol="BTCUSDT",
        market_type="futures",
        side="LONG",
        qty=0.01,
        entry_price=50_000.0,
        leverage=5.0,
        opened_at_ms=1,
        notional=500.0,
        dry_run=False,
        open_client_order_id="sait-o-pending-opening",
        exchange_status="PENDING_OPEN",
    )
    store.opening_intents.prepare(pending, scope=scope)
    journal_bytes = store.opening_intents.path.read_bytes()

    def forbid_venue_access(*_args):
        pytest.fail("legacy Stop must use retained local evidence")

    monkeypatch.setattr(cli, "load_runtime", forbid_venue_access)
    monkeypatch.setattr(cli, "_build_client", forbid_venue_access)
    for _ in range(2):
        assert cli.command_autonomous(argparse.Namespace(action="stop")) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "STOPPING; close_incomplete" in captured.err
        assert "unresolved_opening_intents=1" in captured.err
        assert json.loads(path.read_text(encoding="utf-8"))["state"] == "STOPPING"

    assert store.opening_intents.pending_position(scope=scope) == pending
    assert store.opening_intents.path.read_bytes() == journal_bytes
    assert not store.open_path.exists()


def test_ownerless_stop_cannot_report_flat_when_the_closed_projection_is_unreadable(
    tmp_path, capsys
):
    from simple_ai_trading import entrypoint
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPING

    store = PositionsStore(tmp_path)
    damaged = b'{"incomplete":'
    store.ledger_path.write_bytes(damaged)

    assert entrypoint.main(["autonomous", "stop", "--data-dir", str(store.root)]) == 2

    output = capsys.readouterr()
    assert output.out == ""
    assert "closed_ledger_unavailable" in output.err
    assert AutonomousControl(store.root / "state.json").state() == STATE_STOPPING
    assert store.ledger_path.read_bytes() == damaged
    assert not store.open_path.exists()


def test_command_autonomous_stop_accepts_flat_fresh_store(
    tmp_path, monkeypatch, capsys
):
    path = _autonomous_control_path(tmp_path, monkeypatch)
    assert cli.command_autonomous(argparse.Namespace(action="stop")) == 0
    assert "STOPPED; tracked_positions=0" in capsys.readouterr().out
    assert json.loads(path.read_text(encoding="utf-8"))["state"] == "STOPPED"
    store = PositionsStore()
    assert not store.opening_intents.path.exists()
    assert not store.open_path.exists()


def test_command_autonomous_stop_latches_enrolled_control_without_legacy_state(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime
):
    path = _autonomous_control_path(tmp_path, monkeypatch)
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(PositionsStore(), scope)
    before_epoch = authority.control.snapshot().stop_epoch
    assert not path.exists()

    assert cli.command_autonomous(argparse.Namespace(action="stop")) == 0
    assert json.loads(path.read_text(encoding="utf-8"))["state"] == "STOPPING"
    output = capsys.readouterr().out.splitlines()
    assert "reconciliation pending" in output[0]
    stop_epoch = before_epoch + 1
    assert f"Binance Stop latched at epoch {stop_epoch}." in output

    assert cli.command_autonomous(argparse.Namespace(action="stop")) == 0
    assert authority.control.snapshot().stop_epoch == stop_epoch


@pytest.mark.parametrize(
    "damage", ["missing-marker", "replaced-database", "lost-control"]
)
def test_command_autonomous_stop_rejects_lost_enrolled_control(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime, damage
):
    path = _autonomous_control_path(tmp_path, monkeypatch)
    store = PositionsStore()
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(store, scope)
    control = authority.control
    resources = (
        control.ledger_path,
        control.lock_path,
        control.close_lock_path,
        control.enrollment_path,
    )
    if damage == "missing-marker":
        control.enrollment_path.unlink()
    elif damage == "replaced-database":
        control.ledger_path.replace(tmp_path / "retained-control.sqlite3")
        control.ledger_path.write_bytes(b"synthetic replacement")
    else:
        for resource in resources:
            resource.unlink()
    before = {
        resource: resource.read_bytes() if resource.is_file() else None
        for resource in resources
    }
    journal_bytes = store.opening_intents.path.read_bytes()

    assert cli.command_autonomous(argparse.Namespace(action="stop")) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "durable Binance Stop" in captured.err
    assert str(store.root.absolute()) in captured.err
    assert json.loads(path.read_text(encoding="utf-8"))["state"] == "STOPPING"
    assert {
        resource: resource.read_bytes() if resource.is_file() else None
        for resource in resources
    } == before
    assert store.opening_intents.path.read_bytes() == journal_bytes


def test_command_autonomous_stop_requires_control_for_retained_native_session(
    tmp_path, monkeypatch, capsys
):
    from simple_ai_trading.autonomous import AutonomousControl, STATE_RUNNING
    from simple_ai_trading.binance_runtime_control import BinanceRuntimeControl

    path = _autonomous_control_path(tmp_path, monkeypatch)
    AutonomousControl(path).write(STATE_RUNNING, execution="live")
    controller = BinanceRuntimeControl.for_positions_root(PositionsStore().root)

    assert cli.command_autonomous(argparse.Namespace(action="stop")) == 2
    assert "durable Binance Stop" in capsys.readouterr().err
    assert json.loads(path.read_text(encoding="utf-8"))["state"] == "STOPPING"
    assert not controller.ledger_path.exists()
    assert not controller.enrollment_path.exists()
    assert not controller.lock_path.exists()


@pytest.mark.parametrize("condition", ["stop", "stale", "missing"])
def test_command_autonomous_resume_preserves_unavailable_enrolled_authority(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime, condition
):
    from simple_ai_trading.autonomous import AutonomousControl, STATE_PAUSED
    from simple_ai_trading.binance_runtime_control import BinanceRuntimeControl
    from simple_ai_trading.entrypoint import main

    path = _autonomous_control_path(tmp_path, monkeypatch)
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(PositionsStore(), scope)
    AutonomousControl(path).write(STATE_PAUSED, execution="live")
    authority.control.set_paused(True, reason="operator_pause")
    if condition == "stop":
        assert main(["autonomous", "stop"]) == 0
    elif condition == "stale":
        expired = (
            authority.control.snapshot().heartbeat_at_ms
            + authority.control.maximum_heartbeat_age_ms
            + 1
        )
        monkeypatch.setattr(BinanceRuntimeControl, "_now_ms", lambda _control: expired)
    else:
        authority.control.enrollment_path.unlink()
    previous_state = path.read_bytes()
    previous_control = authority.control.ledger_path.read_bytes()
    capsys.readouterr()

    assert main(["autonomous", "resume"]) == 2
    assert path.read_bytes() == previous_state
    assert authority.control.ledger_path.read_bytes() == previous_control
    output = capsys.readouterr()
    assert output.out == ""
    assert "resume" in output.err
    if condition == "missing":
        assert main(["autonomous", "pause"]) == 2
        assert path.read_bytes() == previous_state
        assert not authority.control.enrollment_path.exists()


def test_paper_pause_resume_with_inactive_enrolled_control(
    tmp_path, monkeypatch, enrolled_binance_runtime
):
    from simple_ai_trading.autonomous import (
        AutonomousControl,
        STATE_PAUSED,
        STATE_RUNNING,
    )
    from simple_ai_trading.entrypoint import main

    path = _autonomous_control_path(tmp_path, monkeypatch)
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(PositionsStore(), scope, start=False)
    paper = AutonomousControl(path)
    paper.write(STATE_RUNNING, execution="paper")
    original = authority.control.snapshot()

    assert main(["autonomous", "pause"]) == 0
    assert paper.state() == STATE_PAUSED
    assert main(["autonomous", "resume"]) == 0
    assert paper.state() == STATE_RUNNING
    assert authority.control.snapshot() == original


def test_command_autonomous_unknown_objective(tmp_path, monkeypatch, capsys):
    _autonomous_control_path(tmp_path, monkeypatch)
    args = argparse.Namespace(action="start", objective="bogus", model="data/model.json")
    assert cli.command_autonomous(args) == 2
    err = capsys.readouterr().err
    assert "Unknown objective" in err


def test_command_autonomous_start_blocks_unsafe_or_uncredentialed_live(tmp_path, monkeypatch, capsys):
    _autonomous_control_path(tmp_path, monkeypatch)
    base_args = argparse.Namespace(
        action="start",
        objective="regular",
        model="data/model.json",
        poll_seconds=1.0,
        iterations=1,
        heartbeat_every=1,
        starting_cash=1000.0,
        paper=False,
        live=True,
    )
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(cli, "load_runtime", lambda: RuntimeConfig(testnet=False, demo=False, dry_run=False))
    assert cli.command_autonomous(base_args) == 2
    assert "requires testnet=true or demo=true" in capsys.readouterr().err

    monkeypatch.setattr(cli, "load_runtime", lambda: RuntimeConfig(testnet=True, dry_run=False))
    assert cli.command_autonomous(base_args) == 2
    assert "Autonomous live mode requires Binance API key" in capsys.readouterr().err

    monkeypatch.setattr(
        cli,
        "load_runtime",
        lambda: RuntimeConfig(testnet=True, dry_run=False, api_key="fake-api-key", api_secret="fake-secret"),
    )
    assert cli.command_autonomous(base_args) == 2
    assert "model" in capsys.readouterr().err.lower()


def test_command_autonomous_live_reaches_signed_loop_when_readiness_passes(tmp_path, monkeypatch, capsys):
    _autonomous_control_path(tmp_path, monkeypatch)
    calls = {}

    class VerifiedClient:
        @staticmethod
        def get_commission_rates(symbol: str) -> CommissionRates:
            return CommissionRates(
                symbol=symbol,
                market_type="spot",
                maker_rate=0.001,
                taker_rate=0.001,
                rpi_rate=None,
                source="test_verified_commission",
            )

    def fake_run_loop(client, runtime, strategy, cfg, *, decision_fn):
        calls["client"] = client
        calls["runtime"] = runtime
        calls["strategy"] = strategy
        calls["cfg"] = cfg
        calls["decision_fn"] = decision_fn
        return type(
            "Result",
            (),
            {
                "exit_reason": "iteration-cap",
                "iterations": 1,
                "opened_trades": 0,
                "closed_trades": 0,
                "skipped_entries": 0,
            },
        )()

    monkeypatch.setattr(
        cli,
        "load_runtime",
        lambda: RuntimeConfig(testnet=True, dry_run=True, api_key="fake-api-key", api_secret="fake-secret"),
    )
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: VerifiedClient())
    monkeypatch.setattr(
        cli,
        "_build_autonomous_decision_fn",
        lambda **_kwargs: (lambda *_args: None, None, None),
    )
    monkeypatch.setattr(
        "simple_ai_trading.ai_start_gate.evaluate_ai_start_gate",
        lambda *_args, **_kwargs: AIStartGateReport(
            status="approved",
            allowed=True,
            active=True,
            reason="signed test review",
            review_path="test-ai-review.json",
            review_sha256="a" * 64,
            source_report_sha256="b" * 64,
            model="qwen3:8b",
            model_digest="c" * 64,
            model_metadata_sha256="e" * 64,
            model_parameter_count=8_200_000_000,
            model_parameter_size="8.2B",
            terminal_model_fingerprint="d" * 64,
        ),
    )
    monkeypatch.setattr("simple_ai_trading.autonomous.run_loop", fake_run_loop)

    args = argparse.Namespace(
        action="start",
        objective="conservative",
        model="data/model.json",
        poll_seconds=1.0,
        iterations=1,
        heartbeat_every=1,
        starting_cash=1000.0,
        paper=False,
        live=True,
    )

    assert cli.command_autonomous(args) == 0
    assert calls["cfg"].dry_run is False
    assert calls["decision_fn"] is not None
    assert "autonomous: iteration-cap iterations=1" in capsys.readouterr().out


def test_command_autonomous_blocks_ai_cases_that_cannot_be_revisited(
    tmp_path,
    monkeypatch,
    capsys,
):
    _autonomous_control_path(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli,
        "load_runtime",
        lambda: RuntimeConfig(
            testnet=True,
            dry_run=True,
            market_type="spot",
            interval="1s",
            ai_enabled=True,
            api_key="fake-api-key",
            api_secret="fake-secret",
        ),
    )
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(
        cli,
        "_build_autonomous_decision_fn",
        lambda **_kwargs: (lambda *_args: None, None, None),
    )
    monkeypatch.setattr(
        "simple_ai_trading.ai_start_gate.evaluate_ai_start_gate",
        lambda *_args, **_kwargs: AIStartGateReport(
            status="approved",
            allowed=True,
            active=True,
            reason="signed test review",
            review_path="test-ai-review.json",
            review_sha256="a" * 64,
            source_report_sha256="b" * 64,
            model="test-model",
            model_digest="c" * 64,
            terminal_model_fingerprint="d" * 64,
        ),
    )
    monkeypatch.setattr(
        cli,
        "_build_client",
        lambda _runtime: (_ for _ in ()).throw(
            AssertionError("exchange setup must not run after the cadence gate")
        ),
    )

    args = argparse.Namespace(
        action="start",
        objective="conservative",
        model="data/model.json",
        poll_seconds=1.0,
        ai_timeout=10.0,
        iterations=1,
        heartbeat_every=1,
        starting_cash=1000.0,
        paper=False,
        live=True,
    )

    assert cli.command_autonomous(args) == 2
    error = capsys.readouterr().err
    assert "active AI exact-case review needs at least 11s" in error
    assert "interval 1s provides 1s" in error


def test_build_autonomous_decision_fn_scores_model_and_external_signals(monkeypatch, tmp_path):
    class _Model:
        feature_signature = None
        hybrid_experts = []

        def predict_proba(self, features):
            assert features == (0.2,)
            return 0.80

    class _Client:
        def get_klines(self, symbol, interval, *, limit):
            assert symbol == "BTCUSDC"
            assert interval == "15m"
            assert limit >= 300
            return ["candles"]

    class _Report:
        fresh_count = 2
        provider_count = 2
        score_adjustment = -0.40
        risk_multiplier = 0.5

    row = type("Row", (), {"features": (0.2,), "close": 101.5, "timestamp": 1})()
    monkeypatch.setattr(cli, "_load_live_start_model", lambda *_args, **_kwargs: (_Model(), None, None))
    monkeypatch.setattr(cli, "_live_rows_for_model", lambda *_args, **_kwargs: [row])
    monkeypatch.setattr(
        cli,
        "_readiness_model_rows",
        lambda *_args, **_kwargs: pytest.fail(
            "loaded autonomous models must not rebuild discarded training rows"
        ),
    )
    monkeypatch.setattr(cli, "model_decision_threshold", lambda _model, _threshold: 0.55)
    monkeypatch.setattr(cli, "confidence_adjusted_probability", lambda score, _beta: score)
    monkeypatch.setattr(cli, "collect_external_signals", lambda **_kwargs: _Report())
    monkeypatch.setattr(
        cli,
        "_apply_external_signal_to_score",
        lambda score, cfg, report: (0.30, cfg, -0.20),
    )
    telemetry = []
    monkeypatch.setattr(cli, "_record_model_telemetry", lambda *args, **kwargs: telemetry.append((args, kwargs)))

    cfg = StrategyConfig(external_signals_enabled=True)
    decision_fn, error, notice = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "model.json",
        strategy=cfg,
        effective_dry_run=True,
    )

    assert error is None
    assert notice is None
    decision = decision_fn(_Client(), RuntimeConfig(symbol="BTCUSDC", interval="15m"), cfg, object())
    assert decision.side == "FLAT"
    assert decision.confidence == 0.30
    assert decision.mark_price == 101.5
    assert decision.regime == "insufficient_data"
    assert decision.regime_unpredictability_score == 1.0
    assert telemetry


def test_build_autonomous_decision_fn_rejects_live_without_model(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_load_live_start_model", lambda *_args, **_kwargs: (None, None, None))
    decision_fn, error, notice = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "missing.json",
        strategy=StrategyConfig(),
        effective_dry_run=False,
    )
    assert decision_fn is None
    assert "requires a compatible model" in error
    assert notice is None


# --------------------------------------------------------------------------- #
# positions + close
# --------------------------------------------------------------------------- #

def test_command_positions_empty_and_populated(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(stats=False)
    assert cli.command_positions(args) == 0
    out = capsys.readouterr().out
    assert "no open positions" in out

    store = PositionsStore()
    store.record_open(OpenPosition(
        id="live1", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=1.0, entry_price=100.0, leverage=1.0, opened_at_ms=0, notional=100.0,
    ))
    args_stats = argparse.Namespace(stats=True, learning=True)
    assert cli.command_positions(args_stats) == 0
    out = capsys.readouterr().out
    assert "live1" in out
    assert "Realized P&L" in out
    assert store.learning_feedback_path.is_file()


@pytest.mark.parametrize("option", [None, "--stats", "--learning"])
def test_positions_report_refuses_an_unreadable_projection(tmp_path, capsys, option):
    from simple_ai_trading import entrypoint

    store = PositionsStore(tmp_path)
    target = store.ledger_path if option else store.open_path
    damaged = b'["incomplete ledger row"]'
    target.write_bytes(damaged)
    args = ["positions", "--data-dir", str(store.root)]
    if option:
        args.append(option)
    assert entrypoint.main(args) == 2
    report = capsys.readouterr()
    assert report.out == ""
    assert "Position report unavailable" in report.err
    assert target.read_bytes() == damaged
    assert not store.opening_intents.path.exists()
    assert not store.learning_feedback_path.exists()


def test_positions_report_rejects_boolean_cash_in_a_complete_record(tmp_path, capsys):
    from simple_ai_trading import entrypoint

    store = PositionsStore(tmp_path)
    trade = ClosedTrade(
        id="invalid-cash",
        symbol="BTCUSDC",
        market_type="spot",
        side="LONG",
        qty=1,
        entry_price=100,
        exit_price=110,
        leverage=1,
        opened_at_ms=1,
        closed_at_ms=2,
        realized_pnl=True,
        realized_pnl_pct=0.1,
    )
    raw = json.dumps([asdict(trade)]).encode("utf-8")
    store.ledger_path.write_bytes(raw)
    for option in ("--stats", "--learning"):
        args = ["positions", "--data-dir", str(store.root), option]
        assert entrypoint.main(args) == 2
        report = capsys.readouterr()
        assert report.out == ""
        assert "Position report unavailable" in report.err
    assert store.ledger_path.read_bytes() == raw
    assert not store.learning_feedback_path.exists()


@pytest.mark.parametrize("with_learning", [False, True])
def test_positions_report_preserves_feedback_after_its_ledger_is_lost(
    tmp_path, capsys, with_learning
):
    from simple_ai_trading import entrypoint

    archive = PositionsStore(tmp_path / "archived")
    archive.record_close(
        ClosedTrade(
            id="closed-trade",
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
    )
    original_feedback = archive.learning_feedback_path.read_bytes()
    original_ledger = archive.ledger_path.read_bytes()
    store = PositionsStore(tmp_path / "selected")
    store.record_open(
        OpenPosition(
            id="still-open",
            symbol="ETHUSDC",
            market_type="spot",
            side="LONG",
            qty=1,
            entry_price=100,
            leverage=1,
            opened_at_ms=3,
            notional=100,
        )
    )
    original_open = store.open_path.read_bytes()
    store.learning_feedback_path.write_bytes(original_feedback)

    base = ["positions", "--data-dir", str(store.root)]
    args = [*base, "--stats"]
    if with_learning:
        args.append("--learning")
    assert entrypoint.main(args) == 2

    report = capsys.readouterr()
    assert report.out == ""
    assert "Position report unavailable" in report.err
    assert store.learning_feedback_path.read_bytes() == original_feedback
    assert store.open_path.read_bytes() == original_open
    assert archive.ledger_path.read_bytes() == original_ledger
    assert not store.ledger_path.exists()
    assert entrypoint.main(base) == 0
    assert "still-open" in capsys.readouterr().out


@pytest.mark.parametrize("with_learning", [False, True])
def test_positions_and_statistics_share_a_snapshot(
    tmp_path, monkeypatch, capsys, with_learning
):
    from simple_ai_trading import entrypoint

    profile = tmp_path / "original profile 100%"
    store = PositionsStore(profile)
    position = OpenPosition(
        id="pending-close",
        symbol="ETHUSDC",
        market_type="spot",
        side="LONG",
        qty=1,
        entry_price=100,
        leverage=1,
        opened_at_ms=1,
        notional=100,
    )
    store.record_open(position)
    close = ClosedTrade(
        id=position.id,
        symbol=position.symbol,
        market_type=position.market_type,
        side=position.side,
        qty=position.qty,
        entry_price=position.entry_price,
        exit_price=110,
        leverage=position.leverage,
        opened_at_ms=position.opened_at_ms,
        closed_at_ms=2,
        realized_pnl=10,
        realized_pnl_pct=0.1,
    )
    load_open = PositionsStore.load_open
    load_snapshot = PositionsStore.load_reporting_snapshot
    load_with_learning = PositionsStore.load_snapshot_with_learning
    close_committed = False

    def commit_after_first_read(method, profile_store, **kwargs):
        nonlocal close_committed
        outcome = method(profile_store, **kwargs)
        if not close_committed:
            close_committed = True
            store.record_close(close)
        return outcome

    monkeypatch.setattr(
        PositionsStore,
        "load_open",
        lambda profile_store, **kwargs: commit_after_first_read(
            load_open, profile_store, **kwargs
        ),
    )
    monkeypatch.setattr(
        PositionsStore,
        "load_reporting_snapshot",
        lambda profile_store: commit_after_first_read(load_snapshot, profile_store),
    )
    monkeypatch.setattr(
        PositionsStore,
        "load_snapshot_with_learning",
        lambda profile_store: commit_after_first_read(
            load_with_learning, profile_store
        ),
    )
    argv = ["positions", "--data-dir", str(profile), "--stats"]
    if with_learning:
        argv.append("--learning")
    assert entrypoint.main(argv) == 0
    first = capsys.readouterr().out
    assert "pending-close" in first
    assert "Closed trades  : 0" in first and "Open positions : 1" in first
    if with_learning:
        assert "closed=0 wins=0 losses=0" in first
    assert entrypoint.main(argv) == 0
    second = capsys.readouterr().out
    assert "(no open positions)" in second
    assert "Closed trades  : 1" in second and "Open positions : 0" in second
    if with_learning:
        assert "closed=1 wins=1 losses=0" in second


@pytest.mark.parametrize("target", ["all", "selected"])
def test_local_close_surfaces_an_unreadable_projection(tmp_path, capsys, target):
    from simple_ai_trading import entrypoint

    store = PositionsStore(tmp_path)
    damaged = b'["incomplete ledger row"]'
    store.open_path.write_bytes(damaged)
    argv = ["close", target, "--data-dir", str(store.root)]
    assert entrypoint.main(argv) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert "Position check unavailable" in out.err
    assert store.open_path.read_bytes() == damaged
    assert not store.opening_intents.path.exists()


def test_command_close_all_and_hit_and_miss(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    store = PositionsStore()
    assert cli.command_close(argparse.Namespace(position_id="all")) == 0
    assert "no open positions" in capsys.readouterr().out
    store.record_open(OpenPosition(
        id="c1", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=1.0, entry_price=10.0, leverage=1.0, opened_at_ms=0, notional=10.0,
    ))
    args_hit = argparse.Namespace(position_id="c1")
    assert cli.command_close(args_hit) == 2
    err = capsys.readouterr().err
    assert "refusing local-ledger erasure" in err
    assert store.find_open("c1") is not None

    args_miss = argparse.Namespace(position_id="missing")
    assert cli.command_close(args_miss) == 1
    err = capsys.readouterr().err
    assert "no open position" in err

    store.record_open(OpenPosition(
        id="c2", symbol="BTCUSDC", market_type="spot", side="SHORT",
        qty=1.0, entry_price=10.0, leverage=1.0, opened_at_ms=0, notional=10.0,
    ))
    args_all = argparse.Namespace(position_id="all")
    assert cli.command_close(args_all) == 2
    err = capsys.readouterr().err
    assert "refusing local-ledger erasure" in err
    assert store.find_open("c1") is not None
    assert store.find_open("c2") is not None


def test_command_close_refuses_live_local_ledger_erasure(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    store = PositionsStore()
    store.record_open(OpenPosition(
        id="liveclose", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=1.0, entry_price=10.0, leverage=1.0, opened_at_ms=0, notional=10.0,
        dry_run=False, open_client_order_id="sait-o-liveclose",
    ))

    assert cli.command_close(argparse.Namespace(position_id="liveclose")) == 2
    assert "refusing local-ledger erasure" in capsys.readouterr().err
    assert PositionsStore().find_open("liveclose") is not None

    assert cli.command_close(argparse.Namespace(position_id="all")) == 2
    assert "refusing local-ledger erasure" in capsys.readouterr().err
    assert PositionsStore().find_open("liveclose") is not None


@pytest.mark.parametrize(
    ("heartbeat", "ai_status"),
    [
        (b'{"ai_assist_status":"shadow_idle"}', "shadow_idle"),
        (b'{"ai_assist_status":"\xff"}', "gated"),
        (
            b'{"ai_assist_status":"shadow_veto","ai_assist_status":"shadow_idle"}',
            "gated",
        ),
        (b'{"ai_assist_status":"shadow_idle","last_price":NaN}', "gated"),
        (b'{"ai_assist_status":"shadow_idle","last_price":1e999}', "gated"),
        (
            b'{"ai_assist_status":"shadow_idle","padding":"' + b"x" * 65536 + b'"}',
            "gated",
        ),
    ],
)
def test_installed_compact_status_uses_readable_fields_without_model_imports(
    tmp_path, heartbeat, ai_status
):
    import sys

    from simple_ai_trading import entrypoint
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_RUNNING
    from tools.cocoindex_agent_search import run_captured_process

    profile = tmp_path / "original profile 100%"
    AutonomousControl(profile / "state.json").write(STATE_RUNNING, execution="paper")
    (profile / "heartbeat.json").write_bytes(heartbeat)
    script = """
import importlib.abc
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
class UnavailableModel(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'scipy', 'torch'} or fullname in {
            'simple_ai_trading.advanced_model', 'simple_ai_trading.autonomous',
            'simple_ai_trading.cli', 'simple_ai_trading.live_ai_assist',
        }:
            raise ImportError('offline model capability unavailable: ' + fullname)

sys.meta_path.insert(0, UnavailableModel())
from simple_ai_trading import config, entrypoint
from simple_ai_trading.types import RuntimeConfig
config.load_runtime = lambda **_kwargs: RuntimeConfig(ai_enabled=True, ai_model='auto', compute_backend='cpu')
raise SystemExit(entrypoint.main(['status', '--compact']))
"""
    result = run_captured_process(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            str(Path(entrypoint.__file__).resolve().parents[1]),
        ],
        cwd=tmp_path,
        env={"SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR": str(profile)},
        input_text="",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "bot_state=running" in result.stdout
    assert "compute=cpu" in result.stdout and "ledger=clear" in result.stdout
    assert f"ai_assist={ai_status}" in result.stdout
    assert (profile / "heartbeat.json").read_bytes() == heartbeat
    assert not (tmp_path / "data").exists()


def test_compact_status_distinguishes_empty_default_from_unreadable_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from simple_ai_trading import entrypoint, operator_status_cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", raising=False)
    monkeypatch.setattr(
        operator_status_cli,
        "load_runtime",
        lambda **_kwargs: RuntimeConfig(ai_enabled=False, compute_backend="cpu"),
    )
    monkeypatch.setattr(
        operator_status_cli, "load_strategy", lambda **_kwargs: StrategyConfig()
    )
    marker = tmp_path / "data" / "autonomous" / "state.json"

    assert entrypoint.main(["status", "--compact"]) == 0
    assert "bot_state=stopped" in capsys.readouterr().out
    assert not marker.parent.exists()

    marker.parent.mkdir(parents=True)
    damaged = b"unreadable autonomous marker"
    marker.write_bytes(damaged)
    assert entrypoint.main(["status", "--compact"]) == 0
    assert "bot_state=unknown" in capsys.readouterr().out
    assert marker.read_bytes() == damaged


@pytest.mark.parametrize(
    ("clock", "expected"),
    [
        pytest.param("legacy", "shadow_approve", id="legacy-no-clock"),
        pytest.param(-1, "gated", id="before-control-marker"),
        pytest.param(0, "shadow_approve", id="at-control-marker"),
        pytest.param(5000, "gated", id="future"),
        pytest.param(None, "gated", id="null"),
        pytest.param(True, "gated", id="boolean"),
    ],
)
def test_compact_status_uses_current_ai_heartbeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    clock: object,
    expected: str,
) -> None:
    from simple_ai_trading import entrypoint, operator_status_cli
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_RUNNING

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", raising=False)
    monkeypatch.setattr(
        operator_status_cli,
        "load_runtime",
        lambda **_kwargs: RuntimeConfig(
            ai_enabled=True, ai_model="auto", compute_backend="cpu"
        ),
    )
    monkeypatch.setattr(
        operator_status_cli, "load_strategy", lambda **_kwargs: StrategyConfig()
    )
    control = AutonomousControl()
    control.write(STATE_RUNNING, execution="paper")
    marker_ms = int(control.read()["ts_ms"])
    monkeypatch.setattr(
        operator_status_cli,
        "time_ns",
        lambda: (marker_ms + 1000) * 1_000_000,
        raising=False,
    )
    heartbeat: dict[str, object] = {"ai_assist_status": "shadow_approve"}
    if clock != "legacy":
        heartbeat["updated_at_ms"] = marker_ms + clock if type(clock) is int else clock
    path = control.path.with_name("heartbeat.json")
    original = json.dumps(heartbeat).encode("utf-8")
    path.write_bytes(original)

    assert entrypoint.main(["status", "--compact"]) == 0
    assert f"ai_assist={expected}" in capsys.readouterr().out
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("stopping", "state"), [(False, "running"), (True, "stopping")]
)
@pytest.mark.parametrize(("offset", "expected"), [(-1, "gated"), (0, "shadow_veto")])
def test_compact_status_uses_current_durable_worker_heartbeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    enrolled_binance_runtime,
    stopping: bool,
    state: str,
    offset: int,
    expected: str,
) -> None:
    from simple_ai_trading import entrypoint, operator_status_cli

    profile = tmp_path / "live"
    store = PositionsStore(profile)
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(store, scope)
    if stopping:
        authority.control.request_stop(reason="synthetic owned stop")
    durable = authority.control.snapshot()
    assert durable.started_at_ms > 0
    assert not (profile / "state.json").exists()
    (profile / "heartbeat.json").write_text(
        json.dumps(
            {
                "ai_assist_status": "shadow_veto",
                "updated_at_ms": durable.started_at_ms + offset,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        operator_status_cli,
        "load_runtime",
        lambda **_kwargs: RuntimeConfig(
            ai_enabled=True, ai_model="auto", compute_backend="cpu"
        ),
    )
    monkeypatch.setattr(
        operator_status_cli, "load_strategy", lambda **_kwargs: StrategyConfig()
    )
    monkeypatch.setattr(
        operator_status_cli,
        "time_ns",
        lambda: (durable.started_at_ms + 1000) * 1_000_000,
        raising=False,
    )

    assert entrypoint.main(["status", "--compact", "--data-dir", str(profile)]) == 0
    report = capsys.readouterr().out
    assert f"bot_state={state}" in report
    assert f"ai_assist={expected}" in report
    assert authority.control.snapshot() == durable


@pytest.mark.parametrize("profile_source", ["native", "default"])
@pytest.mark.parametrize(
    ("mode", "reconciled", "expected"),
    [
        ("live", False, "stopping"),
        ("live", True, "stopped"),
        ("paper", False, "running"),
        ("paper", True, "running"),
    ],
)
def test_compact_status_observes_durable_stop_without_an_owner(
    tmp_path,
    monkeypatch,
    capsys,
    enrolled_binance_runtime,
    mode,
    reconciled,
    expected,
    profile_source,
):
    from simple_ai_trading import entrypoint, operator_status_cli
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_RUNNING

    monkeypatch.chdir(tmp_path)
    if profile_source == "native":
        store = PositionsStore(tmp_path / "original profile 100%")
        monkeypatch.setenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", str(store.root))
    else:
        store = PositionsStore()
        monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", raising=False)
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(store, scope, start=False)
    authority.control.request_stop(reason="synthetic prior stop")
    if reconciled:
        assert authority.control.complete_stale_stop(exposure_closed=True)
    durable = authority.control.snapshot()
    assert not durable.lease_id
    control = AutonomousControl(store.root / "state.json")
    control.write(STATE_RUNNING, execution=mode)
    before = control.path.read_bytes()
    monkeypatch.setattr(
        operator_status_cli,
        "load_runtime",
        lambda **_kwargs: RuntimeConfig(ai_enabled=False, compute_backend="cpu"),
    )
    monkeypatch.setattr(
        operator_status_cli, "load_strategy", lambda **_kwargs: StrategyConfig()
    )

    assert entrypoint.main(["status", "--compact"]) == 0
    line = capsys.readouterr().out
    assert f"bot_state={expected}" in line
    assert control.path.read_bytes() == before
    assert authority.control.snapshot() == durable


@pytest.mark.parametrize(
    ("demo", "dry_run", "provider", "model", "environment", "ai_runtime"),
    [
        (True, False, "example", "selected", "demo", "unsupported"),
        (False, True, "auto", "auto", "paper", "unselected"),
        (False, False, "ollama", "selected", "non-mainnet", "unavailable"),
    ],
)
def test_compact_status_reports_cpu_profile_and_retained_heartbeat(
    tmp_path,
    monkeypatch,
    capsys,
    demo,
    dry_run,
    provider,
    model,
    environment,
    ai_runtime,
):
    from simple_ai_trading import entrypoint, operator_status_cli
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_RUNNING

    profile = tmp_path / "profile"
    AutonomousControl(profile / "state.json").write(STATE_RUNNING, execution="paper")
    (profile / "heartbeat.json").write_text(
        '{"ai_assist_status":"shadow_idle"}', encoding="utf-8"
    )
    runtime = RuntimeConfig(
        testnet=False,
        demo=demo,
        dry_run=dry_run,
        ai_enabled=True,
        ai_provider=provider,
        ai_model=model,
        compute_backend="cpu",
    )
    monkeypatch.setattr(operator_status_cli, "load_runtime", lambda **_kwargs: runtime)

    def unavailable(*_args):
        raise ValueError("synthetic provider failure")

    monkeypatch.setattr(
        operator_status_cli, "inspect_ollama_model_residency", unavailable
    )
    assert entrypoint.main(["status", "--compact", "--data-dir", str(profile)]) == 0
    report = capsys.readouterr().out
    assert f"environment={environment}" in report
    assert f"ai_runtime={ai_runtime}" in report
    assert "ai_assist=shadow_idle" in report
