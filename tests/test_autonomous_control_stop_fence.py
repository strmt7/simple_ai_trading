"""Verify competing operator actions preserve the pending local Stop."""

from pathlib import Path
import subprocess
import sys

import pytest

from simple_ai_trading import autonomous_control, autonomous_operator_cli
from simple_ai_trading.autonomous_control import (
    STATE_PAUSED,
    STATE_RUNNING,
    STATE_STOPPED,
    STATE_STOPPING,
    AutonomousControl,
    AutonomousControlUnavailable,
    AutonomousExecutionModeMismatch,
)
from simple_ai_trading.entrypoint import main


@pytest.mark.parametrize("action", ["pause", "resume"])
def test_legacy_pause_resume_preserve_an_observed_pending_stop(
    tmp_path, capsys, action
):
    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_STOPPING, note="awaiting reconciliation", execution="paper")
    before = marker.path.read_bytes()

    assert main(["autonomous", action, "--data-dir", str(tmp_path)]) == 2
    assert "Stop is unresolved" in capsys.readouterr().err
    assert marker.path.read_bytes() == before


@pytest.mark.parametrize("action", ["pause", "resume"])
def test_legacy_pause_resume_preserve_a_competing_process_stop(
    tmp_path, capsys, monkeypatch, action
):
    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(
        STATE_RUNNING if action == "pause" else STATE_PAUSED, execution="paper"
    )
    original_check = autonomous_operator_cli.binance_control_required
    source = Path(autonomous_operator_cli.__file__).absolute().parent.parent
    original_operation = []

    def observe_competing_stop(*args, **kwargs):
        if not original_operation:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-IBc",
                    "import sys; sys.path.insert(0, sys.argv.pop(1)); "
                    "from simple_ai_trading.entrypoint import main; raise SystemExit(main(sys.argv[1:]))",
                    str(source),
                    "autonomous",
                    "stop",
                    "--data-dir",
                    str(tmp_path),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert "Stop request recorded" in completed.stdout
            assert marker.state() == STATE_STOPPING
            original_operation.append(marker.path.read_bytes())
        return original_check(*args, **kwargs)

    monkeypatch.setattr(
        autonomous_operator_cli, "binance_control_required", observe_competing_stop
    )
    assert main(["autonomous", action, "--data-dir", str(tmp_path)]) == 2
    assert "Stop is unresolved" in capsys.readouterr().err
    assert original_operation and marker.path.read_bytes() == original_operation[0]


@pytest.mark.parametrize("action", ["pause", "resume"])
def test_legacy_pause_resume_preserve_a_stop_completed_during_review(
    tmp_path, capsys, monkeypatch, action
):
    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(
        STATE_RUNNING if action == "pause" else STATE_PAUSED, execution="paper"
    )
    before = []
    check = autonomous_operator_cli.binance_control_required

    def complete_stop(*args, **kwargs):
        marker.write(STATE_STOPPING, note="operator Stop")
        marker.write(STATE_STOPPED, note="worker verified flat")
        before.append(marker.path.read_bytes())
        return check(*args, **kwargs)

    monkeypatch.setattr(
        autonomous_operator_cli, "binance_control_required", complete_stop
    )
    assert main(["autonomous", action, "--data-dir", str(tmp_path)]) == 2
    assert "control changed" in capsys.readouterr().err
    assert marker.state() == STATE_STOPPED
    assert marker.path.read_bytes() == before[0]


@pytest.mark.parametrize("paper_journal", [False, True])
def test_legacy_idle_stop_preserves_a_new_request(
    tmp_path, capsys, monkeypatch, paper_journal
):
    marker = AutonomousControl(tmp_path / "state.json")
    monkeypatch.setattr(autonomous_control, "now_ms", lambda: 10)
    execution = "paper" if paper_journal else None
    marker.write(STATE_STOPPED, note="already flat", execution=execution)
    if paper_journal:
        import duckdb

        from simple_ai_trading.paper_execution import PaperOrderJournal

        with duckdb.connect(str(tmp_path / "paper_execution.duckdb")) as connection:
            PaperOrderJournal(connection)
    before = []
    load = autonomous_operator_cli.PositionsStore.load_validated_open

    def replace_stop(store, **kwargs):
        result = load(store, **kwargs)
        marker.write(STATE_STOPPING, note="CLI stop")
        before.append(marker.path.read_bytes())
        return result

    monkeypatch.setattr(
        autonomous_operator_cli.PositionsStore, "load_validated_open", replace_stop
    )
    assert main(["autonomous", "stop", "--data-dir", str(tmp_path)]) == 2
    assert "control changed" in capsys.readouterr().err
    assert marker.state() == STATE_STOPPING
    assert marker.path.read_bytes() == before[0]


@pytest.mark.parametrize("failed_phase", ["durable_request", "local_completion"])
def test_legacy_stop_reports_which_write_failed(
    tmp_path, capsys, monkeypatch, failed_phase
):
    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_STOPPED)
    if failed_phase == "durable_request":
        monkeypatch.setattr(
            autonomous_operator_cli, "binance_control_required", lambda *_a, **_k: True
        )

        def unavailable(_self):
            raise OSError("synthetic durable controller failure")

        monkeypatch.setattr(
            autonomous_operator_cli.BinanceRuntimeControl, "request_stop", unavailable
        )
        expected = "durable Binance Stop unavailable"
    else:
        publish = AutonomousControl.publish

        def incomplete(self, state, **kwargs):
            if state == STATE_STOPPED:
                raise OSError("synthetic local completion failure")
            return publish(self, state, **kwargs)

        monkeypatch.setattr(AutonomousControl, "publish", incomplete)
        expected = "Local control state could not be saved"

    assert main(["autonomous", "stop", "--data-dir", str(tmp_path)]) == 2
    assert expected in capsys.readouterr().err
    assert marker.state() == STATE_STOPPING


def test_autonomous_start_preserves_pending_stop_before_runtime_preflight(
    tmp_path, capsys, monkeypatch
):
    from simple_ai_trading import cli

    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_STOPPING, note="awaiting reconciliation", execution="paper")
    before = marker.path.read_bytes()

    def unavailable(*_args, **_kwargs):
        pytest.fail("Start reached the runtime before checking the retained Stop")

    monkeypatch.setattr(cli, "load_runtime", unavailable)
    assert main(["autonomous", "start", "--paper", "--data-dir", str(tmp_path)]) == 2
    assert "Stop is unresolved" in capsys.readouterr().err
    assert marker.path.read_bytes() == before
    assert not (tmp_path / "paper_execution.duckdb").exists()


def test_control_writer_uses_a_bounded_shared_interlock(tmp_path):
    from simple_ai_trading.runtime_control import _CrossProcessFileLock

    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_RUNNING, execution="paper")
    before = marker.path.read_bytes()
    source = Path(autonomous_operator_cli.__file__).absolute().parent.parent
    code = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from simple_ai_trading import autonomous_control as control
control._CONTROL_WRITE_TIMEOUT_SECONDS = 0.05
try:
    control.AutonomousControl(Path(sys.argv[2])).write(control.STATE_STOPPING)
except OSError as error:
    assert str(error) == 'Local autonomous state interlock is unavailable'
    raise SystemExit(2)
"""
    with _CrossProcessFileLock(
        marker.path.with_name("state.json.lock"), timeout_seconds=1
    ):
        completed = subprocess.run(
            [sys.executable, "-IBc", code, str(source), str(marker.path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert completed.returncode == 2, completed.stderr
        assert marker.path.read_bytes() == before

    marker.write(STATE_STOPPING)
    assert marker.state() == STATE_STOPPING


def test_autonomous_start_reports_stop_during_worker_startup(
    tmp_path, capsys, monkeypatch
):
    from simple_ai_trading import autonomous, cli
    from simple_ai_trading.autonomous_control import AutonomousStopPending
    from simple_ai_trading.types import RuntimeConfig, StrategyConfig

    marker = AutonomousControl(tmp_path / "state.json")
    stopped = []

    def stop_before_work(*_args, **_kwargs):
        marker.write(STATE_STOPPING, note="late paper Stop", execution="paper")
        stopped.append(marker.path.read_bytes())
        raise AutonomousStopPending()

    monkeypatch.setattr(
        cli,
        "load_runtime",
        lambda: RuntimeConfig(dry_run=True, testnet=True, ai_enabled=False),
    )
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: object())
    monkeypatch.setattr(
        cli,
        "_build_autonomous_decision_fn",
        lambda **_kwargs: (lambda *_: None, None, None),
    )
    monkeypatch.setattr(autonomous, "run_loop", stop_before_work)

    assert main(["autonomous", "start", "--paper", "--data-dir", str(tmp_path)]) == 2
    assert "Stop is unresolved" in capsys.readouterr().err
    assert len(stopped) == 1 and marker.path.read_bytes() == stopped[0]


def test_autonomous_start_preserves_a_stop_completed_during_model_preparation(
    tmp_path, capsys, monkeypatch
):
    from simple_ai_trading import cli
    from simple_ai_trading.types import RuntimeConfig, StrategyConfig

    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_PAUSED, execution="paper")
    completed = []

    def build_model(**_kwargs):
        marker.write(STATE_STOPPING, note="operator Stop")
        marker.write(STATE_STOPPED, note="operator verified flat")
        completed.append(marker.path.read_bytes())
        return lambda *_: None, None, None

    monkeypatch.setattr(
        cli,
        "load_runtime",
        lambda: RuntimeConfig(dry_run=True, testnet=True, ai_enabled=False),
    )
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: object())
    monkeypatch.setattr(cli, "_build_autonomous_decision_fn", build_model)
    assert main(["autonomous", "start", "--paper", "--data-dir", str(tmp_path)]) == 2
    assert "control changed" in capsys.readouterr().err
    assert marker.path.read_bytes() == completed[0]
    assert not (tmp_path / "paper_execution.duckdb").exists()


def test_autonomous_start_preserves_a_stop_completed_before_cli_dispatch(
    tmp_path, capsys, monkeypatch
):
    from simple_ai_trading import cli

    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_PAUSED, execution="paper")
    dispatch = cli.command_autonomous
    completed = []

    def complete_stop(args, **kwargs):
        marker.write(STATE_STOPPING, note="operator Stop")
        marker.write(STATE_STOPPED, note="operator verified flat")
        completed.append(marker.path.read_bytes())
        return dispatch(args, **kwargs)

    def unexpected_runtime():
        pytest.fail("The CLI reached runtime setup after its startup marker changed")

    monkeypatch.setattr(cli, "command_autonomous", complete_stop)
    monkeypatch.setattr(cli, "load_runtime", unexpected_runtime)
    assert main(["autonomous", "start", "--paper", "--data-dir", str(tmp_path)]) == 2
    assert "control changed" in capsys.readouterr().err
    assert marker.path.read_bytes() == completed[0]


@pytest.mark.parametrize(
    "reason", ["local-control-unavailable", "local-control-changed"]
)
def test_autonomous_start_reports_changed_or_missing_paper_control(
    tmp_path, capsys, monkeypatch, reason
):
    from simple_ai_trading import autonomous, cli
    from simple_ai_trading.types import RuntimeConfig, StrategyConfig

    monkeypatch.setattr(
        cli,
        "load_runtime",
        lambda: RuntimeConfig(dry_run=True, testnet=True, ai_enabled=False),
    )
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: object())
    monkeypatch.setattr(
        cli,
        "_build_autonomous_decision_fn",
        lambda **_kwargs: (lambda *_: None, None, None),
    )

    def lose_control(*_args, **_kwargs):
        return autonomous.LoopResult(
            iterations=1,
            final_state="STOPPED",
            heartbeats_written=0,
            closed_trades=0,
            opened_trades=0,
            skipped_entries=0,
            exit_reason=reason,
        )

    monkeypatch.setattr(autonomous, "run_loop", lose_control)
    assert main(["autonomous", "start", "--paper", "--data-dir", str(tmp_path)]) == 2
    assert reason in capsys.readouterr().out


def test_oversized_auto_marker_is_rejected_before_decoder(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from simple_ai_trading import autonomous_control

    marker = AutonomousControl(tmp_path / "state.json")
    body = b'{"state":"RUNNING","note":"' + (b"a" * 2**20) + b'"}'
    marker.path.write_bytes(body)

    def parse(_text):
        pytest.fail("The decoder received an oversized control marker")

    monkeypatch.setattr(autonomous_control, "json", SimpleNamespace(loads=parse))
    assert marker.read()["ts_ms"] == 0
    assert marker.path.read_bytes() == body


def test_oversized_auto_marker_update_preserves_previous_state(tmp_path):
    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_RUNNING, note="operator resumed", execution="paper")
    before = marker.path.read_bytes()

    with pytest.raises(ValueError, match="control marker exceeds"):
        marker.write(STATE_PAUSED, note="ü" * 40_000)
    assert marker.path.read_bytes() == before


@pytest.mark.parametrize(
    "invalid_fields", [{"ts_ms": True}, {"ts_ms": -1}, {"note": ["not a note"]}]
)
def test_auto_control_rejects_malformed_marker_fields(tmp_path, invalid_fields):
    import json

    marker = AutonomousControl(tmp_path / "state.json")
    original = json.dumps({"state": STATE_RUNNING, "ts_ms": 19, **invalid_fields})
    marker.path.write_text(original, encoding="utf-8")
    assert marker.read()["state"] == "STOPPED"
    assert marker.read()["ts_ms"] == 0
    assert marker.path.read_text(encoding="utf-8") == original


def test_pending_auto_start_stops_before_loading_strategy_handlers(tmp_path):
    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_STOPPING, note="pending Stop", execution="paper")
    before = marker.path.read_bytes()
    alternate = tmp_path / "selected profile 100%"
    alternate.mkdir()
    root = Path(autonomous_operator_cli.__file__).absolute().parent.parent
    code = """
import sys
sys.path.insert(0, sys.argv[1])
for handler in ('simple_ai_trading.cli', 'numpy', 'torch', 'textual'):
    sys.modules[handler] = None
from simple_ai_trading.entrypoint import main
raise SystemExit(main(['autonomous', 'start', '--paper', '--data-dir', sys.argv[2]]))
"""
    result = subprocess.run(
        [sys.executable, "-IBc", code, str(root), str(alternate / "..")],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert "Stop is unresolved" in result.stderr
    assert result.stderr.splitlines()[-1] == f"Autonomous data directory {tmp_path}"
    assert marker.path.read_bytes() == before
    assert not (tmp_path / "paper_execution.duckdb").exists()


@pytest.mark.parametrize("action", ["pause", "resume"])
def test_legacy_controls_preserve_an_unreadable_original_marker(
    tmp_path, capsys, action
):
    marker = AutonomousControl(tmp_path / "state.json")
    original = b'{"state":"STOPPING"'
    marker.path.write_bytes(original)

    assert main(["autonomous", action, "--data-dir", str(tmp_path)]) == 2
    assert "Local control state could not be saved" in capsys.readouterr().err
    assert marker.path.read_bytes() == original


def test_scoped_control_stop_preserves_unverified_original_marker(tmp_path):
    path = tmp_path / "state.json"
    with pytest.raises(ValueError, match="Invalid execution mode"):
        AutonomousControl(path, execution_scope="unknown")
    marker = AutonomousControl(path, execution_scope="paper")
    original = b'{"state":"RUNNING","execution":"live"'
    path.write_bytes(original)

    with pytest.raises(AutonomousExecutionModeMismatch, match="execution mode"):
        marker.write(STATE_STOPPING, execution="live")
    with pytest.raises(AutonomousControlUnavailable, match="marker is unavailable"):
        marker.write(STATE_STOPPING)
    assert path.read_bytes() == original


def test_autonomous_start_preserves_an_unreadable_original_marker(
    tmp_path, capsys, monkeypatch
):
    marker = AutonomousControl(tmp_path / "state.json")
    original = b'{"state":"STOPPING"'
    marker.path.write_bytes(original)

    imports = []

    def no_runtime_import(*_args, **_kwargs):
        imports.append("runtime requested")
        return None

    from simple_ai_trading import cli

    monkeypatch.setattr(cli, "load_runtime", no_runtime_import)
    assert main(["autonomous", "start", "--paper", "--data-dir", str(tmp_path)]) == 2
    assert "Local autonomous control marker is unavailable" in capsys.readouterr().err
    assert imports == []
    assert marker.path.read_bytes() == original
