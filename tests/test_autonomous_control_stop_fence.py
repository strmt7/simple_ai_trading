"""Verify competing operator actions preserve the pending local Stop."""

from pathlib import Path
import subprocess
import sys

import pytest

from simple_ai_trading import autonomous_operator_cli
from simple_ai_trading.autonomous_control import (
    STATE_PAUSED,
    STATE_RUNNING,
    STATE_STOPPING,
    AutonomousControl,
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
