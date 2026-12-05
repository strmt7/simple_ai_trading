"""Local status renders only admitted configuration and heartbeat evidence."""

import argparse
import json
from dataclasses import replace

import pytest

from simple_ai_trading import cli, operator_status_cli
from simple_ai_trading.autonomous_control import AutonomousControl, STATE_RUNNING
from simple_ai_trading.config import save_runtime, save_strategy
from simple_ai_trading.types import RuntimeConfig, StrategyConfig, config_paths


@pytest.fixture
def local_status_profile(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", raising=False)
    save_runtime(RuntimeConfig(ai_enabled=True, ai_model="auto", compute_backend="cpu"))
    save_strategy(StrategyConfig())
    monkeypatch.setattr(
        operator_status_cli,
        "ai_provider_runtime_status",
        lambda _runtime: ("unselected", {}),
    )
    control = AutonomousControl()
    control.write(STATE_RUNNING, execution="paper")
    marker = control.read()
    monkeypatch.setattr(
        operator_status_cli, "time_ns", lambda: (marker["ts_ms"] + 1000) * 1_000_000
    )
    return control.path.with_name("heartbeat.json")


@pytest.mark.parametrize(
    "reporter", [operator_status_cli.command_status, cli.command_status]
)
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("profile", ["runtime", "strategy"])
@pytest.mark.parametrize(
    "invalid",
    [
        b'{"unrecognized":1,"unrecognized":2}',
        b'{"unrecognized":NaN}',
        b'{"unrecognized":1e999}',
        b"[]",
        b'{"incomplete":',
    ],
)
def test_status_rejects_invalid_saved_configuration(
    local_status_profile, capsys, reporter, compact, profile, invalid
):
    path = config_paths()[profile]
    path.write_bytes(invalid)
    assert reporter(argparse.Namespace(compact=compact)) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "Local configuration is unavailable." in output.err
    assert path.read_bytes() == invalid
    assert not local_status_profile.exists()


@pytest.mark.parametrize(
    "heartbeat",
    [
        b'{"ai_assist_status":"shadow_veto","ai_assist_status":"shadow_approve"}',
        b'{"ai_assist_status":"shadow_approve","extra":{"x":1,"x":2}}',
        b'{"ai_assist_status":"shadow_approve","last_price":NaN}',
        b'{"ai_assist_status":"shadow_approve","last_price":1e999}',
        b'{"ai_assist_status":"shadow_approve","padding":"' + b"x" * 65536 + b'"}',
        b'{"ai_assist_status":["shadow_approve"]}',
        b'["shadow_approve"]',
        b'{"ai_assist_status":"shadow_approve","updated_at_ms":1.0}',
        b'{"ai_assist_status":"shadow_approve","updated_at_ms":true}',
        b'{"ai_assist_status":"shadow_approve","updated_at_ms":null}',
        b'{"ai_assist_status":"shadow_approve","updated_at_ms":0,"updated_at_ms":1}',
    ],
)
def test_compact_status_gates_unqualified_heartbeat(
    local_status_profile, capsys, heartbeat
):
    local_status_profile.write_bytes(heartbeat)
    assert operator_status_cli.command_status(argparse.Namespace(compact=True)) == 0
    output = capsys.readouterr()
    assert "bot_state=running" in output.out
    assert "ai_assist=gated " in output.out
    assert output.err == ""
    assert local_status_profile.read_bytes() == heartbeat


@pytest.mark.parametrize("extra,expected", [(0, "shadow_approve"), (1, "gated")])
def test_compact_status_bounds_heartbeat_bytes(
    local_status_profile, capsys, extra, expected
):
    start = b'{"ai_assist_status":"shadow_approve","padding":"'
    end = b'"}'
    heartbeat = start + b"x" * (64 * 1024 - len(start) - len(end) + extra) + end
    local_status_profile.write_bytes(heartbeat)
    assert operator_status_cli.command_status(argparse.Namespace(compact=True)) == 0
    assert f"ai_assist={expected} " in capsys.readouterr().out
    assert local_status_profile.read_bytes() == heartbeat


@pytest.mark.parametrize("profile", ["runtime", "strategy"])
def test_configuration_report_rejects_nonfinite_mutated_values(capsys, profile):
    runtime = RuntimeConfig(api_key="synthetic", api_secret="not-for-display")
    strategy = StrategyConfig()
    if profile == "runtime":
        runtime.managed_btc = float("nan")
    else:
        strategy.leverage = float("inf")
    assert (
        operator_status_cli.report_configuration(lambda: runtime, lambda: strategy) == 2
    )
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "Local configuration is unavailable.\n"


def test_configuration_report_keeps_finite_public_values_and_redactions(capsys):
    runtime = RuntimeConfig(api_key="synthetic", api_secret="not-for-display")
    strategy = replace(StrategyConfig(), leverage=2.5)
    assert (
        operator_status_cli.report_configuration(lambda: runtime, lambda: strategy) == 0
    )
    output = capsys.readouterr()
    assert json.loads(output.out) == {
        "runtime": runtime.public_dict(),
        "strategy": strategy.asdict(),
    }
    assert "not-for-display" not in output.out
    assert output.err == ""
