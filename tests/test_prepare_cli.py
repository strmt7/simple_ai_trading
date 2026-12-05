"""Local preparation path and stage-admission contracts."""

from argparse import Namespace
import os
from unittest.mock import Mock

import pytest

from simple_ai_trading.config import save_runtime
from simple_ai_trading.prepare_cli import command_prepare, prepare_steps
from simple_ai_trading.types import RuntimeConfig, config_paths


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    return tmp_path


def _args(profile, **overrides):
    return Namespace(
        **{
            "historical": str(profile / "historical.json"),
            "model": str(profile / "model.json"),
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "name",
    [
        "limit",
        "batch_size",
        "epochs",
        "seed",
        "walk_forward_train",
        "walk_forward_test",
        "walk_forward_step",
    ],
)
@pytest.mark.parametrize("value", [True, 1.5, float("inf")])
def test_invalid_count_stops_before_any_stage_resolution(profile, name, value, capsys):
    resolver = Mock(side_effect=AssertionError("no stage should be resolved"))
    assert (
        command_prepare(_args(profile, **{name: value}), handler_resolver=resolver) == 2
    )
    resolver.assert_not_called()
    assert "Prepare settings invalid" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["learning_rate", "l2_penalty", "start_cash"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True])
def test_nonfinite_amount_stops_before_stage_resolution(profile, name, value, capsys):
    resolver = Mock(side_effect=AssertionError("no stage should be resolved"))
    assert (
        command_prepare(_args(profile, **{name: value}), handler_resolver=resolver) == 2
    )
    resolver.assert_not_called()
    assert "Prepare settings invalid" in capsys.readouterr().err


@pytest.mark.parametrize(
    "values",
    [
        {"online_doctor": "false"},
        {"walk_forward": 1},
        {"calibrate_threshold": "false"},
        {"preset": "invalid"},
        {"historical": ""},
        {"historical": True},
        {"model": b"bytes"},
    ],
)
def test_invalid_flags_preset_and_paths_precede_stages(profile, values, capsys):
    resolver = Mock(side_effect=AssertionError("no stage should be resolved"))
    assert command_prepare(_args(profile, **values), handler_resolver=resolver) == 2
    resolver.assert_not_called()
    assert "Prepare settings invalid" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["same", "hardlink", "directory"])
def test_output_alias_or_directory_never_starts_fetch(profile, kind, capsys):
    historical = profile / "historical.json"
    historical.write_text("retained", encoding="utf-8")
    model = profile / "model.json"
    if kind == "same":
        model = historical
    elif kind == "hardlink":
        try:
            os.link(historical, model)
        except OSError:
            pytest.skip("hardlink unavailable on this filesystem")
    else:
        model.mkdir()
    resolver = Mock(side_effect=AssertionError("no stage should be resolved"))
    assert (
        command_prepare(
            _args(profile, historical=historical, model=model),
            handler_resolver=resolver,
        )
        == 2
    )
    resolver.assert_not_called()
    assert historical.read_text(encoding="utf-8") == "retained"
    assert "Prepare settings invalid" in capsys.readouterr().err


def test_strict_selected_runtime_and_market_precede_stage_resolution(profile, capsys):
    resolver = Mock(side_effect=AssertionError("no stage should be resolved"))
    path = config_paths()["runtime"]
    path.write_text('{"market_type":"spot","market_type":"futures"}', encoding="utf-8")
    assert command_prepare(_args(profile), handler_resolver=resolver) == 2
    assert "Local configuration is unavailable" in capsys.readouterr().err
    assert (
        command_prepare(
            _args(profile),
            runtime_loader=lambda: RuntimeConfig(market_type="legacy"),
            handler_resolver=resolver,
        )
        == 2
    )
    resolver.assert_not_called()
    assert "spot or futures" in capsys.readouterr().err


@pytest.mark.parametrize("market,expected_batch", [("spot", 1000), ("futures", 1500)])
@pytest.mark.parametrize(
    "preset,epochs,walk",
    [
        ("custom", 250, False),
        ("quick", 80, False),
        ("balanced", 180, True),
        ("thorough", 350, True),
    ],
)
def test_plan_preserves_training_preset_and_exact_stage_arguments(
    profile, market, expected_batch, preset, epochs, walk
):
    runtime = RuntimeConfig(market_type=market, symbol="ETHUSDC", interval="1h")
    steps = prepare_steps(_args(profile, preset=preset, batch_size=2000), runtime)
    assert [step.handler for step in steps] == [
        "command_fetch",
        "command_train",
        "command_evaluate",
        "command_backtest",
        "command_audit",
        "command_doctor",
    ]
    assert steps[0].arguments.symbol == "ETHUSDC"
    assert steps[0].arguments.interval == "1h"
    assert steps[0].arguments.batch_size == expected_batch
    assert steps[1].arguments.epochs == epochs
    assert steps[1].arguments.requested_preset == preset
    assert steps[1].arguments.preset == "custom"
    assert steps[1].arguments.walk_forward is walk
    assert steps[1].arguments.output == steps[2].arguments.model
    assert steps[0].arguments.output == steps[1].arguments.input
    assert steps[-1].arguments.online is False


@pytest.mark.parametrize(
    "failure", [2, 7, True, -1, RuntimeError("fixture unavailable")]
)
def test_stage_failure_does_not_resolve_or_call_later_stages(profile, failure, capsys):
    first = Mock(return_value=0)
    second = (
        Mock(side_effect=failure)
        if isinstance(failure, Exception)
        else Mock(return_value=failure)
    )
    resolver = Mock(side_effect=[first, second])
    expected = failure if type(failure) is int and failure > 0 else 2
    assert command_prepare(_args(profile), handler_resolver=resolver) == expected
    assert [call.args[0] for call in resolver.call_args_list] == [
        "command_fetch",
        "command_train",
    ]
    assert "Prepare stopped at Train AI model" in capsys.readouterr().err


def test_default_stage_resolver_lazily_uses_existing_adapters(
    profile, monkeypatch, capsys
):
    from simple_ai_trading import audit_cli, cli, data_workflows, readiness_cli

    observed = []
    for module, name in [
        (data_workflows, "command_fetch"),
        (cli, "command_train"),
        (cli, "command_evaluate"),
        (cli, "command_backtest"),
        (audit_cli, "command_audit"),
        (readiness_cli, "command_doctor"),
    ]:

        def stage(args, name=name):
            observed.append((name, args))
            return 0

        monkeypatch.setattr(module, name, stage)
    assert (
        command_prepare(
            _args(
                profile,
                preset="quick",
                epochs=9,
                online_doctor=True,
                calibrate_threshold=True,
            )
        )
        == 0
    )
    assert len(observed) == 6
    assert observed[1][1].epochs == 9
    assert observed[1][1].calibrate_threshold is True
    assert observed[2][1].calibrate_threshold is True
    assert observed[-1][1].online is True
    assert "== Readiness check ==" in capsys.readouterr().out


def test_invalid_selected_strategy_precedes_fetch(profile, capsys):
    path = config_paths()["strategy"]
    path.write_text('{"risk_per_trade":NaN}', encoding="utf-8")
    resolver = Mock(side_effect=AssertionError("no stage should be resolved"))
    assert command_prepare(_args(profile), handler_resolver=resolver) == 2
    resolver.assert_not_called()
    assert "Local configuration is unavailable" in capsys.readouterr().err
