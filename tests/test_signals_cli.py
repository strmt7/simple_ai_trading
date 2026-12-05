"""Offline tests for signal command admission and polling."""

from argparse import Namespace
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from simple_ai_trading.config import save_runtime, save_strategy
from simple_ai_trading.signals_cli import command_signals, signal_collection_options
from simple_ai_trading.types import RuntimeConfig, StrategyConfig, config_paths


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    runtime = RuntimeConfig()
    strategy = StrategyConfig(
        external_signal_news_provider_limit=7,
        external_signal_news_items_per_provider=4,
        external_signal_provider_parallelism=5,
        external_news_ai_timeout_seconds=8,
        source_grade_max_age_hours=12,
        telemetry_db_path=str(tmp_path / "not-created.sqlite"),
    )
    save_runtime(runtime)
    save_strategy(strategy)
    return runtime, strategy


@pytest.mark.parametrize(
    "option",
    [
        "ttl",
        "min_providers",
        "short_reaction_refresh",
        "news_provider_limit",
        "news_items_per_provider",
        "provider_parallelism",
        "iterations",
    ],
)
@pytest.mark.parametrize("value", [True, 1.5, float("inf")])
def test_invalid_count_rejected_before_collector(profile, option, value, capsys):
    collector = Mock(side_effect=AssertionError("collector must not be called"))
    assert command_signals(Namespace(**{option: value}), collector=collector) == 2
    assert "External signal collection failed" in capsys.readouterr().err
    collector.assert_not_called()


@pytest.mark.parametrize(
    "option",
    [
        "timeout",
        "max_adjustment",
        "provider_jitter",
        "ollama_timeout",
        "source_grade_max_age_hours",
        "sleep",
        "jitter",
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True])
def test_invalid_amount_rejected_before_collector(profile, option, value, capsys):
    collector = Mock(side_effect=AssertionError("collector must not be called"))
    assert command_signals(Namespace(**{option: value}), collector=collector) == 2
    assert "External signal collection failed" in capsys.readouterr().err
    collector.assert_not_called()


@pytest.mark.parametrize(
    "options",
    [
        {"iterations": -1},
        {"sleep": 1e308, "jitter": 1e308},
        {"sleep": 1e100, "jitter": 0},
        {"provider_jitter": 1e100},
    ],
)
def test_invalid_loop_bounds_rejected_before_collector(profile, options, capsys):
    collector = Mock(side_effect=AssertionError("collector must not be called"))
    assert command_signals(Namespace(loop=True, **options), collector=collector) == 2
    assert "External signal collection failed" in capsys.readouterr().err
    collector.assert_not_called()


@pytest.mark.parametrize("name", ["runtime", "strategy"])
def test_corrupt_profile_precedes_collection(profile, name, capsys):
    config_paths()[name].write_text("[]", encoding="utf-8")
    collector = Mock(side_effect=AssertionError("collector must not be called"))
    assert command_signals(Namespace(), collector=collector) == 2
    assert "Local configuration is unavailable" in capsys.readouterr().err
    collector.assert_not_called()


def test_explicit_zero_and_selected_profile_defaults(profile):
    runtime, strategy = profile
    defaults = signal_collection_options(Namespace(), runtime, strategy)
    assert defaults["news_provider_limit"] == 7
    assert defaults["news_items_per_provider"] == 4
    assert defaults["news_provider_parallelism"] == 5
    assert defaults["ollama_timeout_seconds"] == 8
    assert defaults["source_grade_max_age_hours"] == 12
    options = signal_collection_options(
        Namespace(
            model="elsewhere/model.json",
            ttl=0,
            min_providers=0,
            news_provider_limit=0,
            news_items_per_provider=0,
            provider_parallelism=0,
            provider_jitter=0,
            ollama_timeout=0,
            source_grade_max_age_hours=0,
            no_telemetry=True,
        ),
        runtime,
        strategy,
    )
    assert options["cache_path"] == Path("elsewhere/signals/external_signals.json")
    assert options["ttl_seconds"] == 0
    assert options["min_providers"] == 0
    assert options["news_provider_limit"] == 0
    assert options["news_items_per_provider"] == 1
    assert options["news_provider_parallelism"] == 1
    assert options["news_provider_jitter_seconds"] == 0
    assert options["ollama_timeout_seconds"] == 0.1
    assert options["source_grade_max_age_hours"] == 0
    assert options["telemetry_path"] is None


def test_loop_uses_one_validated_option_set_and_no_final_sleep(profile, capsys):
    report = Mock(status="ok")
    report.asdict.return_value = {"status": "ok"}
    collector = Mock(return_value=report)
    sleep = Mock()
    jitter = Mock(return_value=3.5)
    assert (
        command_signals(
            Namespace(loop=True, iterations=3, sleep=3, jitter=0.5, json=True),
            collector=collector,
            renderer=Mock(),
            sleeper=sleep,
            jittered_delay=jitter,
        )
        == 0
    )
    assert collector.call_count == 3
    assert all(
        call.kwargs == collector.call_args.kwargs for call in collector.call_args_list
    )
    assert sleep.call_count == 2
    assert all(call.args == (3.5,) for call in sleep.call_args_list)
    assert jitter.call_count == 2
    assert len(capsys.readouterr().out.split('"status": "ok"')) == 4


def test_rendered_report_must_be_strict_json(profile, capsys):
    report = Mock(status="ok")
    report.asdict.return_value = {"invalid": float("nan")}
    assert (
        command_signals(
            Namespace(json=True), collector=Mock(return_value=report), renderer=Mock()
        )
        == 2
    )
    output = capsys.readouterr()
    assert output.out == ""
    assert "External signal collection failed" in output.err


def test_polling_error_is_bounded(profile, capsys):
    report = Mock(status="ok")
    assert (
        command_signals(
            Namespace(loop=True, iterations=2, sleep=1, jitter=0),
            collector=Mock(return_value=report),
            renderer=Mock(return_value="sample"),
            sleeper=Mock(side_effect=OverflowError("fixture delay")),
        )
        == 2
    )
    assert "Signal polling failed" in capsys.readouterr().err


def test_single_report_preserves_json_and_failure_status(profile, capsys):
    report = Mock(status="fail")
    report.asdict.return_value = {"status": "fail"}
    assert (
        command_signals(
            Namespace(json=True), collector=Mock(return_value=report), renderer=Mock()
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out) == {"status": "fail"}


def test_default_provider_adapter_can_be_replaced_without_real_calls(
    profile, monkeypatch, capsys
):
    from simple_ai_trading import external_signals

    fake_report = Mock(status="ok")
    fake_collect = Mock(return_value=fake_report)
    fake_render = Mock(return_value="fixture")
    monkeypatch.setattr(external_signals, "collect_external_signals", fake_collect)
    monkeypatch.setattr(external_signals, "render_external_signal_report", fake_render)
    sleep = Mock()
    assert (
        command_signals(
            Namespace(loop=True, iterations=2, sleep=1, jitter=0), sleeper=sleep
        )
        == 0
    )
    assert fake_collect.call_count == 2
    assert fake_render.call_count == 2
    sleep.assert_called_once_with(1)
    assert capsys.readouterr().out == "fixture\nfixture\n"


def test_json_adapter_does_not_require_default_provider_import(
    profile, monkeypatch, capsys
):
    import sys

    monkeypatch.setitem(sys.modules, "simple_ai_trading.external_signals", None)
    report = Mock(status="ok")
    report.asdict.return_value = {"status": "ok"}
    assert (
        command_signals(Namespace(json=True), collector=Mock(return_value=report)) == 0
    )
    assert json.loads(capsys.readouterr().out) == {"status": "ok"}
    assert command_signals(Namespace(json=True)) == 2
    assert "External signal collection failed" in capsys.readouterr().err


def test_default_positive_jitter_remains_within_requested_range(profile, monkeypatch):
    from simple_ai_trading import signals_cli

    fixture = Mock()
    fixture.uniform.return_value = 0.25
    monkeypatch.setattr(signals_cli.random, "SystemRandom", lambda: fixture)
    assert signals_cli._jittered_delay(1.0, 0.5) == 1.25
    fixture.uniform.assert_called_once_with(0.0, 0.5)
