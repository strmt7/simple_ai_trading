"""Offline provider benchmark admission and receipt accounting."""

from argparse import Namespace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from simple_ai_trading.config import save_runtime, save_strategy
from simple_ai_trading.runtime_defaults import MAX_SIGNAL_BENCHMARK_TRIALS
from simple_ai_trading.signals_cli import command_signals_benchmark
from simple_ai_trading.types import RuntimeConfig, StrategyConfig, config_paths


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig(external_news_ai_timeout_seconds=7))


@pytest.mark.parametrize(
    "values",
    [
        {"provider_limit": [True]},
        {"provider_limit": [1.5]},
        {"provider_limit": [float("inf")]},
        {"parallelism": [True]},
        {"parallelism": [1.5]},
        {"iterations": True},
        {"iterations": 1.5},
        {"iterations": MAX_SIGNAL_BENCHMARK_TRIALS + 1},
        {
            "provider_limit": [1, 2],
            "parallelism": [1, 2],
            "iterations": MAX_SIGNAL_BENCHMARK_TRIALS // 4 + 1,
        },
        {"timeout": float("nan")},
        {"provider_jitter": float("inf")},
        {"provider_jitter": 1e100},
        {"ollama_timeout": float("-inf")},
    ],
)
def test_reject_entire_benchmark_before_collector(profile, values, capsys):
    collector = Mock(side_effect=AssertionError("must validate first"))
    assert command_signals_benchmark(Namespace(**values), collector=collector) == 2
    collector.assert_not_called()
    assert "Signal benchmark failed" in capsys.readouterr().err


def test_ordered_grid_preserves_finite_clamps_and_explicit_zero(profile, capsys):
    receipt = SimpleNamespace(status="ok", provider_count=2, fresh_count=1)
    collector = Mock(return_value=receipt)
    args = Namespace(
        provider_limit=[-1, 3],
        parallelism=[0, 4],
        iterations=0,
        ollama_timeout=0,
        no_telemetry=True,
        json=True,
    )
    assert command_signals_benchmark(args, collector=collector, clock=lambda: 1.0) == 0
    trials = json.loads(capsys.readouterr().out)["trials"]
    assert [(row["provider_limit"], row["parallelism"]) for row in trials] == [
        (0, 1),
        (0, 4),
        (3, 1),
        (3, 4),
    ]
    assert all(row["iterations"] == row["observed_iterations"] == 1 for row in trials)
    assert all(row["avg_providers"] == 2 and row["avg_fresh"] == 1 for row in trials)
    assert collector.call_count == 4
    assert all(
        call.kwargs["ollama_timeout_seconds"] == 0.1
        and call.kwargs["force_refresh"]
        and call.kwargs["telemetry_path"] is None
        for call in collector.call_args_list
    )


def test_mixed_attempts_do_not_fabricate_unavailable_provider_counts(profile, capsys):
    collector = Mock(
        side_effect=[
            SimpleNamespace(status="ok", provider_count=5, fresh_count=2),
            RuntimeError("fixture unavailable"),
            SimpleNamespace(status="fail", provider_count=3, fresh_count=0),
            SimpleNamespace(status="ok", provider_count=2, fresh_count=3),
        ]
    )
    clock = iter([0.0, 0.001, 1.0, 1.002, 2.0, 2.003, 3.0, 3.004])
    args = Namespace(provider_limit=[60], parallelism=[3], iterations=4, json=True)
    assert (
        command_signals_benchmark(args, collector=collector, clock=lambda: next(clock))
        == 2
    )
    output = capsys.readouterr()
    row = json.loads(output.out)["trials"][0]
    assert row["avg_ms"] == 2.5
    assert row["max_ms"] == 4.0
    assert row["avg_fresh"] == 1
    assert row["avg_providers"] == 4
    assert row["observed_iterations"] == row["unavailable_iterations"] == 2
    assert row["statuses"] == ["ok", "error", "fail", "error"]
    assert "fixture unavailable" in output.err
    assert "invalid forced-collection receipt" in output.err


@pytest.mark.parametrize("json_output", [True, False])
def test_all_unavailable_attempts_report_no_observed_counts(
    profile, json_output, capsys
):
    collector = Mock(side_effect=RuntimeError("fixture unavailable"))
    args = Namespace(provider_limit=[100], parallelism=[3], json=json_output)
    assert command_signals_benchmark(args, collector=collector, clock=lambda: 1.0) == 2
    output = capsys.readouterr()
    if json_output:
        row = json.loads(output.out)["trials"][0]
        assert row["avg_fresh"] is row["avg_providers"] is None
        assert row["observed_iterations"] == 0
        assert row["unavailable_iterations"] == 1
    else:
        assert "fresh=unavailable observed=0/1" in output.out


@pytest.mark.parametrize(
    "receipt",
    [
        SimpleNamespace(status="ok", provider_count=True, fresh_count=0),
        SimpleNamespace(status="ok", provider_count=2, fresh_count=0.5),
        SimpleNamespace(status="ok", provider_count=-1, fresh_count=0),
        SimpleNamespace(status="cached", provider_count=2, fresh_count=1),
    ],
)
def test_invalid_forced_collection_receipt_is_unavailable(profile, receipt, capsys):
    args = Namespace(provider_limit=[1], parallelism=[1], json=True)
    assert (
        command_signals_benchmark(
            args, collector=Mock(return_value=receipt), clock=lambda: 1.0
        )
        == 2
    )
    row = json.loads(capsys.readouterr().out)["trials"][0]
    assert row["avg_providers"] is None
    assert row["statuses"] == ["error"]


def test_clock_validation_before_and_after_collection(profile, capsys):
    collector = Mock(
        return_value=SimpleNamespace(status="ok", provider_count=1, fresh_count=1)
    )
    args = Namespace(provider_limit=[1], parallelism=[1], json=True)
    assert (
        command_signals_benchmark(args, collector=collector, clock=lambda: float("nan"))
        == 2
    )
    collector.assert_not_called()
    decreasing = iter([1.0, 0.0])
    assert (
        command_signals_benchmark(
            args, collector=collector, clock=lambda: next(decreasing)
        )
        == 2
    )
    assert "nonnegative duration" in capsys.readouterr().err


def test_default_collector_adapter_is_loaded_only_after_validation(
    profile, monkeypatch, capsys
):
    from simple_ai_trading import external_signals

    collector = Mock(
        return_value=SimpleNamespace(status="ok", provider_count=1, fresh_count=1)
    )
    monkeypatch.setattr(external_signals, "collect_external_signals", collector)
    assert (
        command_signals_benchmark(
            Namespace(provider_limit=[1], parallelism=[1], json=True)
        )
        == 0
    )
    collector.assert_called_once()
    assert json.loads(capsys.readouterr().out)["trials"][0]["avg_providers"] == 1


def test_corrupt_profile_blocks_benchmark_before_collector(profile, capsys):
    config_paths()["strategy"].write_text("[]", encoding="utf-8")
    collector = Mock(side_effect=AssertionError("must validate first"))
    assert command_signals_benchmark(Namespace(), collector=collector) == 2
    collector.assert_not_called()
    assert "Local configuration is unavailable" in capsys.readouterr().err
