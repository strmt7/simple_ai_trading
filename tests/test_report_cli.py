from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from simple_ai_trading import report_cli
from simple_ai_trading.dashboard import DashboardSnapshot
from simple_ai_trading.types import RuntimeConfig, StrategyConfig


def _args(*, account=False, doctor=True, online=False):
    return argparse.Namespace(
        account=account,
        doctor=doctor,
        online=online,
        input="missing.json",
        model="missing-model.json",
    )


def test_report_observes_one_profile_and_reuses_it_for_readiness(capsys) -> None:
    runtime = RuntimeConfig(symbol="ETHUSDC")
    strategy = StrategyConfig()
    events = []

    def load_runtime():
        events.append("runtime")
        return runtime

    def load_strategy():
        events.append("strategy")
        return strategy

    def snapshot(r, s, *, with_account):
        assert r is runtime and s is strategy
        assert not with_account
        events.append("dashboard")
        return DashboardSnapshot(r.public_dict(), s.asdict(), [], [], [])

    def readiness(r, s, **options):
        assert r is runtime and s is strategy
        assert options == {
            "input_path": "missing.json",
            "model_path": "missing-model.json",
            "online": False,
        }
        events.append("readiness")
        return False, ["[fix] training data: missing"]

    assert (
        report_cli.command_report(
            _args(),
            runtime_loader=load_runtime,
            strategy_loader=load_strategy,
            snapshot_builder=snapshot,
            readiness_builder=readiness,
        )
        == 0
    )
    assert events == ["runtime", "strategy", "dashboard", "readiness"]
    assert "ETHUSDC" in capsys.readouterr().out


@pytest.mark.parametrize(
    "account_lines,expected",
    [
        (["USDC: free=1 locked=0"], 0),
        (["Account balances failed: synthetic"], 2),
        ([], 2),
    ],
)
def test_report_uses_account_availability_not_unrelated_rendered_text(
    capsys, account_lines, expected
) -> None:
    runtime = RuntimeConfig(api_key="fixture", api_secret="fixture")

    def snapshot(r, s, **_kwargs):
        return DashboardSnapshot(
            r.public_dict(),
            s.asdict(),
            ["Account balances failed: unrelated artifact"],
            account_lines,
            [],
        )

    assert (
        report_cli.command_report(
            _args(account=True, doctor=False),
            runtime_loader=lambda: runtime,
            strategy_loader=StrategyConfig,
            snapshot_builder=snapshot,
        )
        == expected
    )
    assert "unrelated artifact" in capsys.readouterr().out


def test_report_rejects_unavailable_profile_and_missing_credentials_before_snapshot(
    capsys,
) -> None:
    def unexpected(*args, **kwargs):
        raise AssertionError("invalid profile reached dashboard")

    def broken():
        raise ValueError("damaged settings")

    assert (
        report_cli.command_report(
            _args(), runtime_loader=broken, snapshot_builder=unexpected
        )
        == 2
    )
    assert "Local configuration is unavailable" in capsys.readouterr().err
    assert (
        report_cli.command_report(
            _args(account=True),
            runtime_loader=RuntimeConfig,
            strategy_loader=StrategyConfig,
            snapshot_builder=unexpected,
        )
        == 2
    )
    assert "Full report account section requires" in capsys.readouterr().err


def test_report_bounds_local_snapshot_and_account_adapter_errors(
    tmp_path, monkeypatch, capsys
) -> None:
    def fail(*args, **kwargs):
        raise OSError("unavailable fixture")

    assert (
        report_cli.command_report(
            _args(),
            runtime_loader=RuntimeConfig,
            strategy_loader=StrategyConfig,
            snapshot_builder=fail,
        )
        == 2
    )
    assert "Local report unavailable" in capsys.readouterr().err

    from simple_ai_trading import cli

    monkeypatch.setattr(cli, "_account_overview_lines", fail)
    snapshot = report_cli.build_dashboard_snapshot(
        RuntimeConfig(),
        StrategyConfig(),
        with_account=True,
        artifact_loader=lambda **kwargs: [],
    )
    assert snapshot.account_lines == ["Account balances failed: unavailable fixture"]


def test_report_only_reads_visible_artifacts(tmp_path: Path) -> None:
    artifacts = [tmp_path / f"{i}.json" for i in range(10)]
    seen = []
    snapshot = report_cli.build_dashboard_snapshot(
        RuntimeConfig(),
        StrategyConfig(),
        with_account=False,
        artifact_loader=lambda **kwargs: artifacts,
        preview_loader=lambda path: seen.append(path) or path.name,
    )
    assert seen == artifacts[:3]
    assert snapshot.artifacts == [path.name for path in artifacts[:3]]


def test_default_local_report_uses_existing_artifact_and_profile(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from simple_ai_trading.config import save_runtime

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(symbol="ETHUSDC"))
    data = tmp_path / "data"
    data.mkdir()
    (data / "latest.json").write_text(
        '{"command":"backtest","symbol":"ETHUSDC"}', encoding="utf-8"
    )
    assert report_cli.command_report(_args()) == 0
    captured = capsys.readouterr()
    assert "latest.json command=backtest symbol=ETHUSDC" in captured.out
    assert "Readiness report (fix)" in captured.out
    assert captured.err == ""


def test_legacy_report_retains_single_configuration_observation(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from simple_ai_trading import cli

    monkeypatch.chdir(tmp_path)
    runtime = RuntimeConfig(symbol="ETHUSDC")
    strategy = StrategyConfig()
    calls = []

    def read_runtime(**kwargs):
        calls.append(("runtime", kwargs))
        return runtime

    def read_strategy(**kwargs):
        calls.append(("strategy", kwargs))
        return strategy

    def readiness(**kwargs):
        assert kwargs["runtime"] is runtime
        assert kwargs["strategy"] is strategy
        return False, ["[fix] training data: missing"]

    monkeypatch.setattr(cli, "load_runtime", read_runtime)
    monkeypatch.setattr(cli, "load_strategy", read_strategy)
    monkeypatch.setattr(cli, "_readiness_report", readiness)
    assert cli.command_report(_args()) == 0
    assert calls == [("runtime", {"strict": True}), ("strategy", {"strict": True})]
    assert "ETHUSDC" in capsys.readouterr().out
