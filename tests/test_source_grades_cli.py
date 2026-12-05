from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simple_ai_trading import source_grades_cli
from simple_ai_trading.types import StrategyConfig


def _args(db: Path, **changes):
    return argparse.Namespace(
        **(
            {
                "db": str(db),
                "window_hours": 1,
                "ollama": False,
                "ollama_model": None,
                "ollama_url": None,
                "ollama_timeout": None,
                "json": True,
            }
            | changes
        )
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"window_hours": 0},
        {"window_hours": -1},
        {"window_hours": float("nan")},
        {"window_hours": float("inf")},
        {"window_hours": 1e300},
        {"ollama_timeout": float("nan")},
        {"ollama_timeout": -1},
    ],
)
def test_source_grade_command_rejects_invalid_input_before_service(
    tmp_path, capsys, changes
) -> None:
    db = tmp_path / "invalid.sqlite"

    def unexpected(**kwargs):
        raise AssertionError("invalid input opened telemetry")

    assert (
        source_grades_cli.command_source_grades(
            _args(db, **changes),
            strategy_loader=StrategyConfig,
            grade_loader=unexpected,
            renderer=lambda _run: "",
        )
        == 2
    )
    assert "Source grading failed" in capsys.readouterr().err
    assert not db.exists()


@pytest.mark.parametrize(
    "status,expected", [("ok", 0), ("warn", 0), ("empty", 2), ("unknown", 2)]
)
def test_source_grade_report_uses_explicit_zero_optional_timeout(
    tmp_path, capsys, status, expected
) -> None:
    calls = []

    def grade(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status=status, asdict=lambda: {"status": status})

    assert (
        source_grades_cli.command_source_grades(
            _args(tmp_path / "grades.sqlite", ollama=True, ollama_timeout=0),
            strategy_loader=StrategyConfig,
            grade_loader=grade,
            renderer=lambda _run: "",
        )
        == expected
    )
    assert calls[0]["ollama_timeout_seconds"] == 0.0
    assert calls[0]["ollama_enabled"] is True
    assert json.loads(capsys.readouterr().out)["status"] == status


def test_source_grade_command_rejects_nonfinite_report_and_storage_failure(
    tmp_path, capsys
) -> None:
    import sqlite3

    db = tmp_path / "grades.sqlite"

    def invalid(**kwargs):
        return SimpleNamespace(status="ok", asdict=lambda: {"metric": float("nan")})

    assert (
        source_grades_cli.command_source_grades(
            _args(db),
            strategy_loader=StrategyConfig,
            grade_loader=invalid,
            renderer=lambda _run: "",
        )
        == 2
    )
    assert "Source grading failed" in capsys.readouterr().err

    def failure(**kwargs):
        raise sqlite3.OperationalError("fixture write unavailable")

    assert (
        source_grades_cli.command_source_grades(
            _args(db),
            strategy_loader=StrategyConfig,
            grade_loader=failure,
            renderer=lambda _run: "",
        )
        == 2
    )
    assert "fixture write unavailable" in capsys.readouterr().err


def test_source_grade_default_service_commits_heuristic_receipts(
    tmp_path, monkeypatch, capsys
) -> None:
    import time

    from simple_ai_trading import source_grading
    from simple_ai_trading.telemetry_store import TradingTelemetryStore

    monkeypatch.setenv("HOME", str(tmp_path))

    def unexpected(*args, **kwargs):
        raise AssertionError("heuristic grading requested a provider")

    monkeypatch.setattr(source_grading, "_ai_grades", unexpected)
    db = tmp_path / "grades.sqlite"
    now = int(time.time() * 1000)
    with TradingTelemetryStore(db) as store:
        store.record_observation(
            kind="external_signal_component",
            source="fixture",
            payload={},
            observed_at_ms=now,
            horizon="short",
            score=0.2,
            confidence=0.5,
        )
    assert source_grades_cli.command_source_grades(_args(db)) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ai_status"] == "disabled"
    assert payload["graded_sources"] == 1
    with TradingTelemetryStore(db) as store:
        assert store.recent_grades()[0].asdict() == payload["grades"][0]


def test_source_grade_command_renders_default_human_report(
    tmp_path, monkeypatch, capsys
) -> None:
    import time

    from simple_ai_trading.telemetry_store import TradingTelemetryStore

    monkeypatch.setenv("HOME", str(tmp_path))
    db = tmp_path / "grades.sqlite"
    with TradingTelemetryStore(db) as store:
        store.record_observation(
            kind="external_signal_component",
            source="fixture",
            payload={},
            observed_at_ms=int(time.time() * 1000),
            horizon="short",
            score=0.2,
            confidence=0.5,
        )
    assert (
        source_grades_cli.command_source_grades(_args(db, json=False, ollama_timeout=0))
        == 0
    )
    captured = capsys.readouterr()
    assert "Source grade run" in captured.out
    assert "fixture" in captured.out
    assert captured.err == ""
