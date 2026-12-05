from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from simple_ai_trading.dashboard import (
    DashboardSnapshot,
    load_artifact_preview,
    render_dashboard,
)


def test_render_dashboard_includes_all_sections() -> None:
    snapshot = DashboardSnapshot(
        runtime={
            "symbol": "BTCUSDC",
            "interval": "15m",
            "market_type": "spot",
            "testnet": True,
            "dry_run": True,
            "validate_account": True,
            "api_key": "<redacted>",
            "api_secret": "<redacted>",
            "max_rate_calls_per_minute": 1100,
        },
        strategy={
            "signal_threshold": 0.58,
            "label_threshold": 0.001,
            "risk_per_trade": 0.01,
            "max_position_pct": 0.2,
            "stop_loss_pct": 0.02,
            "take_profit_pct": 0.03,
            "cooldown_minutes": 5,
            "max_trades_per_day": 24,
            "model_lookback": 250,
            "training_epochs": 250,
            "feature_windows": [10, 40],
        },
        artifacts=["train_run.json command=train symbol=BTCUSDC market=spot ts=1"],
        account_lines=["market=spot testnet=True", "BTC: free=1.0 locked=0.0"],
        notes=["note a", "note b"],
    )
    text = render_dashboard(snapshot)
    assert "Session" in text
    assert "Model" in text
    assert "Account" in text
    assert "Recent artifacts" in text
    assert "BTCUSDC" in text
    assert "note a" in text


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_load_artifact_preview_handles_unreadable_and_valid_json(
    tmp_path, encoding: str
) -> None:
    valid = tmp_path / "valid.json"
    valid.write_text(
        '{"command":"backtest","timestamp":123,"runtime":{"symbol":"BTCUSDC","market_type":"spot"}}',
        encoding=encoding,
    )
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{bad", encoding="utf-8")
    assert load_artifact_preview(valid).startswith("valid.json command=backtest")
    assert load_artifact_preview(invalid) == "invalid.json [unreadable]"


def test_load_artifact_preview_reports_decoder_recursion(tmp_path, monkeypatch) -> None:
    report = tmp_path / "older-backtest.json"
    depth = 20_000
    retained = '{"ignored":' + "[" * depth + "null" + "]" * depth + "}"
    report.write_text(retained, encoding="utf-8")

    def nesting_limit(document):
        assert document == retained
        raise RecursionError("synthetic JSON decoder recursion limit")

    monkeypatch.setattr(
        "simple_ai_trading.dashboard.json",
        SimpleNamespace(loads=nesting_limit, JSONDecodeError=json.JSONDecodeError),
    )

    assert load_artifact_preview(report) == "older-backtest.json [unreadable]"
    assert report.read_text(encoding="utf-8") == retained


@pytest.mark.parametrize("runtime", [None, [], "unexpected", 123])
def test_artifact_preview_rejects_nonobject_runtime(tmp_path, runtime) -> None:
    path = tmp_path / "malformed.json"
    path.write_text(json.dumps({"runtime": runtime}), encoding="utf-8")
    assert load_artifact_preview(path) == "malformed.json [invalid runtime]"


@pytest.mark.parametrize("field", ["command", "symbol", "market", "timestamp"])
def test_artifact_preview_rejects_container_metadata(tmp_path, field: str) -> None:
    path = tmp_path / "malformed.json"
    original = json.dumps({field: ["invalid"]})
    path.write_text(original, encoding="utf-8")

    assert load_artifact_preview(path) == "malformed.json [invalid metadata]"
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("field", ["symbol", "market_type"])
def test_artifact_preview_rejects_container_runtime_metadata(
    tmp_path, field: str
) -> None:
    path = tmp_path / "malformed.json"
    path.write_text(
        json.dumps({"runtime": {field: {"value": "invalid"}}}), encoding="utf-8"
    )

    assert load_artifact_preview(path) == "malformed.json [invalid metadata]"


@pytest.mark.parametrize(
    ("runtime", "environment"),
    [
        ({}, "unknown"),
        ({"testnet": False}, "unknown"),
        ({"testnet": "false", "demo": False}, "unknown"),
        ({"testnet": 1, "demo": False}, "unknown"),
        ({"testnet": True, "demo": True}, "conflicting"),
        ({"testnet": True}, "testnet"),
        ({"demo": True}, "demo"),
        ({"testnet": False, "demo": False}, "mainnet"),
    ],
)
def test_dashboard_does_not_invent_environment(runtime, environment) -> None:
    snapshot = DashboardSnapshot(runtime, {}, [], [], [])
    assert f"environment={environment} " in render_dashboard(snapshot)


def test_artifact_preview_has_exact_byte_budget_and_preserves_file(
    tmp_path, monkeypatch
) -> None:
    from simple_ai_trading import dashboard

    path = tmp_path / "large.json"
    retained = b'{"command":"backtest","timestamp":123}'
    path.write_bytes(retained)
    monkeypatch.setattr(dashboard, "MAX_ARTIFACT_PREVIEW_BYTES", len(retained))
    assert dashboard.load_artifact_preview(path).startswith(
        "large.json command=backtest"
    )
    monkeypatch.setattr(dashboard, "MAX_ARTIFACT_PREVIEW_BYTES", len(retained) - 1)

    def unexpected(_document):
        raise AssertionError("oversized report entered the JSON decoder")

    monkeypatch.setattr(dashboard, "json", SimpleNamespace(loads=unexpected))
    assert (
        dashboard.load_artifact_preview(path)
        == f"large.json [preview exceeds {len(retained) - 1} bytes]"
    )
    assert path.read_bytes() == retained


def test_recent_artifacts_orders_equal_times_and_handles_nonpositive_limits(
    tmp_path,
) -> None:
    import os

    from simple_ai_trading.dashboard import recent_artifacts

    for name in ("z.json", "a.json", "B.json"):
        path = tmp_path / name
        path.write_text("{}", encoding="utf-8")
        os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    assert [path.name for path in recent_artifacts(base_dir=tmp_path)] == [
        "a.json",
        "B.json",
        "z.json",
    ]
    assert recent_artifacts(base_dir=tmp_path, limit=0) == []
    assert recent_artifacts(base_dir=tmp_path, limit=-1) == []
