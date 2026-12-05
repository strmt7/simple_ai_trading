from __future__ import annotations

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from simple_ai_trading import readiness_cli
from simple_ai_trading.types import RuntimeConfig, StrategyConfig


def _report(
    tmp_path: Path,
    *,
    metric_changes=None,
    drift_changes=None,
    rows=None,
    row_failure: bool = False,
    connection_loader=None,
    online: bool = False,
):
    data = tmp_path / "candles.json"
    model_path = tmp_path / "model.json"
    data.write_text("[]", encoding="utf-8")
    model_path.write_text("{}", encoding="utf-8")
    model = SimpleNamespace(
        feature_dim=1,
        **(metric_changes or {}),
    )
    drift = SimpleNamespace(
        **(
            {"status": "ok", "max_abs_z": 0.2, "outlier_fraction": 0.0, "warnings": []}
            | (drift_changes or {})
        )
    )

    def build_rows(*_args):
        if row_failure:
            raise ValueError("rows not available")
        return [object()] if rows is None else rows

    return readiness_cli.build_readiness_report(
        input_path=str(data),
        model_path=str(model_path),
        online=online,
        runtime_loader=lambda: RuntimeConfig(),
        strategy_loader=lambda: StrategyConfig(),
        candle_loader=lambda *_args, **_kwargs: [object()] * 80,
        model_loader=lambda *_args: (model, "runtime"),
        rows_builder=build_rows,
        drift_builder=lambda *_args: drift,
        connection_loader=connection_loader,
    )


@pytest.mark.parametrize(
    ("metrics", "label"),
    [
        ({"quality_score": math.nan}, "model quality"),
        ({"quality_score": math.inf}, "model quality"),
        ({"quality_score": True}, "model quality"),
        ({"quality_score": "0.9"}, "model quality"),
        ({"quality_score": 1.01}, "model quality"),
        ({"probability_brier_after": -0.1}, "probability calibration"),
        ({"probability_brier_after": math.nan}, "probability calibration"),
        (
            {"probability_brier_after": 0.1, "probability_ece_after": -0.1},
            "probability calibration",
        ),
        (
            {"probability_brier_after": 0.1, "probability_ece_after": math.inf},
            "probability calibration",
        ),
        (
            {"probability_brier_after": 0.1, "probability_temperature": 0.0},
            "probability calibration",
        ),
        (
            {"probability_brier_after": 0.1, "probability_temperature": math.inf},
            "probability calibration",
        ),
        ({"probability_ece_after": 0.1}, "probability calibration"),
    ],
)
def test_readiness_rejects_invalid_model_metrics(
    tmp_path: Path, metrics, label
) -> None:
    ok, lines = _report(tmp_path, metric_changes=metrics)
    assert not ok
    assert any(line.startswith(f"[fix] {label}:") for line in lines)


def test_readiness_accepts_finite_calibration_and_quality(tmp_path: Path) -> None:
    ok, lines = _report(
        tmp_path,
        metric_changes={
            "quality_score": 0.75,
            "quality_warnings": [],
            "probability_brier_after": 0.2,
            "probability_ece_after": 0.1,
            "probability_temperature": 1.5,
        },
    )
    assert ok
    assert any(line.startswith("[ok] model quality:") for line in lines)
    assert any(line.startswith("[ok] probability calibration:") for line in lines)


@pytest.mark.parametrize(
    "change",
    [
        {"max_abs_z": math.inf},
        {"max_abs_z": -1.0},
        {"outlier_fraction": math.nan},
        {"outlier_fraction": 1.1},
        {"status": "unknown"},
    ],
)
def test_readiness_rejects_invalid_drift_evidence(tmp_path: Path, change) -> None:
    ok, lines = _report(tmp_path, drift_changes=change)
    assert not ok
    assert any(line.startswith("[fix] feature drift:") for line in lines)


def test_readiness_requires_rows_and_bounds_feature_errors(tmp_path: Path) -> None:
    ok, lines = _report(tmp_path, rows=[])
    assert not ok
    assert any("no model-compatible feature rows" in line for line in lines)
    ok, lines = _report(tmp_path, row_failure=True)
    assert not ok
    assert any(
        "feature drift: unavailable: rows not available" in line for line in lines
    )


def test_readiness_reports_invalid_model_diagnostics(tmp_path: Path) -> None:
    ok, lines = _report(
        tmp_path, metric_changes={"quality_score": 0.7, "quality_warnings": 4}
    )
    assert not ok
    assert any(line.startswith("[fix] model diagnostics:") for line in lines)


def test_readiness_only_uses_online_adapter_when_requested(
    tmp_path: Path, monkeypatch
) -> None:
    from simple_ai_trading import cli

    calls = []

    def observed(_runtime):
        calls.append("online")
        return SimpleNamespace(
            credentials="valid", text="synthetic connection diagnostic"
        )

    monkeypatch.setattr(cli, "_connection_status", observed)
    assert _report(tmp_path, online=False)[0]
    assert calls == []
    ok, lines = _report(tmp_path, online=True)
    assert ok
    assert calls == ["online"]
    assert "[ok] exchange connectivity: synthetic connection diagnostic" in lines

    def fail(_runtime):
        raise OSError("offline fixture")

    ok, lines = _report(tmp_path, online=True, connection_loader=fail)
    assert not ok
    assert "[fix] exchange connectivity: unavailable: offline fixture" in lines


def test_readiness_local_configuration_failure_before_file_reads(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from simple_ai_trading.types import config_paths

    monkeypatch.setenv("HOME", str(tmp_path))
    config = config_paths()["strategy"]
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("[]", encoding="utf-8")
    assert (
        readiness_cli.command_doctor(
            argparse.Namespace(input="unused", model="unused", online=False)
        )
        == 2
    )
    captured = capsys.readouterr()
    assert captured.out == "Readiness report\n[fix] local configuration: unavailable\n"
    assert captured.err == ""


def test_default_doctor_adapters_read_actual_local_model(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from dataclasses import asdict
    import json

    from simple_ai_trading.config import save_runtime
    from simple_ai_trading.features import feature_signature, make_rows
    from simple_ai_trading.market_data import Candle
    from simple_ai_trading.model import TrainedModel, serialize_model

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(interval="1m"))
    strategy = StrategyConfig()
    candles = [
        Candle(
            i * 60_000,
            100 + i * 0.01,
            101 + i * 0.01,
            99 + i * 0.01,
            100 + i * 0.01,
            1,
            (i + 1) * 60_000 - 1,
        )
        for i in range(180)
    ]
    rows = make_rows(
        candles,
        *strategy.feature_windows,
        label_threshold=strategy.label_threshold,
        enabled_features=strategy.enabled_features,
    )
    dim = len(rows[0].features)
    model = tmp_path / "model.json"
    serialize_model(
        TrainedModel(
            weights=[0.0] * dim,
            bias=0.0,
            feature_dim=dim,
            epochs=1,
            feature_means=list(rows[0].features),
            feature_stds=[1000.0] * dim,
            feature_signature=feature_signature(
                *strategy.feature_windows,
                strategy.label_threshold,
                feature_version=strategy.feature_version,
                enabled_features=strategy.enabled_features,
            ),
        ),
        model,
    )
    data = tmp_path / "candles.json"
    data.write_text(
        json.dumps([asdict(candle) for candle in candles]), encoding="utf-8"
    )
    assert (
        readiness_cli.command_doctor(
            argparse.Namespace(input=str(data), model=str(model), online=False)
        )
        == 0
    )
    captured = capsys.readouterr()
    assert "[ok] model artifact" in captured.out
    assert "[ok] feature drift" in captured.out
    assert captured.err == ""
