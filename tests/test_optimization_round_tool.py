"""Tests for the optimization-round command wrapper."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools import optimization_round


def test_write_startup_status_before_heavy_optimization_imports(tmp_path):
    args = argparse.Namespace(
        docs_root=tmp_path / "docs",
        round_id="Round Startup Smoke",
        market="futures",
        interval="1s",
        objective="conservative",
        compute_backend="directml",
        require_gpu=True,
    )

    status_path = optimization_round._write_startup_status(args)
    payload = json.loads(status_path.read_text(encoding="utf-8"))

    assert status_path == tmp_path / "docs" / "round-startup-smoke" / "data" / "round-status.json"
    assert payload["phase"] == "process_startup"
    assert payload["status"] == "running"
    assert payload["compute_backend"] == "directml"
    assert payload["require_gpu"] is True


@pytest.mark.parametrize(
    ("bounds", "diagnostic"),
    [
        (["--data-start", "malformed-date"], "invalid evidence timestamp"),
        (
            ["--data-start", "2026-03-02", "--data-end", "2026-03-01"],
            "--data-start must be earlier than or equal to --data-end",
        ),
    ],
)
def test_invalid_optimization_window_stops_before_execution_setup(
    tmp_path: Path,
    bounds: list[str],
    diagnostic: str,
) -> None:
    docs_root = tmp_path / "round-docs"
    code = """
import sys
sys.path.insert(0, sys.argv[1])
for name in (
    "numpy", "scipy", "torch", "simple_ai_trading.api",
    "simple_ai_trading.optimization_evidence",
):
    sys.modules[name] = None
from tools import optimization_round
raise SystemExit(optimization_round.main(sys.argv[2:]))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            str(Path(__file__).resolve().parents[1]),
            "--docs-root",
            str(docs_root),
            "--compute-backend",
            "cpu",
            *bounds,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert diagnostic in result.stderr
    assert not docs_root.exists()
