"""Local readiness command with a lightweight configuration and input boundary."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
import sys

from .config import load_runtime, load_strategy
from .market_data import Candle, load_candle_json
from .types import RuntimeConfig, StrategyConfig


def load_readiness_candles(path: str, *, label: str) -> list[Candle] | None:
    """Load the selected local readiness input without numerical handlers.

    Args:
        path: JSON candle file path.
        label: Diagnostic prefix for an unreadable or invalid input.

    Returns:
        The retained records, or None when reading fails.
    """
    try:
        return load_candle_json(path, require_volume=True, reject_invalid_rows=True)
    except (OSError, ValueError) as exc:
        print(f"{label}: {exc}", file=sys.stderr)
        return None


def command_audit(
    args: argparse.Namespace,
    *,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    strategy_loader: Callable[[], StrategyConfig] | None = None,
    candle_loader: Callable[..., list[Candle] | None] = load_readiness_candles,
) -> int:
    """Evaluate a local candle file, model and risk configuration.

    Args:
        args: Parsed local candle and model artifact paths.
        runtime_loader: Optional selected runtime profile adapter.
        strategy_loader: Optional selected strategy profile adapter.
        candle_loader: Local candle reader and failure reporter.

    Returns:
        Zero when no blocking audit check remains, or two on an unavailable
        input, invalid configuration or failed readiness check.
    """
    try:
        runtime = (
            load_runtime(strict=True) if runtime_loader is None else runtime_loader()
        )
        strategy = (
            load_strategy(strict=True) if strategy_loader is None else strategy_loader()
        )
    except (OSError, ValueError, TypeError):
        print("Local configuration is unavailable.", file=sys.stderr)
        return 2
    candles = candle_loader(args.input, label="Audit data load failed")
    if candles is None:
        return 2

    from .audit import build_audit_report, render_audit_report

    try:
        report = build_audit_report(
            candles, runtime, strategy, model_path=Path(args.model)
        )
        rendered = render_audit_report(report)
    except (OSError, ValueError, ArithmeticError, RuntimeError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 2
    print(rendered)
    return 0 if report.ok else 2
