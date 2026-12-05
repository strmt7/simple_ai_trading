"""Standalone local telemetry source-grading operator command."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import sqlite3
import sys
from typing import TYPE_CHECKING

from .config import load_strategy
from .market_data import parse_market_amount
from .source_grading_contract import validate_source_grading_hours
from .types import StrategyConfig

if TYPE_CHECKING:
    from .source_grading import SourceGradeRun


def command_source_grades(
    args: argparse.Namespace,
    *,
    strategy_loader: Callable[[], StrategyConfig] | None = None,
    grade_loader: Callable[..., SourceGradeRun] | None = None,
    renderer: Callable[[SourceGradeRun], str] | None = None,
) -> int:
    """Grade the selected local telemetry window and render committed receipts.

    Args:
        args: Parsed database, observation window, optional grading and output options.
        strategy_loader: Optional selected strategy profile adapter.
        grade_loader: Optional source grade service adapter.
        renderer: Optional human-readable grade report adapter.

    Returns:
        Zero for a committed nonempty grade run, or two for invalid inputs,
        unavailable evidence, failed publication or an empty window.
    """
    try:
        cfg = (
            load_strategy(strict=True) if strategy_loader is None else strategy_loader()
        )
        raw_hours = getattr(args, "window_hours", None)
        hours = validate_source_grading_hours(
            cfg.source_grading_window_hours if raw_hours is None else raw_hours
        )
        raw_timeout = getattr(args, "ollama_timeout", None)
        timeout = parse_market_amount(
            cfg.external_news_ai_timeout_seconds if raw_timeout is None else raw_timeout
        )
        if timeout < 0:
            raise ValueError("source grading timeout must be finite and nonnegative")
    except (OSError, TypeError, ValueError) as exc:
        print(f"Source grading failed: {exc}", file=sys.stderr)
        return 2
    if grade_loader is None or renderer is None:
        from .source_grading import grade_sources, render_source_grade_run

        grade_loader = grade_loader or grade_sources
        renderer = renderer or render_source_grade_run
    try:
        run = grade_loader(
            db_path=getattr(args, "db", None) or cfg.telemetry_db_path,
            window_hours=hours,
            model=str(
                getattr(args, "ollama_model", None) or cfg.external_news_ai_model
            ),
            ollama_enabled=(
                bool(getattr(args, "ollama", None))
                if getattr(args, "ollama", None) is not None
                else cfg.source_grading_enabled
            ),
            ollama_url=str(
                getattr(args, "ollama_url", None) or cfg.external_news_ai_url
            ),
            ollama_timeout_seconds=0.0
            if timeout == 0
            else max(0.1, min(120.0, timeout)),
        )
        if getattr(args, "json", False):
            print(json.dumps(run.asdict(), indent=2, sort_keys=True, allow_nan=False))
        else:
            print(renderer(run))
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        sqlite3.Error,
        ArithmeticError,
    ) as exc:
        print(f"Source grading failed: {exc}", file=sys.stderr)
        return 2
    return 0 if run.status in {"ok", "warn"} else 2
