"""Standalone external signal command with complete local input admission."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import math
from pathlib import Path
import random
import sys
import time
from threading import TIMEOUT_MAX
from typing import TYPE_CHECKING

from .config import load_runtime, load_strategy
from .market_data import parse_market_amount
from .types import RuntimeConfig, StrategyConfig, parse_configuration_integer

if TYPE_CHECKING:
    from .external_signals import ExternalSignalReport


def external_signal_cache_path(model_path: Path) -> Path:
    """Derive the signal cache adjacent to an explicitly selected model.

    Args:
        model_path: Selected model artifact path.

    Returns:
        The local signal cache path without opening either artifact.
    """
    return model_path.parent / "signals" / "external_signals.json"


def _selected(args: argparse.Namespace, option: str, default: object) -> object:
    value = getattr(args, option, None)
    return default if value is None else value


def _count(
    args: argparse.Namespace,
    option: str,
    default: int,
    lower: int,
    upper: int | None = None,
) -> int:
    try:
        value = parse_configuration_integer(_selected(args, option, default))
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"--{option.replace('_', '-')}: {exc}") from exc
    return max(lower, value if upper is None else min(upper, value))


def _amount(
    args: argparse.Namespace,
    option: str,
    default: float,
    lower: float,
    upper: float | None = None,
) -> float:
    try:
        value = parse_market_amount(_selected(args, option, default))
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"--{option.replace('_', '-')}: {exc}") from exc
    return max(lower, value if upper is None else min(upper, value))


def signal_collection_options(
    args: argparse.Namespace, runtime: RuntimeConfig, cfg: StrategyConfig
) -> dict[str, object]:
    """Resolve one validated collection configuration for the command.

    Args:
        args: Explicit signal observation and storage options.
        runtime: Selected runtime, supplying symbol and backend preferences.
        cfg: Strategy profile supplying optional provider and telemetry settings.

    Returns:
        Keyword arguments for the collector; explicit numeric zero is retained
        when the field's established lower bound permits it.
    """
    model_path = Path(getattr(args, "model", "data/model.json"))
    provider_jitter = _amount(
        args, "provider_jitter", cfg.external_signal_provider_jitter_seconds, 0.0
    )
    if provider_jitter > TIMEOUT_MAX:
        raise ValueError("--provider-jitter exceeds the supported timer range")
    return {
        "symbol": runtime.symbol,
        "cache_path": Path(
            getattr(args, "cache", None) or external_signal_cache_path(model_path)
        ),
        "ttl_seconds": _count(args, "ttl", 300, 0),
        "timeout_seconds": _amount(args, "timeout", 3.0, 0.1, 30.0),
        "max_adjustment": _amount(args, "max_adjustment", 0.04, 0.0, 0.20),
        "min_providers": _count(args, "min_providers", 2, 0, 120),
        "force_refresh": bool(getattr(args, "refresh", False)),
        "compute_backend": str(
            getattr(args, "compute_backend", None) or runtime.compute_backend or "auto"
        ),
        "short_reaction_refresh_seconds": _count(args, "short_reaction_refresh", 30, 1),
        "news_provider_limit": _count(
            args, "news_provider_limit", cfg.external_signal_news_provider_limit, 0
        ),
        "news_items_per_provider": _count(
            args,
            "news_items_per_provider",
            cfg.external_signal_news_items_per_provider,
            1,
        ),
        "news_provider_parallelism": _count(
            args, "provider_parallelism", cfg.external_signal_provider_parallelism, 1
        ),
        "news_provider_jitter_seconds": provider_jitter,
        "ollama_news_enabled": bool(
            _selected(args, "ollama_news", cfg.external_news_ai_enabled)
        ),
        "ollama_model": str(
            getattr(args, "ollama_model", None) or cfg.external_news_ai_model
        ),
        "ollama_url": str(
            getattr(args, "ollama_url", None) or cfg.external_news_ai_url
        ),
        "ollama_timeout_seconds": _amount(
            args, "ollama_timeout", cfg.external_news_ai_timeout_seconds, 0.1, 30.0
        ),
        "telemetry_path": None
        if getattr(args, "no_telemetry", False) or not cfg.telemetry_enabled
        else (getattr(args, "telemetry_db", None) or cfg.telemetry_db_path),
        "source_grade_max_age_hours": _amount(
            args,
            "source_grade_max_age_hours",
            cfg.source_grade_max_age_hours,
            0.0,
            8760.0,
        ),
    }


def _loop_options(
    args: argparse.Namespace, cfg: StrategyConfig
) -> tuple[int, float, float]:
    raw = _selected(args, "iterations", 0)
    iterations = parse_configuration_integer(raw)
    if iterations < 0:
        raise ValueError(
            "--iterations must be a nonnegative integer; zero runs until interrupted"
        )
    delay = _amount(args, "sleep", 60.0, 0.0)
    jitter = _amount(args, "jitter", cfg.external_signal_poll_jitter_seconds, 0.0)
    if not math.isfinite(delay + jitter) or delay + jitter > TIMEOUT_MAX:
        raise ValueError(
            "Signal polling interval and jitter exceed the supported timer range"
        )
    return iterations, delay, jitter


def _jittered_delay(delay: float, jitter: float) -> float:
    return delay + (random.SystemRandom().uniform(0.0, jitter) if jitter else 0.0)


def command_signals(
    args: argparse.Namespace,
    *,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    strategy_loader: Callable[[], StrategyConfig] | None = None,
    collector: Callable[..., ExternalSignalReport] | None = None,
    renderer: Callable[[ExternalSignalReport], str] | None = None,
    sleeper: Callable[[float], object] = time.sleep,
    jittered_delay: Callable[[float, float], float] = _jittered_delay,
) -> int:
    """Collect external signals only after validating the complete local request.

    Args:
        args: Collection, cache, output and optional polling options.
        runtime_loader: Optional selected-runtime adapter.
        strategy_loader: Optional selected-strategy adapter.
        collector: Optional collection adapter; default provider imports are lazy.
        renderer: Optional human-readable report adapter.
        sleeper: Delay adapter called only between polling iterations.
        jittered_delay: Adapter computing the interval with nonnegative jitter.

    Returns:
        The final collection status; two for invalid inputs or unavailable reports.
    """
    try:
        runtime = (
            load_runtime(strict=True) if runtime_loader is None else runtime_loader()
        )
        cfg = (
            load_strategy(strict=True) if strategy_loader is None else strategy_loader()
        )
        options = signal_collection_options(args, runtime, cfg)
        iterations, delay, jitter = _loop_options(args, cfg)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"External signal collection failed: {exc}", file=sys.stderr)
        return 2
    as_json = bool(getattr(args, "json", False))
    if collector is None or (renderer is None and not as_json):
        try:
            from .external_signals import (
                collect_external_signals,
                render_external_signal_report,
            )
        except (ImportError, OSError, RuntimeError) as exc:
            print(f"External signal collection failed: {exc}", file=sys.stderr)
            return 2
        collector = collector or collect_external_signals
        renderer = renderer or render_external_signal_report

    def run_once() -> int:
        try:
            report = collector(**options)
            if as_json:
                print(
                    json.dumps(
                        report.asdict(), indent=2, sort_keys=True, allow_nan=False
                    )
                )
            else:
                print(renderer(report))
            return 2 if report.status == "fail" else 0
        except Exception as exc:
            print(f"External signal collection failed: {exc}", file=sys.stderr)
            return 2

    if not getattr(args, "loop", False):
        return run_once()
    completed = 0
    code = 0
    try:
        while iterations == 0 or completed < iterations:
            code = run_once()
            completed += 1
            if iterations and completed >= iterations:
                break
            sleeper(jittered_delay(delay, jitter))
    except KeyboardInterrupt:  # pragma: no cover - manual operator stop path
        print("Signal loop stopped.")
    except (OSError, OverflowError, ValueError) as exc:
        print(f"Signal polling failed: {exc}", file=sys.stderr)
        return 2
    return code
