"""Operator boundary for public microstructure capture and catalog publication."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
from typing import TYPE_CHECKING

from .config import load_runtime
from .microstructure_validation import (
    normalize_capture_symbols,
    validate_capture_window,
)
from .types import RuntimeConfig

if TYPE_CHECKING:
    from .market_store import MarketDataStore
    from .microstructure_data import MicrostructureCaptureResult


def command_microstructure_capture(
    args: argparse.Namespace,
    *,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    capture_loader: Callable[..., MicrostructureCaptureResult] | None = None,
    store_factory: Callable[[str], MarketDataStore] | None = None,
) -> int:
    """Validate, run and catalog a selected public USD-M capture.

    Args:
        args: Parsed symbols, duration, timeout, output, catalog and format.
        runtime_loader: Optional saved-profile adapter for default symbols.
        capture_loader: Optional public stream capture adapter.
        store_factory: Optional owned market catalog constructor.

    Returns:
        Zero for a passing fully registered capture, or two for invalid
        inputs, unavailable conversion, failed capture or failed registration.
    """
    try:
        duration, timeout = validate_capture_window(
            getattr(args, "seconds", 60.0), getattr(args, "timeout", 10.0)
        )
        raw_symbols = str(getattr(args, "symbols", "") or "")
        requested = tuple(
            item.strip() for item in raw_symbols.split(",") if item.strip()
        )
        if not requested:
            runtime = (
                load_runtime(strict=True)
                if runtime_loader is None
                else runtime_loader()
            )
            requested = runtime.symbols
        symbols = normalize_capture_symbols(requested)
        output_root = Path(getattr(args, "output_root", "data/microstructure"))
        catalog_db = Path(getattr(args, "db", "data/market_data.sqlite"))
        if (
            (output_root.exists() and not output_root.is_dir())
            or catalog_db.is_dir()
            or output_root.resolve().is_relative_to(catalog_db.resolve())
        ):
            raise ValueError(
                "capture output directory and catalog database must be distinct"
            )
    except (OSError, TypeError, ValueError) as exc:
        print(f"microstructure-capture: {exc}", file=sys.stderr)
        return 2

    convert = bool(getattr(args, "convert", True))
    json_mode = bool(getattr(args, "json", False))
    if convert and importlib.util.find_spec("hftbacktest") is None:
        if sys.version_info >= (3, 14):
            message = (
                "Locked HftBacktest conversion supports Python 3.11 through 3.13. "
                "Use --no-convert to capture raw data on this interpreter."
            )
        else:
            message = (
                "microstructure-capture requires the microstructure extra: "
                "python -m pip install -e .[microstructure]"
            )
        print(message, file=sys.stderr)
        return 2
    if capture_loader is None:
        from .microstructure_data import capture_binance_futures_microstructure

        capture_loader = capture_binance_futures_microstructure

    def progress(completed: float, total: float) -> None:
        if not json_mode:
            print(
                f"microstructure-capture stream: {completed:.0f}/{total:.0f}s",
                flush=True,
            )

    try:
        result = capture_loader(
            symbols,
            duration_seconds=duration,
            output_root=str(output_root),
            timeout_seconds=timeout,
            convert=convert,
            progress=progress,
        )
        payload = result.asdict()
        json.dumps(payload, allow_nan=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"microstructure-capture failed: {exc}", file=sys.stderr)
        return 2

    if store_factory is None:
        from .market_store import MarketDataStore

        store_factory = MarketDataStore
    try:
        with store_factory(str(catalog_db)) as store:
            catalog_changes = store.record_microstructure_capture(payload)
    except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
        print(
            f"microstructure-capture catalog registration failed: {exc}",
            file=sys.stderr,
        )
        print(f"retained manifest={result.manifest_path}", file=sys.stderr)
        return 2
    payload["catalog_changes"] = int(catalog_changes)
    payload["catalog_db"] = str(catalog_db)
    if json_mode:
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(
            "microstructure-capture: "
            f"status={result.status} capture_id={result.capture_id} "
            f"symbols={len(result.evidence)} catalog_changes={catalog_changes}"
        )
        for item in result.evidence:
            print(
                f"  {item.symbol}: raw_messages={item.raw_messages} depth_messages={item.depth_messages} "
                f"trades={item.trade_messages} bbo={item.book_ticker_messages} "
                f"gaps={item.sequence_gap_count} invalid={item.invalid_event_count} "
                f"normalized_rows={item.normalized_rows} replay={item.replay_smoke_passed}"
            )
            if item.error:
                print(f"    error={item.error}", file=sys.stderr)
        if result.errors:
            for error in result.errors:
                print(f"warning: {error}", file=sys.stderr)
        print(f"manifest={result.manifest_path}")
    return 0 if result.status == "pass" else 2
