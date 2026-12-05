"""Local market-data health diagnostics for the installed CLI."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import sqlite3
import sys

from .config import load_runtime
from .data_coverage import iso_utc
from .intervals import interval_milliseconds, utc_month_window, validate_interval
from .market_data import parse_market_integer
from .market_history_health import (
    archives_overlapping_window,
    assess_market_history,
    normalize_coverage_threshold,
)
from .market_store import MarketDataStore
from .types import RuntimeConfig


def command_data_health(
    args: argparse.Namespace,
    *,
    runtime: RuntimeConfig | None = None,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
) -> int:
    """Print retained market-data health from one local read snapshot.

    Args:
        args: Parsed database, series, inclusive epoch millisecond bounds,
            native candle interval, coverage threshold and output options.
        runtime: Runtime preferences already loaded by a calling adapter.
        runtime_loader: Optional profile loader used when runtime is absent.

    Returns:
        Zero when all selected series qualify, or two when health blocks.
        Invalid configuration, market or interval blocks before opening SQLite.
        A series with invalid retained values reports its own failure.
    """
    try:
        if runtime is None:
            runtime = (runtime_loader or load_runtime)()
        market_filter = getattr(args, "market", None) or runtime.market_type
        interval_filter = getattr(args, "interval", None) or runtime.interval
        raw_symbols = str(getattr(args, "symbols", "") or "").strip()
        symbols = list(
            dict.fromkeys(
                item.strip().upper() for item in raw_symbols.split(",") if item.strip()
            )
        )
        if not symbols and (
            selected := str(getattr(args, "symbol", None) or "").strip()
        ):
            symbols = [selected.upper()]
        min_rows = max(0, int(getattr(args, "min_rows", 0) or 0))
        requested_coverage = getattr(args, "min_coverage_ratio", None)
        max_gap_count = max(0, int(getattr(args, "max_gap_count", 0) or 0))
        require_verified_checksum = bool(
            getattr(args, "require_verified_checksum", False)
        )
        db_path = Path(getattr(args, "db", "data/market_data.sqlite"))
        start_ms = getattr(args, "start_ms", None)
        end_ms = getattr(args, "end_ms", None)

        if market_filter not in ("spot", "futures"):
            raise ValueError("market must be spot or futures")
        if start_ms is not None:
            start_ms = parse_market_integer(start_ms, field="start-ms")
        if end_ms is not None:
            end_ms = parse_market_integer(end_ms, field="end-ms")
        if start_ms is not None and end_ms is not None and start_ms > end_ms:
            raise ValueError("start-ms must be earlier than or equal to end-ms")
        if interval_filter == "1M":
            utc_month_window(start_ms, end_ms, on_close=False)
        min_coverage_ratio = normalize_coverage_threshold(
            0.995 if requested_coverage is None else requested_coverage
        )
        step_ms = interval_milliseconds(interval_filter)
        validate_interval(interval_filter, market_filter)
    except (OSError, ValueError) as exc:
        print(f"data-health failed: {exc}", file=sys.stderr)
        return 2

    items: list[dict[str, object]] = []
    database_issue = ""
    try:
        if db_path.is_file():
            with (
                MarketDataStore(db_path, read_only=True) as store,
                store.read_snapshot(),
            ):
                if not symbols:
                    symbols = store.candle_symbols(market_filter, interval_filter)
                for symbol in symbols:
                    try:
                        quality, archives = store.coverage_with_archives(
                            symbol,
                            market_filter,
                            interval_filter,
                            step_ms,
                            start_ms=start_ms,
                            end_ms=end_ms,
                        )
                        assessment = assess_market_history(
                            quality,
                            archives_overlapping_window(
                                archives, start_ms=start_ms, end_ms=end_ms
                            ),
                            min_rows=min_rows,
                            min_coverage_ratio=min_coverage_ratio,
                            max_gap_count=max_gap_count,
                            require_verified_checksum=require_verified_checksum,
                        )
                    except ValueError as exc:
                        database_issue = "database_read_failed"
                        items.append(
                            {
                                "status": "block",
                                "symbol": symbol,
                                "market_type": market_filter,
                                "interval": interval_filter,
                                "rows": None,
                                "expected_rows": None,
                                "first_open_time": None,
                                "last_open_time": None,
                                "first_utc": "",
                                "last_utc": "",
                                "coverage_ratio": None,
                                "gap_count": None,
                                "archive_status_counts": None,
                                "checksum_status_counts": None,
                                "completed_verified_archive_count": None,
                                "verified_native_archive_rows": None,
                                "reasons": [database_issue],
                                "warnings": [str(exc)],
                            }
                        )
                        continue
                    items.append(
                        {
                            "status": assessment.status,
                            "symbol": quality.coverage.symbol,
                            "market_type": quality.coverage.market_type,
                            "interval": quality.coverage.interval,
                            "rows": quality.coverage.count,
                            "expected_rows": quality.expected_count,
                            "first_open_time": quality.coverage.first_open_time,
                            "last_open_time": quality.coverage.last_open_time,
                            "first_utc": iso_utc(
                                quality.coverage.first_open_time,
                                include_subseconds=True,
                            )
                            or "",
                            "last_utc": iso_utc(
                                quality.coverage.last_open_time, include_subseconds=True
                            )
                            or "",
                            "coverage_ratio": quality.coverage_ratio,
                            "gap_count": quality.gap_count,
                            "archive_status_counts": assessment.archive_status_counts,
                            "checksum_status_counts": assessment.checksum_status_counts,
                            "completed_verified_archive_count": assessment.completed_verified_archive_count,
                            "verified_native_archive_rows": assessment.verified_native_archive_rows,
                            "reasons": list(assessment.reasons),
                            "warnings": list(assessment.warnings),
                        }
                    )
        else:
            database_issue = "database_unavailable"
    except (OSError, sqlite3.Error, ValueError):
        items.clear()
        database_issue = "database_read_failed"

    overall_status = (
        "ok" if items and all(item["status"] == "ok" for item in items) else "block"
    )
    payload = {
        "status": overall_status,
        "db": str(db_path),
        "market_type": market_filter,
        "interval": interval_filter,
        "symbol_count": len(items),
        "min_rows": min_rows,
        "min_coverage_ratio": min_coverage_ratio,
        "max_gap_count": max_gap_count,
        "require_verified_checksum": require_verified_checksum,
        "items": items,
    }
    has_requested_window = start_ms is not None or end_ms is not None
    if has_requested_window:
        payload.update(requested_start_ms=start_ms, requested_end_ms=end_ms)
    if database_issue:
        payload["reasons"] = [database_issue]
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            "data-health: "
            f"status={overall_status} symbols={len(items)} market={market_filter} interval={interval_filter} "
            f"min_rows={min_rows} min_coverage={min_coverage_ratio:.4f} max_gaps={max_gap_count}"
        )
        if has_requested_window:
            print(f"requested candle opens start_ms={start_ms} end_ms={end_ms}")
        if database_issue and not items:
            print(f"warning: {database_issue}", file=sys.stderr)
        for item in items:
            if item["rows"] is None:
                print(f"{item['symbol']} {item['status']} rows=unavailable")
            else:
                print(
                    f"{item['symbol']} {item['status']} rows={item['rows']} "
                    f"coverage={float(item['coverage_ratio']):.4f} gaps={item['gap_count']} "
                    f"checksum={item['checksum_status_counts']}"
                )
            for reason in item["reasons"]:
                print(f"warning: {item['symbol']} {reason}", file=sys.stderr)
            for warning in item.get("warnings", []):
                print(f"warning: {item['symbol']} {warning}", file=sys.stderr)
    return 0 if overall_status == "ok" else 2
