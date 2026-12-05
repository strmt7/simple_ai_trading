"""Standalone operator command for the existing native tick archive warehouse."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sys

from .assets import is_supported_major_symbol, normalize_symbols
from .binance_archive import ArchiveListingItem, list_archive_items
from .config import load_runtime
from .market_data import parse_market_amount, parse_market_integer
from .storage import paths_refer_to_same_file, write_json_atomic
from .types import RuntimeConfig


def parse_tick_utc_date(value: object, label: str) -> date:
    """Read an inclusive archive UTC date.

    Args:
        value: Date text supplied by the command.
        label: Option name included in diagnostics.

    Returns:
        Calendar date selected by the operator.

    Raises:
        ValueError: The value does not represent a calendar date.
    """
    try:
        return datetime.strptime(str(value), "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"{label} must be YYYY-MM-DD") from exc


def _validate_warehouse_output(warehouse: Path, output: Path | None) -> None:
    """Keep generated reports separate from an owned warehouse and its companions.

    Args:
        warehouse: Selected persistent DuckDB database.
        output: Optional requested JSON output path.

    Raises:
        ValueError: The output overlaps the database, WAL, writer lock
            or DuckDB temporary directory.
    """
    if output is not None and (
        output.resolve().is_relative_to(Path(str(warehouse) + ".tmp").resolve())
        or any(
            paths_refer_to_same_file(output, owned)
            for owned in (
                warehouse,
                Path(str(warehouse) + ".wal"),
                warehouse.with_suffix(warehouse.suffix + ".writer.lock"),
            )
        )
    ):
        raise ValueError(
            "output must not overwrite the warehouse or its companion files"
        )


def _write_report(
    output: Path | None,
    payload: dict[str, object],
    writer: Callable[..., None],
    *,
    label: str,
) -> bool:
    """Publish a complete plan without replacing the warehouse or partial output.

    Args:
        output: Validated optional operator plan destination.
        payload: Complete selected archive plan.
        writer: Atomic JSON publication adapter.
        label: Command and report name included in failure diagnostics.

    Returns:
        True when no output was requested or publication succeeded.
    """
    if output is None:
        return True
    try:
        writer(output, payload, indent=2, sort_keys=True, allow_nan=False)
    except (OSError, TypeError, ValueError) as exc:
        print(f"{label} publication failed: {exc}", file=sys.stderr)
        return False
    return True


def _print_json(
    payload: dict[str, object], *, label: str = "tick-archive-sync"
) -> bool:
    """Emit one complete finite JSON report.

    Args:
        payload: Generated tick archive plan, ingestion or audit report.
        label: Command name included in failure diagnostics.

    Returns:
        True when the complete report was serialized and printed.
    """
    try:
        encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        print(f"{label} report failed: {exc}", file=sys.stderr)
        return False
    print(encoded)
    return True


def _valid_listing_sizes(item: ArchiveListingItem) -> bool:
    """Check the exact positive ZIP and checksum object sizes.

    Args:
        item: Official listing observation for a dated archive.

    Returns:
        True only when both object sizes are positive storage-range integers.
    """
    try:
        return (
            parse_market_integer(item.size_bytes, field="ZIP bytes") > 0
            and parse_market_integer(item.checksum_size_bytes, field="checksum bytes")
            > 0
        )
    except (AttributeError, ValueError):
        return False


def command_tick_archive_sync(
    args: argparse.Namespace,
    *,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    listing_loader: Callable[..., list[ArchiveListingItem]] | None = None,
    date_parser: Callable[[object, str], date] = parse_tick_utc_date,
    report_writer: Callable[..., None] = write_json_atomic,
) -> int:
    """Plan or ingest the existing official USD-M tick corpus.

    Args:
        args: Parsed series, UTC dates, warehouse, byte cap and output options.
        runtime_loader: Optional saved profile loader for default symbols.
        listing_loader: Optional official listing observation adapter.
        date_parser: Parser for inclusive UTC archive dates.
        report_writer: Atomic plan report publication adapter.

    Returns:
        Zero for a qualifying plan or complete ingestion, or two for
        invalid inputs, incomplete inventory or failed publication.
    """
    runtime_loader = runtime_loader or load_runtime
    listing_loader = listing_loader or list_archive_items
    try:
        try:
            timeout_seconds = parse_market_amount(getattr(args, "timeout", 240.0))
        except ValueError as exc:
            raise ValueError("--timeout must be finite and positive") from exc
        if timeout_seconds <= 0:
            raise ValueError("--timeout must be finite and positive")
        try:
            max_planned_gb = parse_market_amount(getattr(args, "max_planned_gb", 500.0))
        except ValueError as exc:
            raise ValueError(
                "--max-planned-gb must be finite and non-negative"
            ) from exc
        if max_planned_gb < 0 or not math.isfinite(max_planned_gb * 1024**3):
            raise ValueError("--max-planned-gb must be finite and non-negative")
        listing_timeout = max(1, min(60, int(timeout_seconds)))
        warehouse_path = Path(getattr(args, "warehouse", "data/microstructure.duckdb"))
        raw_output = getattr(args, "plan_output", None)
        plan_output = Path(str(raw_output)) if raw_output else None
        try:
            _validate_warehouse_output(warehouse_path, plan_output)
        except ValueError as exc:
            raise ValueError(f"plan {exc}") from exc
    except (OSError, ValueError) as exc:
        print(f"tick-archive-sync: {exc}", file=sys.stderr)
        return 2

    raw_symbols = str(getattr(args, "symbols", "") or "")
    symbols = tuple(
        dict.fromkeys(
            item.strip().upper() for item in raw_symbols.split(",") if item.strip()
        )
    )
    if not symbols:
        try:
            symbols = tuple(dict.fromkeys(runtime_loader().symbols))
        except (OSError, ValueError) as exc:
            print(f"tick-archive-sync: {exc}", file=sys.stderr)
            return 2
    if not symbols or any(not is_supported_major_symbol(symbol) for symbol in symbols):
        print(
            "tick-archive-sync requires supported BTC, ETH or SOL symbols",
            file=sys.stderr,
        )
        return 2
    data_types = tuple(
        dict.fromkeys(
            item.strip()
            for item in str(getattr(args, "data_types", "") or "").split(",")
            if item.strip()
        )
    )
    full_history = bool(getattr(args, "full_history", False))
    available_only = bool(getattr(args, "available_only", False)) or full_history
    plan_only = bool(getattr(args, "plan_only", False))
    start_value = getattr(args, "start_date", None)
    end_value = getattr(args, "end_date", None)
    if full_history and (start_value or end_value):
        print(
            "tick-archive-sync: --full-history cannot be combined with "
            "--start-date or --end-date",
            file=sys.stderr,
        )
        return 2
    if not full_history and (not start_value or not end_value):
        print(
            "tick-archive-sync: provide both --start-date and --end-date or "
            "use --full-history",
            file=sys.stderr,
        )
        return 2
    start = None
    end = None
    requested_periods: set[str] | None = None
    if not full_history:
        try:
            start = date_parser(start_value, "start-date")
            end = date_parser(end_value, "end-date")
        except ValueError as exc:
            print(f"tick-archive-sync: {exc}", file=sys.stderr)
            return 2
        if start > end:
            print(
                "tick-archive-sync: start-date must not be after end-date",
                file=sys.stderr,
            )
            return 2
        requested_periods = {
            (start + timedelta(days=offset)).isoformat()
            for offset in range((end - start).days + 1)
        }
    import duckdb
    import requests

    from .microstructure_warehouse import (
        MicrostructureWarehouse,
        SUPPORTED_TICK_ARCHIVES,
        TickArchiveIngestResult,
        create_archive_http_session,
    )

    unsupported = sorted(set(data_types) - set(SUPPORTED_TICK_ARCHIVES))
    if not data_types or unsupported:
        detail = ",".join(unsupported) if unsupported else "missing"
        print(f"tick-archive-sync unsupported data types: {detail}", file=sys.stderr)
        return 2
    recoverable_errors = (
        OSError,
        RuntimeError,
        ValueError,
        requests.RequestException,
        duckdb.Error,
    )

    plan: list[tuple[str, str, object]] = []
    missing: list[dict[str, str]] = []
    coverage: list[dict[str, object]] = []
    try:
        for symbol in symbols:
            for data_type in data_types:
                items = listing_loader(
                    symbol=symbol,
                    interval="tick",
                    market_type="futures",
                    cadence="daily",
                    data_type=data_type,
                    timeout=listing_timeout,
                    remember_items=False,
                )
                incomplete_object_metadata = [
                    item.period
                    for item in items
                    if (
                        not _valid_listing_sizes(item)
                        or not str(getattr(item, "last_modified", "") or "")
                        or not str(getattr(item, "etag", "") or "")
                        or not str(getattr(item, "checksum_last_modified", "") or "")
                        or not str(getattr(item, "checksum_etag", "") or "")
                    )
                ]
                if incomplete_object_metadata:
                    raise ValueError(
                        f"{symbol} {data_type} official listing lacks ZIP/CHECKSUM "
                        f"metadata for {incomplete_object_metadata[0]}"
                    )
                by_period = {item.period: item for item in items}
                official_calendar_gaps: list[str] = []
                if by_period:
                    calendar_cursor = datetime.strptime(
                        min(by_period), "%Y-%m-%d"
                    ).date()
                    calendar_end = datetime.strptime(max(by_period), "%Y-%m-%d").date()
                    while calendar_cursor <= calendar_end:
                        calendar_period = calendar_cursor.isoformat()
                        if calendar_period not in by_period:
                            official_calendar_gaps.append(calendar_period)
                        calendar_cursor += timedelta(days=1)
                selected_periods = (
                    sorted(by_period)
                    if requested_periods is None
                    else sorted(requested_periods)
                )
                selected_items = []
                for period in selected_periods:
                    item = by_period.get(period)
                    if item is None:
                        missing.append(
                            {
                                "symbol": symbol,
                                "data_type": data_type,
                                "period": period,
                            }
                        )
                    else:
                        selected_items.append(item)
                        plan.append((symbol, data_type, item))
                coverage.append(
                    {
                        "symbol": symbol,
                        "data_type": data_type,
                        "available_files": len(items),
                        "available_first_period": min(by_period) if by_period else None,
                        "available_last_period": max(by_period) if by_period else None,
                        "official_calendar_gap_count": len(official_calendar_gaps),
                        "official_calendar_gaps": official_calendar_gaps,
                        "selected_files": len(selected_items),
                        "selected_first_period": (
                            selected_items[0].period if selected_items else None
                        ),
                        "selected_last_period": (
                            selected_items[-1].period if selected_items else None
                        ),
                        "selected_bytes": sum(
                            int(item.size_bytes) for item in selected_items
                        ),
                    }
                )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"tick-archive-sync planning failed: {exc}", file=sys.stderr)
        return 2
    plan.sort(key=lambda value: (value[0], value[1], value[2].period))
    json_mode = bool(getattr(args, "json", False))
    planned_bytes = sum(int(item.size_bytes) for _, _, item in plan)
    plan_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "truth_basis": "official_binance_data_vision_s3_listing",
        "status": ("ok" if plan and (available_only or not missing) else "incomplete"),
        "plan_only": plan_only,
        "full_history": full_history,
        "available_only": available_only,
        "warehouse": str(warehouse_path),
        "symbols": list(symbols),
        "data_types": list(data_types),
        "start_date": start.isoformat() if start is not None else None,
        "end_date": end.isoformat() if end is not None else None,
        "planned_files": len(plan),
        "planned_bytes": planned_bytes,
        "planned_gb": planned_bytes / 1024**3,
        "max_planned_gb": max_planned_gb,
        "coverage": coverage,
        "missing": missing,
    }
    if plan_only:
        plan_inventory_snapshots: list[dict[str, object]] = []
        inventory_errors: list[dict[str, str]] = []
        if full_history:
            try:
                with MicrostructureWarehouse(
                    str(warehouse_path),
                    cache_root=str(getattr(args, "cache_root", "data/archive-cache")),
                    memory_limit=str(getattr(args, "memory_limit", "8GB")),
                    threads=int(getattr(args, "threads", 8)),
                ) as warehouse:
                    inventory_groups: dict[tuple[str, str], list[object]] = {}
                    for symbol, data_type, item in plan:
                        inventory_groups.setdefault((symbol, data_type), []).append(
                            item
                        )
                    initial_ids: dict[tuple[str, str], str] = {}
                    for (symbol, data_type), items in sorted(inventory_groups.items()):
                        snapshot = warehouse.record_official_archive_inventory(
                            symbol=symbol,
                            data_type=data_type,
                            items=items,
                            full_history=True,
                        )
                        plan_inventory_snapshots.append(
                            {**snapshot, "verification_phase": "initial"}
                        )
                        initial_ids[(symbol, data_type)] = str(snapshot["snapshot_id"])
                    for symbol, data_type in sorted(inventory_groups):
                        refreshed_items = listing_loader(
                            symbol=symbol,
                            interval="tick",
                            market_type="futures",
                            cadence="daily",
                            data_type=data_type,
                            timeout=listing_timeout,
                            remember_items=False,
                        )
                        refreshed = warehouse.record_official_archive_inventory(
                            symbol=symbol,
                            data_type=data_type,
                            items=refreshed_items,
                            full_history=True,
                        )
                        plan_inventory_snapshots.append(
                            {
                                **refreshed,
                                "verification_phase": "verification_refresh",
                            }
                        )
                        if str(refreshed["snapshot_id"]) != initial_ids.get(
                            (symbol, data_type)
                        ):
                            inventory_errors.append(
                                {
                                    "symbol": symbol,
                                    "data_type": data_type,
                                    "error": "official_inventory_changed_during_plan",
                                }
                            )
            except recoverable_errors as exc:
                print(
                    f"tick-archive-sync inventory plan failed: {exc}",
                    file=sys.stderr,
                )
                return 2
        plan_payload["inventory_snapshots"] = plan_inventory_snapshots
        plan_payload["inventory_identity_verified"] = bool(
            full_history and plan_inventory_snapshots and not inventory_errors
        )
        plan_payload["inventory_errors"] = inventory_errors
        if inventory_errors:
            plan_payload["status"] = "incomplete"
        if not _write_report(
            plan_output, plan_payload, report_writer, label="tick-archive-sync plan"
        ):
            return 2
        if json_mode:
            if not _print_json(plan_payload):
                return 2
        else:
            print(
                "tick-archive-sync plan: "
                f"status={plan_payload['status']} files={len(plan)} "
                f"compressed_gb={float(plan_payload['planned_gb']):.3f} "
                f"missing={len(missing)}"
            )
            for item in coverage:
                print(
                    f"  {item['symbol']} {item['data_type']}: "
                    f"{item['selected_first_period']}..{item['selected_last_period']} "
                    f"files={item['selected_files']} "
                    f"provider_gaps={item['official_calendar_gap_count']} "
                    f"compressed_gb={int(item['selected_bytes']) / 1024**3:.3f}"
                )
        return 0 if plan_payload["status"] == "ok" else 2
    if not _write_report(
        plan_output, plan_payload, report_writer, label="tick-archive-sync plan"
    ):
        return 2
    if max_planned_gb > 0.0 and planned_bytes > max_planned_gb * 1024**3:
        print(
            "tick-archive-sync: official compressed-byte plan exceeds "
            f"--max-planned-gb ({planned_bytes / 1024**3:.3f} > {max_planned_gb:.3f}); "
            "run --plan-only, raise the limit, or use 0 to disable",
            file=sys.stderr,
        )
        return 2
    results: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    inventory_snapshots: list[dict[str, object]] = []
    initial_inventory_ids: dict[tuple[str, str], str] = {}
    corpus_certificates: list[dict[str, object]] = []
    try:
        with (
            MicrostructureWarehouse(
                str(warehouse_path),
                cache_root=str(getattr(args, "cache_root", "data/archive-cache")),
                memory_limit=str(getattr(args, "memory_limit", "8GB")),
                threads=int(getattr(args, "threads", 8)),
            ) as warehouse,
            create_archive_http_session() as archive_session,
        ):
            inventory_groups: dict[tuple[str, str], list[object]] = {}
            reusable_archives: dict[tuple[str, str, str], TickArchiveIngestResult] = {}
            for symbol, data_type, item in plan:
                inventory_groups.setdefault((symbol, data_type), []).append(item)
            for (symbol, data_type), items in sorted(inventory_groups.items()):
                snapshot = warehouse.record_official_archive_inventory(
                    symbol=symbol,
                    data_type=data_type,
                    items=items,
                    full_history=full_history,
                    scope_start_period=(
                        start.isoformat() if start is not None else None
                    ),
                    scope_end_period=(end.isoformat() if end is not None else None),
                )
                inventory_snapshots.append(
                    {**snapshot, "verification_phase": "initial"}
                )
                initial_inventory_ids[(symbol, data_type)] = str(
                    snapshot["snapshot_id"]
                )
                reusable_archives.update(
                    {
                        (symbol, data_type, period): result
                        for period, result in warehouse.reusable_official_archives(
                            symbol=symbol,
                            data_type=data_type,
                            items=items,
                        ).items()
                    }
                )
            for symbol, data_type, item in plan:
                if not json_mode:
                    print(
                        f"tick-archive-sync start {symbol} {data_type} {item.period}",
                        flush=True,
                    )

                reusable = reusable_archives.get((symbol, data_type, item.period))
                if reusable is not None:
                    results.append(reusable.asdict())
                    if not json_mode:
                        print(
                            f"tick-archive-sync complete {symbol} {data_type} {item.period}: "
                            f"status={reusable.status} rows={reusable.rows_read}",
                            flush=True,
                        )
                    continue

                def progress(phase: str, completed: int, total: int | None) -> None:
                    if not json_mode:
                        print(
                            f"  {phase}: {completed}/{total if total is not None else '?'}",
                            flush=True,
                        )

                try:
                    result = warehouse.ingest_public_archive(
                        symbol=symbol,
                        data_type=data_type,
                        period=item.period,
                        url=item.url,
                        expected_bytes=item.size_bytes,
                        official_last_modified=item.last_modified,
                        official_etag=item.etag,
                        checksum_object_size_bytes=item.checksum_size_bytes,
                        checksum_last_modified=item.checksum_last_modified,
                        checksum_etag=item.checksum_etag,
                        timeout_seconds=timeout_seconds,
                        retain_archive=not bool(
                            getattr(args, "no_retain_archive", False)
                        ),
                        progress=progress,
                        session=archive_session,
                    )
                    results.append(result.asdict())
                except recoverable_errors as exc:
                    errors.append(
                        {
                            "symbol": symbol,
                            "data_type": data_type,
                            "period": item.period,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    if not json_mode:
                        print(f"  failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                    continue
                if not json_mode:
                    print(
                        f"tick-archive-sync complete {symbol} {data_type} {item.period}: "
                        f"status={result.status} rows={result.rows_read}",
                        flush=True,
                    )
            if full_history:
                for symbol in symbols:
                    for data_type in data_types:
                        refreshed_items = listing_loader(
                            symbol=symbol,
                            interval="tick",
                            market_type="futures",
                            cadence="daily",
                            data_type=data_type,
                            timeout=listing_timeout,
                            remember_items=False,
                        )
                        refreshed = warehouse.record_official_archive_inventory(
                            symbol=symbol,
                            data_type=data_type,
                            items=refreshed_items,
                            full_history=True,
                        )
                        inventory_snapshots.append(
                            {
                                **refreshed,
                                "verification_phase": "verification_refresh",
                            }
                        )
                        if str(refreshed["snapshot_id"]) != initial_inventory_ids.get(
                            (symbol, data_type)
                        ):
                            errors.append(
                                {
                                    "symbol": symbol,
                                    "data_type": data_type,
                                    "period": "full_history",
                                    "error": "official_inventory_changed_during_sync",
                                }
                            )
                for symbol in symbols:
                    certificate = warehouse.corpus_certificate(
                        symbol,
                        required_data_types=data_types,
                        allow_official_gap_data_types=(
                            ("bookDepth",) if "bookDepth" in data_types else ()
                        ),
                    )
                    corpus_certificates.append(certificate)
                    if certificate["status"] != "pass":
                        errors.append(
                            {
                                "symbol": symbol,
                                "data_type": "corpus_certificate",
                                "period": "full_history",
                                "error": "; ".join(
                                    str(value)
                                    for value in certificate.get("reasons", [])[:8]
                                ),
                            }
                        )
    except recoverable_errors as exc:
        print(f"tick-archive-sync warehouse failed: {exc}", file=sys.stderr)
        return 2
    payload = {
        **plan_payload,
        "status": (
            "ok"
            if plan and not errors and (available_only or not missing)
            else "incomplete"
        ),
        "completed_files": len(results),
        "reused_files": sum(
            item.get("status") == "skipped_verified_unchanged" for item in results
        ),
        "ingested_files": sum(item.get("status") == "complete" for item in results),
        "inventory_snapshots": inventory_snapshots,
        "corpus_certificates": corpus_certificates,
        "errors": errors,
        "results": results,
    }
    if json_mode:
        if not _print_json(payload):
            return 2
    else:
        print(
            "tick-archive-sync: "
            f"status={payload['status']} planned={len(plan)} completed={len(results)} "
            f"reused={payload['reused_files']} ingested={payload['ingested_files']} "
            f"missing={len(missing)} errors={len(errors)}"
        )
    return 0 if payload["status"] == "ok" else 2


def command_tick_corpus_audit(
    args: argparse.Namespace,
    *,
    date_parser: Callable[[object, str], date] = parse_tick_utc_date,
    report_writer: Callable[..., None] = write_json_atomic,
) -> int:
    """Inspect the retained tick corpus without opening a warehouse writer.

    Args:
        args: Parsed symbols, archive types, UTC bounds and report path.
        date_parser: Parser for inclusive UTC archive dates.
        report_writer: Atomic audit report publication adapter.

    Returns:
        Zero when every selected symbol qualifies, or two for unavailable
        corpus evidence, invalid input or report publication failure.
    """
    try:
        warehouse_path = Path(getattr(args, "warehouse", "data/microstructure.duckdb"))
        raw_output = getattr(args, "output", None)
        output = Path(str(raw_output)) if raw_output else None
        _validate_warehouse_output(warehouse_path, output)
    except (OSError, ValueError) as exc:
        print(f"tick-corpus-audit: {exc}", file=sys.stderr)
        return 2

    import duckdb
    from .microstructure_warehouse import (
        MicrostructureWarehouse,
        SUPPORTED_TICK_ARCHIVES,
    )

    symbols = normalize_symbols(
        str(getattr(args, "symbols", "BTCUSDT,ETHUSDT,SOLUSDT")),
        default=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
    )
    if not symbols or any(not is_supported_major_symbol(symbol) for symbol in symbols):
        print(
            "tick-corpus-audit requires supported BTC, ETH or SOL symbols",
            file=sys.stderr,
        )
        return 2
    data_types = tuple(
        dict.fromkeys(
            item.strip()
            for item in str(
                getattr(args, "data_types", "bookTicker,trades,bookDepth")
            ).split(",")
            if item.strip()
        )
    )
    if not data_types or any(
        item not in SUPPORTED_TICK_ARCHIVES for item in data_types
    ):
        print("tick-corpus-audit: unsupported or missing data type", file=sys.stderr)
        return 2
    start_value = getattr(args, "start_date", None)
    end_value = getattr(args, "end_date", None)
    if bool(start_value) != bool(end_value):
        print(
            "tick-corpus-audit: provide both --start-date and --end-date",
            file=sys.stderr,
        )
        return 2
    start_ms: int | None = None
    end_ms: int | None = None
    if start_value and end_value:
        try:
            start = date_parser(start_value, "start-date")
            end = date_parser(end_value, "end-date")
        except ValueError as exc:
            print(f"tick-corpus-audit: {exc}", file=sys.stderr)
            return 2
        if start > end:
            print(
                "tick-corpus-audit: start-date must not be after end-date",
                file=sys.stderr,
            )
            return 2
        epoch = date(1970, 1, 1)
        start_ms = (start - epoch).days * 86_400_000
        end_ms = (end - epoch).days * 86_400_000 + 86_399_999
    try:
        allowed_official_gap_types = (
            ("bookDepth",)
            if "bookDepth" in data_types
            and bool(getattr(args, "allow_provider_book_depth_gaps", True))
            else ()
        )
        with MicrostructureWarehouse(
            str(warehouse_path),
            cache_root=str(getattr(args, "cache_root", "data/archive-cache")),
            memory_limit=str(getattr(args, "memory_limit", "8GB")),
            threads=int(getattr(args, "threads", 8)),
            read_only=True,
        ) as warehouse:
            connection = warehouse.connect()
            connection.execute("BEGIN TRANSACTION")
            try:
                certificates = [
                    warehouse.corpus_certificate(
                        symbol,
                        required_data_types=data_types,
                        required_start_ms=start_ms,
                        required_end_ms=end_ms,
                        allow_official_gap_data_types=allowed_official_gap_types,
                    )
                    for symbol in symbols
                ]
            finally:
                connection.execute("ROLLBACK")
    except (OSError, RuntimeError, ValueError, duckdb.Error) as exc:
        print(f"tick-corpus-audit failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    payload = {
        "contract": "official-binance-multi-symbol-corpus-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": (
            "pass"
            if certificates and all(item["status"] == "pass" for item in certificates)
            else "fail"
        ),
        "warehouse": str(warehouse_path),
        "symbols": list(symbols),
        "required_data_types": list(data_types),
        "allowed_official_gap_data_types": list(allowed_official_gap_types),
        "required_start_ms": start_ms,
        "required_end_ms": end_ms,
        "certificates": certificates,
    }
    if not _write_report(output, payload, report_writer, label="tick-corpus-audit"):
        return 2
    if bool(getattr(args, "json", False)):
        if not _print_json(payload, label="tick-corpus-audit"):
            return 2
    else:
        print(
            f"tick-corpus-audit: status={payload['status']} symbols={len(certificates)}"
        )
        for item in certificates:
            print(
                f"  {item['symbol']}: {item['status']} "
                f"common={item['common_first_period']}..{item['common_last_period']} "
                f"days={item['common_period_count']}"
            )
            if item["reasons"]:
                print("    " + "; ".join(str(reason) for reason in item["reasons"][:8]))
    return 0 if payload["status"] == "pass" else 2
