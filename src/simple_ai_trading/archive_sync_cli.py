"""Standalone public archive planning and ingestion command."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import TYPE_CHECKING, Protocol

from .assets import is_supported_major_symbol
from .binance_api_contract import BinanceAPIError
from .binance_archive import (
    ArchiveIngestResult,
    ArchiveListingItem,
    ingest_archive_urls,
    list_archive_items,
)
from .binance_archive_metadata import (
    archive_url_period,
    filter_archive_urls_by_period,
    validate_archive_period_window,
)
from .config import load_runtime, load_strategy
from .market_data import parse_market_amount, parse_market_integer
from .storage import paths_refer_to_same_file, sqlite_companion_paths, write_json_atomic
from .types import RuntimeConfig, StrategyConfig

if TYPE_CHECKING:
    from .api import BinanceClient


class RankedSymbol(Protocol):
    """Symbol identity provided by the existing liquidity selector."""

    symbol: str


@dataclass(frozen=True)
class ArchiveListingSnapshot:
    """One observed URL selection and the accompanying size metadata."""

    urls: list[str]
    metadata: Mapping[str, ArchiveListingItem]


@dataclass(frozen=True)
class ArchiveSyncDependencies:
    """Injected profile, public listing, ingestion and progress interfaces."""

    runtime_loader: Callable[[], RuntimeConfig]
    strategy_loader: Callable[[], StrategyConfig]
    client_factory: Callable[..., BinanceClient]
    rank_symbols: Callable[..., Sequence[RankedSymbol]]
    list_snapshot: Callable[..., ArchiveListingSnapshot]
    period_validator: Callable[..., None]
    filter_period: Callable[..., list[str]]
    url_period: Callable[[str], str]
    ingest: Callable[..., list[ArchiveIngestResult]]
    write_progress: Callable[..., None]
    clock: Callable[[], float]


def _public_client(*args: object, **kwargs: object) -> BinanceClient:
    """Construct a public market client only when ranking is requested.

    Args:
        *args: Positional Binance client constructor arguments.
        **kwargs: Public market and request-budget constructor arguments.

    Returns:
        The owned client for the requested market.
    """
    from .api import BinanceClient

    return BinanceClient(*args, **kwargs)


def _rank_symbols(
    client: BinanceClient, strategy: StrategyConfig, **options: object
) -> Sequence[RankedSymbol]:
    """Load the existing liquidity selector only for a ranked archive request.

    Args:
        client: Owned public market client for the requested product.
        strategy: Configured liquidity rules.
        **options: Ranking quote, count, scan and eligibility options.

    Returns:
        Ranked supported symbol observations.
    """
    from .optimization_evidence import select_top_liquidity_symbols

    return select_top_liquidity_symbols(client, strategy, **options)


def _list_snapshot(**options: object) -> ArchiveListingSnapshot:
    """Capture one fresh listing without consulting the compatibility cache.

    Args:
        **options: Native archive series and listing options.

    Returns:
        The listed ZIP URLs and their metadata from the same response.
    """
    items = list_archive_items(**options, remember_items=False)
    return ArchiveListingSnapshot(
        [item.url for item in items], {item.url: item for item in items}
    )


def _known_archive_bytes(
    urls: Sequence[str], metadata: Mapping[str, ArchiveListingItem]
) -> tuple[int, int]:
    """Total known ZIP bytes and count selected files with unavailable sizes.

    Args:
        urls: Selected archive URLs in request order.
        metadata: Observed metadata for the same listing snapshot.

    Returns:
        Sum of exact positive known ZIP sizes and number of unknown sizes.
    """
    known = unknown = 0
    for url in urls:
        item = metadata.get(url)
        if item is None:
            unknown += 1
            continue
        try:
            size = parse_market_integer(item.size_bytes, field="archive ZIP bytes")
        except ValueError:
            size = 0
        if size <= 0:
            unknown += 1
        else:
            known += size
    return known, unknown


def _default_dependencies() -> ArchiveSyncDependencies:
    """Resolve the standalone command's current adapters.

    Returns:
        Public listing, ingestion, profile and progress adapters.
    """
    return ArchiveSyncDependencies(
        runtime_loader=load_runtime,
        strategy_loader=load_strategy,
        client_factory=_public_client,
        rank_symbols=_rank_symbols,
        list_snapshot=_list_snapshot,
        period_validator=validate_archive_period_window,
        filter_period=filter_archive_urls_by_period,
        url_period=archive_url_period,
        ingest=ingest_archive_urls,
        write_progress=write_json_atomic,
        clock=time.time,
    )


def _planned_byte_budget(value: object) -> tuple[float, int]:
    """Resolve an explicit nonnegative decimal-gigabyte archive budget.

    Args:
        value: Requested gigabyte cap. None or zero disables the byte limit.

    Returns:
        Finite gigabytes and their whole-byte cap. A positive sub-byte
        request retains a one-byte limit rather than disabling it.

    Raises:
        ValueError: The supplied limit or its byte conversion is invalid.
    """
    try:
        gigabytes = 0.0 if value is None else parse_market_amount(value)
    except ValueError as exc:
        raise ValueError("max-planned-gb must be finite and nonnegative") from exc
    byte_amount = gigabytes * 1_000_000_000
    if gigabytes < 0 or not math.isfinite(byte_amount):
        raise ValueError("max-planned-gb must be finite and nonnegative")
    return gigabytes, (max(1, int(byte_amount)) if gigabytes > 0 else 0)


def command_archive_sync(
    args: argparse.Namespace, *, dependencies: ArchiveSyncDependencies | None = None
) -> int:
    """Plan or ingest the selected public Binance archive series.

    Args:
        args: Parsed symbols, archive product, period, storage, safety budget,
            checksum and reporting options.
        dependencies: Optional public-data and profile adapters.

    Returns:
        Zero for a complete plan or successful ingestion, or two when the
        request, observations, byte budget or an ingestion attempt fails.
    """
    deps = dependencies or _default_dependencies()
    verify_checksum = not bool(getattr(args, "no_verify_checksum", False))
    require_checksum = bool(getattr(args, "require_checksum", False))
    if require_checksum and not verify_checksum:
        print(
            "archive-sync --require-checksum needs checksum verification",
            file=sys.stderr,
        )
        return 2
    try:
        runtime = deps.runtime_loader()
        max_planned_gb, max_planned_bytes = _planned_byte_budget(
            getattr(args, "max_planned_gb", 50.0)
        )
    except (OSError, ValueError) as exc:
        print(f"archive-sync failed: {exc}", file=sys.stderr)
        return 2
    interval = str(getattr(args, "interval", None) or runtime.interval)
    market_type = str(getattr(args, "market", "spot") or "spot")
    cadence = str(getattr(args, "cadence", "monthly") or "monthly")
    data_type_arg = getattr(args, "data_type", None)
    data_type = str(
        data_type_arg
        or ("aggTrades" if market_type == "futures" and interval == "1s" else "klines")
    )
    if data_type == "aggTrades" and interval != "1s":
        print(
            "archive-sync aggTrades ingestion emits 1s candles; use --interval 1s",
            file=sys.stderr,
        )
        return 2
    start_period = str(getattr(args, "start_period", "") or "").strip() or None
    end_period = str(getattr(args, "end_period", "") or "").strip() or None
    try:
        deps.period_validator(start_period=start_period, end_period=end_period)
    except ValueError as exc:
        print(f"archive-sync invalid period window: {exc}", file=sys.stderr)
        return 2
    plan_only = bool(getattr(args, "plan_only", False))
    store_raw_agg_trades = bool(
        getattr(args, "store_raw_agg_trades", False)
    ) and not bool(getattr(args, "aggregate_only", False))
    database = Path(getattr(args, "db", "data/market_data.sqlite"))
    progress_path_value = str(getattr(args, "progress_path", None) or "").strip()
    progress_path = Path(progress_path_value) if progress_path_value else None
    try:
        if progress_path is not None and any(
            paths_refer_to_same_file(progress_path, path)
            for path in (database, *sqlite_companion_paths(database))
        ):
            raise ValueError(
                "progress path must not overwrite the database or its SQLite companions"
            )
    except (OSError, ValueError) as exc:
        print(f"archive-sync {exc}", file=sys.stderr)
        return 2
    quote_asset = str(
        getattr(args, "quote_asset", None) or runtime.quote_asset or "USDC"
    ).upper()
    quote_gate = quote_asset if getattr(args, "quote_asset", None) else None
    raw_symbols = str(getattr(args, "symbols", "") or "").strip()
    symbols = [item.strip().upper() for item in raw_symbols.split(",") if item.strip()]
    requested_top_symbols = 0
    prelisted_archives: dict[str, ArchiveListingSnapshot] = {}
    history_rejections: list[dict[str, str]] = []
    if not symbols and int(getattr(args, "top_symbols", 0) or 0) > 0:
        top_symbols = max(1, int(getattr(args, "top_symbols", 0) or 0))
        requested_top_symbols = top_symbols
        max_scan = max(top_symbols, int(getattr(args, "max_scan", 250) or 250))
        try:
            from .api import owned_market_client

            with owned_market_client(
                deps.client_factory(
                    "",
                    "",
                    testnet=False,
                    market_type=market_type,
                    max_calls_per_minute=max(1, int(runtime.max_rate_calls_per_minute)),
                )
            ) as ranking_client:
                selection = deps.rank_symbols(
                    ranking_client,
                    deps.strategy_loader(),
                    quote_asset=quote_asset,
                    count=max_scan,
                    max_scan=max_scan,
                    strict_only=True,
                )
        except (BinanceAPIError, OSError, ValueError) as exc:
            print(
                f"archive-sync failed to rank high-liquidity symbols: {exc}",
                file=sys.stderr,
            )
            return 2
        min_history_months = max(0, int(getattr(args, "min_history_months", 0) or 0))
        symbols = []
        history_rejections: list[dict[str, str]] = []
        for item in selection:
            if len(symbols) >= top_symbols:
                break
            if not is_supported_major_symbol(item.symbol, quote_asset):
                history_rejections.append(
                    {"symbol": item.symbol, "error": "unsupported_non_major_asset"}
                )
                continue
            try:
                snapshot = deps.list_snapshot(
                    symbol=item.symbol,
                    interval=interval,
                    market_type=market_type,
                    cadence=cadence,
                    data_type=data_type,
                )
                urls = snapshot.urls
            except (OSError, ValueError) as exc:
                history_rejections.append(
                    {"symbol": item.symbol, "error": f"list_failed:{exc}"}
                )
                continue
            if (
                cadence == "monthly"
                and min_history_months > 0
                and len(urls) < min_history_months
            ):
                history_rejections.append(
                    {
                        "symbol": item.symbol,
                        "error": f"history_months_below_min:{len(urls)}/{min_history_months}",
                    }
                )
                continue
            symbols.append(item.symbol)
            prelisted_archives[item.symbol] = snapshot
        if not symbols:
            print(
                f"archive-sync found no eligible high-liquidity {quote_asset} symbols",
                file=sys.stderr,
            )
            for rejection in history_rejections:
                print(
                    f"warning: {rejection['symbol']} {rejection['error']}",
                    file=sys.stderr,
                )
            return 2
    if not symbols:
        symbols = [str(getattr(args, "symbol", None) or runtime.symbol).upper()]
    invalid_symbols = [
        symbol
        for symbol in symbols
        if not is_supported_major_symbol(symbol, quote_gate)
    ]
    if invalid_symbols:
        print(
            "archive-sync supports only BTC, ETH, and SOL symbols quoted in USDC or USDT: "
            + ",".join(invalid_symbols),
            file=sys.stderr,
        )
        return 2
    max_files = getattr(args, "max_files", None)
    max_files_int = None if max_files is None else max(0, int(max_files))
    all_results = []
    errors: list[dict[str, str]] = []
    archive_plans: list[dict[str, object]] = []
    selected_archive_urls: dict[str, list[str]] = {}
    for symbol in symbols:
        try:
            snapshot = prelisted_archives.get(symbol)
            if snapshot is None:
                snapshot = deps.list_snapshot(
                    symbol=symbol,
                    interval=interval,
                    market_type=market_type,
                    cadence=cadence,
                    data_type=data_type,
                )
            urls = snapshot.urls
        except (OSError, ValueError) as exc:
            errors.append({"symbol": symbol, "error": f"list_failed:{exc}"})
            continue
        listed_count = len(urls)
        metadata_by_url = snapshot.metadata
        listed_bytes, _ = _known_archive_bytes(urls, metadata_by_url)
        try:
            urls = deps.filter_period(
                urls, start_period=start_period, end_period=end_period
            )
        except ValueError as exc:
            errors.append({"symbol": symbol, "error": f"period_filter_failed:{exc}"})
            continue
        filtered_count = len(urls)
        filtered_bytes, _ = _known_archive_bytes(urls, metadata_by_url)
        if max_files_int is not None:
            urls = urls[:max_files_int]
        selected_bytes, unknown_sizes = _known_archive_bytes(urls, metadata_by_url)
        periods = [deps.url_period(url) for url in urls]
        archive_plans.append(
            {
                "symbol": symbol,
                "listed_files": int(listed_count),
                "listed_bytes": int(listed_bytes),
                "filtered_files": int(filtered_count),
                "filtered_bytes": int(filtered_bytes),
                "selected_files": int(len(urls)),
                "selected_bytes": int(selected_bytes),
                "size_metadata_available": bool(metadata_by_url),
                "size_metadata_complete": unknown_sizes == 0,
                "unknown_selected_size_files": unknown_sizes,
                "first_period": next((period for period in periods if period), ""),
                "last_period": next(
                    (period for period in reversed(periods) if period), ""
                ),
                "first_url": urls[0] if urls else "",
                "last_url": urls[-1] if urls else "",
            }
        )
        if max_files_int == 0 and filtered_count > 0:
            continue
        if not urls:
            window_suffix = "_in_period_window" if start_period or end_period else ""
            errors.append(
                {
                    "symbol": symbol,
                    "error": f"no_{cadence}_archive_files{window_suffix}",
                }
            )
            continue
        selected_archive_urls[symbol] = list(urls)
    shortfall = requested_top_symbols > 0 and len(symbols) < requested_top_symbols
    planned_files = sum(int(item["selected_files"]) for item in archive_plans)
    planned_bytes = sum(int(item["selected_bytes"]) for item in archive_plans)
    unknown_sizes = sum(
        int(item["unknown_selected_size_files"]) for item in archive_plans
    )
    if not plan_only and max_planned_bytes > 0 and unknown_sizes:
        errors.append(
            {"symbol": "*", "error": f"planned_bytes_unavailable:{unknown_sizes}"}
        )
    if not plan_only and max_planned_bytes > 0 and planned_bytes > max_planned_bytes:
        errors.append(
            {
                "symbol": "*",
                "error": f"planned_bytes_exceeds_max:{planned_bytes}/{max_planned_bytes}",
            }
        )
    if not plan_only and not errors and not shortfall:
        progress_warning_emitted = False
        completed_files = 0

        def archive_progress(phase: str, item: Mapping[str, object]) -> None:
            nonlocal completed_files, progress_warning_emitted
            if phase in {"archive_complete", "archive_error", "archive_skipped"}:
                completed_files += 1
            payload = {
                "schema_version": "archive-sync-progress-v1",
                "phase": phase,
                "observed_at_ms": int(deps.clock() * 1000),
                "completed_files": completed_files,
                "planned_files": planned_files,
                "planned_bytes": planned_bytes,
                **item,
            }
            print(
                "archive-sync-progress: "
                f"phase={phase} symbol={payload.get('symbol', '')} "
                f"period={payload.get('period', '')} "
                f"file={payload.get('file_index', 0)}/{payload.get('file_count', 0)} "
                f"overall={completed_files}/{planned_files} "
                f"bytes={payload.get('bytes_downloaded', 0)} "
                f"rows={payload.get('rows_inserted', 0)}",
                file=sys.stderr,
                flush=True,
            )
            try:
                deps.write_progress(
                    progress_path, payload, indent=2, sort_keys=True, allow_nan=False
                )
            except Exception as exc:
                if not progress_warning_emitted:
                    print(
                        "archive-sync progress sidecar failed: "
                        f"{exc.__class__.__name__}: {exc}",
                        file=sys.stderr,
                    )
                    progress_warning_emitted = True

        for symbol, urls in selected_archive_urls.items():
            ingest_kwargs = {
                "db_path": database,
                "symbol": symbol,
                "interval": interval,
                "urls": urls,
                "market_type": market_type,
                "data_type": data_type,
                "timeout": max(1, int(getattr(args, "timeout", 120) or 120)),
                "force": bool(getattr(args, "force", False)),
                "verify_checksum": verify_checksum,
                "require_checksum": require_checksum,
                "store_raw_agg_trades": store_raw_agg_trades,
            }
            if progress_path is not None:
                ingest_kwargs["progress"] = archive_progress
            try:
                all_results.extend(deps.ingest(**ingest_kwargs))
            except (OSError, sqlite3.Error, ValueError) as exc:
                errors.append({"symbol": symbol, "error": f"ingest_failed:{exc}"})
                break
    payload = {
        "status": (
            "ok"
            if not errors
            and not shortfall
            and all(item.status in {"complete", "skipped"} for item in all_results)
            else "warn"
        ),
        "symbol": symbols[0] if len(symbols) == 1 else "",
        "symbols": symbols,
        "symbol_count": len(symbols),
        "requested_top_symbols": int(requested_top_symbols),
        "interval": interval,
        "data_type": data_type,
        "market_type": market_type,
        "cadence": cadence,
        "plan_only": bool(plan_only),
        "store_raw_agg_trades": store_raw_agg_trades,
        "start_period": start_period or "",
        "end_period": end_period or "",
        "max_planned_gb": float(max_planned_gb),
        "max_planned_bytes": int(max_planned_bytes),
        "files": len(all_results),
        "planned_files": int(planned_files),
        "planned_bytes": int(planned_bytes),
        "unknown_selected_size_files": unknown_sizes,
        "rows_read": sum(item.rows_read for item in all_results),
        "rows_inserted": sum(item.rows_inserted for item in all_results),
        "bytes_downloaded": sum(item.bytes_downloaded for item in all_results),
        "archive_plans": archive_plans,
        "history_rejections": history_rejections,
        "errors": errors,
        "results": [item.asdict() for item in all_results],
    }
    if getattr(args, "json", False):
        try:
            encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            print(f"archive-sync failed to render report: {exc}", file=sys.stderr)
            return 2
        print(encoded)
    else:
        print(
            "archive-sync: "
            f"status={payload['status']} symbols={payload['symbol_count']} interval={interval} data_type={data_type} market={market_type} "
            f"planned_files={payload['planned_files']} planned_bytes={payload['planned_bytes']} unknown_size_files={unknown_sizes} files={payload['files']} rows_read={payload['rows_read']} "
            f"rows_inserted={payload['rows_inserted']} bytes={payload['bytes_downloaded']}"
        )
        if plan_only:
            print("archive-sync plan-only: no files downloaded or ingested")
        if shortfall:
            print(
                f"warning: archive-sync selected {len(symbols)}/{requested_top_symbols} symbols after history-depth gates",
                file=sys.stderr,
            )
        for error in [*history_rejections, *errors]:
            print(f"warning: {error['symbol']} {error['error']}", file=sys.stderr)
        for item in all_results:
            if item.status == "error":
                print(f"warning: {item.url} {item.error}", file=sys.stderr)
    return 0 if payload["status"] == "ok" else 2
