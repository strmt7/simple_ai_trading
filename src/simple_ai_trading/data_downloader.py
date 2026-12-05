"""Rate-limited Binance market-data downloader backed by SQLite."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .api import BinanceAPIError, BinanceClient
from .api_budget import build_api_budget_report
from .assets import DEFAULT_SYMBOL, is_supported_major_symbol, normalize_symbol
from .intervals import (
    interval_milliseconds,
    max_limit,
    utc_month_index,
    utc_month_timestamp,
    validate_interval,
)
from .market_data import Candle, candle_open_time, clean_candles, parse_market_integer
from .market_store import MarketDataStore


@dataclass(frozen=True)
class MarketDataSyncConfig:
    """Requested local market series and its bounded or full-history download scope."""

    symbol: str = DEFAULT_SYMBOL
    interval: str = "15m"
    market_type: str = "spot"
    db_path: str | Path = "data/market_data.sqlite"
    rows: int = 500
    batch_size: int = 1000
    include_futures_metrics: bool = True
    now_ms: int | None = None
    full_history: bool = False


@dataclass(frozen=True)
class MarketDataSyncResult:
    """Completed sync counters, retained coverage, last request data and warnings."""

    status: str
    db_path: str
    symbol: str
    interval: str
    market_type: str
    candles_inserted: int
    candles_available: int
    latest_open_time: int | None
    snapshots_inserted: int
    errors: list[str]
    request_info: dict[str, object]
    sync_mode: str = "backfill"
    candles_added: int = 0
    gap_count: int = 0
    coverage_ratio: float = 0.0
    kline_requests: int = 0
    kline_rows_received: int = 0
    top_of_book_inserted: int = 0
    latest_spread_bps: float | None = None
    latest_depth_notional: float | None = None

    def asdict(self) -> dict[str, object]:
        """Return the counters, coverage and diagnostics for JSON output.

        Returns:
            One complete sync report, including the number of received rows
            before checking the request bounds.
        """
        return asdict(self)


@dataclass(frozen=True)
class CandleSyncStats:
    """Counts of changed rows, attempted requests and received candle records."""

    rows_changed: int = 0
    requests: int = 0
    rows_received: int = 0


@dataclass(frozen=True)
class CandleChunkStats:
    """Counts of changed storage rows and valid closed records in one received chunk."""

    rows_changed: int
    closed_rows: int


def _snapshot_time(payload: object, fallback_ms: int | None) -> int | None:
    """Read the preferred snapshot clock without rounding its identity.

    Args:
        payload: Native Binance snapshot payload.
        fallback_ms: Local timestamp used when the preferred clock is unavailable.

    Returns:
        The exact nonnegative epoch timestamp, or the supplied fallback.
    """
    if not isinstance(payload, dict):
        return fallback_ms
    for key in ("time", "closeTime", "openTime", "fundingTime"):
        if key in payload:
            try:
                timestamp = parse_market_integer(payload[key], field=key)
            except ValueError:
                return fallback_ms
            return timestamp if timestamp >= 0 else fallback_ms
    return fallback_ms


def _capture_snapshot(
    store: MarketDataStore,
    client: object,
    symbol: str,
    market_type: str,
    kind: str,
    fetcher: Callable[[], object],
    errors: list[str],
    now_ms: int | None,
) -> int:
    """Fetch and retain one raw market snapshot, recording recoverable errors.

    Args:
        store: Active market-data writer.
        client: Client associated with the supplied snapshot callback.
        symbol: Native exchange symbol for the snapshot.
        market_type: Market associated with the response.
        kind: Snapshot type stored with the payload.
        fetcher: Callback returning the provider's object or list.
        errors: Shared sync diagnostics to append to if the operation fails.
        now_ms: Optional fallback capture clock in epoch milliseconds.

    Returns:
        Number of retained snapshot rows, or zero on a handled failure.
    """
    try:
        payload = fetcher()
        if not isinstance(payload, (dict, list)):
            raise BinanceAPIError(f"Unexpected {kind} payload")
        return store.insert_snapshot(
            "binance",
            symbol,
            market_type,
            kind,
            payload,
            ts_ms=_snapshot_time(payload, now_ms),
        )
    except (BinanceAPIError, OSError, ValueError) as exc:
        errors.append(f"{kind}: {exc}")
        return 0


def _capture_book_ticker_snapshot(
    store: MarketDataStore,
    client: object,
    symbol: str,
    market_type: str,
    errors: list[str],
    now_ms: int | None,
) -> tuple[int, int]:
    """Retain the raw book response and its separately validated typed projection.

    Args:
        store: Active market-data writer.
        client: Market client supplying a book ticker.
        symbol: Native exchange symbol for the book.
        market_type: Market associated with the response.
        errors: Shared sync diagnostics for raw or typed capture failures.
        now_ms: Optional fallback capture and ingestion time.

    Returns:
        Counts of raw snapshot and normalized top-of-book rows written.
    """
    try:
        payload = client.get_book_ticker(symbol)  # type: ignore[attr-defined]
        if not isinstance(payload, dict):
            raise BinanceAPIError("Unexpected book_ticker payload")
        ts_ms = _snapshot_time(payload, now_ms)
        raw_rows = store.insert_snapshot(
            "binance",
            symbol,
            market_type,
            "book_ticker",
            payload,
            ts_ms=ts_ms,
        )
        try:
            top_rows = store.insert_top_of_book_snapshot(
                "binance",
                symbol,
                market_type,
                payload,
                ts_ms=ts_ms,
                ingested_at_ms=now_ms,
            )
        except ValueError as exc:
            errors.append(f"top_of_book: {exc}")
            top_rows = 0
        return raw_rows, top_rows
    except (BinanceAPIError, OSError, ValueError) as exc:
        errors.append(f"book_ticker: {exc}")
        return 0, 0


def _store_candle_chunk(
    store: MarketDataStore,
    symbol: str,
    market_type: str,
    interval: str,
    chunk: list[Candle],
    now_ms: int | None,
) -> CandleChunkStats:
    """Validate the received candles and retain the eligible closed rows.

    Args:
        store: Active market-data writer.
        symbol: Native exchange symbol for the candles.
        market_type: Market associated with the candle rows.
        interval: Native candle interval.
        chunk: Received page in provider order.
        now_ms: Optional closure cutoff and ingestion time.

    Returns:
        Counts of rows changed and valid closed candles in the page.
    """
    cleaned = clean_candles(chunk, now_ms=now_ms)
    rows_changed = store.upsert_candles(
        symbol,
        market_type,
        interval,
        cleaned,
        ingested_at_ms=now_ms,
    )
    return CandleChunkStats(rows_changed=rows_changed, closed_rows=len(cleaned))


def _sync_incremental_candles(
    store: MarketDataStore,
    client: BinanceClient,
    symbol: str,
    market_type: str,
    interval: str,
    *,
    batch_size: int,
    start_time: int,
    now_ms: int | None,
    errors: list[str],
) -> CandleSyncStats:
    """Refresh the next page from the retained series' next expected open.

    Args:
        store: Active market-data writer.
        client: Client supplying the selected series.
        symbol: Native exchange symbol for the candles.
        market_type: Market associated with the candle rows.
        interval: Native candle interval.
        batch_size: Positive page request limit.
        start_time: Inclusive earliest open in epoch milliseconds.
        now_ms: Optional closure cutoff and ingestion time.
        errors: Shared sync diagnostics for request or response failures.

    Returns:
        Attempted request, received rows and changed storage row counts.
    """
    try:
        chunk = client.get_klines(symbol, interval, limit=batch_size, start_time=start_time)
    except BinanceAPIError as exc:
        errors.append(f"klines: {exc}")
        return CandleSyncStats(requests=1)
    received_count = len(chunk)
    chunk = [
        candle
        for candle in chunk
        if (opened := candle_open_time(candle)) is not None and opened >= start_time
    ]
    if received_count and not chunk:
        errors.append("klines: page has no opens at or after the requested start time")
        return CandleSyncStats(requests=1, rows_received=received_count)
    chunk_stats = _store_candle_chunk(store, symbol, market_type, interval, chunk, now_ms)
    return CandleSyncStats(
        rows_changed=chunk_stats.rows_changed,
        requests=1,
        rows_received=received_count,
    )


def _sync_backfill_candles(
    store: MarketDataStore,
    client: BinanceClient,
    symbol: str,
    market_type: str,
    interval: str,
    *,
    batch_size: int,
    rows_requested: int,
    full_history: bool,
    now_ms: int | None,
    errors: list[str],
) -> CandleSyncStats:
    """Page backward over the selected series until its requested scope ends.

    Args:
        store: Active market-data writer.
        client: Client supplying the selected series.
        symbol: Native exchange symbol for the candles.
        market_type: Market associated with the candle rows.
        interval: Native candle interval.
        batch_size: Positive page request limit.
        rows_requested: Target valid closed row count for bounded history.
        full_history: Continue until source exhaustion rather than a row target.
        now_ms: Optional closure cutoff and ingestion time.
        errors: Shared diagnostics for failed or unusable requests.

    Returns:
        Attempted request, received rows and changed storage row counts.
    """
    rows_changed = 0
    requests = 0
    rows_received = 0
    end_time = None
    remaining_closed: int | None = None if full_history else rows_requested
    while full_history or (remaining_closed is not None and remaining_closed > 0):
        latest_page_extra = 1 if end_time is None else 0
        request_limit = batch_size if remaining_closed is None else min(batch_size, remaining_closed + latest_page_extra)
        requests += 1
        try:
            chunk = client.get_klines(symbol, interval, limit=request_limit, end_time=end_time)
        except BinanceAPIError as exc:
            errors.append(f"klines: {exc}")
            break
        if not chunk:
            break
        received_count = len(chunk)
        rows_received += received_count
        chunk = [
            candle
            for candle in chunk
            if (opened := candle_open_time(candle)) is not None
            and (end_time is None or opened <= end_time)
        ]
        if not chunk:
            errors.append(
                "klines: latest page has no usable candle opens"
                if end_time is None
                else "klines: page has no opens at or before the requested end time"
            )
            break
        chunk_stats = _store_candle_chunk(store, symbol, market_type, interval, chunk, now_ms)
        rows_changed += chunk_stats.rows_changed
        if remaining_closed is not None:
            remaining_closed -= chunk_stats.closed_rows
        earliest_open = int(min(candle.open_time for candle in chunk))
        next_end = earliest_open - 1
        if received_count < request_limit or next_end < 0:
            break
        end_time = next_end
    return CandleSyncStats(rows_changed=rows_changed, requests=requests, rows_received=rows_received)


def sync_market_data(
    client: BinanceClient,
    config: MarketDataSyncConfig,
    *,
    futures_client: BinanceClient | None = None,
) -> MarketDataSyncResult:
    """Refresh a local Binance series and report the resulting coverage.

    Args:
        client: Public Binance market-data client for the selected market.
        config: Series, local database, batch size and requested history scope.
        futures_client: Optional futures client for auxiliary futures snapshots.

    Returns:
        The sync mode, observed coverage, request counts and any failures.

    Raises:
        ValueError: The configured market, symbol or interval is unsupported,
            or the generated report contains a nonfinite number.
    """
    if config.market_type not in {"spot", "futures"}:
        raise ValueError("market must be spot or futures")
    symbol = normalize_symbol(config.symbol)
    if not is_supported_major_symbol(symbol):
        raise ValueError(f"unsupported symbol {symbol}; only BTC, ETH, and SOL quoted in USDC/USDT are supported")
    interval = validate_interval(config.interval, config.market_type)
    step_ms = interval_milliseconds(interval)
    batch_size = max(1, min(max_limit(config.market_type), int(config.batch_size)))
    rows_requested = max(0, int(config.rows))
    full_history = bool(config.full_history)
    errors: list[str] = []
    candles_inserted = 0
    kline_requests = 0
    kline_rows_received = 0
    snapshots_inserted = 0
    top_of_book_inserted = 0
    sync_mode = "backfill"

    with MarketDataStore(config.db_path) as store:
        ensure_symbol = getattr(client, "ensure_symbol", None)
        if callable(ensure_symbol):
            ensure_symbol(symbol)
        coverage_before = store.coverage(symbol, config.market_type, interval)
        latest_open_time = coverage_before.last_open_time
        incremental_start_time = None
        if (
            not full_history
            and rows_requested > 0
            and coverage_before.count >= rows_requested
            and latest_open_time is not None
        ):
            incremental_start_time = (
                utc_month_timestamp(
                    utc_month_index(latest_open_time) + 1, on_close=False
                )
                if interval == "1M"
                else latest_open_time + step_ms
            )
        if incremental_start_time is not None:
            sync_mode = "incremental"
            candle_stats = _sync_incremental_candles(
                store,
                client,
                symbol,
                config.market_type,
                interval,
                batch_size=batch_size,
                start_time=incremental_start_time,
                now_ms=config.now_ms,
                errors=errors,
            )
        else:
            candle_stats = _sync_backfill_candles(
                store,
                client,
                symbol,
                config.market_type,
                interval,
                batch_size=batch_size,
                rows_requested=rows_requested,
                full_history=full_history,
                now_ms=config.now_ms,
                errors=errors,
            )
        candles_inserted += candle_stats.rows_changed
        kline_requests += candle_stats.requests
        kline_rows_received += candle_stats.rows_received

        coverage_after_candles = store.coverage(symbol, config.market_type, interval)
        candles_added = max(0, coverage_after_candles.count - coverage_before.count)

        snapshots_inserted += _capture_snapshot(
            store,
            client,
            symbol,
            config.market_type,
            "ticker_24h",
            lambda: client.get_ticker_24h(symbol),
            errors,
            config.now_ms,
        )
        raw_book_rows, typed_book_rows = _capture_book_ticker_snapshot(
            store,
            client,
            symbol,
            config.market_type,
            errors,
            config.now_ms,
        )
        snapshots_inserted += raw_book_rows
        top_of_book_inserted += typed_book_rows

        fclient = futures_client if futures_client is not None else client
        if config.include_futures_metrics and getattr(fclient, "market_type", "") == "futures":
            snapshots_inserted += _capture_snapshot(
                store,
                fclient,
                symbol,
                "futures",
                "premium_index",
                lambda: fclient.get_futures_premium_index(symbol),
                errors,
                config.now_ms,
            )
            snapshots_inserted += _capture_snapshot(
                store,
                fclient,
                symbol,
                "futures",
                "open_interest",
                lambda: fclient.get_futures_open_interest(symbol),
                errors,
                config.now_ms,
            )
            snapshots_inserted += _capture_snapshot(
                store,
                fclient,
                symbol,
                "futures",
                "funding_rate_history",
                lambda: fclient.get_futures_funding_rate(symbol, limit=100),
                errors,
                config.now_ms,
            )
        elif config.include_futures_metrics:
            errors.append("futures_metrics: futures client unavailable")

        coverage_quality = store.coverage_quality(symbol, config.market_type, interval, step_ms)
        latest_book = store.latest_top_of_book(symbol, config.market_type)
        coverage = coverage_quality.coverage
        has_candles = coverage.count > 0
        status = "ok" if has_candles and not errors else ("warn" if has_candles else "fail")
        result = MarketDataSyncResult(
            status=status,
            db_path=str(config.db_path),
            symbol=symbol,
            interval=interval,
            market_type=config.market_type,
            candles_inserted=candles_inserted,
            candles_available=coverage.count,
            latest_open_time=coverage.last_open_time,
            snapshots_inserted=snapshots_inserted,
            errors=errors,
            request_info=dict(getattr(client, "last_request_info", {})),
            sync_mode="full_history" if full_history and sync_mode == "backfill" else sync_mode,
            candles_added=candles_added,
            gap_count=coverage_quality.gap_count,
            coverage_ratio=coverage_quality.coverage_ratio,
            kline_requests=kline_requests,
            kline_rows_received=kline_rows_received,
            top_of_book_inserted=top_of_book_inserted,
            latest_spread_bps=latest_book.spread_bps if latest_book is not None else None,
            latest_depth_notional=latest_book.depth_notional if latest_book is not None else None,
        )
        budget_report = build_api_budget_report(
            market_type=config.market_type,
            request_info=result.request_info,
            generated_at_ms=config.now_ms,
        )
        store.insert_api_rate_limit_snapshot(
            "binance",
            config.market_type,
            budget_report.asdict(),
            ts_ms=config.now_ms,
        )
        store.insert_sync_run(result.asdict())
        return result


def render_sync_result(result: MarketDataSyncResult) -> str:
    """Render a market-data sync report for a terminal operator.

    Args:
        result: Completed market-data sync report.

    Returns:
        Human-readable coverage, counters and warnings.
    """
    lines = [
        "Market data sync",
        (
            f"status={result.status} symbol={result.symbol} market={result.market_type} "
            f"interval={result.interval} mode={result.sync_mode} "
            f"candles_inserted={result.candles_inserted} candles_added={result.candles_added} "
            f"candles_available={result.candles_available} snapshots={result.snapshots_inserted} "
            f"top_of_book={result.top_of_book_inserted} "
            f"kline_requests={result.kline_requests} kline_rows={result.kline_rows_received}"
        ),
        f"db={result.db_path}",
    ]
    if result.latest_open_time is not None:
        lines.append(f"latest_open_time={result.latest_open_time}")
    if result.latest_spread_bps is not None:
        lines.append(
            f"latest_spread_bps={result.latest_spread_bps:.4f} "
            f"latest_depth_notional={float(result.latest_depth_notional or 0.0):.2f}"
        )
    lines.append(f"coverage_ratio={result.coverage_ratio:.4f} gap_count={result.gap_count}")
    for error in result.errors:
        lines.append(f"warning: {error}")
    return "\n".join(lines)
