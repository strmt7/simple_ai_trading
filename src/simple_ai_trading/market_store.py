"""SQLite market-data store for candles and auxiliary exchange metrics."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence, cast

from .intervals import (
    fixed_candle_window_edges,
    interval_milliseconds,
    utc_month_index,
    utc_month_window,
)
from .market_data import (
    Candle,
    candle_fields_are_valid,
    parse_aggregate_trade_amounts,
    parse_aggregate_trade_flag,
    parse_market_amount,
    parse_market_integer,
)


_SQLITE_INTEGER_MIN = -(1 << 63)
_SQLITE_INTEGER_MAX = (1 << 63) - 1


def _sqlite_time_window(
    start_ms: int | None,
    end_ms: int | None,
) -> tuple[int, int]:
    """Resolve optional inclusive bounds into SQLite integer sentinels.

    Args:
        start_ms: Earliest selected time, or None for the minimum sentinel.
        end_ms: Latest selected time, or None for the maximum sentinel.

    Returns:
        Lower and upper integer query bounds.
    """
    return (
        _SQLITE_INTEGER_MIN if start_ms is None else int(start_ms),
        _SQLITE_INTEGER_MAX if end_ms is None else int(end_ms),
    )


def _sqlite_limit(limit: int | None) -> int:
    """Convert an optional row limit to SQLite's LIMIT convention.

    Args:
        limit: Maximum rows to return, or None for no limit.

    Returns:
        Nonnegative row cap, or minus one for an unbounded query.
    """
    return -1 if limit is None else max(0, int(limit))


def _retained_candle_integer(value: object, field: str) -> int:
    """Decode a stored candle clock or trade count.

    Args:
        value: Value returned by SQLite, whose native integers are signed 64-bit.
        field: Clock or count name included in diagnostics.

    Returns:
        The exact nonnegative retained number.

    Raises:
        ValueError: The stored number is inexact, negative or out of range.
    """
    if type(value) is int and value >= 0:
        return value
    integer = parse_market_integer(value, field=field)
    if integer < 0:
        raise ValueError(f"{field} must be nonnegative")
    return integer


def _retained_open_bound(value: object) -> int | None:
    """Decode a retained candle-open bound.

    Args:
        value: Open clock or null from an empty SQLite selection.

    Returns:
        An exact epoch-millisecond open, or None for a null bound.
    """
    if value is None:
        return None
    return _retained_candle_integer(value, "candle open time")


@dataclass(frozen=True)
class CandleCoverage:
    """Retained row count and observed candle-open bounds for one series."""

    symbol: str
    market_type: str
    interval: str
    count: int
    first_open_time: int | None
    last_open_time: int | None

    def asdict(self) -> dict[str, object]:
        """Serialize this record for reporting.

        Returns:
            The series identity, row count and inclusive UTC millisecond bounds,
            which are None when no rows were found.
        """
        return asdict(self)


@dataclass(frozen=True)
class CandleCoverageQuality:
    """Observed candle coverage and missing slots in a selected time window."""

    coverage: CandleCoverage
    expected_count: int
    gap_count: int
    coverage_ratio: float

    def asdict(self) -> dict[str, object]:
        """Serialize this record for reporting.

        Returns:
            Coverage identity, expected and missing slot counts, and observed
            fraction, with the coverage record serialized as a mapping.
        """
        payload = asdict(self)
        payload["coverage"] = self.coverage.asdict()
        return payload


def empty_coverage_quality(
    coverage: CandleCoverage,
    interval_ms: int,
    start_ms: int | None,
    end_ms: int | None,
) -> CandleCoverageQuality:
    """Measure an empty candle series against its requested UTC window.

    Args:
        coverage: Selected series identity with zero retained rows.
        interval_ms: Positive cadence in milliseconds for fixed intervals.
        start_ms: Optional inclusive earliest candle open.
        end_ms: Optional inclusive latest candle open.

    Returns:
        Zero observed coverage and the missing slots in a fully bounded window.
    """
    if start_ms is None or end_ms is None:
        expected_count = 0
    elif coverage.interval == "1M":
        first, last = utc_month_window(int(start_ms), int(end_ms), on_close=False)
        expected_count = max(0, cast(int, last) - cast(int, first) + 1)
    else:
        bounded_start = int(start_ms)
        bounded_end = int(end_ms)
        expected_count = (
            ((bounded_end - bounded_start) // interval_ms) + 1
            if bounded_end >= bounded_start
            else 0
        )
    return CandleCoverageQuality(
        coverage,
        expected_count=expected_count,
        gap_count=expected_count,
        coverage_ratio=0.0,
    )


def _monthly_coverage_quality(
    coverage: CandleCoverage,
    observed_month_count: int,
    *,
    start_ms: int | None,
    end_ms: int | None,
) -> CandleCoverageQuality:
    """Measure calendar coverage for a nonempty SQLite monthly series.

    Args:
        coverage: Observed candle count and first and last open timestamps.
        observed_month_count: Distinct observed months from the same read.
        start_ms: Inclusive lower bound on opens, if supplied.
        end_ms: Inclusive upper bound on opens, if supplied.

    Returns:
        Coverage with expected, missing and observed UTC month slots.
    """
    first = utc_month_index(cast(int, coverage.first_open_time))
    last = utc_month_index(cast(int, coverage.last_open_time))
    first_requested, last_requested = utc_month_window(start_ms, end_ms, on_close=False)
    span_start = first if first_requested is None else min(first, first_requested)
    span_end = last if last_requested is None else max(last, last_requested)
    expected_count = span_end - span_start + 1
    return CandleCoverageQuality(
        coverage,
        expected_count=expected_count,
        gap_count=expected_count - observed_month_count,
        coverage_ratio=observed_month_count / expected_count,
    )


def _coverage_from_ordered_opens(
    symbol: str,
    market_type: str,
    interval: str,
    interval_ms: int,
    timestamps: Iterable[int],
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> CandleCoverageQuality:
    """Measure slot coverage using the opens from one selected series.

    Args:
        symbol: Exchange market symbol in uppercase.
        market_type: Market type associated with the candles.
        interval: Binance candle interval.
        interval_ms: Positive nominal cadence used for fixed intervals.
        timestamps: Candle opens in ascending order with no duplicates.
        start_ms: Inclusive lower bound previously applied to the selection.
        end_ms: Inclusive upper bound previously applied to the selection.

    Returns:
        Coverage, expected slots, missing slots and ratio for the selection.
    """
    open_times = iter(timestamps)
    first_open_time = next(open_times, None)
    if first_open_time is None:
        return empty_coverage_quality(
            CandleCoverage(symbol, market_type, interval, 0, None, None),
            interval_ms,
            start_ms,
            end_ms,
        )

    last_open_time = first_open_time
    count = 1
    missing = 0
    months = {utc_month_index(first_open_time)} if interval == "1M" else None
    for timestamp in open_times:
        if months is None:
            missing += max(0, (timestamp - last_open_time) // interval_ms - 1)
        else:
            months.add(utc_month_index(timestamp))
        count += 1
        last_open_time = timestamp
    coverage = CandleCoverage(
        symbol, market_type, interval, count, first_open_time, last_open_time
    )
    if months is not None:
        return _monthly_coverage_quality(
            coverage, len(months), start_ms=start_ms, end_ms=end_ms
        )
    leading, trailing = fixed_candle_window_edges(
        first_open_time,
        last_open_time,
        interval_ms=interval_ms,
        start_ms=start_ms,
        end_ms=end_ms,
    )
    observed_span = last_open_time - first_open_time
    expected_count = max(count, observed_span // interval_ms + 1) + leading + trailing
    return CandleCoverageQuality(
        coverage,
        expected_count=expected_count,
        gap_count=missing + leading + trailing,
        coverage_ratio=count / expected_count,
    )


@dataclass(frozen=True)
class AggTrade:
    """A retained venue aggregate trade with native identity and taker direction."""

    symbol: str
    market_type: str
    agg_trade_id: int
    price: float
    quantity: float
    first_trade_id: int
    last_trade_id: int
    trade_time_ms: int
    is_buyer_maker: bool
    best_match: bool = True

    def asdict(self) -> dict[str, object]:
        """Serialize this record for reporting.

        Returns:
            Aggregate and constituent trade IDs, UTC millisecond execution time,
            quote price, base quantity and venue side flags.
        """
        return asdict(self)


@dataclass(frozen=True)
class AggTradeCoverage:
    """Count and independent time and ID extrema for a selected trade series."""

    symbol: str
    market_type: str
    count: int
    first_trade_time_ms: int | None
    last_trade_time_ms: int | None
    first_agg_trade_id: int | None
    last_agg_trade_id: int | None

    def asdict(self) -> dict[str, object]:
        """Serialize this record for reporting.

        Returns:
            Series identity and observed count, time and aggregate ID bounds;
            an empty selection has None bounds.
        """
        return asdict(self)


@dataclass(frozen=True)
class AggTradeBucket:
    """UTC-aligned aggregate trade activity, without synthesizing empty buckets."""

    symbol: str
    market_type: str
    open_time: int
    first_time_ms: int
    last_time_ms: int
    first_price: float
    last_price: float
    high_price: float
    low_price: float
    total_quantity: float
    total_notional: float
    buy_quantity: float
    buy_notional: float
    sell_quantity: float
    sell_notional: float
    aggregate_count: int
    buyer_taker_count: int
    seller_taker_count: int
    max_trade_notional: float

    def asdict(self) -> dict[str, object]:
        """Serialize this record for reporting.

        Returns:
            Bucket and observed time bounds, OHLC prices, base-unit volumes,
            quote-unit turnover, taker counts and maximum trade notional.
        """
        return asdict(self)


@dataclass(frozen=True)
class TopOfBookSnapshot:
    """A normalized top-of-book observation and its local availability clock."""

    symbol: str
    market_type: str
    provider: str
    ts_ms: int
    bid_price: float
    bid_qty: float
    ask_price: float
    ask_qty: float
    mid_price: float
    spread: float
    spread_bps: float
    depth_notional: float
    ingested_at_ms: int

    def asdict(self) -> dict[str, object]:
        """Serialize this record for reporting.

        Returns:
            Capture and ingestion times in UTC milliseconds, bid and ask prices
            and base sizes, midpoint, spread in quote units and basis points,
            and combined quote notional.
        """
        return asdict(self)


@dataclass(frozen=True)
class ArchiveFileRecord:
    """An archive ingestion receipt with stored source and verification identities."""

    url: str
    symbol: str
    market_type: str
    interval: str
    period: str
    status: str
    rows_inserted: int
    bytes_downloaded: int
    sha256: str
    checksum_sha256: str
    checksum_status: str
    error: str
    started_at_ms: int
    completed_at_ms: int | None
    rows_validated: int | None = None
    native_origin_id: int | None = None
    native_origin_rows: int | None = None

    @property
    def has_verified_checksum(self) -> bool:
        """Check whether the recorded ZIP digest matches its verified sidecar.

        Returns:
            True only when the receipt is verified and both digest strings
            are valid matching SHA-256 values.
        """
        return (
            self.checksum_status == "verified"
            and re.fullmatch(r"[a-fA-F0-9]{64}", self.sha256) is not None
            and self.sha256.lower() == self.checksum_sha256.lower()
        )

    @property
    def has_candle_evidence(self) -> bool:
        """Check for retained native-origin or validated candle evidence.

        Returns:
            True when the most specific available evidence count is positive.
        """
        if self.native_origin_rows is not None:
            return self.native_origin_rows > 0
        count = (
            self.rows_inserted if self.rows_validated is None else self.rows_validated
        )
        return count > 0

    def asdict(self) -> dict[str, object]:
        """Serialize this record for reporting.

        Returns:
            Archive URL and series, ingestion status and counts, archive and
            checksum digests, timings and optional native-origin evidence.
        """
        return asdict(self)


@dataclass(frozen=True)
class FuturesReferenceBar:
    """A retained futures reference-price bar with UTC millisecond bounds."""

    symbol: str
    market_type: str
    kind: str
    interval: str
    open_time: int
    open: float
    high: float
    low: float
    close: float
    close_time: int

    def asdict(self) -> dict[str, object]:
        """Serialize this record for reporting.

        Returns:
            Series and reference kind, open and close timestamps, and OHLC prices.
        """
        return asdict(self)


@dataclass(frozen=True)
class FundingRateRecord:
    """A retained futures funding-rate observation with its settlement cadence."""

    symbol: str
    market_type: str
    calc_time: int
    funding_interval_hours: int
    funding_rate: float

    def asdict(self) -> dict[str, object]:
        """Serialize this record for reporting.

        Returns:
            Series identity, calculation time, interval in hours and funding rate
            as a decimal fraction.
        """
        return asdict(self)


@dataclass(frozen=True)
class DerivativesArchiveFileRecord:
    """A derivatives archive ingestion receipt with an ordered row-stream digest."""

    url: str
    symbol: str
    market_type: str
    data_type: str
    interval: str
    period: str
    status: str
    rows_inserted: int
    rows_read: int
    bytes_downloaded: int
    sha256: str
    checksum_sha256: str
    checksum_status: str
    row_stream_sha256: str
    error: str
    started_at_ms: int
    completed_at_ms: int | None

    def asdict(self) -> dict[str, object]:
        """Serialize this record for reporting.

        Returns:
            Source URL and series, parsing and ingestion counts, archive and
            row-stream digests, verification status and processing times.
        """
        return asdict(self)


class _CaptureCatalogHeader(NamedTuple):
    """Typed columns of a capture's immutable manifest row."""

    capture_id: str
    provider: str
    market_type: str
    schema_version: str
    status: str
    started_at_ms: int
    completed_at_ms: int
    output_dir: str
    manifest_path: str
    payload_json: str


class _CaptureCatalogSymbol(NamedTuple):
    """Typed columns of a captured symbol's derived catalog entry."""

    capture_id: str
    symbol: str
    raw_path: str
    normalized_path: str
    initial_snapshot_path: str
    raw_sha256: str
    normalized_sha256: str
    raw_messages: int
    normalized_rows: int
    depth_messages: int
    trade_messages: int
    book_ticker_messages: int
    sequence_gap_count: int
    crossed_book_count: int
    invalid_event_count: int
    replay_smoke_passed: int
    error: str


def _capture_catalog_projection(
    payload: Mapping[str, object],
) -> tuple[_CaptureCatalogHeader, list[_CaptureCatalogSymbol]]:
    """Validate and project one immutable microstructure capture manifest.

    Args:
        payload: Full capture manifest with native clocks and per-symbol evidence.

    Returns:
        Typed header and symbol rows in their original manifest order.

    Raises:
        ValueError: The manifest, clocks, counters or symbol identities are invalid.
        TypeError: The manifest cannot be represented as JSON.
    """
    capture_id = payload.get("capture_id")
    evidence = payload.get("evidence")
    if (
        not isinstance(capture_id, str)
        or not capture_id.strip()
        or not isinstance(evidence, list)
    ):
        raise ValueError("microstructure capture requires capture_id and evidence")
    capture_id = capture_id.strip()
    encoded = json.dumps(
        dict(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    started_at = parse_market_integer(
        payload.get("started_at_ms", 0), field="capture start time"
    )
    completed_at = parse_market_integer(
        payload.get("completed_at_ms", 0), field="capture completion time"
    )
    if not 0 <= started_at <= completed_at:
        raise ValueError(
            "microstructure capture clocks must be nonnegative and ordered"
        )
    header = _CaptureCatalogHeader(
        capture_id,
        str(payload.get("provider", "")),
        str(payload.get("market_type", "")),
        str(payload.get("schema_version", "")),
        str(payload.get("status", "")),
        started_at,
        completed_at,
        str(payload.get("output_dir", "")),
        str(payload.get("manifest_path", "")),
        encoded,
    )
    count_fields = (
        "raw_messages",
        "normalized_rows",
        "depth_messages",
        "trade_messages",
        "book_ticker_messages",
        "sequence_gap_count",
        "crossed_book_count",
        "invalid_event_count",
    )
    rows: list[_CaptureCatalogSymbol] = []
    symbols: set[str] = set()
    for item in evidence:
        if not isinstance(item, Mapping):
            raise ValueError("microstructure symbol evidence must be an object")
        raw_symbol = item.get("symbol")
        symbol = raw_symbol.strip().upper() if isinstance(raw_symbol, str) else ""
        if not symbol or symbol in symbols:
            raise ValueError("microstructure symbol evidence requires unique symbols")
        symbols.add(symbol)
        counts = {
            field: parse_market_integer(item.get(field, 0), field=field)
            for field in count_fields
        }
        if any(value < 0 for value in counts.values()):
            raise ValueError("microstructure evidence counts must be nonnegative")
        replay_passed = item.get("replay_smoke_passed", False)
        if not isinstance(replay_passed, bool):
            raise ValueError("microstructure replay_smoke_passed must be Boolean")
        rows.append(
            _CaptureCatalogSymbol(
                capture_id,
                symbol,
                str(item.get("raw_path", "")),
                str(item.get("normalized_path", "")),
                str(item.get("initial_snapshot_path", "")),
                str(item.get("raw_sha256", "")),
                str(item.get("normalized_sha256", "")),
                counts["raw_messages"],
                counts["normalized_rows"],
                counts["depth_messages"],
                counts["trade_messages"],
                counts["book_ticker_messages"],
                counts["sequence_gap_count"],
                counts["crossed_book_count"],
                counts["invalid_event_count"],
                int(replay_passed),
                str(item.get("error", "")),
            )
        )
    return header, rows


def _reference_bar_values(
    kind: str,
    opened: object,
    closed: object,
    prices: tuple[object, object, object, object],
) -> tuple[int, float, float, float, float, int]:
    """Normalize one reference bar before writing or exposing retained evidence.

    Args:
        kind: Native reference series identifier.
        opened: Bar open time in epoch milliseconds.
        closed: Bar close time in epoch milliseconds.
        prices: Open, high, low and close in native reference units.

    Returns:
        Exact clocks and finite OHLC values in storage field order.

    Raises:
        ValueError: The clocks, reference values or OHLC bounds are invalid.
    """
    open_time = parse_market_integer(opened, field="reference bar open time")
    close_time = parse_market_integer(closed, field="reference bar close time")
    if not 0 <= open_time <= close_time:
        raise ValueError("reference bar clocks must be nonnegative and ordered")
    open_value, high, low, close = map(parse_market_amount, prices)
    if not low <= min(open_value, close) <= max(open_value, close) <= high:
        raise ValueError("reference bar OHLC bounds are invalid")
    if kind == "mark_price" and low <= 0.0:
        raise ValueError("mark-price reference values must be positive")
    return open_time, open_value, high, low, close, close_time


def _funding_values(
    calculated: object, cadence: object, rate: object
) -> tuple[int, int, float]:
    """Normalize one funding observation without inferring a default cadence.

    Args:
        calculated: Native funding calculation time in epoch milliseconds.
        cadence: Observed positive interval in whole hours.
        rate: Native signed funding-rate fraction.

    Returns:
        Exact calculation time, observed cadence and finite signed rate.

    Raises:
        ValueError: A clock, cadence or rate is invalid.
    """
    calc_time = parse_market_integer(calculated, field="funding calculation time")
    interval_hours = parse_market_integer(cadence, field="funding interval hours")
    if calc_time < 0 or interval_hours <= 0:
        raise ValueError("funding clock must be nonnegative and interval positive")
    return calc_time, interval_hours, parse_market_amount(rate)


def _finite_snapshot_number(text: str) -> float:
    """Decode a numeric token from a finite structured snapshot.

    Args:
        text: A JSON float or nonstandard numeric constant.

    Returns:
        The finite floating-point value.

    Raises:
        ValueError: The value is invalid or outside the finite float range.
    """
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("structured snapshot numbers must be finite")
    return value


def _unique_snapshot_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Decode a structured snapshot object with unique field names.

    Args:
        pairs: The original JSON field names and decoded values.

    Returns:
        The object fields in their original order.

    Raises:
        ValueError: A field name appears more than once.
    """
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("structured snapshot field names must be unique")
    return fields


def _decode_snapshot_payload(
    row: sqlite3.Row | None, *, strict_budget_json: bool = False
) -> object:
    """Decode the latest retained JSON observation.

    Args:
        row: Selected SQLite row with a payload_json value, or None.
        strict_budget_json: Require finite numbers and unique object field names.

    Returns:
        The decoded value or None when the observation is missing or undecodable.
    """
    if row is None:
        return None
    try:
        options = (
            {
                "parse_float": _finite_snapshot_number,
                "parse_constant": _finite_snapshot_number,
                "object_pairs_hook": _unique_snapshot_json_object,
            }
            if strict_budget_json
            else {}
        )
        return json.loads(str(row["payload_json"]), **options)
    except (ValueError, RecursionError):
        return None


class MarketDataStore:
    """Small SQLite store optimized for append/update market-data ingestion."""

    def __init__(
        self,
        path: str | Path = "data/market_data.sqlite",
        *,
        create: bool = True,
        read_only: bool = False,
    ) -> None:
        """Configure a lazily opened market-data store.

        Args:
            path: SQLite database path.
            create: Allow a writer to create a database and its parent directory.
            read_only: Inspect an existing database without running writer setup.
        """
        self.path = Path(path)
        self._mode = "rwc" if create else "rw"
        if read_only:
            self._mode = "ro"
        self._conn: sqlite3.Connection | None = None

    def connect(self) -> sqlite3.Connection:
        """Return the owned SQLite connection in the configured access mode.

        Returns:
            The open connection. A writer initializes the current schema.

        Raises:
            sqlite3.Error: SQLite cannot open the file or initialize the writer.
        """
        if self._conn is None:
            if self._mode == "rwc":
                self.path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(self.path)
            else:
                conn = sqlite3.connect(
                    self.path.resolve().as_uri() + f"?mode={self._mode}", uri=True
                )
            try:
                conn.row_factory = sqlite3.Row
                if self._mode != "ro":
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA synchronous=NORMAL")
                    self._init_schema(conn)
            except BaseException:
                conn.close()
                raise
            self._conn = conn
        return self._conn

    def close(self) -> None:
        """Close the owned connection and allow a later open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "MarketDataStore":
        """Open the owned SQLite connection for a managed scope.

        Returns:
            This store with its connection opened.
        """
        self.connect()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        """Close the owned SQLite connection on scope exit.

        Args:
            _exc_type: Exception type when exiting after an exception.
            _exc: Exception instance, if present.
            _tb: Exception traceback, if present.
        """
        self.close()

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        """Create the writer's current tables and indexes if absent.

        Args:
            conn: Open writable SQLite connection.
        """
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS candles (
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                interval TEXT NOT NULL,
                open_time INTEGER NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                close_time INTEGER NOT NULL,
                quote_volume REAL NOT NULL DEFAULT 0,
                trade_count INTEGER NOT NULL DEFAULT 0,
                taker_buy_base_volume REAL NOT NULL DEFAULT 0,
                taker_buy_quote_volume REAL NOT NULL DEFAULT 0,
                source TEXT NOT NULL,
                ingested_at_ms INTEGER NOT NULL,
                archive_origin_id INTEGER,
                PRIMARY KEY (symbol, market_type, interval, open_time)
            );
            CREATE INDEX IF NOT EXISTS idx_candles_lookup
                ON candles(symbol, market_type, interval, open_time);

            CREATE TABLE IF NOT EXISTS market_snapshots (
                provider TEXT NOT NULL,
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                kind TEXT NOT NULL,
                ts_ms INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (provider, symbol, market_type, kind, ts_ms)
            );
            CREATE INDEX IF NOT EXISTS idx_snapshots_lookup
                ON market_snapshots(symbol, market_type, kind, ts_ms);

            CREATE TABLE IF NOT EXISTS top_of_book_snapshots (
                provider TEXT NOT NULL,
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                ts_ms INTEGER NOT NULL,
                bid_price REAL NOT NULL,
                bid_qty REAL NOT NULL,
                ask_price REAL NOT NULL,
                ask_qty REAL NOT NULL,
                mid_price REAL NOT NULL,
                spread REAL NOT NULL,
                spread_bps REAL NOT NULL,
                depth_notional REAL NOT NULL,
                payload_json TEXT NOT NULL,
                ingested_at_ms INTEGER NOT NULL,
                PRIMARY KEY (provider, symbol, market_type, ts_ms)
            );
            CREATE INDEX IF NOT EXISTS idx_top_of_book_lookup
                ON top_of_book_snapshots(symbol, market_type, ts_ms);

            CREATE TABLE IF NOT EXISTS agg_trades (
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                agg_trade_id INTEGER NOT NULL,
                price REAL NOT NULL,
                quantity REAL NOT NULL,
                first_trade_id INTEGER NOT NULL,
                last_trade_id INTEGER NOT NULL,
                trade_time_ms INTEGER NOT NULL,
                is_buyer_maker INTEGER NOT NULL,
                best_match INTEGER NOT NULL,
                source TEXT NOT NULL,
                ingested_at_ms INTEGER NOT NULL,
                PRIMARY KEY (symbol, market_type, agg_trade_id)
            );
            CREATE INDEX IF NOT EXISTS idx_agg_trades_time_lookup
                ON agg_trades(symbol, market_type, trade_time_ms);
            CREATE INDEX IF NOT EXISTS idx_agg_trades_id_lookup
                ON agg_trades(symbol, market_type, agg_trade_id);

            CREATE TABLE IF NOT EXISTS sync_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at_ms INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS api_rate_limit_snapshots (
                provider TEXT NOT NULL,
                market_type TEXT NOT NULL,
                ts_ms INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (provider, market_type, ts_ms)
            );
            CREATE INDEX IF NOT EXISTS idx_api_rate_limit_latest
                ON api_rate_limit_snapshots(provider, market_type, ts_ms);

            CREATE TABLE IF NOT EXISTS archive_files (
                url TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                interval TEXT NOT NULL,
                period TEXT NOT NULL,
                status TEXT NOT NULL,
                rows_inserted INTEGER NOT NULL DEFAULT 0,
                rows_validated INTEGER,
                attempt_id TEXT,
                bytes_downloaded INTEGER NOT NULL DEFAULT 0,
                sha256 TEXT NOT NULL DEFAULT '',
                checksum_sha256 TEXT NOT NULL DEFAULT '',
                checksum_status TEXT NOT NULL DEFAULT 'unverified',
                error TEXT NOT NULL DEFAULT '',
                started_at_ms INTEGER NOT NULL,
                completed_at_ms INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_archive_files_lookup
                ON archive_files(symbol, market_type, interval, status);

            CREATE TABLE IF NOT EXISTS candle_archive_origins (
                id INTEGER PRIMARY KEY,
                url TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                completed_at_ms INTEGER,
                UNIQUE (url, sha256)
            );

            CREATE TABLE IF NOT EXISTS derivatives_archive_files (
                url TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                data_type TEXT NOT NULL,
                interval TEXT NOT NULL,
                period TEXT NOT NULL,
                status TEXT NOT NULL,
                rows_inserted INTEGER NOT NULL DEFAULT 0,
                rows_read INTEGER NOT NULL DEFAULT 0,
                bytes_downloaded INTEGER NOT NULL DEFAULT 0,
                sha256 TEXT NOT NULL DEFAULT '',
                checksum_sha256 TEXT NOT NULL DEFAULT '',
                checksum_status TEXT NOT NULL DEFAULT 'unverified',
                row_stream_sha256 TEXT NOT NULL DEFAULT '',
                error TEXT NOT NULL DEFAULT '',
                started_at_ms INTEGER NOT NULL,
                completed_at_ms INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_derivatives_archive_files_lookup
                ON derivatives_archive_files(
                    symbol, market_type, data_type, interval, status, period
                );

            CREATE TABLE IF NOT EXISTS futures_reference_bars (
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                kind TEXT NOT NULL,
                interval TEXT NOT NULL,
                open_time INTEGER NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                close_time INTEGER NOT NULL,
                source TEXT NOT NULL,
                ingested_at_ms INTEGER NOT NULL,
                PRIMARY KEY (symbol, market_type, kind, interval, open_time)
            );
            CREATE INDEX IF NOT EXISTS idx_futures_reference_bars_lookup
                ON futures_reference_bars(
                    symbol, market_type, kind, interval, open_time
                );

            CREATE TABLE IF NOT EXISTS funding_rates (
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                calc_time INTEGER NOT NULL,
                funding_interval_hours INTEGER NOT NULL,
                funding_rate REAL NOT NULL,
                source TEXT NOT NULL,
                ingested_at_ms INTEGER NOT NULL,
                PRIMARY KEY (symbol, market_type, calc_time)
            );
            CREATE INDEX IF NOT EXISTS idx_funding_rates_lookup
                ON funding_rates(symbol, market_type, calc_time);

            CREATE TABLE IF NOT EXISTS microstructure_captures (
                capture_id TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                market_type TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at_ms INTEGER NOT NULL,
                completed_at_ms INTEGER NOT NULL,
                output_dir TEXT NOT NULL,
                manifest_path TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_microstructure_captures_status
                ON microstructure_captures(status, completed_at_ms);

            CREATE TABLE IF NOT EXISTS microstructure_capture_symbols (
                capture_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                raw_path TEXT NOT NULL,
                normalized_path TEXT NOT NULL,
                initial_snapshot_path TEXT NOT NULL,
                raw_sha256 TEXT NOT NULL,
                normalized_sha256 TEXT NOT NULL,
                raw_messages INTEGER NOT NULL,
                normalized_rows INTEGER NOT NULL,
                depth_messages INTEGER NOT NULL,
                trade_messages INTEGER NOT NULL,
                book_ticker_messages INTEGER NOT NULL,
                sequence_gap_count INTEGER NOT NULL,
                crossed_book_count INTEGER NOT NULL,
                invalid_event_count INTEGER NOT NULL,
                replay_smoke_passed INTEGER NOT NULL,
                error TEXT NOT NULL,
                PRIMARY KEY (capture_id, symbol),
                FOREIGN KEY (capture_id) REFERENCES microstructure_captures(capture_id)
            );
            CREATE INDEX IF NOT EXISTS idx_microstructure_symbols_lookup
                ON microstructure_capture_symbols(symbol, capture_id);
            """
        )
        self._ensure_archive_columns(conn)
        conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS clear_changed_candle_origin
            AFTER UPDATE OF symbol, market_type, interval, open_time,
                            open, high, low, close, volume, close_time, quote_volume,
                            trade_count, taker_buy_base_volume, taker_buy_quote_volume,
                            source ON candles
            WHEN NEW.archive_origin_id IS NOT NULL AND (
                NEW.symbol IS NOT OLD.symbol OR NEW.market_type IS NOT OLD.market_type
                OR NEW.interval IS NOT OLD.interval OR NEW.open_time IS NOT OLD.open_time
                OR NEW.open IS NOT OLD.open OR NEW.high IS NOT OLD.high
                OR NEW.low IS NOT OLD.low OR NEW.close IS NOT OLD.close
                OR NEW.volume IS NOT OLD.volume OR NEW.close_time IS NOT OLD.close_time
                OR NEW.quote_volume IS NOT OLD.quote_volume
                OR NEW.trade_count IS NOT OLD.trade_count
                OR NEW.taker_buy_base_volume IS NOT OLD.taker_buy_base_volume
                OR NEW.taker_buy_quote_volume IS NOT OLD.taker_buy_quote_volume
                OR NEW.source IS NOT OLD.source
            )
            BEGIN
                UPDATE candles SET archive_origin_id = NULL
                WHERE symbol = NEW.symbol AND market_type = NEW.market_type
                  AND interval = NEW.interval AND open_time = NEW.open_time;
            END
            """
        )
        conn.commit()

    @staticmethod
    def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
        """Read the existing column names of an internal schema table.

        Args:
            conn: Open SQLite connection.
            table: Internal table name selected by the caller.

        Returns:
            Set of stored column names, empty for an absent table.
        """
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {str(row["name"]) for row in rows}

    def _ensure_archive_columns(self, conn: sqlite3.Connection) -> None:
        """Add missing archive-origin fields to an older writable schema.

        Args:
            conn: Open writable SQLite connection supporting transactions.
        """
        required = {
            "checksum_sha256",
            "checksum_status",
            "rows_validated",
            "attempt_id",
        }
        if required <= self._table_columns(
            conn, "archive_files"
        ) and "archive_origin_id" in self._table_columns(conn, "candles"):
            return
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            columns = self._table_columns(conn, "archive_files")
            if "checksum_sha256" not in columns:
                conn.execute(
                    "ALTER TABLE archive_files ADD COLUMN checksum_sha256 TEXT NOT NULL DEFAULT ''"
                )
            if "checksum_status" not in columns:
                conn.execute(
                    "ALTER TABLE archive_files ADD COLUMN checksum_status TEXT NOT NULL DEFAULT 'unverified'"
                )
            if "rows_validated" not in columns:
                conn.execute(
                    "ALTER TABLE archive_files ADD COLUMN rows_validated INTEGER"
                )
            if "attempt_id" not in columns:
                conn.execute("ALTER TABLE archive_files ADD COLUMN attempt_id TEXT")
            if "archive_origin_id" not in self._table_columns(conn, "candles"):
                conn.execute("ALTER TABLE candles ADD COLUMN archive_origin_id INTEGER")

    def record_microstructure_capture(self, payload: Mapping[str, object]) -> int:
        """Persist one immutable L2 capture manifest and its per-symbol evidence.

        Args:
            payload: Complete capture manifest containing its capture ID,
                status, clocks, source paths and per-symbol evidence.

        Returns:
            Total changed catalog records, or zero for an exact replay.

        Raises:
            ValueError: The manifest, clocks or per-symbol evidence is invalid,
                or an existing capture ID is bound to different contents.
            sqlite3.Error: The catalog write cannot be committed.
        """

        header, rows = _capture_catalog_projection(payload)
        conn = self.connect()
        before_changes = conn.total_changes
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO microstructure_captures (
                    capture_id, provider, market_type, schema_version, status,
                    started_at_ms, completed_at_ms, output_dir, manifest_path, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(capture_id) DO NOTHING
                """,
                header,
            )
            if cursor.rowcount == 0:
                existing = conn.execute(
                    "SELECT payload_json FROM microstructure_captures WHERE capture_id = ?",
                    (header.capture_id,),
                ).fetchone()
                if (
                    existing is not None
                    and str(existing["payload_json"]) == header.payload_json
                ):
                    return 0
                raise ValueError(
                    f"microstructure capture_id is immutable: {header.capture_id}"
                )
            conn.execute(
                "DELETE FROM microstructure_capture_symbols WHERE capture_id = ?",
                (header.capture_id,),
            )
            conn.executemany(
                """
                INSERT INTO microstructure_capture_symbols (
                    capture_id, symbol, raw_path, normalized_path, initial_snapshot_path,
                    raw_sha256, normalized_sha256, raw_messages, normalized_rows,
                    depth_messages, trade_messages, book_ticker_messages,
                    sequence_gap_count, crossed_book_count, invalid_event_count,
                    replay_smoke_passed, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return conn.total_changes - before_changes

    def latest_microstructure_capture(
        self,
        symbol: str,
        *,
        require_passed: bool = True,
    ) -> dict[str, object] | None:
        """Read the newest catalogued capture containing one symbol.

        Args:
            symbol: Exchange symbol, normalized to uppercase.
            require_passed: Only admit a passing capture whose selected
                symbol has passed replay without integrity diagnostics.

        Returns:
            The retained full manifest, or None when no capture qualifies or
            the newest selected index disagrees with its original manifest.
        """

        conn = self.connect()
        row = conn.execute(
            """
            SELECT c.*, s.*
            FROM microstructure_captures c
            JOIN microstructure_capture_symbols s ON s.capture_id = c.capture_id
            WHERE s.symbol = ?
              AND (
                  ? = 0
                  OR (
                      c.status = 'pass'
                      AND s.replay_smoke_passed = 1
                      AND s.sequence_gap_count = 0
                      AND s.crossed_book_count = 0
                      AND s.invalid_event_count = 0
                      AND s.error = ''
                  )
              )
            ORDER BY c.completed_at_ms DESC
            LIMIT 1
            """,
            (str(symbol).upper(), 1 if require_passed else 0),
        ).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(
                str(row["payload_json"]),
                parse_float=_finite_snapshot_number,
                parse_constant=_finite_snapshot_number,
                object_pairs_hook=_unique_snapshot_json_object,
            )
            if not isinstance(payload, dict):
                return None
            header, symbols = _capture_catalog_projection(payload)
        except (ValueError, TypeError, RecursionError):
            return None
        if tuple(row[field] for field in header._fields[:-1]) != header[:-1]:
            return None
        selected = next(
            (item for item in symbols if item.symbol == row["symbol"]), None
        )
        if (
            selected is None
            or tuple(row[field] for field in selected._fields) != selected
        ):
            return None
        return payload

    @staticmethod
    def _now_ms() -> int:
        """Read the local wall clock.

        Returns:
            Current UTC epoch milliseconds, truncated to a whole millisecond.
        """
        return int(time.time() * 1000)

    def upsert_candles(
        self,
        symbol: str,
        market_type: str,
        interval: str,
        candles: Sequence[Candle],
        *,
        source: str = "binance",
        ingested_at_ms: int | None = None,
        archive_origin_id: int | None = None,
    ) -> int:
        """Validate and persist one candle batch as a single SQLite write.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the candles.
            interval: Binance candle interval.
            candles: Candle rows with exact millisecond clocks and trade counts,
                coherent finite prices and nonnegative volumes.
            source: Provenance label recorded with each changed row.
            ingested_at_ms: Optional exact UTC millisecond clock for the write.
            archive_origin_id: Identity of the native ZIP producing these observations.

        Returns:
            The number of inserted or materially updated candle observations.

        Raises:
            ValueError: A candle or explicit ingestion clock is invalid.
            sqlite3.Error: SQLite rejects the batch and rolls back its changes.
        """
        if not candles:
            return 0
        ingested = (
            self._now_ms()
            if ingested_at_ms is None
            else parse_market_integer(ingested_at_ms, field="candle ingestion time")
        )
        symbol = symbol.upper()
        rows = []
        for row_number, candle in enumerate(candles, start=1):
            if not isinstance(candle, Candle) or not candle_fields_are_valid(candle):
                raise ValueError(f"invalid candle row {row_number}")
            rows.append(
                (
                    symbol,
                    market_type,
                    interval,
                    int(candle.open_time),
                    float(candle.open),
                    float(candle.high),
                    float(candle.low),
                    float(candle.close),
                    float(candle.volume),
                    int(candle.close_time),
                    float(candle.quote_volume),
                    int(candle.trade_count),
                    float(candle.taker_buy_base_volume),
                    float(candle.taker_buy_quote_volume),
                    source,
                    ingested,
                )
            )
        conn = self.connect()
        before_changes = conn.total_changes
        with conn:
            conn.executemany(
                """
                INSERT INTO candles (
                    symbol, market_type, interval, open_time, open, high, low, close, volume,
                    close_time, quote_volume, trade_count, taker_buy_base_volume,
                    taker_buy_quote_volume, source, ingested_at_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, market_type, interval, open_time) DO UPDATE SET
                    open=excluded.open,
                    high=excluded.high,
                    low=excluded.low,
                    close=excluded.close,
                    volume=excluded.volume,
                    close_time=excluded.close_time,
                    quote_volume=excluded.quote_volume,
                    trade_count=excluded.trade_count,
                    taker_buy_base_volume=excluded.taker_buy_base_volume,
                    taker_buy_quote_volume=excluded.taker_buy_quote_volume,
                    source=excluded.source,
                    archive_origin_id=NULL,
                    ingested_at_ms=excluded.ingested_at_ms
                WHERE
                    candles.open IS NOT excluded.open OR
                    candles.high IS NOT excluded.high OR
                    candles.low IS NOT excluded.low OR
                    candles.close IS NOT excluded.close OR
                    candles.volume IS NOT excluded.volume OR
                    candles.close_time IS NOT excluded.close_time OR
                    candles.quote_volume IS NOT excluded.quote_volume OR
                    candles.trade_count IS NOT excluded.trade_count OR
                    candles.taker_buy_base_volume IS NOT excluded.taker_buy_base_volume OR
                    candles.taker_buy_quote_volume IS NOT excluded.taker_buy_quote_volume OR
                    candles.source IS NOT excluded.source
                """,
                rows,
            )
            changed_rows = max(0, conn.total_changes - before_changes)
            if archive_origin_id is not None:
                conn.executemany(
                    """
                    UPDATE candles SET archive_origin_id = ?
                    WHERE symbol = ? AND market_type = ? AND interval = ? AND open_time = ?
                      AND archive_origin_id IS NOT ?
                    """,
                    ((archive_origin_id, *row[:4], archive_origin_id) for row in rows),
                )
        return changed_rows

    def fetch_candles(
        self,
        symbol: str,
        market_type: str,
        interval: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        limit: int | None = None,
    ) -> list[Candle]:
        """Read a candle series in ascending open-time order.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the candles.
            interval: Binance candle interval.
            start_ms: Optional inclusive lower bound on candle opens.
            end_ms: Optional inclusive upper bound on candle opens.
            limit: Maximum number of the latest eligible rows, when supplied.

        Returns:
            The selected candles in chronological order. Missing optional fields
            in a legacy read-only store default to zero.

        Raises:
            ValueError: A selected clock or trade count is inexact or negative.
            sqlite3.Error: Existing candle storage cannot be read.
        """
        window_start, window_end = _sqlite_time_window(start_ms, end_ms)
        conn = self.connect()
        native_columns: tuple[str, ...] = (
            "quote_volume",
            "trade_count",
            "taker_buy_base_volume",
            "taker_buy_quote_volume",
        )
        if self._mode == "ro":
            available = self._table_columns(conn, "candles")
            if not available:
                return []
            native_columns = tuple(
                name if name in available else f"0 AS {name}" for name in native_columns
            )
        rows = conn.execute(
            f"""
            SELECT open_time, open, high, low, close, volume, close_time,
                   {", ".join(native_columns)}
            FROM candles
            WHERE symbol = ?
              AND market_type = ?
              AND interval = ?
              AND open_time >= ?
              AND open_time <= ?
            ORDER BY open_time DESC
            LIMIT ?
            """,
            (
                symbol.upper(),
                market_type,
                interval,
                window_start,
                window_end,
                _sqlite_limit(limit),
            ),
        ).fetchall()
        return [
            Candle(
                open_time=_retained_candle_integer(
                    row["open_time"], "candle open time"
                ),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
                close_time=_retained_candle_integer(
                    row["close_time"], "candle close time"
                ),
                quote_volume=float(row["quote_volume"]),
                trade_count=_retained_candle_integer(
                    row["trade_count"], "candle trade count"
                ),
                taker_buy_base_volume=float(row["taker_buy_base_volume"]),
                taker_buy_quote_volume=float(row["taker_buy_quote_volume"]),
            )
            for row in reversed(rows)
        ]

    def fetch_candles_with_coverage(
        self,
        symbol: str,
        market_type: str,
        interval: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> tuple[list[Candle], CandleCoverageQuality]:
        """Read a full series and calculate coverage from the returned rows.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the candles.
            interval: Binance candle interval used to measure missing slots.
            start_ms: Optional inclusive earliest candle open in UTC milliseconds.
            end_ms: Optional inclusive latest candle open in UTC milliseconds.

        Returns:
            Candles in chronological order and coverage for those same rows.
        """
        start_ms = None if start_ms is None else int(start_ms)
        end_ms = None if end_ms is None else int(end_ms)
        candles = self.fetch_candles(
            symbol, market_type, interval, start_ms=start_ms, end_ms=end_ms
        )
        quality = _coverage_from_ordered_opens(
            symbol.upper(),
            market_type,
            interval,
            interval_milliseconds(interval),
            (candle.open_time for candle in candles),
            start_ms=start_ms,
            end_ms=end_ms,
        )
        return candles, quality

    def coverage(
        self,
        symbol: str,
        market_type: str,
        interval: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> CandleCoverage:
        """Read the retained row count and open span of a candle window.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the candles.
            interval: Binance candle interval.
            start_ms: Optional inclusive lower bound on candle opens.
            end_ms: Optional inclusive upper bound on candle opens.

        Returns:
            The series identity, row count and first and last observed opens.
            A read-only legacy database without candles reports an empty series.

        Raises:
            ValueError: An observed open bound is inexact or negative.
        """
        window_start, window_end = _sqlite_time_window(start_ms, end_ms)
        conn = self.connect()
        if self._mode == "ro" and not self._table_columns(conn, "candles"):
            return CandleCoverage(symbol.upper(), market_type, interval, 0, None, None)
        row = conn.execute(
            """
            SELECT COUNT(*) AS count, MIN(open_time) AS first_open_time, MAX(open_time) AS last_open_time
            FROM candles
            WHERE symbol = ?
              AND market_type = ?
              AND interval = ?
              AND open_time >= ?
              AND open_time <= ?
            """,
            (symbol.upper(), market_type, interval, window_start, window_end),
        ).fetchone()
        return CandleCoverage(
            symbol=symbol.upper(),
            market_type=market_type,
            interval=interval,
            count=int(row["count"]),
            first_open_time=_retained_open_bound(row["first_open_time"]),
            last_open_time=_retained_open_bound(row["last_open_time"]),
        )

    def candle_symbols(self, market_type: str, interval: str) -> list[str]:
        """List symbols with retained rows for the selected market series.

        Args:
            market_type: Product associated with the candles.
            interval: Binance candle interval.

        Returns:
            Symbol names in alphabetical order.
        """
        rows = self.connect().execute(
            """
            SELECT DISTINCT symbol FROM candles
            WHERE market_type = ? AND interval = ?
            ORDER BY symbol
            """,
            (market_type, interval),
        )
        return [str(row["symbol"]) for row in rows]

    def candle_series(
        self,
        *,
        market_type: str | None = None,
        interval: str | None = None,
    ) -> list[CandleCoverage]:
        """List populated candle series that match the supplied filters.

        Args:
            market_type: Market type to include, when supplied.
            interval: Binance candle interval to include, when supplied.

        Returns:
            Coverage counts and observed open spans for matching series.

        Raises:
            ValueError: An observed open bound is inexact or negative.
        """
        where: list[str] = []
        params: list[object] = []
        if market_type is not None:
            where.append("market_type = ?")
            params.append(market_type)
        if interval is not None:
            where.append("interval = ?")
            params.append(interval)
        query = """
            SELECT symbol, market_type, interval, COUNT(*) AS count,
                   MIN(open_time) AS first_open_time, MAX(open_time) AS last_open_time
            FROM candles
            """
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " GROUP BY symbol, market_type, interval ORDER BY symbol, market_type, interval"
        rows = self.connect().execute(query, params).fetchall()
        return [
            CandleCoverage(
                symbol=str(row["symbol"]),
                market_type=str(row["market_type"]),
                interval=str(row["interval"]),
                count=int(row["count"]),
                first_open_time=_retained_open_bound(row["first_open_time"]),
                last_open_time=_retained_open_bound(row["last_open_time"]),
            )
            for row in rows
        ]

    def coverage_quality(
        self,
        symbol: str,
        market_type: str,
        interval: str,
        interval_ms: int,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> CandleCoverageQuality:
        """Read SQLite candle coverage and slot counts from one snapshot.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the candles.
            interval: Binance candle interval.
            interval_ms: Nominal cadence in milliseconds for fixed intervals.
            start_ms: Inclusive lower bound on opens, if supplied.
            end_ms: Inclusive upper bound on opens, if supplied.

        Returns:
            Observed candle coverage, expected slots, missing slots and ratio.

        Raises:
            ValueError: An observed open is inexact or negative.
        """
        if interval_ms <= 0:
            coverage = self.coverage(
                symbol, market_type, interval, start_ms=start_ms, end_ms=end_ms
            )
            return CandleCoverageQuality(
                coverage,
                expected_count=coverage.count,
                gap_count=0,
                coverage_ratio=1.0 if coverage.count else 0.0,
            )

        symbol = symbol.upper()
        window_start, window_end = _sqlite_time_window(start_ms, end_ms)
        bounded_start = window_start if start_ms is not None else None
        bounded_end = window_end if end_ms is not None else None
        rows = self.connect().execute(
            """
            SELECT open_time
            FROM candles
            WHERE symbol = ?
              AND market_type = ?
              AND interval = ?
              AND open_time >= ?
              AND open_time <= ?
            ORDER BY open_time ASC
            """,
            (symbol, market_type, interval, window_start, window_end),
        )
        rows.row_factory = None
        open_times = (
            value
            if type(value) is int and value >= 0
            else _retained_candle_integer(value, "candle open time")
            for (value,) in rows
        )
        return _coverage_from_ordered_opens(
            symbol,
            market_type,
            interval,
            interval_ms,
            open_times,
            start_ms=bounded_start,
            end_ms=bounded_end,
        )

    @contextmanager
    def read_snapshot(self) -> Iterator[sqlite3.Connection]:
        """Hold one SQLite snapshot across a group of reads.

        Yields:
            The connection in a transaction. The caller's existing transaction
            remains owned by the caller.
        """
        connection = self.connect()
        owns_snapshot = not connection.in_transaction
        if owns_snapshot:
            connection.execute("BEGIN")
        try:
            yield connection
        finally:
            if owns_snapshot:
                connection.rollback()

    def coverage_with_archives(
        self,
        symbol: str,
        market_type: str,
        interval: str,
        interval_ms: int,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> tuple[CandleCoverageQuality, list[ArchiveFileRecord]]:
        """Read candle coverage and matching archive receipts from one snapshot.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the candles and archives.
            interval: Binance candle interval.
            interval_ms: Nominal cadence in milliseconds for fixed intervals.
            start_ms: Inclusive lower bound on candle opens, if supplied.
            end_ms: Inclusive upper bound on candle opens, if supplied.

        Returns:
            Candle coverage for the requested window and archive records for the series.
        """
        with self.read_snapshot() as connection:
            coverage = self.coverage_quality(
                symbol,
                market_type,
                interval,
                interval_ms,
                start_ms=start_ms,
                end_ms=end_ms,
            )
            archives = self.archive_files(
                symbol=symbol, market_type=market_type, interval=interval
            )
            if any(record.native_origin_id is not None for record in archives):
                window_start, window_end = _sqlite_time_window(start_ms, end_ms)
                rows = connection.execute(
                    """
                    SELECT archive_origin_id, COUNT(*)
                    FROM candles
                    WHERE symbol = ? AND market_type = ? AND interval = ?
                      AND open_time BETWEEN ? AND ? AND archive_origin_id IS NOT NULL
                    GROUP BY archive_origin_id
                    """,
                    (symbol.upper(), market_type, interval, window_start, window_end),
                )
                counts = {origin_id: count for origin_id, count in rows}
                archives = [
                    replace(
                        record,
                        native_origin_rows=counts.get(record.native_origin_id, 0),
                    )
                    if record.native_origin_id is not None
                    else record
                    for record in archives
                ]
            return coverage, archives

    def latest_open_time(self, symbol: str, market_type: str, interval: str) -> int | None:
        """Find the most recent stored candle open for one market series.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the candles.
            interval: Binance candle interval.

        Returns:
            The latest open in epoch milliseconds, or None for an empty series.

        Raises:
            ValueError: The retained open is inexact or negative.
        """
        row = (
            self.connect()
            .execute(
                """
            SELECT open_time
            FROM candles
            WHERE symbol = ? AND market_type = ? AND interval = ?
            ORDER BY open_time DESC LIMIT 1
            """,
                (symbol.upper(), market_type, interval),
            )
            .fetchone()
        )
        return _retained_open_bound(row["open_time"]) if row is not None else None

    def upsert_agg_trades(
        self,
        symbol: str,
        market_type: str,
        trades: Sequence[AggTrade],
        *,
        source: str = "binance_public_archive_aggTrades",
        ingested_at_ms: int | None = None,
    ) -> int:
        """Validate and retain aggregate trades for a single market series.

        Args:
            symbol: Exchange market symbol used for the retained series.
            market_type: Market type used for the retained series.
            trades: Aggregate trades to apply in input order.
            source: Source label stored with each trade.
            ingested_at_ms: Optional explicit write time in epoch milliseconds.

        Returns:
            The number of inserted or materially updated trades.

        Raises:
            ValueError: A row has invalid amounts, IDs, time or side flags.
        """
        if not trades:
            return 0
        normalized_symbol = symbol.upper()
        ingested = (
            self._now_ms()
            if ingested_at_ms is None
            else parse_market_integer(ingested_at_ms, field="trade ingestion time")
        )
        rows: list[tuple[object, ...]] = []
        for trade in trades:
            price, quantity = parse_aggregate_trade_amounts(trade.price, trade.quantity)
            trade_id = parse_market_integer(
                trade.agg_trade_id, field="aggregate trade ID"
            )
            trade_time_ms = parse_market_integer(
                trade.trade_time_ms, field="trade time"
            )
            first_trade_id = parse_market_integer(
                trade.first_trade_id, field="first trade ID"
            )
            last_trade_id = parse_market_integer(
                trade.last_trade_id, field="last trade ID"
            )
            if (
                trade_id < 0
                or trade_time_ms <= 0
                or not 0 <= first_trade_id <= last_trade_id
            ):
                raise ValueError(
                    "aggregate trades require nonnegative ordered IDs and a positive time"
                )
            rows.append(
                (
                    normalized_symbol,
                    market_type,
                    trade_id,
                    price,
                    quantity,
                    first_trade_id,
                    last_trade_id,
                    trade_time_ms,
                    int(parse_aggregate_trade_flag(trade.is_buyer_maker)),
                    int(parse_aggregate_trade_flag(trade.best_match)),
                    source,
                    ingested,
                )
            )
        conn = self.connect()
        before_changes = conn.total_changes
        conn.executemany(
            """
            INSERT INTO agg_trades (
                symbol, market_type, agg_trade_id, price, quantity, first_trade_id, last_trade_id,
                trade_time_ms, is_buyer_maker, best_match, source, ingested_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, market_type, agg_trade_id) DO UPDATE SET
                price=excluded.price,
                quantity=excluded.quantity,
                first_trade_id=excluded.first_trade_id,
                last_trade_id=excluded.last_trade_id,
                trade_time_ms=excluded.trade_time_ms,
                is_buyer_maker=excluded.is_buyer_maker,
                best_match=excluded.best_match,
                source=excluded.source,
                ingested_at_ms=excluded.ingested_at_ms
            WHERE
                agg_trades.price IS NOT excluded.price OR
                agg_trades.quantity IS NOT excluded.quantity OR
                agg_trades.first_trade_id IS NOT excluded.first_trade_id OR
                agg_trades.last_trade_id IS NOT excluded.last_trade_id OR
                agg_trades.trade_time_ms IS NOT excluded.trade_time_ms OR
                agg_trades.is_buyer_maker IS NOT excluded.is_buyer_maker OR
                agg_trades.best_match IS NOT excluded.best_match OR
                agg_trades.source IS NOT excluded.source
            """,
            rows,
        )
        conn.commit()
        return max(0, conn.total_changes - before_changes)

    @staticmethod
    def _agg_trade_from_row(row: sqlite3.Row) -> AggTrade:
        """Decode selected SQLite columns into a retained aggregate trade.

        Args:
            row: Query row containing the stored trade fields.

        Returns:
            Aggregate trade with the selected market and native IDs.
        """
        return AggTrade(
            symbol=str(row["symbol"]),
            market_type=str(row["market_type"]),
            agg_trade_id=int(row["agg_trade_id"]),
            price=float(row["price"]),
            quantity=float(row["quantity"]),
            first_trade_id=int(row["first_trade_id"]),
            last_trade_id=int(row["last_trade_id"]),
            trade_time_ms=int(row["trade_time_ms"]),
            is_buyer_maker=bool(int(row["is_buyer_maker"])),
            best_match=bool(int(row["best_match"])),
        )

    def fetch_agg_trades(
        self,
        symbol: str,
        market_type: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        limit: int | None = None,
    ) -> list[AggTrade]:
        """Read the retained aggregate trades for a market series.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the trades.
            start_ms: Optional inclusive earliest trade time.
            end_ms: Optional inclusive latest trade time.
            limit: Optional maximum number of the newest matching trades.

        Returns:
            Trades ordered by ascending exchange time and aggregate ID.
            A legacy read-only store without an aggregate table returns no rows.
        """
        window_start, window_end = _sqlite_time_window(start_ms, end_ms)
        conn = self.connect()
        if self._mode == "ro" and not self._table_columns(conn, "agg_trades"):
            return []
        rows = conn.execute(
            """
            SELECT symbol, market_type, agg_trade_id, price, quantity, first_trade_id, last_trade_id,
                   trade_time_ms, is_buyer_maker, best_match
            FROM agg_trades
            WHERE symbol = ?
              AND market_type = ?
              AND trade_time_ms >= ?
              AND trade_time_ms <= ?
            ORDER BY trade_time_ms DESC, agg_trade_id DESC
            LIMIT ?
            """,
            (
                symbol.upper(),
                market_type,
                window_start,
                window_end,
                _sqlite_limit(limit),
            ),
        ).fetchall()
        return [self._agg_trade_from_row(row) for row in reversed(rows)]

    def agg_trade_coverage(
        self,
        symbol: str,
        market_type: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> AggTradeCoverage:
        """Measure the retained count and bounds of aggregate trades.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the trades.
            start_ms: Optional inclusive earliest trade time.
            end_ms: Optional inclusive latest trade time.

        Returns:
            The count and extrema of trade times and aggregate IDs.
        """
        window_start, window_end = _sqlite_time_window(start_ms, end_ms)
        conn = self.connect()
        row = conn.execute(
            """
            SELECT COUNT(*) AS count,
                   MIN(trade_time_ms) AS first_trade_time_ms,
                   MAX(trade_time_ms) AS last_trade_time_ms,
                   MIN(agg_trade_id) AS first_agg_trade_id,
                   MAX(agg_trade_id) AS last_agg_trade_id
            FROM agg_trades
            WHERE symbol = ?
              AND market_type = ?
              AND trade_time_ms >= ?
              AND trade_time_ms <= ?
            """,
            (symbol.upper(), market_type, window_start, window_end),
        ).fetchone()
        return AggTradeCoverage(
            symbol=symbol.upper(),
            market_type=market_type,
            count=int(row["count"]),
            first_trade_time_ms=row["first_trade_time_ms"],
            last_trade_time_ms=row["last_trade_time_ms"],
            first_agg_trade_id=row["first_agg_trade_id"],
            last_agg_trade_id=row["last_agg_trade_id"],
        )

    def fetch_agg_trade_buckets(
        self,
        symbol: str,
        market_type: str,
        *,
        bucket_ms: int = 1000,
        start_ms: int | None = None,
        end_ms: int | None = None,
        limit: int | None = None,
    ) -> list[AggTradeBucket]:
        """Group retained aggregate trades into UTC-aligned time buckets.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the trades.
            bucket_ms: Width of each bucket in milliseconds, with a minimum of one.
            start_ms: Optional inclusive earliest trade time.
            end_ms: Optional inclusive latest trade time.
            limit: Optional maximum number of the newest nonempty buckets.

        Returns:
            Buckets in open-time order with prices, turnover and taker totals.
            A legacy read-only store without an aggregate table returns no buckets.

        Raises:
            ValueError: A selected bucket contains a nonfinite or invalid amount.
        """
        width = max(1, int(bucket_ms))
        window_start, window_end = _sqlite_time_window(start_ms, end_ms)
        conn = self.connect()
        if self._mode == "ro" and not self._table_columns(conn, "agg_trades"):
            return []
        rows = conn.execute(
            """
            WITH normalized AS (
                SELECT
                    ((trade_time_ms / ?) * ?) AS bucket_open_time,
                    symbol,
                    market_type,
                    agg_trade_id,
                    price,
                    quantity,
                    price * quantity AS notional,
                    trade_time_ms,
                    is_buyer_maker
                FROM agg_trades
                WHERE symbol = ?
                  AND market_type = ?
                  AND trade_time_ms >= ?
                  AND trade_time_ms <= ?
            ),
            ranked AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY bucket_open_time
                        ORDER BY trade_time_ms ASC, agg_trade_id ASC
                    ) AS rn_first,
                    ROW_NUMBER() OVER (
                        PARTITION BY bucket_open_time
                        ORDER BY trade_time_ms DESC, agg_trade_id DESC
                    ) AS rn_last
                FROM normalized
            )
            SELECT
                bucket_open_time,
                MIN(symbol) AS symbol,
                MIN(market_type) AS market_type,
                MIN(trade_time_ms) AS first_time_ms,
                MAX(trade_time_ms) AS last_time_ms,
                MAX(CASE WHEN rn_first = 1 THEN price END) AS first_price,
                MAX(CASE WHEN rn_last = 1 THEN price END) AS last_price,
                MAX(price) AS high_price,
                MIN(price) AS low_price,
                SUM(quantity) AS total_quantity,
                SUM(notional) AS total_notional,
                SUM(CASE WHEN is_buyer_maker = 0 THEN quantity ELSE 0 END) AS buy_quantity,
                SUM(CASE WHEN is_buyer_maker = 0 THEN notional ELSE 0 END) AS buy_notional,
                SUM(CASE WHEN is_buyer_maker != 0 THEN quantity ELSE 0 END) AS sell_quantity,
                SUM(CASE WHEN is_buyer_maker != 0 THEN notional ELSE 0 END) AS sell_notional,
                COUNT(*) AS aggregate_count,
                SUM(CASE WHEN is_buyer_maker = 0 THEN 1 ELSE 0 END) AS buyer_taker_count,
                SUM(CASE WHEN is_buyer_maker != 0 THEN 1 ELSE 0 END) AS seller_taker_count,
                MAX(notional) AS max_trade_notional
            FROM ranked
            GROUP BY bucket_open_time
            ORDER BY bucket_open_time DESC
            LIMIT ?
            """,
            (
                width,
                width,
                symbol.upper(),
                market_type,
                window_start,
                window_end,
                _sqlite_limit(limit),
            ),
        ).fetchall()
        def amount(row: sqlite3.Row, field: str) -> float:
            """Read a finite bucket field and qualify any invalid value by its open.

            Args:
                row: Selected aggregate bucket row.
                field: Expected numeric column name.

            Returns:
                The finite amount.

            Raises:
                ValueError: The selected bucket field is invalid.
            """
            try:
                return parse_market_amount(row[field])
            except ValueError as exc:
                raise ValueError(
                    f"aggregate bucket {row['bucket_open_time']} has invalid {field}"
                ) from exc

        return [
            AggTradeBucket(
                symbol=str(row["symbol"]),
                market_type=str(row["market_type"]),
                open_time=int(row["bucket_open_time"]),
                first_time_ms=int(row["first_time_ms"]),
                last_time_ms=int(row["last_time_ms"]),
                first_price=amount(row, "first_price"),
                last_price=amount(row, "last_price"),
                high_price=amount(row, "high_price"),
                low_price=amount(row, "low_price"),
                total_quantity=amount(row, "total_quantity"),
                total_notional=amount(row, "total_notional"),
                buy_quantity=amount(row, "buy_quantity"),
                buy_notional=amount(row, "buy_notional"),
                sell_quantity=amount(row, "sell_quantity"),
                sell_notional=amount(row, "sell_notional"),
                aggregate_count=int(row["aggregate_count"]),
                buyer_taker_count=int(row["buyer_taker_count"]),
                seller_taker_count=int(row["seller_taker_count"]),
                max_trade_notional=amount(row, "max_trade_notional"),
            )
            for row in reversed(rows)
        ]

    @staticmethod
    def _finite_positive(payload: Mapping[str, object], key: str) -> float:
        """Decode a required, positive finite book amount.

        Args:
            payload: Native book field mapping.
            key: Field name used in validation diagnostics.

        Returns:
            The positive finite value.

        Raises:
            ValueError: The field is missing or is not a positive finite amount.
        """
        try:
            value = parse_market_amount(payload[key])
        except KeyError as exc:
            raise ValueError(f"top-of-book missing numeric {key}") from exc
        except ValueError as exc:
            raise ValueError(f"top-of-book {key} must be finite and positive") from exc
        if value <= 0.0:
            raise ValueError(f"top-of-book {key} must be finite and positive")
        return value

    def insert_top_of_book_snapshot(
        self,
        provider: str,
        symbol: str,
        market_type: str,
        payload: Mapping[str, object],
        *,
        ts_ms: int | None = None,
        ingested_at_ms: int | None = None,
    ) -> int:
        """Store a validated best bid and ask with their derived metrics.

        Args:
            provider: Venue or source identifier.
            symbol: Exchange market symbol.
            market_type: Market type associated with the book.
            payload: Book ticker with bid and ask amounts and prices.
            ts_ms: Optional exact capture time in epoch milliseconds.
            ingested_at_ms: Optional exact write time in epoch milliseconds.

        Returns:
            One for a new or changed snapshot, or zero for an exact replay.

        Raises:
            ValueError: A clock, quote or resulting depth is invalid.
        """
        timestamp = (
            self._now_ms()
            if ts_ms is None
            else parse_market_integer(ts_ms, field="snapshot time")
        )
        ingested = (
            self._now_ms()
            if ingested_at_ms is None
            else parse_market_integer(ingested_at_ms, field="snapshot ingestion time")
        )
        bid_price = self._finite_positive(payload, "bidPrice")
        ask_price = self._finite_positive(payload, "askPrice")
        bid_qty = self._finite_positive(payload, "bidQty")
        ask_qty = self._finite_positive(payload, "askQty")
        if ask_price < bid_price:
            raise ValueError("top-of-book askPrice is below bidPrice")
        spread = ask_price - bid_price
        mid_price = bid_price + (spread / 2.0)
        spread_bps = (spread / mid_price) * 10_000.0
        depth_notional = bid_price * bid_qty + ask_price * ask_qty
        if not math.isfinite(depth_notional):
            raise ValueError("top-of-book depth notional must be finite")
        before_changes = self.connect().total_changes
        self.connect().execute(
            """
            INSERT INTO top_of_book_snapshots (
                provider, symbol, market_type, ts_ms, bid_price, bid_qty, ask_price, ask_qty,
                mid_price, spread, spread_bps, depth_notional, payload_json, ingested_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(provider, symbol, market_type, ts_ms) DO UPDATE SET
                bid_price=excluded.bid_price,
                bid_qty=excluded.bid_qty,
                ask_price=excluded.ask_price,
                ask_qty=excluded.ask_qty,
                mid_price=excluded.mid_price,
                spread=excluded.spread,
                spread_bps=excluded.spread_bps,
                depth_notional=excluded.depth_notional,
                payload_json=excluded.payload_json,
                ingested_at_ms=excluded.ingested_at_ms
            WHERE
                top_of_book_snapshots.bid_price IS NOT excluded.bid_price OR
                top_of_book_snapshots.bid_qty IS NOT excluded.bid_qty OR
                top_of_book_snapshots.ask_price IS NOT excluded.ask_price OR
                top_of_book_snapshots.ask_qty IS NOT excluded.ask_qty OR
                top_of_book_snapshots.payload_json IS NOT excluded.payload_json
            """,
            (
                provider,
                symbol.upper(),
                market_type,
                timestamp,
                bid_price,
                bid_qty,
                ask_price,
                ask_qty,
                mid_price,
                spread,
                spread_bps,
                depth_notional,
                json.dumps(dict(payload), sort_keys=True),
                ingested,
            ),
        )
        self.connect().commit()
        return max(0, self.connect().total_changes - before_changes)

    @staticmethod
    def _top_of_book_from_row(row: sqlite3.Row) -> TopOfBookSnapshot:
        """Decode a normalized top-of-book row for retained inspection.

        Args:
            row: Query row containing the projected book and clock fields.

        Returns:
            The normalized quote, quantities and capture and ingestion clocks.
        """
        return TopOfBookSnapshot(
            symbol=str(row["symbol"]),
            market_type=str(row["market_type"]),
            provider=str(row["provider"]),
            ts_ms=parse_market_integer(row["ts_ms"], field="snapshot time"),
            bid_price=float(row["bid_price"]),
            bid_qty=float(row["bid_qty"]),
            ask_price=float(row["ask_price"]),
            ask_qty=float(row["ask_qty"]),
            mid_price=float(row["mid_price"]),
            spread=float(row["spread"]),
            spread_bps=float(row["spread_bps"]),
            depth_notional=float(row["depth_notional"]),
            ingested_at_ms=parse_market_integer(
                row["ingested_at_ms"], field="snapshot ingestion time"
            ),
        )

    def fetch_top_of_book(
        self,
        symbol: str,
        market_type: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        limit: int | None = None,
        available_by_ms: int | None = None,
    ) -> list[TopOfBookSnapshot]:
        """Read normalized book snapshots from the selected market window.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the book.
            start_ms: Optional inclusive earliest snapshot time.
            end_ms: Optional inclusive latest snapshot time.
            limit: Optional maximum number of the newest matching rows.
            available_by_ms: Inclusive cutoff for both the capture and ingestion
                clocks in epoch milliseconds, or None for any retained row.

        Returns:
            Retained book snapshots in capture-time order. An older database
            without the optional book table yields an empty list.

        Raises:
            ValueError: An availability, capture or ingestion clock is invalid.
            sqlite3.Error: Existing book storage cannot be read.
        """
        window_start, window_end = _sqlite_time_window(start_ms, end_ms)
        availability_end = (
            _SQLITE_INTEGER_MAX
            if available_by_ms is None
            else parse_market_integer(
                available_by_ms, field="snapshot availability time"
            )
        )
        conn = self.connect()
        try:
            rows = conn.execute(
                """
                SELECT provider, symbol, market_type, ts_ms, bid_price, bid_qty, ask_price, ask_qty,
                       mid_price, spread, spread_bps, depth_notional, ingested_at_ms
                FROM top_of_book_snapshots
                WHERE symbol = ?
                  AND market_type = ?
                  AND ts_ms >= ?
                  AND ts_ms <= ?
                  AND ingested_at_ms <= ?
                ORDER BY ts_ms DESC
                LIMIT ?
                """,
                (
                    symbol.upper(),
                    market_type,
                    window_start,
                    min(window_end, availability_end),
                    availability_end,
                    _sqlite_limit(limit),
                ),
            ).fetchall()
        except sqlite3.OperationalError:
            if self._table_columns(conn, "top_of_book_snapshots"):
                raise
            return []
        return [self._top_of_book_from_row(row) for row in reversed(rows)]

    def latest_top_of_book(
        self,
        symbol: str,
        market_type: str,
        *,
        available_by_ms: int | None = None,
    ) -> TopOfBookSnapshot | None:
        """Read the newest qualifying normalized book for a series.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the book.
            available_by_ms: Inclusive capture and ingestion cutoff in epoch
                milliseconds, or None for the newest retained observation.

        Returns:
            The newest eligible book, or None when the series has no match.

        Raises:
            ValueError: An availability, capture or ingestion clock is invalid.
            sqlite3.Error: Existing book storage cannot be read.
        """
        rows = self.fetch_top_of_book(
            symbol, market_type, limit=1, available_by_ms=available_by_ms
        )
        return rows[-1] if rows else None

    def insert_snapshot(
        self,
        provider: str,
        symbol: str,
        market_type: str,
        kind: str,
        payload: Mapping[str, object] | Sequence[Mapping[str, object]],
        *,
        ts_ms: int | None = None,
    ) -> int:
        """Write a raw market response under its source and capture clock.

        Args:
            provider: Venue or source identifier.
            symbol: Exchange market symbol.
            market_type: Market type associated with the response.
            kind: Market response type such as book ticker or trades.
            payload: Mapping or sequence of records supplied by the source.
            ts_ms: Optional exact capture time in epoch milliseconds.

        Returns:
            One when the snapshot is written or replaced.

        Raises:
            ValueError: The capture clock is invalid.
            TypeError: The payload cannot be represented as JSON.
        """
        timestamp = (
            self._now_ms()
            if ts_ms is None
            else parse_market_integer(ts_ms, field="snapshot time")
        )
        self.connect().execute(
            """
            INSERT OR REPLACE INTO market_snapshots
                (provider, symbol, market_type, kind, ts_ms, payload_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                provider,
                symbol.upper(),
                market_type,
                kind,
                timestamp,
                json.dumps(payload, sort_keys=True),
            ),
        )
        self.connect().commit()
        return 1

    def latest_snapshot(self, symbol: str, market_type: str, kind: str) -> dict[str, object] | list[object] | None:
        """Read the newest raw market response of the selected type.

        Args:
            symbol: Exchange market symbol.
            market_type: Market type associated with the response.
            kind: Market response type to read.

        Returns:
            The latest retained mapping or list, or None when the reading is
            missing, undecodable or outside those result shapes.
        """
        row = self.connect().execute(
            """
            SELECT payload_json
            FROM market_snapshots
            WHERE symbol = ? AND market_type = ? AND kind = ?
            ORDER BY ts_ms DESC
            LIMIT 1
            """,
            (symbol.upper(), market_type, kind),
        ).fetchone()
        payload = _decode_snapshot_payload(row)
        return payload if isinstance(payload, (dict, list)) else None

    def insert_sync_run(self, payload: Mapping[str, object]) -> int:
        """Record one locally observed market-data synchronization run.

        Args:
            payload: Synchronization outcome and counters to persist.

        Returns:
            The new run's SQLite row ID.

        Raises:
            ValueError: The run contains a nonfinite JSON number.
            TypeError: The run contains a value that JSON cannot represent.
        """
        encoded = json.dumps(dict(payload), sort_keys=True, allow_nan=False)
        cursor = self.connect().execute(
            "INSERT INTO sync_runs (created_at_ms, payload_json) VALUES (?, ?)",
            (self._now_ms(), encoded),
        )
        self.connect().commit()
        return int(cast(int, cursor.lastrowid))

    def insert_api_rate_limit_snapshot(
        self,
        provider: str,
        market_type: str,
        payload: Mapping[str, object],
        *,
        ts_ms: int | None = None,
    ) -> int:
        """Retain a venue rate-limit observation by capture time.

        Args:
            provider: Venue or source identifier.
            market_type: Market type associated with the limits.
            payload: Rate-limit fields reported by the provider.
            ts_ms: Optional exact capture time in epoch milliseconds.

        Returns:
            One for a new or changed observation, or zero for an exact replay.

        Raises:
            ValueError: The clock is invalid or the payload is not finite JSON.
            TypeError: The payload contains a value that JSON cannot represent.
        """
        timestamp = (
            self._now_ms()
            if ts_ms is None
            else parse_market_integer(ts_ms, field="rate-limit snapshot time")
        )
        encoded = json.dumps(dict(payload), sort_keys=True, allow_nan=False)
        before_changes = self.connect().total_changes
        self.connect().execute(
            """
            INSERT INTO api_rate_limit_snapshots(provider, market_type, ts_ms, payload_json)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(provider, market_type, ts_ms) DO UPDATE SET
                payload_json=excluded.payload_json
            WHERE api_rate_limit_snapshots.payload_json IS NOT excluded.payload_json
            """,
            (provider, market_type, timestamp, encoded),
        )
        self.connect().commit()
        return max(0, self.connect().total_changes - before_changes)

    def latest_api_rate_limit_snapshot(
        self,
        provider: str = "binance",
        market_type: str = "spot",
    ) -> dict[str, object] | None:
        """Read the newest rate-limit response for a venue and market.

        Args:
            provider: Venue or source identifier.
            market_type: Market type associated with the limits.

        Returns:
            The retained limit fields, or None when the latest observation
            is missing or cannot be decoded as an object with finite values and unique fields.
        """
        row = self.connect().execute(
            """
            SELECT payload_json
            FROM api_rate_limit_snapshots
            WHERE provider = ? AND market_type = ?
            ORDER BY ts_ms DESC
            LIMIT 1
            """,
            (provider, market_type),
        ).fetchone()
        payload = _decode_snapshot_payload(row, strict_budget_json=True)
        return payload if isinstance(payload, dict) else None

    def begin_archive_file(
        self,
        *,
        url: str,
        symbol: str,
        market_type: str,
        interval: str,
        period: str,
        started_at_ms: int | None = None,
        attempt_id: str | None = None,
    ) -> bool:
        """Record an archive attempt within its retained series and period.

        Args:
            url: Exact archive ZIP URL used by the receipt.
            symbol: Exchange market symbol.
            market_type: Market type associated with the archive.
            interval: Destination candle interval.
            period: Known archive date or month.
            started_at_ms: Optional explicit attempt start in epoch milliseconds.
            attempt_id: Optional identity used to fence later writes for this import.

        Returns:
            True when the attempt starts. False leaves a conflicting or owned
            receipt intact.
        """
        timestamp = self._now_ms() if started_at_ms is None else int(started_at_ms)
        conn = self.connect()
        cursor = conn.execute(
            """
            INSERT INTO archive_files(
                url, symbol, market_type, interval, period, status, rows_inserted,
                bytes_downloaded, sha256, checksum_sha256, checksum_status, error,
                started_at_ms, completed_at_ms, attempt_id
            )
            VALUES (?, ?, ?, ?, ?, 'started', 0, 0, '', '', 'unverified', '', ?, NULL, ?)
            ON CONFLICT(url) DO UPDATE SET
                status='started',
                period=COALESCE(NULLIF(archive_files.period, ''), excluded.period),
                error='',
                started_at_ms=excluded.started_at_ms,
                completed_at_ms=NULL,
                attempt_id=excluded.attempt_id
            WHERE archive_files.symbol = excluded.symbol
              AND archive_files.market_type = excluded.market_type
              AND archive_files.interval = excluded.interval
              AND (archive_files.period = '' OR excluded.period = ''
                   OR archive_files.period = excluded.period)
              AND (archive_files.status <> 'started' OR archive_files.attempt_id IS NULL
                   OR excluded.attempt_id IS NOT NULL)
            """,
            (url, symbol.upper(), market_type, interval, period, timestamp, attempt_id),
        )
        conn.commit()
        return cursor.rowcount == 1

    @contextmanager
    def archive_write_transaction(self, url: str, attempt_id: str) -> Iterator[bool]:
        """Check archive ownership under the same reservation as the next write.

        Args:
            url: Exact archive ZIP URL used by the receipt.
            attempt_id: Identity supplied when the importer started.

        Yields:
            Whether the attempt owns the current started receipt. One guarded
            write may commit the reservation.
        """
        conn = self.connect()
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT 1 FROM archive_files WHERE url = ? AND attempt_id = ? AND status = 'started'",
                (url, attempt_id),
            ).fetchone()
            yield row is not None

    def register_native_archive_origin(
        self, url: str, attempt_id: str, sha256: str, checksum_sha256: str
    ) -> int:
        """Allocate or reuse the immutable identity of checksum-matched ZIP bytes.

        Args:
            url: Exact URL of the native candle archive.
            attempt_id: Current importer identity for the URL.
            sha256: Digest computed from the downloaded archive.
            checksum_sha256: Digest supplied by the source sidecar.

        Returns:
            Origin identity available for the importing route's candle rows.

        Raises:
            ValueError: The digests disagree or contain a malformed SHA-256.
            RuntimeError: Another importer has replaced the attempt.
        """
        digest = sha256.lower()
        if (
            re.fullmatch(r"[a-f0-9]{64}", digest) is None
            or digest != checksum_sha256.lower()
        ):
            raise ValueError("native candle archive requires matching SHA-256 digests")
        with self.archive_write_transaction(url, attempt_id) as owned:
            if not owned:
                raise RuntimeError(
                    "archive attempt was replaced before registering native evidence"
                )
            conn = self.connect()
            conn.execute(
                """
                INSERT INTO candle_archive_origins(url, sha256)
                VALUES (?, ?) ON CONFLICT(url, sha256) DO NOTHING
                """,
                (url, digest),
            )
            row = conn.execute(
                "SELECT id FROM candle_archive_origins WHERE url = ? AND sha256 = ?",
                (url, digest),
            ).fetchone()
            return int(row["id"])

    def complete_archive_file(
        self,
        *,
        url: str,
        status: str,
        rows_inserted: int,
        bytes_downloaded: int,
        sha256: str,
        rows_validated: int | None = None,
        checksum_sha256: str = "",
        checksum_status: str = "unverified",
        error: str = "",
        completed_at_ms: int | None = None,
        attempt_id: str | None = None,
        native_origin_id: int | None = None,
    ) -> bool:
        """Record the outcome and checksum evidence of an archive attempt.

        Args:
            url: Exact archive ZIP URL used by the existing receipt.
            status: Final ingestion status recorded by the caller.
            rows_inserted: Number of inserted or updated candle rows.
            bytes_downloaded: Size of the downloaded ZIP in bytes.
            sha256: SHA-256 digest calculated for the ZIP.
            rows_validated: Validated candle rows applied to the store, when measured.
            checksum_sha256: Digest supplied by the checksum sidecar, when available.
            checksum_status: Outcome of the ZIP checksum comparison.
            error: Error detail to retain with a failed attempt.
            completed_at_ms: Optional explicit completion in epoch milliseconds.
            attempt_id: Identity of the importer allowed to record this outcome.
            native_origin_id: Native candle origin completed by this attempt.

        Returns:
            True when the receipt accepts the outcome, or False when ownership differs.
        """
        timestamp = self._now_ms() if completed_at_ms is None else int(completed_at_ms)
        conn = self.connect()
        cursor = conn.execute(
            """
            UPDATE archive_files
            SET status = ?,
                rows_inserted = ?,
                rows_validated = ?,
                bytes_downloaded = ?,
                sha256 = ?,
                checksum_sha256 = ?,
                checksum_status = ?,
                error = ?,
                completed_at_ms = ?
            WHERE url = ? AND attempt_id IS ? AND (attempt_id IS NULL OR status = 'started')
            """,
            (
                status,
                max(0, int(rows_inserted)),
                None if rows_validated is None else max(0, int(rows_validated)),
                max(0, int(bytes_downloaded)),
                str(sha256 or ""),
                str(checksum_sha256 or ""),
                str(checksum_status or "unverified"),
                str(error or ""),
                timestamp,
                url,
                attempt_id,
            ),
        )
        with conn:
            if (
                cursor.rowcount == 1
                and native_origin_id is not None
                and status == "complete"
                and checksum_status == "verified"
                and rows_validated is not None
                and rows_validated > 0
            ):
                conn.execute(
                    """
                    UPDATE candle_archive_origins
                    SET completed_at_ms = COALESCE(completed_at_ms, ?)
                    WHERE id = ? AND url = ? AND sha256 = ?
                    """,
                    (timestamp, native_origin_id, url, sha256.lower()),
                )
        return cursor.rowcount == 1

    def archive_file_status(self, url: str) -> str | None:
        """Read the current ingestion state of a candle archive URL.

        Args:
            url: Exact source archive URL used as the receipt identity.

        Returns:
            The stored status, or None if no receipt exists.
        """
        row = self.connect().execute(
            "SELECT status FROM archive_files WHERE url = ?",
            (url,),
        ).fetchone()
        return str(row["status"]) if row is not None else None

    def archive_files(
        self,
        *,
        symbol: str | None = None,
        market_type: str | None = None,
        interval: str | None = None,
        status: str | None = None,
        url: str | None = None,
    ) -> list[ArchiveFileRecord]:
        """Return archive receipts matching the supplied series or URL.

        Args:
            symbol: Optional exchange symbol.
            market_type: Optional market type.
            interval: Optional Binance candle interval.
            status: Optional retained ingestion status.
            url: Optional exact archive URL.

        Returns:
            Matching receipts in symbol, interval and URL order.
        """
        conn = self.connect()
        optional_fields = {
            "rows_validated": "NULL",
            "checksum_sha256": "''",
            "checksum_status": "'unverified'",
        }
        projection = list(optional_fields)
        native_origin = """
            SELECT origin.id FROM candle_archive_origins AS origin
            WHERE origin.url = archive_files.url
              AND origin.sha256 = lower(archive_files.sha256)
              AND origin.completed_at_ms IS NOT NULL
        """
        if self._mode == "ro":
            columns = self._table_columns(conn, "archive_files")
            if not columns:
                return []
            projection = [
                name if name in columns else f"{default} AS {name}"
                for name, default in optional_fields.items()
            ]
            if "archive_origin_id" not in self._table_columns(
                conn, "candles"
            ) or not self._table_columns(conn, "candle_archive_origins"):
                native_origin = "NULL"
        where: list[str] = []
        params: list[object] = []
        if url is not None:
            where.append("url = ?")
            params.append(url)
        if symbol is not None:
            where.append("symbol = ?")
            params.append(symbol.upper())
        if market_type is not None:
            where.append("market_type = ?")
            params.append(market_type)
        if interval is not None:
            where.append("interval = ?")
            params.append(interval)
        if status is not None:
            where.append("status = ?")
            params.append(status)
        query = f"""
            SELECT url, symbol, market_type, interval, period, status, rows_inserted,
                   bytes_downloaded, sha256, {", ".join(projection)},
                   error, started_at_ms, completed_at_ms,
                   ({native_origin}) AS native_origin_id
            FROM archive_files
            """
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " ORDER BY symbol, interval, url"
        rows = conn.execute(query, params).fetchall()
        return [
            ArchiveFileRecord(
                url=str(row["url"]),
                symbol=str(row["symbol"]),
                market_type=str(row["market_type"]),
                interval=str(row["interval"]),
                period=str(row["period"]),
                status=str(row["status"]),
                rows_inserted=int(row["rows_inserted"]),
                bytes_downloaded=int(row["bytes_downloaded"]),
                sha256=str(row["sha256"]),
                checksum_sha256=str(row["checksum_sha256"]),
                checksum_status=str(row["checksum_status"]),
                error=str(row["error"]),
                started_at_ms=int(row["started_at_ms"]),
                completed_at_ms=(
                    int(row["completed_at_ms"])
                    if row["completed_at_ms"] is not None
                    else None
                ),
                rows_validated=(
                    int(row["rows_validated"])
                    if row["rows_validated"] is not None
                    else None
                ),
                native_origin_id=row["native_origin_id"],
            )
            for row in rows
        ]

    def upsert_futures_reference_bars(
        self,
        records: Sequence[FuturesReferenceBar],
        *,
        source: str,
        ingested_at_ms: int | None = None,
    ) -> int:
        """Retain reference bars by series, reference kind and open time.

        Args:
            records: Parsed futures reference bars in the caller's input order.
            source: Provenance label stored with every row.
            ingested_at_ms: Optional explicit UTC epoch-millisecond write time.

        Returns:
            Number of inserted or materially changed bars. An exact replay
            leaves the previous ingestion time unchanged.

        Raises:
            ValueError: An input clock, observation or ingestion time is invalid.
        """
        if not records:
            return 0
        timestamp = (
            self._now_ms()
            if ingested_at_ms is None
            else parse_market_integer(
                ingested_at_ms, field="derivatives ingestion time"
            )
        )
        if timestamp < 0:
            raise ValueError("derivatives ingestion time must be nonnegative")
        rows = [
            (
                record.symbol.upper(),
                record.market_type,
                record.kind,
                record.interval,
                *_reference_bar_values(
                    record.kind,
                    record.open_time,
                    record.close_time,
                    (record.open, record.high, record.low, record.close),
                ),
                source,
                timestamp,
            )
            for record in records
        ]
        before = self.connect().total_changes
        with self.connect():
            self.connect().executemany(
                """
            INSERT INTO futures_reference_bars(
                symbol, market_type, kind, interval, open_time, open, high, low,
                close, close_time, source, ingested_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, market_type, kind, interval, open_time) DO UPDATE SET
                open=excluded.open,
                high=excluded.high,
                low=excluded.low,
                close=excluded.close,
                close_time=excluded.close_time,
                source=excluded.source,
                ingested_at_ms=excluded.ingested_at_ms
            WHERE futures_reference_bars.open IS NOT excluded.open
               OR futures_reference_bars.high IS NOT excluded.high
               OR futures_reference_bars.low IS NOT excluded.low
               OR futures_reference_bars.close IS NOT excluded.close
               OR futures_reference_bars.close_time IS NOT excluded.close_time
               OR futures_reference_bars.source IS NOT excluded.source
                """,
                rows,
            )
        return max(0, self.connect().total_changes - before)

    def upsert_funding_rates(
        self,
        records: Sequence[FundingRateRecord],
        *,
        source: str,
        ingested_at_ms: int | None = None,
    ) -> int:
        """Retain funding observations by market and calculation time.

        Args:
            records: Parsed funding rates with their observed interval in hours.
            source: Provenance label stored with every row.
            ingested_at_ms: Optional explicit UTC epoch-millisecond write time.

        Returns:
            Number of inserted or materially changed funding observations.
            An exact replay leaves the previous ingestion time unchanged.

        Raises:
            ValueError: An input clock, observation or ingestion time is invalid.
        """
        if not records:
            return 0
        timestamp = (
            self._now_ms()
            if ingested_at_ms is None
            else parse_market_integer(
                ingested_at_ms, field="derivatives ingestion time"
            )
        )
        if timestamp < 0:
            raise ValueError("derivatives ingestion time must be nonnegative")
        rows = [
            (
                record.symbol.upper(),
                record.market_type,
                *_funding_values(
                    record.calc_time, record.funding_interval_hours, record.funding_rate
                ),
                source,
                timestamp,
            )
            for record in records
        ]
        before = self.connect().total_changes
        with self.connect():
            self.connect().executemany(
                """
            INSERT INTO funding_rates(
                symbol, market_type, calc_time, funding_interval_hours,
                funding_rate, source, ingested_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, market_type, calc_time) DO UPDATE SET
                funding_interval_hours=excluded.funding_interval_hours,
                funding_rate=excluded.funding_rate,
                source=excluded.source,
                ingested_at_ms=excluded.ingested_at_ms
            WHERE funding_rates.funding_interval_hours IS NOT excluded.funding_interval_hours
               OR funding_rates.funding_rate IS NOT excluded.funding_rate
               OR funding_rates.source IS NOT excluded.source
                """,
                rows,
            )
        return max(0, self.connect().total_changes - before)

    def fetch_futures_reference_bars(
        self,
        symbol: str,
        *,
        kind: str = "premium_index",
        market_type: str = "futures",
        interval: str = "1m",
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> list[FuturesReferenceBar]:
        """Read retained reference bars without mixing their reference kinds.

        Args:
            symbol: Exchange symbol, matched case-insensitively by uppercasing.
            kind: Reference series, such as premium_index or mark_price.
            market_type: Market associated with the observations.
            interval: Native reference bar interval.
            start_ms: Optional inclusive earliest open in epoch milliseconds.
            end_ms: Optional inclusive latest open in epoch milliseconds.

        Returns:
            Matching reference bars in ascending open-time order.

        Raises:
            ValueError: A retained clock or reference value is invalid.
        """
        window_start, window_end = _sqlite_time_window(start_ms, end_ms)
        conn = self.connect()
        rows = conn.execute(
            """
            SELECT symbol, market_type, kind, interval, open_time, open, high,
                   low, close, close_time
            FROM futures_reference_bars
            WHERE symbol = ?
              AND market_type = ?
              AND kind = ?
              AND interval = ?
              AND open_time >= ?
              AND open_time <= ?
            ORDER BY open_time
            """,
            (
                symbol.upper(),
                market_type,
                kind,
                interval,
                window_start,
                window_end,
            ),
        ).fetchall()
        return [
            FuturesReferenceBar(
                str(row["symbol"]),
                str(row["market_type"]),
                str(row["kind"]),
                str(row["interval"]),
                *_reference_bar_values(
                    str(row["kind"]),
                    row["open_time"],
                    row["close_time"],
                    (row["open"], row["high"], row["low"], row["close"]),
                ),
            )
            for row in rows
        ]

    def fetch_funding_rates(
        self,
        symbol: str,
        *,
        market_type: str = "futures",
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> list[FundingRateRecord]:
        """Read the observed historical funding rates and settlement cadence.

        Args:
            symbol: Exchange symbol, matched case-insensitively by uppercasing.
            market_type: Market associated with the funding observations.
            start_ms: Optional inclusive earliest calculation time.
            end_ms: Optional inclusive latest calculation time.

        Returns:
            Matching observations in ascending calculation-time order.

        Raises:
            ValueError: A retained clock, cadence or rate is invalid.
        """
        window_start, window_end = _sqlite_time_window(start_ms, end_ms)
        conn = self.connect()
        rows = conn.execute(
            """
            SELECT symbol, market_type, calc_time, funding_interval_hours,
                   funding_rate
            FROM funding_rates
            WHERE symbol = ?
              AND market_type = ?
              AND calc_time >= ?
              AND calc_time <= ?
            ORDER BY calc_time
            """,
            (symbol.upper(), market_type, window_start, window_end),
        ).fetchall()
        return [
            FundingRateRecord(
                str(row["symbol"]),
                str(row["market_type"]),
                *_funding_values(
                    row["calc_time"], row["funding_interval_hours"], row["funding_rate"]
                ),
            )
            for row in rows
        ]

    def begin_derivatives_archive_file(
        self,
        *,
        url: str,
        symbol: str,
        market_type: str,
        data_type: str,
        interval: str,
        period: str,
        started_at_ms: int | None = None,
    ) -> None:
        """Record the start of processing one derivatives source archive.

        Args:
            url: Exact source URL used as the receipt identity.
            symbol: Exchange symbol associated with the archive.
            market_type: Market associated with its observations.
            data_type: Native archive family such as fundingRate.
            interval: Native bar interval, or an empty string for funding.
            period: Native archive period label.
            started_at_ms: Optional UTC epoch-millisecond start time.

        An existing receipt is marked started with a fresh start time and
        no completion time; its existing counts and digests are retained.
        """
        timestamp = self._now_ms() if started_at_ms is None else int(started_at_ms)
        self.connect().execute(
            """
            INSERT INTO derivatives_archive_files(
                url, symbol, market_type, data_type, interval, period, status,
                rows_inserted, rows_read, bytes_downloaded, sha256,
                checksum_sha256, checksum_status, row_stream_sha256, error,
                started_at_ms, completed_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, 'started', 0, 0, 0, '', '',
                    'unverified', '', '', ?, NULL)
            ON CONFLICT(url) DO UPDATE SET
                status='started',
                error='',
                started_at_ms=excluded.started_at_ms,
                completed_at_ms=NULL
            """,
            (
                url,
                symbol.upper(),
                market_type,
                data_type,
                interval,
                period,
                timestamp,
            ),
        )
        self.connect().commit()

    def complete_derivatives_archive_file(
        self,
        *,
        url: str,
        status: str,
        rows_inserted: int,
        rows_read: int,
        bytes_downloaded: int,
        sha256: str,
        checksum_sha256: str,
        checksum_status: str,
        row_stream_sha256: str,
        error: str = "",
        completed_at_ms: int | None = None,
    ) -> None:
        """Update the processing result of an existing derivatives receipt.

        Args:
            url: Exact source archive URL.
            status: Terminal or observed processing state.
            rows_inserted: Count of changed stored rows, clamped at zero.
            rows_read: Count of parsed rows, clamped at zero.
            bytes_downloaded: Archive byte count, clamped at zero.
            sha256: Digest of the downloaded archive.
            checksum_sha256: Digest supplied by the archive checksum source.
            checksum_status: Verification result, or unverified when empty.
            row_stream_sha256: Digest of the canonical ordered parsed rows.
            error: Error diagnostic, retained up to 500 characters.
            completed_at_ms: Optional UTC epoch-millisecond completion time.

        A URL without an existing receipt is unchanged.
        """
        timestamp = self._now_ms() if completed_at_ms is None else int(completed_at_ms)
        self.connect().execute(
            """
            UPDATE derivatives_archive_files
            SET status=?, rows_inserted=?, rows_read=?, bytes_downloaded=?,
                sha256=?, checksum_sha256=?, checksum_status=?,
                row_stream_sha256=?, error=?, completed_at_ms=?
            WHERE url=?
            """,
            (
                status,
                max(0, int(rows_inserted)),
                max(0, int(rows_read)),
                max(0, int(bytes_downloaded)),
                str(sha256 or ""),
                str(checksum_sha256 or ""),
                str(checksum_status or "unverified"),
                str(row_stream_sha256 or ""),
                str(error or "")[:500],
                timestamp,
                url,
            ),
        )
        self.connect().commit()

    def derivatives_archive_file_status(self, url: str) -> str | None:
        """Read the current ingestion state of a derivatives archive URL.

        Args:
            url: Exact source archive URL used as the receipt identity.

        Returns:
            The stored status, or None if no receipt exists.
        """
        row = self.connect().execute(
            "SELECT status FROM derivatives_archive_files WHERE url = ?", (url,)
        ).fetchone()
        return str(row["status"]) if row is not None else None

    def derivatives_archive_files(
        self,
        *,
        symbol: str | None = None,
        data_type: str | None = None,
        status: str | None = None,
    ) -> list[DerivativesArchiveFileRecord]:
        """Read matching derivatives source archive receipts.

        Args:
            symbol: Optional exchange symbol, normalized to uppercase.
            data_type: Optional native derivatives archive family.
            status: Optional retained processing state.

        Returns:
            Matching receipts ordered by symbol, data type, interval and period.
        """
        where: list[str] = []
        params: list[object] = []
        if symbol is not None:
            where.append("symbol = ?")
            params.append(symbol.upper())
        if data_type is not None:
            where.append("data_type = ?")
            params.append(data_type)
        if status is not None:
            where.append("status = ?")
            params.append(status)
        query = """
            SELECT url, symbol, market_type, data_type, interval, period, status,
                   rows_inserted, rows_read, bytes_downloaded, sha256,
                   checksum_sha256, checksum_status, row_stream_sha256, error,
                   started_at_ms, completed_at_ms
            FROM derivatives_archive_files
        """
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " ORDER BY symbol, data_type, interval, period"
        rows = self.connect().execute(query, params).fetchall()
        return [
            DerivativesArchiveFileRecord(
                url=str(row["url"]),
                symbol=str(row["symbol"]),
                market_type=str(row["market_type"]),
                data_type=str(row["data_type"]),
                interval=str(row["interval"]),
                period=str(row["period"]),
                status=str(row["status"]),
                rows_inserted=int(row["rows_inserted"]),
                rows_read=int(row["rows_read"]),
                bytes_downloaded=int(row["bytes_downloaded"]),
                sha256=str(row["sha256"]),
                checksum_sha256=str(row["checksum_sha256"]),
                checksum_status=str(row["checksum_status"]),
                row_stream_sha256=str(row["row_stream_sha256"]),
                error=str(row["error"]),
                started_at_ms=int(row["started_at_ms"]),
                completed_at_ms=(
                    int(row["completed_at_ms"])
                    if row["completed_at_ms"] is not None
                    else None
                ),
            )
            for row in rows
        ]
