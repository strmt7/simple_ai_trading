from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from simple_ai_trading.api import Candle
from simple_ai_trading.market_store import MarketDataStore


@pytest.mark.parametrize("with_checksums", [False, True])
def test_market_data_store_preserves_legacy_archive_counts(
    tmp_path: Path, with_checksums: bool
) -> None:
    db_path = tmp_path / "legacy-market.sqlite"
    url = "https://data.binance.vision/legacy.zip"
    with closing(sqlite3.connect(db_path)) as prior:
        prior.execute(
            """CREATE TABLE archive_files(
                url TEXT PRIMARY KEY, symbol TEXT NOT NULL, market_type TEXT NOT NULL,
                interval TEXT NOT NULL, period TEXT NOT NULL, status TEXT NOT NULL,
                rows_inserted INTEGER NOT NULL, bytes_downloaded INTEGER NOT NULL,
                sha256 TEXT NOT NULL, error TEXT NOT NULL, started_at_ms INTEGER NOT NULL,
                completed_at_ms INTEGER
            )"""
        )
        prior.execute(
            "INSERT INTO archive_files VALUES (?, 'BTCUSDC', 'spot', '1s', "
            "'2026-01-01', 'complete', 2, 100, ?, '', 15, 16)",
            (url, "a" * 64),
        )
        if with_checksums:
            prior.execute("ALTER TABLE archive_files ADD COLUMN checksum_sha256 TEXT")
            prior.execute("ALTER TABLE archive_files ADD COLUMN checksum_status TEXT")
            prior.execute(
                "UPDATE archive_files SET checksum_sha256=?, checksum_status='verified'",
                ("A" * 64,),
            )
        prior.commit()

    with MarketDataStore(db_path) as store:
        (receipt,) = store.archive_files(url=url)
        assert receipt.rows_inserted == 2 and receipt.rows_validated is None
        assert receipt.has_candle_evidence
        assert receipt.has_verified_checksum is with_checksums


def test_native_archive_origin_migration_preserves_existing_candles(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy-candles.sqlite"
    candle = Candle(1_767_225_600_000, 100, 101, 99, 100, 1, 1_767_225_600_999)
    with MarketDataStore(db_path) as store:
        assert store.upsert_candles("BTCUSDC", "spot", "1s", [candle]) == 1
        conn = store.connect()
        conn.execute("DROP TRIGGER IF EXISTS clear_changed_candle_origin")
        if "archive_origin_id" in store._table_columns(conn, "candles"):
            conn.execute("ALTER TABLE candles DROP COLUMN archive_origin_id")
        conn.commit()
    with MarketDataStore(db_path) as store:
        assert store.fetch_candles("BTCUSDC", "spot", "1s") == [candle]
        conn = store.connect()
        (origin,) = conn.execute("SELECT archive_origin_id FROM candles").fetchone()
        assert origin is None


def test_opening_only_an_existing_market_store_preserves_a_missing_path(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "market data %" / "market.sqlite"
    store = MarketDataStore(db_path, create=False)
    with pytest.raises(sqlite3.OperationalError):
        store.connect()
    assert not db_path.parent.exists()
    with MarketDataStore(db_path) as writer:
        assert writer.archive_files() == []
    with store:
        assert store.archive_files() == []


def test_market_data_store_read_only_connection_rejects_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "market data %.sqlite"
    with MarketDataStore(db_path) as writer:
        assert writer.archive_files() == []
    original = db_path.read_bytes()
    with MarketDataStore(db_path, read_only=True) as store:
        assert store.archive_files() == []
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            store.connect().execute("CREATE TABLE unexpected_data (value INTEGER)")
    assert db_path.read_bytes() == original


def test_market_data_store_retries_after_schema_initialization_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MarketDataStore(tmp_path / "reopened-market.sqlite")
    connections = []

    def fail_initialization(conn: sqlite3.Connection) -> None:
        connections.append(conn)
        raise sqlite3.OperationalError("schema initialization interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_init_schema", fail_initialization)
        with pytest.raises(
            sqlite3.OperationalError, match="schema initialization interrupted"
        ):
            store.connect()
    (failed,) = connections
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        failed.execute("SELECT 1")
    with store:
        assert store.archive_files() == []


@pytest.mark.parametrize(
    ("actual", "sidecar"), [("invalid", "invalid"), ("a" * 64, "b" * 64)]
)
def test_native_archive_origin_requires_matching_sha256(
    tmp_path: Path, actual: str, sidecar: str
) -> None:
    url = "https://data.binance.vision/native.zip"
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        assert store.begin_archive_file(
            url=url,
            symbol="BTCUSDC",
            market_type="spot",
            interval="1s",
            period="2026-01-01",
            attempt_id="active",
        )
        with pytest.raises(ValueError, match="requires matching SHA-256 digests"):
            store.register_native_archive_origin(url, "active", actual, sidecar)
        assert store.archive_files(url=url)[0].native_origin_id is None


def test_archive_receipt_rejects_an_unowned_outcome(tmp_path: Path) -> None:
    url = "https://data.binance.vision/owned.zip"
    scope = dict(
        url=url, symbol="BTCUSDC", market_type="spot", interval="1s", period=""
    )
    outcome = dict(
        url=url,
        status="complete",
        rows_inserted=2,
        bytes_downloaded=123,
        sha256="a" * 64,
    )
    with MarketDataStore(tmp_path / "owned-archive.sqlite") as store:
        assert store.begin_archive_file(**scope, attempt_id="import")
        assert not store.begin_archive_file(**scope)
        assert not store.complete_archive_file(**outcome, attempt_id="other")
        assert not store.complete_archive_file(**outcome)
        assert store.archive_file_status(url) == "started"
        assert store.complete_archive_file(**outcome, attempt_id="import")
        assert not store.complete_archive_file(**outcome, attempt_id="import")
        assert store.archive_file_status(url) == "complete"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("open_time", 1_000.5),
        ("close_time", 999),
        ("trade_count", True),
        ("quote_volume", -0.5),
    ],
)
def test_market_data_store_rejects_an_invalid_candle_before_the_first_write(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    first = Candle(0, 100, 101, 99, 100, 1, 999)
    second = replace(first, open_time=1000, close_time=1999)
    malformed = replace(second, **{field: value})
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        with pytest.raises(ValueError, match="invalid candle row 2"):
            store.upsert_candles("BTCUSDC", "spot", "1s", [first, malformed])
        assert store.fetch_candles("BTCUSDC", "spot", "1s") == []


def test_market_data_store_rejects_an_inexact_candle_ingestion_clock(
    tmp_path: Path,
) -> None:
    candle = Candle(0, 100, 101, 99, 100, 1, 999)
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        with pytest.raises(ValueError, match="candle ingestion time"):
            store.upsert_candles("BTCUSDC", "spot", "1s", [candle], ingested_at_ms=12.5)
        assert store.fetch_candles("BTCUSDC", "spot", "1s") == []


def test_market_data_store_rolls_back_a_failed_candle_batch(tmp_path: Path) -> None:
    first = Candle(0, 100, 101, 99, 100, 1, 999)
    rejected = replace(first, open_time=1000, close_time=1999)
    later = replace(first, open_time=2000, close_time=2999)
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        connection = store.connect()
        connection.executescript(
            """
            CREATE TRIGGER reject_test_candle BEFORE INSERT ON candles
            WHEN NEW.open_time = 1000
            BEGIN
                SELECT RAISE(ABORT, 'fixture rejected the second candle');
            END;
            """
        )
        with pytest.raises(
            sqlite3.IntegrityError, match="fixture rejected the second candle"
        ):
            store.upsert_candles("BTCUSDC", "spot", "1s", [first, rejected])
        assert not connection.in_transaction
        assert store.upsert_candles("BTCUSDC", "spot", "1s", [later]) == 1
        assert store.fetch_candles("BTCUSDC", "spot", "1s") == [later]


@pytest.mark.parametrize(
    ("field", "value", "diagnostic"),
    [
        ("open_time", 0.5, "candle open time"),
        ("close_time", 999.5, "candle close time"),
        ("trade_count", 1.25, "candle trade count"),
        ("open_time", -1, "candle open time"),
        ("close_time", -1, "candle close time"),
        ("trade_count", -1, "candle trade count"),
    ],
)
def test_retained_candle_read_requires_exact_nonnegative_numbers(
    tmp_path: Path,
    field: str,
    value: float,
    diagnostic: str,
) -> None:
    db_path = tmp_path / "market.sqlite"
    with MarketDataStore(db_path) as writer:
        writer.upsert_candles(
            "BTCUSDC", "spot", "1s", [Candle(0, 100, 101, 99, 100, 1, 999)]
        )
        with writer.connect() as connection:
            connection.execute(f"UPDATE candles SET {field} = ?", (value,))
    original = db_path.read_bytes()
    with MarketDataStore(db_path, read_only=True) as reader:
        empty = reader.coverage("ETHUSDC", "spot", "1s")
        assert empty.count == 0
        assert empty.first_open_time is None and empty.last_open_time is None
        with pytest.raises(ValueError, match=diagnostic):
            reader.fetch_candles("BTCUSDC", "spot", "1s")
        if field == "open_time":
            with pytest.raises(ValueError, match=diagnostic):
                reader.latest_open_time("BTCUSDC", "spot", "1s")
            with pytest.raises(ValueError, match=diagnostic):
                reader.coverage("BTCUSDC", "spot", "1s")
            with pytest.raises(ValueError, match=diagnostic):
                reader.candle_series()
    assert db_path.read_bytes() == original


def test_legacy_candle_read_preserves_an_exact_text_trade_count(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy-market.sqlite"
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute(
            """CREATE TABLE candles (
                symbol TEXT, market_type TEXT, interval TEXT, open_time INTEGER,
                open REAL, high REAL, low REAL, close REAL, volume REAL,
                close_time INTEGER, trade_count TEXT
            )"""
        )
        connection.execute(
            "INSERT INTO candles VALUES ('BTCUSDC', 'spot', '1s', 0, "
            "100, 101, 99, 100, 1, 999, '9007199254740993')"
        )
    with MarketDataStore(db_path, read_only=True) as reader:
        (candle,) = reader.fetch_candles("BTCUSDC", "spot", "1s")
    assert candle.trade_count == 9_007_199_254_740_993
    assert candle.quote_volume == 0.0


def test_market_data_store_null_open_time_does_not_change_coverage(
    tmp_path: Path,
) -> None:
    candles = [
        Candle(0, 100.0, 100.0, 100.0, 100.0, 1.0, 59_999),
        Candle(120_000, 100.0, 100.0, 100.0, 100.0, 1.0, 179_999),
    ]
    with MarketDataStore(tmp_path / "candle-open-time.sqlite") as store:
        store.upsert_candles("BTCUSDC", "spot", "1m", candles)
        with pytest.raises(sqlite3.IntegrityError, match=r"candles\.open_time"):
            store.connect().execute(
                "UPDATE candles SET open_time = NULL WHERE open_time = 0"
            )
        quality = store.coverage_quality("BTCUSDC", "spot", "1m", 60_000)

    assert quality.coverage.count == 2
    assert quality.expected_count == 3
    assert quality.gap_count == 1


@pytest.mark.parametrize("caller_owns_transaction", [True, False])
def test_market_data_store_releases_only_its_own_archive_snapshot_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caller_owns_transaction: bool
) -> None:
    with MarketDataStore(tmp_path / "archive-snapshot-error.sqlite") as store:
        connection = store.connect()
        if caller_owns_transaction:
            connection.execute("BEGIN")

        def failed_archive_read(**_kwargs):
            raise RuntimeError("archive read interrupted")

        monkeypatch.setattr(store, "archive_files", failed_archive_read)
        with pytest.raises(RuntimeError, match="archive read interrupted"):
            store.coverage_with_archives("BTCUSDC", "spot", "1m", 60_000)

        assert connection.in_transaction is caller_owns_transaction
        connection.rollback()


def test_market_data_store_reports_empty_bounded_coverage(tmp_path: Path) -> None:
    with MarketDataStore(tmp_path / "empty-window.sqlite") as store:
        quality = store.coverage_quality(
            "BTCUSDC",
            "spot",
            "1m",
            60_000,
            start_ms=0,
            end_ms=180_000,
        )
        inverted = store.coverage_quality(
            "BTCUSDC",
            "spot",
            "1m",
            60_000,
            start_ms=180_000,
            end_ms=0,
        )

    assert quality.expected_count == 4
    assert quality.gap_count == 4
    assert quality.coverage_ratio == 0.0
    assert inverted.expected_count == 0
    assert inverted.gap_count == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("bidPrice", float("nan")),
        ("askPrice", float("inf")),
        ("bidQty", float("-inf")),
        ("askQty", 0.0),
        ("askQty", -1.0),
        ("bidPrice", True),
        ("bidQty", True),
    ],
)
def test_market_data_store_rejects_non_finite_or_non_positive_top_of_book_values(
    tmp_path: Path,
    key: str,
    value: float | bool,
) -> None:
    payload = {
        "bidPrice": 99.0,
        "bidQty": 2.0,
        "askPrice": 101.0,
        "askQty": 3.0,
        key: value,
    }

    with (
        MarketDataStore(tmp_path / f"invalid-{key}-{value!s}.sqlite") as store,
        pytest.raises(ValueError, match=rf"{key} must be finite and positive"),
    ):
        store.insert_top_of_book_snapshot("binance", "BTCUSDT", "spot", payload)


@pytest.mark.parametrize("clock", [True, 1_767_225_600_000.5])
def test_snapshot_writers_reject_noninteger_clocks(
    tmp_path: Path, clock: float | bool
) -> None:
    book = {"bidPrice": "100", "bidQty": "2", "askPrice": "101", "askQty": "3"}
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        with pytest.raises(ValueError, match="snapshot time"):
            store.insert_snapshot(
                "binance", "BTCUSDC", "spot", "book_ticker", book, ts_ms=clock
            )
        with pytest.raises(ValueError, match="rate-limit snapshot time"):
            store.insert_api_rate_limit_snapshot(
                "binance", "spot", {"weight": 1}, ts_ms=clock
            )
        with pytest.raises(ValueError, match="snapshot time"):
            store.insert_top_of_book_snapshot(
                "binance", "BTCUSDC", "spot", book, ts_ms=clock
            )
        with pytest.raises(ValueError, match="snapshot ingestion time"):
            store.insert_top_of_book_snapshot(
                "binance", "BTCUSDC", "spot", book, ingested_at_ms=clock
            )
        assert store.latest_snapshot("BTCUSDC", "spot", "book_ticker") is None
        assert store.latest_api_rate_limit_snapshot() is None
        assert store.latest_top_of_book("BTCUSDC", "spot") is None


def test_budget_snapshot_rejects_nonfinite_amounts_before_opening_database(
    tmp_path: Path,
) -> None:
    path = tmp_path / "unopened.sqlite"
    store = MarketDataStore(path)
    try:
        with pytest.raises(ValueError):
            store.insert_api_rate_limit_snapshot(
                "binance", "spot", {"lines": [{"remaining": float("inf")}]}, ts_ms=1
            )

        assert not path.exists()
        finite = {"retry_after_seconds": 0.5, "lines": [{"remaining": 1200}]}
        assert (
            store.insert_api_rate_limit_snapshot("binance", "spot", finite, ts_ms=1)
            == 1
        )
        assert store.latest_api_rate_limit_snapshot() == finite
    finally:
        store.close()


def test_top_of_book_requires_both_sides(tmp_path: Path) -> None:
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        with pytest.raises(ValueError, match="missing numeric askQty"):
            store.insert_top_of_book_snapshot(
                "binance",
                "BTCUSDC",
                "spot",
                {"bidPrice": "100", "bidQty": "2", "askPrice": "101"},
            )


def test_market_data_store_keeps_extreme_top_of_book_metrics_finite(
    tmp_path: Path,
) -> None:
    with MarketDataStore(tmp_path / "extreme-book.sqlite") as store:
        assert (
            store.insert_top_of_book_snapshot(
                "binance",
                "BTCUSDT",
                "spot",
                {
                    "bidPrice": 1e308,
                    "bidQty": 1e-308,
                    "askPrice": 1e308,
                    "askQty": 1e-308,
                },
            )
            == 1
        )
        snapshot = store.latest_top_of_book("BTCUSDT", "spot")
        assert snapshot is not None
        assert snapshot.mid_price == 1e308
        assert math.isfinite(snapshot.depth_notional)

        with pytest.raises(ValueError, match="depth notional must be finite"):
            store.insert_top_of_book_snapshot(
                "binance",
                "BTCUSDT",
                "spot",
                {
                    "bidPrice": 1e308,
                    "bidQty": 1e308,
                    "askPrice": 1e308,
                    "askQty": 1e308,
                },
                ts_ms=1,
            )
        assert len(store.fetch_top_of_book("BTCUSDT", "spot")) == 1
