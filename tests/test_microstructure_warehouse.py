from __future__ import annotations

import hashlib
import zipfile

import duckdb
import pytest

from simple_ai_trading import microstructure_warehouse as warehouse_module
from simple_ai_trading.microstructure_warehouse import MicrostructureWarehouse
from simple_ai_trading.microstructure_warehouse import official_tick_archive_url


_ZIP_ETAG = "a" * 32
_CHECKSUM_ETAG = "b" * 32
_CHECKSUM_BYTES = 100


def _insert_complete_manifest(
    warehouse: MicrostructureWarehouse,
    *,
    archive_id: str,
    period: str,
    source_hash: str,
    rows: int,
    first_ms: int,
    last_ms: int,
    data_type: str = "bookTicker",
) -> None:
    warehouse.connect().execute(
        """
        INSERT INTO archive_manifest (
            archive_id, schema_version, provider, market_type, symbol, data_type,
            period, url, archive_path, status, is_current, expected_bytes,
            compressed_bytes, uncompressed_bytes, source_sha256, expected_sha256,
            checksum_status, rows_read, derived_rows, first_exchange_time_ms,
            last_exchange_time_ms, invalid_rows, duplicate_ids, update_id_regressions,
            event_time_regressions, out_of_order_rows, crossed_books, ingested_at_ms, error
        ) VALUES (
            ?, 'binance-usdm-tick-v6', 'binance', 'futures', 'BTCUSDT',
            ?, ?, ?, '', 'complete', true, 0, 0, 0, ?, ?,
            'verified', ?, 0, ?, ?, 0, 0, 0, 0, 0, 0, 1, ''
        )
        """,
        [
            archive_id,
            data_type,
            period,
            f"https://data.binance.vision/{archive_id}.zip",
            source_hash,
            source_hash,
            rows,
            first_ms,
            last_ms,
        ],
    )


def _insert_certified_manifest(
    warehouse: MicrostructureWarehouse,
    *,
    symbol: str,
    data_type: str,
    period: str,
    size_bytes: int,
    hash_character: str,
) -> None:
    from datetime import UTC, datetime

    start_ms = int(datetime.strptime(period, "%Y-%m-%d").replace(tzinfo=UTC).timestamp() * 1000)
    first_ms = start_ms + 1_000
    last_ms = start_ms + 86_399_000
    source_hash = hash_character * 64
    url = official_tick_archive_url(symbol=symbol, data_type=data_type, period=period)
    archive_id = f"{symbol}-{data_type}-{period}"
    raw_rows = 500 if data_type == "bookDepth" else 100
    derived_rows = 50
    warehouse.connect().execute(
        """
        INSERT INTO archive_manifest (
            archive_id, schema_version, provider, market_type, symbol, data_type,
            period, url, archive_path, status, is_current, expected_bytes,
            compressed_bytes, uncompressed_bytes, source_sha256, expected_sha256,
            checksum_status, rows_read, derived_rows, first_exchange_time_ms,
            last_exchange_time_ms, invalid_rows, duplicate_ids, update_id_regressions,
            event_time_regressions, out_of_order_rows, crossed_books, ingested_at_ms, error,
            official_etag, checksum_object_size_bytes, checksum_last_modified,
            checksum_etag
        ) VALUES (
            ?, 'binance-usdm-tick-v6', 'binance', 'futures', ?, ?, ?, ?, '',
            'complete', true, ?, ?, ?, ?, ?, 'verified', ?, ?, ?, ?,
            0, 0, 0, 0, 0, 0, ?, '', ?, ?, ?, ?
        )
        """,
        [
            archive_id,
            symbol,
            data_type,
            period,
            url,
            size_bytes,
            size_bytes,
            size_bytes * 4,
            source_hash,
            source_hash,
            raw_rows,
            derived_rows,
            first_ms,
            last_ms,
            start_ms + 172_800_000,
            _ZIP_ETAG,
            _CHECKSUM_BYTES,
            f"{period}T00:00:00Z",
            _CHECKSUM_ETAG,
        ],
    )
    conn = warehouse.connect()
    if data_type == "bookTicker":
        conn.execute(
            """
            INSERT INTO book_ticker_raw
            SELECT ?, ?, i::UBIGINT, 100.0, 1.0, 101.0, 1.0,
                   ? + ((? - ?) * i) // 99,
                   ? + ((? - ?) * i) // 99
            FROM range(100) AS rows(i)
            """,
            [archive_id, symbol, first_ms, last_ms, first_ms, first_ms, last_ms, first_ms],
        )
        conn.execute(
            """
            INSERT INTO book_ticker_path_1s
            SELECT ?, ?, ? + (((? - ?) // 1000 * i) // 49) * 1000,
                   100.0, 100.0, 100.0, 101.0, 101.0, 101.0
            FROM range(50) AS rows(i)
            """,
            [
                archive_id,
                symbol,
                (first_ms // 1_000) * 1_000,
                (last_ms // 1_000) * 1_000,
                (first_ms // 1_000) * 1_000,
            ],
        )
        conn.execute(
            """
            INSERT INTO book_ticker_100ms
            SELECT ?, ?, ? + (((? - ?) // 100 * i) // 49) * 100,
                   100.0, 100.0, 100.0, 1.0,
                   101.0, 101.0, 101.0, 1.0,
                   ? + (((? - ?) // 100 * i) // 49) * 100,
                   ? + (((? - ?) // 100 * i) // 49) * 100
            FROM range(50) AS rows(i)
            """,
            [
                archive_id,
                symbol,
                (first_ms // 100) * 100,
                (last_ms // 100) * 100,
                (first_ms // 100) * 100,
                (first_ms // 100) * 100,
                (last_ms // 100) * 100,
                (first_ms // 100) * 100,
                (first_ms // 100) * 100,
                (last_ms // 100) * 100,
                (first_ms // 100) * 100,
            ],
        )
    elif data_type == "trades":
        conn.execute(
            """
            INSERT INTO trade_raw
            SELECT ?, ?, i::UBIGINT, 100.0, 1.0, 100.0,
                   ? + ((? - ?) * i) // 99, false
            FROM range(100) AS rows(i)
            """,
            [archive_id, symbol, first_ms, last_ms, first_ms],
        )
        conn.execute(
            """
            INSERT INTO trade_1s
            SELECT ?, ?, ? + (((? - ?) // 1000 * i) // 49) * 1000,
                   100.0, 100.0, 100.0, 100.0,
                   1.0, 100.0, 0.5, 0.5, 0.0, 2
            FROM range(50) AS rows(i)
            """,
            [
                archive_id,
                symbol,
                (first_ms // 1_000) * 1_000,
                (last_ms // 1_000) * 1_000,
                (first_ms // 1_000) * 1_000,
            ],
        )
    else:
        conn.execute(
            """
            INSERT INTO book_depth_aggregate_raw
            SELECT ?, ?, ? + ((? - ?) * i) // 49,
                   percentage::DECIMAL(4,2), 1.0, 100.0
            FROM range(50) AS rows(i),
                 unnest([-5.0,-4.0,-3.0,-2.0,-1.0,1.0,2.0,3.0,4.0,5.0]) bands(percentage)
            """,
            [archive_id, symbol, first_ms, last_ms, first_ms],
        )


def test_corpus_certificate_binds_only_requested_physical_partitions(
    tmp_path, monkeypatch
) -> None:
    warehouse = MicrostructureWarehouse(
        tmp_path / "certificate.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    periods = ("2026-07-08", "2026-07-09", "2026-07-10")
    data_types = ("bookTicker", "trades", "bookDepth")
    try:
        for type_index, data_type in enumerate(data_types, start=1):
            items = []
            for period_index, period in enumerate(periods, start=1):
                size_bytes = 100 * type_index + period_index
                items.append(
                    {
                        "period": period,
                        "url": official_tick_archive_url(
                            symbol="BTCUSDT",
                            data_type=data_type,
                            period=period,
                        ),
                        "size_bytes": size_bytes,
                        "last_modified": f"{period}T00:00:00Z",
                        "etag": _ZIP_ETAG,
                        "checksum_size_bytes": _CHECKSUM_BYTES,
                        "checksum_last_modified": f"{period}T00:00:00Z",
                        "checksum_etag": _CHECKSUM_ETAG,
                    }
                )
                _insert_certified_manifest(
                    warehouse,
                    symbol="BTCUSDT",
                    data_type=data_type,
                    period=period,
                    size_bytes=size_bytes,
                    hash_character=str(type_index),
                )
            first = warehouse.record_official_archive_inventory(
                symbol="BTCUSDT",
                data_type=data_type,
                items=items,
                full_history=True,
            )
            repeated = warehouse.record_official_archive_inventory(
                symbol="BTCUSDT",
                data_type=data_type,
                items=items,
                full_history=True,
            )
            assert repeated["snapshot_id"] == first["snapshot_id"]
            assert repeated["observed_at_ms"] == first["observed_at_ms"]

        physical_scopes: list[tuple[str, tuple[str, ...]]] = []
        original_physical_stats = warehouse._physical_archive_stats

        def scoped_physical_stats(**kwargs):
            archive_ids = tuple(kwargs.get("archive_ids") or ())
            physical_scopes.append((str(kwargs["data_type"]), archive_ids))
            return original_physical_stats(**kwargs)

        monkeypatch.setattr(
            warehouse, "_physical_archive_stats", scoped_physical_stats
        )
        evidence = warehouse.require_corpus_certificate(
            "BTCUSDT",
            required_start_ms=1_783_468_800_000,
            required_end_ms=1_783_641_599_999,
        )
    finally:
        warehouse.close()

    assert evidence["status"] == "pass"
    assert evidence["verified"] is True
    assert evidence["common_period_count"] == 3
    assert evidence["common_calendar_gaps"] == []
    assert len(str(evidence["certificate_sha256"])) == 64
    assert all(
        evidence["data_types"][data_type]["verified_scope_archive_count"] == 2
        for data_type in data_types
    )
    assert len(physical_scopes) == len(data_types)
    assert {data_type for data_type, _archive_ids in physical_scopes} == set(data_types)
    for data_type, archive_ids in physical_scopes:
        assert set(archive_ids) == {
            f"BTCUSDT-{data_type}-{periods[0]}",
            f"BTCUSDT-{data_type}-{periods[1]}",
        }


def test_corpus_certificate_rejects_missing_and_mutated_partitions(tmp_path) -> None:
    warehouse = MicrostructureWarehouse(
        tmp_path / "incomplete-certificate.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    period = "2026-07-09"
    try:
        for type_index, data_type in enumerate(("bookTicker", "trades", "bookDepth"), start=1):
            size_bytes = 100 + type_index
            item = {
                "period": period,
                "url": official_tick_archive_url(
                    symbol="BTCUSDT",
                    data_type=data_type,
                    period=period,
                ),
                "size_bytes": size_bytes,
                "last_modified": "2026-07-10T00:00:00Z",
                "etag": _ZIP_ETAG,
                "checksum_size_bytes": _CHECKSUM_BYTES,
                "checksum_last_modified": f"{period}T00:00:00Z",
                "checksum_etag": _CHECKSUM_ETAG,
            }
            warehouse.record_official_archive_inventory(
                symbol="BTCUSDT",
                data_type=data_type,
                items=[item],
                full_history=True,
            )
            if data_type != "bookDepth":
                _insert_certified_manifest(
                    warehouse,
                    symbol="BTCUSDT",
                    data_type=data_type,
                    period=period,
                    size_bytes=size_bytes,
                    hash_character=str(type_index),
                )

        missing = warehouse.corpus_certificate("BTCUSDT")
        assert missing["status"] == "fail"
        assert any("bookDepth:missing_manifests" in reason for reason in missing["reasons"])

        _insert_certified_manifest(
            warehouse,
            symbol="BTCUSDT",
            data_type="bookDepth",
            period=period,
            size_bytes=103,
            hash_character="3",
        )
        warehouse.connect().execute(
            "UPDATE archive_manifest SET compressed_bytes = compressed_bytes + 1 "
            "WHERE data_type = 'trades'"
        )
        mutated = warehouse.corpus_certificate("BTCUSDT")
    finally:
        warehouse.close()

    assert mutated["status"] == "fail"
    assert any("trades:invalid_manifests" in reason for reason in mutated["reasons"])


def test_corpus_certificate_allows_only_explicit_provider_depth_gaps(tmp_path) -> None:
    from datetime import UTC, datetime

    warehouse = MicrostructureWarehouse(
        tmp_path / "provider-gap.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    periods = ("2026-07-08", "2026-07-10")
    try:
        items = []
        for index, period in enumerate(periods, start=1):
            size_bytes = 100 + index
            items.append(
                {
                    "period": period,
                    "url": official_tick_archive_url(
                        symbol="BTCUSDT",
                        data_type="bookDepth",
                        period=period,
                    ),
                    "size_bytes": size_bytes,
                    "last_modified": f"{period}T00:00:00Z",
                    "etag": _ZIP_ETAG,
                    "checksum_size_bytes": _CHECKSUM_BYTES,
                    "checksum_last_modified": f"{period}T00:00:00Z",
                    "checksum_etag": _CHECKSUM_ETAG,
                }
            )
            _insert_certified_manifest(
                warehouse,
                symbol="BTCUSDT",
                data_type="bookDepth",
                period=period,
                size_bytes=size_bytes,
                hash_character=str(index),
            )
        warehouse.record_official_archive_inventory(
            symbol="BTCUSDT",
            data_type="bookDepth",
            items=items,
            full_history=True,
        )
        start_ms = int(
            datetime(2026, 7, 8, tzinfo=UTC).timestamp() * 1_000
        )
        end_ms = int(
            datetime(2026, 7, 11, tzinfo=UTC).timestamp() * 1_000
        ) - 1
        strict = warehouse.corpus_certificate(
            "BTCUSDT",
            required_data_types=("bookDepth",),
        )
        allowed = warehouse.corpus_certificate(
            "BTCUSDT",
            required_data_types=("bookDepth",),
            allow_official_gap_data_types=("bookDepth",),
        )
        bounded_allowed = warehouse.corpus_certificate(
            "BTCUSDT",
            required_data_types=("bookDepth",),
            required_start_ms=start_ms,
            required_end_ms=end_ms,
            allow_official_gap_data_types=("bookDepth",),
        )
    finally:
        warehouse.close()

    assert strict["status"] == "fail"
    assert allowed["status"] == "pass"
    assert allowed["contract"] == "official-binance-corpus-certificate-v3"
    assert allowed["common_gap_missing_data_types"] == {
        "2026-07-09": ["bookDepth"]
    }
    assert allowed["unallowed_common_calendar_gaps"] == []
    depth = allowed["data_types"]["bookDepth"]
    assert depth["requested_official_gap_periods"] == []
    assert depth["official_calendar_gaps"] == ["2026-07-09"]
    assert bounded_allowed["data_types"]["bookDepth"][
        "requested_official_gap_periods"
    ] == ["2026-07-09"]


def test_verified_unchanged_reuse_requires_intact_physical_partition(tmp_path) -> None:
    warehouse = MicrostructureWarehouse(
        tmp_path / "reusable-certificate.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    period = "2026-07-09"
    item = {
        "period": period,
        "url": official_tick_archive_url(
            symbol="BTCUSDT",
            data_type="trades",
            period=period,
        ),
        "size_bytes": 101,
        "last_modified": "2026-07-10T00:00:00Z",
        "etag": _ZIP_ETAG,
        "checksum_size_bytes": _CHECKSUM_BYTES,
        "checksum_last_modified": f"{period}T00:00:00Z",
        "checksum_etag": _CHECKSUM_ETAG,
    }
    try:
        _insert_certified_manifest(
            warehouse,
            symbol="BTCUSDT",
            data_type="trades",
            period=period,
            size_bytes=101,
            hash_character="a",
        )
        warehouse.record_official_archive_inventory(
            symbol="BTCUSDT",
            data_type="trades",
            items=[item],
            full_history=True,
        )
        reusable = warehouse.reusable_official_archives(
            symbol="BTCUSDT",
            data_type="trades",
            items=[item],
        )
        assert reusable[period].status == "skipped_verified_unchanged"

        warehouse.connect().execute(
            "DELETE FROM trade_raw WHERE archive_id = ? AND trade_id = 0",
            [f"BTCUSDT-trades-{period}"],
        )
        corrupted = warehouse.reusable_official_archives(
            symbol="BTCUSDT",
            data_type="trades",
            items=[item],
        )
        certificate = warehouse.corpus_certificate(
            "BTCUSDT",
            required_data_types=("trades",),
        )
    finally:
        warehouse.close()

    assert corrupted == {}
    assert certificate["status"] == "fail"
    corruption_reasons = certificate["data_types"]["trades"]["invalid_details"][period]
    assert "physical_raw_row_count_mismatch" in corruption_reasons
    assert "physical_raw_time_bounds_mismatch" in corruption_reasons


def test_reusable_archive_batch_skips_physical_scan_without_candidates(
    tmp_path,
    monkeypatch,
) -> None:
    warehouse = MicrostructureWarehouse(
        tmp_path / "no-reusable-candidates.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    period = "2026-07-09"
    item = {
        "period": period,
        "url": official_tick_archive_url(
            symbol="BTCUSDT",
            data_type="trades",
            period=period,
        ),
        "size_bytes": 101,
        "last_modified": "2026-07-10T00:00:00Z",
        "etag": _ZIP_ETAG,
        "checksum_size_bytes": _CHECKSUM_BYTES,
        "checksum_last_modified": "2026-07-10T00:00:00Z",
        "checksum_etag": _CHECKSUM_ETAG,
    }

    def fail_unused_scan(**_kwargs):
        raise AssertionError("a batch without reusable manifests must not scan fact tables")

    monkeypatch.setattr(warehouse, "_physical_archive_stats", fail_unused_scan)
    try:
        reusable = warehouse.reusable_official_archives(
            symbol="BTCUSDT",
            data_type="trades",
            items=[item],
        )
    finally:
        warehouse.close()

    assert reusable == {}


def test_completed_manifest_with_corrupt_rows_is_atomically_reingested(
    tmp_path,
    monkeypatch,
) -> None:
    period = "2026-07-09"
    cache_root = tmp_path / "cache"
    archive_path = (
        cache_root
        / "binance"
        / "usdm"
        / "trades"
        / "BTCUSDT"
        / f"BTCUSDT-trades-{period}.zip"
    )
    archive_path.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            f"BTCUSDT-trades-{period}.csv",
            "id,price,qty,quote_qty,time,is_buyer_maker\n"
            "1,100.0,1.0,100.0,1783555201000,false\n"
            "2,101.0,2.0,202.0,1783555202000,true\n",
        )
    source_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        warehouse_module,
        "_fetch_checksum",
        lambda *_args, **_kwargs: source_sha256,
    )
    kwargs = {
        "symbol": "BTCUSDT",
        "data_type": "trades",
        "period": period,
        "expected_bytes": archive_path.stat().st_size,
        "official_last_modified": "2026-07-10T00:00:00Z",
        "official_etag": _ZIP_ETAG,
        "checksum_object_size_bytes": _CHECKSUM_BYTES,
        "checksum_last_modified": "2026-07-10T00:00:00Z",
        "checksum_etag": _CHECKSUM_ETAG,
        "session": object(),
    }
    warehouse = MicrostructureWarehouse(
        tmp_path / "repair.duckdb",
        cache_root=cache_root,
        memory_limit="256MB",
        threads=1,
    )
    try:
        first = warehouse.ingest_public_archive(**kwargs)
        warehouse.connect().execute(
            "DELETE FROM trade_raw WHERE archive_id = ? AND trade_id = 1",
            [first.archive_id],
        )

        repaired = warehouse.ingest_public_archive(**kwargs)
        raw_rows = warehouse.connect().execute(
            "SELECT count(*) FROM trade_raw WHERE archive_id = ?",
            [first.archive_id],
        ).fetchone()[0]
        derived_rows = warehouse.connect().execute(
            "SELECT count(*) FROM trade_1s WHERE archive_id = ?",
            [first.archive_id],
        ).fetchone()[0]
    finally:
        warehouse.close()

    assert first.status == "complete"
    assert repaired.status == "complete"
    assert raw_rows == 2
    assert derived_rows == 2


def test_legacy_manifest_reingest_skips_unused_physical_scan(
    tmp_path,
    monkeypatch,
) -> None:
    period = "2026-07-09"
    cache_root = tmp_path / "cache"
    archive_path = (
        cache_root
        / "binance"
        / "usdm"
        / "trades"
        / "BTCUSDT"
        / f"BTCUSDT-trades-{period}.zip"
    )
    archive_path.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            f"BTCUSDT-trades-{period}.csv",
            "id,price,qty,quote_qty,time,is_buyer_maker\n"
            "1,100.0,1.0,100.0,1783555201000,false\n"
            "2,101.0,2.0,202.0,1783555202000,true\n",
        )
    source_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        warehouse_module,
        "_fetch_checksum",
        lambda *_args, **_kwargs: source_sha256,
    )
    kwargs = {
        "symbol": "BTCUSDT",
        "data_type": "trades",
        "period": period,
        "expected_bytes": archive_path.stat().st_size,
        "official_last_modified": "2026-07-10T00:00:00Z",
        "official_etag": _ZIP_ETAG,
        "checksum_object_size_bytes": _CHECKSUM_BYTES,
        "checksum_last_modified": "2026-07-10T00:00:00Z",
        "checksum_etag": _CHECKSUM_ETAG,
        "session": object(),
    }
    warehouse = MicrostructureWarehouse(
        tmp_path / "legacy-repair.duckdb",
        cache_root=cache_root,
        memory_limit="256MB",
        threads=1,
    )
    try:
        first = warehouse.ingest_public_archive(**kwargs)
        warehouse.connect().execute(
            "UPDATE archive_manifest SET schema_version = 'legacy-v1' "
            "WHERE archive_id = ?",
            [first.archive_id],
        )

        def fail_unused_scan(**_kwargs):
            raise AssertionError("legacy manifests must not trigger an unused physical scan")

        monkeypatch.setattr(warehouse, "_physical_archive_stats", fail_unused_scan)
        repaired = warehouse.ingest_public_archive(**kwargs)
        schema_version = warehouse.connect().execute(
            "SELECT schema_version FROM archive_manifest WHERE archive_id = ?",
            [first.archive_id],
        ).fetchone()[0]
    finally:
        warehouse.close()

    assert repaired.status == "complete"
    assert schema_version == warehouse_module.TICK_WAREHOUSE_SCHEMA_VERSION


def test_book_ticker_ingest_canonicalizes_interleaved_source_rows(tmp_path) -> None:
    csv_path = tmp_path / "BTCUSDT-bookTicker-2024-02-15.csv"
    csv_path.write_text(
        "update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,"
        "transaction_time,event_time\n"
        "100,50000,1,50001,2,1707955200024,1707955200033\n"
        "300,50100,1,50101,2,1708017636626,1708017636633\n"
        "200,50002,1,50003,2,1707955200026,1707955200034\n",
        encoding="ascii",
    )
    warehouse = MicrostructureWarehouse(
        tmp_path / "ticks.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    try:
        metrics = warehouse._ingest_book_ticker_csv(
            csv_path,
            has_header=True,
            symbol="BTCUSDT",
            archive_id="interleaved",
            period="2024-02-15",
        )
        persisted = warehouse.connect().execute(
            """
            SELECT update_id, transaction_time_ms
            FROM book_ticker_raw
            WHERE archive_id = 'interleaved'
            ORDER BY transaction_time_ms, event_time_ms, update_id
            """
        ).fetchall()
    finally:
        warehouse.close()

    assert metrics["rows_read"] == 3
    assert metrics["duplicate_ids"] == 0
    assert metrics["invalid_rows"] == 0
    assert metrics["crossed_books"] == 0
    assert metrics["update_id_regressions"] == 1
    assert metrics["out_of_order_rows"] == 1
    assert persisted == [
        (100, 1_707_955_200_024),
        (200, 1_707_955_200_026),
        (300, 1_708_017_636_626),
    ]


def test_book_depth_ingest_preserves_official_point_two_percent_bands(tmp_path) -> None:
    csv_path = tmp_path / "BTCUSDT-bookDepth-2026-07-09.csv"
    percentages = (-5, -4, -3, -2, -1, -0.20, 0.20, 1, 2, 3, 4, 5)
    csv_path.write_text(
        "timestamp,percentage,depth,notional\n"
        + "".join(
            f"2026-07-09 00:00:06,{percentage:.2f},100.0,10000.0\n"
            for percentage in percentages
        ),
        encoding="ascii",
    )
    warehouse = MicrostructureWarehouse(
        tmp_path / "depth.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    try:
        metrics = warehouse._ingest_book_depth_csv(
            csv_path,
            symbol="BTCUSDT",
            archive_id="depth-fixture",
            period="2026-07-09",
        )
        persisted = warehouse.connect().execute(
            "SELECT percentage::VARCHAR FROM book_depth_aggregate_raw "
            "WHERE archive_id = 'depth-fixture' ORDER BY percentage"
        ).fetchall()
    finally:
        warehouse.close()

    assert metrics["rows_read"] == 12
    assert metrics["derived_rows"] == 1
    assert ("-0.20",) in persisted
    assert ("0.20",) in persisted


def test_book_depth_ingest_accepts_exact_historical_ten_band_schema(tmp_path) -> None:
    csv_path = tmp_path / "BTCUSDT-bookDepth-2023-01-01.csv"
    percentages = (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)
    csv_path.write_text(
        "timestamp,percentage,depth,notional\n"
        + "".join(
            f"2023-01-01 00:00:00,{percentage},100.0,10000.0\n"
            for percentage in percentages
        ),
        encoding="ascii",
    )
    warehouse = MicrostructureWarehouse(
        tmp_path / "historical-depth.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    try:
        metrics = warehouse._ingest_book_depth_csv(
            csv_path,
            symbol="BTCUSDT",
            archive_id="historical-depth",
            period="2023-01-01",
        )
        _insert_complete_manifest(
            warehouse,
            archive_id="historical-depth",
            period="2023-01-01",
            source_hash="c" * 64,
            rows=10,
            first_ms=1_672_531_200_000,
            last_ms=1_672_531_200_000,
            data_type="bookDepth",
        )
        snapshot = warehouse.connect().execute(
            "SELECT band_count, bid_notional_0_2, ask_notional_0_2 "
            "FROM current_book_depth_snapshots"
        ).fetchone()
    finally:
        warehouse.close()

    assert metrics["rows_read"] == 10
    assert metrics["derived_rows"] == 1
    assert snapshot == (10, None, None)


def test_book_depth_ingest_rejects_mixed_incomplete_band_schema(tmp_path) -> None:
    csv_path = tmp_path / "BTCUSDT-bookDepth-2023-01-01.csv"
    percentages = (-5, -4, -3, -2, -1, -0.20, 0.20, 1, 2, 3)
    csv_path.write_text(
        "timestamp,percentage,depth,notional\n"
        + "".join(
            f"2023-01-01 00:00:00,{percentage},100.0,10000.0\n"
            for percentage in percentages
        ),
        encoding="ascii",
    )
    warehouse = MicrostructureWarehouse(
        tmp_path / "mixed-depth.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    try:
        with pytest.raises(ValueError, match="incomplete_groups=1"):
            warehouse._ingest_book_depth_csv(
                csv_path,
                symbol="BTCUSDT",
                archive_id="mixed-depth",
                period="2023-01-01",
            )
    finally:
        warehouse.close()


def test_warehouse_migrates_legacy_integer_book_depth_percentage(tmp_path) -> None:
    database = tmp_path / "legacy.duckdb"
    connection = duckdb.connect(str(database))
    connection.execute(
        "CREATE TABLE book_depth_aggregate_raw ("
        "archive_id VARCHAR, symbol VARCHAR, timestamp_ms BIGINT, "
        "percentage SMALLINT, depth DOUBLE, notional DOUBLE)"
    )
    connection.execute(
        "INSERT INTO book_depth_aggregate_raw VALUES "
        "('legacy', 'BTCUSDT', 1, -1, 10.0, 100.0)"
    )
    connection.close()

    warehouse = MicrostructureWarehouse(
        database,
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    try:
        column_type = {
            row[1]: row[2]
            for row in warehouse.connect().execute(
                "PRAGMA table_info('book_depth_aggregate_raw')"
            ).fetchall()
        }["percentage"]
        value = warehouse.connect().execute(
            "SELECT percentage::VARCHAR FROM book_depth_aggregate_raw"
        ).fetchone()
    finally:
        warehouse.close()

    assert column_type == "DECIMAL(4,2)"
    assert value == ("-1.00",)


def test_trade_depth_view_uses_only_latest_snapshot_available_at_second(tmp_path) -> None:
    warehouse = MicrostructureWarehouse(
        tmp_path / "asof.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    try:
        _insert_complete_manifest(
            warehouse,
            archive_id="trades",
            period="2026-07-09",
            source_hash="a" * 64,
            rows=2,
            first_ms=1_000,
            last_ms=2_999,
            data_type="trades",
        )
        _insert_complete_manifest(
            warehouse,
            archive_id="depth",
            period="2026-07-09",
            source_hash="b" * 64,
            rows=12,
            first_ms=1_500,
            last_ms=1_500,
            data_type="bookDepth",
        )
        warehouse.connect().executemany(
            "INSERT INTO trade_1s VALUES "
            "('trades', 'BTCUSDT', ?, 100, 101, 99, 100, 10, 1000, 6, 4, 0.2, 2)",
            [(1_000,), (2_000,)],
        )
        percentages = (-5, -4, -3, -2, -1, -0.20, 0.20, 1, 2, 3, 4, 5)
        warehouse.connect().executemany(
            "INSERT INTO book_depth_aggregate_raw VALUES "
            "('depth', 'BTCUSDT', 1500, ?, ?, ?)",
            [
                (
                    percentage,
                    200.0 if percentage < 0 else 100.0,
                    20_000.0 if percentage < 0 else 10_000.0,
                )
                for percentage in percentages
            ],
        )
        rows = warehouse.connect().execute(
            "SELECT second_ms, depth_time_ms, depth_age_ms, "
            "bid_depth_0_2, ask_depth_0_2, depth_imbalance_0_2 "
            "FROM current_trade_depth_1s ORDER BY second_ms"
        ).fetchall()
    finally:
        warehouse.close()

    assert rows[0] == (1_000, None, None, None, None, None)
    assert rows[1][:5] == (2_000, 1_500, 500, 200.0, 100.0)
    assert rows[1][5] == pytest.approx(1.0 / 3.0)


def test_causal_feature_rebuild_aggregates_event_time_across_daily_archives(tmp_path) -> None:
    warehouse = MicrostructureWarehouse(
        tmp_path / "ticks.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    boundary_ms = 1_704_153_600_000
    progress: list[tuple[str, int, int | None]] = []
    try:
        _insert_complete_manifest(
            warehouse,
            archive_id="day-one",
            period="2024-01-01",
            source_hash="a" * 64,
            rows=2,
            first_ms=boundary_ms - 100,
            last_ms=boundary_ms - 10,
        )
        _insert_complete_manifest(
            warehouse,
            archive_id="day-two",
            period="2024-01-02",
            source_hash="b" * 64,
            rows=1,
            first_ms=boundary_ms + 10,
            last_ms=boundary_ms + 10,
        )
        warehouse.connect().executemany(
            "INSERT INTO book_ticker_raw VALUES (?, 'BTCUSDT', ?, ?, ?, ?, ?, ?, ?)",
            [
                ("day-one", 1, 100.0, 2.0, 102.0, 2.0, boundary_ms - 100, boundary_ms - 80),
                ("day-one", 2, 110.0, 2.0, 112.0, 2.0, boundary_ms - 10, boundary_ms + 5),
                ("day-two", 3, 120.0, 2.0, 122.0, 2.0, boundary_ms + 10, boundary_ms + 20),
            ],
        )

        evidence = warehouse.rebuild_causal_feature_bars(
            "BTCUSDT",
            progress=lambda phase, done, total: progress.append((phase, done, total)),
        )
        bars = warehouse.connect().execute(
            """
            SELECT second_ms, open_mid, close_mid, quote_updates, source_archive_count
            FROM current_book_ticker_1s
            ORDER BY second_ms
            """
        ).fetchall()

        assert evidence["verified"] is True
        assert evidence["source_raw_rows"] == 3
        assert evidence["feature_rows"] == 2
        assert bars == [
            (boundary_ms - 1_000, 101.0, 101.0, 1, 1),
            (boundary_ms, 111.0, 121.0, 2, 2),
        ]
        assert len({row[0] for row in bars}) == len(bars)
        assert progress == [
            ("causal-feature-plan", 0, 2),
            ("causal-feature-aggregate", 0, 3),
            ("causal-feature-plan", 1, 2),
            ("causal-feature-aggregate", 1, 3),
            ("causal-feature-plan", 2, 2),
            ("causal-feature-aggregate", 3, 3),
            ("causal-feature-finalize", 2, 2),
        ]

        warehouse.connect().execute(
            "UPDATE archive_manifest SET rows_read = rows_read + 1 WHERE archive_id = 'day-two'"
        )
        with pytest.raises(ValueError, match="stale relative to current source manifests"):
            warehouse.require_causal_feature_bars("BTCUSDT")
    finally:
        warehouse.close()


def test_causal_feature_rebuild_cleans_interrupted_chunks_before_retry(tmp_path) -> None:
    warehouse = MicrostructureWarehouse(
        tmp_path / "ticks.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    boundary_ms = 1_704_153_600_000
    try:
        _insert_complete_manifest(
            warehouse,
            archive_id="day-one",
            period="2024-01-01",
            source_hash="a" * 64,
            rows=2,
            first_ms=boundary_ms - 100,
            last_ms=boundary_ms + 10,
        )
        warehouse.connect().executemany(
            "INSERT INTO book_ticker_raw VALUES (?, 'BTCUSDT', ?, ?, ?, ?, ?, ?, ?)",
            [
                ("day-one", 1, 100.0, 2.0, 102.0, 2.0, boundary_ms - 100, boundary_ms - 80),
                ("day-one", 2, 110.0, 2.0, 112.0, 2.0, boundary_ms + 10, boundary_ms + 20),
            ],
        )

        def interrupt(phase: str, done: int, _total: int | None) -> None:
            if phase == "causal-feature-aggregate" and done > 0:
                raise RuntimeError("monitored abort")

        with pytest.raises(RuntimeError, match="monitored abort"):
            warehouse.rebuild_causal_feature_bars("BTCUSDT", progress=interrupt)

        conn = warehouse.connect()
        assert conn.execute("SELECT count(*) FROM book_ticker_feature_1s").fetchone()[0] == 0
        failed = conn.execute(
            "SELECT status, is_current, error FROM book_ticker_feature_build_audit"
        ).fetchall()
        assert len(failed) == 1
        assert failed[0][0:2] == ("failed", False)
        assert "monitored abort" in failed[0][2]

        evidence = warehouse.rebuild_causal_feature_bars("BTCUSDT")
        assert evidence["verified"] is True
        assert evidence["quote_update_sum"] == 2
        assert conn.execute(
            "SELECT count(*) FROM book_ticker_feature_build_audit "
            "WHERE status = 'building'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT count(*) FROM book_ticker_feature_build_audit "
            "WHERE status = 'complete' AND is_current"
        ).fetchone()[0] == 1
    finally:
        warehouse.close()


def test_terminal_holdout_reservation_blocks_all_overlapping_reuse(tmp_path) -> None:
    warehouse = MicrostructureWarehouse(
        tmp_path / "ticks.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="256MB",
        threads=1,
    )
    arguments = {
        "symbol": "BTCUSDT",
        "candidate_sha256": "a" * 64,
        "source_manifest_fingerprint": "b" * 64,
        "source_feature_build_id": "c" * 64,
            "feature_version": "l1-tape-causal-v6",
            "model_schema_version": "microstructure-action-value-v15",
            "prequential_report_sha256": "d" * 64,
        }
    try:
        first = warehouse.reserve_terminal_holdout(
            first_utc_day=100,
            last_utc_day=110,
            **arguments,
        )
        with pytest.raises(ValueError, match="overlaps a previously consumed or reserved period"):
            warehouse.reserve_terminal_holdout(
                first_utc_day=110,
                last_utc_day=120,
                **arguments,
            )
        completed = warehouse.finalize_terminal_holdout(
            str(first["reservation_id"]),
            result_status="accepted",
        )
        assert completed["status"] == "complete"
        with pytest.raises(ValueError, match="overlaps a previously consumed or reserved period"):
            warehouse.reserve_terminal_holdout(
                first_utc_day=101,
                last_utc_day=102,
                **arguments,
            )

        second = warehouse.reserve_terminal_holdout(
            first_utc_day=111,
            last_utc_day=120,
            **arguments,
        )
        failed = warehouse.finalize_terminal_holdout(
            str(second["reservation_id"]),
            result_status="evaluation_error",
            error="simulated interruption",
        )
        assert failed["status"] == "failed"
        with pytest.raises(ValueError, match="already been finalized"):
            warehouse.finalize_terminal_holdout(
                str(second["reservation_id"]),
                result_status="rejected",
            )
    finally:
        warehouse.close()


def _terminal_reservation_parameters() -> dict[str, object]:
    return {
        "symbol": "BTCUSDT",
        "first_utc_day": 100,
        "last_utc_day": 110,
        "candidate_sha256": "a" * 64,
        "source_manifest_fingerprint": "b" * 64,
        "source_feature_build_id": "c" * 64,
        "feature_version": "l1-tape-causal-v6",
        "model_schema_version": "microstructure-action-value-v15",
        "prequential_report_sha256": "d" * 64,
    }


@pytest.mark.parametrize("field", ["first_utc_day", "last_utc_day"])
@pytest.mark.parametrize("value", [True, 100.0, 100.5, "100", -1, 1 << 63])
def test_terminal_holdout_does_not_coerce_native_day_identity(
    tmp_path, monkeypatch, field, value
):
    path = tmp_path / "ticks.duckdb"
    warehouse = MicrostructureWarehouse(path)
    monkeypatch.setattr(
        warehouse,
        "connect",
        lambda: pytest.fail("invalid reservation opened a warehouse"),
    )
    with pytest.raises(ValueError, match=field):
        warehouse.reserve_terminal_holdout(
            **{**_terminal_reservation_parameters(), field: value}
        )
    assert not path.exists()


@pytest.mark.parametrize(
    "field",
    [
        "candidate_sha256",
        "source_manifest_fingerprint",
        "source_feature_build_id",
        "prequential_report_sha256",
    ],
)
@pytest.mark.parametrize("value", [int("1" * 64), None, "z" * 64, "abc"])
def test_terminal_holdout_requires_actual_digest_text(
    tmp_path, monkeypatch, field, value
):
    warehouse = MicrostructureWarehouse(tmp_path / "ticks.duckdb")
    monkeypatch.setattr(
        warehouse, "connect", lambda: pytest.fail("invalid digest opened a warehouse")
    )
    with pytest.raises(ValueError, match=field):
        warehouse.reserve_terminal_holdout(
            **{**_terminal_reservation_parameters(), field: value}
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("symbol", None),
        ("symbol", ""),
        ("symbol", "?"),
        ("feature_version", 1),
        ("feature_version", ""),
        ("model_schema_version", None),
        ("last_utc_day", ((1 << 63) - 1) // 86_400_000 + 1),
        ("last_utc_day", 99),
    ],
)
def test_terminal_holdout_rejects_invalid_scope_before_storage(
    tmp_path, monkeypatch, field, value
):
    warehouse = MicrostructureWarehouse(tmp_path / "ticks.duckdb")
    monkeypatch.setattr(
        warehouse, "connect", lambda: pytest.fail("invalid scope opened a warehouse")
    )
    with pytest.raises(ValueError):
        warehouse.reserve_terminal_holdout(
            **{**_terminal_reservation_parameters(), field: value}
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("reservation_id", int("1" * 64)),
        ("reservation_id", None),
        ("result_status", True),
        ("result_status", "unknown"),
        ("error", None),
        ("error", 1),
    ],
)
def test_terminal_holdout_finalization_requires_actual_retained_identity(
    tmp_path, monkeypatch, field, value
):
    warehouse = MicrostructureWarehouse(tmp_path / "ticks.duckdb")
    monkeypatch.setattr(
        warehouse,
        "connect",
        lambda: pytest.fail("invalid finalization opened a warehouse"),
    )
    options = {"reservation_id": "a" * 64, "result_status": "accepted", "error": ""}
    options[field] = value
    with pytest.raises(ValueError, match=field if field != "error" else "error detail"):
        warehouse.finalize_terminal_holdout(**options)


def test_terminal_holdout_retains_valid_alias_and_normalized_text(tmp_path):
    with MicrostructureWarehouse(
        tmp_path / "ticks.duckdb", threads=1, memory_limit="256MB"
    ) as warehouse:
        parameters = _terminal_reservation_parameters()
        parameters.update(
            symbol="btc/usdt",
            candidate_sha256="A" * 64,
            feature_version=" l1-tape-causal-v6 ",
            first_utc_day=0,
        )
        reservation = warehouse.reserve_terminal_holdout(**parameters)
        assert reservation["symbol"] == "BTCUSDT"
        assert reservation["candidate_sha256"] == "a" * 64
        assert reservation["first_utc_day"] == 0
        finalized = warehouse.finalize_terminal_holdout(
            reservation["reservation_id"].upper(),
            result_status=" ACCEPTED ",
            error=" diagnostic ",
        )
        assert finalized["result_status"] == "accepted"
        assert finalized["error"] == "diagnostic"
        assert finalized["reservation_id"] == reservation["reservation_id"]


@pytest.mark.parametrize("field", ["required_start_ms", "required_end_ms"])
@pytest.mark.parametrize("value", [True, 1.0, 1.5, "1000", -1, 1 << 63])
def test_corpus_certificate_rejects_coerced_native_clock_bounds(
    tmp_path, monkeypatch, field, value
):
    warehouse = MicrostructureWarehouse(tmp_path / "ticks.duckdb")
    monkeypatch.setattr(
        warehouse,
        "connect",
        lambda: pytest.fail("invalid corpus request opened a warehouse"),
    )
    options = {"required_start_ms": 0, "required_end_ms": 100_000}
    options[field] = value
    with pytest.raises(ValueError, match=field):
        warehouse.corpus_certificate("BTCUSDT", **options)


@pytest.mark.parametrize(
    "field,value",
    [
        ("symbol", None),
        ("symbol", ""),
        ("symbol", "?"),
        ("required_data_types", {"bookTicker", "trades"}),
        ("required_data_types", {"bookTicker": 1}),
        ("required_data_types", [True]),
        ("allow_official_gap_data_types", {"bookTicker"}),
        ("require_full_history_inventory", 1),
        ("require_full_history_inventory", "false"),
    ],
)
def test_corpus_certificate_requires_ordered_product_and_inventory_scope(
    tmp_path, monkeypatch, field, value
):
    warehouse = MicrostructureWarehouse(tmp_path / "ticks.duckdb")
    monkeypatch.setattr(
        warehouse,
        "connect",
        lambda: pytest.fail("invalid corpus scope opened a warehouse"),
    )
    options = {"symbol": "BTCUSDT", field: value}
    with pytest.raises(ValueError):
        warehouse.corpus_certificate(**options)


def test_corpus_certificate_rejects_reversed_unbounded_and_incomplete_calendar(
    tmp_path, monkeypatch
):
    warehouse = MicrostructureWarehouse(tmp_path / "ticks.duckdb")
    monkeypatch.setattr(
        warehouse, "connect", lambda: pytest.fail("invalid calendar opened a warehouse")
    )
    with pytest.raises(ValueError, match="reversed"):
        warehouse.corpus_certificate("BTCUSDT", required_start_ms=2, required_end_ms=1)
    with pytest.raises(ValueError, match="both"):
        warehouse.corpus_certificate("BTCUSDT", required_start_ms=0)
    with pytest.raises(ValueError, match="day bound"):
        warehouse.corpus_certificate(
            "BTCUSDT", required_start_ms=0, required_end_ms=36_600 * 86_400_000
        )
    with pytest.raises(ValueError, match="UTC calendar"):
        warehouse.corpus_certificate(
            "BTCUSDT", required_start_ms=0, required_end_ms=1 << 62
        )


@pytest.mark.parametrize(
    "period", ["2024-2-29", "20240229", "2024-W09-4", "2023-02-29", None]
)
def test_tick_archive_period_requires_canonical_gregorian_day(period):
    from simple_ai_trading.microstructure_warehouse import _period_bounds_ms

    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        _period_bounds_ms(period)


def test_tick_archive_exact_calendar_boundary_and_maximum_day(tmp_path):
    from datetime import date
    from simple_ai_trading.microstructure_warehouse import (
        _calendar_periods,
        _period_bounds_ms,
    )

    epoch = date(1970, 1, 1)
    for calendar_day in (date(1, 1, 1), date(1970, 1, 1), date(2024, 2, 29), date.max):
        expected = (calendar_day - epoch).days * 86_400_000
        assert _period_bounds_ms(calendar_day.isoformat()) == (
            expected,
            expected + 86_399_999,
        )
    assert list(_calendar_periods(date(9999, 12, 30), date.max)) == [
        "9999-12-30",
        "9999-12-31",
    ]
    with MicrostructureWarehouse(
        tmp_path / "ticks.duckdb", threads=1, memory_limit="256MB"
    ) as warehouse:
        start, end = _period_bounds_ms("9999-12-31")
        certificate = warehouse.corpus_certificate(
            "BTCUSDT",
            required_data_types=["bookTicker", "bookTicker"],
            required_start_ms=start,
            required_end_ms=end,
            require_full_history_inventory=False,
        )
        assert certificate["status"] == "fail"
        assert (
            certificate["required_first_period"]
            == certificate["required_last_period"]
            == "9999-12-31"
        )
        assert certificate["required_data_types"] == ["bookTicker"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("memory_limit", 4),
        ("memory_limit", "0GB"),
        ("memory_limit", None),
        ("threads", True),
        ("threads", 1.5),
        ("threads", "2"),
        ("threads", 0),
        ("threads", 33),
        ("read_only", "false"),
        ("read_only", 0),
    ],
)
def test_warehouse_native_controls_fail_before_connection_or_directory(
    tmp_path, monkeypatch, field, value
):
    monkeypatch.setattr(
        warehouse_module.duckdb,
        "connect",
        lambda *args, **kwargs: pytest.fail("opened database"),
    )
    with pytest.raises(ValueError):
        MicrostructureWarehouse(
            tmp_path / "unopened" / "ticks.duckdb", **{field: value}
        )
    assert not list(tmp_path.iterdir())


def test_warehouse_native_controls_normalize_memory_and_preserve_exact_read_mode(
    tmp_path,
):
    warehouse = MicrostructureWarehouse(
        tmp_path / "unused.duckdb", memory_limit=" 4gb ", threads=2, read_only=True
    )
    assert warehouse.memory_limit == "4GB"
    assert warehouse.threads == 2 and warehouse.read_only is True
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_warehouse_connection_lifecycle_releases_failed_setup_and_reopens(
    tmp_path, monkeypatch, cleanup_fails
):
    class Connection:
        def __init__(self, fail):
            self.fail = fail
            self.closed = False
            self.commands = []

        def execute(self, sql):
            self.commands.append(sql)
            if self.fail:
                raise RuntimeError("synthetic setup failure")

        def close(self):
            self.closed = True
            if self.fail and cleanup_fails:
                raise OSError("synthetic close failure")

    first, second = Connection(True), Connection(False)
    connections = iter((first, second))
    monkeypatch.setattr(
        warehouse_module.duckdb, "connect", lambda *args, **kwargs: next(connections)
    )
    warehouse = MicrostructureWarehouse(tmp_path / "generated.duckdb", threads=1)
    monkeypatch.setattr(warehouse, "_init_schema", lambda: None)
    warehouse._reconciled = True
    with pytest.raises(RuntimeError, match="synthetic setup failure") as caught:
        warehouse.connect()
    assert first.closed and warehouse._conn is None and not warehouse._reconciled
    if cleanup_fails:
        assert "synthetic close failure" in caught.value.__notes__[0]
    assert warehouse.connect() is second
    assert len(second.commands) == 4
    warehouse._reconciled = True
    warehouse.close()
    assert second.closed and warehouse._conn is None and not warehouse._reconciled


def test_warehouse_connection_lifecycle_detaches_failed_schema_and_close(
    tmp_path, monkeypatch
):
    class Connection:
        def execute(self, sql):
            pass

        def close(self):
            raise OSError("synthetic close failure")

    conn = Connection()
    monkeypatch.setattr(
        warehouse_module.duckdb, "connect", lambda *args, **kwargs: conn
    )
    warehouse = MicrostructureWarehouse(tmp_path / "generated.duckdb")

    def reject_schema():
        raise ValueError("synthetic schema failure")

    monkeypatch.setattr(warehouse, "_init_schema", reject_schema)
    with pytest.raises(ValueError, match="synthetic schema failure"):
        warehouse.connect()
    assert warehouse._conn is None
    warehouse._conn = conn
    warehouse._reconciled = True
    with pytest.raises(OSError, match="synthetic close failure"):
        warehouse.close()
    assert warehouse._conn is None and not warehouse._reconciled


class _ArchiveResponse:
    def __init__(self, chunks, headers=None):
        self.chunks = chunks
        self.headers = headers or {}
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield from self.chunks


class _ArchiveSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_archive_native_download_rejects_controls_before_cache_or_request(tmp_path):
    target = tmp_path / "unused" / "archive.zip"
    options = dict(
        expected_sha256="a" * 64,
        timeout_seconds=10,
        expected_bytes=10,
        max_download_bytes=100,
    )
    for change in (
        {"expected_sha256": "A" * 64},
        {"timeout_seconds": "10"},
        {"timeout_seconds": float("nan")},
        {"expected_bytes": 1.0},
        {"expected_bytes": True},
        {"expected_bytes": 101},
        {"max_download_bytes": 100.0},
        {"max_download_bytes": 0},
        {"progress": 1},
    ):
        with pytest.raises(ValueError):
            warehouse_module._download_verified_archive(
                object(),
                "https://example.invalid/archive.zip",
                target,
                **(options | change),
            )
    with pytest.raises(ValueError, match="request session"):
        warehouse_module._download_verified_archive(
            object(), "https://example.invalid/archive.zip", target, **options
        )
    assert not list(tmp_path.iterdir())


def test_archive_native_download_preserves_invalid_cached_evidence_and_native_cache_hit(
    tmp_path,
):
    payload = b"synthetic archive"
    target = tmp_path / "archive.zip"
    target.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    events = []

    class Progress:
        def __bool__(self):
            return False

        def __call__(self, *values):
            events.append(values)

    options = dict(
        expected_sha256=digest,
        timeout_seconds=10,
        expected_bytes=len(payload),
        max_download_bytes=100,
    )
    assert warehouse_module._download_verified_archive(
        object(),
        "https://example.invalid/archive.zip",
        target,
        progress=Progress(),
        **options,
    ) == (len(payload), digest)
    assert events == [("archive-cache-hit", len(payload), len(payload))]
    for change in ({"expected_bytes": len(payload) + 1}, {"expected_sha256": "b" * 64}):
        with pytest.raises(ValueError, match="cached archive"):
            warehouse_module._download_verified_archive(
                object(),
                "https://example.invalid/archive.zip",
                target,
                **(options | change),
            )
        assert target.read_bytes() == payload
    link = tmp_path / "link.zip"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    with pytest.raises(ValueError, match="symlink"):
        warehouse_module._download_verified_archive(
            object(), "https://example.invalid/archive.zip", link, **options
        )


def test_archive_native_download_accepts_exact_generated_bytes_and_rejects_short_population(
    tmp_path,
):
    payload = b"synthetic archive"
    digest = hashlib.sha256(payload).hexdigest()
    target = tmp_path / "archive.zip"
    response = _ArchiveResponse(
        [payload[:4], payload[4:]], {"Content-Length": str(len(payload))}
    )
    session = _ArchiveSession(response)
    events = []
    options = dict(
        expected_sha256=digest,
        timeout_seconds=10,
        expected_bytes=len(payload),
        max_download_bytes=100,
    )
    assert warehouse_module._download_verified_archive(
        session,
        "https://example.invalid/archive.zip",
        target,
        progress=lambda *values: events.append(values),
        **options,
    ) == (len(payload), digest)
    assert target.read_bytes() == payload and response.closed
    assert events[-1] == ("archive-download", len(payload), len(payload))
    target.unlink()
    response = _ArchiveResponse([payload])
    session = _ArchiveSession(response)
    with pytest.raises(ValueError, match="downloaded size"):
        warehouse_module._download_verified_archive(
            session,
            "https://example.invalid/archive.zip",
            target,
            **(options | {"expected_bytes": len(payload) + 1}),
        )
    assert not target.exists() and response.closed


@pytest.mark.parametrize(
    "declared", [1, "", "-1", "0", "1.0", "1,1", "１２", "9" * 20, "101"]
)
def test_archive_response_identity_rejects_invalid_declared_length(tmp_path, declared):
    payload = b"generated"
    target = tmp_path / "archive.zip"
    response = _ArchiveResponse([payload], {"Content-Length": declared})
    with pytest.raises(ValueError, match="Content-Length"):
        warehouse_module._download_verified_archive(
            _ArchiveSession(response),
            "https://example.invalid/archive.zip",
            target,
            expected_sha256=hashlib.sha256(payload).hexdigest(),
            timeout_seconds=10,
            max_download_bytes=100,
        )
    assert response.closed and not target.exists()


def test_archive_response_identity_reconciles_exact_declared_and_streamed_population(
    tmp_path,
):
    payload = b"generated"
    digest = hashlib.sha256(payload).hexdigest()
    target = tmp_path / "archive.zip"
    parts = (
        (
            _ArchiveResponse([payload], {"Content-Length": "8"}),
            {"expected_bytes": len(payload)},
            "Content-Length differs",
        ),
        (_ArchiveResponse([payload], {"Content-Length": "10"}), {}, "downloaded size"),
        (_ArchiveResponse(["generated"]), {}, "native bytes"),
        (_ArchiveResponse([b""]), {}, "downloaded size"),
        (
            _ArchiveResponse([payload, b"extra"]),
            {"max_download_bytes": len(payload)},
            "bounded download size",
        ),
        (
            _ArchiveResponse([payload]),
            {"expected_sha256": "a" * 64},
            "checksum mismatch",
        ),
    )
    options = dict(expected_sha256=digest, timeout_seconds=10, max_download_bytes=100)
    for response, changes, message in parts:
        with pytest.raises(ValueError, match=message):
            warehouse_module._download_verified_archive(
                _ArchiveSession(response),
                "https://example.invalid/archive.zip",
                target,
                **(options | changes),
            )
        assert response.closed and not target.exists()
    response = _ArchiveResponse([b"", payload])
    assert warehouse_module._download_verified_archive(
        _ArchiveSession(response),
        "https://example.invalid/archive.zip",
        target,
        **options,
    ) == (len(payload), digest)
    assert target.read_bytes() == payload


@pytest.mark.parametrize("race", [False, True])
def test_archive_owned_publication_preserves_unowned_partial_and_competing_destination(
    tmp_path, race
):
    payload = b"generated archive"
    target = tmp_path / "archive.zip"
    partial = target.with_suffix(".zip.part")
    partial.write_bytes(b"unowned prior partial")

    class Response(_ArchiveResponse):
        def iter_content(self, chunk_size):
            yield payload[:4]
            if race:
                target.write_bytes(b"competing evidence")
            yield payload[4:]

    response = Response([])
    options = dict(
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        timeout_seconds=10,
        expected_bytes=len(payload),
        max_download_bytes=100,
    )
    if race:
        with pytest.raises(FileExistsError):
            warehouse_module._download_verified_archive(
                _ArchiveSession(response),
                "https://example.invalid/archive.zip",
                target,
                **options,
            )
        assert target.read_bytes() == b"competing evidence"
    else:
        warehouse_module._download_verified_archive(
            _ArchiveSession(response),
            "https://example.invalid/archive.zip",
            target,
            **options,
        )
        assert target.read_bytes() == payload
    assert partial.read_bytes() == b"unowned prior partial"
    assert not list(tmp_path.glob(".*.tmp"))


def test_archive_owned_publication_cleans_only_owned_temporary_after_interruption(
    tmp_path,
):
    target = tmp_path / "archive.zip"
    partial = target.with_suffix(".zip.part")
    partial.write_bytes(b"unowned evidence")

    class Response(_ArchiveResponse):
        def iter_content(self, chunk_size):
            yield b"generated"
            raise KeyboardInterrupt

    response = Response([])
    with pytest.raises(KeyboardInterrupt):
        warehouse_module._download_verified_archive(
            _ArchiveSession(response),
            "https://example.invalid/archive.zip",
            target,
            expected_sha256="a" * 64,
            timeout_seconds=10,
            max_download_bytes=100,
        )
    assert response.closed and not target.exists()
    assert partial.read_bytes() == b"unowned evidence"
    assert not list(tmp_path.glob(".*.tmp"))


def test_checksum_sidecar_bound_admits_exact_generated_stream_and_object_version():
    digest = "a" * 64
    body = f"{digest.upper()}  archive.zip\n".encode("ascii")
    headers = {
        "Content-Length": str(len(body)),
        "ETag": '"abc"',
        "Last-Modified": "Wed, 03 Jan 2024 00:00:01 GMT",
    }
    response = _ArchiveResponse([body[:10], body[10:]], headers)
    session = _ArchiveSession(response)
    result = warehouse_module._fetch_checksum(
        session,
        "https://example.invalid/archive.zip",
        timeout_seconds=10,
        expected_bytes=len(body),
        expected_etag="abc",
        expected_last_modified="2024-01-03T00:00:01+00:00",
    )
    assert result == digest and response.closed
    assert session.calls == [
        (
            "https://example.invalid/archive.zip.CHECKSUM",
            {"stream": True, "timeout": 10},
        )
    ]


def test_checksum_sidecar_bound_rejects_generated_inconsistent_identity_and_limits():
    digest = "a" * 64
    body = f"{digest}  archive.zip\n".encode("ascii")
    headers = {"ETag": '"abc"', "Last-Modified": "Wed, 03 Jan 2024 00:00:01 GMT"}
    options = dict(
        timeout_seconds=10,
        expected_bytes=len(body),
        expected_etag="abc",
        expected_last_modified="2024-01-03T00:00:01+00:00",
    )
    for chunks, overrides, message in (
        ([body], {"ETag": '"different"'}, "ETag differs"),
        ([body], {"Last-Modified": "invalid"}, "Last-Modified header is invalid"),
        (
            [body],
            {"Last-Modified": "Wed, 03 Jan 2024 00:00:02 GMT"},
            "Last-Modified differs",
        ),
        ([body], {"Content-Length": str(len(body) - 1)}, "size differs"),
        ([body[:-1]], {}, "size differs"),
        ([body + b"x"], {}, "size or native body"),
        (["text"], {}, "size or native body"),
        ([b"\xff" + body[1:]], {}, "not ASCII"),
        ([body.replace(b"archive.zip", b"another.zip")], {}, "filename"),
    ):
        response = _ArchiveResponse(chunks, headers | overrides)
        with pytest.raises(ValueError, match=message):
            warehouse_module._fetch_checksum(
                _ArchiveSession(response),
                "https://example.invalid/archive.zip",
                **options,
            )
        assert response.closed
    with pytest.raises(ValueError, match="request metadata"):
        warehouse_module._fetch_checksum(
            object(),
            "https://example.invalid/archive.zip",
            timeout_seconds=10,
            expected_etag="abc",
        )
    response = _ArchiveResponse([body], headers)
    with pytest.raises(ValueError, match="object-version metadata is incomplete"):
        warehouse_module._fetch_checksum(
            _ArchiveSession(response),
            "https://example.invalid/archive.zip",
            **(options | {"expected_etag": " "}),
        )
    response = _ArchiveResponse([body])
    assert (
        warehouse_module._fetch_checksum(
            _ArchiveSession(response),
            "https://example.invalid/archive.zip",
            timeout_seconds=10,
        )
        == digest
    )


def test_warehouse_ingest_native_controls_reject_before_source_session_or_mutation(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        warehouse_module,
        "create_archive_http_session",
        lambda: pytest.fail("created session"),
    )
    monkeypatch.setattr(
        warehouse_module,
        "_fetch_checksum",
        lambda *args, **kwargs: pytest.fail("unapproved request"),
    )
    options = dict(symbol="BTCUSDT", data_type="trades", period="2026-07-09")
    warehouse = MicrostructureWarehouse(tmp_path / "unused" / "generated.duckdb")
    for change in (
        {"timeout_seconds": True},
        {"expected_bytes": -1},
        {"max_download_bytes": 1.0},
        {"max_uncompressed_bytes": True},
        {"retain_archive": "false"},
        {"symbol": None},
        {"data_type": 1},
        {"url": ""},
        {"official_etag": 1},
        {"checksum_object_size_bytes": 4097},
        {"official_last_modified": "invalid"},
        {"progress": 1},
    ):
        with pytest.raises(ValueError):
            warehouse.ingest_public_archive(**(options | change))
    readonly = MicrostructureWarehouse(
        tmp_path / "unused" / "generated.duckdb", read_only=True
    )
    with pytest.raises(ValueError, match="read-only"):
        readonly.ingest_public_archive(**options)
    assert not list(tmp_path.iterdir())


def test_warehouse_ingest_native_controls_preserve_falsey_caller_session_and_metadata(
    tmp_path, monkeypatch
):
    period = "2026-07-09"
    cache = tmp_path / "cache"
    archive = warehouse_module._safe_archive_path(
        cache, symbol="BTCUSDT", data_type="trades", period=period
    )
    archive.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        handle.writestr(
            archive.with_suffix(".csv").name,
            "id,price,qty,quote_qty,time,is_buyer_maker\n1,100,1,100,1783555201000,false\n",
        )
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    class Session:
        def __bool__(self):
            return False

    session = Session()
    observed = []

    def checksum(active, url, **kwargs):
        assert active is session
        observed.append(kwargs)
        return digest

    monkeypatch.setattr(
        warehouse_module,
        "create_archive_http_session",
        lambda: pytest.fail("created session"),
    )
    monkeypatch.setattr(warehouse_module, "_fetch_checksum", checksum)
    events = []

    class Progress:
        def __bool__(self):
            return False

        def __call__(self, *values):
            events.append(values)

    with MicrostructureWarehouse(
        tmp_path / "generated.duckdb", cache_root=cache, memory_limit="256MB", threads=1
    ) as warehouse:
        result = warehouse.ingest_public_archive(
            symbol="BTCUSDT",
            data_type="trades",
            period=period,
            expected_bytes=archive.stat().st_size,
            official_last_modified="2026-07-10T00:00:00Z",
            official_etag=_ZIP_ETAG,
            checksum_object_size_bytes=_CHECKSUM_BYTES,
            checksum_last_modified="2026-07-10T00:00:00Z",
            checksum_etag=_CHECKSUM_ETAG,
            session=session,
            progress=Progress(),
        )
    assert result.status == "complete"
    assert observed == [
        {
            "timeout_seconds": 30.0,
            "expected_bytes": _CHECKSUM_BYTES,
            "expected_etag": _CHECKSUM_ETAG,
            "expected_last_modified": "2026-07-10T00:00:00Z",
        }
    ]
    assert any(event[0] == "archive-cache-hit" for event in events)


def test_archive_response_version_binds_generated_object_headers_before_transfer(
    tmp_path,
):
    payload = b"generated archive"
    target = tmp_path / "archive.zip"
    digest = hashlib.sha256(payload).hexdigest()
    options = dict(
        expected_sha256=digest,
        timeout_seconds=10,
        expected_bytes=len(payload),
        expected_etag="abc",
        expected_last_modified="2024-01-03T00:00:01+00:00",
        max_download_bytes=100,
    )
    headers = {
        "Content-Length": str(len(payload)),
        "ETag": '"abc"',
        "Last-Modified": "Wed, 03 Jan 2024 00:00:01 GMT",
    }
    for change in (
        {"expected_etag": ""},
        {"expected_last_modified": "invalid"},
        {"expected_etag": 1},
    ):
        with pytest.raises(ValueError, match="object-version"):
            warehouse_module._download_verified_archive(
                object(),
                "https://example.invalid/archive.zip",
                target,
                **(options | change),
            )
    for change, message in (
        ({"ETag": '"other"'}, "ETag differs"),
        ({"Last-Modified": "Wed, 03 Jan 2024 00:00:02 GMT"}, "Last-Modified differs"),
    ):
        response = _ArchiveResponse([payload], headers | change)
        with pytest.raises(ValueError, match=message):
            warehouse_module._download_verified_archive(
                _ArchiveSession(response),
                "https://example.invalid/archive.zip",
                target,
                **options,
            )
        assert response.closed and not target.exists()
    response = _ArchiveResponse([payload], headers)
    assert warehouse_module._download_verified_archive(
        _ArchiveSession(response),
        "https://example.invalid/archive.zip",
        target,
        **options,
    ) == (len(payload), digest)
    assert target.read_bytes() == payload


def test_warehouse_lock_native_rejects_unverified_receipt_without_interpreting_or_replacing(
    tmp_path, monkeypatch
):
    import json
    import socket

    path = tmp_path / "warehouse.writer.lock"
    monkeypatch.setattr(
        warehouse_module,
        "_pid_is_running",
        lambda pid: pytest.fail("unverified pid used"),
    )
    payloads = (
        b"x" * 501,
        json.dumps(
            {"pid": True, "host": socket.gethostname(), "started_at_ms": 0}
        ).encode(),
        b'{"pid":1,"pid":2,"host":"generated","started_at_ms":0}',
    )
    for payload in payloads:
        path.write_bytes(payload)
        with pytest.raises(RuntimeError, match="unverified"):
            with warehouse_module._exclusive_operation_lock(path):
                pytest.fail("unverified lock acquired")
        assert path.read_bytes() == payload


def test_warehouse_lock_native_recovers_verified_stale_receipt_and_preserves_recovery_guard(
    tmp_path, monkeypatch
):
    import json
    import socket
    from types import SimpleNamespace

    path = tmp_path / "warehouse.writer.lock"
    payload = json.dumps(
        {"pid": 42, "host": socket.gethostname(), "started_at_ms": 0}
    ).encode()
    path.write_bytes(payload)
    monkeypatch.setattr(
        warehouse_module,
        "time",
        SimpleNamespace(time=lambda: 100.0, time_ns=lambda: 100000000000),
    )
    monkeypatch.setattr(warehouse_module, "_pid_is_running", lambda pid: False)
    guard = path.with_name(path.name + ".recovery")
    guard.write_bytes(b"other recovery")
    with pytest.raises(RuntimeError, match="could not recover"):
        with warehouse_module._exclusive_operation_lock(path):
            pytest.fail("competing recovery bypassed")
    assert path.read_bytes() == payload and guard.read_bytes() == b"other recovery"
    guard.unlink()
    with warehouse_module._exclusive_operation_lock(path):
        assert path.is_file() and not guard.exists()
        stale = tuple(tmp_path.glob("*.stale-*"))
        assert len(stale) == 1 and stale[0].read_bytes() == payload
    assert not path.exists()


def test_warehouse_lock_native_does_not_remove_a_different_owned_name_on_release(
    tmp_path,
):
    path = tmp_path / "warehouse.writer.lock"
    with warehouse_module._exclusive_operation_lock(path):
        path.rename(tmp_path / "original.lock")
        path.write_bytes(b"different local owner")
    assert path.read_bytes() == b"different local owner"


def test_warehouse_lock_native_preserves_primary_error_on_cleanup_failure(
    tmp_path, monkeypatch
):
    path = tmp_path / "warehouse.writer.lock"
    original = warehouse_module._unlink_owned_lock

    def reject(candidate, identity):
        raise OSError("synthetic cleanup failure")

    monkeypatch.setattr(warehouse_module, "_unlink_owned_lock", reject)
    with pytest.raises(ValueError, match="primary") as caught:
        with warehouse_module._exclusive_operation_lock(path):
            raise ValueError("primary generated failure")
    assert "synthetic cleanup failure" in caught.value.__notes__[0]
    monkeypatch.setattr(warehouse_module, "_unlink_owned_lock", original)
    path.unlink()


def test_warehouse_lock_native_active_and_changed_receipts_remain_untouched(
    tmp_path, monkeypatch
):
    import json
    import socket
    from types import SimpleNamespace

    path = tmp_path / "warehouse.writer.lock"
    payload = json.dumps(
        {"pid": 42, "host": socket.gethostname(), "started_at_ms": 0}
    ).encode()
    path.write_bytes(payload)
    monkeypatch.setattr(
        warehouse_module,
        "time",
        SimpleNamespace(time=lambda: 100.0, time_ns=lambda: 100000000000),
    )
    monkeypatch.setattr(warehouse_module, "_pid_is_running", lambda pid: True)
    with pytest.raises(RuntimeError, match="already active"):
        with warehouse_module._exclusive_operation_lock(path):
            pytest.fail("active receipt acquired")
    assert path.read_bytes() == payload
    original = warehouse_module._read_writer_lock
    calls = []

    def changed(candidate):
        value, identity = original(candidate)
        calls.append(True)
        if len(calls) > 1:
            return value, (identity[0], identity[1] + 1)
        return value, identity

    monkeypatch.setattr(warehouse_module, "_pid_is_running", lambda pid: False)
    monkeypatch.setattr(warehouse_module, "_read_writer_lock", changed)
    with pytest.raises(RuntimeError, match="could not recover"):
        with warehouse_module._exclusive_operation_lock(path):
            pytest.fail("changed receipt acquired")
    assert (
        path.read_bytes() == payload
        and not path.with_name(path.name + ".recovery").exists()
    )


def test_warehouse_lock_native_recovery_guard_failure_leaves_verified_stale_receipt(
    tmp_path, monkeypatch
):
    import json
    import socket
    from types import SimpleNamespace

    path = tmp_path / "warehouse.writer.lock"
    payload = json.dumps(
        {"pid": 42, "host": socket.gethostname(), "started_at_ms": 0}
    ).encode()
    path.write_bytes(payload)
    monkeypatch.setattr(
        warehouse_module,
        "time",
        SimpleNamespace(time=lambda: 100.0, time_ns=lambda: 100000000000),
    )
    monkeypatch.setattr(warehouse_module, "_pid_is_running", lambda pid: False)
    original = warehouse_module._unlink_owned_lock

    def reject(candidate, identity):
        if candidate.name.endswith(".recovery"):
            raise OSError("synthetic owned guard cleanup failure")
        original(candidate, identity)

    monkeypatch.setattr(warehouse_module, "_unlink_owned_lock", reject)
    with pytest.raises(RuntimeError, match="could not recover"):
        with warehouse_module._exclusive_operation_lock(path):
            pytest.fail("failed guard cleanup acquired")
    assert not path.exists()
    assert tuple(tmp_path.glob("*.stale-*"))[0].read_bytes() == payload
    assert path.with_name(path.name + ".recovery").exists()


def test_warehouse_lock_native_symlink_missing_and_cleanup_error_are_fail_closed(
    tmp_path, monkeypatch
):
    path = tmp_path / "warehouse.writer.lock"
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_bytes(b"generated unrelated evidence")
    try:
        path.symlink_to(unrelated)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    with pytest.raises(RuntimeError, match="unverified"):
        with warehouse_module._exclusive_operation_lock(path):
            pytest.fail("symlink acquired")
    assert unrelated.read_bytes() == b"generated unrelated evidence"
    path.unlink()
    with warehouse_module._exclusive_operation_lock(path):
        path.unlink()
    assert not path.exists()

    def reject(candidate, identity):
        raise OSError("synthetic owned cleanup failure")

    monkeypatch.setattr(warehouse_module, "_unlink_owned_lock", reject)
    with pytest.raises(OSError, match="owned cleanup failure"):
        with warehouse_module._exclusive_operation_lock(path):
            pass
    path.unlink()


@pytest.mark.parametrize("changed", [False, True])
def test_warehouse_lock_native_recovery_cleanup_keeps_primary_diagnostics(
    tmp_path, monkeypatch, changed
):
    import json
    import socket
    from types import SimpleNamespace

    path = tmp_path / "warehouse.writer.lock"
    payload = json.dumps(
        {"pid": 42, "host": socket.gethostname(), "started_at_ms": 0}
    ).encode()
    path.write_bytes(payload)
    monkeypatch.setattr(
        warehouse_module,
        "time",
        SimpleNamespace(time=lambda: 100.0, time_ns=lambda: 100000000000),
    )
    monkeypatch.setattr(warehouse_module, "_pid_is_running", lambda pid: False)
    original = warehouse_module._read_writer_lock
    calls = []

    def observed(candidate):
        value, identity = original(candidate)
        calls.append(True)
        if changed and len(calls) > 1:
            return value, (identity[0], identity[1] + 1)
        return value, identity

    def reject(candidate, identity):
        raise OSError("generated cleanup discrepancy")

    monkeypatch.setattr(warehouse_module, "_read_writer_lock", observed)
    monkeypatch.setattr(warehouse_module, "_unlink_owned_lock", reject)
    with pytest.raises(RuntimeError, match="could not recover") as caught:
        with warehouse_module._exclusive_operation_lock(path):
            pytest.fail("failed recovery acquired ownership")
    if changed:
        assert (
            "Stale recovery guard cleanup failed" in caught.value.__cause__.__notes__[0]
        )
        assert path.read_bytes() == payload
    else:
        assert "New writer lock cleanup failed" in caught.value.__cause__.__notes__[0]
        assert tuple(tmp_path.glob("*.stale-*"))[0].read_bytes() == payload


def _generated_native_listing(period="2026-07-09"):
    return {
        "period": period,
        "url": official_tick_archive_url(
            symbol="BTCUSDT", data_type="trades", period=period
        ),
        "size_bytes": 101,
        "last_modified": "2026-07-10T00:00:00Z",
        "etag": _ZIP_ETAG,
        "checksum_size_bytes": _CHECKSUM_BYTES,
        "checksum_last_modified": "2026-07-10T00:00:00Z",
        "checksum_etag": _CHECKSUM_ETAG,
    }


def test_native_listing_population_rejects_coercions_before_any_warehouse_work(
    tmp_path, monkeypatch
):
    warehouse = MicrostructureWarehouse(tmp_path / "unused.duckdb")
    monkeypatch.setattr(
        warehouse, "connect", lambda: pytest.fail("invalid listing opened warehouse")
    )
    first = _generated_native_listing()
    second = _generated_native_listing("2026-07-10")
    for change in (
        {"size_bytes": 101.0},
        {"size_bytes": -1},
        {"size_bytes": 2**63},
        {"checksum_size_bytes": True},
        {"checksum_size_bytes": 4097},
        {"period": 20260710},
        {"url": None},
        {"etag": 1},
        {"last_modified": "invalid"},
        {"checksum_last_modified": "invalid"},
        {"url": "https://example.invalid/not-the-source"},
    ):
        items = [first, second | change]
        with pytest.raises(ValueError):
            warehouse.record_official_archive_inventory(
                symbol="BTCUSDT", data_type="trades", items=items, full_history=True
            )
        with pytest.raises(ValueError):
            warehouse.reusable_official_archives(
                symbol="BTCUSDT", data_type="trades", items=items
            )
    for items in ((first, first), "not records", (object(),), [first] * 36_601):
        with pytest.raises(ValueError):
            warehouse.record_official_archive_inventory(
                symbol="BTCUSDT", data_type="trades", items=items, full_history=True
            )
        with pytest.raises(ValueError):
            warehouse.reusable_official_archives(
                symbol="BTCUSDT", data_type="trades", items=items
            )
    for change in (
        {"full_history": 1},
        {"scope_start_period": 20260709},
        {"symbol": None},
        {"scope_start_period": "2026-07-10", "scope_end_period": "2026-07-09"},
        {"scope_start_period": "2026-07-10", "scope_end_period": "2026-07-11"},
        {"scope_start_period": "2026-07-08"},
    ):
        with pytest.raises(ValueError):
            warehouse.record_official_archive_inventory(
                **(
                    dict(
                        symbol="BTCUSDT",
                        data_type="trades",
                        items=[first],
                        full_history=True,
                    )
                    | change
                )
            )
    with pytest.raises(ValueError, match="native text"):
        warehouse.reusable_official_archives(
            symbol=None, data_type="trades", items=[first]
        )
    incomplete = first | {
        "size_bytes": 0,
        "last_modified": "",
        "etag": "",
        "checksum_size_bytes": 0,
        "checksum_last_modified": "",
        "checksum_etag": "",
    }
    assert (
        warehouse.reusable_official_archives(
            symbol="BTCUSDT", data_type="trades", items=[incomplete]
        )
        == {}
    )
    with pytest.raises(ValueError, match="lacks ZIP"):
        warehouse.record_official_archive_inventory(
            symbol="BTCUSDT", data_type="trades", items=[incomplete], full_history=True
        )
    with pytest.raises(ValueError, match="empty"):
        warehouse.record_official_archive_inventory(
            symbol="BTCUSDT", data_type="trades", items=[], full_history=True
        )
    assert (
        warehouse.reusable_official_archives(
            symbol="BTCUSDT", data_type="trades", items=[]
        )
        == {}
    )
    readonly = MicrostructureWarehouse(tmp_path / "unused.duckdb", read_only=True)
    with pytest.raises(ValueError, match="read-only"):
        readonly.record_official_archive_inventory(
            symbol="BTCUSDT", data_type="trades", items=[first], full_history=True
        )
    assert not list(tmp_path.iterdir())


def test_native_listing_dataclass_and_mapping_retain_identical_snapshot(tmp_path):
    from simple_ai_trading.binance_archive import ArchiveListingItem

    item = _generated_native_listing()
    listing = ArchiveListingItem(key="generated", **item)
    with MicrostructureWarehouse(
        tmp_path / "generated.duckdb", threads=1, memory_limit="256MB"
    ) as warehouse:
        first = warehouse.record_official_archive_inventory(
            symbol="BTCUSDT", data_type="trades", items=[listing], full_history=True
        )
        second = warehouse.record_official_archive_inventory(
            symbol="BTCUSDT", data_type="trades", items=[item], full_history=True
        )
    assert first == second


def test_reuse_exact_version_is_read_only_and_does_not_promote_missing_source_metadata(
    tmp_path,
):
    path = tmp_path / "generated.duckdb"
    period = "2026-07-09"
    item = dict(
        _generated_native_listing(period), checksum_last_modified=f"{period}T00:00:00Z"
    )
    with MicrostructureWarehouse(path, threads=1, memory_limit="256MB") as warehouse:
        _insert_certified_manifest(
            warehouse,
            symbol="BTCUSDT",
            data_type="trades",
            period=period,
            size_bytes=item["size_bytes"],
            hash_character="a",
        )
    before = path.stat().st_mtime_ns
    with MicrostructureWarehouse(
        path, threads=1, memory_limit="256MB", read_only=True
    ) as warehouse:
        reused = warehouse.reusable_official_archives(
            symbol="BTCUSDT", data_type="trades", items=[item]
        )
        assert reused[period].status == "skipped_verified_unchanged"
    assert path.stat().st_mtime_ns == before
    with MicrostructureWarehouse(path, threads=1, memory_limit="256MB") as warehouse:
        warehouse.connect().execute(
            "UPDATE archive_manifest SET official_etag = '', checksum_object_size_bytes = 0"
        )
        assert (
            warehouse.reusable_official_archives(
                symbol="BTCUSDT", data_type="trades", items=[item]
            )
            == {}
        )
        assert warehouse.connect().execute(
            "SELECT official_etag,checksum_object_size_bytes FROM archive_manifest"
        ).fetchone() == ("", 0)


def test_reuse_exact_version_rejects_ambiguous_current_and_noncanonical_source_hash(
    tmp_path,
):
    period = "2026-07-09"
    item = dict(
        _generated_native_listing(period), checksum_last_modified=f"{period}T00:00:00Z"
    )
    with MicrostructureWarehouse(
        tmp_path / "generated.duckdb", threads=1, memory_limit="256MB"
    ) as warehouse:
        _insert_certified_manifest(
            warehouse,
            symbol="BTCUSDT",
            data_type="trades",
            period=period,
            size_bytes=item["size_bytes"],
            hash_character="a",
        )
        conn = warehouse.connect()
        conn.execute(
            "UPDATE archive_manifest SET source_sha256 = upper(source_sha256), expected_sha256 = upper(expected_sha256)"
        )
        assert (
            warehouse.reusable_official_archives(
                symbol="BTCUSDT", data_type="trades", items=[item]
            )
            == {}
        )
        conn.execute(
            "UPDATE archive_manifest SET source_sha256 = lower(source_sha256), expected_sha256 = lower(expected_sha256)"
        )
        conn.execute(
            "INSERT INTO archive_manifest SELECT * REPLACE ('generated-second' AS archive_id) FROM archive_manifest"
        )
        assert (
            warehouse.reusable_official_archives(
                symbol="BTCUSDT", data_type="trades", items=[item]
            )
            == {}
        )


def test_reuse_batch_scope_scans_only_exact_admitted_archive_ids(tmp_path, monkeypatch):
    from datetime import date, timedelta

    periods = [(date(2026, 7, 1) + timedelta(days=i)).isoformat() for i in range(19)]
    items = [
        dict(
            _generated_native_listing(period),
            last_modified=f"{period}T00:00:00Z",
            checksum_last_modified=f"{period}T00:00:00Z",
        )
        for period in periods
    ]
    with MicrostructureWarehouse(
        tmp_path / "generated.duckdb", threads=1, memory_limit="256MB"
    ) as warehouse:
        for item in items:
            _insert_certified_manifest(
                warehouse,
                symbol="BTCUSDT",
                data_type="trades",
                period=item["period"],
                size_bytes=item["size_bytes"],
                hash_character="a",
            )
        original = warehouse._physical_archive_stats
        calls = []

        def scoped(**kwargs):
            calls.append(kwargs)
            return original(**kwargs)

        monkeypatch.setattr(warehouse, "_physical_archive_stats", scoped)
        selected = list(reversed(items[:17]))
        reused = warehouse.reusable_official_archives(
            symbol="BTCUSDT", data_type="trades", items=selected
        )
        assert list(reused) == [item["period"] for item in selected]
        assert calls == [
            {
                "symbol": "BTCUSDT",
                "data_type": "trades",
                "archive_ids": tuple(receipt.archive_id for receipt in reused.values()),
            }
        ]
        calls.clear()
        changed = dict(items[0], etag="changed")
        assert (
            warehouse.reusable_official_archives(
                symbol="BTCUSDT", data_type="trades", items=[changed]
            )
            == {}
        )
        assert calls == []


@pytest.mark.parametrize(
    "table,update",
    [
        ("archive_inventory_snapshot", "provider = 'wrong'"),
        ("archive_inventory_snapshot", "market_type = 'spot'"),
        ("archive_inventory_snapshot", "observed_at_ms = -1"),
        ("archive_inventory_snapshot", "scope_start_period = 'bad-day'"),
        ("archive_inventory_snapshot", "scope_start_period = '1000-01-01'"),
        (
            "archive_inventory_snapshot",
            "scope_start_period = '2026-07-10', scope_end_period = '2026-07-11'",
        ),
        ("archive_inventory_item", "symbol = 'ETHUSDT'"),
        ("archive_inventory_item", "data_type = 'bookTicker'"),
        ("archive_inventory_item", "period = 'bad-day'"),
        ("archive_inventory_item", "url = 'https://example.invalid/not-the-source'"),
        ("archive_inventory_item", "etag = chr(34) || etag || chr(34)"),
        ("archive_inventory_item", "checksum_expected_bytes = 4097"),
    ],
)
def test_certificate_source_identity_rejects_invalid_retained_inventory(
    tmp_path, monkeypatch, table, update
):
    period = "2026-07-09"
    item = dict(
        _generated_native_listing(period), checksum_last_modified=f"{period}T00:00:00Z"
    )
    with MicrostructureWarehouse(
        tmp_path / "generated.duckdb", threads=1, memory_limit="256MB"
    ) as warehouse:
        warehouse.record_official_archive_inventory(
            symbol="BTCUSDT", data_type="trades", items=[item], full_history=True
        )
        warehouse.connect().execute(f"UPDATE {table} SET {update}")

        def unexpected_scan(**kwargs):
            raise AssertionError("invalid source identity cannot authorize fact scans")

        monkeypatch.setattr(warehouse, "_physical_archive_stats", unexpected_scan)
        certificate = warehouse.corpus_certificate(
            "BTCUSDT", required_data_types=("trades",)
        )
        assert certificate["status"] == "fail"
        assert (
            certificate["data_types"]["trades"]["reason"]
            == "inventory_source_identity_invalid"
        )


@pytest.mark.parametrize(
    "update,reason",
    [
        ("provider = 'wrong'", "manifest_source_identity_mismatch"),
        ("market_type = 'spot'", "manifest_source_identity_mismatch"),
        (
            "source_sha256 = upper(source_sha256), expected_sha256 = upper(expected_sha256)",
            "checksum_not_verified",
        ),
        (
            "official_etag = chr(34) || official_etag || chr(34)",
            "official_etag_mismatch",
        ),
        (
            "checksum_etag = chr(34) || checksum_etag || chr(34)",
            "checksum_object_etag_mismatch",
        ),
    ],
)
def test_certificate_source_identity_rejects_noncanonical_manifest(
    tmp_path, update, reason
):
    period = "2026-07-09"
    item = dict(
        _generated_native_listing(period), checksum_last_modified=f"{period}T00:00:00Z"
    )
    with MicrostructureWarehouse(
        tmp_path / "generated.duckdb", threads=1, memory_limit="256MB"
    ) as warehouse:
        warehouse.record_official_archive_inventory(
            symbol="BTCUSDT", data_type="trades", items=[item], full_history=True
        )
        _insert_certified_manifest(
            warehouse,
            symbol="BTCUSDT",
            data_type="trades",
            period=period,
            size_bytes=item["size_bytes"],
            hash_character="a",
        )
        warehouse.connect().execute(f"UPDATE archive_manifest SET {update}")
        certificate = warehouse.corpus_certificate(
            "BTCUSDT", required_data_types=("trades",)
        )
        assert certificate["status"] == "fail"
        assert reason in certificate["data_types"]["trades"]["invalid_details"][period]
        assert (
            warehouse.reusable_official_archives(
                symbol="BTCUSDT", data_type="trades", items=[item]
            )
            == {}
        )


def test_certificate_native_request_rejects_coercion_and_oversized_selection(
    tmp_path, monkeypatch
):
    class TextSubclass(str):
        pass

    class Stringable:
        def __str__(self):
            return "BTCUSDT"

    warehouse = MicrostructureWarehouse(tmp_path / "generated.duckdb")
    monkeypatch.setattr(
        warehouse, "connect", lambda: pytest.fail("invalid request opened database")
    )
    for symbol in (TextSubclass("BTCUSDT"), Stringable()):
        with pytest.raises(ValueError, match="native text"):
            warehouse.corpus_certificate(symbol)
    for field in ("required_data_types", "allow_official_gap_data_types"):
        for selection in ([TextSubclass("trades")], ["trades"] * 36_601):
            with pytest.raises(ValueError, match=field):
                warehouse.corpus_certificate("BTCUSDT", **{field: selection})


@pytest.mark.parametrize(
    "changes",
    [
        {"symbol": True},
        {"data_type": "wrong"},
        {"archive_id": 1},
        {"archive_id": " "},
        {"archive_ids": "one"},
        {"archive_ids": [1]},
        {"archive_ids": [" one"]},
        {"archive_ids": ["one", "one"]},
        {"archive_id": "one", "archive_ids": ["one"]},
    ],
)
def test_native_physical_stats_refuse_ambiguous_scope_before_connection(
    tmp_path, monkeypatch, changes
):
    warehouse = MicrostructureWarehouse(tmp_path / "generated.duckdb")
    monkeypatch.setattr(
        warehouse, "connect", lambda: pytest.fail("invalid scope opened database")
    )
    options = {"symbol": "BTCUSDT", "data_type": "trades", **changes}
    with pytest.raises(ValueError):
        warehouse._physical_archive_stats(**options)
    assert (
        warehouse._physical_archive_stats(
            symbol="BTCUSDT", data_type="trades", archive_ids=[]
        )
        == {}
    )


def test_native_physical_stats_require_exact_counters_and_clocks():
    manifest = {
        "first_exchange_time_ms": 1001,
        "last_exchange_time_ms": 2099,
        "rows_read": 2,
        "derived_rows": 2,
        "invalid_rows": 0,
        "duplicate_ids": 0,
        "out_of_order_rows": 0,
        "crossed_books": 0,
    }
    physical = {
        "raw_rows": 2,
        "derived_rows": 2,
        "raw_first_ms": 1001,
        "raw_last_ms": 2099,
        "physical_invalid_rows": 0,
        "physical_duplicate_ids": 0,
        "physical_crossed_books": 0,
        "derived_invalid_groups": 0,
        "derived_first_ms": 1000,
        "derived_last_ms": 2000,
    }
    matches = MicrostructureWarehouse._manifest_matches_physical_rows
    assert matches("trades", manifest, physical)
    for field, value in manifest.items():
        for malformed in (str(value), float(value), True, None, -1):
            assert not matches("trades", {**manifest, field: malformed}, physical)
    for field, value in physical.items():
        for malformed in (str(value), float(value), True, None, -1):
            assert not matches("trades", manifest, {**physical, field: malformed})
    assert not matches("wrong", manifest, physical)
    assert not matches("trades", dict(manifest, first_exchange_time_ms=3000), physical)
    assert not matches("trades", dict(manifest, rows_read=0), physical)
    assert not matches("trades", dict(manifest, derived_rows=0), physical)


def test_native_physical_stats_distinguish_product_clock_quantum_and_quality():
    manifest = {
        "first_exchange_time_ms": 1001,
        "last_exchange_time_ms": 2099,
        "rows_read": 2,
        "derived_rows": 2,
        "invalid_rows": 0,
        "duplicate_ids": 0,
        "out_of_order_rows": 1,
        "crossed_books": 0,
    }
    physical = {
        "raw_rows": 2,
        "derived_rows": 2,
        "raw_first_ms": 1001,
        "raw_last_ms": 2099,
        "physical_invalid_rows": 0,
        "physical_duplicate_ids": 0,
        "physical_crossed_books": 0,
        "derived_invalid_groups": 0,
        "derived_first_ms": 1000,
        "derived_last_ms": 2000,
        "auxiliary_rows": 2,
        "auxiliary_first_ms": 1000,
        "auxiliary_last_ms": 2000,
    }
    matches = MicrostructureWarehouse._manifest_matches_physical_rows
    assert matches("bookTicker", manifest, physical)
    assert not matches("trades", manifest, physical)
    assert not matches("bookTicker", dict(manifest, invalid_rows=1), physical)
    assert not matches("bookTicker", manifest, dict(physical, auxiliary_rows=0))
    assert not matches("bookTicker", manifest, dict(physical, auxiliary_first_ms=100))
    assert not matches("bookTicker", manifest, dict(physical, auxiliary_last_ms=100))
    assert matches(
        "bookDepth",
        dict(manifest, out_of_order_rows=0),
        dict(physical, derived_first_ms=1001, derived_last_ms=2099),
    )
