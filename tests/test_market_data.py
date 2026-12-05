from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from simple_ai_trading.api import Candle
from simple_ai_trading.data_downloader import (
    MarketDataSyncConfig,
    _snapshot_time,
    render_sync_result,
    sync_market_data,
)
import simple_ai_trading.storage as storage
from simple_ai_trading.market_data import candle_open_time, clean_candles
from simple_ai_trading.market_store import AggTrade, MarketDataStore
from simple_ai_trading.storage import write_json_atomic


def _candle(open_time: int, close: float = 100.0, close_time: int | None = None) -> Candle:
    return Candle(
        open_time=open_time,
        open=close,
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        volume=1.0,
        close_time=open_time + 60_000 if close_time is None else close_time,
    )


def test_clean_candles_sorts_dedupes_invalid_and_unclosed() -> None:
    first = _candle(60_000, close=100.0)
    replacement = _candle(60_000, close=101.0)
    valid_early = _candle(0, close=99.0)
    invalid = Candle(120_000, open=5.0, high=4.0, low=6.0, close=5.0, volume=1.0, close_time=180_000)
    unclosed = _candle(180_000, close=102.0, close_time=10_000_000)

    cleaned = clean_candles([first, invalid, unclosed, valid_early, replacement], now_ms=240_000)

    assert [c.open_time for c in cleaned] == [0, 60_000]
    assert cleaned[-1].close == 101.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("open_time", 0.5),
        ("close_time", 60_000.5),
        ("open_time", False),
        ("trade_count", 1.25),
        ("trade_count", -1),
        ("trade_count", 2**63),
        ("quote_volume", float("nan")),
        ("quote_volume", "invalid"),
        ("taker_buy_base_volume", -1.0),
        ("taker_buy_quote_volume", float("inf")),
    ],
)
def test_clean_candles_rejects_invalid_clocks_counts_and_auxiliary_volumes(
    field: str, value: object
) -> None:
    original = _candle(0)
    invalid = replace(original, **{field: value})

    assert clean_candles([invalid], now_ms=120_000) == []
    assert clean_candles([original, invalid], now_ms=120_000) == [original]


@pytest.mark.parametrize(
    ("opened", "expected"),
    [
        (False, None),
        (0.5, None),
        (-1, None),
        (0, 0),
        (2**63 - 1, 2**63 - 1),
        (2**63, None),
    ],
)
def test_candle_open_time_requires_an_exact_storage_clock(
    opened: object, expected: int | None
) -> None:
    record = replace(_candle(0), open_time=opened)
    assert candle_open_time(record) == expected


def test_candle_open_time_rejects_a_non_candle_record() -> None:
    assert candle_open_time({"open_time": 0}) is None


def test_sync_market_data_rejects_non_major_symbol_before_io(tmp_path) -> None:
    with pytest.raises(ValueError, match="only BTC, ETH, and SOL"):
        sync_market_data(
            object(),
            MarketDataSyncConfig(symbol="ALTUSDC", db_path=tmp_path / "m.sqlite"),
        )

    assert not (tmp_path / "m.sqlite").exists()


def test_sync_market_data_rejects_unknown_market_before_io(tmp_path: Path) -> None:
    path = tmp_path / "market.sqlite"
    with pytest.raises(ValueError, match="market must be spot or futures"):
        sync_market_data(
            object(),
            MarketDataSyncConfig(market_type="unknown", db_path=path),
        )
    assert not path.exists()


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_sync_run_rejects_nonfinite_receipt_before_opening_storage(
    tmp_path: Path, invalid: float
) -> None:
    path = tmp_path / "market.sqlite"
    store = MarketDataStore(path)
    try:
        with pytest.raises(ValueError, match="Out of range"):
            store.insert_sync_run({"request_info": {"weight": invalid}})
    finally:
        store.close()
    assert not path.exists()

    with MarketDataStore(path) as store:
        store.insert_sync_run({"status": "ok"})
        with pytest.raises(ValueError, match="Out of range"):
            store.insert_sync_run({"coverage_ratio": invalid})
        records = (
            store.connect().execute("SELECT payload_json FROM sync_runs").fetchall()
        )
        assert len(records) == 1
        assert json.loads(records[0][0]) == {"status": "ok"}


def test_clean_candles_ignores_non_candles_and_can_keep_unclosed_rows() -> None:
    future = _candle(120_000, close=102.0, close_time=10_000_000)

    cleaned = clean_candles([object(), future], now_ms=0, drop_unclosed=False)  # type: ignore[list-item]

    assert cleaned == [future]


def test_write_json_atomic_replaces_payload_and_applies_mode(tmp_path) -> None:
    target = tmp_path / "nested" / "payload.json"
    write_json_atomic(target, {"b": 2}, sort_keys=True, mode=0o600)
    write_json_atomic(target, {"a": 1}, sort_keys=True, mode=0o600)

    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}
    assert b"\r\n" not in target.read_bytes()
    if os.name != "nt":
        assert target.stat().st_mode & 0o777 == 0o600


def test_write_json_atomic_retries_transient_replace_permission_error(tmp_path, monkeypatch) -> None:
    target = tmp_path / "payload.json"
    original_replace = storage.os.replace
    calls = {"count": 0}

    def flaky_replace(src, dst) -> None:
        calls["count"] += 1
        if calls["count"] < 3:
            raise PermissionError("temporarily locked")
        original_replace(src, dst)

    monkeypatch.setattr(storage.os, "replace", flaky_replace)
    monkeypatch.setattr(storage.time, "sleep", lambda _seconds: None)

    write_json_atomic(target, {"ok": True})

    assert calls["count"] == 3
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
    assert list(tmp_path.glob(".payload.json.*.tmp")) == []


def test_write_json_atomic_removes_temp_file_on_failed_write(tmp_path, monkeypatch) -> None:
    def fail_dump(*_args, **_kwargs) -> None:
        raise ValueError("boom")

    target = tmp_path / "payload.json"
    monkeypatch.setattr(storage.json, "dump", fail_dump)

    with pytest.raises(ValueError, match="boom"):
        write_json_atomic(target, {"x": 1})

    assert not target.exists()
    assert list(tmp_path.glob(".payload.json.*.tmp")) == []


def test_write_json_atomic_preserves_original_error_when_cleanup_fails(tmp_path, monkeypatch) -> None:
    def fail_dump(*_args, **_kwargs) -> None:
        raise ValueError("boom")

    def fail_unlink(_path) -> None:
        raise OSError("locked")

    target = tmp_path / "payload.json"
    with monkeypatch.context() as context:
        context.setattr(storage.json, "dump", fail_dump)
        context.setattr(storage.Path, "unlink", fail_unlink)
        with pytest.raises(ValueError, match="boom"):
            write_json_atomic(target, {"x": 1})

    for leftover in tmp_path.glob(".payload.json.*.tmp"):
        leftover.unlink()


def test_market_data_store_roundtrip_snapshots_and_sync_runs(tmp_path) -> None:
    db = tmp_path / "market.sqlite"
    store = MarketDataStore(db)
    assert store.connect() is store.connect()
    assert store.upsert_candles("BTCUSDC", "spot", "15m", []) == 0
    candles = [
        Candle(0, 100, 101, 99, 100, 1, 59_000, quote_volume=100, trade_count=3),
        Candle(60_000, 101, 102, 100, 101, 2, 119_000, quote_volume=202, trade_count=4),
    ]
    assert store.upsert_candles("BTCUSDC", "spot", "15m", candles, ingested_at_ms=123) == 2
    assert store.upsert_candles("BTCUSDC", "spot", "15m", candles, ingested_at_ms=456) == 0
    changed = [
        Candle(0, 100, 101, 99, 100, 1, 59_000, quote_volume=100, trade_count=3),
        Candle(60_000, 101, 103, 100, 102, 2, 119_000, quote_volume=204, trade_count=5),
    ]
    assert store.upsert_candles("BTCUSDC", "spot", "15m", changed, ingested_at_ms=789) == 1
    assert [c.open_time for c in store.fetch_candles("btcusdc", "spot", "15m")] == [0, 60_000]
    latest = store.fetch_candles("BTCUSDC", "spot", "15m", limit=1)
    assert latest[0].quote_volume == 204
    coverage = store.coverage("BTCUSDC", "spot", "15m")
    assert coverage.asdict()["count"] == 2
    quality = store.coverage_quality("BTCUSDC", "spot", "15m", 60_000)
    assert quality.expected_count == 2
    assert quality.gap_count == 0
    assert quality.coverage_ratio == 1.0
    assert quality.asdict()["coverage"]["count"] == 2
    assert store.coverage_quality("BTCUSDC", "spot", "15m", 0).coverage_ratio == 1.0
    window_coverage = store.coverage("BTCUSDC", "spot", "15m", start_ms=60_000, end_ms=60_000)
    assert window_coverage.count == 1
    window_quality = store.coverage_quality("BTCUSDC", "spot", "15m", 60_000, start_ms=60_000, end_ms=60_000)
    assert window_quality.expected_count == 1
    assert window_quality.gap_count == 0
    assert window_quality.coverage_ratio == 1.0
    edge_gap_quality = store.coverage_quality(
        "BTCUSDC",
        "spot",
        "15m",
        60_000,
        start_ms=0,
        end_ms=120_000,
    )
    assert edge_gap_quality.expected_count == 3
    assert edge_gap_quality.gap_count == 1
    assert edge_gap_quality.coverage_ratio == pytest.approx(2 / 3)
    assert store.latest_open_time("BTCUSDC", "spot", "15m") == 60_000
    assert store.insert_snapshot("binance", "btcusdc", "spot", "ticker_24h", {"closeTime": 5}, ts_ms=5) == 1
    assert store.latest_snapshot("BTCUSDC", "spot", "ticker_24h") == {"closeTime": 5}
    assert store.insert_top_of_book_snapshot(
        "binance",
        "btcusdc",
        "spot",
        {"bidPrice": "99", "bidQty": "2", "askPrice": "101", "askQty": "3"},
        ts_ms=6,
        ingested_at_ms=7,
    ) == 1
    assert store.insert_top_of_book_snapshot(
        "binance",
        "btcusdc",
        "spot",
        {"bidPrice": "99", "bidQty": "2", "askPrice": "101", "askQty": "3"},
        ts_ms=6,
        ingested_at_ms=8,
    ) == 0
    latest_book = store.latest_top_of_book("BTCUSDC", "spot")
    assert latest_book is not None
    assert latest_book.symbol == "BTCUSDC"
    assert latest_book.market_type == "spot"
    assert latest_book.mid_price == 100.0
    assert latest_book.spread == 2.0
    assert latest_book.spread_bps == 200.0
    assert latest_book.depth_notional == 501.0
    assert latest_book.asdict()["ingested_at_ms"] == 7
    assert [item.ts_ms for item in store.fetch_top_of_book("BTCUSDC", "spot", limit=1)] == [6]
    assert store.fetch_top_of_book("BTCUSDC", "spot", start_ms=7) == []
    with pytest.raises(ValueError, match="askPrice is below bidPrice"):
        store.insert_top_of_book_snapshot(
            "binance",
            "BTCUSDC",
            "spot",
            {"bidPrice": "101", "bidQty": "1", "askPrice": "99", "askQty": "1"},
            ts_ms=7,
        )
    with pytest.raises(ValueError, match="bidQty"):
        store.insert_top_of_book_snapshot(
            "binance",
            "BTCUSDC",
            "spot",
            {"bidPrice": "99", "askPrice": "101", "askQty": "1"},
            ts_ms=8,
        )
    assert store.latest_snapshot("BTCUSDC", "spot", "missing") is None
    assert store.insert_api_rate_limit_snapshot(
        "binance",
        "spot",
        {"status": "ok", "generated_at_ms": 9, "lines": []},
        ts_ms=9,
    ) == 1
    assert store.latest_api_rate_limit_snapshot("binance", "spot") == {
        "generated_at_ms": 9,
        "lines": [],
        "status": "ok",
    }
    assert store.insert_api_rate_limit_snapshot(
        "binance",
        "spot",
        {"status": "ok", "generated_at_ms": 9, "lines": []},
        ts_ms=9,
    ) == 0
    store.begin_archive_file(
        url="https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip",
        symbol="btcusdc",
        market_type="spot",
        interval="1s",
        period="2026-01-01",
        started_at_ms=10,
    )
    store.complete_archive_file(
        url="https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip",
        status="complete",
        rows_inserted=86_400,
        bytes_downloaded=1234,
        sha256="abc",
        completed_at_ms=11,
    )
    archive_rows = store.archive_files(symbol="btcusdc", interval="1s", status="complete")
    assert len(archive_rows) == 1
    assert archive_rows[0].rows_inserted == 86_400
    assert archive_rows[0].sha256 == "abc"
    assert archive_rows[0].checksum_status == "unverified"
    assert store.archive_file_status(archive_rows[0].url) == "complete"
    store.connect().execute(
        "INSERT OR REPLACE INTO market_snapshots VALUES (?, ?, ?, ?, ?, ?)",
        ("binance", "BTCUSDC", "spot", "scalar", 1, "3"),
    )
    store.connect().commit()
    assert store.latest_snapshot("BTCUSDC", "spot", "scalar") is None
    assert store.insert_sync_run({"ok": True}) >= 1
    store.close()
    store.close()
    with MarketDataStore(db) as reopened:
        assert reopened.coverage("BTCUSDC", "spot", "15m").count == 2
        assert reopened.fetch_candles("BTCUSDC", "spot", "15m", start_ms=60_000)[0].open_time == 60_000
    with MarketDataStore(tmp_path / "empty.sqlite") as empty_store:
        empty = empty_store.coverage_quality("BTCUSDC", "spot", "15m", 60_000)
        assert empty.expected_count == 0
        assert empty.coverage_ratio == 0.0


def test_raw_snapshot_with_unreadable_latest_payload_is_unavailable(tmp_path):
    path = tmp_path / "market.sqlite"
    with MarketDataStore(path) as writer:
        assert (
            writer.insert_snapshot(
                "binance",
                "BTCUSDC",
                "spot",
                "book_ticker",
                {"bid": "1"},
                ts_ms=10,
            )
            == 1
        )
        assert (
            writer.insert_snapshot(
                "binance",
                "BTCUSDC",
                "spot",
                "book_ticker",
                {"bid": "2"},
                ts_ms=20,
            )
            == 1
        )
        connection = writer.connect()
        connection.execute(
            "UPDATE market_snapshots SET payload_json = ? WHERE ts_ms = 20",
            ("{broken",),
        )
        connection.commit()

    with MarketDataStore(path, read_only=True) as reader:
        assert reader.latest_snapshot("BTCUSDC", "spot", "book_ticker") is None
        retained = (
            reader.connect()
            .execute("SELECT payload_json FROM market_snapshots ORDER BY ts_ms")
            .fetchall()
        )
    assert [row["payload_json"] for row in retained] == ['{"bid": "1"}', "{broken"]


def test_market_data_store_catalogues_only_valid_microstructure_capture_evidence(tmp_path) -> None:
    payload = {
        "capture_id": "capture-1",
        "provider": "binance",
        "market_type": "futures",
        "schema_version": "binance-usdm-l2-v3",
        "status": "pass",
        "started_at_ms": 100,
        "completed_at_ms": 200,
        "output_dir": "data/microstructure/capture-1",
        "manifest_path": "data/microstructure/capture-1/manifest.json",
        "evidence": [
            {
                "symbol": "BTCUSDT",
                "raw_path": "raw.gz",
                "normalized_path": "data.npz",
                "initial_snapshot_path": "snapshot.npz",
                "raw_sha256": "a" * 64,
                "normalized_sha256": "b" * 64,
                "raw_messages": 100,
                "normalized_rows": 1000,
                "depth_messages": 50,
                "trade_messages": 25,
                "book_ticker_messages": 25,
                "sequence_gap_count": 0,
                "crossed_book_count": 0,
                "invalid_event_count": 0,
                "replay_smoke_passed": True,
                "error": "",
            }
        ],
    }
    with MarketDataStore(tmp_path / "microstructure.sqlite") as store:
        assert store.record_microstructure_capture(payload) > 0
        latest = store.latest_microstructure_capture("btcusdt")
        assert latest is not None
        assert latest["capture_id"] == "capture-1"
        failed = dict(payload)
        failed["capture_id"] = "capture-2"
        failed["status"] = "fail"
        failed["completed_at_ms"] = 300
        assert store.record_microstructure_capture(failed) > 0
        assert store.latest_microstructure_capture("BTCUSDT")["capture_id"] == "capture-1"
        assert store.latest_microstructure_capture("BTCUSDT", require_passed=False)["capture_id"] == "capture-2"


def _catalog_capture_payload() -> dict[str, object]:
    return {
        "capture_id": "catalog-race",
        "provider": "binance",
        "market_type": "futures",
        "status": "pass",
        "started_at_ms": 100,
        "completed_at_ms": 200,
        "evidence": [
            {"symbol": "BTCUSDT", "raw_messages": 10, "replay_smoke_passed": True},
            {"symbol": "ETHUSDT", "raw_messages": 8, "replay_smoke_passed": True},
        ],
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("started_at_ms", 100.5),
        ("started_at_ms", -1),
        ("completed_at_ms", 99),
        ("completed_at_ms", 2**63),
        ("completed_at_ms", True),
        ("clock_sync", {"offset_ms": float("inf")}),
        ("evidence", [{"symbol": "BTCUSDT", "raw_messages": 0.5}]),
        ("evidence", [{"symbol": "BTCUSDT", "sequence_gap_count": -1}]),
        ("evidence", [{"symbol": "BTCUSDT", "invalid_event_count": True}]),
        ("evidence", [{"symbol": "BTCUSDT", "replay_smoke_passed": "false"}]),
        ("evidence", [{"symbol": "BTCUSDT"}, {"symbol": "btcusdt"}]),
        ("evidence", [{"symbol": ""}]),
        ("evidence", [None]),
        ("evidence", None),
        ("capture_id", ""),
        ("capture_id", None),
        ("capture_id", True),
        ("evidence", [{"symbol": None}]),
    ],
)
def test_catalog_capture_rejects_invalid_evidence_before_io(
    tmp_path: Path, field: str, value: object
) -> None:
    path = tmp_path / "catalog.sqlite"
    payload = _catalog_capture_payload()
    payload[field] = value
    store = MarketDataStore(path)
    try:
        with pytest.raises(ValueError):
            store.record_microstructure_capture(payload)
    finally:
        store.close()
    assert not path.exists()


@pytest.mark.parametrize("same_manifest", [True, False])
def test_catalog_capture_competing_writer_preserves_one_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_manifest: bool
) -> None:
    path = tmp_path / "catalog.sqlite"
    winner = _catalog_capture_payload()
    contender = _catalog_capture_payload()
    if not same_manifest:
        contender["status"] = "fail"
    with MarketDataStore(path) as first, MarketDataStore(path) as second:
        connection = first.connect()
        events = []

        class ContendedConnection:
            def __getattr__(self, name):
                return getattr(connection, name)

            def __enter__(self):
                connection.__enter__()
                return self

            def __exit__(self, *args):
                return connection.__exit__(*args)

            def execute(self, statement, parameters=()):
                if "INSERT INTO microstructure_captures" in statement and not events:
                    events.append("competing publication")
                    assert second.record_microstructure_capture(winner) == 3
                return connection.execute(statement, parameters)

        monkeypatch.setattr(first, "connect", lambda: ContendedConnection())
        if same_manifest:
            assert first.record_microstructure_capture(contender) == 0
        else:
            with pytest.raises(ValueError, match="capture_id is immutable"):
                first.record_microstructure_capture(contender)
        assert events == ["competing publication"]
        assert second.latest_microstructure_capture("BTCUSDT") == winner
        assert second.latest_microstructure_capture("ETHUSDT") == winner
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM microstructure_captures"
            ).fetchone()[0]
            == 1
        )
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM microstructure_capture_symbols"
            ).fetchone()[0]
            == 2
        )


def test_catalog_capture_exact_replay_preserves_original_manifest(
    tmp_path: Path,
) -> None:
    path = tmp_path / "catalog.sqlite"
    payload = _catalog_capture_payload()
    with MarketDataStore(path) as store:
        assert store.record_microstructure_capture(payload) == 3
        assert store.record_microstructure_capture(payload) == 0
        changed = dict(payload, status="fail")
        with pytest.raises(ValueError, match="capture_id is immutable"):
            store.record_microstructure_capture(changed)
        assert store.latest_microstructure_capture("BTCUSDT") == payload


@pytest.mark.parametrize(
    "damage",
    [
        "malformed",
        "scalar",
        "duplicate",
        "nonfinite",
        "manifest_replay",
        "manifest_symbols",
        "indexed_count",
        "indexed_header",
    ],
)
def test_catalog_read_preserves_latest_invalid_evidence_without_falling_back(
    tmp_path: Path, damage: str
) -> None:
    path = tmp_path / "catalog.sqlite"
    latest = _catalog_capture_payload()
    older = dict(latest, capture_id="older", completed_at_ms=150)
    capture_id = latest["capture_id"]
    with MarketDataStore(path) as store:
        assert store.record_microstructure_capture(older) == 3
        assert store.record_microstructure_capture(latest) == 3
        conn = store.connect()
        with conn:
            raw = json.dumps(latest, sort_keys=True, separators=(",", ":"))
            if damage == "malformed":
                raw = "{"
            elif damage == "scalar":
                raw = "[]"
            elif damage == "duplicate":
                raw = raw[:-1] + ',"capture_id":"catalog-race"}'
            elif damage == "nonfinite":
                raw = raw[:-1] + ',"clock_sync":{"offset_ms":Infinity}}'
            elif damage == "manifest_replay":
                changed = dict(
                    latest,
                    evidence=[{"symbol": "BTCUSDT", "replay_smoke_passed": False}],
                )
                raw = json.dumps(changed)
            elif damage == "manifest_symbols":
                raw = json.dumps(
                    dict(
                        latest,
                        evidence=[{"symbol": "SOLUSDT", "replay_smoke_passed": True}],
                    )
                )
            elif damage == "indexed_count":
                conn.execute(
                    "UPDATE microstructure_capture_symbols SET raw_messages=99 WHERE capture_id=? AND symbol='BTCUSDT'",
                    (capture_id,),
                )
            else:
                conn.execute(
                    "UPDATE microstructure_captures SET started_at_ms=101 WHERE capture_id=?",
                    (capture_id,),
                )
            conn.execute(
                "UPDATE microstructure_captures SET payload_json=? WHERE capture_id=?",
                (raw, capture_id),
            )
        before = conn.execute(
            "SELECT payload_json,started_at_ms FROM microstructure_captures WHERE capture_id=?",
            (capture_id,),
        ).fetchone()
        before_counts = conn.execute(
            "SELECT raw_messages FROM microstructure_capture_symbols WHERE capture_id=? ORDER BY symbol",
            (capture_id,),
        ).fetchall()

    with MarketDataStore(path, read_only=True) as store:
        assert store.latest_microstructure_capture("BTCUSDT") is None
        assert (
            store.latest_microstructure_capture("BTCUSDT", require_passed=False) is None
        )
        conn = store.connect()
        assert (
            conn.execute(
                "SELECT payload_json,started_at_ms FROM microstructure_captures WHERE capture_id=?",
                (capture_id,),
            ).fetchone()
            == before
        )
        assert (
            conn.execute(
                "SELECT raw_messages FROM microstructure_capture_symbols WHERE capture_id=? ORDER BY symbol",
                (capture_id,),
            ).fetchall()
            == before_counts
        )
        assert (
            conn.execute("SELECT COUNT(*) FROM microstructure_captures").fetchone()[0]
            == 2
        )


def test_market_data_store_reports_coverage_gaps(tmp_path) -> None:
    with MarketDataStore(tmp_path / "gaps.sqlite") as store:
        store.upsert_candles("BTCUSDC", "spot", "1m", [_candle(0), _candle(180_000)])
        quality = store.coverage_quality("BTCUSDC", "spot", "1m", 60_000)

    assert quality.expected_count == 4
    assert quality.gap_count == 2
    assert quality.coverage_ratio == 0.5


def test_market_data_store_latest_open_uses_a_bounded_series_lookup(
    tmp_path: Path,
) -> None:
    with MarketDataStore(tmp_path / "latest-open.sqlite") as store:
        store.upsert_candles("BTCUSDC", "spot", "1m", [_candle(0), _candle(60_000)])
        store.upsert_candles("BTCUSDC", "spot", "5m", [_candle(600_000)])
        store.upsert_candles("BTCUSDC", "futures", "1m", [_candle(700_000)])
        store.upsert_candles("ETHUSDC", "spot", "1m", [_candle(800_000)])
        queries: list[str] = []
        store.connect().set_trace_callback(queries.append)

        assert store.latest_open_time("btcusdc", "spot", "1m") == 60_000
        assert store.latest_open_time("BTCUSDC", "spot", "1s") is None

    assert len(queries) == 2
    assert all(
        "ORDER BY open_time DESC LIMIT 1" in " ".join(query.split())
        for query in queries
    )


def test_market_data_store_excludes_partial_cadence_steps_at_window_edges(
    tmp_path: Path,
) -> None:
    with MarketDataStore(tmp_path / "partial-edges.sqlite") as store:
        store.upsert_candles(
            "BTCUSDC", "spot", "1m", [_candle(120_000), _candle(180_000)]
        )
        quality = store.coverage_quality(
            "BTCUSDC", "spot", "1m", 60_000, start_ms=90_000, end_ms=210_000
        )

    assert quality.expected_count == 2
    assert quality.gap_count == 0
    assert quality.coverage_ratio == 1.0


def _utc_ms(year: int, month: int, day: int = 1) -> int:
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp() * 1000)


def test_market_data_store_counts_missing_utc_month_slots(tmp_path: Path) -> None:
    with MarketDataStore(tmp_path / "monthly.sqlite") as store:
        store.upsert_candles(
            "BTCUSDC",
            "spot",
            "1M",
            [_candle(_utc_ms(2023, 1)), _candle(_utc_ms(2023, 3))],
        )
        quality = store.coverage_quality("BTCUSDC", "spot", "1M", 2_592_000_000)

    assert quality.expected_count == 3
    assert quality.gap_count == 1
    assert quality.coverage_ratio == 2 / 3


def test_market_data_store_projects_open_window_on_utc_month_boundaries(
    tmp_path: Path,
) -> None:
    with MarketDataStore(tmp_path / "monthly-bounds.sqlite") as store:
        store.upsert_candles("BTCUSDC", "spot", "1M", [_candle(_utc_ms(2024, 3))])
        quality = store.coverage_quality(
            "BTCUSDC",
            "spot",
            "1M",
            2_592_000_000,
            start_ms=_utc_ms(2024, 2),
            end_ms=_utc_ms(2024, 3, 20),
        )
        empty_gap = store.coverage_quality(
            "BTCUSDC",
            "spot",
            "1M",
            2_592_000_000,
            start_ms=_utc_ms(2024, 2),
            end_ms=_utc_ms(2024, 2, 29),
        )
        empty_window = store.coverage_quality(
            "BTCUSDC",
            "spot",
            "1M",
            2_592_000_000,
            start_ms=_utc_ms(2024, 2, 2),
            end_ms=_utc_ms(2024, 2, 29),
        )

    assert quality.expected_count == 2
    assert quality.gap_count == 1
    assert quality.coverage_ratio == 0.5
    assert (empty_gap.expected_count, empty_gap.gap_count) == (1, 1)
    assert (empty_window.expected_count, empty_window.gap_count) == (0, 0)


def test_market_data_store_streams_timestamps_for_coverage_quality(tmp_path) -> None:
    with MarketDataStore(tmp_path / "streamed-gaps.sqlite") as store:
        store.upsert_candles(
            "BTCUSDC",
            "spot",
            "1m",
            [_candle(0), _candle(60_000), _candle(180_000)],
        )
        connection = store.connect()

        class StreamingCursor:
            def __init__(self, cursor) -> None:
                self.cursor = cursor

            def __iter__(self):
                return iter(self.cursor)

            def fetchall(self):
                raise AssertionError("coverage timestamps must be streamed")

        class StreamingConnection:
            def execute(self, query, params=()):
                cursor = connection.execute(query, params)
                if cursor.description and cursor.description[0][0] == "open_time":
                    return StreamingCursor(cursor)
                return cursor

            def close(self) -> None:
                connection.close()

        store._conn = StreamingConnection()  # type: ignore[assignment]
        quality = store.coverage_quality("BTCUSDC", "spot", "1m", 60_000)

    assert quality.expected_count == 4
    assert quality.gap_count == 1
    assert quality.coverage_ratio == 0.75


@pytest.mark.parametrize("write_before_read", [True, False])
def test_market_data_store_coverage_uses_one_snapshot(
    tmp_path: Path, write_before_read: bool
) -> None:
    path = tmp_path / "coverage-snapshot.sqlite"
    with MarketDataStore(path) as reader, MarketDataStore(path) as writer:
        reader.upsert_candles("BTCUSDC", "spot", "1m", [_candle(0), _candle(120_000)])
        connection = reader.connect()

        class InterposedConnection:
            inserted = False

            def execute(self, query, params=()):
                if "SELECT open_time" not in query or self.inserted:
                    return connection.execute(query, params)
                self.inserted = True
                if write_before_read:
                    writer.upsert_candles("BTCUSDC", "spot", "1m", [_candle(60_000)])
                    return connection.execute(query, params)
                cursor = connection.execute(query, params)
                writer.upsert_candles("BTCUSDC", "spot", "1m", [_candle(60_000)])
                return cursor

            def close(self) -> None:
                connection.close()

        reader._conn = InterposedConnection()  # type: ignore[assignment]
        current = reader.coverage_quality("BTCUSDC", "spot", "1m", 60_000)
        updated = reader.coverage_quality("BTCUSDC", "spot", "1m", 60_000)

    assert current.expected_count == 3
    assert current.coverage.count == (3 if write_before_read else 2)
    assert current.gap_count == (0 if write_before_read else 1)
    assert current.coverage_ratio == current.coverage.count / current.expected_count
    assert updated.coverage.count == 3
    assert updated.gap_count == 0
    assert updated.coverage_ratio == 1.0


@pytest.mark.parametrize(
    "fields",
    [
        {"agg_trade_id": 10.75},
        {"agg_trade_id": -1},
        {"first_trade_id": 100.25},
        {"trade_time_ms": 1_767_225_600_000.5},
        {"price": float("inf")},
        {"price": 1e200, "quantity": 1e200},
        {"best_match": "unknown"},
    ],
)
def test_market_data_store_rejects_an_invalid_aggregate_batch(
    tmp_path: Path, fields: dict[str, object]
) -> None:
    trade = AggTrade("BTCUSDC", "spot", 10, 100, 1, 100, 100, 1_767_225_600_000, False)
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        with pytest.raises(ValueError):
            store.upsert_agg_trades(
                "BTCUSDC",
                "spot",
                [replace(trade, agg_trade_id=9), replace(trade, **fields)],
            )
        assert store.fetch_agg_trades("BTCUSDC", "spot") == []


def test_market_data_store_decodes_aggregate_text_flags(tmp_path: Path) -> None:
    trade = AggTrade(
        "BTCUSDC",
        "spot",
        9_007_199_254_740_993,
        100,
        1,
        100,
        100,
        1_767_225_600_000,
        "false",
        "0",
    )
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        assert store.upsert_agg_trades("BTCUSDC", "spot", [trade]) == 1
        assert store.upsert_agg_trades("BTCUSDC", "spot", [trade]) == 0
        (retained,) = store.fetch_agg_trades("BTCUSDC", "spot")
        (bucket,) = store.fetch_agg_trade_buckets("BTCUSDC", "spot")
    assert retained.agg_trade_id == trade.agg_trade_id
    assert retained.is_buyer_maker is False
    assert retained.best_match is False
    assert bucket.buy_quantity == 1
    assert bucket.sell_quantity == 0


@pytest.mark.parametrize(
    ("price", "quantity", "diagnostic"),
    [(1.0, 1e308, "total_quantity"), (1e308, 1.0, "total_notional")],
)
def test_aggregate_bucket_rejects_unrepresentable_totals_without_mutating_tape(
    tmp_path: Path, price: float, quantity: float, diagnostic: str
) -> None:
    path = tmp_path / "market.sqlite"
    first = AggTrade("BTCUSDC", "spot", 1, price, quantity, 1, 1, 1001, False)
    second = replace(
        first, agg_trade_id=2, first_trade_id=2, last_trade_id=2, trade_time_ms=1002
    )
    third = AggTrade("BTCUSDC", "spot", 3, 100.0, 1.0, 3, 3, 2001, True)
    with MarketDataStore(path) as store:
        assert store.upsert_agg_trades("BTCUSDC", "spot", [first, second, third]) == 3

    with MarketDataStore(path, read_only=True) as store:
        with pytest.raises(
            ValueError, match=f"aggregate bucket 1000 has invalid {diagnostic}"
        ):
            store.fetch_agg_trade_buckets("BTCUSDC", "spot")
        assert store.fetch_agg_trades("BTCUSDC", "spot") == [first, second, third]
        (latest,) = store.fetch_agg_trade_buckets("BTCUSDC", "spot", limit=1)
        assert latest.open_time == 2000
        assert latest.total_notional == 100.0


def test_market_data_store_roundtrip_agg_trades_with_dedup_and_windowing(tmp_path) -> None:
    trades = [
        AggTrade("BTCUSDT", "futures", 100, 70_000.0, 0.25, 500, 502, 1_717_200_000_123, False),
        AggTrade("BTCUSDT", "futures", 101, 70_001.5, 0.10, 503, 503, 1_717_200_000_456, True, False),
        AggTrade("BTCUSDT", "futures", 102, 70_002.0, 0.20, 504, 506, 1_717_200_001_100, False),
    ]

    with MarketDataStore(tmp_path / "agg.sqlite") as store:
        assert store.upsert_agg_trades("btcusdt", "futures", []) == 0
        assert store.upsert_agg_trades("btcusdt", "futures", trades, ingested_at_ms=1) == 3
        assert store.upsert_agg_trades("btcusdt", "futures", trades, ingested_at_ms=2) == 0
        changed = [
            trades[0],
            AggTrade("BTCUSDT", "futures", 101, 70_005.0, 0.15, 503, 503, 1_717_200_000_456, True, False),
            trades[2],
        ]
        assert store.upsert_agg_trades("btcusdt", "futures", changed, ingested_at_ms=3) == 1

        fetched = store.fetch_agg_trades("BTCUSDT", "futures")
        buckets = store.fetch_agg_trade_buckets("BTCUSDT", "futures")
        latest_bucket = store.fetch_agg_trade_buckets("BTCUSDT", "futures", limit=1)
        latest = store.fetch_agg_trades("BTCUSDT", "futures", limit=1)
        window = store.fetch_agg_trades(
            "BTCUSDT",
            "futures",
            start_ms=1_717_200_000_200,
            end_ms=1_717_200_001_000,
        )
        coverage = store.agg_trade_coverage("btcusdt", "futures")

    assert [trade.agg_trade_id for trade in fetched] == [100, 101, 102]
    assert fetched[1].price == 70_005.0
    assert fetched[1].quantity == 0.15
    assert fetched[1].is_buyer_maker is True
    assert fetched[1].best_match is False
    assert latest[0].agg_trade_id == 102
    assert [bucket.open_time for bucket in buckets] == [1_717_200_000_000, 1_717_200_001_000]
    assert buckets[0].first_price == 70_000.0
    assert buckets[0].last_price == 70_005.0
    assert buckets[0].total_quantity == pytest.approx(0.40)
    assert buckets[0].buy_notional == pytest.approx(70_000.0 * 0.25)
    assert buckets[0].sell_notional == pytest.approx(70_005.0 * 0.15)
    assert buckets[0].aggregate_count == 2
    assert buckets[0].buyer_taker_count == 1
    assert buckets[0].seller_taker_count == 1
    assert buckets[0].max_trade_notional == pytest.approx(70_000.0 * 0.25)
    assert latest_bucket[0].open_time == 1_717_200_001_000
    assert [trade.agg_trade_id for trade in window] == [101]
    assert coverage.count == 3
    assert coverage.first_trade_time_ms == 1_717_200_000_123
    assert coverage.last_trade_time_ms == 1_717_200_001_100
    assert coverage.first_agg_trade_id == 100
    assert coverage.last_agg_trade_id == 102
    assert coverage.asdict()["symbol"] == "BTCUSDT"


class _SyncClient:
    def __init__(self, *, market_type: str = "spot", fail_snapshot: bool = False, bad_book: bool = False) -> None:
        self.market_type = market_type
        self.fail_snapshot = fail_snapshot
        self.bad_book = bad_book
        self.calls = 0
        self.last_request_info = {"path": "fake"}

    def get_klines(self, _symbol, _interval, *, limit, end_time=None):
        self.calls += 1
        if self.calls == 1:
            return [_candle(60_000), _candle(120_000)][:limit]
        return [_candle(0)][:limit]

    def get_ticker_24h(self, _symbol):
        if self.fail_snapshot:
            from simple_ai_trading.api import BinanceAPIError

            raise BinanceAPIError("ticker down")
        return {"closeTime": 120_000, "priceChangePercent": "1.5"}

    def get_book_ticker(self, _symbol):
        return "bad" if self.bad_book else {
            "time": 120_001,
            "bidPrice": "99",
            "bidQty": "2",
            "askPrice": "101",
            "askQty": "3",
        }

    def get_futures_premium_index(self, _symbol):
        return {"time": 120_002, "lastFundingRate": "0.0001"}

    def get_futures_open_interest(self, _symbol):
        return {"time": 120_003, "openInterest": "100"}

    def get_futures_funding_rate(self, _symbol, *, limit):
        assert limit == 100
        return [{"fundingTime": 120_004, "fundingRate": "0.0001"}]


def test_sync_market_data_paginates_and_stores_metrics(tmp_path) -> None:
    spot = _SyncClient()
    futures = _SyncClient(market_type="futures")
    result = sync_market_data(
        spot,  # type: ignore[arg-type]
        MarketDataSyncConfig(db_path=tmp_path / "m.sqlite", rows=3, batch_size=2, now_ms=999_999),
        futures_client=futures,  # type: ignore[arg-type]
    )
    assert result.status == "ok"
    assert result.candles_inserted == 3
    assert result.candles_added == 3
    assert result.sync_mode == "backfill"
    assert result.gap_count == 0
    assert result.coverage_ratio == 1.0
    assert result.kline_requests == 2
    assert result.kline_rows_received == 3
    assert result.snapshots_inserted == 5
    assert result.top_of_book_inserted == 1
    assert result.latest_spread_bps == 200.0
    assert result.latest_depth_notional == 501.0
    assert "candles_available=3" in render_sync_result(result)
    assert "top_of_book=1" in render_sync_result(result)
    assert "latest_spread_bps=200.0000 latest_depth_notional=501.00" in render_sync_result(result)
    assert "kline_requests=2 kline_rows=3" in render_sync_result(result)
    with MarketDataStore(tmp_path / "m.sqlite") as store:
        latest_book = store.latest_top_of_book("BTCUSDC", "spot")
        assert latest_book is not None
        assert latest_book.spread_bps == 200.0


@pytest.mark.parametrize("includes_new_candle", [False, True])
def test_incremental_sync_preserves_candles_before_the_requested_start(
    tmp_path, includes_new_candle: bool
) -> None:
    initial = [_candle(0), _candle(60_000), _candle(120_000)]
    fresh = _candle(180_000)
    revised_outside_page = _candle(120_000, close=110.0)
    negative_open = _candle(-1)
    db = tmp_path / "incremental-boundary.sqlite"
    with MarketDataStore(db) as store:
        store.upsert_candles("BTCUSDC", "spot", "1m", initial)

    class IncrementalClient(_SyncClient):
        def get_klines(self, _symbol, _interval, *, limit, start_time):
            assert limit == 3 and start_time == 180_000
            page = [revised_outside_page, negative_open]
            if includes_new_candle:
                page.append(fresh)
            return page

    result = sync_market_data(
        IncrementalClient(),
        MarketDataSyncConfig(
            db_path=db,
            interval="1m",
            rows=3,
            batch_size=3,
            now_ms=240_000,
            include_futures_metrics=False,
        ),
    )
    with MarketDataStore(db) as store:
        rows = store.fetch_candles("BTCUSDC", "spot", "1m")
    assert result.sync_mode == "incremental"
    assert result.kline_requests == 1
    if includes_new_candle:
        assert result.status == "ok"
        assert result.kline_rows_received == 3
        assert result.candles_inserted == result.candles_added == 1
        assert rows == initial + [fresh]
    else:
        assert result.status == "warn"
        assert result.kline_rows_received == 2
        assert result.candles_inserted == result.candles_added == 0
        assert result.errors == [
            "klines: page has no opens at or after the requested start time"
        ]
        assert rows == initial


def test_sync_market_data_full_history_ignores_recent_row_target(tmp_path) -> None:
    client = _SyncClient()

    result = sync_market_data(
        client,  # type: ignore[arg-type]
        MarketDataSyncConfig(
            db_path=tmp_path / "full.sqlite",
            rows=1,
            batch_size=2,
            full_history=True,
            include_futures_metrics=False,
            now_ms=999_999,
        ),
    )

    assert result.status == "ok"
    assert result.sync_mode == "full_history"
    assert result.candles_available == 3
    assert result.kline_requests == 2
    assert client.calls == 2


@pytest.mark.parametrize("nonprogress", [False, True])
def test_sync_backfill_only_counts_candles_inside_the_page_bound(
    tmp_path, nonprogress
) -> None:
    initial = [_candle(120_000), _candle(180_000)]
    older = [_candle(0), _candle(60_000)]
    overlap = _candle(120_000, close=110.0)
    if nonprogress:
        pages = [initial, [overlap, _candle(240_000)]]
    else:
        pages = [initial, [older[1], overlap], older[:1]]

    class OverlapClient(_SyncClient):
        requests: list[tuple[int, int | None]]

        def __init__(self) -> None:
            super().__init__()
            self.requests = []

        def get_klines(self, _symbol, _interval, *, limit, end_time=None):
            self.requests.append((limit, end_time))
            index = len(self.requests) - 1
            return pages[index] if index < len(pages) else []

    db = tmp_path / "overlap.sqlite"
    client = OverlapClient()
    result = sync_market_data(
        client,
        MarketDataSyncConfig(
            db_path=db,
            interval="1m",
            rows=4,
            batch_size=2,
            now_ms=999_999,
            full_history=nonprogress,
            include_futures_metrics=False,
        ),
    )

    expected_requests = [(2, None), (2, 119_999)]
    if nonprogress:
        assert result.status == "warn"
        assert any("requested end time" in error for error in result.errors)
    else:
        expected_requests.append((1, 59_999))
        assert result.status == "ok"
    assert client.requests == expected_requests
    expected_rows = initial if nonprogress else older + initial
    assert result.candles_available == len(expected_rows)
    assert result.kline_rows_received == sum(map(len, pages))
    with MarketDataStore(db) as store:
        assert store.fetch_candles("BTCUSDC", "spot", "1m") == expected_rows


@pytest.mark.parametrize("usable_clock", [False, True])
def test_sync_backfill_uses_only_valid_open_clocks(
    tmp_path, usable_clock: bool
) -> None:
    older, latest = _candle(60_000), _candle(120_000)
    negative_open = _candle(-1)
    forming = _candle(180_000, close_time=240_000)

    class MalformedPageClient(_SyncClient):
        requests: list[tuple[int, int | None]]

        def __init__(self) -> None:
            super().__init__()
            self.requests = []

        def get_klines(self, _symbol, _interval, *, limit, end_time=None):
            self.requests.append((limit, end_time))
            if end_time is None:
                if usable_clock:
                    return [negative_open, latest, forming]
                return [negative_open, _candle(-2), _candle(-3)]
            return [older]

    client = MalformedPageClient()
    db = tmp_path / "clock.sqlite"
    result = sync_market_data(
        client,
        MarketDataSyncConfig(
            db_path=db,
            interval="1m",
            rows=2,
            batch_size=3,
            now_ms=180_000,
            include_futures_metrics=False,
        ),
    )
    with MarketDataStore(db) as store:
        rows = store.fetch_candles("BTCUSDC", "spot", "1m")
    if usable_clock:
        assert result.status == "ok"
        assert client.requests == [(3, None), (1, 119_999)]
        assert result.kline_rows_received == 4
        assert rows == [older, latest]
    else:
        assert result.status == "fail"
        assert client.requests == [(3, None)]
        assert result.kline_rows_received == 3
        assert not rows
        assert result.errors == ["klines: latest page has no usable candle opens"]


def test_sync_market_data_incremental_mode_skips_duplicate_candle_writes(tmp_path) -> None:
    class IncrementalClient(_SyncClient):
        def __init__(self, *, fail_incremental: bool = False) -> None:
            super().__init__()
            self.fail_incremental = fail_incremental
            self.requests: list[dict[str, int | None]] = []

        def get_klines(self, _symbol, _interval, *, limit, end_time=None, start_time=None):
            self.requests.append({"limit": limit, "end_time": end_time, "start_time": start_time})
            if start_time is not None:
                if self.fail_incremental:
                    from simple_ai_trading.api import BinanceAPIError

                    raise BinanceAPIError("incremental down")
                assert start_time == 180_000
                return []
            return [_candle(0), _candle(60_000), _candle(120_000)][:limit]

    client = IncrementalClient()
    config = MarketDataSyncConfig(
        db_path=tmp_path / "incremental.sqlite",
        interval="1m",
        rows=3,
        batch_size=3,
        include_futures_metrics=False,
        now_ms=999_999,
    )
    first = sync_market_data(client, config)  # type: ignore[arg-type]
    second = sync_market_data(client, config)  # type: ignore[arg-type]

    assert first.sync_mode == "backfill"
    assert first.candles_inserted == 3
    assert first.candles_added == 3
    assert second.status == "ok"
    assert second.sync_mode == "incremental"
    assert second.candles_inserted == 0
    assert second.candles_added == 0
    assert second.coverage_ratio == 1.0
    assert second.kline_requests == 1
    assert second.kline_rows_received == 0
    assert client.requests[-1] == {"limit": 3, "end_time": None, "start_time": 180_000}
    rendered = render_sync_result(second)
    assert "mode=incremental" in rendered
    assert "candles_added=0" in rendered
    assert "coverage_ratio=1.0000 gap_count=0" in rendered

    failing_client = IncrementalClient(fail_incremental=True)
    failing_config = MarketDataSyncConfig(
        db_path=tmp_path / "incremental-error.sqlite",
        interval="1m",
        rows=3,
        batch_size=3,
        include_futures_metrics=False,
    )
    assert sync_market_data(failing_client, failing_config).status == "ok"  # type: ignore[arg-type]
    warned = sync_market_data(failing_client, failing_config)  # type: ignore[arg-type]
    assert warned.status == "warn"
    assert warned.kline_requests == 1
    assert warned.kline_rows_received == 0
    assert any("incremental down" in error for error in warned.errors)


def test_sync_market_data_backfill_counts_closed_rows_not_open_latest_page(tmp_path) -> None:
    class LatestOpenClient(_SyncClient):
        def __init__(self) -> None:
            super().__init__()
            self.requests: list[dict[str, int | None]] = []

        def get_klines(self, _symbol, _interval, *, limit, end_time=None, start_time=None):
            self.requests.append({"limit": limit, "end_time": end_time, "start_time": start_time})
            if end_time is None:
                assert limit == 2
                return [
                    _candle(60_000, close_time=119_000),
                    _candle(120_000, close_time=999_999),
                ]
            assert limit == 1
            return [_candle(0, close_time=59_000)]

    client = LatestOpenClient()
    result = sync_market_data(
        client,  # type: ignore[arg-type]
        MarketDataSyncConfig(
            db_path=tmp_path / "latest-open.sqlite",
            interval="1m",
            rows=2,
            batch_size=2,
            include_futures_metrics=False,
            now_ms=120_000,
        ),
    )

    assert result.candles_inserted == 2
    assert result.candles_available == 2
    assert result.kline_requests == 2
    assert result.kline_rows_received == 3
    assert client.requests == [
        {"limit": 2, "end_time": None, "start_time": None},
        {"limit": 1, "end_time": 59_999, "start_time": None},
    ]


@pytest.mark.parametrize(
    ("retained_month", "next_month"),
    [
        ((2023, 2), (2023, 3)),
        ((2024, 2), (2024, 3)),
        ((2023, 12), (2024, 1)),
        ((2024, 1), (2024, 2)),
    ],
)
def test_sync_monthly_incremental_requests_the_next_utc_open(
    tmp_path, retained_month, next_month
) -> None:
    new_open_ms = _utc_ms(*next_month)
    year, month = next_month
    new_close_ms = _utc_ms(year + (month == 12), month % 12 + 1) - 1
    original = _candle(_utc_ms(*retained_month), close_time=new_open_ms - 1)
    next_candle = _candle(new_open_ms, close_time=new_close_ms)
    db = tmp_path / "monthly.sqlite"
    with MarketDataStore(db) as store:
        store.upsert_candles("BTCUSDC", "spot", "1M", [original])

    class MonthlyClient(_SyncClient):
        start_time: int | None = None

        def get_klines(self, _symbol, _interval, *, limit, start_time=None):
            self.start_time = start_time
            return [next_candle] if start_time <= new_open_ms else []

    client = MonthlyClient()
    result = sync_market_data(
        client,
        MarketDataSyncConfig(
            db_path=db,
            interval="1M",
            rows=1,
            now_ms=new_close_ms,
            include_futures_metrics=False,
        ),
    )

    assert result.sync_mode == "incremental"
    assert client.start_time == new_open_ms
    assert result.candles_added == 1
    assert result.gap_count == 0
    assert result.coverage_ratio == 1.0
    with MarketDataStore(db) as store:
        assert store.fetch_candles("BTCUSDC", "spot", "1M") == [original, next_candle]


def test_sync_market_data_reports_snapshot_warnings_and_failures(tmp_path) -> None:
    warn = sync_market_data(
        _SyncClient(fail_snapshot=True, bad_book=True),  # type: ignore[arg-type]
        MarketDataSyncConfig(db_path=tmp_path / "warn.sqlite", rows=1, include_futures_metrics=False),
    )
    assert warn.status == "warn"
    assert any("ticker_24h" in error for error in warn.errors)
    assert any("book_ticker" in error for error in warn.errors)

    class MissingQtyClient(_SyncClient):
        def get_book_ticker(self, _symbol):
            return {"time": 120_001, "bidPrice": "99", "askPrice": "101", "askQty": "1"}

    top_warn = sync_market_data(
        MissingQtyClient(),  # type: ignore[arg-type]
        MarketDataSyncConfig(db_path=tmp_path / "top-warn.sqlite", rows=1, include_futures_metrics=False),
    )
    assert top_warn.status == "warn"
    assert top_warn.snapshots_inserted == 2
    assert top_warn.top_of_book_inserted == 0
    assert any("top_of_book" in error for error in top_warn.errors)

    fail = sync_market_data(
        _SyncClient(),  # type: ignore[arg-type]
        MarketDataSyncConfig(db_path=tmp_path / "fail.sqlite", rows=0, include_futures_metrics=True),
    )
    assert fail.status == "fail"
    assert any("futures client unavailable" in error for error in fail.errors)
    rendered = render_sync_result(fail)
    assert "latest_open_time" not in rendered
    assert "warning:" in rendered


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (9_007_199_254_740_993, 9_007_199_254_740_993),
        ("9.0", 9),
        ("2.5", 17),
        (True, 17),
        (float("inf"), 17),
        (2**63, 17),
        (-1, 17),
    ],
)
def test_snapshot_time_preserves_exact_values_and_falls_back_on_invalid_inputs(
    value: object, expected: int
) -> None:
    assert _snapshot_time({"time": value, "closeTime": 500}, 17) == expected


def test_sync_market_data_validates_symbol_interval_and_snapshot_time(tmp_path) -> None:
    assert _snapshot_time([{"x": 1}], 7) == 7
    assert _snapshot_time({"time": "bad"}, 8) == 8
    assert _snapshot_time({"fundingTime": "9"}, None) == 9
    assert _snapshot_time({"nothing": "9"}, 10) == 10
    result = sync_market_data(
        _SyncClient(),  # type: ignore[arg-type]
        MarketDataSyncConfig(symbol="ETHUSDC", db_path=tmp_path / "eth.sqlite", include_futures_metrics=False),
    )
    assert result.symbol == "ETHUSDC"
    with pytest.raises(ValueError, match="not supported"):
        sync_market_data(
            _SyncClient(),  # type: ignore[arg-type]
            MarketDataSyncConfig(interval="1s", market_type="futures", db_path=tmp_path / "x.sqlite"),
        )


def test_sync_market_data_handles_kline_error_empty_and_short_page(tmp_path) -> None:
    from simple_ai_trading.api import BinanceAPIError

    class ErrorClient(_SyncClient):
        def get_klines(self, *_args, **_kwargs):
            raise BinanceAPIError("rate limited")

    errored = sync_market_data(
        ErrorClient(),  # type: ignore[arg-type]
        MarketDataSyncConfig(db_path=tmp_path / "error.sqlite", rows=2, include_futures_metrics=False),
    )
    assert errored.status == "fail"
    assert errored.kline_requests == 1
    assert errored.kline_rows_received == 0
    assert any("klines" in error for error in errored.errors)

    class EmptyClient(_SyncClient):
        def get_klines(self, *_args, **_kwargs):
            return []

    empty = sync_market_data(
        EmptyClient(),  # type: ignore[arg-type]
        MarketDataSyncConfig(db_path=tmp_path / "empty.sqlite", rows=2, include_futures_metrics=False),
    )
    assert empty.candles_inserted == 0
    assert empty.kline_requests == 1
    assert empty.kline_rows_received == 0

    class ShortClient(_SyncClient):
        def get_klines(self, _symbol, _interval, *, limit, end_time=None):
            assert limit == 3
            return [_candle(0)]

    short = sync_market_data(
        ShortClient(),  # type: ignore[arg-type]
        MarketDataSyncConfig(db_path=tmp_path / "short.sqlite", rows=3, batch_size=3, include_futures_metrics=False),
    )
    assert short.candles_inserted == 1
    assert short.kline_requests == 1
    assert short.kline_rows_received == 1


@pytest.mark.parametrize(
    "bad_row",
    [
        "null",
        '{"open_time":60000,"close_time":119999,"open":100,"high":101,"low":99,"close":100}',
        '{"open_time":60000,"close_time":119999,"open":100,"high":101,"low":99,"close":100,"volume":NaN}',
        '{"open_time":60000,"open_time":60001,"close_time":119999,"open":100,"high":101,"low":99,"close":100,"volume":1}',
        '{"open_time":60000,"close_time":119999,"open":100,"high":90,"low":99,"close":100,"volume":1}',
    ],
)
def test_strict_candle_json_keeps_input_and_rejects_dropped_rows(
    tmp_path: Path, bad_row: str
) -> None:
    from simple_ai_trading.market_data import load_candle_json

    path = tmp_path / "candles.json"
    good = '{"open_time":0,"close_time":59999,"open":100,"high":101,"low":99,"close":100,"volume":1}'
    body = f"[{good},{bad_row}]".encode("utf-8")
    path.write_bytes(body)
    assert len(load_candle_json(path, require_volume=True)) == 1
    with pytest.raises(ValueError, match="1 of 2 records"):
        load_candle_json(path, require_volume=True, reject_invalid_rows=True)
    assert path.read_bytes() == body
    path.write_text(f"[{good}]", encoding="utf-8")
    assert (
        len(load_candle_json(path, require_volume=True, reject_invalid_rows=True)) == 1
    )
