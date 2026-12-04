from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import pytest

from simple_ai_trading.api import Candle
from simple_ai_trading.market_store import MarketDataStore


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
    ],
)
def test_market_data_store_rejects_non_finite_or_non_positive_top_of_book_values(
    tmp_path: Path,
    key: str,
    value: float,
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
