from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from simple_ai_trading import binance_archive
from simple_ai_trading.api import Candle
from simple_ai_trading.binance_archive import (
    archive_directory_url,
    archive_file_url,
    archive_listing_items_by_url,
    archive_listing_url,
    archive_period_in_range,
    archive_url_period,
    filter_archive_urls_by_period,
    ingest_archive_url,
    list_archive_items,
    list_archive_urls,
    validate_archive_period_window,
)
from simple_ai_trading.market_store import MarketDataStore
from simple_ai_trading.optimization_evidence import market_data_health_for_symbol


def test_archive_metadata_exports_preserve_the_existing_contract() -> None:
    from simple_ai_trading import binance_archive_metadata as metadata

    for name in (
        "archive_directory_url",
        "archive_file_url",
        "archive_period_bounds_ms",
        "archive_period_in_range",
        "archive_url_matches_scope",
        "archive_url_period",
        "filter_archive_urls_by_period",
        "validate_archive_period_window",
    ):
        assert getattr(binance_archive, name) is getattr(metadata, name)
    assert metadata.archive_period_bounds_ms("2024-02") == (
        1706745600000,
        1709251199999,
    )


@pytest.mark.parametrize(
    ("overrides", "diagnostic"),
    [
        ({"market_type": "other"}, "market_type must"),
        ({"data_type": "other"}, "data_type must"),
        ({"cadence": "weekly"}, "cadence must"),
    ],
)
def test_archive_metadata_rejects_unknown_series_options(
    overrides: dict[str, str], diagnostic: str
) -> None:
    from simple_ai_trading import binance_archive_metadata as metadata

    with pytest.raises(ValueError, match=diagnostic):
        metadata.archive_directory_url(symbol="BTCUSDT", interval="1m", **overrides)


def test_archive_metadata_retains_unbounded_and_invalid_period_contracts() -> None:
    from simple_ai_trading import binance_archive_metadata as metadata

    assert not metadata.archive_period_in_range("2023-02-29")
    with pytest.raises(ValueError, match="start_period"):
        metadata.archive_period_in_range("2024-02", start_period="invalid")
    with pytest.raises(ValueError, match="end_period"):
        metadata.archive_period_in_range("2024-02", end_period="invalid")
    with pytest.raises(ValueError, match="end_period"):
        metadata.validate_archive_period_window(end_period="invalid")
    urls = ["one", "two"]
    result = metadata.filter_archive_urls_by_period(urls)
    assert result == urls and result is not urls


@pytest.mark.parametrize("mode", ["repeated", "missing"])
def test_archive_listing_rejects_incomplete_pagination(mode: str) -> None:
    calls = []

    def loader(url):
        calls.append(url)
        assert len(calls) <= 2, "listing repeated the same cursor"
        if mode == "missing":
            return (
                "<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>"
            )
        return "<ListBucketResult><IsTruncated>true</IsTruncated><NextMarker>same</NextMarker></ListBucketResult>"

    with pytest.raises(
        ValueError, match="truncated archive listing|pagination did not advance"
    ):
        list_archive_items(symbol="BTCUSDC", interval="1m", html_loader=loader)
    assert len(calls) == (1 if mode == "missing" else 2)


def test_archive_listing_snapshot_can_avoid_compatibility_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(binance_archive, "_ARCHIVE_LISTING_ITEM_CACHE", {})
    listing = """<ListBucketResult><IsTruncated>false</IsTruncated><Contents>
<Key>data/spot/monthly/klines/BTCUSDC/1m/BTCUSDC-1m-2026-01.zip</Key><Size>12</Size>
</Contents></ListBucketResult>"""
    items = list_archive_items(
        symbol="BTCUSDC",
        interval="1m",
        html_loader=lambda _: listing,
        remember_items=False,
    )
    assert len(items) == 1 and items[0].size_bytes == 12
    assert archive_listing_items_by_url([items[0].url]) == {}
    retained = list_archive_items(
        symbol="BTCUSDC", interval="1m", html_loader=lambda _: listing
    )
    assert archive_listing_items_by_url([items[0].url]) == {items[0].url: retained[0]}


def test_archive_download_reports_bounded_progress(monkeypatch) -> None:
    payload = b"verified archive bytes"

    class _Response:
        headers = {"Content-Length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _size: int) -> bytes:
            if getattr(self, "_read", False):
                return b""
            self._read = True
            return payload

    monkeypatch.setattr(binance_archive, "urlopen", lambda *_args, **_kwargs: _Response())
    events: list[tuple[str, dict[str, object]]] = []
    path, downloaded, digest = binance_archive._download_to_temp(
        "https://data.binance.vision/archive.zip",
        timeout=10,
        progress=lambda phase, item: events.append((phase, dict(item))),
    )
    try:
        assert downloaded == len(payload)
        assert digest == hashlib.sha256(payload).hexdigest()
        assert [phase for phase, _item in events] == [
            "download_started",
            "download_complete",
        ]
        assert events[-1][1]["content_length_bytes"] == len(payload)
    finally:
        path.unlink()


def test_archive_batch_progress_includes_file_identity(tmp_path, monkeypatch) -> None:
    def fake_ingest(_store, **kwargs):
        kwargs["progress"](
            "archive_complete",
            {
                "symbol": kwargs["symbol"],
                "period": kwargs["period"],
                "url": kwargs["url"],
            },
        )
        return binance_archive.ArchiveIngestResult(
            url=kwargs["url"],
            symbol=kwargs["symbol"],
            market_type=kwargs["market_type"],
            interval=kwargs["interval"],
            data_type=kwargs["data_type"],
            period=kwargs["period"],
            status="complete",
            rows_inserted=1,
            rows_read=1,
            bytes_downloaded=1,
            sha256="a" * 64,
        )

    monkeypatch.setattr(binance_archive, "ingest_archive_url", fake_ingest)
    events: list[dict[str, object]] = []
    urls = [
        "https://data.binance.vision/data/futures/um/monthly/aggTrades/"
        f"BTCUSDT/BTCUSDT-aggTrades-2024-0{month}.zip"
        for month in (1, 2)
    ]
    results = binance_archive.ingest_archive_urls(
        db_path=tmp_path / "market.sqlite",
        symbol="BTCUSDT",
        interval="1s",
        urls=urls,
        market_type="futures",
        data_type="aggTrades",
        progress=lambda _phase, item: events.append(dict(item)),
    )
    assert len(results) == 2
    assert [item["file_index"] for item in events] == [1, 2]
    assert all(item["file_count"] == 2 for item in events)
    assert [item["period"] for item in events] == ["2024-01", "2024-02"]


def test_archive_period_bounds_include_the_last_utc_millisecond() -> None:
    assert binance_archive.archive_period_bounds_ms("2024-02") == (
        1_706_745_600_000,
        1_709_251_199_999,
    )
    assert binance_archive.archive_period_bounds_ms("2024-02-29") == (
        1_709_164_800_000,
        1_709_251_199_999,
    )
    assert binance_archive.archive_period_bounds_ms("2023-02-29") is None


def test_archive_url_builders_and_listing_parser() -> None:
    assert archive_directory_url(symbol="btcusdc", interval="1s") == (
        "https://data.binance.vision/data/spot/monthly/klines/BTCUSDC/1s/"
    )
    assert archive_file_url(symbol="btcusdc", interval="1s", period="2026-01") == (
        "https://data.binance.vision/data/spot/monthly/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01.zip"
    )
    assert archive_listing_url(symbol="btcusdc", interval="1s") == (
        "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=%2F&prefix=data%2Fspot%2Fmonthly%2Fklines%2FBTCUSDC%2F1s%2F"
    )
    assert archive_directory_url(
        symbol="btcusdt",
        interval="1s",
        market_type="futures",
        cadence="daily",
        data_type="aggTrades",
    ) == "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/"
    assert archive_file_url(
        symbol="btcusdt",
        interval="1s",
        period="2024-06-01",
        market_type="futures",
        cadence="daily",
        data_type="aggTrades",
    ) == "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-06-01.zip"
    assert archive_listing_url(
        symbol="btcusdt",
        interval="1s",
        market_type="futures",
        cadence="daily",
        data_type="aggTrades",
    ) == (
        "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=%2F&prefix=data%2Ffutures%2Fum%2Fdaily%2FaggTrades%2FBTCUSDT%2F"
    )
    html = """<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>false</IsTruncated>
      <Contents><Key>data/spot/monthly/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01.zip</Key><LastModified>2026-02-01T00:00:00.000Z</LastModified><ETag>&quot;aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa&quot;</ETag><Size>12345</Size></Contents>
      <Contents><Key>data/spot/monthly/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01.zip.CHECKSUM</Key><LastModified>2026-02-01T00:00:01.000Z</LastModified><ETag>&quot;bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb&quot;</ETag><Size>100</Size></Contents>
    </ListBucketResult>"""
    seen_listing_urls: list[str] = []
    assert list_archive_urls(symbol="BTCUSDC", interval="1s", html_loader=lambda url: seen_listing_urls.append(url) or html) == [
        "https://data.binance.vision/data/spot/monthly/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01.zip"
    ]
    item = list_archive_items(symbol="BTCUSDC", interval="1s", html_loader=lambda _url: html)[0]
    assert item.period == "2026-01"
    assert item.size_bytes == 12345
    assert item.last_modified == "2026-02-01T00:00:00.000Z"
    assert item.etag == "a" * 32
    assert item.checksum_size_bytes == 100
    assert item.checksum_last_modified == "2026-02-01T00:00:01.000Z"
    assert item.checksum_etag == "b" * 32
    assert archive_listing_items_by_url([item.url])[item.url].size_bytes == 12345
    assert seen_listing_urls == [
        "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=%2F&prefix=data%2Fspot%2Fmonthly%2Fklines%2FBTCUSDC%2F1s%2F"
    ]


def test_archive_listing_pairs_checksum_across_pagination_boundary() -> None:
    archive_key = (
        "data/futures/um/daily/trades/BTCUSDT/"
        "BTCUSDT-trades-2026-07-09.zip"
    )
    first_page = f"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>true</IsTruncated><NextMarker>{archive_key}</NextMarker>
      <Contents><Key>{archive_key}</Key><LastModified>2026-07-10T01:00:00.000Z</LastModified><ETag>&quot;aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa&quot;</ETag><Size>12345</Size></Contents>
    </ListBucketResult>"""
    second_page = f"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>false</IsTruncated>
      <Contents><Key>{archive_key}.CHECKSUM</Key><LastModified>2026-07-10T01:00:01.000Z</LastModified><ETag>&quot;bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb&quot;</ETag><Size>100</Size></Contents>
    </ListBucketResult>"""

    item = list_archive_items(
        symbol="BTCUSDT",
        interval="tick",
        market_type="futures",
        cadence="daily",
        data_type="trades",
        html_loader=lambda url: second_page if "marker=" in url else first_page,
    )[0]

    assert item.size_bytes == 12345
    assert item.etag == "a" * 32
    assert item.checksum_size_bytes == 100
    assert item.checksum_etag == "b" * 32


def test_archive_listing_rejects_unrelated_and_malformed_zip_objects() -> None:
    prefix = "data/futures/um/monthly/aggTrades/BTCUSDT/"
    expected_key = f"{prefix}BTCUSDT-aggTrades-2026-06.zip"
    html = f"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>false</IsTruncated>
      <Contents><Key>{expected_key}</Key><Size>10</Size></Contents>
      <Contents><Key>{prefix}BTCUSDT-aggTrades-2026-99.zip</Key><Size>20</Size></Contents>
      <Contents><Key>{prefix}part-00000-unrelated.zip</Key><Size>30</Size></Contents>
      <Contents><Key>{prefix}ETHUSDT-aggTrades-2026-06.zip</Key><Size>40</Size></Contents>
    </ListBucketResult>"""

    items = list_archive_items(
        symbol="BTCUSDT",
        interval="1s",
        market_type="futures",
        cadence="monthly",
        data_type="aggTrades",
        html_loader=lambda _url: html,
    )

    assert [(item.key, item.period, item.size_bytes) for item in items] == [
        (expected_key, "2026-06", 10)
    ]


def test_archive_period_filtering_supports_daily_and_monthly_windows() -> None:
    urls = [
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-05-31.zip",
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-06-01.zip",
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-06-02.zip",
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-07-01.zip",
        "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1s/BTCUSDT-1s-2024-06.zip",
    ]

    assert archive_url_period(urls[1]) == "2024-06-01"
    assert archive_url_period(urls[-1]) == "2024-06"
    assert archive_period_in_range("2024-06-01", start_period="2024-06", end_period="2024-06")
    assert archive_period_in_range("2024-06", start_period="2024-06-15", end_period="2024-06-15")
    assert filter_archive_urls_by_period(urls, start_period="2024-06-01", end_period="2024-06-30") == [
        urls[1],
        urls[2],
        urls[4],
    ]


def test_archive_period_window_validation_rejects_bad_bounds() -> None:
    validate_archive_period_window(start_period="2024-06", end_period="2024-06-30")

    try:
        validate_archive_period_window(start_period="2024/06", end_period=None)
    except ValueError as exc:
        assert "start_period" in str(exc)
    else:  # pragma: no cover - defensive
        raise AssertionError("invalid start period should fail")

    for invalid_period in ("2024-13", "2024-02-30"):
        try:
            validate_archive_period_window(
                start_period=invalid_period,
                end_period=None,
            )
        except ValueError as exc:
            assert "start_period" in str(exc)
        else:  # pragma: no cover - defensive
            raise AssertionError("invalid calendar period should fail")

    try:
        validate_archive_period_window(start_period="2024-07-01", end_period="2024-06-30")
    except ValueError as exc:
        assert "earlier than or equal" in str(exc)
    else:  # pragma: no cover - defensive
        raise AssertionError("reversed period window should fail")


def test_ingest_archive_url_streams_zip_into_market_store(tmp_path, monkeypatch) -> None:
    zip_path = tmp_path / "BTCUSDC-1s-2026-01-01.zip"
    micro_open = 1_767_225_600_000_000
    micro_close = micro_open + 999_000
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "BTCUSDC-1s-2026-01-01.csv",
            "\n".join(
                [
                    "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore",
                    f"{micro_open},100,101,99,100.5,1,{micro_close},100.5,4,0.5,50,0",
                    f"{micro_open + 1_000_000},101,102,100,101.5,2,{micro_close + 1_000_000},203,5,1,101,0",
                ]
            ),
        )

    def fake_download(_url: str, *, timeout: int, chunk_size: int = 1024 * 1024):
        return zip_path, zip_path.stat().st_size, "sha"

    monkeypatch.setattr(binance_archive, "_download_to_temp", fake_download)
    monkeypatch.setattr(binance_archive, "_fetch_archive_checksum", lambda _url, *, timeout: None)

    with MarketDataStore(tmp_path / "market.sqlite") as store:
        result = ingest_archive_url(
            store,
            url="https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip",
            symbol="btcusdc",
            interval="1s",
            market_type="spot",
            period="2026-01-01",
        )
        candles = store.fetch_candles("BTCUSDC", "spot", "1s")
        archive_rows = store.archive_files(symbol="BTCUSDC", status="complete")

    assert result.status == "complete"
    assert result.rows_read == 2
    assert len(candles) == 2
    assert candles[0].open_time == micro_open // 1000
    assert candles[0].trade_count == 4
    assert archive_rows[0].sha256 == "sha"
    assert archive_rows[0].checksum_status == "unavailable"


@pytest.mark.parametrize(
    ("price", "quantity"),
    [(1.0, 1e308), (1e308, 1.0)],
)
def test_archive_aggregate_overflow_fails_receipt_instead_of_dropping_candle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, price: float, quantity: float
) -> None:
    member = "BTCUSDT-aggTrades-2024-06-01.csv"
    url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/{member[:-4]}.zip"
    fixture = tmp_path / "fixture.zip"
    opened = 1_717_200_000_000
    with zipfile.ZipFile(fixture, "w") as archive:
        archive.writestr(
            member,
            "\n".join(
                [
                    f"1,100,1,1,1,{opened + 1},false",
                    f"2,{price},{quantity},2,2,{opened + 1001},false",
                    f"3,{price},{quantity},3,3,{opened + 1002},false",
                    f"4,101,1,4,4,{opened + 2001},true",
                ]
            ),
        )
    raw = fixture.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda *_a, **_k: (fixture, len(raw), digest),
    )
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda *_a, **_k: digest
    )
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        result = ingest_archive_url(
            store,
            url=url,
            symbol="BTCUSDT",
            interval="1s",
            market_type="futures",
            data_type="aggTrades",
            period="2024-06-01",
            require_checksum=True,
            fill_period_edges=False,
            chunk_size=1,
        )
        (receipt,) = store.archive_files(url=url)
        candles = store.fetch_candles("BTCUSDT", "futures", "1s")
        raw_trades = store.fetch_agg_trades("BTCUSDT", "futures")
    assert result.status == receipt.status == "error"
    assert result.checksum_status == receipt.checksum_status == "verified"
    assert f"aggregate candle at {opened + 1000} has invalid totals" in result.error
    assert result.rows_read == result.rows_inserted == receipt.rows_validated == 1
    assert [row.open_time for row in candles] == [opened]
    assert [trade.agg_trade_id for trade in raw_trades] == [1, 2, 3, 4]


def test_aggregate_candle_rejects_unrepresentable_constituent_trade_count() -> None:
    from simple_ai_trading.market_store import AggTrade

    trade = AggTrade("BTCUSDT", "futures", 1, 100, 1, 0, 2**63 - 1, 1001, False)
    with pytest.raises(ValueError, match="aggregate candle at 1000 has invalid totals"):
        list(binance_archive._iter_agg_trade_candles([trade]))


def test_ingest_agg_trades_archive_aggregates_real_trades_to_one_second_candles(tmp_path, monkeypatch) -> None:
    zip_path = tmp_path / "BTCUSDT-aggTrades-2024-06-01.zip"
    base_ts = 1_717_200_000_123
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "BTCUSDT-aggTrades-2024-06-01.csv",
            "\n".join(
                [
                    "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker",
                    f"1,100,0.5,10,12,{base_ts},false",
                    f"2,101,0.25,13,13,{base_ts + 333},true",
                    f"3,99,0.1,14,16,{base_ts + 3000},false",
                ]
            ),
        )

    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda *_args, **_kwargs: (zip_path, zip_path.stat().st_size, "sha"),
    )
    monkeypatch.setattr(binance_archive, "_fetch_archive_checksum", lambda _url, *, timeout: None)

    with MarketDataStore(tmp_path / "market.sqlite") as store:
        result = ingest_archive_url(
            store,
            url="https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-06-01.zip",
            symbol="btcusdt",
            interval="1s",
            market_type="futures",
            data_type="aggTrades",
            period="2024-06-01",
            fill_period_edges=False,
        )
        candles = store.fetch_candles("BTCUSDT", "futures", "1s")
        raw_trades = store.fetch_agg_trades("BTCUSDT", "futures")
        raw_coverage = store.agg_trade_coverage("BTCUSDT", "futures")
        sources = [
            row["source"]
            for row in store.connect().execute("SELECT DISTINCT source FROM candles ORDER BY source").fetchall()
        ]
        raw_sources = [
            row["source"]
            for row in store.connect().execute("SELECT DISTINCT source FROM agg_trades ORDER BY source").fetchall()
        ]

    assert result.status == "complete"
    assert result.data_type == "aggTrades"
    assert result.rows_read == 4
    assert len(candles) == 4
    assert [trade.agg_trade_id for trade in raw_trades] == [1, 2, 3]
    assert [trade.trade_time_ms for trade in raw_trades] == [base_ts, base_ts + 333, base_ts + 3000]
    assert raw_trades[0].price == 100.0
    assert raw_trades[0].quantity == 0.5
    assert raw_trades[0].first_trade_id == 10
    assert raw_trades[0].last_trade_id == 12
    assert raw_trades[0].is_buyer_maker is False
    assert raw_trades[0].best_match is True
    assert raw_trades[1].is_buyer_maker is True
    assert raw_coverage.count == 3
    assert raw_coverage.first_agg_trade_id == 1
    assert raw_coverage.last_agg_trade_id == 3
    assert candles[0].open == 100.0
    assert candles[0].high == 101.0
    assert candles[0].low == 100.0
    assert candles[0].close == 101.0
    assert candles[0].volume == 0.75
    assert candles[0].quote_volume == 75.25
    assert candles[0].trade_count == 4
    assert candles[0].taker_buy_base_volume == 0.5
    assert candles[1].open == 101.0
    assert candles[1].volume == 0.0
    assert candles[1].trade_count == 0
    assert candles[2].open == 101.0
    assert candles[2].volume == 0.0
    assert candles[2].trade_count == 0
    assert candles[3].open == 99.0
    assert candles[3].trade_count == 3
    assert sources == ["binance_public_archive_aggTrades"]
    assert raw_sources == ["binance_public_archive_aggTrades"]


@pytest.mark.parametrize("with_header", [False, True])
@pytest.mark.parametrize(
    ("quantity", "maker_flag"),
    [
        pytest.param("NaN", "false", id="quantity"),
        pytest.param("1", "unknown", id="maker-flag"),
    ],
)
def test_agg_trades_archive_stops_before_turning_a_bad_trade_into_a_gap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_header: bool,
    quantity: str,
    maker_flag: str,
) -> None:
    url = "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-06-01.zip"
    zip_path = tmp_path / "aggregate-records.zip"
    start = 1_717_200_000_000
    member = "BTCUSDT-aggTrades-2024-06-01.csv"
    body = [
        f"1,100,1,1,1,{start + 100},false",
        f"2,101,1,2,2,{start + 1100},false",
        f"3,102,{quantity},3,3,{start + 2100},{maker_flag}",
        f"4,103,1,4,4,{start + 3100},false",
    ]
    if with_header:
        body[:0] = [
            "\ufeff",
            "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker",
        ]
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(member, "\n".join(body))
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda *_args, **_kwargs: (zip_path, zip_path.stat().st_size, digest),
    )
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda *_a, **_k: digest
    )

    with MarketDataStore(tmp_path / "archive.sqlite") as store:
        result = ingest_archive_url(
            store,
            url=url,
            symbol="BTCUSDT",
            interval="1s",
            market_type="futures",
            data_type="aggTrades",
            require_checksum=True,
            fill_period_edges=False,
            chunk_size=1,
        )
        candles = store.fetch_candles("BTCUSDT", "futures", "1s")
        raw_trades = store.fetch_agg_trades("BTCUSDT", "futures")
        (receipt,) = store.archive_files(url=url)

    assert result.status == receipt.status == "error"
    assert result.checksum_status == receipt.checksum_status == "verified"
    error_line = 5 if with_header else 3
    assert f"{member}:{error_line}: malformed aggregate trade row" in result.error
    assert receipt.error == result.error
    assert result.rows_read == result.rows_inserted == receipt.rows_inserted == 1
    assert [(candle.open_time, candle.trade_count) for candle in candles] == [
        (start, 1)
    ]
    assert [trade.agg_trade_id for trade in raw_trades] == [1, 2]


def test_spot_agg_trades_archive_normalizes_documented_microsecond_timestamps(
    tmp_path, monkeypatch
) -> None:
    zip_path = tmp_path / "ETHUSDT-aggTrades-2026-01-01.zip"
    first_microsecond = 1_767_225_600_123_456
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "ETHUSDT-aggTrades-2026-01-01.csv",
            "\n".join(
                [
                    "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker,is_best_match",
                    f"1,3500,0.2,10,11,{first_microsecond},false,true",
                    f"2,3501,0.1,12,12,{first_microsecond + 800000},true,true",
                ]
            ),
        )

    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda *_args, **_kwargs: (zip_path, zip_path.stat().st_size, "sha"),
    )
    monkeypatch.setattr(
        binance_archive,
        "_fetch_archive_checksum",
        lambda _url, *, timeout: None,
    )

    with MarketDataStore(tmp_path / "market.sqlite") as store:
        result = ingest_archive_url(
            store,
            url="https://data.binance.vision/data/spot/daily/aggTrades/ETHUSDT/ETHUSDT-aggTrades-2026-01-01.zip",
            symbol="ETHUSDT",
            interval="1s",
            market_type="spot",
            data_type="aggTrades",
            period="2026-01-01",
            fill_period_edges=False,
            store_raw_agg_trades=False,
        )
        candles = store.fetch_candles("ETHUSDT", "spot", "1s")

    assert result.status == "complete"
    assert result.rows_read == 1
    assert len(candles) == 1
    assert candles[0].open_time == (first_microsecond // 1_000_000) * 1_000
    assert candles[0].trade_count == 3
    assert candles[0].taker_buy_base_volume == 0.2


def test_ingest_agg_trades_archive_can_skip_raw_trade_duplication(tmp_path, monkeypatch) -> None:
    zip_path = tmp_path / "BTCUSDT-aggTrades-2024-05.zip"
    base_ts = 1_714_521_600_123
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "BTCUSDT-aggTrades-2024-05.csv",
            "\n".join(
                [
                    "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker",
                    f"1,100,0.5,10,10,{base_ts},false",
                    f"2,101,0.25,11,11,{base_ts + 500},true",
                ]
            ),
        )

    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda *_args, **_kwargs: (zip_path, zip_path.stat().st_size, "sha"),
    )
    monkeypatch.setattr(binance_archive, "_fetch_archive_checksum", lambda _url, *, timeout: None)

    with MarketDataStore(tmp_path / "market.sqlite") as store:
        result = ingest_archive_url(
            store,
            url="https://data.binance.vision/data/futures/um/monthly/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-05.zip",
            symbol="BTCUSDT",
            interval="1s",
            market_type="futures",
            data_type="aggTrades",
            period="2024-05",
            fill_period_edges=False,
            store_raw_agg_trades=False,
        )
        candles = store.fetch_candles("BTCUSDT", "futures", "1s")
        raw_trades = store.fetch_agg_trades("BTCUSDT", "futures")

    assert result.status == "complete"
    assert len(candles) == 1
    assert candles[0].trade_count == 2
    assert raw_trades == []


def test_ingest_agg_trades_archive_fills_period_edges_from_known_close(tmp_path, monkeypatch) -> None:
    zip_path = tmp_path / "SOLUSDT-aggTrades-2024-06-03.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "SOLUSDT-aggTrades-2024-06-03.csv",
            "\n".join(
                [
                    "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker",
                    "1,100,0.5,10,10,3000,false",
                ]
            ),
        )

    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda *_args, **_kwargs: (zip_path, zip_path.stat().st_size, "sha"),
    )
    monkeypatch.setattr(binance_archive, "_fetch_archive_checksum", lambda _url, *, timeout: None)
    monkeypatch.setattr(binance_archive, "_period_ms_bounds", lambda _period: (1000, 5000))

    with MarketDataStore(tmp_path / "market.sqlite") as store:
        store.upsert_candles(
            "SOLUSDT",
            "futures",
            "1s",
            [
                Candle(
                    open_time=0,
                    open=99,
                    high=99,
                    low=99,
                    close=99,
                    volume=1,
                    close_time=999,
                    quote_volume=99,
                    trade_count=1,
                    taker_buy_base_volume=1,
                    taker_buy_quote_volume=99,
                )
            ],
            source="seed",
        )
        result = ingest_archive_url(
            store,
            url="https://data.binance.vision/data/futures/um/daily/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2024-06-03.zip",
            symbol="solusdt",
            interval="1s",
            market_type="futures",
            data_type="aggTrades",
            period="2024-06-03",
        )
        candles = store.fetch_candles("SOLUSDT", "futures", "1s", start_ms=1000, end_ms=5000)
        raw_trades = store.fetch_agg_trades("SOLUSDT", "futures")

    assert result.status == "complete"
    assert result.rows_read == 5
    assert [trade.agg_trade_id for trade in raw_trades] == [1]
    assert raw_trades[0].trade_time_ms == 3000
    assert [candle.open_time for candle in candles] == [1000, 2000, 3000, 4000, 5000]
    assert [candle.close for candle in candles] == [99.0, 99.0, 100.0, 100.0, 100.0]
    assert [candle.volume for candle in candles] == [0.0, 0.0, 0.5, 0.0, 0.0]
    assert [candle.trade_count for candle in candles] == [0, 0, 1, 0, 0]


def test_ingest_archive_url_rejects_checksum_mismatch_before_writing_rows(tmp_path, monkeypatch) -> None:
    zip_path = tmp_path / "BTCUSDC-1s-2026-01-01.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "BTCUSDC-1s-2026-01-01.csv",
            "1767225600000,100,101,99,100.5,1,1767225600999,100.5,4,0.5,50,0\n",
        )

    actual = "a" * 64
    expected = "b" * 64
    monkeypatch.setattr(binance_archive, "_download_to_temp", lambda *_args, **_kwargs: (zip_path, zip_path.stat().st_size, actual))
    monkeypatch.setattr(binance_archive, "_fetch_archive_checksum", lambda _url, *, timeout: expected)

    with MarketDataStore(tmp_path / "market.sqlite") as store:
        result = ingest_archive_url(
            store,
            url="https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip",
            symbol="BTCUSDC",
            interval="1s",
            market_type="spot",
            period="2026-01-01",
        )
        candles = store.fetch_candles("BTCUSDC", "spot", "1s")
        archive_rows = store.archive_files(symbol="BTCUSDC")

    assert result.status == "error"
    assert result.checksum_status == "mismatch"
    assert result.checksum_sha256 == expected
    assert "checksum mismatch" in result.error
    assert candles == []
    assert archive_rows[0].status == "error"
    assert archive_rows[0].checksum_status == "mismatch"
    assert archive_rows[0].checksum_sha256 == expected


def test_ingest_archive_url_skips_completed_file(tmp_path) -> None:
    url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip"
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        store.begin_archive_file(url=url, symbol="BTCUSDC", market_type="spot", interval="1s", period="2026-01-01")
        store.complete_archive_file(url=url, status="complete", rows_inserted=2, bytes_downloaded=10, sha256="sha")

        result = ingest_archive_url(store, url=url, symbol="BTCUSDC", interval="1s", market_type="spot")

    assert result.status == "skipped"
    assert result.rows_inserted == 0


@pytest.mark.parametrize(
    ("retained_status", "matching_hashes", "prior_rows", "expected_status"),
    [
        ("verified", True, 1, "skipped"),
        ("unavailable", False, 1, "complete"),
        ("verified", False, 1, "complete"),
        ("verified", True, 0, "complete"),
    ],
)
def test_ingest_archive_url_requires_a_matching_retained_checksum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retained_status: str,
    matching_hashes: bool,
    prior_rows: int,
    expected_status: str,
) -> None:
    url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip"
    zip_path = tmp_path / "candle.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "candle.csv", "1767225600000,100,101,99,100,1,1767225600999,100,1\n"
        )
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    downloads: list[str] = []

    def fake_download(archive_url: str, *, timeout: int) -> tuple[Path, int, str]:
        downloads.append(archive_url)
        return zip_path, zip_path.stat().st_size, digest

    monkeypatch.setattr(binance_archive, "_download_to_temp", fake_download)
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda _url, *, timeout: digest
    )
    with MarketDataStore(tmp_path / "strict-retry.sqlite") as store:
        store.begin_archive_file(
            url=url,
            symbol="BTCUSDC",
            market_type="spot",
            interval="1s",
            period="2026-01-01",
        )
        store.complete_archive_file(
            url=url,
            status="complete",
            rows_inserted=prior_rows,
            bytes_downloaded=123,
            sha256=digest,
            checksum_sha256=digest if matching_hashes else "a" * 64,
            checksum_status=retained_status,
        )
        result = ingest_archive_url(
            store,
            url=url,
            symbol="BTCUSDC",
            interval="1s",
            period="2026-01-01",
            require_checksum=True,
        )
        receipts = store.archive_files(symbol="BTCUSDC")

    assert result.status == expected_status
    assert result.checksum_status == "verified"
    assert result.sha256 == result.checksum_sha256 == digest
    assert downloads == ([url] if expected_status == "complete" else [])
    assert receipts[0].status == "complete"
    assert receipts[0].sha256 == receipts[0].checksum_sha256 == digest


@pytest.mark.parametrize(
    ("symbol", "period", "open_time"),
    [
        ("ETHUSDC", "2026-01-01", 1_767_225_600_000),
        ("BTCUSDC", "2026-02-01", 1_769_904_000_000),
    ],
)
def test_ingest_archive_url_keeps_scope_enrolled_during_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    symbol: str,
    period: str,
    open_time: int,
) -> None:
    db_path = tmp_path / "concurrent-archive.sqlite"
    url = "https://data.binance.vision/fixture.zip"
    fixture = tmp_path / "fixture.zip"
    with zipfile.ZipFile(fixture, "w") as archive:
        archive.writestr(
            "candle.csv",
            f"{open_time},100,101,99,100,1,{open_time + 999},100,1\n",
        )
    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    old_digest = "a" * 64
    enrolled_receipts = []
    downloads = []

    class ConcurrentStore(MarketDataStore):
        def archive_files(self, **filters):
            records = super().archive_files(**filters)
            if filters == {"url": url} and not enrolled_receipts:
                assert records == []
                with MarketDataStore(db_path) as writer:
                    writer.begin_archive_file(
                        url=url,
                        symbol="BTCUSDC",
                        market_type="spot",
                        interval="1s",
                        period="2026-01-01",
                        started_at_ms=17,
                    )
                    writer.complete_archive_file(
                        url=url,
                        status="complete",
                        rows_inserted=2,
                        bytes_downloaded=123,
                        sha256=old_digest,
                        checksum_sha256=old_digest,
                        checksum_status="verified",
                        completed_at_ms=19,
                    )
                    enrolled_receipts.extend(writer.archive_files(url=url))
            return records

    def fake_download(archive_url: str, *, timeout: int) -> tuple[Path, int, str]:
        downloads.append(archive_url)
        return fixture, fixture.stat().st_size, digest

    monkeypatch.setattr(binance_archive, "_download_to_temp", fake_download)
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda *_a, **_k: digest
    )
    with ConcurrentStore(db_path) as store:
        result = ingest_archive_url(
            store,
            url=url,
            symbol=symbol,
            market_type="spot",
            interval="1s",
            period=period,
            require_checksum=True,
        )
        assert result.status == "error"
        assert "different series or period" in result.error
        assert downloads == []
        assert store.archive_files(url=url) == enrolled_receipts
        assert store.fetch_candles(symbol, "spot", "1s") == []


@pytest.mark.parametrize("valid_candle", [True, False])
def test_archive_reverification_preserves_candle_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, valid_candle: bool
) -> None:
    db_path = tmp_path / "reverification.sqlite"
    url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip"
    fixture = tmp_path / "archive.zip"
    start = 1_767_225_600_000
    opened = 100 if valid_candle else 0
    with zipfile.ZipFile(fixture, "w") as archive:
        archive.writestr(
            "candle.csv",
            f"{start},{opened},101,99,100,1,{start + 999},100,1\n",
        )
    raw = fixture.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()

    def fake_download(_url: str, *, timeout: int) -> tuple[Path, int, str]:
        fixture.write_bytes(raw)
        return fixture, len(raw), digest

    monkeypatch.setattr(binance_archive, "_download_to_temp", fake_download)
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda *_a, **_k: digest
    )
    series = dict(symbol="BTCUSDC", market_type="spot", interval="1s")
    health_options = dict(
        **series, db_path=db_path, min_rows=1, require_verified_checksum=True
    )
    expected_status = "ok" if valid_candle else "block"
    with MarketDataStore(db_path) as store:
        if not valid_candle:
            retained = Candle(start, 100, 101, 99, 100, 1, start + 999)
            store.upsert_candles(**series, candles=[retained])
        first = ingest_archive_url(store, url=url, **series, require_checksum=True)
        assert first.rows_inserted == int(valid_candle)
        first_health = market_data_health_for_symbol(**health_options)
        repeated = ingest_archive_url(
            store, url=url, **series, require_checksum=True, force=True
        )
        repeated_health = market_data_health_for_symbol(**health_options)
        (receipt,) = store.archive_files(url=url)

    expected_ingest_status = "complete" if valid_candle else "error"
    assert first.status == repeated.status == receipt.status == expected_ingest_status
    assert (
        first.checksum_status
        == repeated.checksum_status
        == receipt.checksum_status
        == "verified"
    )
    assert repeated.rows_read == int(valid_candle)
    assert repeated.rows_inserted == receipt.rows_inserted == 0
    assert receipt.rows_validated == int(valid_candle)
    for health in (first_health, repeated_health):
        assert health["status"] == expected_status
        assert health["completed_verified_archive_count"] == int(valid_candle)


@pytest.mark.parametrize(
    ("field", "value", "with_header"),
    [
        pytest.param(8, "2.5", False, id="fractional-count"),
        pytest.param(2, "NaN", True, id="nonfinite-price"),
        pytest.param(5, "-1", True, id="negative-volume"),
    ],
)
def test_native_archive_keeps_malformed_rows_out_of_completed_receipts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: int,
    value: str,
    with_header: bool,
) -> None:
    db_path = tmp_path / "market.sqlite"
    fixture = tmp_path / "fixture.zip"
    member = "BTCUSDC-1s-2026-01-01.csv"
    url = f"https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/{member[:-4]}.zip"
    series = dict(symbol="BTCUSDC", market_type="spot", interval="1s")
    start = 1_767_225_600_000
    records = [
        [str(opened), "100", "101", "99", "100", "1", str(opened + 999), "100", "1"]
        for opened in range(start, start + 3000, 1000)
    ]
    records[1][field] = value
    prefix = "\ufeff\nOpen time,Open,High,Low,Close,Volume,Close time,Quote asset volume,Number of trades\n"
    body = (prefix if with_header else "") + "\n".join(",".join(row) for row in records)
    with zipfile.ZipFile(fixture, "w") as archive:
        archive.writestr(member, body)
    raw = fixture.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda *_a, **_k: (fixture, len(raw), digest),
    )
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda *_a, **_k: digest
    )

    with MarketDataStore(db_path) as store:
        result = ingest_archive_url(
            store,
            url=url,
            **series,
            require_checksum=True,
            chunk_size=1,
        )
        (receipt,) = store.archive_files(url=url)
        candles = store.fetch_candles("BTCUSDC", "spot", "1s")

    assert result.status == receipt.status == "error"
    assert result.checksum_status == receipt.checksum_status == "verified"
    line = 4 if with_header else 2
    assert f"{member}:{line}: malformed kline row" in result.error
    assert result.error == receipt.error
    assert result.rows_read == result.rows_inserted == receipt.rows_validated == 1
    assert [candle.open_time for candle in candles] == [start]
    health = market_data_health_for_symbol(
        **series,
        db_path=db_path,
        min_rows=1,
        require_verified_checksum=True,
    )
    assert health["status"] == "block"
    assert health["completed_verified_archive_count"] == 0


@pytest.mark.parametrize("data_type", ["klines", "aggTrades"])
@pytest.mark.parametrize("at_completion", [False, True])
def test_replaced_archive_attempt_leaves_the_new_generation_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_type: str, at_completion: bool
) -> None:
    db_path = tmp_path / "overlapping-archive.sqlite"
    url = "https://data.binance.vision/fixture.zip"
    start = 1_767_225_600_000
    files = [tmp_path / "older.zip", tmp_path / "newer.zip"]
    for path, price in zip(files, (100, 110), strict=True):
        body = (
            f"1,{price},1,1,1,{start + 100},false\n"
            if data_type == "aggTrades"
            else f"{start},{price},{price + 1},{price - 1},{price},1,{start + 999},{price},1\n"
        )
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("market.csv", body)
    digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]
    request = dict(
        url=url,
        symbol="BTCUSDC",
        market_type="spot",
        interval="1s",
        data_type=data_type,
        period="2026-01-01",
        require_checksum=True,
        fill_period_edges=False,
        chunk_size=1,
    )
    winners = []
    downloads = []
    active_digest = ""

    def finish_newer_import() -> None:
        with MarketDataStore(db_path) as writer:
            winners.append(ingest_archive_url(writer, **request))

    def fake_download(_url: str, *, timeout: int) -> tuple[Path, int, str]:
        nonlocal active_digest
        index = len(downloads)
        path = files[index]
        downloads.append(path)
        if index == 0 and not at_completion:
            finish_newer_import()
        active_digest = digests[index]
        return path, path.stat().st_size, active_digest

    class OlderStore(MarketDataStore):
        def complete_archive_file(self, **fields):
            if at_completion and fields["status"] == "complete" and not winners:
                finish_newer_import()
            return super().complete_archive_file(**fields)

    monkeypatch.setattr(binance_archive, "_download_to_temp", fake_download)
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda *_a, **_k: active_digest
    )
    with OlderStore(db_path) as store:
        older = ingest_archive_url(store, **request)
        candles = store.fetch_candles("BTCUSDC", "spot", "1s")
        raw_trades = store.fetch_agg_trades("BTCUSDC", "spot")
        (receipt,) = store.archive_files(url=url)

    (newer,) = winners
    assert newer.status == receipt.status == "complete"
    assert receipt.sha256 == receipt.checksum_sha256 == digests[1]
    assert older.status == "error"
    assert "archive attempt was replaced" in older.error
    assert older.rows_inserted == int(at_completion)
    assert [candle.close for candle in candles] == [110.0]
    assert [trade.price for trade in raw_trades] == (
        [110.0] if data_type == "aggTrades" else []
    )


@pytest.mark.parametrize(
    ("filename", "overrides"),
    [
        ("BTCUSDC-1s-2026-01-01.zip", {"symbol": "ETHUSDC"}),
        ("BTCUSDC-1s-2026-01-01.zip", {"interval": "1m"}),
        ("BTCUSDC-1s-2026-01-01.zip", {"market_type": "futures"}),
        ("BTCUSDC-1s-2026-01-01.zip", {"data_type": "aggTrades"}),
        ("BTCUSDC-1s.zip", {}),
        ("BTCUSDC-1s-2026-02-30.zip", {}),
    ],
    ids=[
        "symbol",
        "interval",
        "market",
        "archive-kind",
        "missing-date",
        "invalid-date",
    ],
)
def test_ingest_rejects_initial_canonical_archive_scope_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    overrides: dict[str, str],
) -> None:
    url = f"https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/{filename}"
    fixture = tmp_path / "source.zip"
    with zipfile.ZipFile(fixture, "w") as archive:
        archive.writestr(
            "BTCUSDC-1s-2026-01-01.csv",
            "1767225600000,100,101,99,100,1,1767225600999,100,1\n",
        )
    checksum = hashlib.sha256(fixture.read_bytes()).hexdigest()
    downloads: list[str] = []

    def fake_download(archive_url: str, *, timeout: int) -> tuple[Path, int, str]:
        downloads.append(archive_url)
        return fixture, fixture.stat().st_size, checksum

    monkeypatch.setattr(binance_archive, "_download_to_temp", fake_download)
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda *_a, **_k: checksum
    )
    request = {
        "symbol": "BTCUSDC",
        "interval": "1s",
        "market_type": "spot",
        "data_type": "klines",
        **overrides,
    }
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        assert store.archive_files() == []
        result = ingest_archive_url(store, url=url, require_checksum=True, **request)
        assert downloads == []
        assert result.status == "error"
        assert "archive URL belongs to a different series or period" in result.error
        assert store.archive_files() == []
        assert store.candle_series() == []


def test_native_monthly_kline_paths_keep_the_exchange_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "data/spot/monthly/klines/BTCUSDC/1mo/BTCUSDC-1mo-2026-01.zip"
    url = f"https://data.binance.vision/{key}"
    requests: list[str] = []

    def load_listing(listing_url: str) -> str:
        requests.append(listing_url)
        return f"<ListBucketResult><Contents><Key>{key}</Key></Contents></ListBucketResult>"

    series = {"symbol": "BTCUSDC", "interval": "1M"}
    assert archive_file_url(**series, period="2026-01") == url
    (item,) = list_archive_items(**series, html_loader=load_listing)
    assert item.url == url
    assert requests[0].endswith("BTCUSDC%2F1mo%2F")
    fixture = tmp_path / "monthly.zip"
    with zipfile.ZipFile(fixture, "w") as archive:
        archive.writestr(
            "BTCUSDC-1mo-2026-01.csv",
            "1767225600000,100,101,99,100,1,1769903999999,100,1\n",
        )
    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda _url, *, timeout: (fixture, fixture.stat().st_size, digest),
    )
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda *_a, **_k: digest
    )
    with MarketDataStore(tmp_path / "market.sqlite") as store:
        result = ingest_archive_url(
            store, url=item.url, require_checksum=True, **series
        )
        assert result.status == "complete"
        assert result.interval == "1M"
        assert result.period == "2026-01"
        assert store.coverage("BTCUSDC", "spot", "1M").count == 1


def test_native_archive_health_follows_retained_candle_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from simple_ai_trading import cli

    db_path = tmp_path / "native-archive-origin.sqlite"
    url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip"
    fixture = tmp_path / "archive.zip"
    start = 1_767_225_600_000
    with zipfile.ZipFile(fixture, "w") as archive:
        body = f"\ufeff{start},100,101,99,100.25,1,{start + 999},100,1\n" + "".join(
            f"{opened},100,101,99,100,1,{opened + 999},100,1\n"
            for opened in range(start, start + 3000, 1000)
        )
        archive.writestr("candle.csv", body)
    original = fixture.read_bytes()
    digest = hashlib.sha256(original).hexdigest()

    def fake_download(_url: str, *, timeout: int) -> tuple[Path, int, str]:
        fixture.write_bytes(original)
        return fixture, len(original), digest

    monkeypatch.setattr(binance_archive, "_download_to_temp", fake_download)
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda *_a, **_k: digest
    )
    series = dict(symbol="BTCUSDC", market_type="spot", interval="1s")
    health_options = dict(
        **series, db_path=db_path, require_verified_checksum=True, min_rows=1
    )
    monkeypatch.setattr(cli, "load_runtime", lambda: argparse.Namespace(**series))
    args = argparse.Namespace(
        db=db_path, json=True, require_verified_checksum=True, **series
    )
    with MarketDataStore(db_path) as store:
        first = ingest_archive_url(store, url=url, **series, require_checksum=True)
        assert first.rows_inserted == 3
        assert first.rows_read == 4
        assert store.fetch_candles("BTCUSDC", "spot", "1s")[0].close == 100.0
        replay = ingest_archive_url(
            store, url=url, **series, require_checksum=True, force=True
        )
        assert replay.rows_inserted == 0
        before = market_data_health_for_symbol(**health_options)
        assert before["status"] == "ok"
        assert cli.command_data_health(args) == 0
        (verified_item,) = json.loads(capsys.readouterr().out)["items"]
        assert verified_item["verified_native_archive_rows"] == 3

        conn = store.connect()
        conn.execute("UPDATE candles SET close=100.5 WHERE open_time=?", (start,))
        conn.commit()
        changed_open = start + 1000
        store.upsert_candles(
            **series,
            candles=[Candle(changed_open, 110, 111, 109, 110, 1, changed_open + 999)],
        )
        overwritten = market_data_health_for_symbol(
            **health_options, start_ms=start, end_ms=changed_open
        )
        remaining = market_data_health_for_symbol(**health_options)
        assert overwritten["status"] == "block"
        assert overwritten["completed_verified_archive_count"] == 0
        assert store.archive_files(url=url)[0].sha256 == digest
        conn.execute(
            "UPDATE candles SET symbol='ETHUSDC' WHERE open_time=?", (start + 2000,)
        )
        conn.commit()
        (rekeyed_origin,) = conn.execute(
            "SELECT archive_origin_id FROM candles WHERE symbol='ETHUSDC'"
        ).fetchone()
        assert rekeyed_origin is None

    assert overwritten["verified_native_archive_rows"] == 0
    assert "no_current_native_archive_rows" in overwritten["reasons"]
    assert remaining["status"] == "ok"
    assert remaining["verified_native_archive_rows"] == 1
    assert before["verified_native_archive_rows"] == 3
    assert cli.command_data_health(args) == 2
    (item,) = json.loads(capsys.readouterr().out)["items"]
    assert item["verified_native_archive_rows"] == 0
    assert "no_current_native_archive_rows" in item["reasons"]


def test_verified_native_archive_prefix_requires_completed_ingestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "pending-origin.sqlite"
    url = archive_file_url(
        symbol="BTCUSDC", interval="1s", period="2026-01-01", cadence="daily"
    )
    fixture = tmp_path / "archive.zip"
    first_open = 1_767_225_600_000
    next_day = first_open + 86_400_000
    with zipfile.ZipFile(fixture, "w") as archive:
        archive.writestr(
            "candle.csv",
            f"{first_open},100,101,99,100,1,{first_open + 999},100,1\n"
            f"{next_day},100,101,99,100,1,{next_day + 999},100,1\n",
        )
    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda _url, *, timeout: (fixture, fixture.stat().st_size, digest),
    )
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda *_a, **_k: digest
    )
    series = dict(symbol="BTCUSDC", market_type="spot", interval="1s")
    with MarketDataStore(db_path) as store:
        result = ingest_archive_url(
            store, url=url, **series, require_checksum=True, chunk_size=1
        )
        assert result.status == "error"
        assert result.rows_inserted == 1
        (receipt,) = store.archive_files(url=url)
        assert receipt.native_origin_id is None
    report = market_data_health_for_symbol(
        db_path=db_path, **series, require_verified_checksum=True, min_rows=1
    )
    assert report["rows"] == 1
    assert report["status"] == "block"
    assert report["verified_native_archive_rows"] == 0


def test_ingest_archive_url_rejects_disabled_required_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_download(*_args, **_kwargs):
        pytest.fail("Conflicting checksum controls reached the downloader")

    monkeypatch.setattr(binance_archive, "_download_to_temp", unexpected_download)
    with MarketDataStore(tmp_path / "checksum-controls.sqlite") as store:
        with pytest.raises(
            ValueError, match="required archive checksums need checksum verification"
        ):
            ingest_archive_url(
                store,
                url="https://data.binance.vision/example.zip",
                symbol="BTCUSDC",
                interval="1s",
                require_checksum=True,
                verify_checksum=False,
            )
        assert store.archive_files() == []


@pytest.mark.parametrize("force", [False, True])
def test_ingest_archive_url_preserves_a_retained_receipt_for_another_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force: bool
) -> None:
    def unexpected_download(*_args, **_kwargs):
        pytest.fail("Conflicting archive scope reached the downloader")

    monkeypatch.setattr(binance_archive, "_download_to_temp", unexpected_download)
    url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip"
    with MarketDataStore(tmp_path / "archive-scope.sqlite") as store:
        store.begin_archive_file(
            url=url,
            symbol="BTCUSDC",
            market_type="spot",
            interval="1s",
            period="2026-01-01",
        )
        store.complete_archive_file(
            url=url,
            status="complete",
            rows_inserted=1,
            bytes_downloaded=123,
            sha256="a" * 64,
        )
        original = store.archive_files()
        result = ingest_archive_url(
            store, url=url, symbol="ETHUSDC", interval="1s", force=force
        )
        assert store.archive_files() == original

    assert result.status == "error"
    assert (
        result.error
        == "retained archive receipt belongs to a different series or period"
    )
    assert result.rows_read == result.rows_inserted == 0


def test_archive_aggregate_trade_keeps_integers_above_float_precision() -> None:
    trade = binance_archive._parse_agg_trade_row(
        [
            "9007199254740993",
            "100",
            "1",
            "9007199254740997",
            "9007199254740999",
            "1740000000000000",
            "true",
        ]
    )

    assert trade is not None
    assert trade.agg_trade_id == 9_007_199_254_740_993
    assert trade.first_trade_id == 9_007_199_254_740_997
    assert trade.last_trade_id == 9_007_199_254_740_999
    assert trade.trade_time_ms == 1_740_000_000_000


@pytest.mark.parametrize(
    ("index", "invalid"),
    [
        (0, "1.25"),
        (0, str(2**63)),
        (1, "nan"),
        (2, "inf"),
        (3, "0.5"),
        (3, "-1"),
        (4, "11.5"),
        (7, "unknown"),
    ],
)
def test_archive_aggregate_trade_rejects_malformed_fields(
    index: int, invalid: str
) -> None:
    row = ["1", "100", "1", "10", "11", "1740000000000000", "false", "true"]
    row[index] = invalid

    assert binance_archive._parse_agg_trade_row(row) is None


def test_archive_aggregate_trade_rejects_an_overflowing_notional() -> None:
    row = ["1", "1e200", "1e200", "10", "11", "1740000000000000", "false", "true"]
    assert binance_archive._parse_agg_trade_row(row) is None


@pytest.mark.parametrize(
    ("maker", "best", "expected"),
    [
        (" True ", "0", (True, False)),
        ("No", "", (False, True)),
        ("", "YES", (False, True)),
    ],
)
def test_archive_aggregate_trade_preserves_supported_boolean_fields(
    maker: str, best: str, expected: tuple[bool, bool]
) -> None:
    row = ["1", "100", "1", "10", "11", "1740000000000000", maker, best]
    trade = binance_archive._parse_agg_trade_row(row)
    assert trade is not None
    assert (trade.is_buyer_maker, trade.best_match) == expected


@pytest.mark.parametrize("count", ["2.5", "-1", str(2**63)])
def test_archive_candle_rejects_invalid_trade_count(count: str) -> None:
    row = [
        "1740000000000000",
        "100",
        "101",
        "99",
        "100",
        "1",
        "1740000000999999",
        "100",
        count,
    ]

    assert binance_archive._parse_archive_row(row) is None


def test_archive_candle_preserves_exact_integral_trade_count() -> None:
    row = [
        "1740000000000000",
        "100",
        "101",
        "99",
        "100",
        "1",
        "1740000000999999",
        "100",
        "9007199254740993.0",
    ]

    candle = binance_archive._parse_archive_row(row)

    assert candle is not None
    assert candle.trade_count == 9_007_199_254_740_993


@pytest.mark.parametrize("value", [True, "nan", "1.25", "100000000000000000"])
def test_archive_timestamp_rejects_nonintegral_or_unsupported_values(
    value: str | bool,
) -> None:
    with pytest.raises(ValueError, match="archive timestamp"):
        binance_archive.normalize_archive_timestamp_ms(value)


@pytest.mark.parametrize(
    ("data_type", "timestamp_ms", "expected_status"),
    [
        ("klines", 1_767_312_000_000, "error"),
        ("klines", 1_767_225_540_000, "error"),
        ("aggTrades", 1_767_312_000_000, "error"),
        ("aggTrades", 1_767_311_999_999, "complete"),
    ],
)
def test_ingest_archive_url_checks_the_stated_utc_period_before_writing_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_type: str,
    timestamp_ms: int,
    expected_status: str,
) -> None:
    path = tmp_path / "period.zip"
    row = (
        f"{timestamp_ms},100,101,99,100,1,{timestamp_ms + 999},100,1\n"
        if data_type == "klines"
        else f"1,100,1,10,11,{timestamp_ms * 1000},true,true\n"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("records.csv", row)
    size = path.stat().st_size
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda _url, *, timeout: (path, size, digest),
    )
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda _url, *, timeout: digest
    )

    with MarketDataStore(tmp_path / "archive-period.sqlite") as store:
        result = ingest_archive_url(
            store,
            url=archive_file_url(
                symbol="BTCUSDC",
                interval="1s",
                data_type=data_type,
                cadence="daily",
                period="2026-01-01",
            ),
            symbol="BTCUSDC",
            interval="1s",
            data_type=data_type,
            period="2026-01-01",
            require_checksum=True,
            fill_period_edges=False,
        )
        candles = store.fetch_candles("BTCUSDC", "spot", "1s")
        trades = store.fetch_agg_trades("BTCUSDC", "spot")
        receipt = store.archive_files()[0]

    assert result.status == receipt.status == expected_status
    assert result.checksum_status == receipt.checksum_status == "verified"
    if expected_status == "error":
        assert "row timestamp is outside the archive UTC period" in result.error
        assert candles == trades == []
        assert result.rows_inserted == receipt.rows_inserted == 0
    else:
        assert candles[0].open_time == 1_767_311_999_000
        assert trades[0].trade_time_ms == timestamp_ms


def test_ingest_archive_url_reports_valid_chunks_before_an_out_of_period_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "period-with-valid-prefix.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "records.csv",
            "1767225600000,100,101,99,100,1,1767225600999,100,1\n"
            "1767312000000,100,101,99,100,1,1767312000999,100,1\n",
        )
    size = path.stat().st_size
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda _url, *, timeout: (path, size, digest),
    )
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda _url, *, timeout: digest
    )

    with MarketDataStore(tmp_path / "archive-valid-prefix.sqlite") as store:
        result = ingest_archive_url(
            store,
            url="https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip",
            symbol="BTCUSDC",
            interval="1s",
            require_checksum=True,
            chunk_size=1,
        )
        receipt = store.archive_files()[0]
        candles = store.fetch_candles("BTCUSDC", "spot", "1s")

    assert result.status == receipt.status == "error"
    assert result.rows_read == result.rows_inserted == receipt.rows_inserted == 1
    assert [candle.open_time for candle in candles] == [1_767_225_600_000]


@pytest.mark.parametrize("legacy_receipt", [False, True])
def test_ingest_archive_url_records_the_period_in_its_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_receipt: bool
) -> None:
    url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip"
    path = tmp_path / "source.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "records.csv", "1767225600000,100,101,99,100,1,1767225600999,100,1\n"
        )
    size = path.stat().st_size
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        binance_archive,
        "_download_to_temp",
        lambda _url, *, timeout: (path, size, digest),
    )
    monkeypatch.setattr(
        binance_archive, "_fetch_archive_checksum", lambda _url, *, timeout: digest
    )

    db_path = tmp_path / "dated-archive.sqlite"
    with MarketDataStore(db_path) as store:
        if legacy_receipt:
            store.begin_archive_file(
                url=url, symbol="BTCUSDC", market_type="spot", interval="1s", period=""
            )
            store.complete_archive_file(
                url=url,
                status="complete",
                rows_inserted=1,
                bytes_downloaded=size,
                sha256=digest,
                checksum_sha256=digest,
                checksum_status="verified",
            )
        result = ingest_archive_url(
            store, url=url, symbol="BTCUSDC", interval="1s", require_checksum=True
        )
        receipt = store.archive_files()[0]

    report = market_data_health_for_symbol(
        db_path=db_path,
        symbol="BTCUSDC",
        market_type="spot",
        interval="1s",
        min_rows=1,
        require_verified_checksum=True,
        start_ms=1_767_225_600_000,
        end_ms=1_767_225_600_000,
    )

    assert result.status == receipt.status == "complete"
    assert result.period == receipt.period == "2026-01-01"
    assert report["status"] == "ok"
    assert report["completed_verified_archive_count"] == 1


def test_ingest_archive_url_rejects_an_explicit_period_that_conflicts_with_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_download(*_args, **_kwargs):
        pytest.fail("A conflicting archive period reached the downloader")

    monkeypatch.setattr(binance_archive, "_download_to_temp", unexpected_download)
    with MarketDataStore(tmp_path / "conflicting-period.sqlite") as store:
        with pytest.raises(
            ValueError, match="archive period differs from its filename"
        ):
            ingest_archive_url(
                store,
                url="https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip",
                symbol="BTCUSDC",
                interval="1s",
                period="2026-01-02",
                require_checksum=True,
            )
        assert store.archive_files() == []
