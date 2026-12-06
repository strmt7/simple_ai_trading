from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
import hashlib
from pathlib import Path
import zipfile

import pytest

from simple_ai_trading.binance_archive import archive_file_url
from simple_ai_trading.spot_perpetual_corpus import (
    FrozenFlowArchive,
    FrozenFlowContract,
    FrozenFlowDay,
    SpotPerpetualCorpusStore,
    VerifiedFlowSource,
    _fetch_verified_checksum,
    load_frozen_round72_contract,
)
from simple_ai_trading.spot_perpetual_flow import (
    FLOW_MARKET_TYPES,
    FLOW_SYMBOLS,
    SECONDS_PER_DAY,
    aggregate_trade_zip,
)


ROOT = Path(__file__).resolve().parents[1]
DESIGN_PATH = ROOT / "docs/model-research/action-value/round-072-spot-perpetual-price-discovery-design.json"
INVENTORY_PATH = ROOT / "docs/model-research/action-value/round-072-spot-perpetual-inventory.json"
PERIOD = "2024-01-02"
DAY_START_MS = int(datetime(2024, 1, 2, tzinfo=UTC).timestamp() * 1_000)


def _verified_day(tmp_path: Path, *, first_trade_offset_ms: int = 0):
    verified = []
    archives = []
    for market_index, market_type in enumerate(FLOW_MARKET_TYPES):
        for symbol_index, symbol in enumerate(FLOW_SYMBOLS):
            url = archive_file_url(
                symbol=symbol,
                interval="1s",
                period=PERIOD,
                market_type=market_type,
                cadence="daily",
                data_type="aggTrades",
            )
            path = tmp_path / Path(url).name
            price = 100.0 + market_index * 10 + symbol_index
            timestamp = (
                DAY_START_MS
                + first_trade_offset_ms
                + (market_index + symbol_index + 1) * 100
            )
            columns = f"1,{price},2,10,11,{timestamp},false"
            if market_type == "spot":
                columns += ",true"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as handle:
                handle.writestr(path.with_suffix(".csv").name, columns)
            archive = FrozenFlowArchive.from_mapping(
                {
                    "market_type": market_type,
                    "symbol": symbol,
                    "period": PERIOD,
                    "url": url,
                    "expected_bytes": path.stat().st_size,
                    "last_modified": "2024-01-03T00:00:00+00:00",
                    "etag": f"{market_index + 1}{symbol_index + 1}" * 16,
                    "checksum_expected_bytes": 99,
                    "checksum_last_modified": "2024-01-03T00:00:01+00:00",
                    "checksum_etag": f"{symbol_index + 1}{market_index + 1}" * 16,
                }
            )
            flow = aggregate_trade_zip(
                path,
                symbol=symbol,
                market_type=market_type,
                period=PERIOD,
                maximum_uncompressed_bytes=1_000_000,
            )
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            archives.append(archive)
            verified.append(
                VerifiedFlowSource(
                    archive=archive,
                    expected_sha256=digest,
                    source_sha256=digest,
                    compressed_bytes=path.stat().st_size,
                    flow=flow,
                )
            )
    day = FrozenFlowDay(
        month="2024-01",
        period=PERIOD,
        selection_digest="a" * 64,
        compressed_bytes=sum(value.expected_bytes for value in archives),
        archives=tuple(archives),
    )
    return day, verified


def test_frozen_round72_contract_recomputes_all_source_totals() -> None:
    contract = load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH)

    assert len(contract.days) == 69
    assert contract.expected_files == 414
    assert contract.expected_rows == 17_884_800
    assert contract.selected_compressed_bytes == 5_964_131_852
    assert contract.days[0].period == "2020-10-19"
    assert contract.days[-1].period == "2026-06-22"


def test_spot_perpetual_day_commit_is_atomic_replayable_and_causal(tmp_path) -> None:
    day, verified = _verified_day(tmp_path)
    inventory_sha256 = "b" * 64
    path = tmp_path / "flow.duckdb"

    with SpotPerpetualCorpusStore(
        path,
        cache_root=tmp_path / "cache",
        memory_limit="512MB",
        threads=2,
    ) as store:
        result = store.commit_verified_day(
            day,
            inventory_sha256=inventory_sha256,
            sources=verified,
        )
        certificate = store.certify_day(day, inventory_sha256=inventory_sha256)
        corpus_contract = replace(
            load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH),
            inventory_sha256=inventory_sha256,
            selected_compressed_bytes=day.compressed_bytes,
            days=(day,),
        )
        corpus_certificate = store.certify_corpus(corpus_contract)
        row = store.connect().execute(
            """
            SELECT available_time_ms, spot_vwap, perpetual_vwap,
                   spot_taker_imbalance, perpetual_taker_imbalance
            FROM current_spot_perpetual_flow_1s
            WHERE symbol = 'BTCUSDT' AND spot_aggregate_count > 0
            """
        ).fetchone()
        counts = store.connect().execute(
            "SELECT count(*), count(DISTINCT symbol) "
            "FROM current_spot_perpetual_flow_1s"
        ).fetchone()

        assert result.status == "complete"
        assert result.source_count == 6
        assert result.flow_rows == 3 * SECONDS_PER_DAY
        assert certificate["day_id"] == result.day_id
        assert corpus_certificate["day_count"] == 1
        assert corpus_certificate["source_count"] == 6
        assert corpus_certificate["flow_rows"] == 3 * SECONDS_PER_DAY
        assert counts == (3 * SECONDS_PER_DAY, 3)
        assert row[0] == DAY_START_MS + 1_000
        assert row[1:] == pytest.approx((100.0, 110.0, 1.0, 1.0))

        store.connect().execute(
            "DELETE FROM spot_perpetual_flow_1s WHERE day_id = ? AND symbol = 'BTCUSDT' "
            "AND second_ms = ?",
            [result.day_id, DAY_START_MS],
        )
        with pytest.raises(ValueError, match="physical spot/perpetual rows"):
            store.certify_day(day, inventory_sha256=inventory_sha256)


def test_spot_perpetual_commit_rejects_unverified_source_without_writes(tmp_path) -> None:
    day, verified = _verified_day(tmp_path)
    invalid = [*verified]
    invalid[0] = replace(invalid[0], source_sha256="0" * 64)
    path = tmp_path / "rejected.duckdb"

    with SpotPerpetualCorpusStore(
        path,
        cache_root=tmp_path / "cache",
        memory_limit="512MB",
        threads=1,
    ) as store:
        with pytest.raises(ValueError, match="sidecar SHA-256"):
            store.commit_verified_day(
                day,
                inventory_sha256="c" * 64,
                sources=invalid,
            )
        assert store.connect().execute(
            "SELECT count(*) FROM spot_perpetual_flow_day_manifest"
        ).fetchone()[0] == 0
        assert store.connect().execute(
            "SELECT count(*) FROM spot_perpetual_flow_1s"
        ).fetchone()[0] == 0


def test_spot_perpetual_corpus_supports_btc_only_history_without_other_archives(
    tmp_path,
) -> None:
    day, verified = _verified_day(tmp_path)
    btc_archives = tuple(
        archive for archive in day.archives if archive.symbol == "BTCUSDT"
    )
    btc_day = replace(
        day,
        compressed_bytes=sum(archive.expected_bytes for archive in btc_archives),
        archives=btc_archives,
    )
    btc_verified = tuple(
        source for source in verified if source.archive.symbol == "BTCUSDT"
    )
    inventory_sha256 = "d" * 64
    contract = FrozenFlowContract(
        design_sha256="e" * 64,
        inventory_sha256=inventory_sha256,
        inventory_file_sha256="f" * 64,
        selected_compressed_bytes=btc_day.compressed_bytes,
        days=(btc_day,),
        symbols=("BTCUSDT",),
    )

    with SpotPerpetualCorpusStore(
        tmp_path / "btc-flow.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="512MB",
        threads=1,
        symbols=("BTCUSDT",),
        research_round=15,
    ) as store:
        result = store.commit_verified_day(
            btc_day,
            inventory_sha256=inventory_sha256,
            sources=btc_verified,
        )
        certificate = store.certify_corpus(contract)
        manifest = store.connect().execute(
            "SELECT research_round, symbol_count, source_count, flow_rows "
            "FROM spot_perpetual_flow_day_manifest"
        ).fetchone()

    assert contract.expected_files == 2
    assert contract.expected_rows == SECONDS_PER_DAY
    assert result.source_count == 2
    assert result.flow_rows == SECONDS_PER_DAY
    assert certificate["research_round"] == 15
    assert certificate["symbol_count"] == 1
    assert manifest == (15, 1, 2, SECONDS_PER_DAY)


def test_checksum_sidecar_is_bound_to_frozen_metadata_and_filename() -> None:
    archive = FrozenFlowArchive.from_mapping(
        {
            "market_type": "spot",
            "symbol": "BTCUSDT",
            "period": PERIOD,
            "url": archive_file_url(
                symbol="BTCUSDT",
                interval="1s",
                period=PERIOD,
                market_type="spot",
                cadence="daily",
                data_type="aggTrades",
            ),
            "expected_bytes": 123,
            "last_modified": "2024-01-03T00:00:00+00:00",
            "etag": "a" * 32,
            "checksum_expected_bytes": 99,
            "checksum_last_modified": "2024-01-03T00:00:01+00:00",
            "checksum_etag": "b" * 32,
        }
    )
    digest = "c" * 64

    class Response:
        content = f"{digest}  {Path(archive.url).name}\n".encode("ascii")
        headers = {
            "ETag": f'"{archive.checksum_etag}"',
            "Last-Modified": "Wed, 03 Jan 2024 00:00:01 GMT",
        }

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def iter_content(self, chunk_size):
            yield self.content

        @staticmethod
        def raise_for_status() -> None:
            return None

    class Session:
        @staticmethod
        def get(url, *, timeout, stream):
            assert url == f"{archive.url}.CHECKSUM"
            assert timeout == 10.0 and stream is True
            return Response()

    assert _fetch_verified_checksum(
        Session(), archive, timeout_seconds=10.0
    ) == digest
    Response.headers["ETag"] = '"different"'
    with pytest.raises(ValueError, match="ETag differs"):
        _fetch_verified_checksum(Session(), archive, timeout_seconds=10.0)


def test_round72_certificate_endpoints_match_exact_frozen_source_calendar():
    from simple_ai_trading.spot_perpetual_corpus import (
        validate_frozen_round72_certificate,
    )

    contract = load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH)
    certificate = {
        "schema_version": "spot-perpetual-corpus-certificate-v1",
        "research_round": 72,
        "inventory_sha256": contract.inventory_sha256,
        "status": "complete",
        "day_count": len(contract.days),
        "source_count": contract.expected_files,
        "symbol_count": len(contract.symbols),
        "flow_rows": contract.expected_rows,
        "compressed_bytes": contract.selected_compressed_bytes,
        "uncompressed_bytes": contract.selected_compressed_bytes * 2,
        "first_period": contract.days[0].period,
        "last_period": contract.days[-1].period,
        "manifest_fingerprint": "a" * 64,
        "source_fingerprint": "b" * 64,
    }
    assert certificate["last_period"] == "2026-06-22"
    admitted, _ = validate_frozen_round72_certificate(
        certificate, inventory_sha256=contract.inventory_sha256
    )
    assert admitted == certificate
    with pytest.raises(ValueError, match="corpus certificate"):
        validate_frozen_round72_certificate(
            certificate | {"last_period": "2026-06-01"},
            inventory_sha256=contract.inventory_sha256,
        )


def test_frozen_round72_inventory_hash_and_parse_use_one_exact_file_read(monkeypatch):
    original = Path.open
    reads = []

    def recording(path, *args, **kwargs):
        if path == INVENTORY_PATH:
            reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", recording)
    contract = load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH)
    assert contract.expected_files == 414
    assert reads == [INVENTORY_PATH]


@pytest.mark.parametrize(
    "document",
    [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e309}', b"[]", b"\xff", b" " * 1_048_577],
)
def test_frozen_round72_contract_rejects_noncanonical_or_oversized_json(
    tmp_path, document
):
    from simple_ai_trading import spot_perpetual_corpus as corpus

    path = tmp_path / "contract.json"
    path.write_bytes(document)
    with pytest.raises(ValueError, match="canonical JSON|JSON object"):
        corpus._read_object(path, "synthetic")


@pytest.mark.parametrize(
    "change",
    [
        {"expected_bytes": 10.0},
        {"expected_bytes": True},
        {"expected_bytes": "10"},
        {"checksum_expected_bytes": 4097},
        {"checksum_expected_bytes": 99.0},
        {"etag": 123},
        {"last_modified": True},
        {"symbol": 1},
    ],
)
def test_frozen_round72_archive_admits_native_text_and_sizes(change):
    mapping = {
        "market_type": "spot",
        "symbol": "BTCUSDT",
        "period": PERIOD,
        "url": archive_file_url(
            symbol="BTCUSDT",
            interval="1s",
            period=PERIOD,
            market_type="spot",
            cadence="daily",
            data_type="aggTrades",
        ),
        "expected_bytes": 10,
        "last_modified": "2024-01-03T00:00:00+00:00",
        "etag": "a" * 32,
        "checksum_expected_bytes": 99,
        "checksum_last_modified": "2024-01-03T00:00:01+00:00",
        "checksum_etag": "b" * 32,
    }
    assert FrozenFlowArchive.from_mapping(mapping).expected_bytes == 10
    with pytest.raises(ValueError, match="native"):
        FrozenFlowArchive.from_mapping(mapping | change)


@pytest.mark.parametrize("value", ["A" * 64, " " + "a" * 64, True, 0])
def test_round72_corpus_digest_admission_rejects_noncanonical_native_hash(value):
    from simple_ai_trading import spot_perpetual_corpus as corpus

    with pytest.raises(ValueError, match="lowercase SHA-256"):
        corpus._require_sha256(value, "synthetic")


def test_round72_corpus_provider_etag_and_utc_normalization_remain_native():
    from simple_ai_trading import spot_perpetual_corpus as corpus

    assert corpus._normalize_etag('"ABCD"', "synthetic") == "abcd"
    assert (
        corpus._canonical_utc("2024-01-03T01:00:00+01:00", "synthetic")
        == "2024-01-03T00:00:00+00:00"
    )
    with pytest.raises(ValueError):
        corpus._normalize_etag(1, "synthetic")
    with pytest.raises(ValueError):
        corpus._canonical_utc(False, "synthetic")


@pytest.mark.parametrize(
    "scope,field,value",
    [
        ("inventory", "round", 72.0),
        ("design", "round", 72.0),
        ("inventory", "complete_months", 69.0),
        ("source", "selected_files", 414.0),
        ("inventory", "excluded_month_count", False),
        ("day", "compressed_bytes", "coerce"),
        ("inventory", "selection_seed", True),
        ("inventory", "start_month", "2020-11"),
    ],
)
def test_frozen_round72_selection_rejects_rehashed_non_native_metadata(
    tmp_path, scope, field, value
):
    import json
    from simple_ai_trading.json_contract import canonical_json_sha256

    inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    design = json.loads(DESIGN_PATH.read_text(encoding="utf-8"))
    target = {
        "inventory": inventory,
        "design": design,
        "source": design["source_contract"],
        "day": inventory["selected_months"][0],
    }[scope]
    target[field] = float(target[field]) if value == "coerce" else value
    inventory.pop("inventory_sha256")
    inventory["inventory_sha256"] = canonical_json_sha256(inventory)
    inventory_path = tmp_path / "inventory.json"
    inventory_path.write_text(
        json.dumps(inventory, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    design["source_contract"]["inventory_canonical_sha256"] = inventory[
        "inventory_sha256"
    ]
    design["source_contract"]["inventory_file_sha256"] = hashlib.sha256(
        inventory_path.read_bytes()
    ).hexdigest()
    design.pop("design_sha256")
    design["design_sha256"] = canonical_json_sha256(design)
    design_path = tmp_path / "design.json"
    design_path.write_text(
        json.dumps(design, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Round 72"):
        load_frozen_round72_contract(design_path, inventory_path)


def test_round72_frozen_loader_rejects_structurally_valid_rehashed_alternate_design(
    tmp_path,
):
    import json
    from simple_ai_trading.json_contract import canonical_json_sha256

    design = json.loads(DESIGN_PATH.read_text(encoding="utf-8"))
    design["synthetic_note"] = "alternate metadata must not become a frozen source"
    design.pop("design_sha256")
    design["design_sha256"] = canonical_json_sha256(design)
    modified = tmp_path / "design.json"
    modified.write_text(json.dumps(design), encoding="utf-8")
    with pytest.raises(ValueError, match="original frozen selection"):
        load_frozen_round72_contract(modified, INVENTORY_PATH)


def test_round72_certificate_rejects_alternate_rehashed_inventory_identity():
    from simple_ai_trading.spot_perpetual_corpus import (
        validate_frozen_round72_certificate,
    )

    certificate = {
        "schema_version": "spot-perpetual-corpus-certificate-v1",
        "research_round": 72,
        "inventory_sha256": "f" * 64,
        "status": "complete",
        "day_count": 69,
        "source_count": 414,
        "symbol_count": 3,
        "flow_rows": 17_884_800,
        "compressed_bytes": 5_964_131_852,
        "uncompressed_bytes": 10_000_000_000,
        "first_period": "2020-10-19",
        "last_period": "2026-06-22",
        "manifest_fingerprint": "a" * 64,
        "source_fingerprint": "b" * 64,
    }
    with pytest.raises(ValueError, match="inventory identity"):
        validate_frozen_round72_certificate(certificate, inventory_sha256="f" * 64)


@pytest.mark.parametrize(
    "field,value",
    [
        ("symbols", "BTCUSDT"),
        ("symbols", ("BTCUSDT", "BTCUSDT")),
        ("symbols", (True,)),
        ("days", []),
        ("days", ()),
        ("inventory_sha256", "A" * 64),
        ("selected_compressed_bytes", True),
        ("selected_compressed_bytes", 1),
    ],
)
def test_frozen_native_contract_rejects_invalid_direct_fields(field, value):
    contract = load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH)
    with pytest.raises(ValueError):
        replace(contract, **{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("period", "20240102"),
        ("period", "invalid"),
        ("month", "2024-02"),
        ("selection_digest", "A" * 64),
        ("archives", []),
        ("archives", ()),
        ("compressed_bytes", 1),
    ],
)
def test_frozen_native_contract_rejects_invalid_day_fields(field, value):
    contract = load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH)
    with pytest.raises(ValueError):
        replace(contract, days=(replace(contract.days[0], **{field: value}),))


def test_frozen_native_contract_rejects_duplicate_days_and_wrong_archive_period():
    contract = load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH)
    day = contract.days[0]
    with pytest.raises(ValueError, match="chronological"):
        replace(contract, days=(day, day))
    archive = contract.days[1].archives[0]
    with pytest.raises(ValueError, match="archive differs"):
        replace(contract, days=(replace(day, archives=(archive, *day.archives[1:])),))


@pytest.mark.parametrize(
    "field,value",
    [
        ("symbols", "BTCUSDT"),
        ("symbols", (1,)),
        ("research_round", True),
        ("research_round", "72"),
        ("threads", 1.5),
        ("threads", 33),
        ("read_only", "false"),
        ("memory_limit", 4),
        ("memory_limit", "0GB"),
    ],
)
def test_native_store_controls_reject_coercions_before_open(tmp_path, field, value):
    with pytest.raises(ValueError):
        SpotPerpetualCorpusStore(tmp_path / "unused.duckdb", **{field: value})
    assert not list(tmp_path.iterdir())


def test_native_store_normalizes_valid_memory_without_opening(tmp_path):
    store = SpotPerpetualCorpusStore(tmp_path / "unused.duckdb", memory_limit=" 4gb ")
    assert store._warehouse.memory_limit == "4GB"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "field,value",
    [
        ("timeout_seconds", "120"),
        ("timeout_seconds", True),
        ("timeout_seconds", float("nan")),
        ("maximum_uncompressed_bytes", float(8 * 1024**3)),
        ("maximum_uncompressed_bytes", 2**63),
        ("progress", 1),
        ("session", object()),
    ],
)
def test_native_ingest_controls_fail_before_session_or_warehouse(
    tmp_path, monkeypatch, field, value
):
    from simple_ai_trading import spot_perpetual_corpus as corpus

    day = load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH).days[0]
    store = SpotPerpetualCorpusStore(tmp_path / "unused.duckdb")
    monkeypatch.setattr(
        corpus, "create_archive_http_session", lambda: pytest.fail("opened session")
    )
    with pytest.raises(ValueError):
        store.ingest_day(day, inventory_sha256="a" * 64, **{field: value})
    assert not list(tmp_path.iterdir())


def test_native_ingest_rejects_incomplete_day_before_session(tmp_path, monkeypatch):
    from simple_ai_trading import spot_perpetual_corpus as corpus

    day = load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH).days[0]
    invalid = replace(day, archives=())
    store = SpotPerpetualCorpusStore(tmp_path / "unused.duckdb")
    monkeypatch.setattr(
        corpus, "create_archive_http_session", lambda: pytest.fail("opened session")
    )
    with pytest.raises(ValueError, match="streams"):
        store.ingest_day(invalid, inventory_sha256="a" * 64)
    with pytest.raises(ValueError, match="streams"):
        store.certify_day(invalid, inventory_sha256="a" * 64)
    with pytest.raises(ValueError, match="streams"):
        store.commit_verified_day(invalid, inventory_sha256="a" * 64, sources=())
    assert not list(tmp_path.iterdir())


def test_native_ingest_rejects_read_only_mutation(tmp_path, monkeypatch):
    from simple_ai_trading import spot_perpetual_corpus as corpus

    monkeypatch.setattr(
        corpus, "create_archive_http_session", lambda: pytest.fail("opened session")
    )
    day = load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH).days[0]
    store = SpotPerpetualCorpusStore(tmp_path / "unused.duckdb", read_only=True)
    with pytest.raises(ValueError, match="read-only"):
        store.ingest_day(day, inventory_sha256="a" * 64)
    with pytest.raises(ValueError, match="read-only"):
        store.commit_verified_day(day, inventory_sha256="a" * 64, sources=())
    assert not list(tmp_path.iterdir())


def test_native_ingest_rejects_coercive_verified_source(tmp_path):
    day, sources = _verified_day(tmp_path)
    store = SpotPerpetualCorpusStore(tmp_path / "unused.duckdb")
    invalid = replace(sources[0], compressed_bytes=float(sources[0].compressed_bytes))
    with pytest.raises(ValueError, match="size"):
        store.commit_verified_day(
            day, inventory_sha256="a" * 64, sources=(invalid, *sources[1:])
        )
    with pytest.raises(ValueError, match="registered records"):
        store.commit_verified_day(
            day, inventory_sha256="a" * 64, sources=(object(), *sources[1:])
        )
    assert not store.path.exists()


def test_native_ingest_reuse_preserves_falsey_caller_session(tmp_path, monkeypatch):
    day = load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH).days[0]
    store = SpotPerpetualCorpusStore(tmp_path / "unused.duckdb")

    class Session:
        def __bool__(self):
            return False

        def get(self, *args, **kwargs):
            pytest.fail("reused day made a source request")

    reusable = dict(
        day_id="a" * 64,
        source_count=6,
        flow_rows=259200,
        compressed_bytes=day.compressed_bytes,
        uncompressed_bytes=day.compressed_bytes * 2,
        combined_flow_sha256="b" * 64,
    )
    from simple_ai_trading import spot_perpetual_corpus as corpus

    monkeypatch.setattr(
        corpus, "create_archive_http_session", lambda: pytest.fail("opened session")
    )
    monkeypatch.setattr(store, "_certify_day_or_none", lambda *args, **kwargs: reusable)
    result = store.ingest_day(day, inventory_sha256="c" * 64, session=Session())
    assert result.status == "skipped"


def test_native_ingest_generated_request_and_progress_path(tmp_path, monkeypatch):
    from simple_ai_trading import spot_perpetual_corpus as corpus

    day, sources = _verified_day(tmp_path)
    store = SpotPerpetualCorpusStore(
        tmp_path / "generated.duckdb",
        cache_root=tmp_path / "cache",
        memory_limit="512MB",
        threads=1,
    )
    by_url = {source.archive.url: source for source in sources}
    by_key = {
        (source.archive.market_type, source.archive.symbol): source
        for source in sources
    }
    events = []
    closed = []

    class Session:
        def get(self, *args, **kwargs):
            pytest.fail("unmocked request")

        def close(self):
            closed.append(True)

    def checksum(session, archive, *, timeout_seconds):
        assert timeout_seconds == 10
        return by_url[archive.url].expected_sha256

    def download(session, url, path, *, progress, **kwargs):
        source = by_url[url]
        assert kwargs["expected_etag"] == source.archive.etag
        assert kwargs["expected_last_modified"] == source.archive.last_modified
        progress("download", source.compressed_bytes, source.compressed_bytes)
        return source.compressed_bytes, source.source_sha256

    def aggregate(path, *, symbol, market_type, **kwargs):
        return by_key[(market_type, symbol)].flow

    monkeypatch.setattr(corpus, "create_archive_http_session", Session)
    monkeypatch.setattr(corpus, "_fetch_verified_checksum", checksum)
    monkeypatch.setattr(corpus, "_download_verified_archive", download)
    monkeypatch.setattr(corpus, "aggregate_trade_zip", aggregate)
    monkeypatch.setattr(store, "_certify_day_or_none", lambda *args, **kwargs: None)
    with store:
        result = store.ingest_day(
            day,
            inventory_sha256="a" * 64,
            timeout_seconds=10,
            progress=lambda *event: events.append(event),
        )
    assert result.status == "complete"
    assert len(events) == 24
    assert closed == [True]


def test_manifest_agreement_binds_both_certificates_to_source_identity_and_totals(
    tmp_path,
):
    day, sources = _verified_day(tmp_path)
    inventory = "a" * 64
    contract = FrozenFlowContract(
        design_sha256="b" * 64,
        inventory_sha256=inventory,
        inventory_file_sha256="c" * 64,
        selected_compressed_bytes=day.compressed_bytes,
        days=(day,),
    )
    with SpotPerpetualCorpusStore(
        tmp_path / "generated.duckdb", memory_limit="512MB", threads=1
    ) as store:
        store.commit_verified_day(day, inventory_sha256=inventory, sources=sources)
        conn = store.connect()
        certificate = store.certify_day(day, inventory_sha256=inventory)
        corpus = store.certify_corpus(contract)
        day_id = certificate["day_id"]
        for table, field, replacement, error in (
            (
                "spot_perpetual_flow_day_manifest",
                "combined_flow_sha256",
                "d" * 64,
                "fingerprint",
            ),
            ("spot_perpetual_flow_day_manifest", "uncompressed_bytes", 1, "totals"),
            ("spot_perpetual_flow_source_manifest", "etag", "different", "identity"),
            (
                "spot_perpetual_flow_source_manifest",
                "flow_sha256",
                "e" * 64,
                "fingerprint",
            ),
            ("spot_perpetual_flow_source_manifest", "source_rows", 0, "identity"),
            ("spot_perpetual_flow_source_manifest", "uncompressed_bytes", 1, "totals"),
            ("spot_perpetual_flow_day_manifest", "source_rows", 1, "totals"),
        ):
            # Each generated local mutation is reverted inside its transaction.
            conn.execute("BEGIN TRANSACTION")
            try:
                conn.execute(
                    f"UPDATE {table} SET {field} = ? WHERE day_id = ?",
                    [replacement, day_id],
                )
                for check in (
                    lambda: store.certify_day(day, inventory_sha256=inventory),
                    lambda: store.certify_corpus(contract),
                ):
                    with pytest.raises(ValueError, match=error):
                        check()
            finally:
                conn.execute("ROLLBACK")
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.execute(
                "DELETE FROM spot_perpetual_flow_source_manifest WHERE day_id = ? AND symbol = 'BTCUSDT'",
                [day_id],
            )
            with pytest.raises(ValueError, match="source-manifest cardinality"):
                store.certify_day(day, inventory_sha256=inventory)
            with pytest.raises(ValueError, match="source-manifest cardinality"):
                store.certify_corpus(contract)
        finally:
            conn.execute("ROLLBACK")
        assert store.certify_day(day, inventory_sha256=inventory) == certificate
        assert store.certify_corpus(contract) == corpus


def test_physical_invariants_reject_invalid_facts_in_day_and_corpus(tmp_path):
    day, sources = _verified_day(tmp_path)
    inventory = "a" * 64
    contract = FrozenFlowContract(
        design_sha256="b" * 64,
        inventory_sha256=inventory,
        inventory_file_sha256="c" * 64,
        selected_compressed_bytes=day.compressed_bytes,
        days=(day,),
    )
    with SpotPerpetualCorpusStore(
        tmp_path / "generated.duckdb", memory_limit="512MB", threads=1
    ) as store:
        result = store.commit_verified_day(
            day, inventory_sha256=inventory, sources=sources
        )
        conn = store.connect()
        certificate = store.certify_day(day, inventory_sha256=inventory)
        corpus = store.certify_corpus(contract)
        for field, value, second in (
            ("spot_quote_volume", float("inf"), DAY_START_MS),
            ("perpetual_maximum_aggregate_quote", float("nan"), DAY_START_MS),
            ("spot_aggressive_buy_quote", -1.0, DAY_START_MS),
            ("spot_aggregate_count", 2, DAY_START_MS),
            ("perpetual_constituent_trade_count", 3, DAY_START_MS),
            ("spot_close", float("inf"), DAY_START_MS),
            ("spot_base_volume", 1.0, DAY_START_MS + 1000),
            ("perpetual_last_trade_age_seconds", 0, DAY_START_MS + 1000),
            ("spot_close", 999.0, DAY_START_MS + 1000),
        ):
            conn.execute("BEGIN TRANSACTION")
            try:
                conn.execute(
                    f"UPDATE spot_perpetual_flow_1s SET {field} = ? WHERE day_id = ? AND symbol = 'BTCUSDT' AND second_ms = ?",
                    [value, result.day_id, second],
                )
                with pytest.raises(ValueError, match="physical spot/perpetual rows"):
                    store.certify_day(day, inventory_sha256=inventory)
                with pytest.raises(ValueError, match="fact partition"):
                    store.certify_corpus(contract)
            finally:
                conn.execute("ROLLBACK")
        assert store.certify_day(day, inventory_sha256=inventory) == certificate
        assert store.certify_corpus(contract) == corpus


def test_exact_fact_hash_reconstructs_retained_streams_and_audit(tmp_path):
    day, sources = _verified_day(tmp_path, first_trade_offset_ms=2000)
    inventory = "a" * 64
    contract = FrozenFlowContract(
        design_sha256="b" * 64,
        inventory_sha256=inventory,
        inventory_file_sha256="c" * 64,
        selected_compressed_bytes=day.compressed_bytes,
        days=(day,),
    )
    with SpotPerpetualCorpusStore(
        tmp_path / "generated.duckdb", memory_limit="512MB", threads=1
    ) as store:
        result = store.commit_verified_day(
            day, inventory_sha256=inventory, sources=sources
        )
        day_certificate = store.certify_day(day, inventory_sha256=inventory)
        corpus_certificate = store.certify_corpus(contract)
        assert (
            store.certify_corpus(contract, verify_fingerprints=True)
            == corpus_certificate
        )
        with pytest.raises(ValueError, match="native boolean"):
            store.certify_corpus(contract, verify_fingerprints="true")
        conn = store.connect()
        for query in (
            "UPDATE spot_perpetual_flow_1s SET spot_open = 101, spot_high = 101, spot_low = 101, spot_close = 101 WHERE day_id = ? AND symbol = 'BTCUSDT' AND spot_close IS NOT NULL",
            "UPDATE spot_perpetual_flow_source_manifest SET member_name = 'synthetic-other.csv' WHERE day_id = ?",
        ):
            conn.execute("BEGIN TRANSACTION")
            try:
                conn.execute(query, [result.day_id])
                assert store.certify_corpus(contract) == corpus_certificate
                with pytest.raises(ValueError, match="retained fact fingerprint"):
                    store.certify_day(day, inventory_sha256=inventory)
                with pytest.raises(ValueError, match="retained fact fingerprint"):
                    store.certify_corpus(contract, verify_fingerprints=True)
            finally:
                conn.execute("ROLLBACK")
        assert store.certify_day(day, inventory_sha256=inventory) == day_certificate


def test_exact_fact_hash_rejects_malformed_bounded_fetch():
    import numpy as np
    from simple_ai_trading import spot_perpetual_corpus as corpus

    day = load_frozen_round72_contract(DESIGN_PATH, INVENTORY_PATH).days[0]
    row = ["a" * 64, "b" * 64, "spot", "BTCUSDT"] + [1] * 26

    class Conn:
        def execute(self, query, values):
            return self

        def fetchnumpy(self):
            return self.result

    conn = Conn()
    conn.result = {}
    with pytest.raises(ValueError, match="population differs"):
        corpus._verify_retained_flow_fingerprints(conn, day, "a" * 64, [tuple(row)])
    cols = (
        "second_ms",
        *(
            f"{prefix}_{field}"
            for prefix in ("spot", "perpetual")
            for field in corpus._FLOW_FACT_FIELDS
        ),
    )
    conn.result = {key: np.zeros(SECONDS_PER_DAY) for key in cols}
    conn.result["second_ms"] = np.ma.masked_all(SECONDS_PER_DAY, dtype=np.int64)
    with pytest.raises(ValueError, match="missing values"):
        corpus._verify_retained_flow_fingerprints(conn, day, "a" * 64, [tuple(row)])


def test_development_loaded_flow_binds_exact_native_inputs_without_fact_replay(
    tmp_path,
):
    from simple_ai_trading import price_discovery_dataset as dataset

    day, sources = _verified_day(tmp_path)
    inventory = "a" * 64
    with SpotPerpetualCorpusStore(
        tmp_path / "generated.duckdb", memory_limit="512MB", threads=1
    ) as store:
        result = store.commit_verified_day(
            day, inventory_sha256=inventory, sources=sources
        )
        flows = dataset._load_flow_day(store, day, inventory_sha256=inventory)
        seconds = {symbol: sources[0].flow.second_ms for symbol in FLOW_SYMBOLS}
        with pytest.raises(ValueError, match="stream population"):
            store.verify_loaded_day_fingerprints(
                day,
                inventory_sha256=inventory,
                seconds_by_symbol={},
                flow_by_stream=flows,
            )
        invalid = dict(flows)
        invalid[("spot", "BTCUSDT")] = {}
        with pytest.raises(ValueError, match="fingerprint fields"):
            store.verify_loaded_day_fingerprints(
                day,
                inventory_sha256=inventory,
                seconds_by_symbol=seconds,
                flow_by_stream=invalid,
            )
        conn = store.connect()
        conn.execute(
            "UPDATE spot_perpetual_flow_1s SET spot_open = 101, spot_high = 101, spot_low = 101, spot_close = 101 WHERE day_id = ? AND symbol = 'BTCUSDT'",
            [result.day_id],
        )
        with pytest.raises(ValueError, match="retained fact fingerprint"):
            dataset._load_flow_day(store, day, inventory_sha256=inventory)


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_warehouse_connection_lifecycle_corpus_schema_admission_releases_owned_connection(
    tmp_path, cleanup_fails
):
    class Connection:
        def execute(self, query):
            return self

        def fetchall(self):
            return []

    class Warehouse:
        closed = False

        def connect(self):
            return Connection()

        def close(self):
            self.closed = True
            if cleanup_fails:
                raise OSError("synthetic corpus close failure")

    store = SpotPerpetualCorpusStore(tmp_path / "generated.duckdb", read_only=True)
    store._warehouse = Warehouse()
    with pytest.raises(ValueError, match="schema is missing") as caught:
        store.connect()
    assert store._warehouse.closed and not store._schema_ready
    if cleanup_fails:
        assert "synthetic corpus close failure" in caught.value.__notes__[0]
    store._schema_ready = True
    if cleanup_fails:
        with pytest.raises(OSError):
            store.close()
    else:
        store.close()
    assert not store._schema_ready


def test_archive_native_download_keeps_unowned_failed_cache_evidence(
    tmp_path, monkeypatch
):
    from simple_ai_trading import spot_perpetual_corpus as corpus

    day, sources = _verified_day(tmp_path)
    store = SpotPerpetualCorpusStore(
        tmp_path / "unused.duckdb", cache_root=tmp_path / "cache"
    )
    path = store._cache_path(day.archives[0])
    path.parent.mkdir(parents=True)
    path.write_bytes(b"prior cache evidence")
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(b"unowned partial evidence")
    monkeypatch.setattr(store, "_certify_day_or_none", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        corpus,
        "_fetch_verified_checksum",
        lambda *args, **kwargs: sources[0].expected_sha256,
    )

    def reject(*args, **kwargs):
        raise ValueError("synthetic download rejection")

    monkeypatch.setattr(corpus, "_download_verified_archive", reject)

    class Session:
        def get(self, *args, **kwargs):
            pytest.fail("unapproved request")

    with pytest.raises(ValueError, match="synthetic download rejection"):
        store.ingest_day(day, inventory_sha256="a" * 64, session=Session())
    assert path.read_bytes() == b"prior cache evidence"
    assert partial.read_bytes() == b"unowned partial evidence"
