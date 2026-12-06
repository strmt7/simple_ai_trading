from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path

import pytest

from simple_ai_trading.binance_archive import (
    ArchiveListingItem,
    archive_file_url,
)
from simple_ai_trading.polymarket_btc_history import (
    build_polymarket_btc_history_inventory,
    load_polymarket_btc_history_contract,
)
from tools.ingest_polymarket_btc_history import (
    DEFAULT_STATUS_OUTPUT,
    _select_ingestion_batch,
    _status_artifact,
    _validate_status_destination,
    _write_status_artifact,
)
from simple_ai_trading.spot_perpetual_corpus import FrozenFlowDay


ROOT = Path(__file__).parents[1]
INGESTION_STATUS = (
    ROOT
    / "docs"
    / "model-research"
    / "polymarket"
    / "round-015-btc-5m-history-ingestion-status.json"
)


def _day(period: str, compressed_bytes: int) -> FrozenFlowDay:
    return FrozenFlowDay(
        month=period[:7],
        period=period,
        selection_digest="0" * 64,
        compressed_bytes=compressed_bytes,
        archives=(),
    )


def test_history_batch_respects_frozen_compressed_byte_budget() -> None:
    days = (
        _day("2026-02-12", 40),
        _day("2026-02-13", 60),
        _day("2026-02-14", 1),
    )

    selected, planned_bytes = _select_ingestion_batch(
        days,
        completed_periods=frozenset(),
        maximum_days=0,
        maximum_compressed_bytes=100,
    )

    assert tuple(day.period for day in selected) == (
        "2026-02-12",
        "2026-02-13",
    )
    assert planned_bytes == 100


def test_history_batch_excludes_completed_days_from_limits() -> None:
    days = (
        _day("2026-02-12", 90),
        _day("2026-02-13", 40),
        _day("2026-02-14", 50),
        _day("2026-02-15", 20),
    )

    selected, planned_bytes = _select_ingestion_batch(
        days,
        completed_periods=frozenset({"2026-02-12"}),
        maximum_days=2,
        maximum_compressed_bytes=100,
    )

    assert tuple(day.period for day in selected) == (
        "2026-02-13",
        "2026-02-14",
    )
    assert planned_bytes == 90


def test_history_batch_allows_one_oversized_day_for_progress() -> None:
    days = (
        _day("2026-02-12", 101),
        _day("2026-02-13", 1),
    )

    selected, planned_bytes = _select_ingestion_batch(
        days,
        completed_periods=frozenset(),
        maximum_days=0,
        maximum_compressed_bytes=100,
    )

    assert tuple(day.period for day in selected) == ("2026-02-12",)
    assert planned_bytes == 101


def test_history_batch_zero_limits_selects_every_pending_day() -> None:
    days = (
        _day("2026-02-12", 40),
        _day("2026-02-13", 60),
    )

    selected, planned_bytes = _select_ingestion_batch(
        days,
        completed_periods=frozenset({"2026-02-12"}),
        maximum_days=0,
        maximum_compressed_bytes=0,
    )

    assert tuple(day.period for day in selected) == ("2026-02-13",)
    assert planned_bytes == 60


def _item(market_type: str, period: str, index: int) -> ArchiveListingItem:
    url = archive_file_url(
        symbol="BTCUSDT",
        interval="1s",
        period=period,
        market_type=market_type,
        cadence="daily",
        data_type="aggTrades",
    )
    return ArchiveListingItem(
        url=url,
        key=Path(url).name,
        period=period,
        size_bytes=1_000 + index,
        last_modified="2026-02-14T00:00:00+00:00",
        etag=f"{index + 1:032x}",
        checksum_size_bytes=99,
        checksum_last_modified="2026-02-14T00:00:01+00:00",
        checksum_etag=f"{index + 11:032x}",
    )


def test_btc_history_inventory_is_contiguous_target_blind_and_loadable(
    tmp_path: Path,
) -> None:
    periods = ("2026-02-12", "2026-02-13")
    listings = {
        market_type: tuple(
            _item(market_type, period, market_index * 10 + period_index)
            for period_index, period in enumerate(periods)
        )
        for market_index, market_type in enumerate(("spot", "futures"))
    }
    artifact = build_polymarket_btc_history_inventory(
        listings,
        first_day=periods[0],
        last_day=periods[-1],
        observed_at_utc=datetime(2026, 2, 14, tzinfo=UTC).isoformat(),
    )
    path = tmp_path / "inventory.json"
    path.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    contract = load_polymarket_btc_history_contract(path)

    assert artifact["range"]["day_count"] == 2
    assert artifact["source_count"] == 4
    assert artifact["storage_policy"]["raw_archive_retained"] is False
    assert artifact["training_authority"] is False
    assert artifact["trading_authority"] is False
    assert contract.symbols == ("BTCUSDT",)
    assert contract.expected_files == 4
    assert contract.expected_rows == 2 * 86_400
    assert tuple(day.period for day in contract.days) == periods


def test_btc_history_inventory_rejects_any_missing_official_day() -> None:
    listings = {
        "spot": (
            _item("spot", "2026-02-12", 0),
            _item("spot", "2026-02-13", 1),
        ),
        "futures": (_item("futures", "2026-02-12", 2),),
    }
    with pytest.raises(ValueError, match="misses 1 days"):
        build_polymarket_btc_history_inventory(
            listings,
            first_day="2026-02-12",
            last_day="2026-02-13",
            observed_at_utc="2026-02-14T00:00:00Z",
        )


def test_tracked_ingestion_status_is_integral_and_non_authoritative() -> None:
    status = json.loads(INGESTION_STATUS.read_text(encoding="utf-8"))
    claimed = status.pop("artifact_sha256")
    canonical = json.dumps(
        status,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("ascii")

    assert hashlib.sha256(canonical).hexdigest() == claimed
    assert (
        status["completed_days"] + status["remaining_days"] == status["expected_days"]
    )
    assert status["flow_rows"] == status["completed_days"] * 86_400
    assert status["archive_cache_files"] == 0
    assert status["raw_archive_retained"] is False
    assert status["dataset_frozen"] is False
    assert status["model_training_started"] is False
    assert status["test_targets_accessed"] is False
    assert status["profitability_claim"] is False
    assert status["paper_authority"] is False
    assert status["live_authority"] is False


def test_ingestion_status_publisher_is_atomic_hashed_and_non_authoritative(
    tmp_path: Path,
) -> None:
    database = ROOT / "data" / f"{tmp_path.name}-history-status.duckdb"
    database.parent.mkdir(parents=True, exist_ok=True)
    database.write_bytes(b"database")
    cache = tmp_path / "cache"
    cache.mkdir()
    output = tmp_path / "status.json"
    try:
        artifact = _status_artifact(
            status={
                "expected_days": 154,
                "completed_days": 3,
                "remaining_days": 151,
                "flow_rows": 259_200,
                "compressed_source_bytes": 1234,
                "first_completed_day": "2026-02-12",
                "last_completed_day": "2026-02-14",
                "raw_archive_retained": False,
            },
            latest_batch=(
                {
                    "period": "2026-02-12",
                    "source_count": 2,
                    "flow_rows": 86_400,
                    "compressed_bytes": 400,
                    "combined_flow_sha256": "1" * 64,
                },
                {
                    "period": "2026-02-13",
                    "source_count": 2,
                    "flow_rows": 86_400,
                    "compressed_bytes": 410,
                    "combined_flow_sha256": "2" * 64,
                },
                {
                    "period": "2026-02-14",
                    "source_count": 2,
                    "flow_rows": 86_400,
                    "compressed_bytes": 424,
                    "combined_flow_sha256": "3" * 64,
                },
            ),
            inventory_path=ROOT
            / "docs"
            / "model-research"
            / "polymarket"
            / "round-015-btc-5m-full-history-inventory-v1.json",
            inventory_sha256="4" * 64,
            database_path=database,
            cache_root=cache,
            generated_at_utc="2026-07-30T03:00:00Z",
        )
        _write_status_artifact(output, artifact)
        restored = json.loads(output.read_text(encoding="utf-8"))
    finally:
        database.unlink(missing_ok=True)

    claimed = restored.pop("artifact_sha256")
    canonical = json.dumps(
        restored,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("ascii")
    assert hashlib.sha256(canonical).hexdigest() == claimed
    assert restored["completed_days"] == 3
    assert restored["latest_batch"][-1]["period"] == "2026-02-14"
    assert restored["database_bytes"] == 8
    assert restored["archive_cache_files"] == 0
    assert restored["dataset_frozen"] is False
    assert not tuple(tmp_path.glob(".*.tmp"))


def test_ingestion_status_publisher_rejects_retained_archive(
    tmp_path: Path,
) -> None:
    database = ROOT / "data" / f"{tmp_path.name}-history-cache.duckdb"
    database.parent.mkdir(parents=True, exist_ok=True)
    database.write_bytes(b"database")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "stale.zip").write_bytes(b"archive")
    try:
        with pytest.raises(ValueError, match="archive cache is not empty"):
            _status_artifact(
                status={
                    "expected_days": 1,
                    "completed_days": 1,
                    "remaining_days": 0,
                    "flow_rows": 86_400,
                    "compressed_source_bytes": 10,
                    "first_completed_day": "2026-02-12",
                    "last_completed_day": "2026-02-12",
                    "raw_archive_retained": False,
                },
                latest_batch=(
                    {
                        "period": "2026-02-12",
                        "source_count": 2,
                        "flow_rows": 86_400,
                        "compressed_bytes": 10,
                        "combined_flow_sha256": "5" * 64,
                    },
                ),
                inventory_path=ROOT
                / "docs"
                / "model-research"
                / "polymarket"
                / "round-015-btc-5m-full-history-inventory-v1.json",
                inventory_sha256="6" * 64,
                database_path=database,
                cache_root=cache,
                generated_at_utc="2026-07-30T03:00:00Z",
            )
    finally:
        database.unlink(missing_ok=True)


def test_ingestion_status_publisher_rejects_inconsistent_evidence(
    tmp_path: Path,
) -> None:
    database = ROOT / "data" / f"{tmp_path.name}-history-invalid.duckdb"
    database.parent.mkdir(parents=True, exist_ok=True)
    database.write_bytes(b"database")
    cache = tmp_path / "cache"
    cache.mkdir()
    base_status = {
        "expected_days": 2,
        "completed_days": 2,
        "remaining_days": 0,
        "flow_rows": 172_800,
        "compressed_source_bytes": 20,
        "first_completed_day": "2026-02-12",
        "last_completed_day": "2026-02-13",
        "raw_archive_retained": False,
    }
    base_latest = (
        {
            "period": "2026-02-12",
            "source_count": 2,
            "flow_rows": 86_400,
            "compressed_bytes": 10,
            "combined_flow_sha256": "7" * 64,
        },
        {
            "period": "2026-02-13",
            "source_count": 2,
            "flow_rows": 86_400,
            "compressed_bytes": 10,
            "combined_flow_sha256": "8" * 64,
        },
    )

    def build(
        *,
        status: dict[str, object] | None = None,
        latest: tuple[dict[str, object], ...] | None = None,
        inventory: Path | None = None,
    ) -> dict[str, object]:
        return _status_artifact(
            status=base_status if status is None else status,
            latest_batch=base_latest if latest is None else latest,
            inventory_path=(
                ROOT
                / "docs"
                / "model-research"
                / "polymarket"
                / "round-015-btc-5m-full-history-inventory-v1.json"
                if inventory is None
                else inventory
            ),
            inventory_sha256="9" * 64,
            database_path=database,
            cache_root=cache,
            generated_at_utc="2026-07-30T03:00:00Z",
        )

    try:
        with pytest.raises(ValueError, match="day arithmetic"):
            build(status={**base_status, "remaining_days": 1})
        with pytest.raises(ValueError, match="row arithmetic"):
            build(status={**base_status, "flow_rows": 1})
        with pytest.raises(ValueError, match="batch count differs"):
            build(latest=())
        with pytest.raises(ValueError, match="batch count differs"):
            build(latest=base_latest + base_latest)
        with pytest.raises(ValueError, match="chronology differs"):
            build(latest=tuple(reversed(base_latest)))
        with pytest.raises(ValueError, match="manifest differs"):
            build(
                latest=(
                    {
                        **base_latest[0],
                        "combined_flow_sha256": "not-a-digest",
                    },
                    base_latest[1],
                )
            )
        with pytest.raises(ValueError, match="does not reach status end"):
            build(status={**base_status, "last_completed_day": "2026-02-14"})
        with pytest.raises(ValueError, match="must remain inside"):
            build(inventory=ROOT.resolve().parent / "outside-inventory.json")

        database.write_bytes(b"")
        with pytest.raises(ValueError, match="database is empty"):
            build()
    finally:
        database.unlink(missing_ok=True)


def test_ingestion_status_writer_rejects_symlink(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.json"
    target.write_text("{}\n", encoding="utf-8")
    link = tmp_path / "status.json"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    with pytest.raises(ValueError, match="cannot be a symlink"):
        _write_status_artifact(link, {"artifact_sha256": "a" * 64})


def test_canonical_status_rejects_custom_data_paths(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="requires canonical"):
        _validate_status_destination(
            output=DEFAULT_STATUS_OUTPUT,
            inventory=tmp_path / "inventory.json",
            database=ROOT / "data" / "custom.duckdb",
            cache_root=ROOT / "data" / "custom-cache",
        )

    _validate_status_destination(
        output=tmp_path / "custom-status.json",
        inventory=tmp_path / "inventory.json",
        database=tmp_path / "custom.duckdb",
        cache_root=tmp_path / "custom-cache",
    )


def _generated_history_inventory():
    periods = ("2026-02-12", "2026-02-13")
    listings = {
        market: tuple(
            _item(market, period, i + offset * 10) for i, period in enumerate(periods)
        )
        for offset, market in enumerate(("spot", "futures"))
    }
    return build_polymarket_btc_history_inventory(
        listings,
        first_day=periods[0],
        last_day=periods[-1],
        observed_at_utc="2026-02-14T00:00:00Z",
    )


def test_btc_history_single_read_binds_exact_decoded_bytes(tmp_path, monkeypatch):
    path = tmp_path / "inventory.json"
    raw = (json.dumps(_generated_history_inventory(), indent=2) + "\n").encode("utf-8")
    path.write_bytes(raw)
    original = Path.open
    reads = []

    def observed(file, *args, **kwargs):
        if file == path:
            reads.append(args)
        return original(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observed)
    contract = load_polymarket_btc_history_contract(path)
    assert contract.inventory_file_sha256 == hashlib.sha256(raw).hexdigest()
    assert len(reads) == 1


@pytest.mark.parametrize(
    "raw", [b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":1e999}', b"[]", b"\xff"]
)
def test_btc_history_strict_read_rejects_ambiguous_or_nonfinite_json(tmp_path, raw):
    path = tmp_path / "inventory.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        load_polymarket_btc_history_contract(path)


def test_btc_history_strict_read_is_bounded_and_noncoercive(tmp_path, monkeypatch):
    from simple_ai_trading import polymarket_btc_history as history

    path = tmp_path / "inventory.json"
    with pytest.raises(ValueError, match="not readable"):
        load_polymarket_btc_history_contract(path)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="size"):
        load_polymarket_btc_history_contract(path)
    artifact = _generated_history_inventory()
    artifact["artifact_sha256"] = artifact["artifact_sha256"].upper()
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="integrity"):
        load_polymarket_btc_history_contract(path)
    monkeypatch.setattr(history, "_MAX_INVENTORY_BYTES", 10)
    with pytest.raises(ValueError, match="size"):
        load_polymarket_btc_history_contract(path)


@pytest.mark.parametrize(
    "mutation",
    [
        "round",
        "storage",
        "resolution",
        "purpose",
        "created",
        "range_count",
        "range_length",
        "day_bytes",
        "day_digest",
        "archive_order",
        "source_count",
        "total_bytes",
        "extra_field",
    ],
)
def test_btc_history_native_selection_rejects_rehashed_contract_drift(
    tmp_path, mutation
):
    from simple_ai_trading.json_contract import canonical_json_sha256

    artifact = _generated_history_inventory()
    artifact.pop("artifact_sha256")
    if mutation == "round":
        artifact["research_round"] = 15.0
    elif mutation == "storage":
        artifact["storage_policy"]["maximum_concurrent_archive_days"] = True
    elif mutation == "resolution":
        artifact["storage_policy"]["persisted_resolution"] = "daily"
    elif mutation == "purpose":
        artifact["purpose"] = "other"
    elif mutation == "created":
        artifact["created_at_utc"] = "2026-02-14"
    elif mutation == "range_count":
        artifact["range"]["day_count"] = 2.0
    elif mutation == "range_length":
        artifact["range"]["last_day"] = "2026-02-14"
    elif mutation == "day_bytes":
        artifact["days"][0]["compressed_bytes"] = float(
            artifact["days"][0]["compressed_bytes"]
        )
    elif mutation == "day_digest":
        artifact["days"][0]["selection_digest"] = "a" * 64
    elif mutation == "archive_order":
        artifact["days"][0]["archives"].reverse()
    elif mutation == "source_count":
        artifact["source_count"] = 4.0
    elif mutation == "total_bytes":
        artifact["selected_compressed_bytes"] = float(
            artifact["selected_compressed_bytes"]
        )
    else:
        artifact["days"][0]["extra"] = 1
    artifact["artifact_sha256"] = canonical_json_sha256(artifact)
    path = tmp_path / "inventory.json"
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError):
        load_polymarket_btc_history_contract(path)


def test_btc_history_native_selection_bounds_and_exact_static_contract(tmp_path):
    from simple_ai_trading import polymarket_btc_history as history
    from datetime import date

    with pytest.raises(ValueError, match="day budget"):
        history._days(date(1900, 1, 1), date(2000, 1, 1))
    with pytest.raises(ValueError, match="native"):
        history._parse_day(20260212, name="day")
    path = (
        ROOT
        / "docs/model-research/polymarket/round-015-btc-5m-full-history-inventory-v1.json"
    )
    contract = load_polymarket_btc_history_contract(path)
    assert len(contract.days) == 154
    assert (contract.days[0].period, contract.days[-1].period) == (
        "2026-02-12",
        "2026-07-15",
    )
    assert (
        contract.inventory_sha256
        == "f68c0dc7709c98f342d04bacbd1b120c87ee07712ab0aeedbb3e1915cb8e77e2"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("size_bytes", 1000.0),
        ("checksum_size_bytes", True),
        ("checksum_size_bytes", 4097),
        ("etag", 123),
        ("last_modified", None),
        ("url", 1),
    ],
)
def test_btc_history_native_listings_reject_coercive_provider_metadata(field, value):
    from dataclasses import replace

    period = "2026-02-12"
    listings = {
        "spot": (replace(_item("spot", period, 0), **{field: value}),),
        "futures": (_item("futures", period, 1),),
    }
    with pytest.raises(ValueError):
        build_polymarket_btc_history_inventory(
            listings,
            first_day=period,
            last_day=period,
            observed_at_utc="2026-02-14T00:00:00Z",
        )


def test_btc_history_native_listings_reject_nonrecord_duplicate_and_invalid_population():
    period = "2026-02-12"
    spot = _item("spot", period, 0)
    futures = _item("futures", period, 1)
    options = dict(
        first_day=period, last_day=period, observed_at_utc="2026-02-14T00:00:00Z"
    )
    for listings in (
        None,
        {"spot": "not records", "futures": (futures,)},
        {"spot": (object(),), "futures": (futures,)},
        {"spot": (spot, spot), "futures": (futures,)},
    ):
        with pytest.raises(ValueError):
            build_polymarket_btc_history_inventory(listings, **options)
    extra = _item("spot", "2026-02-13", 2)
    selected = build_polymarket_btc_history_inventory(
        {"spot": (extra, spot), "futures": (futures,)},
        **options,
    )
    assert selected["range"]["day_count"] == 1
    assert selected["days"][0]["archives"][0]["expected_bytes"] == spot.size_bytes


@pytest.mark.parametrize(
    "kind", ["same", "hardlink", "wal", "lock", "cache_child", "cache_file", "symlink"]
)
def test_history_paths_protect_source_database_companions_and_cache(tmp_path, kind):
    import os

    inventory = tmp_path / "inventory.json"
    database = tmp_path / "warehouse.duckdb"
    cache = tmp_path / "cache"
    output = tmp_path / "status.json"
    inventory.write_bytes(b"synthetic-source")
    database.write_bytes(b"synthetic-database")
    if kind == "same":
        output = inventory
    elif kind == "hardlink":
        os.link(database, output)
    elif kind == "wal":
        output = database.with_name(database.name + ".wal")
    elif kind == "lock":
        output = database.with_name(database.name + ".writer.lock")
    elif kind == "cache_child":
        output = cache / "status.json"
    elif kind == "symlink":
        try:
            output.symlink_to(inventory)
        except OSError as exc:
            pytest.skip(f"symlink creation unavailable: {exc}")
    else:
        cache.write_bytes(b"not-a-directory")
    with pytest.raises(ValueError):
        _validate_status_destination(
            output=output, inventory=inventory, database=database, cache_root=cache
        )
    assert inventory.read_bytes() == b"synthetic-source"
    assert database.read_bytes() == b"synthetic-database"


def test_history_atomic_writer_reuses_synced_shared_bytes_and_retains_prior_on_failure(
    tmp_path, monkeypatch
):
    from tools import ingest_polymarket_btc_history as runner

    output = tmp_path / "status.json"
    output.write_bytes(b"prior")
    observed = []

    def reject(path, payload):
        observed.append((path, payload))
        raise OSError("synthetic write failure")

    monkeypatch.setattr(runner, "write_bytes_atomic", reject, raising=False)
    with pytest.raises(OSError, match="synthetic write failure"):
        runner._write_status_artifact(output, {"count": 1})
    assert observed == [(output, b'{\n  "count": 1\n}\n')]
    assert output.read_bytes() == b"prior"


def test_native_status_rejects_coercion_timestamps_and_reconciles_complete_batch(
    tmp_path,
):
    status = {
        "expected_days": 1,
        "completed_days": 1,
        "remaining_days": 0,
        "flow_rows": 86400,
        "compressed_source_bytes": 10,
        "first_completed_day": "2026-02-12",
        "last_completed_day": "2026-02-12",
        "raw_archive_retained": False,
    }
    latest = (
        {
            "period": "2026-02-12",
            "source_count": 2,
            "flow_rows": 86400,
            "compressed_bytes": 10,
            "combined_flow_sha256": "a" * 64,
        },
    )
    args = dict(
        latest_batch=latest,
        inventory_path=ROOT / "inventory.json",
        inventory_sha256="b" * 64,
        database_path=tmp_path / "not-opened.duckdb",
        cache_root=tmp_path / "cache",
        generated_at_utc="2026-02-14T00:00:00Z",
    )
    for change in (
        {"completed_days": 1.0},
        {"expected_days": True},
        {"compressed_source_bytes": 11},
        {"first_completed_day": "20260212"},
        {"first_completed_day": "2026-02-13"},
        {"raw_archive_retained": 0},
        {"first_completed_day": 20260212},
    ):
        with pytest.raises(ValueError):
            _status_artifact(status=status | change, **args)
    for change in (
        {"source_count": 2.0},
        {"compressed_bytes": 11},
        {"period": "2026-02-30"},
        {"extra": 1},
    ):
        with pytest.raises(ValueError):
            _status_artifact(
                status=status, **(args | {"latest_batch": (latest[0] | change,)})
            )
    for change in (
        {"inventory_sha256": "B" * 64},
        {"generated_at_utc": 1},
        {"generated_at_utc": "badZ"},
        {"generated_at_utc": "2026-02-14T00:00:00.000Z"},
    ):
        with pytest.raises(ValueError):
            _status_artifact(status=status, **(args | change))
    empty = status | {
        "completed_days": 0,
        "remaining_days": 1,
        "flow_rows": 0,
        "compressed_source_bytes": 0,
        "first_completed_day": None,
        "last_completed_day": None,
    }
    with pytest.raises(ValueError, match="empty completed"):
        _status_artifact(
            status=empty | {"first_completed_day": "2026-02-12"},
            **(args | {"latest_batch": ()}),
        )
    with pytest.raises(ValueError, match="status start"):
        _status_artifact(status=status | {"first_completed_day": "2026-02-11"}, **args)
    database = ROOT / "data" / f"{tmp_path.name}-empty-history.duckdb"
    database.parent.mkdir(parents=True, exist_ok=True)
    database.write_bytes(b"generated")
    try:
        artifact = _status_artifact(
            status=empty, **(args | {"latest_batch": (), "database_path": database})
        )
        assert artifact["completed_days"] == 0 and artifact["latest_batch"] == []
    finally:
        database.unlink(missing_ok=True)


def test_history_native_batch_rejects_non_native_limits_and_day_populations():
    options = dict(
        completed_periods=frozenset(), maximum_days=0, maximum_compressed_bytes=0
    )
    day = _day("2026-02-12", 10)
    for change in (
        {"maximum_days": True},
        {"maximum_days": 1.0},
        {"maximum_compressed_bytes": -1},
        {"completed_periods": []},
        {"completed_periods": frozenset({"wrong"})},
    ):
        with pytest.raises(ValueError):
            _select_ingestion_batch((day,), **(options | change))
    for days in ([day], (day, day), (_day("2026-02-12", 1.0),), (object(),)):
        with pytest.raises(ValueError):
            _select_ingestion_batch(days, **options)
    with pytest.raises(ValueError, match="planned compressed bytes"):
        _select_ingestion_batch(
            (_day("2026-02-12", 2**63 - 1), _day("2026-02-13", 1)),
            **options,
        )


def test_history_native_runtime_and_progress_preserve_first_completed_and_retry(
    monkeypatch,
):
    from types import SimpleNamespace
    from tools import ingest_polymarket_btc_history as runner

    options = dict(
        phase="run",
        maximum_days=0,
        maximum_compressed_bytes=0,
        period="",
        timeout_seconds=10,
        threads=1,
        memory_limit="4GB",
    )
    runner._validate_runtime(SimpleNamespace(**options))
    for change in (
        {"phase": "bad"},
        {"maximum_days": True},
        {"period": 20260212},
        {"period": "2026-02-12", "maximum_days": 1},
        {"period": "bad"},
        {"timeout_seconds": float("nan")},
        {"threads": 1.5},
        {"memory_limit": 4},
    ):
        with pytest.raises(ValueError):
            runner._validate_runtime(SimpleNamespace(**(options | change)))
    observed = []
    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: 0.0))
    monkeypatch.setattr(
        runner, "_emit", lambda event, **fields: observed.append((event, fields))
    )
    progress = runner._HistoryProgress("2026-02-12")
    progress("download", 0, 10)
    progress("download", 1, 10)
    progress("download", 10, 10)
    assert [item[1]["current"] for item in observed] == [0, 10]
    for values in ((1, 1, 2), ("download", 1.0, 2), ("download", 3, 2)):
        with pytest.raises(ValueError):
            progress(*values)

    def reject(*args, **kwargs):
        raise OSError("synthetic progress failure")

    monkeypatch.setattr(runner, "_emit", reject)
    with pytest.raises(OSError):
        progress("checksum", 0, 10)
    monkeypatch.setattr(
        runner, "_emit", lambda event, **fields: observed.append((event, fields))
    )
    progress("checksum", 0, 10)
    assert observed[-1][1]["phase"] == "checksum"


def test_history_native_runtime_admits_exact_day_result():
    from dataclasses import replace
    from simple_ai_trading.spot_perpetual_corpus import FlowDayIngestResult
    from tools import ingest_polymarket_btc_history as runner

    day = _day("2026-02-12", 10)
    result = FlowDayIngestResult(
        day.contract_sha256("a" * 64),
        day.period,
        "complete",
        2,
        86400,
        10,
        20,
        "b" * 64,
    )
    runner._validate_history_day_result(result, day, "a" * 64)

    class CoerciveText(str):
        pass

    with pytest.raises(ValueError):
        runner._validate_history_day_result(
            replace(result, status=CoerciveText("complete")), day, "a" * 64
        )
    for change in (
        {"day_id": "c" * 64},
        {"source_count": 2.0},
        {"status": "other"},
        {"compressed_bytes": True},
        {"uncompressed_bytes": 0},
        {"combined_flow_sha256": "B" * 64},
    ):
        with pytest.raises(ValueError):
            runner._validate_history_day_result(
                replace(result, **change), day, "a" * 64
            )


def test_btc_inventory_builder_rejects_protected_destinations_and_controls_before_listing(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from tools import build_polymarket_btc_history_inventory as runner

    output = tmp_path / "inventory.json"
    args = dict(
        first_day="2026-02-12", last_day="2026-02-13", output=output, timeout_seconds=10
    )
    monkeypatch.setattr(
        runner, "list_archive_items", lambda **kwargs: pytest.fail("unapproved listing")
    )
    for change in (
        {"first_day": "invalid"},
        {"last_day": "2026-02-10"},
        {"timeout_seconds": True},
        {"timeout_seconds": 901},
        {"output": runner.DEFAULT_OUTPUT},
    ):
        monkeypatch.setattr(
            runner,
            "_arguments",
            lambda change=change: SimpleNamespace(**(args | change)),
        )
        with pytest.raises(ValueError):
            runner.main()
    output.write_bytes(b"prior")
    monkeypatch.setattr(runner, "_arguments", lambda: SimpleNamespace(**args))
    with pytest.raises(FileExistsError):
        runner.main()
    assert output.read_bytes() == b"prior"
    link = tmp_path / "link.json"
    try:
        link.symlink_to(output)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    monkeypatch.setattr(
        runner, "_arguments", lambda: SimpleNamespace(**(args | {"output": link}))
    )
    with pytest.raises(ValueError, match="symlink"):
        runner.main()


@pytest.mark.parametrize("race", [False, True])
def test_btc_inventory_builder_generated_listing_publication_cannot_clobber(
    tmp_path, monkeypatch, race
):
    from types import SimpleNamespace
    from tools import build_polymarket_btc_history_inventory as runner

    output = tmp_path / "inventory.json"
    args = SimpleNamespace(
        first_day="2026-02-12", last_day="2026-02-13", output=output, timeout_seconds=10
    )
    monkeypatch.setattr(runner, "_arguments", lambda: args)
    observed = []

    def listing(**options):
        observed.append(options)
        assert options["timeout"] == 10
        if race and len(observed) == 2:
            output.write_bytes(b"competing evidence")
        return tuple(
            _item(options["market_type"], period, i)
            for i, period in enumerate(("2026-02-12", "2026-02-13"))
        )

    monkeypatch.setattr(runner, "list_archive_items", listing)
    if race:
        with pytest.raises(FileExistsError):
            runner.main()
        assert output.read_bytes() == b"competing evidence"
    else:
        assert runner.main() == 0
        assert load_polymarket_btc_history_contract(output).expected_files == 4
    assert [value["market_type"] for value in observed] == ["spot", "futures"]


@pytest.mark.parametrize("suffix", [".writer.lock.recovery", ".tmp"])
def test_history_companion_roles_use_shared_owned_storage_boundary(tmp_path, suffix):
    warehouse = tmp_path / "warehouse.duckdb"
    warehouse.write_bytes(b"generated warehouse")
    output = warehouse.with_name(warehouse.name + suffix)
    if suffix == ".tmp":
        output.mkdir()
        output = output / "spill.json"
    output.write_bytes(b"retained companion")
    with pytest.raises(ValueError, match="warehouse companions"):
        _validate_status_destination(
            output=output,
            inventory=tmp_path / "inventory.json",
            database=warehouse,
            cache_root=tmp_path / "cache",
        )
    assert output.read_bytes() == b"retained companion"
    assert warehouse.read_bytes() == b"generated warehouse"
