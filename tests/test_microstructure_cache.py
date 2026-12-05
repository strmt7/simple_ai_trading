"""Tests for the source-bound exact-BBO dataset cache."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import simple_ai_trading.microstructure_cache as cache_module
from simple_ai_trading.microstructure_cache import (
    load_microstructure_dataset_cache,
    microstructure_dataset_cache_key,
    microstructure_dataset_fingerprint,
    save_microstructure_dataset_cache,
)
from simple_ai_trading.microstructure_features import (
    AGGREGATE_DEPTH_FEATURE_NAMES,
    AGGREGATE_DEPTH_FEATURE_VERSION,
    MICROSTRUCTURE_FEATURE_NAMES,
    MICROSTRUCTURE_FEATURE_VERSION,
    MICROSTRUCTURE_TRADE_EMBARGO_MS,
    MicrostructureDataset,
    microstructure_feature_source_contract,
)
from simple_ai_trading.microstructure_warehouse import MicrostructureWarehouse


def _source_evidence() -> dict[str, object]:
    return {
        "verified": True,
        "is_current": True,
        "manifest_fingerprint": "a" * 64,
        "build_id": "b" * 64,
        "corpus_certificate": {
            "status": "pass",
            "verified": True,
            "certificate_sha256": "c" * 64,
        },
    }


def _dataset(rows: int = 8) -> MicrostructureDataset:
    decisions = np.arange(rows, dtype=np.int64) * 5_000 + 10_000
    entry_bid = np.linspace(99.9, 100.6, rows)
    entry_ask = entry_bid + 0.1
    exit_bid = entry_bid + 0.2
    exit_ask = entry_ask + 0.2
    features = np.arange(
        rows * len(MICROSTRUCTURE_FEATURE_NAMES),
        dtype=np.float32,
    ).reshape(rows, len(MICROSTRUCTURE_FEATURE_NAMES))
    return MicrostructureDataset(
        symbol="BTCUSDT",
        feature_version=MICROSTRUCTURE_FEATURE_VERSION,
        feature_names=MICROSTRUCTURE_FEATURE_NAMES,
        horizon_seconds=300,
        total_latency_ms=750,
        taker_fee_bps=5.0,
        additional_slippage_bps_per_side=1.0,
        reference_order_notional_quote=1_000.0,
        max_l1_participation=1.0,
        max_quote_age_ms=1_000,
        decision_cadence_seconds=5,
        target_mode="fixed_horizon",
        stop_loss_bps=None,
        take_profit_bps=None,
        trigger_execution_slippage_bps=None,
        path_resolution_ms=None,
        decision_time_ms=decisions,
        long_exit_time_ms=decisions + 300_750,
        short_exit_time_ms=decisions + 300_750,
        features=features,
        long_net_bps=np.linspace(-2.0, 3.0, rows),
        short_net_bps=np.linspace(1.0, -4.0, rows),
        entry_spread_bps=np.full(rows, 10.0),
        exit_spread_bps=np.full(rows, 10.0),
        entry_quote_age_ms=np.full(rows, 25, dtype=np.int64),
        exit_quote_age_ms=np.full(rows, 30, dtype=np.int64),
        entry_bid_price=entry_bid,
        entry_ask_price=entry_ask,
        fixed_exit_bid_price=exit_bid,
        fixed_exit_ask_price=exit_ask,
        entry_bid_qty=np.full(rows, 100.0),
        entry_ask_qty=np.full(rows, 100.0),
        fixed_exit_bid_qty=np.full(rows, 100.0),
        fixed_exit_ask_qty=np.full(rows, 100.0),
        long_l1_participation=np.full(rows, 0.10),
        short_l1_participation=np.full(rows, 0.10),
        long_liquidity_eligible=np.ones(rows, dtype=bool),
        short_liquidity_eligible=np.ones(rows, dtype=bool),
        source_evidence=_source_evidence(),
        trade_feature_embargo_ms=MICROSTRUCTURE_TRADE_EMBARGO_MS,
    )


def _parameters(dataset: MicrostructureDataset) -> dict[str, object]:
    return {
        "symbol": dataset.symbol,
        "requested_start_ms": 0,
        "requested_end_ms": 1_000_000,
        "horizon_seconds": dataset.horizon_seconds,
        "total_latency_ms": dataset.total_latency_ms,
        "taker_fee_bps": dataset.taker_fee_bps,
        "additional_slippage_bps_per_side": (dataset.additional_slippage_bps_per_side),
        "reference_order_notional_quote": dataset.reference_order_notional_quote,
        "max_l1_participation": dataset.max_l1_participation,
        "max_quote_age_ms": dataset.max_quote_age_ms,
        "decision_cadence_seconds": dataset.decision_cadence_seconds,
        "require_full_history_inventory": False,
        "source_evidence": dataset.source_evidence,
        "feature_version": dataset.feature_version,
    }


def _rows_table(warehouse: MicrostructureWarehouse) -> str:
    return next(
        str(row[0])
        for row in warehouse.connect().execute("SHOW TABLES").fetchall()
        if str(row[0]).startswith("microstructure_dataset_cache_rows_")
    )


def test_exact_bbo_cache_round_trip_and_collision_detection(tmp_path) -> None:
    dataset = _dataset()
    with MicrostructureWarehouse(tmp_path / "warehouse.duckdb") as warehouse:
        cache_key = save_microstructure_dataset_cache(
            warehouse,
            dataset,
            requested_start_ms=0,
            requested_end_ms=1_000_000,
            require_full_history_inventory=False,
        )
        assert cache_key == microstructure_dataset_cache_key(**_parameters(dataset))
        assert (
            save_microstructure_dataset_cache(
                warehouse,
                dataset,
                requested_start_ms=0,
                requested_end_ms=1_000_000,
                require_full_history_inventory=False,
            )
            == cache_key
        )
        loaded = load_microstructure_dataset_cache(warehouse, **_parameters(dataset))
        assert loaded is not None
        assert microstructure_dataset_fingerprint(loaded) == (
            microstructure_dataset_fingerprint(dataset)
        )
        np.testing.assert_array_equal(loaded.features, dataset.features)
        np.testing.assert_array_equal(
            loaded.long_liquidity_eligible,
            dataset.long_liquidity_eligible,
        )

        changed_features = dataset.features.copy()
        changed_features[0, 0] += 1.0
        with pytest.raises(ValueError, match="collides with different evidence"):
            save_microstructure_dataset_cache(
                warehouse,
                replace(dataset, features=changed_features),
                requested_start_ms=0,
                requested_end_ms=1_000_000,
                require_full_history_inventory=False,
            )


def test_versioned_cache_isolates_sampled_aggregate_depth_features(tmp_path) -> None:
    base = _dataset()
    depth_features = np.zeros(
        (base.rows, len(AGGREGATE_DEPTH_FEATURE_NAMES)), dtype=np.float32
    )
    depth_features[:, : len(base.feature_names)] = base.features
    depth_features[
        :, AGGREGATE_DEPTH_FEATURE_NAMES.index("aggregate_depth_available")
    ] = 1.0
    source_evidence = dict(base.source_evidence or {})
    source_evidence["feature_source_contract"] = microstructure_feature_source_contract(
        AGGREGATE_DEPTH_FEATURE_VERSION
    )
    depth = replace(
        base,
        feature_version=AGGREGATE_DEPTH_FEATURE_VERSION,
        feature_names=AGGREGATE_DEPTH_FEATURE_NAMES,
        features=depth_features,
        source_evidence=source_evidence,
    )
    with MicrostructureWarehouse(tmp_path / "warehouse.duckdb") as warehouse:
        base_key = save_microstructure_dataset_cache(
            warehouse,
            base,
            requested_start_ms=0,
            requested_end_ms=1_000_000,
            require_full_history_inventory=False,
        )
        depth_key = save_microstructure_dataset_cache(
            warehouse,
            depth,
            requested_start_ms=0,
            requested_end_ms=1_000_000,
            require_full_history_inventory=False,
        )
        assert base_key != depth_key
        loaded = load_microstructure_dataset_cache(warehouse, **_parameters(depth))
        assert loaded is not None
        assert loaded.feature_version == AGGREGATE_DEPTH_FEATURE_VERSION
        assert loaded.feature_names == AGGREGATE_DEPTH_FEATURE_NAMES
        np.testing.assert_array_equal(loaded.features, depth.features)


def test_exact_bbo_cache_detects_row_tampering(tmp_path) -> None:
    dataset = _dataset()
    with MicrostructureWarehouse(tmp_path / "warehouse.duckdb") as warehouse:
        cache_key = save_microstructure_dataset_cache(
            warehouse,
            dataset,
            requested_start_ms=0,
            requested_end_ms=1_000_000,
            require_full_history_inventory=False,
        )
        rows_table = _rows_table(warehouse)
        warehouse.connect().execute(
            f"UPDATE {rows_table} SET long_net_bps = long_net_bps + 1 "
            "WHERE cache_key = ? AND decision_time_ms = ?",
            [cache_key, int(dataset.decision_time_ms[0])],
        )
        with pytest.raises(ValueError, match="fingerprint differs"):
            load_microstructure_dataset_cache(warehouse, **_parameters(dataset))


def test_exact_bbo_cache_rejects_unverified_source(tmp_path) -> None:
    dataset = replace(_dataset(), source_evidence={"verified": False})
    with MicrostructureWarehouse(tmp_path / "warehouse.duckdb") as warehouse:
        with pytest.raises(ValueError, match="current verified source evidence"):
            save_microstructure_dataset_cache(
                warehouse,
                dataset,
                requested_start_ms=0,
                requested_end_ms=1_000_000,
                require_full_history_inventory=False,
            )


def test_exact_bbo_cache_key_rejects_empty_interval() -> None:
    parameters = _parameters(_dataset())
    parameters["requested_start_ms"] = 2
    parameters["requested_end_ms"] = 1
    with pytest.raises(ValueError, match="interval is empty"):
        microstructure_dataset_cache_key(**parameters)


def test_exact_bbo_cache_rejects_missing_evidence_and_non_base_dataset(
    tmp_path,
) -> None:
    dataset = _dataset()
    with MicrostructureWarehouse(tmp_path / "warehouse.duckdb") as warehouse:
        with pytest.raises(ValueError, match="cannot be cached"):
            save_microstructure_dataset_cache(
                warehouse,
                replace(dataset, target_mode="path-aware"),
                requested_start_ms=0,
                requested_end_ms=1_000_000,
                require_full_history_inventory=False,
            )
        with pytest.raises(ValueError, match="has no source evidence"):
            save_microstructure_dataset_cache(
                warehouse,
                replace(dataset, source_evidence=None),
                requested_start_ms=0,
                requested_end_ms=1_000_000,
                require_full_history_inventory=False,
            )


def test_exact_bbo_cache_miss_and_manifest_drift(tmp_path) -> None:
    dataset = _dataset()
    with MicrostructureWarehouse(tmp_path / "warehouse.duckdb") as warehouse:
        assert (
            load_microstructure_dataset_cache(
                warehouse,
                **_parameters(dataset),
            )
            is None
        )
        cache_key = save_microstructure_dataset_cache(
            warehouse,
            dataset,
            requested_start_ms=0,
            requested_end_ms=1_000_000,
            require_full_history_inventory=False,
        )
        warehouse.connect().execute(
            "UPDATE microstructure_dataset_cache_manifest "
            "SET schema_version = 'changed' WHERE cache_key = ?",
            [cache_key],
        )
        with pytest.raises(ValueError, match="manifest failed"):
            load_microstructure_dataset_cache(warehouse, **_parameters(dataset))


def test_exact_bbo_cache_detects_incomplete_rows(tmp_path) -> None:
    dataset = _dataset()
    with MicrostructureWarehouse(tmp_path / "warehouse.duckdb") as warehouse:
        cache_key = save_microstructure_dataset_cache(
            warehouse,
            dataset,
            requested_start_ms=0,
            requested_end_ms=1_000_000,
            require_full_history_inventory=False,
        )
        warehouse.connect().execute(
            f"DELETE FROM {_rows_table(warehouse)} "
            "WHERE cache_key = ? AND decision_time_ms = ?",
            [cache_key, int(dataset.decision_time_ms[0])],
        )
        with pytest.raises(ValueError, match="rows are incomplete"):
            load_microstructure_dataset_cache(warehouse, **_parameters(dataset))


def test_cache_schema_guards_and_masked_array_conversion(tmp_path, monkeypatch) -> None:
    with monkeypatch.context() as scoped:
        scoped.setattr(cache_module, "_ROWS_TABLE", "Unsafe-Name")
        with pytest.raises(ValueError, match="unsafe identifier"):
            cache_module._validate_identifiers()

    with MicrostructureWarehouse(tmp_path / "manifest.duckdb") as warehouse:
        with monkeypatch.context() as scoped:
            scoped.setattr(cache_module, "_table_schema", lambda *_args: ())
            with pytest.raises(ValueError, match="manifest schema drifted"):
                cache_module._ensure_cache_schema(warehouse)

    with MicrostructureWarehouse(tmp_path / "rows.duckdb") as warehouse:
        schemas = iter((cache_module._MANIFEST_COLUMNS, ()))
        with monkeypatch.context() as scoped:
            scoped.setattr(cache_module, "_table_schema", lambda *_args: next(schemas))
            with pytest.raises(ValueError, match="row schema drifted"):
                cache_module._ensure_cache_schema(warehouse)

    masked = np.ma.asarray([1.0, 2.0])
    masked[1] = np.ma.masked
    converted = cache_module._numeric_array(masked, "<f8")
    assert converted[0] == 1.0
    assert np.isnan(converted[1])


@pytest.mark.parametrize(
    "field",
    [
        "requested_start_ms",
        "requested_end_ms",
        "horizon_seconds",
        "total_latency_ms",
        "max_quote_age_ms",
        "decision_cadence_seconds",
    ],
)
@pytest.mark.parametrize("value", [True, 1.0, 1.5, "1", -1, 1 << 63])
def test_exact_cache_key_rejects_coerced_clocks_and_counts(field, value):
    parameters = _parameters(_dataset())
    parameters[field] = value
    with pytest.raises(ValueError):
        microstructure_dataset_cache_key(**parameters)


@pytest.mark.parametrize(
    "field", ["horizon_seconds", "total_latency_ms", "max_quote_age_ms"]
)
def test_exact_cache_key_rejects_values_outside_manifest_integer_range(field):
    parameters = _parameters(_dataset())
    parameters[field] = 1 << 31
    with pytest.raises(ValueError, match="execution assumptions"):
        microstructure_dataset_cache_key(**parameters)


@pytest.mark.parametrize(
    "field",
    [
        "taker_fee_bps",
        "additional_slippage_bps_per_side",
        "reference_order_notional_quote",
        "max_l1_participation",
    ],
)
@pytest.mark.parametrize("value", [True, "0.1", float("nan"), float("inf"), -1.0])
def test_exact_cache_key_rejects_invalid_economic_amounts(field, value):
    parameters = _parameters(_dataset())
    parameters[field] = value
    with pytest.raises(ValueError):
        microstructure_dataset_cache_key(**parameters)


@pytest.mark.parametrize(
    "field,value",
    [
        ("reference_order_notional_quote", 0.0),
        ("max_l1_participation", 0.0),
        ("max_l1_participation", 1.01),
        ("decision_cadence_seconds", 61),
        ("require_full_history_inventory", "false"),
        ("require_full_history_inventory", 1),
        ("symbol", None),
        ("symbol", ""),
        ("symbol", "?"),
        ("feature_version", True),
    ],
)
def test_exact_cache_key_requires_selected_scope_and_valid_execution_assumptions(
    field, value
):
    parameters = _parameters(_dataset())
    parameters[field] = value
    with pytest.raises(ValueError):
        microstructure_dataset_cache_key(**parameters)


@pytest.mark.parametrize(
    "field,value",
    [
        ("verified", 1),
        ("is_current", "yes"),
        ("manifest_fingerprint", int("1" * 64)),
    ],
)
def test_exact_cache_source_receipt_requires_actual_flags_and_digest(field, value):
    parameters = _parameters(_dataset())
    parameters["source_evidence"] = {**_source_evidence(), field: value}
    with pytest.raises(ValueError, match="current verified source"):
        microstructure_dataset_cache_key(**parameters)


def test_exact_cache_source_rejects_invalid_certificate_and_non_mapping():
    parameters = _parameters(_dataset())
    evidence = _source_evidence()
    evidence["corpus_certificate"] = {**evidence["corpus_certificate"], "verified": 1}
    for invalid in (evidence, None):
        parameters["source_evidence"] = invalid
        with pytest.raises(ValueError, match="current verified source"):
            microstructure_dataset_cache_key(**parameters)


def test_exact_cache_admits_request_before_opening_warehouse():
    class UnavailableWarehouse:
        def connect(self):
            pytest.fail("malformed cache request opened a warehouse")

    warehouse = UnavailableWarehouse()
    parameters = _parameters(_dataset())
    parameters["require_full_history_inventory"] = "false"
    with pytest.raises(ValueError, match="boolean"):
        load_microstructure_dataset_cache(warehouse, **parameters)
    with pytest.raises(ValueError):
        save_microstructure_dataset_cache(
            warehouse,
            _dataset(),
            requested_start_ms=0.5,
            requested_end_ms=1_000_000,
            require_full_history_inventory=False,
        )
    with pytest.raises(ValueError, match="selected cache scope"):
        save_microstructure_dataset_cache(
            warehouse,
            _dataset(),
            requested_start_ms=10_001,
            requested_end_ms=1_000_000,
            require_full_history_inventory=False,
        )
    with pytest.raises(ValueError, match="selected cache scope"):
        save_microstructure_dataset_cache(
            warehouse,
            replace(_dataset(), symbol="btcusdt"),
            requested_start_ms=0,
            requested_end_ms=1_000_000,
            require_full_history_inventory=False,
        )


def test_exact_cache_preserves_valid_alias_key_and_empty_fingerprint():
    dataset = _dataset()
    parameters = _parameters(dataset)
    original = microstructure_dataset_cache_key(**parameters)
    parameters["symbol"] = "btc/usdt"
    assert microstructure_dataset_cache_key(**parameters) == original
    empty = microstructure_dataset_fingerprint(_dataset(0))
    assert len(empty) == 64
    assert microstructure_dataset_fingerprint(_dataset(0)) == empty


@pytest.mark.parametrize(
    "defect,reason",
    [
        ("row", "fingerprint differs"),
        ("manifest", "manifest failed"),
        ("missing", "rows are incomplete"),
    ],
)
def test_idempotent_cache_save_reverifies_the_retained_receipt(
    tmp_path, defect, reason
):
    dataset = _dataset()
    options = {
        "requested_start_ms": 0,
        "requested_end_ms": 1_000_000,
        "require_full_history_inventory": False,
    }
    with MicrostructureWarehouse(tmp_path / "warehouse.duckdb") as warehouse:
        key = save_microstructure_dataset_cache(warehouse, dataset, **options)
        connection = warehouse.connect()
        rows_table = _rows_table(warehouse)
        if defect == "row":
            connection.execute(
                f"UPDATE {rows_table} SET long_net_bps = long_net_bps + 1 WHERE cache_key = ? AND decision_time_ms = ?",
                [key, int(dataset.decision_time_ms[0])],
            )
        elif defect == "manifest":
            connection.execute(
                "UPDATE microstructure_dataset_cache_manifest SET schema_version = 'changed' WHERE cache_key = ?",
                [key],
            )
        else:
            connection.execute(
                f"DELETE FROM {rows_table} WHERE cache_key = ? AND decision_time_ms = ?",
                [key, int(dataset.decision_time_ms[0])],
            )
        before = connection.execute(
            f"SELECT decision_time_ms, long_net_bps FROM {rows_table} WHERE cache_key = ? ORDER BY decision_time_ms",
            [key],
        ).fetchall()
        with pytest.raises(ValueError, match=reason):
            save_microstructure_dataset_cache(warehouse, dataset, **options)
        after = connection.execute(
            f"SELECT decision_time_ms, long_net_bps FROM {rows_table} WHERE cache_key = ? ORDER BY decision_time_ms",
            [key],
        ).fetchall()
        assert after == before
