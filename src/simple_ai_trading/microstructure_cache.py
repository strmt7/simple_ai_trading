"""Transactional DuckDB cache for source-bound microstructure datasets."""

from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
import re
from typing import Mapping

import numpy as np

from .assets import normalize_symbol
from .market_data import parse_market_amount
from .microstructure_validation import (
    nonnegative_native_integer,
    positive_native_integer,
)
from .microstructure_features import (
    AGGREGATE_DEPTH_FEATURE_VERSION,
    MICROSTRUCTURE_FEATURE_NAMES,
    MICROSTRUCTURE_FEATURE_VERSION,
    MICROSTRUCTURE_TRADE_EMBARGO_MS,
    MicrostructureDataset,
    microstructure_feature_names,
    validate_microstructure_dataset,
)
from .microstructure_warehouse import MicrostructureWarehouse


MICROSTRUCTURE_CACHE_SCHEMA_VERSION = "exact-bbo-dataset-cache-v1"
AGGREGATE_DEPTH_CACHE_SCHEMA_VERSION = "aggregate-depth-dataset-cache-v1"
_MANIFEST_TABLE = "microstructure_dataset_cache_manifest"
_SAFE_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")
_ROWS_TABLE = (
    "microstructure_dataset_cache_rows_"
    + hashlib.sha256(MICROSTRUCTURE_FEATURE_VERSION.encode("ascii")).hexdigest()[:12]
)

_MANIFEST_COLUMNS = (
    ("cache_key", "VARCHAR"),
    ("schema_version", "VARCHAR"),
    ("feature_version", "VARCHAR"),
    ("symbol", "VARCHAR"),
    ("requested_start_ms", "BIGINT"),
    ("requested_end_ms", "BIGINT"),
    ("horizon_seconds", "INTEGER"),
    ("total_latency_ms", "INTEGER"),
    ("taker_fee_bps", "DOUBLE"),
    ("additional_slippage_bps_per_side", "DOUBLE"),
    ("reference_order_notional_quote", "DOUBLE"),
    ("max_l1_participation", "DOUBLE"),
    ("max_quote_age_ms", "INTEGER"),
    ("decision_cadence_seconds", "INTEGER"),
    ("require_full_history_inventory", "BOOLEAN"),
    ("row_count", "BIGINT"),
    ("first_decision_time_ms", "BIGINT"),
    ("last_decision_time_ms", "BIGINT"),
    ("source_manifest_fingerprint", "VARCHAR"),
    ("source_evidence_json", "VARCHAR"),
    ("dataset_fingerprint", "VARCHAR"),
    ("rows_table", "VARCHAR"),
    ("created_at_ms", "BIGINT"),
)
_ARRAY_FIELDS = (
    ("decision_time_ms", "decision_time_ms", "BIGINT", "<i8"),
    ("long_exit_time_ms", "long_exit_time_ms", "BIGINT", "<i8"),
    ("short_exit_time_ms", "short_exit_time_ms", "BIGINT", "<i8"),
    ("long_net_bps", "long_net_bps", "DOUBLE", "<f8"),
    ("short_net_bps", "short_net_bps", "DOUBLE", "<f8"),
    ("entry_spread_bps", "entry_spread_bps", "DOUBLE", "<f8"),
    ("exit_spread_bps", "exit_spread_bps", "DOUBLE", "<f8"),
    ("entry_quote_age_ms", "entry_quote_age_ms", "BIGINT", "<i8"),
    ("exit_quote_age_ms", "exit_quote_age_ms", "BIGINT", "<i8"),
    ("entry_bid_price", "entry_bid_price", "DOUBLE", "<f8"),
    ("entry_ask_price", "entry_ask_price", "DOUBLE", "<f8"),
    ("fixed_exit_bid_price", "fixed_exit_bid_price", "DOUBLE", "<f8"),
    ("fixed_exit_ask_price", "fixed_exit_ask_price", "DOUBLE", "<f8"),
    ("entry_bid_qty", "entry_bid_qty", "DOUBLE", "<f8"),
    ("entry_ask_qty", "entry_ask_qty", "DOUBLE", "<f8"),
    ("fixed_exit_bid_qty", "fixed_exit_bid_qty", "DOUBLE", "<f8"),
    ("fixed_exit_ask_qty", "fixed_exit_ask_qty", "DOUBLE", "<f8"),
    ("long_l1_participation", "long_l1_participation", "DOUBLE", "<f8"),
    ("short_l1_participation", "short_l1_participation", "DOUBLE", "<f8"),
    ("long_liquidity_eligible", "long_liquidity_eligible", "BOOLEAN", "|b1"),
    ("short_liquidity_eligible", "short_liquidity_eligible", "BOOLEAN", "|b1"),
)
_ROW_COLUMNS = (
    ("cache_key", "VARCHAR"),
    *((name, data_type) for name, _attribute, data_type, _dtype in _ARRAY_FIELDS),
    *((name, "FLOAT") for name in MICROSTRUCTURE_FEATURE_NAMES),
)


def _cache_schema_version(feature_version: str) -> str:
    return (
        AGGREGATE_DEPTH_CACHE_SCHEMA_VERSION
        if feature_version == AGGREGATE_DEPTH_FEATURE_VERSION
        else MICROSTRUCTURE_CACHE_SCHEMA_VERSION
    )


def _rows_table(feature_version: str) -> str:
    if feature_version == MICROSTRUCTURE_FEATURE_VERSION:
        return _ROWS_TABLE
    return (
        "microstructure_dataset_cache_rows_"
        + hashlib.sha256(feature_version.encode("ascii")).hexdigest()[:12]
    )


def _row_columns(feature_version: str) -> tuple[tuple[str, str], ...]:
    if feature_version == MICROSTRUCTURE_FEATURE_VERSION:
        return _ROW_COLUMNS
    return (
        ("cache_key", "VARCHAR"),
        *((name, data_type) for name, _attribute, data_type, _dtype in _ARRAY_FIELDS),
        *((name, "FLOAT") for name in microstructure_feature_names(feature_version)),
    )


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdefABCDEF" for character in value)
    )


def _validated_source_evidence(value: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(
            "microstructure cache requires current verified source evidence"
        )
    evidence = dict(value)
    certificate = evidence.get("corpus_certificate")
    if (
        evidence.get("verified") is not True
        or evidence.get("is_current") is not True
        or not _is_sha256(evidence.get("manifest_fingerprint"))
        or not isinstance(certificate, Mapping)
        or certificate.get("status") != "pass"
        or certificate.get("verified") is not True
        or not _is_sha256(certificate.get("certificate_sha256"))
    ):
        raise ValueError(
            "microstructure cache requires current verified source evidence"
        )
    return evidence


def _validate_identifiers(
    feature_version: str = MICROSTRUCTURE_FEATURE_VERSION,
) -> None:
    rows_table = _rows_table(feature_version)
    row_columns = _row_columns(feature_version)
    identifiers = (_MANIFEST_TABLE, rows_table, *(name for name, _ in row_columns))
    if any(_SAFE_IDENTIFIER.fullmatch(name) is None for name in identifiers):
        raise ValueError("microstructure cache schema contains an unsafe identifier")


def _table_schema(
    warehouse: MicrostructureWarehouse,
    table: str,
) -> tuple[tuple[str, str], ...]:
    rows = warehouse.connect().execute(f"PRAGMA table_info('{table}')").fetchall()
    return tuple((str(row[1]), str(row[2]).upper()) for row in rows)


def _ensure_cache_schema(
    warehouse: MicrostructureWarehouse,
    feature_version: str = MICROSTRUCTURE_FEATURE_VERSION,
) -> None:
    _validate_identifiers(feature_version)
    rows_table = _rows_table(feature_version)
    row_columns = _row_columns(feature_version)
    manifest_definitions = ",\n".join(
        f"{name} {data_type}{' PRIMARY KEY' if name == 'cache_key' else ' NOT NULL'}"
        for name, data_type in _MANIFEST_COLUMNS
    )
    row_definitions = ",\n".join(
        f"{name} {data_type} NOT NULL" for name, data_type in row_columns
    )
    connection = warehouse.connect()
    connection.execute(
        f"CREATE TABLE IF NOT EXISTS {_MANIFEST_TABLE} ({manifest_definitions})"
    )
    connection.execute(f"CREATE TABLE IF NOT EXISTS {rows_table} ({row_definitions})")
    if _table_schema(warehouse, _MANIFEST_TABLE) != _MANIFEST_COLUMNS:
        raise ValueError("microstructure cache manifest schema drifted")
    if _table_schema(warehouse, rows_table) != row_columns:
        raise ValueError("microstructure cache row schema drifted")


def _dataset_contract(dataset: MicrostructureDataset) -> dict[str, object]:
    return {
        "symbol": dataset.symbol,
        "feature_version": dataset.feature_version,
        "feature_names": list(dataset.feature_names),
        "horizon_seconds": dataset.horizon_seconds,
        "total_latency_ms": dataset.total_latency_ms,
        "taker_fee_bps": dataset.taker_fee_bps,
        "additional_slippage_bps_per_side": (dataset.additional_slippage_bps_per_side),
        "reference_order_notional_quote": dataset.reference_order_notional_quote,
        "max_l1_participation": dataset.max_l1_participation,
        "max_quote_age_ms": dataset.max_quote_age_ms,
        "decision_cadence_seconds": dataset.decision_cadence_seconds,
        "target_mode": dataset.target_mode,
        "trade_feature_embargo_ms": dataset.trade_feature_embargo_ms,
        "source_evidence": dict(dataset.source_evidence or {}),
    }


def microstructure_dataset_fingerprint(dataset: MicrostructureDataset) -> str:
    """Hash every exact feature, label, timing, and provenance field.

    Args:
        dataset: Aligned causal feature and executable outcome evidence.

    Returns:
        SHA-256 of the canonical metadata and ordered typed array bytes.

    Raises:
        ValueError: The dataset or its canonical evidence is invalid.
    """
    validate_microstructure_dataset(dataset)
    return _fingerprint_validated(dataset)


def _fingerprint_validated(dataset: MicrostructureDataset) -> str:
    digest = hashlib.sha256(_canonical_json(_dataset_contract(dataset)).encode("ascii"))
    for name, attribute, _data_type, dtype in _ARRAY_FIELDS:
        values = np.ascontiguousarray(
            getattr(dataset, attribute), dtype=np.dtype(dtype)
        )
        digest.update(name.encode("ascii") + b"\x00")
        digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
        if values.size:
            digest.update(memoryview(values).cast("B"))
    features = np.ascontiguousarray(dataset.features, dtype="<f4")
    digest.update(b"features\x00")
    digest.update(np.asarray(features.shape, dtype="<i8").tobytes())
    if features.size:
        digest.update(memoryview(features).cast("B"))
    return digest.hexdigest()


def microstructure_dataset_cache_key(
    *,
    symbol: str,
    requested_start_ms: int,
    requested_end_ms: int,
    horizon_seconds: int,
    total_latency_ms: int,
    taker_fee_bps: float,
    additional_slippage_bps_per_side: float,
    reference_order_notional_quote: float,
    max_l1_participation: float,
    max_quote_age_ms: int,
    decision_cadence_seconds: int,
    require_full_history_inventory: bool,
    source_evidence: Mapping[str, object],
    feature_version: str = MICROSTRUCTURE_FEATURE_VERSION,
) -> str:
    """Bind one exact cache request to its selected source evidence.

    Args:
        symbol: Requested native asset symbol.
        requested_start_ms: Inclusive lower requested UTC millisecond bound.
        requested_end_ms: Inclusive upper requested UTC millisecond bound.
        horizon_seconds: Positive holding horizon in seconds.
        total_latency_ms: Nonnegative decision-to-execution latency in milliseconds.
        taker_fee_bps: Nonnegative taker fee per side in basis points.
        additional_slippage_bps_per_side: Nonnegative adverse per-side cost.
        reference_order_notional_quote: Positive reference order size in quote currency.
        max_l1_participation: Maximum observed top-of-book participation fraction.
        max_quote_age_ms: Positive quote age limit in milliseconds.
        decision_cadence_seconds: Exact decision spacing in seconds.
        require_full_history_inventory: Whether complete source inventory is required.
        source_evidence: Current verified corpus and causal-source receipt.
        feature_version: Registered feature column contract.

    Returns:
        Exact canonical request SHA-256.

    Raises:
        ValueError: Selected scope, execution assumptions or source evidence is invalid.
    """
    return _cache_key(
        _cache_request_contract(
            symbol=symbol,
            requested_start_ms=requested_start_ms,
            requested_end_ms=requested_end_ms,
            horizon_seconds=horizon_seconds,
            total_latency_ms=total_latency_ms,
            taker_fee_bps=taker_fee_bps,
            additional_slippage_bps_per_side=additional_slippage_bps_per_side,
            reference_order_notional_quote=reference_order_notional_quote,
            max_l1_participation=max_l1_participation,
            max_quote_age_ms=max_quote_age_ms,
            decision_cadence_seconds=decision_cadence_seconds,
            require_full_history_inventory=require_full_history_inventory,
            source_evidence=source_evidence,
            feature_version=feature_version,
        )
    )


def _cache_key(contract: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical_json(contract).encode("ascii")).hexdigest()


def _cache_amount(value: object, field: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be an actual numeric amount")
    return parse_market_amount(value)


def _cache_request_contract(
    *,
    symbol: str,
    requested_start_ms: int,
    requested_end_ms: int,
    horizon_seconds: int,
    total_latency_ms: int,
    taker_fee_bps: float,
    additional_slippage_bps_per_side: float,
    reference_order_notional_quote: float,
    max_l1_participation: float,
    max_quote_age_ms: int,
    decision_cadence_seconds: int,
    require_full_history_inventory: bool,
    source_evidence: Mapping[str, object],
    feature_version: str = MICROSTRUCTURE_FEATURE_VERSION,
) -> dict[str, object]:
    evidence = _validated_source_evidence(source_evidence)
    start_ms = nonnegative_native_integer(requested_start_ms, "requested_start_ms")
    end_ms = nonnegative_native_integer(requested_end_ms, "requested_end_ms")
    if start_ms > end_ms:
        raise ValueError("microstructure cache interval is empty")
    if not isinstance(feature_version, str):
        raise ValueError("microstructure cache feature version must be text")
    selected_feature_version = feature_version
    selected_feature_names = microstructure_feature_names(selected_feature_version)
    normalized_symbol = normalize_symbol(symbol, default="")
    if not normalized_symbol:
        raise ValueError("microstructure cache symbol is invalid")
    if type(require_full_history_inventory) is not bool:
        raise ValueError("require_full_history_inventory must be boolean")
    horizon = positive_native_integer(horizon_seconds, "horizon_seconds")
    latency = nonnegative_native_integer(total_latency_ms, "total_latency_ms")
    quote_age = positive_native_integer(max_quote_age_ms, "max_quote_age_ms")
    cadence = positive_native_integer(
        decision_cadence_seconds, "decision_cadence_seconds"
    )
    fee = _cache_amount(taker_fee_bps, "taker_fee_bps")
    slippage = _cache_amount(
        additional_slippage_bps_per_side, "additional_slippage_bps_per_side"
    )
    notional = _cache_amount(
        reference_order_notional_quote, "reference_order_notional_quote"
    )
    participation = _cache_amount(max_l1_participation, "max_l1_participation")
    if (
        cadence > 60
        or max(horizon, latency, quote_age) > (1 << 31) - 1
        or fee < 0
        or slippage < 0
        or notional <= 0
        or not 0 < participation <= 1
        or latency + horizon * 1000 > (1 << 63) - 1
    ):
        raise ValueError("microstructure cache execution assumptions are invalid")
    return {
        "schema_version": _cache_schema_version(selected_feature_version),
        "feature_version": selected_feature_version,
        "feature_names": list(selected_feature_names),
        "target_mode": "fixed_horizon",
        "symbol": normalized_symbol,
        "requested_start_ms": start_ms,
        "requested_end_ms": end_ms,
        "horizon_seconds": horizon,
        "total_latency_ms": latency,
        "taker_fee_bps": fee,
        "additional_slippage_bps_per_side": slippage,
        "reference_order_notional_quote": notional,
        "max_l1_participation": participation,
        "max_quote_age_ms": quote_age,
        "decision_cadence_seconds": cadence,
        "require_full_history_inventory": require_full_history_inventory,
        "source_evidence": evidence,
    }


def _cache_parameters(
    dataset: MicrostructureDataset,
    *,
    requested_start_ms: int,
    requested_end_ms: int,
    require_full_history_inventory: bool,
) -> dict[str, object]:
    if dataset.source_evidence is None:
        raise ValueError("microstructure cache dataset has no source evidence")
    return {
        "symbol": dataset.symbol,
        "requested_start_ms": requested_start_ms,
        "requested_end_ms": requested_end_ms,
        "horizon_seconds": dataset.horizon_seconds,
        "total_latency_ms": dataset.total_latency_ms,
        "taker_fee_bps": dataset.taker_fee_bps,
        "additional_slippage_bps_per_side": (dataset.additional_slippage_bps_per_side),
        "reference_order_notional_quote": dataset.reference_order_notional_quote,
        "max_l1_participation": dataset.max_l1_participation,
        "max_quote_age_ms": dataset.max_quote_age_ms,
        "decision_cadence_seconds": dataset.decision_cadence_seconds,
        "require_full_history_inventory": require_full_history_inventory,
        "source_evidence": dataset.source_evidence,
        "feature_version": dataset.feature_version,
    }


def save_microstructure_dataset_cache(
    warehouse: MicrostructureWarehouse,
    dataset: MicrostructureDataset,
    *,
    requested_start_ms: int,
    requested_end_ms: int,
    require_full_history_inventory: bool,
) -> str:
    """Atomically cache one immutable fixed-horizon microstructure dataset.

    Args:
        warehouse: Selected warehouse that owns the versioned cache tables.
        dataset: Qualified fixed-horizon feature and outcome evidence.
        requested_start_ms: Inclusive requested lower UTC millisecond clock.
        requested_end_ms: Inclusive requested upper UTC millisecond clock.
        require_full_history_inventory: Whether complete source inventory is required.

    Returns:
        Exact request key, including on an identical reverified existing receipt.

    Raises:
        ValueError: Dataset, request, source evidence or existing identity differs.
    """

    expected_feature_names = microstructure_feature_names(dataset.feature_version)
    if (
        dataset.rows < 1
        or dataset.feature_names != expected_feature_names
        or dataset.target_mode != "fixed_horizon"
        or dataset.stop_loss_bps is not None
        or dataset.take_profit_bps is not None
        or dataset.path_resolution_ms is not None
        or dataset.features.dtype != np.float32
    ):
        raise ValueError("microstructure dataset cannot be cached under this contract")
    validate_microstructure_dataset(dataset)
    parameters = _cache_parameters(
        dataset,
        requested_start_ms=requested_start_ms,
        requested_end_ms=requested_end_ms,
        require_full_history_inventory=require_full_history_inventory,
    )
    contract = _cache_request_contract(**parameters)
    if dataset.symbol != contract["symbol"] or not (
        requested_start_ms
        <= dataset.decision_time_ms[0]
        <= dataset.decision_time_ms[-1]
        <= requested_end_ms
    ):
        raise ValueError("microstructure dataset differs from its selected cache scope")
    cache_key = _cache_key(contract)
    dataset_fingerprint = _fingerprint_validated(dataset)
    _ensure_cache_schema(warehouse, dataset.feature_version)
    rows_table = _rows_table(dataset.feature_version)
    row_columns = _row_columns(dataset.feature_version)
    connection = warehouse.connect()
    existing, retained_fingerprint = _read_verified_cache(
        connection, contract, cache_key
    )
    if existing is not None:
        if retained_fingerprint != dataset_fingerprint or existing.rows != dataset.rows:
            raise ValueError(
                "microstructure cache key collides with different evidence"
            )
        return cache_key

    mapping = {
        name: np.asarray(getattr(dataset, attribute), dtype=np.dtype(dtype))
        for name, attribute, _data_type, dtype in _ARRAY_FIELDS
    }
    mapping.update(
        {
            name: np.asarray(dataset.features[:, index], dtype=np.float32)
            for index, name in enumerate(expected_feature_names)
        }
    )
    registered_name = f"microstructure_cache_input_{cache_key[:12]}"
    connection.register(registered_name, mapping)
    evidence = contract["source_evidence"]
    source_json = _canonical_json(evidence)
    row_names = ", ".join(name for name, _data_type in row_columns)
    projected_names = ", ".join(name for name, _data_type in row_columns[1:])
    manifest_names = ", ".join(name for name, _data_type in _MANIFEST_COLUMNS)
    manifest_values = [
        cache_key,
        _cache_schema_version(dataset.feature_version),
        dataset.feature_version,
        dataset.symbol,
        requested_start_ms,
        requested_end_ms,
        dataset.horizon_seconds,
        dataset.total_latency_ms,
        dataset.taker_fee_bps,
        dataset.additional_slippage_bps_per_side,
        dataset.reference_order_notional_quote,
        dataset.max_l1_participation,
        dataset.max_quote_age_ms,
        dataset.decision_cadence_seconds,
        require_full_history_inventory,
        dataset.rows,
        int(dataset.decision_time_ms[0]),
        int(dataset.decision_time_ms[-1]),
        str(evidence["manifest_fingerprint"]),
        source_json,
        dataset_fingerprint,
        rows_table,
        int(datetime.now(tz=UTC).timestamp() * 1_000),
    ]
    try:
        connection.execute("BEGIN TRANSACTION")
        connection.execute(
            f"INSERT INTO {rows_table} ({row_names}) "
            f"SELECT ? AS cache_key, {projected_names} FROM {registered_name}",
            [cache_key],
        )
        inserted = connection.execute(
            f"SELECT count(*), min(decision_time_ms), max(decision_time_ms) "
            f"FROM {rows_table} WHERE cache_key = ?",
            [cache_key],
        ).fetchone()
        if inserted != (
            dataset.rows,
            int(dataset.decision_time_ms[0]),
            int(dataset.decision_time_ms[-1]),
        ):
            raise ValueError("microstructure cache row write was incomplete")
        placeholders = ", ".join("?" for _name, _data_type in _MANIFEST_COLUMNS)
        connection.execute(
            f"INSERT INTO {_MANIFEST_TABLE} ({manifest_names}) VALUES ({placeholders})",
            manifest_values,
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.unregister(registered_name)
    return cache_key


def _numeric_array(value: object, dtype: str) -> np.ndarray:
    if isinstance(value, np.ma.MaskedArray):
        return np.asarray(np.ma.asarray(value).filled(np.nan), dtype=np.dtype(dtype))
    return np.asarray(value, dtype=np.dtype(dtype))


def load_microstructure_dataset_cache(
    warehouse: MicrostructureWarehouse,
    **parameters: object,
) -> MicrostructureDataset | None:
    """Load and re-hash one exact cache match, or return None on a miss.

    Args:
        warehouse: Selected warehouse containing versioned cache receipts.
        **parameters: Exact request arguments accepted by the cache-key function.

    Returns:
        Reconstructed verified fixed-horizon dataset, or None when absent.

    Raises:
        ValueError: A request, stored manifest, row population or digest differs.
    """
    contract = _cache_request_contract(**parameters)  # type: ignore[arg-type]
    cache_key = _cache_key(contract)
    _ensure_cache_schema(warehouse, contract["feature_version"])
    dataset, _ = _read_verified_cache(warehouse.connect(), contract, cache_key)
    return dataset


def _read_verified_cache(
    connection, contract: Mapping[str, object], cache_key: str
) -> tuple[MicrostructureDataset | None, str | None]:
    selected_feature_version = contract["feature_version"]
    selected_feature_names = tuple(contract["feature_names"])
    rows_table = _rows_table(selected_feature_version)
    row_columns = _row_columns(selected_feature_version)
    manifest = connection.execute(
        f"SELECT * FROM {_MANIFEST_TABLE} WHERE cache_key = ?",
        [cache_key],
    ).fetchone()
    if manifest is None:
        return None, None
    metadata = {
        name: manifest[index]
        for index, (name, _data_type) in enumerate(_MANIFEST_COLUMNS)
    }
    evidence = contract["source_evidence"]
    expected_source_json = _canonical_json(evidence)
    expected = {
        name: value
        for name, value in contract.items()
        if name
        not in {"schema_version", "feature_names", "target_mode", "source_evidence"}
    }
    if (
        metadata["schema_version"] != _cache_schema_version(selected_feature_version)
        or any(metadata[name] != value for name, value in expected.items())
        or metadata["source_manifest_fingerprint"] != evidence["manifest_fingerprint"]
        or metadata["source_evidence_json"] != expected_source_json
        or metadata["rows_table"] != rows_table
        or not _is_sha256(metadata["dataset_fingerprint"])
    ):
        raise ValueError("microstructure cache manifest failed its evidence contract")

    projected_names = ", ".join(name for name, _data_type in row_columns[1:])
    values = connection.execute(
        f"SELECT {projected_names} FROM {rows_table} "
        "WHERE cache_key = ? ORDER BY decision_time_ms",
        [cache_key],
    ).fetchnumpy()
    arrays = {
        attribute: _numeric_array(values.pop(name), dtype)
        for name, attribute, _data_type, dtype in _ARRAY_FIELDS
    }
    features = np.empty(
        (len(arrays["decision_time_ms"]), len(selected_feature_names)),
        dtype=np.float32,
    )
    for index, name in enumerate(selected_feature_names):
        features[:, index] = _numeric_array(values.pop(name), "<f4")
    if values:
        raise ValueError("microstructure cache returned unexpected columns")
    rows = len(arrays["decision_time_ms"])
    if (
        rows != int(metadata["row_count"])
        or rows < 1
        or int(arrays["decision_time_ms"][0]) != int(metadata["first_decision_time_ms"])
        or int(arrays["decision_time_ms"][-1]) != int(metadata["last_decision_time_ms"])
        or int(arrays["decision_time_ms"][0]) < expected["requested_start_ms"]
        or int(arrays["decision_time_ms"][-1]) > expected["requested_end_ms"]
    ):
        raise ValueError("microstructure cache rows are incomplete")
    dataset = MicrostructureDataset(
        symbol=expected["symbol"],
        feature_version=selected_feature_version,
        feature_names=selected_feature_names,
        horizon_seconds=expected["horizon_seconds"],
        total_latency_ms=expected["total_latency_ms"],
        taker_fee_bps=expected["taker_fee_bps"],
        additional_slippage_bps_per_side=expected["additional_slippage_bps_per_side"],
        reference_order_notional_quote=expected["reference_order_notional_quote"],
        max_l1_participation=expected["max_l1_participation"],
        max_quote_age_ms=expected["max_quote_age_ms"],
        decision_cadence_seconds=expected["decision_cadence_seconds"],
        target_mode="fixed_horizon",
        stop_loss_bps=None,
        take_profit_bps=None,
        trigger_execution_slippage_bps=None,
        path_resolution_ms=None,
        features=features,
        source_evidence=evidence,
        trade_feature_embargo_ms=MICROSTRUCTURE_TRADE_EMBARGO_MS,
        **arrays,
    )
    validate_microstructure_dataset(dataset)
    fingerprint = _fingerprint_validated(dataset)
    if fingerprint != metadata["dataset_fingerprint"]:
        raise ValueError("microstructure cached dataset fingerprint differs")
    return dataset, fingerprint


__all__ = [
    "AGGREGATE_DEPTH_CACHE_SCHEMA_VERSION",
    "MICROSTRUCTURE_CACHE_SCHEMA_VERSION",
    "load_microstructure_dataset_cache",
    "microstructure_dataset_cache_key",
    "microstructure_dataset_fingerprint",
    "save_microstructure_dataset_cache",
]
