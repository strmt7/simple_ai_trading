from __future__ import annotations

from dataclasses import replace

import duckdb
import numpy as np
import pytest

from simple_ai_trading.microstructure_features import (
    AGGREGATE_DEPTH_FEATURE_VERSION,
    MicrostructureDataset,
    _completed_path_index_bounds,
    _net_cross_spread_cash_returns_bps,
    apply_path_aware_lifecycle_targets,
    build_executable_microstructure_dataset,
    validate_microstructure_dataset,
    verify_executable_microstructure_source,
)


def test_path_bounds_exclude_partial_entry_and_exit_buckets() -> None:
    path_times = np.asarray([1_000, 2_000, 3_000, 4_000], dtype=np.int64)
    entry_arrivals = np.asarray([1_750], dtype=np.int64)
    exit_arrivals = np.asarray([3_750], dtype=np.int64)

    starts, ends = _completed_path_index_bounds(
        path_times,
        entry_arrivals,
        exit_arrivals,
        resolution_ms=1_000,
    )

    assert starts.tolist() == [1]
    assert ends.tolist() == [2]
    assert path_times[starts[0] : ends[0]].tolist() == [2_000]


def test_path_targets_can_cross_a_utc_archive_boundary() -> None:
    boundary = 1_704_153_600_000
    connection = duckdb.connect(":memory:")
    connection.execute(
        """
        CREATE TABLE current_book_ticker_path_1s (
            symbol VARCHAR, second_ms BIGINT, min_bid DOUBLE, max_bid DOUBLE,
            close_bid DOUBLE, min_ask DOUBLE, max_ask DOUBLE, close_ask DOUBLE
        )
        """
    )
    connection.executemany(
        "INSERT INTO current_book_ticker_path_1s VALUES ('BTCUSDT', ?, ?, ?, ?, ?, ?, ?)",
        [
            (boundary - 1_000, 99.9, 100.0, 100.0, 100.1, 100.2, 100.1),
            (boundary, 100.0, 100.1, 100.0, 100.1, 100.2, 100.1),
            (boundary + 1_000, 100.0, 100.1, 100.0, 100.1, 100.2, 100.1),
        ],
    )

    class _Warehouse:
        def connect(self):
            return connection

    ones = np.ones(1, dtype=np.float64)
    dataset = MicrostructureDataset(
        symbol="BTCUSDT",
        feature_version="test",
        feature_names=("x",),
        horizon_seconds=4,
        total_latency_ms=0,
        taker_fee_bps=5.0,
        additional_slippage_bps_per_side=1.0,
        reference_order_notional_quote=1.0,
        max_l1_participation=0.10,
        max_quote_age_ms=1_000,
        decision_cadence_seconds=1,
        target_mode="fixed_horizon",
        stop_loss_bps=None,
        take_profit_bps=None,
        trigger_execution_slippage_bps=None,
        path_resolution_ms=None,
        decision_time_ms=np.asarray([boundary - 2_000], dtype=np.int64),
        long_exit_time_ms=np.asarray([boundary + 2_000], dtype=np.int64),
        short_exit_time_ms=np.asarray([boundary + 2_000], dtype=np.int64),
        features=np.zeros((1, 1), dtype=np.float32),
        long_net_bps=ones,
        short_net_bps=ones,
        entry_spread_bps=ones,
        exit_spread_bps=ones,
        entry_quote_age_ms=np.zeros(1, dtype=np.int64),
        exit_quote_age_ms=np.zeros(1, dtype=np.int64),
        entry_bid_price=100.0 * ones,
        entry_ask_price=100.1 * ones,
        fixed_exit_bid_price=100.0 * ones,
        fixed_exit_ask_price=100.1 * ones,
        entry_bid_qty=10.0 * ones,
        entry_ask_qty=10.0 * ones,
        fixed_exit_bid_qty=10.0 * ones,
        fixed_exit_ask_qty=10.0 * ones,
        long_l1_participation=0.001 * ones,
        short_l1_participation=0.001 * ones,
        long_liquidity_eligible=np.ones(1, dtype=bool),
        short_liquidity_eligible=np.ones(1, dtype=bool),
    )
    try:
        output, evidence = apply_path_aware_lifecycle_targets(
            _Warehouse(),  # type: ignore[arg-type]
            dataset,
            stop_loss_bps=500.0,
            take_profit_bps=500.0,
            trigger_execution_slippage_bps=1.0,
        )
    finally:
        connection.close()

    assert output.target_mode == "exchange_trigger_market_exit_1s_adverse_first"
    assert evidence.rows == 1
    assert evidence.long_horizon_count == 1
    long_ratio = 100.0 / 100.1
    short_ratio = 100.1 / 100.0
    assert output.long_net_bps[0] == pytest.approx(
        (long_ratio - 1.0) * 10_000.0 - 6.0 * (1.0 + long_ratio)
    )
    assert output.short_net_bps[0] == pytest.approx(
        (1.0 - short_ratio) * 10_000.0 - 6.0 * (1.0 + short_ratio)
    )


def test_cross_spread_cash_returns_use_linear_short_pnl_and_actual_notionals() -> None:
    long_net, short_net = _net_cross_spread_cash_returns_bps(
        np.asarray([100.0]),
        np.asarray([101.0]),
        np.asarray([101.5]),
        np.asarray([102.0]),
        execution_cost_bps_per_side=6.0,
    )

    long_ratio = 101.5 / 101.0
    short_ratio = 102.0 / 100.0
    np.testing.assert_allclose(
        long_net,
        [(long_ratio - 1.0) * 10_000.0 - 6.0 * (1.0 + long_ratio)],
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        short_net,
        [(1.0 - short_ratio) * 10_000.0 - 6.0 * (1.0 + short_ratio)],
        rtol=0.0,
        atol=1e-12,
    )


def test_dataset_inventory_policy_must_be_boolean() -> None:
    with pytest.raises(ValueError, match="require_full_history_inventory"):
        build_executable_microstructure_dataset(
            object(),  # type: ignore[arg-type]
            symbol="BTCUSDT",
            horizon_seconds=300,
            total_latency_ms=750,
            taker_fee_bps=5.0,
            require_full_history_inventory="false",  # type: ignore[arg-type]
        )


def test_aggregate_depth_contract_requires_all_three_official_products() -> None:
    class _Warehouse:
        certificate_kwargs: dict[str, object] | None = None

        def require_causal_feature_bars(self, _symbol: str) -> dict[str, object]:
            return {
                "verified": True,
                "is_current": True,
                "manifest_fingerprint": "a" * 64,
            }

        def require_corpus_certificate(
            self, _symbol: str, **kwargs: object
        ) -> dict[str, object]:
            self.certificate_kwargs = kwargs
            return {
                "status": "pass",
                "verified": True,
                "certificate_sha256": "b" * 64,
            }

        def connect(self):
            raise RuntimeError("stop after provenance checks")

    warehouse = _Warehouse()
    with pytest.raises(RuntimeError, match="stop after provenance"):
        build_executable_microstructure_dataset(
            warehouse,  # type: ignore[arg-type]
            symbol="BTCUSDT",
            horizon_seconds=300,
            total_latency_ms=750,
            taker_fee_bps=5.0,
            start_ms=1_000,
            end_ms=2_000,
            require_full_history_inventory=False,
            feature_version=AGGREGATE_DEPTH_FEATURE_VERSION,
        )

    assert warehouse.certificate_kwargs is not None
    assert warehouse.certificate_kwargs["required_data_types"] == (
        "bookTicker",
        "trades",
        "bookDepth",
    )
    assert warehouse.certificate_kwargs["required_start_ms"] == 1_000
    assert warehouse.certificate_kwargs["required_end_ms"] == 2_000
    assert warehouse.certificate_kwargs["require_full_history_inventory"] is False


def test_verified_source_capability_prevents_duplicate_physical_audit() -> None:
    class _Warehouse:
        causal_calls = 0
        certificate_calls = 0

        def require_causal_feature_bars(self, _symbol: str) -> dict[str, object]:
            self.causal_calls += 1
            return {
                "verified": True,
                "is_current": True,
                "manifest_fingerprint": "a" * 64,
            }

        def require_corpus_certificate(
            self, _symbol: str, **_kwargs: object
        ) -> dict[str, object]:
            self.certificate_calls += 1
            return {
                "status": "pass",
                "verified": True,
                "certificate_sha256": "b" * 64,
            }

        def connect(self):
            raise RuntimeError("stop after single source audit")

    warehouse = _Warehouse()
    verified = verify_executable_microstructure_source(
        warehouse,  # type: ignore[arg-type]
        symbol="BTCUSDT",
        start_ms=1_000,
        end_ms=2_000,
        require_full_history_inventory=True,
    )
    with pytest.raises(RuntimeError, match="single source audit"):
        build_executable_microstructure_dataset(
            warehouse,  # type: ignore[arg-type]
            symbol="BTCUSDT",
            horizon_seconds=900,
            total_latency_ms=750,
            taker_fee_bps=5.0,
            start_ms=1_000,
            end_ms=2_000,
            require_full_history_inventory=True,
            verified_source=verified,
        )

    assert warehouse.causal_calls == 1
    assert warehouse.certificate_calls == 1
    with pytest.raises(ValueError, match="capability drifted"):
        build_executable_microstructure_dataset(
            _Warehouse(),  # type: ignore[arg-type]
            symbol="BTCUSDT",
            horizon_seconds=900,
            total_latency_ms=750,
            taker_fee_bps=5.0,
            start_ms=1_000,
            end_ms=2_000,
            require_full_history_inventory=True,
            verified_source=verified,
        )


def _clock_contract_dataset() -> MicrostructureDataset:
    clocks = np.array([10_000, 15_000, 20_000], dtype=np.int64)
    ones = np.ones(3, dtype=np.float64)
    return MicrostructureDataset(
        symbol="BTCUSDT",
        feature_version="fixture",
        feature_names=("x",),
        horizon_seconds=2,
        total_latency_ms=500,
        taker_fee_bps=5.0,
        additional_slippage_bps_per_side=0.0,
        reference_order_notional_quote=100.0,
        max_l1_participation=0.1,
        max_quote_age_ms=1000,
        decision_cadence_seconds=5,
        target_mode="fixed_horizon",
        stop_loss_bps=None,
        take_profit_bps=None,
        trigger_execution_slippage_bps=None,
        path_resolution_ms=None,
        decision_time_ms=clocks,
        long_exit_time_ms=clocks + 2500,
        short_exit_time_ms=clocks + 2500,
        features=np.arange(3, dtype=np.float32).reshape(3, 1),
        long_net_bps=ones,
        short_net_bps=ones,
        entry_spread_bps=ones,
        exit_spread_bps=ones,
        entry_quote_age_ms=np.zeros(3, dtype=np.int64),
        exit_quote_age_ms=np.zeros(3, dtype=np.int64),
        entry_bid_price=100 * ones,
        entry_ask_price=101 * ones,
        fixed_exit_bid_price=100 * ones,
        fixed_exit_ask_price=101 * ones,
        entry_bid_qty=ones,
        entry_ask_qty=ones,
        fixed_exit_bid_qty=ones,
        fixed_exit_ask_qty=ones,
        long_l1_participation=0.01 * ones,
        short_l1_participation=0.01 * ones,
        long_liquidity_eligible=np.ones(3, dtype=bool),
        short_liquidity_eligible=np.ones(3, dtype=bool),
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64, np.int64])
def test_microstructure_row_selection_rejects_descending_or_duplicate_indices(dtype):
    dataset = _clock_contract_dataset()
    for indexes in ([2, 0], [1, 1], [2, 1, 0]):
        with pytest.raises(ValueError, match="row selection"):
            dataset.select_rows(np.asarray(indexes, dtype=dtype))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64, np.int64])
def test_microstructure_row_selection_preserves_valid_index_and_metadata(dtype):
    dataset = _clock_contract_dataset()
    selected = dataset.select_rows(np.asarray([0, 2], dtype=dtype))
    assert selected.rows == 2
    assert selected.feature_names == dataset.feature_names
    np.testing.assert_array_equal(
        selected.decision_time_ms, dataset.decision_time_ms[[0, 2]]
    )
    np.testing.assert_array_equal(selected.features, dataset.features[[0, 2]])
    validate_microstructure_dataset(selected)


@pytest.mark.parametrize(
    "field", ["decision_time_ms", "long_exit_time_ms", "short_exit_time_ms"]
)
@pytest.mark.parametrize(
    "kind", ["float", "boolean", "negative", "unsigned_overflow", "matrix"]
)
def test_microstructure_dataset_rejects_invalid_clock_arrays(field, kind):
    dataset = _clock_contract_dataset()
    original = getattr(dataset, field)
    if kind == "float":
        bad = original.astype(np.float64)
    elif kind == "boolean":
        bad = original.astype(bool)
    elif kind == "negative":
        bad = np.array([-1, *original[1:]], dtype=np.int64)
    elif kind == "unsigned_overflow":
        bad = np.array([1 << 63, *map(int, original[1:])], dtype=np.uint64)
    else:
        bad = original.reshape(3, 1)
    with pytest.raises(ValueError):
        validate_microstructure_dataset(replace(dataset, **{field: bad}))


def test_microstructure_dataset_rejects_unsigned_clock_reversal():
    dataset = _clock_contract_dataset()
    reversed_clocks = np.asarray([20_000, 15_000, 10_000], dtype=np.uint64)
    exits = reversed_clocks + 2500
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_microstructure_dataset(
            replace(
                dataset,
                decision_time_ms=reversed_clocks,
                long_exit_time_ms=exits,
                short_exit_time_ms=exits,
            )
        )


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.uint64, np.int64])
def test_microstructure_dataset_safe_clock_arithmetic_preserves_native_arrays(dtype):
    dataset = _clock_contract_dataset()
    converted = replace(
        dataset,
        decision_time_ms=dataset.decision_time_ms.astype(dtype),
        long_exit_time_ms=dataset.long_exit_time_ms.astype(dtype),
        short_exit_time_ms=dataset.short_exit_time_ms.astype(dtype),
    )
    validate_microstructure_dataset(converted)
    assert converted.decision_time_ms.dtype == dtype


@pytest.mark.parametrize(
    "field",
    [
        "horizon_seconds",
        "total_latency_ms",
        "path_resolution_ms",
        "decision_cadence_seconds",
    ],
)
@pytest.mark.parametrize("value", [True, 1.0, 1.5, "1", -1, 1 << 63])
def test_microstructure_dataset_rejects_inexact_lifecycle_clock_options(field, value):
    dataset = _clock_contract_dataset()
    with pytest.raises(ValueError):
        validate_microstructure_dataset(replace(dataset, **{field: value}))


def test_microstructure_dataset_rejects_lifecycle_clock_overflow_before_vector_arithmetic():
    dataset = _clock_contract_dataset()
    max_clock = (1 << 63) - 1
    clocks = np.array(
        [max_clock - 3_000, max_clock - 2_000, max_clock - 1_000], dtype=np.int64
    )
    with pytest.raises(ValueError, match="lifecycle window exceeds"):
        validate_microstructure_dataset(replace(dataset, decision_time_ms=clocks))
    with pytest.raises(ValueError, match="lifecycle window exceeds"):
        validate_microstructure_dataset(replace(dataset, horizon_seconds=max_clock))


def test_microstructure_dataset_rejects_invalid_shapes_and_exit_bounds():
    dataset = _clock_contract_dataset()
    with pytest.raises(ValueError, match="feature matrix"):
        validate_microstructure_dataset(replace(dataset, features=np.array(1)))
    with pytest.raises(ValueError, match="aligned"):
        validate_microstructure_dataset(replace(dataset, long_net_bps=np.ones((3, 1))))
    with pytest.raises(ValueError, match="lifecycle window"):
        validate_microstructure_dataset(
            replace(dataset, long_exit_time_ms=dataset.decision_time_ms)
        )
    with pytest.raises(ValueError, match="decision cadence"):
        validate_microstructure_dataset(replace(dataset, decision_cadence_seconds=61))


@pytest.mark.parametrize(
    "field",
    [
        "features",
        "long_net_bps",
        "short_net_bps",
        "entry_spread_bps",
        "exit_spread_bps",
        "entry_bid_price",
        "entry_ask_price",
        "fixed_exit_bid_price",
        "fixed_exit_ask_price",
        "entry_bid_qty",
        "entry_ask_qty",
        "fixed_exit_bid_qty",
        "fixed_exit_ask_qty",
        "long_l1_participation",
        "short_l1_participation",
    ],
)
@pytest.mark.parametrize("dtype", [bool, complex, object, str])
def test_microstructure_dataset_requires_real_numerical_array_dtype(field, dtype):
    dataset = _clock_contract_dataset()
    original = getattr(dataset, field)
    with pytest.raises(ValueError, match="numerical arrays must contain real"):
        validate_microstructure_dataset(
            replace(dataset, **{field: original.astype(dtype)})
        )


def test_microstructure_dataset_rejects_nonrepresentable_numerical_value():
    dataset = _clock_contract_dataset()
    values = np.ones(3, dtype=np.longdouble)
    values[-1] = (
        np.finfo(np.longdouble).max
        if np.finfo(np.longdouble).max > np.finfo(np.float64).max
        else np.inf
    )
    with pytest.raises(ValueError, match="non-finite values"):
        validate_microstructure_dataset(replace(dataset, long_net_bps=values))


@pytest.mark.parametrize("field", ["entry_quote_age_ms", "exit_quote_age_ms"])
@pytest.mark.parametrize(
    "ages",
    [
        np.array([0.0, 1.0, 2.0]),
        np.array([False, True, False]),
        np.array([-1, 0, 0]),
        np.array([0, 0, 2**63], dtype=np.uint64),
        np.array([0, 1, 1001]),
    ],
)
def test_microstructure_dataset_requires_exact_and_bounded_quote_ages(field, ages):
    with pytest.raises(ValueError, match=field):
        validate_microstructure_dataset(
            replace(_clock_contract_dataset(), **{field: ages})
        )


@pytest.mark.parametrize(
    "field", ["long_liquidity_eligible", "short_liquidity_eligible"]
)
@pytest.mark.parametrize("dtype", [int, float, str])
def test_microstructure_dataset_requires_boolean_liquidity_evidence(field, dtype):
    dataset = _clock_contract_dataset()
    with pytest.raises(ValueError, match="eligibility must be boolean"):
        validate_microstructure_dataset(
            replace(dataset, **{field: getattr(dataset, field).astype(dtype)})
        )


@pytest.mark.parametrize(
    "field",
    [
        "reference_order_notional_quote",
        "max_l1_participation",
        "taker_fee_bps",
        "additional_slippage_bps_per_side",
    ],
)
@pytest.mark.parametrize(
    "value", [True, np.bool_(False), "0.1", float("nan"), float("inf"), 10**400]
)
def test_microstructure_dataset_requires_finite_real_scalar_economics(field, value):
    with pytest.raises(ValueError, match=field):
        validate_microstructure_dataset(
            replace(_clock_contract_dataset(), **{field: value})
        )


@pytest.mark.parametrize("value", [True, 1000.0, "1000", 0, 2**63])
def test_microstructure_dataset_requires_native_maximum_quote_age(value):
    with pytest.raises(ValueError, match="max_quote_age_ms"):
        validate_microstructure_dataset(
            replace(_clock_contract_dataset(), max_quote_age_ms=value)
        )


def test_microstructure_dataset_preserves_valid_narrow_ages_and_real_economics():
    dataset = _clock_contract_dataset()
    selected = replace(
        dataset,
        features=dataset.features.astype(np.float64),
        entry_quote_age_ms=np.array([0, 1, 1000], dtype=np.uint16),
        exit_quote_age_ms=np.array([0, 1, 1000], dtype=np.int16),
        long_net_bps=dataset.long_net_bps.astype(np.longdouble),
        reference_order_notional_quote=np.int64(100),
        taker_fee_bps=np.float32(5.0),
    )
    validate_microstructure_dataset(selected)
    assert selected.entry_quote_age_ms.dtype == np.uint16
    assert selected.long_net_bps.dtype == np.longdouble


@pytest.mark.parametrize(
    "field",
    [
        "features",
        "decision_time_ms",
        "long_exit_time_ms",
        "entry_quote_age_ms",
        "long_net_bps",
        "entry_bid_price",
        "long_liquidity_eligible",
    ],
)
def test_microstructure_dataset_rejects_hidden_masked_evidence(field):
    dataset = _clock_contract_dataset()
    value = getattr(dataset, field)
    mask = np.zeros(value.shape, dtype=bool)
    mask.flat[0] = True
    changed = replace(dataset, **{field: np.ma.array(value, mask=mask)})
    with pytest.raises(ValueError, match="masked evidence"):
        validate_microstructure_dataset(changed)
    with pytest.raises(ValueError, match="masked"):
        changed.select_rows(np.array([0, 2]))


def test_microstructure_row_selection_requires_actual_unmasked_integer_vector():
    dataset = _clock_contract_dataset()
    for invalid in ([0, 2], np.ma.array([0, 2], mask=[False, True])):
        with pytest.raises(ValueError, match="row selection"):
            dataset.select_rows(invalid)
    valid = np.ma.array([0, 2], mask=False, dtype=np.uint16)
    result = dataset.select_rows(valid)
    np.testing.assert_array_equal(
        result.decision_time_ms, dataset.decision_time_ms[[0, 2]]
    )
    validate_microstructure_dataset(result)


def test_microstructure_cash_return_rejects_masked_quote_input():
    quote = np.array([100.0, 101.0])
    with pytest.raises(ValueError, match="cash-return inputs"):
        _net_cross_spread_cash_returns_bps(
            np.ma.array(quote, mask=[False, True]),
            quote,
            quote,
            quote,
            execution_cost_bps_per_side=0,
        )
