from __future__ import annotations

from dataclasses import replace

import duckdb
import numpy as np
import pytest

from simple_ai_trading.microstructure_features import (
    MICROSTRUCTURE_FEATURE_NAMES,
    MICROSTRUCTURE_FEATURE_VERSION,
    MicrostructureDataset,
    _net_cross_spread_cash_returns_bps,
)
from simple_ai_trading.microstructure_signal_decay import (
    AsOfBboQuotes,
    average_ranks,
    build_horizon_path,
    chronological_nonoverlapping_mask,
    daily_direction_metrics,
    direction_metrics,
    exact_horizon_rows,
    linear_cross_spread_cash_returns_bps,
    load_bbo_quotes_asof,
    placebo_summary,
    placebo_weighted_auc_distribution,
    ranked_event_outcomes,
    routed_cost_metrics,
    spearman_information_coefficient,
    weighted_roc_auc,
)


_DAY_MS = 86_400_000


def _dataset(rows: int = 24) -> MicrostructureDataset:
    decisions = np.arange(rows, dtype=np.int64) * 5_000 + 10_000
    steps = np.where(np.arange(rows) % 2 == 0, 0.20, -0.10)
    mid = 100.0 + np.cumsum(steps)
    entry_bid = mid - 0.05
    entry_ask = mid + 0.05
    features = np.zeros(
        (rows, len(MICROSTRUCTURE_FEATURE_NAMES)),
        dtype=np.float32,
    )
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
        long_net_bps=np.zeros(rows),
        short_net_bps=np.zeros(rows),
        entry_spread_bps=np.full(rows, 10.0),
        exit_spread_bps=np.full(rows, 10.0),
        entry_quote_age_ms=np.full(rows, 25, dtype=np.int64),
        exit_quote_age_ms=np.full(rows, 30, dtype=np.int64),
        entry_bid_price=entry_bid,
        entry_ask_price=entry_ask,
        fixed_exit_bid_price=entry_bid,
        fixed_exit_ask_price=entry_ask,
        entry_bid_qty=np.full(rows, 1_000.0),
        entry_ask_qty=np.full(rows, 1_000.0),
        fixed_exit_bid_qty=np.full(rows, 1_000.0),
        fixed_exit_ask_qty=np.full(rows, 1_000.0),
        long_l1_participation=np.full(rows, 0.01),
        short_l1_participation=np.full(rows, 0.01),
        long_liquidity_eligible=np.ones(rows, dtype=bool),
        short_liquidity_eligible=np.ones(rows, dtype=bool),
    )


def _zero_latency_quotes(dataset: MicrostructureDataset) -> AsOfBboQuotes:
    rows = dataset.rows
    return AsOfBboQuotes(
        arrival_time_ms=dataset.decision_time_ms.copy(),
        available_time_ms=dataset.decision_time_ms.copy(),
        last_transaction_time_ms=dataset.decision_time_ms.copy(),
        bid_price=dataset.entry_bid_price.copy(),
        bid_qty=dataset.entry_bid_qty.copy(),
        ask_price=dataset.entry_ask_price.copy(),
        ask_qty=dataset.entry_ask_qty.copy(),
        quote_age_ms=np.zeros(rows, dtype=np.int64),
        valid=np.ones(rows, dtype=bool),
    )


def test_exact_horizon_rows_require_exact_same_day_support() -> None:
    times = np.asarray(
        [_DAY_MS - 5_000, _DAY_MS, _DAY_MS + 5_000],
        dtype=np.int64,
    )

    source, future, exclusions = exact_horizon_rows(
        times,
        np.asarray([0, 1], dtype=np.int64),
        horizon_seconds=5,
    )

    assert source.tolist() == [1]
    assert future.tolist() == [2]
    assert exclusions == {
        "requested_event_rows": 2,
        "missing_exact_future_row": 0,
        "cross_utc_day": 1,
        "retained_rows": 1,
    }


def test_cross_spread_returns_charge_actual_entry_and_exit_notionals() -> None:
    long_gross, short_gross, long_net, short_net = linear_cross_spread_cash_returns_bps(
        np.asarray([100.0]),
        np.asarray([101.0]),
        np.asarray([101.5]),
        np.asarray([102.0]),
        execution_cost_bps_per_side=6.0,
    )
    long_ratio = 101.5 / 101.0
    short_ratio = 102.0 / 100.0

    assert long_gross[0] == pytest.approx((long_ratio - 1.0) * 10_000.0)
    assert short_gross[0] == pytest.approx((1.0 - short_ratio) * 10_000.0)
    assert long_net[0] == pytest.approx(long_gross[0] - 6.0 * (1.0 + long_ratio))
    assert short_net[0] == pytest.approx(short_gross[0] - 6.0 * (1.0 + short_ratio))


def test_weighted_auc_handles_ties_and_class_weights_exactly() -> None:
    labels = np.asarray([0, 1, 0, 1], dtype=np.int8)
    weights = np.asarray([1.0, 2.0, 3.0, 4.0])

    assert weighted_roc_auc(labels, labels.astype(float), weights) == 1.0
    assert weighted_roc_auc(labels, np.zeros(4), weights) == 0.5
    assert (
        weighted_roc_auc(
            np.zeros(4, dtype=np.int8),
            np.arange(4, dtype=float),
            weights,
        )
        is None
    )


def test_read_only_asof_bbo_query_rejects_stale_quotes(tmp_path) -> None:
    del tmp_path
    connection = duckdb.connect(":memory:")
    connection.execute(
        """
        CREATE TABLE current_book_ticker_100ms (
            symbol VARCHAR, bucket_ms BIGINT, close_bid DOUBLE,
            close_bid_qty DOUBLE, close_ask DOUBLE, close_ask_qty DOUBLE,
            last_transaction_time_ms BIGINT, available_time_ms BIGINT
        )
        """
    )
    connection.executemany(
        "INSERT INTO current_book_ticker_100ms VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("BTCUSDT", 1_000, 99.0, 10.0, 100.0, 10.0, 1_400, 1_400),
            ("BTCUSDT", 2_000, 100.0, 11.0, 101.0, 12.0, 2_300, 2_300),
        ],
    )

    class _Warehouse:
        def connect(self):
            return connection

    try:
        quotes = load_bbo_quotes_asof(
            _Warehouse(),  # type: ignore[arg-type]
            symbol="BTCUSDT",
            arrival_time_ms=np.asarray([1_500, 2_500, 4_000], dtype=np.int64),
            maximum_quote_age_ms=1_000,
        )
    finally:
        connection.close()

    assert quotes.bid_price.tolist() == [99.0, 100.0, 100.0]
    assert quotes.ask_price.tolist() == [100.0, 101.0, 101.0]
    assert quotes.quote_age_ms.tolist() == [100, 200, 1_700]
    assert quotes.valid.tolist() == [True, True, False]


def test_horizon_path_metrics_are_complete_and_placebo_is_reproducible() -> None:
    dataset = _dataset()
    endpoints = np.arange(dataset.rows - 1, dtype=np.int64)
    path = build_horizon_path(
        dataset,
        endpoints,
        _zero_latency_quotes(dataset),
        horizon_seconds=5,
    )
    signal = np.sign(path.delayed_midquote_return_bps)

    direction = direction_metrics(path, signal)
    daily = daily_direction_metrics(path, signal)
    costs = routed_cost_metrics(path, signal)
    ranked = ranked_event_outcomes(path, signal, requested_counts=[5, 10, 100])
    first = placebo_weighted_auc_distribution(
        path,
        signal,
        replicates=20,
        seed=3601,
    )
    second = placebo_weighted_auc_distribution(
        path,
        signal,
        replicates=20,
        seed=3601,
    )
    summary = placebo_summary(direction["weighted_roc_auc"], first)

    assert path.rows == dataset.rows - 1
    assert direction["weighted_roc_auc"] == 1.0
    assert direction["weighted_direction_accuracy"] == 1.0
    assert len(daily) == 1
    assert np.all(chronological_nonoverlapping_mask(path))
    assert costs["routed_rows"] == path.rows
    assert costs["delayed_l1_eligible_rows"] == path.rows
    assert costs["zero_latency_comparable_rows"] == path.rows
    assert ranked[-1]["actual_rows"] == path.rows
    assert all(item["event_outcomes_not_executable_trades"] for item in ranked)
    assert np.array_equal(first, second)
    assert summary["replicates"] == 20
    assert summary["formal_multiple_testing_significance_claim"] is False


@pytest.mark.parametrize(
    "values",
    [
        np.array([True]),
        np.array(["1"]),
        np.array([1], dtype=object),
        np.array([np.nan]),
        np.array([[1]]),
        [1],
    ],
)
def test_rank_and_spearman_require_actual_finite_real_vectors(values):
    with pytest.raises(ValueError, match="rank inputs"):
        average_ranks(values)
    with pytest.raises(ValueError, match="Spearman inputs"):
        spearman_information_coefficient(values, np.ones(1))
    with pytest.raises(ValueError, match="Spearman inputs"):
        spearman_information_coefficient(np.ones(1), values)


def test_shared_average_ranks_match_exact_stable_tie_reference():
    rng = np.random.default_rng(2468)
    for values in (
        np.array([], dtype=np.uint16),
        np.arange(100),
        rng.integers(-5, 6, size=1000),
    ):
        expected = np.array(
            [
                np.count_nonzero(values < value)
                + (np.count_nonzero(values == value) - 1) / 2
                for value in values
            ]
        )
        np.testing.assert_array_equal(average_ranks(values), expected)
    assert spearman_information_coefficient(np.arange(3), np.arange(3)[::-1]) == -1.0
    assert spearman_information_coefficient(np.ones(3), np.arange(3)) is None
    assert spearman_information_coefficient(np.ones(1), np.ones(1)) is None
    with pytest.raises(ValueError, match="Spearman inputs"):
        spearman_information_coefficient(np.ones(1), np.ones(2))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("decision_time_ms", np.array([0.0, 5000.0])),
        ("decision_time_ms", np.array([-1, 5000])),
        ("decision_time_ms", np.array([0, 2**63], dtype=np.uint64)),
        ("decision_time_ms", np.array([5000, 0])),
        ("endpoints", np.array([0.5])),
        ("endpoints", np.array([2**63], dtype=np.uint64)),
        ("endpoints", np.array([True])),
        ("endpoints", np.array([], dtype=np.int64)),
        ("endpoints", np.array([2])),
        ("horizon_seconds", True),
        ("horizon_seconds", 1.5),
        ("horizon_seconds", "5"),
        ("horizon_seconds", 2**63),
        ("horizon_seconds", 2**62),
    ],
)
def test_exact_horizon_rejects_lossy_or_unrepresentable_clock_identity(field, value):
    kwargs = {
        "decision_time_ms": np.array([0, 5000]),
        "endpoints": np.array([0]),
        "horizon_seconds": 5,
    }
    with pytest.raises(ValueError, match="exact horizon"):
        exact_horizon_rows(**(kwargs | {field: value}))


def test_exact_horizon_preserves_wide_valid_clocks_and_rejects_source_overflow():
    source, future, counts = exact_horizon_rows(
        np.array([0, 5000], dtype=np.uint64),
        np.array([0], dtype=np.uint16),
        horizon_seconds=5,
    )
    assert source.tolist() == [0] and future.tolist() == [1]
    assert counts["retained_rows"] == 1
    with pytest.raises(ValueError, match="exact horizon"):
        exact_horizon_rows(np.array([2**63 - 2000]), np.array([0]), horizon_seconds=5)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("symbol", True),
        ("symbol", None),
        ("symbol", ""),
        ("arrival_time_ms", np.array([1.0])),
        ("arrival_time_ms", np.array([-1])),
        ("arrival_time_ms", np.array([2**63], dtype=np.uint64)),
        ("arrival_time_ms", np.array([2, 1])),
        ("arrival_time_ms", np.array([], dtype=np.int64)),
        ("maximum_quote_age_ms", True),
        ("maximum_quote_age_ms", 1.5),
        ("maximum_quote_age_ms", "5"),
        ("maximum_quote_age_ms", 0),
    ],
)
def test_asof_request_rejects_invalid_native_identity_before_query(field, value):
    kwargs = {
        "symbol": "BTCUSDT",
        "arrival_time_ms": np.array([1]),
        "maximum_quote_age_ms": 5,
    }
    with pytest.raises(ValueError, match="BBO ASOF request"):
        load_bbo_quotes_asof(None, **(kwargs | {field: value}))


def test_asof_rejects_transaction_after_quote_availability_and_bounds_int64():
    connection = duckdb.connect(":memory:")
    connection.execute(
        """
        CREATE TABLE current_book_ticker_100ms (
            symbol VARCHAR, bucket_ms BIGINT, close_bid DOUBLE,
            close_bid_qty DOUBLE, close_ask DOUBLE, close_ask_qty DOUBLE,
            last_transaction_time_ms BIGINT, available_time_ms BIGINT
        )
        """
    )
    connection.execute(
        "INSERT INTO current_book_ticker_100ms VALUES ('BTCUSDT', 1, 99, 10, 100, 10, 5, 4)"
    )

    class _Warehouse:
        def connect(self):
            return connection

    try:
        quotes = load_bbo_quotes_asof(
            _Warehouse(),
            symbol="btcusdt",
            arrival_time_ms=np.array([0, 10, 2**63 - 1]),
            maximum_quote_age_ms=2**63 - 1,
        )
    finally:
        connection.close()
    assert quotes.quote_age_ms.tolist() == [-1, 5, 2**63 - 6]
    assert not np.any(quotes.valid)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("labels", np.array([0.0, 1.0])),
        ("labels", np.array([0, 257])),
        ("labels", np.array([0, 1], dtype=object)),
        ("labels", ["0", "1"]),
        ("labels", np.array([0, -1])),
        ("scores", np.array([True, False])),
        ("scores", np.array(["0", "1"])),
        ("scores", np.array([0, np.nan])),
        ("sample_weight", np.array([True, True])),
        ("sample_weight", np.array(["1", "2"])),
        ("sample_weight", np.array([1, 0])),
        ("sample_weight", np.array([1, np.inf])),
        ("sample_weight", np.array([1])),
    ],
)
def test_weighted_auc_requires_native_binary_and_real_weight_vectors(field, value):
    kwargs = {
        "labels": np.array([0, 1]),
        "scores": np.array([0.1, 0.2]),
        "sample_weight": np.ones(2),
    }
    with pytest.raises(ValueError, match="weighted AUC"):
        weighted_roc_auc(**(kwargs | {field: value}))


@pytest.mark.parametrize("scale", [1e-300, 1e300, 1e308])
def test_weighted_auc_is_stable_for_extreme_finite_class_weights(scale):
    labels = np.array([False, True, False, True])
    weights = np.full(4, scale)
    with np.errstate(all="raise"):
        assert weighted_roc_auc(labels, labels.astype(float), weights) == 1.0
        assert weighted_roc_auc(labels, np.zeros(4), weights) == 0.5
        assert weighted_roc_auc(labels, (~labels).astype(float), weights) == 0.0
    assert (
        weighted_roc_auc(labels, np.zeros(4), np.array([1e300, 1e-300, 1e300, 1e-300]))
        == 0.5
    )


def test_weighted_auc_preserves_weighted_pairwise_reference():
    labels = np.array([0, 1, 0, 1, 0, 1], dtype=np.uint16)
    scores = np.array([0.4, 0.1, 0.2, 0.4, 0.7, 0.8])
    weights = np.array([1.0, 2.0, 3.0, 4.0, 2.0, 1.0])
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    expected = sum(
        weights[i]
        * weights[j]
        * (1 if scores[i] > scores[j] else 0.5 if scores[i] == scores[j] else 0)
        for i in positive
        for j in negative
    ) / (np.sum(weights[positive]) * np.sum(weights[negative]))
    assert weighted_roc_auc(labels, scores, weights) == expected
    assert (
        weighted_roc_auc(np.array([], dtype=bool), np.array([]), np.array([])) is None
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("entry_bid", np.array([True])),
        ("entry_bid", np.array(["99"])),
        ("entry_bid", np.array([99], dtype=object)),
        ("entry_bid", np.array([[99]])),
        ("entry_bid", [99]),
        ("entry_bid", np.array([0])),
        ("entry_bid", np.array([101])),
        ("exit_ask", np.array([97])),
        ("exit_bid", np.array([99, 100])),
        ("exit_bid", np.array([np.nan])),
        ("execution_cost_bps_per_side", True),
        ("execution_cost_bps_per_side", "6"),
        ("execution_cost_bps_per_side", -1),
        ("execution_cost_bps_per_side", np.inf),
    ],
)
def test_shared_cross_spread_contract_rejects_invalid_quote_and_cost_evidence(
    field, value
):
    kwargs = {
        "entry_bid": np.array([99.0]),
        "entry_ask": np.array([100.0]),
        "exit_bid": np.array([98.0]),
        "exit_ask": np.array([99.0]),
        "execution_cost_bps_per_side": 6.0,
    }
    for calculate in (
        linear_cross_spread_cash_returns_bps,
        _net_cross_spread_cash_returns_bps,
    ):
        with pytest.raises(ValueError, match="cross-spread cash-return inputs"):
            calculate(**(kwargs | {field: value}))


@pytest.mark.parametrize("cost", [0.0, 1e308])
def test_shared_cross_spread_rejects_unrepresentable_linear_cash_returns(cost):
    entry = np.array([1e-308])
    exit_ = np.array([1e308])
    with np.errstate(all="raise"):
        for calculate in (
            linear_cross_spread_cash_returns_bps,
            _net_cross_spread_cash_returns_bps,
        ):
            with pytest.raises(ValueError, match="outputs are not representable"):
                calculate(entry, entry, exit_, exit_, execution_cost_bps_per_side=cost)


def test_shared_cross_spread_matches_both_side_formula_and_net_only_path():
    entry_bid = np.array([99, 100, 101], dtype=np.uint16)
    entry_ask = np.array([100, 101, 101], dtype=np.uint16)
    exit_bid = np.array([102, 98, 101], dtype=np.float32)
    exit_ask = np.array([103, 99, 101], dtype=np.float32)
    cost = 6.0
    long_ratio = exit_bid.astype(float) / entry_ask.astype(float)
    short_ratio = exit_ask.astype(float) / entry_bid.astype(float)
    gross_long = (long_ratio - 1.0) * 10_000.0
    gross_short = (1.0 - short_ratio) * 10_000.0
    expected = (
        gross_long,
        gross_short,
        gross_long - cost * (1 + long_ratio),
        gross_short - cost * (1 + short_ratio),
    )
    result = linear_cross_spread_cash_returns_bps(
        entry_bid, entry_ask, exit_bid, exit_ask, execution_cost_bps_per_side=cost
    )
    for actual, wanted in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, wanted)
    result_net = _net_cross_spread_cash_returns_bps(
        entry_bid, entry_ask, exit_bid, exit_ask, execution_cost_bps_per_side=cost
    )
    for actual, wanted in zip(result_net, expected[2:], strict=True):
        np.testing.assert_array_equal(actual, wanted)
    empty = np.array([], dtype=np.float64)
    assert all(
        not arr.size
        for arr in linear_cross_spread_cash_returns_bps(
            empty, empty, empty, empty, execution_cost_bps_per_side=0
        )
    )


@pytest.mark.parametrize(
    "kind",
    [
        "arrival_type",
        "arrival_order",
        "availability_type",
        "future_transaction",
        "future_availability",
        "wrong_age",
        "stale",
        "mask",
        "mask_shape",
        "quote_shape",
        "quote_type",
        "crossed",
        "invalid_qty",
        "nan_valid",
    ],
)
def test_horizon_path_rejects_inconsistent_zero_latency_quote_identity(kind):
    dataset = _dataset(rows=3)
    quotes = _zero_latency_quotes(dataset)
    times = quotes.arrival_time_ms
    edits = {
        "arrival_type": {"arrival_time_ms": times.astype(float)},
        "arrival_order": {"arrival_time_ms": times[::-1]},
        "availability_type": {
            "available_time_ms": quotes.available_time_ms.astype(float)
        },
        "future_transaction": {"last_transaction_time_ms": times + 1},
        "future_availability": {"available_time_ms": times + 1},
        "wrong_age": {"quote_age_ms": np.ones(3, dtype=np.int64)},
        "stale": {
            "last_transaction_time_ms": times - 1001,
            "quote_age_ms": np.full(3, 1001),
        },
        "mask": {"valid": np.ones(3, dtype=np.int8)},
        "mask_shape": {"valid": np.ones(2, dtype=bool)},
        "quote_shape": {"bid_price": np.ones(2)},
        "quote_type": {"ask_qty": np.ones(3, dtype=bool)},
        "crossed": {"bid_price": quotes.ask_price + 1},
        "invalid_qty": {"bid_qty": np.zeros(3)},
        "nan_valid": {"ask_price": np.full(3, np.nan)},
    }
    with pytest.raises(ValueError, match="zero-latency quote contract"):
        build_horizon_path(
            dataset, np.array([0, 1]), replace(quotes, **edits[kind]), horizon_seconds=5
        )


def test_horizon_path_retains_invalid_quote_rows_as_explicit_missing_comparisons():
    dataset = _dataset(rows=3)
    quotes = _zero_latency_quotes(dataset)
    valid = np.array([True, False, True])
    missing_price = quotes.bid_price.copy()
    missing_price[1] = np.nan
    missing_clock = quotes.last_transaction_time_ms.copy()
    missing_clock[1] = -1
    ages = np.array([0, -1, 0], dtype=np.int64)
    changed = replace(
        quotes,
        valid=valid,
        bid_price=missing_price,
        last_transaction_time_ms=missing_clock,
        quote_age_ms=ages,
    )
    path = build_horizon_path(dataset, np.array([0, 1]), changed, horizon_seconds=5)
    assert path.rows == 2
    assert path.exclusion_counts["zero_latency_entry_or_exit_quote_invalid"] == 2
    assert not np.any(path.zero_latency_quote_valid)
    assert np.all(np.isnan(path.zero_latency_long_net_bps))
    assert not np.any(path.zero_latency_short_liquidity_eligible)
    incomplete = replace(
        quotes,
        arrival_time_ms=quotes.arrival_time_ms + 1,
        available_time_ms=quotes.available_time_ms + 1,
        last_transaction_time_ms=quotes.last_transaction_time_ms + 1,
    )
    with pytest.raises(ValueError, match="zero-latency quote support is incomplete"):
        build_horizon_path(dataset, np.array([0, 1]), incomplete, horizon_seconds=5)


def test_horizon_midpoint_preserves_representable_linear_returns_at_extreme_quotes():
    dataset = _dataset(rows=3)
    bid = np.array([1e308, 1.01e308, 1.02e308])
    ask = np.nextafter(bid, np.inf)
    changed = replace(
        dataset,
        entry_bid_price=bid,
        entry_ask_price=ask,
        entry_bid_qty=np.ones(3),
        entry_ask_qty=np.ones(3),
    )
    with np.errstate(all="raise"):
        path = build_horizon_path(
            changed, np.array([0, 1]), _zero_latency_quotes(changed), horizon_seconds=5
        )
    midpoint = bid / 2 + ask / 2
    expected = (midpoint[1:] / midpoint[:-1] - 1.0) * 10_000
    np.testing.assert_array_equal(path.delayed_midquote_return_bps, expected)
    assert np.all(np.isfinite(path.delayed_long_net_bps))


def _supported_signal_path():
    dataset = _dataset(rows=7)
    return build_horizon_path(
        dataset, np.arange(6), _zero_latency_quotes(dataset), horizon_seconds=5
    )


@pytest.mark.parametrize(
    "kind", ["boolean", "string", "object", "list", "short", "matrix"]
)
def test_signal_diagnostics_share_exact_aligned_real_vector_admission(kind):
    path = _supported_signal_path()
    valid = np.ones(path.rows)
    malformed = {
        "boolean": valid.astype(bool),
        "string": valid.astype(str),
        "object": valid.astype(object),
        "list": valid.tolist(),
        "short": valid[:-1],
        "matrix": valid.reshape(-1, 1),
    }[kind]
    for diagnostic in (
        direction_metrics,
        daily_direction_metrics,
        routed_cost_metrics,
        lambda p, s: ranked_event_outcomes(p, s, requested_counts=(1,)),
        lambda p, s: placebo_weighted_auc_distribution(p, s, replicates=1, seed=0),
    ):
        with pytest.raises(ValueError, match="signal vector"):
            diagnostic(path, malformed)


@pytest.mark.parametrize(
    "mask",
    [
        np.ones(6, dtype=np.int8),
        [True] * 6,
        np.ones((6, 1), dtype=bool),
        np.ones(5, dtype=bool),
    ],
)
def test_direction_and_cost_metrics_require_actual_boolean_row_masks(mask):
    path = _supported_signal_path()
    for diagnostic in (direction_metrics, routed_cost_metrics):
        with pytest.raises(ValueError, match="row mask"):
            diagnostic(path, np.ones(path.rows), row_mask=mask)


@pytest.mark.parametrize("counts", [(True,), (1.5,), ("1",), (0,), (2**63,), "3", {3}])
def test_ranked_signal_event_counts_are_exact_positive_integer_requests(counts):
    path = _supported_signal_path()
    with pytest.raises(ValueError, match="ranked event count"):
        ranked_event_outcomes(path, np.ones(path.rows), requested_counts=counts)


def test_signal_admission_preserves_nonfinite_exclusions_and_valid_numeric_widths():
    path = _supported_signal_path()
    signal = np.sign(path.delayed_midquote_return_bps)
    signal[0] = np.nan
    signal[-1] = np.inf
    valid = np.isfinite(signal)
    report = direction_metrics(path, signal)
    assert report == direction_metrics(path, signal, row_mask=valid)
    assert report == direction_metrics(path, signal.astype(np.float32))
    assert report["rows"] == 4
    assert routed_cost_metrics(path, signal)["routed_rows"] == 4
    assert (
        ranked_event_outcomes(
            path, signal, requested_counts=np.array([10], dtype=np.uint16)
        )[0]["actual_rows"]
        == 4
    )
    assert placebo_weighted_auc_distribution(
        path, signal, replicates=3, seed=0
    ).shape == (3,)
    if np.finfo(np.longdouble).max > np.finfo(np.float64).max:
        excessive = np.full(path.rows, np.finfo(np.longdouble).max, dtype=np.longdouble)
        with pytest.raises(ValueError, match="signal vector"):
            direction_metrics(path, excessive)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("replicates", True),
        ("replicates", 1.5),
        ("replicates", "1"),
        ("replicates", 0),
        ("replicates", 100001),
        ("seed", True),
        ("seed", -1),
        ("seed", 1.5),
        ("seed", "0"),
        ("seed", 2**63),
    ],
)
def test_placebo_requires_native_bounded_replicates_and_seed(field, value):
    path = _supported_signal_path()
    signal = np.sign(path.delayed_midquote_return_bps)
    controls = {"replicates": 3, "seed": 0}
    with pytest.raises(ValueError, match="placebo contract"):
        placebo_weighted_auc_distribution(path, signal, **(controls | {field: value}))


def test_placebo_requires_finite_positive_weights_before_permutation():
    path = _supported_signal_path()
    signal = np.sign(path.delayed_midquote_return_bps)
    for malformed in (path.uniqueness_weight[:-1], path.uniqueness_weight.tolist()):
        with pytest.raises(ValueError, match="placebo contract"):
            placebo_weighted_auc_distribution(
                replace(path, uniqueness_weight=malformed), signal, replicates=3, seed=0
            )
    for weight in (np.nan, np.inf, -1.0, 0.0):
        changed = path.uniqueness_weight.copy()
        changed[0] = weight
        with pytest.raises(ValueError, match="placebo contract"):
            placebo_weighted_auc_distribution(
                replace(path, uniqueness_weight=changed), signal, replicates=3, seed=0
            )


@pytest.mark.parametrize("value", [None, True, "0.5", np.nan, 10**400])
def test_placebo_summary_requires_actual_finite_observed_statistic(value):
    with pytest.raises(ValueError, match="observed placebo statistic"):
        placebo_summary(value, np.array([0.3, 0.7]))


@pytest.mark.parametrize(
    "samples",
    [
        np.array([True]),
        np.array(["0.5"]),
        np.array([0.5], dtype=object),
        np.array([]),
        np.array([np.inf]),
        np.ones((1, 1)),
    ],
)
def test_placebo_summary_requires_nonempty_finite_real_vector(samples):
    with pytest.raises(ValueError, match="placebo samples"):
        placebo_summary(0.5, samples)


@pytest.mark.parametrize("scale", [1e-300, 1e300, 1e308])
def test_placebo_auc_preserves_exact_bounded_results_for_extreme_weights(scale):
    path = _supported_signal_path()
    signal = np.sign(path.delayed_midquote_return_bps)
    baseline = replace(path, uniqueness_weight=np.ones(path.rows))
    extreme = replace(path, uniqueness_weight=np.full(path.rows, scale))
    with np.errstate(all="raise"):
        expected = placebo_weighted_auc_distribution(
            baseline, signal, replicates=20, seed=42
        )
        actual = placebo_weighted_auc_distribution(
            extreme, signal, replicates=20, seed=42
        )
    np.testing.assert_array_equal(actual, expected)
    assert np.all((actual >= 0.0) & (actual <= 1.0))


@pytest.mark.parametrize(
    "observed, samples",
    [
        (-0.1, np.array([0.5])),
        (1.1, np.array([0.5])),
        (0.5, np.array([-0.1])),
        (0.5, np.array([1.1])),
    ],
)
def test_placebo_summary_requires_actual_auc_domain(observed, samples):
    with pytest.raises(ValueError, match="placebo"):
        placebo_summary(observed, samples)


def test_daily_direction_metrics_use_exact_chronological_partitions():
    dataset = _dataset(rows=24)
    time = dataset.decision_time_ms + np.repeat([0, _DAY_MS, 3 * _DAY_MS], 8)
    dataset = replace(
        dataset,
        decision_time_ms=time,
        long_exit_time_ms=time + 300750,
        short_exit_time_ms=time + 300750,
    )
    path = build_horizon_path(
        dataset, np.arange(23), _zero_latency_quotes(dataset), horizon_seconds=5
    )
    signal = np.sign(path.delayed_midquote_return_bps)
    signal[::4] = 0
    signal[1] = np.nan
    days = path.decision_time_ms // _DAY_MS
    expected = [
        {"utc_day": int(day), **direction_metrics(path, signal, row_mask=days == day)}
        for day in np.unique(days)
    ]
    assert daily_direction_metrics(path, signal) == expected
    assert [record["utc_day"] for record in expected] == [0, 1, 3]
    with pytest.raises(ValueError, match="decision clocks"):
        daily_direction_metrics(
            replace(path, decision_time_ms=path.decision_time_ms[::-1]), signal
        )
    with pytest.raises(ValueError, match="direction metric evidence"):
        daily_direction_metrics(
            replace(path, uniqueness_weight=path.uniqueness_weight[:-1]), signal
        )
    empty = replace(
        path,
        source_indexes=path.source_indexes[:0],
        decision_time_ms=path.decision_time_ms[:0],
        delayed_midquote_return_bps=path.delayed_midquote_return_bps[:0],
        uniqueness_weight=path.uniqueness_weight[:0],
    )
    assert daily_direction_metrics(empty, np.array([])) == []


@pytest.mark.parametrize("horizon", [1, 5, 10, 17, 1000, 2**62])
def test_nonoverlap_uses_exact_ordered_day_and_next_event_boundaries(horizon):
    dataset = _dataset(rows=30)
    times = dataset.decision_time_ms + np.repeat([0, _DAY_MS, 3 * _DAY_MS], 10)
    dataset = replace(
        dataset,
        decision_time_ms=times,
        long_exit_time_ms=times + 300750,
        short_exit_time_ms=times + 300750,
    )
    path = build_horizon_path(
        dataset, np.arange(29), _zero_latency_quotes(dataset), horizon_seconds=5
    )
    path = replace(path, horizon_seconds=horizon)
    expected = np.zeros(path.rows, dtype=bool)
    days = path.decision_time_ms // _DAY_MS
    for day in np.unique(days):
        next_time = -1
        for index in np.flatnonzero(days == day):
            if path.decision_time_ms[index] >= next_time:
                expected[index] = True
                next_time = int(path.decision_time_ms[index]) + horizon * 1000
    np.testing.assert_array_equal(chronological_nonoverlapping_mask(path), expected)


def test_nonoverlap_rejects_invalid_exact_path_clocks_and_horizon():
    path = _supported_signal_path()
    for value in (True, 1.5, 0):
        with pytest.raises(ValueError, match="signal-decay horizon"):
            chronological_nonoverlapping_mask(replace(path, horizon_seconds=value))
    with pytest.raises(ValueError, match="decision clocks"):
        chronological_nonoverlapping_mask(
            replace(path, decision_time_ms=path.decision_time_ms.astype(float))
        )


@pytest.mark.parametrize(
    ("notional", "price", "qty", "expected"),
    [
        (1e-200, 1e200, 1e-200, 1e-200),
        (1e200, 1e-200, 1e200, 1e200),
        (1e-300, 1e300, 1e300, 0.0),
        (1e300, 1e-300, 1e-300, np.inf),
    ],
)
def test_shared_l1_participation_preserves_representable_final_ratio(
    notional, price, qty, expected
):
    from simple_ai_trading.microstructure_features import _linear_l1_participation

    with np.errstate(all="raise"):
        result = _linear_l1_participation(
            notional, np.array([price]), np.array([qty]), np.array([qty])
        )[0]
    if np.isinf(expected):
        assert np.isinf(result)
    elif expected == 0:
        assert result == 0
    else:
        assert result == pytest.approx(expected, rel=1e-14, abs=0)


def test_shared_l1_participation_preserves_ordinary_division_order():
    from simple_ai_trading.microstructure_features import _linear_l1_participation

    price = np.array([100.0, 110.0])
    entry_qty = np.array([2.0, 4.0])
    exit_qty = np.array([3.0, 3.0])
    expected = np.maximum((1000 / price) / entry_qty, (1000 / price) / exit_qty)
    np.testing.assert_array_equal(
        _linear_l1_participation(1000, price, entry_qty, exit_qty), expected
    )


def test_horizon_path_does_not_mark_underflowed_order_quantity_as_liquid():
    dataset = _dataset(rows=3)
    bid = np.full(3, 1e200)
    ask = np.nextafter(bid, np.inf)
    qty = np.full(3, 1e-200)
    changed = replace(
        dataset,
        reference_order_notional_quote=1e-200,
        max_l1_participation=1e-201,
        entry_bid_price=bid,
        entry_ask_price=ask,
        entry_bid_qty=qty,
        entry_ask_qty=qty,
    )
    with np.errstate(all="raise"):
        path = build_horizon_path(
            changed, np.array([0, 1]), _zero_latency_quotes(changed), horizon_seconds=5
        )
    assert not np.any(path.delayed_long_liquidity_eligible)
    assert not np.any(path.delayed_short_liquidity_eligible)
    assert not np.any(path.zero_latency_long_liquidity_eligible)
    assert not np.any(path.zero_latency_short_liquidity_eligible)


def test_direction_accuracy_remains_finite_for_extreme_positive_weights():
    path = _supported_signal_path()
    signal = np.sign(path.delayed_midquote_return_bps)
    signal[0] *= -1
    baseline = direction_metrics(
        replace(path, uniqueness_weight=np.ones(path.rows)), signal
    )
    with np.errstate(all="raise"):
        extreme = direction_metrics(
            replace(path, uniqueness_weight=np.full(path.rows, 1e308)), signal
        )
    assert (
        extreme["weighted_direction_accuracy"]
        == baseline["weighted_direction_accuracy"]
    )
    assert extreme["weighted_roc_auc"] == baseline["weighted_roc_auc"]
    unrouted = direction_metrics(path, np.zeros(path.rows))
    assert unrouted["weighted_direction_accuracy"] is None
    assert unrouted["unweighted_direction_accuracy"] is None


def test_routed_cost_mean_preserves_extreme_finite_outcomes_and_rejects_overflow():
    path = _supported_signal_path()
    huge = np.full(path.rows, 1e308)
    changed = replace(
        path,
        delayed_midquote_return_bps=huge,
        delayed_long_cross_spread_gross_bps=huge,
        delayed_long_net_bps=huge,
        zero_latency_long_net_bps=huge,
    )
    signal = np.ones(path.rows)
    with np.errstate(all="raise"):
        result = routed_cost_metrics(changed, signal)
    assert result["mean_delayed_net_return_bps"] == 1e308
    assert result["mean_spread_crossing_cost_bps"] == 0.0
    assert result["mean_fee_and_slippage_cost_bps"] == 0.0
    assert result["mean_historical_latency_drag_bps"] == 0.0
    with pytest.raises(ValueError, match="routed cost metrics"):
        routed_cost_metrics(
            replace(changed, delayed_long_cross_spread_gross_bps=-huge), signal
        )
    empty = routed_cost_metrics(changed, np.zeros(path.rows))
    assert empty["mean_delayed_net_return_bps"] is None
    assert empty["mean_historical_latency_drag_bps"] is None


def test_ranked_signal_summaries_keep_large_finite_mean_and_even_median():
    path = _supported_signal_path()
    huge = np.full(path.rows, 1e308)
    changed = replace(path, delayed_long_net_bps=huge)
    signal = np.ones(path.rows)
    with np.errstate(all="raise"):
        results = ranked_event_outcomes(changed, signal, requested_counts=(1, 2, 6))
    for result in results:
        assert result["mean_delayed_net_return_bps"] == 1e308
        assert result["median_delayed_net_return_bps"] == 1e308
        assert result["delayed_net_positive_rate"] == 1.0
    malformed = huge.copy()
    malformed[0] = np.inf
    with pytest.raises(ValueError, match="ranked event outcomes"):
        ranked_event_outcomes(
            replace(changed, delayed_long_net_bps=malformed),
            signal,
            requested_counts=(1,),
        )
    empty = ranked_event_outcomes(changed, np.zeros(path.rows), requested_counts=(1,))[
        0
    ]
    assert empty["actual_rows"] == 0
    assert empty["mean_delayed_net_return_bps"] is None
    assert empty["median_delayed_net_return_bps"] is None


@pytest.mark.parametrize(
    "notional,limit", [(0.0, 0.1), (1.0, 0.0), (1.0, 1.1), (True, 0.1)]
)
def test_shared_l1_eligibility_qualifies_actual_positive_settings(notional, limit):
    from simple_ai_trading.microstructure_signal_decay import _liquidity_eligibility

    values = np.ones(1)
    with pytest.raises(ValueError, match="L1 participation"):
        _liquidity_eligibility(
            values,
            values,
            values,
            values,
            values,
            values,
            reference_order_notional_quote=notional,
            maximum_l1_participation=limit,
        )


def test_signal_decay_rejects_hidden_masks_without_replacing_explicit_exclusions():
    path = _supported_signal_path()
    signal = np.sign(path.delayed_midquote_return_bps)
    masked = np.ma.array(signal, mask=[True] + [False] * (path.rows - 1))
    for diagnostic in (
        direction_metrics,
        routed_cost_metrics,
        lambda p, s: ranked_event_outcomes(p, s, requested_counts=(1,)),
        lambda p, s: placebo_weighted_auc_distribution(p, s, replicates=1, seed=0),
    ):
        with pytest.raises(ValueError, match="signal vector"):
            diagnostic(path, masked)
    with pytest.raises(ValueError, match="row mask"):
        direction_metrics(
            path,
            signal,
            row_mask=np.ma.array(
                np.ones(path.rows, dtype=bool), mask=[True] + [False] * (path.rows - 1)
            ),
        )
    with pytest.raises(ValueError, match="weighted AUC"):
        weighted_roc_auc(
            np.ma.array([0, 1], mask=[False, True]), np.array([0.0, 1.0]), np.ones(2)
        )
    unmasked = np.ma.array(signal, mask=False)
    assert direction_metrics(path, unmasked) == direction_metrics(path, signal)


def test_signal_decay_rejects_masked_historical_quote_and_outcome_arrays():
    dataset = _dataset(rows=3)
    quotes = _zero_latency_quotes(dataset)
    for field in ("valid", "bid_price", "ask_qty"):
        value = getattr(quotes, field)
        with pytest.raises(ValueError, match="zero-latency quote contract"):
            build_horizon_path(
                dataset,
                np.array([0, 1]),
                replace(
                    quotes, **{field: np.ma.array(value, mask=[True, False, False])}
                ),
                horizon_seconds=5,
            )
    path = _supported_signal_path()
    signal = np.ones(path.rows)
    for diagnostic, field in (
        (routed_cost_metrics, "delayed_long_net_bps"),
        (
            lambda p, s: ranked_event_outcomes(p, s, requested_counts=(1,)),
            "decision_time_ms",
        ),
        (
            lambda p, s: placebo_weighted_auc_distribution(p, s, replicates=1, seed=0),
            "delayed_midquote_return_bps",
        ),
    ):
        value = getattr(path, field)
        with pytest.raises(ValueError, match="masked evidence"):
            diagnostic(
                replace(
                    path,
                    **{
                        field: np.ma.array(
                            value, mask=[True] + [False] * (path.rows - 1)
                        )
                    },
                ),
                signal,
            )


def test_ranked_and_placebo_require_exact_ordered_decision_clocks():
    path = _supported_signal_path()
    times = path.decision_time_ms
    invalid = (
        times.astype(float),
        times[::-1],
        times[:-1],
        np.repeat(times[0], path.rows),
    )
    signal = np.sign(path.delayed_midquote_return_bps)
    for clocks in invalid:
        changed = replace(path, decision_time_ms=clocks)
        for diagnostic in (
            lambda p: ranked_event_outcomes(p, signal, requested_counts=(1,)),
            lambda p: placebo_weighted_auc_distribution(
                p, signal, replicates=2, seed=0
            ),
        ):
            with pytest.raises(ValueError, match="decision clocks"):
                diagnostic(changed)


def test_placebo_contiguous_day_partitions_preserve_seed_and_exclusions():
    dataset = _dataset(rows=13)
    path = build_horizon_path(
        dataset, np.arange(12), _zero_latency_quotes(dataset), horizon_seconds=5
    )
    times = path.decision_time_ms + np.repeat([0, _DAY_MS, 4 * _DAY_MS], 4)
    path = replace(
        path,
        decision_time_ms=times,
        uniqueness_weight=np.power(2.0, np.arange(12)),
    )
    signal = np.array(
        [3.0, -1.0, 2.0, -2.0, 1.0, 3.0, np.nan, 2.0, 3.0, -1.0, 2.0, 0.0]
    )
    valid = np.isfinite(signal) & (path.delayed_midquote_return_bps != 0.0)
    scores = signal[valid]
    labels = (path.delayed_midquote_return_bps[valid] > 0.0).astype(np.int8)
    weights = path.uniqueness_weight[valid]
    days = times[valid] // _DAY_MS
    rng = np.random.default_rng(47)
    expected = []
    for _ in range(25):
        permuted = scores.copy()
        for day in np.unique(days):
            indexes = np.flatnonzero(days == day)
            permuted[rng.permutation(indexes)] = scores[indexes]
        expected.append(weighted_roc_auc(labels, permuted, weights))
    np.testing.assert_array_equal(
        placebo_weighted_auc_distribution(path, signal, replicates=25, seed=47),
        expected,
    )


def test_routed_and_ranked_paths_require_actual_aligned_boolean_eligibility():
    path = _supported_signal_path()
    signal = np.sign(path.delayed_midquote_return_bps)
    for field in (
        "delayed_long_liquidity_eligible",
        "delayed_short_liquidity_eligible",
        "zero_latency_long_liquidity_eligible",
        "zero_latency_short_liquidity_eligible",
        "zero_latency_quote_valid",
    ):
        original = getattr(path, field)
        diagnostics = (routed_cost_metrics,)
        if field.startswith("delayed_"):
            diagnostics += (
                lambda p, s: ranked_event_outcomes(p, s, requested_counts=(2,)),
            )
        for diagnostic in diagnostics:
            for invalid in (
                original.astype(int),
                original.tolist(),
                original[:1],
                original.reshape(-1, 1),
            ):
                with pytest.raises(ValueError, match="path eligibility"):
                    diagnostic(replace(path, **{field: invalid}), signal)
            unmasked = np.ma.array(original, mask=False)
            assert diagnostic(replace(path, **{field: unmasked}), signal) == diagnostic(
                path, signal
            )


def test_signal_path_numeric_evidence_requires_actual_aligned_real_vectors():
    path = _supported_signal_path()
    signal = np.sign(path.delayed_midquote_return_bps)
    for field in (
        "delayed_midquote_return_bps",
        "delayed_long_cross_spread_gross_bps",
        "delayed_short_cross_spread_gross_bps",
        "delayed_long_net_bps",
        "delayed_short_net_bps",
        "zero_latency_long_net_bps",
        "zero_latency_short_net_bps",
    ):
        original = getattr(path, field)
        diagnostics = [(routed_cost_metrics, "routed cost metrics")]
        if field == "delayed_midquote_return_bps":
            diagnostics.extend(
                (
                    (direction_metrics, "direction metric evidence"),
                    (
                        lambda p, s: placebo_weighted_auc_distribution(
                            p, s, replicates=2, seed=0
                        ),
                        "placebo contract",
                    ),
                )
            )
        if field in ("delayed_long_net_bps", "delayed_short_net_bps"):
            diagnostics.append(
                (
                    lambda p, s: ranked_event_outcomes(p, s, requested_counts=(2,)),
                    "ranked event outcomes",
                )
            )
        for diagnostic, label in diagnostics:
            for invalid in (
                original.astype(str),
                original.astype(bool),
                original.tolist(),
                original[:1],
                original.reshape(-1, 1),
            ):
                with pytest.raises(ValueError, match=label):
                    diagnostic(replace(path, **{field: invalid}), signal)


def test_routed_cost_metrics_do_not_negate_unsigned_midquotes_before_conversion():
    path = _supported_signal_path()
    signal = -np.ones(path.rows)
    values = np.arange(1, path.rows + 1, dtype=np.uint64)
    numeric = replace(path, delayed_midquote_return_bps=values.astype(float))
    unsigned = replace(path, delayed_midquote_return_bps=values)
    expected = routed_cost_metrics(numeric, signal)
    assert expected["mean_signal_aligned_gross_midquote_return_bps"] < 0.0
    assert routed_cost_metrics(unsigned, signal) == expected
