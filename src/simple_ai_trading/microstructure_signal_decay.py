"""Consumed-data signal-decay diagnostics with exact BBO cost accounting."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from .microstructure_architecture import (
    _exact_index_clock_vector,
    _execution_midpoint,
    _finite_mean,
    _gross_real_vector,
    _gross_top_counts,
    _rank,
    average_label_uniqueness,
)
from .microstructure_features import (
    MicrostructureDataset,
    _dataset_real_scalar,
    _has_masked_cells,
    _linear_cross_spread_cash_returns_bps,
    _linear_l1_participation,
    validate_microstructure_dataset,
)
from .microstructure_validation import (
    nonnegative_native_integer,
    positive_native_integer,
)
from .microstructure_warehouse import MicrostructureWarehouse


_DAY_MS = 86_400_000
_MAX_PLACEBO_REPLICATES = 100_000


@dataclass(frozen=True)
class AsOfBboQuotes:
    """Best-bid-offer states aligned to requested arrival timestamps."""

    arrival_time_ms: np.ndarray
    available_time_ms: np.ndarray
    last_transaction_time_ms: np.ndarray
    bid_price: np.ndarray
    bid_qty: np.ndarray
    ask_price: np.ndarray
    ask_qty: np.ndarray
    quote_age_ms: np.ndarray
    valid: np.ndarray

    @property
    def rows(self) -> int:
        """Count requested quote arrivals.

        Returns:
            Number of aligned quote states, including invalid lookups.
        """
        return int(len(self.arrival_time_ms))


@dataclass(frozen=True)
class HorizonPath:
    """Exact delayed and zero-latency quote outcomes for one frozen horizon."""

    horizon_seconds: int
    source_indexes: np.ndarray
    future_indexes: np.ndarray
    decision_time_ms: np.ndarray
    future_time_ms: np.ndarray
    uniqueness_weight: np.ndarray
    delayed_midquote_return_bps: np.ndarray
    delayed_long_cross_spread_gross_bps: np.ndarray
    delayed_short_cross_spread_gross_bps: np.ndarray
    delayed_long_net_bps: np.ndarray
    delayed_short_net_bps: np.ndarray
    delayed_long_liquidity_eligible: np.ndarray
    delayed_short_liquidity_eligible: np.ndarray
    zero_latency_long_net_bps: np.ndarray
    zero_latency_short_net_bps: np.ndarray
    zero_latency_long_liquidity_eligible: np.ndarray
    zero_latency_short_liquidity_eligible: np.ndarray
    zero_latency_quote_valid: np.ndarray
    exclusion_counts: Mapping[str, int]

    @property
    def rows(self) -> int:
        """Count retained exact event endpoints.

        Returns:
            Number of same-day source and future row pairs.
        """
        return int(len(self.source_indexes))


def _filled_float(values: object) -> np.ndarray:
    return np.asarray(np.ma.filled(values, np.nan), dtype=np.float64)


def _filled_int(values: object) -> np.ndarray:
    return np.asarray(np.ma.filled(values, -1), dtype=np.int64)


def load_bbo_quotes_asof(
    warehouse: MicrostructureWarehouse,
    *,
    symbol: str,
    arrival_time_ms: np.ndarray,
    maximum_quote_age_ms: int,
) -> AsOfBboQuotes:
    """Read one BBO state per timestamp without creating a persistent table.

    Args:
        warehouse: Warehouse with the selected normalized BBO source.
        symbol: Instrument symbol normalized to uppercase.
        arrival_time_ms: Ordered UTC millisecond arrival clocks.
        maximum_quote_age_ms: Positive maximum transaction age in milliseconds.

    Returns:
        Aligned quote states with source clocks, age and validity mask.

    Raises:
        ValueError: Request contract or returned ordering is invalid.
    """

    label = "BBO ASOF request contract is invalid"
    timestamps = _exact_index_clock_vector(arrival_time_ms, label)
    max_age = positive_native_integer(maximum_quote_age_ms, label)
    if (
        not timestamps.size
        or np.any(timestamps[1:] <= timestamps[:-1])
        or not isinstance(symbol, str)
        or not symbol.strip()
    ):
        raise ValueError(label)
    normalized_symbol = symbol.strip().upper()
    connection = warehouse.connect()
    relation_name = "_signal_decay_quote_requests"
    request = {
        "request_id": np.arange(len(timestamps), dtype=np.int64),
        "symbol": np.full(len(timestamps), normalized_symbol),
        "arrival_time_ms": timestamps,
    }
    connection.register(relation_name, request)
    try:
        values = connection.execute(
            f"""
            SELECT
                r.request_id,
                r.arrival_time_ms,
                q.available_time_ms,
                q.last_transaction_time_ms,
                q.close_bid AS bid_price,
                q.close_bid_qty AS bid_qty,
                q.close_ask AS ask_price,
                q.close_ask_qty AS ask_qty
            FROM {relation_name} r
            ASOF LEFT JOIN (
                SELECT
                    symbol,
                    available_time_ms,
                    last_transaction_time_ms,
                    close_bid,
                    close_bid_qty,
                    close_ask,
                    close_ask_qty
                FROM current_book_ticker_100ms
                WHERE symbol = ?
                  AND bucket_ms BETWEEN ? AND ?
            ) q
              ON r.symbol = q.symbol
             AND r.arrival_time_ms >= q.available_time_ms
            ORDER BY r.request_id
            """,
            [
                normalized_symbol,
                max(0, int(timestamps[0]) - max_age - 1_000),
                min(np.iinfo(np.int64).max, int(timestamps[-1]) + 1_000),
            ],
        ).fetchnumpy()
    finally:
        connection.unregister(relation_name)
    returned = _filled_int(values["arrival_time_ms"])
    available = _filled_int(values["available_time_ms"])
    transaction = _filled_int(values["last_transaction_time_ms"])
    bid = _filled_float(values["bid_price"])
    bid_qty = _filled_float(values["bid_qty"])
    ask = _filled_float(values["ask_price"])
    ask_qty = _filled_float(values["ask_qty"])
    if not np.array_equal(returned, timestamps):
        raise ValueError("BBO ASOF query changed request ordering")
    age = np.full(len(timestamps), -1, dtype=np.int64)
    np.subtract(timestamps, transaction, out=age, where=transaction >= 0)
    valid = (
        (available >= 0)
        & (available <= timestamps)
        & (transaction <= available)
        & (transaction >= 0)
        & (age >= 0)
        & (age <= max_age)
        & np.isfinite(bid)
        & np.isfinite(ask)
        & np.isfinite(bid_qty)
        & np.isfinite(ask_qty)
        & (bid > 0.0)
        & (ask > bid)
        & (bid_qty > 0.0)
        & (ask_qty > 0.0)
    )
    return AsOfBboQuotes(
        arrival_time_ms=timestamps.copy(),
        available_time_ms=available,
        last_transaction_time_ms=transaction,
        bid_price=bid,
        bid_qty=bid_qty,
        ask_price=ask,
        ask_qty=ask_qty,
        quote_age_ms=age,
        valid=np.asarray(valid, dtype=bool),
    )


def exact_horizon_rows(
    decision_time_ms: np.ndarray,
    endpoints: np.ndarray,
    *,
    horizon_seconds: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Match each endpoint to an exact same-day future decision row.

    Args:
        decision_time_ms: Ordered source decision clocks in UTC milliseconds.
        endpoints: Ordered source row indexes selected for diagnostics.
        horizon_seconds: Positive exact future offset in seconds.

    Returns:
        Retained source and future indexes and counts for each exclusion reason.

    Raises:
        ValueError: Input clocks, indexes or horizon contract is invalid.
    """

    label = "exact horizon input contract is invalid"
    times = _exact_index_clock_vector(decision_time_ms, label)
    source = _exact_index_clock_vector(endpoints, label)
    horizon = positive_native_integer(horizon_seconds, label) * 1_000
    if (
        not source.size
        or source[-1] >= len(times)
        or np.any(times[1:] <= times[:-1])
        or np.any(source[1:] <= source[:-1])
        or horizon > np.iinfo(np.int64).max - int(times[source[-1]])
    ):
        raise ValueError(label)
    target_times = times[source] + horizon
    positions = np.searchsorted(times, target_times)
    in_bounds = positions < len(times)
    exact = np.zeros(len(source), dtype=bool)
    exact[in_bounds] = times[positions[in_bounds]] == target_times[in_bounds]
    same_day = np.zeros(len(source), dtype=bool)
    same_day[exact] = (
        times[source[exact]] // _DAY_MS == times[positions[exact]] // _DAY_MS
    )
    keep = exact & same_day
    exclusions = {
        "requested_event_rows": int(len(source)),
        "missing_exact_future_row": int(np.sum(~exact)),
        "cross_utc_day": int(np.sum(exact & ~same_day)),
        "retained_rows": int(np.sum(keep)),
    }
    return source[keep], positions[keep].astype(np.int64), exclusions


def linear_cross_spread_cash_returns_bps(
    entry_bid: np.ndarray,
    entry_ask: np.ndarray,
    exit_bid: np.ndarray,
    exit_ask: np.ndarray,
    *,
    execution_cost_bps_per_side: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return gross and net linear-contract cash PnL for both taker sides.

    Args:
        entry_bid: Aligned entry bid prices.
        entry_ask: Aligned entry ask prices.
        exit_bid: Aligned exit bid prices.
        exit_ask: Aligned exit ask prices.
        execution_cost_bps_per_side: Nonnegative fee and slippage per side.

    Returns:
        Long gross, short gross, long net and short net basis-point arrays
        relative to entry notional, with costs on actual entry and exit notional.

    Raises:
        ValueError: Quotes, alignment or execution cost are invalid.
    """

    return _linear_cross_spread_cash_returns_bps(
        entry_bid,
        entry_ask,
        exit_bid,
        exit_ask,
        execution_cost_bps_per_side=execution_cost_bps_per_side,
    )


def _liquidity_eligibility(
    entry_bid: np.ndarray,
    entry_ask: np.ndarray,
    entry_bid_qty: np.ndarray,
    entry_ask_qty: np.ndarray,
    exit_bid_qty: np.ndarray,
    exit_ask_qty: np.ndarray,
    *,
    reference_order_notional_quote: float,
    maximum_l1_participation: float,
) -> tuple[np.ndarray, np.ndarray]:
    label = "L1 participation contract is invalid"
    notional = _dataset_real_scalar(reference_order_notional_quote, label)
    limit = _dataset_real_scalar(maximum_l1_participation, label)
    if notional <= 0.0 or not 0.0 < limit <= 1.0:
        raise ValueError(label)
    long_participation = _linear_l1_participation(
        notional, entry_ask, entry_ask_qty, exit_bid_qty
    )
    short_participation = _linear_l1_participation(
        notional, entry_bid, entry_bid_qty, exit_ask_qty
    )
    return long_participation <= limit, short_participation <= limit


def _qualified_zero_latency_arrivals(
    quotes: AsOfBboQuotes, maximum_quote_age_ms: int
) -> np.ndarray:
    label = "zero-latency quote contract is invalid"
    arrivals = _exact_index_clock_vector(quotes.arrival_time_ms, label)
    available = _exact_index_clock_vector(quotes.available_time_ms, label, minimum=-1)
    transaction = _exact_index_clock_vector(
        quotes.last_transaction_time_ms, label, minimum=-1
    )
    ages = _exact_index_clock_vector(
        quotes.quote_age_ms, label, minimum=np.iinfo(np.int64).min
    )
    if (
        not arrivals.size
        or np.any(arrivals[1:] <= arrivals[:-1])
        or not isinstance(quotes.valid, np.ndarray)
        or quotes.valid.dtype.kind != "b"
        or _has_masked_cells(quotes.valid)
        or any(
            value.shape != arrivals.shape
            for value in (available, transaction, ages, quotes.valid)
        )
    ):
        raise ValueError(label)
    valid = quotes.valid
    if (
        np.any(transaction[valid] < 0)
        or np.any(transaction[valid] > available[valid])
        or np.any(available[valid] > arrivals[valid])
        or np.any(ages[valid] != arrivals[valid] - transaction[valid])
        or np.any(ages[valid] < 0)
        or np.any(ages[valid] > maximum_quote_age_ms)
    ):
        raise ValueError(label)
    numeric = (quotes.bid_price, quotes.bid_qty, quotes.ask_price, quotes.ask_qty)
    if any(
        not isinstance(value, np.ndarray)
        or value.shape != arrivals.shape
        or value.dtype.kind not in "fiu"
        or _has_masked_cells(value)
        for value in numeric
    ):
        raise ValueError(label)
    admitted = tuple(_gross_real_vector(value[valid], label) for value in numeric)
    if any(np.any(value <= 0.0) for value in admitted) or np.any(
        admitted[0] >= admitted[2]
    ):
        raise ValueError(label)
    return arrivals


def _quote_positions(arrivals: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(arrivals, timestamps)
    if np.any(positions >= len(arrivals)) or not np.array_equal(
        arrivals[positions], timestamps
    ):
        raise ValueError("zero-latency quote support is incomplete")
    return positions.astype(np.int64)


def build_horizon_path(
    dataset: MicrostructureDataset,
    endpoints: np.ndarray,
    zero_latency_quotes: AsOfBboQuotes,
    *,
    horizon_seconds: int,
) -> HorizonPath:
    """Build exact delayed outcomes and a historical zero-latency comparison.

    Args:
        dataset: Source feature and delayed BBO evidence.
        endpoints: Ordered event row indexes to match to future rows.
        zero_latency_quotes: Historical quotes aligned to the actual decision clocks.
        horizon_seconds: Fixed diagnostic horizon in seconds.

    Returns:
        Same-day paired outcomes, liquidity eligibility, uniqueness weights and
        exclusion counts. Zero-latency outcomes are comparisons, not fills.

    Raises:
        ValueError: Source, horizon or required quote support is invalid.
    """

    validate_microstructure_dataset(dataset)
    source, future, exclusions = exact_horizon_rows(
        dataset.decision_time_ms,
        endpoints,
        horizon_seconds=horizon_seconds,
    )
    if source.size == 0:
        raise ValueError("horizon path has no supported event rows")
    times = dataset.decision_time_ms[source]
    future_times = dataset.decision_time_ms[future]
    entry_bid = np.asarray(dataset.entry_bid_price[source], dtype=np.float64)
    entry_ask = np.asarray(dataset.entry_ask_price[source], dtype=np.float64)
    exit_bid = np.asarray(dataset.entry_bid_price[future], dtype=np.float64)
    exit_ask = np.asarray(dataset.entry_ask_price[future], dtype=np.float64)
    execution_cost = dataset.taker_fee_bps + dataset.additional_slippage_bps_per_side
    (
        delayed_long_gross,
        delayed_short_gross,
        delayed_long_net,
        delayed_short_net,
    ) = linear_cross_spread_cash_returns_bps(
        entry_bid,
        entry_ask,
        exit_bid,
        exit_ask,
        execution_cost_bps_per_side=execution_cost,
    )
    delayed_long_liquid, delayed_short_liquid = _liquidity_eligibility(
        entry_bid,
        entry_ask,
        np.asarray(dataset.entry_bid_qty[source], dtype=np.float64),
        np.asarray(dataset.entry_ask_qty[source], dtype=np.float64),
        np.asarray(dataset.entry_bid_qty[future], dtype=np.float64),
        np.asarray(dataset.entry_ask_qty[future], dtype=np.float64),
        reference_order_notional_quote=dataset.reference_order_notional_quote,
        maximum_l1_participation=dataset.max_l1_participation,
    )
    entry_mid = _execution_midpoint(entry_bid, entry_ask)
    exit_mid = _execution_midpoint(exit_bid, exit_ask)
    with np.errstate(under="ignore"):
        delayed_mid_return = (exit_mid / entry_mid - 1.0) * 10_000.0
    arrivals = _qualified_zero_latency_arrivals(
        zero_latency_quotes, dataset.max_quote_age_ms
    )
    zero_entry_positions = _quote_positions(arrivals, times)
    zero_exit_positions = _quote_positions(arrivals, future_times)
    zero_valid = (
        zero_latency_quotes.valid[zero_entry_positions]
        & zero_latency_quotes.valid[zero_exit_positions]
    )
    zero_long_net = np.full(len(source), np.nan, dtype=np.float64)
    zero_short_net = np.full(len(source), np.nan, dtype=np.float64)
    zero_long_liquid = np.zeros(len(source), dtype=bool)
    zero_short_liquid = np.zeros(len(source), dtype=bool)
    if np.any(zero_valid):
        entry_positions = zero_entry_positions[zero_valid]
        exit_positions = zero_exit_positions[zero_valid]
        zero_entry_bid = zero_latency_quotes.bid_price[entry_positions]
        zero_entry_ask = zero_latency_quotes.ask_price[entry_positions]
        zero_exit_bid = zero_latency_quotes.bid_price[exit_positions]
        zero_exit_ask = zero_latency_quotes.ask_price[exit_positions]
        _long_gross, _short_gross, long_net, short_net = (
            linear_cross_spread_cash_returns_bps(
                zero_entry_bid,
                zero_entry_ask,
                zero_exit_bid,
                zero_exit_ask,
                execution_cost_bps_per_side=execution_cost,
            )
        )
        long_liquid, short_liquid = _liquidity_eligibility(
            zero_entry_bid,
            zero_entry_ask,
            zero_latency_quotes.bid_qty[entry_positions],
            zero_latency_quotes.ask_qty[entry_positions],
            zero_latency_quotes.bid_qty[exit_positions],
            zero_latency_quotes.ask_qty[exit_positions],
            reference_order_notional_quote=dataset.reference_order_notional_quote,
            maximum_l1_participation=dataset.max_l1_participation,
        )
        zero_long_net[zero_valid] = long_net
        zero_short_net[zero_valid] = short_net
        zero_long_liquid[zero_valid] = long_liquid
        zero_short_liquid[zero_valid] = short_liquid
    target_exit = np.full(dataset.rows, -1, dtype=np.int64)
    target_exit[source] = (
        future_times.astype(np.int64, copy=False) + dataset.total_latency_ms
    )
    weights = average_label_uniqueness(
        dataset.decision_time_ms,
        target_exit,
        source,
    ).astype(np.float64)
    exclusions = {
        **exclusions,
        "zero_latency_entry_or_exit_quote_invalid": int(np.sum(~zero_valid)),
        "delayed_long_l1_participation_exceeded": int(np.sum(~delayed_long_liquid)),
        "delayed_short_l1_participation_exceeded": int(np.sum(~delayed_short_liquid)),
        "zero_latency_long_l1_participation_exceeded": int(
            np.sum(zero_valid & ~zero_long_liquid)
        ),
        "zero_latency_short_l1_participation_exceeded": int(
            np.sum(zero_valid & ~zero_short_liquid)
        ),
    }
    return HorizonPath(
        horizon_seconds=int(horizon_seconds),
        source_indexes=source,
        future_indexes=future,
        decision_time_ms=times,
        future_time_ms=future_times,
        uniqueness_weight=weights,
        delayed_midquote_return_bps=delayed_mid_return,
        delayed_long_cross_spread_gross_bps=delayed_long_gross,
        delayed_short_cross_spread_gross_bps=delayed_short_gross,
        delayed_long_net_bps=delayed_long_net,
        delayed_short_net_bps=delayed_short_net,
        delayed_long_liquidity_eligible=delayed_long_liquid,
        delayed_short_liquidity_eligible=delayed_short_liquid,
        zero_latency_long_net_bps=zero_long_net,
        zero_latency_short_net_bps=zero_short_net,
        zero_latency_long_liquidity_eligible=zero_long_liquid,
        zero_latency_short_liquidity_eligible=zero_short_liquid,
        zero_latency_quote_valid=zero_valid,
        exclusion_counts=exclusions,
    )


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Return deterministic average ranks with stable tie handling.

    Args:
        values: Finite one-dimensional numeric values.

    Returns:
        Zero-based floating ranks in original row order, averaging ties.

    Raises:
        ValueError: Values are not a finite vector.
    """

    source = _gross_real_vector(values, "rank inputs must be a finite real vector")
    return _rank(source)


def _weighted_auc_group_value(
    sorted_y: np.ndarray,
    sorted_weight: np.ndarray,
    starts: np.ndarray,
    positive_total: float | None = None,
    negative_total: float | None = None,
    *,
    normalized: bool = False,
) -> float | None:
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        positive = np.add.reduceat(sorted_weight * sorted_y, starts)
        negative = np.add.reduceat(sorted_weight * (1 - sorted_y), starts)
        if positive_total is None:
            positive_total = float(np.sum(positive))
        if negative_total is None:
            negative_total = float(np.sum(negative))
        denominator = positive_total * negative_total
        if not math.isfinite(denominator) or denominator < np.finfo(np.float64).tiny:
            return None
        negative_before = np.cumsum(negative) - negative
        numerator = float(np.sum(positive * (negative_before + 0.5 * negative)))
    result = numerator / denominator
    if normalized and math.isfinite(result):
        return min(1.0, max(0.0, result))
    return result if 0.0 <= result <= 1.0 else None


def _normalized_auc_weights(labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    normalized = np.empty_like(weights)
    with np.errstate(under="ignore"):
        for label in (0, 1):
            selected = labels == label
            selected_weights = weights[selected]
            normalized[selected] = selected_weights / np.max(selected_weights)
    return normalized


def weighted_roc_auc(
    labels: np.ndarray,
    scores: np.ndarray,
    sample_weight: np.ndarray,
) -> float | None:
    """Return weighted binary ROC AUC with exact half credit for score ties.

    Args:
        labels: Aligned binary direction labels.
        scores: Finite real ranking scores.
        sample_weight: Finite strictly positive weight per observation.

    Returns:
        Weighted ROC AUC, or None when either class is absent.

    Raises:
        ValueError: Aligned labels, scores or weights are invalid.
    """

    label = "weighted AUC inputs are invalid"
    score = _gross_real_vector(scores, label)
    weight = _gross_real_vector(sample_weight, label)
    if (
        not isinstance(labels, np.ndarray)
        or labels.ndim != 1
        or labels.dtype.kind not in "iub"
        or _has_masked_cells(labels)
        or score.shape != labels.shape
        or weight.shape != labels.shape
        or np.any((labels != 0) & (labels != 1))
        or np.any(weight <= 0.0)
    ):
        raise ValueError(label)
    y = np.asarray(labels, dtype=np.int8)
    is_positive = y == 1
    is_negative = ~is_positive
    if not np.any(is_positive) or not np.any(is_negative):
        return None
    positive_weights = weight[is_positive]
    negative_weights = weight[is_negative]
    with np.errstate(over="ignore"):
        positive_total = float(np.sum(positive_weights))
        negative_total = float(np.sum(negative_weights))
    order = np.argsort(score, kind="stable")
    sorted_score = score[order]
    sorted_y = y[order]
    starts = np.flatnonzero(
        np.concatenate(([True], sorted_score[1:] != sorted_score[:-1]))
    )
    result = _weighted_auc_group_value(
        sorted_y, weight[order], starts, positive_total, negative_total
    )
    if result is not None:
        return result
    # Rescale each class independently: the AUC numerator and denominator
    # have the same factor, so the ratio is unchanged. This avoids a
    # nonrepresentable product of otherwise finite input weights.
    normalized = _normalized_auc_weights(y, weight)
    positive_total = float(np.sum(normalized[is_positive]))
    negative_total = float(np.sum(normalized[is_negative]))
    # The scaled reductions are bounded by the number of observations;
    # any final floating-point deviation can only be rounding at [0, 1].
    result = _weighted_auc_group_value(
        sorted_y,
        normalized[order],
        starts,
        positive_total,
        negative_total,
        normalized=True,
    )
    assert result is not None
    return result


def spearman_information_coefficient(
    signal: np.ndarray,
    outcome: np.ndarray,
) -> float | None:
    """Return unweighted Spearman rank correlation.

    Args:
        signal: Finite numeric signal vector.
        outcome: Aligned finite numeric outcome vector.

    Returns:
        Pearson correlation of average ranks, or None when undefined.

    Raises:
        ValueError: Signal or outcomes are invalid or misaligned.
    """

    label = "Spearman inputs are invalid"
    left = _gross_real_vector(signal, label)
    right = _gross_real_vector(outcome, label)
    if right.shape != left.shape:
        raise ValueError(label)
    if len(left) < 2:
        return None
    left_rank = _rank(left)
    right_rank = _rank(right)
    left_centered = left_rank - np.mean(left_rank)
    right_centered = right_rank - np.mean(right_rank)
    denominator = math.sqrt(
        float(np.dot(left_centered, left_centered))
        * float(np.dot(right_centered, right_centered))
    )
    if denominator <= 0.0:
        return None
    return float(np.dot(left_centered, right_centered) / denominator)


def _aligned_path_real_vector(signal: np.ndarray, rows: int, label: str) -> np.ndarray:
    if (
        not isinstance(signal, np.ndarray)
        or signal.shape != (rows,)
        or signal.dtype.kind not in "fiu"
        or _has_masked_cells(signal)
    ):
        raise ValueError(label)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        values = np.asarray(signal, dtype=np.float64)
    if (
        signal.dtype.kind == "f"
        and signal.dtype.itemsize > 8
        and np.any(
            np.isfinite(signal)
            & (~np.isfinite(values) | ((signal != 0) & (values == 0)))
        )
    ):
        raise ValueError(label)
    return values


def _signal_vector(path: HorizonPath, signal: np.ndarray) -> np.ndarray:
    return _aligned_path_real_vector(
        signal, path.rows, "signal vector differs from the horizon path contract"
    )


def _aligned_boolean_vector(
    supplied: np.ndarray, shape: tuple[int, ...], label: str
) -> np.ndarray:
    if (
        not isinstance(supplied, np.ndarray)
        or supplied.dtype.kind != "b"
        or _has_masked_cells(supplied)
        or supplied.shape != shape
    ):
        raise ValueError(label)
    return np.asarray(supplied)


def _signal_row_mask(
    mask: np.ndarray, supplied: np.ndarray | None, label: str
) -> np.ndarray:
    if supplied is not None:
        mask &= _aligned_boolean_vector(supplied, mask.shape, label)
    return mask


def _path_eligibility(path: HorizonPath, supplied: np.ndarray) -> np.ndarray:
    return _aligned_boolean_vector(
        supplied, (path.rows,), "signal-decay path eligibility is invalid"
    )


def _admit_direction_inputs(
    path: HorizonPath, signal: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    label = "direction metric evidence is not aligned"
    return (
        _signal_vector(path, signal),
        _aligned_path_real_vector(path.delayed_midquote_return_bps, path.rows, label),
        _aligned_path_real_vector(path.uniqueness_weight, path.rows, label),
    )


def _weighted_direction_accuracy(
    weights: np.ndarray, correct: np.ndarray, routed: np.ndarray
) -> float | None:
    if not np.any(routed):
        return None
    selected = _gross_real_vector(weights[routed], "direction weights are invalid")
    with np.errstate(over="ignore"):
        denominator = float(np.sum(selected))
        numerator = float(np.sum(selected[correct[routed]]))
    if math.isfinite(denominator) and denominator > 0.0:
        return numerator / denominator
    # Both sums share the same strictly positive scaling factor.
    with np.errstate(under="ignore"):
        scaled = selected / np.max(selected)
    return float(np.sum(scaled[correct[routed]]) / np.sum(scaled))


def _direction_metrics_for_vectors(
    values: np.ndarray,
    outcome: np.ndarray,
    weight: np.ndarray,
    row_mask: np.ndarray | None = None,
) -> dict[str, object]:
    mask = np.isfinite(values) & np.isfinite(outcome)
    mask &= outcome != 0.0
    mask = _signal_row_mask(mask, row_mask, "direction metric row mask is invalid")
    selected_signal = values[mask]
    outcomes = outcome[mask]
    labels = np.asarray(outcomes > 0.0, dtype=np.int8)
    weights = weight[mask]
    weighted_auc = weighted_roc_auc(labels, selected_signal, weights)
    unweighted_auc = weighted_roc_auc(
        labels,
        selected_signal,
        np.ones(len(labels), dtype=np.float64),
    )
    predicted_up = selected_signal > 0.0
    predicted_down = selected_signal < 0.0
    routed = predicted_up | predicted_down
    correct = (predicted_up & (labels == 1)) | (predicted_down & (labels == 0))
    weighted_accuracy = _weighted_direction_accuracy(weights, correct, routed)
    unweighted_accuracy = float(np.mean(correct[routed])) if np.any(routed) else None
    return {
        "rows": int(np.sum(mask)),
        "positive_direction_rows": int(np.sum(labels == 1)),
        "negative_direction_rows": int(np.sum(labels == 0)),
        "unrouted_zero_signal_rows": int(np.sum(mask & (values == 0.0))),
        "weighted_roc_auc": weighted_auc,
        "unweighted_roc_auc": unweighted_auc,
        "weighted_direction_accuracy": weighted_accuracy,
        "unweighted_direction_accuracy": unweighted_accuracy,
        "spearman_information_coefficient": spearman_information_coefficient(
            selected_signal,
            outcomes,
        ),
    }


def direction_metrics(
    path: HorizonPath,
    signal: np.ndarray,
    *,
    row_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """Measure prespecified signal orientation against delayed midquote direction.

    Args:
        path: Exact horizon outcomes and uniqueness weight per row.
        signal: Aligned signed signal; non-finite entries are excluded.
        row_mask: Optional mask restricting the diagnostic population.

    Returns:
        Direction support counts, weighted and unweighted AUC and accuracy,
        and Spearman correlation without execution claims.

    Raises:
        ValueError: Signal or selected mask does not align to the path.
    """

    return _direction_metrics_for_vectors(
        *_admit_direction_inputs(path, signal), row_mask
    )


def _path_decision_clocks(path: HorizonPath) -> np.ndarray:
    label = "signal-decay path decision clocks are invalid"
    times = _exact_index_clock_vector(path.decision_time_ms, label)
    if len(times) != path.rows or np.any(times[1:] <= times[:-1]):
        raise ValueError(label)
    return times


def _contiguous_utc_day_slices(
    times: np.ndarray,
) -> tuple[tuple[int, int], ...]:
    if not times.size:
        return ()
    days = times // _DAY_MS
    boundaries = np.flatnonzero(days[1:] != days[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(times)]))
    return tuple(
        (int(first), int(end)) for first, end in zip(starts, ends, strict=True)
    )


def _ordered_path_day_slices(
    path: HorizonPath,
) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    times = _path_decision_clocks(path)
    return times, _contiguous_utc_day_slices(times)


def daily_direction_metrics(
    path: HorizonPath,
    signal: np.ndarray,
) -> list[dict[str, object]]:
    """Return one direction record per represented UTC day.

    Args:
        path: Exact horizon path with decision clocks and outcomes.
        signal: Aligned signed signal used across the daily partitions.

    Returns:
        Chronologically ordered daily direction records with integer UTC days.
    """

    values, outcomes, weights = _admit_direction_inputs(path, signal)
    times, slices = _ordered_path_day_slices(path)
    return [
        {
            "utc_day": int(times[first] // _DAY_MS),
            **_direction_metrics_for_vectors(
                values[first:end], outcomes[first:end], weights[first:end]
            ),
        }
        for first, end in slices
    ]


def chronological_nonoverlapping_mask(path: HorizonPath) -> np.ndarray:
    """Select first chronological nonoverlapping events within each UTC day.

    Args:
        path: Exact horizon path with ordered decision clocks and fixed horizon.

    Returns:
        Boolean mask admitting an event only after the prior retained horizon
        has elapsed within its UTC day.
    """

    times, slices = _ordered_path_day_slices(path)
    interval_ms = (
        positive_native_integer(path.horizon_seconds, "signal-decay horizon") * 1_000
    )
    keep = np.zeros(path.rows, dtype=bool)
    for first, end in slices:
        day_times = times[first:end]
        if interval_ms <= np.iinfo(np.int64).max and np.all(
            day_times[1:] - day_times[:-1] >= interval_ms
        ):
            keep[first:end] = True
            continue
        position = first
        last_time = int(times[end - 1])
        while position < end:
            keep[position] = True
            target = int(times[position]) + interval_ms
            if target > last_time:
                break
            position = int(np.searchsorted(times, target, side="left"))
    return keep


def _require_unmasked_path_evidence(*vectors: np.ndarray) -> None:
    if any(_has_masked_cells(value) for value in vectors):
        raise ValueError("signal-decay path contains masked evidence")


def routed_cost_metrics(
    path: HorizonPath,
    signal: np.ndarray,
    *,
    row_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """Decompose delayed taker event outcomes for a fixed signal orientation.

    Args:
        path: Exact delayed and historical zero-latency outcomes and eligibility.
        signal: Aligned signed signal; non-finite or zero entries are excluded.
        row_mask: Optional mask restricting the diagnostic population.

    Returns:
        Routed and comparable row counts and gross, spread, cost, latency
        and net event metrics, not a portfolio return.

    Raises:
        ValueError: Signal or selected mask does not align to the path.
    """

    values = _signal_vector(path, signal)
    _require_unmasked_path_evidence(
        path.delayed_midquote_return_bps,
        path.delayed_long_cross_spread_gross_bps,
        path.delayed_short_cross_spread_gross_bps,
        path.delayed_long_net_bps,
        path.delayed_short_net_bps,
        path.delayed_long_liquidity_eligible,
        path.delayed_short_liquidity_eligible,
        path.zero_latency_long_net_bps,
        path.zero_latency_short_net_bps,
        path.zero_latency_long_liquidity_eligible,
        path.zero_latency_short_liquidity_eligible,
        path.zero_latency_quote_valid,
    )
    label = "routed cost metrics are invalid"
    midquote = _aligned_path_real_vector(
        path.delayed_midquote_return_bps, path.rows, label
    )
    side = np.zeros(path.rows, dtype=np.int8)
    finite = np.isfinite(values)
    side[finite] = np.sign(values[finite]).astype(np.int8)
    mask = finite & (side != 0)
    mask = _signal_row_mask(mask, row_mask, "cost metric row mask is invalid")
    delayed_liquid = np.where(
        side > 0,
        _path_eligibility(path, path.delayed_long_liquidity_eligible),
        _path_eligibility(path, path.delayed_short_liquidity_eligible),
    )
    eligible = mask & delayed_liquid
    gross_mid = np.where(
        side > 0,
        midquote,
        -midquote,
    )
    cross_gross = np.where(
        side > 0,
        _aligned_path_real_vector(
            path.delayed_long_cross_spread_gross_bps, path.rows, label
        ),
        _aligned_path_real_vector(
            path.delayed_short_cross_spread_gross_bps, path.rows, label
        ),
    )
    delayed_net = np.where(
        side > 0,
        _aligned_path_real_vector(path.delayed_long_net_bps, path.rows, label),
        _aligned_path_real_vector(path.delayed_short_net_bps, path.rows, label),
    )
    zero_net = np.where(
        side > 0,
        _aligned_path_real_vector(path.zero_latency_long_net_bps, path.rows, label),
        _aligned_path_real_vector(path.zero_latency_short_net_bps, path.rows, label),
    )
    zero_liquid = np.where(
        side > 0,
        _path_eligibility(path, path.zero_latency_long_liquidity_eligible),
        _path_eligibility(path, path.zero_latency_short_liquidity_eligible),
    )
    latency = (
        eligible & _path_eligibility(path, path.zero_latency_quote_valid) & zero_liquid
    )

    def mean(values_: np.ndarray, selected: np.ndarray) -> float | None:
        if not np.any(selected):
            return None
        return _finite_mean(
            _gross_real_vector(values_[selected], "routed cost metrics are invalid")
        )

    def mean_difference(
        left: np.ndarray, right: np.ndarray, selected: np.ndarray
    ) -> float | None:
        if not np.any(selected):
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            difference = left[selected] - right[selected]
        return _finite_mean(
            _gross_real_vector(difference, "routed cost metrics are invalid")
        )

    return {
        "routed_rows": int(np.sum(mask)),
        "delayed_l1_eligible_rows": int(np.sum(eligible)),
        "delayed_l1_ineligible_rows": int(np.sum(mask & ~delayed_liquid)),
        "zero_latency_comparable_rows": int(np.sum(latency)),
        "mean_signal_aligned_gross_midquote_return_bps": mean(gross_mid, eligible),
        "mean_cross_spread_gross_return_bps": mean(cross_gross, eligible),
        "mean_spread_crossing_cost_bps": mean_difference(
            gross_mid, cross_gross, eligible
        ),
        "mean_fee_and_slippage_cost_bps": mean_difference(
            cross_gross, delayed_net, eligible
        ),
        "mean_historical_latency_drag_bps": mean_difference(
            zero_net, delayed_net, latency
        ),
        "mean_delayed_net_return_bps": mean(delayed_net, eligible),
        "delayed_net_positive_rate": (
            float(np.mean(delayed_net[eligible] > 0.0)) if np.any(eligible) else None
        ),
    }


def _finite_ranked_median(values: np.ndarray) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        median = float(np.median(values))
    if math.isfinite(median):
        return median
    middle = len(values) // 2
    ordered = np.partition(values, (middle - 1, middle))
    return _finite_mean(ordered[middle - 1 : middle + 1])


def ranked_event_outcomes(
    path: HorizonPath,
    signal: np.ndarray,
    *,
    requested_counts: Sequence[int],
) -> list[dict[str, object]]:
    """Report fixed absolute-signal ranks as event outcomes, never as trades.

    Args:
        path: Exact horizon path with delayed cost and liquidity evidence.
        signal: Aligned signed signal determining side and absolute rank.
        requested_counts: Positive requested sizes in original request order.

    Returns:
        Ranked eligible subset summaries with actual support and explicit
        non-executable event outcome flags.

    Raises:
        ValueError: Requested sizes or exact ordered decision clocks are invalid.
    """

    values = _signal_vector(path, signal)
    counts = _gross_top_counts(requested_counts, "ranked event count must be positive")
    _require_unmasked_path_evidence(
        path.decision_time_ms,
        path.delayed_long_net_bps,
        path.delayed_short_net_bps,
        path.delayed_long_liquidity_eligible,
        path.delayed_short_liquidity_eligible,
    )
    times = _path_decision_clocks(path)
    label = "ranked event outcomes are invalid"
    side = np.zeros(path.rows, dtype=np.int8)
    finite = np.isfinite(values)
    side[finite] = np.sign(values[finite]).astype(np.int8)
    delayed_liquid = np.where(
        side > 0,
        _path_eligibility(path, path.delayed_long_liquidity_eligible),
        _path_eligibility(path, path.delayed_short_liquidity_eligible),
    )
    eligible_indexes = np.flatnonzero(finite & (side != 0) & delayed_liquid)
    order = np.lexsort(
        (
            times[eligible_indexes],
            -np.abs(values[eligible_indexes]),
        )
    )
    ranked = eligible_indexes[order]
    net = np.where(
        side > 0,
        _aligned_path_real_vector(path.delayed_long_net_bps, path.rows, label),
        _aligned_path_real_vector(path.delayed_short_net_bps, path.rows, label),
    )
    records: list[dict[str, object]] = []
    for requested in counts:
        actual = min(requested, len(ranked))
        selected = _gross_real_vector(
            net[ranked[:actual]], "ranked event outcomes are invalid"
        )
        records.append(
            {
                "requested_rows": requested,
                "actual_rows": actual,
                "mean_delayed_net_return_bps": (
                    _finite_mean(selected) if actual else None
                ),
                "median_delayed_net_return_bps": (
                    _finite_ranked_median(selected) if actual else None
                ),
                "delayed_net_positive_rate": (
                    float(np.mean(selected > 0.0)) if actual else None
                ),
                "event_outcomes_not_executable_trades": True,
            }
        )
    return records


def placebo_weighted_auc_distribution(
    path: HorizonPath,
    signal: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> np.ndarray:
    """Permute signal values within UTC day and return weighted AUC placebos.

    Args:
        path: Exact horizon path with direction outcomes and uniqueness weights.
        signal: Aligned signed signal; non-finite or flat outcomes are excluded.
        replicates: Positive number of within-day permutations, at most 100,000.
        seed: Seed for the local reproducible NumPy random generator.

    Returns:
        One weighted direction AUC per replicate in generated order.

    Raises:
        ValueError: Signal, replicate count, clocks or two-class target is invalid.
    """

    label = "placebo contract is invalid"
    count = positive_native_integer(replicates, label)
    seed = nonnegative_native_integer(seed, label)
    if count > _MAX_PLACEBO_REPLICATES:
        raise ValueError(label)
    values = _signal_vector(path, signal)
    _require_unmasked_path_evidence(
        path.delayed_midquote_return_bps, path.decision_time_ms
    )
    outcome = _aligned_path_real_vector(
        path.delayed_midquote_return_bps, path.rows, label
    )
    valid = np.isfinite(values) & np.isfinite(outcome) & (outcome != 0.0)
    scores = values[valid]
    labels = np.asarray(outcome[valid] > 0.0, dtype=np.int8)
    weights = _gross_real_vector(path.uniqueness_weight, label)
    if weights.shape != (path.rows,) or np.any(weights <= 0.0):
        raise ValueError(label)
    weights = weights[valid]
    times = _path_decision_clocks(path)[valid]
    if len(np.unique(labels)) != 2:
        raise ValueError("placebo direction target has one class")
    score_order = np.argsort(scores, kind="stable")
    ordered_scores = scores[score_order]
    group_starts = np.flatnonzero(
        np.concatenate(([True], ordered_scores[1:] != ordered_scores[:-1]))
    )
    day_slices = _contiguous_utc_day_slices(times)
    source_indexes = np.arange(len(scores), dtype=np.int64)
    rng = np.random.default_rng(seed)
    output = np.empty(count, dtype=np.float64)
    target_for_source = source_indexes.copy()
    normalized_weights = None
    for replicate in range(count):
        for first, end in day_slices:
            target_for_source[first:end] = rng.permutation(source_indexes[first:end])
        target_order = target_for_source[score_order]
        ordered_labels = labels[target_order]
        result = _weighted_auc_group_value(
            ordered_labels, weights[target_order], group_starts
        )
        if result is None:
            if normalized_weights is None:
                normalized_weights = _normalized_auc_weights(labels, weights)
            result = _weighted_auc_group_value(
                ordered_labels,
                normalized_weights[target_order],
                group_starts,
                normalized=True,
            )
        assert result is not None
        output[replicate] = result
    return output


def placebo_summary(observed: float | None, values: np.ndarray) -> dict[str, object]:
    """Summarize a descriptive placebo distribution without a significance claim.

    Args:
        observed: Finite observed weighted AUC from the fixed diagnostic.
        values: Nonempty finite vector of placebo AUC values.

    Returns:
        Empirical rank, exceedance fraction, mean, dispersion, percentile
        interval and explicit absence of a formal significance claim.

    Raises:
        ValueError: Observed statistic or placebo vector is undefined.
    """

    observed = _dataset_real_scalar(observed, "observed placebo statistic is undefined")
    samples = _gross_real_vector(values, "placebo samples are invalid")
    if not 0.0 <= observed <= 1.0:
        raise ValueError("observed placebo statistic is outside AUC bounds")
    if not samples.size or np.any((samples < 0.0) | (samples > 1.0)):
        raise ValueError("placebo samples are invalid")
    return {
        "replicates": int(len(samples)),
        "observed_weighted_roc_auc": float(observed),
        "observed_rank_descending": int(1 + np.sum(samples > observed)),
        "one_sided_empirical_exceedance_fraction": float(
            (1 + np.sum(samples >= observed)) / (len(samples) + 1)
        ),
        "placebo_mean": float(np.mean(samples)),
        "placebo_standard_deviation": float(np.std(samples)),
        "placebo_95_percent_interval": [
            float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)),
        ],
        "formal_multiple_testing_significance_claim": False,
    }
