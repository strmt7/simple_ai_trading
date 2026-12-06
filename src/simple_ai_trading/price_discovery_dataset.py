"""Causal one-second feature and target construction for Round 72."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
import hashlib
import math
from pathlib import Path
from typing import Callable

import numpy as np
from numba import njit

from .array_contract import _write_sized_little_endian_array as _array_digest
from .json_contract import _is_native_sha256
from .json_contract import canonical_json_sha256 as _canonical_sha256
from .json_contract import canonical_json_text
from .price_discovery_spec import (
    ANCHOR_SECOND_OFFSET,
    ANCHOR_SPACING_SECONDS,
    CLOCK_FEATURE_NAMES,
    CROSS_ASSET_WINDOW_METRICS,
    FEATURE_BURN_IN_SECONDS,
    HORIZONS_SECONDS,
    MARKET_CHANGE_METRICS,
    MARKET_WINDOW_METRICS,
    PAIR_WINDOW_METRICS,
    PRIMARY_ENTRY_DELAY_SECONDS,
    SPOT_FLOW_LAGS_SECONDS,
    STRESS_ENTRY_DELAY_SECONDS,
    WINDOWS_SECONDS,
    layer_feature_names,
    load_round72_implementation,
    validate_layer_prefixes,
)
from .spot_perpetual_corpus import (
    FrozenFlowContract,
    FrozenFlowDay,
    SpotPerpetualCorpusStore,
)
from .spot_perpetual_flow import FLOW_SYMBOLS, SECONDS_PER_DAY, _period_bounds_ms


PRICE_DISCOVERY_DATASET_SCHEMA = "round-072-price-discovery-dataset-v1"
DEVELOPMENT_LAST_MONTH = "2026-03"
TERMINAL_HOLDOUT_MONTHS = ("2026-04", "2026-05", "2026-06")
_DAY_MS = 86_400_000
_MAX_FEATURE_BYTES = 1_250_000_000
_ProgressCallback = Callable[[str, Mapping[str, object]], None]
_FLOW_FIELDS = (
    "open",
    "high",
    "low",
    "close",
    "base_volume",
    "quote_volume",
    "aggressive_buy_quote",
    "aggressive_sell_quote",
    "aggregate_count",
    "constituent_trade_count",
    "maximum_aggregate_quote",
    "squared_aggregate_quote_sum",
    "last_trade_age_seconds",
)

_FLOAT_PRICE_FIELDS = frozenset(("open", "high", "low", "close"))
_COUNT_FLOW_FIELDS = frozenset(
    ("aggregate_count", "constituent_trade_count", "last_trade_age_seconds")
)


def _flow_field_dtype(field: str):
    """Resolve the retained native numeric dtype of a registered flow field.

    Args:
        field: Registered one-second flow field.

    Returns:
        Unsigned 32-bit count/age dtype or binary64 numeric dtype.
    """
    return np.uint32 if field in _COUNT_FLOW_FIELDS else np.float64


def _canonical_json(value: object) -> str:
    """Serialize canonical JSON evidence.

    Args:
        value: Finite JSON-serializable evidence.

    Returns:
        Compact canonical ASCII JSON text.
    """
    return canonical_json_text(value)


def _month_ordinal(month: str) -> int:
    """Convert an exact native calendar month to its registered ordinal.

    Args:
        month: Canonical YYYY-MM calendar identifier.

    Returns:
        Year times twelve plus zero-based calendar month.

    Raises:
        ValueError: The month is not a native canonical calendar identifier.
    """
    if type(month) is not str or len(month) != 7:
        raise ValueError("Round 72 month must use native YYYY-MM")
    parsed = datetime.strptime(month, "%Y-%m")
    if month != f"{parsed.year:04d}-{parsed.month:02d}":
        raise ValueError("Round 72 month must use native YYYY-MM")
    return parsed.year * 12 + parsed.month - 1


def month_label(ordinal: int) -> str:
    """Convert the registered month ordinal to its calendar label.

    Args:
        ordinal: Year times twelve plus the zero-based calendar month.

    Returns:
        Calendar month text in YYYY-MM form.

    Raises:
        ValueError: The ordinal is not a native integer within years 1 through 9999.
    """
    if type(ordinal) is not int or not 12 <= ordinal < 120_000:
        raise ValueError("Round 72 month ordinal must be a native calendar integer")
    return f"{ordinal // 12:04d}-{ordinal % 12 + 1:02d}"


@dataclass(frozen=True)
class PriceDiscoverySymbolDataset:
    symbol: str
    feature_names: tuple[str, ...]
    anchor_second_ms: np.ndarray
    available_time_ms: np.ndarray
    month_ordinal: np.ndarray
    utc_day: np.ndarray
    features: np.ndarray
    primary_target_bps: np.ndarray
    primary_valid: np.ndarray
    stress_target_bps: np.ndarray
    stress_valid: np.ndarray
    source_day_count: int
    candidate_anchors: int
    age_eligible_anchors: int
    finite_feature_anchors: int
    dataset_sha256: str

    @property
    def rows(self) -> int:
        """Count the retained decision anchors for this symbol.

        Returns:
            Number of rows in the anchor clock.
        """

        return int(self.anchor_second_ms.size)

    def validate(self) -> None:
        """Verify source-bound feature, clock, label and population evidence.

        Raises:
            ValueError: Ordered clocks, exact feature order and shape, target masks,
                source population counts, finite values or dataset identity differ.
        """

        fields = (
            (self.anchor_second_ms, np.int64),
            (self.available_time_ms, np.int64),
            (self.month_ordinal, np.int32),
            (self.utc_day, np.int32),
            (self.features, np.float32),
            (self.primary_target_bps, np.float64),
            (self.primary_valid, np.bool_),
            (self.stress_target_bps, np.float64),
            (self.stress_valid, np.bool_),
        )
        counts = (
            self.source_day_count,
            self.candidate_anchors,
            self.age_eligible_anchors,
            self.finite_feature_anchors,
        )
        if (
            type(self.symbol) is not str
            or self.symbol not in FLOW_SYMBOLS
            or type(self.feature_names) is not tuple
            or self.feature_names != layer_feature_names("cross_asset")
            or not _is_native_sha256(self.dataset_sha256)
            or any(
                not isinstance(value, np.ndarray)
                or isinstance(value, np.ma.MaskedArray)
                or value.dtype != dtype
                for value, dtype in fields
            )
            or any(type(value) is not int or not 0 <= value < 2**64 for value in counts)
        ):
            raise ValueError(f"{self.symbol} Round 72 dataset native metadata differs")
        rows = self.rows
        horizon_shape = (rows, len(HORIZONS_SECONDS))
        if (
            self.features.shape != (rows, len(self.feature_names))
            or self.anchor_second_ms.shape != (rows,)
            or self.available_time_ms.shape != (rows,)
            or self.month_ordinal.shape != (rows,)
            or self.utc_day.shape != (rows,)
            or self.primary_target_bps.shape != horizon_shape
            or self.primary_valid.shape != horizon_shape
            or self.stress_target_bps.shape != horizon_shape
            or self.stress_valid.shape != horizon_shape
            or rows <= 0
            or not 1 <= self.source_day_count <= self.candidate_anchors
            or not rows <= self.finite_feature_anchors <= self.age_eligible_anchors
            or not self.age_eligible_anchors <= self.candidate_anchors
        ):
            raise ValueError(
                f"{self.symbol} Round 72 dataset shape or population differs"
            )
        anchors = self.anchor_second_ms
        if (
            np.any(anchors < 0)
            or np.any(anchors > 253_402_300_798_999)
            or np.any(np.diff(anchors) <= 0)
            or np.any(
                anchors % (ANCHOR_SPACING_SECONDS * 1_000)
                != ANCHOR_SECOND_OFFSET * 1_000
            )
            or not np.array_equal(self.available_time_ms, anchors + 1_000)
            or not np.array_equal(self.utc_day, anchors // _DAY_MS)
        ):
            raise ValueError(f"{self.symbol} Round 72 dataset clock contract differs")
        months = (
            anchors.astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64)
            + 1970 * 12
        )
        if (
            not np.array_equal(self.month_ordinal, months)
            or months[0] < _month_ordinal("2020-10")
            or months[-1] > _month_ordinal(DEVELOPMENT_LAST_MONTH)
            or np.count_nonzero(np.diff(self.utc_day)) + 1 > self.source_day_count
        ):
            raise ValueError(
                f"{self.symbol} Round 72 dataset development calendar differs"
            )
        if (
            not np.all(np.isfinite(self.features))
            or np.any(self.primary_valid & ~np.isfinite(self.primary_target_bps))
            or np.any(self.stress_valid & ~np.isfinite(self.stress_target_bps))
            or np.any(~self.primary_valid & ~np.isnan(self.primary_target_bps))
            or np.any(~self.stress_valid & ~np.isnan(self.stress_target_bps))
            or not np.all(np.any(self.primary_valid | self.stress_valid, axis=1))
            or self.dataset_sha256 != _dataset_sha256(self)
        ):
            raise ValueError(f"{self.symbol} Round 72 dataset is invalid")


@dataclass(frozen=True)
class PriceDiscoveryDatasetBundle:
    schema_version: str
    implementation_sha256: str
    inventory_sha256: str
    feature_names: tuple[str, ...]
    layer_widths: tuple[int, int, int]
    development_months: tuple[str, str]
    terminal_holdout_months_excluded: tuple[str, ...]
    symbols: tuple[PriceDiscoverySymbolDataset, ...]
    total_feature_bytes: int
    bundle_sha256: str
    profitability_claim: bool = False
    execution_or_fill_claim: bool = False
    trading_authority: bool = False

    def validate(self) -> None:
        """Verify all three retained symbol datasets and development-only identity.

        Raises:
            ValueError: Schema, ordered layers and symbols, development/holdout
                months, feature memory budget, authority flags or bundle identity differ.
        """

        if (
            type(self.schema_version) is not str
            or self.schema_version != PRICE_DISCOVERY_DATASET_SCHEMA
            or not _is_native_sha256(self.implementation_sha256)
            or not _is_native_sha256(self.inventory_sha256)
            or not _is_native_sha256(self.bundle_sha256)
            or type(self.feature_names) is not tuple
            or self.feature_names != layer_feature_names("cross_asset")
            or type(self.layer_widths) is not tuple
            or any(type(value) is not int for value in self.layer_widths)
            or self.layer_widths != validate_layer_prefixes(self.feature_names)
            or self.development_months != ("2020-10", DEVELOPMENT_LAST_MONTH)
            or self.terminal_holdout_months_excluded != TERMINAL_HOLDOUT_MONTHS
            or type(self.symbols) is not tuple
            or any(
                not isinstance(value, PriceDiscoverySymbolDataset)
                for value in self.symbols
            )
            or tuple(value.symbol for value in self.symbols) != FLOW_SYMBOLS
            or type(self.total_feature_bytes) is not int
            or not 0 < self.total_feature_bytes <= _MAX_FEATURE_BYTES
            or self.profitability_claim is not False
            or self.execution_or_fill_claim is not False
            or self.trading_authority is not False
        ):
            raise ValueError("Round 72 dataset bundle contract differs")
        for value in self.symbols:
            value.validate()
        if self.total_feature_bytes != sum(
            value.features.nbytes for value in self.symbols
        ):
            raise ValueError("Round 72 dataset bundle feature memory differs")
        if self.bundle_sha256 != _bundle_sha256(self):
            raise ValueError("Round 72 dataset bundle fingerprint differs")


def _dataset_sha256(value: PriceDiscoverySymbolDataset) -> str:
    digest = hashlib.sha256()
    for text in (
        PRICE_DISCOVERY_DATASET_SCHEMA,
        value.symbol,
        _canonical_sha256(value.feature_names),
    ):
        digest.update(text.encode("ascii"))
        digest.update(b"\x00")
    for array in (
        value.anchor_second_ms,
        value.available_time_ms,
        value.month_ordinal,
        value.utc_day,
        value.features,
        value.primary_target_bps,
        value.primary_valid,
        value.stress_target_bps,
        value.stress_valid,
    ):
        _array_digest(digest, array)
    for count in (
        value.source_day_count,
        value.candidate_anchors,
        value.age_eligible_anchors,
        value.finite_feature_anchors,
    ):
        digest.update(int(count).to_bytes(8, "little", signed=False))
    return digest.hexdigest()


def _bundle_sha256(value: PriceDiscoveryDatasetBundle) -> str:
    return _canonical_sha256(
        {
            "contract": PRICE_DISCOVERY_DATASET_SCHEMA,
            "development_months": list(value.development_months),
            "feature_names_sha256": _canonical_sha256(value.feature_names),
            "implementation_sha256": value.implementation_sha256,
            "inventory_sha256": value.inventory_sha256,
            "layer_widths": list(value.layer_widths),
            "symbol_datasets": [item.dataset_sha256 for item in value.symbols],
            "terminal_holdout_months_excluded": list(
                value.terminal_holdout_months_excluded
            ),
            "total_feature_bytes": value.total_feature_bytes,
        }
    )


def _rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    cleaned = np.where(finite, array, 0.0)
    cumulative = np.empty(array.size + 1, dtype=np.float64)
    cumulative[0] = 0.0
    np.cumsum(cleaned, out=cumulative[1:])
    validity = np.empty(array.size + 1, dtype=np.int64)
    validity[0] = 0
    np.cumsum(finite.astype(np.int64), out=validity[1:])
    output = np.full(array.size, np.nan, dtype=np.float64)
    sums = cumulative[window:] - cumulative[:-window]
    counts = validity[window:] - validity[:-window]
    output[window - 1 :] = np.where(counts == window, sums, np.nan)
    return output


@njit(cache=False)
def _rolling_extreme_kernel(
    array: np.ndarray,
    window: int,
    maximum: bool,
) -> np.ndarray:
    size = int(array.size)
    output = np.full(size, np.nan, dtype=np.float64)
    queue = np.empty(size, dtype=np.int64)
    head = 0
    tail = 0
    invalid = 0
    for index in range(size):
        current = float(array[index])
        if not math.isfinite(current):
            invalid += 1
        else:
            while tail > head:
                previous = float(array[queue[tail - 1]])
                if (maximum and previous > current) or (
                    not maximum and previous < current
                ):
                    break
                tail -= 1
            queue[tail] = index
            tail += 1
        expired = index - window
        if expired >= 0:
            if not math.isfinite(float(array[expired])):
                invalid -= 1
            if tail > head and queue[head] == expired:
                head += 1
        if index >= window - 1 and invalid == 0 and tail > head:
            output[index] = array[queue[head]]
    return output


def _rolling_extreme(values: np.ndarray, window: int, *, maximum: bool) -> np.ndarray:
    return _rolling_extreme_kernel(
        np.asarray(values, dtype=np.float64),
        int(window),
        bool(maximum),
    )


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    left = np.asarray(numerator, dtype=np.float64)
    right = np.asarray(denominator, dtype=np.float64)
    output = np.zeros(np.broadcast_shapes(left.shape, right.shape), dtype=np.float64)
    np.divide(left, right, out=output, where=right > 0.0)
    return output


@dataclass(frozen=True)
class _MarketFeatures:
    matrix: np.ndarray
    metrics: Mapping[int, Mapping[str, np.ndarray]]
    one_second_signed_flow: np.ndarray


def _market_features(
    values: Mapping[str, np.ndarray],
    anchors: np.ndarray,
) -> _MarketFeatures:
    close = np.asarray(values["close"], dtype=np.float64)
    high = np.asarray(values["high"], dtype=np.float64)
    low = np.asarray(values["low"], dtype=np.float64)
    quote = np.asarray(values["quote_volume"], dtype=np.float64)
    signed_quote = np.asarray(values["aggressive_buy_quote"], dtype=np.float64) - np.asarray(
        values["aggressive_sell_quote"], dtype=np.float64
    )
    aggregate = np.asarray(values["aggregate_count"], dtype=np.float64)
    constituent = np.asarray(values["constituent_trade_count"], dtype=np.float64)
    maximum_quote = np.asarray(values["maximum_aggregate_quote"], dtype=np.float64)
    squared_quote = np.asarray(
        values["squared_aggregate_quote_sum"], dtype=np.float64
    )
    age = np.asarray(values["last_trade_age_seconds"], dtype=np.float64)
    log_close = np.log(close)
    one_return = np.zeros(close.size, dtype=np.float64)
    one_return[1:] = log_close[1:] - log_close[:-1]
    one_return[~np.isfinite(one_return)] = 0.0
    one_signed_flow = _safe_ratio(signed_quote, quote)
    columns = [np.log1p(age[anchors])]
    metrics_by_window: dict[int, dict[str, np.ndarray]] = {}
    for window in WINDOWS_SECONDS:
        quote_sum = _rolling_sum(quote, window)
        signed_sum = _rolling_sum(signed_quote, window)
        aggregate_sum = _rolling_sum(aggregate, window)
        constituent_sum = _rolling_sum(constituent, window)
        squared_sum = _rolling_sum(squared_quote, window)
        zero_sum = _rolling_sum((aggregate == 0.0).astype(np.float64), window)
        variation = _rolling_sum(np.abs(one_return), window)
        variance = _rolling_sum(one_return * one_return, window)
        rolling_high = _rolling_extreme(high, window, maximum=True)
        rolling_low = _rolling_extreme(low, window, maximum=False)
        rolling_maximum_quote = _rolling_extreme(
            maximum_quote, window, maximum=True
        )
        current: dict[str, np.ndarray] = {
            "log_return_bps": 10_000.0
            * (log_close[anchors] - log_close[anchors - window]),
            "path_variation_bps": 10_000.0 * variation[anchors],
            "realized_volatility_bps": 10_000.0
            * np.sqrt(np.maximum(variance[anchors], 0.0)),
            "log_range_bps": 10_000.0
            * np.log(rolling_high[anchors] / rolling_low[anchors]),
            "signed_quote_flow": _safe_ratio(
                signed_sum[anchors], quote_sum[anchors]
            ),
            "log1p_quote_volume": np.log1p(quote_sum[anchors]),
            "aggregate_orders_per_second": aggregate_sum[anchors] / window,
            "log1p_mean_aggregate_quote": np.log1p(
                _safe_ratio(quote_sum[anchors], aggregate_sum[anchors])
            ),
            "log1p_maximum_aggregate_quote": np.log1p(
                rolling_maximum_quote[anchors]
            ),
            "aggregate_quote_hhi": _safe_ratio(
                squared_sum[anchors], quote_sum[anchors] ** 2
            ),
            "log1p_constituent_per_aggregate": np.log1p(
                _safe_ratio(constituent_sum[anchors], aggregate_sum[anchors])
            ),
            "zero_flow_fraction": zero_sum[anchors] / window,
        }
        previous_end = anchors - window
        previous = {
            "realized_volatility_bps": 10_000.0
            * np.sqrt(np.maximum(variance[previous_end], 0.0)),
            "signed_quote_flow": _safe_ratio(
                signed_sum[previous_end], quote_sum[previous_end]
            ),
            "log1p_quote_volume": np.log1p(quote_sum[previous_end]),
            "aggregate_orders_per_second": aggregate_sum[previous_end] / window,
        }
        columns.extend(current[name] for name in MARKET_WINDOW_METRICS)
        columns.extend(current[name] - previous[name] for name in MARKET_CHANGE_METRICS)
        metrics_by_window[window] = current
    return _MarketFeatures(
        matrix=np.column_stack(columns).astype(np.float32),
        metrics=metrics_by_window,
        one_second_signed_flow=one_signed_flow,
    )


def _clock_features(anchor_second_ms: np.ndarray) -> np.ndarray:
    available = np.asarray(anchor_second_ms, dtype=np.int64) + 1_000
    seconds = (available % _DAY_MS).astype(np.float64) / 1_000.0
    utc_day = available // _DAY_MS
    weekday = (utc_day + 3) % 7
    columns = []
    for phase, period in (
        (seconds, 86_400.0),
        (weekday.astype(np.float64), 7.0),
        (seconds % 60.0, 60.0),
        (seconds % 300.0, 300.0),
        (seconds % 900.0, 900.0),
    ):
        angle = 2.0 * np.pi * phase / period
        columns.extend((np.sin(angle), np.cos(angle)))
    output = np.column_stack(columns).astype(np.float32)
    if output.shape[1] != len(CLOCK_FEATURE_NAMES):
        raise RuntimeError("Round 72 clock feature width drifted")
    return output


def _pair_features(
    spot: _MarketFeatures,
    perpetual: _MarketFeatures,
    *,
    spot_close: np.ndarray,
    perpetual_close: np.ndarray,
    anchors: np.ndarray,
) -> np.ndarray:
    basis = 10_000.0 * (
        np.log(np.asarray(perpetual_close, dtype=np.float64))
        - np.log(np.asarray(spot_close, dtype=np.float64))
    )
    columns = [basis[anchors]]
    for window in WINDOWS_SECONDS:
        spot_metrics = spot.metrics[window]
        perpetual_metrics = perpetual.metrics[window]
        values = {
            "basis_change_bps": basis[anchors] - basis[anchors - window],
            "spot_minus_perpetual_return_bps": spot_metrics["log_return_bps"]
            - perpetual_metrics["log_return_bps"],
            "signed_flow_product": spot_metrics["signed_quote_flow"]
            * perpetual_metrics["signed_quote_flow"],
            "absolute_signed_flow_difference": np.abs(
                spot_metrics["signed_quote_flow"]
                - perpetual_metrics["signed_quote_flow"]
            ),
            "log_relative_quote_volume": spot_metrics["log1p_quote_volume"]
            - perpetual_metrics["log1p_quote_volume"],
            "log_relative_aggregate_rate": np.log1p(
                spot_metrics["aggregate_orders_per_second"]
            )
            - np.log1p(perpetual_metrics["aggregate_orders_per_second"]),
        }
        columns.extend(values[name] for name in PAIR_WINDOW_METRICS)
    current_perpetual_flow = perpetual.one_second_signed_flow[anchors]
    for lag in SPOT_FLOW_LAGS_SECONDS:
        lagged_spot_flow = spot.one_second_signed_flow[anchors - lag]
        columns.extend(
            (
                lagged_spot_flow * current_perpetual_flow,
                lagged_spot_flow - current_perpetual_flow,
            )
        )
    return np.column_stack(columns).astype(np.float32)


def _cross_asset_features(
    target_index: int,
    perpetual: Sequence[_MarketFeatures],
) -> np.ndarray:
    columns = []
    for window in WINDOWS_SECONDS:
        returns = np.column_stack(
            [value.metrics[window]["log_return_bps"] for value in perpetual]
        )
        flows = np.column_stack(
            [value.metrics[window]["signed_quote_flow"] for value in perpetual]
        )
        if target_index == 0:
            leader_return = np.mean(returns[:, 1:], axis=1)
            leader_flow = np.mean(flows[:, 1:], axis=1)
        else:
            leader_return = returns[:, 0]
            leader_flow = flows[:, 0]
        values = {
            "perpetual_return_mean_bps": np.mean(returns, axis=1),
            "perpetual_return_dispersion_bps": np.std(returns, axis=1),
            "perpetual_return_directional_agreement": np.abs(
                np.mean(np.sign(returns), axis=1)
            ),
            "perpetual_signed_flow_mean": np.mean(flows, axis=1),
            "perpetual_signed_flow_dispersion": np.std(flows, axis=1),
            "leader_perpetual_return_bps": leader_return,
            "leader_perpetual_signed_flow": leader_flow,
        }
        columns.extend(values[name] for name in CROSS_ASSET_WINDOW_METRICS)
    return np.column_stack(columns).astype(np.float32)


def _targets(
    perpetual: Mapping[str, np.ndarray],
    anchors: np.ndarray,
    delay: int,
) -> tuple[np.ndarray, np.ndarray]:
    base = np.asarray(perpetual["base_volume"], dtype=np.float64)
    quote = np.asarray(perpetual["quote_volume"], dtype=np.float64)
    count = np.asarray(perpetual["aggregate_count"], dtype=np.uint64)
    vwap = np.full(base.size, np.nan, dtype=np.float64)
    np.divide(quote, base, out=vwap, where=(base > 0.0) & (count > 0))
    targets = np.full((anchors.size, len(HORIZONS_SECONDS)), np.nan, dtype=np.float64)
    valid = np.zeros_like(targets, dtype=bool)
    for index, horizon in enumerate(HORIZONS_SECONDS):
        entry = anchors + int(delay)
        exit_index = entry + int(horizon)
        selected = (
            np.isfinite(vwap[entry])
            & np.isfinite(vwap[exit_index])
            & (vwap[entry] > 0.0)
            & (vwap[exit_index] > 0.0)
        )
        targets[selected, index] = 10_000.0 * np.log(
            vwap[exit_index[selected]] / vwap[entry[selected]]
        )
        valid[:, index] = selected
    return targets, valid


def _day_anchors() -> np.ndarray:
    maximum_exit = STRESS_ENTRY_DELAY_SECONDS + max(HORIZONS_SECONDS)
    values = np.arange(
        ANCHOR_SECOND_OFFSET,
        SECONDS_PER_DAY - maximum_exit,
        ANCHOR_SPACING_SECONDS,
        dtype=np.int64,
    )
    return values[values >= FEATURE_BURN_IN_SECONDS]


def build_price_discovery_day(
    *,
    period: str,
    flow_by_stream: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
) -> dict[str, dict[str, np.ndarray | int]]:
    """Build all three symbols for one UTC day without crossing its boundary.

    Args:
        period: ISO calendar date identifying the UTC day.
        flow_by_stream: Mapping keyed by (market type, symbol), containing the
            six complete one-second spot and perpetual flow-array collections.

    Returns:
        Mapping of symbols to causal feature matrices, aligned decision and
        availability clocks, horizon label arrays in basis points, validity masks
        and source population counts.

    Raises:
        ValueError: Day, required streams, flow fields or array dimensions differ.
    """

    required = {
        (market_type, symbol)
        for market_type in ("spot", "futures")
        for symbol in FLOW_SYMBOLS
    }
    if not isinstance(flow_by_stream, Mapping) or set(flow_by_stream) != required:
        raise ValueError("Round 72 day requires all six spot/perpetual streams")
    if type(period) is not str:
        raise ValueError("Round 72 day period must be a native YYYY-MM-DD string")
    try:
        day_start_ms, _ = _period_bounds_ms(period)
    except ValueError as exc:
        raise ValueError("Round 72 day period is invalid") from exc
    for key, values in flow_by_stream.items():
        if not isinstance(values, Mapping) or set(values) != set(_FLOW_FIELDS):
            raise ValueError(f"{key} Round 72 flow fields differ")
        if any(
            not isinstance(value, np.ndarray)
            or isinstance(value, np.ma.MaskedArray)
            or value.shape != (SECONDS_PER_DAY,)
            or value.dtype != _flow_field_dtype(field)
            for field, value in values.items()
        ):
            raise ValueError(
                f"{key} Round 72 flow arrays differ from the native full-day contract"
            )
    anchors = _day_anchors()
    absolute_anchors = day_start_ms + anchors * 1_000
    clock = _clock_features(absolute_anchors)
    market_blocks = {
        key: _market_features(values, anchors) for key, values in flow_by_stream.items()
    }
    perpetual_blocks = [
        market_blocks[("futures", symbol)] for symbol in FLOW_SYMBOLS
    ]
    output: dict[str, dict[str, np.ndarray | int]] = {}
    for symbol_index, symbol in enumerate(FLOW_SYMBOLS):
        spot_values = flow_by_stream[("spot", symbol)]
        perpetual_values = flow_by_stream[("futures", symbol)]
        spot = market_blocks[("spot", symbol)]
        perpetual = perpetual_blocks[symbol_index]
        pair = _pair_features(
            spot,
            perpetual,
            spot_close=spot_values["close"],
            perpetual_close=perpetual_values["close"],
            anchors=anchors,
        )
        cross = _cross_asset_features(symbol_index, perpetual_blocks)
        features = np.column_stack(
            (perpetual.matrix, clock, spot.matrix, pair, cross)
        ).astype(np.float32)
        if features.shape[1] != len(layer_feature_names("cross_asset")):
            raise RuntimeError("Round 72 full feature width differs from freeze")
        spot_age = np.asarray(spot_values["last_trade_age_seconds"])[anchors]
        perpetual_age = np.asarray(perpetual_values["last_trade_age_seconds"])[anchors]
        age_eligible = (spot_age <= 2) & (perpetual_age <= 2)
        finite = np.all(np.isfinite(features), axis=1)
        primary_target, primary_valid = _targets(
            perpetual_values, anchors, PRIMARY_ENTRY_DELAY_SECONDS
        )
        stress_target, stress_valid = _targets(
            perpetual_values, anchors, STRESS_ENTRY_DELAY_SECONDS
        )
        useful = np.any(primary_valid | stress_valid, axis=1)
        selected = age_eligible & finite & useful
        output[symbol] = {
            "anchor_second_ms": absolute_anchors[selected],
            "available_time_ms": absolute_anchors[selected] + 1_000,
            "features": features[selected],
            "primary_target_bps": primary_target[selected],
            "primary_valid": primary_valid[selected],
            "stress_target_bps": stress_target[selected],
            "stress_valid": stress_valid[selected],
            "candidate_anchors": int(anchors.size),
            "age_eligible_anchors": int(np.count_nonzero(age_eligible)),
            "finite_feature_anchors": int(np.count_nonzero(age_eligible & finite)),
        }
    return output


def _plain_array(value, *, dtype, allow_missing: bool = False) -> np.ndarray:
    """Admit a native corpus column without discarding unexpected missing rows.

    Args:
        value: DuckDB numerical ndarray or nullable masked price column.
        dtype: Exact expected native storage dtype.
        allow_missing: Whether a nullable price may be represented as NaN.

    Returns:
        Native ndarray, retaining original storage wherever no mask requires a fill.

    Raises:
        ValueError: Dtype or missing-value contract differs from the corpus schema.
    """
    if not isinstance(value, np.ndarray) or value.dtype != dtype:
        raise ValueError("Round 72 corpus column native dtype differs")
    if isinstance(value, np.ma.MaskedArray) and np.ma.is_masked(value):
        if not allow_missing:
            raise ValueError("Round 72 required corpus column has missing values")
        value = value.filled(np.nan)
    return np.asarray(value)


def _load_flow_day(
    store: SpotPerpetualCorpusStore,
    day: FrozenFlowDay,
    *,
    inventory_sha256: str,
) -> Mapping[tuple[str, str], Mapping[str, np.ndarray]]:
    day_id = day.contract_sha256(inventory_sha256)
    columns = ["symbol", "second_ms"]
    for prefix in ("spot", "perpetual"):
        columns.extend(f"{prefix}_{field}" for field in _FLOW_FIELDS)
    result = store.connect().execute(
        f"SELECT {','.join(columns)} FROM spot_perpetual_flow_1s "
        "WHERE day_id = ? ORDER BY symbol, second_ms",
        [day_id],
    ).fetchnumpy()
    expected_rows = len(FLOW_SYMBOLS) * SECONDS_PER_DAY
    if (
        not isinstance(result, Mapping)
        or set(result) != set(columns)
        or any(
            not isinstance(value, np.ndarray) or value.shape != (expected_rows,)
            for value in result.values()
        )
    ):
        raise ValueError(f"{day.period} Round 72 corpus row count or columns differ")
    symbols = result["symbol"]
    if (
        np.ma.is_masked(symbols)
        or symbols.dtype.kind not in "OU"
        or (
            symbols.dtype.kind == "O"
            and any(type(value) is not str for value in symbols)
        )
    ):
        raise ValueError(f"{day.period} Round 72 corpus symbols are not native strings")
    start_ms, end_ms = _period_bounds_ms(day.period)
    output: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    seconds_by_symbol: dict[str, np.ndarray] = {}
    for index, symbol in enumerate(FLOW_SYMBOLS):
        selected = slice(index * SECONDS_PER_DAY, (index + 1) * SECONDS_PER_DAY)
        if not np.all(symbols[selected] == symbol):
            raise ValueError(
                f"{day.period} {symbol} ordered corpus symbol population differs"
            )
        seconds = _plain_array(result["second_ms"][selected], dtype=np.int64)
        if (
            seconds[0] != start_ms
            or seconds[-1] != end_ms - 1_000
            or np.any(np.diff(seconds) != 1_000)
        ):
            raise ValueError(
                f"{day.period} {symbol} seconds are not the exact contiguous UTC day"
            )
        seconds_by_symbol[symbol] = seconds
        for market_type, prefix in (("spot", "spot"), ("futures", "perpetual")):
            values: dict[str, np.ndarray] = {}
            for field in _FLOW_FIELDS:
                values[field] = _plain_array(
                    result[f"{prefix}_{field}"][selected],
                    dtype=_flow_field_dtype(field),
                    allow_missing=field in _FLOAT_PRICE_FIELDS,
                )
            output[(market_type, symbol)] = values
    store.verify_loaded_day_fingerprints(
        day,
        inventory_sha256=inventory_sha256,
        seconds_by_symbol=seconds_by_symbol,
        flow_by_stream=output,
    )
    return output


def _load_implementation(path: Path, contract: FrozenFlowContract) -> dict[str, object]:
    value = load_round72_implementation(path)
    if (
        value.get("inventory_sha256") != contract.inventory_sha256
        or value.get("design_sha256") != contract.design_sha256
        or value.get("profitability_claim") is not False
        or value.get("trading_authority") is not False
    ):
        raise ValueError("Round 72 implementation artifact identity differs")
    validate_layer_prefixes(layer_feature_names("cross_asset"))
    return value


def build_price_discovery_datasets(
    store: SpotPerpetualCorpusStore,
    contract: FrozenFlowContract,
    *,
    implementation_path: str | Path,
    progress: _ProgressCallback | None = None,
) -> PriceDiscoveryDatasetBundle:
    """Read only development partitions and construct the frozen in-memory panel.

    Args:
        store: Local verified spot/perpetual corpus store.
        contract: Frozen flow source and inventory contract.
        implementation_path: Registered implementation JSON file.
        progress: Optional phase-name and structured progress callback.

    Returns:
        Validated source-bound symbol dataset bundle with exact ordered
        causal layers, development counts and immutable holdout exclusion.

    Raises:
        ValueError: Corpus, implementation, features, chronology or dataset identity
            differs from the registered contract.
    """

    if progress is not None and not callable(progress):
        raise ValueError("Round 72 progress must be callable")
    if not _is_native_sha256(contract.inventory_sha256):
        raise ValueError("Round 72 source inventory identity differs")
    first_month = _month_ordinal("2020-10")
    last_month = _month_ordinal(DEVELOPMENT_LAST_MONTH)
    development_days: list[tuple[FrozenFlowDay, int, int]] = []
    for day in contract.days:
        month = _month_ordinal(day.month)
        if month <= last_month:
            if type(day.period) is not str or day.period[:7] != day.month:
                raise ValueError(
                    "Round 72 development day period differs from its month"
                )
            day_start, _ = _period_bounds_ms(day.period)
            development_days.append((day, month, day_start // _DAY_MS))
    if tuple(month for _, month, _ in development_days) != tuple(
        range(first_month, last_month + 1)
    ):
        raise ValueError("Round 72 development-day selection differs")
    implementation = _load_implementation(Path(implementation_path), contract)
    implementation_sha256 = implementation["implementation_sha256"]
    if not _is_native_sha256(implementation_sha256):
        raise ValueError("Round 72 implementation identity differs")
    names = layer_feature_names("cross_asset")
    parts: dict[str, dict[str, list[np.ndarray] | int]] = {
        symbol: {
            "anchor_second_ms": [],
            "available_time_ms": [],
            "month_ordinal": [],
            "utc_day": [],
            "features": [],
            "primary_target_bps": [],
            "primary_valid": [],
            "stress_target_bps": [],
            "stress_valid": [],
            "candidate_anchors": 0,
            "age_eligible_anchors": 0,
            "finite_feature_anchors": 0,
        }
        for symbol in FLOW_SYMBOLS
    }
    retained_feature_bytes = 0
    for day_index, (day, month_value, day_value) in enumerate(
        development_days, start=1
    ):
        flow = _load_flow_day(
            store,
            day,
            inventory_sha256=contract.inventory_sha256,
        )
        built = build_price_discovery_day(period=day.period, flow_by_stream=flow)
        for symbol in FLOW_SYMBOLS:
            target = parts[symbol]
            source = built[symbol]
            rows = int(np.asarray(source["anchor_second_ms"]).size)
            retained_feature_bytes += source["features"].nbytes
            if retained_feature_bytes > _MAX_FEATURE_BYTES:
                raise ValueError("Round 72 dataset feature memory budget exceeded")
            for key in (
                "anchor_second_ms",
                "available_time_ms",
                "features",
                "primary_target_bps",
                "primary_valid",
                "stress_target_bps",
                "stress_valid",
            ):
                target[key].append(np.asarray(source[key]))  # type: ignore[union-attr]
            target["month_ordinal"].append(  # type: ignore[union-attr]
                np.full(rows, month_value, dtype=np.int32)
            )
            target["utc_day"].append(  # type: ignore[union-attr]
                np.full(rows, day_value, dtype=np.int32)
            )
            for key in (
                "candidate_anchors",
                "age_eligible_anchors",
                "finite_feature_anchors",
            ):
                target[key] = int(target[key]) + int(source[key])
        if progress:
            progress(
                "price_discovery_day_built",
                {
                    "period": day.period,
                    "day_index": day_index,
                    "total_days": len(development_days),
                    "rows_by_symbol": {
                        symbol: int(np.asarray(built[symbol]["anchor_second_ms"]).size)
                        for symbol in FLOW_SYMBOLS
                    },
                },
            )

    datasets: list[PriceDiscoverySymbolDataset] = []
    for symbol in FLOW_SYMBOLS:
        source = parts.pop(symbol)

        def combine(name: str, dtype) -> np.ndarray:
            values = source[name]
            if not isinstance(values, list) or not values:
                raise RuntimeError(f"{symbol} {name} fragments are missing")
            return np.concatenate(values).astype(dtype, copy=False)

        provisional = PriceDiscoverySymbolDataset(
            symbol=symbol,
            feature_names=names,
            anchor_second_ms=combine("anchor_second_ms", np.int64),
            available_time_ms=combine("available_time_ms", np.int64),
            month_ordinal=combine("month_ordinal", np.int32),
            utc_day=combine("utc_day", np.int32),
            features=combine("features", np.float32),
            primary_target_bps=combine("primary_target_bps", np.float64),
            primary_valid=combine("primary_valid", bool),
            stress_target_bps=combine("stress_target_bps", np.float64),
            stress_valid=combine("stress_valid", bool),
            source_day_count=len(development_days),
            candidate_anchors=int(source["candidate_anchors"]),
            age_eligible_anchors=int(source["age_eligible_anchors"]),
            finite_feature_anchors=int(source["finite_feature_anchors"]),
            dataset_sha256="",
        )
        dataset = replace(provisional, dataset_sha256=_dataset_sha256(provisional))
        datasets.append(dataset)
        source.clear()
    total_feature_bytes = sum(value.features.nbytes for value in datasets)
    provisional_bundle = PriceDiscoveryDatasetBundle(
        schema_version=PRICE_DISCOVERY_DATASET_SCHEMA,
        implementation_sha256=implementation_sha256,
        inventory_sha256=contract.inventory_sha256,
        feature_names=names,
        layer_widths=validate_layer_prefixes(names),
        development_months=("2020-10", DEVELOPMENT_LAST_MONTH),
        terminal_holdout_months_excluded=TERMINAL_HOLDOUT_MONTHS,
        symbols=tuple(datasets),
        total_feature_bytes=total_feature_bytes,
        bundle_sha256="",
    )
    bundle = replace(
        provisional_bundle,
        bundle_sha256=_bundle_sha256(provisional_bundle),
    )
    bundle.validate()
    return bundle


__all__ = [
    "DEVELOPMENT_LAST_MONTH",
    "PRICE_DISCOVERY_DATASET_SCHEMA",
    "TERMINAL_HOLDOUT_MONTHS",
    "PriceDiscoveryDatasetBundle",
    "PriceDiscoverySymbolDataset",
    "build_price_discovery_datasets",
    "build_price_discovery_day",
    "month_label",
]
