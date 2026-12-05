"""Causal BBO, trade-tape, and sampled-depth research features."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numba import njit, prange

from .assets import normalize_symbol
from .microstructure_validation import (
    nonnegative_native_integer,
    positive_native_integer,
)
from .microstructure_warehouse import MicrostructureWarehouse


MICROSTRUCTURE_FEATURE_VERSION = "l1-tape-causal-v8"
MICROSTRUCTURE_TRADE_EMBARGO_MS = 1_000
AGGREGATE_DEPTH_FEATURE_VERSION = "l1-tape-aggregate-depth-causal-v9"
AGGREGATE_DEPTH_MAX_AGE_MS = 60_000
_VERIFIED_SOURCE_SEAL = object()


@dataclass(frozen=True)
class MicrostructureDataset:
    symbol: str
    feature_version: str
    feature_names: tuple[str, ...]
    horizon_seconds: int
    total_latency_ms: int
    taker_fee_bps: float
    additional_slippage_bps_per_side: float
    reference_order_notional_quote: float
    max_l1_participation: float
    max_quote_age_ms: int
    decision_cadence_seconds: int
    target_mode: str
    stop_loss_bps: float | None
    take_profit_bps: float | None
    trigger_execution_slippage_bps: float | None
    path_resolution_ms: int | None
    decision_time_ms: np.ndarray
    long_exit_time_ms: np.ndarray
    short_exit_time_ms: np.ndarray
    features: np.ndarray
    long_net_bps: np.ndarray
    short_net_bps: np.ndarray
    entry_spread_bps: np.ndarray
    exit_spread_bps: np.ndarray
    entry_quote_age_ms: np.ndarray
    exit_quote_age_ms: np.ndarray
    entry_bid_price: np.ndarray
    entry_ask_price: np.ndarray
    fixed_exit_bid_price: np.ndarray
    fixed_exit_ask_price: np.ndarray
    entry_bid_qty: np.ndarray
    entry_ask_qty: np.ndarray
    fixed_exit_bid_qty: np.ndarray
    fixed_exit_ask_qty: np.ndarray
    long_l1_participation: np.ndarray
    short_l1_participation: np.ndarray
    long_liquidity_eligible: np.ndarray
    short_liquidity_eligible: np.ndarray
    source_evidence: Mapping[str, object] | None = None
    trade_feature_embargo_ms: int = MICROSTRUCTURE_TRADE_EMBARGO_MS

    @property
    def rows(self) -> int:
        """Count aligned decision observations.

        Returns:
            Number of rows in the feature matrix.
        """
        return int(self.features.shape[0])

    def select_rows(self, indexes: np.ndarray) -> MicrostructureDataset:
        """Return a chronological subset while keeping every row array aligned.

        Args:
            indexes: Nonempty one-dimensional, strictly increasing integer
                row positions within the current dataset.

        Returns:
            New dataset containing the same metadata and contiguous selected arrays.

        Raises:
            ValueError: Index selection or source-array alignment is invalid.
        """

        if (
            not isinstance(indexes, np.ndarray)
            or _has_masked_cells(indexes)
            or indexes.ndim != 1
            or indexes.dtype.kind not in "iu"
            or len(indexes) == 0
            or int(indexes[0]) < 0
            or int(indexes[-1]) >= self.rows
            or np.any(indexes[1:] <= indexes[:-1])
        ):
            raise ValueError("microstructure row selection is invalid")
        selected = np.asarray(indexes, dtype=np.int64)
        replacements: dict[str, np.ndarray] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, np.ndarray):
                continue
            if (
                value.ndim == 0
                or value.shape[0] != self.rows
                or _has_masked_cells(value)
            ):
                raise ValueError(
                    "microstructure dataset arrays are not row-aligned or are masked"
                )
            replacements[field.name] = np.ascontiguousarray(value[selected])
        return replace(self, **replacements)

    @property
    def best_side_net_bps(self) -> np.ndarray:
        """Select the better executable after-cost directional outcome.

        Returns:
            Per-row best eligible return in basis points, or NaN when
            neither action is eligible.
        """
        long = np.where(self.long_liquidity_eligible, self.long_net_bps, -np.inf)
        short = np.where(self.short_liquidity_eligible, self.short_net_bps, -np.inf)
        output = np.maximum(long, short)
        return np.where(np.isfinite(output), output, np.nan)

    @property
    def best_side(self) -> np.ndarray:
        """Identify the better eligible directional outcome.

        Returns:
            Per-row int8 direction: one for long, minus one for short,
            and zero without an eligible outcome. Exact ties prefer long.
        """
        long = np.where(self.long_liquidity_eligible, self.long_net_bps, -np.inf)
        short = np.where(self.short_liquidity_eligible, self.short_net_bps, -np.inf)
        return np.where(
            ~np.isfinite(np.maximum(long, short)),
            0,
            np.where(long >= short, 1, -1),
        ).astype(np.int8)

    def summary(self) -> dict[str, object]:
        """Summarize the selected executable feature and outcome population.

        Returns:
            Mapping of feature identity, timing, execution assumptions,
            outcome aggregates and retained source evidence.
        """
        best = self.best_side_net_bps
        executable_best = best[np.isfinite(best)]
        long_executable = self.long_net_bps[self.long_liquidity_eligible]
        short_executable = self.short_net_bps[self.short_liquidity_eligible]
        output = {
            "symbol": self.symbol,
            "feature_version": self.feature_version,
            "rows": self.rows,
            "feature_count": len(self.feature_names),
            "first_decision_time_ms": int(self.decision_time_ms[0])
            if self.rows
            else None,
            "last_decision_time_ms": int(self.decision_time_ms[-1])
            if self.rows
            else None,
            "horizon_seconds": self.horizon_seconds,
            "total_latency_ms": self.total_latency_ms,
            "taker_fee_bps": self.taker_fee_bps,
            "additional_slippage_bps_per_side": (self.additional_slippage_bps_per_side),
            "reference_order_notional_quote": self.reference_order_notional_quote,
            "max_l1_participation": self.max_l1_participation,
            "max_quote_age_ms": self.max_quote_age_ms,
            "decision_cadence_seconds": self.decision_cadence_seconds,
            "target_mode": self.target_mode,
            "stop_loss_bps": self.stop_loss_bps,
            "take_profit_bps": self.take_profit_bps,
            "trigger_execution_slippage_bps": self.trigger_execution_slippage_bps,
            "path_resolution_ms": self.path_resolution_ms,
            "trade_feature_embargo_ms": self.trade_feature_embargo_ms,
            "mean_long_holding_seconds": (
                float(np.mean(self.long_exit_time_ms - self.decision_time_ms) / 1000.0)
                if self.rows
                else None
            ),
            "mean_short_holding_seconds": (
                float(np.mean(self.short_exit_time_ms - self.decision_time_ms) / 1000.0)
                if self.rows
                else None
            ),
            "mean_long_net_bps": float(np.mean(self.long_net_bps))
            if self.rows
            else None,
            "mean_short_net_bps": float(np.mean(self.short_net_bps))
            if self.rows
            else None,
            "mean_oracle_best_side_net_bps": (
                float(np.mean(executable_best)) if executable_best.size else None
            ),
            "positive_long_ratio": (
                float(np.mean(long_executable > 0.0)) if long_executable.size else None
            ),
            "positive_short_ratio": (
                float(np.mean(short_executable > 0.0))
                if short_executable.size
                else None
            ),
            "positive_oracle_ratio": (
                float(np.mean(executable_best > 0.0)) if executable_best.size else None
            ),
            "long_liquidity_eligible_ratio": (
                float(np.mean(self.long_liquidity_eligible)) if self.rows else None
            ),
            "short_liquidity_eligible_ratio": (
                float(np.mean(self.short_liquidity_eligible)) if self.rows else None
            ),
            "long_l1_participation_p99": (
                float(np.quantile(self.long_l1_participation, 0.99))
                if self.rows
                else None
            ),
            "short_l1_participation_p99": (
                float(np.quantile(self.short_l1_participation, 0.99))
                if self.rows
                else None
            ),
            "entry_quote_age_p99_ms": float(np.quantile(self.entry_quote_age_ms, 0.99))
            if self.rows
            else None,
            "exit_quote_age_p99_ms": float(np.quantile(self.exit_quote_age_ms, 0.99))
            if self.rows
            else None,
            "source_evidence": dict(self.source_evidence)
            if self.source_evidence is not None
            else None,
        }
        if "aggregate_depth_available" in self.feature_names:
            available = (
                self.features[:, self.feature_names.index("aggregate_depth_available")]
                > 0.5
            )
            ages = self.features[
                :, self.feature_names.index("aggregate_depth_age_seconds")
            ][available]
            output["aggregate_depth"] = {
                "product": "Binance bookDepth sampled aggregate percentage bands",
                "full_l2_order_book": False,
                "queue_position_evidence": False,
                "maximum_age_ms": AGGREGATE_DEPTH_MAX_AGE_MS,
                "available_rows": int(np.sum(available)),
                "unavailable_rows": int(self.rows - np.sum(available)),
                "available_ratio": float(np.mean(available)) if self.rows else None,
                "age_p50_seconds": float(np.quantile(ages, 0.50))
                if ages.size
                else None,
                "age_p99_seconds": float(np.quantile(ages, 0.99))
                if ages.size
                else None,
                "age_max_seconds": float(np.max(ages)) if ages.size else None,
            }
        return output


@dataclass(frozen=True)
class VerifiedMicrostructureSource:
    """One-connection capability proving a completed physical source audit."""

    _seal: object
    warehouse_identity: int
    symbol: str
    feature_version: str
    required_data_types: tuple[str, ...]
    requested_start_ms: int | None
    requested_end_ms: int | None
    require_full_history_inventory: bool
    evidence: Mapping[str, object]


_FEATURE_COLUMNS_V7 = (
    "return_1s_bps",
    "return_5s_bps",
    "return_15s_bps",
    "return_30s_bps",
    "return_60s_bps",
    "return_120s_bps",
    "return_300s_bps",
    "return_900s_bps",
    "realized_volatility_10s_bps",
    "realized_volatility_30s_bps",
    "realized_volatility_60s_bps",
    "realized_volatility_120s_bps",
    "realized_volatility_300s_bps",
    "realized_volatility_900s_bps",
    "intrasecond_range_bps",
    "range_60s_bps",
    "range_300s_bps",
    "range_900s_bps",
    "spread_bps",
    "max_spread_bps",
    "spread_vs_60s_mean",
    "spread_vs_300s_mean",
    "l1_imbalance",
    "close_l1_imbalance",
    "imbalance_10s_mean",
    "imbalance_60s_mean",
    "imbalance_300s_mean",
    "microprice_offset_bps",
    "normalized_ofi",
    "ofi_10s_mean",
    "ofi_60s_mean",
    "ofi_300s_mean",
    "ofi_delta_5s",
    "ofi_delta_15s",
    "ofi_delta_30s",
    "ofi_delta_60s",
    "log_quote_updates",
    "quote_intensity_vs_60s_mean",
    "quote_intensity_vs_300s_mean",
    "trade_imbalance",
    "trade_imbalance_10s_mean",
    "trade_imbalance_60s_mean",
    "trade_imbalance_300s_mean",
    "trade_imbalance_delta_5s",
    "trade_imbalance_delta_15s",
    "trade_imbalance_delta_30s",
    "trade_imbalance_delta_60s",
    "signed_flow_10s",
    "signed_flow_60s",
    "signed_flow_300s",
    "log_base_volume",
    "volume_vs_60s_mean",
    "volume_vs_300s_mean",
    "log_trade_count",
    "trade_close_vs_mid_bps",
    "event_delay_p50_ms",
    "event_delay_p99_ms",
    "event_delay_vs_60s_mean",
    "return_efficiency_60s",
    "return_efficiency_300s",
    "l1_imbalance_delta_5s",
    "l1_imbalance_delta_15s",
    "l1_imbalance_delta_30s",
    "l1_imbalance_delta_60s",
    "microprice_delta_5s_bps",
    "microprice_delta_15s_bps",
    "microprice_delta_30s_bps",
    "microprice_delta_60s_bps",
    "return_60s_vol_units",
    "return_300s_vol_units",
    "return_900s_vol_units",
    "volatility_10s_vs_300s",
    "volatility_60s_vs_900s",
    "spread_to_10s_volatility",
    "ofi_trade_flow_agreement",
    "quote_trade_log_intensity_gap",
    "intrasecond_close_location",
    "utc_day_sin",
    "utc_day_cos",
    "funding_cycle_sin",
    "funding_cycle_cos",
    "return_1800s_bps",
    "return_3600s_bps",
    "realized_volatility_1800s_bps",
    "realized_volatility_3600s_bps",
    "range_1800s_bps",
    "range_3600s_bps",
    "spread_vs_900s_mean",
    "quote_intensity_vs_900s_mean",
    "volume_vs_900s_mean",
    "trade_intensity_vs_900s_mean",
    "return_efficiency_900s",
    "return_efficiency_3600s",
    "return_1800s_vol_units",
    "return_3600s_vol_units",
    "volatility_300s_vs_3600s",
    "volatility_900s_vs_3600s",
    "utc_week_sin",
    "utc_week_cos",
    "weekend_flag",
)
_FEATURE_COLUMNS = (
    *_FEATURE_COLUMNS_V7,
    "log_bid_l1_depth_quote",
    "log_ask_l1_depth_quote",
    "l1_depth_vs_60s_mean",
    "l1_depth_vs_300s_mean",
    "signed_pressure_to_opposing_depth_10s",
    "signed_pressure_to_opposing_depth_60s",
    "signed_pressure_to_opposing_depth_300s",
)
MICROSTRUCTURE_FEATURE_NAMES = _FEATURE_COLUMNS
_AGGREGATE_DEPTH_FEATURE_COLUMNS = (
    "aggregate_depth_available",
    "aggregate_depth_age_seconds",
    "log_bid_notional_within_1pct",
    "log_ask_notional_within_1pct",
    "log_bid_notional_within_5pct",
    "log_ask_notional_within_5pct",
    "aggregate_depth_notional_imbalance_1pct",
    "aggregate_depth_notional_imbalance_5pct",
    "bid_depth_concentration_1pct_to_5pct",
    "ask_depth_concentration_1pct_to_5pct",
    "aggregate_depth_concentration_skew",
)
AGGREGATE_DEPTH_FEATURE_NAMES = (
    *MICROSTRUCTURE_FEATURE_NAMES,
    *_AGGREGATE_DEPTH_FEATURE_COLUMNS,
)


def microstructure_feature_names(feature_version: str) -> tuple[str, ...]:
    """Return an immutable, versioned feature contract.

    Args:
        feature_version: Registered microstructure feature identifier.

    Returns:
        Exact ordered tuple of feature column names.

    Raises:
        ValueError: The feature version is not registered.
    """

    contracts = {
        "l1-tape-causal-v7": _FEATURE_COLUMNS_V7,
        MICROSTRUCTURE_FEATURE_VERSION: MICROSTRUCTURE_FEATURE_NAMES,
        AGGREGATE_DEPTH_FEATURE_VERSION: AGGREGATE_DEPTH_FEATURE_NAMES,
    }
    try:
        return contracts[str(feature_version)]
    except KeyError as exc:
        raise ValueError(
            f"unsupported microstructure feature version: {feature_version}"
        ) from exc


def microstructure_feature_source_contract(
    feature_version: str,
) -> dict[str, object] | None:
    """Return extra source semantics bound to a versioned feature matrix.

    Args:
        feature_version: Registered microstructure feature identifier.

    Returns:
        Fresh sampled-depth source contract when that feature version
        requires it, otherwise None for the registered L1/tape versions.

    Raises:
        ValueError: The feature version is not registered.
    """

    version = str(feature_version)
    microstructure_feature_names(version)
    if version != AGGREGATE_DEPTH_FEATURE_VERSION:
        return None
    return {
        "feature_version": version,
        "data_product": "Binance bookDepth sampled aggregate percentage bands",
        "bands_used_percent": [1.0, 5.0],
        "maximum_age_ms": AGGREGATE_DEPTH_MAX_AGE_MS,
        "availability_policy": "mask_and_zero_after_maximum_age",
        "feature_observation_delay_ms": MICROSTRUCTURE_TRADE_EMBARGO_MS,
        "full_l2_order_book": False,
        "queue_position_evidence": False,
        "maker_fill_evidence": False,
    }


def verify_executable_microstructure_source(
    warehouse: MicrostructureWarehouse,
    *,
    symbol: str,
    start_ms: int | None,
    end_ms: int | None,
    require_full_history_inventory: bool,
    feature_version: str = MICROSTRUCTURE_FEATURE_VERSION,
) -> VerifiedMicrostructureSource:
    """Perform one physical certificate audit and seal it to this connection.

    Args:
        warehouse: Selected open microstructure source warehouse.
        symbol: Native asset symbol selection.
        start_ms: Optional requested lower UTC millisecond bound.
        end_ms: Optional requested upper UTC millisecond bound.
        require_full_history_inventory: Whether complete history inventory
            is a condition of the retained physical source certificate.
        feature_version: Registered feature and required data-product scope.

    Returns:
        Source evidence sealed to this warehouse identity and request.

    Raises:
        ValueError: Scope, causal bars or physical corpus verification fails.
    """

    normalized = normalize_symbol(symbol)
    selected_version = str(feature_version)
    microstructure_feature_names(selected_version)
    if not isinstance(require_full_history_inventory, bool):
        raise ValueError("require_full_history_inventory must be a boolean")
    lower = None if start_ms is None else int(start_ms)
    upper = None if end_ms is None else int(end_ms)
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("source verification interval is reversed")
    required_data_types = (
        ("bookTicker", "trades", "bookDepth")
        if selected_version == AGGREGATE_DEPTH_FEATURE_VERSION
        else ("bookTicker", "trades")
    )
    require_causal = getattr(warehouse, "require_causal_feature_bars", None)
    require_corpus = getattr(warehouse, "require_corpus_certificate", None)
    if not callable(require_causal) or not callable(require_corpus):
        raise ValueError("warehouse does not support physical source verification")
    evidence = dict(require_causal(normalized))
    certificate_parameters: dict[str, object] = {
        "required_data_types": required_data_types,
        "require_full_history_inventory": require_full_history_inventory,
    }
    if lower is not None and upper is not None:
        certificate_parameters.update(
            {"required_start_ms": lower, "required_end_ms": upper}
        )
    certificate = require_corpus(normalized, **certificate_parameters)
    if (
        evidence.get("verified") is not True
        or evidence.get("is_current") is not True
        or not isinstance(certificate, Mapping)
        or certificate.get("status") != "pass"
        or certificate.get("verified") is not True
    ):
        raise ValueError("microstructure source verification failed")
    evidence["corpus_certificate"] = dict(certificate)
    feature_contract = microstructure_feature_source_contract(selected_version)
    if feature_contract is not None:
        evidence["feature_source_contract"] = feature_contract
    return VerifiedMicrostructureSource(
        _seal=_VERIFIED_SOURCE_SEAL,
        warehouse_identity=id(warehouse),
        symbol=normalized,
        feature_version=selected_version,
        required_data_types=required_data_types,
        requested_start_ms=lower,
        requested_end_ms=upper,
        require_full_history_inventory=require_full_history_inventory,
        evidence=MappingProxyType(evidence),
    )


def _evidence_from_verified_source(
    verified: VerifiedMicrostructureSource,
    *,
    warehouse: MicrostructureWarehouse,
    symbol: str,
    feature_version: str,
    start_ms: int | None,
    end_ms: int | None,
    require_full_history_inventory: bool,
) -> dict[str, object]:
    expected_types = (
        ("bookTicker", "trades", "bookDepth")
        if feature_version == AGGREGATE_DEPTH_FEATURE_VERSION
        else ("bookTicker", "trades")
    )
    if (
        not isinstance(verified, VerifiedMicrostructureSource)
        or verified._seal is not _VERIFIED_SOURCE_SEAL
        or verified.warehouse_identity != id(warehouse)
        or verified.symbol != symbol
        or verified.feature_version != feature_version
        or verified.required_data_types != expected_types
        or verified.requested_start_ms != start_ms
        or verified.requested_end_ms != end_ms
        or verified.require_full_history_inventory is not require_full_history_inventory
    ):
        raise ValueError("verified microstructure source capability drifted")
    return dict(verified.evidence)


def build_executable_microstructure_dataset(
    warehouse: MicrostructureWarehouse,
    *,
    symbol: str,
    horizon_seconds: int,
    total_latency_ms: int,
    taker_fee_bps: float,
    additional_slippage_bps_per_side: float = 0.0,
    max_quote_age_ms: int = 1_000,
    reference_order_notional_quote: float = 1_000.0,
    max_l1_participation: float = 0.10,
    decision_cadence_seconds: int = 5,
    start_ms: int | None = None,
    end_ms: int | None = None,
    require_full_history_inventory: bool = True,
    feature_version: str = MICROSTRUCTURE_FEATURE_VERSION,
    verified_source: VerifiedMicrostructureSource | None = None,
) -> MicrostructureDataset:
    """Build strictly causal features with real bid/ask entry and exit labels.

    Args:
        warehouse: Selected microstructure observation warehouse.
        symbol: Native asset symbol selection.
        horizon_seconds: Fixed outcome holding horizon in seconds.
        total_latency_ms: Assumed decision-to-execution latency in milliseconds.
        taker_fee_bps: Taker fee per side in basis points.
        additional_slippage_bps_per_side: Adverse slippage per side in basis points.
        max_quote_age_ms: Maximum accepted executable quote age in milliseconds.
        reference_order_notional_quote: Reference order notional in quote currency.
        max_l1_participation: Maximum fraction of observed top-of-book liquidity.
        decision_cadence_seconds: Spacing between eligible decisions in seconds.
        start_ms: Optional lower requested decision clock in UTC milliseconds.
        end_ms: Optional upper requested decision clock in UTC milliseconds.
        require_full_history_inventory: Whether complete source inventory
            is required for qualification.
        feature_version: Registered feature column and data-product contract.
        verified_source: Optional previously sealed source observation
            for this exact warehouse and request.

    Returns:
        Chronological aligned causal feature matrix, executable side
        labels, quote evidence and retained source contract.

    Raises:
        ValueError: Parameters, source evidence or constructed dataset
            fail the feature or execution contract.
    """

    normalized_symbol = normalize_symbol(symbol)
    horizon = int(horizon_seconds)
    latency = int(total_latency_ms)
    fee = float(taker_fee_bps)
    additional_slippage = float(additional_slippage_bps_per_side)
    max_age = int(max_quote_age_ms)
    reference_notional = float(reference_order_notional_quote)
    participation_limit = float(max_l1_participation)
    decision_cadence = int(decision_cadence_seconds)
    selected_feature_version = str(feature_version)
    selected_feature_names = microstructure_feature_names(selected_feature_version)
    include_aggregate_depth = (
        selected_feature_version == AGGREGATE_DEPTH_FEATURE_VERSION
    )
    if horizon <= 0:
        raise ValueError("horizon_seconds must be positive")
    if latency < 0:
        raise ValueError("total_latency_ms must be non-negative")
    if not math.isfinite(fee) or fee < 0.0:
        raise ValueError("taker_fee_bps must be finite and non-negative")
    if not math.isfinite(additional_slippage) or additional_slippage < 0.0:
        raise ValueError(
            "additional_slippage_bps_per_side must be finite and non-negative"
        )
    if max_age <= 0:
        raise ValueError("max_quote_age_ms must be positive")
    if not math.isfinite(reference_notional) or reference_notional <= 0.0:
        raise ValueError("reference_order_notional_quote must be finite and positive")
    if not math.isfinite(participation_limit) or not 0.0 < participation_limit <= 1.0:
        raise ValueError("max_l1_participation must lie in (0, 1]")
    if decision_cadence <= 0 or decision_cadence > 60:
        raise ValueError("decision_cadence_seconds must lie in [1, 60]")
    if not isinstance(require_full_history_inventory, bool):
        raise ValueError("require_full_history_inventory must be a boolean")

    lower = -9_223_372_036_854_775_808 if start_ms is None else int(start_ms)
    upper = 9_223_372_036_854_775_807 if end_ms is None else int(end_ms)
    if lower > upper:
        raise ValueError("start_ms must be less than or equal to end_ms")

    source_evidence = None
    if verified_source is not None:
        source_evidence = _evidence_from_verified_source(
            verified_source,
            warehouse=warehouse,
            symbol=normalized_symbol,
            feature_version=selected_feature_version,
            start_ms=None if start_ms is None else int(start_ms),
            end_ms=None if end_ms is None else int(end_ms),
            require_full_history_inventory=require_full_history_inventory,
        )
    require_causal_bars = getattr(warehouse, "require_causal_feature_bars", None)
    if source_evidence is None and callable(require_causal_bars):
        source_evidence = require_causal_bars(normalized_symbol)
        require_corpus = getattr(warehouse, "require_corpus_certificate", None)
        if callable(require_corpus):
            required_data_types = (
                ("bookTicker", "trades", "bookDepth")
                if include_aggregate_depth
                else ("bookTicker", "trades")
            )
            certificate_kwargs: dict[str, object] = {
                "required_data_types": required_data_types,
                "require_full_history_inventory": bool(require_full_history_inventory),
            }
            if start_ms is not None and end_ms is not None:
                certificate_kwargs.update(
                    {
                        "required_start_ms": int(start_ms),
                        "required_end_ms": int(end_ms),
                    }
                )
            corpus_certificate = require_corpus(
                normalized_symbol,
                **certificate_kwargs,
            )
            source_evidence = {
                **dict(source_evidence),
                "corpus_certificate": corpus_certificate,
            }
            feature_source_contract = microstructure_feature_source_contract(
                selected_feature_version
            )
            if feature_source_contract is not None:
                source_evidence["feature_source_contract"] = feature_source_contract

    depth_valid = (
        "d.timestamp_ms IS NOT NULL "
        f"AND q.second_ms + {MICROSTRUCTURE_TRADE_EMBARGO_MS} - d.timestamp_ms "
        f"BETWEEN {MICROSTRUCTURE_TRADE_EMBARGO_MS} AND {AGGREGATE_DEPTH_MAX_AGE_MS} "
        "AND d.bid_notional_1 IS NOT NULL AND d.ask_notional_1 IS NOT NULL "
        "AND d.bid_notional_5 IS NOT NULL AND d.ask_notional_5 IS NOT NULL "
        "AND d.bid_notional_1 + d.ask_notional_1 > 0.0 "
        "AND d.bid_notional_5 + d.ask_notional_5 > 0.0 "
        "AND d.bid_notional_5 >= d.bid_notional_1 "
        "AND d.ask_notional_5 >= d.ask_notional_1"
    )
    depth_columns = ""
    depth_join = ""
    depth_projection = ""
    if include_aggregate_depth:
        depth_columns = f""",
                CASE WHEN {depth_valid} THEN 1.0 ELSE 0.0 END
                    AS aggregate_depth_available,
                CASE WHEN {depth_valid}
                     THEN (q.second_ms + {MICROSTRUCTURE_TRADE_EMBARGO_MS} - d.timestamp_ms) / 1000.0
                     ELSE 0.0 END AS aggregate_depth_age_seconds,
                CASE WHEN {depth_valid} THEN ln(1.0 + d.bid_notional_1) ELSE 0.0 END
                    AS log_bid_notional_within_1pct,
                CASE WHEN {depth_valid} THEN ln(1.0 + d.ask_notional_1) ELSE 0.0 END
                    AS log_ask_notional_within_1pct,
                CASE WHEN {depth_valid} THEN ln(1.0 + d.bid_notional_5) ELSE 0.0 END
                    AS log_bid_notional_within_5pct,
                CASE WHEN {depth_valid} THEN ln(1.0 + d.ask_notional_5) ELSE 0.0 END
                    AS log_ask_notional_within_5pct,
                CASE WHEN {depth_valid}
                     THEN (d.bid_notional_1 - d.ask_notional_1)
                          / (d.bid_notional_1 + d.ask_notional_1)
                     ELSE 0.0 END AS aggregate_depth_notional_imbalance_1pct,
                CASE WHEN {depth_valid}
                     THEN (d.bid_notional_5 - d.ask_notional_5)
                          / (d.bid_notional_5 + d.ask_notional_5)
                     ELSE 0.0 END AS aggregate_depth_notional_imbalance_5pct,
                CASE WHEN {depth_valid}
                     THEN d.bid_notional_1 / greatest(d.bid_notional_5, 1e-12)
                     ELSE 0.0 END AS bid_depth_concentration_1pct_to_5pct,
                CASE WHEN {depth_valid}
                     THEN d.ask_notional_1 / greatest(d.ask_notional_5, 1e-12)
                     ELSE 0.0 END AS ask_depth_concentration_1pct_to_5pct,
                CASE WHEN {depth_valid}
                     THEN d.bid_notional_1 / greatest(d.bid_notional_5, 1e-12)
                          - d.ask_notional_1 / greatest(d.ask_notional_5, 1e-12)
                     ELSE 0.0 END AS aggregate_depth_concentration_skew"""
        depth_join = """
            ASOF LEFT JOIN current_book_depth_snapshots d
              ON q.symbol = d.symbol AND q.second_ms >= d.timestamp_ms"""
        depth_projection = ",\n            " + ", ".join(
            f"d.{name}" for name in _AGGREGATE_DEPTH_FEATURE_COLUMNS
        )

    sql = f"""
        WITH joined AS (
            SELECT
                q.symbol, q.second_ms, q.open_mid, q.high_mid, q.low_mid, q.close_mid,
                q.close_bid, q.close_ask, q.close_bid_qty, q.close_ask_qty,
                q.event_weighted_spread_bps AS spread_bps,
                q.max_spread_bps,
                q.event_weighted_l1_imbalance AS l1_imbalance,
                q.close_l1_imbalance,
                q.event_weighted_microprice_offset_bps AS microprice_offset_bps,
                q.quote_updates,
                q.event_delay_p50_ms, q.event_delay_p99_ms,
                coalesce(t.close, q.close_mid) AS trade_close,
                coalesce(t.base_volume, 0.0) AS base_volume,
                coalesce(t.quote_volume, 0.0) AS quote_volume,
                coalesce(t.aggressive_buy_volume, 0.0) AS aggressive_buy_volume,
                coalesce(t.aggressive_sell_volume, 0.0) AS aggressive_sell_volume,
                coalesce(t.trade_imbalance, 0.0) AS trade_imbalance,
                coalesce(t.trade_count, 0) AS trade_count{depth_columns}
            FROM current_book_ticker_1s q
            LEFT JOIN current_trade_1s t
              ON q.symbol = t.symbol
             AND t.second_ms + ? = q.second_ms
            {depth_join}
            WHERE q.symbol = ? AND q.second_ms BETWEEN ? AND ?
        ),
        lagged AS (
            SELECT *,
                lag(second_ms) OVER sequence AS previous_second_ms,
                lag(close_mid) OVER sequence AS previous_mid,
                lag(close_bid) OVER sequence AS previous_bid,
                lag(close_ask) OVER sequence AS previous_ask,
                lag(close_bid_qty) OVER sequence AS previous_bid_qty,
                lag(close_ask_qty) OVER sequence AS previous_ask_qty
            FROM joined
            WINDOW sequence AS (ORDER BY second_ms)
        ),
        instantaneous AS (
            SELECT *,
                CASE WHEN previous_second_ms = second_ms - 1000
                     THEN ln(close_mid / previous_mid) END AS log_return_1s,
                (
                    CASE WHEN close_bid >= previous_bid THEN close_bid_qty ELSE 0.0 END
                    - CASE WHEN close_bid <= previous_bid THEN previous_bid_qty ELSE 0.0 END
                    - CASE WHEN close_ask <= previous_ask THEN close_ask_qty ELSE 0.0 END
                    + CASE WHEN close_ask >= previous_ask THEN previous_ask_qty ELSE 0.0 END
                ) / greatest(
                    1e-12,
                    (close_bid_qty + close_ask_qty + previous_bid_qty + previous_ask_qty) / 2.0
                ) AS normalized_ofi
            FROM lagged
        ),
        stationary AS (
            SELECT *,
                lag(log_return_1s) OVER (ORDER BY second_ms) AS previous_log_return_1s,
                aggressive_buy_volume - aggressive_sell_volume AS signed_base_flow,
                close_bid * close_bid_qty AS bid_l1_depth_quote,
                close_ask * close_ask_qty AS ask_l1_depth_quote,
                close_bid * close_bid_qty + close_ask * close_ask_qty
                    AS total_l1_depth_quote
            FROM instantaneous
        ),
        rolling AS (
            SELECT *,
                sum(log_return_1s) OVER range_5s AS log_return_5s,
                sum(log_return_1s) OVER range_15s AS log_return_15s,
                sum(log_return_1s) OVER range_30s AS log_return_30s,
                sum(log_return_1s) OVER range_60s AS log_return_60s,
                sum(log_return_1s) OVER range_120s AS log_return_120s,
                sum(log_return_1s) OVER range_300s AS log_return_300s,
                sum(log_return_1s) OVER range_900s AS log_return_900s,
                sum(log_return_1s) OVER range_1800s AS log_return_1800s,
                sum(log_return_1s) OVER range_3600s AS log_return_3600s,
                stddev_pop(log_return_1s) OVER range_10s AS volatility_10s,
                stddev_pop(log_return_1s) OVER range_30s AS volatility_30s,
                stddev_pop(log_return_1s) OVER range_60s AS volatility_60s,
                stddev_pop(log_return_1s) OVER range_120s AS volatility_120s,
                stddev_pop(log_return_1s) OVER range_300s AS volatility_300s,
                stddev_pop(log_return_1s) OVER range_900s AS volatility_900s,
                stddev_pop(log_return_1s) OVER range_1800s AS volatility_1800s,
                stddev_pop(log_return_1s) OVER range_3600s AS volatility_3600s,
                (max(high_mid) OVER range_60s - min(low_mid) OVER range_60s)
                    * 10000.0 / close_mid AS range_60s_bps,
                (max(high_mid) OVER range_300s - min(low_mid) OVER range_300s)
                    * 10000.0 / close_mid AS range_300s_bps,
                (max(high_mid) OVER range_900s - min(low_mid) OVER range_900s)
                    * 10000.0 / close_mid AS range_900s_bps,
                (max(high_mid) OVER range_1800s - min(low_mid) OVER range_1800s)
                    * 10000.0 / close_mid AS range_1800s_bps,
                (max(high_mid) OVER range_3600s - min(low_mid) OVER range_3600s)
                    * 10000.0 / close_mid AS range_3600s_bps,
                avg(spread_bps) OVER range_60s AS spread_60s_mean,
                avg(spread_bps) OVER range_300s AS spread_300s_mean,
                avg(spread_bps) OVER range_900s AS spread_900s_mean,
                avg(l1_imbalance) OVER range_10s AS imbalance_10s_mean,
                avg(l1_imbalance) OVER range_60s AS imbalance_60s_mean,
                avg(l1_imbalance) OVER range_300s AS imbalance_300s_mean,
                avg(normalized_ofi) OVER range_10s AS ofi_10s_mean,
                avg(normalized_ofi) OVER range_60s AS ofi_60s_mean,
                avg(normalized_ofi) OVER range_300s AS ofi_300s_mean,
                avg(quote_updates) OVER range_60s AS quote_updates_60s_mean,
                avg(quote_updates) OVER range_300s AS quote_updates_300s_mean,
                avg(quote_updates) OVER range_900s AS quote_updates_900s_mean,
                avg(trade_imbalance) OVER range_10s AS trade_imbalance_10s_mean,
                avg(trade_imbalance) OVER range_60s AS trade_imbalance_60s_mean,
                avg(trade_imbalance) OVER range_300s AS trade_imbalance_300s_mean,
                sum(signed_base_flow) OVER range_10s
                    / greatest(sum(base_volume) OVER range_10s, 1e-12) AS signed_flow_10s,
                sum(signed_base_flow) OVER range_60s
                    / greatest(sum(base_volume) OVER range_60s, 1e-12) AS signed_flow_60s,
                sum(signed_base_flow) OVER range_300s
                    / greatest(sum(base_volume) OVER range_300s, 1e-12) AS signed_flow_300s,
                sum(signed_base_flow) OVER range_10s AS signed_base_flow_10s,
                sum(signed_base_flow) OVER range_60s AS signed_base_flow_60s,
                sum(signed_base_flow) OVER range_300s AS signed_base_flow_300s,
                avg(base_volume) OVER range_60s AS base_volume_60s_mean,
                avg(base_volume) OVER range_300s AS base_volume_300s_mean,
                avg(base_volume) OVER range_900s AS base_volume_900s_mean,
                avg(trade_count) OVER range_900s AS trade_count_900s_mean,
                avg(total_l1_depth_quote) OVER range_60s AS l1_depth_60s_mean,
                avg(total_l1_depth_quote) OVER range_300s AS l1_depth_300s_mean,
                avg(event_delay_p99_ms) OVER range_60s AS event_delay_60s_mean,
                abs(sum(log_return_1s) OVER range_60s)
                    / greatest(sum(abs(log_return_1s)) OVER range_60s, 1e-12) AS return_efficiency_60s,
                abs(sum(log_return_1s) OVER range_300s)
                    / greatest(sum(abs(log_return_1s)) OVER range_300s, 1e-12) AS return_efficiency_300s,
                abs(sum(log_return_1s) OVER range_900s)
                    / greatest(sum(abs(log_return_1s)) OVER range_900s, 1e-12) AS return_efficiency_900s,
                abs(sum(log_return_1s) OVER range_3600s)
                    / greatest(sum(abs(log_return_1s)) OVER range_3600s, 1e-12) AS return_efficiency_3600s,
                count(*) OVER range_60s AS observations_60s,
                count(*) OVER range_900s AS observations_900s,
                count(*) OVER range_3600s AS observations_3600s
            FROM stationary
            WINDOW
                range_5s AS (ORDER BY second_ms RANGE BETWEEN 4000 PRECEDING AND CURRENT ROW),
                range_10s AS (ORDER BY second_ms RANGE BETWEEN 9000 PRECEDING AND CURRENT ROW),
                range_15s AS (ORDER BY second_ms RANGE BETWEEN 14000 PRECEDING AND CURRENT ROW),
                range_30s AS (ORDER BY second_ms RANGE BETWEEN 29000 PRECEDING AND CURRENT ROW),
                range_60s AS (ORDER BY second_ms RANGE BETWEEN 59000 PRECEDING AND CURRENT ROW),
                range_120s AS (ORDER BY second_ms RANGE BETWEEN 119000 PRECEDING AND CURRENT ROW),
                 range_300s AS (ORDER BY second_ms RANGE BETWEEN 299000 PRECEDING AND CURRENT ROW),
                 range_900s AS (ORDER BY second_ms RANGE BETWEEN 899000 PRECEDING AND CURRENT ROW),
                 range_1800s AS (ORDER BY second_ms RANGE BETWEEN 1799000 PRECEDING AND CURRENT ROW),
                 range_3600s AS (ORDER BY second_ms RANGE BETWEEN 3599000 PRECEDING AND CURRENT ROW)
        ),
        temporal AS (
            SELECT *,
                lag(second_ms, 60) OVER sequence AS lag_60_second_ms,
                lag(normalized_ofi, 5) OVER sequence AS ofi_lag_5s,
                lag(normalized_ofi, 15) OVER sequence AS ofi_lag_15s,
                lag(normalized_ofi, 30) OVER sequence AS ofi_lag_30s,
                lag(normalized_ofi, 60) OVER sequence AS ofi_lag_60s,
                lag(trade_imbalance, 5) OVER sequence AS trade_imbalance_lag_5s,
                lag(trade_imbalance, 15) OVER sequence AS trade_imbalance_lag_15s,
                lag(trade_imbalance, 30) OVER sequence AS trade_imbalance_lag_30s,
                lag(trade_imbalance, 60) OVER sequence AS trade_imbalance_lag_60s,
                lag(close_l1_imbalance, 5) OVER sequence AS l1_imbalance_lag_5s,
                lag(close_l1_imbalance, 15) OVER sequence AS l1_imbalance_lag_15s,
                lag(close_l1_imbalance, 30) OVER sequence AS l1_imbalance_lag_30s,
                lag(close_l1_imbalance, 60) OVER sequence AS l1_imbalance_lag_60s,
                lag(microprice_offset_bps, 5) OVER sequence AS microprice_lag_5s,
                lag(microprice_offset_bps, 15) OVER sequence AS microprice_lag_15s,
                lag(microprice_offset_bps, 30) OVER sequence AS microprice_lag_30s,
                lag(microprice_offset_bps, 60) OVER sequence AS microprice_lag_60s
            FROM rolling
            WINDOW sequence AS (ORDER BY second_ms)
        ),
        decisions AS (
            SELECT
                *,
                second_ms + 1000 AS decision_time_ms,
                second_ms + 1000 + ? AS entry_arrival_ms,
                second_ms + 1000 + ? + ? * 1000 AS exit_arrival_ms,
                log_return_1s * 10000.0 AS return_1s_bps,
                log_return_5s * 10000.0 AS return_5s_bps,
                log_return_15s * 10000.0 AS return_15s_bps,
                log_return_30s * 10000.0 AS return_30s_bps,
                log_return_60s * 10000.0 AS return_60s_bps,
                log_return_120s * 10000.0 AS return_120s_bps,
                log_return_300s * 10000.0 AS return_300s_bps,
                log_return_900s * 10000.0 AS return_900s_bps,
                log_return_1800s * 10000.0 AS return_1800s_bps,
                log_return_3600s * 10000.0 AS return_3600s_bps,
                volatility_10s * 10000.0 AS realized_volatility_10s_bps,
                volatility_30s * 10000.0 AS realized_volatility_30s_bps,
                volatility_60s * 10000.0 AS realized_volatility_60s_bps,
                volatility_120s * 10000.0 AS realized_volatility_120s_bps,
                volatility_300s * 10000.0 AS realized_volatility_300s_bps,
                volatility_900s * 10000.0 AS realized_volatility_900s_bps,
                volatility_1800s * 10000.0 AS realized_volatility_1800s_bps,
                volatility_3600s * 10000.0 AS realized_volatility_3600s_bps,
                (high_mid - low_mid) * 10000.0 / close_mid AS intrasecond_range_bps,
                spread_bps / greatest(spread_60s_mean, 1e-12) AS spread_vs_60s_mean,
                spread_bps / greatest(spread_300s_mean, 1e-12) AS spread_vs_300s_mean,
                spread_bps / greatest(spread_900s_mean, 1e-12) AS spread_vs_900s_mean,
                ln(1.0 + quote_updates) AS log_quote_updates,
                quote_updates / greatest(quote_updates_60s_mean, 1e-12) AS quote_intensity_vs_60s_mean,
                quote_updates / greatest(quote_updates_300s_mean, 1e-12) AS quote_intensity_vs_300s_mean,
                quote_updates / greatest(quote_updates_900s_mean, 1e-12) AS quote_intensity_vs_900s_mean,
                ln(1.0 + base_volume) AS log_base_volume,
                base_volume / greatest(base_volume_60s_mean, 1e-12) AS volume_vs_60s_mean,
                base_volume / greatest(base_volume_300s_mean, 1e-12) AS volume_vs_300s_mean,
                base_volume / greatest(base_volume_900s_mean, 1e-12) AS volume_vs_900s_mean,
                ln(1.0 + trade_count) AS log_trade_count,
                trade_count / greatest(trade_count_900s_mean, 1e-12) AS trade_intensity_vs_900s_mean,
                (trade_close / close_mid - 1.0) * 10000.0 AS trade_close_vs_mid_bps,
                event_delay_p99_ms / greatest(event_delay_60s_mean, 1e-12) AS event_delay_vs_60s_mean,
                normalized_ofi - ofi_lag_5s AS ofi_delta_5s,
                normalized_ofi - ofi_lag_15s AS ofi_delta_15s,
                normalized_ofi - ofi_lag_30s AS ofi_delta_30s,
                normalized_ofi - ofi_lag_60s AS ofi_delta_60s,
                trade_imbalance - trade_imbalance_lag_5s AS trade_imbalance_delta_5s,
                trade_imbalance - trade_imbalance_lag_15s AS trade_imbalance_delta_15s,
                trade_imbalance - trade_imbalance_lag_30s AS trade_imbalance_delta_30s,
                trade_imbalance - trade_imbalance_lag_60s AS trade_imbalance_delta_60s,
                close_l1_imbalance - l1_imbalance_lag_5s AS l1_imbalance_delta_5s,
                close_l1_imbalance - l1_imbalance_lag_15s AS l1_imbalance_delta_15s,
                close_l1_imbalance - l1_imbalance_lag_30s AS l1_imbalance_delta_30s,
                close_l1_imbalance - l1_imbalance_lag_60s AS l1_imbalance_delta_60s,
                microprice_offset_bps - microprice_lag_5s AS microprice_delta_5s_bps,
                microprice_offset_bps - microprice_lag_15s AS microprice_delta_15s_bps,
                microprice_offset_bps - microprice_lag_30s AS microprice_delta_30s_bps,
                microprice_offset_bps - microprice_lag_60s AS microprice_delta_60s_bps,
                log_return_60s / greatest(volatility_60s * sqrt(60.0), 1e-12)
                    AS return_60s_vol_units,
                log_return_300s / greatest(volatility_300s * sqrt(300.0), 1e-12)
                    AS return_300s_vol_units,
                log_return_900s / greatest(volatility_900s * sqrt(900.0), 1e-12)
                    AS return_900s_vol_units,
                log_return_1800s / greatest(volatility_1800s * sqrt(1800.0), 1e-12)
                    AS return_1800s_vol_units,
                log_return_3600s / greatest(volatility_3600s * sqrt(3600.0), 1e-12)
                    AS return_3600s_vol_units,
                volatility_10s / greatest(volatility_300s, 1e-12) AS volatility_10s_vs_300s,
                volatility_60s / greatest(volatility_900s, 1e-12) AS volatility_60s_vs_900s,
                volatility_300s / greatest(volatility_3600s, 1e-12) AS volatility_300s_vs_3600s,
                volatility_900s / greatest(volatility_3600s, 1e-12) AS volatility_900s_vs_3600s,
                spread_bps / greatest(volatility_10s * 10000.0, 1e-12)
                    AS spread_to_10s_volatility,
                normalized_ofi * trade_imbalance AS ofi_trade_flow_agreement,
                ln(1.0 + quote_updates) - ln(1.0 + trade_count)
                    AS quote_trade_log_intensity_gap,
                CASE WHEN high_mid > low_mid
                     THEN 2.0 * (close_mid - low_mid) / (high_mid - low_mid) - 1.0
                     ELSE 0.0 END AS intrasecond_close_location,
                sin(2.0 * pi() * ((second_ms // 1000) % 86400) / 86400.0) AS utc_day_sin,
                cos(2.0 * pi() * ((second_ms // 1000) % 86400) / 86400.0) AS utc_day_cos,
                sin(2.0 * pi() * ((second_ms // 1000) % 28800) / 28800.0) AS funding_cycle_sin,
                cos(2.0 * pi() * ((second_ms // 1000) % 28800) / 28800.0) AS funding_cycle_cos,
                sin(2.0 * pi() * (((second_ms // 1000) + 259200) % 604800) / 604800.0) AS utc_week_sin,
                cos(2.0 * pi() * (((second_ms // 1000) + 259200) % 604800) / 604800.0) AS utc_week_cos,
                CASE WHEN (((second_ms // 1000) // 86400) + 3) % 7 >= 5
                     THEN 1.0 ELSE 0.0 END AS weekend_flag,
                ln(1.0 + bid_l1_depth_quote) AS log_bid_l1_depth_quote,
                ln(1.0 + ask_l1_depth_quote) AS log_ask_l1_depth_quote,
                total_l1_depth_quote / greatest(l1_depth_60s_mean, 1e-12)
                    AS l1_depth_vs_60s_mean,
                total_l1_depth_quote / greatest(l1_depth_300s_mean, 1e-12)
                    AS l1_depth_vs_300s_mean,
                CASE WHEN signed_base_flow_10s >= 0.0
                     THEN ln(1.0 + signed_base_flow_10s / greatest(close_ask_qty, 1e-12))
                     ELSE -ln(1.0 - signed_base_flow_10s / greatest(close_bid_qty, 1e-12))
                     END AS signed_pressure_to_opposing_depth_10s,
                CASE WHEN signed_base_flow_60s >= 0.0
                     THEN ln(1.0 + signed_base_flow_60s / greatest(close_ask_qty, 1e-12))
                     ELSE -ln(1.0 - signed_base_flow_60s / greatest(close_bid_qty, 1e-12))
                     END AS signed_pressure_to_opposing_depth_60s,
                CASE WHEN signed_base_flow_300s >= 0.0
                     THEN ln(1.0 + signed_base_flow_300s / greatest(close_ask_qty, 1e-12))
                     ELSE -ln(1.0 - signed_base_flow_300s / greatest(close_bid_qty, 1e-12))
                     END AS signed_pressure_to_opposing_depth_300s
            FROM temporal
            WHERE observations_60s >= 55
              AND observations_900s >= 840
              AND observations_3600s >= 3360
              AND lag_60_second_ms = second_ms - 60000
              AND previous_second_ms = second_ms - 1000
              AND log_return_1s IS NOT NULL
        )
        SELECT
            d.decision_time_ms,
            d.return_1s_bps, d.return_5s_bps, d.return_15s_bps,
            d.return_30s_bps, d.return_60s_bps, d.return_120s_bps,
            d.return_300s_bps, d.return_900s_bps,
            d.realized_volatility_10s_bps, d.realized_volatility_30s_bps,
            d.realized_volatility_60s_bps, d.realized_volatility_120s_bps,
            d.realized_volatility_300s_bps, d.realized_volatility_900s_bps,
            d.intrasecond_range_bps, d.range_60s_bps, d.range_300s_bps, d.range_900s_bps,
            d.spread_bps, d.max_spread_bps, d.spread_vs_60s_mean, d.spread_vs_300s_mean,
            d.l1_imbalance, d.close_l1_imbalance,
            d.imbalance_10s_mean, d.imbalance_60s_mean, d.imbalance_300s_mean,
             d.microprice_offset_bps, d.normalized_ofi,
             d.ofi_10s_mean, d.ofi_60s_mean, d.ofi_300s_mean,
            d.ofi_delta_5s, d.ofi_delta_15s, d.ofi_delta_30s, d.ofi_delta_60s,
             d.log_quote_updates, d.quote_intensity_vs_60s_mean, d.quote_intensity_vs_300s_mean,
             d.trade_imbalance, d.trade_imbalance_10s_mean, d.trade_imbalance_60s_mean,
            d.trade_imbalance_300s_mean,
            d.trade_imbalance_delta_5s, d.trade_imbalance_delta_15s,
            d.trade_imbalance_delta_30s, d.trade_imbalance_delta_60s,
            d.signed_flow_10s, d.signed_flow_60s, d.signed_flow_300s,
             d.log_base_volume, d.volume_vs_60s_mean, d.volume_vs_300s_mean, d.log_trade_count,
             d.trade_close_vs_mid_bps, d.event_delay_p50_ms, d.event_delay_p99_ms,
             d.event_delay_vs_60s_mean, d.return_efficiency_60s, d.return_efficiency_300s,
            d.l1_imbalance_delta_5s, d.l1_imbalance_delta_15s,
            d.l1_imbalance_delta_30s, d.l1_imbalance_delta_60s,
            d.microprice_delta_5s_bps, d.microprice_delta_15s_bps,
            d.microprice_delta_30s_bps, d.microprice_delta_60s_bps,
            d.return_60s_vol_units, d.return_300s_vol_units, d.return_900s_vol_units,
            d.volatility_10s_vs_300s, d.volatility_60s_vs_900s,
            d.spread_to_10s_volatility, d.ofi_trade_flow_agreement,
            d.quote_trade_log_intensity_gap, d.intrasecond_close_location,
             d.utc_day_sin, d.utc_day_cos, d.funding_cycle_sin, d.funding_cycle_cos,
            d.return_1800s_bps, d.return_3600s_bps,
            d.realized_volatility_1800s_bps, d.realized_volatility_3600s_bps,
            d.range_1800s_bps, d.range_3600s_bps,
            d.spread_vs_900s_mean, d.quote_intensity_vs_900s_mean,
            d.volume_vs_900s_mean, d.trade_intensity_vs_900s_mean,
            d.return_efficiency_900s, d.return_efficiency_3600s,
            d.return_1800s_vol_units, d.return_3600s_vol_units,
            d.volatility_300s_vs_3600s, d.volatility_900s_vs_3600s,
            d.utc_week_sin, d.utc_week_cos, d.weekend_flag,
            d.log_bid_l1_depth_quote, d.log_ask_l1_depth_quote,
            d.l1_depth_vs_60s_mean, d.l1_depth_vs_300s_mean,
            d.signed_pressure_to_opposing_depth_10s,
            d.signed_pressure_to_opposing_depth_60s,
            d.signed_pressure_to_opposing_depth_300s{depth_projection},
            (entry_quote.close_ask - entry_quote.close_bid) * 10000.0
                / ((entry_quote.close_ask + entry_quote.close_bid) / 2.0) AS entry_spread_bps,
            (exit_quote.close_ask - exit_quote.close_bid) * 10000.0
                / ((exit_quote.close_ask + exit_quote.close_bid) / 2.0) AS exit_spread_bps,
            d.entry_arrival_ms - entry_quote.last_transaction_time_ms AS entry_quote_age_ms,
            d.exit_arrival_ms - exit_quote.last_transaction_time_ms AS exit_quote_age_ms,
            entry_quote.close_bid AS entry_bid_price,
            entry_quote.close_ask AS entry_ask_price,
            exit_quote.close_bid AS fixed_exit_bid_price,
            exit_quote.close_ask AS fixed_exit_ask_price,
            entry_quote.close_bid_qty AS entry_bid_qty,
            entry_quote.close_ask_qty AS entry_ask_qty,
            exit_quote.close_bid_qty AS fixed_exit_bid_qty,
            exit_quote.close_ask_qty AS fixed_exit_ask_qty
        FROM decisions d
        ASOF LEFT JOIN current_book_ticker_100ms entry_quote
          ON d.symbol = entry_quote.symbol
         AND entry_quote.available_time_ms <= d.entry_arrival_ms
        ASOF LEFT JOIN current_book_ticker_100ms exit_quote
          ON d.symbol = exit_quote.symbol
         AND exit_quote.available_time_ms <= d.exit_arrival_ms
        WHERE entry_quote.last_transaction_time_ms IS NOT NULL
          AND exit_quote.last_transaction_time_ms IS NOT NULL
          AND d.entry_arrival_ms - entry_quote.last_transaction_time_ms BETWEEN 0 AND ?
          AND d.exit_arrival_ms - exit_quote.last_transaction_time_ms BETWEEN 0 AND ?
          AND ((d.decision_time_ms // 1000) % ?) = 0
        ORDER BY d.decision_time_ms
    """
    parameters = [
        MICROSTRUCTURE_TRADE_EMBARGO_MS,
        normalized_symbol,
        lower,
        upper,
        latency,
        latency,
        horizon,
        max_age,
        max_age,
        decision_cadence,
    ]
    cursor = warehouse.connect().execute(sql, parameters)
    values: Mapping[str, np.ndarray] = cursor.fetchnumpy()
    decisions = np.asarray(values["decision_time_ms"], dtype=np.int64)
    if decisions.size == 0:
        feature_values = np.empty((0, len(selected_feature_names)), dtype=np.float32)
    else:
        feature_values = np.column_stack(
            [
                np.asarray(values[name], dtype=np.float64)
                for name in selected_feature_names
            ]
        ).astype(np.float32, copy=False)
    entry_bid = np.asarray(values["entry_bid_price"], dtype=np.float64)
    entry_ask = np.asarray(values["entry_ask_price"], dtype=np.float64)
    entry_bid_qty = np.asarray(values["entry_bid_qty"], dtype=np.float64)
    entry_ask_qty = np.asarray(values["entry_ask_qty"], dtype=np.float64)
    exit_bid_qty = np.asarray(values["fixed_exit_bid_qty"], dtype=np.float64)
    exit_ask_qty = np.asarray(values["fixed_exit_ask_qty"], dtype=np.float64)
    fixed_exit_bid = np.asarray(values["fixed_exit_bid_price"], dtype=np.float64)
    fixed_exit_ask = np.asarray(values["fixed_exit_ask_price"], dtype=np.float64)
    long_net_bps, short_net_bps = _net_cross_spread_cash_returns_bps(
        entry_bid,
        entry_ask,
        fixed_exit_bid,
        fixed_exit_ask,
        execution_cost_bps_per_side=fee + additional_slippage,
    )
    long_participation = _linear_l1_participation(
        reference_notional, entry_ask, entry_ask_qty, exit_bid_qty
    )
    short_participation = _linear_l1_participation(
        reference_notional, entry_bid, entry_bid_qty, exit_ask_qty
    )
    dataset = MicrostructureDataset(
        symbol=normalized_symbol,
        feature_version=selected_feature_version,
        feature_names=selected_feature_names,
        horizon_seconds=horizon,
        total_latency_ms=latency,
        taker_fee_bps=fee,
        additional_slippage_bps_per_side=additional_slippage,
        reference_order_notional_quote=reference_notional,
        max_l1_participation=participation_limit,
        max_quote_age_ms=max_age,
        decision_cadence_seconds=decision_cadence,
        target_mode="fixed_horizon",
        stop_loss_bps=None,
        take_profit_bps=None,
        trigger_execution_slippage_bps=None,
        path_resolution_ms=None,
        decision_time_ms=decisions,
        long_exit_time_ms=decisions + latency + horizon * 1000,
        short_exit_time_ms=decisions + latency + horizon * 1000,
        features=feature_values,
        long_net_bps=long_net_bps,
        short_net_bps=short_net_bps,
        entry_spread_bps=np.asarray(values["entry_spread_bps"], dtype=np.float64),
        exit_spread_bps=np.asarray(values["exit_spread_bps"], dtype=np.float64),
        entry_quote_age_ms=np.asarray(values["entry_quote_age_ms"], dtype=np.int64),
        exit_quote_age_ms=np.asarray(values["exit_quote_age_ms"], dtype=np.int64),
        entry_bid_price=entry_bid,
        entry_ask_price=entry_ask,
        fixed_exit_bid_price=fixed_exit_bid,
        fixed_exit_ask_price=fixed_exit_ask,
        entry_bid_qty=entry_bid_qty,
        entry_ask_qty=entry_ask_qty,
        fixed_exit_bid_qty=exit_bid_qty,
        fixed_exit_ask_qty=exit_ask_qty,
        long_l1_participation=long_participation,
        short_l1_participation=short_participation,
        long_liquidity_eligible=long_participation <= participation_limit,
        short_liquidity_eligible=short_participation <= participation_limit,
        source_evidence=source_evidence,
        trade_feature_embargo_ms=MICROSTRUCTURE_TRADE_EMBARGO_MS,
    )
    validate_microstructure_dataset(dataset)
    return dataset


def _has_masked_cells(value: np.ndarray) -> bool:
    return bool(np.ma.isMaskedArray(value) and np.any(np.ma.getmaskarray(value)))


def _dataset_clock_array(values: np.ndarray, field: str) -> np.ndarray:
    if values.dtype.kind not in "iu":
        raise ValueError(f"{field} must contain exact integer clocks")
    if values.dtype.kind == "i":
        if int(values.min(initial=0)) < 0:
            raise ValueError(f"{field} must contain nonnegative clocks")
    elif values.dtype.itemsize >= 8 and int(values.max(initial=0)) > (1 << 63) - 1:
        raise ValueError(f"{field} exceeds signed 64-bit clock range")
    return np.asarray(values, dtype=np.int64)


def _dataset_real_scalar(value: object, field: str) -> float:
    if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(
        value, (bool, np.bool_)
    ):
        raise ValueError(f"{field} must be a finite real numeric value")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite real numeric value") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite real numeric value")
    return number


def validate_microstructure_dataset(dataset: MicrostructureDataset) -> None:
    """Validate the complete causal feature, label, and execution contract.

    Args:
        dataset: Selected aligned feature, side outcome and execution evidence.

    Raises:
        ValueError: Matrix, identity, timing, label or quote evidence
            fails the declared contract.
    """

    if (
        not isinstance(dataset.features, np.ndarray)
        or dataset.features.ndim != 2
        or dataset.features.shape[1] != len(dataset.feature_names)
    ):
        raise ValueError("microstructure feature matrix shape is inconsistent")
    rows = dataset.rows
    arrays = (
        dataset.decision_time_ms,
        dataset.long_exit_time_ms,
        dataset.short_exit_time_ms,
        dataset.long_net_bps,
        dataset.short_net_bps,
        dataset.entry_spread_bps,
        dataset.exit_spread_bps,
        dataset.entry_quote_age_ms,
        dataset.exit_quote_age_ms,
        dataset.entry_bid_price,
        dataset.entry_ask_price,
        dataset.fixed_exit_bid_price,
        dataset.fixed_exit_ask_price,
        dataset.entry_bid_qty,
        dataset.entry_ask_qty,
        dataset.fixed_exit_bid_qty,
        dataset.fixed_exit_ask_qty,
        dataset.long_l1_participation,
        dataset.short_l1_participation,
        dataset.long_liquidity_eligible,
        dataset.short_liquidity_eligible,
    )
    if any(
        not isinstance(value, np.ndarray) or value.ndim != 1 or len(value) != rows
        for value in arrays
    ):
        raise ValueError(
            "microstructure dataset arrays are not one-dimensional and aligned"
        )
    if any(_has_masked_cells(value) for value in (dataset.features, *arrays)):
        raise ValueError("microstructure dataset arrays contain masked evidence")
    decision = _dataset_clock_array(dataset.decision_time_ms, "decision_time_ms")
    long_exit = _dataset_clock_array(dataset.long_exit_time_ms, "long_exit_time_ms")
    short_exit = _dataset_clock_array(dataset.short_exit_time_ms, "short_exit_time_ms")
    if np.any(decision[1:] <= decision[:-1]):
        raise ValueError(
            "microstructure decision timestamps are not strictly increasing"
        )
    latency = nonnegative_native_integer(dataset.total_latency_ms, "total_latency_ms")
    horizon = positive_native_integer(dataset.horizon_seconds, "horizon_seconds")
    resolution = (
        0
        if dataset.path_resolution_ms is None
        else nonnegative_native_integer(
            dataset.path_resolution_ms, "path_resolution_ms"
        )
    )
    window = latency + horizon * 1_000 + resolution
    max_clock = (1 << 63) - 1
    if window > max_clock or (rows and int(decision[-1]) > max_clock - window):
        raise ValueError("microstructure lifecycle window exceeds signed 64-bit range")
    earliest_exit = decision + latency
    latest_exit = decision + window
    if (
        np.any(long_exit < earliest_exit)
        or np.any(short_exit < earliest_exit)
        or np.any(long_exit > latest_exit)
        or np.any(short_exit > latest_exit)
    ):
        raise ValueError(
            "microstructure exit timestamps fall outside the lifecycle window"
        )
    max_quote_age = positive_native_integer(
        dataset.max_quote_age_ms, "max_quote_age_ms"
    )
    for field in ("entry_quote_age_ms", "exit_quote_age_ms"):
        ages = _dataset_clock_array(getattr(dataset, field), field)
        if np.any(ages > max_quote_age):
            raise ValueError(f"{field} exceeds the selected maximum quote age")
    if (
        dataset.long_liquidity_eligible.dtype.kind != "b"
        or dataset.short_liquidity_eligible.dtype.kind != "b"
    ):
        raise ValueError("microstructure dataset liquidity eligibility must be boolean")
    numeric = (
        dataset.features,
        dataset.long_net_bps,
        dataset.short_net_bps,
        dataset.entry_spread_bps,
        dataset.exit_spread_bps,
        dataset.entry_bid_price,
        dataset.entry_ask_price,
        dataset.fixed_exit_bid_price,
        dataset.fixed_exit_ask_price,
        dataset.entry_bid_qty,
        dataset.entry_ask_qty,
        dataset.fixed_exit_bid_qty,
        dataset.fixed_exit_ask_qty,
        dataset.long_l1_participation,
        dataset.short_l1_participation,
    )
    if any(value.dtype.kind not in "fiu" for value in numeric):
        raise ValueError(
            "microstructure dataset numerical arrays must contain real values"
        )
    if any(
        not np.all(np.isfinite(value))
        or (
            value.dtype.kind == "f"
            and value.dtype.itemsize > 8
            and np.any(np.abs(value) > np.finfo(np.float64).max)
        )
        for value in numeric
    ):
        raise ValueError("microstructure dataset contains non-finite values")
    prices = (
        dataset.entry_bid_price,
        dataset.entry_ask_price,
        dataset.fixed_exit_bid_price,
        dataset.fixed_exit_ask_price,
    )
    if any(np.any(value <= 0.0) for value in prices):
        raise ValueError("microstructure execution prices must be positive")
    if np.any(dataset.entry_spread_bps < 0.0) or np.any(dataset.exit_spread_bps < 0.0):
        raise ValueError("microstructure dataset contains crossed execution quotes")
    reference = _dataset_real_scalar(
        dataset.reference_order_notional_quote, "reference_order_notional_quote"
    )
    participation = _dataset_real_scalar(
        dataset.max_l1_participation, "max_l1_participation"
    )
    if min(reference, participation) <= 0.0 or participation > 1.0:
        raise ValueError("microstructure liquidity contract is invalid")
    if (
        positive_native_integer(dataset.decision_cadence_seconds, "decision cadence")
        > 60
    ):
        raise ValueError("microstructure decision cadence is invalid")
    execution_costs = (
        _dataset_real_scalar(dataset.taker_fee_bps, "taker_fee_bps"),
        _dataset_real_scalar(
            dataset.additional_slippage_bps_per_side, "additional_slippage_bps_per_side"
        ),
    )
    if any(value < 0.0 for value in execution_costs):
        raise ValueError("microstructure execution-cost contract is invalid")
    quantities = (
        dataset.entry_bid_qty,
        dataset.entry_ask_qty,
        dataset.fixed_exit_bid_qty,
        dataset.fixed_exit_ask_qty,
    )
    if any(np.any(value <= 0.0) for value in quantities):
        raise ValueError("microstructure execution quantities must be positive")
    if np.any(dataset.long_l1_participation <= 0.0) or np.any(
        dataset.short_l1_participation <= 0.0
    ):
        raise ValueError("microstructure L1 participation must be positive")


@dataclass(frozen=True)
class PathTargetEvidence:
    rows: int
    path_resolution_ms: int
    stop_loss_bps: float
    take_profit_bps: float
    trigger_execution_slippage_bps: float
    long_stop_count: int
    long_take_count: int
    long_horizon_count: int
    long_ambiguous_count: int
    short_stop_count: int
    short_take_count: int
    short_horizon_count: int
    short_ambiguous_count: int
    long_mean_holding_seconds: float
    short_mean_holding_seconds: float


def _linear_l1_participation(
    notional: float,
    entry_price: np.ndarray,
    entry_qty: np.ndarray,
    exit_qty: np.ndarray,
) -> np.ndarray:
    # Preserve ordinary float64 division order. The fallback avoids a
    # nonrepresentable intermediate order quantity when the final
    # participation is representable.
    entry_price = np.asarray(entry_price, dtype=np.float64)
    entry_qty = np.asarray(entry_qty, dtype=np.float64)
    exit_qty = np.asarray(exit_qty, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        order_qty = notional / entry_price
        result = np.maximum(order_qty / entry_qty, order_qty / exit_qty)
        tiny = np.finfo(np.float64).tiny
        unstable = (
            ~np.isfinite(order_qty)
            | (order_qty < tiny)
            | ~np.isfinite(result)
            | (result < tiny)
        )
        if np.any(unstable):
            fraction, exponent = math.frexp(notional)
            price_fraction, price_exponent = np.frexp(entry_price[unstable])
            qty_fraction, qty_exponent = np.frexp(
                np.minimum(entry_qty[unstable], exit_qty[unstable])
            )
            result[unstable] = np.ldexp(
                fraction / (price_fraction * qty_fraction),
                exponent - price_exponent - qty_exponent,
            )
    return result


def _linear_cross_spread_cash_returns_bps(
    entry_bid: np.ndarray,
    entry_ask: np.ndarray,
    exit_bid: np.ndarray,
    exit_ask: np.ndarray,
    *,
    execution_cost_bps_per_side: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    label = "cross-spread cash-return inputs are invalid"
    cost = _dataset_real_scalar(execution_cost_bps_per_side, label)
    quotes = (entry_bid, entry_ask, exit_bid, exit_ask)
    if cost < 0.0 or any(
        not isinstance(values, np.ndarray)
        or values.ndim != 1
        or values.dtype.kind not in "fiu"
        or _has_masked_cells(values)
        for values in quotes
    ):
        raise ValueError(label)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        bid_in, ask_in, bid_out, ask_out = (
            np.asarray(values, dtype=np.float64) for values in quotes
        )
    arrays = (bid_in, ask_in, bid_out, ask_out)
    if (
        any(values.shape != bid_in.shape for values in arrays[1:])
        or any(
            not np.all(np.isfinite(values)) or np.any(values <= 0.0)
            for values in arrays
        )
        or np.any(bid_in > ask_in)
        or np.any(bid_out > ask_out)
    ):
        raise ValueError(label)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        long_ratio = bid_out / ask_in
        short_ratio = ask_out / bid_in
        long_gross = (long_ratio - 1.0) * 10_000.0
        short_gross = (1.0 - short_ratio) * 10_000.0
        long_net = long_gross - cost * (1.0 + long_ratio)
        short_net = short_gross - cost * (1.0 + short_ratio)
    result = (long_gross, short_gross, long_net, short_net)
    if any(not np.all(np.isfinite(values)) for values in result):
        raise ValueError("cross-spread cash-return outputs are not representable")
    return result


def _net_cross_spread_cash_returns_bps(
    entry_bid: np.ndarray,
    entry_ask: np.ndarray,
    exit_bid: np.ndarray,
    exit_ask: np.ndarray,
    *,
    execution_cost_bps_per_side: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return linear-contract cash PnL after actual entry/exit notional costs."""

    _, _, long_net, short_net = _linear_cross_spread_cash_returns_bps(
        entry_bid,
        entry_ask,
        exit_bid,
        exit_ask,
        execution_cost_bps_per_side=execution_cost_bps_per_side,
    )
    return long_net, short_net


@njit(cache=True, parallel=True)
def _first_barrier_outcomes(
    start_indexes: np.ndarray,
    end_indexes: np.ndarray,
    entry_bid: np.ndarray,
    entry_ask: np.ndarray,
    fixed_exit_bid: np.ndarray,
    fixed_exit_ask: np.ndarray,
    min_bid: np.ndarray,
    max_bid: np.ndarray,
    close_bid: np.ndarray,
    min_ask: np.ndarray,
    max_ask: np.ndarray,
    close_ask: np.ndarray,
    stop_fraction: float,
    take_fraction: float,
    slippage_fraction: float,
    execution_cost_bps_per_side: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = len(entry_bid)
    long_targets = np.empty(rows, dtype=np.float64)
    short_targets = np.empty(rows, dtype=np.float64)
    long_outcomes = np.zeros(rows, dtype=np.int8)
    short_outcomes = np.zeros(rows, dtype=np.int8)
    long_exit_indexes = end_indexes - 1
    short_exit_indexes = end_indexes - 1
    for index in prange(rows):
        long_exit = fixed_exit_bid[index]
        short_exit = fixed_exit_ask[index]
        long_stop = entry_ask[index] * (1.0 - stop_fraction)
        long_take = entry_ask[index] * (1.0 + take_fraction)
        short_stop = entry_bid[index] * (1.0 + stop_fraction)
        short_take = entry_bid[index] * (1.0 - take_fraction)
        long_open = True
        short_open = True
        for path_index in range(start_indexes[index], end_indexes[index]):
            if long_open:
                hit_stop = min_bid[path_index] <= long_stop
                hit_take = max_bid[path_index] >= long_take
                if hit_stop:
                    long_exit = min_bid[path_index] * (1.0 - slippage_fraction)
                    long_outcomes[index] = 3 if hit_take else 1
                    long_exit_indexes[index] = path_index
                    long_open = False
                elif hit_take:
                    long_exit = close_bid[path_index] * (1.0 - slippage_fraction)
                    long_outcomes[index] = 2
                    long_exit_indexes[index] = path_index
                    long_open = False
            if short_open:
                hit_stop = max_ask[path_index] >= short_stop
                hit_take = min_ask[path_index] <= short_take
                if hit_stop:
                    short_exit = max_ask[path_index] * (1.0 + slippage_fraction)
                    short_outcomes[index] = 3 if hit_take else 1
                    short_exit_indexes[index] = path_index
                    short_open = False
                elif hit_take:
                    short_exit = close_ask[path_index] * (1.0 + slippage_fraction)
                    short_outcomes[index] = 2
                    short_exit_indexes[index] = path_index
                    short_open = False
            if not long_open and not short_open:
                break
        long_exit_ratio = long_exit / entry_ask[index]
        short_exit_ratio = short_exit / entry_bid[index]
        long_targets[index] = (
            long_exit_ratio - 1.0
        ) * 10000.0 - execution_cost_bps_per_side * (1.0 + long_exit_ratio)
        short_targets[index] = (
            1.0 - short_exit_ratio
        ) * 10000.0 - execution_cost_bps_per_side * (1.0 + short_exit_ratio)
    return (
        long_targets,
        short_targets,
        long_outcomes,
        short_outcomes,
        long_exit_indexes,
        short_exit_indexes,
    )


def _completed_path_index_bounds(
    path_times_ms: np.ndarray,
    entry_arrival_ms: np.ndarray,
    exit_arrival_ms: np.ndarray,
    *,
    resolution_ms: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return path buckets wholly after entry and observable by exit arrival."""

    resolution = int(resolution_ms)
    if resolution <= 0:
        raise ValueError("path resolution must be positive")
    first_complete_start = ((entry_arrival_ms // resolution) + 1) * resolution
    last_complete_start = exit_arrival_ms - resolution
    return (
        np.searchsorted(path_times_ms, first_complete_start, side="left"),
        np.searchsorted(path_times_ms, last_complete_start, side="right"),
    )


def apply_path_aware_lifecycle_targets(
    warehouse: MicrostructureWarehouse,
    dataset: MicrostructureDataset,
    *,
    stop_loss_bps: float,
    take_profit_bps: float,
    trigger_execution_slippage_bps: float,
) -> tuple[MicrostructureDataset, PathTargetEvidence]:
    """Apply adverse-first stop/take triggers with conservative one-second market exits.

    Args:
        warehouse: Selected observation warehouse supplying the price path.
        dataset: Existing aligned fixed-horizon feature and outcome dataset.
        stop_loss_bps: Positive adverse trigger distance in basis points.
        take_profit_bps: Positive favorable trigger distance in basis points.
        trigger_execution_slippage_bps: Nonnegative additional adverse
            execution slippage on triggered exits.

    Returns:
        New path-aware outcome dataset and retained target evidence.

    Raises:
        ValueError: The selected population, trigger assumptions or
            required observed price path fails qualification.
    """

    stop = float(stop_loss_bps)
    take = float(take_profit_bps)
    slippage = float(trigger_execution_slippage_bps)
    if dataset.rows <= 0:
        raise ValueError("path-aware targets require a non-empty dataset")
    if not all(math.isfinite(value) and value > 0.0 for value in (stop, take)):
        raise ValueError(
            "stop_loss_bps and take_profit_bps must be finite and positive"
        )
    if not math.isfinite(slippage) or slippage < 0.0:
        raise ValueError(
            "trigger_execution_slippage_bps must be finite and non-negative"
        )
    first_ms = int(dataset.decision_time_ms[0]) - 2_000
    last_ms = int(dataset.decision_time_ms[-1]) + dataset.horizon_seconds * 1000 + 2_000
    cursor = warehouse.connect().execute(
        """
        SELECT second_ms, min_bid, max_bid, close_bid, min_ask, max_ask, close_ask
        FROM current_book_ticker_path_1s
        WHERE symbol = ? AND second_ms BETWEEN ? AND ?
        ORDER BY second_ms
        """,
        [dataset.symbol, first_ms, last_ms],
    )
    path = cursor.fetchnumpy()
    path_times = np.asarray(path["second_ms"], dtype=np.int64)
    if path_times.size == 0 or np.any(np.diff(path_times) <= 0):
        raise ValueError("path-aware BBO table is missing or not strictly ordered")
    entry_arrival = dataset.decision_time_ms + dataset.total_latency_ms
    exit_arrival = entry_arrival + dataset.horizon_seconds * 1000
    # A path bucket can affect the label only after its full one-second range is
    # observable. Including the bucket containing exit_arrival would look past
    # the requested horizon whenever arrival is not exactly on a second boundary.
    start_indexes, end_indexes = _completed_path_index_bounds(
        path_times,
        entry_arrival,
        exit_arrival,
        resolution_ms=1_000,
    )
    valid = (
        (start_indexes < end_indexes)
        & (start_indexes < len(path_times))
        & (end_indexes > 0)
    )
    if not np.all(valid):
        raise ValueError(
            f"path-aware BBO coverage missing for {int(np.sum(~valid))} decision rows"
        )
    (
        long_targets,
        short_targets,
        long_outcomes,
        short_outcomes,
        long_exit_indexes,
        short_exit_indexes,
    ) = _first_barrier_outcomes(
        start_indexes.astype(np.int64),
        end_indexes.astype(np.int64),
        dataset.entry_bid_price,
        dataset.entry_ask_price,
        dataset.fixed_exit_bid_price,
        dataset.fixed_exit_ask_price,
        np.asarray(path["min_bid"], dtype=np.float64),
        np.asarray(path["max_bid"], dtype=np.float64),
        np.asarray(path["close_bid"], dtype=np.float64),
        np.asarray(path["min_ask"], dtype=np.float64),
        np.asarray(path["max_ask"], dtype=np.float64),
        np.asarray(path["close_ask"], dtype=np.float64),
        stop / 10000.0,
        take / 10000.0,
        slippage / 10000.0,
        dataset.taker_fee_bps + dataset.additional_slippage_bps_per_side,
    )
    long_exit_times = np.where(
        long_outcomes == 0,
        dataset.long_exit_time_ms,
        path_times[long_exit_indexes] + 1_000,
    ).astype(np.int64)
    short_exit_times = np.where(
        short_outcomes == 0,
        dataset.short_exit_time_ms,
        path_times[short_exit_indexes] + 1_000,
    ).astype(np.int64)
    output = replace(
        dataset,
        target_mode="exchange_trigger_market_exit_1s_adverse_first",
        stop_loss_bps=stop,
        take_profit_bps=take,
        trigger_execution_slippage_bps=slippage,
        path_resolution_ms=1_000,
        long_exit_time_ms=long_exit_times,
        short_exit_time_ms=short_exit_times,
        long_net_bps=long_targets,
        short_net_bps=short_targets,
    )
    validate_microstructure_dataset(output)

    def count(values: np.ndarray, code: int) -> int:
        return int(np.sum(values == code))

    evidence = PathTargetEvidence(
        rows=dataset.rows,
        path_resolution_ms=1_000,
        stop_loss_bps=stop,
        take_profit_bps=take,
        trigger_execution_slippage_bps=slippage,
        long_stop_count=count(long_outcomes, 1) + count(long_outcomes, 3),
        long_take_count=count(long_outcomes, 2),
        long_horizon_count=count(long_outcomes, 0),
        long_ambiguous_count=count(long_outcomes, 3),
        short_stop_count=count(short_outcomes, 1) + count(short_outcomes, 3),
        short_take_count=count(short_outcomes, 2),
        short_horizon_count=count(short_outcomes, 0),
        short_ambiguous_count=count(short_outcomes, 3),
        long_mean_holding_seconds=float(
            np.mean(long_exit_times - dataset.decision_time_ms) / 1000.0
        ),
        short_mean_holding_seconds=float(
            np.mean(short_exit_times - dataset.decision_time_ms) / 1000.0
        ),
    )
    return output, evidence


__all__ = [
    "AGGREGATE_DEPTH_FEATURE_NAMES",
    "AGGREGATE_DEPTH_FEATURE_VERSION",
    "AGGREGATE_DEPTH_MAX_AGE_MS",
    "MICROSTRUCTURE_FEATURE_NAMES",
    "MICROSTRUCTURE_TRADE_EMBARGO_MS",
    "MICROSTRUCTURE_FEATURE_VERSION",
    "MicrostructureDataset",
    "VerifiedMicrostructureSource",
    "PathTargetEvidence",
    "apply_path_aware_lifecycle_targets",
    "build_executable_microstructure_dataset",
    "microstructure_feature_names",
    "microstructure_feature_source_contract",
    "validate_microstructure_dataset",
    "verify_executable_microstructure_source",
]
