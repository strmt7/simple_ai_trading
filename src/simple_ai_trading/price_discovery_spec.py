"""Exact, return-independent implementation contract for Round 72."""

from __future__ import annotations

from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Sequence
from .json_contract import _is_native_sha256, decode_strict_json
from .json_contract import canonical_json_sha256 as _canonical_sha256
from .json_contract import canonical_json_text


ROUND72_IMPLEMENTATION_SCHEMA = "round-072-price-discovery-implementation-v3"
ROUND72_IMPLEMENTATION_V1_SHA256 = (
    "17428ce4109f7ffc827ea8b9aa545bc16a5aebb2bd05466de0ca93d540891fbd"
)
ROUND72_IMPLEMENTATION_V2_SHA256 = (
    "ebb30e8bebc00054d09d6046dd418ea9a0511bff6aebe863b8858f89de0930d3"
)
WINDOWS_SECONDS = (1, 5, 15, 30, 60, 300, 900)
HORIZONS_SECONDS = (30, 60, 300)
ENTRY_DELAYS_SECONDS = (2, 5)
PRIMARY_ENTRY_DELAY_SECONDS = 2
STRESS_ENTRY_DELAY_SECONDS = 5
ANCHOR_SPACING_SECONDS = 30
ANCHOR_SECOND_OFFSET = 29
MAXIMUM_FEATURE_WINDOW_SECONDS = 900
FEATURE_BURN_IN_SECONDS = 1_800
FEATURE_LAYERS = ("perpetual_only", "spot_perpetual", "cross_asset")
_ROUND72_SEED = 20260722
PRIMARY_LOSS_METRICS = {
    "binary_direction": ("log_loss", "brier_score"),
    "continuous_return_bps": ("mean_squared_error", "mean_absolute_error"),
}
MARKET_WINDOW_METRICS = (
    "log_return_bps",
    "path_variation_bps",
    "realized_volatility_bps",
    "log_range_bps",
    "signed_quote_flow",
    "log1p_quote_volume",
    "aggregate_orders_per_second",
    "log1p_mean_aggregate_quote",
    "log1p_maximum_aggregate_quote",
    "aggregate_quote_hhi",
    "log1p_constituent_per_aggregate",
    "zero_flow_fraction",
)
MARKET_CHANGE_METRICS = (
    "realized_volatility_bps",
    "signed_quote_flow",
    "log1p_quote_volume",
    "aggregate_orders_per_second",
)
PAIR_WINDOW_METRICS = (
    "basis_change_bps",
    "spot_minus_perpetual_return_bps",
    "signed_flow_product",
    "absolute_signed_flow_difference",
    "log_relative_quote_volume",
    "log_relative_aggregate_rate",
)
SPOT_FLOW_LAGS_SECONDS = (1, 5, 15, 30)
CROSS_ASSET_WINDOW_METRICS = (
    "perpetual_return_mean_bps",
    "perpetual_return_dispersion_bps",
    "perpetual_return_directional_agreement",
    "perpetual_signed_flow_mean",
    "perpetual_signed_flow_dispersion",
    "leader_perpetual_return_bps",
    "leader_perpetual_signed_flow",
)
CLOCK_FEATURE_NAMES = (
    "utc_day_phase_sine",
    "utc_day_phase_cosine",
    "utc_weekday_phase_sine",
    "utc_weekday_phase_cosine",
    "utc_minute_phase_sine",
    "utc_minute_phase_cosine",
    "utc_five_minute_phase_sine",
    "utc_five_minute_phase_cosine",
    "utc_fifteen_minute_phase_sine",
    "utc_fifteen_minute_phase_cosine",
)


def _canonical_json(value: object) -> str:
    """Serialize canonical JSON evidence.

    Args:
        value: Finite JSON-serializable evidence.

    Returns:
        Compact canonical ASCII JSON text.
    """
    return canonical_json_text(value)


def _require_sha256(value: str, label: str) -> str:
    """Admit an exact native lowercase implementation evidence digest.

    Args:
        value: Registered SHA-256 hexadecimal digest.
        label: Diagnostic field name.

    Returns:
        Original lowercase digest without normalization.

    Raises:
        ValueError: The digest does not meet the native fingerprint contract.
    """
    if not _is_native_sha256(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _canonical_utc(value: str) -> str:
    """Normalize an explicit native timezone-aware freeze timestamp.

    Args:
        value: Native ISO timestamp carrying its original timezone offset.

    Returns:
        Canonical UTC ISO timestamp.

    Raises:
        ValueError: Timestamp or timezone is missing or unrepresentable.
    """
    if type(value) is not str:
        raise ValueError("frozen_at_utc must be a native timestamp string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("frozen_at_utc is invalid") from exc
    if parsed.tzinfo is None:
        raise ValueError("frozen_at_utc must include a timezone")
    try:
        return parsed.astimezone(UTC).isoformat()
    except (ValueError, OverflowError) as exc:
        raise ValueError("frozen_at_utc is outside the UTC calendar") from exc


def market_feature_names(market: str) -> tuple[str, ...]:
    """Construct the registered feature names for one market input stream.

    Args:
        market: Spot or perpetual market prefix.

    Returns:
        Ordered tuple of trade-age and fixed-window market descriptor names.

    Raises:
        ValueError: The market prefix is unsupported.
    """

    if type(market) is not str:
        raise ValueError("market feature prefix must be a native string")
    prefix = market.strip().lower()
    if prefix not in {"spot", "perpetual"}:
        raise ValueError("market feature prefix must be spot or perpetual")
    names = [f"{prefix}_last_trade_age_log1p"]
    for window in WINDOWS_SECONDS:
        names.extend(
            f"{prefix}_{metric}_{window}s" for metric in MARKET_WINDOW_METRICS
        )
        names.extend(
            f"{prefix}_{metric}_change_{window}s"
            for metric in MARKET_CHANGE_METRICS
        )
    return tuple(names)


def pair_feature_names() -> tuple[str, ...]:
    """Construct the fixed spot/perpetual paired-feature identity.

    Returns:
        Ordered tuple of basis, window and lagged flow descriptors.
    """

    names = ["perpetual_minus_spot_basis_bps"]
    for window in WINDOWS_SECONDS:
        names.extend(f"{metric}_{window}s" for metric in PAIR_WINDOW_METRICS)
    for lag in SPOT_FLOW_LAGS_SECONDS:
        names.extend(
            (
                f"spot_lagged_flow_perpetual_flow_product_{lag}s",
                f"spot_lagged_flow_minus_perpetual_flow_{lag}s",
            )
        )
    return tuple(names)


def cross_asset_feature_names() -> tuple[str, ...]:
    """Construct the fixed cross-asset context feature identity.

    Returns:
        Ordered tuple of registered cross-asset metric and window names.
    """

    return tuple(
        f"cross_asset_{metric}_{window}s"
        for window in WINDOWS_SECONDS
        for metric in CROSS_ASSET_WINDOW_METRICS
    )


def layer_feature_names(layer: str) -> tuple[str, ...]:
    """Construct the exact nested feature names for a registered layer.

    Args:
        layer: Perpetual-only, spot/perpetual or cross-asset layer identifier.

    Returns:
        Ordered feature-name tuple for the requested layer.

    Raises:
        ValueError: The layer identifier is unsupported.
        RuntimeError: The registered names are not unique.
    """

    if type(layer) is not str:
        raise ValueError("Round 72 feature layer must be a native string")
    value = layer.strip().lower()
    if value not in FEATURE_LAYERS:
        raise ValueError(f"unknown Round 72 feature layer: {layer}")
    return _registered_layer_feature_names(value)


@cache
def _registered_layer_feature_names(value: str) -> tuple[str, ...]:
    """Reuse each immutable ordered registered feature-name tuple.

    Args:
        value: Admitted canonical registered layer identifier.

    Returns:
        Shared immutable tuple of exact feature-name identities.
    """
    names = (*market_feature_names("perpetual"), *CLOCK_FEATURE_NAMES)
    if value in {"spot_perpetual", "cross_asset"}:
        names = (*names, *market_feature_names("spot"), *pair_feature_names())
    if value == "cross_asset":
        names = (*names, *cross_asset_feature_names())
    if len(names) != len(set(names)):
        raise RuntimeError("Round 72 feature names are not unique")
    return tuple(names)


def _rolling_folds() -> list[dict[str, object]]:
    # Month positions are frozen against the 2020-10..2026-03 development panel.
    months = []
    year, month = 2020, 10
    while (year, month) <= (2026, 3):
        months.append(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            year += 1
            month = 1
    folds = []
    for index in range(6):
        training_end = 24 + index * 6
        tuning_end = training_end + 6
        test_end = tuning_end + 6
        folds.append(
            {
                "fold": index + 1,
                "training_months": [months[0], months[training_end - 1]],
                "training_month_count": training_end,
                "tuning_months": [months[training_end], months[tuning_end - 1]],
                "test_months": [months[tuning_end], months[test_end - 1]],
            }
        )
    if folds[-1]["test_months"][-1] != "2026-03":
        raise RuntimeError("Round 72 rolling fold construction drifted")
    return folds


def _registered_model_parameters() -> dict[str, object]:
    """Return a fresh exact copy of the frozen native training parameters.

    Returns:
        Registered LightGBM model parameters and seed, without device selection.
    """
    return {
        "boosting": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 500,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 1.0,
        "lambda_l2": 1.0,
        "max_bin": 63,
        "maximum_boosting_iterations": 256,
        "early_stopping_rounds": 30,
        "huber_alpha": 0.9,
        "seed": _ROUND72_SEED,
        "class_weight": None,
    }


def build_round72_implementation_spec(
    *,
    design_sha256: str,
    inventory_sha256: str,
    inventory_file_sha256: str,
    frozen_at_utc: str,
) -> dict[str, object]:
    """Build the complete implementation freeze without reading prices or returns.

    Args:
        design_sha256: Source research design identity.
        inventory_sha256: Canonical historical inventory identity.
        inventory_file_sha256: Exact retained inventory file identity.
        frozen_at_utc: Timezone-aware ISO timestamp of the implementation freeze.

    Returns:
        Complete deterministic implementation contract and canonical SHA-256 identity,
        without trading, execution, profitability or leverage authority.

    Raises:
        ValueError: Digest or freeze timestamp is invalid.
    """

    perpetual_names = layer_feature_names("perpetual_only")
    paired_names = layer_feature_names("spot_perpetual")
    cross_names = layer_feature_names("cross_asset")
    without_hash: dict[str, object] = {
        "schema_version": ROUND72_IMPLEMENTATION_SCHEMA,
        "round": 72,
        "frozen_at_utc": _canonical_utc(frozen_at_utc),
        "amendment": {
            "predecessor_implementation_sha256": ROUND72_IMPLEMENTATION_V2_SHA256,
            "original_implementation_sha256": ROUND72_IMPLEMENTATION_V1_SHA256,
            "reason": "final pre-result clarification of metric definitions, tied scores, undefined day metrics, and exact gate inequalities",
            "round72_price_or_return_result_available_before_amendment": False,
            "round72_model_result_available_before_amendment": False,
            "data_feature_target_split_or_model_parameter_changed": False,
        },
        "design_sha256": _require_sha256(design_sha256, "design_sha256"),
        "inventory_sha256": _require_sha256(inventory_sha256, "inventory_sha256"),
        "inventory_file_sha256": _require_sha256(
            inventory_file_sha256, "inventory_file_sha256"
        ),
        "freeze_evidence": {
            "price_or_return_values_read_to_choose_formulas": False,
            "model_result_available_at_freeze": False,
            "single_smallest_archive_schema_smoke_preceded_this_freeze": True,
            "schema_smoke_used_for_feature_or_parameter_selection": False,
            "post_result_changes_permitted": False,
        },
        "anchor_contract": {
            "calendar": "UTC",
            "market_session_semantics": "Binance spot and USD-M perpetual markets are continuous; a UTC day is only a sampling and resampling block, never a formal market close",
            "listed_product_session_semantics": "ETF and listed-futures sessions are separate timestamped external context and are excluded from Round 72 features",
            "anchor_spacing_seconds": ANCHOR_SPACING_SECONDS,
            "anchor_second_offset_within_spacing": ANCHOR_SECOND_OFFSET,
            "anchor_rule": "second_ms modulo 30000 equals 29000; available_time_ms is second_ms plus 1000",
            "maximum_window_seconds": MAXIMUM_FEATURE_WINDOW_SECONDS,
            "burn_in_seconds": FEATURE_BURN_IN_SECONDS,
            "window_rule": "current window includes anchor and preceding w-1 seconds; comparison window is the immediately preceding disjoint w seconds",
            "day_boundary_windows_permitted": False,
            "target_symbol_spot_age_maximum_seconds": 2,
            "target_symbol_perpetual_age_maximum_seconds": 2,
            "peer_age_gate_for_optional_cross_asset_features": False,
        },
        "feature_contract": {
            "windows_seconds": list(WINDOWS_SECONDS),
            "market_window_metrics": list(MARKET_WINDOW_METRICS),
            "market_change_metrics": list(MARKET_CHANGE_METRICS),
            "pair_window_metrics": list(PAIR_WINDOW_METRICS),
            "spot_flow_lags_seconds": list(SPOT_FLOW_LAGS_SECONDS),
            "cross_asset_window_metrics": list(CROSS_ASSET_WINDOW_METRICS),
            "clock_features": list(CLOCK_FEATURE_NAMES),
            "formulas": {
                "log_return_bps": "10000*log(close_t/close_t_minus_w)",
                "path_variation_bps": "10000*sum(abs(one_second_log_return)) over the window",
                "realized_volatility_bps": "10000*sqrt(sum(one_second_log_return_squared)) over the window",
                "log_range_bps": "10000*log(max(high)/min(low)) over the window",
                "signed_quote_flow": "sum(aggressive_buy_quote-aggressive_sell_quote)/sum(quote_volume), zero when denominator is zero",
                "log1p_quote_volume": "log1p(sum(quote_volume))",
                "aggregate_orders_per_second": "sum(aggregate_count)/window_seconds",
                "log1p_mean_aggregate_quote": "log1p(sum(quote_volume)/sum(aggregate_count)), zero when denominator is zero",
                "log1p_maximum_aggregate_quote": "log1p(max(maximum_aggregate_quote))",
                "aggregate_quote_hhi": "sum(squared_aggregate_quote_sum)/sum(quote_volume)^2, zero when denominator is zero",
                "log1p_constituent_per_aggregate": "log1p(sum(constituent_trade_count)/sum(aggregate_count)), zero when denominator is zero",
                "zero_flow_fraction": "mean(aggregate_count==0)",
                "change": "current metric minus the same metric over the immediately preceding disjoint window",
                "basis_bps": "10000*log(perpetual_close/spot_close)",
                "basis_change_bps": "basis_t minus basis_t_minus_w",
                "signed_flow_product": "spot_signed_quote_flow*perpetual_signed_quote_flow for the same window",
                "absolute_signed_flow_difference": "abs(spot_signed_quote_flow-perpetual_signed_quote_flow)",
                "log_relative_quote_volume": "spot_log1p_quote_volume-perpetual_log1p_quote_volume",
                "log_relative_aggregate_rate": "log1p(spot aggregate rate)-log1p(perpetual aggregate rate)",
                "leader_definition": "BTC for ETH and SOL; equal-weight ETH/SOL mean for BTC",
            },
            "layer_feature_counts": {
                "perpetual_only": len(perpetual_names),
                "spot_perpetual": len(paired_names),
                "cross_asset": len(cross_names),
            },
            "layer_feature_names_sha256": {
                "perpetual_only": _canonical_sha256(perpetual_names),
                "spot_perpetual": _canonical_sha256(paired_names),
                "cross_asset": _canonical_sha256(cross_names),
            },
            "nonfinite_policy": "exclude the anchor before any role assignment and report by symbol and month",
            "normalization": "none for LightGBM",
        },
        "target_contract": {
            "horizons_seconds": list(HORIZONS_SECONDS),
            "entry_delays_seconds": list(ENTRY_DELAYS_SECONDS),
            "primary_entry_delay_seconds": PRIMARY_ENTRY_DELAY_SECONDS,
            "stress_entry_delay_seconds": STRESS_ENTRY_DELAY_SECONDS,
            "entry_index": "anchor_index plus entry_delay_seconds",
            "exit_index": "anchor_index plus entry_delay_seconds plus horizon_seconds",
            "transaction_vwap": "quote_volume/base_volume in the exact second",
            "eligibility": "both entry and exit perpetual seconds must contain at least one aggregate trade and positive base volume",
            "continuous_bps": "10000*log(exit_vwap/entry_vwap)",
            "binary_label": "one only when continuous_bps is strictly positive; exact zero belongs to class zero",
            "primary_models_are_not_refit_for_stress_delay": True,
            "profit_or_executable_fill_target": False,
        },
        "split_contract": {
            "development_months": ["2020-10", "2026-03"],
            "terminal_holdout_months_never_read": ["2026-04", "2026-05", "2026-06"],
            "folds": _rolling_folds(),
            "purge": "every training or tuning label exit must precede the first anchor available time of the following role",
            "symbol_pooling": False,
            "horizon_pooling": False,
        },
        "model_contract": {
            "feature_layers": list(FEATURE_LAYERS),
            "optional_cross_asset_layer_runs_only_after_primary_spot_perpetual_gate_passes": True,
            "heads": ["binary_direction", "continuous_return_bps"],
            "parameters": _registered_model_parameters(),
            "binary_objective": "binary",
            "binary_early_stopping_metric": "binary_logloss",
            "continuous_objective": "huber",
            "continuous_early_stopping_metric": "l2",
            "backend": "capability-tested LightGBM OpenCL/CUDA when selected; deterministic CPU reference otherwise",
            "gpu_opencl_double_precision": True,
            "gpu_acceleration_required_when_operator_explicitly_selects_an_accelerator": True,
            "model_reload_max_absolute_prediction_difference": 1e-12,
        },
        "calibration_contract": {
            "binary": "temperature-only scaling of clipped logits on tuning rows",
            "temperature_bounds": [0.25, 4.0],
            "temperature_optimizer": "bounded scalar minimization with xatol 1e-6",
            "continuous": "nonnegative slope through the origin on tuning rows",
            "continuous_slope_bounds": [0.0, 4.0],
            "retain_only_when_primary_tuning_loss_improves_by_more_than": 1e-12,
            "probability_clip": [1e-6, 0.999999],
            "classification_metric_threshold": 0.5,
            "threshold_has_trading_authority": False,
        },
        "evaluation_contract": {
            "primary_loss_metrics": {
                head: list(metrics) for head, metrics in PRIMARY_LOSS_METRICS.items()
            },
            "metric_definitions": {
                "binary_threshold": "predict positive when calibrated probability is greater than or equal to 0.5",
                "log_loss": "unweighted mean binary negative log likelihood after clipping probabilities to [1e-6,1-1e-6]",
                "brier_score": "unweighted mean squared probability error",
                "accuracy": "unweighted fraction of exact thresholded labels",
                "balanced_accuracy": "unweighted mean of positive recall and negative recall; undefined within a UTC day missing either class",
                "MCC": "standard confusion-matrix Matthews coefficient; pooled zero denominator returns zero, while a UTC-day zero denominator is undefined",
                "ROC_AUC": "Mann-Whitney probability using average ranks for tied scores; undefined when either class is absent",
                "precision_recall_AUC": "average precision with equal-score rows consumed as one tied group; undefined when positives are absent",
                "expected_calibration_error": "ten equal-width probability bins on [0,1], rightmost bin including one, weighted by row count",
                "mean_squared_error": "unweighted mean squared target-minus-prediction error",
                "mean_absolute_error": "unweighted mean absolute target-minus-prediction error",
                "Spearman": "Pearson correlation of average tie ranks; undefined for a constant target or prediction within a UTC day",
                "sign_accuracy": "unweighted equality of numpy sign values; exact zero is its own sign",
            },
            "fdr_family_cardinality": 36,
            "fdr_family_order": "symbol BTC ETH SOL, then horizon 30 60 300, then head binary continuous, then each head's listed primary loss order",
            "permutation_draws": 10_000,
            "bootstrap_draws": 10_000,
            "permutation_unit": "UTC day",
            "permutation_statistic": "row-weighted mean paired loss difference with one random sign per UTC day",
            "bootstrap_unit": "UTC day",
            "bootstrap_estimand": "unweighted mean of finite per-day balanced accuracy, MCC, or Spearman values",
            "bootstrap_lower_quantile": 0.025,
            "fdr_family": "all spot_perpetual primary loss comparisons across three symbols, three horizons, two heads, and each declared primary loss metric",
            "fdr_method": "Benjamini-Hochberg",
            "loss_aggregation": "concatenate the six chronological out-of-sample test blocks and compute row-weighted losses",
            "fold_score_rule": "for binary log loss and Brier separately, spot_perpetual must beat that fold's training-prevalence baseline in at least four of six test folds",
            "prevalence_baseline": "positive-label fraction in that fold's primary training role, clipped to the probability bounds; the same value is reused for the five-second stress target",
            "continuous_controls": {
                "primary_gate": "zero return",
                "diagnostic": "that fold's mean primary training return",
            },
            "accuracy_rule": "pooled out-of-sample threshold-0.5 accuracy must strictly exceed pooled majority-class accuracy",
            "day_metric_rule": "compute each metric independently within each UTC day, discard only mathematically undefined day metrics, and take the unweighted mean across finite days",
            "bootstrap_rule": "sample the finite UTC-day metric values independently with replacement for 10000 draws and use the empirical 0.025 quantile of draw means",
            "bootstrap_quantile_method": "linear",
            "minimum_finite_days_per_bootstrap_metric": 10,
            "stress_rule": "reuse each fitted and calibrated spot_perpetual primary model without refit; on stress-valid test rows, pooled log loss and Brier must each be strictly below the fold-specific primary-training-prevalence baseline",
            "seed_derivation": "LightGBM always uses 20260722; resampling uses 20260722 plus the zero-based canonical family index",
            "paired_permutation_p_value": "(one plus draws whose signed challenger-minus-baseline mean loss is less than or equal to the observed mean loss difference) divided by (draws plus one)",
            "primary_gate_logic": {
                "binary": "for every symbol-horizon: both pooled prevalence-relative loss improvements are at least 0.002, each loss improves in at least four folds, pooled accuracy strictly exceeds pooled majority accuracy, and day-bootstrap lower bounds strictly exceed 0.5 balanced accuracy and 0 MCC",
                "continuous": "for every symbol-horizon: pooled MSE skill versus zero is at least 0.001 and the day-bootstrap Spearman lower bound strictly exceeds zero",
                "feature_increment": "all 36 spot_perpetual-versus-perpetual_only loss comparisons have relative improvement at least 0.001 and Benjamini-Hochberg q at most 0.05",
                "stress": "for every symbol-horizon, both pooled five-second-delay binary loss skills versus the fold-specific primary training prevalence are strictly positive",
                "inequality_policy": "strict only where this object says strictly; otherwise boundary equality passes",
            },
            "maximum_q_value": 0.05,
            "minimum_relative_improvement_spot_perpetual_vs_perpetual_only": 0.001,
            "minimum_binary_relative_improvement_vs_prevalence": 0.002,
            "minimum_continuous_mse_skill_vs_zero": 0.001,
            "minimum_positive_proper_score_folds": 4,
            "binary_day_block_lower_bounds": {"balanced_accuracy": 0.5, "MCC": 0.0},
            "continuous_day_block_lower_bound": {"Spearman": 0.0},
            "raw_accuracy_must_exceed_majority_prevalence": True,
            "stress_delay_binary_skill_vs_prevalence_must_be_positive": [
                "log_loss",
                "brier_score",
            ],
            "all_symbols_horizons_and_declared_primary_metrics_must_pass": True,
        },
        "resource_contract": {
            "feature_dtype": "float32",
            "target_and_metric_dtype": "float64",
            "raw_aggregate_trades_retained": False,
            "feature_cache_persisted_to_disk": False,
            "maximum_expected_in_memory_feature_bytes": 1_250_000_000,
            "LightGBM_histogram_pool_size_mb": 512,
        },
        "stopping_rule": {
            "primary_fail": "reject Round 72 without terminal holdout, PnL optimization, leverage, or larger model",
            "primary_pass": "open the three frozen terminal months with unchanged code and artifacts",
            "new_subsecond_hypothesis": "the June 2026 sub-second paper is materially new evidence and requires a separately numbered preregistration; it cannot rescue Round 72 post hoc",
        },
        "profitability_claim": False,
        "execution_or_fill_claim": False,
        "trading_authority": False,
        "leverage_authority": False,
    }
    return {
        **without_hash,
        "implementation_sha256": _canonical_sha256(without_hash),
    }


def load_round72_implementation(path: str | Path) -> dict[str, object]:
    """Load the exact reproducible implementation artifact and reject drift.

    Args:
        path: Path of the frozen Round 72 implementation JSON.

    Returns:
        Validated implementation mapping identical to the deterministic generator.

    Raises:
        ValueError: JSON, required fields or exact reconstructed identity differs.
        OSError: The implementation file cannot be read.
    """

    value = decode_strict_json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Round 72 implementation artifact is not an object")
    try:
        expected = build_round72_implementation_spec(
            design_sha256=value["design_sha256"],
            inventory_sha256=value["inventory_sha256"],
            inventory_file_sha256=value["inventory_file_sha256"],
            frozen_at_utc=value["frozen_at_utc"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Round 72 implementation artifact fields are invalid") from exc
    if canonical_json_text(value) != canonical_json_text(expected):
        raise ValueError("Round 72 implementation artifact differs from its generator")
    return value


def validate_layer_prefixes(
    feature_names: Sequence[str],
) -> tuple[int, int, int]:
    """Return immutable nested layer widths after exact-name validation.

    Args:
        feature_names: Full ordered cross-asset layer feature names.

    Returns:
        Widths of the perpetual-only, spot/perpetual and cross-asset layers.

    Raises:
        ValueError: The ordered feature names differ.
        RuntimeError: The registered layer widths are not strictly nested.
    """

    if (
        not isinstance(feature_names, Sequence)
        or isinstance(feature_names, (str, bytes))
        or any(type(value) is not str for value in feature_names)
    ):
        raise ValueError("Round 72 feature names must be native strings")
    names = tuple(feature_names)
    expected = layer_feature_names("cross_asset")
    if names != expected:
        raise ValueError("Round 72 feature names differ from the implementation freeze")
    widths = tuple(len(layer_feature_names(layer)) for layer in FEATURE_LAYERS)
    if not widths[0] < widths[1] < widths[2]:
        raise RuntimeError("Round 72 feature layers are not strictly nested")
    return widths


__all__ = [
    "ANCHOR_SECOND_OFFSET",
    "ANCHOR_SPACING_SECONDS",
    "CLOCK_FEATURE_NAMES",
    "CROSS_ASSET_WINDOW_METRICS",
    "ENTRY_DELAYS_SECONDS",
    "FEATURE_BURN_IN_SECONDS",
    "FEATURE_LAYERS",
    "HORIZONS_SECONDS",
    "MARKET_CHANGE_METRICS",
    "MARKET_WINDOW_METRICS",
    "PAIR_WINDOW_METRICS",
    "PRIMARY_ENTRY_DELAY_SECONDS",
    "PRIMARY_LOSS_METRICS",
    "ROUND72_IMPLEMENTATION_SCHEMA",
    "ROUND72_IMPLEMENTATION_V1_SHA256",
    "ROUND72_IMPLEMENTATION_V2_SHA256",
    "SPOT_FLOW_LAGS_SECONDS",
    "STRESS_ENTRY_DELAY_SECONDS",
    "WINDOWS_SECONDS",
    "build_round72_implementation_spec",
    "cross_asset_feature_names",
    "layer_feature_names",
    "load_round72_implementation",
    "market_feature_names",
    "pair_feature_names",
    "validate_layer_prefixes",
]
