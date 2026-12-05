"""Purged gross-return forecasting for the long-history tape/depth dataset."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
import hashlib
import math
from pathlib import Path
from typing import Callable, Mapping

import lightgbm as lgb
from lightgbm.basic import LightGBMError
import numpy as np

from .array_contract import (
    _exact_float64_vector,
    _stable_average_ranks,
    _finite_native_float64_number,
    _millisecond_vector,
    _ordered_millisecond_clock,
    _write_canonical_little_endian_array,
)
from .json_contract import _is_native_sha256, canonical_json_text, decode_strict_json
from .lightgbm_backend import (
    SUPPORTED_LIGHTGBM_BACKEND_KINDS,
    _MAXIMUM_LIGHTGBM_INT,
    _MINIMUM_LIGHTGBM_INT,
    lightgbm_backend_parameters,
)
from .microstructure_model import (
    _apply_platt_scaling,
    _auc,
    _fit_platt_scaling,
)
from .storage import write_json_atomic
from .tape_depth_features import (
    TAPE_DEPTH_FEATURE_NAMES,
    TAPE_DEPTH_FEATURE_VERSION,
    TAPE_DEPTH_TARGET_MODE,
    TapeDepthForecastDataset,
    tape_depth_dataset_fingerprint,
)


TAPE_DEPTH_MODEL_SCHEMA_VERSION = "tape-depth-gross-forecast-v8"
_RISK_LEVELS = frozenset({"conservative", "regular", "aggressive"})
_MODEL_PROFILES = frozenset({"regularized", "balanced", "expressive"})
_FEATURE_SETS = frozenset({"core", "tape_derived", "cross_asset", "full"})
_DERIVED_PREFIXES = (
    "vwap_deviation_bps_",
    "price_efficiency_",
    "trade_observation_rate_",
    "quote_volume_rate_acceleration_",
    "trade_rate_acceleration_",
    "flow_price_alignment_",
)
_DEPTH_PREFIXES = ("depth_", "log_depth_", "log_bid_depth_", "log_ask_depth_")
_CROSS_ASSET_PREFIXES = (
    "cross_asset_",
    "peer_",
    "relative_return_vs_",
    "btc_anchor_",
)
_RISK_SIGNAL_POLICY_SPECS = {
    "conservative": (0.95, 0.95, 0.75),
    "regular": (0.90, 0.90, 0.90),
    "aggressive": (0.80, 0.80, 0.98),
}


@dataclass(frozen=True)
class TapeDepthSplitEvidence:
    train_rows: int
    tuning_rows: int
    calibration_rows: int
    evaluation_rows: int
    train_end_ms: int
    tuning_start_ms: int
    tuning_end_ms: int
    calibration_start_ms: int
    calibration_end_ms: int
    evaluation_start_ms: int
    purge_ms: int
    purged_rows: int


@dataclass(frozen=True)
class TapeDepthForecastMetrics:
    rows: int
    direction_auc: float
    direction_brier: float
    prevalence_brier: float
    direction_accuracy: float
    majority_accuracy: float
    mean_absolute_error_bps: float
    zero_baseline_mae_bps: float
    root_mean_squared_error_bps: float
    zero_baseline_rmse_bps: float
    pearson_information_coefficient: float
    spearman_information_coefficient: float
    interval_80_coverage: float
    interval_crossing_rate: float
    calibration_threshold_rows: int
    calibration_threshold_long_rows: int
    calibration_threshold_short_rows: int
    calibration_threshold_selection_rate: float
    calibration_threshold_signed_gross_bps: float
    calibration_threshold_mean_signed_gross_bps: float
    calibration_threshold_positive_rate: float


@dataclass(frozen=True)
class TapeDepthSignalPolicy:
    risk_level: str
    magnitude_quantile: float
    direction_confidence_quantile: float
    minimum_direction_probability: float
    interval_width_quantile: float
    signal_threshold_bps: float
    maximum_interval_width_bps: float
    direction_baseline_probability: float

    def __post_init__(self) -> None:
        _validate_signal_policy(self)


@dataclass(frozen=True)
class TapeDepthModelArtifact:
    schema_version: str
    model_family: str
    status: str
    rejection_reasons: tuple[str, ...]
    trading_authority: bool
    execution_claim: bool
    symbol: str
    risk_level: str
    model_profile: str
    feature_set: str
    feature_version: str
    feature_names: tuple[str, ...]
    model_feature_names: tuple[str, ...]
    target_mode: str
    horizon_seconds: int
    total_latency_ms: int
    decision_cadence_seconds: int
    maximum_depth_age_ms: int
    backend_kind: str
    backend_device: str
    lightgbm_version: str
    seed: int
    split: TapeDepthSplitEvidence
    best_iterations: Mapping[str, int]
    training_weight_scale_bps: float
    probability_calibration: tuple[float, float]
    signal_policy: TapeDepthSignalPolicy
    evaluation_metrics: TapeDepthForecastMetrics
    model_strings: Mapping[str, str]
    dataset_fingerprint: str
    dataset_summary: Mapping[str, object]
    trained_at: str

    def asdict(self) -> dict[str, object]:
        """Serialize the research-only forecast artifact and retained training evidence.

        Returns:
            JSON-compatible model, split, calibration, metric, source and backend
            fields.
        """
        payload = asdict(self)
        payload["rejection_reasons"] = list(self.rejection_reasons)
        payload["feature_names"] = list(self.feature_names)
        payload["model_feature_names"] = list(self.model_feature_names)
        return payload

    @property
    def signal_threshold_bps(self) -> float:
        """Expose the fitted magnitude threshold from the retained signal policy.

        Returns:
            Calibrated nonnegative forecast magnitude threshold in basis points.
        """
        return self.signal_policy.signal_threshold_bps

@dataclass(frozen=True)
class TapeDepthPredictionBatch:
    decision_time_ms: np.ndarray
    target_entry_time_ms: np.ndarray
    target_exit_time_ms: np.ndarray
    actual_gross_return_bps: np.ndarray
    direction_probability: np.ndarray
    mean_prediction_bps: np.ndarray
    lower_prediction_bps: np.ndarray
    upper_prediction_bps: np.ndarray
    signal_policy: TapeDepthSignalPolicy

    @property
    def rows(self) -> int:
        """Count retained decision timestamps in the evaluation batch.

        Returns:
            Number of evaluation rows.
        """
        return int(len(self.decision_time_ms))

    def metrics(self) -> TapeDepthForecastMetrics:
        """Compute predictive diagnostics for the fixed evaluation batch and signal policy.

        Returns:
            Forecast and calibration-threshold diagnostics in basis points and
            dimensionless rates.

        Raises:
            ValueError: The evaluation vectors are empty, nonfinite, misaligned
                or cannot be represented exactly as float64.
        """
        return _evaluation_metrics(
            targets=self.actual_gross_return_bps,
            direction_probability=self.direction_probability,
            mean_prediction=self.mean_prediction_bps,
            lower_prediction=self.lower_prediction_bps,
            upper_prediction=self.upper_prediction_bps,
            signal_policy=self.signal_policy,
            expected_rows=self.rows,
        )

    @property
    def signal_threshold_bps(self) -> float:
        """Expose the frozen calibrated signal magnitude threshold.

        Returns:
            Signal threshold in basis points.
        """
        return self.signal_policy.signal_threshold_bps

    def action_sides(self) -> np.ndarray:
        """Derive forecast-side labels using the retained magnitude, probability and interval gates.

        Returns:
            Int8 vector containing long (1), short (-1) and neutral (0) research
            decisions, without execution authority.

        Raises:
            ValueError: Forecast vectors or the decision row population are invalid.
        """
        long_mask, short_mask = _signal_action_masks(
            direction_probability=self.direction_probability,
            mean_prediction=self.mean_prediction_bps,
            lower_prediction=self.lower_prediction_bps,
            upper_prediction=self.upper_prediction_bps,
            signal_policy=self.signal_policy,
        )
        if long_mask.shape != (self.rows,):
            raise ValueError("tape/depth action arrays are invalid")
        sides = np.zeros(self.rows, dtype=np.int8)
        sides[long_mask] = 1
        sides[short_mask] = -1
        return sides

    def fingerprint(self) -> str:
        """Bind exact ordered evaluation clocks, forecasts, observed values and signal policy.

        Returns:
            Lowercase SHA-256 digest of canonical named little-endian arrays and
            policy bytes.

        Raises:
            ValueError: The signal policy cannot be serialized as finite canonical
                JSON.
        """
        digest = hashlib.sha256()
        arrays = (
            ("decision_time_ms", self.decision_time_ms, "<i8"),
            ("target_entry_time_ms", self.target_entry_time_ms, "<i8"),
            ("target_exit_time_ms", self.target_exit_time_ms, "<i8"),
            ("actual_gross_return_bps", self.actual_gross_return_bps, "<f8"),
            ("direction_probability", self.direction_probability, "<f8"),
            ("mean_prediction_bps", self.mean_prediction_bps, "<f8"),
            ("lower_prediction_bps", self.lower_prediction_bps, "<f8"),
            ("upper_prediction_bps", self.upper_prediction_bps, "<f8"),
        )
        for name, values, dtype in arrays:
            _write_canonical_little_endian_array(
                digest, values, label=name, dtype=dtype
            )
        policy = canonical_json_text(asdict(self.signal_policy)).encode("ascii")
        digest.update(b"signal_policy\x00" + policy)
        return digest.hexdigest()


def _model_parameters(model_profile: str, train_rows: int) -> dict[str, object]:
    if model_profile == "regularized":
        leaves, depth, min_leaf, l2 = 31, 6, 256, 0.10
    elif model_profile == "balanced":
        leaves, depth, min_leaf, l2 = 47, 7, 160, 0.05
    else:
        leaves, depth, min_leaf, l2 = 63, 8, 96, 0.025
    return {
        "learning_rate": 0.025,
        "num_leaves": leaves,
        "max_depth": depth,
        "min_data_in_leaf": max(32, min(min_leaf, train_rows // 100)),
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l1": 0.01,
        "lambda_l2": l2,
        "max_bin": 127,
    }


def _selected_feature_names(feature_set: str) -> tuple[str, ...]:
    if feature_set == "full":
        return TAPE_DEPTH_FEATURE_NAMES
    names = tuple(
        name
        for name in TAPE_DEPTH_FEATURE_NAMES
        if not name.startswith(_DEPTH_PREFIXES)
    )
    if feature_set == "cross_asset":
        return names
    names = tuple(
        name for name in names if not name.startswith(_CROSS_ASSET_PREFIXES)
    )
    if feature_set == "core":
        names = tuple(
            name for name in names if not name.startswith(_DERIVED_PREFIXES)
        )
    return names


def _purged_segments(
    dataset: TapeDepthForecastDataset,
    *,
    minimum_segment_rows: int,
    split_boundaries_ms: tuple[int, int, int] | None = None,
) -> tuple[dict[str, np.ndarray], TapeDepthSplitEvidence]:
    rows = dataset.rows
    if type(minimum_segment_rows) is not int:
        raise ValueError("minimum_segment_rows must be a native integer")
    minimum = minimum_segment_rows
    if minimum < 128:
        raise ValueError("minimum_segment_rows must be at least 128")
    if rows < minimum * 4 + 16:
        raise ValueError("tape/depth dataset is too small for four purged segments")
    times = _ordered_millisecond_clock(dataset.decision_time_ms, "tape/depth")
    if split_boundaries_ms is None:
        boundaries = (int(rows * 0.60), int(rows * 0.75), int(rows * 0.85))
    else:
        if (
            type(split_boundaries_ms) is not tuple
            or len(split_boundaries_ms) != 3
            or any(type(value) is not int for value in split_boundaries_ms)
        ):
            raise ValueError(
                "tape/depth split boundaries must be three native millisecond integers"
            )
        requested = split_boundaries_ms
        if not requested[0] < requested[1] < requested[2]:
            raise ValueError("tape/depth split boundaries must increase")
        boundaries = tuple(
            int(np.searchsorted(times, value, side="left")) for value in requested
        )
        if any(
            index <= 0
            or index >= rows
            or int(times[index]) != requested[position]
            for position, index in enumerate(boundaries)
        ):
            raise ValueError("tape/depth split boundaries are absent from the dataset")
    train_raw = np.arange(0, boundaries[0], dtype=np.int64)
    tuning_raw = np.arange(boundaries[0], boundaries[1], dtype=np.int64)
    calibration_raw = np.arange(boundaries[1], boundaries[2], dtype=np.int64)
    evaluation = np.arange(boundaries[2], rows, dtype=np.int64)
    exits = _millisecond_vector(
        dataset.target_exit_time_ms, "tape/depth label exit clocks are invalid"
    )
    if exits.shape != times.shape or np.any(exits <= times):
        raise ValueError("tape/depth label exit clocks are invalid")

    def purge_before(indexes: np.ndarray, next_start: int) -> np.ndarray:
        return indexes[exits[indexes] < times[next_start]]

    train = purge_before(train_raw, int(tuning_raw[0]))
    tuning = purge_before(tuning_raw, int(calibration_raw[0]))
    calibration = purge_before(calibration_raw, int(evaluation[0]))
    segments = {
        "train": train,
        "tuning": tuning,
        "calibration": calibration,
        "evaluation": evaluation,
    }
    if any(len(indexes) < minimum for indexes in segments.values()):
        raise ValueError("purging left a tape/depth segment below its minimum")
    target_spans = exits - times
    if np.any(target_spans <= 0) or np.any(target_spans != target_spans[0]):
        raise ValueError("tape/depth target spans are inconsistent")
    purge_ms = int(target_spans[0])
    evidence = TapeDepthSplitEvidence(
        train_rows=len(train),
        tuning_rows=len(tuning),
        calibration_rows=len(calibration),
        evaluation_rows=len(evaluation),
        train_end_ms=int(times[train[-1]]),
        tuning_start_ms=int(times[tuning[0]]),
        tuning_end_ms=int(times[tuning[-1]]),
        calibration_start_ms=int(times[calibration[0]]),
        calibration_end_ms=int(times[calibration[-1]]),
        evaluation_start_ms=int(times[evaluation[0]]),
        purge_ms=purge_ms,
        purged_rows=(
            len(train_raw) - len(train)
            + len(tuning_raw) - len(tuning)
            + len(calibration_raw) - len(calibration)
        ),
    )
    return segments, evidence


def _weight_scale(targets: np.ndarray) -> float:
    values = np.abs(np.asarray(targets, dtype=np.float64))
    if len(values) < 1 or not np.all(np.isfinite(values)):
        raise ValueError("tape/depth weight calibration targets are invalid")
    return max(1.0, float(np.quantile(values, 0.90)))


def _weights(targets: np.ndarray, *, scale_bps: float | None = None) -> np.ndarray:
    values = np.abs(np.asarray(targets, dtype=np.float64))
    scale = _weight_scale(values) if scale_bps is None else float(scale_bps)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("tape/depth weight scale must be positive and finite")
    return (1.0 + np.clip(values / scale, 0.0, 3.0)).astype(np.float32)


def _train_with_early_stopping(
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_tuning: np.ndarray,
    y_tuning: np.ndarray,
    parameters: Mapping[str, object],
    objective: str,
    metric: str,
    alpha: float | None = None,
    train_weights: np.ndarray | None = None,
    tuning_weights: np.ndarray | None = None,
) -> int:
    config = dict(parameters)
    config.update({"objective": objective, "metric": metric})
    if alpha is not None:
        config["alpha"] = float(alpha)
    train = lgb.Dataset(
        x_train,
        label=y_train,
        weight=_weights(y_train) if train_weights is None else train_weights,
        free_raw_data=False,
    )
    tuning = lgb.Dataset(
        x_tuning,
        label=y_tuning,
        weight=_weights(y_tuning) if tuning_weights is None else tuning_weights,
        reference=train,
        free_raw_data=False,
    )
    model = lgb.train(
        config,
        train,
        num_boost_round=1_200,
        valid_sets=[tuning],
        valid_names=["tuning"],
        callbacks=[lgb.early_stopping(75, verbose=False), lgb.log_evaluation(0)],
    )
    return max(1, int(model.best_iteration or model.current_iteration()))


def _train_fixed(
    *,
    features: np.ndarray,
    targets: np.ndarray,
    parameters: Mapping[str, object],
    objective: str,
    metric: str,
    iterations: int,
    alpha: float | None = None,
    sample_weights: np.ndarray | None = None,
) -> lgb.Booster:
    config = dict(parameters)
    config.update({"objective": objective, "metric": metric})
    if alpha is not None:
        config["alpha"] = float(alpha)
    return lgb.train(
        config,
        lgb.Dataset(
            features,
            label=targets,
            weight=_weights(targets) if sample_weights is None else sample_weights,
            free_raw_data=False,
        ),
        num_boost_round=int(iterations),
        callbacks=[lgb.log_evaluation(0)],
    )


def _rank(values: np.ndarray) -> np.ndarray:
    """Return stable zero-based average tie ranks.

    Args:
        values: One-dimensional numerical array to rank.

    Returns:
        Float64 ranks in original input order.
    """
    return _stable_average_ranks(np.asarray(values, dtype=np.float64))


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    first = np.asarray(left, dtype=np.float64)
    second = np.asarray(right, dtype=np.float64)
    if len(first) < 2 or np.std(first) <= 0.0 or np.std(second) <= 0.0:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def _validate_signal_policy(policy: TapeDepthSignalPolicy) -> None:
    if type(policy) is not TapeDepthSignalPolicy or type(policy.risk_level) is not str:
        raise ValueError("tape/depth signal policy is invalid")
    if not all(
        _finite_native_float64_number(value)
        for value in (
            policy.magnitude_quantile,
            policy.direction_confidence_quantile,
            policy.minimum_direction_probability,
            policy.interval_width_quantile,
            policy.signal_threshold_bps,
            policy.maximum_interval_width_bps,
            policy.direction_baseline_probability,
        )
    ):
        raise ValueError("tape/depth signal policy is invalid")
    expected = _RISK_SIGNAL_POLICY_SPECS.get(policy.risk_level)
    if expected is None:
        raise ValueError("tape/depth signal policy risk level is unsupported")
    magnitude_quantile, confidence_quantile, width_quantile = expected
    if (
        not math.isclose(policy.magnitude_quantile, magnitude_quantile)
        or not math.isclose(
            policy.direction_confidence_quantile,
            confidence_quantile,
        )
        or not math.isclose(policy.interval_width_quantile, width_quantile)
        or not 0.5 <= policy.minimum_direction_probability <= 1.0
        or policy.signal_threshold_bps < 0.0
        or policy.maximum_interval_width_bps < 0.0
        or not 0.0 <= policy.direction_baseline_probability <= 1.0
    ):
        raise ValueError("tape/depth signal policy is invalid")


def _admit_prediction_vectors(
    direction_probability: np.ndarray,
    mean_prediction: np.ndarray,
    lower_prediction: np.ndarray,
    upper_prediction: np.ndarray,
    *,
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Admit exact aligned finite probability and forecast vectors.

    Args:
        direction_probability: Positive-return probabilities in [0, 1].
        mean_prediction: Mean gross-return predictions in basis points.
        lower_prediction: Lower quantile predictions in basis points.
        upper_prediction: Upper quantile predictions in basis points.
        label: Caller-supplied validation error message.

    Returns:
        Four aligned float64 vectors in the supplied order.

    Raises:
        ValueError: A vector, probability, or row population is invalid.
    """
    probabilities, predicted, lower, upper = (
        _exact_float64_vector(value, label)
        for value in (
            direction_probability,
            mean_prediction,
            lower_prediction,
            upper_prediction,
        )
    )
    if any(
        values.shape != predicted.shape for values in (probabilities, lower, upper)
    ) or np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError(label)
    return probabilities, predicted, lower, upper


def _calibrated_signal_policy(
    *,
    risk_level: str,
    calibration_targets: np.ndarray,
    direction_probability: np.ndarray,
    mean_prediction: np.ndarray,
    lower_prediction: np.ndarray,
    upper_prediction: np.ndarray,
) -> TapeDepthSignalPolicy:
    if type(risk_level) is not str or risk_level not in _RISK_SIGNAL_POLICY_SPECS:
        raise ValueError("tape/depth signal calibration risk level is unsupported")
    magnitude_quantile, confidence_quantile, width_quantile = (
        _RISK_SIGNAL_POLICY_SPECS[risk_level]
    )
    label = "tape/depth signal calibration arrays are invalid"
    targets = _exact_float64_vector(calibration_targets, label)
    probabilities, predicted, lower, upper = _admit_prediction_vectors(
        direction_probability,
        mean_prediction,
        lower_prediction,
        upper_prediction,
        label=label,
    )
    if not targets.size or targets.shape != predicted.shape:
        raise ValueError(label)
    interval_width = np.maximum(lower, upper) - np.minimum(lower, upper)
    minimum_direction_probability = 0.5 + float(
        np.quantile(np.abs(probabilities - 0.5), confidence_quantile)
    )
    policy = TapeDepthSignalPolicy(
        risk_level=risk_level,
        magnitude_quantile=magnitude_quantile,
        direction_confidence_quantile=confidence_quantile,
        minimum_direction_probability=minimum_direction_probability,
        interval_width_quantile=width_quantile,
        signal_threshold_bps=float(
            np.quantile(np.abs(predicted), magnitude_quantile)
        ),
        maximum_interval_width_bps=float(
            np.quantile(interval_width, width_quantile)
        ),
        direction_baseline_probability=float(np.mean(targets > 0.0)),
    )
    _validate_signal_policy(policy)
    return policy


def _evaluation_metrics(
    *,
    targets: np.ndarray,
    direction_probability: np.ndarray,
    mean_prediction: np.ndarray,
    lower_prediction: np.ndarray,
    upper_prediction: np.ndarray,
    signal_policy: TapeDepthSignalPolicy,
    expected_rows: int | None = None,
) -> TapeDepthForecastMetrics:
    _validate_signal_policy(signal_policy)
    label = "tape/depth evaluation arrays are invalid"
    actual = _exact_float64_vector(targets, label)
    probabilities, predicted, lower_raw, upper_raw = _admit_prediction_vectors(
        direction_probability,
        mean_prediction,
        lower_prediction,
        upper_prediction,
        label=label,
    )
    if (
        not actual.size
        or actual.shape != predicted.shape
        or (expected_rows is not None and actual.size != expected_rows)
    ):
        raise ValueError(label)
    labels = (actual > 0.0).astype(np.float64)
    baseline_probability = signal_policy.direction_baseline_probability
    lower = np.minimum(lower_raw, upper_raw)
    upper = np.maximum(lower_raw, upper_raw)
    crossing = float(np.mean(lower_raw > upper_raw))
    long_mask, short_mask = _action_masks_from_ordered_bounds(
        probabilities, predicted, lower, upper, signal_policy
    )
    selected_mask = long_mask | short_mask
    selected = np.flatnonzero(selected_mask)
    signed = np.where(long_mask[selected], actual[selected], -actual[selected])
    errors = predicted - actual
    metrics = TapeDepthForecastMetrics(
        rows=len(actual),
        direction_auc=_auc(labels.astype(np.int8), probabilities),
        direction_brier=float(np.mean((probabilities - labels) ** 2)),
        prevalence_brier=float(
            np.mean((baseline_probability - labels) ** 2)
        ),
        direction_accuracy=float(np.mean((probabilities >= 0.5) == (labels > 0.5))),
        majority_accuracy=float(
            np.mean(
                (baseline_probability >= 0.5)
                == (labels > 0.5)
            )
        ),
        mean_absolute_error_bps=float(np.mean(np.abs(errors))),
        zero_baseline_mae_bps=float(np.mean(np.abs(actual))),
        root_mean_squared_error_bps=float(np.sqrt(np.mean(errors**2))),
        zero_baseline_rmse_bps=float(np.sqrt(np.mean(actual**2))),
        pearson_information_coefficient=_correlation(predicted, actual),
        spearman_information_coefficient=_correlation(_rank(predicted), _rank(actual)),
        interval_80_coverage=float(np.mean((actual >= lower) & (actual <= upper))),
        interval_crossing_rate=crossing,
        calibration_threshold_rows=len(selected),
        calibration_threshold_long_rows=int(np.count_nonzero(long_mask)),
        calibration_threshold_short_rows=int(np.count_nonzero(short_mask)),
        calibration_threshold_selection_rate=(
            float(len(selected) / len(actual)) if len(actual) else 0.0
        ),
        calibration_threshold_signed_gross_bps=(
            float(np.sum(signed)) if len(signed) else 0.0
        ),
        calibration_threshold_mean_signed_gross_bps=(
            float(np.mean(signed)) if len(signed) else 0.0
        ),
        calibration_threshold_positive_rate=(
            float(np.mean(signed > 0.0)) if len(signed) else 0.0
        ),
    )
    if not all(
        _finite_native_float64_number(getattr(metrics, field.name))
        for field in fields(metrics)
    ):
        raise ValueError("tape/depth evaluation metrics are non-finite")
    return metrics


def _signal_action_masks(
    *,
    direction_probability: np.ndarray,
    mean_prediction: np.ndarray,
    lower_prediction: np.ndarray,
    upper_prediction: np.ndarray,
    signal_policy: TapeDepthSignalPolicy,
) -> tuple[np.ndarray, np.ndarray]:
    _validate_signal_policy(signal_policy)
    probabilities, predicted, lower_raw, upper_raw = _admit_prediction_vectors(
        direction_probability,
        mean_prediction,
        lower_prediction,
        upper_prediction,
        label="tape/depth action arrays are invalid",
    )
    return _action_masks_from_ordered_bounds(
        probabilities,
        predicted,
        np.minimum(lower_raw, upper_raw),
        np.maximum(lower_raw, upper_raw),
        signal_policy,
    )


def _action_masks_from_ordered_bounds(
    probabilities: np.ndarray,
    predicted: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    signal_policy: TapeDepthSignalPolicy,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the retained policy once to already admitted ordered bounds.

    Args:
        probabilities: Aligned finite positive-return probability vector.
        predicted: Aligned finite gross-return forecasts in basis points.
        lower: Ordered lower bound in basis points.
        upper: Ordered upper bound in basis points.
        signal_policy: Previously validated fixed calibration policy.

    Returns:
        Boolean long and short research signal masks in input row order.
    """
    uncertainty_gate = (
        upper - lower <= signal_policy.maximum_interval_width_bps
    )
    long_mask = (
        (predicted >= signal_policy.signal_threshold_bps)
        & (predicted > 0.0)
        & (probabilities >= signal_policy.minimum_direction_probability)
        & uncertainty_gate
    )
    short_mask = (
        (predicted <= -signal_policy.signal_threshold_bps)
        & (predicted < 0.0)
        & (
            probabilities
            <= 1.0 - signal_policy.minimum_direction_probability
        )
        & uncertainty_gate
    )
    return long_mask, short_mask


def _admit_tape_model_profiles(
    risk_level: str, model_profile: str, feature_set: str
) -> tuple[str, str, str]:
    """Admit and normalize registered native tape/depth forecast profiles.

    Args:
        risk_level: Registered signal calibration risk level.
        model_profile: Registered boosting model profile.
        feature_set: Registered feature ablation.

    Returns:
        Normalized risk, model profile and feature-set identifiers.

    Raises:
        ValueError: A supplied profile is not a registered native string.
    """
    if any(
        type(value) is not str for value in (risk_level, model_profile, feature_set)
    ):
        raise ValueError("tape/depth training profiles must be native strings")
    risk = risk_level.strip().lower()
    if risk not in _RISK_LEVELS:
        raise ValueError("risk_level must be conservative, regular, or aggressive")
    profile = model_profile.strip().lower()
    if profile not in _MODEL_PROFILES:
        raise ValueError("model_profile must be regularized, balanced, or expressive")
    features = feature_set.strip().lower()
    if features not in _FEATURE_SETS:
        raise ValueError("feature_set must be core, tape_derived, cross_asset, or full")
    return risk, profile, features


def train_tape_depth_forecaster(
    dataset: TapeDepthForecastDataset,
    *,
    risk_level: str = "conservative",
    model_profile: str = "regularized",
    feature_set: str = "full",
    compute_backend: str = "auto",
    seed: int = 20260710,
    minimum_segment_rows: int = 2_000,
    split_boundaries_ms: tuple[int, int, int] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> TapeDepthModelArtifact:
    """Train a research-only forecaster that cannot authorize execution.

    Args:
        dataset: Verified tape/depth feature and delayed gross-return target
            dataset.
        risk_level: Registered conservative, regular or aggressive signal
            calibration profile.
        model_profile: Registered regularized, balanced or expressive boosting
            profile.
        feature_set: Registered core, tape-derived, cross-asset or full feature
            subset.
        compute_backend: Requested supported LightGBM backend identifier.
        seed: Deterministic base training seed.
        minimum_segment_rows: Required minimum number of admitted rows in each
            chronological segment.
        split_boundaries_ms: Optional tuning, calibration and evaluation start
            times in Unix milliseconds.
        progress: Optional callback receiving stage, completed steps and total
            steps.

    Returns:
        Research candidate or rejected artifact with fitted models, frozen
        signal policy and held-forward metrics.

    Raises:
        ValueError: Source, registered profile, feature schema, chronological
            roles or model evidence differs.
    """

    risk, profile, selected_feature_set = _admit_tape_model_profiles(
        risk_level, model_profile, feature_set
    )
    if (
        type(seed) is not int
        or not _MINIMUM_LIGHTGBM_INT <= seed <= _MAXIMUM_LIGHTGBM_INT - 3
    ):
        raise ValueError(
            "tape/depth training seed must be a native signed 32-bit seed with derived seed space"
        )
    if (
        dataset.feature_version != TAPE_DEPTH_FEATURE_VERSION
        or dataset.feature_names != TAPE_DEPTH_FEATURE_NAMES
        or dataset.target_mode != TAPE_DEPTH_TARGET_MODE
    ):
        raise ValueError("tape/depth dataset contract is unsupported")
    if dataset.source_evidence.get("verified") is not True:
        raise ValueError("tape/depth source evidence is not verified")
    segments, split = _purged_segments(
        dataset,
        minimum_segment_rows=minimum_segment_rows,
        split_boundaries_ms=split_boundaries_ms,
    )
    model_feature_names = _selected_feature_names(selected_feature_set)
    model_feature_indexes = [
        dataset.feature_names.index(name) for name in model_feature_names
    ]
    x = np.asarray(dataset.features[:, model_feature_indexes], dtype=np.float32)
    exact_target = np.asarray(dataset.gross_return_bps, dtype=np.float64)
    target = exact_target.astype(np.float32)
    labels = (target > 0.0).astype(np.float32)
    backend, backend_kind, backend_device = lightgbm_backend_parameters(
        compute_backend,
        seed,
        reproducible=True,
    )
    parameters = {**backend, **_model_parameters(profile, len(segments["train"]))}
    train = segments["train"]
    tuning = segments["tuning"]
    calibration = segments["calibration"]
    evaluation = segments["evaluation"]
    specifications = {
        "direction": (labels, "binary", "binary_logloss", None),
        "mean": (target, "huber", "l1", 0.90),
        "lower": (target, "quantile", "quantile", 0.10),
        "upper": (target, "quantile", "quantile", 0.90),
    }
    best_iterations: dict[str, int] = {}
    models: dict[str, lgb.Booster] = {}
    final_fit = np.concatenate((train, tuning))
    training_weight_scale_bps = _weight_scale(exact_target[train])
    economic_weights = _weights(
        exact_target,
        scale_bps=training_weight_scale_bps,
    )
    total_steps = len(specifications) * 2 + 2
    completed = 0
    for name, (values, objective, metric, alpha) in specifications.items():
        if progress:
            progress(f"tune-{name}", completed, total_steps)
        rounds = _train_with_early_stopping(
            x_train=x[train],
            y_train=values[train],
            x_tuning=x[tuning],
            y_tuning=values[tuning],
            parameters=parameters,
            objective=objective,
            metric=metric,
            alpha=alpha,
            train_weights=economic_weights[train],
            tuning_weights=economic_weights[tuning],
        )
        best_iterations[name] = rounds
        completed += 1
        if progress:
            progress(f"refit-{name}", completed, total_steps)
        models[name] = _train_fixed(
            features=x[final_fit],
            targets=values[final_fit],
            parameters=parameters,
            objective=objective,
            metric=metric,
            iterations=rounds,
            alpha=alpha,
            sample_weights=economic_weights[final_fit],
        )
        completed += 1
    model_strings = {
        name: model.model_to_string(num_iteration=best_iterations[name])
        for name, model in models.items()
    }
    try:
        canonical_models = {
            name: lgb.Booster(model_str=model_string)
            for name, model_string in model_strings.items()
        }
    except LightGBMError as exc:
        raise ValueError("serialized tape/depth model could not be reloaded") from exc
    if progress:
        progress("calibrate-direction", completed, total_steps)
    raw_calibration = np.asarray(
        canonical_models["direction"].predict(x[calibration]),
        dtype=np.float64,
    )
    probability_calibration = _fit_platt_scaling(
        raw_calibration,
        labels[calibration],
    )
    calibrated_calibration_probability = _apply_platt_scaling(
        raw_calibration,
        probability_calibration,
    )
    calibration_predictions = {
        name: np.asarray(
            canonical_models[name].predict(x[calibration]),
            dtype=np.float64,
        )
        for name in ("mean", "lower", "upper")
    }
    if not all(
        np.all(np.isfinite(values))
        for values in calibration_predictions.values()
    ):
        raise ValueError("tape/depth forecaster emitted non-finite calibration values")
    signal_policy = _calibrated_signal_policy(
        risk_level=risk,
        calibration_targets=exact_target[calibration],
        direction_probability=calibrated_calibration_probability,
        mean_prediction=calibration_predictions["mean"],
        lower_prediction=calibration_predictions["lower"],
        upper_prediction=calibration_predictions["upper"],
    )
    completed += 1
    if progress:
        progress("evaluate", completed, total_steps)
    probability = _apply_platt_scaling(
        np.asarray(canonical_models["direction"].predict(x[evaluation]), dtype=np.float64),
        probability_calibration,
    )
    mean_prediction = np.asarray(
        canonical_models["mean"].predict(x[evaluation]), dtype=np.float64
    )
    lower_prediction = np.asarray(
        canonical_models["lower"].predict(x[evaluation]), dtype=np.float64
    )
    upper_prediction = np.asarray(
        canonical_models["upper"].predict(x[evaluation]), dtype=np.float64
    )
    if not all(
        np.all(np.isfinite(values))
        for values in (probability, mean_prediction, lower_prediction, upper_prediction)
    ):
        raise ValueError("tape/depth forecaster emitted non-finite evaluation values")
    metrics = _evaluation_metrics(
        targets=exact_target[evaluation],
        direction_probability=probability,
        mean_prediction=mean_prediction,
        lower_prediction=lower_prediction,
        upper_prediction=upper_prediction,
        signal_policy=signal_policy,
    )
    reasons: list[str] = []
    if metrics.direction_auc <= 0.51:
        reasons.append("direction_auc_not_above_0_51")
    if metrics.direction_brier >= metrics.prevalence_brier:
        reasons.append("direction_brier_not_better_than_prevalence")
    if metrics.mean_absolute_error_bps >= metrics.zero_baseline_mae_bps:
        reasons.append("mean_forecast_mae_not_better_than_zero")
    if metrics.spearman_information_coefficient <= 0.0:
        reasons.append("spearman_information_coefficient_not_positive")
    if metrics.calibration_threshold_mean_signed_gross_bps <= 0.0:
        reasons.append("calibration_threshold_signed_gross_return_not_positive")
    minimum_actions = max(5, int(math.ceil(metrics.rows * 0.001)))
    if metrics.calibration_threshold_rows < minimum_actions:
        reasons.append("risk_policy_action_count_below_minimum")
    if not 0.50 <= metrics.interval_80_coverage <= 0.98:
        reasons.append("quantile_interval_coverage_outside_sanity_band")
    if metrics.interval_crossing_rate > 0.05:
        reasons.append("quantile_interval_crossing_rate_too_high")
    if progress:
        progress("complete", total_steps, total_steps)
    dataset_fingerprint = tape_depth_dataset_fingerprint(dataset)
    dataset_summary = dataset.summary()
    if dataset_summary.get("dataset_fingerprint") != dataset_fingerprint:
        raise ValueError("tape/depth dataset summary fingerprint drifted")
    return TapeDepthModelArtifact(
        schema_version=TAPE_DEPTH_MODEL_SCHEMA_VERSION,
        model_family="lightgbm_direction_huber_quantile_ensemble",
        status="research_candidate" if not reasons else "rejected",
        rejection_reasons=tuple(reasons),
        trading_authority=False,
        execution_claim=False,
        symbol=dataset.symbol,
        risk_level=risk,
        model_profile=profile,
        feature_set=selected_feature_set,
        feature_version=dataset.feature_version,
        feature_names=dataset.feature_names,
        model_feature_names=model_feature_names,
        target_mode=dataset.target_mode,
        horizon_seconds=dataset.horizon_seconds,
        total_latency_ms=dataset.total_latency_ms,
        decision_cadence_seconds=dataset.decision_cadence_seconds,
        maximum_depth_age_ms=dataset.maximum_depth_age_ms,
        backend_kind=backend_kind,
        backend_device=backend_device,
        lightgbm_version=str(lgb.__version__),
        seed=int(seed),
        split=split,
        best_iterations=best_iterations,
        training_weight_scale_bps=training_weight_scale_bps,
        probability_calibration=probability_calibration,
        signal_policy=signal_policy,
        evaluation_metrics=metrics,
        model_strings=model_strings,
        dataset_fingerprint=dataset_fingerprint,
        dataset_summary=dataset_summary,
        trained_at=datetime.now(tz=UTC).isoformat(),
    )


def _validate_artifact_evidence(artifact: TapeDepthModelArtifact) -> None:
    """Admit native split, model and metric evidence before replay or persistence.

    Args:
        artifact: Research artifact containing retained ensemble and evaluation
            evidence without coercion.

    Raises:
        ValueError: The retained metadata, split or metrics are structurally
            inconsistent with the registered tape/depth artifact contract.
    """
    if (
        type(artifact.model_family) is not str
        or artifact.model_family != "lightgbm_direction_huber_quantile_ensemble"
        or type(artifact.backend_kind) is not str
        or artifact.backend_kind not in SUPPORTED_LIGHTGBM_BACKEND_KINDS
        or any(
            type(value) is not str or not value.strip()
            for value in (
                artifact.symbol,
                artifact.backend_device,
                artifact.lightgbm_version,
                artifact.trained_at,
            )
        )
        or type(artifact.seed) is not int
        or not _MINIMUM_LIGHTGBM_INT <= artifact.seed <= _MAXIMUM_LIGHTGBM_INT - 3
        or any(
            type(value) is not int
            for value in (
                artifact.horizon_seconds,
                artifact.total_latency_ms,
                artifact.decision_cadence_seconds,
                artifact.maximum_depth_age_ms,
            )
        )
        or artifact.total_latency_ms < 0
        or min(
            artifact.horizon_seconds,
            artifact.decision_cadence_seconds,
            artifact.maximum_depth_age_ms,
        )
        <= 0
    ):
        raise ValueError("tape/depth artifact training metadata is invalid")
    required_models = {"direction", "mean", "lower", "upper"}
    if (
        not isinstance(artifact.model_strings, Mapping)
        or set(artifact.model_strings) != required_models
        or any(
            type(value) is not str or not value.strip()
            for value in artifact.model_strings.values()
        )
        or not isinstance(artifact.best_iterations, Mapping)
        or set(artifact.best_iterations) != required_models
        or any(
            type(value) is not int or not 0 < value <= _MAXIMUM_LIGHTGBM_INT
            for value in artifact.best_iterations.values()
        )
    ):
        raise ValueError("tape/depth artifact model ensemble is incomplete or invalid")
    split = artifact.split
    if (
        type(split) is not TapeDepthSplitEvidence
        or any(type(getattr(split, field.name)) is not int for field in fields(split))
        or min(
            split.train_rows,
            split.tuning_rows,
            split.calibration_rows,
            split.evaluation_rows,
        )
        <= 0
        or split.purge_ms <= 0
        or split.purged_rows < 0
        or not 0
        <= split.train_end_ms
        < split.tuning_start_ms
        <= split.tuning_end_ms
        < split.calibration_start_ms
        <= split.calibration_end_ms
        < split.evaluation_start_ms
        or split.train_end_ms + split.purge_ms >= split.tuning_start_ms
        or split.tuning_end_ms + split.purge_ms >= split.calibration_start_ms
        or split.calibration_end_ms + split.purge_ms >= split.evaluation_start_ms
    ):
        raise ValueError("tape/depth artifact split evidence is invalid")
    metrics = artifact.evaluation_metrics
    if type(metrics) is not TapeDepthForecastMetrics:
        raise ValueError("tape/depth artifact metric evidence is invalid")
    count_fields = (
        "rows",
        "calibration_threshold_rows",
        "calibration_threshold_long_rows",
        "calibration_threshold_short_rows",
    )
    if (
        any(
            type(getattr(metrics, name)) is not int or getattr(metrics, name) < 0
            for name in count_fields
        )
        or metrics.rows != split.evaluation_rows
        or metrics.calibration_threshold_rows > metrics.rows
        or metrics.calibration_threshold_rows
        != (
            metrics.calibration_threshold_long_rows
            + metrics.calibration_threshold_short_rows
        )
        or any(
            not _finite_native_float64_number(getattr(metrics, field.name))
            for field in fields(metrics)
            if field.name not in count_fields
        )
    ):
        raise ValueError("tape/depth artifact metric evidence is invalid")


def _metrics_match(
    expected: TapeDepthForecastMetrics,
    actual: TapeDepthForecastMetrics,
) -> bool:
    expected_values = asdict(expected)
    actual_values = asdict(actual)
    if expected_values.keys() != actual_values.keys():
        return False
    for name, expected_value in expected_values.items():
        actual_value = actual_values[name]
        if isinstance(expected_value, int):
            if int(actual_value) != expected_value:
                return False
        elif not math.isclose(
            float(actual_value),
            float(expected_value),
            rel_tol=1e-10,
            abs_tol=1e-12,
        ):
            return False
    return True


def score_tape_depth_evaluation(
    artifact: TapeDepthModelArtifact,
    dataset: TapeDepthForecastDataset,
) -> TapeDepthPredictionBatch:
    """Reproduce the artifact evaluation and independently recompute its calibration evidence.

    Reproduce the artifact's untouched evaluation segment exactly.

    Args:
        artifact: Persisted research-only tape/depth forecaster and exact
            evidence.
        dataset: Original verified dataset matching the training source
            identity.

    Returns:
        Evaluation batch containing aligned gross-return observations,
        probability and basis-point predictions.

    Raises:
        ValueError: Model, dataset, split, calibration or reproduced metrics
            differ.
    """

    if artifact.schema_version != TAPE_DEPTH_MODEL_SCHEMA_VERSION:
        raise ValueError("tape/depth artifact schema is unsupported")
    if artifact.trading_authority is not False or artifact.execution_claim is not False:
        raise ValueError("gross tape/depth artifacts cannot carry execution authority")
    if artifact.risk_level not in _RISK_LEVELS:
        raise ValueError("tape/depth artifact risk level is unsupported")
    _validate_signal_policy(artifact.signal_policy)
    if artifact.signal_policy.risk_level != artifact.risk_level:
        raise ValueError("tape/depth artifact risk policy differs from its risk level")
    _validate_artifact_evidence(artifact)
    if (
        artifact.symbol != dataset.symbol
        or artifact.feature_version != dataset.feature_version
        or artifact.feature_names != dataset.feature_names
        or artifact.target_mode != dataset.target_mode
        or artifact.horizon_seconds != dataset.horizon_seconds
        or artifact.total_latency_ms != dataset.total_latency_ms
        or artifact.decision_cadence_seconds != dataset.decision_cadence_seconds
        or artifact.maximum_depth_age_ms != dataset.maximum_depth_age_ms
    ):
        raise ValueError("tape/depth artifact and dataset contracts differ")
    if artifact.feature_set not in _FEATURE_SETS:
        raise ValueError("tape/depth artifact feature set is unsupported")
    expected_model_features = _selected_feature_names(artifact.feature_set)
    if artifact.model_feature_names != expected_model_features:
        raise ValueError("tape/depth model feature names drifted")
    fingerprint = tape_depth_dataset_fingerprint(dataset)
    if artifact.dataset_fingerprint != fingerprint:
        raise ValueError("tape/depth dataset fingerprint differs from the artifact")
    segments, split = _purged_segments(
        dataset,
        minimum_segment_rows=128,
        split_boundaries_ms=(
            artifact.split.tuning_start_ms,
            artifact.split.calibration_start_ms,
            artifact.split.evaluation_start_ms,
        ),
    )
    if split != artifact.split:
        raise ValueError("tape/depth evaluation split differs from the artifact")
    expected_weight_scale = _weight_scale(
        np.asarray(dataset.gross_return_bps[segments["train"]], dtype=np.float64)
    )
    if not math.isclose(
        artifact.training_weight_scale_bps,
        expected_weight_scale,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError("tape/depth training weight scale differs from the artifact")
    try:
        models = {
            name: lgb.Booster(model_str=artifact.model_strings[name])
            for name in sorted(artifact.model_strings)
        }
    except (LightGBMError, TypeError, ValueError) as exc:
        raise ValueError("tape/depth artifact model strings are invalid") from exc
    evaluation = segments["evaluation"]
    feature_indexes = [dataset.feature_names.index(name) for name in expected_model_features]
    calibration_features = np.asarray(
        dataset.features[np.ix_(segments["calibration"], feature_indexes)],
        dtype=np.float32,
    )
    calibration_labels = (
        np.asarray(
            dataset.gross_return_bps[segments["calibration"]],
            dtype=np.float64,
        )
        > 0.0
    ).astype(np.float64)
    calibration_direction = np.asarray(
        models["direction"].predict(calibration_features), dtype=np.float64
    )
    replayed_probability_calibration = _fit_platt_scaling(
        calibration_direction, calibration_labels
    )
    if any(
        not math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12)
        for expected, actual in zip(
            artifact.probability_calibration,
            replayed_probability_calibration,
            strict=True,
        )
    ):
        raise ValueError("tape/depth probability calibration differs")
    calibration_predictions = {
        name: np.asarray(
            models[name].predict(calibration_features),
            dtype=np.float64,
        )
        for name in ("mean", "lower", "upper")
    }
    replayed_policy = _calibrated_signal_policy(
        risk_level=artifact.risk_level,
        calibration_targets=np.asarray(
            dataset.gross_return_bps[segments["calibration"]],
            dtype=np.float64,
        ),
        direction_probability=_apply_platt_scaling(
            calibration_direction,
            replayed_probability_calibration,
        ),
        mean_prediction=calibration_predictions["mean"],
        lower_prediction=calibration_predictions["lower"],
        upper_prediction=calibration_predictions["upper"],
    )
    replayed_policy_fields = asdict(replayed_policy)
    for name, expected in asdict(artifact.signal_policy).items():
        actual = replayed_policy_fields[name]
        if isinstance(expected, str):
            matches = expected == actual
        else:
            matches = math.isclose(
                float(expected),
                float(actual),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        if not matches:
            raise ValueError(f"tape/depth calibration signal policy differs at {name}")
    features = np.asarray(
        dataset.features[np.ix_(evaluation, feature_indexes)],
        dtype=np.float32,
    )
    probability = _apply_platt_scaling(
        np.asarray(models["direction"].predict(features), dtype=np.float64),
        artifact.probability_calibration,
    )
    batch = TapeDepthPredictionBatch(
        decision_time_ms=np.asarray(dataset.decision_time_ms[evaluation], dtype=np.int64),
        target_entry_time_ms=np.asarray(
            dataset.target_entry_time_ms[evaluation], dtype=np.int64
        ),
        target_exit_time_ms=np.asarray(
            dataset.target_exit_time_ms[evaluation], dtype=np.int64
        ),
        actual_gross_return_bps=np.asarray(
            dataset.gross_return_bps[evaluation], dtype=np.float64
        ),
        direction_probability=probability,
        mean_prediction_bps=np.asarray(
            models["mean"].predict(features), dtype=np.float64
        ),
        lower_prediction_bps=np.asarray(
            models["lower"].predict(features), dtype=np.float64
        ),
        upper_prediction_bps=np.asarray(
            models["upper"].predict(features), dtype=np.float64
        ),
        signal_policy=artifact.signal_policy,
    )
    predicted_arrays = (
        batch.direction_probability,
        batch.mean_prediction_bps,
        batch.lower_prediction_bps,
        batch.upper_prediction_bps,
    )
    if not all(np.all(np.isfinite(values)) for values in predicted_arrays):
        raise ValueError("tape/depth replay emitted non-finite predictions")
    if not _metrics_match(artifact.evaluation_metrics, batch.metrics()):
        raise ValueError("tape/depth replay metrics differ from the artifact")
    return batch


def save_tape_depth_model_artifact(
    artifact: TapeDepthModelArtifact,
    path: str | Path,
) -> None:
    """Atomically persist a local gross-return research artifact.

    Args:
        artifact: Tape/depth model artifact without trading or execution
            authority.
        path: Destination JSON artifact file.

    Raises:
        ValueError: The artifact claims execution or trading authority.
        OSError: The artifact cannot be written.
    """
    if artifact.trading_authority is not False or artifact.execution_claim is not False:
        raise ValueError("gross tape/depth artifacts cannot carry execution authority")
    _validate_artifact_evidence(artifact)
    write_json_atomic(Path(path), artifact.asdict(), indent=2, sort_keys=True)


def load_tape_depth_model_artifact(path: str | Path) -> TapeDepthModelArtifact:
    """Load and validate the registered local tape/depth artifact contract.

    Args:
        path: Local research model JSON file.

    Returns:
        Validated tape/depth model, source, split and calibrated signal
        evidence.

    Raises:
        ValueError: Artifact is unreadable, malformed, unsupported or violates
            the research-only contract.
    """
    try:
        payload = decode_strict_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("tape/depth artifact is unreadable") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("tape/depth artifact must be a JSON object")
    if payload.get("schema_version") != TAPE_DEPTH_MODEL_SCHEMA_VERSION:
        raise ValueError("tape/depth artifact schema is unsupported")
    if payload.get("feature_version") != TAPE_DEPTH_FEATURE_VERSION:
        raise ValueError("tape/depth feature version is unsupported")
    if (
        type(payload.get("feature_names")) is not list
        or tuple(payload["feature_names"]) != TAPE_DEPTH_FEATURE_NAMES
    ):
        raise ValueError("tape/depth feature names drifted")
    if payload.get("target_mode") != TAPE_DEPTH_TARGET_MODE:
        raise ValueError("tape/depth target mode is unsupported")
    if type(payload.get("status")) is not str or payload["status"] not in {
        "research_candidate",
        "rejected",
    }:
        raise ValueError("tape/depth artifact status is unsupported")
    if (
        type(payload.get("model_profile")) is not str
        or payload["model_profile"] not in _MODEL_PROFILES
    ):
        raise ValueError("tape/depth model profile is unsupported")
    risk_level = payload.get("risk_level")
    if type(risk_level) is not str or risk_level not in _RISK_LEVELS:
        raise ValueError("tape/depth risk level is unsupported")
    feature_set = payload.get("feature_set")
    if type(feature_set) is not str or feature_set not in _FEATURE_SETS:
        raise ValueError("tape/depth feature set is unsupported")
    if type(payload.get("model_feature_names")) is not list:
        raise ValueError("tape/depth model feature names drifted")
    model_feature_names = tuple(payload["model_feature_names"])
    if model_feature_names != _selected_feature_names(feature_set):
        raise ValueError("tape/depth model feature names drifted")
    if payload.get("trading_authority") is not False or payload.get("execution_claim") is not False:
        raise ValueError("tape/depth gross forecast cannot authorize trading")
    dataset_fingerprint = payload.get("dataset_fingerprint")
    if not _is_native_sha256(dataset_fingerprint):
        raise ValueError("tape/depth dataset fingerprint is invalid")
    dataset_summary = payload.get("dataset_summary")
    if (
        not isinstance(dataset_summary, Mapping)
        or dataset_summary.get("dataset_fingerprint") != dataset_fingerprint
    ):
        raise ValueError("tape/depth dataset summary binding is invalid")
    try:
        raw_weight_scale = payload["training_weight_scale_bps"]
        raw_probability_calibration = payload["probability_calibration"]
        raw_signal_policy = payload["signal_policy"]
        if type(raw_signal_policy) is not dict:
            raise ValueError("tape/depth signal policy is invalid")
        signal_policy = TapeDepthSignalPolicy(**raw_signal_policy)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("tape/depth calibration fields are incomplete") from exc
    if (
        not _finite_native_float64_number(raw_weight_scale)
        or type(raw_probability_calibration) is not list
        or len(raw_probability_calibration) != 2
        or not all(
            _finite_native_float64_number(value)
            for value in raw_probability_calibration
        )
    ):
        raise ValueError("tape/depth calibration fields are invalid")
    training_weight_scale_bps = float(raw_weight_scale)
    probability_calibration = tuple(
        float(value) for value in raw_probability_calibration
    )
    _validate_signal_policy(signal_policy)
    if training_weight_scale_bps <= 0.0 or signal_policy.risk_level != risk_level:
        raise ValueError("tape/depth calibration fields are invalid")
    try:
        if set(payload) != {field.name for field in fields(TapeDepthModelArtifact)}:
            raise ValueError("tape/depth artifact fields differ")
        if type(payload["rejection_reasons"]) is not list or any(
            type(value) is not str for value in payload["rejection_reasons"]
        ):
            raise ValueError("tape/depth rejection reasons differ")
        if (
            type(payload["split"]) is not dict
            or type(payload["evaluation_metrics"]) is not dict
        ):
            raise ValueError("tape/depth artifact fields differ")
        values = dict(payload)
        values["rejection_reasons"] = tuple(payload["rejection_reasons"])
        values["feature_names"] = tuple(payload.get("feature_names") or ())
        values["model_feature_names"] = model_feature_names
        values["split"] = TapeDepthSplitEvidence(**dict(payload["split"]))
        values["evaluation_metrics"] = TapeDepthForecastMetrics(
            **dict(payload["evaluation_metrics"])
        )
        values["training_weight_scale_bps"] = training_weight_scale_bps
        values["probability_calibration"] = probability_calibration
        values["signal_policy"] = signal_policy
        artifact = TapeDepthModelArtifact(**values)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("tape/depth artifact fields are incomplete") from exc
    _validate_artifact_evidence(artifact)
    return artifact


__all__ = [
    "TAPE_DEPTH_MODEL_SCHEMA_VERSION",
    "TapeDepthForecastMetrics",
    "TapeDepthModelArtifact",
    "TapeDepthPredictionBatch",
    "TapeDepthSignalPolicy",
    "TapeDepthSplitEvidence",
    "load_tape_depth_model_artifact",
    "save_tape_depth_model_artifact",
    "score_tape_depth_evaluation",
    "train_tape_depth_forecaster",
]
