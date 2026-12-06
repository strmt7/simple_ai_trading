"""Statistical evaluation and fail-closed gate for Round 72 predictions."""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
from typing import Callable, Iterator, Mapping

import numpy as np

from .json_contract import _is_native_sha256
from .json_contract import canonical_json_sha256 as _canonical_sha256
from .json_contract import canonical_json_text
from .array_contract import (
    _exact_float64_vector,
    _finite_native_float64_number,
    _nonnegative_integer_vector,
    _require_finite_values,
    _stable_average_ranks,
)

from .lightgbm_backend import SUPPORTED_LIGHTGBM_BACKEND_KINDS
from .depth_stress_screen import (
    benjamini_hochberg_q_values,
    paired_blocked_permutation_test,
)
from .price_discovery_model import (
    PRICE_DISCOVERY_HEADS,
    PRICE_DISCOVERY_MODEL_RUN_SCHEMA,
    PRIMARY_FEATURE_LAYERS,
    ROUND72_SEED,
    PriceDiscoveryFoldPrediction,
    PriceDiscoveryPredictionRun,
    _admit_binary_forecasts,
    _admit_continuous_forecasts,
    _run_fingerprint,
)
from .price_discovery_spec import (
    HORIZONS_SECONDS,
    PRIMARY_LOSS_METRICS,
    load_round72_implementation,
)
from .spot_perpetual_flow import FLOW_SYMBOLS


PRICE_DISCOVERY_EVALUATION_SCHEMA = "round-072-price-discovery-evaluation-v1"
_PROBABILITY_EPSILON = 1e-6
_ProgressCallback = Callable[[str, dict[str, object]], None]


def _canonical_json(value: object) -> str:
    """Serialize canonical JSON evidence.

    Args:
        value: Finite JSON-serializable evidence.

    Returns:
        Compact canonical ASCII JSON text.
    """
    return canonical_json_text(value)


def _finite_or_none(value: float) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def binary_loss_rows(
    target: np.ndarray,
    probability: np.ndarray,
) -> dict[str, np.ndarray]:
    """Retain paired binary classification losses for each observation.

    Args:
        target: Aligned binary outcome vector.
        probability: Predicted positive-class probabilities in [0, 1].

    Returns:
        Per-row clipped log loss and unclipped Brier loss vectors.

    Raises:
        ValueError: The outcome or probability contract is invalid.
    """

    truth, prediction = _admit_binary_forecasts(
        target, probability, label="Round 72 binary loss inputs are invalid"
    )
    return _binary_loss_rows_admitted(truth, prediction)


def _binary_loss_rows_admitted(
    truth: np.ndarray, prediction: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute per-row proper scores once on an admitted binary population.

    Args:
        truth: Aligned finite binary outcomes.
        prediction: Aligned admitted positive-class probabilities.

    Returns:
        Per-row clipped log loss and unclipped Brier loss vectors.
    """
    clipped = np.clip(
        prediction,
        _PROBABILITY_EPSILON,
        1.0 - _PROBABILITY_EPSILON,
    )
    return {
        "log_loss": -(
            truth * np.log(clipped) + (1.0 - truth) * np.log1p(-clipped)
        ),
        "brier_score": np.square(prediction - truth),
    }


def continuous_loss_rows(
    target: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute paired continuous forecast errors without aggregating observations.

    Args:
        target: Finite observed return vector in basis points.
        prediction: Aligned finite forecast in basis points.

    Returns:
        Per-row squared error in squared basis points and absolute error
        in basis points.

    Raises:
        ValueError: Observations or forecasts are empty, misaligned or nonfinite.
    """

    truth, forecast = _admit_continuous_forecasts(
        target, prediction, label="Round 72 continuous loss inputs are invalid"
    )
    return _continuous_loss_rows_admitted(truth, forecast)


def _continuous_loss_rows_admitted(
    truth: np.ndarray, forecast: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute finite per-row errors on already admitted continuous forecasts.

    Args:
        truth: Aligned finite observed returns in basis points.
        forecast: Aligned finite predicted returns in basis points.

    Returns:
        Squared and absolute error vectors in their retained units.

    Raises:
        ValueError: Derived absolute or squared errors are nonfinite.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        error = forecast - truth
        squared = np.square(error)
    _require_finite_values(squared, "Round 72 continuous loss arithmetic is non-finite")
    return {
        "mean_squared_error": squared,
        "mean_absolute_error": np.abs(error),
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return stable one-based average tie ranks.

    Args:
        values: One-dimensional numerical array to rank.

    Returns:
        Float64 ranks in original input order.
    """
    return _stable_average_ranks(np.asarray(values, dtype=np.float64), one_based=True)


def spearman_rank_correlation(
    target: np.ndarray,
    prediction: np.ndarray,
) -> float:
    """Compute Spearman association with stable one-based average tie ranks.

    Args:
        target: Finite observed vector with at least two rows.
        prediction: Aligned finite forecast vector.

    Returns:
        Dimensionless correlation; NaN denotes a constant-rank population.

    Raises:
        ValueError: Inputs are too small, misaligned or nonfinite.
    """

    truth, forecast = _admit_continuous_forecasts(
        target, prediction, label="Round 72 Spearman inputs are invalid"
    )
    return _spearman_rank_correlation_admitted(truth, forecast)


def _spearman_rank_correlation_admitted(
    truth: np.ndarray, forecast: np.ndarray
) -> float:
    """Compute rank association on an admitted aligned continuous population.

    Args:
        truth: Aligned finite observed vector.
        forecast: Aligned finite forecast vector.

    Returns:
        Dimensionless Spearman association, or NaN for constant ranks.

    Raises:
        ValueError: Fewer than two admitted observations.
    """
    if truth.size < 2:
        raise ValueError("Round 72 Spearman inputs are invalid")
    truth_rank = _average_ranks(truth)
    forecast_rank = _average_ranks(forecast)
    if np.std(truth_rank) == 0.0 or np.std(forecast_rank) == 0.0:
        return float("nan")
    return float(np.corrcoef(truth_rank, forecast_rank)[0, 1])


def _confusion_counts(target: np.ndarray, positive: np.ndarray) -> tuple[int, int, int, int]:
    """Count the complete binary confusion population with one intersection.

    Args:
        target: Admitted binary outcomes.
        positive: Aligned thresholded positive-class decisions.

    Returns:
        True positive, true negative, false positive and false negative counts.
    """
    truth = np.asarray(target, dtype=np.float64) == 1.0
    predicted = np.asarray(positive, dtype=bool)
    true_positive = int(np.count_nonzero(truth & predicted))
    false_negative = int(np.count_nonzero(truth)) - true_positive
    false_positive = int(np.count_nonzero(predicted)) - true_positive
    true_negative = len(truth) - true_positive - false_negative - false_positive
    return true_positive, true_negative, false_positive, false_negative


def _balanced_from_counts(counts: tuple[int, int, int, int]) -> float:
    """Calculate balanced accuracy without repeating confusion classification.

    Args:
        counts: True positive, true negative, false positive and false negative counts.

    Returns:
        Mean positive and negative recall, or NaN if either class is absent.
    """
    tp, tn, fp, fn = counts
    if tp + fn == 0 or tn + fp == 0:
        return float("nan")
    return 0.5 * (tp / (tp + fn) + tn / (tn + fp))


def _balanced_accuracy(target: np.ndarray, positive: np.ndarray) -> float:
    """Compute balanced accuracy for one admitted binary population.

    Args:
        target: Aligned binary outcomes.
        positive: Thresholded positive-class decisions.

    Returns:
        Mean class recall, or NaN when a class is absent.
    """
    return _balanced_from_counts(_confusion_counts(target, positive))


def _matthews_from_counts(
    counts: tuple[int, int, int, int], *, undefined_nan: bool
) -> float:
    """Calculate Matthews correlation from the same binary confusion counts.

    Args:
        counts: True positive, true negative, false positive and false negative counts.
        undefined_nan: Whether a zero denominator is undefined rather than zero.

    Returns:
        Matthews coefficient, or the registered undefined-population result.
    """
    tp, tn, fp, fn = counts
    denominator = math.sqrt(
        float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    )
    if denominator == 0.0:
        return float("nan") if undefined_nan else 0.0
    return (tp * tn - fp * fn) / denominator


def _matthews(
    target: np.ndarray, positive: np.ndarray, *, undefined_nan: bool
) -> float:
    """Compute Matthews correlation for one admitted binary population.

    Args:
        target: Aligned binary outcomes.
        positive: Thresholded positive-class decisions.
        undefined_nan: Return NaN rather than zero for a zero denominator.

    Returns:
        Registered Matthews coefficient or undefined-population result.
    """
    return _matthews_from_counts(
        _confusion_counts(target, positive), undefined_nan=undefined_nan
    )


def _score_groups(probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Identify stable ascending equal-score populations once.

    Args:
        probability: Admitted nonempty finite positive-class scores.

    Returns:
        Stable ascending row order and inclusive group starts.
    """
    order = np.argsort(probability, kind="stable")
    ordered = probability[order]
    starts = np.concatenate(([0], np.flatnonzero(ordered[1:] != ordered[:-1]) + 1))
    return order, starts


def _roc_auc(
    target: np.ndarray,
    probability: np.ndarray,
    *,
    groups: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """Compute the registered one-based average-rank ROC area.

    Args:
        target: Aligned admitted binary outcomes.
        probability: Aligned admitted scores.
        groups: Optional previously computed stable score populations.

    Returns:
        ROC area, or NaN when either outcome class is absent.
    """
    truth = np.asarray(target, dtype=np.float64)
    positive = truth == 1.0
    positive_rows = int(np.count_nonzero(positive))
    negative_rows = len(truth) - positive_rows
    if positive_rows == 0 or negative_rows == 0:
        return float("nan")
    order, starts = (
        groups
        if groups is not None
        else _score_groups(np.asarray(probability, dtype=np.float64))
    )
    ranks = np.empty(len(truth), dtype=np.float64)
    if len(starts) == len(truth):
        ranks[order] = np.arange(1, len(truth) + 1, dtype=np.float64)
    else:
        ends = np.concatenate((starts[1:], [len(truth)]))
        ranks[order] = np.repeat((starts + ends - 1) / 2.0 + 1.0, ends - starts)
    # Preserve the earlier original-row-order floating reduction.
    rank_sum = float(np.sum(ranks[positive]))
    return (
        rank_sum - positive_rows * (positive_rows + 1) / 2.0
    ) / (positive_rows * negative_rows)


def _average_precision(
    target: np.ndarray,
    probability: np.ndarray,
    *,
    groups: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """Compute average precision by exact descending-score tie populations.

    Args:
        target: Admitted aligned binary outcomes.
        probability: Admitted positive-class probability scores.
        groups: Optional previously computed stable ascending score populations.

    Returns:
        Average precision, or NaN when no positive outcome exists.
    """
    truth = np.asarray(target, dtype=np.float64)
    positives = int(np.count_nonzero(truth == 1.0))
    if positives == 0:
        return float("nan")
    order, starts = (
        groups
        if groups is not None
        else _score_groups(np.asarray(probability, dtype=np.float64))
    )
    # Within each tie group the outcomes are exact zero/one counts.
    # Reverse the ascending groups, not the within-group floating arithmetic.
    true_counts = np.cumsum(
        np.add.reduceat(truth[order], starts)[::-1], dtype=np.float64
    )
    ends = len(truth) - starts[::-1]
    recall = true_counts / positives
    precision = true_counts / ends
    terms = np.diff(recall, prepend=0.0) * precision
    # Preserve the earlier left-to-right accumulation, not a pairwise sum.
    return float(np.cumsum(terms, dtype=np.float64)[-1])


def _expected_calibration_error(target: np.ndarray, probability: np.ndarray) -> float:
    truth = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(probability, dtype=np.float64)
    bins = np.minimum((prediction * 10.0).astype(np.int64), 9)
    total = 0.0
    for index in range(10):
        selected = bins == index
        rows = int(np.count_nonzero(selected))
        if rows:
            total += rows * abs(
                float(np.mean(prediction[selected])) - float(np.mean(truth[selected]))
            )
    return total / len(truth)


def binary_predictive_metrics(
    target: np.ndarray,
    probability: np.ndarray,
) -> dict[str, float | None | int]:
    """Summarize proper scores, discrimination and calibration for binary forecasts.

    Args:
        target: Observed binary outcomes.
        probability: Aligned positive-class probabilities.

    Returns:
        Row count and dimensionless losses, rates, discrimination, calibration
        and prevalence; undefined metrics are represented by None.

    Raises:
        ValueError: Outcomes or probabilities are invalid.
    """

    truth, prediction = _admit_binary_forecasts(
        target, probability, label="Round 72 binary loss inputs are invalid"
    )
    losses = _binary_loss_rows_admitted(truth, prediction)
    return _binary_metrics_admitted(truth, prediction, losses)


def _binary_metrics_admitted(
    truth: np.ndarray, prediction: np.ndarray, losses: Mapping[str, np.ndarray]
) -> dict[str, float | None | int]:
    """Aggregate binary metrics on one admitted and scored population.

    Args:
        truth: Aligned admitted binary outcomes.
        prediction: Aligned admitted positive-class probabilities.
        losses: Exact per-row proper scores of those same observations.

    Returns:
        Pooled metrics and undefined-value diagnostics.
    """
    positive = prediction >= 0.5
    counts = _confusion_counts(truth, positive)
    tp, tn, _, fn = counts
    prevalence = (tp + fn) / len(truth)
    balanced = _balanced_from_counts(counts)
    groups = _score_groups(prediction) if tp + fn else None
    return {
        "rows": len(truth),
        "log_loss": float(np.mean(losses["log_loss"])),
        "brier_score": float(np.mean(losses["brier_score"])),
        "accuracy": (tp + tn) / len(truth),
        "majority_accuracy": max(prevalence, 1.0 - prevalence),
        "balanced_accuracy": _finite_or_none(balanced),
        "MCC": float(_matthews_from_counts(counts, undefined_nan=False)),
        "ROC_AUC": _finite_or_none(_roc_auc(truth, prediction, groups=groups)),
        "precision_recall_AUC": _finite_or_none(
            _average_precision(truth, prediction, groups=groups)
        ),
        "expected_calibration_error": _expected_calibration_error(
            truth, prediction
        ),
        "positive_prevalence": prevalence,
        "mean_predicted_probability": float(np.mean(prediction)),
    }


def continuous_predictive_metrics(
    target: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float | None | int]:
    """Summarize continuous return errors and rank association.

    Args:
        target: Finite observed returns in basis points.
        prediction: Aligned finite predictions in basis points.

    Returns:
        Row count, squared and absolute errors, rank and sign diagnostics,
        and mean observed and predicted basis points; undefined rank skill
        is None.

    Raises:
        ValueError: Observations or forecasts are invalid.
    """

    truth, forecast = _admit_continuous_forecasts(
        target, prediction, label="Round 72 continuous loss inputs are invalid"
    )
    losses = _continuous_loss_rows_admitted(truth, forecast)
    return _continuous_metrics_admitted(truth, forecast, losses)


def _continuous_metrics_admitted(
    truth: np.ndarray, forecast: np.ndarray, losses: Mapping[str, np.ndarray]
) -> dict[str, float | None | int]:
    """Aggregate continuous metrics on the same admitted paired loss population.

    Args:
        truth: Admitted native observed returns in basis points.
        forecast: Aligned admitted predictions in basis points.
        losses: Exact per-row squared and absolute losses.

    Returns:
        Pooled metrics in their retained units, with undefined rank association as None.

    Raises:
        ValueError: A derived pooled metric is nonfinite.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        metrics = {
            "rows": len(truth),
            "mean_squared_error": float(np.mean(losses["mean_squared_error"])),
            "mean_absolute_error": float(np.mean(losses["mean_absolute_error"])),
            "Spearman": _finite_or_none(
                _spearman_rank_correlation_admitted(truth, forecast)
            ),
            "sign_accuracy": float(np.mean(np.sign(truth) == np.sign(forecast))),
            "mean_target_bps": float(np.mean(truth)),
            "mean_prediction_bps": float(np.mean(forecast)),
        }
    if any(
        value is not None and not math.isfinite(value) for value in metrics.values()
    ):
        raise ValueError("Round 72 continuous metrics are non-finite")
    return metrics


def day_metric_values(
    target: np.ndarray,
    prediction: np.ndarray,
    utc_day: np.ndarray,
    *,
    metric: str,
) -> np.ndarray:
    """Calculate one finite metric per UTC-day population without pooling days.

    Args:
        target: Observed outcome or continuous return vector.
        prediction: Aligned probability or continuous forecast vector.
        utc_day: Aligned nonnegative native integer UTC-day identifiers.
        metric: Registered balanced_accuracy, MCC or Spearman metric name.

    Returns:
        Float64 vector of finite day metrics in increasing day order;
        undefined or single-observation rank days are omitted.

    Raises:
        ValueError: Arrays or metric are invalid.
    """

    if type(metric) is not str or metric not in {
        "balanced_accuracy",
        "MCC",
        "Spearman",
    }:
        raise ValueError("Round 72 UTC-day metric is unknown")
    label = "Round 72 UTC-day metric inputs are invalid"
    if metric == "Spearman":
        truth, forecast = _admit_continuous_forecasts(target, prediction, label=label)
    else:
        truth, forecast = _admit_binary_forecasts(target, prediction, label=label)
    days = _nonnegative_integer_vector(utc_day, label)
    if truth.shape != days.shape:
        raise ValueError(label)
    output: list[float] = []
    for selected in _day_segments(days):
        day_truth, day_forecast = truth[selected], forecast[selected]
        if metric == "balanced_accuracy":
            value = _balanced_accuracy(day_truth, day_forecast >= 0.5)
        elif metric == "MCC":
            value = _matthews(day_truth, day_forecast >= 0.5, undefined_nan=True)
        else:
            if day_truth.size < 2:
                continue
            value = _spearman_rank_correlation_admitted(day_truth, day_forecast)
        if math.isfinite(value):
            output.append(float(value))
    return np.asarray(output, dtype=np.float64)


def _day_segments(days: np.ndarray) -> Iterator[slice | np.ndarray]:
    """Yield the exact stable UTC-day selections for admitted day identifiers.

    Args:
        days: Aligned nonnegative native UTC-day vector.

    Yields:
        Slice for chronological inputs, or stable row indexes for unsorted inputs.
    """
    # Chronological inputs need no sorting or per-day full-population masks.
    order = None
    if np.any(days[1:] < days[:-1]):
        order = np.argsort(days, kind="stable")
        days = days[order]
    boundaries = np.flatnonzero(days[1:] != days[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(days)]))
    for start, end in zip(starts, ends, strict=True):
        yield slice(start, end) if order is None else order[start:end]


def _binary_day_metrics_admitted(
    truth: np.ndarray, forecast: np.ndarray, utc_day: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute both binary day metric populations in one grouped traversal.

    Args:
        truth: Admitted aligned binary outcomes.
        forecast: Admitted aligned positive-class probabilities.
        utc_day: Aligned native nonnegative UTC-day identifiers.

    Returns:
        Separate finite balanced-accuracy and Matthews vectors in UTC-day order.

    Raises:
        ValueError: Day identifiers or population alignment differs.
    """
    label = "Round 72 UTC-day metric inputs are invalid"
    days = _nonnegative_integer_vector(utc_day, label)
    if truth.shape != days.shape:
        raise ValueError(label)
    balanced_values: list[float] = []
    mcc_values: list[float] = []
    for selected in _day_segments(days):
        counts = _confusion_counts(truth[selected], forecast[selected] >= 0.5)
        balanced = _balanced_from_counts(counts)
        mcc = _matthews_from_counts(counts, undefined_nan=True)
        if math.isfinite(balanced):
            balanced_values.append(float(balanced))
        if math.isfinite(mcc):
            mcc_values.append(float(mcc))
    return np.asarray(balanced_values, dtype=np.float64), np.asarray(
        mcc_values, dtype=np.float64
    )


def day_block_bootstrap_lower(
    values: np.ndarray,
    *,
    draws: int = 10_000,
    seed: int = ROUND72_SEED,
) -> dict[str, float | int | None]:
    """Estimate a lower two-sided 95-percent bootstrap endpoint using day blocks.

    Args:
        values: Finite day-level metric vector.
        draws: Native integer bootstrap count from 100 through 1000000.
        seed: Native nonnegative deterministic random seed.

    Returns:
        Finite-day count, draw count, seed, day mean and 2.5th-percentile
        bootstrap mean; lower endpoint is None below ten finite days.

    Raises:
        ValueError: Values, draw count or seed are invalid.
    """

    label = "Round 72 day bootstrap inputs are invalid"
    data = _exact_float64_vector(values, label)
    if (
        type(draws) is not int
        or not 100 <= draws <= 1_000_000
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError(label)
    draw_count = draws
    with np.errstate(over="ignore", invalid="ignore"):
        day_mean = float(np.mean(data)) if len(data) else None
    if day_mean is not None and not math.isfinite(day_mean):
        raise ValueError("Round 72 day bootstrap mean is non-finite")
    if len(data) < 10:
        return {
            "finite_days": len(data),
            "draws": draw_count,
            "seed": seed,
            "day_mean": day_mean,
            "lower_95": None,
        }
    generator = np.random.default_rng(seed)
    means = np.empty(draw_count, dtype=np.float64)
    completed = 0
    # Bound the number of sampled day indexes and gathered values rather
    # than only draw rows; keep the original sequential generator stream.
    batch_rows = min(1_024, max(1, 1_048_576 // len(data)))
    while completed < draw_count:
        batch = min(batch_rows, draw_count - completed)
        indexes = generator.integers(0, len(data), size=(batch, len(data)))
        with np.errstate(over="ignore", invalid="ignore"):
            means[completed : completed + batch] = np.mean(data[indexes], axis=1)
        _require_finite_values(
            means[completed : completed + batch],
            "Round 72 bootstrap means are non-finite",
        )
        completed += batch
    with np.errstate(over="ignore", invalid="ignore"):
        lower = float(np.quantile(means, 0.025, method="linear"))
    if not math.isfinite(lower):
        raise ValueError("Round 72 bootstrap endpoint is non-finite")
    return {
        "finite_days": len(data),
        "draws": draw_count,
        "seed": seed,
        "day_mean": day_mean,
        "lower_95": lower,
    }


def _blocks(
    run: PriceDiscoveryPredictionRun,
    symbol: str,
    horizon: int,
    layer: str,
    head: str,
) -> tuple[PriceDiscoveryFoldPrediction, ...]:
    values = tuple(
        block
        for block in run.blocks
        if block.symbol == symbol
        and block.horizon_seconds == horizon
        and block.feature_layer == layer
        and block.head == head
    )
    if tuple(block.fold for block in values) != tuple(range(1, 7)):
        raise ValueError("Round 72 prediction fold group is incomplete")
    return values


def _paired_fold_groups(
    run: PriceDiscoveryPredictionRun,
) -> dict[tuple[str, int, str, str], tuple[PriceDiscoveryFoldPrediction, ...]]:
    """Bind both model layers to exact chronological fold populations.

    Args:
        run: Admitted complete primary prediction run.

    Returns:
        Ordered fold groups indexed by symbol, horizon, feature layer and head.

    Raises:
        ValueError: Paired primary or stress clocks or targets differ.
    """
    groups = {}
    for symbol in FLOW_SYMBOLS:
        for horizon in HORIZONS_SECONDS:
            for head in PRICE_DISCOVERY_HEADS:
                baseline, challenger = (
                    _blocks(run, symbol, horizon, layer, head)
                    for layer in PRIMARY_FEATURE_LAYERS
                )
                for left, right in zip(baseline, challenger, strict=True):
                    if any(
                        not np.array_equal(getattr(left, name), getattr(right, name))
                        for name in (
                            "anchor_second_ms",
                            "primary_target",
                            "stress_anchor_second_ms",
                            "stress_target",
                        )
                    ):
                        raise ValueError("Round 72 paired feature-layer rows differ")
                groups[(symbol, horizon, "perpetual_only", head)] = baseline
                groups[(symbol, horizon, "spot_perpetual", head)] = challenger
    return groups


def _concatenate(
    blocks: tuple[PriceDiscoveryFoldPrediction, ...],
    name: str,
) -> np.ndarray:
    return np.concatenate([np.asarray(getattr(block, name)) for block in blocks])


def _fold_baseline_vector(
    blocks: tuple[PriceDiscoveryFoldPrediction, ...],
    *,
    value_name: str,
    count_name: str,
) -> np.ndarray:
    """Expand one frozen fitted baseline value per exact fold population.

    Args:
        blocks: Admitted ordered held-forward prediction blocks.
        value_name: Registered training-only baseline metadata field.
        count_name: Registered primary or stress population size field.

    Returns:
        Complete ordered baseline vector without separate full fold allocations.
    """
    values = np.asarray([getattr(block, value_name) for block in blocks])
    counts = [getattr(block, count_name) for block in blocks]
    result = np.empty(sum(counts), dtype=values.dtype)
    offset = 0
    for value, count in zip(values, counts, strict=True):
        end = offset + count
        result[offset:end] = value
        offset = end
    return result


def _family_keys() -> tuple[tuple[str, int, str, str], ...]:
    return tuple(
        (symbol, horizon, head, metric)
        for symbol in FLOW_SYMBOLS
        for horizon in HORIZONS_SECONDS
        for head in PRICE_DISCOVERY_HEADS
        for metric in PRIMARY_LOSS_METRICS[head]
    )


def _binary_layer_report(
    blocks: tuple[PriceDiscoveryFoldPrediction, ...],
    *,
    bootstrap_draws: int,
    balanced_seed: int,
    mcc_seed: int,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    target = _concatenate(blocks, "primary_target")
    prediction = _concatenate(blocks, "primary_prediction")
    days = _concatenate(blocks, "utc_day")
    baseline = _fold_baseline_vector(
        blocks, value_name="training_prevalence", count_name="test_rows"
    )
    target, prediction = _admit_binary_forecasts(
        target, prediction, label="Round 72 binary loss inputs are invalid"
    )
    losses = _binary_loss_rows_admitted(target, prediction)
    baseline_losses = binary_loss_rows(target, baseline)
    fold_reports = []
    positive_folds = {metric: 0 for metric in PRIMARY_LOSS_METRICS["binary_direction"]}
    offset = 0
    for block in blocks:
        selected = slice(offset, offset + block.test_rows)
        offset += block.test_rows
        values = {}
        for metric in PRIMARY_LOSS_METRICS["binary_direction"]:
            model_mean = float(np.mean(losses[metric][selected]))
            baseline_mean = float(np.mean(baseline_losses[metric][selected]))
            improved = model_mean < baseline_mean
            positive_folds[metric] += int(improved)
            values[metric] = {
                "model": model_mean,
                "training_prevalence_baseline": baseline_mean,
                "relative_improvement": (baseline_mean - model_mean) / baseline_mean,
                "improved": improved,
            }
        fold_reports.append({"fold": block.fold, "rows": block.test_rows, "losses": values})
    metrics = _binary_metrics_admitted(target, prediction, losses)
    prevalence_comparison = {}
    for metric in PRIMARY_LOSS_METRICS["binary_direction"]:
        model_mean = float(np.mean(losses[metric]))
        baseline_mean = float(np.mean(baseline_losses[metric]))
        prevalence_comparison[metric] = {
            "model": model_mean,
            "training_prevalence_baseline": baseline_mean,
            "relative_improvement": (baseline_mean - model_mean) / baseline_mean,
            "positive_folds": positive_folds[metric],
        }
    balanced_values, mcc_values = _binary_day_metrics_admitted(target, prediction, days)
    stress_target = _concatenate(blocks, "stress_target")
    stress_prediction = _concatenate(blocks, "stress_prediction")
    stress_baseline = _fold_baseline_vector(
        blocks, value_name="training_prevalence", count_name="stress_test_rows"
    )
    stress_losses = binary_loss_rows(stress_target, stress_prediction)
    stress_baseline_losses = binary_loss_rows(stress_target, stress_baseline)
    stress = {}
    for metric in PRIMARY_LOSS_METRICS["binary_direction"]:
        model_mean = float(np.mean(stress_losses[metric]))
        baseline_mean = float(np.mean(stress_baseline_losses[metric]))
        stress[metric] = {
            "model": model_mean,
            "training_prevalence_baseline": baseline_mean,
            "skill": 1.0 - model_mean / baseline_mean,
        }
    return (
        {
            "rows": len(target),
            "utc_days": len(np.unique(days)),
            "metrics": metrics,
            "prevalence_comparison": prevalence_comparison,
            "folds": fold_reports,
            "day_bootstrap": {
                "balanced_accuracy": day_block_bootstrap_lower(
                    balanced_values, draws=bootstrap_draws, seed=balanced_seed
                ),
                "MCC": day_block_bootstrap_lower(
                    mcc_values, draws=bootstrap_draws, seed=mcc_seed
                ),
            },
            "stress_delay_seconds": 5,
            "stress_rows": len(stress_target),
            "stress_comparison": stress,
        },
        {**losses, "utc_day": days, "target": target, "prediction": prediction},
    )


def _continuous_layer_report(
    blocks: tuple[PriceDiscoveryFoldPrediction, ...],
    *,
    bootstrap_draws: int,
    spearman_seed: int,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    target = _concatenate(blocks, "primary_target")
    prediction = _concatenate(blocks, "primary_prediction")
    days = _concatenate(blocks, "utc_day")
    target, prediction = _admit_continuous_forecasts(
        target, prediction, label="Round 72 continuous loss inputs are invalid"
    )
    losses = _continuous_loss_rows_admitted(target, prediction)
    zero_losses = continuous_loss_rows(target, np.zeros_like(target))
    training_mean = _fold_baseline_vector(
        blocks, value_name="training_mean_target_bps", count_name="test_rows"
    )
    training_mean_losses = continuous_loss_rows(target, training_mean)
    controls = {}
    for metric in PRIMARY_LOSS_METRICS["continuous_return_bps"]:
        model_mean = float(np.mean(losses[metric]))
        zero_mean = float(np.mean(zero_losses[metric]))
        train_mean = float(np.mean(training_mean_losses[metric]))
        controls[metric] = {
            "model": model_mean,
            "zero_return": zero_mean,
            "skill_vs_zero": (
                1.0 - model_mean / zero_mean if zero_mean > 0.0 else None
            ),
            "fold_training_mean": train_mean,
            "skill_vs_fold_training_mean": (
                1.0 - model_mean / train_mean if train_mean > 0.0 else None
            ),
        }
    fold_reports = []
    offset = 0
    for block in blocks:
        selected = slice(offset, offset + block.test_rows)
        offset += block.test_rows
        fold_reports.append(
            {
                "fold": block.fold,
                "rows": block.test_rows,
                "losses": {
                    metric: float(np.mean(losses[metric][selected]))
                    for metric in PRIMARY_LOSS_METRICS["continuous_return_bps"]
                },
            }
        )
    spearman_values = day_metric_values(
        target, prediction, days, metric="Spearman"
    )
    return (
        {
            "rows": len(target),
            "utc_days": len(np.unique(days)),
            "metrics": _continuous_metrics_admitted(target, prediction, losses),
            "controls": controls,
            "folds": fold_reports,
            "day_bootstrap": {
                "Spearman": day_block_bootstrap_lower(
                    spearman_values, draws=bootstrap_draws, seed=spearman_seed
                )
            },
        },
        {**losses, "utc_day": days, "target": target, "prediction": prediction},
    )


def _model_summaries(run: PriceDiscoveryPredictionRun) -> list[dict[str, object]]:
    return [
        {
            "symbol": block.symbol,
            "horizon_seconds": block.horizon_seconds,
            "feature_layer": block.feature_layer,
            "head": block.head,
            "fold": block.fold,
            "training_rows": block.training_rows,
            "tuning_rows": block.tuning_rows,
            "test_rows": block.test_rows,
            "stress_test_rows": block.stress_test_rows,
            "best_iteration": block.best_iteration,
            "calibration_value": block.calibration_value,
            "calibration_retained": block.calibration_retained,
            "model_bytes": block.model_bytes,
            "model_sha256": block.model_sha256,
            "prediction_sha256": block.prediction_sha256,
            "reload_max_absolute_prediction_difference": block.reload_max_absolute_prediction_difference,
        }
        for block in run.blocks
    ]


def _validated_corpus_certificate(
    certificate: Mapping[str, object],
    *,
    inventory_sha256: str,
) -> tuple[dict[str, object], str]:
    """Admit the exact frozen corpus certificate without coercive metadata.

    Args:
        certificate: Native persisted source population certificate.
        inventory_sha256: Expected frozen lowercase inventory identity.

    Returns:
        Verified independent certificate mapping and canonical SHA-256 digest.

    Raises:
        ValueError: Certificate identity, counts, dates or native fields differ.
    """
    if not isinstance(certificate, Mapping) or not _is_native_sha256(inventory_sha256):
        raise ValueError("Round 72 corpus certificate or inventory identity is invalid")
    value = dict(certificate)
    counts = {
        "research_round": 72,
        "day_count": 69,
        "source_count": 414,
        "symbol_count": 3,
        "flow_rows": 17_884_800,
        "compressed_bytes": 5_964_131_852,
    }
    if (
        value.get("schema_version") != "spot-perpetual-corpus-certificate-v1"
        or value.get("status") != "complete"
        or not _is_native_sha256(value.get("inventory_sha256"))
        or value.get("inventory_sha256") != inventory_sha256
        or any(
            type(value.get(name)) is not int or value[name] != expected
            for name, expected in counts.items()
        )
        or type(value.get("uncompressed_bytes")) is not int
        or not counts["compressed_bytes"] < value["uncompressed_bytes"] < 2**63
        or value.get("first_period") != "2020-10-19"
        or value.get("last_period") != "2026-06-01"
        or any(
            not _is_native_sha256(value.get(name))
            for name in ("manifest_fingerprint", "source_fingerprint")
        )
    ):
        raise ValueError("Round 72 corpus certificate is invalid")
    try:
        digest = _canonical_sha256(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Round 72 corpus certificate is invalid") from exc
    return value, digest


def _report_number(value: object) -> float:
    """Admit a finite native numeric report field.

    Args:
        value: Recorded scalar without coercion.

    Returns:
        Finite numeric value in its existing report units.

    Raises:
        ValueError: The field is not a native finite number.
    """
    if not _finite_native_float64_number(value) or float(value) != value:
        raise ValueError(
            "Round 72 evaluation metric is not an exact finite native number"
        )
    return float(value)


def _report_count(value: object, *, minimum: int = 1, maximum: int = 2**63 - 1) -> int:
    """Admit a bounded native report count.

    Args:
        value: Recorded integer field.
        minimum: Inclusive minimum allowed count.
        maximum: Inclusive maximum allowed count.

    Returns:
        Exact admitted native integer.

    Raises:
        ValueError: The field is coercive or out of bounds.
    """
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("Round 72 evaluation count is outside its native bounds")
    return value


def _bounded_report_metric(
    value: object, minimum: float, maximum: float, *, undefined: bool = False
) -> float | None:
    """Admit a metric within its registered numerical range.

    Args:
        value: Retained native metric or explicitly undefined value.
        minimum: Inclusive lower numerical bound.
        maximum: Inclusive upper numerical bound.
        undefined: Whether the schema permits None.

    Returns:
        Admitted exact finite number or None.

    Raises:
        ValueError: A value is missing, coercive or outside the bounds.
    """
    if value is None and undefined:
        return None
    number = _report_number(value)
    if not minimum <= number <= maximum:
        raise ValueError("Round 72 evaluation metric is outside its registered bounds")
    return number


def _fold_mean_matches(
    pooled: float, values: list[tuple[int, float]], rows: int
) -> bool:
    """Check pooled loss against independently retained fold mean evidence.

    Args:
        pooled: Native finite pooled mean from the layer report.
        values: Ordered fold row counts and finite nonnegative means.
        rows: Total admitted population count.

    Returns:
        Whether weighted fold means agree within floating reduction tolerance.
    """
    try:
        expected = math.fsum(value * (count / rows) for count, value in values)
    except OverflowError:
        return False
    # The original pooled loss uses a direct reduction over rows, not a
    # reduction over rounded fold means. Permit only numerical roundoff.
    return math.isclose(
        pooled, expected, rel_tol=1e-12, abs_tol=len(values) * math.ulp(0.0)
    )


def _validate_binary_layer_metrics(
    layer: Mapping[str, object], folds: list[dict[str, object]], rows: int
) -> None:
    """Cross-check every native binary layer metric and retained fold comparison.

    Args:
        layer: One ordered binary layer report.
        folds: Already admitted six fold reports with exact row counts.
        rows: Aligned pooled primary row count.

    Raises:
        ValueError: Metric ranges, loss arithmetic or fold summaries differ.
    """
    label = "Round 72 binary layer metric or fold evidence differs"
    try:
        metrics = layer["metrics"]
        prevalence = _bounded_report_metric(metrics["positive_prevalence"], 0.0, 1.0)
        majority = _bounded_report_metric(metrics["majority_accuracy"], 0.5, 1.0)
        if majority != max(prevalence, 1.0 - prevalence):
            raise ValueError(label)
        for name in (
            "accuracy",
            "mean_predicted_probability",
            "expected_calibration_error",
        ):
            _bounded_report_metric(metrics[name], 0.0, 1.0)
        _bounded_report_metric(metrics["MCC"], -1.0, 1.0)
        for name in ("balanced_accuracy", "ROC_AUC", "precision_recall_AUC"):
            metric = _bounded_report_metric(metrics[name], 0.0, 1.0, undefined=True)
            defined = (
                prevalence > 0.0
                if name == "precision_recall_AUC"
                else 0.0 < prevalence < 1.0
            )
            if (metric is not None) != defined:
                raise ValueError(label)
        if _report_count(layer["stress_delay_seconds"]) != 5:
            raise ValueError(label)
        for metric in PRIMARY_LOSS_METRICS["binary_direction"]:
            maximum = 1.0 if metric == "brier_score" else math.inf
            pooled = _bounded_report_metric(metrics[metric], 0.0, maximum)
            comparison = layer["prevalence_comparison"][metric]
            model = _bounded_report_metric(comparison["model"], 0.0, maximum)
            baseline = _bounded_report_metric(
                comparison["training_prevalence_baseline"], 0.0, maximum
            )
            if (
                model != pooled
                or baseline <= 0.0
                or _report_number(comparison["relative_improvement"])
                != (baseline - model) / baseline
            ):
                raise ValueError(label)
            positive = 0
            models, baselines = [], []
            for fold in folds:
                evidence = fold["losses"][metric]
                fold_model = _bounded_report_metric(evidence["model"], 0.0, maximum)
                fold_baseline = _bounded_report_metric(
                    evidence["training_prevalence_baseline"], 0.0, maximum
                )
                improved = fold_model < fold_baseline
                if (
                    fold_baseline <= 0.0
                    or _report_number(evidence["relative_improvement"])
                    != (fold_baseline - fold_model) / fold_baseline
                    or evidence["improved"] is not improved
                ):
                    raise ValueError(label)
                positive += int(improved)
                models.append((fold["rows"], fold_model))
                baselines.append((fold["rows"], fold_baseline))
            if (
                _report_count(comparison["positive_folds"], minimum=0, maximum=6)
                != positive
                or not _fold_mean_matches(model, models, rows)
                or not _fold_mean_matches(baseline, baselines, rows)
            ):
                raise ValueError(label)
            stress = layer["stress_comparison"][metric]
            stress_model = _bounded_report_metric(stress["model"], 0.0, maximum)
            stress_baseline = _bounded_report_metric(
                stress["training_prevalence_baseline"], 0.0, maximum
            )
            if (
                stress_baseline <= 0.0
                or _report_number(stress["skill"])
                != 1.0 - stress_model / stress_baseline
            ):
                raise ValueError(label)
    except (KeyError, TypeError) as exc:
        raise ValueError(label) from exc


def _validate_continuous_layer_metrics(
    layer: Mapping[str, object], folds: list[dict[str, object]], rows: int
) -> None:
    """Cross-check native pooled and fold continuous loss evidence.

    Args:
        layer: One ordered continuous return layer report.
        folds: Already admitted six fold reports with exact row counts.
        rows: Aligned pooled primary row count.

    Raises:
        ValueError: Metric ranges, control arithmetic or retained fold means differ.
    """
    label = "Round 72 continuous layer metric or fold evidence differs"
    try:
        metrics = layer["metrics"]
        _bounded_report_metric(metrics["Spearman"], -1.0, 1.0, undefined=True)
        _bounded_report_metric(metrics["sign_accuracy"], 0.0, 1.0)
        _report_number(metrics["mean_target_bps"])
        _report_number(metrics["mean_prediction_bps"])
        for metric in PRIMARY_LOSS_METRICS["continuous_return_bps"]:
            pooled = _bounded_report_metric(metrics[metric], 0.0, math.inf)
            control = layer["controls"][metric]
            model = _bounded_report_metric(control["model"], 0.0, math.inf)
            if model != pooled:
                raise ValueError(label)
            for baseline_name, skill_name in (
                ("zero_return", "skill_vs_zero"),
                ("fold_training_mean", "skill_vs_fold_training_mean"),
            ):
                baseline = _bounded_report_metric(control[baseline_name], 0.0, math.inf)
                skill = control[skill_name]
                if baseline > 0.0:
                    if _report_number(skill) != 1.0 - model / baseline:
                        raise ValueError(label)
                elif skill is not None:
                    raise ValueError(label)
            values = [
                (
                    fold["rows"],
                    _bounded_report_metric(fold["losses"][metric], 0.0, math.inf),
                )
                for fold in folds
            ]
            if not _fold_mean_matches(model, values, rows):
                raise ValueError(label)
    except (KeyError, TypeError) as exc:
        raise ValueError(label) from exc


def _validate_layer_bootstrap(
    layer: Mapping[str, object], seeds: Mapping[str, int], utc_days: int
) -> None:
    """Check exact registered day bootstrap controls and undefined populations.

    Args:
        layer: Ordered layer report containing per-metric bootstrap evidence.
        seeds: Exact registered metric names and deterministic seeds.
        utc_days: Number of distinct retained source UTC days.

    Raises:
        ValueError: Metric bounds, day counts, seeds or draw identities differ.
    """
    label = "Round 72 evaluation day bootstrap evidence differs"
    evidence = layer.get("day_bootstrap")
    if not isinstance(evidence, dict) or set(evidence) != set(seeds):
        raise ValueError(label)
    for metric, seed in seeds.items():
        values = evidence[metric]
        if not isinstance(values, dict):
            raise ValueError(label)
        days = _report_count(values.get("finite_days"), minimum=0, maximum=utc_days)
        lower_bound = 0.0 if metric == "balanced_accuracy" else -1.0
        mean = _bounded_report_metric(
            values.get("day_mean"), lower_bound, 1.0, undefined=True
        )
        lower = _bounded_report_metric(
            values.get("lower_95"), lower_bound, 1.0, undefined=True
        )
        if (
            _report_count(values.get("draws")) != 10_000
            or _report_count(values.get("seed")) != seed
            or (mean is None) != (days == 0)
            or (lower is None) != (days < 10)
            or "day_mean" not in values
            or "lower_95" not in values
        ):
            raise ValueError(label)


def _component_reasons(
    binary: Mapping[str, object], continuous: Mapping[str, object]
) -> list[str]:
    """Recompute the fixed component gates from reported native metric fields.

    Args:
        binary: Paired-layer binary diagnostic report.
        continuous: Paired-layer continuous diagnostic report.

    Returns:
        Ordered list of the registered failed component reasons.

    Raises:
        ValueError: Required component evidence is malformed.
    """
    try:
        binary_comparison = binary["prevalence_comparison"]
        binary_metrics = binary["metrics"]
        binary_bootstrap = binary["day_bootstrap"]
        stress = binary["stress_comparison"]
        continuous_controls = continuous["controls"]
        continuous_bootstrap = continuous["day_bootstrap"]
        reasons: list[str] = []
        for metric in PRIMARY_LOSS_METRICS["binary_direction"]:
            values = binary_comparison[metric]
            if _report_number(values["relative_improvement"]) < 0.002:
                reasons.append(f"binary_{metric}_relative_improvement_below_0_002")
            if _report_count(values["positive_folds"], minimum=0, maximum=6) < 4:
                reasons.append(f"binary_{metric}_positive_folds_below_4")
            if _report_number(stress[metric]["skill"]) <= 0.0:
                reasons.append(f"stress_{metric}_skill_not_positive")
        accuracy = _report_number(binary_metrics["accuracy"])
        majority = _report_number(binary_metrics["majority_accuracy"])
        if not 0.0 <= accuracy <= 1.0 or not 0.5 <= majority <= 1.0:
            raise ValueError("Round 72 binary accuracy is outside its metric bounds")
        if accuracy <= majority:
            reasons.append("binary_accuracy_not_above_majority")
        balanced_lower = binary_bootstrap["balanced_accuracy"]["lower_95"]
        mcc_lower = binary_bootstrap["MCC"]["lower_95"]
        if balanced_lower is None or _report_number(balanced_lower) <= 0.5:
            reasons.append("balanced_accuracy_day_bootstrap_lower_not_above_0_5")
        if mcc_lower is None or _report_number(mcc_lower) <= 0.0:
            reasons.append("MCC_day_bootstrap_lower_not_above_0")
        mse_skill = continuous_controls["mean_squared_error"]["skill_vs_zero"]
        if mse_skill is None or _report_number(mse_skill) < 0.001:
            reasons.append("continuous_MSE_skill_vs_zero_below_0_001")
        spearman_lower = continuous_bootstrap["Spearman"]["lower_95"]
        for lower, minimum in (
            (balanced_lower, 0.0),
            (mcc_lower, -1.0),
            (spearman_lower, -1.0),
        ):
            if lower is not None and not minimum <= _report_number(lower) <= 1.0:
                raise ValueError(
                    "Round 72 bootstrap lower endpoint is outside metric bounds"
                )
        if spearman_lower is None or _report_number(spearman_lower) <= 0.0:
            reasons.append("Spearman_day_bootstrap_lower_not_above_0")
    except (KeyError, TypeError) as exc:
        raise ValueError("Round 72 component report fields are invalid") from exc
    return reasons


def _ordered_report_rows(
    value: object, fields: tuple[str, ...], keys: tuple[tuple, ...]
) -> list[dict[str, object]]:
    """Admit the exact ordered native report population and key sequence.

    Args:
        value: Candidate report-row list.
        fields: Registered key field names in order.
        keys: Expected native key tuples in exact population order.

    Returns:
        Original admitted report-row list.

    Raises:
        ValueError: Row count, type, keys or order differs.
    """
    if not isinstance(value, list) or len(value) != len(keys):
        raise ValueError("Round 72 evaluation report population differs")
    for row, key in zip(value, keys, strict=True):
        if not isinstance(row, dict) or any(
            type(row.get(field)) is not type(expected) or row[field] != expected
            for field, expected in zip(fields, key, strict=True)
        ):
            raise ValueError("Round 72 evaluation report ordered keys differ")
    return value


def _feature_comparison(
    baseline: Mapping[str, np.ndarray],
    challenger: Mapping[str, np.ndarray],
    *,
    key: tuple[str, int, str, str],
    index: int,
    permutation_draws: int,
) -> dict[str, object]:
    """Compare one admitted paired feature-layer loss population.

    Args:
        baseline: Exact pooled perpetual-only loss and UTC-day arrays.
        challenger: Aligned paired-layer loss and UTC-day arrays.
        key: Registered symbol, horizon, head and metric identity.
        index: Exact family position defining the deterministic seed.
        permutation_draws: Registered blocked permutation draw count.

    Returns:
        Native paired comparison evidence including degenerate-baseline status.
    """
    symbol, horizon, head, metric = key
    baseline_mean = float(np.mean(baseline[metric]))
    challenger_mean = float(np.mean(challenger[metric]))
    if baseline_mean > 0.0:
        comparison_payload: dict[str, object] = asdict(
            paired_blocked_permutation_test(
                baseline[metric],
                challenger[metric],
                baseline["utc_day"],
                draws=permutation_draws,
                seed=ROUND72_SEED + index,
            )
        )
        comparison_payload["degenerate_baseline"] = False
    else:
        comparison_payload = {
            "rows": len(baseline[metric]),
            "blocks": len(np.unique(baseline["utc_day"])),
            "baseline_mean_loss": baseline_mean,
            "challenger_mean_loss": challenger_mean,
            "mean_loss_difference": challenger_mean - baseline_mean,
            "relative_improvement": None,
            "one_sided_p_value": 1.0,
            "permutation_draws": permutation_draws,
            "seed": ROUND72_SEED + index,
            "degenerate_baseline": True,
        }
    return {
        "family_index": index,
        "symbol": symbol,
        "horizon_seconds": horizon,
        "head": head,
        "metric": metric,
        **comparison_payload,
    }


def evaluate_price_discovery_primary(
    run: PriceDiscoveryPredictionRun,
    *,
    implementation_path: str | Path,
    corpus_certificate: Mapping[str, object],
    progress: _ProgressCallback | None = None,
) -> dict[str, object]:
    """Evaluate the exact primary layers and apply all frozen gates.

    Args:
        run: Validated prediction run containing both fixed primary layers.
        implementation_path: Registered Round 72 implementation contract file.
        corpus_certificate: Verified source population certificate matching
            the retained inventory.
        progress: Optional phase-name and progress-details callback.

    Returns:
        Hash-bound primary model, comparison, resampling and non-authoritative
        gate report.

    Raises:
        ValueError: The prediction run, corpus, implementation or gate contract differs.
    """

    if not isinstance(run, PriceDiscoveryPredictionRun):
        raise ValueError("Round 72 evaluation requires a registered prediction run")
    if progress is not None and not callable(progress):
        raise ValueError("Round 72 progress must be callable")
    if run.feature_layers != PRIMARY_FEATURE_LAYERS:
        raise ValueError("Round 72 primary evaluation requires both frozen primary layers")
    implementation = load_round72_implementation(implementation_path)
    if implementation["implementation_sha256"] != run.implementation_sha256:
        raise ValueError("Round 72 model run and implementation identities differ")
    certificate, certificate_sha256 = _validated_corpus_certificate(
        corpus_certificate,
        inventory_sha256=implementation["inventory_sha256"],
    )
    evaluation = implementation.get("evaluation_contract")
    if not isinstance(evaluation, dict):
        raise ValueError("Round 72 evaluation contract is missing")
    permutation_draws = evaluation.get("permutation_draws")
    bootstrap_draws = evaluation.get("bootstrap_draws")
    if (
        type(permutation_draws) is not int
        or type(bootstrap_draws) is not int
        or permutation_draws != 10_000
        or bootstrap_draws != 10_000
    ):
        raise ValueError("Round 72 resampling counts differ")
    family = _family_keys()
    family_index = {key: index for index, key in enumerate(family)}
    family_cardinality = evaluation.get("fdr_family_cardinality")
    if type(family_cardinality) is not int or len(family) != family_cardinality:
        raise ValueError("Round 72 FDR family cardinality differs")
    run.validate()
    groups = _paired_fold_groups(run)

    layer_reports: list[dict[str, object]] = []
    comparisons: list[dict[str, object]] = []
    report_by_key: dict[tuple[str, int, str, str], dict[str, object]] = {}
    total_groups = len(FLOW_SYMBOLS) * len(HORIZONS_SECONDS) * len(
        PRIMARY_FEATURE_LAYERS
    ) * len(PRICE_DISCOVERY_HEADS)
    completed = 0
    for symbol in FLOW_SYMBOLS:
        for horizon in HORIZONS_SECONDS:
            cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}
            for layer in PRIMARY_FEATURE_LAYERS:
                for head in PRICE_DISCOVERY_HEADS:
                    blocks = groups[(symbol, horizon, layer, head)]
                    if head == "binary_direction":
                        first_seed = ROUND72_SEED + family_index[
                            (symbol, horizon, head, "log_loss")
                        ]
                        second_seed = ROUND72_SEED + family_index[
                            (symbol, horizon, head, "brier_score")
                        ]
                        report, arrays = _binary_layer_report(
                            blocks,
                            bootstrap_draws=bootstrap_draws,
                            balanced_seed=first_seed,
                            mcc_seed=second_seed,
                        )
                    else:
                        seed = ROUND72_SEED + family_index[
                            (symbol, horizon, head, "mean_squared_error")
                        ]
                        report, arrays = _continuous_layer_report(
                            blocks,
                            bootstrap_draws=bootstrap_draws,
                            spearman_seed=seed,
                        )
                    complete_report = {
                        "symbol": symbol,
                        "horizon_seconds": horizon,
                        "feature_layer": layer,
                        "head": head,
                        **report,
                    }
                    layer_reports.append(complete_report)
                    cache[(layer, head)] = {
                        name: arrays[name]
                        for name in (*PRIMARY_LOSS_METRICS[head], "utc_day")
                    }
                    del arrays
                    report_by_key[(symbol, horizon, layer, head)] = complete_report
                    completed += 1
                    if progress:
                        progress(
                            "price_discovery_group_evaluated",
                            {
                                "symbol": symbol,
                                "horizon_seconds": horizon,
                                "feature_layer": layer,
                                "head": head,
                                "completed_groups": completed,
                                "total_groups": total_groups,
                            },
                        )

            for head in PRICE_DISCOVERY_HEADS:
                for metric in PRIMARY_LOSS_METRICS[head]:
                    key = (symbol, horizon, head, metric)
                    comparisons.append(
                        _feature_comparison(
                            cache[("perpetual_only", head)],
                            cache[("spot_perpetual", head)],
                            key=key,
                            index=family_index[key],
                            permutation_draws=permutation_draws,
                        )
                    )
            cache.clear()
    q_values = benjamini_hochberg_q_values(
        [float(value["one_sided_p_value"]) for value in comparisons]
    )
    feature_gate_passed = True
    for comparison, q_value in zip(comparisons, q_values, strict=True):
        comparison["q_value"] = float(q_value)
        relative = comparison["relative_improvement"]
        comparison["passed"] = bool(
            relative is not None
            and float(relative) >= 0.001
            and float(q_value) <= 0.05
        )
        feature_gate_passed = feature_gate_passed and bool(comparison["passed"])

    components: list[dict[str, object]] = []
    all_predictive_components = True
    for symbol in FLOW_SYMBOLS:
        for horizon in HORIZONS_SECONDS:
            binary = report_by_key[
                (symbol, horizon, "spot_perpetual", "binary_direction")
            ]
            continuous = report_by_key[
                (symbol, horizon, "spot_perpetual", "continuous_return_bps")
            ]
            reasons = _component_reasons(binary, continuous)
            passed = not reasons
            all_predictive_components = all_predictive_components and passed
            components.append(
                {
                    "symbol": symbol,
                    "horizon_seconds": horizon,
                    "passed": passed,
                    "reasons": reasons,
                }
            )
    passed = bool(feature_gate_passed and all_predictive_components)
    without_hash: dict[str, object] = {
        "schema_version": PRICE_DISCOVERY_EVALUATION_SCHEMA,
        "implementation_sha256": run.implementation_sha256,
        "dataset_bundle_sha256": run.dataset_bundle_sha256,
        "model_run_sha256": run.run_sha256,
        "corpus_certificate": certificate,
        "corpus_certificate_sha256": certificate_sha256,
        "backend": {
            "requested": run.backend_requested,
            "kind": run.backend_kind,
            "device": run.backend_device,
            "lightgbm_version": run.lightgbm_version,
        },
        "scope": {
            "symbols": list(FLOW_SYMBOLS),
            "horizons_seconds": list(HORIZONS_SECONDS),
            "feature_layers": list(PRIMARY_FEATURE_LAYERS),
            "heads": list(PRICE_DISCOVERY_HEADS),
            "terminal_holdout_read": False,
            "development_last_month": "2026-03",
            "terminal_months_excluded": ["2026-04", "2026-05", "2026-06"],
            "profit_or_execution_target": False,
        },
        "resampling": {
            "permutation_draws": permutation_draws,
            "bootstrap_draws": bootstrap_draws,
            "seed": ROUND72_SEED,
            "unit": "UTC day",
        },
        "models": _model_summaries(run),
        "layer_reports": layer_reports,
        "feature_comparisons": comparisons,
        "feature_increment_gate_passed": feature_gate_passed,
        "symbol_horizon_components": components,
        "primary_gate_passed": passed,
        "decision": (
            "open_frozen_terminal_holdout"
            if passed
            else "reject_round_072_price_discovery"
        ),
        "profitability_claim": False,
        "execution_or_fill_claim": False,
        "trading_authority": False,
        "leverage_authority": False,
    }
    report = {**without_hash, "report_sha256": _canonical_sha256(without_hash)}
    validate_price_discovery_evaluation(report)
    return report


def validate_price_discovery_evaluation(report: dict[str, object]) -> None:
    """Validate the frozen report population and non-authoritative gate contract.

    Args:
        report: Candidate Round 72 evaluation report. This consistency check does
            not reproduce underlying prediction or corpus populations.

    Raises:
        ValueError: Schema, population cardinality, component keys, gate result
            or authority declarations differ.
    """

    if not isinstance(report, dict):
        raise ValueError("Round 72 evaluation report must be an object")
    canonical = dict(report)
    observed_hash = canonical.pop("report_sha256", "")
    if not _is_native_sha256(observed_hash):
        raise ValueError("Round 72 evaluation report fingerprint is invalid")
    try:
        matches = observed_hash == _canonical_sha256(canonical)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Round 72 evaluation report fields are invalid") from exc
    if not matches or report.get("schema_version") != PRICE_DISCOVERY_EVALUATION_SCHEMA:
        raise ValueError("Round 72 evaluation report fingerprint or schema differs")
    if any(
        not _is_native_sha256(report.get(name))
        for name in (
            "implementation_sha256",
            "dataset_bundle_sha256",
            "model_run_sha256",
            "corpus_certificate_sha256",
        )
    ):
        raise ValueError("Round 72 evaluation source identities differ")
    raw_certificate = report.get("corpus_certificate")
    if not isinstance(raw_certificate, dict):
        raise ValueError("Round 72 evaluation corpus certificate is missing")
    _, certificate_sha256 = _validated_corpus_certificate(
        raw_certificate, inventory_sha256=raw_certificate.get("inventory_sha256")
    )
    if report.get("corpus_certificate_sha256") != certificate_sha256:
        raise ValueError("Round 72 evaluation certificate fingerprint differs")
    expected_scope = {
        "symbols": list(FLOW_SYMBOLS),
        "horizons_seconds": list(HORIZONS_SECONDS),
        "feature_layers": list(PRIMARY_FEATURE_LAYERS),
        "heads": list(PRICE_DISCOVERY_HEADS),
        "terminal_holdout_read": False,
        "development_last_month": "2026-03",
        "terminal_months_excluded": ["2026-04", "2026-05", "2026-06"],
        "profit_or_execution_target": False,
    }
    expected_resampling = {
        "permutation_draws": 10_000,
        "bootstrap_draws": 10_000,
        "seed": ROUND72_SEED,
        "unit": "UTC day",
    }
    backend = report.get("backend")
    if (
        _canonical_json(report.get("scope")) != _canonical_json(expected_scope)
        or _canonical_json(report.get("resampling"))
        != _canonical_json(expected_resampling)
        or not isinstance(backend, dict)
        or any(
            type(backend.get(name)) is not str or not backend[name].strip()
            for name in ("requested", "kind", "device", "lightgbm_version")
        )
        or backend["kind"] not in SUPPORTED_LIGHTGBM_BACKEND_KINDS
        or any(
            report.get(name) is not False
            for name in (
                "profitability_claim",
                "execution_or_fill_claim",
                "trading_authority",
                "leverage_authority",
            )
        )
    ):
        raise ValueError("Round 72 evaluation report scope or authority differs")
    family = _family_keys()
    family_index = {key: index for index, key in enumerate(family)}
    component_keys = tuple(
        (symbol, horizon) for symbol in FLOW_SYMBOLS for horizon in HORIZONS_SECONDS
    )
    layer_keys = tuple(
        (symbol, horizon, layer, head)
        for symbol, horizon in component_keys
        for layer in PRIMARY_FEATURE_LAYERS
        for head in PRICE_DISCOVERY_HEADS
    )
    comparison_keys = tuple((index, *key) for index, key in enumerate(family))
    model_keys = tuple((*key, fold) for key in layer_keys for fold in range(1, 7))
    components = _ordered_report_rows(
        report.get("symbol_horizon_components"),
        ("symbol", "horizon_seconds"),
        component_keys,
    )
    comparisons = _ordered_report_rows(
        report.get("feature_comparisons"),
        ("family_index", "symbol", "horizon_seconds", "head", "metric"),
        comparison_keys,
    )
    layers = _ordered_report_rows(
        report.get("layer_reports"),
        ("symbol", "horizon_seconds", "feature_layer", "head"),
        layer_keys,
    )
    models = _ordered_report_rows(
        report.get("models"),
        ("symbol", "horizon_seconds", "feature_layer", "head", "fold"),
        model_keys,
    )
    by_layer = dict(zip(layer_keys, layers, strict=True))
    for index, (key, layer) in enumerate(zip(layer_keys, layers, strict=True)):
        rows = _report_count(layer.get("rows"))
        utc_days = _report_count(layer.get("utc_days"), maximum=rows)
        metrics = layer.get("metrics")
        folds = _ordered_report_rows(
            layer.get("folds"), ("fold",), tuple((fold,) for fold in range(1, 7))
        )
        group = models[index * 6 : (index + 1) * 6]
        for model, fold in zip(group, folds, strict=True):
            for name in (
                "training_rows",
                "tuning_rows",
                "test_rows",
                "stress_test_rows",
                "best_iteration",
                "model_bytes",
            ):
                _report_count(model.get(name))
            calibration = _report_number(model.get("calibration_value"))
            lower_calibration = 0.25 if key[-1] == "binary_direction" else 0.0
            if (
                _report_count(fold.get("rows")) != model["test_rows"]
                or model["best_iteration"] > 256
                or not lower_calibration <= calibration <= 4.0
                or (model.get("calibration_retained") is False and calibration != 1.0)
                or not _is_native_sha256(model.get("model_sha256"))
                or not _is_native_sha256(model.get("prediction_sha256"))
                or type(model.get("calibration_retained")) is not bool
                or not 0.0
                <= _report_number(
                    model.get("reload_max_absolute_prediction_difference")
                )
                <= 1e-12
            ):
                raise ValueError(
                    "Round 72 evaluation model and layer populations differ"
                )
        if (
            not isinstance(metrics, dict)
            or _report_count(metrics.get("rows")) != rows
            or sum(model["test_rows"] for model in group) != rows
            or (
                key[-1] == "binary_direction"
                and _report_count(layer.get("stress_rows"))
                != sum(model["stress_test_rows"] for model in group)
            )
        ):
            raise ValueError("Round 72 evaluation layer population differs")
        symbol, horizon, _, head = key
        if head == "binary_direction":
            _validate_binary_layer_metrics(layer, folds, rows)
            seeds = {
                "balanced_accuracy": ROUND72_SEED
                + family_index[(symbol, horizon, head, "log_loss")],
                "MCC": ROUND72_SEED
                + family_index[(symbol, horizon, head, "brier_score")],
            }
        else:
            _validate_continuous_layer_metrics(layer, folds, rows)
            seeds = {
                "Spearman": ROUND72_SEED
                + family_index[(symbol, horizon, head, "mean_squared_error")]
            }
        _validate_layer_bootstrap(layer, seeds, utc_days)
    expected_run = _run_fingerprint(
        schema_version=PRICE_DISCOVERY_MODEL_RUN_SCHEMA,
        implementation_sha256=report["implementation_sha256"],
        dataset_bundle_sha256=report["dataset_bundle_sha256"],
        feature_layers=PRIMARY_FEATURE_LAYERS,
        backend_requested=backend["requested"],
        backend_kind=backend["kind"],
        backend_device=backend["device"],
        lightgbm_version=backend["lightgbm_version"],
        block_sha256=[model["prediction_sha256"] for model in models],
        claims={
            "profitability": report["profitability_claim"],
            "execution_or_fill": report["execution_or_fill_claim"],
            "trading_authority": report["trading_authority"],
        },
    )
    if report["model_run_sha256"] != expected_run:
        raise ValueError("Round 72 evaluation model run fingerprint differs")
    p_values = []
    for index, ((symbol, horizon, head, metric), comparison) in enumerate(
        zip(family, comparisons, strict=True)
    ):
        baseline = by_layer[(symbol, horizon, "perpetual_only", head)]
        challenger = by_layer[(symbol, horizon, "spot_perpetual", head)]
        baseline_mean = _report_number(comparison.get("baseline_mean_loss"))
        challenger_mean = _report_number(comparison.get("challenger_mean_loss"))
        p_value = _report_number(comparison.get("one_sided_p_value"))
        q_value = _report_number(comparison.get("q_value"))
        relative = comparison.get("relative_improvement")
        expected_relative = (
            (baseline_mean - challenger_mean) / baseline_mean
            if baseline_mean > 0.0
            else None
        )
        if relative is not None:
            relative = _report_number(relative)
        if (
            min(baseline_mean, challenger_mean) < 0.0
            or baseline_mean != _report_number(baseline["metrics"].get(metric))
            or challenger_mean != _report_number(challenger["metrics"].get(metric))
            or _report_number(comparison.get("mean_loss_difference"))
            != challenger_mean - baseline_mean
            or relative != expected_relative
            or comparison.get("degenerate_baseline") is not (baseline_mean == 0.0)
            or not 0.0 < p_value <= 1.0
            or p_value != round(p_value * 10_001) / 10_001
            or not 0.0 <= q_value <= 1.0
            or (baseline_mean == 0.0 and p_value != 1.0)
            or _report_count(comparison.get("rows")) != baseline["rows"]
            or baseline["rows"] != challenger["rows"]
            or _report_count(comparison.get("blocks")) != baseline["utc_days"]
            or baseline["utc_days"] != challenger["utc_days"]
            or _report_count(comparison.get("permutation_draws")) != 10_000
            or _report_count(comparison.get("seed")) != ROUND72_SEED + index
            or comparison.get("passed")
            is not bool(relative is not None and relative >= 0.001 and q_value <= 0.05)
        ):
            raise ValueError("Round 72 evaluation comparison evidence differs")
        p_values.append(p_value)
    q_values = benjamini_hochberg_q_values(p_values)
    if any(
        comparison["q_value"] != float(q)
        for comparison, q in zip(comparisons, q_values, strict=True)
    ):
        raise ValueError("Round 72 evaluation adjusted p-values differ")
    feature_gate = all(comparison["passed"] is True for comparison in comparisons)
    if report.get("feature_increment_gate_passed") is not feature_gate:
        raise ValueError("Round 72 evaluation feature gate differs")
    for (symbol, horizon), component in zip(component_keys, components, strict=True):
        reasons = _component_reasons(
            by_layer[(symbol, horizon, "spot_perpetual", "binary_direction")],
            by_layer[(symbol, horizon, "spot_perpetual", "continuous_return_bps")],
        )
        if component.get("reasons") != reasons or component.get("passed") is not (
            not reasons
        ):
            raise ValueError("Round 72 evaluation component gate differs")
    passed = feature_gate and all(
        component["passed"] is True for component in components
    )
    if report.get("primary_gate_passed") is not passed or report.get("decision") != (
        "open_frozen_terminal_holdout" if passed else "reject_round_072_price_discovery"
    ):
        raise ValueError("Round 72 evaluation decision differs")



__all__ = [
    "PRICE_DISCOVERY_EVALUATION_SCHEMA",
    "binary_loss_rows",
    "binary_predictive_metrics",
    "continuous_loss_rows",
    "continuous_predictive_metrics",
    "day_block_bootstrap_lower",
    "day_metric_values",
    "evaluate_price_discovery_primary",
    "spearman_rank_correlation",
    "validate_price_discovery_evaluation",
]
