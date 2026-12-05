"""Bounded probability calibration shared by research model families."""

from __future__ import annotations

import math

import numpy as np


def _real_calibration_array(
    value: np.ndarray,
    label: str,
    *,
    allow_bool: bool = False,
    dtype: type | None = np.float64,
) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.ndim == 0
        or value.dtype.kind not in ("fiub" if allow_bool else "fiu")
        or np.ma.is_masked(value)
    ):
        raise ValueError(label)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        numeric = np.asarray(value, dtype=dtype)
    if not np.all(np.isfinite(numeric)):
        raise ValueError(label)
    return numeric


def _clipped_probabilities(probabilities: np.ndarray, label: str) -> np.ndarray:
    values = _real_calibration_array(probabilities, label)
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError(label)
    return np.clip(values, 1e-6, 1.0 - 1e-6)


def _calibration_parameters(calibration: tuple[float, float]) -> tuple[float, float]:
    label = "Platt calibration parameters are invalid"
    if (
        not isinstance(calibration, tuple)
        or len(calibration) != 2
        or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            for value in calibration
        )
    ):
        raise ValueError(label)
    try:
        slope, intercept = map(float, calibration)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(label) from exc
    if (
        not math.isfinite(slope)
        or not math.isfinite(intercept)
        or not 0.05 <= slope <= 10.0
        or not -10.0 <= intercept <= 10.0
    ):
        raise ValueError(label)
    return slope, intercept


def apply_platt_scaling(
    probabilities: np.ndarray,
    calibration: tuple[float, float],
) -> np.ndarray:
    """Apply a bounded affine transform in log-odds space.

    Args:
        probabilities: Actual finite real probability array in [0, 1], clipped away from endpoints.
        calibration: Fitted (slope, intercept) in the frozen parameter bounds.

    Returns:
        Calibrated probabilities, preserving the input array shape.

    Raises:
        ValueError: Probability evidence or calibration parameters are invalid.
    """

    values = _clipped_probabilities(
        probabilities, "probability calibration arrays are inconsistent"
    )
    slope, intercept = _calibration_parameters(calibration)
    logits = np.log(values / (1.0 - values))
    scaled = np.clip(slope * logits + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-scaled))


def _normalize_calibration_weights(weights: np.ndarray) -> np.ndarray:
    count = len(weights)
    peak = float(np.max(weights))
    minimum = float(np.min(weights))
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        factor = count / np.sum(weights)
        if (
            math.isfinite(factor)
            and factor > 0.0
            and minimum * factor > 0.0
            and math.isfinite(peak * factor)
        ):
            # Preserve the existing operation order for ordinary evidence.
            weights *= factor
            return weights
        # The relative mean is representable without summing huge raw weights.
        relative_mean = np.sum(weights / peak) / count
        divisor = peak * relative_mean
        weights /= divisor
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("probability calibration weights cannot be represented")
    return weights


def fit_platt_scaling(
    probabilities: np.ndarray,
    labels: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Fit bounded, optionally weighted Platt scaling with damped Newton steps.

    Args:
        probabilities: One-dimensional finite real probabilities in [0, 1], clipped at the endpoints.
        labels: Aligned actual binary outcomes with at least two examples per class.
        sample_weights: Optional aligned unmasked finite positive real observation weights.
            Their normalized relative weights must remain representable.

    Returns:
        Fitted slope in [0.05, 10] and intercept in [-10, 10].

    Raises:
        ValueError: Arrays, weights or class support are invalid.
    """

    label = "probability calibration arrays are inconsistent"
    values = _clipped_probabilities(probabilities, label)
    outcomes = _real_calibration_array(labels, label, allow_bool=True)
    observation_weights = (
        None
        if sample_weights is None
        else _real_calibration_array(sample_weights, label).copy()
    )
    if (
        values.shape != outcomes.shape
        or values.ndim != 1
        or not np.all(np.isin(labels, (0, 1)))
        or (
            observation_weights is not None
            and (
                observation_weights.shape != outcomes.shape
                or np.any(observation_weights <= 0.0)
            )
        )
    ):
        raise ValueError(label)
    if min(int(np.sum(outcomes == 0.0)), int(np.sum(outcomes == 1.0))) < 2:
        raise ValueError("probability calibration requires both outcomes")
    if observation_weights is not None:
        observation_weights = _normalize_calibration_weights(observation_weights)
    logits = np.log(values / (1.0 - values))
    slope = 1.0
    base_rate = float(
        np.clip(
            np.mean(outcomes)
            if observation_weights is None
            else np.average(outcomes, weights=observation_weights),
            1e-6,
            1.0 - 1e-6,
        )
    )
    mean_logit = float(
        np.mean(logits)
        if observation_weights is None
        else np.average(logits, weights=observation_weights)
    )
    intercept = float(
        np.clip(
            math.log(base_rate / (1.0 - base_rate)) - mean_logit,
            -10.0,
            10.0,
        )
    )
    regularization = 1e-3 * len(values)
    intercept_regularization = 0.01 * regularization

    def objective(candidate_slope: float, candidate_intercept: float) -> float:
        linear = candidate_slope * logits + candidate_intercept
        losses = np.logaddexp(0.0, linear) - outcomes * linear
        if observation_weights is not None:
            losses = observation_weights * losses
        return float(
            np.sum(losses)
            + 0.5 * regularization * (candidate_slope - 1.0) ** 2
            + 0.5 * intercept_regularization * candidate_intercept**2
        )

    for _ in range(100):
        linear = slope * logits + intercept
        fitted = np.exp(-np.logaddexp(0.0, -linear))
        residual = fitted - outcomes
        weights = np.maximum(fitted * (1.0 - fitted), 1e-8)
        if observation_weights is not None:
            residual = observation_weights * residual
            weights = observation_weights * weights
        gradient = np.asarray(
            [
                np.sum(residual * logits) + regularization * (slope - 1.0),
                np.sum(residual) + intercept_regularization * intercept,
            ],
            dtype=np.float64,
        )
        hessian = np.asarray(
            [
                [
                    np.sum(weights * logits * logits) + regularization,
                    np.sum(weights * logits),
                ],
                [
                    np.sum(weights * logits),
                    np.sum(weights) + intercept_regularization,
                ],
            ],
            dtype=np.float64,
        )
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        current_objective = objective(slope, intercept)
        accepted_scale = 0.0
        for line_search_step in range(25):
            scale = 2.0 ** (-line_search_step)
            candidate_slope = float(np.clip(slope - scale * step[0], 0.05, 10.0))
            candidate_intercept = float(
                np.clip(intercept - scale * step[1], -10.0, 10.0)
            )
            if objective(candidate_slope, candidate_intercept) <= current_objective:
                slope = candidate_slope
                intercept = candidate_intercept
                accepted_scale = scale
                break
        if accepted_scale == 0.0 or float(
            np.max(np.abs(accepted_scale * step))
        ) < 1e-8:
            break
    return slope, intercept


__all__ = ["apply_platt_scaling", "fit_platt_scaling"]
