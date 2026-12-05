"""Bounded probability calibration shared by research model families."""

from __future__ import annotations

import math

import numpy as np


def _real_calibration_array(
    value: np.ndarray, label: str, *, allow_bool: bool = False
) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.ndim == 0
        or value.dtype.kind not in ("fiub" if allow_bool else "fiu")
        or np.ma.is_masked(value)
    ):
        raise ValueError(label)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        numeric = np.asarray(value, dtype=np.float64)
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

    Returns:
        Fitted slope in [0.05, 10] and intercept in [-10, 10].

    Raises:
        ValueError: Arrays, weights or class support are invalid.
    """

    label = "probability calibration arrays are inconsistent"
    values = _clipped_probabilities(probabilities, label)
    outcomes = _real_calibration_array(labels, label, allow_bool=True)
    observation_weights = (
        np.ones_like(outcomes)
        if sample_weights is None
        else _real_calibration_array(sample_weights, label).copy()
    )
    if (
        values.shape != outcomes.shape
        or observation_weights.shape != outcomes.shape
        or values.ndim != 1
        or not np.all(np.isin(labels, (0, 1)))
        or np.any(observation_weights <= 0.0)
    ):
        raise ValueError(label)
    if min(int(np.sum(outcomes == 0.0)), int(np.sum(outcomes == 1.0))) < 2:
        raise ValueError("probability calibration requires both outcomes")
    observation_weights *= len(observation_weights) / np.sum(observation_weights)
    logits = np.log(values / (1.0 - values))
    slope = 1.0
    base_rate = float(
        np.clip(
            np.average(outcomes, weights=observation_weights),
            1e-6,
            1.0 - 1e-6,
        )
    )
    mean_logit = float(np.average(logits, weights=observation_weights))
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
        return float(
            np.sum(
                observation_weights
                * (np.logaddexp(0.0, linear) - outcomes * linear)
            )
            + 0.5 * regularization * (candidate_slope - 1.0) ** 2
            + 0.5 * intercept_regularization * candidate_intercept**2
        )

    for _ in range(100):
        linear = slope * logits + intercept
        fitted = np.exp(-np.logaddexp(0.0, -linear))
        residual = observation_weights * (fitted - outcomes)
        weights = observation_weights * np.maximum(fitted * (1.0 - fitted), 1e-8)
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
