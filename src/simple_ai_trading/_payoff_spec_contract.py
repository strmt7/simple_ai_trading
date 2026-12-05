"""Shared native specification admission for path-bounded payoff labels."""

from __future__ import annotations

import math
import sys

import numpy as np


def _finite_native_number(value: object) -> bool:
    """Identify a finite Python-native scalar representable within float64 bounds.

    Args:
        value: Supplied scalar object, without coercion.

    Returns:
        Whether the value is a native integer or float within finite binary64
        bounds.
    """
    return (
        type(value) in (int, float)
        and -sys.float_info.max <= value <= sys.float_info.max
    )


def _validate_stop_width_spec(
    *,
    horizon_minutes: int,
    volatility_multiple: float,
    minimum_stop_bps: float,
    maximum_stop_bps: float,
    execution_charge_bps: float,
    label: str,
) -> None:
    """Validate native representable stop-width and execution-cost inputs.

    Args:
        horizon_minutes: Positive native integer horizon in signed-int16 range.
        volatility_multiple: Positive finite volatility scaling multiplier.
        minimum_stop_bps: Positive minimum stop width in basis points, above
            execution charge.
        maximum_stop_bps: Finite maximum stop width in basis points.
        execution_charge_bps: Nonnegative finite round-trip charge in basis
            points.
        label: Caller domain label for validation errors.

    Raises:
        ValueError: Specification inputs are invalid or stop widths cannot fit
            float32.
    """
    if (
        type(horizon_minutes) is not int
        or not 0 < horizon_minutes <= np.iinfo(np.int16).max
    ):
        raise ValueError(f"{label} horizon must fit positive signed 16-bit storage")
    if not all(
        _finite_native_number(value)
        for value in (
            volatility_multiple,
            minimum_stop_bps,
            maximum_stop_bps,
            execution_charge_bps,
        )
    ):
        raise ValueError(f"{label} specification requires finite native numbers")
    if volatility_multiple <= 0.0:
        raise ValueError(f"{label} volatility multiple must be positive")
    if execution_charge_bps < 0.0:
        raise ValueError(f"{label} round-trip execution charge must be nonnegative")
    if minimum_stop_bps <= execution_charge_bps:
        raise ValueError(
            f"{label} minimum stop must exceed the round-trip execution charge"
        )
    if maximum_stop_bps < minimum_stop_bps:
        raise ValueError(f"{label} maximum stop must not be below the minimum stop")
    if (
        maximum_stop_bps > float(np.finfo(np.float32).max)
        or np.float32(minimum_stop_bps) <= 0.0
    ):
        raise ValueError(f"{label} stop widths must fit positive float32 storage")


def _require_payoff_source_digest(value: str, label: str) -> None:
    """Admit an exact retained source SHA-256 certificate digest.

    Args:
        value: Native lowercase hexadecimal digest string.
        label: Caller domain label for validation errors.

    Raises:
        ValueError: The digest is not a native 64-character lowercase
            hexadecimal string.
    """
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} source digest is invalid")


def _bounded_stop_widths(
    volatility: np.ndarray,
    *,
    shape: tuple[int, int],
    horizon_minutes: int,
    volatility_multiple: float,
    minimum_stop_bps: float,
    maximum_stop_bps: float,
    label: str,
) -> np.ndarray:
    """Compute the frozen clipped path-payoff width law.

    Args:
        volatility: Actual aligned nonnegative real volatility grid in basis
            points.
        shape: Required time-by-symbol grid shape.
        horizon_minutes: Previously validated positive horizon in minutes.
        volatility_multiple: Previously validated positive volatility
            multiplier.
        minimum_stop_bps: Previously validated minimum stop width.
        maximum_stop_bps: Previously validated maximum stop width.
        label: Caller domain label for validation errors.

    Returns:
        Float64 width array clipped to the supplied minimum and maximum.

    Raises:
        ValueError: Actual volatility evidence is masked, nonfinite or
            misaligned.
    """
    if (
        not isinstance(volatility, np.ndarray)
        or volatility.shape != shape
        or volatility.dtype.kind not in "fiu"
        or np.ma.is_masked(volatility)
    ):
        raise ValueError(f"{label} volatility evidence is invalid")
    with np.errstate(over="ignore", invalid="ignore"):
        numeric = np.asarray(volatility, dtype=np.float64)
        if not np.isfinite(numeric).all() or np.any(numeric < 0.0):
            raise ValueError(f"{label} volatility evidence is invalid")
        return np.clip(
            numeric * math.sqrt(float(horizon_minutes)) * volatility_multiple,
            minimum_stop_bps,
            maximum_stop_bps,
        )
