"""Shared native specification admission for path-bounded payoff labels."""

from __future__ import annotations

import math
import sys

import numpy as np


def _finite_native_number(value: object) -> bool:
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


def _exact_payoff_clock(value: np.ndarray, label: str) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != 1
        or value.dtype.kind not in "iu"
        or np.ma.is_masked(value)
        or value.size == 0
        or np.any(value < 0)
        or np.any(value > np.iinfo(np.int64).max)
        or np.any(value[1:] <= value[:-1])
    ):
        raise ValueError(f"{label} decision clock is invalid")
    return np.asarray(value, dtype=np.int64)


def _require_payoff_source_digest(value: str, label: str) -> None:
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
