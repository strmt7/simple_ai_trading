"""Shared native specification admission for path-bounded payoff labels."""

from __future__ import annotations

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
