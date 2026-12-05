"""Pure local validation for source grading observation windows."""

from __future__ import annotations

import math

from .market_data import parse_market_amount, parse_market_integer


def validate_source_grading_hours(value: object) -> float:
    """Validate a positive representable grade observation window.

    Args:
        value: Requested window duration in hours.

    Returns:
        Finite positive hour count.

    Raises:
        ValueError: The duration is invalid or exceeds the storage range.
    """
    hours = parse_market_amount(value)
    milliseconds = hours * 3_600_000
    if hours <= 0 or not math.isfinite(milliseconds):
        raise ValueError("source grading window must be finite and positive")
    parse_market_integer(int(milliseconds), field="grade window duration")
    return hours


def source_grading_window(now_ms: object, window_hours: object) -> tuple[int, int]:
    """Resolve the exact inclusive source observation window.

    Args:
        now_ms: UTC window end in milliseconds.
        window_hours: Requested positive duration in hours.

    Returns:
        Nonnegative start and end clocks. The established minimum observation
        window is one minute, bounded at the start of the epoch.

    Raises:
        ValueError: A clock or requested duration is invalid.
    """
    now = parse_market_integer(now_ms, field="grade window end")
    if now < 0:
        raise ValueError("grade window end must be nonnegative")
    hours = validate_source_grading_hours(window_hours)
    window_ms = max(60_000, int(hours * 3_600_000))
    return max(0, now - window_ms), now
