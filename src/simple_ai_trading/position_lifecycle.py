"""Shared position-exit decisions for backtest, paper, and live execution."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .market_data import parse_market_amount, parse_market_integer


@dataclass(frozen=True)
class PositionExitDecision:
    """Deterministic exit decision for an already-open position.

    Unavailable price field names distinguish unqualified observations from
    valid zero returns or intentionally disabled price barriers.
    """

    should_close: bool
    reason: str
    flat_signal_streak: int
    bars_held: int
    reverse_signal: bool
    time_limit_reached: bool
    unavailable_price_fields: tuple[str, ...] = ()


def _nonnegative_count(value: object, field: str) -> int:
    parsed = parse_market_integer(value, field=field)
    if parsed < 0:
        raise ValueError(f"{field} must be nonnegative")
    return parsed


def _direction(value: object, field: str) -> int:
    direction = parse_market_integer(value, field=field)
    if direction not in (-1, 0, 1):
        raise ValueError(f"{field} must be -1, 0 or 1")
    return direction


def _price_metric(value: object, *, nonnegative: bool) -> float | None:
    if type(value) is float:
        return (
            value
            if math.isfinite(value) and (not nonnegative or value >= 0.0)
            else None
        )
    try:
        amount = parse_market_amount(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return None if nonnegative and amount < 0.0 else amount


def evaluate_position_exit(
    *,
    position_side: int,
    signal_direction: int,
    current_pnl_pct: float,
    bars_held: int,
    flat_signal_streak: int,
    stop_loss_pct: float,
    take_profit_pct: float,
    min_position_hold_bars: int = 0,
    flat_signal_exit_grace_bars: int = 0,
    max_position_hold_bars: int = 0,
    allow_flat_signal_exit: bool = True,
) -> PositionExitDecision:
    """Evaluate one open-position observation with the established exit priority.

    Args:
        position_side: Exact position direction, -1, 0 or 1.
        signal_direction: Exact observed signal direction, -1, 0 or 1.
        current_pnl_pct: Observed return fraction, negative for loss.
        bars_held: Exact nonnegative number of elapsed holding bars.
        flat_signal_streak: Exact nonnegative preceding neutral-signal count.
        stop_loss_pct: Nonnegative loss barrier as a return fraction; zero disables.
        take_profit_pct: Nonnegative profit barrier as a return fraction; zero disables.
        min_position_hold_bars: Minimum bars before a neutral-signal exit.
        flat_signal_exit_grace_bars: Neutral signals tolerated before that exit.
        max_position_hold_bars: Maximum holding bars; zero disables the time limit.
        allow_flat_signal_exit: Whether neutral-signal exits are permitted.

    Returns:
        Exit decision, normalized counters, reverse/time-limit observations and
        any unavailable price fields. Invalid price evidence does not imply a
        price-barrier hit; independent reverse, time and neutral exits still apply.

    Raises:
        ValueError: A direction, count or state flag is not an exact valid value.
    """
    side = _direction(position_side, "position direction")
    signal = _direction(signal_direction, "signal direction")
    held = _nonnegative_count(bars_held, "bars held")
    streak = _nonnegative_count(flat_signal_streak, "flat signal streak")
    min_hold = _nonnegative_count(min_position_hold_bars, "minimum hold")
    grace = _nonnegative_count(flat_signal_exit_grace_bars, "flat signal grace")
    max_hold = _nonnegative_count(max_position_hold_bars, "maximum hold")
    if type(allow_flat_signal_exit) is not bool:
        raise ValueError("allow flat signal exit must be boolean")
    if signal == 0:
        if streak == (1 << 63) - 1:
            raise ValueError("flat signal streak exceeds the signed 64-bit range")
        streak += 1
    else:
        streak = 0
    stop = _price_metric(stop_loss_pct, nonnegative=True)
    take = _price_metric(take_profit_pct, nonnegative=True)
    pnl = _price_metric(current_pnl_pct, nonnegative=False)
    unavailable = ()
    if pnl is None or stop is None or take is None:
        unavailable = tuple(
            name
            for name, metric in (
                ("current_pnl_pct", pnl),
                ("stop_loss_pct", stop),
                ("take_profit_pct", take),
            )
            if metric is None
        )
    reverse = side != 0 and signal == -side
    time_limit = side != 0 and max_hold > 0 and held >= max_hold

    reason = ""
    if (
        side != 0
        and pnl is not None
        and take is not None
        and take > 0.0
        and pnl >= take
    ):
        reason = "take_profit_close"
    elif (
        side != 0
        and pnl is not None
        and stop is not None
        and stop > 0.0
        and pnl <= -stop
    ):
        reason = "stop_loss_close"
    elif reverse:
        reason = "signal_reverse"
    elif time_limit:
        reason = "time_limit"
    elif (
        side != 0
        and allow_flat_signal_exit
        and signal == 0
        and held >= min_hold
        and streak > grace
    ):
        reason = "signal_flat"

    return PositionExitDecision(
        should_close=bool(reason),
        reason=reason,
        flat_signal_streak=streak,
        bars_held=held,
        reverse_signal=reverse,
        time_limit_reached=time_limit,
        unavailable_price_fields=unavailable,
    )


__all__ = ["PositionExitDecision", "evaluate_position_exit"]
