from __future__ import annotations

import pytest

from simple_ai_trading.position_lifecycle import evaluate_position_exit


def test_time_barrier_holds_through_neutral_signals_then_closes() -> None:
    before = evaluate_position_exit(
        position_side=1,
        signal_direction=0,
        current_pnl_pct=0.0002,
        bars_held=14,
        flat_signal_streak=13,
        stop_loss_pct=0.001,
        take_profit_pct=0.002,
        min_position_hold_bars=1,
        flat_signal_exit_grace_bars=15,
        max_position_hold_bars=15,
    )
    at_barrier = evaluate_position_exit(
        position_side=1,
        signal_direction=1,
        current_pnl_pct=0.0002,
        bars_held=15,
        flat_signal_streak=14,
        stop_loss_pct=0.001,
        take_profit_pct=0.002,
        min_position_hold_bars=1,
        flat_signal_exit_grace_bars=15,
        max_position_hold_bars=15,
    )

    assert before.should_close is False
    assert before.flat_signal_streak == 14
    assert at_barrier.should_close is True
    assert at_barrier.reason == "time_limit"
    assert at_barrier.time_limit_reached is True


@pytest.mark.parametrize(
    ("pnl", "signal", "reason"),
    [
        (-0.02, 1, "stop_loss_close"),
        (0.03, 1, "take_profit_close"),
        (0.0, -1, "signal_reverse"),
    ],
)
def test_hard_barriers_and_reverse_signal_can_close_before_time_limit(
    pnl: float,
    signal: int,
    reason: str,
) -> None:
    decision = evaluate_position_exit(
        position_side=1,
        signal_direction=signal,
        current_pnl_pct=pnl,
        bars_held=1,
        flat_signal_streak=0,
        stop_loss_pct=0.01,
        take_profit_pct=0.02,
        max_position_hold_bars=15,
    )

    assert decision.should_close is True
    assert decision.reason == reason


def test_legacy_flat_exit_and_disabled_flat_exit_are_explicit() -> None:
    enabled = evaluate_position_exit(
        position_side=-1,
        signal_direction=0,
        current_pnl_pct=0.0,
        bars_held=3,
        flat_signal_streak=2,
        stop_loss_pct=0.01,
        take_profit_pct=0.02,
        min_position_hold_bars=2,
        flat_signal_exit_grace_bars=2,
    )
    disabled = evaluate_position_exit(
        position_side=-1,
        signal_direction=0,
        current_pnl_pct=float("nan"),
        bars_held=3,
        flat_signal_streak=2,
        stop_loss_pct=-1.0,
        take_profit_pct=float("inf"),
        min_position_hold_bars=2,
        flat_signal_exit_grace_bars=2,
        allow_flat_signal_exit=False,
    )

    assert enabled.reason == "signal_flat"
    assert disabled.should_close is False
    assert disabled.flat_signal_streak == 3
    assert disabled.unavailable_price_fields == (
        "current_pnl_pct",
        "stop_loss_pct",
        "take_profit_pct",
    )


def _exit(**changes):
    options = dict(
        position_side=1,
        signal_direction=1,
        current_pnl_pct=0.0,
        bars_held=1,
        flat_signal_streak=0,
        stop_loss_pct=0.01,
        take_profit_pct=0.02,
    )
    options.update(changes)
    return evaluate_position_exit(**options)


@pytest.mark.parametrize("field", ["position_side", "signal_direction"])
@pytest.mark.parametrize("value", [True, -2, 2, 0.5, float("nan"), float("inf")])
def test_exit_rejects_invalid_directions(field, value):
    with pytest.raises(ValueError):
        _exit(**{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "bars_held",
        "flat_signal_streak",
        "min_position_hold_bars",
        "flat_signal_exit_grace_bars",
        "max_position_hold_bars",
    ],
)
@pytest.mark.parametrize("value", [True, -1, 1.5, float("inf"), 1 << 63])
def test_exit_rejects_invalid_counts_before_applying_any_barrier(field, value):
    with pytest.raises(ValueError):
        _exit(current_pnl_pct=-1.0, **{field: value})


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_exit_rejects_nonboolean_flat_exit_flag(value):
    with pytest.raises(ValueError, match="boolean"):
        _exit(allow_flat_signal_exit=value)


def test_exit_preserves_exact_large_native_counts_and_neutral_streak():
    count = 9_007_199_254_740_993
    decision = _exit(
        signal_direction=0,
        bars_held=str(count),
        flat_signal_streak=count,
        max_position_hold_bars=count,
        allow_flat_signal_exit=False,
    )
    assert decision.bars_held == count
    assert decision.flat_signal_streak == count + 1
    assert decision.time_limit_reached and decision.reason == "time_limit"
    with pytest.raises(ValueError, match="64-bit"):
        _exit(signal_direction=0, flat_signal_streak=(1 << 63) - 1)
    assert (
        _exit(signal_direction=1, flat_signal_streak=(1 << 63) - 1).flat_signal_streak
        == 0
    )


@pytest.mark.parametrize("pnl", [True, None, float("nan"), float("inf"), "unknown"])
def test_unavailable_pnl_is_not_a_price_barrier_and_independent_exit_still_applies(pnl):
    decision = _exit(current_pnl_pct=pnl)
    assert not decision.should_close
    assert decision.unavailable_price_fields == ("current_pnl_pct",)
    reverse = _exit(current_pnl_pct=pnl, signal_direction=-1)
    assert reverse.reason == "signal_reverse"
    timed = _exit(current_pnl_pct=pnl, max_position_hold_bars=1)
    assert timed.reason == "time_limit"


@pytest.mark.parametrize(
    "field,value",
    [
        ("stop_loss_pct", True),
        ("stop_loss_pct", -1.0),
        ("take_profit_pct", True),
        ("take_profit_pct", float("inf")),
    ],
)
def test_unavailable_price_barrier_is_recorded_without_inventing_a_hit(field, value):
    decision = _exit(**{field: value}, current_pnl_pct=-0.005)
    assert not decision.should_close
    assert decision.unavailable_price_fields == (field,)


def test_valid_zero_barriers_and_neutral_position_are_not_unavailable():
    decision = _exit(
        position_side=0,
        signal_direction=0,
        current_pnl_pct=0.0,
        stop_loss_pct=0.0,
        take_profit_pct=0.0,
    )
    assert not decision.should_close
    assert decision.unavailable_price_fields == ()
    assert decision.flat_signal_streak == 1


def test_exit_priority_is_unchanged_when_several_predicates_apply():
    winner = _exit(current_pnl_pct=0.03, signal_direction=-1, max_position_hold_bars=1)
    loser = _exit(
        current_pnl_pct="-0.03", signal_direction="-1", max_position_hold_bars="1"
    )
    assert (
        winner.reason == "take_profit_close"
        and winner.reverse_signal
        and winner.time_limit_reached
    )
    assert (
        loser.reason == "stop_loss_close"
        and loser.reverse_signal
        and loser.time_limit_reached
    )
    assert winner.unavailable_price_fields == loser.unavailable_price_fields == ()
