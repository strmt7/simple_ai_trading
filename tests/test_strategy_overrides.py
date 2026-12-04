"""Verify exact count overrides on both sides of model persistence."""

import pytest

from simple_ai_trading.strategy_overrides import (
    apply_strategy_overrides,
    clean_strategy_overrides,
    strategy_overrides_from_config,
)
from simple_ai_trading.types import StrategyConfig


@pytest.mark.parametrize(
    "field",
    [
        "cooldown_minutes",
        "flat_signal_exit_grace_bars",
        "max_open_positions",
        "max_position_hold_bars",
        "max_trades_per_day",
        "min_position_hold_bars",
    ],
)
def test_fractional_model_count_preserves_the_original_limit(field: str) -> None:
    strategy = StrategyConfig(**{field: 7})
    overrides = {field: 0.9}

    assert clean_strategy_overrides(overrides) == {}
    assert apply_strategy_overrides(strategy, overrides) is strategy

    setattr(strategy, field, 0.9)
    assert field not in strategy_overrides_from_config(strategy)


@pytest.mark.parametrize("count", [0, 4, 4.0])
def test_integral_model_count_preserves_the_configured_value(
    count: int | float,
) -> None:
    overrides = {
        "max_trades_per_day": count,
        "risk_per_trade": 0.012,
        "taker_fee_bps": 35,
    }
    strategy = apply_strategy_overrides(StrategyConfig(), overrides)

    assert clean_strategy_overrides(overrides) == overrides
    assert strategy.max_trades_per_day == count
    assert strategy.risk_per_trade == 0.012
    assert strategy.taker_fee_bps == 35.0


@pytest.mark.parametrize(
    ("field", "configured"),
    [
        ("risk_per_trade", 0.001),
        ("max_drawdown_limit", 0.04),
        ("taker_fee_bps", 35.0),
    ],
)
def test_unrepresentable_model_rate_preserves_operator_setting(
    field: str, configured: float
) -> None:
    strategy = StrategyConfig(**{field: configured})
    overrides = {field: 10**400}

    assert clean_strategy_overrides(overrides) == {}
    assert apply_strategy_overrides(strategy, overrides) is strategy

    setattr(strategy, field, 10**400)
    assert field not in strategy_overrides_from_config(strategy)
