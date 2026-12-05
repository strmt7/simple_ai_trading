from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import pytest

from simple_ai_trading.execution_simulation import (
    ExecutionAssumptions,
    SymbolExecutionProfile,
    execution_assumptions_for_symbol,
    execution_assumptions_from_strategy,
    market_row_execution_assumptions,
    market_row_quote_volume_notional,
    market_row_range_bps,
    market_row_reported_quote_volume_notional,
    market_row_trade_count,
    market_row_trailing_quote_volume_24h_estimate,
    configured_round_trip_cost_floor_bps,
    simulate_market_fill,
)
from simple_ai_trading.types import StrategyConfig


def _assumptions() -> ExecutionAssumptions:
    return ExecutionAssumptions(
        spread_bps=0.5,
        latency_ms=750,
        liquidity_haircut=0.5,
        impact_coefficient=18.0,
        volatility_buffer_bps=2.5,
        testnet_to_live_buffer_bps=2.0,
    )


def test_round_trip_cost_floor_matches_fee_and_configured_spread_contract() -> None:
    strategy = StrategyConfig(
        taker_fee_bps=4.0,
        slippage_bps=2.0,
        max_spread_bps=5.0,
    )

    assert configured_round_trip_cost_floor_bps(strategy) == pytest.approx(13.0)


def test_market_impact_uses_adv_participation_when_available() -> None:
    fill = simulate_market_fill(
        60_000.0,
        1,
        200.0,
        StrategyConfig(),
        bar_volume_notional=0.0,
        daily_volume_notional=9_000_000_000.0,
        assumptions=_assumptions(),
    )

    expected_participation = 200.0 / (9_000_000_000.0 * 0.5)
    assert fill.impact_cost_bps == pytest.approx(18.0 * expected_participation**0.5)
    assert fill.impact_cost_bps < 0.01


def test_missing_adv_keeps_fail_closed_bar_volume_fallback() -> None:
    missing = simulate_market_fill(
        60_000.0,
        1,
        200.0,
        StrategyConfig(),
        bar_volume_notional=0.0,
        assumptions=_assumptions(),
    )
    observed = simulate_market_fill(
        60_000.0,
        1,
        200.0,
        StrategyConfig(),
        bar_volume_notional=20_000.0,
        assumptions=_assumptions(),
    )

    assert missing.impact_cost_bps == pytest.approx(18.0)
    assert observed.impact_cost_bps == pytest.approx(1.8)


@pytest.mark.parametrize("value", [True, -1, 1.5, float("nan"), float("inf"), 1 << 63])
def test_trade_count_rejects_unavailable_native_count(value):
    assert market_row_trade_count(SimpleNamespace(trade_count=value)) == 0


@pytest.mark.parametrize(
    "value", [9007199254740993, "9007199254740993", Decimal("9007199254740993")]
)
def test_trade_count_retains_exact_native_integer(value):
    assert (
        market_row_trade_count(SimpleNamespace(trade_count=value)) == 9007199254740993
    )


def test_row_volume_does_not_invent_boolean_or_overflowed_activity():
    row = SimpleNamespace(
        close=1e308,
        volume=1e308,
        quote_volume=True,
        trailing_quote_volume_24h_estimate=True,
    )
    assert market_row_quote_volume_notional(row) == 0.0
    assert market_row_reported_quote_volume_notional(row) == 0.0
    assert market_row_trailing_quote_volume_24h_estimate(row) == 0.0
    assert (
        market_row_quote_volume_notional(SimpleNamespace(close=4.0, volume=2.0)) == 8.0
    )


def test_large_finite_price_range_retains_midpoint_ratio():
    row = SimpleNamespace(close=1.2e308, high=1.4e308, low=1.0e308)
    assert market_row_range_bps(row) == pytest.approx(10_000 / 3)


def test_row_assumptions_read_the_exact_activity_count_once():
    class Row:
        close = 100.0
        quote_volume = 0.0
        reads = 0

        @property
        def trade_count(self):
            self.reads += 1
            return 10

    row = Row()
    result = market_row_execution_assumptions(row, StrategyConfig())
    assert row.reads == 1
    assert result.impact_coefficient > 18.0


@pytest.mark.parametrize("direction", [False, True, 0, 2, -2, 0.5, float("inf")])
def test_simulated_fill_rejects_unsupported_direction(direction):
    with pytest.raises(ValueError, match="direction"):
        simulate_market_fill(100.0, direction, 10.0, StrategyConfig())


@pytest.mark.parametrize("amount", [True, float("nan"), float("inf"), "unavailable"])
def test_simulated_fill_rejects_unavailable_notional(amount):
    with pytest.raises(ValueError, match="notional"):
        simulate_market_fill(100.0, 1, amount, StrategyConfig())


@pytest.mark.parametrize(
    "field,value",
    [
        ("spread_bps", -1.0),
        ("spread_bps", float("nan")),
        ("latency_ms", True),
        ("latency_ms", -1),
        ("latency_ms", 1.5),
        ("liquidity_haircut", -0.1),
        ("liquidity_haircut", 1.1),
        ("impact_coefficient", -1.0),
        ("impact_coefficient", float("inf")),
        ("volatility_buffer_bps", -1.0),
        ("testnet_to_live_buffer_bps", -1.0),
    ],
)
def test_immutable_assumptions_reject_malformed_adverse_costs(field, value):
    with pytest.raises(ValueError):
        replace(_assumptions(), **{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("slippage_bps", float("nan")),
        ("max_spread_bps", float("inf")),
        ("latency_buffer_ms", 1.5),
        ("testnet_liquidity_haircut", True),
    ],
)
def test_strategy_assumptions_reject_invalid_mutated_settings(field, value):
    cfg = StrategyConfig()
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        execution_assumptions_from_strategy(cfg)


@pytest.mark.parametrize(
    "field,value",
    [
        ("liquidity_score", float("nan")),
        ("spread_bps", float("inf")),
        ("liquidity_haircut", True),
        ("latency_ms", 1.5),
    ],
)
def test_symbol_assumptions_reject_malformed_observations(field, value):
    profile = SymbolExecutionProfile("BTCUSDT", 1.0, 100.0, 5, 0.9, 100, 0.2)
    with pytest.raises(ValueError):
        execution_assumptions_for_symbol(
            StrategyConfig(), replace(profile, **{field: value})
        )


def test_zero_and_numeric_text_notional_preserve_valid_directional_math():
    assumptions = _assumptions()
    cfg = StrategyConfig()
    observed = simulate_market_fill(
        100.0, -1, 20.0, cfg, assumptions=assumptions, bar_volume_notional=200.0
    )
    textual = simulate_market_fill(
        "100.0",
        "-1",
        "-20.0",
        cfg,
        assumptions=replace(assumptions, latency_ms="750", spread_bps="0.5"),
        bar_volume_notional="200.0",
    )
    assert textual == observed
    zero = simulate_market_fill(
        100.0, 1, 0.0, cfg, assumptions=assumptions, bar_volume_notional=200.0
    )
    assert zero.impact_cost_bps == 0.0


def test_underflowed_daily_volume_uses_the_existing_bar_fallback():
    cfg = StrategyConfig()
    assumptions = replace(_assumptions(), liquidity_haircut=1.0)
    fill = simulate_market_fill(
        100.0,
        1,
        10.0,
        cfg,
        assumptions=assumptions,
        daily_volume_notional=5e-324,
        bar_volume_notional=100.0,
    )
    expected = simulate_market_fill(
        100.0, 1, 10.0, cfg, assumptions=assumptions, bar_volume_notional=100.0
    )
    assert fill == expected


@pytest.mark.parametrize("price", [True, float("nan"), float("inf"), 0.0])
def test_unavailable_reference_returns_no_simulated_fill(price):
    fill = simulate_market_fill(price, -1, 10.0, StrategyConfig())
    assert fill.reference_price == 0.0
    assert fill.fill_price == 0.0


def test_unrepresentable_total_and_nonpositive_exit_never_invent_cash():
    from simple_ai_trading import backtest

    cfg = StrategyConfig()
    extreme = replace(_assumptions(), spread_bps=20_000.0)
    fill = simulate_market_fill(100.0, -1, 10.0, cfg, assumptions=extreme)
    assert fill.fill_price == 0.0
    with pytest.raises(ValueError, match="positive finite price"):
        backtest._close_position(
            1, 100.0, 100.0, 1.0, 100.0, cfg, execution_assumptions=extreme
        )
    overflowing = replace(
        _assumptions(), impact_coefficient=1e308, testnet_to_live_buffer_bps=1e308
    )
    with pytest.raises(ValueError, match="total fill cost"):
        simulate_market_fill(100.0, 1, 10.0, cfg, assumptions=overflowing)
    with pytest.raises(ValueError, match="positive finite price"):
        backtest._close_position(
            -1, 1e308, 1e308, 1.0, 1e308, cfg, execution_assumptions=extreme
        )


def test_fill_rejects_an_untyped_assumptions_record():
    with pytest.raises(ValueError, match="ExecutionAssumptions"):
        simulate_market_fill(
            100.0, 1, 10.0, StrategyConfig(), assumptions=SimpleNamespace()
        )


@pytest.mark.parametrize("fee", [True, float("nan"), 1e308])
def test_round_trip_floor_rejects_unrepresentable_fee_or_cost(fee):
    cfg = StrategyConfig()
    cfg.taker_fee_bps = fee
    with pytest.raises(ValueError):
        configured_round_trip_cost_floor_bps(cfg)


def test_assumptions_rejects_an_overflowed_derived_cost():
    cfg = StrategyConfig(slippage_bps=1e308, testnet_liquidity_haircut=1.0)
    with pytest.raises(ValueError):
        execution_assumptions_from_strategy(cfg)


def test_fill_uses_the_same_selected_symbol_assumptions_when_omitted():
    cfg = StrategyConfig()
    profile = SymbolExecutionProfile("BTCUSDT", 1.0, 100.0, 5, 0.9, 100, 0.2)
    assumptions = execution_assumptions_for_symbol(cfg, profile)
    expected = simulate_market_fill(100.0, 1, 10.0, cfg, assumptions=assumptions)
    actual = simulate_market_fill(100.0, 1, 10.0, cfg, symbol_profile=profile)
    assert actual == expected
    assert actual.fill_price > actual.reference_price
