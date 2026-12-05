"""Regression checks for strategy validation and owned local publication."""

from argparse import Namespace
import json
from unittest.mock import Mock

import pytest

from simple_ai_trading.api import BinanceAPIError
from simple_ai_trading.config import load_strategy, save_runtime, save_strategy
from simple_ai_trading.entrypoint import _build_parser
from simple_ai_trading.strategy_cli import (
    _FLOAT_OPTIONS,
    _INTEGER_OPTIONS,
    command_strategy,
    strategy_updates,
)
from simple_ai_trading.types import RuntimeConfig, StrategyConfig, config_paths


@pytest.fixture
def saved_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(
        RuntimeConfig(market_type="futures", api_key="fixture", api_secret="fixture")
    )
    save_strategy(StrategyConfig(enabled_features=("rsi",)))
    path = config_paths()["strategy"]
    return path, path.read_bytes()


@pytest.mark.parametrize("option", [row[0] for row in _FLOAT_OPTIONS])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True])
def test_invalid_amount_precedes_venue_and_save(saved_profile, option, value, capsys):
    path, original = saved_profile
    values = {"leverage": 12, option: value}
    factory = Mock(side_effect=AssertionError("must validate before building client"))
    assert command_strategy(Namespace(**values), client_factory=factory) == 2
    assert f"--{option.replace('_', '-')}" in capsys.readouterr().err
    assert path.read_bytes() == original
    factory.assert_not_called()


@pytest.mark.parametrize(
    "option",
    [row[0] for row in _INTEGER_OPTIONS]
    + ["feature_window_short", "feature_window_long"],
)
@pytest.mark.parametrize("value", [1.5, True, float("inf")])
def test_invalid_count_precedes_venue_and_save(saved_profile, option, value, capsys):
    path, original = saved_profile
    factory = Mock(side_effect=AssertionError("must validate before building client"))
    assert (
        command_strategy(
            Namespace(leverage=12, **{option: value}), client_factory=factory
        )
        == 2
    )
    assert "Strategy update failed" in capsys.readouterr().err
    assert path.read_bytes() == original
    factory.assert_not_called()


@pytest.mark.parametrize(
    "values",
    [
        {"set_features": "unregistered"},
        {"disable_feature": ["rsi"]},
        {"profile": "missing"},
        {"reinvest_profits": True, "no_reinvest_profits": True},
    ],
)
def test_invalid_selection_precedes_venue_and_save(saved_profile, values, capsys):
    path, original = saved_profile
    factory = Mock(side_effect=AssertionError("must validate before building client"))
    assert (
        command_strategy(Namespace(leverage=12, **values), client_factory=factory) == 2
    )
    assert "Strategy update failed" in capsys.readouterr().err
    assert path.read_bytes() == original
    factory.assert_not_called()


@pytest.mark.parametrize("name", ["strategy", "runtime"])
def test_corrupt_profile_is_not_replaced(saved_profile, name, capsys):
    path, original = saved_profile
    damaged = config_paths()[name]
    damaged.write_text("[]", encoding="utf-8")
    factory = Mock(side_effect=AssertionError("must validate before building client"))
    assert command_strategy(Namespace(leverage=12), client_factory=factory) == 2
    assert "Local configuration is unavailable" in capsys.readouterr().err
    assert damaged.read_text() == "[]"
    if name == "runtime":
        assert path.read_bytes() == original
    factory.assert_not_called()


@pytest.mark.parametrize("limit", [None, float("nan"), 1.5, 0, True])
def test_invalid_venue_limit_closes_without_publishing(saved_profile, limit, capsys):
    path, original = saved_profile
    client = Mock()
    client.get_max_leverage.return_value = limit
    assert (
        command_strategy(Namespace(leverage=12), client_factory=lambda _: client) == 2
    )
    client.session.close.assert_called_once_with()
    assert path.read_bytes() == original
    assert "Strategy update failed" in capsys.readouterr().err


def test_explicit_venue_limit_and_publish_are_owned(saved_profile, capsys):
    client = Mock()
    client.get_max_leverage.return_value = 3
    assert (
        command_strategy(
            Namespace(leverage=12, reinvest_profits=True),
            client_factory=lambda _: client,
        )
        == 0
    )
    client.session.close.assert_called_once_with()
    assert load_strategy().leverage == 3
    output = capsys.readouterr()
    assert "WARNING: profit reinvestment" in output.out
    assert json.loads(output.out[output.out.index("{") :])["leverage"] == 3


def test_unavailable_bracket_retains_configured_cap_with_diagnostic(
    saved_profile, capsys
):
    client = Mock()
    client.get_max_leverage.side_effect = BinanceAPIError("fixture failure")
    assert (
        command_strategy(Namespace(leverage=200), client_factory=lambda _: client) == 0
    )
    client.session.close.assert_called_once_with()
    assert load_strategy().leverage == 20
    assert "unable to fetch leverage bracket" in capsys.readouterr().err


def test_save_failure_leaves_previous_file(saved_profile, capsys):
    path, original = saved_profile
    saver = Mock(side_effect=OSError("fixture write failure"))
    assert command_strategy(Namespace(risk=0.02), strategy_saver=saver) == 2
    saver.assert_called_once()
    output = capsys.readouterr()
    assert "fixture write failure" in output.err
    assert output.out == ""
    assert path.read_bytes() == original


def test_numeric_parser_destinations_match_validation_table():
    import argparse

    parser = _build_parser()
    subparsers = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    strategy = subparsers.choices["strategy"]
    actual = {
        action.dest for action in strategy._actions if action.type in (int, float)
    }
    expected = {row[0] for row in (*_FLOAT_OPTIONS, *_INTEGER_OPTIONS)} | {
        "feature_window_short",
        "feature_window_long",
    }
    assert actual == expected


@pytest.mark.parametrize("value", [-100, 0, 100])
def test_every_finite_numeric_option_retains_original_clamp(value):
    args = Namespace(**{row[0]: value for row in (*_FLOAT_OPTIONS, *_INTEGER_OPTIONS)})
    updates = strategy_updates(args, StrategyConfig())
    for _, field, lower, upper in (*_FLOAT_OPTIONS, *_INTEGER_OPTIONS):
        assert updates[field] == max(
            lower, value if upper is None else min(upper, value)
        )


def test_profile_risk_level_and_reinvestment_overrides(saved_profile, capsys):
    args = Namespace(
        profile="regular", risk_level="aggressive", no_reinvest_profits=True
    )
    factory = Mock(side_effect=AssertionError("no explicit leverage"))
    assert command_strategy(args, client_factory=factory) == 0
    updated = load_strategy()
    assert updated.risk_level == "aggressive"
    assert updated.reinvest_profits is False
    assert "WARNING: profit reinvestment" not in capsys.readouterr().out
    factory.assert_not_called()
