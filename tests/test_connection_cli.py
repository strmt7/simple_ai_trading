"""Offline configuration and connection observation contracts."""

from argparse import Namespace
import json
from unittest.mock import Mock

import pytest

from simple_ai_trading.connection_cli import command_configure, command_connect
from simple_ai_trading.config import load_runtime, save_runtime
from simple_ai_trading.types import RuntimeConfig, config_paths


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(api_key="fixture", api_secret="fixture"))
    path = config_paths()["runtime"]
    return path, path.read_bytes()


def _client(**changes):
    client = Mock()
    client.get_exchange_time.return_value = {"serverTime": 123}
    client.get_account.return_value = {"canTrade": True, "assets": []}
    client.get_max_leverage.return_value = 10
    client.base_url = "mock://connection"
    for field, value in changes.items():
        setattr(client, field, value)
    return client


def test_damaged_profile_is_neither_prompted_nor_connected(profile, capsys):
    path, _ = profile
    document = b'{"symbol":"BTCUSDC","symbol":"ETHUSDC"}'
    path.write_bytes(document)
    prompt = Mock(side_effect=AssertionError("must not prompt"))
    factory = Mock(side_effect=AssertionError("must not connect"))
    assert command_configure(Namespace(), prompt=prompt) == 2
    assert command_connect(Namespace(), client_factory=factory) == 2
    prompt.assert_not_called()
    factory.assert_not_called()
    assert path.read_bytes() == document
    assert capsys.readouterr().err.count("Local configuration is unavailable") == 2


@pytest.mark.parametrize(
    "failure", [EOFError(), KeyboardInterrupt(), ValueError("fixture")]
)
def test_cancel_or_failed_prompt_preserves_existing_profile(profile, failure, capsys):
    path, original = profile
    saver = Mock()
    validator = Mock()
    assert (
        command_configure(
            Namespace(),
            prompt=Mock(side_effect=failure),
            saver=saver,
            validator=validator,
        )
        == 2
    )
    assert path.read_bytes() == original
    saver.assert_not_called()
    validator.assert_not_called()
    assert capsys.readouterr().err


def test_failed_local_save_precedes_validation(profile, capsys):
    path, original = profile
    validator = Mock()
    assert (
        command_configure(
            Namespace(),
            prompt=lambda current: current,
            saver=Mock(side_effect=OSError("fixture write failure")),
            validator=validator,
        )
        == 2
    )
    assert path.read_bytes() == original
    validator.assert_not_called()
    assert "fixture write failure" in capsys.readouterr().err


def test_local_configuration_without_selected_validation(profile, capsys):
    validator = Mock()
    selected = RuntimeConfig(market_type="futures", validate_account=False)
    assert (
        command_configure(Namespace(), prompt=lambda _: selected, validator=validator)
        == 0
    )
    validator.assert_not_called()
    assert load_runtime() == selected
    assert "futures-mode enabled" in capsys.readouterr().out


def test_mainnet_configuration_is_saved_without_signed_validation(profile, capsys):
    validator = Mock()
    selected = RuntimeConfig(
        api_key="fixture", api_secret="fixture", testnet=False, demo=False
    )
    assert (
        command_configure(Namespace(), prompt=lambda _: selected, validator=validator)
        == 2
    )
    validator.assert_not_called()
    assert load_runtime() == selected
    output = capsys.readouterr()
    assert output.out == ""
    assert "Configuration saved, but validation failed" in output.err
    assert "only on Binance testnet or demo" in output.err


def test_validation_failure_preserves_completed_local_save(profile, capsys):
    selected = RuntimeConfig(
        api_key="fixture", api_secret="fixture", symbol="SOLUSDC", demo=True
    )
    validator = Mock(side_effect=OSError("fixture validation unavailable"))
    assert (
        command_configure(Namespace(), prompt=lambda _: selected, validator=validator)
        == 2
    )
    validator.assert_called_once_with(selected)
    assert load_runtime() == selected
    assert "Configuration saved, but validation failed" in capsys.readouterr().err


@pytest.mark.parametrize("selected", [None, RuntimeConfig(market_type="legacy")])
def test_invalid_prompt_result_does_not_save(profile, selected, capsys):
    path, original = profile
    saver = Mock()
    assert command_configure(Namespace(), prompt=lambda _: selected, saver=saver) == 2
    saver.assert_not_called()
    assert path.read_bytes() == original
    assert "Runtime configuration failed" in capsys.readouterr().err


@pytest.mark.parametrize(
    "runtime",
    [
        RuntimeConfig(),
        RuntimeConfig(
            api_key="fixture", api_secret="fixture", testnet=False, demo=False
        ),
        RuntimeConfig(api_key="fixture", api_secret="fixture", market_type="legacy"),
    ],
)
def test_connect_prerequisites_precede_client(profile, runtime, capsys):
    factory = Mock(side_effect=AssertionError("must not connect"))
    assert (
        command_connect(
            Namespace(), runtime_loader=lambda: runtime, client_factory=factory
        )
        == 2
    )
    factory.assert_not_called()
    assert capsys.readouterr().err


@pytest.mark.parametrize(
    "clock", [None, True, 1.5, 0, -1, float("nan"), {"serverTime": float("inf")}]
)
def test_invalid_exchange_clock_precedes_account_observation(profile, clock, capsys):
    client = _client()
    client.get_exchange_time.return_value = clock
    assert command_connect(Namespace(), client_factory=lambda _: client) == 2
    client.get_account.assert_not_called()
    client.session.close.assert_called_once_with()
    output = capsys.readouterr()
    assert output.out == ""
    assert "Connection failed" in output.err


@pytest.mark.parametrize(
    "account",
    [[], {"assets": [{"free": float("nan")}]}, {"positions": [{"value": object()}]}],
)
def test_invalid_account_report_closes_without_success_or_bracket(
    profile, account, capsys
):
    save_runtime(
        RuntimeConfig(market_type="futures", api_key="fixture", api_secret="fixture")
    )
    client = _client()
    client.get_account.return_value = account
    assert command_connect(Namespace(), client_factory=lambda _: client) == 2
    client.get_max_leverage.assert_not_called()
    client.session.close.assert_called_once_with()
    output = capsys.readouterr()
    assert output.out == ""
    assert "invalid account response" in output.err


@pytest.mark.parametrize("limit", [None, True, float("nan"), 1.5, 0, -1])
def test_invalid_optional_bracket_preserves_qualified_account(profile, limit, capsys):
    save_runtime(
        RuntimeConfig(market_type="futures", api_key="fixture", api_secret="fixture")
    )
    client = _client()
    client.get_max_leverage.return_value = limit
    assert command_connect(Namespace(), client_factory=lambda _: client) == 0
    client.session.close.assert_called_once_with()
    output = capsys.readouterr()
    assert "exchange: connected" in output.out
    assert "max leverage" not in output.out
    assert "unable to fetch leverage bracket" in output.err


def test_exact_connection_clock_and_selected_account_json(profile, capsys):
    save_runtime(
        RuntimeConfig(
            market_type="futures", api_key="fixture", api_secret="fixture", demo=True
        )
    )
    client = _client()
    client.get_exchange_time.return_value = {"serverTime": 9_007_199_254_740_993}
    assert command_connect(Namespace(), client_factory=lambda _: client) == 0
    client.ensure_symbol.assert_called_once_with("BTCUSDC")
    client.session.close.assert_called_once_with()
    output = capsys.readouterr()
    assert "server_time: 9007199254740993" in output.out
    assert "environment: demo" in output.out
    assert "max leverage on BTCUSDC: 10x" in output.out
    assert json.loads(output.out.split("account: ", 1)[1])["canTrade"] is True
    assert output.err == ""


def test_missing_optional_transport_is_bounded(profile, monkeypatch, capsys):
    import sys

    monkeypatch.setitem(sys.modules, "simple_ai_trading.api", None)
    assert command_connect(Namespace()) == 2
    assert "Connection failed" in capsys.readouterr().err


def test_missing_endpoint_is_not_reported_as_connected(profile, capsys):
    client = _client(base_url="")
    assert command_connect(Namespace(), client_factory=lambda _: client) == 2
    client.session.close.assert_called_once_with()
    output = capsys.readouterr()
    assert output.out == ""
    assert "endpoint is unavailable" in output.err


def test_default_configured_validation_owns_selected_client(
    profile, monkeypatch, capsys
):
    from simple_ai_trading import api

    client = _client()
    factory = Mock(return_value=client)
    monkeypatch.setattr(api, "build_runtime_client", factory)
    assert command_configure(Namespace(), prompt=lambda current: current) == 0
    factory.assert_called_once()
    client.ping.assert_called_once_with()
    client.ensure_symbol.assert_called_once_with("BTCUSDC")
    client.get_account.assert_called_once_with()
    client.session.close.assert_called_once_with()
    assert "Runtime config saved to" in capsys.readouterr().out


def test_default_connect_uses_selected_owned_adapter(profile, monkeypatch, capsys):
    from simple_ai_trading import api

    client = _client()
    factory = Mock(return_value=client)
    monkeypatch.setattr(api, "build_runtime_client", factory)
    assert command_connect(Namespace()) == 0
    factory.assert_called_once()
    client.session.close.assert_called_once_with()
    assert "exchange: connected" in capsys.readouterr().out
