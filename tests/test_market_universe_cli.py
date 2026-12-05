from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import pytest

from simple_ai_trading import market_universe_cli
from simple_ai_trading.api import BinanceAPIError
from simple_ai_trading.types import RuntimeConfig, StrategyConfig


class _Client:
    def __init__(self, events, failure):
        self.events = events
        self.failure = failure
        self.session = SimpleNamespace(close=lambda: events.append("close"))

    def get_exchange_info(self):
        self.events.append("listing")
        if self.failure == "listing":
            raise BinanceAPIError("listing unavailable")
        return {"symbols": [{"symbol": "ETHUSDC", "status": "TRADING"}]}

    def get_ticker_24h(self, _symbol):
        self.events.append("ticker")
        if self.failure == "ticker":
            raise BinanceAPIError("ticker unavailable")
        return {"quoteVolume": "200000000", "count": "9007199254740993"}

    def get_book_ticker(self, _symbol):
        self.events.append("book")
        return {
            "bidPrice": "3000",
            "askPrice": "3000.3" if self.failure != "book" else "2999",
        }


@pytest.mark.parametrize("failure", [None, "listing", "ticker", "book"])
@pytest.mark.parametrize("json_mode", [False, True])
def test_universe_owns_client_and_emits_qualified_observations(
    capsys, failure, json_mode
) -> None:
    events = []
    client = _Client(events, failure)
    args = argparse.Namespace(symbols="ETHUSDC,ETHUSDC", json=json_mode)
    assert market_universe_cli.command_universe(
        args,
        runtime_loader=RuntimeConfig,
        strategy_loader=lambda: StrategyConfig(min_diversified_assets=1),
        client_factory=lambda _runtime: client,
    ) == (0 if failure is None else 2)
    assert events[-1] == "close"
    assert events.count("listing") == 1
    captured = capsys.readouterr()
    if failure == "listing":
        assert "listing unavailable" in captured.err
        assert captured.out == ""
    elif json_mode:
        payload = json.loads(captured.out)
        assert payload["requested"] == ["ETHUSDC"]
        assert payload["allowed"] is (failure is None)
        (item,) = payload["eligible"] if failure is None else payload["rejected"]
        assert item["trade_count"] == (
            None if failure == "ticker" else 9_007_199_254_740_993
        )
        if failure in {"ticker", "book"}:
            assert item["spread_bps"] is None
    else:
        assert "universe quote=USDC" in captured.out
        if failure in {"ticker", "book"}:
            assert "spread=n/a" in captured.out
        if failure == "ticker":
            assert "volume=n/a trades=n/a" in captured.out


def test_legacy_universe_uses_selected_runtime_and_closes_client(
    tmp_path, monkeypatch, capsys
) -> None:
    from simple_ai_trading import cli
    from simple_ai_trading.config import save_runtime, save_strategy

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(symbol="ETHUSDC", symbols=("ETHUSDC",)))
    save_strategy(StrategyConfig(min_diversified_assets=1))
    events = []
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: _Client(events, None))
    assert cli.command_universe(argparse.Namespace(symbols="ETHUSDC", json=True)) == 0
    assert json.loads(capsys.readouterr().out)["allowed"]
    assert events[-1] == "close"


def test_universe_default_adapters_use_saved_symbols_and_close_client(
    tmp_path, monkeypatch, capsys
) -> None:
    from simple_ai_trading import api
    from simple_ai_trading.config import save_runtime, save_strategy

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(symbol="ETHUSDC", symbols=("ETHUSDC",)))
    save_strategy(StrategyConfig(min_diversified_assets=1))
    events = []

    def factory(runtime):
        assert runtime.symbols == ("ETHUSDC",)
        return _Client(events, None)

    monkeypatch.setattr(api, "build_runtime_client", factory)
    assert (
        market_universe_cli.command_universe(
            argparse.Namespace(symbols=None, json=True)
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["requested"] == ["ETHUSDC"]
    assert events[-1] == "close"


def test_universe_rejects_unknown_market_before_client_construction(capsys) -> None:
    def unexpected(_runtime):
        raise AssertionError("invalid market created a client")

    assert (
        market_universe_cli.command_universe(
            argparse.Namespace(symbols="ETHUSDC", json=True),
            runtime_loader=lambda: RuntimeConfig(market_type="unknown"),
            strategy_loader=StrategyConfig,
            client_factory=unexpected,
        )
        == 2
    )
    assert "requires spot or futures" in capsys.readouterr().err
