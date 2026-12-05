from __future__ import annotations

import argparse
import asyncio
from types import SimpleNamespace

import pytest

from simple_ai_trading.cli import (
    _artifact_summary,
    _filter_candles_for_time_window,
    _recent_artifacts,
    _build_order_notional,
    _build_live_model,
    _effective_leverage,
    _resolve_live_retrain_rows,
    _tui_actions,
    _show_account_overview,
    _show_recent_artifacts,
    _target_notional,
    command_live,
    command_strategy,
    main,
)
from simple_ai_trading.config import load_strategy
from simple_ai_trading.api import BinanceAPIError, Candle, SymbolConstraints
from simple_ai_trading.risk_controls import stop_loss_sized_notional_pct
from simple_ai_trading.tui import OperatorApp
from simple_ai_trading.types import StrategyConfig


class _AsyncUI:
    def __init__(
        self,
        *,
        prompts: list[str] | None = None,
        confirms: list[bool] | None = None,
        forms: list[dict[str, str] | None] | None = None,
        multiselects: list[list[str] | None] | None = None,
    ) -> None:
        self._prompts = list(prompts or [])
        self._confirms = iter(confirms or [])
        self._forms = list(forms or [])
        self._multiselects = list(multiselects or [])
        self.logs: list[str] = []

    async def prompt(self, _label: str, _default: str = "") -> str:
        return self._prompts.pop(0)

    async def secret(self, _label: str, _default: str = "") -> str:
        return self._prompts.pop(0)

    async def confirm(self, _message: str) -> bool:
        return next(self._confirms)

    async def form(self, _title: str, fields) -> dict[str, str] | None:
        if self._forms:
            return self._forms.pop(0)
        return {field.key: self._prompts.pop(0) for field in fields}

    async def multi_select(self, _title: str, _options, _selected, *, help_text: str = ""):
        del help_text
        return self._multiselects.pop(0)

    async def run_blocking(self, func, *args, **kwargs):
        return func(*args, **kwargs)

    def append_log(self, text: str) -> None:
        self.logs.append(text)


def _action(title: str):
    for action in _tui_actions():
        if action.title == title or title in action.aliases:
            return action
    raise AssertionError(f"missing action: {title}")


def _runtime_config(**overrides):
    from simple_ai_trading.types import RuntimeConfig

    return RuntimeConfig(**overrides)


def test_effective_leverage_clamps_by_market() -> None:
    cfg = StrategyConfig(leverage=250.0)
    assert _effective_leverage(cfg, "spot") == 1.0
    assert _effective_leverage(cfg, "futures") == 20.0
    cfg.leverage = float("nan")
    assert _effective_leverage(cfg, "futures") == 1.0


def test_target_notional_scales_with_futures_leverage() -> None:
    cfg = StrategyConfig(leverage=20.0, risk_per_trade=0.01, max_position_pct=0.2, stop_loss_pct=0.01)
    spot_notional = _target_notional(1000.0, cfg, "spot")
    futures_notional = _target_notional(1000.0, cfg, "futures")
    assert spot_notional == 200.0
    assert futures_notional == pytest.approx(1000.0 * stop_loss_sized_notional_pct(cfg, "futures"))
    assert futures_notional < 1000.0
    assert _target_notional(float("nan"), cfg, "futures") == 0.0
    assert _target_notional(1000.0, cfg, "futures", leverage=float("nan")) == 0.0


class _ConstraintClient:
    def __init__(self, constraints: SymbolConstraints) -> None:
        self.constraints = constraints

    def normalize_quantity(self, symbol: str, quantity: float):
        if symbol != self.constraints.symbol:
            return 0.0, self.constraints
        if quantity <= 0:
            return 0.0, self.constraints
        if quantity < self.constraints.min_qty:
            return 0.0, self.constraints
        step = self.constraints.step_size
        quantized = int(quantity / step) * step
        if quantized > self.constraints.max_qty > 0:
            quantized = self.constraints.max_qty
        return quantized, self.constraints


def test_build_order_notional_respects_symbol_constraints() -> None:
    cfg = StrategyConfig(
        leverage=2.0,
        risk_per_trade=0.5,
        max_position_pct=0.75,
        max_asset_allocation_pct=1.0,
    )
    constraints = SymbolConstraints(
        symbol="BTCUSDC",
        min_qty=0.5,
        max_qty=2.0,
        step_size=0.5,
        min_notional=300.0,
        max_notional=700.0,
    )
    client = _ConstraintClient(constraints)

    notional, qty = _build_order_notional(
        cash=1000.0,
        price=500.0,
        cfg=cfg,
        market_type="futures",
        leverage=2.0,
        client=client,
        constraints=constraints,
    )
    assert notional == 500.0
    assert qty == 1.0

    constraints = SymbolConstraints(
        symbol="BTCUSDC",
        min_qty=2.0,
        max_qty=5.0,
        step_size=0.5,
        min_notional=1200.0,
        max_notional=3000.0,
    )
    client = _ConstraintClient(constraints)

    notional, qty = _build_order_notional(
        cash=1000.0,
        price=500.0,
        cfg=cfg,
        market_type="futures",
        leverage=2.0,
        client=client,
        constraints=constraints,
    )
    assert notional == 0.0
    assert qty == 0.0

    assert _build_order_notional(
        cash=1000.0,
        price=float("nan"),
        cfg=cfg,
        market_type="futures",
        leverage=2.0,
        client=client,
        constraints=constraints,
    ) == (0.0, 0.0)


def test_command_strategy_updates_risk_and_rate_limits(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = StrategyConfig()
    # ensure baseline config exists
    from simple_ai_trading.config import save_strategy

    save_strategy(cfg)

    args = argparse.Namespace(
        leverage=None,
        risk=0.003,
        max_position=None,
        stop=None,
        take=None,
        cooldown=None,
        max_open=4,
        signal_threshold=None,
        max_drawdown=None,
        taker_fee_bps=None,
        slippage_bps=None,
        label_threshold=None,
        model_lookback=320,
        training_epochs=480,
        confidence_beta=0.92,
        feature_window_short=12,
        feature_window_long=48,
        max_regime_unpredictability=0.61,
        max_trades_per_day=7,
        set_features="momentum_1,rsi",
        enable_feature=None,
        disable_feature=None,
    )
    result = command_strategy(args)
    assert result == 0
    updated = load_strategy()
    assert updated.risk_per_trade == 0.003
    assert updated.max_open_positions == 4
    assert updated.max_trades_per_day == 7
    assert updated.model_lookback == 320
    assert updated.training_epochs == 480
    assert updated.confidence_beta == 0.92
    assert updated.max_regime_unpredictability == 0.61
    assert updated.feature_windows == (12, 48)
    assert updated.enabled_features == ("momentum_1", "rsi")


def test_resolve_live_retrain_rows_handles_short_full_and_tail_windows() -> None:
    rows = list(range(10))
    assert _resolve_live_retrain_rows(rows[:3], retrain_window=5, retrain_min_rows=4) == []
    assert _resolve_live_retrain_rows(rows[:5], retrain_window=5, retrain_min_rows=4) == rows[:5]
    assert _resolve_live_retrain_rows(rows, retrain_window=4, retrain_min_rows=4) == rows[-4:]


def test_build_live_model_respects_existing_model_and_retrain_cadence(monkeypatch) -> None:
    cfg = StrategyConfig(training_epochs=100)
    rows = list(range(12))
    existing = object()

    assert _build_live_model(
        rows,
        model=existing,
        retrain_every=0,
        step=5,
        cfg=cfg,
        retrain_window=10,
        retrain_min_rows=4,
    ) is existing

    assert _build_live_model(
        rows,
        model=existing,
        retrain_every=3,
        step=4,
        cfg=cfg,
        retrain_window=10,
        retrain_min_rows=4,
    ) is existing

    calls: list[tuple[list[int], int]] = []

    def fake_train(train_rows, *, epochs: int, **_kwargs):
        calls.append((list(train_rows), epochs, _kwargs.get("feature_signature")))
        return {"trained": True}

    monkeypatch.setattr("simple_ai_trading.cli.train", fake_train)
    rebuilt = _build_live_model(
        rows,
        model=existing,
        retrain_every=2,
        step=4,
        cfg=cfg,
        retrain_window=5,
        retrain_min_rows=4,
        model_feature_signature="custom-live-signature",
    )
    assert rebuilt == {"trained": True}
    assert calls == [(rows[-5:], 40, "custom-live-signature")]


def test_build_live_model_returns_existing_when_rows_insufficient(monkeypatch) -> None:
    cfg = StrategyConfig(training_epochs=50)
    existing = object()
    called = {"value": False}

    def fake_train(*_args, **_kwargs):
        called["value"] = True
        return {"trained": True}

    monkeypatch.setattr("simple_ai_trading.cli.train", fake_train)
    rebuilt = _build_live_model(
        [1, 2, 3],
        model=existing,
        retrain_every=1,
        step=1,
        cfg=cfg,
        retrain_window=10,
        retrain_min_rows=5,
    )
    assert rebuilt is existing
    assert called["value"] is False


def test_main_without_args_routes_to_menu(monkeypatch) -> None:
    called = {"menu": False}

    def fake_menu(_args):
        called["menu"] = True
        return 0

    monkeypatch.setattr("simple_ai_trading.cli.command_menu", fake_menu)
    assert main([]) == 0
    assert called["menu"] is True


def test_command_menu_routes_to_tui_when_tty(monkeypatch) -> None:
    monkeypatch.setattr("simple_ai_trading.cli.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("simple_ai_trading.cli.sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("simple_ai_trading.cli.supports_ansi_terminal", lambda _stream: True)
    monkeypatch.setattr("simple_ai_trading.cli.load_runtime", lambda: _runtime_config())

    def fake_launch_tui(**kwargs):
        assert "Session" in kwargs["snapshot_provider"](width=72)
        assert kwargs["actions"][0].title == "Connect"
        assert kwargs["actions"][1].title == "Dashboard"
        assert kwargs["actions"][0].is_enabled() is False
        assert kwargs["actions"][1].is_enabled() is True
        return 0

    monkeypatch.setattr("simple_ai_trading.tui.launch_tui", fake_launch_tui)
    from simple_ai_trading.cli import command_menu

    assert command_menu(argparse.Namespace()) == 0


def test_command_menu_connection_provider_updates_credential_gate(monkeypatch) -> None:
    current = {"runtime": _runtime_config(api_key="key-a", api_secret="secret-a")}
    connection = {"text": "Connection: authenticated", "credentials": "valid"}

    monkeypatch.setattr("simple_ai_trading.cli.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("simple_ai_trading.cli.sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("simple_ai_trading.cli.supports_ansi_terminal", lambda _stream: True)
    monkeypatch.setattr("simple_ai_trading.cli.load_runtime", lambda: current["runtime"])
    monkeypatch.setattr(
        "simple_ai_trading.cli._connection_status",
        lambda _runtime: SimpleNamespace(**connection),
    )

    def fake_launch_tui(**kwargs):
        actions = kwargs["actions"]
        caps = next(action for action in actions if action.title == "Trading caps")
        connect = actions[0]
        assert connect.is_enabled() is True
        assert caps.is_enabled() is False

        assert kwargs["connection_provider"]() == "Connection: authenticated"
        assert caps.is_enabled() is True

        connection.update(
            text="Connection: authentication failed; not authenticated",
            credentials="invalid",
        )
        assert kwargs["connection_provider"]() == "Connection: authentication failed; not authenticated"
        assert connect.is_enabled() is True
        assert "failed validation" in connect.lock_reason()

        connection.update(text="Connection: public online", credentials="unavailable")
        assert kwargs["connection_provider"]() == "Connection: public online"
        assert connect.is_enabled() is True
        assert caps.is_enabled() is False
        blocked_ui = _AsyncUI()
        assert asyncio.run(caps.run(blocked_ui)) == 2
        assert "locked until Binance credentials validate" in blocked_ui.logs[-1]

        current["runtime"] = _runtime_config(api_key="key-b", api_secret="secret-b")
        assert "Run Connect" in caps.lock_reason()

        current["runtime"] = _runtime_config(testnet=False, demo=False, api_key="key-b", api_secret="secret-b")
        connection.update(text="Connection: authenticated", credentials="valid")
        assert kwargs["connection_provider"]() == "Connection: authenticated"
        assert caps.is_enabled() is False
        assert "testnet=true or demo=true" in caps.lock_reason()

        current["runtime"] = _runtime_config()
        connection.update(text="Connection: public online", credentials="unavailable")
        assert kwargs["connection_provider"]() == "Connection: public online"
        assert "Connection settings first" in connect.lock_reason()
        return 0

    monkeypatch.setattr("simple_ai_trading.tui.launch_tui", fake_launch_tui)
    from simple_ai_trading.cli import command_menu

    assert command_menu(argparse.Namespace()) == 0


def test_connection_status_respects_validate_account_false(monkeypatch) -> None:
    calls: list[str] = []
    runtime = _runtime_config(
        api_key="fake-api-key",
        api_secret="fake-secret",
        validate_account=False,
    )

    class _Client:
        session = SimpleNamespace(close=lambda: calls.append("close"))

        def ping(self):
            calls.append("ping")

        def get_exchange_time(self):
            calls.append("time")
            return 123

        def get_account(self):
            calls.append("account")
            return {}

    monkeypatch.setattr("simple_ai_trading.cli.load_runtime", lambda: runtime)
    monkeypatch.setattr("simple_ai_trading.cli._build_client", lambda _runtime: _Client())
    from simple_ai_trading.cli import _connection_status

    observation = _connection_status()
    assert "credentials saved, not validated" in observation.text
    assert observation.credentials == "unavailable"
    assert calls == ["ping", "time", "close"]


@pytest.mark.parametrize("route", ["refresh", "connect"])
@pytest.mark.parametrize("changed", ["credentials", "product", "environment"])
def test_menu_does_not_transfer_validation_to_changed_settings(
    monkeypatch, route, changed
) -> None:
    from dataclasses import replace

    from simple_ai_trading import cli

    original = _runtime_config(
        market_type="spot",
        testnet=True,
        api_key="fixture-key",
        api_secret="fixture-secret",
    )
    updates = {
        "credentials": {"api_key": "other-fixture-key"},
        "product": {"market_type": "futures"},
        "environment": {"testnet": False, "demo": True},
    }
    newer = replace(original, **updates[changed])
    current = {"runtime": original}
    events = []

    class Client:
        base_url = "https://api.testnet.binance.vision"
        session = SimpleNamespace(close=lambda: events.append("closed"))

        def ping(self):
            return {}

        def ensure_symbol(self, _symbol):
            return {}

        def get_exchange_time(self):
            return {"serverTime": 123}

        def get_account(self):
            current["runtime"] = newer
            events.append("validated")
            return {}

    def build(runtime):
        assert runtime is original
        return Client()

    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(cli, "supports_ansi_terminal", lambda _stream: True)
    monkeypatch.setattr(cli, "load_runtime", lambda: current["runtime"])
    monkeypatch.setattr(cli, "_build_client", build)

    def launch(**kwargs):
        actions = kwargs["actions"]
        caps = next(action for action in actions if action.title == "Trading caps")
        connect = actions[0]
        assert caps.is_enabled() is False
        if route == "refresh":
            assert "authenticated" in kwargs["connection_provider"]()
        else:
            assert asyncio.run(connect.run(_AsyncUI())) == 0
        assert current["runtime"] == newer
        assert caps.is_enabled() is False
        assert "Run Connect" in caps.lock_reason()
        return 0

    monkeypatch.setattr("simple_ai_trading.tui.launch_tui", launch)
    assert cli.command_menu(argparse.Namespace()) == 0
    assert events == ["validated", "closed"]


@pytest.mark.parametrize("route", ["refresh", "connect", "configure"])
def test_connection_validation_closes_its_session_on_failure(
    monkeypatch, capsys, route
) -> None:
    from simple_ai_trading import cli

    runtime = _runtime_config(api_key="fixture-key", api_secret="fixture-secret")
    closed = []

    def fail():
        raise BinanceAPIError("endpoint unavailable")

    client = SimpleNamespace(
        ping=fail,
        get_exchange_time=fail,
        session=SimpleNamespace(close=lambda: closed.append(True)),
    )
    monkeypatch.setattr(cli, "load_runtime", lambda **_kwargs: runtime)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    monkeypatch.setattr(cli, "prompt_runtime", lambda _runtime: runtime)
    monkeypatch.setattr(cli, "save_runtime", lambda _runtime: None)
    if route == "refresh":
        observed = cli._connection_status()
        assert observed.credentials == "unavailable"
        assert "public endpoint unreachable" in observed.text
    elif route == "connect":
        assert cli.command_connect(argparse.Namespace()) == 2
        assert "Connection failed" in capsys.readouterr().err
    else:
        assert cli.command_configure(argparse.Namespace()) == 2
        assert "validation failed" in capsys.readouterr().err
    assert closed == [True]


def test_command_menu_rejects_without_tty(monkeypatch, capsys) -> None:
    monkeypatch.setattr("simple_ai_trading.cli.sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("simple_ai_trading.cli.sys.stdout.isatty", lambda: False)
    from simple_ai_trading.cli import command_menu

    assert command_menu(argparse.Namespace()) == 2
    assert "Interactive console requires a real terminal" in capsys.readouterr().err


def test_command_menu_rejects_without_ansi_terminal(monkeypatch, capsys) -> None:
    monkeypatch.setattr("simple_ai_trading.cli.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("simple_ai_trading.cli.sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("simple_ai_trading.cli.supports_ansi_terminal", lambda _stream: False)
    from simple_ai_trading.cli import command_menu

    assert command_menu(argparse.Namespace()) == 2
    assert "virtual-terminal support" in capsys.readouterr().err


def test_tui_runtime_action_saves_runtime(monkeypatch) -> None:
    current = type(
        "R",
        (),
        {
            "symbol": "BTCUSDC",
            "interval": "15m",
            "market_type": "spot",
            "testnet": True,
            "api_key": "old-key",
            "api_secret": "old-secret",
            "dry_run": True,
            "validate_account": True,
            "max_rate_calls_per_minute": 1100,
        },
    )()
    saved = {}

    monkeypatch.setattr("simple_ai_trading.cli.load_runtime", lambda: current)
    monkeypatch.setattr("simple_ai_trading.cli.save_runtime", lambda cfg: saved.setdefault("cfg", cfg) or cfg)
    monkeypatch.setattr(
        "simple_ai_trading.cli._build_client",
        lambda _runtime: type(
            "C",
            (),
            {
                "session": SimpleNamespace(close=lambda: None),
                "ping": lambda self: None,
                "ensure_btcusdc": lambda self: None,
                "get_account": lambda self: {},
            },
        )(),
    )

    ui = _AsyncUI(
        forms=[
            {
                "market_type": "futures",
                "interval": "1h",
                "testnet": "yes",
                "api_key": "new-key",
                "api_secret": "new-secret",
                "dry_run": "no",
                "validate_account": "yes",
                "max_rate_calls_per_minute": "1500",
            }
        ]
    )
    result = asyncio.run(_action("Runtime settings").run(ui))

    assert result == 0
    assert saved["cfg"].market_type == "futures"
    assert saved["cfg"].interval == "1h"
    assert saved["cfg"].api_key == "new-key"
    assert saved["cfg"].dry_run is False
    assert saved["cfg"].max_rate_calls_per_minute == 1500


def test_tui_strategy_action_builds_full_strategy_args(monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr("simple_ai_trading.cli.load_strategy", lambda: StrategyConfig())

    def fake_strategy(args):
        captured["args"] = args
        return 0

    monkeypatch.setattr("simple_ai_trading.cli.command_strategy", fake_strategy)

    ui = _AsyncUI(
        multiselects=[["momentum_1", "rsi"]],
        forms=[
            {
                "profile": "custom",
                "leverage": "3",
                "risk": "0.02",
                "max_position": "0.3",
                "stop": "0.01",
                "take": "0.05",
                "cooldown": "1",
                "max_open": "2",
                "max_trades_per_day": "7",
                "signal_threshold": "0.6",
                "max_drawdown": "0.2",
                "max_daily_loss": "0.01",
                "max_session_loss": "0.02",
                "max_consecutive_losses": "3",
                "max_network_errors": "4",
                "recovery_cooldown_seconds": "30",
                "taker_fee_bps": "2",
                "slippage_bps": "4",
                "label_threshold": "0.002",
                "model_lookback": "300",
                "training_epochs": "500",
                "confidence_beta": "0.9",
                "feature_window_short": "12",
                "feature_window_long": "48",
                "external_signals": "yes",
                "external_signal_max_adjustment": "0.05",
                "external_signal_min_providers": "3",
                "external_signal_ttl": "120",
                "external_signal_timeout": "2.5",
                "external_news_ai": "yes",
                "external_news_ai_model": "gemma4:e4b",
                "external_news_provider_limit": "40",
                "external_provider_parallelism": "12",
                "external_provider_jitter": "0.1",
                "external_poll_jitter": "1.0",
                "telemetry_db": "data/trading_telemetry.sqlite",
                "source_grading": "yes",
                "source_grading_interval": "3600",
                "source_grade_max_age_hours": "168",
            }
        ],
    )
    result = asyncio.run(_action("Strategy settings").run(ui))

    assert result == 0
    assert captured["args"].leverage == 3.0
    assert captured["args"].profile == "custom"
    assert captured["args"].feature_window_short == 12
    assert captured["args"].feature_window_long == 48
    assert captured["args"].training_epochs == 500
    assert captured["args"].confidence_beta == 0.9
    assert captured["args"].max_daily_loss == 0.01
    assert captured["args"].max_session_loss == 0.02
    assert captured["args"].max_consecutive_losses == 3
    assert captured["args"].max_network_errors == 4
    assert captured["args"].recovery_cooldown_seconds == 30
    assert captured["args"].external_signals is True
    assert captured["args"].external_signal_min_providers == 3
    assert captured["args"].external_news_ai is True
    assert captured["args"].external_news_provider_limit == 40
    assert captured["args"].source_grade_max_age_hours == 168.0
    assert captured["args"].set_features == "momentum_1,rsi"


def test_tui_strategy_shortcut_is_keyboard_navigable_in_textual_runtime(monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr("simple_ai_trading.cli.load_strategy", lambda: StrategyConfig())

    def fake_strategy(args):
        captured["args"] = args
        return 0

    monkeypatch.setattr("simple_ai_trading.cli.command_strategy", fake_strategy)

    async def runner() -> None:
        app = OperatorApp(
            title_text="console",
            actions=[_action("Strategy settings")],
            snapshot_provider=lambda _width=70: "snapshot",
        )
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert app.query_one("#actions").has_focus
            task = asyncio.create_task(app.action_run_selected())
            for _ in range(5):
                await pilot.pause()
                if len(app.screen_stack) > 1 and app.focused is not None:
                    break
            assert type(app.screen_stack[-1]).__name__ == "MultiSelectScreen"
            assert app.focused.id == "feature-list"
            await pilot.press("down")
            await pilot.press("space")
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert type(app.screen_stack[-1]).__name__ == "FormScreen"
            assert app.focused.id == "field-profile"
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert len(app.screen_stack) == 1
            assert "complete" in str(app.query_one("#status").content)
            await asyncio.wait_for(task, timeout=5)

    asyncio.run(runner())
    assert captured["args"].set_features


def test_tui_settings_submenus_are_keyboard_navigable_in_textual_runtime(monkeypatch) -> None:
    runtime = _runtime_config()
    strategy = StrategyConfig()
    saved_runtime = []
    saved_strategy = []
    captured_strategy = {}

    monkeypatch.setattr("simple_ai_trading.cli.load_runtime", lambda: runtime)
    monkeypatch.setattr("simple_ai_trading.cli.save_runtime", lambda cfg: saved_runtime.append(cfg) or cfg)
    monkeypatch.setattr("simple_ai_trading.cli.load_strategy", lambda: strategy)
    monkeypatch.setattr("simple_ai_trading.cli.save_strategy", lambda cfg: saved_strategy.append(cfg) or cfg)
    from simple_ai_trading.compute import BackendInfo

    # This is a keyboard-navigation test, not an accelerator detection test.
    backend_calls = []

    def resolve_fixture(requested):
        backend_calls.append(requested)
        return BackendInfo(requested, "cpu", "cpu", "fixture", "local UI fixture")

    monkeypatch.setattr("simple_ai_trading.compute.resolve_backend", resolve_fixture)

    def fake_strategy(args):
        captured_strategy["args"] = args
        return 0

    monkeypatch.setattr("simple_ai_trading.cli.command_strategy", fake_strategy)

    async def drive_settings(option_index: int, *, expect_screen: str, save: bool = True) -> None:
        async def wait_for_screen(app: OperatorApp, expected: str) -> None:
            for _ in range(50):
                await asyncio.sleep(0.01)
                if type(app.screen_stack[-1]).__name__ == expected:
                    return
            raise AssertionError(
                f"expected {expected}, got {type(app.screen_stack[-1]).__name__}"
            )

        app = OperatorApp(
            title_text="console",
            actions=[_action("Settings")],
            snapshot_provider=lambda _width=70: "snapshot",
        )
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(app.action_run_selected())
            for _ in range(5):
                await pilot.pause()
                if len(app.screen_stack) > 1 and app.focused is not None:
                    break
            assert type(app.screen_stack[-1]).__name__ == "MenuScreen"
            for _ in range(option_index):
                await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause()
            assert type(app.screen_stack[-1]).__name__ == expect_screen
            if expect_screen == "MultiSelectScreen":
                await pilot.press("ctrl+s")
                await pilot.pause()
                assert type(app.screen_stack[-1]).__name__ == "FormScreen"
            if save:
                await pilot.press("ctrl+s")
            else:
                await pilot.press("escape")
            await wait_for_screen(app, "MenuScreen")
            assert type(app.screen_stack[-1]).__name__ == "MenuScreen"
            await pilot.press("escape")
            for _ in range(50):
                await asyncio.sleep(0.01)
                if len(app.screen_stack) == 1:
                    break
            assert len(app.screen_stack) == 1
            assert "complete" in str(app.query_one("#status").content)
            await asyncio.wait_for(task, timeout=5)

    asyncio.run(drive_settings(0, expect_screen="FormScreen"))
    asyncio.run(drive_settings(1, expect_screen="MultiSelectScreen"))
    asyncio.run(drive_settings(2, expect_screen="FormScreen"))
    asyncio.run(drive_settings(3, expect_screen="FormScreen"))

    assert len(backend_calls) == 1
    assert saved_runtime
    assert captured_strategy["args"].set_features
    assert saved_strategy


def test_tui_settings_menu_accepts_fallback_shortcuts_in_textual_runtime(monkeypatch) -> None:
    runtime = _runtime_config()
    strategy = StrategyConfig()
    captured_strategy = {}

    monkeypatch.setattr("simple_ai_trading.cli.load_runtime", lambda: runtime)
    monkeypatch.setattr("simple_ai_trading.cli.save_runtime", lambda cfg: cfg)
    monkeypatch.setattr("simple_ai_trading.cli.load_strategy", lambda: strategy)
    monkeypatch.setattr("simple_ai_trading.cli.save_strategy", lambda cfg: cfg)

    def fake_strategy(args):
        captured_strategy["args"] = args
        return 0

    monkeypatch.setattr("simple_ai_trading.cli.command_strategy", fake_strategy)

    async def runner() -> None:
        app = OperatorApp(
            title_text="console",
            actions=[_action("Settings")],
            snapshot_provider=lambda _width=70: "snapshot",
        )
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(app.action_run_selected())
            for _ in range(5):
                await pilot.pause()
                if len(app.screen_stack) > 1 and app.focused is not None:
                    break
            assert type(app.screen_stack[-1]).__name__ == "MenuScreen"
            menu = app.screen.query_one("#menu-list")
            await pilot.press("j")
            await pilot.pause()
            assert menu.highlighted == 1
            await pilot.press("k")
            await pilot.pause()
            assert menu.highlighted == 0
            await pilot.press("2")
            await pilot.pause()
            assert type(app.screen_stack[-1]).__name__ == "MultiSelectScreen"
            await pilot.press("2")
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert type(app.screen_stack[-1]).__name__ == "FormScreen"
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert type(app.screen_stack[-1]).__name__ == "MenuScreen"
            await pilot.press("5")
            await pilot.pause()
            assert len(app.screen_stack) == 1
            await asyncio.wait_for(task, timeout=5)

    asyncio.run(runner())
    assert captured_strategy["args"].set_features


def test_tui_all_numbered_menu_choices_are_reachable_in_textual_runtime(monkeypatch) -> None:
    runtime = _runtime_config(api_key="fake-api-key", api_secret="fake-secret", managed_usdc=1000.0, managed_btc=0.0)
    strategy = StrategyConfig()

    monkeypatch.setattr("simple_ai_trading.cli.load_runtime", lambda: runtime)
    monkeypatch.setattr("simple_ai_trading.cli.save_runtime", lambda cfg: cfg)
    monkeypatch.setattr("simple_ai_trading.cli.load_strategy", lambda: strategy)
    monkeypatch.setattr("simple_ai_trading.cli.save_strategy", lambda cfg: cfg)
    monkeypatch.setattr("simple_ai_trading.cli.command_strategy", lambda _args: 0)
    monkeypatch.setattr(
        "simple_ai_trading.cli._build_client",
        lambda _runtime: type(
            "FundsClient",
            (),
            {"get_account": lambda self: {"balances": [{"asset": "USDC", "free": "250"}, {"asset": "BTC", "free": "0.5"}]}},
        )(),
    )

    async def wait_for_modal(app: OperatorApp, expected: str) -> None:
        for _ in range(10):
            await asyncio.sleep(0)
            if type(app.screen_stack[-1]).__name__ == expected:
                return
        raise AssertionError(f"expected {expected}, got {type(app.screen_stack[-1]).__name__}")

    async def drive_menu(action_title: str, key: str, expected_screen: str, close_key: str) -> None:
        app = OperatorApp(
            title_text="console",
            actions=[_action(action_title)],
            snapshot_provider=lambda _width=70: "snapshot",
        )
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(app.action_run_selected())
            await wait_for_modal(app, "MenuScreen")
            await pilot.press(key)
            await pilot.pause()
            if expected_screen == "Root":
                assert len(app.screen_stack) == 1
                await asyncio.wait_for(task, timeout=5)
                return
            await wait_for_modal(app, expected_screen)
            if expected_screen == "MenuScreen":
                await pilot.press(close_key)
            elif expected_screen == "ConfirmScreen":
                assert app.focused.id == "cancel"
                await pilot.press("enter")
                await wait_for_modal(app, "MenuScreen")
                await pilot.press(close_key)
            else:
                await pilot.press("escape")
                await wait_for_modal(app, "MenuScreen")
                await pilot.press(close_key)
            await pilot.pause()
            assert len(app.screen_stack) == 1
            await asyncio.wait_for(task, timeout=5)

    for key, expected in (
        ("1", "FormScreen"),
        ("2", "MultiSelectScreen"),
        ("3", "FormScreen"),
        ("4", "FormScreen"),
        ("5", "Root"),
    ):
        asyncio.run(drive_menu("Settings", key, expected, "5"))

    for key, expected in (
        ("1", "MenuScreen"),
        ("2", "FormScreen"),
        ("3", "FormScreen"),
        ("4", "MenuScreen"),
        ("5", "MenuScreen"),
        ("6", "Root"),
    ):
        asyncio.run(drive_menu("Funds", key, expected, "6"))


def test_tui_funds_menu_is_keyboard_navigable_in_textual_runtime(monkeypatch) -> None:
    runtime = _runtime_config(api_key="fake-api-key", api_secret="fake-secret", managed_usdc=1000.0, managed_btc=0.0)
    monkeypatch.setattr("simple_ai_trading.cli.load_runtime", lambda: runtime)

    async def runner() -> None:
        app = OperatorApp(
            title_text="console",
            actions=[_action("Funds")],
            snapshot_provider=lambda _width=70: "snapshot",
        )
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(app.action_run_selected())
            for _ in range(5):
                await pilot.pause()
                if len(app.screen_stack) > 1 and app.focused is not None:
                    break
            assert type(app.screen_stack[-1]).__name__ == "MenuScreen"
            for _ in range(5):
                await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause()
            assert len(app.screen_stack) == 1
            assert "complete" in str(app.query_one("#status").content)
            await asyncio.wait_for(task, timeout=5)

    asyncio.run(runner())


def test_tui_signed_actions_default_confirmation_to_cancel_in_textual_runtime(monkeypatch) -> None:
    monkeypatch.setattr(
        "simple_ai_trading.cli.load_runtime",
        lambda: _runtime_config(testnet=True, dry_run=False, api_key="fake-api-key", api_secret="fake-secret"),
    )
    live_calls = []
    roundtrip_calls = []
    monkeypatch.setattr(
        "simple_ai_trading.cli.command_live",
        lambda args: live_calls.append(args) or 0,
    )
    monkeypatch.setattr(
        "simple_ai_trading.cli.command_spot_roundtrip",
        lambda args: roundtrip_calls.append(args) or 0,
    )

    async def drive(title: str) -> None:
        app = OperatorApp(
            title_text="console",
            actions=[_action(title)],
            snapshot_provider=lambda _width=70: "snapshot",
        )
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(app.action_run_selected())
            for _ in range(5):
                await pilot.pause()
                if len(app.screen_stack) > 1 and app.focused is not None:
                    break
            assert type(app.screen_stack[-1]).__name__ == "FormScreen"
            await pilot.press("ctrl+s")
            for _ in range(5):
                await pilot.pause()
                if type(app.screen_stack[-1]).__name__ == "ConfirmScreen":
                    break
            assert type(app.screen_stack[-1]).__name__ == "ConfirmScreen"
            assert app.focused.id == "cancel"
            await pilot.press("enter")
            await pilot.pause()
            assert len(app.screen_stack) == 1
            assert "complete" in str(app.query_one("#status").content)
            await asyncio.wait_for(task, timeout=5)

    asyncio.run(drive("Testnet loop"))
    asyncio.run(drive("Spot roundtrip"))
    assert live_calls == []
    assert roundtrip_calls == []


def test_tui_fetch_train_tune_and_backtest_actions_build_expected_args(monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr(
        "simple_ai_trading.cli.load_runtime",
        lambda: type("R", (), {"symbol": "BTCUSDC", "interval": "15m", "market_type": "spot"})(),
    )
    monkeypatch.setattr("simple_ai_trading.cli.command_fetch", lambda args: captured.__setitem__("fetch", args) or 0)
    monkeypatch.setattr("simple_ai_trading.cli.command_train", lambda args: captured.__setitem__("train", args) or 0)
    monkeypatch.setattr("simple_ai_trading.cli.command_tune", lambda args: captured.__setitem__("tune", args) or 0)
    monkeypatch.setattr("simple_ai_trading.cli.command_backtest", lambda args: captured.__setitem__("backtest", args) or 0)

    asyncio.run(
        _action("Fetch candles").run(
            _AsyncUI(forms=[{"limit": "400", "output": "tmp/fetch.json"}])
        )
    )
    asyncio.run(
        _action("Train model").run(
            _AsyncUI(
                forms=[
                    {
                        "input": "data/in.json",
                        "output": "data/out.json",
                        "preset": "custom",
                        "epochs": "99",
                        "seed": "11",
                        "walk_forward": "yes",
                        "walk_forward_train": "310",
                        "walk_forward_test": "70",
                        "walk_forward_step": "20",
                        "calibrate_threshold": "no",
                    }
                ]
            )
        )
    )
    asyncio.run(
        _action("Tune strategy").run(
            _AsyncUI(
                forms=[
                    {
                        "input": "data/tune.json",
                        "window_mode": "range",
                        "lookback_days": "30",
                        "from_date": "2024-01-01",
                        "to_date": "2024-02-01",
                        "save_best": "yes",
                        "min_risk": "0.003",
                        "max_risk": "0.03",
                        "steps": "4",
                        "min_leverage": "1",
                        "max_leverage": "10",
                        "min_threshold": "0.5",
                        "max_threshold": "0.8",
                        "min_take": "0.01",
                        "max_take": "0.04",
                        "min_stop": "0.01",
                        "max_stop": "0.03",
                    }
                ]
            )
        )
    )
    asyncio.run(
        _action("Backtest").run(
            _AsyncUI(forms=[{"input": "data/back.json", "model": "data/model.json", "start_cash": "1500"}])
        )
    )

    assert captured["fetch"].limit == 400
    assert captured["train"].walk_forward is True
    assert captured["train"].calibrate_threshold is False
    assert captured["train"].preset == "custom"
    assert captured["tune"].from_date == "2024-01-01"
    assert captured["tune"].to_date == "2024-02-01"
    assert captured["backtest"].start_cash == 1500.0


def test_tui_local_audit_action_builds_expected_args(monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr("simple_ai_trading.cli.command_audit", lambda args: captured.__setitem__("audit", args) or 0)

    result = asyncio.run(
        _action("Local audit").run(
            _AsyncUI(forms=[{"input": "data/history.json", "model": "data/model.json"}])
        )
    )

    assert result == 0
    assert captured["audit"].input == "data/history.json"
    assert captured["audit"].model == "data/model.json"


def test_tui_local_audit_action_cancelled(capsys) -> None:
    result = asyncio.run(_action("Local audit").run(_AsyncUI(forms=[None])))
    assert result == 0
    assert "Data/model audit cancelled." in capsys.readouterr().out


def test_tui_evaluate_and_pipeline_actions(monkeypatch) -> None:
    captured = {"order": []}
    monkeypatch.setattr(
        "simple_ai_trading.cli.load_runtime",
        lambda: type("R", (), {"symbol": "BTCUSDC", "interval": "15m", "market_type": "spot"})(),
    )
    monkeypatch.setattr("simple_ai_trading.cli.command_evaluate", lambda args: captured.setdefault("evaluate", args) or 0)
    monkeypatch.setattr("simple_ai_trading.cli.command_prepare", lambda args: captured["order"].append(("prepare", args.model, args.online_doctor)) or 0)
    monkeypatch.setattr("simple_ai_trading.cli.command_evaluate", lambda args: captured["order"].append(("evaluate", args.model)) or 0)

    ui_eval = _AsyncUI(
        forms=[
            {
                "input": "data/eval.json",
                "model": "data/eval-model.json",
                "threshold": "0.61",
                "calibrate_threshold": "yes",
            }
        ]
    )
    asyncio.run(_action("Evaluate").run(ui_eval))

    ui_pipeline = _AsyncUI(
        forms=[
            {
                "historical": "tmp/history.json",
                "model": "tmp/model.json",
                "limit": "220",
                "preset": "quick",
                "epochs": "50",
                "seed": "7",
                "start_cash": "1000",
                "online_doctor": "yes",
            }
        ]
    )
    asyncio.run(_action("Prepare system").run(ui_pipeline))

    assert captured["order"] == [
        ("evaluate", "data/eval-model.json"),
        ("prepare", "tmp/model.json", True),
    ]


def test_tui_live_and_roundtrip_actions(monkeypatch, capsys) -> None:
    calls = []
    roundtrip_calls = []
    monkeypatch.setattr(
        "simple_ai_trading.cli.load_runtime",
        lambda: _runtime_config(testnet=True, dry_run=False, api_key="fake-api-key", api_secret="fake-secret"),
    )
    monkeypatch.setattr("simple_ai_trading.cli.command_live", lambda args: calls.append(args) or 0)
    monkeypatch.setattr("simple_ai_trading.cli.command_spot_roundtrip", lambda args: roundtrip_calls.append(args) or 0)

    asyncio.run(
        _action("Paper loop").run(
            _AsyncUI(
                forms=[
                    {
                        "model": "data/model.json",
                        "steps": "3",
                        "sleep": "0",
                        "retrain_interval": "1",
                        "retrain_window": "120",
                        "retrain_min_rows": "100",
                    }
                ]
            )
        )
    )
    asyncio.run(
        _action("Testnet loop").run(
            _AsyncUI(
                forms=[
                    {
                        "model": "data/model.json",
                        "steps": "2",
                        "sleep": "0",
                        "retrain_interval": "0",
                        "retrain_window": "240",
                        "retrain_min_rows": "120",
                    }
                ],
                confirms=[True],
            )
        )
    )
    asyncio.run(
        _action("Testnet loop").run(
            _AsyncUI(
                forms=[
                    {
                        "model": "data/model.json",
                        "steps": "2",
                        "sleep": "0",
                        "retrain_interval": "0",
                        "retrain_window": "240",
                        "retrain_min_rows": "120",
                    }
                ],
                confirms=[False],
            )
        )
    )
    asyncio.run(
        _action("Spot roundtrip").run(
            _AsyncUI(forms=[{"quantity": "0.00008", "mode": "sell-buy"}], confirms=[True])
        )
    )

    assert calls[0].paper is True and calls[0].steps == 3
    assert calls[1].live is True and calls[1].steps == 2
    assert calls[0].model == "data/model.json"
    assert roundtrip_calls[0].mode == "sell-buy"
    assert roundtrip_calls[0].yes is True


def test_tui_help_action_writes_operator_help() -> None:
    ui = _AsyncUI()
    result = asyncio.run(_action("Help").run(ui))
    assert result == 0
    assert any("Operator help" in entry for entry in ui.logs)


def test_recent_artifacts_and_summary(tmp_path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text('{"command":"train","timestamp":1,"runtime":{"symbol":"BTCUSDC","market_type":"spot"}}', encoding="utf-8")
    second.write_text('{"command":"backtest","timestamp":2,"runtime":{"symbol":"BTCUSDC","market_type":"spot"}}', encoding="utf-8")
    artifacts = _recent_artifacts(base_dir=tmp_path, limit=2)
    assert len(artifacts) == 2
    assert _artifact_summary(second).startswith("second.json command=backtest")


def test_recent_artifacts_survives_removal_after_observing_a_file(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transient = tmp_path / "transient.json"
    retained = tmp_path / "retained.json"
    vanished = tmp_path / "vanished.json"
    folder = tmp_path / "folder.json"
    for artifact in (transient, retained, vanished):
        artifact.write_text("{}", encoding="utf-8")
    folder.mkdir()
    original_stat = type(transient).stat
    observations = 0

    def stat_and_remove(path, *args, **kwargs):
        nonlocal observations
        if path == vanished:
            raise FileNotFoundError("report was removed before its metadata was read")
        metadata = original_stat(path, *args, **kwargs)
        if path == transient:
            observations += 1
            transient.unlink()
        return metadata

    monkeypatch.setattr(type(transient), "stat", stat_and_remove)
    recent = _recent_artifacts(base_dir=tmp_path, limit=2)

    assert retained in recent
    assert vanished not in recent and folder not in recent
    assert observations == 1
    assert _artifact_summary(transient).endswith("[unreadable]")
    assert _artifact_summary(retained).startswith("retained.json command=json")


def test_dashboard_reads_only_the_displayed_report_previews(tmp_path, monkeypatch):
    import os
    from simple_ai_trading import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    reports = tmp_path / "data"
    reports.mkdir()
    for index in range(8):
        path = reports / f"report-{index}.json"
        path.write_text('{"command":"backtest"}', encoding="utf-8")
        os.utime(path, ns=(index * 1_000_000_000, index * 1_000_000_000))

    previews = []
    original_preview = cli._artifact_summary

    def read_preview(path):
        previews.append(path.name)
        return original_preview(path)

    monkeypatch.setattr(cli, "_artifact_summary", read_preview)

    dashboard = cli._menu_dashboard_snapshot()

    assert previews == ["report-7.json", "report-6.json", "report-5.json"]
    assert "report-7.json" in dashboard and "report-5.json" in dashboard
    assert "report-4.json" not in dashboard


def test_show_recent_artifacts_handles_empty_and_populated(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr("simple_ai_trading.cli._recent_artifacts", lambda: [])
    assert _show_recent_artifacts() == 0
    assert "No recent artifacts" in capsys.readouterr().out

    payload = tmp_path / "artifact.json"
    payload.write_text('{"command":"evaluate","timestamp":3,"runtime":{"symbol":"BTCUSDC","market_type":"spot"}}', encoding="utf-8")
    monkeypatch.setattr("simple_ai_trading.cli._recent_artifacts", lambda: [payload])
    assert _show_recent_artifacts() == 0
    assert "Recent artifacts:" in capsys.readouterr().out


def test_show_account_overview_handles_missing_credentials(monkeypatch, capsys) -> None:
    monkeypatch.setattr("simple_ai_trading.cli.load_runtime", lambda: type("R", (), {"api_key": "", "api_secret": ""})())
    assert _show_account_overview() == 2
    assert "Account balances requires Binance API key" in capsys.readouterr().err


def test_show_account_overview_prints_balances(monkeypatch, capsys) -> None:
    runtime = type("R", (), {"api_key": "k", "api_secret": "s", "market_type": "spot", "testnet": True})()
    closed = []

    class _Client:
        session = SimpleNamespace(close=lambda: closed.append(True))

        def get_account(self):
            return {
                "balances": [
                    {"asset": "BTC", "free": "1.00000000", "locked": "0.00000000"},
                    {"asset": "USDC", "free": "10000.00000000", "locked": "0.00000000"},
                ]
            }

    monkeypatch.setattr("simple_ai_trading.cli.load_runtime", lambda: runtime)
    monkeypatch.setattr("simple_ai_trading.cli._build_client", lambda _runtime: _Client())
    assert _show_account_overview() == 0
    output = capsys.readouterr().out
    assert "Account balances" in output
    assert "BTC" in output
    assert "USDC" in output
    assert closed == [True]


@pytest.mark.parametrize(
    "product,payload,reason",
    [
        ("spot", {}, "spot_balances_missing_or_not_list"),
        ("spot", {"balances": None}, "spot_balances_missing_or_not_list"),
        (
            "spot",
            {"balances": [{"asset": "ETH", "free": "NaN", "locked": "0"}]},
            "spot_balance_quantity_invalid",
        ),
        ("futures", {"assets": []}, "futures_positions_missing_or_not_list"),
        ("futures", {"positions": []}, "futures_assets_missing_or_not_list"),
        (
            "futures",
            {"positions": [], "assets": [{"asset": "USDT", "availableBalance": "0"}]},
            "futures_asset_balance_invalid",
        ),
    ],
)
def test_account_overview_fails_when_balance_evidence_is_incomplete(
    monkeypatch, capsys, product, payload, reason
) -> None:
    from simple_ai_trading import cli

    runtime = _runtime_config(
        market_type=product, api_key="fixture-key", api_secret="fixture-secret"
    )
    closed = []
    client = SimpleNamespace(
        get_account=lambda: payload,
        session=SimpleNamespace(close=lambda: closed.append(True)),
    )
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    assert cli._show_account_overview() == 2
    message = capsys.readouterr().out
    assert "Account balances failed" in message and reason in message
    assert "No non-zero balances found." not in message
    assert closed == [True]


def test_command_live_rejects_conflicting_force_modes(capsys) -> None:
    args = argparse.Namespace(
        paper=True,
        live=True,
        leverage=None,
        steps=1,
        sleep=0,
        retrain_interval=0,
        retrain_window=10,
        retrain_min_rows=5,
    )
    assert command_live(args) == 2
    assert "Choose either --paper or --live" in capsys.readouterr().out


def test_command_live_blocks_unsafe_testnet_base_url(monkeypatch, capsys) -> None:
    monkeypatch.setenv("BINANCE_BASE_URL", "https://api.binance.com")
    monkeypatch.setattr(
        "simple_ai_trading.cli.load_runtime",
        lambda: _runtime_config(
            testnet=True,
            dry_run=False,
            api_key="fake-api-key",
            api_secret="fake-secret",
        ),
    )
    monkeypatch.setattr("simple_ai_trading.cli.load_strategy", StrategyConfig)
    args = argparse.Namespace(
        paper=False,
        live=True,
        leverage=None,
        external_signals=None,
        model="data/model.json",
        steps=1,
        sleep=0,
        retrain_interval=0,
        retrain_window=10,
        retrain_min_rows=5,
    )

    assert command_live(args) == 2
    assert "unsafe Binance base URL" in capsys.readouterr().err


def test_command_live_blocks_signed_retrain_interval(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "simple_ai_trading.cli.load_runtime",
        lambda: _runtime_config(
            testnet=True,
            dry_run=False,
            api_key="fake-api-key",
            api_secret="fake-secret",
        ),
    )
    monkeypatch.setattr("simple_ai_trading.cli.load_strategy", StrategyConfig)
    args = argparse.Namespace(
        paper=False,
        live=True,
        leverage=None,
        external_signals=None,
        model="data/model.json",
        steps=1,
        sleep=1,
        retrain_interval=3,
        retrain_window=300,
        retrain_min_rows=240,
    )

    assert command_live(args) == 2
    assert "cannot retrain inside the live loop" in capsys.readouterr().err


def test_filter_candles_for_time_window_handles_lookback_and_ranges() -> None:
    candles = [
        Candle(open_time=1_700_000_000_000, open=1.0, high=1.0, low=1.0, close=1.0, volume=1.0, close_time=1_700_000_059_999),
        Candle(open_time=1_700_086_400_000, open=1.0, high=1.0, low=1.0, close=1.0, volume=1.0, close_time=1_700_086_459_999),
        Candle(open_time=1_700_172_800_000, open=1.0, high=1.0, low=1.0, close=1.0, volume=1.0, close_time=1_700_172_859_999),
    ]
    lookback = _filter_candles_for_time_window(candles, lookback_days=1)
    assert len(lookback) == 1

    ranged = _filter_candles_for_time_window(candles, from_date="2023-11-15", to_date="2023-11-15")
    assert len(ranged) == 1


def test_tuning_lookback_uses_the_latest_closed_candle(monkeypatch) -> None:
    from simple_ai_trading import market_data

    start = 1_700_000_000_000
    monkeypatch.setattr(market_data.time, "time", lambda: (start + 2_000) / 1000)
    previous = Candle(start - 120_000, 1, 1, 1, 1, 1, start - 60_001)
    latest = Candle(start - 60_000, 1, 1, 1, 1, 1, start - 1)
    forming = Candle(start, 1, 1, 1, 1, 1, start + 2 * 86_400_000 - 1)

    selected = _filter_candles_for_time_window(
        [previous, latest, forming], lookback_days=1
    )

    assert selected == [previous, latest]


def test_tuning_window_accepts_offset_and_epoch_bounds_on_candle_opens() -> None:
    start = 1_704_067_200_000
    candles = [
        Candle(
            open_time=start + index * 60_000,
            close_time=start + (index + 1) * 60_000 - 1,
            open=1.0,
            high=1.0,
            low=1.0,
            close=1.0,
            volume=1.0,
        )
        for index in range(3)
    ]

    selected = _filter_candles_for_time_window(
        candles,
        from_date="2023-12-31T19:01:00-05:00",
        to_date=str(start + 60_000),
    )

    assert selected == candles[1:2]
    assert _filter_candles_for_time_window(candles, to_date="9999-12-31") == candles


def test_filter_candles_for_time_window_rejects_invalid_inputs() -> None:
    candles = []
    try:
        _filter_candles_for_time_window(candles, lookback_days=0)
    except ValueError as exc:
        assert "lookback_days" in str(exc)
    else:
        raise AssertionError("expected ValueError")

    try:
        _filter_candles_for_time_window(candles, lookback_days=5, from_date="2024-01-01")
    except ValueError as exc:
        assert "cannot be combined" in str(exc)
    else:
        raise AssertionError("expected ValueError")

    try:
        _filter_candles_for_time_window(candles, from_date="2024-02-01", to_date="2024-01-01")
    except ValueError as exc:
        assert "from_date must be <=" in str(exc)
    else:
        raise AssertionError("expected ValueError")
