"""Comprehensive unit tests for the autonomous loop module."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from simple_ai_trading.api import BinanceAPIError
from simple_ai_trading.binance_paper import BinancePaperBroker
from simple_ai_trading.autonomous import (
    AutonomousConfig,
    AutonomousControl,
    Decision,
    Heartbeat,
    LoopResult,
    STATE_PAUSED,
    STATE_RUNNING,
    STATE_STOPPED,
    STATE_STOPPING,
    _close_to_trade,
    _default_decision,
    _directional_confidence,
    _entry_gate,
    _evaluate_auto_close,
    _apply_close_order,
    _loss_budget_guard,
    _apply_open_order,
    _open_position_from_decision,
    _submit_durable_open_position,
    close_all_open_positions,
    close_tracked_open_positions,
    ensure_api_budget_headroom,
    ensure_credentials,
    ensure_testnet,
    run_loop,
)
from simple_ai_trading.reconciliation import (
    ReconciliationMismatch,
    ReconciliationReport,
)
from simple_ai_trading.logging_ext import reset as reset_logger
from simple_ai_trading.objective import get_objective
from simple_ai_trading.positions import (
    ClosedTrade,
    OpenPosition,
    PositionsStore,
    bot_client_order_id,
    new_position_id,
)
from simple_ai_trading.types import RuntimeConfig, StrategyConfig


@pytest.fixture(autouse=True)
def _reset_logger():
    reset_logger()
    yield
    reset_logger()


class FakeClient:
    base_url = "https://testnet.binance.vision"

    def execution_scope(self):
        from simple_ai_trading.binance_execution_scope import BinanceExecutionScope

        return BinanceExecutionScope.from_api_key(
            self.base_url, "spot", "offline-placeholder"
        )

    def __init__(self, price: float = 100.0):
        self._price = price
        self.orders: list[dict[str, object]] = []

    def get_symbol_price(self, symbol: str):
        return (float(self._price), 0)

    def get_book_ticker(self, symbol: str):
        spread = max(0.01, abs(float(self._price)) * 0.0001)
        return {
            "symbol": symbol,
            "bidPrice": str(float(self._price) - spread),
            "bidQty": "1000000",
            "askPrice": str(float(self._price) + spread),
            "askQty": "1000000",
        }

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        *,
        dry_run: bool,
        leverage: float = 1.0,
        reduce_only: bool = False,
        client_order_id: str | None = None,
        expected_scope=None,
        before_dispatch=None,
    ):
        if before_dispatch is not None:
            before_dispatch()
        order = {
            "orderId": len(self.orders) + 1,
            "clientOrderId": client_order_id or "",
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "executedQty": str(quantity),
            "fills": [
                {
                    "qty": str(quantity),
                    "price": str(self._price),
                    "commission": "0",
                    "commissionAsset": "BTC",
                }
            ],
            "avgPrice": str(self._price),
            "status": "FILLED",
            "reduceOnly": reduce_only,
            "dryRun": dry_run,
            "leverage": leverage,
        }
        self.orders.append(order)
        return order

    def get_order(
        self,
        symbol: str,
        *,
        order_id=None,
        orig_client_order_id=None,
        expected_scope=None,
        expected_order_binding=None,
    ):
        for order in self.orders:
            if order.get("symbol") != symbol:
                continue
            if order_id is not None and str(order.get("orderId")) == str(order_id):
                return order
            if (
                orig_client_order_id is not None
                and order.get("clientOrderId") == orig_client_order_id
            ):
                return order
        raise BinanceAPIError("order not found")


def test_submit_open_position_passes_notional_to_bracket_aware_client(
    tmp_path, enrolled_binance_runtime
) -> None:
    class BracketAwareClient(FakeClient):
        def execution_scope(self):
            from simple_ai_trading.binance_execution_scope import (
                BinanceExecutionScope,
                BINANCE_FUTURES_TESTNET,
            )

            return BinanceExecutionScope.from_api_key(
                BINANCE_FUTURES_TESTNET, "futures", "offline-placeholder"
            )

        def get_max_leverage_for_notional(self, _symbol: str, _notional: float) -> int:
            return 5

        def place_order(self, *args, notional: float | None = None, **kwargs):
            order = super().place_order(*args, **kwargs)
            order["notional"] = notional
            return order

    position = OpenPosition(
        id="pos-1",
        symbol="BTCUSDC",
        market_type="futures",
        side="LONG",
        qty=0.05,
        entry_price=50_000.0,
        leverage=10.0,
        opened_at_ms=0,
        notional=2_500.0,
        dry_run=False,
        open_client_order_id="sait-o-test",
    )
    client = BracketAwareClient(price=50_000.0)

    store = PositionsStore(tmp_path)
    enrolled_binance_runtime(
        store, client.execution_scope(), opening_policy_quote="USDC"
    )
    submitted = _submit_durable_open_position(client, position, store)

    assert client.orders[0]["notional"] == pytest.approx(2_500.0)
    assert submitted.exchange_status == "FILLED"


def _make_config(tmp_path: Path, **overrides) -> AutonomousConfig:
    defaults = dict(
        objective="default",
        poll_seconds=0.0,  # intentionally below the floor
        stop_after_iterations=1,
        heartbeat_every=1,
        dry_run=True,
        control_path=tmp_path / "state.json",
        heartbeat_path=tmp_path / "heartbeat.json",
        positions_root=tmp_path / "autonomous",
        log_path=tmp_path / "autonomous.log",
    )
    defaults.update(overrides)
    return AutonomousConfig(**defaults)


def _capital_policy_for(cfg, strategy):
    return {
        "quote_asset": "USDC",
        "reference_cash_quote": str(cfg.starting_reference_cash),
        "maximum_daily_loss_fraction": str(strategy.max_daily_loss_pct),
        "maximum_lifetime_loss_fraction": str(strategy.max_session_loss_pct),
        "maximum_settled_peak_drawdown_fraction": str(strategy.max_drawdown_limit),
        "maximum_consecutive_losses": strategy.max_consecutive_losses,
    }


def _runtime(
    testnet: bool = True, *, api_key: str = "k", api_secret: str = "s"
) -> RuntimeConfig:
    return RuntimeConfig(
        symbol="BTCUSDC",
        interval="15m",
        market_type="spot",
        testnet=testnet,
        api_key=api_key,
        api_secret=api_secret,
        dry_run=True,
        managed_usdc=1000.0,
    )


def _strategy() -> StrategyConfig:
    return StrategyConfig()


# ----- AutonomousControl ----------------------------------------------------


def test_control_write_rejects_invalid_state(tmp_path: Path) -> None:
    ctl = AutonomousControl(path=tmp_path / "state.json")
    with pytest.raises(ValueError):
        ctl.write("NOT_A_STATE")


def test_control_write_then_read_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    ctl = AutonomousControl(path=path)
    ctl.write(STATE_RUNNING, note="hello")
    payload = ctl.read()
    assert payload["state"] == STATE_RUNNING
    assert payload["note"] == "hello"
    assert ctl.state() == STATE_RUNNING


def test_control_preserves_active_execution_mode_across_safety_states(
    tmp_path: Path,
) -> None:
    ctl = AutonomousControl(path=tmp_path / "state.json")
    ctl.write(STATE_RUNNING, execution="live")
    ctl.write(STATE_PAUSED, note="operator pause")
    assert ctl.read()["execution"] == "live"
    ctl.write(STATE_STOPPING, note="operator stop")
    assert ctl.read()["execution"] == "live"
    with pytest.raises(ValueError, match="execution mode"):
        ctl.write(STATE_RUNNING, execution="mainnet")


def test_control_read_when_missing_returns_stopped(tmp_path: Path) -> None:
    ctl = AutonomousControl(path=tmp_path / "missing.json")
    payload = ctl.read()
    assert payload == {"state": STATE_STOPPED, "note": "", "ts_ms": 0}
    # and state() falls through to the default branch
    assert ctl.state() == STATE_STOPPED


def test_control_read_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text("not-valid-json", encoding="utf-8")
    ctl = AutonomousControl(path=path)
    assert ctl.read() == {"state": STATE_STOPPED, "note": "read-error", "ts_ms": 0}


def test_control_read_wrong_payload_type(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
    ctl = AutonomousControl(path=path)
    assert ctl.read() == {"state": STATE_STOPPED, "note": "malformed", "ts_ms": 0}


def test_control_read_unknown_execution_is_malformed(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps({"state": STATE_RUNNING, "execution": "mainnet"}),
        encoding="utf-8",
    )
    ctl = AutonomousControl(path=path)
    assert ctl.read() == {"state": STATE_STOPPED, "note": "malformed", "ts_ms": 0}


def test_control_read_unknown_state_is_malformed(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"state": "WEIRD"}), encoding="utf-8")
    ctl = AutonomousControl(path=path)
    assert ctl.read()["note"] == "malformed"


def test_control_state_defaults_when_state_is_empty(tmp_path: Path) -> None:
    """Covers the ``state() -> str(... or STATE_STOPPED)`` branch."""
    path = tmp_path / "state.json"
    # produce a malformed payload so read() returns a dict whose state key is
    # the default STOPPED; state() returns it directly.
    ctl = AutonomousControl(path=path)
    assert ctl.state() == STATE_STOPPED


# ----- Heartbeat ------------------------------------------------------------


def test_heartbeat_write_persists_under_tmp_path(tmp_path: Path) -> None:
    hb = Heartbeat(
        iteration=1,
        state=STATE_RUNNING,
        last_signal=0.42,
        last_side="LONG",
        last_price=100.0,
        open_positions=0,
        realized_pnl=0.0,
        unrealized_pnl=0.0,
        objective="default",
        updated_at_ms=1,
    )
    target = tmp_path / "nested" / "heartbeat.json"
    hb.write(target)
    assert target.exists()
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["iteration"] == 1
    assert data["last_side"] == "LONG"
    assert data["objective"] == "default"


# ----- ensure_testnet / ensure_credentials ----------------------------------


def test_ensure_testnet_raises_when_not_testnet() -> None:
    with pytest.raises(RuntimeError):
        ensure_testnet(_runtime(testnet=False))


def test_ensure_testnet_passes_when_testnet() -> None:
    ensure_testnet(_runtime(testnet=True))  # no raise


def test_ensure_testnet_passes_when_demo() -> None:
    ensure_testnet(RuntimeConfig(testnet=False, demo=True))  # no raise


def test_ensure_credentials_live_requires_key() -> None:
    cfg = AutonomousConfig(dry_run=False)
    with pytest.raises(RuntimeError):
        ensure_credentials(_runtime(api_key="", api_secret=""), cfg)


def test_ensure_credentials_live_with_keys_passes() -> None:
    cfg = AutonomousConfig(dry_run=False)
    ensure_credentials(_runtime(api_key="k", api_secret="s"), cfg)


def test_ensure_credentials_dry_run_short_circuits() -> None:
    cfg = AutonomousConfig(dry_run=True)
    ensure_credentials(_runtime(api_key="", api_secret=""), cfg)


def test_autonomous_live_blocks_when_api_budget_is_too_tight(tmp_path: Path) -> None:
    class _BudgetClient(FakeClient):
        last_request_info = {"rate_limit_headers": {"X-MBX-USED-WEIGHT-1M": "960"}}

        def get_exchange_info(self):
            return {
                "rateLimits": [
                    {
                        "rateLimitType": "REQUEST_WEIGHT",
                        "interval": "MINUTE",
                        "intervalNum": 1,
                        "limit": 1200,
                    }
                ]
            }

    runtime = _runtime()
    runtime = RuntimeConfig(**{**runtime.asdict(), "dry_run": False})
    cfg = _make_config(tmp_path, dry_run=False)
    client = _BudgetClient()

    with pytest.raises(RuntimeError, match="80%"):
        ensure_api_budget_headroom(runtime, client)
    with pytest.raises(RuntimeError, match="blocked startup"):
        run_loop(
            client,
            runtime,
            _strategy(),
            cfg,
            decision_fn=lambda *_args: Decision(
                side="FLAT", confidence=0.0, mark_price=100.0
            ),
        )
    assert not (tmp_path / "state.json").exists()


# ----- _evaluate_auto_close -------------------------------------------------


def _make_position(side: str = "LONG", entry: float = 100.0) -> OpenPosition:
    return OpenPosition(
        id=new_position_id(),
        symbol="BTCUSDC",
        market_type="spot",
        side=side,
        qty=0.1,
        entry_price=entry,
        leverage=1.0,
        opened_at_ms=0,
        notional=entry * 0.1,
    )


def test_evaluate_auto_close_take_profit_hits(tmp_path: Path) -> None:
    strat = StrategyConfig(take_profit_pct=0.01, stop_loss_pct=0.01)
    pos = _make_position("LONG", entry=100.0)
    cfg = AutonomousConfig()
    should_close, reason = _evaluate_auto_close(pos, 200.0, cfg, strat)
    assert should_close is True
    assert "take-profit" in reason


def test_evaluate_auto_close_stop_loss_hits_for_short(tmp_path: Path) -> None:
    strat = StrategyConfig(take_profit_pct=0.1, stop_loss_pct=0.01)
    pos = _make_position("SHORT", entry=100.0)
    cfg = AutonomousConfig()
    should_close, reason = _evaluate_auto_close(pos, 200.0, cfg, strat)
    # SHORT at 100, mark 200 => pnl_pct = -1.0 <= -0.01 => stop-loss
    assert should_close is True
    assert "stop-loss" in reason


def test_evaluate_auto_close_cfg_max_threshold(tmp_path: Path) -> None:
    strat = StrategyConfig(take_profit_pct=10.0, stop_loss_pct=10.0)
    pos = _make_position("LONG", entry=100.0)
    cfg = AutonomousConfig(max_unrealized_close_pct=0.05)
    should_close, reason = _evaluate_auto_close(pos, 110.0, cfg, strat)
    assert should_close is True
    assert "auto-take-profit" in reason


def test_evaluate_auto_close_cfg_min_threshold(tmp_path: Path) -> None:
    strat = StrategyConfig(take_profit_pct=10.0, stop_loss_pct=10.0)
    pos = _make_position("LONG", entry=100.0)
    cfg = AutonomousConfig(min_unrealized_close_pct=-0.01)
    should_close, reason = _evaluate_auto_close(pos, 90.0, cfg, strat)
    assert should_close is True
    assert "auto-stop-loss" in reason


def test_evaluate_auto_close_no_close_path(tmp_path: Path) -> None:
    strat = StrategyConfig(take_profit_pct=0.5, stop_loss_pct=0.5)
    pos = _make_position("LONG", entry=100.0)
    cfg = AutonomousConfig()
    should_close, reason = _evaluate_auto_close(pos, 101.0, cfg, strat)
    assert should_close is False
    assert reason == ""


def _stage_paper_position(
    cfg: AutonomousConfig,
    client: FakeClient,
    position: OpenPosition,
    *,
    taker_fee_bps: float = 10.0,
) -> OpenPosition:
    journal_path = (
        cfg.paper_journal_path or Path(cfg.positions_root) / "paper_execution.duckdb"
    )
    with BinancePaperBroker(
        journal_path,
        client,  # type: ignore[arg-type]
        market_type=position.market_type,
        taker_fee_bps=taker_fee_bps,
    ) as broker:
        opened, result = broker.open_position(position)
        assert opened is not None
        assert result.state == "FILLED"
        store = PositionsStore(root=cfg.positions_root)
        store.record_open(opened)
        assert broker.reconcile_positions(store).ok is True
    return opened


def test_evaluate_auto_close_uses_model_time_barrier_and_reverse_signal() -> None:
    pos = replace(_make_position("LONG", entry=100.0), opened_at_ms=1_000)
    strategy = StrategyConfig(
        take_profit_pct=0.5,
        stop_loss_pct=0.5,
        max_position_hold_bars=15,
    )

    before = _evaluate_auto_close(
        pos,
        100.0,
        AutonomousConfig(),
        strategy,
        decision_side="LONG",
        observed_at_ms=15_999,
        interval_ms=1_000,
    )
    timed = _evaluate_auto_close(
        pos,
        100.0,
        AutonomousConfig(),
        strategy,
        decision_side="LONG",
        observed_at_ms=16_000,
        interval_ms=1_000,
    )
    reversed_signal = _evaluate_auto_close(
        pos,
        100.0,
        AutonomousConfig(),
        strategy,
        decision_side="SHORT",
        observed_at_ms=2_000,
        interval_ms=1_000,
    )

    assert before == (False, "")
    assert timed == (True, "time-limit@15bars")
    assert reversed_signal == (True, "signal-reverse")


# ----- _open_position_from_decision ----------------------------------------


def test_open_position_from_decision_preserves_positive_price(tmp_path: Path) -> None:
    decision = Decision(side="LONG", confidence=0.7, mark_price=0.001)
    runtime = _runtime()
    strat = StrategyConfig()
    cfg = _make_config(tmp_path)
    position = _open_position_from_decision(
        decision,
        runtime,
        strat,
        get_objective("default"),
        cfg,
        clock=lambda: 1.0,
    )
    assert position.entry_price == 0.001
    assert position.side == "LONG"
    assert position.dry_run is True


def test_open_position_from_decision_live_sets_dry_run_false(tmp_path: Path) -> None:
    decision = Decision(side="LONG", confidence=0.7, mark_price=200.0)
    runtime = _runtime(api_key="k", api_secret="s")
    strat = StrategyConfig()
    cfg = _make_config(tmp_path, dry_run=False)
    position = _open_position_from_decision(
        decision,
        runtime,
        strat,
        get_objective("default"),
        cfg,
        clock=lambda: 2.0,
    )
    assert position.entry_price == 200.0
    assert position.notional == pytest.approx(80.0)
    assert position.qty == pytest.approx(0.4)
    assert position.dry_run is False
    assert position.opened_at_ms == 2000


def test_apply_open_order_infers_filled_status_from_execution() -> None:
    position = _make_position("LONG", entry=100.0)
    position.market_type = "futures"
    position.dry_run = False
    position.open_client_order_id = bot_client_order_id(position.id, "open")

    opened = _apply_open_order(
        position,
        {
            "orderId": 42,
            "clientOrderId": position.open_client_order_id,
            "executedQty": "0.5",
            "avgPrice": "101",
        },
    )

    assert opened.exchange_status == "FILLED"
    assert opened.open_exchange_order_id == "42"


def test_apply_open_order_rescales_modeled_entry_fee_to_exchange_fill() -> None:
    position = _make_position("LONG", entry=100.0)
    position.dry_run = False
    position.entry_fees = 0.01
    position.open_client_order_id = "sait-o-fee-scaling"

    opened = _apply_open_order(
        position,
        {
            "executedQty": "0.05",
            "avgPrice": "110",
            "orderId": "123",
            "clientOrderId": position.open_client_order_id,
            "symbol": position.symbol,
            "side": "BUY",
            "type": "MARKET",
            "status": "FILLED",
            "fills": [
                {
                    "qty": "0.05",
                    "price": "110",
                    "commission": "0",
                    "commissionAsset": "BTC",
                }
            ],
        },
    )

    assert opened.notional == pytest.approx(5.5)
    assert opened.entry_fees == pytest.approx(0.0055)


def test_apply_open_order_rejects_ack_without_execution() -> None:
    position = _make_position("LONG", entry=100.0)
    position.dry_run = False
    position.open_client_order_id = bot_client_order_id(position.id, "open")

    with pytest.raises(
        BinanceAPIError,
        match="open order response did not include resolved execution fill",
    ):
        _apply_open_order(
            position,
            {
                "orderId": 42,
                "clientOrderId": position.open_client_order_id,
                "status": "NEW",
                "origQty": str(position.qty),
                "price": "100",
            },
        )


def test_apply_close_order_rejects_ack_without_execution() -> None:
    position = _make_position("LONG", entry=100.0)
    trade = _close_to_trade(position, 99.0, "risk-close", clock=lambda: 3.0)

    with pytest.raises(
        BinanceAPIError,
        match="close order response did not include resolved execution fill",
    ):
        _apply_close_order(
            trade,
            {
                "orderId": 43,
                "clientOrderId": bot_client_order_id(position.id, "close"),
                "status": "NEW",
                "origQty": str(trade.qty),
                "price": "99",
            },
            bot_client_order_id(position.id, "close"),
        )


def test_apply_close_order_recomputes_after_cost_pnl_from_exchange_fill() -> None:
    position = _make_position("LONG", entry=100.0)
    position.entry_fees = 0.01
    trade = _close_to_trade(
        position,
        90.0,
        "risk-close",
        clock=lambda: 3.0,
        fees=position.entry_fees,
    )

    closed = _apply_close_order(
        trade,
        {
            "executedQty": "0.05",
            "avgPrice": "110",
        },
        bot_client_order_id(position.id, "close"),
        exit_taker_fee_bps=10.0,
    )

    assert closed.qty == pytest.approx(0.05)
    assert closed.exit_price == pytest.approx(110.0)
    assert closed.fees == pytest.approx(0.0105)
    assert closed.realized_pnl == pytest.approx(0.4895)
    assert closed.realized_pnl_pct == pytest.approx(0.0979)


# ----- _close_to_trade ------------------------------------------------------


def test_close_to_trade_long_profit(tmp_path: Path) -> None:
    pos = _make_position("LONG", entry=100.0)
    trade = _close_to_trade(pos, 200.0, "take-profit", clock=lambda: 3.0, fees=0.5)
    assert trade.realized_pnl > 0
    assert trade.realized_pnl_pct == pytest.approx(0.95)
    assert trade.fees == 0.5
    assert trade.closed_at_ms == 3000


def test_close_to_trade_short_loss(tmp_path: Path) -> None:
    pos = _make_position("SHORT", entry=100.0)
    trade = _close_to_trade(pos, 200.0, "stop-loss", clock=lambda: 0.0)
    assert trade.realized_pnl < 0
    assert trade.realized_pnl_pct == pytest.approx(-1.0)


# ----- _default_decision ----------------------------------------------------


def test_default_decision_returns_flat(tmp_path: Path) -> None:
    client = FakeClient(price=1234.0)
    decision = _default_decision(
        client, _runtime(), _strategy(), get_objective("default")
    )
    assert decision.side == "FLAT"
    assert decision.mark_price == 1234.0
    assert decision.confidence == 0.0


def test_directional_confidence_handles_short_and_invalid_values() -> None:
    assert (
        _directional_confidence(Decision(side="LONG", confidence=0.8, mark_price=1.0))
        == 0.8
    )
    assert (
        _directional_confidence(Decision(side="SHORT", confidence=0.2, mark_price=1.0))
        == 0.8
    )
    assert (
        _directional_confidence(Decision(side="LONG", confidence="bad", mark_price=1.0))
        == 0.0
    )


# ----- run_loop: integration-ish branches ----------------------------------


def _tick_clock():
    counter = {"v": 0}

    def clock():
        counter["v"] += 1
        return float(counter["v"])

    return clock


def test_run_loop_normal_flow_three_iterations(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=3)
    client = FakeClient()
    runtime = _runtime()
    strat = _strategy()

    def decision_fn(_c, _r, _s, _o):
        return Decision(side="FLAT", confidence=0.5, mark_price=100.0)

    sleeps: list[float] = []
    result = run_loop(
        client,
        runtime,
        strat,
        cfg,
        decision_fn=decision_fn,
        sleep=lambda d: sleeps.append(d),
        clock=_tick_clock(),
    )
    assert result.iterations == 3
    assert result.heartbeats_written == 3
    assert result.exit_reason == "iteration-cap"
    # final state file persisted as STOPPED
    state_payload = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state_payload["state"] == STATE_STOPPED
    # heartbeat file exists
    assert (tmp_path / "heartbeat.json").exists()
    # sleep was clamped to at least 1.0 (min interval)
    assert all(d >= 1.0 for d in sleeps)


def test_run_loop_closes_optional_ai_decision_worker_with_bounded_wait(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=1)
    close_timeouts: list[float] = []

    class ClosableDecision:
        def __call__(self, *_args):
            return Decision(side="FLAT", confidence=0.5, mark_price=100.0)

        def close(self, timeout_seconds: float) -> bool:
            close_timeouts.append(timeout_seconds)
            return True

    result = run_loop(
        FakeClient(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=ClosableDecision(),
        sleep=lambda _duration: None,
        clock=_tick_clock(),
    )
    assert result.exit_reason == "iteration-cap"
    assert close_timeouts == [0.25]


def test_run_loop_suspends_ai_entry_review_for_an_open_instrument(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=1)
    client = FakeClient(price=50.0)
    _stage_paper_position(cfg, client, _make_position("LONG", entry=50.0))
    review_boundaries: list[bool] = []

    class EntryAwareDecision:
        def set_entry_review_required(self, required: bool) -> None:
            review_boundaries.append(required)

        def __call__(self, *_args):
            return Decision(
                side="LONG",
                confidence=0.9,
                mark_price=50.0,
                ai_assist_entry_ready=True,
            )

    strategy = StrategyConfig(
        take_profit_pct=10.0,
        stop_loss_pct=10.0,
        max_open_positions=3,
    )
    result = run_loop(
        client,
        _runtime(),
        strategy,
        cfg,
        decision_fn=EntryAwareDecision(),
        sleep=lambda _duration: None,
        clock=_tick_clock(),
    )

    assert result.opened_trades == 0
    assert review_boundaries == [False]
    assert len(PositionsStore(root=cfg.positions_root).load_open()) == 1


def test_run_loop_paused_and_resumed_and_stopped(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=None)
    marker = AutonomousControl(cfg.control_path)
    decisions = []
    pauses = []

    def decide(*_args):
        decisions.append(marker.state())
        if len(decisions) == 1:
            marker.write(STATE_PAUSED)
        else:
            marker.write(STATE_STOPPING)
        return Decision(side="FLAT", confidence=0.0, mark_price=100.0)

    def resume_paused_worker(_seconds):
        pauses.append(marker.state())
        marker.write(STATE_RUNNING)

    result = run_loop(
        FakeClient(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=decide,
        sleep=resume_paused_worker,
        clock=_tick_clock(),
    )

    assert decisions == [STATE_RUNNING, STATE_RUNNING]
    assert pauses == [STATE_PAUSED]
    assert result.exit_reason == "operator-stop"


@pytest.mark.parametrize("pending_opening", [False, True])
def test_run_loop_operator_stop_closes_open_positions(
    tmp_path: Path, pending_opening: bool
) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=None)
    control_path = tmp_path / "state.json"
    store = PositionsStore(root=cfg.positions_root)
    client = FakeClient()
    _stage_paper_position(cfg, client, _make_position("LONG", entry=100.0))
    pending = replace(
        _make_position(),
        dry_run=False,
        open_client_order_id="sait-o-pending-opening",
        exchange_status="PENDING_OPEN",
    )

    def dec(_c, _r, _s, _o):
        client._price = 123.0
        if pending_opening:
            store.opening_intents.prepare(pending, scope=client.execution_scope())
        AutonomousControl(path=control_path).write(STATE_STOPPING)
        return Decision(side="FLAT", confidence=0.0, mark_price=123.0)

    result = run_loop(
        client,
        _runtime(),
        replace(_strategy(), take_profit_pct=10.0, stop_loss_pct=10.0),
        cfg,
        decision_fn=dec,
        sleep=lambda _d: None,
        clock=_tick_clock(),
    )

    assert result.exit_reason == "operator-stop"
    expected_state = STATE_STOPPING if pending_opening else STATE_STOPPED
    assert result.final_state == expected_state
    persisted = AutonomousControl(control_path).read()
    assert persisted["state"] == expected_state
    if pending_opening:
        assert (
            store.opening_intents.pending_position(scope=client.execution_scope())
            == pending
        )
        assert "unresolved_opening_intents=1" in persisted["note"]
    assert result.closed_trades == 1
    assert store.load_open() == []
    ledger = store.load_ledger()
    assert ledger[-1].exit_price == pytest.approx(122.9877)
    assert ledger[-1].reason == "operator-stop"


def test_close_all_open_positions_without_broker_preserves_position(
    tmp_path: Path,
) -> None:
    store = PositionsStore(root=tmp_path / "positions")
    position = _make_position("SHORT", entry=75.0)
    store.record_open(position)

    assert close_all_open_positions(store, None, "manual-stop", clock=lambda: 1.0) == 0
    assert store.load_open() == [position]
    assert store.load_ledger() == []


def test_run_loop_refuses_untracked_paper_position_without_mutation(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    store = PositionsStore(root=cfg.positions_root)
    position = _make_position("LONG", entry=100.0)
    store.record_open(position)

    with pytest.raises(RuntimeError, match="paper_position_intent_missing"):
        run_loop(
            FakeClient(),
            _runtime(),
            _strategy(),
            cfg,
            decision_fn=lambda *_: Decision(
                side="FLAT", confidence=0.0, mark_price=100.0
            ),
            sleep=lambda _d: None,
            clock=_tick_clock(),
        )

    assert store.load_open() == [position]
    assert store.load_ledger() == []


def test_paper_startup_reports_invalid_ledger_without_starting(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    store = PositionsStore(cfg.positions_root)
    payload = {**asdict(_make_position("LONG", entry=100.0)), "manual_override": True}
    store.root.mkdir()
    store.open_path.write_text(json.dumps([payload]), encoding="utf-8")
    before = store.open_path.read_bytes()

    with pytest.raises(RuntimeError, match="unknown_fields=manual_override"):
        run_loop(FakeClient(), _runtime(), _strategy(), cfg)

    assert not cfg.control_path.exists()
    assert store.open_path.read_bytes() == before
    assert not store.opening_intents.path.exists()


def test_paper_teardown_uses_one_validated_position_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)

    def decide(*_args):
        return Decision(side="FLAT", confidence=0.0, mark_price=100.0)

    def fail_on_second_read(_store):
        raise OSError("position ledger became unavailable before the second read")

    def close_reviewer(_timeout):
        monkeypatch.setattr(PositionsStore, "load_open", fail_on_second_read)
        return True

    setattr(decide, "close", close_reviewer)
    result = run_loop(FakeClient(), _runtime(), _strategy(), cfg, decision_fn=decide)

    assert result.final_state == STATE_STOPPED
    assert AutonomousControl(cfg.control_path).state() == STATE_STOPPED


def _stage_scoped_live_position(store: PositionsStore, position: OpenPosition) -> None:
    """Fixture a completed opening under an explicit simulated execution scope."""
    scope = FakeClient().execution_scope()
    requested = replace(position, exchange_status="PENDING_OPEN")
    position.open_exchange_order_id = "fixture-open"
    store.opening_intents.prepare(requested, scope=scope)
    store.record_open(position)
    store.opening_intents.record_complete(requested, position, scope=scope)


def test_close_tracked_live_verified_position_uses_reduce_only_order(
    tmp_path: Path, enrolled_binance_runtime
) -> None:
    store = PositionsStore(root=tmp_path / "positions")
    position = _make_position("LONG", entry=100.0)
    position.dry_run = False
    position.open_client_order_id = bot_client_order_id(position.id, "open")
    position.exchange_status = "FILLED"
    _stage_scoped_live_position(store, position)
    enrolled_binance_runtime(
        store, FakeClient().execution_scope(), execution=False, start=False
    )
    client = FakeClient(price=111.0)

    report = close_tracked_open_positions(
        store,
        111.0,
        "operator-stop",
        client=client,
        reduce_only=True,
        clock=lambda: 10.0,
    )

    assert report.ok is True
    assert report.closed == 1
    assert store.load_open() == []
    assert client.orders[-1]["side"] == "SELL"
    assert client.orders[-1]["reduceOnly"] is True
    assert client.orders[-1]["clientOrderId"] == bot_client_order_id(
        position.id, "close"
    )
    trade = store.load_ledger()[0]
    assert trade.close_client_order_id == bot_client_order_id(position.id, "close")
    assert trade.exchange_status == "FILLED"


@pytest.mark.parametrize("filename", ["open_positions.json", "ledger.json"])
def test_close_tracked_reports_a_damaged_position_pair_without_claiming_flatness(
    tmp_path, filename
):
    store = PositionsStore(tmp_path)
    broken = store.root / filename
    original = b'{"incomplete":'
    broken.write_bytes(original)

    report = close_tracked_open_positions(store, None, "operator-stop")

    assert not report.ok
    assert (report.closed, report.failed) == (0, 1)
    assert report.failures == ("position-ledger-unavailable",)
    assert broken.read_bytes() == original
    assert not store.opening_intents.path.exists()


def test_paper_close_rechecks_the_position_after_the_reconciliation_probe(tmp_path):
    from types import SimpleNamespace

    store = PositionsStore(tmp_path)
    position = _make_position("LONG", entry=100.0)
    store.record_open(position)
    updated = replace(position, entry_price=101.0)

    def reconcile(selected):
        selected.record_open(updated)
        return SimpleNamespace(can_close=True)

    broker = SimpleNamespace(
        reconcile_positions=reconcile,
        close_position=lambda *_args, **_kwargs: pytest.fail("broker close reached"),
    )
    report = close_tracked_open_positions(
        store, None, "operator-stop", paper_broker=broker
    )

    assert (report.closed, report.failed) == (0, 1)
    assert report.failures == (f"{position.id}:paper position changed before close",)
    assert store.load_snapshot(strict=True) == ([updated], [])


def test_close_tracked_live_ack_without_execution_preserves_open_position(
    tmp_path: Path, enrolled_binance_runtime
) -> None:
    class AckOnlyCloseClient(FakeClient):
        def place_order(self, symbol: str, side: str, quantity: float, **kwargs):
            order = super().place_order(symbol, side, quantity, **kwargs)
            order.pop("executedQty", None)
            order.pop("avgPrice", None)
            order["origQty"] = str(quantity)
            order["status"] = "NEW"
            return order

    store = PositionsStore(root=tmp_path / "positions")
    position = _make_position("LONG", entry=100.0)
    position.dry_run = False
    position.open_client_order_id = bot_client_order_id(position.id, "open")
    position.exchange_status = "FILLED"
    _stage_scoped_live_position(store, position)
    enrolled_binance_runtime(
        store, FakeClient().execution_scope(), execution=False, start=False
    )

    report = close_tracked_open_positions(
        store,
        111.0,
        "operator-stop",
        client=AckOnlyCloseClient(price=111.0),
        reduce_only=True,
        clock=lambda: 10.0,
    )

    assert report.closed == 0
    assert report.failed == 1
    assert report.ok is False
    assert (
        "closing acknowledgement identity or status is unresolved" in report.failures[0]
    )
    assert len(store.load_open()) == 1
    assert store.load_ledger() == []


def test_close_tracked_live_partial_fill_preserves_open_remainder(
    tmp_path: Path, enrolled_binance_runtime
) -> None:
    class PartialCloseClient(FakeClient):
        def place_order(self, symbol: str, side: str, quantity: float, **kwargs):
            order = super().place_order(symbol, side, quantity / 2.0, **kwargs)
            order["status"] = "PARTIALLY_FILLED"
            return order

    store = PositionsStore(root=tmp_path / "positions")
    position = _make_position("LONG", entry=100.0)
    position.qty = 2.0
    position.notional = 200.0
    position.dry_run = False
    position.open_client_order_id = bot_client_order_id(position.id, "open")
    position.exchange_status = "FILLED"
    _stage_scoped_live_position(store, position)
    enrolled_binance_runtime(
        store, FakeClient().execution_scope(), execution=False, start=False
    )
    client = PartialCloseClient(price=110.0)

    report = close_tracked_open_positions(
        store,
        110.0,
        "operator-stop",
        client=client,
        reduce_only=True,
        clock=lambda: 10.0,
    )

    assert report.closed == 1
    assert report.partial == 1
    assert report.ok is False
    assert "partial-close" in report.failures[0]
    ledger = store.load_ledger()
    assert len(ledger) == 1
    assert ledger[0].qty == pytest.approx(1.0)
    assert ledger[0].exchange_status == "PARTIALLY_FILLED"
    opens = store.load_open()
    assert len(opens) == 1
    assert opens[0].qty == pytest.approx(1.0)
    assert opens[0].notional == pytest.approx(100.0)
    assert opens[0].exchange_status == "PARTIALLY_FILLED"


def test_close_tracked_live_recovers_lost_response_by_client_order_id(
    tmp_path: Path, enrolled_binance_runtime
) -> None:
    class LostResponseClient(FakeClient):
        def place_order(self, symbol: str, side: str, quantity: float, **kwargs):
            super().place_order(symbol, side, quantity, **kwargs)
            raise BinanceAPIError("response lost after venue acceptance")

    store = PositionsStore(root=tmp_path / "positions")
    position = _make_position("LONG", entry=100.0)
    position.dry_run = False
    position.open_client_order_id = bot_client_order_id(position.id, "open")
    position.exchange_status = "FILLED"
    _stage_scoped_live_position(store, position)
    enrolled_binance_runtime(
        store, FakeClient().execution_scope(), execution=False, start=False
    )
    client = LostResponseClient(price=111.0)

    report = close_tracked_open_positions(
        store,
        90.0,
        "operator-stop",
        client=client,
        reduce_only=True,
        taker_fee_bps=10.0,
        clock=lambda: 10.0,
    )

    assert report.ok is True
    assert report.closed == 1
    assert len(client.orders) == 1
    assert store.load_open() == []
    trade = store.load_ledger()[0]
    assert trade.exit_price == pytest.approx(111.0)
    assert trade.close_client_order_id == bot_client_order_id(position.id, "close")


def test_close_tracked_live_partial_retry_requires_terminal_reconciliation(
    tmp_path: Path, enrolled_binance_runtime
) -> None:
    class PartialThenFullClient(FakeClient):
        def place_order(self, symbol: str, side: str, quantity: float, **kwargs):
            first_attempt = not self.orders
            fill_quantity = quantity / 2.0 if first_attempt else quantity
            order = super().place_order(symbol, side, fill_quantity, **kwargs)
            order["status"] = "PARTIALLY_FILLED" if first_attempt else "FILLED"
            return order

    store = PositionsStore(root=tmp_path / "positions")
    position = _make_position("LONG", entry=100.0)
    position.dry_run = False
    position.open_client_order_id = bot_client_order_id(position.id, "open")
    position.exchange_status = "FILLED"
    _stage_scoped_live_position(store, position)
    enrolled_binance_runtime(
        store, FakeClient().execution_scope(), execution=False, start=False
    )
    client = PartialThenFullClient(price=110.0)

    first = close_tracked_open_positions(
        store,
        110.0,
        "operator-stop",
        client=client,
        reduce_only=True,
    )
    second = close_tracked_open_positions(
        store,
        110.0,
        "operator-stop-retry",
        client=client,
        reduce_only=True,
    )

    assert first.partial == 1
    assert second.ok is False
    assert second.failed == 1
    assert "unresolved closing" in second.failures[0]
    assert len(client.orders) == 1
    assert store.load_open()[0].qty == pytest.approx(position.qty / 2)
    ledger = store.load_ledger()
    assert len(ledger) == 1
    assert sum(trade.qty for trade in ledger) == pytest.approx(position.qty / 2)
    assert ledger[0].close_client_order_id == bot_client_order_id(position.id, "close")
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


def test_close_tracked_live_unverified_position_is_not_touched(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path / "positions")
    position = _make_position("SHORT", entry=100.0)
    position.dry_run = False
    position.open_client_order_id = ""
    store.record_open(position)
    client = FakeClient(price=90.0)

    report = close_tracked_open_positions(
        store,
        90.0,
        "operator-stop",
        client=client,
        reduce_only=True,
        clock=lambda: 10.0,
    )

    assert report.closed == 0
    assert report.skipped == 1
    assert report.ok is True
    assert "open-client-order-unverified" in report.failures[0]
    assert client.orders == []
    assert len(store.load_open()) == 1
    assert store.load_ledger() == []


def test_close_tracked_live_pending_open_position_is_not_touched(
    tmp_path: Path,
) -> None:
    store = PositionsStore(root=tmp_path / "positions")
    position = _make_position("LONG", entry=100.0)
    position.dry_run = False
    position.open_client_order_id = bot_client_order_id(position.id, "open")
    position.exchange_status = "pending_open"
    position.open_exchange_order_id = ""
    store.record_open(position)
    client = FakeClient(price=90.0)

    report = close_tracked_open_positions(
        store,
        90.0,
        "operator-stop",
        client=client,
        reduce_only=True,
        clock=lambda: 10.0,
    )

    assert report.closed == 0
    assert report.skipped == 1
    assert report.ok is True
    assert "exchange-fill-unverified" in report.failures[0]
    assert client.orders == []
    assert len(store.load_open()) == 1
    assert store.load_ledger() == []


def test_run_loop_decision_binance_error_continues(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=2)

    attempts = {"n": 0}

    def dec(_c, _r, _s, _o):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise BinanceAPIError("rate-limited")
        return Decision(side="FLAT", confidence=0.0, mark_price=100.0)

    result = run_loop(
        FakeClient(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=dec,
        sleep=lambda _d: None,
        clock=_tick_clock(),
    )
    # iteration 1 raised => continue; iteration 2 ran normally => iteration-cap
    assert result.exit_reason == "iteration-cap"
    assert result.iterations == 2


@pytest.mark.parametrize("profit", [1.0, 1e308])
def test_finite_autonomous_outage_stops_at_cap_and_publishes_strict_heartbeat(
    tmp_path: Path, profit: float
) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=2)
    store = PositionsStore(cfg.positions_root)
    for index in range(2):
        store.record_close(
            ClosedTrade(
                id=f"retained-profit-{index}",
                symbol="BTCUSDC",
                market_type="spot",
                side="LONG",
                qty=1,
                entry_price=100,
                exit_price=101,
                leverage=1,
                opened_at_ms=0,
                closed_at_ms=10 + index,
                realized_pnl=profit,
                realized_pnl_pct=0.01,
            )
        )
    attempts = 0
    waits = []

    def decision(*_args):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise BinanceAPIError("synthetic outage")
        return Decision(side="FLAT", confidence=0.0, mark_price=100.0)

    result = run_loop(
        FakeClient(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=decision,
        sleep=waits.append,
        clock=_tick_clock(),
    )

    assert result.iterations == attempts == 2
    assert len(waits) == 1
    assert result.exit_reason == "market-recovery-pending"
    assert result.heartbeats_written == 2 and result.final_state == STATE_STOPPED
    assert result.opened_trades == result.closed_trades == 0
    assert len(store.load_ledger()) == 2

    def reject_constant(token: str):
        pytest.fail(f"non-standard JSON number: {token}")

    heartbeat = json.loads(
        cfg.heartbeat_path.read_text(encoding="utf-8"), parse_constant=reject_constant
    )
    assert heartbeat["iteration"] == 2
    assert heartbeat["last_side"] == "NETWORK_ERROR"
    assert heartbeat["realized_pnl"] == (2.0 if profit == 1.0 else None)
    assert heartbeat["unrealized_pnl"] == 0.0
    assert "reconcile-before-resume" in heartbeat["message"]


def test_run_loop_live_startup_mismatch_never_publishes_running_state(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, dry_run=False)

    def reconcile(_client, runtime, _store):
        return ReconciliationReport(
            ok=False,
            market_type=runtime.market_type,
            symbols_checked=[runtime.symbol],
            local_open_count=0,
            local_live_open_count=0,
            local_paper_open_count=0,
            exchange_exposure_count=1,
            mismatches=[
                ReconciliationMismatch(
                    symbol=runtime.symbol,
                    side="LONG",
                    local_qty=0.0,
                    exchange_qty=0.1,
                    difference=0.1,
                    reason="exchange_exposure_without_local_position",
                )
            ],
        )

    with pytest.raises(RuntimeError, match="unsafe execution lifecycle"):
        run_loop(
            FakeClient(),
            _runtime(),
            _strategy(),
            cfg,
            decision_fn=lambda *_: Decision(
                side="FLAT", confidence=0.0, mark_price=100.0
            ),
            sleep=lambda _d: None,
            clock=_tick_clock(),
            reconcile_fn=reconcile,
        )

    assert not cfg.control_path.exists()


def test_run_loop_reconciles_and_observes_before_post_outage_entry(
    tmp_path: Path, enrolled_binance_runtime
) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=3, dry_run=False)
    enrolled_binance_runtime(
        PositionsStore(root=cfg.positions_root),
        FakeClient().execution_scope(),
        capital_policy=_capital_policy_for(cfg, _strategy()),
    )
    attempts = {"n": 0}
    reconciliations: list[str] = []

    def dec(_c, _r, _s, _o):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise BinanceAPIError("temporary network outage")
        return Decision(
            side="LONG",
            confidence=0.9,
            mark_price=100.0 if attempts["n"] == 2 else 125.0,
        )

    def reconcile(_client, runtime, _store):
        reconciliations.append(runtime.symbol)
        return ReconciliationReport(
            ok=True,
            market_type=runtime.market_type,
            symbols_checked=[runtime.symbol],
            local_open_count=0,
            local_live_open_count=0,
            local_paper_open_count=0,
            exchange_exposure_count=0,
        )

    result = run_loop(
        FakeClient(),
        _runtime(),
        replace(_strategy(), recovery_cooldown_seconds=5, max_open_positions=1),
        cfg,
        decision_fn=dec,
        sleep=lambda _d: None,
        clock=_tick_clock(),
        reconcile_fn=reconcile,
    )

    assert result.exit_reason == "iteration-cap"
    assert result.final_state == STATE_STOPPING
    assert result.opened_trades == 1
    assert attempts["n"] == 3
    assert reconciliations == ["BTCUSDC"] * 4


def test_run_loop_recovery_cooldown_observes_before_entry(
    tmp_path: Path, enrolled_binance_runtime
) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=3, dry_run=False)
    enrolled_binance_runtime(
        PositionsStore(root=cfg.positions_root),
        FakeClient().execution_scope(),
        capital_policy=_capital_policy_for(cfg, _strategy()),
    )
    attempts = {"n": 0}

    def dec(_c, _r, _s, _o):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise BinanceAPIError("temporary network outage")
        return Decision(
            side="LONG",
            confidence=0.9,
            mark_price=100.0 if attempts["n"] == 2 else 125.0,
        )

    result = run_loop(
        FakeClient(),
        _runtime(),
        replace(_strategy(), recovery_cooldown_seconds=5, max_open_positions=1),
        cfg,
        decision_fn=dec,
        sleep=lambda _d: None,
        clock=_tick_clock(),
        reconcile_fn=lambda _client, runtime, _store: ReconciliationReport(
            ok=True,
            market_type=runtime.market_type,
            symbols_checked=[runtime.symbol],
            local_open_count=0,
            local_live_open_count=0,
            local_paper_open_count=0,
            exchange_exposure_count=0,
        ),
    )

    assert result.exit_reason == "iteration-cap"
    assert result.opened_trades == 1
    assert attempts["n"] == 3
    opened = PositionsStore(root=cfg.positions_root).load_open()
    assert len(opened) == 1
    assert opened[0].qty == pytest.approx(0.64)


def test_run_loop_reconciliation_mismatch_after_outage_fails_closed(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=3, dry_run=False)
    attempts = {"n": 0}

    def dec(_c, _r, _s, _o):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise BinanceAPIError("temporary network outage")
        return Decision(side="LONG", confidence=0.9, mark_price=100.0)

    def reconcile(_client, runtime, _store):
        if attempts["n"] == 0:
            return ReconciliationReport(
                ok=True,
                market_type=runtime.market_type,
                symbols_checked=[runtime.symbol],
                local_open_count=0,
                local_live_open_count=0,
                local_paper_open_count=0,
                exchange_exposure_count=0,
            )
        return ReconciliationReport(
            ok=False,
            market_type=runtime.market_type,
            symbols_checked=[runtime.symbol],
            local_open_count=0,
            local_live_open_count=0,
            local_paper_open_count=0,
            exchange_exposure_count=1,
            mismatches=[
                ReconciliationMismatch(
                    symbol=runtime.symbol,
                    side="LONG",
                    local_qty=0.0,
                    exchange_qty=0.1,
                    difference=0.1,
                    reason="exchange_exposure_without_local_position",
                )
            ],
        )

    result = run_loop(
        FakeClient(),
        _runtime(),
        replace(_strategy(), recovery_cooldown_seconds=5),
        cfg,
        decision_fn=dec,
        sleep=lambda _d: None,
        clock=_tick_clock(),
        reconcile_fn=reconcile,
    )

    assert result.exit_reason == "reconciliation-mismatch"
    assert result.opened_trades == 0
    assert PositionsStore(root=cfg.positions_root).load_open() == []


def test_run_loop_decision_generic_exception_breaks(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=5)

    def dec(_c, _r, _s, _o):
        raise RuntimeError("boom")

    result = run_loop(
        FakeClient(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=dec,
        sleep=lambda _d: None,
        clock=_tick_clock(),
    )
    assert result.exit_reason == "decision-exception"
    assert result.iterations == 1


def test_run_loop_closes_position_via_auto_close(tmp_path: Path) -> None:
    cfg = _make_config(
        tmp_path,
        stop_after_iterations=1,
        max_unrealized_close_pct=0.01,
    )
    # Pre-stage an open position with a tiny profit so the auto-close trips.
    client = FakeClient()
    _stage_paper_position(cfg, client, _make_position("LONG", entry=100.0))

    def dec(_c, _r, _s, _o):
        return Decision(side="FLAT", confidence=0.0, mark_price=200.0)

    result = run_loop(
        client,
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=dec,
        sleep=lambda _d: None,
        clock=_tick_clock(),
    )
    assert result.closed_trades == 1
    assert result.iterations == 1


def test_loss_streak_blocks_opening_and_preserves_owned_auto_close(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=1, max_unrealized_close_pct=0.01)
    client = FakeClient()
    position = _stage_paper_position(cfg, client, _make_position("LONG", entry=100.0))
    client._price = 110.0
    store = PositionsStore(root=cfg.positions_root)
    for index in range(2):
        store.record_close(
            ClosedTrade(
                id=f"retained-loss-{index}",
                symbol="BTCUSDC",
                market_type="spot",
                side="LONG",
                qty=1,
                entry_price=100,
                exit_price=99.9,
                leverage=1,
                opened_at_ms=0,
                closed_at_ms=100 + index,
                realized_pnl=-0.1,
                realized_pnl_pct=-0.001,
            )
        )
    strategy = replace(
        _strategy(),
        max_consecutive_losses=2,
        cooldown_minutes=0,
        max_daily_loss_pct=0.05,
        max_session_loss_pct=0.05,
    )
    decision = Decision(
        side="LONG", confidence=0.95, mark_price=110.0, model_entry_ready=True
    )

    result = run_loop(
        client,
        _runtime(),
        strategy,
        cfg,
        decision_fn=lambda *_args: decision,
        sleep=lambda _delay: None,
    )

    assert result.closed_trades == 1
    assert result.opened_trades == 0
    assert store.load_open(strict=True) == []
    reduction = store.load_ledger(strict=True)[-1]
    assert reduction.id == position.id
    assert reduction.realized_pnl > 0
    assert _entry_gate(
        store,
        decision,
        strategy,
        cfg,
        get_objective("default"),
        now_ms_value=reduction.closed_at_ms + 1,
        symbol="BTCUSDC",
        market_type="spot",
    ).allowed


def test_run_loop_partial_auto_close_exits_incomplete(
    tmp_path: Path, enrolled_binance_runtime
) -> None:
    class PartialCloseClient(FakeClient):
        def place_order(self, symbol: str, side: str, quantity: float, **kwargs):
            order = super().place_order(symbol, side, quantity / 2.0, **kwargs)
            order["status"] = "PARTIALLY_FILLED"
            return order

    cfg = _make_config(
        tmp_path,
        stop_after_iterations=3,
        dry_run=False,
        max_unrealized_close_pct=0.01,
    )
    store = PositionsStore(root=cfg.positions_root)
    position = _make_position("LONG", entry=100.0)
    position.qty = 2.0
    position.notional = 200.0
    position.dry_run = False
    position.open_client_order_id = bot_client_order_id(position.id, "open")
    position.exchange_status = "FILLED"
    _stage_scoped_live_position(store, position)
    enrolled_binance_runtime(
        store, FakeClient().execution_scope(), execution=False, start=False
    )

    def dec(_c, _r, _s, _o):
        return Decision(side="LONG", confidence=0.9, mark_price=110.0)

    result = run_loop(
        PartialCloseClient(price=110.0),
        _runtime(),
        replace(_strategy(), max_open_positions=1),
        cfg,
        decision_fn=dec,
        sleep=lambda _d: None,
        clock=_tick_clock(),
        reconcile_fn=lambda _c, runtime, _store: ReconciliationReport(
            ok=True,
            market_type=runtime.market_type,
            symbols_checked=[runtime.symbol],
            local_open_count=1,
            local_live_open_count=1,
            local_paper_open_count=0,
            exchange_exposure_count=1,
        ),
    )

    assert result.exit_reason == "auto-take-profit@+1.00%:close-incomplete"
    assert result.closed_trades == 1
    assert result.opened_trades == 0
    opens = store.load_open()
    assert len(opens) == 1
    assert opens[0].qty == pytest.approx(1.0)
    assert store.load_ledger()[0].qty == pytest.approx(1.0)


def test_run_loop_opens_position_when_flat_and_long_signal(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=1)
    client = FakeClient()

    def dec(_c, _r, _s, _o):
        return Decision(side="LONG", confidence=0.8, mark_price=100.0)

    result = run_loop(
        client,
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=dec,
        sleep=lambda _d: None,
        clock=_tick_clock(),
    )
    assert result.opened_trades == 1
    store = PositionsStore(root=cfg.positions_root)
    opens = store.load_open()
    assert len(opens) == 1
    assert opens[0].side == "LONG"
    assert opens[0].entry_price == pytest.approx(100.01)
    assert opens[0].entry_fees > 0
    assert opens[0].paper_open_intent_id
    with BinancePaperBroker(
        cfg.positions_root / "paper_execution.duckdb",
        client,  # type: ignore[arg-type]
        market_type="spot",
        taker_fee_bps=_strategy().taker_fee_bps,
    ) as broker:
        assert broker.reconcile_positions(store).ok is True


@pytest.mark.parametrize("failed_state", [STATE_RUNNING, STATE_STOPPED])
def test_paper_worker_closes_its_journal_when_a_control_marker_cannot_be_saved(
    tmp_path, monkeypatch, failed_state
):
    cfg = _make_config(tmp_path, stop_after_iterations=1)
    captured = []
    real_close = BinancePaperBroker.close
    real_publish = AutonomousControl.publish

    def close(broker):
        real_close(broker)
        captured.append(broker)

    def publish(control, state, **kwargs):
        if state == failed_state:
            raise PermissionError("synthetic control marker write failure")
        return real_publish(control, state, **kwargs)

    monkeypatch.setattr(BinancePaperBroker, "close", close)
    monkeypatch.setattr(AutonomousControl, "publish", publish)
    with pytest.raises(PermissionError, match="control marker write failure"):
        run_loop(
            FakeClient(),
            _runtime(),
            _strategy(),
            cfg,
            decision_fn=lambda *_: Decision(
                side="FLAT", confidence=0.0, mark_price=100.0
            ),
            sleep=lambda _delay: None,
            clock=_tick_clock(),
        )

    assert len(captured) == 1
    assert captured[0]._closed
    with BinancePaperBroker(
        cfg.positions_root / "paper_execution.duckdb",
        FakeClient(),
        market_type="spot",
        taker_fee_bps=_strategy().taker_fee_bps,
    ) as reopened:
        assert reopened.journal.reconcile(reopened.venue).ok


def test_paper_startup_preserves_a_stop_completed_during_reconciliation(
    tmp_path, monkeypatch
):
    cfg = _make_config(tmp_path)
    marker = AutonomousControl(cfg.control_path)
    marker.write(STATE_PAUSED, execution="paper")
    reconcile = BinancePaperBroker.reconcile_positions_data
    observations = []

    def complete_stop(broker, *args, **kwargs):
        report = reconcile(broker, *args, **kwargs)
        if not observations:
            marker.write(STATE_STOPPING, note="operator Stop")
            marker.write(STATE_STOPPED, note="operator verified flat")
            observations.append((broker, marker.path.read_bytes()))
        return report

    monkeypatch.setattr(BinancePaperBroker, "reconcile_positions_data", complete_stop)
    with pytest.raises(ValueError, match="control changed"):
        run_loop(
            FakeClient(),
            _runtime(),
            _strategy(),
            cfg,
            decision_fn=lambda *_: Decision(
                side="FLAT", confidence=0.0, mark_price=100.0
            ),
            sleep=lambda _delay: None,
        )

    ((broker, completed),) = observations
    assert broker._closed
    assert marker.path.read_bytes() == completed
    assert not cfg.heartbeat_path.exists()


def test_paper_worker_releases_journal_on_startup_read_failure(tmp_path, monkeypatch):
    cfg = _make_config(tmp_path, stop_after_iterations=1)

    def unavailable(*_args, **_kwargs):
        raise OSError("synthetic paper journal read failure")

    with monkeypatch.context() as patch:
        patch.setattr(BinancePaperBroker, "reconcile_positions_data", unavailable)
        with pytest.raises(OSError, match="paper journal read failure"):
            run_loop(FakeClient(), _runtime(), _strategy(), cfg)

    with BinancePaperBroker(
        cfg.positions_root / "paper_execution.duckdb",
        FakeClient(),
        market_type="spot",
        taker_fee_bps=_strategy().taker_fee_bps,
    ) as broker:
        assert broker.journal.reconcile(broker.venue).ok
    assert not cfg.control_path.exists()


def test_paper_worker_refuses_to_start_with_an_unreadable_closed_projection(tmp_path):
    cfg = _make_config(tmp_path, stop_after_iterations=1)
    store = PositionsStore(root=cfg.positions_root)
    store.root.mkdir(parents=True)
    damaged = b'{"incomplete":'
    store.ledger_path.write_bytes(damaged)

    with pytest.raises(RuntimeError, match="closed_ledger_unavailable"):
        run_loop(
            FakeClient(),
            _runtime(),
            _strategy(),
            cfg,
            decision_fn=lambda *_: pytest.fail("worker started"),
            clock=_tick_clock(),
        )

    assert store.ledger_path.read_bytes() == damaged
    assert not cfg.control_path.exists()
    assert not store.open_path.exists()


@pytest.mark.parametrize(
    "interruption", ["stop", "resume", "missing", "missing-during-tick", "unreadable"]
)
def test_paper_worker_shutdown_preserves_newer_control(tmp_path, interruption):
    cfg = _make_config(tmp_path)
    marker = AutonomousControl(cfg.control_path)
    changes = []

    def decide(*_args):
        if interruption == "missing-during-tick":
            marker.path.unlink()
            changes.append(None)
        return Decision(side="FLAT", confidence=0.0, mark_price=100.0)

    def change_during_cleanup(_timeout):
        if interruption == "missing-during-tick":
            return True
        if interruption == "missing":
            marker.path.unlink()
            changes.append(None)
        elif interruption == "unreadable":
            damaged = b'{"state":'
            marker.path.write_bytes(damaged)
            changes.append(damaged)
        else:
            if interruption == "stop":
                marker.write(STATE_STOPPING, note="new operator Stop")
            else:
                marker.write(STATE_PAUSED, note="operator Pause")
                marker.write(STATE_RUNNING, note="new operator Resume")
            changes.append(marker.path.read_bytes())
        return True

    decide.close = change_during_cleanup
    result = run_loop(
        FakeClient(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=decide,
        sleep=lambda _delay: None,
    )

    assert len(changes) == 1
    if interruption in {"missing", "missing-during-tick"}:
        assert result.exit_reason == "local-control-unavailable"
        assert not marker.path.exists()
    elif interruption == "unreadable":
        assert result.exit_reason == "local-control-unavailable"
        assert marker.path.read_bytes() == changes[0]
    else:
        assert result.exit_reason == "local-control-changed"
        assert result.final_state == (
            STATE_STOPPING if interruption == "stop" else STATE_RUNNING
        )
        assert marker.path.read_bytes() == changes[0]


def test_terminal_paper_worker_keeps_stopping_when_its_closed_projection_is_lost(
    tmp_path,
):
    cfg = _make_config(tmp_path, stop_after_iterations=1)
    store = PositionsStore(root=cfg.positions_root)
    store.root.mkdir(parents=True)
    damaged = b'{"incomplete":'

    def decide(*_args):
        store.ledger_path.write_bytes(damaged)
        return Decision(side="FLAT", confidence=0.0, mark_price=100.0)

    result = run_loop(
        FakeClient(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=decide,
        sleep=lambda _delay: None,
        clock=_tick_clock(),
    )

    assert result.final_state == STATE_STOPPING
    state = AutonomousControl(cfg.control_path).read()
    assert "closed-ledger-integrity-errors=1" in str(state["note"])
    assert store.ledger_path.read_bytes() == damaged
    assert not store.open_path.exists()


def test_run_loop_paper_close_book_outage_preserves_retryable_position(
    tmp_path: Path,
) -> None:
    class CloseBookOutageClient(FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.book_calls = 0

        def get_book_ticker(self, symbol: str):
            self.book_calls += 1
            if self.book_calls > 1:
                raise BinanceAPIError("book stream unavailable")
            return super().get_book_ticker(symbol)

    cfg = _make_config(
        tmp_path,
        stop_after_iterations=1,
        max_unrealized_close_pct=0.01,
    )
    client = CloseBookOutageClient()
    opened = _stage_paper_position(
        cfg,
        client,
        _make_position("LONG", entry=100.0),
    )

    result = run_loop(
        client,
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=lambda *_: Decision(side="FLAT", confidence=0.0, mark_price=200.0),
        sleep=lambda _d: None,
        clock=_tick_clock(),
    )

    store = PositionsStore(root=cfg.positions_root)
    assert result.exit_reason == "close-order-failed"
    assert result.final_state == STATE_STOPPING
    control = AutonomousControl(path=cfg.control_path).read()
    assert control["state"] == STATE_STOPPING
    assert "tracked-open-positions=1" in str(control["note"])
    assert store.load_open() == [opened]
    assert store.load_ledger() == []
    with BinancePaperBroker(
        cfg.positions_root / "paper_execution.duckdb",
        FakeClient(),  # type: ignore[arg-type]
        market_type="spot",
        taker_fee_bps=_strategy().taker_fee_bps,
    ) as broker:
        report = broker.reconcile_positions(store)
        assert report.can_close is True
        assert report.journal.blocking_intent_ids == ()


def test_run_loop_reports_a_paper_fill_waiting_for_its_local_projection(
    tmp_path, monkeypatch
):
    cfg = _make_config(
        tmp_path,
        stop_after_iterations=1,
        max_unrealized_close_pct=0.01,
    )
    client = FakeClient()
    opened = _stage_paper_position(cfg, client, _make_position("LONG", entry=100.0))

    def projection_unavailable(*_args):
        raise PermissionError("synthetic position write unavailable")

    monkeypatch.setattr(PositionsStore, "record_close_result", projection_unavailable)
    result = run_loop(
        client,
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=lambda *_: Decision(side="FLAT", confidence=0.0, mark_price=200.0),
        sleep=lambda _delay: None,
        clock=_tick_clock(),
    )

    store = PositionsStore(root=cfg.positions_root)
    assert result.exit_reason == "paper-close-reconciliation-required"
    assert result.closed_trades == 0
    assert result.final_state == STATE_STOPPING
    assert store.load_snapshot(strict=True) == ([opened], [])
    with BinancePaperBroker(
        cfg.positions_root / "paper_execution.duckdb",
        client,
        market_type="spot",
        taker_fee_bps=_strategy().taker_fee_bps,
    ) as broker:
        inventory = broker.journal.reconcile(broker.venue).inventory
        assert inventory[0].remaining_quantity == 0


def test_run_loop_live_open_submits_bot_client_order_id(
    tmp_path: Path, enrolled_binance_runtime
) -> None:
    from simple_ai_trading.binance_open_intents import BinanceOpenIntentJournal

    cfg = _make_config(tmp_path, stop_after_iterations=1, dry_run=False)
    enrolled_binance_runtime(
        PositionsStore(root=cfg.positions_root),
        FakeClient().execution_scope(),
        capital_policy=_capital_policy_for(cfg, _strategy()),
    )

    class ObservingClient(FakeClient):
        def place_order(self, *args, **kwargs):
            journal = BinanceOpenIntentJournal(
                cfg.positions_root / "binance_open_intents.sqlite3"
            )
            assert journal.entry_block_reason() == "unresolved_opening_intents=1"
            return super().place_order(*args, **kwargs)

    client = ObservingClient(price=125.0)

    def dec(_c, _r, _s, _o):
        return Decision(side="LONG", confidence=0.8, mark_price=125.0)

    result = run_loop(
        client,
        _runtime(),
        replace(_strategy(), max_open_positions=1),
        cfg,
        decision_fn=dec,
        sleep=lambda _d: None,
        clock=_tick_clock(),
        reconcile_fn=lambda _c, runtime, _store: ReconciliationReport(
            ok=True,
            market_type=runtime.market_type,
            symbols_checked=[runtime.symbol],
            local_open_count=0,
            local_live_open_count=0,
            local_paper_open_count=0,
            exchange_exposure_count=0,
        ),
    )

    assert result.opened_trades == 1
    assert client.orders[0]["clientOrderId"].startswith("sait-o-")
    opens = PositionsStore(root=cfg.positions_root).load_open()
    assert opens[0].dry_run is False
    assert opens[0].open_client_order_id == client.orders[0]["clientOrderId"]
    assert opens[0].open_exchange_order_id == "1"
    assert opens[0].exchange_status == "FILLED"


@pytest.mark.parametrize("stale_legacy_resume", [False, True])
def test_cli_stop_during_inference_revokes_native_opening(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime, stale_legacy_resume
):
    from simple_ai_trading.entrypoint import main

    monkeypatch.chdir(tmp_path)
    store = PositionsStore()
    config = _make_config(
        tmp_path,
        dry_run=False,
        stop_after_iterations=2,
        positions_root=store.root,
        control_path=AutonomousControl().path,
    )
    client = FakeClient(price=125.0)
    strategy = replace(_strategy(), max_open_positions=1)
    authority = enrolled_binance_runtime(
        store,
        client.execution_scope(),
        capital_policy=_capital_policy_for(config, strategy),
    )
    stop_observations = []

    def decide(_client, _runtime, _strategy, _objective):
        exit_code = main(["autonomous", "stop"])
        stop_observations.append((exit_code, authority.control.snapshot().state))
        if stale_legacy_resume:
            AutonomousControl().write(STATE_RUNNING, note="delayed legacy update")
        return Decision(side="LONG", confidence=0.8, mark_price=125.0)

    result = run_loop(
        client,
        _runtime(),
        strategy,
        config,
        decision_fn=decide,
        sleep=lambda _delay: None,
        clock=_tick_clock(),
        reconcile_fn=lambda _client, runtime, _store: ReconciliationReport(
            ok=True,
            market_type=runtime.market_type,
            symbols_checked=[runtime.symbol],
            local_open_count=0,
            local_live_open_count=0,
            local_paper_open_count=0,
            exchange_exposure_count=0,
        ),
    )

    assert client.orders == []
    assert stop_observations == [(0, "stop_requested")]
    assert result.exit_reason == "operator-stop"
    assert result.opened_trades == 0
    assert store.opening_intents.entry_block_reason() is None
    assert store.load_open() == []
    output = capsys.readouterr().out.splitlines()
    assert output[0].startswith("autonomous: STOPPING;")
    assert str(store.root.absolute()) in output[1]


@pytest.mark.parametrize(
    "outcome", ["signal", "invalid-mark", "network-error", "worker-error"]
)
def test_durable_stop_takes_owned_exit_before_handling_inference_outcome(
    tmp_path, monkeypatch, enrolled_binance_runtime, outcome
):
    from simple_ai_trading.entrypoint import main

    monkeypatch.chdir(tmp_path)
    store = PositionsStore()
    control = AutonomousControl()
    cfg = _make_config(
        tmp_path,
        dry_run=False,
        stop_after_iterations=1,
        positions_root=store.root,
        control_path=control.path,
    )
    client = FakeClient(price=125.0)
    owned = _make_position()
    owned = replace(
        owned,
        dry_run=False,
        exchange_status="FILLED",
        open_client_order_id=bot_client_order_id(owned.id, "open"),
    )
    _stage_scoped_live_position(store, owned)
    authority = enrolled_binance_runtime(store, client.execution_scope())
    decisions = []

    def decide(_client, _runtime, _strategy, _objective):
        decisions.append(outcome)
        assert (
            main(["autonomous", "stop", "--data-dir", str(store.root.absolute())]) == 0
        )
        control.write(STATE_RUNNING, note="delayed legacy state update")
        if outcome == "network-error":
            raise BinanceAPIError("synthetic late market read failure")
        if outcome == "worker-error":
            raise RuntimeError("synthetic late strategy failure")
        mark = float("nan") if outcome == "invalid-mark" else 125.0
        return Decision(side="LONG", confidence=0.9, mark_price=mark)

    def reconcile(_client, runtime, selected_store):
        count = len(selected_store.load_open(strict=True))
        return ReconciliationReport(
            ok=True,
            market_type=runtime.market_type,
            symbols_checked=[runtime.symbol],
            local_open_count=count,
            local_live_open_count=count,
            local_paper_open_count=0,
            exchange_exposure_count=count,
        )

    def no_poll(_delay):
        pytest.fail("observed Stop must reach owned reduction before another poll")

    result = run_loop(
        client,
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=decide,
        reconcile_fn=reconcile,
        sleep=no_poll,
        clock=_tick_clock(),
    )

    assert authority.control.snapshot().state == "stop_requested"
    assert decisions == [outcome]
    assert [order["side"] for order in client.orders] == ["SELL"]
    assert result.opened_trades == 0 and result.closed_trades == 1
    assert result.exit_reason == "operator-stop" and store.load_open(strict=True) == []
    (closed,) = store.load_ledger(strict=True)
    assert closed.id == owned.id and closed.reason == "operator-stop"


@pytest.mark.parametrize("interruption", ["pause-resume", "missing-control"])
def test_native_opening_requires_fresh_inference_after_authority_returns(
    tmp_path, monkeypatch, enrolled_binance_runtime, interruption
):
    from simple_ai_trading.entrypoint import main

    monkeypatch.chdir(tmp_path)
    store = PositionsStore()
    config = _make_config(
        tmp_path,
        stop_after_iterations=2,
        dry_run=False,
        positions_root=store.root,
        control_path=AutonomousControl().path,
    )
    decisions = []
    dispatch_iterations = []
    transitions = []

    class ObservingClient(FakeClient):
        def place_order(self, *args, **kwargs):
            dispatch_iterations.append(len(decisions))
            return super().place_order(*args, **kwargs)

    client = ObservingClient(price=125.0)
    strategy = replace(_strategy(), max_open_positions=1)
    authority = enrolled_binance_runtime(
        store,
        client.execution_scope(),
        capital_policy=_capital_policy_for(config, strategy),
    )
    initial_epoch = authority.opening_pause_epoch()
    original_marker = authority.control.enrollment_path
    retained_marker = tmp_path / "retained-enrollment.json"
    if interruption == "missing-control":
        original_marker.replace(retained_marker)

    def decide(_client, _runtime, _strategy, _objective):
        decisions.append(Decision(side="LONG", confidence=0.8, mark_price=125.0))
        if len(decisions) == 1:
            if interruption == "pause-resume":
                pause_exit = main(["autonomous", "pause"])
                paused = authority.control.snapshot().paused
                resume_exit = main(["autonomous", "resume"])
                transitions.append((pause_exit, paused, resume_exit))
            else:
                retained_marker.replace(original_marker)
        return decisions[-1]

    result = run_loop(
        client,
        _runtime(),
        strategy,
        config,
        decision_fn=decide,
        sleep=lambda _delay: None,
        clock=_tick_clock(),
        reconcile_fn=lambda _client, runtime, _store: ReconciliationReport(
            ok=True,
            market_type=runtime.market_type,
            symbols_checked=[runtime.symbol],
            local_open_count=0,
            local_live_open_count=0,
            local_paper_open_count=0,
            exchange_exposure_count=0,
        ),
    )

    assert dispatch_iterations == [2]
    assert result.opened_trades == 1
    assert result.skipped_entries == 1
    expected_epoch = initial_epoch + (2 if interruption == "pause-resume" else 0)
    observed_epoch = authority.opening_pause_epoch()
    assert observed_epoch == expected_epoch
    if interruption == "pause-resume":
        assert transitions == [(0, True, 0)]
    assert store.opening_intents.entry_block_reason() is None


def test_open_position_uses_meta_label_size_multiplier(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, starting_reference_cash=1000.0)
    strategy = replace(
        StrategyConfig(),
        risk_per_trade=0.01,
        max_position_pct=0.50,
        stop_loss_pct=0.02,
    )
    full = _open_position_from_decision(
        Decision(side="LONG", confidence=0.9, mark_price=100.0),
        _runtime(),
        strategy,
        get_objective("default"),
        cfg,
        clock=_tick_clock(),
    )
    downsized = _open_position_from_decision(
        Decision(
            side="LONG",
            confidence=0.9,
            mark_price=100.0,
            size_multiplier=0.25,
            meta_label_action="downsize",
            meta_label_reason="meta_label_downsize",
        ),
        _runtime(),
        strategy,
        get_objective("default"),
        cfg,
        clock=_tick_clock(),
    )

    assert downsized.notional == pytest.approx(full.notional * 0.25)
    assert downsized.qty == pytest.approx(full.qty * 0.25)


def test_entry_gate_blocks_meta_label_zero_size(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, starting_reference_cash=1000.0)
    gate = _entry_gate(
        PositionsStore(root=cfg.positions_root),
        Decision(
            side="LONG",
            confidence=0.9,
            mark_price=100.0,
            size_multiplier=0.0,
            meta_label_action="skip",
            meta_label_reason="meta_label_skip",
        ),
        replace(StrategyConfig(), max_open_positions=1),
        cfg,
        get_objective("default"),
        now_ms_value=3_000,
    )

    assert gate.allowed is False
    assert gate.reason == "meta_label_skip"


def test_entry_gate_blocks_unpredictable_regime(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, starting_reference_cash=1000.0)
    gate = _entry_gate(
        PositionsStore(root=cfg.positions_root),
        Decision(
            side="LONG",
            confidence=0.9,
            mark_price=100.0,
            regime="volatile_chop",
            regime_confidence=0.9,
        ),
        StrategyConfig(cooldown_minutes=0, max_regime_unpredictability=0.60),
        cfg,
        get_objective("default"),
        now_ms_value=3_000,
    )

    assert gate.allowed is False
    assert gate.reason.startswith("regime-unpredictable:volatile_chop")


def test_run_loop_respects_max_open_positions(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=2)
    # Pre-stage a position so the open branch is skipped.
    client = FakeClient(price=50.0)
    _stage_paper_position(cfg, client, _make_position("LONG", entry=50.0))
    strat = replace(
        StrategyConfig(), take_profit_pct=10.0, stop_loss_pct=10.0, max_open_positions=1
    )

    def dec(_c, _r, _s, _o):
        # Signal LONG on every iter; because max_open_positions=1 and one is
        # already open, no new position should open.
        return Decision(side="LONG", confidence=0.9, mark_price=50.0)

    result = run_loop(
        client,
        _runtime(),
        strat,
        cfg,
        decision_fn=dec,
        sleep=lambda _d: None,
        clock=_tick_clock(),
    )
    # No new opens despite LONG signal
    assert result.opened_trades == 0
    assert len(PositionsStore(root=cfg.positions_root).load_open()) == 1


def test_run_loop_respects_zero_max_open_positions(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, stop_after_iterations=1)
    strat = replace(StrategyConfig(), max_open_positions=0)

    result = run_loop(
        FakeClient(),
        _runtime(),
        strat,
        cfg,
        decision_fn=lambda *_: Decision(side="LONG", confidence=0.9, mark_price=100.0),
        sleep=lambda _d: None,
        clock=_tick_clock(),
    )

    assert result.opened_trades == 0
    assert result.skipped_entries == 1
    assert PositionsStore(root=cfg.positions_root).load_open() == []


def test_entry_gate_blocks_daily_cap_cooldown_drawdown_and_low_confidence(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, starting_reference_cash=1000.0)
    store = PositionsStore(root=cfg.positions_root)
    strategy = replace(
        StrategyConfig(),
        max_trades_per_day=1,
        cooldown_minutes=5,
        max_drawdown_limit=0.10,
    )
    trade = ClosedTrade(
        id="t1",
        symbol="BTCUSDC",
        market_type="spot",
        side="LONG",
        qty=1.0,
        entry_price=100.0,
        exit_price=90.0,
        leverage=1.0,
        opened_at_ms=1_000,
        closed_at_ms=2_000,
        realized_pnl=-150.0,
        realized_pnl_pct=-0.15,
    )
    store.record_close(trade)

    gate = _entry_gate(
        store,
        Decision(side="LONG", confidence=0.9, mark_price=100.0),
        strategy,
        cfg,
        get_objective("default"),
        now_ms_value=3_000,
        symbol="BTCUSDC",
        market_type="spot",
    )
    assert gate.allowed is False
    assert gate.reason.startswith("daily-cap-reached")

    no_cap = replace(strategy, max_trades_per_day=0)
    gate = _entry_gate(
        store,
        Decision(side="LONG", confidence=0.9, mark_price=100.0),
        no_cap,
        cfg,
        get_objective("default"),
        now_ms_value=3_000,
        symbol="BTCUSDC",
        market_type="spot",
    )
    assert gate.reason.startswith("cooldown-active")

    no_cooldown = replace(
        no_cap,
        cooldown_minutes=0,
        max_daily_loss_pct=0.25,
        max_session_loss_pct=0.50,
        max_consecutive_losses=0,
    )
    gate = _entry_gate(
        store,
        Decision(side="LONG", confidence=0.9, mark_price=100.0),
        no_cooldown,
        cfg,
        get_objective("default"),
        now_ms_value=3_000,
        symbol="BTCUSDC",
        market_type="spot",
    )
    assert gate.reason.startswith("drawdown-lockout")

    no_drawdown = replace(no_cooldown, max_drawdown_limit=0.0)
    gate = _entry_gate(
        store,
        Decision(side="LONG", confidence=0.51, mark_price=100.0),
        no_drawdown,
        cfg,
        get_objective("default"),
        now_ms_value=3_000,
        symbol="BTCUSDC",
        market_type="spot",
    )
    assert gate.reason.startswith("low-confidence")

    zero_reference = _entry_gate(
        PositionsStore(root=tmp_path / "zero-reference"),
        Decision(side="LONG", confidence=0.9, mark_price=100.0),
        replace(no_drawdown, max_open_positions=1),
        _make_config(tmp_path / "zero-cfg", starting_reference_cash=0.0),
        get_objective("default"),
        now_ms_value=3_000,
        symbol="BTCUSDC",
        market_type="spot",
    )
    assert zero_reference.allowed is False
    assert zero_reference.reason == "cash-valuation-reference-unqualified"
    assert zero_reference.drawdown == 0.0


def test_loss_budget_guard_and_entry_gate_block_capital_erosion(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, starting_reference_cash=1000.0)
    store = PositionsStore(root=cfg.positions_root)
    store.record_close(
        ClosedTrade(
            id="loss",
            symbol="BTCUSDC",
            market_type="spot",
            side="LONG",
            qty=1.0,
            entry_price=100.0,
            exit_price=94.0,
            leverage=1.0,
            opened_at_ms=1_000,
            closed_at_ms=2_000,
            realized_pnl=-12.0,
            realized_pnl_pct=-0.12,
        )
    )
    strategy = replace(
        StrategyConfig(),
        max_trades_per_day=0,
        cooldown_minutes=0,
        max_drawdown_limit=0.0,
        max_daily_loss_pct=0.005,
        max_session_loss_pct=0.010,
        max_consecutive_losses=3,
    )

    guard = _loss_budget_guard(
        store,
        100.0,
        strategy,
        cfg,
        now_ms_value=3_000,
        mark_symbol="BTCUSDC",
        mark_market_type="spot",
    )
    assert guard.allowed is False
    assert guard.force_close is True
    assert guard.reason.startswith("daily-loss-lockout")

    gate = _entry_gate(
        store,
        Decision(side="LONG", confidence=0.9, mark_price=100.0),
        strategy,
        cfg,
        get_objective("default"),
        now_ms_value=3_000,
        symbol="BTCUSDC",
        market_type="spot",
    )
    assert gate.allowed is False
    assert gate.reason.startswith("daily-loss-lockout")


def test_loss_budget_guard_blocks_loss_streak_without_forced_close(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, starting_reference_cash=1000.0)
    store = PositionsStore(root=cfg.positions_root)
    for idx in range(2):
        store.record_close(
            ClosedTrade(
                id=f"loss-{idx}",
                symbol="BTCUSDC",
                market_type="spot",
                side="LONG",
                qty=1.0,
                entry_price=100.0,
                exit_price=99.9,
                leverage=1.0,
                opened_at_ms=1_000 + idx,
                closed_at_ms=2_000 + idx,
                realized_pnl=-0.1,
                realized_pnl_pct=-0.001,
            )
        )
    strategy = replace(
        StrategyConfig(),
        max_daily_loss_pct=0.05,
        max_session_loss_pct=0.05,
        max_consecutive_losses=2,
    )

    guard = _loss_budget_guard(
        store,
        100.0,
        strategy,
        cfg,
        now_ms_value=3_000,
        mark_symbol="BTCUSDC",
        mark_market_type="spot",
    )
    assert guard.allowed is False
    assert guard.force_close is False
    assert guard.reason == "loss-streak-lockout:2"


def test_run_loop_custom_logger_is_honored(tmp_path: Path) -> None:
    """Ensure the ``logger=`` override branch runs."""
    cfg = _make_config(tmp_path, stop_after_iterations=1)
    logger = logging.getLogger("autonomous-test-custom")
    result = run_loop(
        FakeClient(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=lambda *_: Decision(side="FLAT", confidence=0.0, mark_price=100.0),
        sleep=lambda _d: None,
        clock=_tick_clock(),
        logger=logger,
    )
    assert isinstance(result, LoopResult)
    assert result.iterations == 1


def test_run_loop_skips_heartbeat_when_not_on_cadence(tmp_path: Path) -> None:
    """With heartbeat_every=2 and only 1 iteration, the heartbeat branch is skipped."""
    cfg = _make_config(tmp_path, stop_after_iterations=1, heartbeat_every=2)
    logger = logging.getLogger("autonomous-test-skip-hb")
    result = run_loop(
        FakeClient(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=lambda *_: Decision(side="FLAT", confidence=0.0, mark_price=100.0),
        sleep=lambda _d: None,
        clock=_tick_clock(),
        logger=logger,
    )
    assert result.heartbeats_written == 0
    assert result.iterations == 1


_INVALID_DECISION_FRACTIONS = (
    float("nan"),
    float("inf"),
    float("-inf"),
    -0.001,
    1.001,
    None,
    "bad",
    "0.9",
    True,
    False,
    10**400,
)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("field", ["confidence", "size_multiplier"])
@pytest.mark.parametrize("value", _INVALID_DECISION_FRACTIONS)
def test_entry_and_constructor_reject_invalid_decision_fractions(
    tmp_path, side, field, value
):
    cfg = _make_config(tmp_path)
    decision = Decision(side=side, confidence=0.9, mark_price=100)
    setattr(decision, field, value)
    gate = _entry_gate(
        PositionsStore(cfg.positions_root),
        decision,
        _strategy(),
        cfg,
        get_objective("default"),
        now_ms_value=3000,
        symbol="BTCUSDC",
        market_type="spot",
    )
    assert not gate.allowed
    assert gate.reason == (
        "decision-confidence-unqualified"
        if field == "confidence"
        else "decision-size-unqualified"
    )
    with pytest.raises(ValueError, match="decision-.*-unqualified"):
        _open_position_from_decision(
            decision, _runtime(), _strategy(), get_objective("default"), cfg
        )
    if field == "confidence":
        assert _directional_confidence(decision) == 0


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        0,
        -1,
        None,
        "bad",
        "100",
        True,
        False,
        10**400,
    ],
)
def test_entry_and_constructor_reject_invalid_decision_marks(tmp_path, value):
    cfg = _make_config(tmp_path)
    decision = Decision(side="LONG", confidence=0.9, mark_price=value)
    gate = _entry_gate(
        PositionsStore(cfg.positions_root),
        decision,
        _strategy(),
        cfg,
        get_objective("default"),
        now_ms_value=3000,
        symbol="BTCUSDC",
        market_type="spot",
    )
    assert not gate.allowed and gate.reason == "decision-mark-unqualified"
    with pytest.raises(ValueError, match="decision-mark-unqualified"):
        _open_position_from_decision(
            decision, _runtime(), _strategy(), get_objective("default"), cfg
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("confidence", float("nan")),
        ("confidence", "bad"),
        ("size_multiplier", float("nan")),
        ("mark_price", float("nan")),
        ("mark_price", "bad"),
    ],
)
def test_signed_loop_never_dispatches_unqualified_decision(
    tmp_path, enrolled_binance_runtime, field, value
):
    cfg = _make_config(tmp_path, dry_run=False)
    store = PositionsStore(cfg.positions_root)
    client = FakeClient()
    enrolled_binance_runtime(
        store,
        client.execution_scope(),
        capital_policy=_capital_policy_for(cfg, _strategy()),
    )
    decision = Decision(
        side="SHORT" if field == "confidence" else "LONG",
        confidence=0.9,
        mark_price=100,
    )
    setattr(decision, field, value)
    result = run_loop(
        client,
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=lambda *_: decision,
        sleep=lambda _: None,
        clock=_tick_clock(),
        reconcile_fn=lambda _c, r, _s: ReconciliationReport(
            ok=True,
            market_type=r.market_type,
            symbols_checked=[r.symbol],
            local_open_count=0,
            local_live_open_count=0,
            local_paper_open_count=0,
            exchange_exposure_count=0,
        ),
    )
    assert result.opened_trades == 0 and client.orders == []
    assert (
        store.opening_intents.pending_position(scope=client.execution_scope()) is None
    )
    assert store.load_open(strict=True) == []
    if field == "mark_price":
        assert result.exit_reason == "decision-mark-unqualified"
    else:
        heartbeat = json.loads(cfg.heartbeat_path.read_text())
        assert "unqualified" in heartbeat["message"]
        assert heartbeat["last_signal"] == (0 if field == "confidence" else 0.9)


@pytest.mark.parametrize("confidence", [float("nan"), "bad"])
def test_invalid_entry_confidence_preserves_owned_price_exit(tmp_path, confidence):
    cfg = _make_config(tmp_path, stop_after_iterations=2)
    decisions = iter(
        [
            Decision(side="LONG", confidence=0.9, mark_price=100),
            Decision(side="LONG", confidence=confidence, mark_price=125),
        ]
    )
    result = run_loop(
        FakeClient(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=lambda *_: next(decisions),
        sleep=lambda _: None,
        clock=_tick_clock(),
    )
    assert result.opened_trades == 1 and result.closed_trades == 1
    store = PositionsStore(cfg.positions_root)
    assert (
        store.load_open(strict=True) == [] and len(store.load_ledger(strict=True)) == 1
    )


@pytest.mark.parametrize(
    "reference", [0, -1, float("nan"), float("inf"), 10**400, True, "1000"]
)
def test_constructor_rejects_nonfinite_or_zero_position_amounts(tmp_path, reference):
    cfg = _make_config(tmp_path, starting_reference_cash=reference)
    strategy = _strategy()
    with pytest.raises(ValueError, match="finite positive"):
        _open_position_from_decision(
            Decision(side="LONG", confidence=0.9, mark_price=100),
            _runtime(),
            strategy,
            get_objective("default"),
            cfg,
        )


def test_constructor_rejects_quantity_overflow_from_finite_inputs(tmp_path):
    cfg = _make_config(tmp_path, starting_reference_cash=1e308)
    with pytest.raises(ValueError, match="finite positive quantity"):
        _open_position_from_decision(
            Decision(side="LONG", confidence=0.9, mark_price=1e-308),
            _runtime(),
            _strategy(),
            get_objective("default"),
            cfg,
        )


@pytest.mark.parametrize("side,multiplier", [("FLAT", 1), ("LONG", 0)])
def test_constructor_cannot_bypass_direction_or_zero_size_admission(
    tmp_path, side, multiplier
):
    with pytest.raises(ValueError):
        _open_position_from_decision(
            Decision(
                side=side, confidence=0.9, mark_price=100, size_multiplier=multiplier
            ),
            _runtime(),
            _strategy(),
            get_objective("default"),
            _make_config(tmp_path),
        )


@pytest.mark.parametrize("field", ["ai_assist_entry_ready", "model_entry_ready"])
@pytest.mark.parametrize("value", [False, None, "false", "true", 0, 1])
def test_entry_approval_requires_explicit_true_at_gate_and_constructor(
    tmp_path, field, value
):
    cfg = _make_config(tmp_path)
    decision = Decision(side="LONG", confidence=0.9, mark_price=100)
    setattr(decision, field, value)
    gate = _entry_gate(
        PositionsStore(cfg.positions_root),
        decision,
        _strategy(),
        cfg,
        get_objective("default"),
        now_ms_value=3000,
        symbol="BTCUSDC",
        market_type="spot",
    )
    assert not gate.allowed
    assert gate.reason == (
        "ai-pre-entry-review-unavailable"
        if field == "ai_assist_entry_ready"
        else "model-opening-evidence-unavailable"
    )
    with pytest.raises(ValueError, match="position entry requires"):
        _open_position_from_decision(
            decision, _runtime(), _strategy(), get_objective("default"), cfg
        )


def test_invalid_model_mark_retains_owned_inventory_and_stopping_state(tmp_path):
    cfg = _make_config(tmp_path, stop_after_iterations=2)
    decisions = iter(
        [
            Decision(side="LONG", confidence=0.9, mark_price=100),
            Decision(side="LONG", confidence=0.9, mark_price=float("nan")),
        ]
    )
    result = run_loop(
        FakeClient(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=lambda *_: next(decisions),
        sleep=lambda _: None,
        clock=_tick_clock(),
    )
    assert result.exit_reason == "decision-mark-unqualified"
    assert result.final_state == STATE_STOPPING
    assert result.opened_trades == 1 and result.closed_trades == 0
    store = PositionsStore(cfg.positions_root)
    assert (
        len(store.load_open(strict=True)) == 1 and store.load_ledger(strict=True) == []
    )
    assert AutonomousControl(cfg.control_path).state() == STATE_STOPPING


def test_paper_worker_keeps_pending_zero_fill_intent_in_stopping_state(
    tmp_path, monkeypatch
):
    from decimal import Decimal

    from simple_ai_trading.paper_execution import PaperOrderIntent

    cfg = _make_config(tmp_path, stop_after_iterations=1)
    original_publish = AutonomousControl.publish
    active = []
    original_init = BinancePaperBroker.__init__

    def capture_broker(broker, *args, **kwargs):
        original_init(broker, *args, **kwargs)
        active.append(broker)

    def simulate_interrupted_open(control, state, **kwargs):
        marker = original_publish(control, state, **kwargs)
        if state != STATE_RUNNING:
            return marker
        (broker,) = active
        broker.journal.record_intent(
            PaperOrderIntent(
                intent_id="paper-interrupted-open",
                venue=broker.venue,
                market_id="BTCUSDT",
                asset_id="BTCUSDT",
                symbol="BTCUSDT",
                outcome="LONG",
                side="BUY",
                order_type="FAK",
                limit_price=Decimal("100"),
                quantity=Decimal("1"),
                created_at_ms=1_000,
                expires_at_ms=10_000,
            )
        )
        return marker

    monkeypatch.setattr(BinancePaperBroker, "__init__", capture_broker)
    monkeypatch.setattr(AutonomousControl, "publish", simulate_interrupted_open)
    client = FakeClient()
    result = run_loop(
        client,
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=lambda *_: Decision(side="FLAT", confidence=0, mark_price=100),
        sleep=lambda _delay: None,
        clock=_tick_clock(),
    )
    assert result.final_state == STATE_STOPPING
    assert result.opened_trades == result.closed_trades == 0
    assert not client.orders
    assert "blocking:1" in AutonomousControl(cfg.control_path).read()["note"]
    assert PositionsStore(cfg.positions_root).load_snapshot() == ([], [])


def test_paper_start_cleans_up_if_stop_arrives_during_preflight(tmp_path, monkeypatch):
    from simple_ai_trading import autonomous as worker
    from simple_ai_trading.autonomous_control import AutonomousStopPending

    cfg = _make_config(tmp_path, stop_after_iterations=1)
    marker = AutonomousControl(cfg.control_path)
    objective = worker.get_objective
    stopped = []
    closed = []
    close = BinancePaperBroker.close

    def stop_after_startup_check(name):
        marker.write(STATE_STOPPING, note="operator requested Stop", execution="paper")
        stopped.append(marker.path.read_bytes())
        return objective(name)

    def record_close(broker):
        close(broker)
        closed.append(broker)

    monkeypatch.setattr(worker, "get_objective", stop_after_startup_check)
    monkeypatch.setattr(BinancePaperBroker, "close", record_close)

    with pytest.raises(AutonomousStopPending, match="Stop is unresolved"):
        run_loop(
            FakeClient(),
            _runtime(),
            _strategy(),
            cfg,
            decision_fn=lambda *_: pytest.fail("Decision ran after Stop was recorded"),
        )

    assert len(closed) == 1
    assert len(stopped) == 1 and marker.path.read_bytes() == stopped[0]
    assert not PositionsStore(cfg.positions_root).open_path.exists()


@pytest.mark.parametrize(
    "transition", ["pause", "pause-resume", "stop", "lost", "legacy"]
)
def test_paper_open_rechecks_control_after_book_observation(tmp_path, transition):
    from simple_ai_trading.binance_paper import read_binance_paper_journal

    cfg = _make_config(tmp_path, stop_after_iterations=2)
    marker = AutonomousControl(cfg.control_path)
    decisions = []
    book_reads = []
    legacy_marker = '{"state":"RUNNING","execution":"paper","ts_ms":10}'

    class ControlledBook(FakeClient):
        def get_book_ticker(self, symbol):
            if not book_reads:
                if transition == "stop":
                    marker.write(STATE_STOPPING, note="Stop while reading the book")
                elif transition == "lost":
                    marker.path.unlink()
                elif transition == "legacy":
                    marker.path.write_text(legacy_marker, encoding="utf-8")
                else:
                    marker.write(STATE_PAUSED, note="Pause while reading the book")
                    if transition == "pause-resume":
                        marker.write(STATE_RUNNING, note="Resume after the Pause")
            book_reads.append(symbol)
            return super().get_book_ticker(symbol)

    def decide(*_args):
        decisions.append(marker.state())
        side = "LONG" if len(decisions) == 1 else "FLAT"
        return Decision(side=side, confidence=0.8, mark_price=100.0)

    def stop_after_observing_pause(_delay):
        if transition == "pause" and marker.state() == STATE_PAUSED:
            marker.write(STATE_STOPPING, note="Stop after confirmed Pause")

    client = ControlledBook()
    runtime = _runtime()
    result = run_loop(
        client,
        runtime,
        _strategy(),
        cfg,
        decision_fn=decide,
        sleep=stop_after_observing_pause,
        clock=_tick_clock(),
    )

    assert result.opened_trades == 0
    assert book_reads == [runtime.symbol]
    assert len(decisions) == (2 if transition == "pause-resume" else 1)
    store = PositionsStore(cfg.positions_root)
    assert store.load_snapshot(strict=True) == ([], [])
    with read_binance_paper_journal(store.root / "paper_execution.duckdb") as journal:
        assert journal.connection.execute(
            "SELECT count(*) FROM paper_order_intent"
        ).fetchone() == (0,)
    if transition in {"lost", "legacy"}:
        assert result.exit_reason == "local-control-unavailable"
        if transition == "lost":
            assert not marker.path.exists()
        else:
            assert marker.path.read_text(encoding="utf-8") == legacy_marker


def test_paper_control_revision_changes_when_wall_clock_values_match(
    tmp_path, monkeypatch
):
    from simple_ai_trading import autonomous_control
    from simple_ai_trading.autonomous_control import PaperOpeningControlChanged

    monkeypatch.setattr(autonomous_control, "now_ms", lambda: 10)
    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_RUNNING, note="operator resume", execution="paper")
    previous = marker.read()
    marker.write(STATE_PAUSED, note="operator pause")
    marker.write(STATE_RUNNING, note="operator resume")
    current = marker.read()
    previous_revision = previous.pop("revision")
    current_revision = current.pop("revision")
    assert current == previous
    assert current_revision != previous_revision
    with (
        pytest.raises(PaperOpeningControlChanged),
        marker.admit_paper_open(previous_revision),
    ):
        pytest.fail("A stale generation entered the paper opening interlock")
    with marker.admit_paper_open(current_revision):
        assert marker.state() == STATE_RUNNING


def test_paper_rechecks_order_authority_before_requesting_a_book(tmp_path):
    cfg = _make_config(tmp_path, stop_after_iterations=2)
    marker = AutonomousControl(cfg.control_path)
    decisions = []

    class UnneededBook(FakeClient):
        def get_book_ticker(self, _symbol):
            pytest.fail("A revoked paper proposal requested an order book")

    def decide(*_args):
        decisions.append(marker.state())
        if len(decisions) == 1:
            marker.write(STATE_PAUSED)
            marker.write(STATE_RUNNING)
            return Decision(side="LONG", confidence=0.8, mark_price=100.0)
        return Decision(side="FLAT", confidence=0, mark_price=100.0)

    result = run_loop(
        UnneededBook(),
        _runtime(),
        _strategy(),
        cfg,
        decision_fn=decide,
        sleep=lambda _delay: None,
        clock=_tick_clock(),
    )

    assert len(decisions) == 2
    assert result.opened_trades == 0
    assert result.skipped_entries == 1
