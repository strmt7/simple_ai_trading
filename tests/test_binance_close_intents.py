"""Closing obligations survive partial responses, crashes and competing callers."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from decimal import Decimal

import pytest

from simple_ai_trading.api import BinanceAPIError
from simple_ai_trading.autonomous import _close_to_trade, _submit_durable_close_position
from simple_ai_trading.binance_close_intents import complete_close, prepare_close
from simple_ai_trading.binance_execution_scope import (
    BinanceExecutionScope,
    BINANCE_SPOT_TESTNET,
    BINANCE_FUTURES_TESTNET,
)
from simple_ai_trading.binance_open_intents import OpenIntentError
from simple_ai_trading.positions import OpenPosition, PositionsStore


def _scope(product="spot", key="offline-placeholder"):
    return BinanceExecutionScope.from_api_key(
        BINANCE_SPOT_TESTNET if product == "spot" else BINANCE_FUTURES_TESTNET,
        product,
        key,
    )


def _stage(tmp_path, *, product="spot", side="LONG", identity="owned"):
    store = PositionsStore(tmp_path)
    from simple_ai_trading.binance_runtime_control import BinanceRuntimeControl

    control = BinanceRuntimeControl(tmp_path / "binance_runtime_control.sqlite3")
    if not control.enrollment_path.exists():
        control.provision_storage()
    else:
        control.snapshot()
    requested = OpenPosition(
        id=identity,
        symbol="BTCUSDT",
        market_type=product,
        side=side,
        qty=1,
        entry_price=100,
        leverage=1,
        opened_at_ms=1,
        notional=100,
        dry_run=False,
        open_client_order_id=f"sait-o-{identity}",
    )
    scope = _scope(product)
    store.opening_intents.prepare(requested, scope=scope)
    position = replace(
        requested, exchange_status="FILLED", open_exchange_order_id="100"
    )
    store.record_open(position)
    store.opening_intents.record_complete(requested, position, scope=scope)
    return store, position


class _Client:
    def __init__(
        self, store, *, product="spot", changes=None, failure=None, lost=False
    ):
        self.store, self.product = store, product
        self.changes, self.failure, self.lost = changes or {}, failure, lost
        self.writes = self.queries = 0
        self.trade_queries = 0
        self.order = None

    def execution_scope(self):
        return _scope(self.product)

    def place_order(self, symbol, side, quantity, **kwargs):
        assert kwargs["expected_scope"] == self.execution_scope()
        assert (
            self.store.opening_intents.entry_block_reason()
            == "unresolved_closing_intents=1"
        )
        self.writes += 1
        self.requested_quantity = quantity
        if self.failure:
            raise self.failure
        self.order = {
            "symbol": symbol,
            "side": side,
            "clientOrderId": kwargs["client_order_id"],
            "orderId": 200,
            "status": "FILLED",
            "executedQty": str(quantity),
            "avgPrice": "101",
            "reduceOnly": kwargs["reduce_only"],
            "positionSide": "BOTH",
            **self.changes,
        }
        if self.lost:
            raise BinanceAPIError("injected response loss")
        return self.order

    def get_order(
        self, symbol, *, orig_client_order_id, expected_scope, expected_order_binding
    ):
        assert expected_scope == self.execution_scope()
        self.queries += 1
        if self.order is None:
            raise BinanceAPIError("injected query uncertainty")
        assert self.order["clientOrderId"] == orig_client_order_id
        response = {
            **self.order,
            "type": "MARKET",
            "origQty": f"{self.requested_quantity:.8f}",
            "cummulativeQuoteQty" if self.product == "spot" else "cumQuote": str(
                Decimal(self.order["executedQty"]) * Decimal(self.order["avgPrice"])
            ),
        }
        expected_order_binding.validate(response)
        return response

    def get_order_trades(self, symbol, *, order_id, expected_scope):
        assert self.product == "spot" and expected_scope == self.execution_scope()
        assert symbol == self.order["symbol"] and order_id == self.order["orderId"]
        self.trade_queries += 1
        return [
            {
                "symbol": symbol,
                "orderId": order_id,
                "id": 1,
                "isBuyer": self.order["side"] == "BUY",
                "qty": self.order["executedQty"],
                "price": self.order["avgPrice"],
                "quoteQty": str(
                    Decimal(self.order["executedQty"]) * Decimal(self.order["avgPrice"])
                ),
                "commission": "0",
                "commissionAsset": "USDT",
            }
        ]


def _close(client, store, position):
    trade = _close_to_trade(position, 101, "test-close", clock=lambda: 2)
    return _submit_durable_close_position(
        client, position, trade, store, reduce_only=True
    )


@pytest.mark.parametrize(
    "product,side", [("spot", "LONG"), ("futures", "LONG"), ("futures", "SHORT")]
)
@pytest.mark.parametrize("lost", [False, True])
def test_full_close_commits_before_release_and_queries_only_exact_id(
    tmp_path, product, side, lost
):
    store, position = _stage(tmp_path, product=product, side=side)
    client = _Client(store, product=product, lost=lost)
    trade = _close(client, store, position)
    assert client.writes == 1 and client.queries == int(lost)
    assert client.trade_queries == int(lost and product == "spot")
    assert store.load_snapshot(strict=True) == ([], [trade])
    assert store.opening_intents.entry_block_reason() is None
    with sqlite3.connect(store.opening_intents.path) as connection:
        assert connection.execute("SELECT state FROM close_intent").fetchone() == (
            "RECORDED",
        )
    with pytest.raises(OpenIntentError, match="changed before submission"):
        _close(client, store, position)
    assert client.writes == 1


def test_partial_blocks_second_order_and_direct_new_entry_after_restart(tmp_path):
    store, position = _stage(tmp_path)
    client = _Client(
        store, changes={"status": "PARTIALLY_FILLED", "executedQty": "0.4"}
    )
    trade = _close(client, store, position)
    reopened = PositionsStore(tmp_path)
    remaining = reopened.load_open(strict=True)[0]
    assert remaining.qty == pytest.approx(0.6)
    assert reopened.load_ledger() == [trade]
    with pytest.raises(OpenIntentError, match="unresolved closing"):
        _close(client, reopened, remaining)
    with pytest.raises(OpenIntentError, match="blocks new exposure"):
        reopened.opening_intents.prepare(
            replace(position, id="new", open_client_order_id="sait-o-new"),
            scope=_scope(),
        )
    assert client.writes == 1
    assert reopened.load_ledger() == [trade]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_small_futures_partial_remainder_survives_gateway_and_restart(tmp_path, side):
    store, position = _stage(tmp_path, product="futures", side=side)
    client = _Client(
        store,
        product="futures",
        changes={"status": "PARTIALLY_FILLED", "executedQty": "0.999999999"},
    )
    trade = _close(client, store, position)
    reopened = PositionsStore(tmp_path)
    remaining = reopened.load_open(strict=True)
    assert len(remaining) == 1
    assert Decimal(str(remaining[0].qty)) == Decimal("0.000000001")
    assert remaining[0].side == side
    assert reopened.load_ledger(strict=True) == [trade]
    assert (
        reopened.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"
    )
    with pytest.raises(OpenIntentError, match="unresolved closing"):
        _close(client, reopened, remaining[0])
    assert client.writes == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"symbol": "ETHUSDT"},
        {"clientOrderId": "foreign"},
        {"origClientOrderId": "foreign"},
        {"side": "BUY"},
        {"side": None},
        {"status": "NEW"},
        {"status": "REJECTED"},
        {"orderId": ""},
        {"executedQty": "0.5"},
        {"executedQty": "2"},
        {"executedQty": "nan"},
        {"avgPrice": "0"},
    ],
)
def test_unresolved_or_foreign_ack_preserves_owned_lot_and_barrier(tmp_path, changes):
    store, position = _stage(tmp_path)
    client = _Client(store, changes=changes)
    with pytest.raises((OpenIntentError, BinanceAPIError)):
        _close(client, store, position)
    assert store.load_snapshot() == ([position], [])
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


@pytest.mark.parametrize(
    "failure", [BinanceAPIError("injected timeout"), KeyboardInterrupt()]
)
def test_unresolved_transport_and_interruption_never_resubmit(tmp_path, failure):
    store, position = _stage(tmp_path)
    client = _Client(store, failure=failure)
    with pytest.raises((BinanceAPIError, KeyboardInterrupt)):
        _close(client, store, position)
    with pytest.raises(OpenIntentError, match="unresolved closing"):
        _close(client, PositionsStore(tmp_path), position)
    assert client.writes == 1
    assert store.load_snapshot() == ([position], [])


def test_wrong_scope_cannot_adopt_or_close_existing_lot(tmp_path):
    store, position = _stage(tmp_path)
    with pytest.raises(OpenIntentError, match="different or missing execution scope"):
        prepare_close(
            store,
            position,
            client_id="sait-c-owned",
            scope=_scope(key="other-offline-placeholder"),
            reduce_only=True,
        )
    assert store.load_snapshot() == ([position], [])


def test_legacy_unbound_lot_cannot_inherit_current_account(
    tmp_path, enrolled_binance_runtime
):
    store, position = _stage(tmp_path / "scoped")
    legacy = PositionsStore(tmp_path / "legacy")
    legacy.record_open(position)
    client = _Client(legacy)
    enrolled_binance_runtime(
        legacy, client.execution_scope(), execution=False, start=False
    )
    with pytest.raises(OpenIntentError, match="different or missing execution scope"):
        _close(client, legacy, position)
    assert client.writes == 0


def test_futures_close_requires_reduce_only_before_transmission(tmp_path):
    store, position = _stage(tmp_path, product="futures")
    with pytest.raises(OpenIntentError, match="reduction scope"):
        prepare_close(
            store,
            position,
            client_id="sait-c-owned",
            scope=_scope("futures"),
            reduce_only=False,
        )


def test_crash_before_accounting_retains_barrier(tmp_path, monkeypatch):
    store, position = _stage(tmp_path)
    client = _Client(store)

    def fail(*args, **kwargs):
        assert kwargs["create"] is False
        raise OSError("injected accounting failure")

    monkeypatch.setattr(store, "record_close_result", fail)
    with pytest.raises(OSError):
        _close(client, store, position)
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"
    assert store.load_snapshot() == ([position], [])


def test_crash_after_accounting_cannot_duplicate_order_or_ledger(tmp_path, monkeypatch):
    from simple_ai_trading import binance_close_intents

    store, position = _stage(tmp_path)
    client = _Client(store)

    def fail(*args, **kwargs):
        raise OSError("injected completion failure")

    monkeypatch.setattr(binance_close_intents, "complete_close", fail)
    with pytest.raises(OSError):
        _close(client, store, position)
    assert store.load_open() == [] and len(store.load_ledger()) == 1
    with pytest.raises(OpenIntentError):
        _close(client, store, position)
    assert client.writes == 1
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


def test_one_unresolved_lot_does_not_block_other_owned_close(tmp_path):
    store, first = _stage(tmp_path, identity="first")
    _, second = _stage(tmp_path, identity="second")
    prepare_close(
        store, first, client_id="sait-c-first", scope=_scope(), reduce_only=True
    )
    # This preflight concerns owned close admission, never new exposure.
    prepare_close(
        store, second, client_id="sait-c-second", scope=_scope(), reduce_only=True
    )
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=2"


def test_concurrent_callers_commit_only_one_close(tmp_path):
    store, position = _stage(tmp_path)
    client = _Client(store)

    def attempt(_):
        try:
            return _close(client, PositionsStore(tmp_path), position)
        except OpenIntentError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, range(2)))
    assert sum(value is not None for value in outcomes) == client.writes == 1
    assert store.load_open() == [] and len(store.load_ledger()) == 1


def test_actual_child_exit_at_submission_retains_unknown(tmp_path):
    store, position = _stage(tmp_path)
    script = """
import json, os, sys
from simple_ai_trading.autonomous import _close_to_trade, _submit_durable_close_position
from simple_ai_trading.binance_execution_scope import BinanceExecutionScope, BINANCE_SPOT_TESTNET
from simple_ai_trading.positions import OpenPosition, PositionsStore
class Client:
    def execution_scope(self):
        return BinanceExecutionScope.from_api_key(BINANCE_SPOT_TESTNET, 'spot', 'offline-placeholder')
    def place_order(self, *args, **kwargs):
        os._exit(73)
position = OpenPosition(**json.loads(sys.argv[2]))
_submit_durable_close_position(Client(), position, _close_to_trade(position, 101, 'child', clock=lambda: 2), PositionsStore(sys.argv[1]), reduce_only=True)
"""
    from tools.cocoindex_agent_search import run_captured_process

    child = run_captured_process(
        [sys.executable, "-c", script, str(tmp_path), json.dumps(asdict(position))],
        cwd=Path.cwd(),
        env=None,
        input_text="",
        timeout=20,
    )
    assert child.returncode == 73
    assert (
        PositionsStore(tmp_path).opening_intents.entry_block_reason()
        == "unresolved_closing_intents=1"
    )
    client = _Client(store)
    with pytest.raises(OpenIntentError, match="unresolved closing"):
        _close(client, store, position)
    assert client.writes == 0


def test_completion_requires_unique_persisted_full_trade(tmp_path):
    store, position = _stage(tmp_path)
    client_id = "sait-c-owned"
    prepare_close(
        store, position, client_id=client_id, scope=_scope(), reduce_only=True
    )
    trade = replace(
        _close_to_trade(position, 101, "test", clock=lambda: 2),
        close_client_order_id=client_id,
        close_exchange_order_id="200",
        exchange_status="FILLED",
    )
    with pytest.raises(OpenIntentError, match="not uniquely persisted"):
        complete_close(
            store,
            position,
            trade,
            client_id=client_id,
            scope=_scope(),
            reduce_only=True,
        )
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


@pytest.mark.parametrize(
    "changes", [{"reduceOnly": False}, {"positionSide": "LONG"}, {"reduceOnly": "true"}]
)
def test_futures_ack_requires_one_way_reduction_evidence(tmp_path, changes):
    store, position = _stage(tmp_path, product="futures")
    client = _Client(store, product="futures", changes=changes)
    with pytest.raises(BinanceAPIError, match="identity or status"):
        _close(client, store, position)
    assert store.load_snapshot() == ([position], [])


def test_changed_lot_after_submission_is_not_silently_removed(tmp_path):
    store, position = _stage(tmp_path)

    class ConcurrentFillClient(_Client):
        def place_order(self, *args, **kwargs):
            order = super().place_order(*args, **kwargs)
            store.record_open(replace(position, qty=2, notional=200))
            return order

    client = ConcurrentFillClient(store)
    with pytest.raises(ValueError, match="changed before recording"):
        _close(client, store, position)
    assert store.load_open()[0].qty == 2
    assert store.load_ledger() == []
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


@pytest.mark.parametrize(
    "client_id,scope,reduce_only",
    [
        ("foreign", _scope(), True),
        ("sait-c-owned", None, True),
        ("sait-c-owned", _scope(), "true"),
    ],
)
def test_invalid_close_authority_is_rejected_before_a_journal_row(
    tmp_path, client_id, scope, reduce_only
):
    store, position = _stage(tmp_path)
    with pytest.raises(OpenIntentError):
        prepare_close(
            store, position, client_id=client_id, scope=scope, reduce_only=reduce_only
        )
    assert store.opening_intents.entry_block_reason() is None


def test_corrupt_closing_schema_blocks_new_entry_and_close(tmp_path):
    store, position = _stage(tmp_path)
    prepare_close(
        store, position, client_id="sait-c-owned", scope=_scope(), reduce_only=True
    )
    with sqlite3.connect(store.opening_intents.path) as connection:
        connection.execute("ALTER TABLE close_intent ADD COLUMN unexpected TEXT")
    assert (
        store.opening_intents.entry_block_reason()
        == "opening_intent_journal_unreadable"
    )
    with pytest.raises(OpenIntentError, match="schema"):
        store.opening_intents.prepare(
            replace(position, id="new", open_client_order_id="sait-o-new"),
            scope=_scope(),
        )
    with pytest.raises(OpenIntentError, match="schema"):
        _close(_Client(store), store, position)


@pytest.mark.parametrize(("pair_order", "lost"), [(200, False), (1, True)])
def test_closing_acknowledgement_preserves_prior_paired_ownership(
    tmp_path, pair_order, lost
):
    from simple_ai_trading.binance_spot_roundtrip_intents import SpotRoundtripJournal
    from test_spot_roundtrip_cash import settle
    from test_spot_roundtrip_intents import request

    store = PositionsStore(tmp_path)
    rounds = SpotRoundtripJournal(store.opening_intents)
    pair = request(symbol="BTCUSDT")
    scope = _scope()
    completed = settle(rounds, pair, orders=(pair_order, 300), scope=scope)
    store, original = _stage(tmp_path)
    client = _Client(store, lost=lost)
    with pytest.raises(OpenIntentError, match="reuses a paired native identity"):
        _close(client, store, original)
    assert client.writes == 1
    assert client.trade_queries == int(lost)
    assert store.load_snapshot(strict=True) == ([original], [])
    assert rounds.operation(pair.operation_id, scope=scope) == completed
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"
