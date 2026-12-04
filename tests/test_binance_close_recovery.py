"""Terminal closing evidence retains native economics without replay or rearm."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from threading import Barrier

import pytest

from simple_ai_trading.api import BinanceAPIError
from simple_ai_trading.autonomous import _close_to_trade
from simple_ai_trading.binance_close_application import closing_recovery_sha256
from simple_ai_trading.binance_close_intents import prepare_close
from simple_ai_trading.binance_close_recovery import collect_closing_recovery
from simple_ai_trading.binance_execution_scope import (
    BINANCE_FUTURES_TESTNET,
    BINANCE_SPOT_TESTNET,
    BinanceExecutionScope,
)
from simple_ai_trading.binance_open_intents import (
    BinanceOpenIntentJournal,
    OpenIntentError,
)
from simple_ai_trading.binance_terminal_fills import validate_terminal_fills
from simple_ai_trading.positions import OpenPosition, PositionsStore


def _scope(product="spot", key="offline-placeholder"):
    return BinanceExecutionScope.from_api_key(
        BINANCE_SPOT_TESTNET if product == "spot" else BINANCE_FUTURES_TESTNET,
        product,
        key,
    )


def _stage(
    tmp_path,
    product="spot",
    side="LONG",
    *,
    retain_opening=None,
    position_overrides=None,
):
    store = PositionsStore(tmp_path)
    requested = OpenPosition(
        id="recover-close",
        symbol="BTCUSDT",
        market_type=product,
        side=side,
        qty=0.002,
        entry_price=50000,
        leverage=1,
        opened_at_ms=1,
        notional=100,
        dry_run=False,
        open_client_order_id="sait-o-recover-close",
    )
    if position_overrides is not None:
        requested = replace(requested, **position_overrides)
    scope = _scope(product)
    store.opening_intents.prepare(requested, scope=scope)
    if retain_opening is not None:
        retain_opening(store.opening_intents, requested)
    position = replace(
        requested, exchange_status="FILLED", open_exchange_order_id="987"
    )
    store.record_open(position)
    store.opening_intents.record_complete(requested, position, scope=scope)
    client_id = "sait-c-recover-close"
    prepare_close(store, position, client_id=client_id, scope=scope, reduce_only=True)
    order = {
        "symbol": "BTCUSDT",
        "orderId": 123,
        "clientOrderId": client_id,
        "side": "SELL" if side == "LONG" else "BUY",
        "type": "MARKET",
        "status": "FILLED",
        "origQty": "0.002",
        "executedQty": "0.002",
        "time": 10,
        "updateTime": 20,
        "cummulativeQuoteQty" if product == "spot" else "cumQuote": "110",
    }
    trade = {
        "symbol": "BTCUSDT",
        "orderId": 123,
        "id": 0,
        "price": "55000",
        "qty": "0.002",
        "quoteQty": "110",
        "commission": "0.11",
        "commissionAsset": "USDT",
        "time": 15,
    }
    if product == "spot":
        trade.update(isBuyer=False, isMaker=False)
    else:
        order.update(positionSide="BOTH", reduceOnly=True)
        trade.update(
            side=order["side"],
            positionSide="BOTH",
            buyer=side == "SHORT",
            maker=False,
            realizedPnl="10" if side == "LONG" else "-10",
        )
    return store, position, client_id, order, [trade]


class _Client:
    def __init__(self, order, trades, *, product="spot", callback=None, scope=None):
        self.order, self.trades, self.product = order, trades, product
        self.callback, self.scope = callback, scope
        self.calls = []

    def execution_scope(self):
        return self.scope or _scope(self.product)

    def get_order(self, symbol, *, orig_client_order_id, expected_scope):
        assert expected_scope == self.execution_scope()
        self.calls.append(("order", symbol, orig_client_order_id))
        if self.callback:
            self.callback()
        return self.order

    def get_order_trades(self, symbol, *, order_id, expected_scope):
        assert expected_scope == self.execution_scope()
        self.calls.append(("trades", symbol, order_id))
        return self.trades

    def place_order(self, *args, **kwargs):
        pytest.fail("recovery must not submit orders")


@pytest.mark.parametrize(
    ("side", "damage"),
    [
        ("LONG", None),
        ("LONG", "gross_profit_after_fee_loss"),
        ("SHORT", None),
        ("SHORT", "partial_close"),
        ("LONG", "reported_pnl_mismatch"),
        ("LONG", "missing_close_margin"),
        ("LONG", "missing_opening_margin"),
        ("LONG", "missing"),
        ("LONG", "wrong_opening_order"),
        ("LONG", "same_native_order"),
        ("LONG", "reused_trade"),
        ("LONG", "wrong_margin_asset"),
        ("LONG", "overlapping_orders"),
        ("LONG", "terminal_opening_partial"),
        ("LONG", "unrecorded_opening"),
        ("LONG", "different_lot"),
        ("LONG", "larger_close_lot"),
        ("LONG", "corrupt_receipt"),
    ],
)
def test_futures_close_inspection_matches_a_retained_original_opening(
    tmp_path, capsys, side, damage
):
    from simple_ai_trading import cli
    from simple_ai_trading.binance_open_recovery import (
        collect_opening_recovery,
        inspect_opening_recovery,
    )
    from test_binance_open_recovery import _case

    def retain_opening(journal, requested):
        if damage == "missing":
            return
        _, _, order, trades = _case("futures", side)
        order_id = 986 if damage == "wrong_opening_order" else 987
        order.update(
            orderId=order_id,
            clientOrderId=requested.open_client_order_id,
            status="CANCELED" if damage == "terminal_opening_partial" else "FILLED",
            time=2,
            updateTime=11 if damage == "overlapping_orders" else 8,
        )
        trades[0].update(
            orderId=order_id,
            id=0 if damage == "reused_trade" else 700,
            marginAsset="USDC" if damage == "wrong_margin_asset" else "USDT",
            time=5,
        )
        if damage == "missing_opening_margin":
            trades[0].pop("marginAsset")
        if damage == "terminal_opening_partial":
            order.update(executedQty="0.001", cumQuote="50")
            trades[0].update(qty="0.001", quoteQty="50")
        collect_opening_recovery(_Client(order, trades, product="futures"), journal)

    store, position, client_id, order, trades = _stage(
        tmp_path, "futures", side, retain_opening=retain_opening
    )
    if damage != "missing_close_margin":
        trades[0]["marginAsset"] = "USDT"
    if damage == "reported_pnl_mismatch":
        trades[0]["realizedPnl"] = "9.99"
    if damage == "gross_profit_after_fee_loss":
        order["cumQuote"] = "100.01"
        trades[0].update(price="50005", quoteQty="100.01", realizedPnl="0.01")
    if damage == "partial_close":
        order.update(status="CANCELED", executedQty="0.001", cumQuote="55")
        trades[0].update(
            qty="0.001", quoteQty="55", commission="0.055", realizedPnl="-5"
        )
    if damage == "same_native_order":
        order["orderId"] = trades[0]["orderId"] = 987
    if damage == "larger_close_lot":
        from simple_ai_trading.binance_close_intents import _request

        position = replace(position, qty=0.003, notional=150)
        store.record_open(position)
        order.update(status="CANCELED", origQty="0.003")
        with (
            closing(sqlite3.connect(store.opening_intents.path)) as connection,
            connection,
        ):
            connection.execute(
                "UPDATE close_intent SET request_json=? WHERE client_id=?",
                (
                    _request(store, position, client_id, _scope("futures"), True),
                    client_id,
                ),
            )
    collect_closing_recovery(
        _Client(order, trades, product="futures"), store, client_id=client_id
    )
    original = inspect_opening_recovery(
        store.opening_intents, client_id=position.open_client_order_id
    )
    if damage in {"corrupt_receipt", "different_lot", "unrecorded_opening"}:
        with (
            closing(sqlite3.connect(store.opening_intents.path)) as connection,
            connection,
        ):
            if damage == "corrupt_receipt":
                connection.execute("UPDATE opening_recovery SET evidence_json='{}'")
            elif damage == "unrecorded_opening":
                connection.execute("UPDATE open_intent SET state='UNKNOWN'")
            else:
                request_json = connection.execute(
                    "SELECT request_json FROM open_intent"
                ).fetchone()[0]
                request = json.loads(request_json)
                request["position_id"] = request["position_template"]["id"] = (
                    "different-lot"
                )
                connection.execute(
                    "UPDATE open_intent SET position_id=?, request_json=?",
                    ("different-lot", json.dumps(request, sort_keys=True)),
                )
    before = store.opening_intents.path.read_bytes()
    assert (
        cli.main(
            [
                "recover-close",
                "--data-dir",
                str(store.root),
                "--client-order-id",
                client_id,
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert (
        report["account_queried"]
        is report["order_submitted"]
        is report["rearmed"]
        is False
    )
    assert report["application_outcome"] == "not_requested"
    assert report["local_intent_state"] == "UNKNOWN"
    observation = report["terminal_observation"]
    entry = observation.get("futures_opening_receipt")
    if damage in {
        None,
        "gross_profit_after_fee_loss",
        "partial_close",
        "reported_pnl_mismatch",
        "missing_close_margin",
        "missing_opening_margin",
    }:
        assert entry == {
            "client_order_id": position.open_client_order_id,
            "exchange_order_id": "987",
            "request_sha256": original.request_sha256,
            "recovery_sha256": original.recovery_sha256,
            "filled_quantity": "0.002",
            "quote_quantity": "100",
            "margin_asset": None if damage == "missing_opening_margin" else "USDT",
            "side": side,
        }
        partial_close = damage == "partial_close"
        allocation = observation["futures_opening_allocation"].copy()
        comparison = allocation.pop("realized_pnl_comparison", None)
        assert allocation == {
            "schema_version": 1,
            "proportion": {
                "numerator": "1",
                "denominator": "2" if partial_close else "1",
            },
            "quote_quantity": {
                "numerator": "50" if partial_close else "100",
                "denominator": "1",
            },
            "commissions": {
                "BTC": {
                    "numerator": "1",
                    "denominator": "1000000" if partial_close else "500000",
                },
            },
        }
        if damage in {"missing_close_margin", "missing_opening_margin"}:
            assert comparison is None
        else:
            gross = {
                "partial_close": {"numerator": "-5", "denominator": "1"},
                "gross_profit_after_fee_loss": {
                    "numerator": "1",
                    "denominator": "100",
                },
            }.get(
                damage,
                {"numerator": "10" if side == "LONG" else "-10", "denominator": "1"},
            )
            assert comparison == {
                "asset": "USDT",
                "from_matched_orders": gross,
                "reported": (
                    {"numerator": "999", "denominator": "100"}
                    if damage == "reported_pnl_mismatch"
                    else gross
                ),
                "matches": damage != "reported_pnl_mismatch",
            }
    else:
        assert entry is None
        assert "futures_opening_allocation" not in observation
    cash = observation.get("futures_cash_before_funding")
    if damage == "gross_profit_after_fee_loss":
        assert cash == {
            "schema_version": 1,
            "amounts_by_asset": {
                "BTC": {"numerator": "-1", "denominator": "500000"},
                "USDT": {"numerator": "-1", "denominator": "10"},
            },
        }
    elif damage in {None, "partial_close"}:
        assert cash is not None
    else:
        assert cash is None
    assert store.opening_intents.path.read_bytes() == before
    assert store.load_snapshot() == ([position], [])


def _stage_futures_lot_history(tmp_path, history):
    """Build one synthetic USD-M lot with earlier and selected reductions.

    Args:
        tmp_path: Isolated directory for the original journal and local positions.
        history: Name of the receipt condition to reproduce.

    Returns:
        The store, current position, prior and selected order IDs, and raw
        prior fill rows for comparisons against the retained bytes.
    """
    from simple_ai_trading.binance_open_recovery import collect_opening_recovery
    from test_binance_open_recovery import _case

    def retain_opening(journal, requested):
        _, _, order, trades = _case("futures")
        order.update(
            orderId=987,
            clientOrderId=requested.open_client_order_id,
            time=2,
            updateTime=8,
            origQty="0.003",
            executedQty="0.003",
            cumQuote="150",
        )
        trades[0].update(
            orderId=987,
            id=700,
            marginAsset="USDT",
            time=5,
            qty="0.003",
            quoteQty="150",
            commission="0.01",
        )
        if history == "funding_during_opening":
            trades[0].update(time=4, qty="0.001", quoteQty="50", commission="0.004")
            trades.append(
                dict(
                    trades[0],
                    id=701,
                    time=6,
                    qty="0.002",
                    quoteQty="100",
                    commission="0.006",
                )
            )
        collect_opening_recovery(_Client(order, trades, product="futures"), journal)

    store, position, prior_id, prior_order, prior_trades = _stage(
        tmp_path,
        "futures",
        retain_opening=retain_opening,
        position_overrides={"qty": 0.003, "notional": 150},
    )
    prior_order.update(status="CANCELED", origQty="0.003")
    if history == "duplicate_order":
        prior_order["orderId"] = 789
    prior_trades[0].update(
        orderId=prior_order["orderId"],
        marginAsset="USDC" if history == "different_margin_asset" else "USDT",
        id=700 if history == "reused_opening_trade" else 0,
    )
    if history == "prior_missing_margin":
        del prior_trades[0]["marginAsset"]
    if history == "overlapping_orders":
        prior_order["updateTime"] = 40
    if history == "predates_opening":
        prior_order["time"] = 6
    if history != "retained_gap":
        collect_closing_recovery(
            _Client(prior_order, prior_trades, product="futures"),
            store,
            client_id=prior_id,
        )

    # Represent a previous locally recorded order without implying application
    # provenance for the positive fill.
    with closing(sqlite3.connect(store.opening_intents.path)) as connection, connection:
        connection.execute(
            "UPDATE close_intent SET state='RECORDED' WHERE client_id=?", (prior_id,)
        )
    zero_id = "sait-c-zero-reduction"
    first_remainder = replace(position, qty=0.001)
    store.record_open(first_remainder)
    scope = _scope("futures")
    prepare_close(
        store, first_remainder, client_id=zero_id, scope=scope, reduce_only=True
    )
    zero = dict(
        prior_order,
        orderId=456,
        clientOrderId=zero_id,
        time=24,
        updateTime=25,
        origQty="0.001",
        executedQty="0",
        cumQuote="0",
    )
    collect_closing_recovery(
        _Client(zero, [], product="futures"), store, client_id=zero_id
    )
    with closing(sqlite3.connect(store.opening_intents.path)) as connection, connection:
        connection.execute(
            "UPDATE close_intent SET state='RECORDED' WHERE client_id=?", (zero_id,)
        )
    selected_id = "sait-c-lot-second-reduction"
    requested = "0.0011" if history == "quantity_mismatch" else "0.001"
    # The last cancellation fills only part of the remainder.
    remainder = replace(first_remainder, qty=float(requested))
    store.record_open(remainder)
    prepare_close(
        store, remainder, client_id=selected_id, scope=scope, reduce_only=True
    )
    full_close = history == "funding_after_full_close"
    order = dict(
        prior_order,
        orderId=789,
        clientOrderId=selected_id,
        time=30,
        updateTime=39,
        origQty=requested,
        status="FILLED" if full_close else "CANCELED",
        executedQty="0.001" if full_close else "0.0005",
        cumQuote="55" if full_close else "27.5",
    )
    trades = [
        dict(
            prior_trades[0],
            orderId=789,
            marginAsset="USDT",
            id=0 if history == "duplicate_trade" else 2,
            time=35,
            qty=order["executedQty"],
            quoteQty=order["cumQuote"],
            realizedPnl="5" if full_close else "2.5",
        )
    ]
    collect_closing_recovery(
        _Client(order, trades, product="futures"), store, client_id=selected_id
    )
    if history == "unresolved_prior":
        with (
            closing(sqlite3.connect(store.opening_intents.path)) as connection,
            connection,
        ):
            connection.execute(
                "UPDATE close_intent SET state='UNKNOWN' WHERE client_id=?", (prior_id,)
            )
    if history == "later_order":
        with (
            closing(sqlite3.connect(store.opening_intents.path)) as connection,
            connection,
        ):
            connection.execute(
                "UPDATE close_intent SET state='RECORDED' WHERE client_id=?",
                (selected_id,),
            )
        later_id = "sait-c-lot-later-reduction"
        prepare_close(
            store, remainder, client_id=later_id, scope=scope, reduce_only=True
        )
        later = dict(zero, orderId=999, clientOrderId=later_id, time=45, updateTime=50)
        collect_closing_recovery(
            _Client(later, [], product="futures"), store, client_id=later_id
        )
    if history == "history_limit":
        with (
            closing(sqlite3.connect(store.opening_intents.path)) as connection,
            connection,
        ):
            connection.executemany(
                "INSERT INTO close_intent VALUES (?, ?, '{}', 'RECORDED')",
                ((f"sait-c-old-attempt-{number}", position.id) for number in range(65)),
            )
    return store, remainder, prior_id, zero_id, selected_id, prior_trades


@pytest.mark.parametrize(
    "history",
    (
        "complete",
        "retained_gap",
        "duplicate_order",
        "duplicate_trade",
        "reused_opening_trade",
        "quantity_mismatch",
        "overlapping_orders",
        "predates_opening",
        "different_margin_asset",
        "unresolved_prior",
        "later_order",
        "history_limit",
    ),
)
def test_futures_close_reports_exact_retained_lot_history(tmp_path, capsys, history):
    from simple_ai_trading import cli

    store, remainder, prior_id, zero_id, selected_id, prior_trades = (
        _stage_futures_lot_history(tmp_path, history)
    )
    scope = _scope("futures")
    before = store.opening_intents.path.read_bytes()
    args = [
        "recover-close",
        "--data-dir",
        str(store.root),
        "--client-order-id",
        selected_id,
        "--json",
    ]
    assert cli.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["application_recorded"] is False
    observation = report["terminal_observation"]
    assert observation["futures_opening_receipt"]["filled_quantity"] == "0.003"
    if history in {"complete", "later_order"}:
        exact_sources = {
            "schema_version": 1,
            "execution_scope_sha256": scope.digest(),
            "opening_recovery_sha256": observation["futures_opening_receipt"][
                "recovery_sha256"
            ],
            "closing_recovery_sha256s": [
                closing_recovery_sha256(store, scope=scope, client_id=identity)
                for identity in (prior_id, zero_id, selected_id)
            ],
        }
        expected_digest = sha256(
            json.dumps(exact_sources, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        assert observation["futures_lot_history"] == {
            "schema_version": 1,
            "selected_basis": "retained_terminal_receipts",
            "history_sha256": expected_digest,
            "prior_terminal_orders": 2,
            "prior_execution": {"numerator": "1", "denominator": "500"},
            "remaining_quantity": {"numerator": "1", "denominator": "2000"},
            "remaining_opening_quote": {"numerator": "25", "denominator": "1"},
            "remaining_opening_commissions": {
                "BTC": {"numerator": "1", "denominator": "600"},
            },
            "required_income_window": {"start_time_ms": 2, "end_time_ms": 39},
        }
    else:
        assert "futures_lot_history" not in observation
    assert store.opening_intents.path.read_bytes() == before
    assert store.load_snapshot() == ([remainder], [])
    if history == "complete":
        assert cli.main([arg for arg in args if arg != "--json"]) == 0
        assert (
            "required_income_window start_time_ms=2 end_time_ms=39"
            in capsys.readouterr().out
        )
        # Preserve the totals while changing the exact bytes of one prior receipt.
        prior_trades[0]["commission"] = "0.110"
        with (
            closing(sqlite3.connect(store.opening_intents.path)) as connection,
            connection,
        ):
            connection.execute(
                "UPDATE closing_recovery SET trades_json=? WHERE client_id=?",
                (json.dumps(prior_trades, sort_keys=True, allow_nan=False), prior_id),
            )
        assert cli.main(args) == 0
        changed = json.loads(capsys.readouterr().out)
        assert changed["recovery_sha256"] == report["recovery_sha256"]
        changed_history = changed["terminal_observation"]["futures_lot_history"]
        assert changed_history.pop("history_sha256") != expected_digest
        original_history = observation["futures_lot_history"].copy()
        del original_history["history_sha256"]
        assert changed_history == original_history


@pytest.mark.parametrize(
    ("case", "exit_code", "message"),
    [
        ("matched", 0, "matched"),
        ("funding", 0, "incomplete"),
        ("funding_during_opening", 0, "incomplete"),
        ("funding_after_full_close", 0, "incomplete"),
        ("version_two_funding", 0, "incomplete"),
        ("missing_prior_income", 0, "incomplete"),
        ("version_two", 0, "incomplete"),
        ("version_four", 0, "matched"),
        ("version_four_inclusive_rows", 0, "incomplete"),
        (
            "version_four_missing_window",
            2,
            "local income evidence has an invalid window",
        ),
        (
            "version_four_invalid_time",
            2,
            "local income evidence has an invalid window",
        ),
        (
            "version_four_reversed_window",
            2,
            "local income evidence has an invalid window",
        ),
        (
            "version_four_late_start",
            2,
            "local income evidence window does not cover the retained order history",
        ),
        (
            "version_four_early_end",
            2,
            "local income evidence window does not cover the retained order history",
        ),
        (
            "version_four_row_outside",
            2,
            "local income row is outside the supplied window",
        ),
        (
            "version_four_history_mismatch",
            2,
            "local income evidence does not bind retained USD-M lot history",
        ),
        (
            "wrong_history",
            2,
            "local income evidence does not bind retained USD-M lot history",
        ),
        (
            "retained_gap",
            2,
            "local income evidence does not bind retained USD-M lot history",
        ),
        (
            "prior_missing_margin",
            2,
            "income comparison requires a filled USD-M receipt with margin evidence",
        ),
        (
            "wrong_prior_income",
            2,
            "local income evidence conflicts with retained trade cash",
        ),
        ("repeated_transaction", 2, "local income evidence repeats a transaction"),
    ],
)
def test_income_comparison_binds_prior_usdm_reductions(
    tmp_path, capsys, case, exit_code, message
):
    from simple_ai_trading import cli

    store, remainder, _, _, client_id, _ = _stage_futures_lot_history(tmp_path, case)
    args = [
        "recover-close",
        "--data-dir",
        str(store.root),
        "--client-order-id",
        client_id,
        "--json",
    ]
    assert cli.main(args) == 0
    inspection = json.loads(capsys.readouterr().out)
    observation = inspection["terminal_observation"]
    history = observation.get("futures_lot_history")
    history_sha256 = (
        "0" * 64
        if case in {"wrong_history", "version_four_history_mismatch"} or history is None
        else history["history_sha256"]
    )

    def row(kind, asset, amount, transaction_id, trade_id, time):
        return {
            "symbol": remainder.symbol,
            "incomeType": kind,
            "asset": asset,
            "income": amount,
            "tranId": transaction_id,
            "tradeId": trade_id,
            "time": time,
        }

    selected_pnl = "5" if case == "funding_after_full_close" else "2.5"
    opening_income = (
        [
            row("COMMISSION", "BTC", "-0.004", 1, "700", 4),
            row("COMMISSION", "BTC", "-0.006", 2, "701", 6),
        ]
        if case == "funding_during_opening"
        else [row("COMMISSION", "BTC", "-0.01", 1, "700", 5)]
    )
    income = [
        *opening_income,
        row("COMMISSION", "USDT", "-0.11", 5, "2", 35),
        row("REALIZED_PNL", "USDT", selected_pnl, 6, "2", 35),
        row(
            "COMMISSION",
            "USDT",
            "-0.11",
            5 if case == "repeated_transaction" else 3,
            "0",
            15,
        ),
    ]
    if case != "missing_prior_income":
        amount = "2.5" if case == "wrong_prior_income" else "10"
        income.append(row("REALIZED_PNL", "USDT", amount, 4, "0", 15))
    funding_cases = []
    if case == "funding_after_full_close":
        funding_cases = [
            (38, "within_retained_window", "0"),
            (41, "after_selected_terminal_window", None),
        ]
    elif case == "funding_during_opening":
        funding_cases = [
            (3, "before_opening_completion", None),
            (4, "at_execution_boundary", None),
            (5, "within_opening_execution", "0.001"),
            (6, "at_execution_boundary", None),
            (7, "within_opening_execution", "0.003"),
            (8, "at_execution_boundary", None),
            (16, "within_retained_window", "0.001"),
        ]
    elif case == "version_four_inclusive_rows":
        funding_cases = [
            (2, "before_opening_completion", None),
            (39, "within_retained_window", "0.0005"),
        ]
    elif case == "version_four_row_outside":
        funding_cases = [(40, "after_selected_terminal_window", None)]
    elif case in {"funding", "version_two_funding"}:
        funding_cases = [
            (16, "within_retained_window", "0.001"),
            (7, "within_opening_execution", "0.003"),
            (8, "at_execution_boundary", None),
            (10, "within_retained_window", "0.003"),
            (15, "at_execution_boundary", None),
            (25, "within_retained_window", "0.001"),
            (35, "at_execution_boundary", None),
            (38, "within_retained_window", "0.0005"),
            (41, "after_selected_terminal_window", None),
        ]
    if funding_cases:
        start = len(income) + 1
        income.extend(
            row("FUNDING_FEE", "USDT", "-0.04", 20 + index, "", time)
            for index, (time, _, _) in enumerate(funding_cases)
        )
        if not case.startswith("version_four"):
            income.append(
                dict(row("FUNDING_FEE", "USDT", "0.05", 40, "", 10), symbol="ETHUSDT")
            )
    version_two = case.startswith("version_two")
    version_four = case.startswith("version_four")
    unknown_funding = len(funding_cases) + (not version_four) if funding_cases else 0
    document = {
        "schema_version": 2 if version_two else 4 if version_four else 3,
        "execution_scope_sha256": inspection["execution_scope_sha256"],
        "recovery_sha256": inspection["recovery_sha256"],
        "opening_recovery_sha256": observation["futures_opening_receipt"][
            "recovery_sha256"
        ],
        "history_sha256": history_sha256,
        "income": income,
    }
    if version_four and case != "version_four_missing_window":
        start_time_ms, end_time_ms = {
            "version_four_invalid_time": ("2", 39),
            "version_four_reversed_window": (40, 39),
            "version_four_late_start": (3, 39),
            "version_four_early_end": (2, 38),
        }.get(case, (2, 39))
        document["income_window"] = {
            "start_time_ms": start_time_ms,
            "end_time_ms": end_time_ms,
        }
    path = tmp_path / "income.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    before = store.opening_intents.path.read_bytes()
    assert cli.main([*args, "--income-evidence", str(path)]) == exit_code
    captured = capsys.readouterr()
    result = json.loads(captured.err if exit_code else captured.out)
    assert result["account_queried"] is result["order_submitted"] is False
    assert result["application_outcome"] == "not_requested"
    if exit_code:
        assert result["message"] == message
        assert "income_reconciliation" not in result
    else:
        comparison = result["income_reconciliation"]
        assert comparison["status"] == message
        if version_four:
            assert comparison["supplied_income_window"] == document["income_window"]
        else:
            assert "supplied_income_window" not in comparison
        assert comparison["matched_rows"] == 2
        assert comparison["matched_amounts"] == {
            "USDT": {"COMMISSION": "-0.11", "REALIZED_PNL": selected_pnl}
        }
        assert comparison["opening_commissions"]["matched_by_asset"] == {"BTC": "-0.01"}
        if version_two:
            assert "prior_closing_income" not in comparison
            assert "funding_timing" not in comparison
            assert comparison["unattributed_rows"] == 2 + unknown_funding
        else:
            prior_amounts = {"COMMISSION": "-0.11"}
            if case != "missing_prior_income":
                prior_amounts["REALIZED_PNL"] = "10"
            assert comparison["prior_closing_income"] == {
                "history_sha256": history_sha256,
                "matched_rows": len(prior_amounts),
                "missing_nonzero_rows": 2 - len(prior_amounts),
                "matched_amounts": {"USDT": prior_amounts},
            }
            assert comparison["unattributed_rows"] == unknown_funding
            if funding_cases:
                assert comparison["funding_timing"] == [
                    {
                        "income_row": start + index,
                        "time_ms": time,
                        "asset": "USDT",
                        "amount": "-0.04",
                        "timing": timing,
                        "local_remaining_quantity": quantity,
                    }
                    for index, (time, timing, quantity) in enumerate(funding_cases)
                ]
                assert {
                    "reason": "missing_trade_id",
                    "income_type": "FUNDING_FEE",
                    "asset": "USDT",
                    "row_count": len(funding_cases),
                    "amount": {
                        "funding_after_full_close": "-0.08",
                        "funding_during_opening": "-0.28",
                        "funding": "-0.36",
                        "version_four_inclusive_rows": "-0.08",
                    }[case],
                } in comparison["unattributed_groups"]
            else:
                assert "funding_timing" not in comparison
            if case in {"matched", "version_four"}:
                plain_args = [arg for arg in args if arg != "--json"]
                assert cli.main([*plain_args, "--income-evidence", str(path)]) == 0
                plain = capsys.readouterr().out
                assert "prior_closing_income matched=2 missing=0" in plain
                assert (
                    "supplied_income_window start_time_ms=2 end_time_ms=39" in plain
                ) is version_four
    assert store.opening_intents.path.read_bytes() == before
    assert store.load_snapshot() == ([remainder], [])


def test_partial_futures_allocation_preserves_exact_ratios_and_commission_assets(
    tmp_path,
):
    from simple_ai_trading.binance_close_application_cli import _terminal_observation
    from simple_ai_trading.binance_open_recovery import FuturesOpeningReceipt

    store, position, client_id, order, trades = _stage(tmp_path, "futures")
    trades[0]["marginAsset"] = "USDT"
    closing_evidence = collect_closing_recovery(
        _Client(order, trades, product="futures"), store, client_id=client_id
    )
    opening = FuturesOpeningReceipt(
        position.open_client_order_id,
        position.open_exchange_order_id,
        "1" * 64,
        "2" * 64,
        "0.003",
        "151",
        "USDT",
        side="LONG",
        commissions=(("USDT", "0.1"), ("BNB", "-0.03")),
    )
    observation = _terminal_observation(
        closing_evidence, futures_opening_receipt=opening, symbol="BTCUSD"
    )
    assert observation["futures_opening_allocation"] == {
        "schema_version": 1,
        "proportion": {"numerator": "2", "denominator": "3"},
        "quote_quantity": {"numerator": "302", "denominator": "3"},
        "commissions": {
            "USDT": {"numerator": "1", "denominator": "15"},
            "BNB": {"numerator": "-1", "denominator": "50"},
        },
    }
    assert "commissions" not in observation["futures_opening_receipt"]
    assert observation["commissions"] == {"USDT": "0.11"}
    assert "futures_cash_before_funding" not in observation
    cash = _terminal_observation(
        closing_evidence,
        futures_opening_receipt=replace(opening, quote_quantity="150"),
        symbol="BTCUSDT",
    )["futures_cash_before_funding"]
    assert cash["amounts_by_asset"] == {
        "USDT": {"numerator": "2947", "denominator": "300"},
        "BNB": {"numerator": "1", "denominator": "50"},
    }
    unknown_side = _terminal_observation(
        closing_evidence,
        futures_opening_receipt=replace(opening, side=None),
        symbol="BTCUSDT",
    )
    assert "realized_pnl_comparison" not in unknown_side["futures_opening_allocation"]
    assert "futures_cash_before_funding" not in unknown_side


@pytest.mark.parametrize(
    "product,side", [("spot", "LONG"), ("futures", "LONG"), ("futures", "SHORT")]
)
def test_exact_closing_evidence_is_retained_once_without_rearm(tmp_path, product, side):
    store, position, client_id, order, trades = _stage(tmp_path, product, side)
    client = _Client(order, trades, product=product)
    result = collect_closing_recovery(client, store, client_id=client_id)
    assert client.calls == [
        ("order", "BTCUSDT", client_id),
        ("trades", "BTCUSDT", "123"),
    ]
    assert result.execution.order.order_id == "123" != position.open_exchange_order_id
    assert result.execution.executed_quantity == "0.002"
    assert result.execution.quote_quantity == "110"
    assert result.execution.commissions == (("USDT", "0.11"),)
    assert result.futures_realized_pnl == (
        None if product == "spot" else "10" if side == "LONG" else "-10"
    )
    assert (
        collect_closing_recovery(client, PositionsStore(tmp_path), client_id=client_id)
        == result
    )
    assert len(client.calls) == 2
    assert store.load_snapshot() == ([position], [])
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"
    with sqlite3.connect(store.opening_intents.path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM closing_recovery"
        ).fetchone() == (1,)


def test_partial_terminal_uses_original_intent_not_remaining_inventory(tmp_path):
    store, position, client_id, order, trades = _stage(tmp_path)
    first = replace(
        _close_to_trade(position, 55000, "partial", clock=lambda: 1),
        qty=0.001,
        close_client_order_id=client_id,
        close_exchange_order_id="123",
        exchange_status="PARTIALLY_FILLED",
    )
    store.record_close_result(position, first)
    order.update(status="CANCELED", executedQty="0.0015", cummulativeQuoteQty="82.5")
    trades[0].update(
        qty="0.001", quoteQty="55", commission="0.000001", commissionAsset="BTC"
    )
    trades.append(
        dict(
            trades[0],
            id=1,
            qty="0.0005",
            quoteQty="27.5",
            commission="-0.01",
            commissionAsset="USDT",
        )
    )
    before = store.load_snapshot()
    result = collect_closing_recovery(
        _Client(order, trades), store, client_id=client_id
    )
    assert result.execution.executed_quantity == "0.0015"
    assert result.execution.order.original_quantity == "0.002"
    assert result.execution.commissions == (("BTC", "0.000001"), ("USDT", "-0.01"))
    assert store.load_snapshot() == before  # No double application of the first .001.
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


@pytest.mark.parametrize(
    "status", ["CANCELED", "EXPIRED", "EXPIRED_IN_MATCH", "REJECTED"]
)
@pytest.mark.parametrize("product", ["spot", "futures"])
def test_zero_terminal_requires_no_trade_query_but_never_rearms(
    tmp_path, status, product
):
    store, position, client_id, order, _ = _stage(tmp_path, product)
    order.update(status=status, executedQty="0")
    order["cummulativeQuoteQty" if product == "spot" else "cumQuote"] = "0"
    client = _Client(order, [], product=product)
    result = collect_closing_recovery(client, store, client_id=client_id)
    assert result.execution.executed_quantity == "0" and result.execution.fills == ()
    assert result.futures_realized_pnl == (None if product == "spot" else "0")
    assert len(client.calls) == 1 and store.load_open() == [position]
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


@pytest.mark.parametrize(
    "change",
    [
        {"status": "NEW"},
        {"status": "PARTIALLY_FILLED"},
        {"clientOrderId": "foreign"},
        {"origClientOrderId": "foreign"},
        {"symbol": "ETHUSDT"},
        {"side": "BUY"},
        {"type": "LIMIT"},
        {"origQty": "0.003"},
        {"executedQty": "0.001"},
        {"executedQty": "NaN"},
        {"executedQty": True},
        {"orderId": True},
        {"orderId": "123 "},
        {"updateTime": 9},
        {"time": 0},
    ],
)
def test_invalid_terminal_order_stops_before_trade_access(tmp_path, change):
    store, position, client_id, order, trades = _stage(tmp_path)
    order.update(change)
    client = _Client(order, trades)
    with pytest.raises(OpenIntentError):
        collect_closing_recovery(client, store, client_id=client_id)
    assert len(client.calls) == 1 and store.load_snapshot() == ([position], [])


@pytest.mark.parametrize(
    "change",
    [
        {"isBuyer": True},
        {"isMaker": True},
        {"id": True},
        {"orderId": 987},
        {"qty": "0.001"},
        {"quoteQty": "109"},
        {"commission": "NaN"},
        {"commissionAsset": ""},
        {"price": "0"},
        {"time": 21},
    ],
)
def test_invalid_trade_evidence_never_creates_a_recovery_record(tmp_path, change):
    store, _, client_id, order, trades = _stage(tmp_path)
    trades[0].update(change)
    with pytest.raises(OpenIntentError):
        collect_closing_recovery(_Client(order, trades), store, client_id=client_id)
    with sqlite3.connect(store.opening_intents.path) as connection:
        assert not connection.execute("PRAGMA table_info(closing_recovery)").fetchall()
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


@pytest.mark.parametrize(
    "target,change",
    [
        ("order", {"reduceOnly": False}),
        ("order", {"reduceOnly": "true"}),
        ("order", {"positionSide": "LONG"}),
        ("trade", {"buyer": True}),
        ("trade", {"positionSide": "SHORT"}),
        ("trade", {"realizedPnl": "NaN"}),
        ("trade", {"realizedPnl": 10}),
    ],
)
def test_futures_closing_semantics_cannot_be_inferred(tmp_path, target, change):
    store, _, client_id, order, trades = _stage(tmp_path, "futures")
    (order if target == "order" else trades[0]).update(change)
    with pytest.raises(OpenIntentError):
        collect_closing_recovery(
            _Client(order, trades, product="futures"), store, client_id=client_id
        )


@pytest.mark.parametrize("kind", ["empty", "duplicate", "over_budget", "not_list"])
def test_fill_page_is_exact_bounded_and_complete(tmp_path, kind):
    store, _, client_id, order, trades = _stage(tmp_path)
    variants = {
        "empty": [],
        "duplicate": trades * 2,
        "over_budget": trades * 1001,
        "not_list": {},
    }
    with pytest.raises(OpenIntentError):
        collect_closing_recovery(
            _Client(order, variants[kind]), store, client_id=client_id
        )


@pytest.mark.parametrize("product", ["spot", "futures"])
def test_unvalidated_extra_fields_are_excluded_from_retention(tmp_path, product):
    store, _, client_id, order, trades = _stage(tmp_path, product)
    order["irrelevant"] = "unvalidated-extra-marker"
    trades[0]["irrelevant"] = "unvalidated-extra-marker"
    if product == "spot":
        order["reduceOnly"] = "unvalidated-extra-marker"
        trades[0]["realizedPnl"] = "unvalidated-extra-marker"
        trades[0]["marginAsset"] = "unvalidated-extra-marker"
    else:
        order["cummulativeQuoteQty"] = "unvalidated-extra-marker"
        trades[0]["isBuyer"] = "unvalidated-extra-marker"
    collect_closing_recovery(
        _Client(order, trades, product=product), store, client_id=client_id
    )
    with sqlite3.connect(store.opening_intents.path) as connection:
        row = connection.execute(
            "SELECT order_json, trades_json, evidence_json FROM closing_recovery"
        ).fetchone()
    assert all("unvalidated-extra-marker" not in value for value in row)


def test_futures_margin_asset_survives_retention_and_cached_read(tmp_path):
    store, _, client_id, order, trades = _stage(tmp_path, "futures")
    trades[0]["marginAsset"] = "USDT"
    client = _Client(order, trades, product="futures")

    result = collect_closing_recovery(client, store, client_id=client_id)
    assert result.execution.futures_margin_asset == "USDT"
    assert collect_closing_recovery(client, store, client_id=client_id) == result
    assert len(client.calls) == 2
    with closing(sqlite3.connect(store.opening_intents.path)) as conn, conn:
        retained = json.loads(
            conn.execute("SELECT trades_json FROM closing_recovery").fetchone()[0]
        )
        assert retained[0]["marginAsset"] == "USDT"
        retained[0]["marginAsset"] = "USDC"
        conn.execute(
            "UPDATE closing_recovery SET trades_json=?", (json.dumps(retained),)
        )
    with pytest.raises(
        OpenIntentError, match="retained terminal closing evidence changed"
    ):
        closing_recovery_sha256(store, scope=_scope("futures"), client_id=client_id)


@pytest.mark.parametrize("asset", [None, "usdt", "USDC"])
def test_futures_malformed_or_conflicting_margin_assets_never_retain(tmp_path, asset):
    store, _, client_id, order, trades = _stage(tmp_path, "futures")
    trades[0].update(qty="0.001", quoteQty="55", marginAsset="USDT", realizedPnl="5")
    trades.append(dict(trades[0], id=1, marginAsset=asset))
    with pytest.raises(OpenIntentError, match="margin asset"):
        collect_closing_recovery(
            _Client(order, trades, product="futures"), store, client_id=client_id
        )
    with closing(sqlite3.connect(store.opening_intents.path)) as conn:
        assert conn.execute("PRAGMA table_info(closing_recovery)").fetchall() == []


def test_partial_margin_asset_coverage_does_not_infer_the_order_asset(tmp_path):
    store, _, client_id, order, trades = _stage(tmp_path, "futures")
    trades[0].update(qty="0.001", quoteQty="55", realizedPnl="5")
    trades.append(dict(trades[0], id=1, marginAsset="USDT"))
    client = _Client(order, trades, product="futures")
    evidence = collect_closing_recovery(client, store, client_id=client_id)
    assert evidence.execution.futures_margin_asset is None
    assert evidence.futures_realized_pnl == "10"
    assert collect_closing_recovery(client, store, client_id=client_id) == evidence
    assert len(client.calls) == 2


def test_legacy_futures_recovery_receipt_keeps_exact_digest(tmp_path):
    store, _, client_id, order, trades = _stage(tmp_path, "futures")
    collect_closing_recovery(
        _Client(order, trades, product="futures"), store, client_id=client_id
    )
    assert (
        closing_recovery_sha256(store, scope=_scope("futures"), client_id=client_id)
        == "e90f448726915dd9f9525f5f5ea182c8c539aaa37c26c8051436f3cfe892eb2b"
    )


@pytest.mark.parametrize(
    "column", ["request_json", "order_json", "trades_json", "evidence_json"]
)
def test_corrupt_cached_evidence_is_not_overwritten_or_refetched(tmp_path, column):
    store, _, client_id, order, trades = _stage(tmp_path)
    client = _Client(order, trades)
    collect_closing_recovery(client, store, client_id=client_id)
    with sqlite3.connect(store.opening_intents.path) as connection:
        connection.execute(f"UPDATE closing_recovery SET {column}='null'")
    with pytest.raises(OpenIntentError):
        collect_closing_recovery(client, store, client_id=client_id)
    assert len(client.calls) == 2


def test_absent_pending_and_foreign_identity_do_not_query_or_create(tmp_path):
    store = PositionsStore(tmp_path)
    client = _Client({}, [])
    assert collect_closing_recovery(client, store, client_id="sait-c-none") is None
    assert not store.opening_intents.path.exists()
    store, _, client_id, _, _ = _stage(tmp_path)
    assert collect_closing_recovery(client, store, client_id="sait-c-missing") is None
    with pytest.raises(OpenIntentError):
        collect_closing_recovery(client, store, client_id="sait-o-wrong")
    with sqlite3.connect(store.opening_intents.path) as connection:
        connection.execute("UPDATE close_intent SET state='RECORDED'")
    assert collect_closing_recovery(client, store, client_id=client_id) is None
    assert client.calls == []


def test_wrong_scope_or_malformed_intent_rejects_before_network(tmp_path):
    store, _, client_id, order, trades = _stage(tmp_path)
    client = _Client(order, trades, scope=_scope(key="different-offline-placeholder"))
    with pytest.raises(OpenIntentError, match="scope"):
        collect_closing_recovery(client, store, client_id=client_id)
    client.scope = None
    with sqlite3.connect(store.opening_intents.path) as connection:
        connection.execute("UPDATE close_intent SET request_json='{}'")
    with pytest.raises(OpenIntentError):
        collect_closing_recovery(client, store, client_id=client_id)
    assert client.calls == []


def test_obligation_change_during_query_is_not_committed(tmp_path):
    store, _, client_id, order, trades = _stage(tmp_path)

    def change():
        with sqlite3.connect(store.opening_intents.path) as connection:
            connection.execute("UPDATE close_intent SET state='RECORDED'")

    client = _Client(order, trades, callback=change)
    with pytest.raises(OpenIntentError, match="changed while"):
        collect_closing_recovery(client, store, client_id=client_id)
    with sqlite3.connect(store.opening_intents.path) as connection:
        assert not connection.execute("PRAGMA table_info(closing_recovery)").fetchall()


def test_failed_commit_preserves_unknown(tmp_path, monkeypatch):
    store, _, client_id, order, trades = _stage(tmp_path)
    original = BinanceOpenIntentJournal._connect

    def fail(self, **kwargs):
        if kwargs.get("write"):
            raise sqlite3.OperationalError("injected persistence failure")
        return original(self, **kwargs)

    monkeypatch.setattr(BinanceOpenIntentJournal, "_connect", fail)
    with pytest.raises(OpenIntentError):
        collect_closing_recovery(_Client(order, trades), store, client_id=client_id)
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


def test_transport_failure_preserves_unknown(tmp_path):
    store, _, client_id, order, trades = _stage(tmp_path)

    def fail():
        raise BinanceAPIError("injected timeout")

    with pytest.raises(BinanceAPIError):
        collect_closing_recovery(
            _Client(order, trades, callback=fail), store, client_id=client_id
        )
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


@pytest.mark.parametrize("conflict", [False, True])
def test_concurrent_terminal_observations_never_overwrite(tmp_path, conflict):
    store, _, client_id, order, trades = _stage(tmp_path)
    barrier = Barrier(2)

    def attempt(index):
        own_trades = [
            dict(trades[0], commission="0.12" if conflict and index else "0.11")
        ]
        try:
            return collect_closing_recovery(
                _Client(order, own_trades, callback=barrier.wait),
                store,
                client_id=client_id,
            )
        except OpenIntentError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, range(2)))
    assert sum(value is not None for value in results) == (1 if conflict else 2)
    with sqlite3.connect(store.opening_intents.path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM closing_recovery"
        ).fetchone() == (1,)
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


def test_closing_argument_never_weakens_default_opening_semantics(tmp_path):
    _, position, client_id, order, trades = _stage(tmp_path, "futures")
    with pytest.raises(OpenIntentError):
        validate_terminal_fills(position, _scope("futures"), order, trades)
    for invalid in ("", "foreign", "sait-c-" + "x" * 30, True):
        with pytest.raises(OpenIntentError):
            validate_terminal_fills(
                position, _scope("futures"), order, trades, closing_client_id=invalid
            )
    assert (
        validate_terminal_fills(
            position, _scope("futures"), order, trades, closing_client_id=client_id
        ).executed_quantity
        == "0.002"
    )


def test_terminal_retention_survives_actual_child_exit(tmp_path):
    store, _, client_id, order, trades = _stage(tmp_path)
    script = """
import json, os, sys
from simple_ai_trading.binance_close_recovery import collect_closing_recovery
from simple_ai_trading.binance_execution_scope import BinanceExecutionScope, BINANCE_SPOT_TESTNET
from simple_ai_trading.positions import PositionsStore
class Client:
    def execution_scope(self):
        return BinanceExecutionScope.from_api_key(BINANCE_SPOT_TESTNET, 'spot', 'offline-placeholder')
    def get_order(self, *args, **kwargs): return json.loads(sys.argv[3])
    def get_order_trades(self, *args, **kwargs): return json.loads(sys.argv[4])
collect_closing_recovery(Client(), PositionsStore(sys.argv[1]), client_id=sys.argv[2])
os._exit(74)
"""
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(tmp_path),
            client_id,
            json.dumps(order),
            json.dumps(trades),
        ],
        timeout=20,
        check=False,
    )
    assert child.returncode == 74
    client = _Client({}, [])
    result = collect_closing_recovery(
        client, PositionsStore(tmp_path), client_id=client_id
    )
    assert result.execution.executed_quantity == "0.002" and client.calls == []
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"


@pytest.mark.parametrize(
    "client_id",
    [True, "sait-c-", "sait-c-invalid!", "sait-c-a b", "sait-c-" + "a" * 30],
)
def test_invalid_closing_identity_is_shared_pre_io_boundary(tmp_path, client_id):
    store, position, _, order, trades = _stage(tmp_path)
    client = _Client(order, trades)
    with pytest.raises(OpenIntentError, match="client ID"):
        collect_closing_recovery(client, store, client_id=client_id)
    with pytest.raises(OpenIntentError, match="client ID"):
        prepare_close(
            store, position, client_id=client_id, scope=_scope(), reduce_only=True
        )
    assert client.calls == []


@pytest.mark.parametrize(
    "corruption", ["schema", "duplicate", "request_identity", "state"]
)
def test_corrupt_obligation_rejects_before_transport(tmp_path, corruption):
    store, _, client_id, order, trades = _stage(tmp_path)
    with sqlite3.connect(store.opening_intents.path) as connection:
        if corruption == "schema":
            connection.execute("ALTER TABLE close_intent ADD COLUMN extra TEXT")
        elif corruption == "request_identity":
            connection.execute("UPDATE close_intent SET position_id='foreign'")
        else:
            connection.execute("ALTER TABLE close_intent RENAME TO prior_close_intent")
            connection.execute(
                "CREATE TABLE close_intent AS SELECT * FROM prior_close_intent"
            )
            if corruption == "duplicate":
                connection.execute(
                    "INSERT INTO close_intent SELECT * FROM prior_close_intent"
                )
            else:
                connection.execute("UPDATE close_intent SET state='other'")
    client = _Client(order, trades)
    with pytest.raises(OpenIntentError):
        collect_closing_recovery(client, store, client_id=client_id)
    assert client.calls == []


@pytest.mark.parametrize("corruption", ["schema", "duplicate"])
def test_ambiguous_cached_storage_never_refetches(tmp_path, corruption):
    store, _, client_id, order, trades = _stage(tmp_path)
    client = _Client(order, trades)
    collect_closing_recovery(client, store, client_id=client_id)
    with sqlite3.connect(store.opening_intents.path) as connection:
        if corruption == "schema":
            connection.execute("ALTER TABLE closing_recovery ADD COLUMN extra TEXT")
        else:
            connection.execute(
                "ALTER TABLE closing_recovery RENAME TO prior_closing_recovery"
            )
            connection.execute(
                "CREATE TABLE closing_recovery AS SELECT * FROM prior_closing_recovery"
            )
            connection.execute(
                "INSERT INTO closing_recovery SELECT * FROM prior_closing_recovery"
            )
    with pytest.raises(OpenIntentError):
        collect_closing_recovery(client, store, client_id=client_id)
    assert len(client.calls) == 2


def test_futures_realized_pnl_is_exact_signed_sum_not_local_account_pnl(tmp_path):
    store, _, client_id, order, trades = _stage(tmp_path, "futures")
    trades[0].update(
        qty="0.001", quoteQty="55", realizedPnl="0.123456789012345678901234567891"
    )
    trades.append(
        dict(trades[0], id=1, realizedPnl="-0.123456789012345678901234567890")
    )
    result = collect_closing_recovery(
        _Client(order, trades, product="futures"), store, client_id=client_id
    )
    assert result.futures_realized_pnl == "0.000000000000000000000000000001"
