"""Command integration with real enrolled storage and an offline venue ledger."""

import argparse
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, replace
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import sqlite3

import pytest

from simple_ai_trading import cli
from simple_ai_trading.api import BinanceAPIError
from simple_ai_trading.binance_execution_scope import (
    BINANCE_SPOT_TESTNET,
    BinanceExecutionScope,
)
from simple_ai_trading.binance_runtime_control import BinanceRuntimeControl
from simple_ai_trading.binance_spot_commissions import (
    SpotCommissionComponent,
    SpotCommissionDiscount,
    SpotCommissionSchedule,
)
from simple_ai_trading.binance_spot_roundtrip_cli import (
    LEASE_ENV,
    _sale_amount,
    _quote_amount,
    run_spot_roundtrip,
)
from simple_ai_trading.binance_spot_roundtrip_intents import SpotRoundtripJournal
from simple_ai_trading.positions import PositionsStore
from simple_ai_trading.types import RuntimeConfig
from test_binance_recovery_reads import native_reads as native_reads


SCOPE = BinanceExecutionScope.from_api_key(
    BINANCE_SPOT_TESTNET, "spot", "offline-command-key"
)
ZERO = SpotCommissionComponent(*(Fraction(0) for _ in range(4)))
SCHEDULE = SpotCommissionSchedule(
    "BTCUSDC",
    SpotCommissionComponent(Fraction(0), Fraction(1, 1000), Fraction(0), Fraction(0)),
    ZERO,
    ZERO,
    SpotCommissionDiscount(False, False, None, None),
)
INFO = {
    "symbol": "BTCUSDC",
    "status": "TRADING",
    "baseAsset": "BTC",
    "quoteAsset": "USDC",
    "orderTypes": ["MARKET"],
    "quoteOrderQtyMarketAllowed": True,
    "quoteAssetPrecision": 8,
    "filters": [
        {
            "filterType": "LOT_SIZE",
            "minQty": "0.001",
            "maxQty": "100",
            "stepSize": "0.001",
        }
    ],
}


class Venue:
    def __init__(self):
        self.base, self.quote = Decimal("10"), Decimal("10000")
        self.orders, self.clients = {}, []
        self.writes, self.reads = [], []
        self.raise_leg, self.failure, self.partial, self.missing_fee = (
            None,
            None,
            False,
            False,
        )
        self.metadata_hook, self.metadata_reads = None, 0
        self.info, self.schedule = deepcopy(INFO), SCHEDULE

    def client(self, runtime):
        venue = self

        class Session:
            closed = False

            def close(self):
                self.closed = True

        class Client:
            session = Session()

            def execution_scope(self):
                return SCOPE

            def ensure_symbol(self, symbol):
                assert symbol == "BTCUSDC"
                venue.metadata_reads += 1
                if venue.metadata_hook:
                    venue.metadata_hook()
                return deepcopy(venue.info)

            def get_account(self, *, expected_scope):
                assert expected_scope == SCOPE
                venue.reads.append("account")
                return {
                    "canTrade": True,
                    "balances": [
                        {
                            "asset": "BTC",
                            "free": format(venue.base, "f"),
                            "locked": "0",
                        },
                        {
                            "asset": "USDC",
                            "free": format(venue.quote, "f"),
                            "locked": "0",
                        },
                    ],
                }

            def get_spot_commission_schedule(self, symbol, *, expected_scope):
                assert (symbol, expected_scope) == ("BTCUSDC", SCOPE)
                venue.reads.append("commission")
                return venue.schedule

            def place_spot_quote_buy(
                self,
                symbol,
                quote_quantity,
                *,
                dry_run,
                client_order_id,
                expected_scope,
                before_dispatch,
            ):
                assert (symbol, dry_run, expected_scope) == ("BTCUSDC", False, SCOPE)
                before_dispatch()
                return venue.fill("BUY", quote_quantity, client_order_id)

            def place_order(
                self,
                symbol,
                side,
                quantity,
                *,
                dry_run,
                client_order_id,
                expected_scope,
                before_dispatch,
            ):
                assert (symbol, side, dry_run, expected_scope) == (
                    "BTCUSDC",
                    "SELL",
                    False,
                    SCOPE,
                )
                before_dispatch()
                return venue.fill(side, f"{quantity:.8f}", client_order_id)

            def get_order(
                self,
                symbol,
                *,
                orig_client_order_id,
                expected_scope,
                expected_order_binding,
            ):
                assert (symbol, expected_scope) == ("BTCUSDC", SCOPE)
                venue.reads.append("order")
                result = deepcopy(venue.orders[orig_client_order_id])
                expected_order_binding.validate(result)
                result.pop("fills")
                stamp = result.pop("transactTime")
                result.update(time=stamp, updateTime=stamp)
                return result

            def get_order_trades(self, symbol, *, order_id, expected_scope):
                assert (symbol, expected_scope) == ("BTCUSDC", SCOPE)
                venue.reads.append("trades")
                order = next(
                    row for row in venue.orders.values() if row["orderId"] == order_id
                )
                return [
                    {
                        **row,
                        "id": row["tradeId"],
                        "symbol": symbol,
                        "orderId": order_id,
                        "isBuyer": order["side"] == "BUY",
                    }
                    for row in order["fills"]
                ]

        client = Client()
        venue.clients.append(client)
        return client

    def fill(self, side, amount, client_id):
        assert client_id not in self.orders, "a native write must never retry its ID"
        with localcontext() as context:
            context.prec = 128
            principal = Decimal(amount)
            quantity = principal / 100 if side == "BUY" else principal
            executed = quantity / 2 if self.partial else quantity
            cash = executed * 100
            rate = self.schedule.equivalent_rate(
                side=side, role="taker", apply_discount=False
            ).total
            received = executed if side == "BUY" else cash
            fee = received * rate.numerator / rate.denominator
            if side == "BUY":
                self.quote -= cash
                self.base += executed - fee
            else:
                self.base -= executed
                self.quote += cash - fee
        native_id = len(self.orders) + 1
        fill = {
            "tradeId": native_id,
            "qty": str(executed),
            "price": "100",
            "quoteQty": str(cash),
            "commission": format(fee, "f"),
            "commissionAsset": "BTC" if side == "BUY" else "USDC",
        }
        if self.missing_fee:
            fill.pop("commission")
        result = {
            "symbol": "BTCUSDC",
            "side": side,
            "type": "MARKET",
            "status": "PARTIALLY_FILLED" if self.partial else "FILLED",
            "orderId": native_id,
            "transactTime": 1_700_000_000_000 + native_id,
            "clientOrderId": client_id,
            "origQty": str(quantity),
            "executedQty": str(executed),
            "cummulativeQuoteQty": str(cash),
            "fills": [fill],
            **({"origQuoteOrderQty": amount} if side == "BUY" else {}),
        }
        self.orders[client_id] = deepcopy(result)
        self.writes.append((side, amount, client_id))
        if self.raise_leg == len(self.writes):
            raise self.failure or BinanceAPIError("provider-text-must-not-be-printed")
        return result


@pytest.fixture
def context(tmp_path, enrolled_binance_runtime):
    authority = enrolled_binance_runtime(
        PositionsStore(tmp_path), SCOPE, opening_policy_quote="USDC"
    )
    runtime = RuntimeConfig(
        market_type="spot",
        testnet=True,
        api_key="offline-command-key",
        api_secret="offline-command-secret",
    )
    venue = Venue()
    return tmp_path, authority.control, authority.lease_id, runtime, venue


def command(context, action="execute", **options):
    root, _, _, runtime, venue = context
    values = dict(
        action=action,
        data_dir=root,
        yes=True,
        mode="auto",
        quantity=None,
        quote_budget=None,
        operation_id="a" * 29,
    )
    if action == "execute":
        values["quote_budget"] = "100"
    values.update(options)
    return run_spot_roundtrip(
        argparse.Namespace(**values), runtime=runtime, client_factory=venue.client
    )


@pytest.mark.parametrize("mode", ["buy-sell", "sell-buy"])
def test_both_directions_use_exact_principals_preserve_foreign_inventory_and_close_session(
    context, mode
):
    _, control, lease, _, venue = context
    kwargs = {} if mode == "buy-sell" else {"quote_budget": None, "quantity": "1"}
    code, payload = command(context, **kwargs)
    assert code == 0 and payload["phase"] == "COMPLETE"
    assert (
        payload["flat_exposure_qualified"] is False
        and payload["profit_qualified"] is False
    )
    assert payload["mode"] == mode
    assert payload["net_asset_movements"] == (
        {"BTC": "0", "USDC": "-1999/10000"}
        if mode == "buy-sell"
        else {"BTC": "-1999/1000000", "USDC": "0"}
    )
    if mode == "buy-sell":
        assert payload["matched_cash_settlement"] == {
            "quote_asset": "USDC",
            "amount": "-1999/10000",
            "opened_at_ms": 1_700_000_000_001,
            "closed_at_ms": 1_700_000_000_002,
        }
        assert venue.base == 10 and venue.writes[1][1] == "0.99900000"
    else:
        assert "residual nonquote" in payload["cash_settlement_status"]
        assert payload["matched_cash_settlement"] is None
        assert venue.writes[1][1] == "99.9" and venue.quote == 10000
    assert all(client.session.closed for client in venue.clients)
    snapshot = control.snapshot()
    assert snapshot.state == "running" and snapshot.lease_id == lease
    assert lease not in json.dumps(payload)


@pytest.mark.parametrize("lost_leg", [1, 2])
def test_original_paired_losses_reach_signed_policy_once_after_recovery(
    context, lost_leg, monkeypatch
):
    from simple_ai_trading.autonomous import AutonomousConfig, _loss_budget_guard
    from simple_ai_trading.binance_open_intents import OpenIntentError
    from simple_ai_trading.binance_owned_execution import submit_durable_open
    from simple_ai_trading.binance_runtime_control import RuntimeLeaseInterlock
    from simple_ai_trading.types import StrategyConfig
    from test_binance_opening_capital_admission import NativeClient, requested

    root, control, lease, _, venue = context
    venue.raise_leg = lost_leg
    assert command(context)[0] == 2
    assert command(context, "recover")[0] == 0
    assert command(context, "continue")[0] == 0
    assert command(context, "complete")[0] == 0
    assert command(context, operation_id="b" * 29)[0] == 0
    code, _ = command(context, operation_id="c" * 29)
    assert code == 2 and len(venue.writes) == 4
    store = PositionsStore(root)
    ordinary = NativeClient()
    monkeypatch.setattr(ordinary, "execution_scope", lambda: SCOPE)
    with pytest.raises(OpenIntentError, match="loss-streak-lockout:2"):
        submit_durable_open(
            ordinary,
            requested(),
            store,
            interlock=RuntimeLeaseInterlock(control, lease),
        )
    assert ordinary.orders == []
    assert store.opening_intents.pending_position(scope=SCOPE) is None
    assert store.load_snapshot(strict=True) == ([], [])
    for now, expected_daily in (
        (1_700_000_000_005, 0.0003998),
        (1_700_000_000_005 + 86_400_000, 0),
    ):
        guard = _loss_budget_guard(
            store,
            100,
            StrategyConfig(),
            AutonomousConfig(dry_run=False),
            now_ms_value=now,
            mark_symbol="BTCUSDC",
            mark_market_type="spot",
        )
        assert guard.reason == "loss-streak-lockout:2"
        assert guard.daily_loss == pytest.approx(expected_daily)
        assert guard.session_loss == pytest.approx(0.0003998)
        assert guard.realized_peak_drawdown == pytest.approx(0.0003998)


def test_unvalued_paired_inventory_blocks_signed_opening_and_preserves_owned_management(
    context,
):
    from simple_ai_trading.autonomous import (
        AutonomousConfig,
        _capital_blocks_owned_management,
        _loss_budget_guard,
    )
    from simple_ai_trading.types import StrategyConfig
    from test_spot_roundtrip_intents import position

    root, _, _, _, venue = context
    assert command(context, quantity="1", quote_budget=None)[0] == 0
    assert command(context, operation_id="b" * 29)[0] == 2
    assert len(venue.writes) == 2
    store = PositionsStore(root)
    cfg = AutonomousConfig(dry_run=False)
    guard = _loss_budget_guard(
        store,
        100,
        StrategyConfig(),
        cfg,
        now_ms_value=1_700_000_000_005,
        mark_symbol="BTCUSDC",
        mark_market_type="spot",
    )
    assert guard.allowed is guard.force_close is False
    assert guard.reason == "cash-valuation-paired-unqualified"
    assert _capital_blocks_owned_management(guard, store)
    store.record_open(position(dry_run=True))
    assert not _capital_blocks_owned_management(guard, store)


@pytest.mark.parametrize("observation", ["acknowledged", "lost", "partial"])
def test_observed_quote_fee_blocks_second_acquisition_before_reservation(
    context, observation
):
    from simple_ai_trading.autonomous import AutonomousConfig, _loss_budget_guard
    from simple_ai_trading.types import StrategyConfig

    root, control, lease, _, venue = context
    store = PositionsStore(root)
    rounds = SpotRoundtripJournal(store.opening_intents)
    venue.schedule = replace(
        SCHEDULE, standard=replace(SCHEDULE.standard, taker=Fraction(1, 100))
    )
    venue.raise_leg = 1 if observation == "lost" else None
    venue.partial = observation == "partial"

    def decision():
        return _loss_budget_guard(
            store,
            100,
            StrategyConfig(),
            AutonomousConfig(dry_run=False),
            now_ms_value=1_700_000_000_005,
            mark_symbol="BTCUSDC",
            mark_market_type="spot",
        )

    code, state = command(context, quantity="10", quote_budget=None)
    assert code == 2
    if observation == "partial":
        assert state["observed_commissions"] == {"USDC": "5"}
        guard = decision()
        assert guard.allowed and guard.daily_loss == pytest.approx(0.005)
        order = venue.orders[venue.writes[0][2]]
        order.update(status="FILLED", executedQty="10", cummulativeQuoteQty="1000")
        order["fills"].append({**order["fills"][0], "tradeId": 1001})
        venue.base -= 5
        venue.quote += 495
    if observation != "acknowledged":
        assert command(context, "recover")[0] == 0
    before = rounds.pending(scope=SCOPE)
    assert before[1]["phase"] == "FIRST_TERMINAL"
    code, state = command(context, "continue")
    assert code == 2 and state["observed_commissions"] == {"USDC": "10"}
    assert len(venue.writes) == 1 and rounds.pending(scope=SCOPE) == before
    guard = decision()
    assert guard.reason == "daily-loss-lockout:1.00%" and guard.force_close
    assert guard.consecutive_losses == 0 and guard.session_loss == pytest.approx(0.01)
    assert control.snapshot().lease_id == lease


@pytest.mark.parametrize("leg", [1, 2])
def test_lost_reply_reopens_same_operation_without_duplicate_write(context, leg):
    _, _, _, _, venue = context
    venue.raise_leg = leg
    code, failed = command(context)
    assert code == 2 and failed["phase"] == (
        "FIRST_UNKNOWN" if leg == 1 else "SECOND_UNKNOWN"
    )
    assert (
        failed["net_asset_movements"] is None
        and failed["asset_movements_complete"] is False
    )
    assert "provider-text" not in json.dumps(failed)
    assert all(client.session.closed for client in venue.clients)
    code, blocked = command(context, operation_id="b" * 29)
    assert code == 2 and len(venue.writes) == leg
    venue.raise_leg = None
    code, recovered = command(context, "recover")
    assert code == 0 and recovered["phase"] == (
        "FIRST_TERMINAL" if leg == 1 else "SECOND_TERMINAL"
    )
    assert len(venue.writes) == leg
    code, complete = command(context, "continue")
    assert code == 0 and complete["phase"] == "COMPLETE"
    assert len(venue.writes) == 2
    for action in ("complete", "continue", "recover"):
        assert command(context, action)[0] == 0
    assert len(venue.writes) == 2 and venue.base == 10
    assert all(client.session.closed for client in venue.clients)


def test_keyboard_cancellation_preserves_unknown_and_closes_client(context):
    _, _, _, _, venue = context
    venue.raise_leg, venue.failure = 1, KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        command(context)
    assert venue.clients[-1].session.closed
    assert (
        PositionsStore(context[0]).opening_intents.entry_block_reason()
        == "unresolved_spot_roundtrip=1"
    )
    venue.raise_leg = None
    assert command(context, "recover")[1]["phase"] == "FIRST_TERMINAL"


@pytest.mark.parametrize("mode", ["buy-sell", "sell-buy"])
def test_stop_between_legs_only_allows_owned_sale(context, mode):
    _, control, _, _, venue = context
    venue.metadata_hook = lambda: (
        control.request_stop(reason="constructed-between-leg-stop")
        if venue.metadata_reads == 2
        else None
    )
    kwargs = {} if mode == "buy-sell" else {"quote_budget": None, "quantity": "1"}
    code, payload = command(context, **kwargs)
    assert code == (0 if mode == "buy-sell" else 2)
    assert len(venue.writes) == (2 if mode == "buy-sell" else 1)
    assert control.snapshot().state == "stop_requested"
    assert all(client.session.closed for client in venue.clients)


def test_recovery_and_owned_sale_do_not_require_an_opening_lease(context, monkeypatch):
    _, control, _, _, venue = context
    venue.raise_leg = 1
    assert command(context)[0] == 2
    monkeypatch.delenv(LEASE_ENV)
    control.request_stop(reason="constructed-stop")
    assert command(context, "recover")[0] == 0
    venue.raise_leg = None
    assert command(context, "continue")[1]["phase"] == "COMPLETE"
    assert len(venue.writes) == 2


@pytest.mark.parametrize(
    "change",
    ["none", "both", "float", "zero", "mode", "lot", "quote_precision", "lease"],
)
def test_invalid_command_inputs_send_no_native_write(context, monkeypatch, change):
    _, _, _, _, venue = context
    values = {}
    if change == "none":
        values = {"quote_budget": None}
    elif change == "both":
        values = {"quantity": "1"}
    elif change == "float":
        values = {"quote_budget": 100.0}
    elif change == "zero":
        values = {"quote_budget": "0"}
    elif change == "mode":
        values = {"mode": "sell-buy"}
    elif change == "lot":
        values = {"quote_budget": None, "quantity": "0.0001"}
    elif change == "quote_precision":
        values = {"quote_budget": "100.000000001"}
    else:
        monkeypatch.delenv(LEASE_ENV)
    assert command(context, **values)[0] == 2
    assert venue.writes == [] and venue.reads == []
    assert all(client.session.closed for client in venue.clients)


@pytest.mark.parametrize(
    "field,value",
    [
        ("quoteOrderQtyMarketAllowed", False),
        ("quoteAssetPrecision", True),
        ("baseAsset", "ETH"),
        ("orderTypes", ["LIMIT"]),
        ("filters", []),
    ],
)
def test_instrument_rejection_precedes_signed_account_access(context, field, value):
    venue = context[-1]
    venue.info[field] = value
    assert command(context)[0] == 2
    assert venue.writes == [] and venue.reads == []
    assert venue.clients[-1].session.closed


def test_eligible_external_fee_rejects_before_any_order(context):
    venue = context[-1]
    venue.schedule = replace(
        SCHEDULE, discount=SpotCommissionDiscount(True, True, "BNB", Fraction(1, 4))
    )
    assert command(context)[0] == 2
    assert venue.writes == [] and venue.clients[-1].session.closed


@pytest.mark.parametrize("missing_fee", [False, True])
def test_partial_or_fee_incomplete_first_order_never_sells_existing_base(
    context, missing_fee
):
    venue = context[-1]
    venue.missing_fee, venue.partial = missing_fee, not missing_fee
    code, payload = command(context)
    assert code == 2 and payload["phase"] == "FIRST_UNKNOWN"
    assert len(venue.writes) == 1
    assert venue.base > 10
    assert command(context, "continue")[0] == 2
    assert len(venue.writes) == 1


def test_local_status_creates_no_files_calls_no_client_and_needs_no_credentials(
    tmp_path,
):
    args = argparse.Namespace(action="status", data_dir=tmp_path / "absent")
    code, payload = run_spot_roundtrip(
        args,
        runtime=None,
        client_factory=lambda _: pytest.fail("no client for local status"),
    )
    assert code == 0 and payload["control_available"] is False
    assert (
        payload["execution_store_exists"] is False
        and payload["new_exposure_authorized"] is False
    )
    assert payload["operation_observation"] == "unavailable"
    assert not args.data_dir.exists()


def test_local_status_finds_active_roundtrip_and_keeps_pending_redo(
    context, monkeypatch, capsys, leave_position_recovery_pending
):
    root, control, _, runtime, venue = context
    venue.raise_leg = 1
    assert command(context)[0] == 2
    store = PositionsStore(root)
    leave_position_recovery_pending(store.opening_intents, SCOPE)
    before = store.opening_intents.path.read_bytes()
    runtime_before = control.snapshot()

    def forbidden(*_args, **_kwargs):
        pytest.fail(
            "roundtrip status loaded credentials or constructed a signed client"
        )

    monkeypatch.setattr(cli, "load_runtime", forbidden)
    monkeypatch.setattr(cli, "_build_client", forbidden)
    args = ["spot-roundtrip", "--action", "status", "--data-dir", str(root)]
    assert cli.main(args) == 0
    observed = json.loads(capsys.readouterr().out)
    assert observed["operation_observation"] == "available"
    assert observed["operation_id"] == "a" * 29
    assert observed["phase"] == "FIRST_UNKNOWN" and observed["next_action"] == "recover"
    assert observed["execution_scope_sha256"] == SCOPE.digest()
    assert observed["execution_block_reason"] == "unresolved_spot_roundtrip=1"
    assert observed["operation_obligation_pending"] is True
    assert observed["net_asset_movements"] is None
    assert runtime.api_key not in json.dumps(observed)

    assert cli.main(args + ["--operation-id", observed["operation_id"]]) == 0
    assert json.loads(capsys.readouterr().out) == observed
    assert cli.main(args + ["--operation-id", "b" * 29]) == 0
    missing = json.loads(capsys.readouterr().out)
    assert missing["operation_observation"] == "not_found"
    assert missing["execution_block_reason"] == "unresolved_spot_roundtrip=1"
    assert cli.main(args + ["--operation-id", "bad"]) == 2
    assert "exact --operation-id" in capsys.readouterr().err
    assert store.opening_intents.path.read_bytes() == before
    assert not store.open_path.exists() and not store.ledger_path.exists()
    assert control.snapshot() == runtime_before


def test_local_status_selects_completed_roundtrip_by_exact_identity(context, capsys):
    root = context[0]
    assert command(context)[0] == 0
    args = ["spot-roundtrip", "--action", "status", "--data-dir", str(root)]
    assert cli.main(args) == 0
    assert (
        json.loads(capsys.readouterr().out)["operation_observation"] == "none_pending"
    )
    assert cli.main(args + ["--operation-id", "a" * 29]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["operation_observation"] == "available"
    assert result["operation_obligation_pending"] is False
    assert result["phase"] == "COMPLETE" and result["asset_movements_complete"] is True
    assert result["next_action"] is None


def test_local_status_rejects_an_operation_with_changed_original_scope(context):
    root, _, _, _, venue = context
    venue.raise_leg = 1
    assert command(context)[0] == 2
    journal = PositionsStore(root).opening_intents
    other_scope = replace(SCOPE, credential_fingerprint="e" * 64)
    with closing(sqlite3.connect(journal.path)) as conn, conn:
        conn.execute(
            "UPDATE execution_scope SET scope_json=?",
            (json.dumps(asdict(other_scope), sort_keys=True, allow_nan=False),),
        )
    before = journal.path.read_bytes()
    status, observed = command(context, "status", operation_id=None)
    assert status == 0
    assert observed["operation_observation"] == "unavailable"
    assert observed["execution_block_reason"] == "opening_intent_journal_unreadable"
    assert observed["operation_id"] is None
    assert "phase" not in observed and "execution_scope_sha256" not in observed
    assert journal.path.read_bytes() == before


def test_status_and_storage_inspection_avoid_runtime_configuration(
    tmp_path, monkeypatch, capsys
):
    def forbidden(*_args, **_kwargs):
        pytest.fail("local roundtrip diagnostics loaded runtime configuration")

    monkeypatch.setattr(cli, "load_runtime", forbidden)
    root = tmp_path / "absent"
    argv = ["spot-roundtrip", "--data-dir", str(root), "--action"]
    assert cli.main([*argv, "inspect-storage"]) == 0
    assert json.loads(capsys.readouterr().out)["journal_exists"] is False
    assert not root.exists()


def test_missing_enrollment_never_bootstraps_from_execute(context):
    root, control, _, _, venue = context
    control.enrollment_path.unlink()
    code, payload = command(context)
    assert code == 2 and payload["error_kind"] == "RuntimeControlError"
    assert venue.writes == [] and venue.clients == []
    assert not control.enrollment_path.exists()


def test_missing_operation_is_not_found_proof_or_new_namespace_authority(context):
    root, _, _, _, venue = context
    original = PositionsStore(root).opening_intents.path.read_bytes()
    assert command(context, "recover")[0] == 2
    assert venue.writes == [] and venue.reads == []
    assert PositionsStore(root).opening_intents.path.read_bytes() == original
    assert venue.clients[-1].session.closed


@pytest.mark.parametrize("damage", ["missing", "replacement", "truncated", "marker"])
def test_unknown_journal_loss_cannot_authorize_another_native_buy(context, damage):
    from simple_ai_trading.binance_execution_storage import BinanceExecutionStorage

    root, control, _, _, venue = context
    venue.raise_leg = 1
    assert command(context)[1]["phase"] == "FIRST_UNKNOWN"
    storage = BinanceExecutionStorage(PositionsStore(root).opening_intents, control)
    if damage in {"missing", "replacement"}:
        original = storage.journal.path.read_bytes()
        storage.journal.path.rename(root / "retained.sqlite3")
        if damage == "replacement":
            storage.journal.path.write_bytes(original)
    elif damage == "truncated":
        storage.journal.path.write_bytes(b"")
    else:
        storage.enrollment_path.unlink()
    reads = len(venue.reads)
    metadata = venue.metadata_reads
    venue.raise_leg = None
    code, _ = command(context, operation_id="b" * 29)
    assert code == 2 and len(venue.writes) == 1
    assert len(venue.reads) == reads and venue.metadata_reads == metadata
    assert all(client.session.closed for client in venue.clients)


def test_missing_execution_marker_preserves_recovery_and_receipt_owned_sale(context):
    from simple_ai_trading.binance_execution_storage import BinanceExecutionStorage

    root, control, _, _, venue = context
    venue.raise_leg = 1
    assert command(context)[1]["phase"] == "FIRST_UNKNOWN"
    BinanceExecutionStorage(
        PositionsStore(root).opening_intents, control
    ).enrollment_path.unlink()
    venue.raise_leg = None
    assert command(context, "recover")[1]["phase"] == "FIRST_TERMINAL"
    assert command(context, "continue")[1]["phase"] == "COMPLETE"
    assert [item[0] for item in venue.writes] == ["BUY", "SELL"]


def test_missing_execution_marker_blocks_sell_buy_acquisition(context):
    from simple_ai_trading.binance_execution_storage import BinanceExecutionStorage

    root, control, _, _, venue = context
    venue.raise_leg = 1
    first = command(context, quote_budget=None, quantity="1", mode="sell-buy")
    assert first[1]["phase"] == "FIRST_UNKNOWN"
    venue.raise_leg = None
    assert command(context, "recover")[1]["phase"] == "FIRST_TERMINAL"
    BinanceExecutionStorage(
        PositionsStore(root).opening_intents, control
    ).enrollment_path.unlink()
    reads = len(venue.reads)
    assert command(context, "continue")[0] == 2
    assert [item[0] for item in venue.writes] == ["SELL"]
    assert len(venue.reads) == reads


def test_explicit_storage_actions_are_local_and_leave_stop_latched(context, tmp_path):
    root = tmp_path / "fresh"
    control = BinanceRuntimeControl(root / "binance_runtime_control.sqlite3")
    control.provision_storage()
    fresh = (root, control, None, context[3], context[4])
    before = control.snapshot()
    inspected = command(fresh, "inspect-storage", operation_id=None)
    assert inspected[0] == 0 and inspected[1]["journal_exists"] is False
    assert context[4].clients == []
    result = command(fresh, "provision-storage", operation_id=None)
    assert result[0] == 0 and result[1]["enrollment_state"] == "ready"
    assert control.snapshot() == before
    assert context[4].reads == [] and context[4].writes == []
    assert context[4].metadata_reads == 0
    assert len(context[4].clients) == 1 and context[4].clients[0].session.closed


def test_lot_and_quote_rounding_cannot_enlarge_receipts():
    info = deepcopy(INFO)
    info["filters"] = [
        {"filterType": kind, "minQty": "0", "maxQty": "100", "stepSize": step}
        for kind, step in (("LOT_SIZE", "0.03"), ("MARKET_LOT_SIZE", "0.02"))
    ]
    assert _sale_amount(info, Fraction("0.1"), exact=False) == "0.06"
    assert _quote_amount(INFO, Fraction("1.000000009"), exact=False) == "1"


def test_public_cli_uses_real_command_gateway_and_never_prints_lease(
    context, monkeypatch, capsys
):
    root, _, lease, runtime, venue = context
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_build_client", venue.client)
    args = cli._parse_args(
        ["spot-roundtrip", "--data-dir", str(root), "--quote-budget", "100", "--yes"]
    )
    assert cli.command_spot_roundtrip(args) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["phase"] == "COMPLETE"
    assert not output.err and lease not in output.out
    assert runtime.api_key not in output.out and runtime.api_secret not in output.out


@pytest.mark.parametrize(
    ("outcome", "leg"),
    [
        ("normal", 1),
        ("normal", 2),
        ("stall-order", 1),
        ("stall-trades", 2),
        ("wrong-principal", 1),
        ("wrong-principal", 2),
        ("retained-fill-replaced", 1),
        ("zero-fill", 1),
    ],
)
def test_public_recovery_uses_the_owned_worker_instead_of_retrying_sdk(
    context, monkeypatch, capsys, native_reads, outcome, leg
):
    from simple_ai_trading import api, binance_recovery_reads

    root, control, _, runtime, venue = context
    runtime = replace(
        runtime, api_secret="offline-secret", symbol="ETHUSDC", recv_window_ms=2400
    )
    if outcome == "retained-fill-replaced":
        venue.partial = True
    else:
        venue.raise_leg = leg
    unknown, terminal = (
        ("FIRST_UNKNOWN", "FIRST_TERMINAL")
        if leg == 1
        else ("SECOND_UNKNOWN", "SECOND_TERMINAL")
    )
    assert command(context)[1]["phase"] == unknown
    journal = SpotRoundtripJournal(PositionsStore(root).opening_intents)
    before = journal.pending(scope=SCOPE)
    client_id = venue.writes[-1][2]
    order = deepcopy(venue.orders[client_id])
    order.pop("fills")
    symbol, order_id = order["symbol"], order["orderId"]
    trades = venue.clients[-1].get_order_trades(
        symbol, order_id=order_id, expected_scope=SCOPE
    )
    if outcome == "wrong-principal":
        order["origQuoteOrderQty" if leg == 1 else "origQty"] = "11"
    elif outcome == "retained-fill-replaced":
        order.update(status="FILLED", executedQty="1", cummulativeQuoteQty="100")
        trades = [{**trades[0], "id": trade_id} for trade_id in (2, 3)]
    elif outcome == "zero-fill":
        order.update(status="CANCELED", executedQty="0", cummulativeQuoteQty="0")
        trades = []
    worker_mode = outcome if outcome.startswith("stall-") else "normal"
    if worker_mode != "normal":
        monkeypatch.setattr(binance_recovery_reads, "_validated_timeout", lambda _: 3.0)
    configure_worker, children, _, settings = native_reads
    calls = configure_worker(
        order,
        trades,
        worker_mode,
        api_key=runtime.api_key,
        recv_window_ms=runtime.recv_window_ms,
        expected_selectors={
            "/api/v3/order": {"symbol": symbol, "origClientOrderId": client_id},
            "/api/v3/myTrades": {
                "symbol": symbol,
                "orderId": str(order_id),
                "limit": "1000",
            },
        },
    )

    monkeypatch.delenv("BINANCE_BASE_URL", raising=False)
    monkeypatch.delenv("BINANCE_SPOT_BASE_URL", raising=False)
    monkeypatch.delenv(LEASE_ENV)
    control.request_stop(reason="constructed-before-recovery")
    stopped = control.snapshot()
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    sdk_calls = []

    def timeout(_, method, *args, **kwargs):
        sdk_calls.append(method)
        raise api.requests.Timeout("synthetic order status timeout")

    monkeypatch.setattr(api.requests.Session, "request", timeout)
    monkeypatch.setattr(api.BinanceClient, "_throttle", lambda self: None)
    monkeypatch.setattr(api.BinanceClient, "_retry_delay", lambda *a, **k: 0)
    args = cli._parse_args(
        [
            "spot-roundtrip",
            "--action",
            "recover",
            "--data-dir",
            str(root),
            "--operation-id",
            "a" * 29,
            "--yes",
        ]
    )
    code = cli.command_spot_roundtrip(args)
    assert sdk_calls == []
    success = outcome in {"normal", "zero-fill"}
    assert code == (0 if success else 2)
    output = capsys.readouterr()
    payload = json.loads(output.out if success else output.err)
    assert payload["phase"] == (terminal if success else unknown)
    assert payload["operation_obligation_pending"] is True
    expected_calls = ["GET /api/v3/order"]
    if outcome in {"normal", "stall-trades", "retained-fill-replaced"}:
        expected_calls.append("GET /api/v3/myTrades")
    assert calls.read_text().splitlines() == expected_calls
    assert len(settings) == len(children) == 1 and children[0].poll() is not None
    assert len(venue.writes) == leg and control.snapshot() == stopped
    if success:
        after = journal.pending(scope=SCOPE)
        assert after[0] == before[0] + 1 and after[1]["phase"] == terminal
        assert cli.command_spot_roundtrip(args) == 0
        assert json.loads(capsys.readouterr().out) == payload
        assert len(settings) == len(children) == 1 and sdk_calls == []
        assert journal.pending(scope=SCOPE) == after
    else:
        assert journal.pending(scope=SCOPE) == before


def test_repeated_commands_close_every_owned_session_and_preserve_external_lease(
    context,
):
    _, control, lease, _, venue = context
    venue.schedule = replace(venue.schedule, standard=ZERO)
    for index in range(10):
        code, result = command(context, operation_id=f"{index + 1:029x}")
        assert code == 0, (index, result)
    assert len(venue.clients) == 10
    assert all(client.session.closed for client in venue.clients)
    assert control.snapshot().lease_id == lease
    assert len(venue.writes) == 20


def test_complete_command_uses_real_client_methods_with_only_native_http_stubbed(
    context, monkeypatch
):
    from unittest.mock import Mock
    from simple_ai_trading.api import BinanceClient

    root, _, _, runtime, venue = context
    client = BinanceClient(
        runtime.api_key, runtime.api_secret, market_type="spot", testnet=True
    )
    monkeypatch.setattr(
        client.session, "request", Mock(side_effect=AssertionError("network forbidden"))
    )
    monkeypatch.setattr(client.session, "close", Mock(wraps=client.session.close))
    calls = []

    def transport(method, path, params=None, **kwargs):
        calls.append((method, path))
        if kwargs.get("signed"):
            assert kwargs["expected_scope"] == SCOPE
        if path == "/api/v3/exchangeInfo":
            return {"symbols": [deepcopy(INFO)]}
        if path == "/api/v3/account":
            return {
                "canTrade": True,
                "balances": [
                    {"asset": "BTC", "free": str(venue.base), "locked": "0"},
                    {"asset": "USDC", "free": str(venue.quote), "locked": "0"},
                ],
            }
        if path == "/api/v3/account/commission":
            return {
                "symbol": "BTCUSDC",
                **{
                    kind: {
                        "maker": "0",
                        "taker": "0.001" if kind == "standardCommission" else "0",
                        "buyer": "0",
                        "seller": "0",
                    }
                    for kind in (
                        "standardCommission",
                        "taxCommission",
                        "specialCommission",
                    )
                },
                "discount": {
                    "enabledForAccount": False,
                    "enabledForSymbol": False,
                    "discountAsset": "BNB",
                    "discount": "0.75",
                },
            }
        if (method, path) == ("POST", "/api/v3/order"):
            return venue.fill(
                params["side"],
                params.get("quoteOrderQty", params.get("quantity")),
                params["newClientOrderId"],
            )
        pytest.fail("unexpected native transport path")

    monkeypatch.setattr(client, "_request_dict", transport)
    args = argparse.Namespace(
        action="execute",
        data_dir=root,
        yes=True,
        mode="buy-sell",
        quote_budget="100",
        quantity=None,
        operation_id="c" * 29,
    )
    code, payload = run_spot_roundtrip(
        args, runtime=runtime, client_factory=lambda _: client
    )
    assert code == 0 and payload["phase"] == "COMPLETE"
    assert calls.count(("POST", "/api/v3/order")) == 2
    assert venue.base == 10
    client.session.close.assert_called_once()
    client.session.request.assert_not_called()


def test_mutated_client_configuration_returns_no_provider_or_credential_text(
    context, monkeypatch
):
    from unittest.mock import Mock
    from simple_ai_trading import api

    root, _, _, runtime, _ = context
    runtime = replace(runtime)
    # RuntimeConfig normalizes constructor inputs. Exercise a later invalid
    # in-memory mutation explicitly, rather than assuming that normalization failed.
    setattr(runtime, "max_rate_calls_per_minute", "invalid")
    factory = Mock(
        side_effect=AssertionError("no session allocation before scalar validation")
    )
    monkeypatch.setattr(api.requests, "Session", factory)
    args = argparse.Namespace(
        action="execute",
        data_dir=root,
        yes=True,
        quote_budget="100",
        quantity=None,
        mode="auto",
    )
    code, payload = run_spot_roundtrip(
        args, runtime=runtime, client_factory=cli._build_client
    )
    assert code == 2 and payload["error"] == "Binance client configuration is invalid."
    assert runtime.api_key not in json.dumps(
        payload
    ) and runtime.api_secret not in json.dumps(payload)
    factory.assert_not_called()


@pytest.mark.parametrize("leg", [1, 2])
@pytest.mark.parametrize("identity", ["order", "trade"])
@pytest.mark.parametrize("mode", ["buy-sell", "sell-buy"])
def test_conflicting_native_identity_preserves_exact_recovery(
    context, monkeypatch, mode, identity, leg
):
    root, _, _, _, venue = context
    venue.schedule = replace(SCHEDULE, standard=ZERO)
    assert command(context)[0] == 0
    prior_orders = list(venue.orders.values())
    native_fill = venue.fill

    def reused_identity(side, amount, client_id):
        order = native_fill(side, amount, client_id)
        if len(venue.writes) == 2 + leg:
            previous = next(row for row in prior_orders if row["side"] == side)
            if identity == "order":
                order["orderId"] = previous["orderId"]
            else:
                order["fills"][0]["tradeId"] = previous["fills"][0]["tradeId"]
        return order

    monkeypatch.setattr(venue, "fill", reused_identity)
    options = {"quantity": "1", "quote_budget": None} if mode == "sell-buy" else {}
    operation = "b" * 29
    code, state = command(context, operation_id=operation, **options)
    assert code == 2
    assert state["phase"] == ("FIRST_UNKNOWN" if leg == 1 else "SECOND_UNKNOWN")
    assert len(venue.writes) == 2 + leg
    journal = SpotRoundtripJournal(PositionsStore(root).opening_intents)
    revision, pending = journal.pending(scope=SCOPE)
    assert pending["first" if leg == 1 else "second"] is None
    assert command(context, "recover", operation_id=operation)[0] == 0
    assert journal.pending(scope=SCOPE)[0] == revision + 1
    assert len(venue.writes) == 2 + leg
    code, final = command(context, "continue", operation_id=operation)
    assert code == 0 and final["phase"] == "COMPLETE" and len(venue.writes) == 4
