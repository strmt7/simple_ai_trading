"""Real enrolled storage and constructed native responses; no network access."""

from dataclasses import asdict, replace
from fractions import Fraction
import threading
import time

import pytest

from conftest import enroll_synthetic_binance_runtime
from simple_ai_trading.api import BinanceAPIError, BinanceClient
from simple_ai_trading.binance_capital_policy import BinanceCapitalPolicyStore
from simple_ai_trading.binance_execution_scope import (
    BINANCE_SPOT_TESTNET,
    BinanceExecutionScope,
)
from simple_ai_trading.binance_execution_storage import BinanceExecutionStorage
from simple_ai_trading.binance_open_intents import (
    BinanceOpenIntentJournal,
    OpenIntentError,
)
from simple_ai_trading.binance_runtime_control import (
    BinanceRuntimeControl,
    RuntimeControlBlocked,
)
from simple_ai_trading.binance_spot_commissions import (
    SpotCommissionComponent,
    SpotCommissionDiscount,
    SpotCommissionSchedule,
)
from simple_ai_trading.binance_spot_roundtrip_execution import SpotRoundtripExecution
from simple_ai_trading.binance_spot_roundtrip_intents import (
    SpotRoundtripJournal,
    SpotRoundtripRequest,
)
from simple_ai_trading.position_transactions import position_transaction
from simple_ai_trading.positions import ClosedTrade, PositionsStore


SCOPE = BinanceExecutionScope.from_api_key(
    BINANCE_SPOT_TESTNET, "spot", "offline-gateway-key"
)
IDENTITY = "a" * 29
ZERO = SpotCommissionComponent(*(Fraction(0) for _ in range(4)))
SCHEDULE = SpotCommissionSchedule(
    "BTCUSDC", ZERO, ZERO, ZERO, SpotCommissionDiscount(False, False, None, None)
)


def receipt(req, *, first=True, amount=None, operation_index=0):
    binding = req.binding(first=first, amount=amount)
    buy = binding.client_order_id.startswith("sait-o-")
    sequence = operation_index * 2 + int(not first)
    # Both legs exchange one base unit for 100 quote units in these fixtures.
    return {
        "symbol": "BTCUSDC",
        "side": "BUY" if buy else "SELL",
        "type": "MARKET",
        "status": "FILLED",
        "orderId": 42 + sequence,
        "transactTime": 1_700_000_000_000 + sequence,
        "clientOrderId": binding.client_order_id,
        "origQty": "1",
        "executedQty": "1",
        "cummulativeQuoteQty": "100",
        **({"origQuoteOrderQty": binding.quote_quantity} if buy else {}),
        "fills": [
            {
                "price": "100",
                "qty": "1",
                "commission": "0",
                "commissionAsset": "BTC" if buy else "USDC",
                "tradeId": 100 + sequence,
            }
        ],
    }


class Client:
    def __init__(self, journal, req):
        self.journal, self.req = journal, req
        self.scope, self.schedule = SCOPE, SCHEDULE
        self.account = {
            "canTrade": True,
            "balances": [
                {"asset": "BTC", "free": "1000", "locked": "0"},
                {"asset": "USDC", "free": "100000", "locked": "0"},
            ],
        }
        self.writes, self.queries = [], []
        self.operations = {}
        self.failure, self.order_hook, self.account_hook = None, None, None

    def receipt(self, *, first, amount):
        index = self.operations.setdefault(self.req.operation_id, len(self.operations))
        return receipt(self.req, first=first, amount=amount, operation_index=index)

    def execution_scope(self):
        return self.scope

    def get_account(self, *, expected_scope):
        assert expected_scope == self.scope
        if self.account_hook:
            self.account_hook()
        return self.account

    def get_spot_commission_schedule(self, symbol, *, expected_scope):
        if (symbol, expected_scope) != (self.req.symbol, self.scope):
            raise BinanceAPIError("commission scope changed")
        return self.schedule

    def _write(self, amount, *, client_order_id, expected_scope, before_dispatch):
        assert expected_scope == self.scope
        before_dispatch()
        revision, state = self.journal.pending(scope=expected_scope)
        assert revision >= 1
        first = state["phase"] == "FIRST_UNKNOWN"
        assert state["phase"] in {"FIRST_UNKNOWN", "SECOND_UNKNOWN"}
        binding = self.req.binding(first=first, amount=state["second_amount"])
        assert client_order_id == binding.client_order_id
        assert str(amount) in {self.req.first_amount, "1.0", "100", "1"}
        self.writes.append((state["phase"], client_order_id))
        if self.order_hook:
            self.order_hook()
        if self.failure:
            raise self.failure
        return self.receipt(first=first, amount=state["second_amount"])

    def place_spot_quote_buy(self, symbol, quote_quantity, *, dry_run, **kwargs):
        assert symbol == self.req.symbol and dry_run is False
        return self._write(quote_quantity, **kwargs)

    def place_order(self, symbol, side, quantity, *, dry_run, **kwargs):
        assert (symbol, side, dry_run) == (self.req.symbol, "SELL", False)
        return self._write(quantity, **kwargs)

    def get_order(
        self, symbol, *, orig_client_order_id, expected_scope, expected_order_binding
    ):
        assert (symbol, expected_scope) == (self.req.symbol, self.scope)
        _, state = self.journal.pending(scope=self.scope)
        first = state["phase"] == "FIRST_UNKNOWN"
        result = self.receipt(first=first, amount=state["second_amount"])
        result["time"] = result["updateTime"] = result.pop("transactTime")
        assert result["clientOrderId"] == orig_client_order_id
        expected_order_binding.validate(result)
        self.queries.append("order")
        if self.failure:
            raise self.failure
        result.pop("fills")
        return result

    def get_order_trades(self, symbol, *, order_id, expected_scope):
        assert (symbol, expected_scope) == (self.req.symbol, self.scope)
        _, state = self.journal.pending(scope=self.scope)
        first = state["phase"] == "FIRST_UNKNOWN"
        order = self.receipt(first=first, amount=state["second_amount"])
        assert order_id == order["orderId"]
        self.queries.append("trades")
        fill = order["fills"][0]
        return [
            {
                **fill,
                "id": fill["tradeId"],
                "orderId": order_id,
                "symbol": symbol,
                "isBuyer": order["side"] == "BUY",
                "quoteQty": "100",
            }
        ]


def setup(tmp_path, mode="buy-sell", *, policy_quote="USDC"):
    req = SpotRoundtripRequest(
        IDENTITY,
        "BTCUSDC",
        mode,
        "100" if mode == "buy-sell" else "1",
        "0" if mode == "buy-sell" else "1",
        "100" if mode == "buy-sell" else "0",
    )
    journal = SpotRoundtripJournal(
        BinanceOpenIntentJournal(tmp_path / "intents.sqlite3")
    )
    interlock = enroll_synthetic_binance_runtime(
        PositionsStore(tmp_path),
        SCOPE,
        execution_journal=journal.journal,
        opening_policy_quote=policy_quote,
    )
    client = Client(journal, req)
    gateway = SpotRoundtripExecution(client, journal, interlock)
    return gateway, req, client, interlock.control


def _policy_store(gateway):
    journal = gateway.journal.journal
    return BinanceCapitalPolicyStore(
        PositionsStore(journal.path.parent),
        control=gateway.interlock.control,
        execution_journal=journal,
    )


def _retain_legacy_first_leg(gateway, req):
    revision = gateway.journal.prepare(req, scope=SCOPE, create=False)
    gateway.journal.record_order(
        IDENTITY, receipt(req), first=True, scope=SCOPE, expected_revision=revision
    )


def _retain_loss(gateway):
    closed_at = int(time.time() * 1000)
    trade = ClosedTrade(
        id="offline-closed-trade",
        symbol="BTCUSDC",
        market_type="spot",
        side="LONG",
        qty=1,
        entry_price=100,
        exit_price=80,
        leverage=1,
        opened_at_ms=closed_at - 1000,
        closed_at_ms=closed_at,
        realized_pnl=-20,
        realized_pnl_pct=-0.2,
    )
    with position_transaction(
        gateway.journal.journal, create=False, write=True
    ) as transaction:
        transaction.replace({"ledger.json": PositionsStore._encode([asdict(trade)])})


def test_missing_capital_policy_blocks_first_leg_without_reserving(tmp_path):
    gateway, req, client, _ = setup(tmp_path, policy_quote=None)
    with pytest.raises(OpenIntentError, match="requires an activated capital policy"):
        gateway.submit_first(req)
    assert client.writes == []
    assert gateway.journal.pending(scope=SCOPE) is None


def test_missing_capital_policy_blocks_a_legacy_sell_buy_acquisition(tmp_path):
    gateway, req, client, _ = setup(tmp_path, "sell-buy", policy_quote=None)
    _retain_legacy_first_leg(gateway, req)
    before = gateway.journal.pending(scope=SCOPE)
    with pytest.raises(OpenIntentError, match="requires an activated capital policy"):
        gateway.submit_second(IDENTITY, amount="100")
    assert client.writes == []
    assert gateway.journal.pending(scope=SCOPE) == before


def test_legacy_acquisition_binds_only_its_new_policy_revision(tmp_path):
    gateway, req, _, _ = setup(tmp_path, "sell-buy")
    _retain_legacy_first_leg(gateway, req)
    policy_digest = _policy_store(gateway).inspect()["head_sha256"]
    result = gateway.submit_second(IDENTITY, amount="100")
    assert result["opening_policy"] == {"first": None, "second": policy_digest}


def test_legacy_receipt_owned_sale_works_through_stop_without_a_policy(tmp_path):
    gateway, req, client, control = setup(tmp_path, policy_quote=None)
    _retain_legacy_first_leg(gateway, req)
    control.request_stop(reason="offline-stop")
    trade = gateway.submit_second(IDENTITY, amount="1")
    assert trade["phase"] == "SECOND_TERMINAL" and "opening_policy" not in trade
    assert len(client.writes) == 1
    assert control.snapshot().state == "stop_requested"


def test_daily_loss_blocks_roundtrip_reservation(tmp_path):
    gateway, req, client, _ = setup(tmp_path)
    _retain_loss(gateway)
    with pytest.raises(OpenIntentError, match="daily-loss-lockout"):
        gateway.submit_first(req)
    assert client.writes == [] and gateway.journal.pending(scope=SCOPE) is None


@pytest.mark.parametrize("first,drop_policy", [(True, False), (False, True)])
def test_native_dispatch_rechecks_current_policy_after_throttling(
    tmp_path, monkeypatch, first, drop_policy
):
    gateway, req, client, _ = setup(tmp_path, "buy-sell" if first else "sell-buy")
    if not first:
        gateway.submit_first(req)
    policies = _policy_store(gateway)
    accepted_digest = policies.inspect()["head_sha256"]

    def interrupt(*_args, **_kwargs):
        if drop_policy:
            policies.enrollment_path.unlink()
        else:
            _retain_loss(gateway)

    native = BinanceClient("offline-gateway-key", "offline-secret", market_type="spot")
    try:
        monkeypatch.setattr(native, "get_account", client.get_account)
        monkeypatch.setattr(
            native, "get_spot_commission_schedule", client.get_spot_commission_schedule
        )
        monkeypatch.setattr(native, "_throttle", interrupt)
        monkeypatch.setattr(
            native.session, "request", lambda *a, **k: pytest.fail("network forbidden")
        )
        live_gateway = replace(gateway, client=native)
        expected = "daily-loss-lockout" if first else "capital policy"
        with pytest.raises(OpenIntentError, match=expected):
            if first:
                live_gateway.submit_first(req)
            else:
                live_gateway.submit_second(IDENTITY, amount="100")
    finally:
        native.session.close()
    _, pending = gateway.journal.pending(scope=SCOPE)
    assert pending["phase"] == ("FIRST_UNKNOWN" if first else "SECOND_UNKNOWN")
    leg = "first" if first else "second"
    assert pending[leg] is None
    assert pending["opening_policy"][leg] == accepted_digest


@pytest.mark.parametrize("digest", [None, "0" * 64])
def test_prepared_leg_requires_the_exact_durable_policy_digest(
    tmp_path, monkeypatch, digest
):
    gateway, req, client, _ = setup(tmp_path)
    prepare = SpotRoundtripJournal.prepare

    def stale_digest(journal, request, *, scope, create, opening_admission):
        def reserve(transaction):
            opening_admission(transaction)
            return digest

        return prepare(
            journal,
            request,
            scope=scope,
            create=create,
            opening_admission=reserve if digest is not None else None,
        )

    monkeypatch.setattr(SpotRoundtripJournal, "prepare", stale_digest)
    with pytest.raises(
        OpenIntentError, match="policy (binding is missing|revision changed)"
    ):
        gateway.submit_first(req)
    assert client.writes == []
    assert gateway.journal.pending(scope=SCOPE)[1]["phase"] == "FIRST_UNKNOWN"


@pytest.mark.parametrize("mode", ["buy-sell", "sell-buy"])
def test_both_orders_commit_unknown_before_native_write_and_do_not_claim_flatness(
    tmp_path, mode
):
    gateway, req, client, _ = setup(tmp_path, mode)
    assert gateway.submit_first(req)["phase"] == "FIRST_TERMINAL"
    amount = "1" if mode == "buy-sell" else "100"
    assert gateway.submit_second(IDENTITY, amount=amount)["phase"] == "SECOND_TERMINAL"
    assert [row[0] for row in client.writes] == ["FIRST_UNKNOWN", "SECOND_UNKNOWN"]
    assert gateway.journal.journal.entry_block_reason() == "unresolved_spot_roundtrip=1"
    with pytest.raises(OpenIntentError):
        gateway.submit_second(IDENTITY, amount=amount)
    assert len(client.writes) == 2


@pytest.mark.parametrize(
    "failure", [BinanceAPIError("lost response"), KeyboardInterrupt()]
)
@pytest.mark.parametrize("leg", ["first", "second"])
def test_interruption_leaves_durable_unknown_and_never_retries(tmp_path, failure, leg):
    gateway, req, client, _ = setup(tmp_path)
    if leg == "second":
        gateway.submit_first(req)
    client.failure = failure
    with pytest.raises(type(failure)):
        gateway.submit_first(req) if leg == "first" else gateway.submit_second(
            IDENTITY, amount="1"
        )
    count = len(client.writes)
    assert count == (1 if leg == "first" else 2)
    client.failure = None
    # Dispatch is not restart recovery and cannot transmit an UNKNOWN leg again.
    with pytest.raises(OpenIntentError):
        gateway.submit_first(req) if leg == "first" else gateway.submit_second(
            IDENTITY, amount="1"
        )
    assert len(client.writes) == count
    assert gateway.recover(IDENTITY)["phase"] == (
        "FIRST_TERMINAL" if leg == "first" else "SECOND_TERMINAL"
    )
    assert client.queries == ["order", "trades"]
    assert len(client.writes) == count


@pytest.mark.parametrize("mode", ["buy-sell", "sell-buy"])
def test_stop_blocks_acquisition_but_permits_receipt_owned_sale(tmp_path, mode):
    gateway, req, client, control = setup(tmp_path, mode)
    gateway.submit_first(req)
    control.request_stop(reason="offline-stop")
    if mode == "buy-sell":
        assert gateway.submit_second(IDENTITY, amount="1")["phase"] == "SECOND_TERMINAL"
    else:
        with pytest.raises(RuntimeControlBlocked):
            gateway.submit_second(IDENTITY, amount="100")
        assert len(client.writes) == 1
    assert control.snapshot().state == "stop_requested"


@pytest.mark.parametrize(
    "change", ["permission", "duplicate", "missing", "negative", "external_fee"]
)
def test_unqualified_account_or_fee_route_rejects_before_unknown(tmp_path, change):
    gateway, req, client, _ = setup(tmp_path)
    if change == "permission":
        client.account["canTrade"] = False
    elif change == "duplicate":
        client.account["balances"].append(dict(client.account["balances"][0]))
    elif change == "missing":
        client.account["balances"].pop()
    elif change == "negative":
        client.account["balances"][0]["locked"] = "-1"
    else:
        client.schedule = replace(
            SCHEDULE, discount=SpotCommissionDiscount(True, True, "BNB", Fraction(1, 4))
        )
    with pytest.raises(OpenIntentError):
        gateway.submit_first(req)
    assert client.writes == []
    assert gateway.journal.pending(scope=SCOPE) is None


def test_stop_during_preflight_is_rechecked_before_journal_or_dispatch(tmp_path):
    gateway, req, client, control = setup(tmp_path)
    client.account_hook = lambda: control.request_stop(reason="preflight-stop")
    with pytest.raises(RuntimeControlBlocked):
        gateway.submit_first(req)
    assert client.writes == []
    assert gateway.journal.pending(scope=SCOPE) is None


@pytest.mark.parametrize(
    ("mode", "first"), [("buy-sell", True), ("sell-buy", True), ("sell-buy", False)]
)
def test_pause_resume_revokes_roundtrip_opening_during_preflight(tmp_path, mode, first):
    gateway, req, client, control = setup(tmp_path, mode)
    if not first:
        gateway.submit_first(req)
    previous_pending = gateway.journal.pending(scope=SCOPE)
    previous_writes = list(client.writes)
    writer = BinanceRuntimeControl(control.ledger_path)

    def pause_and_resume():
        writer.set_paused(True, reason="operator_pause")
        writer.set_paused(False, reason="operator_resume")

    client.account_hook = pause_and_resume

    def submit():
        if first:
            return gateway.submit_first(req)
        return gateway.submit_second(IDENTITY, amount="100")

    with pytest.raises(RuntimeControlBlocked, match="runtime pause epoch changed"):
        submit()
    assert writer.snapshot().paused is False
    assert client.writes == previous_writes
    assert gateway.journal.pending(scope=SCOPE) == previous_pending

    client.account_hook = None
    assert submit()["phase"] == ("FIRST_TERMINAL" if first else "SECOND_TERMINAL")
    assert len(client.writes) == len(previous_writes) + 1


def test_scope_rotation_and_expiry_fail_before_dispatch(tmp_path, monkeypatch):
    gateway, req, client, _ = setup(tmp_path)
    client.account_hook = lambda: setattr(
        client, "scope", replace(SCOPE, credential_fingerprint="0" * 64)
    )
    with pytest.raises((OpenIntentError, BinanceAPIError)):
        gateway.submit_first(req)
    assert client.writes == []
    client.scope, client.account_hook = SCOPE, None
    clock = iter([0, 6_000_000_000])
    monkeypatch.setattr(
        "simple_ai_trading.binance_spot_roundtrip_execution.time.monotonic_ns",
        lambda: next(clock),
    )
    with pytest.raises(OpenIntentError, match="expired"):
        gateway.submit_first(req)
    assert gateway.journal.pending(scope=SCOPE) is None


@pytest.mark.parametrize("mode", ["buy-sell", "sell-buy"])
@pytest.mark.parametrize("first", [True, False])
def test_sdk_throttle_cannot_send_expired_roundtrip_leg(
    tmp_path, monkeypatch, mode, first
):
    gateway, req, client, _ = setup(tmp_path, mode)
    if not first:
        gateway.submit_first(req)
    clock = 0

    def delay_dispatch():
        nonlocal clock
        clock += 6_000_000_000

    monkeypatch.setattr(
        "simple_ai_trading.binance_spot_roundtrip_execution.time.monotonic_ns",
        lambda: clock,
    )
    native = BinanceClient("offline-gateway-key", "offline-secret", market_type="spot")
    try:
        monkeypatch.setattr(native, "get_account", client.get_account)
        monkeypatch.setattr(
            native, "get_spot_commission_schedule", client.get_spot_commission_schedule
        )
        monkeypatch.setattr(native, "_throttle", delay_dispatch)
        monkeypatch.setattr(
            native.session, "request", lambda *a, **k: pytest.fail("network forbidden")
        )
        live_gateway = replace(gateway, client=native)
        with pytest.raises(OpenIntentError, match="expired"):
            if first:
                live_gateway.submit_first(req)
            else:
                live_gateway.submit_second(
                    IDENTITY, amount="1" if mode == "buy-sell" else "100"
                )
    finally:
        native.session.close()
    assert clock > 0
    _, pending = gateway.journal.pending(scope=SCOPE)
    assert pending["phase"] == ("FIRST_UNKNOWN" if first else "SECOND_UNKNOWN")
    assert pending["first" if first else "second"] is None


@pytest.mark.parametrize("first", [True, False])
def test_observation_after_prepare_revokes_that_revisions_dispatch(
    tmp_path, monkeypatch, first
):
    gateway, req, client, _ = setup(tmp_path)
    if not first:
        gateway.submit_first(req)
    prepare_name = "prepare" if first else "prepare_second"
    prepare = getattr(SpotRoundtripJournal, prepare_name)

    def observe_after_commit(journal, *args, **kwargs):
        revision = prepare(journal, *args, **kwargs)
        order = receipt(req, first=first, amount=None if first else "1")
        journal.record_order(
            IDENTITY, order, first=first, scope=SCOPE, expected_revision=revision
        )
        return revision

    monkeypatch.setattr(SpotRoundtripJournal, prepare_name, observe_after_commit)
    with pytest.raises(OpenIntentError, match="prepared roundtrip revision changed"):
        if first:
            gateway.submit_first(req)
        else:
            gateway.submit_second(IDENTITY, amount="1")
    assert len(client.writes) == (0 if first else 1)
    assert gateway.journal.pending(scope=SCOPE)[1]["phase"] == (
        "FIRST_TERMINAL" if first else "SECOND_TERMINAL"
    )


@pytest.mark.parametrize(
    "damage",
    [
        "foreign_order",
        "foreign_symbol",
        "wrong_side",
        "duplicate",
        "cash",
        "truncated",
        "fee",
    ],
)
def test_recovery_rejects_unbound_or_incomplete_trades_without_advancing(
    tmp_path, damage
):
    gateway, req, client, _ = setup(tmp_path)
    client.failure = BinanceAPIError("lost response")
    with pytest.raises(BinanceAPIError):
        gateway.submit_first(req)
    client.failure = None
    original = client.get_order_trades

    def damaged(*args, **kwargs):
        rows = original(*args, **kwargs)
        if damage == "foreign_order":
            rows[0]["orderId"] = 900
        elif damage == "foreign_symbol":
            rows[0]["symbol"] = "ETHUSDC"
        elif damage == "wrong_side":
            rows[0]["isBuyer"] = False
        elif damage == "duplicate":
            rows.append(dict(rows[0]))
        elif damage == "cash":
            rows[0]["quoteQty"] = "99"
        elif damage == "truncated":
            rows = []
        else:
            rows[0]["commission"] = None
        return rows

    client.get_order_trades = damaged
    before = gateway.journal.pending(scope=SCOPE)
    with pytest.raises((OpenIntentError, ValueError)):
        gateway.recover(IDENTITY)
    assert gateway.journal.pending(scope=SCOPE) == before
    assert len(client.writes) == 1


def test_competing_second_dispatches_have_one_winner(tmp_path):
    gateway, req, client, _ = setup(tmp_path)
    gateway.submit_first(req)
    barrier = threading.Barrier(2)
    client.account_hook = lambda: barrier.wait(timeout=3)
    failures = []

    def submit():
        try:
            gateway.submit_second(IDENTITY, amount="1")
        except BaseException as exc:
            failures.append(exc)

    threads = [threading.Thread(target=submit) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert all(not thread.is_alive() for thread in threads)
    assert len(failures) == 1 and isinstance(failures[0], OpenIntentError)
    assert len(client.writes) == 2
    assert gateway.journal.pending(scope=SCOPE)[1]["phase"] == "SECOND_TERMINAL"


def test_recovery_does_not_create_missing_storage(tmp_path):
    gateway, _, client, _ = setup(tmp_path)
    gateway.journal.journal.path.unlink()
    with pytest.raises(OpenIntentError, match="no matching"):
        gateway.recover(IDENTITY)
    assert client.queries == [] and client.writes == []
    assert not gateway.journal.journal.path.exists()


def test_opening_rechecks_execution_enrollment_after_account_preflight(tmp_path):
    gateway, req, client, control = setup(tmp_path)
    storage = BinanceExecutionStorage(gateway.journal.journal, control)
    client.account_hook = storage.enrollment_path.unlink
    with pytest.raises(OpenIntentError):
        gateway.submit_first(req)
    assert client.writes == []
    assert gateway.journal.pending(scope=SCOPE) is None


@pytest.mark.parametrize("after_prepare", [False, True])
def test_storage_loss_inside_opening_guard_never_creates_or_dispatches(
    tmp_path, monkeypatch, after_prepare
):
    gateway, req, client, control = setup(tmp_path)
    original = SpotRoundtripJournal.prepare
    storage = BinanceExecutionStorage(gateway.journal.journal, control)

    def interrupted(journal, request, *, scope, create, opening_admission):
        assert create is False
        if after_prepare:
            revision = original(
                journal,
                request,
                scope=scope,
                create=create,
                opening_admission=opening_admission,
            )
            storage.enrollment_path.unlink()
            return revision
        journal.journal.path.rename(tmp_path / "retained.sqlite3")
        return original(
            journal,
            request,
            scope=scope,
            create=create,
            opening_admission=opening_admission,
        )

    monkeypatch.setattr(SpotRoundtripJournal, "prepare", interrupted)
    with pytest.raises(ValueError):
        gateway.submit_first(req)
    assert client.writes == []
    if after_prepare:
        assert gateway.journal.pending(scope=SCOPE)[1]["phase"] == "FIRST_UNKNOWN"
    else:
        assert not gateway.journal.journal.path.exists()


def test_second_principal_rejects_foreign_wallet_inventory_before_account_access(
    tmp_path,
):
    gateway, req, client, _ = setup(tmp_path)
    gateway.submit_first(req)
    client.account_hook = lambda: pytest.fail(
        "invalid principal must not query account"
    )
    with pytest.raises(OpenIntentError, match="owned receipts"):
        gateway.submit_second(IDENTITY, amount="2")
    assert len(client.writes) == 1


def test_scoped_account_request_rejects_rotation_before_native_transport(monkeypatch):
    client = BinanceClient("offline-key", "offline-secret", market_type="spot")
    try:
        scope = client.execution_scope()
        monkeypatch.setattr(
            client.session, "request", lambda *a, **k: pytest.fail("network forbidden")
        )
        client.api_key = "changed-offline-key"
        with pytest.raises(BinanceAPIError, match="scope"):
            client.get_account(expected_scope=scope)
    finally:
        client.session.close()


def test_scoped_account_request_reaches_transport_with_original_binding(monkeypatch):
    client = BinanceClient("offline-key", "offline-secret", market_type="spot")
    try:
        scope = client.execution_scope()
        seen = []

        def transport(method, path, params, **kwargs):
            seen.append((method, path, params, kwargs))
            return {"canTrade": True, "balances": []}

        monkeypatch.setattr(client, "_request_dict", transport)
        assert client.get_account(expected_scope=scope)["canTrade"]
        assert seen == [
            (
                "GET",
                "/api/v3/account",
                {},
                {"signed": True, "label": "account", "expected_scope": scope},
            )
        ]
    finally:
        client.session.close()


def test_missing_control_database_preserves_only_receipt_owned_reduction(tmp_path):
    gateway, req, client, control = setup(tmp_path)
    gateway.submit_first(req)
    control.ledger_path.rename(tmp_path / "retained-runtime.sqlite3")
    assert gateway.submit_second(IDENTITY, amount="1")["phase"] == "SECOND_TERMINAL"
    assert len(client.writes) == 2
    assert not control.ledger_path.exists()


def test_lost_close_lock_rejects_second_leg_without_recreating_it(tmp_path):
    gateway, req, client, control = setup(tmp_path)
    gateway.submit_first(req)
    control.close_lock_path.unlink()
    with pytest.raises((OSError, RuntimeError)):
        gateway.submit_second(IDENTITY, amount="1")
    assert len(client.writes) == 1
    assert not control.close_lock_path.exists()
    assert gateway.journal.pending(scope=SCOPE)[1]["phase"] == "FIRST_TERMINAL"


def test_close_timeout_matches_enrolled_control_contract(tmp_path):
    gateway, _, _, _ = setup(tmp_path)
    with pytest.raises(OpenIntentError, match="budget"):
        replace(gateway, close_lock_timeout_seconds=0.5)


def test_known_second_side_external_fee_rejects_before_first_submission(tmp_path):
    gateway, req, client, _ = setup(tmp_path)
    client.schedule = replace(
        SCHEDULE, discount=SpotCommissionDiscount(True, True, "BTC", Fraction(1, 4))
    )
    with pytest.raises(OpenIntentError, match="external fee"):
        gateway.submit_first(req)
    assert client.writes == []
    assert gateway.journal.pending(scope=SCOPE) is None


def _cancel_recover_complete(gateway, original, client, index):
    req = replace(original, operation_id=f"{index + 1:029x}")
    client.req, client.failure = req, KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        gateway.submit_first(req)
    client.failure = None
    gateway.recover(req.operation_id)
    gateway.submit_second(req.operation_id, amount="1")
    revision, _ = gateway.journal.pending(scope=SCOPE)
    gateway.journal.complete(req.operation_id, scope=SCOPE, expected_revision=revision)
    return req.operation_id


def test_interrupted_pairs_reuse_their_own_native_receipts_across_cycles(tmp_path):
    gateway, original, client, _ = setup(tmp_path)
    ids = [_cancel_recover_complete(gateway, original, client, i) for i in range(3)]
    states = [gateway.journal.operation(op, scope=SCOPE) for op in ids]
    orders = [state[leg] for state in states for leg in ("first", "second")]
    assert len({order["orderId"] for order in orders}) == 6
    assert len({order["fills"][0]["tradeId"] for order in orders}) == 6
    assert len(client.writes) == 6


@pytest.mark.skipif(
    __import__("os").name != "nt", reason="Windows handle-lifetime observation"
)
def test_repeated_cancel_recovery_releases_owned_locks_and_native_handles(
    tmp_path, record_testsuite_property
):
    import ctypes
    from ctypes import wintypes
    from simple_ai_trading import runtime_control

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessHandleCount.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel.GetProcessHandleCount.restype = wintypes.BOOL

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in (
                "peak_working",
                "working",
                "peak_paged",
                "paged",
                "peak_nonpaged",
                "nonpaged",
                "pagefile",
                "peak_pagefile",
                "private",
            )
        ]

    kernel.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(Counters),
        wintypes.DWORD,
    ]
    kernel.K32GetProcessMemoryInfo.restype = wintypes.BOOL

    def handles():
        count = wintypes.DWORD()
        assert kernel.GetProcessHandleCount(
            kernel.GetCurrentProcess(), ctypes.byref(count)
        )
        return count.value

    def private_bytes():
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        assert kernel.K32GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return counters.private

    gateway, original, client, _ = setup(tmp_path)
    observations = []
    for index in range(24):
        _cancel_recover_complete(gateway, original, client, index)
        if index >= 3:
            observations.append(
                (handles(), len(runtime_control._LOCAL_LOCKS), private_bytes())
            )
    for label, column in (("handles", 0), ("mutexes", 1), ("private_bytes", 2)):
        for aggregate, value in (
            ("first", observations[0][column]),
            ("max", max(row[column] for row in observations)),
            ("last", observations[-1][column]),
        ):
            record_testsuite_property(f"roundtrip_lifecycle_{label}_{aggregate}", value)
    assert max(row[0] for row in observations) <= observations[0][0] + 2
    assert max(row[1] for row in observations) == observations[0][1]
    assert max(row[2] for row in observations) <= observations[0][2] + 8 * 1024**2


def test_owned_sale_rechecks_original_order_in_the_final_sdk_callback(
    tmp_path, monkeypatch
):
    gateway, req, client, control = setup(tmp_path)
    first = gateway.submit_first(req)["first"]
    control.request_stop(reason="offline-confirmed-stop")
    original = client.place_order

    def with_new_ledger_claim(*args, **kwargs):
        trade = ClosedTrade(
            id="independently-recorded",
            symbol="BTCUSDC",
            market_type="spot",
            side="LONG",
            qty=1,
            entry_price=100,
            exit_price=100,
            leverage=1,
            opened_at_ms=1,
            closed_at_ms=2,
            realized_pnl=0,
            realized_pnl_pct=0,
            dry_run=False,
            open_exchange_order_id=str(first["orderId"]),
        )
        with position_transaction(
            gateway.journal.journal, write=True, create=False
        ) as tx:
            tx.replace({"ledger.json": PositionsStore._encode([asdict(trade)])})
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "place_order", with_new_ledger_claim)
    with pytest.raises(OpenIntentError, match="reuses a recorded native identity"):
        gateway.submit_second(req.operation_id, amount="1")
    assert len(client.writes) == 1
    _, pending = gateway.journal.pending(scope=SCOPE)
    assert pending["phase"] == "SECOND_UNKNOWN" and pending["second"] is None
    assert control.snapshot().state == "stop_requested"
