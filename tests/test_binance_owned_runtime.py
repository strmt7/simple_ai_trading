"""Real local authority and synthetic native acknowledgments; no network."""

from contextlib import closing
from dataclasses import replace
import sqlite3

import pytest

from simple_ai_trading.api import BinanceAPIError
from simple_ai_trading.binance_execution_scope import (
    BINANCE_SPOT_TESTNET,
    BinanceExecutionScope,
)
from simple_ai_trading.binance_execution_storage import BinanceExecutionStorage
from simple_ai_trading.binance_open_intents import (
    BinanceOpenIntentJournal,
    OpenIntentError,
)
from simple_ai_trading.binance_owned_execution import (
    _submit_open_position,
    _submit_close_position,
    close_trade_template,
    submit_durable_open,
    submit_durable_close,
)
from simple_ai_trading.binance_runtime_control import (
    BINANCE_RUNTIME_LEASE_ENV,
    BinanceRuntimeControl,
)
from simple_ai_trading.positions import OpenPosition, PositionsStore

SCOPE = BinanceExecutionScope.from_api_key(
    BINANCE_SPOT_TESTNET, "spot", "offline-runtime-fence"
)


def position(**changes):
    return replace(
        OpenPosition(
            id="runtime-one",
            symbol="BTCUSDT",
            market_type="spot",
            side="LONG",
            qty=0.001,
            entry_price=50000,
            leverage=1,
            opened_at_ms=1,
            notional=50,
            dry_run=False,
            open_client_order_id="sait-o-runtimeone",
        ),
        **changes,
    )


class Venue:
    def __init__(self, store):
        self.store, self.writes, self.failure = store, [], None

    def execution_scope(self):
        return SCOPE

    def place_order(self, symbol, side, quantity, **options):
        if side == "BUY":
            assert (
                self.store.opening_intents.entry_block_reason()
                == "unresolved_opening_intents=1"
            )
        self.writes.append(side)
        if self.failure:
            raise self.failure
        return {
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "status": "FILLED",
            "orderId": len(self.writes),
            "clientOrderId": options["client_order_id"],
            "executedQty": str(quantity),
            "cummulativeQuoteQty": str(quantity * 50000),
            "fills": [
                {
                    "qty": str(quantity),
                    "price": "50000",
                    "commission": "0",
                    "commissionAsset": "BTC" if side == "BUY" else "USDT",
                    "tradeId": len(self.writes),
                }
            ],
        }

    def get_order(self, *args, **options):
        raise BinanceAPIError("synthetic unresolved receipt")


def test_persisted_stop_rejects_before_unknown_even_without_caller_guard(tmp_path):
    store = PositionsStore(tmp_path)
    control = BinanceRuntimeControl(tmp_path / "binance_runtime_control.sqlite3")
    control.provision_storage()
    venue = Venue(store)
    with pytest.raises(OpenIntentError, match="runtime"):
        submit_durable_open(venue, position(), store)
    assert venue.writes == [] and not store.opening_intents.path.exists()
    assert control.snapshot().state == "stop_requested"


@pytest.mark.parametrize(
    "damage",
    [
        "lease",
        "stop",
        "pause",
        "journal",
        "replacement",
        "uuid",
        "marker",
        "controller",
    ],
)
def test_opening_requires_current_lease_and_both_enrollments(
    tmp_path, monkeypatch, enrolled_binance_runtime, damage
):
    store = PositionsStore(tmp_path)
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    binding = BinanceExecutionStorage(store.opening_intents, authority.control)
    if damage == "lease":
        monkeypatch.delenv(BINANCE_RUNTIME_LEASE_ENV)
    elif damage == "stop":
        authority.control.request_stop(reason="synthetic stop")
    elif damage == "pause":
        authority.control.set_paused(True, reason="synthetic pause")
    elif damage in {"journal", "replacement"}:
        body = store.opening_intents.path.read_bytes()
        store.opening_intents.path.rename(tmp_path / "retained.sqlite3")
        if damage == "replacement":
            store.opening_intents.path.write_bytes(body)
    elif damage == "uuid":
        with closing(sqlite3.connect(store.opening_intents.path)) as connection:
            connection.execute("DELETE FROM runtime_storage_enrollment")
            connection.commit()
    elif damage == "marker":
        binding.enrollment_path.unlink()
    else:
        authority.control.ledger_path.unlink()
    venue = Venue(store)
    with pytest.raises(OpenIntentError):
        submit_durable_open(venue, position(), store)
    assert venue.writes == [] and store.load_open() == []


def test_default_session_authority_and_explicit_authority_publish_owned_inventory(
    tmp_path, enrolled_binance_runtime
):
    store = PositionsStore(tmp_path)
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    venue = Venue(store)
    first = submit_durable_open(venue, position(), store)
    second = submit_durable_open(
        venue,
        position(id="runtime-two", open_client_order_id="sait-o-runtimetwo"),
        store,
        interlock=authority,
    )
    assert store.load_open() == [first.position, second.position]
    assert venue.writes == ["BUY", "BUY"]


@pytest.mark.parametrize(
    ("leg", "identity", "symbol", "error"),
    [
        ("entry", "order", "BTCUSDT", "order identity belongs"),
        ("entry", "trade", "BTCUSDT", "trade identity belongs"),
        ("close", "order", "BTCUSDT", "order identity belongs"),
        ("close", "trade", "BTCUSDT", "trade identity belongs"),
        ("close", "both", "ETHUSDT", None),
    ],
)
def test_native_open_accounts_for_identities_from_both_position_ledgers(
    tmp_path, enrolled_binance_runtime, leg, identity, symbol, error
):
    store = PositionsStore(tmp_path)
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    requested = position(
        id="runtime-two",
        symbol=symbol,
        open_client_order_id="sait-o-runtimetwo",
    )
    reused = 1 if leg == "entry" else 2

    class ConflictingVenue(Venue):
        def place_order(self, symbol, side, quantity, **options):
            response = super().place_order(symbol, side, quantity, **options)
            if options["client_order_id"] == requested.open_client_order_id:
                if identity in {"order", "both"}:
                    response["orderId"] = reused
                if identity in {"trade", "both"}:
                    response["fills"][0]["tradeId"] = reused
            return response

    venue = ConflictingVenue(store)
    opened = submit_durable_open(venue, position(), store, interlock=authority).position
    if leg == "close":
        submit_durable_close(
            venue,
            opened,
            close_trade_template(opened, 50000, "fixture"),
            store,
            reduce_only=False,
            interlock=authority,
        )
    before_open = store.open_path.read_bytes()
    before_closed = (
        store.ledger_path.read_bytes() if store.ledger_path.exists() else None
    )
    if error is None:
        recorded = submit_durable_open(
            venue, requested, store, interlock=authority
        ).position
        assert store.load_open(strict=True) == [recorded]
        (closed,) = store.load_ledger(strict=True)
        assert recorded.open_exchange_order_id == closed.close_exchange_order_id
        assert store.opening_intents.entry_block_reason() is None
    else:
        with pytest.raises(OpenIntentError, match=error):
            submit_durable_open(venue, requested, store, interlock=authority)
        assert store.open_path.read_bytes() == before_open
        assert (
            store.ledger_path.read_bytes() if store.ledger_path.exists() else None
        ) == before_closed
        pending = store.opening_intents.pending_position(scope=SCOPE)
        assert (
            pending is not None
            and pending.open_client_order_id == requested.open_client_order_id
        )
    assert venue.writes == (
        ["BUY", "SELL", "BUY"] if leg == "close" else ["BUY", "BUY"]
    )


def test_owned_open_pause_resume_revokes_admission_before_reservation(
    tmp_path, monkeypatch, enrolled_binance_runtime
):
    store = PositionsStore(tmp_path)
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    writer = BinanceRuntimeControl(authority.control.ledger_path)
    venue = Venue(store)
    verify = BinanceExecutionStorage.verify
    transitions = []

    def verify_then_pause(storage, *, scope):
        result = verify(storage, scope=scope)
        if not transitions:
            writer.set_paused(True, reason="operator_pause")
            transitions.append(writer.set_paused(False, reason="operator_resume"))
        return result

    monkeypatch.setattr(BinanceExecutionStorage, "verify", verify_then_pause)

    with pytest.raises(OpenIntentError, match="runtime authority") as denied:
        submit_durable_open(venue, position(), store, interlock=authority)

    assert "runtime pause epoch changed" in str(denied.value.__cause__)
    assert len(transitions) == 1 and transitions[0].paused is False
    assert not store.opening_intents.entry_block_reason()
    assert store.load_open() == []
    assert venue.writes == []
    assert submit_durable_open(venue, position(), store, interlock=authority).position
    assert venue.writes == ["BUY"]


def test_supplied_inference_epoch_blocks_stale_order_but_default_still_opens(
    tmp_path, enrolled_binance_runtime
):
    store = PositionsStore(tmp_path)
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    assert BinanceRuntimeControl.for_positions_root(str(store.root)).ledger_path == (
        authority.control.ledger_path
    )
    decision_epoch = authority.opening_pause_epoch()
    authority.control.set_paused(True, reason="operator_pause")
    authority.control.set_paused(False, reason="operator_resume")
    venue = Venue(store)

    with pytest.raises(OpenIntentError, match="runtime authority") as denied:
        submit_durable_open(
            venue,
            position(),
            store,
            interlock=authority,
            expected_pause_epoch=decision_epoch,
        )
    assert "runtime pause epoch changed" in str(denied.value.__cause__)
    assert venue.writes == [] and store.load_open() == []
    assert store.opening_intents.entry_block_reason() is None

    assert submit_durable_open(venue, position(), store).position
    assert venue.writes == ["BUY"]


@pytest.mark.parametrize(
    "damage", ["stop", "controller", "opening-marker", "capital-policy-marker"]
)
def test_owned_close_survives_opening_authority_loss(
    tmp_path, enrolled_binance_runtime, damage
):
    store = PositionsStore(tmp_path)
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    venue = Venue(store)
    opened = submit_durable_open(venue, position(), store).position
    if damage == "stop":
        authority.control.request_stop(reason="close-only")
    elif damage == "controller":
        authority.control.ledger_path.unlink()
    elif damage == "capital-policy-marker":
        from simple_ai_trading.binance_capital_policy import BinanceCapitalPolicyStore

        BinanceCapitalPolicyStore(store).enrollment_path.unlink()
    else:
        BinanceExecutionStorage(
            store.opening_intents, authority.control
        ).enrollment_path.unlink()
    closed = submit_durable_close(
        venue,
        opened,
        close_trade_template(opened, 50000, "test"),
        store,
        reduce_only=False,
    )
    assert closed.trade.qty == opened.qty and store.load_open() == []
    assert venue.writes == ["BUY", "SELL"]


@pytest.mark.parametrize("request_only", [False, True])
def test_native_close_requires_a_readable_closed_projection_before_submission(
    tmp_path, enrolled_binance_runtime, request_only
):
    from simple_ai_trading.binance_close_intents import prepare_close
    from simple_ai_trading.position_transactions import position_transaction

    store = PositionsStore(tmp_path)
    enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    venue = Venue(store)
    opened = submit_durable_open(venue, position(), store).position
    original = b'{"incomplete":'
    with position_transaction(
        store.opening_intents, write=True, create=False
    ) as transaction:
        transaction.replace({store.ledger_path.name: original})
    original_open = store.open_path.read_bytes()

    with pytest.raises(
        OpenIntentError, match="closing requires a readable position pair"
    ):
        if request_only:
            prepare_close(
                store,
                opened,
                client_id="sait-c-readablepair",
                scope=SCOPE,
                reduce_only=False,
                create=False,
            )
        else:
            submit_durable_close(
                venue,
                opened,
                close_trade_template(opened, 50000, "test"),
                store,
                reduce_only=False,
            )

    assert venue.writes == ["BUY"]
    assert store.opening_intents.entry_block_reason() is None
    assert store.open_path.read_bytes() == original_open
    assert store.ledger_path.read_bytes() == original


def test_native_close_completes_when_learning_feedback_cannot_be_written(
    tmp_path, enrolled_binance_runtime, monkeypatch, caplog
):
    from simple_ai_trading import positions

    store = PositionsStore(tmp_path)
    enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    venue = Venue(store)
    opened = submit_durable_open(venue, position(), store).position

    def denied_feedback(*_args):
        raise PermissionError("synthetic learning feedback write failure")

    with monkeypatch.context() as patch:
        patch.setattr(positions, "_persist_learning_feedback", denied_feedback)
        closed = submit_durable_close(
            venue,
            opened,
            close_trade_template(opened, 50000, "test"),
            store,
            reduce_only=False,
        )

    assert store.load_snapshot(strict=True) == ([], [closed.trade])
    assert store.opening_intents.entry_block_reason() is None
    assert venue.writes == ["BUY", "SELL"]
    assert "Learning feedback could not be refreshed" in caplog.text
    assert not store.learning_feedback_path.exists()
    assert positions.load_learning_feedback(store).closed_trades == 1


@pytest.mark.parametrize("collision", ["order", "trade"])
def test_native_close_keeps_its_intent_pending_when_acknowledgement_reuses_identity(
    tmp_path, enrolled_binance_runtime, collision
):
    store = PositionsStore(tmp_path)
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")

    class ConflictingVenue(Venue):
        def place_order(self, symbol, side, quantity, **options):
            response = super().place_order(symbol, side, quantity, **options)
            if side == "SELL":
                if collision == "order":
                    response["orderId"] = 1
                else:
                    response["fills"][0]["tradeId"] = 1
            return response

    venue = ConflictingVenue(store)
    opened = submit_durable_open(venue, position(), store, interlock=authority).position
    before = store.load_snapshot(strict=True)
    with pytest.raises(OpenIntentError, match="already recorded on an opening leg"):
        submit_durable_close(
            venue,
            opened,
            close_trade_template(opened, 50000, "conflicting acknowledgement"),
            store,
            reduce_only=False,
            interlock=authority,
        )
    assert store.load_snapshot(strict=True) == before
    assert store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"
    assert venue.writes == ["BUY", "SELL"]


def test_owned_close_is_available_after_cli_stop_retains_the_lease(
    tmp_path, monkeypatch, enrolled_binance_runtime
):
    from simple_ai_trading.autonomous import AutonomousControl, STATE_RUNNING
    from simple_ai_trading.entrypoint import main

    monkeypatch.chdir(tmp_path)
    store = PositionsStore()
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    venue = Venue(store)
    opened = submit_durable_open(venue, position(), store).position
    AutonomousControl().write(STATE_RUNNING, execution="live")

    assert main(["autonomous", "stop"]) == 0
    snapshot = authority.control.snapshot()
    assert snapshot.state == "stop_requested"
    original_lease_retained = snapshot.lease_id == authority.lease_id
    assert original_lease_retained

    closed = submit_durable_close(
        venue,
        opened,
        close_trade_template(opened, 50000, "operator-stop"),
        store,
        reduce_only=False,
        interlock=authority,
    )
    assert closed.trade.qty == opened.qty and store.load_open() == []
    assert venue.writes == ["BUY", "SELL"]


def test_lost_closing_lock_cannot_be_recreated_for_close(
    tmp_path, enrolled_binance_runtime
):
    store = PositionsStore(tmp_path)
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    venue = Venue(store)
    opened = submit_durable_open(venue, position(), store).position
    authority.control.close_lock_path.unlink()
    with pytest.raises(OpenIntentError):
        submit_durable_close(
            venue,
            opened,
            close_trade_template(opened, 50000, "test"),
            store,
            reduce_only=False,
        )
    assert venue.writes == ["BUY"] and not authority.control.close_lock_path.exists()


@pytest.mark.parametrize("after_prepare", [False, True])
def test_loss_during_admission_never_reinitializes_or_dispatches(
    tmp_path, monkeypatch, enrolled_binance_runtime, after_prepare
):
    store = PositionsStore(tmp_path)
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    original = BinanceOpenIntentJournal.prepare

    def interrupted(journal, request, *, scope, create, admission):
        assert create is False
        if after_prepare:
            original(journal, request, scope=scope, create=create, admission=admission)
            BinanceExecutionStorage(journal, authority.control).enrollment_path.unlink()
        else:
            journal.path.rename(tmp_path / "retained.sqlite3")
            original(journal, request, scope=scope, create=create, admission=admission)

    monkeypatch.setattr(BinanceOpenIntentJournal, "prepare", interrupted)
    venue = Venue(store)
    with pytest.raises(OpenIntentError):
        submit_durable_open(venue, position(), store)
    assert venue.writes == []
    if after_prepare:
        assert (
            store.opening_intents.entry_block_reason() == "unresolved_opening_intents=1"
        )
    else:
        assert not store.opening_intents.path.exists()


def test_cancel_preserves_unknown_and_releases_runtime_gate(
    tmp_path, enrolled_binance_runtime
):
    store = PositionsStore(tmp_path)
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    venue = Venue(store)
    venue.failure = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        submit_durable_open(venue, position(), store)
    assert store.opening_intents.entry_block_reason() == "unresolved_opening_intents=1"
    authority.control.request_stop(reason="after cancellation")
    assert authority.control.snapshot().state == "stop_requested"


def test_legacy_signed_shortcuts_reject_without_any_write(tmp_path):
    venue = Venue(PositionsStore(tmp_path))
    requested = position()
    with pytest.raises(OpenIntentError, match="durable"):
        _submit_open_position(venue, requested)
    with pytest.raises(OpenIntentError, match="durable"):
        _submit_close_position(
            venue,
            requested,
            close_trade_template(requested, 50000, "test"),
            reduce_only=False,
        )
    paper = replace(requested, dry_run=True)
    assert _submit_open_position(venue, paper) == paper
    assert (
        _submit_close_position(
            venue, paper, close_trade_template(paper, 50000, "test"), reduce_only=False
        ).exchange_status
        == "paper"
    )
    assert venue.writes == []


def test_opening_uses_a_private_snapshot_of_the_journaled_request(
    tmp_path, monkeypatch, enrolled_binance_runtime
):
    store = PositionsStore(tmp_path)
    enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    requested = position()
    original = BinanceOpenIntentJournal.prepare

    def mutate_caller(journal, frozen, *, scope, create, admission):
        original(journal, frozen, scope=scope, create=create, admission=admission)
        requested.qty, requested.symbol = 10, "ETHUSDT"

    monkeypatch.setattr(BinanceOpenIntentJournal, "prepare", mutate_caller)
    result = submit_durable_open(Venue(store), requested, store)
    assert result.position.qty == 0.001 and result.position.symbol == "BTCUSDT"


def test_repeated_owned_cycles_release_locks_connections_and_native_resources(
    tmp_path,
    enrolled_binance_runtime,
    process_resource_sample,
    record_testsuite_property,
):
    store = PositionsStore(tmp_path)
    authority = enrolled_binance_runtime(store, SCOPE, opening_policy_quote="USDT")
    venue = Venue(store)
    observations = []
    for index in range(24):
        assert authority.control.heartbeat(authority.lease_id)
        requested = position(
            id=f"owned-{index}", open_client_order_id=f"sait-o-owned-{index}"
        )
        opened = submit_durable_open(venue, requested, store).position
        submit_durable_close(
            venue,
            opened,
            close_trade_template(opened, 50000, "cycle"),
            store,
            reduce_only=False,
        )
        if index >= 4:
            observations.append(process_resource_sample())
    for label, column in (("handles", 0), ("mutexes", 1), ("private_bytes", 2)):
        for aggregate, value in (
            ("first", observations[0][column]),
            ("max", max(row[column] for row in observations)),
            ("last", observations[-1][column]),
        ):
            record_testsuite_property(f"owned_lifecycle_{label}_{aggregate}", value)
    assert max(row[0] for row in observations) <= observations[0][0] + 2
    assert max(row[1] for row in observations) == observations[0][1]
    assert max(row[2] for row in observations) <= observations[0][2] + 8 * 1024**2
    assert store.load_open() == [] and len(store.load_ledger()) == 24
