from __future__ import annotations

import json
from dataclasses import asdict, replace
from decimal import Decimal
from hashlib import sha256

import pytest

from simple_ai_trading.binance_paper import BinancePaperBroker
from simple_ai_trading.positions import OpenPosition, PositionsStore


class _BookClient:
    def __init__(self, books: list[dict[str, object]]) -> None:
        self.books = list(books)
        self.calls: list[str] = []

    def get_book_ticker(self, symbol: str) -> dict[str, object]:
        self.calls.append(symbol)
        if not self.books:
            raise RuntimeError("no book response configured")
        return self.books.pop(0)


def _book(*, bid: str, bid_qty: str, ask: str, ask_qty: str) -> dict[str, object]:
    return {
        "symbol": "BTCUSDT",
        "bidPrice": bid,
        "bidQty": bid_qty,
        "askPrice": ask,
        "askQty": ask_qty,
    }


def _position(*, quantity: float = 1.0) -> OpenPosition:
    return OpenPosition(
        id="position-1",
        symbol="BTCUSDT",
        market_type="futures",
        side="LONG",
        qty=quantity,
        entry_price=100.0,
        leverage=5.0,
        opened_at_ms=1,
        notional=100.0 * quantity,
        dry_run=True,
    )


def test_broker_closes_its_journal_when_connection_setup_fails(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from simple_ai_trading import binance_paper

    closed = []

    def failed_setup(*_args):
        raise OSError("synthetic broker configuration failure")

    connection = SimpleNamespace(
        execute=failed_setup, close=lambda: closed.append(True)
    )
    monkeypatch.setattr(binance_paper.duckdb, "connect", lambda *_args: connection)

    with pytest.raises(OSError, match="broker configuration failure"):
        BinancePaperBroker(
            tmp_path / "paper.duckdb",
            _BookClient([]),
            market_type="futures",
            taker_fee_bps=10,
        )

    assert closed == [True]


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [({"entry_price": 99.0}, "entry price"), ({"entry_fees": 0.0}, "entry fees")],
)
def test_paper_broker_refuses_close_against_a_different_opening_basis(
    tmp_path,
    change,
    diagnostic,
) -> None:
    client = _BookClient(
        [
            _book(bid="99", bid_qty="4", ask="100", ask_qty="1"),
            _book(bid="99", bid_qty="1", ask="100", ask_qty="4"),
        ]
    )
    with BinancePaperBroker(
        tmp_path / "paper.duckdb",
        client,
        market_type="futures",
        taker_fee_bps=10,
    ) as broker:
        opened, _ = broker.open_position(_position())
        assert opened is not None
        before = broker.journal.reconcile(broker.venue)
        with pytest.raises(ValueError, match=diagnostic):
            broker.close_position(replace(opened, **change), reason="paper close")
        assert broker.journal.reconcile(broker.venue) == before
    assert client.calls == ["BTCUSDT"]


def test_broker_opens_and_closes_from_real_bbo_with_net_fees(tmp_path) -> None:
    client = _BookClient(
        [
            _book(bid="99", bid_qty="4", ask="100", ask_qty="1"),
            _book(bid="99", bid_qty="1", ask="100", ask_qty="4"),
        ]
    )
    store = PositionsStore(root=tmp_path / "positions")
    with BinancePaperBroker(
        tmp_path / "paper.duckdb",
        client,  # type: ignore[arg-type]
        market_type="futures",
        taker_fee_bps=10,
    ) as broker:
        opened, open_result = broker.open_position(_position())
        assert opened is not None
        store.record_open(opened)
        assert broker.reconcile_positions(store).can_open is True

        trade, close_result = broker.close_position(opened, reason="test-close")
        assert trade is not None
        store.record_close_result(opened, trade)
        reconciled = broker.reconcile_positions(store)

    assert client.calls == ["BTCUSDT", "BTCUSDT"]
    assert open_result.state == "FILLED"
    assert close_result.state == "FILLED"
    assert opened.paper_open_intent_id
    assert opened.entry_price == 100.0
    assert opened.entry_fees == pytest.approx(0.1)
    assert trade.paper_open_intent_id == opened.paper_open_intent_id
    assert trade.paper_close_intent_id
    assert trade.fees == pytest.approx(0.199)
    assert trade.realized_pnl == pytest.approx(-1.199)
    assert reconciled.ok is True
    assert reconciled.journal.inventory[0].remaining_quantity == 0


def test_paper_stop_retains_a_fill_when_its_position_projection_cannot_be_written(
    tmp_path, monkeypatch
):
    from simple_ai_trading.autonomous import close_tracked_open_positions
    from simple_ai_trading.paper_execution import paper_intent_id

    client = _BookClient(
        [
            _book(bid="99", bid_qty="4", ask="100", ask_qty="1"),
            _book(bid="99", bid_qty="1", ask="100", ask_qty="4"),
        ]
    )
    store = PositionsStore(root=tmp_path / "positions")
    with BinancePaperBroker(
        tmp_path / "paper.duckdb", client, market_type="futures", taker_fee_bps=10
    ) as broker:
        opened, _ = broker.open_position(_position())
        assert opened is not None
        store.record_open(opened)
        original_open = store.open_path.read_bytes()

        def failed_projection(*_args):
            raise PermissionError("synthetic position write unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(store, "record_close_result", failed_projection)
            failed = close_tracked_open_positions(
                store, None, "operator-stop", paper_broker=broker
            )

        assert (failed.closed, failed.failed) == (0, 1)
        assert (
            "paper close requires reconciliation of the retained fill"
            in failed.failures[0]
        )
        assert (
            broker.journal.reconcile(broker.venue).inventory[0].remaining_quantity == 0
        )
        assert store.open_path.read_bytes() == original_open
        assert not store.ledger_path.exists()

        retained_id = paper_intent_id(broker.venue, opened.id, "close", attempt=1)
        recorded = broker.journal.current(retained_id)
        evidence = broker.reconcile_positions(store)
        proof = evidence.retained_close_evidence
        assert len(proof) == 1
        assert len(evidence.position_pair_sha256) == 64
        assert proof[0].position_id == opened.id
        assert proof[0].close_intent_id == retained_id
        assert proof[0].event_sha256 == recorded.event_sha256
        assert Decimal(proof[0].filled_quantity) == recorded.cumulative_filled_quantity

        from simple_ai_trading.position_transactions import position_transaction

        with position_transaction(store.opening_intents, write=True) as transaction:
            transaction.replace({store.ledger_path.name: b"[]"})
        updated = broker.reconcile_positions(store)
        assert updated.retained_close_evidence == proof
        assert updated.position_pair_sha256 != evidence.position_pair_sha256

        retried = close_tracked_open_positions(
            store, None, "operator-stop-retry", paper_broker=broker
        )
        assert (retried.closed, retried.failed) == (0, 1)
        assert "paper-reconciliation-blocked" in retried.failures[0]
        assert client.calls == ["BTCUSDT", "BTCUSDT"]


def test_paper_reconciliation_refuses_an_ambiguous_retained_close_projection(tmp_path):
    client = _BookClient(
        [
            _book(bid="99", bid_qty="4", ask="100", ask_qty="2"),
            _book(bid="99", bid_qty="1", ask="100", ask_qty="4"),
            _book(bid="98", bid_qty="1", ask="99", ask_qty="4"),
        ]
    )
    store = PositionsStore(root=tmp_path / "positions")
    with BinancePaperBroker(
        tmp_path / "paper.duckdb", client, market_type="futures", taker_fee_bps=10
    ) as broker:
        opened, _ = broker.open_position(_position(quantity=2.0))
        assert opened is not None
        store.record_open(opened)

        first, _ = broker.close_position(opened, reason="offline first")
        assert first is not None
        remaining = store.close_result_remainder(opened, first)
        assert remaining is not None
        last, _ = broker.close_position(remaining, reason="offline second")
        assert last is not None

        observed = broker.reconcile_positions(store)

    assert not observed.ok
    assert observed.retained_close_evidence == ()
    assert "retained_close_evidence" not in observed.asdict()
    assert store.load_snapshot(strict=True) == ([opened], [])


def test_partial_close_remains_blocking_until_follow_up_close_fills(tmp_path) -> None:
    client = _BookClient(
        [
            _book(bid="99", bid_qty="4", ask="100", ask_qty="2"),
            _book(bid="99", bid_qty="1", ask="100", ask_qty="4"),
            _book(bid="98", bid_qty="1", ask="99", ask_qty="4"),
        ]
    )
    store = PositionsStore(root=tmp_path / "positions")
    with BinancePaperBroker(
        tmp_path / "paper.duckdb",
        client,  # type: ignore[arg-type]
        market_type="futures",
        taker_fee_bps=10,
    ) as broker:
        opened, _ = broker.open_position(_position(quantity=2.0))
        assert opened is not None
        store.record_open(opened)

        first_trade, first_result = broker.close_position(
            opened, reason="operator-stop"
        )
        assert first_trade is not None
        store.record_close_result(opened, first_trade)
        remaining = store.load_open()[0]
        partial_reconciliation = broker.reconcile_positions(store)

        second_trade, second_result = broker.close_position(
            remaining, reason="operator-stop-retry"
        )
        assert second_trade is not None
        store.record_close_result(remaining, second_trade)
        final_reconciliation = broker.reconcile_positions(store)

    assert first_result.state == "CLOSE_PENDING"
    assert partial_reconciliation.can_open is False
    assert partial_reconciliation.can_close is True
    assert partial_reconciliation.journal.inventory[0].remaining_quantity == Decimal(
        "1.0"
    )
    assert remaining.qty == 1.0
    assert remaining.entry_fees == pytest.approx(0.1)
    assert second_result.state == "FILLED"
    assert final_reconciliation.can_open is True
    assert final_reconciliation.journal.inventory[0].remaining_quantity == 0
    assert store.load_open() == []
    assert len(store.load_ledger()) == 2


def test_reconciliation_rejects_legacy_position_without_journal_proof(tmp_path) -> None:
    store = PositionsStore(root=tmp_path / "positions")
    store.record_open(_position())
    with BinancePaperBroker(
        tmp_path / "paper.duckdb",
        _BookClient([]),  # type: ignore[arg-type]
        market_type="futures",
        taker_fee_bps=10,
    ) as broker:
        report = broker.reconcile_positions(store)

    assert report.ok is False
    assert report.can_open is False
    assert report.can_close is False
    assert report.position_errors == ("paper_position_intent_missing:position-1",)


def test_reconciliation_detects_journal_inventory_missing_from_position_ledger(
    tmp_path,
) -> None:
    client = _BookClient([_book(bid="99", bid_qty="4", ask="100", ask_qty="1")])
    store = PositionsStore(root=tmp_path / "positions")
    with BinancePaperBroker(
        tmp_path / "paper.duckdb",
        client,  # type: ignore[arg-type]
        market_type="futures",
        taker_fee_bps=10,
    ) as broker:
        opened, result = broker.open_position(_position())
        assert opened is not None and result.state == "FILLED"
        report = broker.reconcile_positions(store)

    assert report.ok is False
    assert report.can_open is False
    assert report.can_close is False
    assert len(report.position_errors) == 1
    assert report.position_errors[0].startswith("paper_inventory_without_position:")


def test_reconciliation_keeps_inventory_evidence_when_ledger_is_invalid(
    tmp_path,
) -> None:
    client = _BookClient([_book(bid="99", bid_qty="4", ask="100", ask_qty="1")])
    store = PositionsStore(root=tmp_path)
    with BinancePaperBroker(
        tmp_path / "paper.duckdb",
        client,  # type: ignore[arg-type]
        market_type="futures",
        taker_fee_bps=10,
    ) as broker:
        opened, result = broker.open_position(_position())
        assert opened is not None and result.state == "FILLED"
        payload = {**asdict(opened), "manual_override": True}
        store.open_path.write_text(json.dumps([payload]), encoding="utf-8")
        before = store.open_path.read_bytes()
        report = broker.reconcile_positions(store)

    assert report.can_open is False and report.can_close is False
    assert report.position_errors == (
        "open_positions_entry_0_unknown_fields=manual_override",
    )
    assert report.journal.inventory[0].remaining_quantity == Decimal("1")
    assert store.open_path.read_bytes() == before
    assert not store.opening_intents.path.exists()


def test_broker_rejects_position_from_a_different_market_type(tmp_path) -> None:
    client = _BookClient([_book(bid="99", bid_qty="4", ask="100", ask_qty="1")])
    with BinancePaperBroker(
        tmp_path / "paper.duckdb",
        client,  # type: ignore[arg-type]
        market_type="spot",
        taker_fee_bps=10,
    ) as broker:
        with pytest.raises(ValueError, match="market_type"):
            broker.open_position(_position())

    assert client.calls == []


def test_reconciliation_blocks_mixed_live_and_cross_market_position_rows(
    tmp_path,
) -> None:
    store = PositionsStore(root=tmp_path / "positions")
    futures_paper = _position()
    live_spot = OpenPosition(
        id="live-position",
        symbol="BTCUSDT",
        market_type="spot",
        side="LONG",
        qty=1.0,
        entry_price=100.0,
        leverage=1.0,
        opened_at_ms=1,
        notional=100.0,
        dry_run=False,
    )
    store.record_open(futures_paper)
    store.record_open(live_spot)

    with BinancePaperBroker(
        tmp_path / "paper.duckdb",
        _BookClient([]),  # type: ignore[arg-type]
        market_type="spot",
        taker_fee_bps=10,
    ) as broker:
        report = broker.reconcile_positions(store)

    assert report.can_open is False
    assert report.can_close is False
    assert report.position_errors == (
        "paper_mode_live_position_present:live-position",
        "paper_position_market_mismatch:position-1:futures",
    )


def test_cli_reads_retained_paper_close_evidence_without_changing_the_profile(
    tmp_path, capsys
):
    from simple_ai_trading import entrypoint

    reference = _BookClient(
        [
            _book(bid="99", bid_qty="4", ask="100", ask_qty="1"),
            _book(bid="99", bid_qty="1", ask="100", ask_qty="4"),
        ]
    )
    store = PositionsStore(tmp_path)
    journal = tmp_path / "paper_execution.duckdb"
    with BinancePaperBroker(
        journal, reference, market_type="futures", taker_fee_bps=10
    ) as broker:
        opened, _ = broker.open_position(_position())
        assert opened is not None
        store.record_open(opened)
        trade, _ = broker.close_position(opened, reason="offline evidence")
        assert trade is not None
        expected = broker.reconcile_positions(store)
    originals = {path: path.read_bytes() for path in (store.open_path, journal)}
    args = ["positions", "--data-dir", str(store.root), "--paper-recovery", "futures"]

    assert entrypoint.main(args) == 0

    result = capsys.readouterr()
    assert result.err == ""
    report = json.loads(result.out)
    assert report["status"] == "retained_close_evidence"
    assert report["position_pair_sha256"] == expected.position_pair_sha256
    assert (
        report["retained_closes"][0]["close_intent_id"] == trade.paper_close_intent_id
    )
    assert (
        report["retained_closes"][0]["event_sha256"]
        == expected.retained_close_evidence[0].event_sha256
    )
    assert {path: path.read_bytes() for path in originals} == originals
    assert not store.ledger_path.exists()
    assert reference.calls == ["BTCUSDT", "BTCUSDT"]


def test_cli_paper_recovery_does_not_create_a_missing_journal(tmp_path, capsys):
    from simple_ai_trading import entrypoint

    store = PositionsStore(tmp_path)
    store.record_open(_position())
    args = ["positions", "--data-dir", str(store.root), "--paper-recovery", "futures"]

    assert entrypoint.main(args) == 2

    output = capsys.readouterr()
    assert json.loads(output.err)["status"] == "unavailable"
    assert output.out == ""
    assert not (tmp_path / "paper_execution.duckdb").exists()


def test_cli_paper_recovery_keeps_an_uninitialized_journal_unchanged(tmp_path, capsys):
    from contextlib import closing

    import duckdb
    from simple_ai_trading import entrypoint

    journal = tmp_path / "paper_execution.duckdb"
    with closing(duckdb.connect(str(journal))) as connection:
        connection.execute("CREATE TABLE unrelated_record (label VARCHAR)")
    raw = journal.read_bytes()
    args = ["positions", "--data-dir", str(tmp_path), "--paper-recovery", "futures"]

    assert entrypoint.main(args) == 2

    result = capsys.readouterr()
    assert json.loads(result.err)["status"] == "unavailable"
    assert journal.read_bytes() == raw


def test_paper_recovery_preserves_a_journal_held_by_the_original_writer(
    tmp_path, capsys
):
    from simple_ai_trading import entrypoint

    client = _BookClient([])
    journal = tmp_path / "paper_execution.duckdb"
    args = ["positions", "--data-dir", str(tmp_path), "--paper-recovery", "futures"]
    with BinancePaperBroker(
        journal, client, market_type="futures", taker_fee_bps=10
    ) as broker:
        assert entrypoint.main(args) == 2
        assert json.loads(capsys.readouterr().err)["status"] == "unavailable"
        assert broker.journal.reconcile(broker.venue).ok

    assert entrypoint.main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "consistent"
    assert not client.calls


def test_paper_recovery_reports_prepared_projection_without_replaying_it(
    tmp_path, monkeypatch, capsys
):
    from simple_ai_trading import entrypoint, position_transactions

    client = _BookClient(
        [
            _book(bid="99", bid_qty="4", ask="100", ask_qty="1"),
            _book(bid="99", bid_qty="1", ask="100", ask_qty="4"),
        ]
    )
    store = PositionsStore(tmp_path)
    journal = tmp_path / "paper_execution.duckdb"
    with BinancePaperBroker(
        journal, client, market_type="futures", taker_fee_bps=10
    ) as broker:
        opened, _ = broker.open_position(_position())
        assert opened is not None
        store.record_open(opened)
        trade, _ = broker.close_position(opened, reason="offline recovery")
        assert trade is not None
    real_write = position_transactions.write_bytes_atomic

    def fail_closed_projection(path, body):
        if path == store.ledger_path:
            raise OSError("synthetic closed projection failure")
        real_write(path, body)

    with monkeypatch.context() as patch:
        patch.setattr(
            position_transactions, "write_bytes_atomic", fail_closed_projection
        )
        with pytest.raises(ValueError, match="storage is unavailable"):
            store.record_close(trade)
    originals = {
        path: path.read_bytes()
        for path in (store.open_path, journal, store.opening_intents.path)
    }

    args = ["positions", "--data-dir", str(store.root), "--paper-recovery", "futures"]
    assert entrypoint.main(args) == 2

    result = capsys.readouterr()
    assert result.out == ""
    unavailable = json.loads(result.err)
    assert unavailable["status"] == "unavailable"
    assert unavailable["position_errors"] == 1
    assert unavailable["position_recovery_pending"] is True
    assert unavailable["retained_closes"] == []
    assert {path: path.read_bytes() for path in originals} == originals
    assert not store.ledger_path.exists()
    assert client.calls == ["BTCUSDT", "BTCUSDT"]


def test_reconciliation_rejects_position_bound_to_the_wrong_outcome(tmp_path):
    from dataclasses import replace

    reference = _BookClient([_book(bid="99", bid_qty="4", ask="100", ask_qty="1")])
    store = PositionsStore(tmp_path)
    with BinancePaperBroker(
        tmp_path / "paper_execution.duckdb",
        reference,
        market_type="futures",
        taker_fee_bps=10,
    ) as broker:
        opened, _ = broker.open_position(_position())
        assert opened is not None
        store.record_open(replace(opened, side="SHORT"))
        report = broker.reconcile_positions(store)
    assert report.position_errors == ("paper_position_outcome_mismatch:position-1",)
    assert not report.can_close


def test_paper_recovery_reports_consistency_and_rejects_report_options(
    tmp_path, capsys
):
    from simple_ai_trading import entrypoint
    from simple_ai_trading.binance_paper import inspect_binance_paper_positions

    database = tmp_path / "paper_execution.duckdb"
    store = PositionsStore(tmp_path)
    with BinancePaperBroker(
        database, _BookClient([]), market_type="futures", taker_fee_bps=10
    ):
        pass
    previous = database.read_bytes()
    args = ["positions", "--data-dir", str(tmp_path), "--paper-recovery", "futures"]
    assert entrypoint.main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "consistent"

    assert entrypoint.main([*args, "--stats"]) == 2
    assert "Select one position report" in capsys.readouterr().err
    with pytest.raises(ValueError, match="market_type"):
        inspect_binance_paper_positions(store, database, market_type="margin")
    assert database.read_bytes() == previous


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"owner": "external"}, "paper_position_owner_unverified"),
        ({"id": "second"}, "paper_position_intent_duplicated"),
        ({"symbol": "ETHUSDT"}, "paper_position_symbol_mismatch"),
        ({"qty": 0.5}, "paper_position_quantity_mismatch"),
    ],
)
def test_paper_recovery_refuses_inconsistent_local_inventory(tmp_path, change, error):
    from dataclasses import replace

    client = _BookClient([_book(bid="99", bid_qty="4", ask="100", ask_qty="1")])
    store = PositionsStore(tmp_path)
    with BinancePaperBroker(
        tmp_path / "paper_execution.duckdb",
        client,
        market_type="futures",
        taker_fee_bps=10,
    ) as broker:
        opened, _ = broker.open_position(_position())
        assert opened is not None
        store.record_open(opened)
        store.record_open(replace(opened, **change))
        report = broker.reconcile_positions(store)
    assert any(item.startswith(error + ":") for item in report.position_errors)
    assert not report.retained_close_evidence
    assert not report.can_open
    assert client.calls == ["BTCUSDT"]


@pytest.mark.parametrize(
    ("journal_state", "expected_code", "evidence"),
    [
        ("empty", 0, "tracked_positions=0"),
        ("pending", 2, "blocking:1"),
        ("unprojected", 2, "inventory:1"),
        ("damaged-file", 2, "paper journal unavailable"),
        ("damaged-event", 2, "errors:1"),
    ],
)
def test_ownerless_paper_stop_requires_original_journal_flatness(
    tmp_path, capsys, journal_state, expected_code, evidence
):
    from simple_ai_trading import entrypoint
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPED
    from simple_ai_trading.paper_execution import PaperOrderIntent

    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_STOPPED, execution="paper")
    database = tmp_path / "paper_execution.duckdb"
    client = _BookClient([_book(bid="99", bid_qty="4", ask="100", ask_qty="1")])
    if journal_state == "damaged-file":
        database.write_bytes(b"not a duckdb database")
    else:
        with BinancePaperBroker(
            database, client, market_type="futures", taker_fee_bps=10
        ) as broker:
            if journal_state in {"pending", "damaged-event"}:
                broker.journal.record_intent(
                    PaperOrderIntent(
                        intent_id="paper-pending",
                        venue="binance-futures",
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
            if journal_state == "unprojected":
                opened, _ = broker.open_position(_position())
                assert opened is not None
            if journal_state == "pending":
                with pytest.raises(ValueError, match="'blocking_intent_count': 1"):
                    broker.open_position(_position())
                assert client.calls == []
            if journal_state == "damaged-event":
                broker.connection.execute(
                    "UPDATE paper_order_event SET cumulative_filled_quantity='invalid'"
                )
    before = database.read_bytes()
    public_calls = list(client.calls)
    args = ["autonomous", "stop", "--data-dir", str(tmp_path)]

    assert entrypoint.main(args) == expected_code

    output = capsys.readouterr()
    assert evidence in (output.err if expected_code else output.out)
    assert marker.state() == ("STOPPING" if expected_code else STATE_STOPPED)
    assert database.read_bytes() == before
    assert client.calls == public_calls
    assert not (tmp_path / "open_positions.json").exists()
    if expected_code:
        assert entrypoint.main(args) == 2
        retry = capsys.readouterr()
        assert evidence in retry.err
        assert marker.state() == "STOPPING"
        assert database.read_bytes() == before
    if journal_state == "damaged-event":
        inspect = [
            "positions",
            "--data-dir",
            str(tmp_path),
            "--paper-recovery",
            "futures",
        ]
        assert entrypoint.main(inspect) == 2
        report = json.loads(capsys.readouterr().err)
        assert report["status"] == "unavailable"
        assert report["journal_errors"] == 1
        assert report["retained_closes"] == []


def _retained_paper_close_fixture(tmp_path, quantity):
    store = PositionsStore(tmp_path)
    journal = tmp_path / "paper_execution.duckdb"
    client = _BookClient(
        [
            _book(bid="99", bid_qty="4", ask="100", ask_qty="2"),
            _book(bid="99", bid_qty="1", ask="100", ask_qty="4"),
        ]
    )
    with BinancePaperBroker(
        journal, client, market_type="futures", taker_fee_bps=10
    ) as broker:
        opened, _ = broker.open_position(_position(quantity=quantity))
        assert opened is not None
        store.record_open(opened)
        expected, _ = broker.close_position(opened, reason="lost projection")
        assert expected is not None
        report = broker.reconcile_positions(store)
    assert report.position_pair_sha256
    (evidence,) = report.retained_close_evidence
    kwargs = dict(
        market_type="futures",
        close_intent_id=evidence.close_intent_id,
        expected_position_pair_sha256=report.position_pair_sha256,
        expected_event_sha256=evidence.event_sha256,
    )
    return store, journal, client, expected, kwargs


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [({"entry_price": 99.0}, "entry price"), ({"entry_fees": 0.0}, "entry fees")],
)
def test_retained_paper_close_application_qualifies_the_opening_basis(
    tmp_path,
    change,
    diagnostic,
) -> None:
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPING
    from simple_ai_trading.binance_paper import inspect_binance_paper_positions
    from simple_ai_trading.paper_close_recovery import apply_paper_close_recovery

    store, journal, client, _, kwargs = _retained_paper_close_fixture(tmp_path, 2.0)
    (position,), _ = store.load_snapshot(strict=True)
    store.record_open(replace(position, **change))
    review = inspect_binance_paper_positions(store, journal, market_type="futures")
    assert review.position_pair_sha256
    assert len(review.retained_close_evidence) == 1
    kwargs["expected_position_pair_sha256"] = review.position_pair_sha256

    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_STOPPING, execution="paper")
    before = {path: path.read_bytes() for path in (journal, store.open_path)}
    with pytest.raises(ValueError, match=diagnostic):
        apply_paper_close_recovery(store, **kwargs)
    assert {path: path.read_bytes() for path in before} == before
    assert not store.ledger_path.exists()
    assert marker.state() == STATE_STOPPING
    assert client.calls == ["BTCUSDT", "BTCUSDT"]


@pytest.mark.parametrize("quantity", [1.0, 2.0])
def test_explicit_paper_close_application_is_source_bound_and_idempotent(
    tmp_path, quantity
):
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPING
    from simple_ai_trading.paper_close_recovery import apply_paper_close_recovery

    store, journal, client, expected, kwargs = _retained_paper_close_fixture(
        tmp_path, quantity
    )
    before = {path: path.read_bytes() for path in (journal, store.open_path)}
    assert not store.ledger_path.exists()

    with pytest.raises(ValueError, match="paper Stop"):
        apply_paper_close_recovery(store, **kwargs)
    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_STOPPING, execution="paper")
    with pytest.raises(ValueError, match="event"):
        apply_paper_close_recovery(
            store, **{**kwargs, "expected_event_sha256": "0" * 64}
        )
    with pytest.raises(ValueError, match="position pair"):
        apply_paper_close_recovery(
            store, **{**kwargs, "expected_position_pair_sha256": "0" * 64}
        )
    assert {path: path.read_bytes() for path in before} == before
    assert not store.ledger_path.exists()

    assert apply_paper_close_recovery(store, **kwargs) == "applied"

    remaining, closed = store.load_snapshot(strict=True)
    (trade,) = closed
    assert "paper_recovery_sha256" not in expected.ledger_payload()
    assert (
        trade.ledger_payload()["paper_recovery_sha256"] == trade.paper_recovery_sha256
    )
    assert trade.paper_close_intent_id == expected.paper_close_intent_id
    assert trade.qty == expected.qty
    assert trade.exit_price == expected.exit_price
    assert trade.fees == expected.fees
    assert trade.closed_at_ms == expected.closed_at_ms
    assert trade.realized_pnl == expected.realized_pnl
    assert [item.qty for item in remaining] == ([1.0] if quantity == 2.0 else [])
    applied = {path: path.read_bytes() for path in (*before, store.ledger_path)}
    assert apply_paper_close_recovery(store, **kwargs) == "already_applied"
    with pytest.raises(ValueError, match="different projection"):
        apply_paper_close_recovery(
            store, **{**kwargs, "expected_position_pair_sha256": "0" * 64}
        )
    assert {path: path.read_bytes() for path in applied} == applied
    assert journal.read_bytes() == before[journal]
    assert marker.state() == STATE_STOPPING
    assert client.calls == ["BTCUSDT", "BTCUSDT"]


@pytest.mark.parametrize(
    "case",
    [
        "fees",
        "adjusted_cash",
        "exit_price",
        "legacy_valid",
        "legacy_quantity",
        "legacy_realized_pnl",
    ],
)
def test_paper_close_retry_validates_recorded_accounting(tmp_path, case):
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPING
    from simple_ai_trading.paper_close_recovery import apply_paper_close_recovery
    from simple_ai_trading.position_transactions import position_transaction

    store, journal, client, _, kwargs = _retained_paper_close_fixture(tmp_path, 2.0)
    marker = AutonomousControl(tmp_path / "state.json")
    marker.write(STATE_STOPPING, execution="paper")
    assert apply_paper_close_recovery(store, **kwargs) == "applied"
    _, (trade,) = store.load_snapshot(strict=True)
    row = trade.ledger_payload()
    if case == "fees":
        row["fees"] += 0.001
    elif case == "adjusted_cash":
        row["fees"] += 0.001
        row["realized_pnl"] -= 0.001
        row["realized_pnl_pct"] = row["realized_pnl"] / (
            row["entry_price"] * row["qty"]
        )
    elif case == "exit_price":
        row["exit_price"] += 1
    else:
        identity = (
            f"{kwargs['expected_position_pair_sha256']}:"
            f"{kwargs['expected_event_sha256']}:{kwargs['close_intent_id']}"
        )
        row["paper_recovery_sha256"] = sha256(identity.encode("ascii")).hexdigest()
        if case == "legacy_quantity":
            row["qty"] += 0.1
        elif case == "legacy_realized_pnl":
            row["realized_pnl"] += 0.01
    with position_transaction(
        store.opening_intents, write=True, create=False
    ) as transaction:
        transaction.replace({store.ledger_path.name: store._encode([row])})

    paths = (journal, store.open_path, store.ledger_path, store.opening_intents.path)
    after = {path: path.read_bytes() for path in paths}
    if case == "legacy_valid":
        assert apply_paper_close_recovery(store, **kwargs) == "already_applied"
    else:
        with pytest.raises(ValueError, match="different projection"):
            apply_paper_close_recovery(store, **kwargs)
    assert {path: path.read_bytes() for path in paths} == after
    assert marker.state() == STATE_STOPPING
    assert client.calls == ["BTCUSDT", "BTCUSDT"]


@pytest.mark.parametrize("marker_change", ["resume", "renew", "resume_then_stop"])
def test_explicit_paper_close_rejects_stop_change_at_publication(
    tmp_path, monkeypatch, marker_change
):
    from simple_ai_trading.autonomous_control import (
        AutonomousControl,
        STATE_RUNNING,
        STATE_STOPPED,
    )
    from simple_ai_trading.paper_close_recovery import apply_paper_close_recovery

    store, journal, client, _, kwargs = _retained_paper_close_fixture(tmp_path, 2.0)
    control = AutonomousControl(tmp_path / "state.json")
    control.write(STATE_STOPPED, execution="paper")
    original = store.record_close_result

    def write_after_marker_change(*args, **options):
        if marker_change != "renew":
            control.write(STATE_RUNNING, execution="paper")
        if marker_change != "resume":
            control.write(STATE_STOPPED, execution="paper")
        return original(*args, **options)

    monkeypatch.setattr(store, "record_close_result", write_after_marker_change)
    paths = (journal, store.open_path, store.ledger_path, store.opening_intents.path)
    before = {path: path.read_bytes() if path.exists() else None for path in paths}
    with pytest.raises(ValueError, match="paper Stop|Paper Stop changed"):
        apply_paper_close_recovery(store, **kwargs)
    assert {
        path: path.read_bytes() if path.exists() else None for path in paths
    } == before
    assert control.state() == (
        STATE_RUNNING if marker_change == "resume" else STATE_STOPPED
    )
    assert client.calls == ["BTCUSDT", "BTCUSDT"]


def test_paper_recovery_holds_stop_interlock_only_through_position_publication(
    tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor

    from simple_ai_trading import positions
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPED
    from simple_ai_trading.paper_close_recovery import apply_paper_close_recovery
    from simple_ai_trading.runtime_control import _local_lock

    store, _, _, _, kwargs = _retained_paper_close_fixture(tmp_path, 2.0)
    control = AutonomousControl(tmp_path / "state.json")
    # An existing Stop from before marker revisions were introduced.
    control.path.write_text(
        json.dumps({"execution": "paper", "state": STATE_STOPPED, "ts_ms": 1})
    )
    lock = _local_lock(control.path.with_name(f"{control.path.name}.lock"))
    phases = []

    def can_acquire_control():
        acquired = lock.acquire(blocking=False)
        if acquired:
            lock.release()
        return acquired

    original_pair = store._record_close_pair
    original_feedback = positions._refresh_learning_after_close
    with ThreadPoolExecutor(max_workers=1) as observer:

        def record_pair(*args, **options):
            phases.append(
                (
                    "position pair",
                    observer.submit(can_acquire_control).result(timeout=3),
                )
            )
            return original_pair(*args, **options)

        def refresh_feedback(profile):
            phases.append(
                ("feedback", observer.submit(can_acquire_control).result(timeout=3))
            )
            return original_feedback(profile)

        monkeypatch.setattr(store, "_record_close_pair", record_pair)
        monkeypatch.setattr(
            positions, "_refresh_learning_after_close", refresh_feedback
        )
        assert apply_paper_close_recovery(store, **kwargs) == "applied"
    assert phases == [("position pair", False), ("feedback", True)]


def test_explicit_paper_close_rejects_pair_change_at_the_write_fence(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPING
    from simple_ai_trading.paper_close_recovery import apply_paper_close_recovery

    store, journal, client, _, kwargs = _retained_paper_close_fixture(tmp_path, 1.0)
    AutonomousControl(tmp_path / "state.json").write(STATE_STOPPING, execution="paper")
    original = store.record_close_result
    (opened,) = store.load_open(strict=True)
    competing = replace(opened, objective="updated by another local writer")
    before = journal.read_bytes()

    def race(position, trade, **options):
        store.record_open(competing)
        return original(position, trade, **options)

    monkeypatch.setattr(store, "record_close_result", race)
    with pytest.raises(ValueError, match="position pair changed"):
        apply_paper_close_recovery(store, **kwargs)
    assert store.load_snapshot(strict=True) == ([competing], [])
    assert not store.ledger_path.exists()
    assert journal.read_bytes() == before
    assert client.calls == ["BTCUSDT", "BTCUSDT"]


def test_interrupted_paper_close_application_replays_the_same_committed_receipt(
    tmp_path, monkeypatch, capsys
):
    from simple_ai_trading import entrypoint, position_transactions
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPING
    from simple_ai_trading.paper_close_recovery import apply_paper_close_recovery

    store, journal, client, original_trade, kwargs = _retained_paper_close_fixture(
        tmp_path, 1.0
    )
    AutonomousControl(tmp_path / "state.json").write(STATE_STOPPING, execution="paper")
    before = journal.read_bytes()
    write = position_transactions.write_bytes_atomic

    def fail_projection(path, body):
        if path == store.ledger_path:
            raise OSError("synthetic application interrupted in closed projection")
        write(path, body)

    with monkeypatch.context() as patch:
        patch.setattr(position_transactions, "write_bytes_atomic", fail_projection)
        with pytest.raises(ValueError, match="storage is unavailable"):
            apply_paper_close_recovery(store, **kwargs)
    assert not store.ledger_path.exists()

    pressed = ["positions", "--data-dir", str(tmp_path), "--paper-recovery", "futures"]
    assert entrypoint.main(pressed) == 2
    assert json.loads(capsys.readouterr().err)["position_recovery_pending"]
    assert not store.ledger_path.exists()
    assert entrypoint.main(["autonomous", "stop", "--data-dir", str(tmp_path)]) == 0
    assert "STOPPED" in capsys.readouterr().out

    assert apply_paper_close_recovery(store, **kwargs) == "already_applied"
    opens, trades = store.load_snapshot(strict=True)
    assert opens == []
    (closed,) = trades
    assert closed.paper_close_intent_id == original_trade.paper_close_intent_id
    assert closed.paper_recovery_sha256
    assert journal.read_bytes() == before
    assert client.calls == ["BTCUSDT", "BTCUSDT"]


def test_cli_applies_reviewed_paper_close_to_the_selected_profile(
    tmp_path, capsys, monkeypatch
):
    from simple_ai_trading import cli, entrypoint
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPING

    store, journal, client, _, kwargs = _retained_paper_close_fixture(tmp_path, 1.0)
    AutonomousControl(tmp_path / "state.json").write(STATE_STOPPING, execution="paper")
    journal_bytes = journal.read_bytes()
    options = [
        "--market",
        kwargs["market_type"],
        "--close-intent-id",
        kwargs["close_intent_id"],
        "--expected-position-pair-sha256",
        kwargs["expected_position_pair_sha256"],
        "--expected-event-sha256",
        kwargs["expected_event_sha256"],
    ]
    name = "recover-paper-close"
    explicit = [name, "--data-dir", str(tmp_path), *options]
    with pytest.raises(SystemExit) as exc:
        entrypoint.main(explicit)
    assert exc.value.code == 2
    assert "--apply" in capsys.readouterr().err
    assert not store.ledger_path.exists()

    invalid = [*explicit, "--apply", "--expected-event-sha256", "0" * 64]
    assert entrypoint.main(invalid) == 2
    assert json.loads(capsys.readouterr().err)["status"] == "unavailable"

    monkeypatch.setenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", str(tmp_path))
    assert entrypoint.main([name, "--apply", *options]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "applied"
    assert entrypoint.main([*explicit, "--apply"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "already_applied"
    legacy_args = entrypoint._parse_args([*explicit, "--apply"])
    assert cli.command_recover_paper_close(legacy_args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "already_applied"
    assert len(store.load_ledger()) == 1
    assert journal.read_bytes() == journal_bytes
    assert client.calls == ["BTCUSDT", "BTCUSDT"]


def test_paper_close_application_preserves_a_pending_signed_obligation(tmp_path):
    from dataclasses import replace

    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPING
    from simple_ai_trading.binance_execution_scope import (
        BINANCE_FUTURES_TESTNET,
        BinanceExecutionScope,
    )
    from simple_ai_trading.paper_close_recovery import apply_paper_close_recovery

    store, journal, client, _, kwargs = _retained_paper_close_fixture(tmp_path, 1.0)
    AutonomousControl(tmp_path / "state.json").write(STATE_STOPPING, execution="paper")
    scope = BinanceExecutionScope.from_api_key(
        BINANCE_FUTURES_TESTNET, "futures", "offline-placeholder"
    )
    native = replace(
        _position(), id="native", dry_run=False, open_client_order_id="sait-o-native"
    )
    store.opening_intents.prepare(native, scope=scope)
    before = {
        path: path.read_bytes()
        for path in (journal, store.open_path, store.opening_intents.path)
    }

    with pytest.raises(ValueError, match="Signed execution obligations"):
        apply_paper_close_recovery(store, **kwargs)
    assert store.opening_intents.pending_position(scope=scope) == native
    assert {path: path.read_bytes() for path in before} == before
    assert not store.ledger_path.exists()
    assert client.calls == ["BTCUSDT", "BTCUSDT"]


def test_paper_recovery_applies_separate_lots_against_successive_position_pairs(
    tmp_path,
):
    from dataclasses import replace

    from simple_ai_trading.binance_paper import inspect_binance_paper_positions
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPING
    from simple_ai_trading.paper_close_recovery import apply_paper_close_recovery

    store = PositionsStore(tmp_path)
    database = tmp_path / "paper_execution.duckdb"
    client = _BookClient([_book(bid="99", bid_qty="4", ask="100", ask_qty="4")] * 4)
    with BinancePaperBroker(
        database, client, market_type="futures", taker_fee_bps=10
    ) as broker:
        first, _ = broker.open_position(_position())
        second, _ = broker.open_position(replace(_position(), id="position-2"))
        assert first is not None and second is not None
        store.record_open(first)
        store.record_open(second)
        assert broker.close_position(first, reason="offline first")[0] is not None
        assert broker.close_position(second, reason="offline second")[0] is not None
    AutonomousControl(tmp_path / "state.json").write(STATE_STOPPING, execution="paper")

    def options(report, witness):
        return dict(
            market_type="futures",
            close_intent_id=witness.close_intent_id,
            expected_position_pair_sha256=report.position_pair_sha256,
            expected_event_sha256=witness.event_sha256,
        )

    report = inspect_binance_paper_positions(store, database, market_type="futures")
    first_witness, second_witness = report.retained_close_evidence
    journal_before = database.read_bytes()
    assert (
        apply_paper_close_recovery(store, **options(report, first_witness)) == "applied"
    )

    with pytest.raises(ValueError, match="position pair differs"):
        apply_paper_close_recovery(store, **options(report, second_witness))

    refreshed = inspect_binance_paper_positions(store, database, market_type="futures")
    assert refreshed.retained_close_evidence == (second_witness,)
    assert (
        apply_paper_close_recovery(store, **options(refreshed, second_witness))
        == "applied"
    )
    opens, trades = store.load_snapshot(strict=True)
    assert opens == []
    assert [item.paper_close_intent_id for item in trades] == [
        first_witness.close_intent_id,
        second_witness.close_intent_id,
    ]
    assert database.read_bytes() == journal_before
    assert client.calls == ["BTCUSDT"] * 4


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ({"market_type": "margin"}, "market_type"),
        ({"close_intent_id": "unqualified ID"}, "intent ID"),
        ({"expected_position_pair_sha256": "bad"}, "position pair SHA"),
        ({"expected_event_sha256": "bad"}, "event SHA"),
    ],
)
def test_paper_application_rejects_malformed_arguments_before_opening_storage(
    tmp_path, replacement, message
):
    from simple_ai_trading.paper_close_recovery import apply_paper_close_recovery

    store = PositionsStore(tmp_path)
    options = dict(
        market_type="futures",
        close_intent_id="paper-close",
        expected_position_pair_sha256="0" * 64,
        expected_event_sha256="1" * 64,
    )
    with pytest.raises(ValueError, match=message):
        apply_paper_close_recovery(store, **{**options, **replacement})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("damage", ["missing-event", "invalid-hash"])
def test_paper_application_retains_the_original_pair_when_the_event_is_unverifiable(
    tmp_path, damage
):
    from contextlib import closing

    import duckdb
    from simple_ai_trading.autonomous_control import AutonomousControl, STATE_STOPPING
    from simple_ai_trading.paper_close_recovery import apply_paper_close_recovery

    store, journal, client, _, options = _retained_paper_close_fixture(tmp_path, 1.0)
    AutonomousControl(tmp_path / "state.json").write(STATE_STOPPING, execution="paper")
    if damage == "missing-event":
        options["close_intent_id"] = "paper-close-not-in-original-journal"
        message = "event is unavailable"
    else:
        with closing(duckdb.connect(str(journal))) as connection:
            connection.execute(
                "UPDATE paper_order_event SET event_sha256 = ? WHERE intent_id = ?",
                ["0" * 64, options["close_intent_id"]],
            )
        message = "failed integrity checks"
    original = {path: path.read_bytes() for path in (journal, store.open_path)}

    with pytest.raises(ValueError, match=message):
        apply_paper_close_recovery(store, **options)
    assert {path: path.read_bytes() for path in original} == original
    assert not store.ledger_path.exists()
    assert client.calls == ["BTCUSDT", "BTCUSDT"]


def test_recovery_projects_short_pnl_and_allocates_the_existing_entry_fee():
    from dataclasses import replace

    from simple_ai_trading.binance_paper import project_paper_close

    position = replace(_position(quantity=2.0), side="SHORT", entry_fees=2.0)
    trade = project_paper_close(
        position,
        opening_intent_id="paper-short-open",
        close_intent_id="paper-short-close",
        filled_quantity=Decimal("1"),
        average_fill_price=Decimal("90"),
        fee_quote=Decimal("0.5"),
        execution_time_ms=12,
        state="CLOSE_PENDING",
        reason="offline Short close",
    )
    assert trade.side == "SHORT"
    assert trade.fees == 1.5
    assert trade.realized_pnl == 8.5
    assert trade.realized_pnl_pct == 0.085
    assert trade.closed_at_ms == 12


def test_paper_stop_reports_bounded_counts_for_damaged_retained_evidence(tmp_path):
    from types import SimpleNamespace

    from simple_ai_trading.autonomous import close_tracked_open_positions
    from simple_ai_trading.binance_paper import PaperPositionReconciliation
    from simple_ai_trading.paper_execution import PaperReconciliationReport

    store = PositionsStore(tmp_path)
    store.record_open(_position())
    private_marker = "synthetic-private-retained-identifier"
    error_codes = tuple(
        f"paper_position_symbol_mismatch:{private_marker}-{index}-{'x' * 1024}"
        for index in range(64)
    )
    journal = PaperReconciliationReport(
        venue="binance-futures",
        inventory=(),
        blocking_intent_ids=(private_marker,),
        integrity_errors=(f"event_hash_mismatch:{private_marker}",),
        ownership_errors=(),
    )
    report = PaperPositionReconciliation(
        venue="binance-futures", journal=journal, position_errors=error_codes
    )
    broker = SimpleNamespace(reconcile_positions=lambda selected: report)

    outcome = close_tracked_open_positions(
        store, None, "offline Stop", paper_broker=broker
    )

    (diagnostic,) = outcome.failures
    assert outcome.closed == 0 and outcome.failed == 1
    assert "paper_position_symbol_mismatch" in diagnostic
    assert "'position_error_count': 64" in diagnostic
    assert "'blocking_intent_count': 1" in diagnostic
    assert private_marker not in diagnostic
    assert len(diagnostic.encode("utf-8")) < 1024
    assert len(report.asdict()["position_errors"]) == 64
