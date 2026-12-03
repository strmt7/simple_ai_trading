from __future__ import annotations

import json
from dataclasses import asdict
from decimal import Decimal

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
