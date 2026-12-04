from __future__ import annotations

from decimal import Decimal

import duckdb
import pytest

from simple_ai_trading.paper_execution import (
    AggressiveTradePrint,
    BinancePaperExecutionAdapter,
    BinanceBpsFeeModel,
    BookLevel,
    PAPER_EXECUTION_SCHEMA_VERSION,
    PaperBookSnapshot,
    PaperOrderIntent,
    PaperOrderJournal,
    PaperOrderTransition,
    PassiveQueueState,
    PolymarketFeeModel,
    PolymarketPaperExecutionAdapter,
    apply_passive_trade_print,
    assert_shared_venue_execution_contract,
    binance_book_ticker_snapshot,
    paper_intent_id,
    simulate_aggressive_order,
)


SOURCE_SHA = "a" * 64


def _intent(**overrides: object) -> PaperOrderIntent:
    values: dict[str, object] = {
        "intent_id": "paper-order-1",
        "venue": "polymarket",
        "market_id": "condition-1",
        "asset_id": "token-1",
        "symbol": "BTC",
        "outcome": "Up",
        "side": "BUY",
        "order_type": "FAK",
        "limit_price": Decimal("0.55"),
        "quantity": Decimal("10"),
        "created_at_ms": 1_000,
        "expires_at_ms": 10_000,
    }
    values.update(overrides)
    return PaperOrderIntent(**values)


def _transition(
    event_id: str, state: str, at_ms: int, **overrides: object
) -> PaperOrderTransition:
    values: dict[str, object] = {
        "event_id": event_id,
        "state": state,
        "occurred_at_ms": at_ms,
    }
    values.update(overrides)
    return PaperOrderTransition(**values)


def _book(
    *, asks: tuple[BookLevel, ...], bids: tuple[BookLevel, ...] = ()
) -> PaperBookSnapshot:
    return PaperBookSnapshot(
        venue="polymarket",
        market_id="condition-1",
        asset_id="token-1",
        bids=bids,
        asks=asks,
        source_time_ms=1_600,
        received_wall_ms=1_700,
        received_monotonic_ns=1,
        source_payload_sha256=SOURCE_SHA,
    )


def test_journal_is_idempotent_hash_chained_and_reconciliation_gated() -> None:
    connection = duckdb.connect(":memory:")
    journal = PaperOrderJournal(connection)
    intent = _intent()

    first = journal.record_intent(intent)
    journal.record_intent(intent)
    submitted = _transition("event-submit", "SUBMITTED", 1_100)
    journal.transition(intent.intent_id, submitted)
    unknown = _transition("event-unknown", "UNKNOWN", 1_200, reason="timeout")
    journal.transition(intent.intent_id, unknown)

    with pytest.raises(ValueError, match="only reconciliation"):
        journal.transition(
            intent.intent_id,
            _transition("event-ack-invalid", "ACKNOWLEDGED", 1_300),
        )

    journal.transition(
        intent.intent_id,
        _transition(
            "event-ack-reconciled",
            "ACKNOWLEDGED",
            1_300,
            source="reconciliation",
        ),
    )
    replayed = journal.transition(intent.intent_id, submitted)

    assert first.state == "INTENT"
    assert replayed.state == "SUBMITTED"
    assert journal.current(intent.intent_id).state == "ACKNOWLEDGED"
    assert journal.integrity_errors() == ()
    assert (
        connection.execute("SELECT count(*) FROM paper_order_event").fetchone()[0] == 4
    )


def test_journal_keeps_the_commit_conflict_and_reuses_the_connection() -> None:
    with duckdb.connect(":memory:") as connection:
        competing = PaperOrderJournal(connection)
        with connection.cursor() as writer_connection:
            writer = PaperOrderJournal(writer_connection, initialize=False)
            intent = _intent()

            with (
                pytest.raises(duckdb.TransactionException, match="Failed to commit"),
                writer.write_transaction(),
            ):
                with competing.write_transaction():
                    writer.record_intent(intent)
                    competing.record_intent(intent)

            assert writer.current(intent.intent_id) == competing.current(
                intent.intent_id
            )
            retry = _intent(intent_id="after-commit-conflict")
            assert writer.record_intent(retry).intent_id == retry.intent_id
            assert writer.integrity_errors() == ()


def test_journal_execution_receipt_requires_the_original_simulator_event() -> None:
    with duckdb.connect(":memory:") as connection:
        journal = PaperOrderJournal(connection)
        intent = _intent()
        journal.record_intent(intent)
        with pytest.raises(ValueError, match="no matching original execution event"):
            journal.execution_receipt(intent.intent_id)

        for event_id, state, occurred_at_ms in (
            ("submission", "SUBMITTED", 1_100),
            ("unrelated-execution-event", "CANCELLED", 1_200),
        ):
            journal.transition(
                intent.intent_id,
                _transition(
                    event_id,
                    state,
                    occurred_at_ms,
                    source="simulator",
                    source_event_id=SOURCE_SHA,
                    source_payload_sha256=SOURCE_SHA,
                ),
            )
        assert journal.integrity_errors() == ()
        with pytest.raises(
            ValueError, match="execution event has inconsistent evidence"
        ):
            journal.execution_receipt(intent.intent_id)


def test_journal_rejects_mutated_idempotency_key_and_overfill() -> None:
    connection = duckdb.connect(":memory:")
    journal = PaperOrderJournal(connection)
    intent = _intent()
    journal.record_intent(intent)
    journal.transition(intent.intent_id, _transition("submit", "SUBMITTED", 1_100))

    with pytest.raises(ValueError, match="different immutable payload"):
        journal.transition(
            intent.intent_id, _transition("submit", "ACKNOWLEDGED", 1_100)
        )
    with pytest.raises(ValueError, match="exceeds order quantity"):
        journal.transition(
            intent.intent_id,
            _transition(
                "overfill",
                "FILLED",
                1_200,
                cumulative_filled_quantity=Decimal("11"),
                average_fill_price=Decimal("0.5"),
            ),
        )


def test_shared_aggressive_simulator_walks_depth_and_keeps_close_remainder_visible() -> (
    None
):
    intent = _intent(side="SELL", order_type="FAK", limit_price=Decimal("0.40"))
    book = _book(
        asks=(),
        bids=(
            BookLevel(Decimal("0.50"), Decimal("4")),
            BookLevel(Decimal("0.45"), Decimal("3")),
        ),
    )
    fee_model = PolymarketFeeModel(
        enabled=True,
        rate=Decimal("0.07"),
        exponent=1,
        taker_only=True,
    )

    result = simulate_aggressive_order(
        intent,
        book,
        execution_time_ms=1_800,
        submission_latency_ms=750,
        maximum_book_age_ms=500,
        fee=fee_model,
        owned_quantity=Decimal("10"),
        closing_position=True,
    )

    assert result.state == "CLOSE_PENDING"
    assert result.filled_quantity == Decimal("7")
    assert result.remaining_quantity == Decimal("3")
    assert result.average_fill_price == Decimal("0.4785714285714285714285714286")
    assert result.fee_quote == Decimal("0.12198")


def test_shared_aggressive_simulator_rejects_external_inventory_and_zero_latency() -> (
    None
):
    intent = _intent(side="SELL", limit_price=Decimal("0.40"))
    book = _book(asks=(), bids=(BookLevel(Decimal("0.50"), Decimal("20")),))
    fee_model = BinanceBpsFeeModel(Decimal("2"), Decimal("5"))

    external = simulate_aggressive_order(
        intent,
        book,
        execution_time_ms=1_800,
        submission_latency_ms=750,
        maximum_book_age_ms=500,
        fee=fee_model,
        owned_quantity=Decimal("0"),
        closing_position=True,
    )
    zero_latency = simulate_aggressive_order(
        intent,
        book,
        execution_time_ms=1_800,
        submission_latency_ms=0,
        maximum_book_age_ms=500,
        fee=fee_model,
    )

    assert external.state == "REJECTED"
    assert external.reason == "order_exceeds_bot_owned_inventory"
    assert zero_latency.state == "REJECTED"
    assert zero_latency.reason == "zero_or_negative_latency_prohibited"


def test_passive_queue_ignores_arrival_wrong_side_and_wrong_price() -> None:
    state = PassiveQueueState(
        intent_id="passive-1",
        asset_id="token-1",
        side="BUY",
        price=Decimal("0.50"),
        queue_ahead_quantity=Decimal("5"),
        remaining_quantity=Decimal("3"),
        filled_quantity=Decimal("0"),
        activated_at_ms=1_000,
        expires_at_ms=5_000,
    )

    for occurred, side, price in (
        (1_000, "SELL", "0.50"),
        (1_100, "BUY", "0.50"),
        (1_100, "SELL", "0.51"),
    ):
        state, filled = apply_passive_trade_print(
            state,
            AggressiveTradePrint(
                asset_id="token-1",
                side=side,
                price=Decimal(price),
                quantity=Decimal("100"),
                occurred_at_ms=occurred,
                source_payload_sha256=SOURCE_SHA,
            ),
        )
        assert filled == 0

    state, first_fill = apply_passive_trade_print(
        state,
        AggressiveTradePrint(
            asset_id="token-1",
            side="SELL",
            price=Decimal("0.50"),
            quantity=Decimal("6"),
            occurred_at_ms=1_200,
            source_payload_sha256=SOURCE_SHA,
        ),
    )
    state, second_fill = apply_passive_trade_print(
        state,
        AggressiveTradePrint(
            asset_id="token-1",
            side="SELL",
            price=Decimal("0.50"),
            quantity=Decimal("2"),
            occurred_at_ms=1_300,
            source_payload_sha256=SOURCE_SHA,
        ),
    )

    assert first_fill == Decimal("1")
    assert second_fill == Decimal("2")
    assert state.queue_ahead_quantity == 0
    assert state.remaining_quantity == 0


def test_venue_adapters_must_publish_the_shared_contract_identity() -> None:
    class Adapter:
        execution_schema_version = PAPER_EXECUTION_SCHEMA_VERSION

    assert_shared_venue_execution_contract((Adapter(), Adapter()))
    with pytest.raises(ValueError, match="shared paper execution"):
        assert_shared_venue_execution_contract((object(),))


def test_shared_adapter_derives_inventory_and_keeps_partial_close_blocking() -> None:
    connection = duckdb.connect(":memory:")
    journal = PaperOrderJournal(connection)
    adapter = BinancePaperExecutionAdapter(
        journal,
        market_type="futures",
        maker_fee_bps=Decimal("10"),
        taker_fee_bps=Decimal("10"),
    )
    open_id = paper_intent_id("binance-futures", "position-1", "open")
    opening = PaperOrderIntent(
        intent_id=open_id,
        venue="binance-futures",
        market_id="BTCUSDT",
        asset_id="BTCUSDT",
        symbol="BTCUSDT",
        outcome="LONG",
        side="BUY",
        order_type="FAK",
        limit_price=Decimal("101"),
        quantity=Decimal("2"),
        created_at_ms=1_000,
        expires_at_ms=5_000,
    )
    open_book = binance_book_ticker_snapshot(
        {
            "symbol": "BTCUSDT",
            "bidPrice": "99",
            "bidQty": "4",
            "askPrice": "100",
            "askQty": "2",
        },
        market_type="futures",
        symbol="BTCUSDT",
        received_wall_ms=1_700,
        received_monotonic_ns=10,
    )
    opened = adapter.execute_aggressive(
        opening,
        open_book,
        execution_time_ms=1_800,
        submission_latency_ms=750,
        maximum_book_age_ms=500,
    )

    first_close = PaperOrderIntent(
        intent_id=paper_intent_id("binance-futures", "position-1", "close", attempt=1),
        venue="binance-futures",
        market_id="BTCUSDT",
        asset_id="BTCUSDT",
        symbol="BTCUSDT",
        outcome="LONG",
        side="SELL",
        order_type="FAK",
        limit_price=Decimal("98"),
        quantity=Decimal("2"),
        created_at_ms=2_000,
        expires_at_ms=5_000,
        parent_inventory_id=open_id,
    )
    partial_book = binance_book_ticker_snapshot(
        {
            "symbol": "BTCUSDT",
            "bidPrice": "99",
            "bidQty": "1",
            "askPrice": "100",
            "askQty": "5",
        },
        market_type="futures",
        symbol="BTCUSDT",
        received_wall_ms=2_700,
        received_monotonic_ns=20,
    )
    partial = adapter.execute_aggressive(
        first_close,
        partial_book,
        execution_time_ms=2_800,
        submission_latency_ms=750,
        maximum_book_age_ms=500,
        closing_position=True,
    )
    partial_report = journal.reconcile("binance-futures")

    assert opened.state == "FILLED"
    assert partial.state == "CLOSE_PENDING"
    assert journal.current(first_close.intent_id).terminal is False
    assert partial_report.can_open is False
    assert partial_report.can_close is True
    assert partial_report.inventory[0].remaining_quantity == Decimal("1")
    assert partial_report.blocking_intent_ids == (first_close.intent_id,)

    second_close = PaperOrderIntent(
        **{
            **first_close.__dict__,
            "intent_id": paper_intent_id(
                "binance-futures", "position-1", "close", attempt=2
            ),
            "quantity": Decimal("1"),
            "created_at_ms": 3_000,
            "expires_at_ms": 6_000,
        }
    )
    final_book = binance_book_ticker_snapshot(
        {
            "symbol": "BTCUSDT",
            "bidPrice": "98.5",
            "bidQty": "1",
            "askPrice": "99",
            "askQty": "5",
            "E": 3_700,
        },
        market_type="futures",
        symbol="BTCUSDT",
        received_wall_ms=3_700,
        received_monotonic_ns=30,
    )
    final = adapter.execute_aggressive(
        second_close,
        final_book,
        execution_time_ms=3_800,
        submission_latency_ms=750,
        maximum_book_age_ms=500,
        closing_position=True,
    )
    final_report = journal.reconcile("binance-futures")

    assert final.state == "FILLED"
    assert final_report.ok is True
    assert final_report.inventory[0].remaining_quantity == 0
    assert final_report.blocking_intent_ids == ()
    assert final_report.can_open is True
    assert journal.integrity_errors() == ()


def test_adapters_reject_external_inventory_naked_shorts_and_terminal_replay() -> None:
    connection = duckdb.connect(":memory:")
    journal = PaperOrderJournal(connection)
    binance = BinancePaperExecutionAdapter(
        journal,
        market_type="spot",
        maker_fee_bps=Decimal("10"),
        taker_fee_bps=Decimal("10"),
    )
    book = binance_book_ticker_snapshot(
        {
            "s": "BTCUSDT",
            "bidPrice": "99",
            "bidQty": "1",
            "askPrice": "100",
            "askQty": "1",
        },
        market_type="spot",
        symbol="BTCUSDT",
        received_wall_ms=1_700,
        received_monotonic_ns=1,
    )
    naked_short = PaperOrderIntent(
        intent_id="spot-short",
        venue="binance-spot",
        market_id="BTCUSDT",
        asset_id="BTCUSDT",
        symbol="BTCUSDT",
        outcome="SHORT",
        side="SELL",
        order_type="FAK",
        limit_price=Decimal("99"),
        quantity=Decimal("1"),
        created_at_ms=1_000,
        expires_at_ms=5_000,
    )
    with pytest.raises(ValueError, match="naked short"):
        binance.execute_aggressive(
            naked_short,
            book,
            execution_time_ms=1_800,
            submission_latency_ms=750,
            maximum_book_age_ms=500,
        )
    with pytest.raises(KeyError, match="unknown paper intent"):
        journal.current("spot-short")

    polymarket = PolymarketPaperExecutionAdapter(
        journal,
        fee=PolymarketFeeModel(True, Decimal("0.07"), 1, True),
    )
    polymarket_sell = _intent(intent_id="poly-short", side="SELL")
    with pytest.raises(ValueError, match="naked token shorts"):
        polymarket.execute_aggressive(
            polymarket_sell,
            _book(asks=(), bids=(BookLevel(Decimal("0.5"), Decimal("10")),)),
            execution_time_ms=1_800,
            submission_latency_ms=750,
            maximum_book_age_ms=500,
        )

    opening = PaperOrderIntent(
        **{
            **naked_short.__dict__,
            "intent_id": "spot-open",
            "outcome": "LONG",
            "side": "BUY",
            "limit_price": Decimal("101"),
        }
    )
    binance.execute_aggressive(
        opening,
        book,
        execution_time_ms=1_800,
        submission_latency_ms=750,
        maximum_book_age_ms=500,
    )
    with pytest.raises(ValueError, match="already active or resolved"):
        binance.execute_aggressive(
            opening,
            book,
            execution_time_ms=1_800,
            submission_latency_ms=750,
            maximum_book_age_ms=500,
        )
    assert journal.reconcile().inventory[0].remaining_quantity == Decimal("1")


def test_close_parent_is_verified_before_close_intent_is_recorded() -> None:
    connection = duckdb.connect(":memory:")
    journal = PaperOrderJournal(connection)
    adapter = BinancePaperExecutionAdapter(
        journal,
        market_type="futures",
        maker_fee_bps=Decimal("0"),
        taker_fee_bps=Decimal("0"),
    )
    close = PaperOrderIntent(
        intent_id="external-close",
        venue="binance-futures",
        market_id="BTCUSDT",
        asset_id="BTCUSDT",
        symbol="BTCUSDT",
        outcome="LONG",
        side="SELL",
        order_type="FAK",
        limit_price=Decimal("90"),
        quantity=Decimal("1"),
        created_at_ms=1_000,
        expires_at_ms=5_000,
        parent_inventory_id="not-owned",
    )
    book = binance_book_ticker_snapshot(
        {
            "symbol": "BTCUSDT",
            "bidPrice": "99",
            "bidQty": "1",
            "askPrice": "100",
            "askQty": "1",
        },
        market_type="futures",
        symbol="BTCUSDT",
        received_wall_ms=1_700,
        received_monotonic_ns=1,
    )

    with pytest.raises(KeyError, match="unknown paper intent"):
        adapter.execute_aggressive(
            close,
            book,
            execution_time_ms=1_800,
            submission_latency_ms=750,
            maximum_book_age_ms=500,
            closing_position=True,
        )
    assert (
        connection.execute("SELECT count(*) FROM paper_order_intent").fetchone()[0] == 0
    )


def test_official_settlement_closes_exact_remaining_inventory_without_fake_order() -> (
    None
):
    connection = duckdb.connect(":memory:")
    journal = PaperOrderJournal(connection)
    adapter = PolymarketPaperExecutionAdapter(
        journal,
        fee=PolymarketFeeModel(True, Decimal("0.07"), 1, True),
    )
    opening = _intent(
        intent_id="polymarket-opening",
        side="BUY",
        quantity=Decimal("5"),
        limit_price=Decimal("0.55"),
    )
    book = _book(
        bids=(BookLevel(Decimal("0.49"), Decimal("10")),),
        asks=(BookLevel(Decimal("0.50"), Decimal("10")),),
    )
    result = adapter.execute_aggressive(
        opening,
        book,
        execution_time_ms=1_800,
        submission_latency_ms=750,
        maximum_book_age_ms=500,
    )
    assert result.state == "FILLED"

    evidence = dict(
        settlement_id="official-resolution-1",
        opening_intent_id=opening.intent_id,
        quantity=Decimal("5"),
        payout_per_unit=Decimal("1"),
        fee_quote=Decimal("0"),
        occurred_at_ms=6_000,
        source_event_id="market-resolved-event",
        source_payload_sha256="a" * 64,
    )
    settlement = journal.record_settlement(**evidence)
    report = journal.reconcile("polymarket")

    assert settlement.payout_per_unit == 1
    assert journal.record_settlement(**evidence) == settlement
    conflicting = {**evidence, "payout_per_unit": Decimal("0.9")}
    with pytest.raises(ValueError, match="different settlement evidence"):
        journal.record_settlement(**conflicting)
    assert journal.reconcile("polymarket") == report
    assert connection.execute(
        "SELECT count(*) FROM paper_inventory_settlement"
    ).fetchone() == (1,)
    assert report.inventory[0].remaining_quantity == 0
    assert report.can_open is True
    assert journal.integrity_errors() == ()
    with pytest.raises(ValueError, match="no remaining quantity"):
        journal.record_settlement(
            settlement_id="official-resolution-2",
            opening_intent_id=opening.intent_id,
            quantity=Decimal("5"),
            payout_per_unit=Decimal("1"),
            fee_quote=Decimal("0"),
            occurred_at_ms=6_001,
            source_event_id="market-resolved-event-2",
            source_payload_sha256="b" * 64,
        )


def test_settlement_inventory_proof_detects_late_order_history_mutation() -> None:
    connection = duckdb.connect(":memory:")
    journal = PaperOrderJournal(connection)
    adapter = PolymarketPaperExecutionAdapter(
        journal,
        fee=PolymarketFeeModel(False, Decimal("0"), 1, True),
    )
    opening = _intent(
        intent_id="settled-opening",
        side="BUY",
        quantity=Decimal("5"),
        limit_price=Decimal("0.55"),
    )
    adapter.execute_aggressive(
        opening,
        _book(asks=(BookLevel(Decimal("0.50"), Decimal("5")),), bids=()),
        execution_time_ms=1_800,
        submission_latency_ms=750,
        maximum_book_age_ms=500,
    )
    journal.record_settlement(
        settlement_id="official-resolution",
        opening_intent_id=opening.intent_id,
        quantity=Decimal("5"),
        payout_per_unit=Decimal("0"),
        fee_quote=Decimal("0"),
        occurred_at_ms=6_000,
        source_event_id="resolution-event",
        source_payload_sha256="c" * 64,
    )
    journal.record_intent(
        PaperOrderIntent(
            intent_id="late-child",
            venue="polymarket",
            market_id=opening.market_id,
            asset_id=opening.asset_id,
            symbol=opening.symbol,
            outcome=opening.outcome,
            side="SELL",
            order_type="FAK",
            limit_price=Decimal("0.40"),
            quantity=Decimal("1"),
            created_at_ms=6_100,
            expires_at_ms=6_200,
            parent_inventory_id=opening.intent_id,
        )
    )

    errors = journal.integrity_errors()
    assert any(
        error.startswith("settlement_inventory_proof_mismatch:") for error in errors
    )
    connection.execute(
        "DELETE FROM paper_order_event WHERE intent_id = ?", [opening.intent_id]
    )
    errors = journal.integrity_errors()
    assert f"intent_has_no_events:{opening.intent_id}" in errors
    assert "settlement_parent_missing:official-resolution" in errors


@pytest.mark.parametrize("intent_count", [24, 1025])
def test_integrity_scan_uses_constant_query_count_for_many_intents(intent_count):
    from contextlib import closing

    class CountingConnection:
        def __init__(self, base):
            self.base = base
            self.query_count = 0
            self.batch_sizes = []

        def execute(self, *args):
            self.query_count += 1
            self.base.execute(*args)
            return self

        def fetchmany(self, size):
            assert 0 < size <= 1024
            rows = self.base.fetchmany(size)
            self.batch_sizes.append(len(rows))
            return rows

    with closing(duckdb.connect(":memory:")) as connection:
        journal = PaperOrderJournal(connection)
        for index in range(intent_count):
            journal.record_intent(_intent(intent_id=f"paper-count-{index}"))
        counted = CountingConnection(connection)
        verifier = PaperOrderJournal(counted, initialize=False)

        assert verifier.integrity_errors() == ()
        assert counted.query_count == 3
        assert sum(counted.batch_sizes) == 2 * intent_count

        counted.query_count = 0
        counted.batch_sizes.clear()
        report = verifier.reconcile()
        assert report == journal.reconcile()
        assert counted.query_count == 5
        assert sum(counted.batch_sizes) == 3 * intent_count


def test_integrity_scan_detects_an_event_detached_from_any_intent():
    from contextlib import closing

    with closing(duckdb.connect(":memory:")) as connection:
        journal = PaperOrderJournal(connection)
        journal.record_intent(_intent())
        connection.execute(
            """
            INSERT INTO paper_order_event
            SELECT 'detached-event', 'detached-intent', sequence_number,
                   state, occurred_at_ms, cumulative_filled_quantity,
                   average_fill_price, cumulative_fee_quote, reason, source,
                   source_event_id, source_payload_sha256, previous_event_sha256,
                   event_sha256
            FROM paper_order_event
            """
        )
        result = journal.reconcile()

    assert result.integrity_errors == ("event_intent_missing:detached-intent",)
    assert not result.can_open
    assert not result.can_close
    assert not result.inventory


def test_integrity_scan_checks_sequence_and_previous_event_hash():
    from contextlib import closing

    with closing(duckdb.connect(":memory:")) as connection:
        journal = PaperOrderJournal(connection)
        intent = _intent()
        journal.record_intent(intent)
        connection.execute(
            """
            UPDATE paper_order_event
            SET sequence_number = 3, previous_event_sha256 = ?
            WHERE intent_id = ?
            """,
            ["0" * 64, intent.intent_id],
        )
        assert journal.reconcile().integrity_errors == (
            f"event_sequence_gap:{intent.intent_id}:3",
            f"event_chain_mismatch:{intent.intent_id}:3",
            f"event_hash_mismatch:{intent.intent_id}:3",
        )


def test_scoped_paper_settlement_detects_foreign_close_of_its_inventory():
    from contextlib import closing

    with closing(duckdb.connect(":memory:")) as connection:
        journal = PaperOrderJournal(connection)
        adapter = PolymarketPaperExecutionAdapter(
            journal, fee=PolymarketFeeModel(True, Decimal("0.07"), 1, True)
        )
        opening = _intent(intent_id="selected-opening", quantity=Decimal("5"))
        result = adapter.execute_aggressive(
            opening,
            _book(asks=(BookLevel(Decimal("0.50"), Decimal("10")),)),
            execution_time_ms=1_800,
            submission_latency_ms=750,
            maximum_book_age_ms=500,
        )
        assert result.state == "FILLED"
        journal.record_intent(
            _intent(
                intent_id="foreign-close",
                venue="binance-spot",
                side="SELL",
                parent_inventory_id=opening.intent_id,
            )
        )
        assert journal.integrity_errors() == ()
        report = journal.reconcile("polymarket")
        assert report.ownership_errors == (
            "close_parent_identity_mismatch:foreign-close",
        )
        assert report.blocking_intent_ids == ()
        assert not report.can_open and not report.can_close

        with pytest.raises(ValueError, match="reconciliation fails"):
            journal.record_settlement(
                settlement_id="resolution-after-foreign-close",
                opening_intent_id=opening.intent_id,
                quantity=Decimal("5"),
                payout_per_unit=Decimal("1"),
                fee_quote=Decimal("0"),
                occurred_at_ms=6_000,
                source_event_id="market-resolved-event",
                source_payload_sha256="a" * 64,
            )
        assert connection.execute(
            "SELECT count(*) FROM paper_inventory_settlement"
        ).fetchone() == (0,)


def test_scoped_paper_reconciliation_detects_foreign_settlement_of_its_inventory():
    from contextlib import closing
    from dataclasses import asdict

    from simple_ai_trading.paper_execution import (
        PAPER_JOURNAL_SCHEMA_VERSION,
        _canonical_sha256,
    )

    with closing(duckdb.connect(":memory:")) as connection:
        journal = PaperOrderJournal(connection)
        adapter = PolymarketPaperExecutionAdapter(
            journal, fee=PolymarketFeeModel(True, Decimal("0.07"), 1, True)
        )
        opening = _intent(intent_id="selected-settlement-parent", quantity=Decimal("5"))
        adapter.execute_aggressive(
            opening,
            _book(asks=(BookLevel(Decimal("0.50"), Decimal("10")),)),
            execution_time_ms=1_800,
            submission_latency_ms=750,
            maximum_book_age_ms=500,
        )
        settlement = journal.record_settlement(
            settlement_id="selected-settlement",
            opening_intent_id=opening.intent_id,
            quantity=Decimal("5"),
            payout_per_unit=Decimal("1"),
            fee_quote=Decimal("0"),
            occurred_at_ms=6_000,
            source_event_id="market-resolved-event",
            source_payload_sha256="a" * 64,
        )
        payload = asdict(settlement)
        payload.pop("settlement_sha256")
        payload["schema_version"] = PAPER_JOURNAL_SCHEMA_VERSION
        payload["venue"] = "binance-spot"
        foreign_receipt = _canonical_sha256(
            journal._validated_settlement_payload(payload)
        )
        connection.execute(
            "UPDATE paper_inventory_settlement SET venue = ?, settlement_sha256 = ?",
            [payload["venue"], foreign_receipt],
        )
        assert journal.integrity_errors() == ()
        report = journal.reconcile("polymarket")
        assert report.ownership_errors == (
            "settlement_parent_venue_mismatch:selected-settlement",
        )
        assert not report.can_open and not report.can_close


@pytest.mark.parametrize("quantity", ["1e2000", "1e-2000", "0" * 400 + "1"])
def test_paper_journal_rejects_unbounded_decimal_representations(quantity):
    from contextlib import closing

    with closing(duckdb.connect(":memory:")) as connection:
        journal = PaperOrderJournal(connection)
        with pytest.raises(ValueError, match="decimal size limit"):
            journal.record_intent(_intent(quantity=quantity))
        assert connection.execute(
            "SELECT count(*) FROM paper_order_intent"
        ).fetchone() == (0,)
        assert connection.execute(
            "SELECT count(*) FROM paper_order_event"
        ).fetchone() == (0,)


def test_paper_journal_preserves_bounded_fractional_quantity():
    from contextlib import closing

    with closing(duckdb.connect(":memory:")) as connection:
        journal = PaperOrderJournal(connection)
        intent = _intent(quantity=Decimal("1e-128"))
        journal.record_intent(intent)
        assert journal.intent(intent.intent_id).quantity == intent.quantity
        assert journal.integrity_errors() == ()


def test_paper_reconciliation_preserves_exact_quantity_at_low_caller_precision():
    from contextlib import closing
    from decimal import localcontext

    with closing(duckdb.connect(":memory:")) as connection:
        journal = PaperOrderJournal(connection)
        broker = PolymarketPaperExecutionAdapter(
            journal, fee=PolymarketFeeModel(True, Decimal("0.07"), 1, True)
        )
        opening = _intent(
            intent_id="precise-opening", quantity=Decimal("1.234567890123")
        )
        book = _book(
            asks=(BookLevel(Decimal("0.50"), Decimal("10")),),
            bids=(BookLevel(Decimal("0.49"), Decimal("10")),),
        )
        broker.execute_aggressive(
            opening,
            book,
            execution_time_ms=1_800,
            submission_latency_ms=750,
            maximum_book_age_ms=500,
        )
        closing_intent = _intent(
            intent_id="precise-close",
            side="SELL",
            limit_price=Decimal("0.45"),
            quantity=Decimal("0.123456789012"),
            parent_inventory_id=opening.intent_id,
        )
        broker.execute_aggressive(
            closing_intent,
            book,
            execution_time_ms=1_900,
            submission_latency_ms=750,
            maximum_book_age_ms=500,
            closing_position=True,
        )
        baseline = journal.reconcile("polymarket")
        assert baseline.inventory[0].remaining_quantity == Decimal("1.111111101111")
        with localcontext(prec=6):
            assert journal.reconcile("polymarket") == baseline
            assert journal.owned_quantity(opening.intent_id) == Decimal(
                "1.111111101111"
            )


def test_fok_cannot_take_credit_for_depth_rounded_up_by_decimal_context() -> None:
    from decimal import localcontext

    intent = _intent(order_type="FOK", quantity=Decimal("1.23457"))
    book = _book(
        asks=(
            BookLevel(Decimal("0.50"), Decimal("1.23456")),
            BookLevel(Decimal("0.51"), Decimal("0.000006")),
        ),
    )
    fee_calls = []

    def fee(price, quantity, role):
        fee_calls.append((price, quantity, role))
        return Decimal("0")

    with localcontext(prec=6):
        result = simulate_aggressive_order(
            intent,
            book,
            execution_time_ms=1_800,
            submission_latency_ms=750,
            maximum_book_age_ms=500,
            fee=fee,
        )

    assert result.state == "CANCELLED"
    assert result.reason == "insufficient_displayed_depth_for_fok"
    assert result.filled_quantity == 0
    assert result.remaining_quantity == intent.quantity
    assert fee_calls == []


def test_passive_print_preserves_queue_and_fill_quantity_at_low_caller_precision() -> (
    None
):
    from decimal import localcontext

    state = PassiveQueueState(
        intent_id="passive-1",
        asset_id="token-1",
        side="BUY",
        price=Decimal("0.50"),
        queue_ahead_quantity=Decimal("1.23456"),
        remaining_quantity=Decimal("2.345678901"),
        filled_quantity=Decimal("0"),
        activated_at_ms=1_000,
        expires_at_ms=5_000,
    )
    trade = AggressiveTradePrint(
        asset_id=state.asset_id,
        side="SELL",
        price=state.price,
        quantity=Decimal("2.345678901"),
        occurred_at_ms=1_100,
        source_payload_sha256=SOURCE_SHA,
    )

    with localcontext(prec=6):
        advanced, filled = apply_passive_trade_print(state, trade)

    assert advanced.queue_ahead_quantity == 0
    assert filled == advanced.filled_quantity == Decimal("1.111118901")
    assert advanced.remaining_quantity == state.queue_ahead_quantity


def test_paper_adapter_persists_exact_first_execution_result() -> None:
    from decimal import localcontext

    journal = PaperOrderJournal(duckdb.connect(":memory:"))
    adapter = PolymarketPaperExecutionAdapter(
        journal,
        fee=PolymarketFeeModel(
            enabled=True,
            rate=Decimal("0.07"),
            exponent=1,
            taker_only=True,
        ),
    )
    order = _intent(order_type="FOK", quantity=Decimal("1.234567890123"))
    book = _book(
        asks=(
            BookLevel(Decimal("0.50"), Decimal("1.23456")),
            BookLevel(Decimal("0.51"), Decimal("0.00001")),
        )
    )

    with localcontext(prec=6):
        result = adapter.execute_aggressive(
            order,
            book,
            execution_time_ms=1_800,
            submission_latency_ms=750,
            maximum_book_age_ms=500,
        )

    retained = journal.current(order.intent_id)
    assert retained.state == result.state == "FILLED"
    assert (
        retained.cumulative_filled_quantity == result.filled_quantity == order.quantity
    )
    assert retained.average_fill_price == result.average_fill_price
    assert retained.cumulative_fee_quote == result.fee_quote
    assert journal.integrity_errors() == ()


def test_paper_adapter_rejects_mismatched_book_before_recording_intent() -> None:
    journal = PaperOrderJournal(duckdb.connect(":memory:"))
    adapter = PolymarketPaperExecutionAdapter(
        journal,
        fee=PolymarketFeeModel(
            enabled=True,
            rate=Decimal("0.07"),
            exponent=1,
            taker_only=True,
        ),
    )
    order = _intent(market_id="different-market")
    book = _book(asks=(BookLevel(Decimal("0.50"), Decimal("10")),))

    with pytest.raises(ValueError, match="book venue or market does not match"):
        adapter.execute_aggressive(
            order,
            book,
            execution_time_ms=1_800,
            submission_latency_ms=750,
            maximum_book_age_ms=500,
        )

    assert journal.reconcile().ok
    assert journal.reconcile().blocking_intent_ids == ()
    assert (
        journal.connection.execute(
            "SELECT COUNT(*) FROM paper_order_intent"
        ).fetchone()[0]
        == 0
    )


@pytest.mark.parametrize(
    ("state", "quantity", "price", "fee", "previous_fee", "reason"),
    [
        ("PARTIAL", "4", "1", "2", "1", "filled quantity regressed"),
        ("PARTIAL", "6", "1", "0", "1", "cumulative fee regressed"),
        ("PARTIAL", "5", "2", "1", "1", "price changed without a new fill"),
        ("PARTIAL", "5", "1", "2", "1", "fee changed without a new fill"),
        ("PARTIAL", "10", "1", "1", "1", "requires a nonzero incomplete fill"),
        ("FILLED", "9", "1", "1", "1", "requires the complete order quantity"),
        ("CLOSE_PENDING", "10", "1", "1", "1", "requires an unfilled remainder"),
    ],
)
def test_paper_transition_invariants_hold_under_low_caller_precision(
    state, quantity, price, fee, previous_fee, reason
):
    from decimal import localcontext

    from simple_ai_trading.paper_execution import PaperOrderSnapshot

    previous = PaperOrderSnapshot(
        "sample",
        "PARTIAL",
        3,
        1_200,
        Decimal(5),
        Decimal(1),
        Decimal(previous_fee),
        SOURCE_SHA,
    )
    next_event = _transition(
        "candidate",
        state,
        1_300,
        cumulative_filled_quantity=Decimal(quantity),
        average_fill_price=Decimal(price),
        cumulative_fee_quote=Decimal(fee),
    )
    with localcontext(prec=6), pytest.raises(ValueError, match=reason):
        PaperOrderJournal._validate_transition(
            previous=previous,
            transition=next_event,
            order_quantity=Decimal(10),
        )


def test_settlement_rejects_reused_id_while_preserving_both_retained_receipts():
    with duckdb.connect(":memory:") as connection:
        journal = PaperOrderJournal(connection)
        adapter = PolymarketPaperExecutionAdapter(
            journal,
            fee=PolymarketFeeModel(
                enabled=False,
                rate=Decimal(0),
                exponent=1,
                taker_only=True,
            ),
        )
        book = _book(asks=(BookLevel(Decimal("0.50"), Decimal("10")),))

        def open_for_settlement(intent_id):
            adapter.execute_aggressive(
                _intent(intent_id=intent_id),
                book,
                execution_time_ms=1_800,
                submission_latency_ms=750,
                maximum_book_age_ms=500,
            )

        def settle(intent_id, settlement_id, *, amount="10", time=2_000):
            return journal.record_settlement(
                settlement_id=settlement_id,
                opening_intent_id=intent_id,
                quantity=amount,
                payout_per_unit="1",
                fee_quote="0",
                occurred_at_ms=time,
                source_event_id="synthetic-resolution",
                source_payload_sha256=SOURCE_SHA,
            )

        open_for_settlement("first-origin")
        open_for_settlement("second-origin")
        first = settle("first-origin", "first-receipt")

        with pytest.raises(ValueError, match="different settlement evidence"):
            settle("second-origin", "first-receipt")
        with pytest.raises(ValueError, match="all remaining inventory"):
            settle("second-origin", "second-receipt", amount="2")
        with pytest.raises(ValueError, match="before the opening fill"):
            settle("second-origin", "second-receipt", time=1_799)

        journal.record_intent(
            _intent(
                intent_id="blocking-close",
                side="SELL",
                parent_inventory_id="second-origin",
            )
        )
        with pytest.raises(ValueError, match="unresolved paper orders block"):
            settle("second-origin", "second-receipt")
        journal.transition(
            "blocking-close", _transition("cancel-close", "CANCELLED", 1_750)
        )
        second = settle("second-origin", "second-receipt")

        with pytest.raises(ValueError, match="different settlement evidence"):
            settle("first-origin", "second-receipt")
        assert journal.settlement("first-origin") == first
        assert journal.settlement("second-origin") == second


def test_aggressive_execution_stops_fee_reads_when_filled_and_rejects_negative_fee():
    order = _intent(quantity=Decimal("2"))
    book = _book(
        asks=(
            BookLevel(Decimal("0.50"), Decimal("2")),
            BookLevel(Decimal("0.51"), Decimal("3")),
        )
    )
    fee_prices = []

    def fee(price, _quantity, _role):
        fee_prices.append(price)
        return Decimal("0")

    options = dict(
        execution_time_ms=1_800, submission_latency_ms=750, maximum_book_age_ms=500
    )
    result = simulate_aggressive_order(order, book, fee=fee, **options)
    assert result.filled_quantity == order.quantity
    assert fee_prices == [Decimal("0.50")]

    with pytest.raises(ValueError, match="negative fee"):
        simulate_aggressive_order(
            order, book, fee=lambda *_: Decimal("-0.001"), **options
        )
