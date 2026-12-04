"""Durable Polymarket paper broker over prospective replay evidence."""

from __future__ import annotations

from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from typing import Iterator

from .autonomous import (
    STATE_PAUSED,
    STATE_RUNNING,
    STATE_STOPPED,
    STATE_STOPPING,
    AutonomousControl,
    PaperOpeningControlChanged,
)
from .paper_execution import (
    PaperExecutionResult,
    PaperInventory,
    PaperInventorySettlement,
    PaperOrderExecutionReceipt,
    PaperOrderIntent,
    PaperOrderJournal,
    PaperOrderSnapshot,
    PaperReconciliationReport,
    PolymarketPaperExecutionAdapter,
    _PAPER_QUOTE_CONTEXT,
    _decimal,
    paper_intent_id,
)
from .polymarket import PolymarketFiveMinuteMarket
from .polymarket_recorder import PolymarketEvidenceStore
from .polymarket_replay import (
    PolymarketEvidenceReplay,
    PolymarketRecordedBook,
    PolymarketResolutionEvidence,
)
from .polymarket_resolution import load_official_resolutions


POLYMARKET_PAPER_CONTEXT_SCHEMA_VERSION = "polymarket-paper-context-v2"


def default_polymarket_control_path(database: str | Path) -> Path:
    """Return the operator state file paired with one paper evidence database."""

    return Path(f"{Path(database)}.control.json")


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("ascii")).hexdigest()


def _tick_aligned(price: Decimal, tick_size: Decimal) -> bool:
    """Check a bounded price against the exact book tick."""
    tick = _decimal(tick_size, name="tick_size", positive=True)
    return Fraction(price) % Fraction(tick) == 0


@dataclass(frozen=True)
class PolymarketPaperPosition:
    opening_intent_id: str
    run_id: str
    market_id: str
    asset: str
    token_id: str
    outcome: str
    opened_quantity: Decimal
    remaining_quantity: Decimal
    average_entry_price: Decimal
    remaining_entry_fee_quote: Decimal
    opened_at_ms: int
    decision_event_id: str
    execution_event_id: str


@dataclass(frozen=True)
class PolymarketPaperCloseReceipt:
    """Execution and current state of one retained close attempt."""

    intent: PaperOrderIntent
    decision_event_id: str
    execution_event_id: str
    execution: PaperOrderExecutionReceipt
    current: PaperOrderSnapshot


@dataclass(frozen=True)
class PolymarketPaperOpeningReceipt:
    """Original opening evidence and its current outcome in one snapshot."""

    intent: PaperOrderIntent
    run_id: str
    decision_event_id: str
    execution_event_id: str
    execution: PaperOrderExecutionReceipt
    current: PaperOrderSnapshot
    remaining_quantity: Decimal
    settlement: PaperInventorySettlement | None
    close_attempt_count: int = 0
    latest_close: PolymarketPaperCloseReceipt | None = None


@dataclass(frozen=True)
class PolymarketPaperClose:
    closing_intent_id: str
    opening_intent_id: str
    quantity: Decimal
    average_entry_price: Decimal
    average_exit_price: Decimal
    entry_fee_quote: Decimal
    exit_fee_quote: Decimal
    realized_pnl_quote: Decimal
    closed_at_ms: int


@dataclass(frozen=True)
class PolymarketPaperSettlement:
    settlement_id: str
    opening_intent_id: str
    quantity: Decimal
    payout_per_unit: Decimal
    gross_payout_quote: Decimal
    entry_cost_quote: Decimal
    entry_fee_quote: Decimal
    realized_pnl_quote: Decimal
    resolved_at_ms: int
    resolution_event_id: str


@dataclass(frozen=True)
class PolymarketPaperStopReport:
    status: str
    close_fill_count: int
    settlement_count: int
    remaining_opening_intent_ids: tuple[str, ...]
    blocking_intent_ids: tuple[str, ...]
    errors: tuple[str, ...]

    @property
    def stopped(self) -> bool:
        return self.status == "STOPPED"

    def asdict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "stopped": self.stopped,
            "close_fill_count": self.close_fill_count,
            "settlement_count": self.settlement_count,
            "remaining_opening_intent_ids": self.remaining_opening_intent_ids,
            "blocking_intent_ids": self.blocking_intent_ids,
            "errors": self.errors,
        }


@dataclass(frozen=True)
class PolymarketPaperReconciliation:
    venue: str
    journal: PaperReconciliationReport
    evidence_errors: tuple[str, ...]
    context_errors: tuple[str, ...]

    @property
    def position_errors(self) -> tuple[str, ...]:
        return (*self.evidence_errors, *self.context_errors)

    @property
    def ok(self) -> bool:
        return self.journal.ok and not self.position_errors

    @property
    def can_open(self) -> bool:
        return self.ok and self.journal.can_open

    @property
    def can_close(self) -> bool:
        return self.ok and self.journal.can_close

    def asdict(self) -> dict[str, object]:
        return {
            "venue": self.venue,
            "journal": {
                "venue": self.journal.venue,
                "tracked_inventory_count": len(self.journal.inventory),
                "open_inventory_count": sum(
                    item.remaining_quantity > 0 for item in self.journal.inventory
                ),
                "blocking_intent_ids": self.journal.blocking_intent_ids,
                "integrity_errors": self.journal.integrity_errors,
                "ownership_errors": self.journal.ownership_errors,
            },
            "evidence_errors": self.evidence_errors,
            "context_errors": self.context_errors,
            "ok": self.ok,
            "can_open": self.can_open,
            "can_close": self.can_close,
        }


@dataclass(frozen=True)
class _ExecutionSelection:
    book: PolymarketRecordedBook | None
    execution_time_ms: int
    effective_latency_ms: int
    snapshot_sha256: str
    event_id: str


class PolymarketPaperBroker:
    """Execute paper outcome-token orders against closed prospective evidence."""

    venue = "polymarket"

    def __init__(
        self,
        database: str | Path,
        *,
        run_id: str | None = None,
        maximum_execution_observation_delay_ms: int = 500,
        maximum_book_age_ms: int = 2_000,
        order_ttl_ms: int = 30_000,
        allow_segmented_gaps: bool = False,
        memory_limit: str = "1GB",
        threads: int = 2,
    ) -> None:
        self.store = PolymarketEvidenceStore(
            database,
            memory_limit=memory_limit,
            threads=threads,
        )
        self.store.connect()
        self._closed = False
        try:
            self.allow_segmented_gaps = bool(allow_segmented_gaps)
            self.replay = PolymarketEvidenceReplay.load(
                self.store,
                run_id=run_id,
                allow_segmented_gaps=self.allow_segmented_gaps,
            )
            self._replay_cache = {self.replay.run_id: self.replay}
            if self.store.paper_journal is None:
                raise RuntimeError("shared paper journal is unavailable")
            self.journal: PaperOrderJournal = self.store.paper_journal
            self.maximum_execution_observation_delay_ms = int(
                maximum_execution_observation_delay_ms
            )
            self.maximum_book_age_ms = int(maximum_book_age_ms)
            self.order_ttl_ms = int(order_ttl_ms)
            if (
                self.maximum_execution_observation_delay_ms < 0
                or self.maximum_execution_observation_delay_ms > 60_000
            ):
                raise ValueError(
                    "maximum_execution_observation_delay_ms must lie in [0, 60000]"
                )
            if self.maximum_book_age_ms < 0 or self.maximum_book_age_ms > 60_000:
                raise ValueError("maximum_book_age_ms must lie in [0, 60000]")
            if self.order_ttl_ms < 1_000 or self.order_ttl_ms > 300_000:
                raise ValueError("order_ttl_ms must lie in [1000, 300000]")
            self._init_context_schema()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if not self._closed:
            self.store.close()
            self._closed = True

    def __enter__(self) -> "PolymarketPaperBroker":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()

    def _init_context_schema(self) -> None:
        connection = self.store.connect()
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS polymarket_paper_order_context (
                intent_id VARCHAR PRIMARY KEY,
                schema_version VARCHAR NOT NULL,
                run_id VARCHAR NOT NULL,
                token_id VARCHAR NOT NULL,
                decision_event_id VARCHAR NOT NULL,
                execution_event_id VARCHAR NOT NULL,
                decision_snapshot_sha256 VARCHAR NOT NULL,
                execution_snapshot_sha256 VARCHAR NOT NULL,
                requested_latency_ms INTEGER NOT NULL,
                effective_latency_ms INTEGER NOT NULL,
                maximum_execution_observation_delay_ms INTEGER NOT NULL,
                context_json VARCHAR NOT NULL,
                context_sha256 VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS polymarket_paper_write_revision (
                singleton BOOLEAN PRIMARY KEY CHECK (singleton),
                revision UBIGINT NOT NULL
            );
            INSERT OR IGNORE INTO polymarket_paper_write_revision VALUES (true, 0);
            """
        )
        columns = {
            str(row[1])
            for row in connection.execute(
                "PRAGMA table_info('polymarket_paper_order_context')"
            ).fetchall()
        }
        if "maximum_execution_observation_delay_ms" not in columns:
            connection.execute(
                """
                ALTER TABLE polymarket_paper_order_context
                ADD COLUMN maximum_execution_observation_delay_ms INTEGER DEFAULT 0
                """
            )

    @staticmethod
    def _validate_decision(
        decision: PolymarketRecordedBook,
        *,
        outcome: str,
    ) -> tuple[PolymarketFiveMinuteMarket, str]:
        normalized_outcome = str(outcome or "").strip().title()
        if normalized_outcome not in {"Up", "Down"}:
            raise ValueError("Polymarket outcome must be Up or Down")
        market = decision.market
        expected_token = (
            market.up_token_id if normalized_outcome == "Up" else market.down_token_id
        )
        if (
            decision.token_id != expected_token
            or decision.outcome != normalized_outcome
        ):
            raise ValueError("decision book does not match the requested outcome")
        if not (market.event_start_ms <= decision.received_wall_ms < market.end_ms):
            raise ValueError("decision book lies outside the five-minute market window")
        return market, normalized_outcome

    @staticmethod
    def _validate_limit(
        value: object,
        *,
        tick_size: Decimal,
        name: str,
    ) -> Decimal:
        price = _decimal(value, name=name, positive=True)
        if price >= 1:
            raise ValueError(f"{name} must be below one")
        if not _tick_aligned(price, tick_size):
            raise ValueError(f"{name} is not aligned to the decision-time tick")
        return price

    def _select_execution(
        self,
        decision: PolymarketRecordedBook,
        *,
        latency_ms: int,
    ) -> _ExecutionSelection:
        execution = self.replay.first_book_after_latency(
            decision,
            latency_ms=latency_ms,
            maximum_observation_delay_ms=(self.maximum_execution_observation_delay_ms),
        )
        minimum_time = decision.received_wall_ms + int(latency_ms)
        if execution is None:
            return _ExecutionSelection(
                book=None,
                execution_time_ms=minimum_time,
                effective_latency_ms=int(latency_ms),
                snapshot_sha256=decision.snapshot.source_payload_sha256,
                event_id="",
            )
        observed_latency_ms = math.ceil(
            max(
                0,
                execution.received_monotonic_ns - decision.received_monotonic_ns,
            )
            / 1_000_000
        )
        return _ExecutionSelection(
            book=execution,
            execution_time_ms=max(minimum_time, execution.received_wall_ms),
            effective_latency_ms=max(int(latency_ms), observed_latency_ms),
            snapshot_sha256=execution.snapshot.source_payload_sha256,
            event_id=execution.event_id,
        )

    def _latest_consumed_monotonic_ns(self) -> int:
        rows = (
            self.store.connect()
            .execute(
                """
            SELECT token_id, decision_event_id, execution_event_id
            FROM polymarket_paper_order_context
            WHERE run_id = ?
            """,
                [self.replay.run_id],
            )
            .fetchall()
        )
        latest_monotonic_ns = -1
        for token_id, decision_event_id, execution_event_id in rows:
            for event_id in (str(decision_event_id), str(execution_event_id)):
                if not event_id:
                    continue
                try:
                    recorded = self.replay.book_for_event(event_id, str(token_id))
                except KeyError as exc:
                    raise ValueError(
                        "existing paper context is absent from replay evidence"
                    ) from exc
                latest_monotonic_ns = max(
                    latest_monotonic_ns,
                    recorded.received_monotonic_ns,
                )
        return latest_monotonic_ns

    def _validate_replay_chronology(
        self,
        decision: PolymarketRecordedBook,
    ) -> None:
        latest_monotonic_ns = self._latest_consumed_monotonic_ns()
        if decision.received_monotonic_ns <= latest_monotonic_ns:
            raise ValueError(
                "paper decision must follow every previously consumed replay state"
            )

    def _write_revision(self) -> int:
        """Read the revision used to admit the next paper mutation.

        Returns:
            The committed journal revision.

        Raises:
            ValueError: The journal revision row is missing.
            duckdb.Error: The revision could not be read.
        """
        row = (
            self.store.connect()
            .execute("SELECT revision FROM polymarket_paper_write_revision")
            .fetchone()
        )
        if row is None:
            raise ValueError("paper journal write revision is missing")
        return int(row[0])

    @contextmanager
    def _write_at_revision(self, expected_revision: int) -> Iterator[None]:
        """Bind a paper mutation to the journal revision used for its checks.

        Args:
            expected_revision: Revision read before checking replay or inventory.

        Yields:
            Control inside the journal transaction after claiming its next revision.

        Raises:
            ValueError: Another mutation already advanced the journal.
            duckdb.Error: The transaction conflicts or cannot be persisted.
        """
        with self.journal.write_transaction():
            claimed = (
                self.store.connect()
                .execute(
                    """
                    UPDATE polymarket_paper_write_revision
                    SET revision = revision + 1
                    WHERE singleton AND revision = ?
                    RETURNING revision
                    """,
                    [expected_revision],
                )
                .fetchone()
            )
            if claimed is None:
                raise ValueError("paper journal changed while preparing the operation")
            yield

    def _execute(
        self,
        intent: PaperOrderIntent,
        *,
        market: PolymarketFiveMinuteMarket,
        decision: PolymarketRecordedBook,
        total_latency_ms: int,
        submission_latency_ms: int,
        closing_position: bool,
        expected_revision: int,
        opening_guard: AbstractContextManager[None] | None = None,
    ) -> tuple[
        PaperExecutionResult, _ExecutionSelection, PolymarketPaperPosition | None
    ]:
        """Publish the simulated order, replay context and opening result.

        Args:
            intent: Validated order, including the owned lot for a close.
            market: Retained market supplying the fee schedule.
            decision: Retained book at the decision boundary.
            total_latency_ms: Decision and submission delay in milliseconds.
            submission_latency_ms: Minimum delay from intent creation.
            closing_position: Apply the execution against its owned lot.
            expected_revision: Revision used to prepare the order.
            opening_guard: Optional operator admission held through publication.

        Returns:
            Execution result, selected replay evidence and the opening
            position at publication if a buy filled.

        Raises:
            ValueError: Execution evidence is invalid or the journal advanced.
            duckdb.Error: The journal write conflicts or cannot be committed.
        """
        selection = self._select_execution(
            decision,
            latency_ms=total_latency_ms,
        )
        snapshot = (
            selection.book.snapshot
            if selection.book is not None
            else replace(decision.snapshot, connected=False, gap_free=False)
        )
        if selection.book is not None and not _tick_aligned(
            intent.limit_price, selection.book.tick_size
        ):
            raise ValueError("order limit is not aligned to the execution-time tick")
        adapter = PolymarketPaperExecutionAdapter(
            self.journal,
            fee=market.fee_schedule.fee_model(),
        )
        with ExitStack() as publication, self._write_at_revision(expected_revision):
            result = adapter.execute_aggressive(
                intent,
                snapshot,
                execution_time_ms=selection.execution_time_ms,
                submission_latency_ms=int(submission_latency_ms),
                maximum_book_age_ms=self.maximum_book_age_ms,
                closing_position=closing_position,
            )
            self._record_context(
                intent,
                decision=decision,
                selection=selection,
                latency_ms=int(total_latency_ms),
            )
            position = (
                self._position(intent.intent_id)
                if not closing_position and result.filled_quantity > 0
                else None
            )
            if opening_guard is not None:
                # The outer stack holds the marker until the journal commits.
                publication.enter_context(opening_guard)
        return result, selection, position

    def open_position(
        self,
        *,
        position_id: str,
        decision: PolymarketRecordedBook,
        outcome: str,
        quantity: object,
        maximum_price: object,
        submission_latency_ms: int,
        decision_delay_ms: int = 0,
        order_type: str = "FAK",
        opening_guard: AbstractContextManager[None] | None = None,
    ) -> tuple[PolymarketPaperPosition | None, PaperExecutionResult]:
        """Simulate and journal an opening buy against the retained replay.

        Args:
            position_id: Stable identity for the proposed opening lot.
            decision: Retained book observed before the order decision.
            outcome: Selected market outcome for the buy.
            quantity: Requested base token units.
            maximum_price: Buy limit per token in quote units.
            submission_latency_ms: Positive submission delay in milliseconds.
            decision_delay_ms: Additional simulated decision time in milliseconds.
            order_type: FAK or FOK execution policy.
            opening_guard: Optional operator admission checked before writing.

        Returns:
            Paper inventory at opening publication if filled, together with
            the execution result.

        Raises:
            ValueError: The evidence is invalid or the journal advanced during preparation.
            duckdb.Error: The required journal evidence could not be persisted.
        """
        expected_revision = self._write_revision()
        reconciliation = self.reconcile()
        if not reconciliation.can_open:
            raise ValueError(
                f"Polymarket paper reconciliation blocks open: {reconciliation.asdict()}"
            )
        market, normalized_outcome = self._validate_decision(
            decision,
            outcome=outcome,
        )
        self._validate_replay_chronology(decision)
        requested_quantity = _decimal(quantity, name="quantity", positive=True)
        if requested_quantity < market.minimum_order_size:
            raise ValueError("quantity is below the market minimum order size")
        limit = self._validate_limit(
            maximum_price,
            tick_size=decision.tick_size,
            name="maximum_price",
        )
        latency = int(submission_latency_ms)
        if latency <= 0 or latency > 60_000:
            raise ValueError("submission_latency_ms must lie in [1, 60000]")
        decision_delay = int(decision_delay_ms)
        if decision_delay < 0 or decision_delay > 60_000:
            raise ValueError("decision_delay_ms must lie in [0, 60000]")
        total_latency = decision_delay + latency
        if total_latency > 60_000:
            raise ValueError("decision delay plus submission latency exceeds 60000ms")
        normalized_order_type = str(order_type or "").strip().upper()
        if normalized_order_type not in {"FAK", "FOK"}:
            raise ValueError("Polymarket paper order_type must be FAK or FOK")
        created_at = decision.received_wall_ms + decision_delay
        expires_at = min(market.end_ms, created_at + self.order_ttl_ms)
        if expires_at <= created_at:
            raise ValueError("paper order has no valid lifetime before market end")
        intent_id = paper_intent_id(self.venue, position_id, "open")
        intent = PaperOrderIntent(
            intent_id=intent_id,
            venue=self.venue,
            market_id=market.condition_id,
            asset_id=decision.token_id,
            symbol=market.asset,
            outcome=normalized_outcome,
            side="BUY",
            order_type=normalized_order_type,
            limit_price=limit,
            quantity=requested_quantity,
            created_at_ms=created_at,
            expires_at_ms=expires_at,
        )
        result, _selection, position = self._execute(
            intent,
            market=market,
            decision=decision,
            total_latency_ms=total_latency,
            submission_latency_ms=latency,
            closing_position=False,
            expected_revision=expected_revision,
            opening_guard=opening_guard,
        )
        return position, result

    def close_position(
        self,
        *,
        opening_intent_id: str,
        decision: PolymarketRecordedBook,
        quantity: object | None = None,
        minimum_price: object,
        submission_latency_ms: int,
    ) -> tuple[PolymarketPaperClose | None, PaperExecutionResult]:
        """Simulate a sell against one bot-owned paper inventory.

        Args:
            opening_intent_id: Original opening intent that owns the lot.
            decision: Retained book for its market and token.
            quantity: Requested base units, or None to close all remaining units.
            minimum_price: Sell limit per token in quote units.
            submission_latency_ms: Positive submission delay in milliseconds.

        Returns:
            A close receipt when any quantity filled and the execution result.

        Raises:
            ValueError: The decision is invalid or the journal advanced during preparation.
            duckdb.Error: The required journal evidence could not be persisted.
        """
        expected_revision = self._write_revision()
        reconciliation = self.reconcile()
        if not reconciliation.can_close:
            raise ValueError(
                f"Polymarket paper reconciliation blocks close: {reconciliation.asdict()}"
            )
        owned = next(
            (
                item
                for item in reconciliation.journal.inventory
                if item.opening_intent_id == opening_intent_id
                and item.remaining_quantity > 0
            ),
            None,
        )
        if owned is None:
            raise ValueError("opening intent has no remaining bot-owned inventory")
        parent = self.journal.intent(opening_intent_id)
        market = self._market(parent.market_id)
        if decision.token_id != parent.asset_id or decision.market != market:
            raise ValueError("close decision does not match bot-owned inventory")
        self._validate_replay_chronology(decision)
        requested_quantity = (
            owned.remaining_quantity
            if quantity is None
            else _decimal(quantity, name="quantity", positive=True)
        )
        if requested_quantity > owned.remaining_quantity:
            raise ValueError("close quantity exceeds bot-owned inventory")
        if requested_quantity < market.minimum_order_size:
            raise ValueError("close quantity is below the market minimum order size")
        limit = self._validate_limit(
            minimum_price,
            tick_size=decision.tick_size,
            name="minimum_price",
        )
        latency = int(submission_latency_ms)
        if latency <= 0 or latency > 60_000:
            raise ValueError("submission_latency_ms must lie in [1, 60000]")
        created_at = decision.received_wall_ms
        expires_at = min(market.end_ms, created_at + self.order_ttl_ms)
        if expires_at <= created_at:
            raise ValueError("paper close has no valid lifetime before market end")
        attempt = self._next_close_attempt(opening_intent_id)
        intent_id = paper_intent_id(
            self.venue,
            opening_intent_id,
            "close",
            attempt=attempt,
        )
        intent = PaperOrderIntent(
            intent_id=intent_id,
            venue=self.venue,
            market_id=parent.market_id,
            asset_id=parent.asset_id,
            symbol=parent.symbol,
            outcome=parent.outcome,
            side="SELL",
            order_type="FAK",
            limit_price=limit,
            quantity=requested_quantity,
            created_at_ms=created_at,
            expires_at_ms=expires_at,
            parent_inventory_id=opening_intent_id,
        )
        result, selection, _position = self._execute(
            intent,
            market=market,
            decision=decision,
            total_latency_ms=latency,
            submission_latency_ms=latency,
            closing_position=True,
            expected_revision=expected_revision,
        )
        if result.filled_quantity <= 0:
            return None, result
        opening = self.journal.current(opening_intent_id)
        with localcontext(_PAPER_QUOTE_CONTEXT):
            entry_fee = opening.cumulative_fee_quote * (
                result.filled_quantity / opening.cumulative_filled_quantity
            )
            entry_cost = opening.average_fill_price * result.filled_quantity
            exit_proceeds = result.average_fill_price * result.filled_quantity
            realized = exit_proceeds - entry_cost - entry_fee - result.fee_quote
        return (
            PolymarketPaperClose(
                closing_intent_id=intent_id,
                opening_intent_id=opening_intent_id,
                quantity=result.filled_quantity,
                average_entry_price=opening.average_fill_price,
                average_exit_price=result.average_fill_price,
                entry_fee_quote=entry_fee,
                exit_fee_quote=result.fee_quote,
                realized_pnl_quote=realized,
                closed_at_ms=selection.execution_time_ms,
            ),
            result,
        )

    def settle_position(
        self,
        *,
        opening_intent_id: str,
        resolution: PolymarketResolutionEvidence,
    ) -> PolymarketPaperSettlement:
        """Apply or replay the official paper settlement for one owned lot.

        Args:
            opening_intent_id: Bot-owned opening intent from this replay.
            resolution: Exact official outcome evidence retained by the replay.

        Returns:
            The paper settlement receipt and allocated quote cash, including
            on a repeat with the original resolution.

        Raises:
            ValueError: The resolution is invalid or the journal advanced during preparation.
            duckdb.Error: The paper journal could not be read or updated.
        """
        expected_revision = self._write_revision()
        reconciliation = self.reconcile()
        if not reconciliation.can_close:
            raise ValueError(
                "Polymarket paper reconciliation blocks settlement: "
                f"{reconciliation.asdict()}"
            )
        owned = next(
            (
                item
                for item in reconciliation.journal.inventory
                if item.opening_intent_id == opening_intent_id
            ),
            None,
        )
        if owned is None:
            raise ValueError("opening intent has no remaining bot-owned inventory")
        quantity = owned.remaining_quantity
        if quantity <= 0:
            try:
                quantity = self.journal.settlement(opening_intent_id).quantity
            except KeyError:
                raise ValueError(
                    "opening intent has no remaining bot-owned inventory"
                ) from None
        official = next(
            (
                item
                for item in self.replay.resolutions
                if item.event_id == resolution.event_id
            ),
            None,
        )
        if official is None or official != resolution:
            raise ValueError("resolution is not immutable evidence from this replay")
        parent = self.journal.intent(opening_intent_id)
        if resolution.condition_id != parent.market_id:
            raise ValueError("resolution market does not match bot-owned inventory")
        payout = (
            Decimal("1")
            if resolution.winning_asset_id == parent.asset_id
            else Decimal("0")
        )
        settlement_id = (
            "paper-polymarket-settlement-"
            + _canonical_sha256(
                {
                    "opening_intent_id": opening_intent_id,
                    "resolution_event_id": resolution.event_id,
                }
            )[:32]
        )
        with self._write_at_revision(expected_revision):
            settlement = self.journal.record_settlement(
                settlement_id=settlement_id,
                opening_intent_id=opening_intent_id,
                quantity=quantity,
                payout_per_unit=payout,
                fee_quote=Decimal("0"),
                occurred_at_ms=resolution.resolved_at_ms,
                source_event_id=resolution.event_id,
                source_payload_sha256=resolution.event_sha256,
            )
        opening = self.journal.current(opening_intent_id)
        with localcontext(_PAPER_QUOTE_CONTEXT):
            entry_fee = opening.cumulative_fee_quote * (
                settlement.quantity / opening.cumulative_filled_quantity
            )
            entry_cost = opening.average_fill_price * settlement.quantity
            gross_payout = settlement.payout_per_unit * settlement.quantity
            realized = gross_payout - entry_cost - entry_fee
        return PolymarketPaperSettlement(
            settlement_id=settlement.settlement_id,
            opening_intent_id=opening_intent_id,
            quantity=settlement.quantity,
            payout_per_unit=settlement.payout_per_unit,
            gross_payout_quote=gross_payout,
            entry_cost_quote=entry_cost,
            entry_fee_quote=entry_fee,
            realized_pnl_quote=realized,
            resolved_at_ms=settlement.occurred_at_ms,
            resolution_event_id=resolution.event_id,
        )

    def _market(self, condition_id: str) -> PolymarketFiveMinuteMarket:
        for market in self.replay.markets:
            if market.condition_id == condition_id:
                return market
        raise ValueError("paper intent market is absent from replay evidence")

    def _replay_for_run(self, run_id: str) -> PolymarketEvidenceReplay:
        selected = str(run_id or "").strip()
        replay = self._replay_cache.get(selected)
        if replay is None:
            replay = PolymarketEvidenceReplay.load(
                self.store,
                run_id=selected,
                allow_segmented_gaps=self.allow_segmented_gaps,
            )
            self._replay_cache[selected] = replay
        return replay

    def _next_close_attempt(self, opening_intent_id: str) -> int:
        row = (
            self.store.connect()
            .execute(
                """
            SELECT count(*) FROM paper_order_intent
            WHERE parent_inventory_id = ?
            """,
                [opening_intent_id],
            )
            .fetchone()
        )
        return int(row[0]) + 1

    def _record_context(
        self,
        intent: PaperOrderIntent,
        *,
        decision: PolymarketRecordedBook,
        selection: _ExecutionSelection,
        latency_ms: int,
    ) -> None:
        effective_latency = selection.effective_latency_ms
        payload = {
            "schema_version": POLYMARKET_PAPER_CONTEXT_SCHEMA_VERSION,
            "intent_id": intent.intent_id,
            "run_id": self.replay.run_id,
            "token_id": intent.asset_id,
            "decision_event_id": decision.event_id,
            "execution_event_id": selection.event_id,
            "decision_snapshot_sha256": decision.snapshot.source_payload_sha256,
            "execution_snapshot_sha256": selection.snapshot_sha256,
            "requested_latency_ms": int(latency_ms),
            "effective_latency_ms": effective_latency,
            "maximum_execution_observation_delay_ms": (
                self.maximum_execution_observation_delay_ms
            ),
        }
        payload_json = _canonical_json(payload)
        payload_sha = hashlib.sha256(payload_json.encode("ascii")).hexdigest()
        existing = (
            self.store.connect()
            .execute(
                """
            SELECT context_sha256 FROM polymarket_paper_order_context
            WHERE intent_id = ?
            """,
                [intent.intent_id],
            )
            .fetchone()
        )
        if existing is not None:
            if str(existing[0]) != payload_sha:
                raise ValueError(
                    "paper intent context already exists with other evidence"
                )
            return
        self.store.connect().execute(
            """
            INSERT INTO polymarket_paper_order_context (
                intent_id, schema_version, run_id, token_id,
                decision_event_id, execution_event_id,
                decision_snapshot_sha256, execution_snapshot_sha256,
                requested_latency_ms, effective_latency_ms,
                maximum_execution_observation_delay_ms,
                context_json, context_sha256
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            [
                intent.intent_id,
                POLYMARKET_PAPER_CONTEXT_SCHEMA_VERSION,
                self.replay.run_id,
                intent.asset_id,
                decision.event_id,
                selection.event_id,
                decision.snapshot.source_payload_sha256,
                selection.snapshot_sha256,
                int(latency_ms),
                effective_latency,
                self.maximum_execution_observation_delay_ms,
                payload_json,
                payload_sha,
            ],
        )

    def _context_errors(
        self,
        journal_report: PaperReconciliationReport,
    ) -> tuple[str, ...]:
        connection = self.store.connect()
        intent_rows = connection.execute(
            """
            SELECT intent_id, asset_id FROM paper_order_intent
            WHERE venue = 'polymarket' ORDER BY intent_id
            """
        ).fetchall()
        context_rows = connection.execute(
            """
            SELECT intent_id, schema_version, run_id, token_id,
                   decision_event_id, execution_event_id,
                   decision_snapshot_sha256, execution_snapshot_sha256,
                   requested_latency_ms, effective_latency_ms,
                   maximum_execution_observation_delay_ms,
                   context_json, context_sha256
            FROM polymarket_paper_order_context ORDER BY intent_id
            """
        ).fetchall()
        intent_assets = {str(row[0]): str(row[1]) for row in intent_rows}
        contexts = {str(row[0]): row for row in context_rows}
        errors: list[str] = []
        missing = sorted(set(intent_assets) - set(contexts))
        extra = sorted(set(contexts) - set(intent_assets))
        errors.extend(f"paper_context_missing:{intent_id}" for intent_id in missing)
        errors.extend(
            f"paper_context_without_intent:{intent_id}" for intent_id in extra
        )
        active_ids = {
            item.opening_intent_id
            for item in journal_report.inventory
            if item.remaining_quantity > 0
        } | set(journal_report.blocking_intent_ids)
        for intent_id, row in contexts.items():
            payload = {
                "schema_version": str(row[1]),
                "intent_id": intent_id,
                "run_id": str(row[2]),
                "token_id": str(row[3]),
                "decision_event_id": str(row[4]),
                "execution_event_id": str(row[5]),
                "decision_snapshot_sha256": str(row[6]),
                "execution_snapshot_sha256": str(row[7]),
                "requested_latency_ms": int(row[8]),
                "effective_latency_ms": int(row[9]),
                "maximum_execution_observation_delay_ms": int(row[10]),
            }
            payload_json = _canonical_json(payload)
            if str(row[1]) != POLYMARKET_PAPER_CONTEXT_SCHEMA_VERSION:
                errors.append(f"paper_context_schema_mismatch:{intent_id}")
            if payload_json != str(row[11]):
                errors.append(f"paper_context_payload_mismatch:{intent_id}")
            if hashlib.sha256(payload_json.encode("ascii")).hexdigest() != str(row[12]):
                errors.append(f"paper_context_hash_mismatch:{intent_id}")
            if intent_assets.get(intent_id) != str(row[3]):
                errors.append(f"paper_context_token_mismatch:{intent_id}")
            if intent_id in active_ids and str(row[2]) != self.replay.run_id:
                errors.append(f"active_paper_context_run_mismatch:{intent_id}")
            if str(row[2]) == self.replay.run_id:
                try:
                    decision = self.replay.book_for_event(str(row[4]), str(row[3]))
                except KeyError:
                    errors.append(f"paper_context_decision_missing:{intent_id}")
                else:
                    if decision.snapshot.source_payload_sha256 != str(row[6]):
                        errors.append(
                            f"paper_context_decision_hash_mismatch:{intent_id}"
                        )
                execution_event = str(row[5])
                if execution_event:
                    try:
                        execution = self.replay.book_for_event(
                            execution_event,
                            str(row[3]),
                        )
                    except KeyError:
                        errors.append(f"paper_context_execution_missing:{intent_id}")
                    else:
                        if execution.snapshot.source_payload_sha256 != str(row[7]):
                            errors.append(
                                f"paper_context_execution_hash_mismatch:{intent_id}"
                            )
        settlements = connection.execute(
            """
            SELECT settlement_id, opening_intent_id, payout_per_unit,
                   source_event_id, source_payload_sha256
            FROM paper_inventory_settlement
            WHERE venue = 'polymarket' ORDER BY settlement_id
            """
        ).fetchall()
        for (
            settlement_id,
            opening_id,
            payout,
            source_event_id,
            source_sha,
        ) in settlements:
            context = contexts.get(str(opening_id))
            if context is None:
                errors.append(f"paper_settlement_context_missing:{settlement_id}")
                continue
            settlement_run = str(context[2])
            try:
                settlement_replay = self._replay_for_run(settlement_run)
            except (KeyError, RuntimeError, TypeError, ValueError) as exc:
                errors.append(
                    f"paper_settlement_run_invalid:{settlement_id}:"
                    f"{exc.__class__.__name__}"
                )
                continue
            resolution_by_event = {
                item.event_id: item for item in settlement_replay.resolutions
            }
            resolution = resolution_by_event.get(str(source_event_id))
            if resolution is None:
                errors.append(f"paper_settlement_resolution_missing:{settlement_id}")
                continue
            if resolution.event_sha256 != str(source_sha):
                errors.append(
                    f"paper_settlement_resolution_hash_mismatch:{settlement_id}"
                )
            try:
                parent = self.journal.intent(str(opening_id))
            except KeyError:
                errors.append(f"paper_settlement_parent_missing:{settlement_id}")
                continue
            expected_payout = (
                Decimal("1")
                if resolution.winning_asset_id == parent.asset_id
                else Decimal("0")
            )
            if resolution.condition_id != parent.market_id:
                errors.append(f"paper_settlement_market_mismatch:{settlement_id}")
            if Decimal(str(payout)) != expected_payout:
                errors.append(f"paper_settlement_payout_mismatch:{settlement_id}")
        return tuple(sorted(set(errors)))

    @contextmanager
    def _read_snapshot(self) -> Iterator[None]:
        """Hold a consistent view of the recorder and its paper journal.

        Yields:
            One read snapshot. The caller retains ownership of an existing
            transaction.

        Raises:
            duckdb.Error: The original database or read snapshot cannot be used.
        """
        connection = self.store.connect()
        transaction_id = "SELECT current_transaction_id()"
        observed = connection.execute(transaction_id).fetchone()
        # Autocommit statements get separate IDs. A caller's transaction
        # keeps its ID and already supplies the required snapshot boundary.
        if observed == connection.execute(transaction_id).fetchone():
            yield
            return
        connection.begin()
        try:
            yield
        finally:
            connection.rollback()

    def reconcile(self) -> PolymarketPaperReconciliation:
        """Read the paper journal, recorder evidence and context in one snapshot.

        Returns:
            Inventory, unresolved orders and evidence diagnostics from one
            database generation.

        Raises:
            duckdb.Error: The original database or read snapshot cannot be used.
            ValueError: The retained execution evidence cannot be interpreted.
        """
        with self._read_snapshot():
            return self._reconcile_snapshot()

    def _reconcile_snapshot(self) -> PolymarketPaperReconciliation:
        journal_report = self.journal.reconcile(self.venue)
        evidence_errors = list(self.store.resume_integrity_errors(self.replay.run_id))
        run = (
            self.store.connect()
            .execute(
                """
            SELECT status FROM polymarket_recorder_run WHERE run_id = ?
            """,
                [self.replay.run_id],
            )
            .fetchone()
        )
        run_status = "" if run is None else str(run[0])
        status_allowed = run_status == "complete" or (
            self.allow_segmented_gaps and run_status == "degraded"
        )
        if not status_allowed:
            evidence_errors.append("paper_replay_run_not_complete")
        try:
            PolymarketEvidenceReplay.validate_stream_gaps(
                self.store,
                self.replay.run_id,
                allow_segmented_gaps=self.allow_segmented_gaps,
            )
        except ValueError as exc:
            evidence_errors.append(
                f"paper_replay_gap_invalid:{exc.__class__.__name__}:{exc}"
            )
        try:
            stored_resolutions = load_official_resolutions(
                self.store,
                run_id=self.replay.run_id,
            )
            replay_by_condition = {
                item.condition_id: item for item in self.replay.resolutions
            }
            expected_external_ids = {
                item.event_id
                for item in self.replay.resolutions
                if item.source == "clob_gamma_crosscheck"
            }
            stored_ids = {item.resolution_id for item in stored_resolutions}
            source_mismatch = any(
                item.condition_id not in replay_by_condition
                or replay_by_condition[item.condition_id].winning_asset_id
                != item.winning_asset_id
                for item in stored_resolutions
            )
            if not expected_external_ids.issubset(stored_ids) or source_mismatch:
                evidence_errors.append("paper_replay_resolution_set_mismatch")
        except ValueError as exc:
            evidence_errors.append(
                f"paper_replay_resolution_invalid:{exc.__class__.__name__}:{exc}"
            )
        return PolymarketPaperReconciliation(
            venue=self.venue,
            journal=journal_report,
            evidence_errors=tuple(sorted(set(evidence_errors))),
            context_errors=self._context_errors(journal_report),
        )

    def position_snapshot(
        self,
    ) -> tuple[PolymarketPaperReconciliation, tuple[PolymarketPaperPosition, ...]]:
        """Read paper reconciliation and position details together.

        Returns:
            Reconciliation and owned positions from one journal and recorder
            snapshot. An unresolved report has an empty position list.

        Raises:
            ValueError: The journal or a retained paper position conflicts.
            duckdb.Error: The original database or read snapshot cannot be used.
        """
        with self._read_snapshot():
            reconciliation = self.reconcile()
            if not reconciliation.ok:
                return reconciliation, ()
            positions = tuple(
                self._position_from_inventory(inventory)
                for inventory in reconciliation.journal.inventory
                if inventory.remaining_quantity > 0
            )
            return reconciliation, positions

    def positions(self) -> tuple[PolymarketPaperPosition, ...]:
        """List open paper lots with their reconciled quantities and entry cash.

        Returns:
            Owned positions from one consistent journal and recorder snapshot.

        Raises:
            ValueError: The journal or a retained paper position conflicts.
            duckdb.Error: The original database or read snapshot cannot be used.
        """
        reconciliation, positions = self.position_snapshot()
        if not reconciliation.ok:
            raise ValueError(
                f"Polymarket paper positions are not reconcilable: {reconciliation.asdict()}"
            )
        return positions

    def inspect_opening(
        self, opening_intent_id: str
    ) -> tuple[
        PolymarketPaperReconciliation,
        tuple[PolymarketPaperPosition, ...],
        PolymarketPaperOpeningReceipt,
    ]:
        """Read the original opening receipt and current paper status.

        Args:
            opening_intent_id: Original bot-owned opening from this replay.

        Returns:
            Reconciliation, open positions and the selected opening receipt,
            including the latest close and official settlement when retained.

        Raises:
            KeyError: The intent does not exist.
            ValueError: Reconciliation, ownership or execution evidence conflicts.
            duckdb.Error: The database snapshot could not be verified.
        """
        with self._read_snapshot():
            reconciliation, positions = self.position_snapshot()
            if not reconciliation.ok:
                raise ValueError(
                    "Polymarket paper opening evidence is not reconcilable"
                )
            intent = self.journal.intent(opening_intent_id)
            if (
                intent.venue != self.venue
                or intent.side != "BUY"
                or intent.parent_inventory_id
            ):
                raise ValueError("intent is not a Polymarket paper opening")
            execution, decision_event_id, execution_event_id = (
                self._verified_order_execution(intent.intent_id)
            )
            remaining = next(
                (
                    item.remaining_quantity
                    for item in reconciliation.journal.inventory
                    if item.opening_intent_id == intent.intent_id
                ),
                Decimal("0"),
            )
            try:
                settlement = self.journal.settlement(intent.intent_id)
            except KeyError:
                settlement = None
            close_count = self._next_close_attempt(intent.intent_id) - 1
            latest_close = (
                self._close_receipt(intent.intent_id, close_count)
                if close_count
                else None
            )
            return (
                reconciliation,
                positions,
                PolymarketPaperOpeningReceipt(
                    intent=intent,
                    run_id=self.replay.run_id,
                    decision_event_id=decision_event_id,
                    execution_event_id=execution_event_id,
                    execution=execution,
                    current=self.journal.current(intent.intent_id),
                    remaining_quantity=remaining,
                    settlement=settlement,
                    close_attempt_count=close_count,
                    latest_close=latest_close,
                ),
            )

    def _verified_order_execution(
        self, intent_id: str
    ) -> tuple[PaperOrderExecutionReceipt, str, str]:
        """Bind the original order execution to the selected replay.

        Args:
            intent_id: Order from the caller's reconciled journal snapshot.

        Returns:
            The execution receipt, decision book ID and execution book ID.

        Raises:
            ValueError: The original execution or recorder run conflicts.
            duckdb.Error: The retained evidence could not be read.
        """
        context = (
            self.store.connect()
            .execute(
                """
            SELECT run_id, decision_event_id, execution_event_id,
                   execution_snapshot_sha256
            FROM polymarket_paper_order_context WHERE intent_id = ?
            """,
                [intent_id],
            )
            .fetchone()
        )
        if context is None or context[0] != self.replay.run_id:
            raise ValueError("paper order belongs to another recorder run")
        execution = self.journal.execution_receipt(intent_id)
        if execution.source_payload_sha256 != context[3]:
            raise ValueError("paper order execution disagrees with replay context")
        return execution, str(context[1]), str(context[2])

    def _close_receipt(
        self, opening_id: str, attempt: int
    ) -> PolymarketPaperCloseReceipt:
        """Read a broker-assigned close attempt from the reconciled snapshot.

        Args:
            opening_id: Original position's opening intent.
            attempt: Persisted ordinal of the close attempt.

        Returns:
            The original close execution and its current journal state.

        Raises:
            ValueError: The close attempt cannot be bound to the opening or replay.
            duckdb.Error: The retained evidence could not be read.
        """
        close_id = paper_intent_id(self.venue, opening_id, "close", attempt=attempt)
        try:
            intent = self.journal.intent(close_id)
        except KeyError as exc:
            raise ValueError("latest paper close attempt identity is missing") from exc
        if (
            intent.venue != self.venue
            or intent.parent_inventory_id != opening_id
            or intent.side != "SELL"
        ):
            raise ValueError(
                "latest paper close does not belong to the selected opening"
            )
        execution, decision_event_id, execution_event_id = (
            self._verified_order_execution(close_id)
        )
        return PolymarketPaperCloseReceipt(
            intent=intent,
            decision_event_id=decision_event_id,
            execution_event_id=execution_event_id,
            execution=execution,
            current=self.journal.current(close_id),
        )

    def stop_all_positions(
        self,
        *,
        submission_latency_ms: int,
    ) -> PolymarketPaperStopReport:
        """Close or officially settle every provably bot-owned paper position."""

        latency = int(submission_latency_ms)
        if latency <= 0 or latency > 60_000:
            raise ValueError("submission_latency_ms must lie in [1, 60000]")
        errors: list[str] = []
        close_fills = 0
        settlements = 0
        initial = self.reconcile()
        if not initial.can_close:
            return PolymarketPaperStopReport(
                status="STOPPING",
                close_fill_count=0,
                settlement_count=0,
                remaining_opening_intent_ids=tuple(
                    item.opening_intent_id
                    for item in initial.journal.inventory
                    if item.remaining_quantity > 0
                ),
                blocking_intent_ids=initial.journal.blocking_intent_ids,
                errors=tuple(
                    sorted(
                        set(
                            (
                                *initial.position_errors,
                                *initial.journal.integrity_errors,
                                *initial.journal.ownership_errors,
                            )
                        )
                    )
                ),
            )

        resolutions = {
            item.condition_id: item
            for item in self.replay.resolutions
            if item.source == "clob_gamma_crosscheck"
        }
        for position in self.positions():
            resolution = resolutions.get(position.market_id)
            if resolution is None:
                continue
            try:
                self.settle_position(
                    opening_intent_id=position.opening_intent_id,
                    resolution=resolution,
                )
            except Exception as exc:  # noqa: BLE001 - stop must preserve all failures
                errors.append(
                    f"settlement:{position.opening_intent_id}:"
                    f"{exc.__class__.__name__}:{exc}"
                )
            else:
                settlements += 1

        max_attempts = len(self.replay.books) + 1
        for _attempt in range(max_attempts):
            reconciliation = self.reconcile()
            remaining = [
                item
                for item in reconciliation.journal.inventory
                if item.remaining_quantity > 0
            ]
            if not remaining or not reconciliation.can_close:
                break
            latest = self._latest_consumed_monotonic_ns()
            candidates: list[tuple[int, str, PolymarketRecordedBook]] = []
            for inventory in remaining:
                for book in self.replay.books:
                    if (
                        book.token_id != inventory.asset_id
                        or book.received_monotonic_ns <= latest
                        or self.replay.first_book_after_latency(
                            book,
                            latency_ms=latency,
                            maximum_observation_delay_ms=(
                                self.maximum_execution_observation_delay_ms
                            ),
                        )
                        is None
                    ):
                        continue
                    candidates.append(
                        (
                            book.received_monotonic_ns,
                            inventory.opening_intent_id,
                            book,
                        )
                    )
                    break
            if not candidates:
                break
            _monotonic_ns, opening_id, decision = min(candidates)
            market = decision.market
            try:
                closed, result = self.close_position(
                    opening_intent_id=opening_id,
                    decision=decision,
                    minimum_price=market.tick_size,
                    submission_latency_ms=latency,
                )
            except Exception as exc:  # noqa: BLE001 - stop must preserve all failures
                errors.append(f"close:{opening_id}:{exc.__class__.__name__}:{exc}")
                break
            if closed is None or result.filled_quantity <= 0:
                errors.append(
                    f"close:{opening_id}:unfilled:{result.state}:{result.reason}"
                )
                break
            close_fills += 1

        final = self.reconcile()
        remaining_ids = tuple(
            item.opening_intent_id
            for item in final.journal.inventory
            if item.remaining_quantity > 0
        )
        blockers = final.journal.blocking_intent_ids
        if not final.ok:
            errors.extend(final.position_errors)
            errors.extend(final.journal.integrity_errors)
            errors.extend(final.journal.ownership_errors)
        status = (
            "STOPPED"
            if final.ok and not remaining_ids and not blockers and not errors
            else "STOPPING"
        )
        return PolymarketPaperStopReport(
            status=status,
            close_fill_count=close_fills,
            settlement_count=settlements,
            remaining_opening_intent_ids=remaining_ids,
            blocking_intent_ids=blockers,
            errors=tuple(sorted(set(errors))),
        )

    def _position(self, opening_intent_id: str) -> PolymarketPaperPosition:
        with self._read_snapshot():
            report = self.journal.reconcile(self.venue)
            inventory = next(
                (
                    item
                    for item in report.inventory
                    if item.opening_intent_id == opening_intent_id
                ),
                None,
            )
            if inventory is None or inventory.remaining_quantity <= 0:
                raise ValueError("opening intent has no remaining inventory")
            return self._position_from_inventory(inventory)

    def _position_from_inventory(
        self, inventory: PaperInventory
    ) -> PolymarketPaperPosition:
        """Project one owned lot using details from the same snapshot.

        Args:
            inventory: Reconciled positive inventory in the caller's transaction.

        Returns:
            The position with its original entry quantities, evidence and fees.

        Raises:
            ValueError: The original execution context is unavailable.
        """
        opening_intent_id = inventory.opening_intent_id
        intent = self.journal.intent(opening_intent_id)
        current = self.journal.current(opening_intent_id)
        context = (
            self.store.connect()
            .execute(
                """
            SELECT run_id, decision_event_id, execution_event_id
            FROM polymarket_paper_order_context WHERE intent_id = ?
            """,
                [opening_intent_id],
            )
            .fetchone()
        )
        if context is None:
            raise ValueError("opening intent context is missing")
        market = self._market(intent.market_id)
        with localcontext(_PAPER_QUOTE_CONTEXT):
            remaining_fee = current.cumulative_fee_quote * (
                inventory.remaining_quantity / inventory.opened_quantity
            )
        return PolymarketPaperPosition(
            opening_intent_id=opening_intent_id,
            run_id=str(context[0]),
            market_id=intent.market_id,
            asset=market.asset,
            token_id=intent.asset_id,
            outcome=intent.outcome,
            opened_quantity=inventory.opened_quantity,
            remaining_quantity=inventory.remaining_quantity,
            average_entry_price=current.average_fill_price,
            remaining_entry_fee_quote=remaining_fee,
            opened_at_ms=current.occurred_at_ms,
            decision_event_id=str(context[1]),
            execution_event_id=str(context[2]),
        )


class PolymarketPaperCoordinator:
    """Apply the shared autonomous operator state machine to paper actions."""

    def __init__(
        self,
        broker: PolymarketPaperBroker,
        *,
        control_path: str | Path | None = None,
    ) -> None:
        self.broker = broker
        self.control = AutonomousControl(
            path=(
                Path(control_path)
                if control_path is not None
                else default_polymarket_control_path(broker.store.path)
            ),
            execution_scope="paper",
        )

    def status(self) -> dict[str, object]:
        """Read the current local operator state.

        Returns:
            The marker fields with their control path and recorder run.

        Raises:
            ValueError: The control marker belongs to another execution mode.
        """
        payload = dict(self.control.read())
        payload["path"] = str(self.control.path)
        payload["run_id"] = self.broker.replay.run_id
        return payload

    def opening_guard(
        self, marker: dict[str, object] | None = None
    ) -> AbstractContextManager[None]:
        """Prepare the local control check for a paper opening.

        Args:
            marker: Running marker already observed by the caller, or None
                to read the current marker.

        Returns:
            Context manager that verifies the marker and holds its interlock
            until publication finishes.

        Raises:
            PaperOpeningControlChanged: The observed marker cannot admit an opening.
            ValueError: The current marker read belongs to another execution mode.
        """
        observed = self.control.read() if marker is None else dict(marker)
        state = observed.get("state")
        if state != STATE_RUNNING or observed.get("execution") not in (None, "paper"):
            raise PaperOpeningControlChanged(
                f"Polymarket paper control blocks open while {state}"
            )
        return self.control.admit_paper_open(observed)

    def require_open_allowed(self) -> PolymarketPaperReconciliation:
        """Inspect the operator state and journal before preparing an opening.

        Returns:
            The preliminary reconciliation. Use the opening guard to verify
            the observed marker through publication.

        Raises:
            ValueError: Operator or journal state blocks an opening.
            duckdb.Error: Recorder or journal evidence could not be read.
        """
        state = self.control.state()
        if state != STATE_RUNNING:
            raise ValueError(f"Polymarket paper control blocks open while {state}")
        reconciliation = self.broker.reconcile()
        if not reconciliation.can_open:
            raise ValueError(
                f"Polymarket paper reconciliation blocks open: {reconciliation.asdict()}"
            )
        return reconciliation

    def pause(self) -> dict[str, object]:
        """Pause paper openings and return the current operator report.

        Returns:
            Marker, control path and recorder run after Pause.

        Raises:
            ValueError: The current state or execution mode cannot enter Pause.
            OSError: The control marker could not be published.
        """
        marker = self.control.read()
        state = marker["state"]
        if state == STATE_PAUSED:
            return self.status()
        if state != STATE_RUNNING:
            raise ValueError(f"Polymarket paper cannot pause while {state}")
        self.control.publish(
            STATE_PAUSED,
            note=f"Polymarket run {self.broker.replay.run_id} paused",
            expected_marker=marker,
        )
        return self.status()

    def resume(
        self, *, expected_marker: dict[str, object] | None = None
    ) -> dict[str, object]:
        """Resume paper openings under a new running revision.

        Args:
            expected_marker: Control marker observed before earlier preparation.
                None reads the current marker before inspecting the journal.

        Returns:
            Marker, control path and recorder run after Resume.

        Raises:
            ValueError: The control changed or the journal blocks Resume.
            OSError: The control marker could not be published.
            duckdb.Error: Recorder or journal evidence could not be read.
        """
        marker = self.control.read() if expected_marker is None else expected_marker
        state = marker["state"]
        if state == STATE_STOPPING:
            raise ValueError("Polymarket paper cannot resume while Stop is unresolved")
        reconciliation = self.broker.reconcile()
        if not reconciliation.can_open:
            raise ValueError(
                f"Polymarket paper cannot resume: {reconciliation.asdict()}"
            )
        self.control.publish(
            STATE_RUNNING,
            note=f"Polymarket run {self.broker.replay.run_id} resumed",
            expected_marker=marker,
        )
        return self.status()

    def stop_all_positions(
        self,
        *,
        submission_latency_ms: int,
    ) -> PolymarketPaperStopReport:
        """Publish Stop and reduce or settle eligible paper inventory.

        Args:
            submission_latency_ms: Positive simulated close delay in milliseconds.

        Returns:
            Owned-close and settlement outcomes with remaining obligations.

        Raises:
            ValueError: The close latency is invalid or the control marker changed.
            OSError: The control marker could not be published.
            duckdb.Error: Recorder or journal evidence could not be read.
        """
        stop_marker = self.control.publish(
            STATE_STOPPING,
            note=f"Polymarket run {self.broker.replay.run_id} Stop requested",
        )
        report = self.broker.stop_all_positions(
            submission_latency_ms=submission_latency_ms,
        )
        final_state = STATE_STOPPED if report.stopped else STATE_STOPPING
        self.control.publish(
            final_state,
            note=(
                f"Polymarket run {self.broker.replay.run_id} flat"
                if report.stopped
                else f"Polymarket run {self.broker.replay.run_id} Stop unresolved"
            ),
            expected_marker=stop_marker,
        )
        return report


__all__ = [
    "POLYMARKET_PAPER_CONTEXT_SCHEMA_VERSION",
    "PolymarketPaperBroker",
    "PolymarketPaperClose",
    "PolymarketPaperCloseReceipt",
    "PolymarketPaperCoordinator",
    "PolymarketPaperOpeningReceipt",
    "PolymarketPaperPosition",
    "PolymarketPaperReconciliation",
    "PolymarketPaperSettlement",
    "PolymarketPaperStopReport",
    "default_polymarket_control_path",
]
