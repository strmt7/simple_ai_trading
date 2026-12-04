"""Durable Binance paper broker backed by the shared execution contract."""

from __future__ import annotations

from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
import math
import re
from pathlib import Path
import time
from typing import TYPE_CHECKING, Callable, Iterator, Mapping

import duckdb

from .paper_execution import (
    BinancePaperExecutionAdapter,
    PaperBookSnapshot,
    PaperExecutionResult,
    PaperOrderIntent,
    PaperOrderJournal,
    PaperOrderSnapshot,
    PaperReconciliationReport,
    binance_book_ticker_snapshot,
    paper_intent_id,
)
from .position_transactions import PositionRecoveryPending, position_transaction
from .positions import BOT_OWNER, ClosedTrade, OpenPosition, PositionsStore


if TYPE_CHECKING:
    from .api import BinanceClient


_POSITION_DIAGNOSTIC_CODE = re.compile(
    r"open_positions_entry_[0-9]{1,8}_(?:unknown_fields|missing_fields)"
    r"=[A-Za-z_][A-Za-z0-9_]{0,31}(?=,|:|$)"
    r"|[A-Za-z_][A-Za-z0-9_]{0,63}(?=[:=]|$)"
)


@dataclass(frozen=True)
class RetainedPaperCloseEvidence:
    position_id: str
    opening_intent_id: str
    close_intent_id: str
    event_sha256: str
    filled_quantity: str
    occurred_at_ms: int


@dataclass(frozen=True)
class PaperPositionReconciliation:
    venue: str
    journal: PaperReconciliationReport
    position_errors: tuple[str, ...]
    retained_close_evidence: tuple[RetainedPaperCloseEvidence, ...] = ()
    position_pair_sha256: str | None = None
    position_recovery_pending: bool = False

    @property
    def ok(self) -> bool:
        return self.journal.ok and not self.position_errors

    @property
    def can_open(self) -> bool:
        return self.ok and self.journal.can_open

    @property
    def can_close(self) -> bool:
        return self.ok and self.journal.can_close

    def diagnostic_summary(self) -> dict[str, object]:
        """Summarize paper reconciliation for a bounded operator message.

        Returns:
            Obligation counts, a bounded sample of position error codes
            and whether a committed replacement still requires recovery.
        """
        codes = dict.fromkeys(
            match.group()
            for error in self.position_errors[:5]
            if (match := _POSITION_DIAGNOSTIC_CODE.match(error)) is not None
        )
        return {
            "venue": self.venue,
            **self.journal.diagnostic_summary(),
            "position_error_count": len(self.position_errors),
            "position_error_codes": tuple(codes),
            "retained_close_count": len(self.retained_close_evidence),
            "position_recovery_pending": self.position_recovery_pending,
        }

    def asdict(self) -> dict[str, object]:
        payload = asdict(self)
        if not self.retained_close_evidence:
            payload.pop("retained_close_evidence")
            payload.pop("position_pair_sha256")
        if not self.position_recovery_pending:
            payload.pop("position_recovery_pending")
        payload["ok"] = self.ok
        payload["can_open"] = self.can_open
        payload["can_close"] = self.can_close
        return payload


@dataclass(frozen=True)
class _ObservedBook:
    book: PaperBookSnapshot
    created_at_ms: int
    execution_time_ms: int
    submission_latency_ms: int


class BinancePaperPositionReader:
    """Compare local positions with a previously opened paper journal."""

    def __init__(self, journal: PaperOrderJournal, market_type: str) -> None:
        self.journal = journal
        self.market_type = market_type
        self.venue = f"binance-{market_type}"

    def reconcile_positions(
        self, store: PositionsStore, *, recover_prepared: bool = True
    ) -> PaperPositionReconciliation:
        ledger_errors: tuple[str, ...] = ()
        try:
            with position_transaction(
                store.opening_intents, recover_prepared=recover_prepared
            ) as snapshot:
                try:
                    positions, closed = store.snapshot_from_transaction(snapshot)
                except ValueError:
                    _, errors = store.validated_open_from_transaction(snapshot)
                    ledger_errors = errors or ("closed_ledger_unavailable",)
                    positions, closed = [], []
                position_pair_sha256 = snapshot.snapshot_sha256
        except (OSError, ValueError) as exc:
            return replace(
                self.reconcile_positions_data(
                    [], ledger_errors=("position_transaction_unresolved",)
                ),
                position_recovery_pending=isinstance(exc, PositionRecoveryPending),
            )
        if ledger_errors:
            return self.reconcile_positions_data(positions, ledger_errors=ledger_errors)
        return self.reconcile_snapshot(positions, closed, position_pair_sha256)

    def reconcile_snapshot(
        self,
        positions: list[OpenPosition],
        closed: list[ClosedTrade],
        position_pair_sha256: str,
    ) -> PaperPositionReconciliation:
        """Attach retained close evidence to an already verified position pair.

        Args:
            positions: Open positions decoded from one fenced snapshot.
            closed: Closed trades decoded from the same snapshot.
            position_pair_sha256: Digest of the exact paired projection bytes.

        Returns:
            A venue-scoped journal and position report with any uniquely
            identifiable retained closes.
        """
        report = self.reconcile_positions_data(positions, ledger_errors=())
        if not report.position_errors or not report.journal.ok:
            return report

        recorded_ids = [
            trade.paper_close_intent_id
            for trade in closed
            if trade.paper_close_intent_id
        ]
        if len(set(recorded_ids)) != len(recorded_ids):
            return report
        evidence = self._retained_close_evidence(
            positions, report.journal, applied_intent_ids=set(recorded_ids)
        )
        if not evidence:
            return report
        return replace(
            report,
            retained_close_evidence=evidence,
            position_pair_sha256=position_pair_sha256,
        )

    def _retained_close_evidence(
        self,
        positions: list[OpenPosition],
        journal: PaperReconciliationReport,
        *,
        applied_intent_ids: set[str],
    ) -> tuple[RetainedPaperCloseEvidence, ...]:
        inventory = {item.opening_intent_id: item for item in journal.inventory}
        observed: list[RetainedPaperCloseEvidence] = []
        for position in positions:
            owned = inventory.get(position.paper_open_intent_id)
            if (
                not position.dry_run
                or position.owner != BOT_OWNER
                or position.market_type != self.market_type
                or owned is None
                or owned.symbol != position.symbol
                or owned.outcome != position.side
            ):
                continue
            quantity = Decimal(str(position.qty))
            tolerance = max(Decimal("1e-12"), quantity * Decimal("1e-8"))
            unprojected = quantity - owned.remaining_quantity
            if unprojected <= tolerance:
                continue
            try:
                candidates = self.journal.unapplied_close_candidates(
                    owned.opening_intent_id,
                    venue=self.venue,
                    applied_intent_ids=applied_intent_ids,
                )
            except (duckdb.Error, ValueError):
                continue
            if len(candidates) != 1:
                continue
            (close,) = candidates
            if abs(close.cumulative_filled_quantity - unprojected) > tolerance:
                continue
            observed.append(
                RetainedPaperCloseEvidence(
                    position_id=position.id,
                    opening_intent_id=owned.opening_intent_id,
                    close_intent_id=close.intent_id,
                    event_sha256=close.event_sha256,
                    filled_quantity=format(close.cumulative_filled_quantity, "f"),
                    occurred_at_ms=close.occurred_at_ms,
                )
            )
        return tuple(observed)

    def reconcile_positions_data(
        self,
        positions: list[OpenPosition],
        *,
        ledger_errors: tuple[str, ...],
    ) -> PaperPositionReconciliation:
        journal_report = self.journal.reconcile(self.venue)
        if ledger_errors:
            return PaperPositionReconciliation(
                venue=self.venue,
                journal=journal_report,
                position_errors=tuple(sorted(set(ledger_errors))),
            )
        errors: list[str] = []
        for position in positions:
            position_market = str(position.market_type).strip().lower()
            if not position.dry_run:
                errors.append(f"paper_mode_live_position_present:{position.id}")
            elif position_market != self.market_type:
                errors.append(
                    f"paper_position_market_mismatch:{position.id}:{position_market}"
                )
        relevant = [
            position
            for position in positions
            if position.dry_run
            and str(position.market_type).lower() == self.market_type
        ]
        inventory = {
            item.opening_intent_id: item
            for item in journal_report.inventory
            if item.remaining_quantity > 0
        }
        position_intents: set[str] = set()
        for position in relevant:
            intent_id = str(position.paper_open_intent_id or "").strip()
            if position.owner != BOT_OWNER:
                errors.append(f"paper_position_owner_unverified:{position.id}")
                continue
            if not intent_id:
                errors.append(f"paper_position_intent_missing:{position.id}")
                continue
            if intent_id in position_intents:
                errors.append(f"paper_position_intent_duplicated:{intent_id}")
                continue
            position_intents.add(intent_id)
            owned = inventory.get(intent_id)
            if owned is None:
                errors.append(f"paper_position_without_inventory:{position.id}")
                continue
            if owned.symbol != position.symbol:
                errors.append(f"paper_position_symbol_mismatch:{position.id}")
            if owned.outcome != position.side:
                errors.append(f"paper_position_outcome_mismatch:{position.id}")
            quantity = Decimal(str(position.qty))
            tolerance = max(Decimal("0.000000000001"), quantity * Decimal("1e-8"))
            if abs(quantity - owned.remaining_quantity) > tolerance:
                errors.append(f"paper_position_quantity_mismatch:{position.id}")
        for intent_id in sorted(set(inventory) - position_intents):
            errors.append(f"paper_inventory_without_position:{intent_id}")
        return PaperPositionReconciliation(
            venue=self.venue,
            journal=journal_report,
            position_errors=tuple(sorted(set(errors))),
        )


class BinancePaperBroker(BinancePaperPositionReader):
    """Execute Binance paper orders only against a freshly observed real BBO."""

    def __init__(
        self,
        database: str | Path,
        client: BinanceClient,
        *,
        market_type: str,
        taker_fee_bps: float,
        maximum_book_age_ms: int = 2_000,
        order_ttl_ms: int = 30_000,
    ) -> None:
        normalized_market = str(market_type or "").strip().lower()
        if normalized_market not in {"spot", "futures"}:
            raise ValueError("Binance paper market_type must be spot or futures")
        fee_bps = Decimal(str(taker_fee_bps))
        if not fee_bps.is_finite() or fee_bps < 0:
            raise ValueError("Binance paper taker fee must be non-negative")
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.client = client
        self.maximum_book_age_ms = int(maximum_book_age_ms)
        self.order_ttl_ms = int(order_ttl_ms)
        if self.maximum_book_age_ms < 0 or self.maximum_book_age_ms > 60_000:
            raise ValueError("maximum_book_age_ms must lie in [0, 60000]")
        if self.order_ttl_ms < 1_000 or self.order_ttl_ms > 300_000:
            raise ValueError("order_ttl_ms must lie in [1000, 300000]")
        self.connection = duckdb.connect(str(self.database))
        try:
            self.connection.execute("SET memory_limit='512MB'")
            self.connection.execute("SET threads=2")
            self.connection.execute("SET TimeZone='UTC'")
            self.connection.execute("SET preserve_insertion_order=false")
            super().__init__(PaperOrderJournal(self.connection), normalized_market)
            self.adapter = BinancePaperExecutionAdapter(
                self.journal,
                market_type=normalized_market,
                maker_fee_bps=fee_bps,
                taker_fee_bps=fee_bps,
            )
        except BaseException:
            self.connection.close()
            raise
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.connection.close()
            self._closed = True

    def __enter__(self) -> "BinancePaperBroker":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()

    def _capture_book(self, symbol: str) -> _ObservedBook:
        created_wall_ms = time.time_ns() // 1_000_000
        started_monotonic_ns = time.monotonic_ns()
        payload = self.client.get_book_ticker(symbol)
        received_monotonic_ns = time.monotonic_ns()
        received_wall_ms = time.time_ns() // 1_000_000
        if not isinstance(payload, Mapping):
            raise ValueError("Binance book ticker response must be an object")
        elapsed_ns = max(1, received_monotonic_ns - started_monotonic_ns)
        latency_ms = max(1, math.ceil(elapsed_ns / 1_000_000))
        execution_time_ms = max(received_wall_ms, created_wall_ms + latency_ms)
        book = binance_book_ticker_snapshot(
            payload,
            market_type=self.market_type,
            symbol=symbol,
            received_wall_ms=received_wall_ms,
            received_monotonic_ns=received_monotonic_ns,
        )
        return _ObservedBook(
            book=book,
            created_at_ms=created_wall_ms,
            execution_time_ms=execution_time_ms,
            submission_latency_ms=latency_ms,
        )

    def open_position(
        self,
        position: OpenPosition,
        *,
        admit: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> tuple[OpenPosition | None, PaperExecutionResult]:
        """Simulate a paper opening against an observed book.

        Args:
            position: Proposed bot-owned paper position in the broker's market.
            admit: Optional local authority context entered after the market
                read, before any paper intent or fill is recorded.

        Returns:
            The resulting filled position, if any, and its paper execution result.

        Raises:
            ValueError: The proposal, book, reconciliation or admission failed.
            OSError: Market evidence or the local admission context is unavailable.
        """
        if not position.dry_run or position.owner != BOT_OWNER:
            raise ValueError("Binance paper open requires bot-owned paper position")
        if str(position.market_type).strip().lower() != self.market_type:
            raise ValueError("paper position market_type does not match the broker")
        if str(position.side).strip().upper() not in {"LONG", "SHORT"}:
            raise ValueError("paper position side must be LONG or SHORT")
        preflight = self.journal.reconcile(self.venue)
        if not preflight.can_open:
            raise ValueError(
                f"paper reconciliation blocks open: {preflight.diagnostic_summary()}"
            )
        observed = self._capture_book(position.symbol)
        side = "BUY" if str(position.side).upper() == "LONG" else "SELL"
        levels = observed.book.asks if side == "BUY" else observed.book.bids
        if not levels:
            raise ValueError("Binance BBO has no executable level")
        intent_id = paper_intent_id(self.venue, position.id, "open")
        intent = PaperOrderIntent(
            intent_id=intent_id,
            venue=self.venue,
            market_id=position.symbol,
            asset_id=position.symbol,
            symbol=position.symbol,
            outcome=str(position.side).upper(),
            side=side,
            order_type="FAK",
            limit_price=levels[0].price,
            quantity=Decimal(str(position.qty)),
            created_at_ms=observed.created_at_ms,
            expires_at_ms=observed.created_at_ms + self.order_ttl_ms,
        )
        with admit():
            result = self.adapter.execute_aggressive(
                intent,
                observed.book,
                execution_time_ms=observed.execution_time_ms,
                submission_latency_ms=observed.submission_latency_ms,
                maximum_book_age_ms=self.maximum_book_age_ms,
            )
        if result.filled_quantity <= 0:
            return None, result
        status = "PARTIALLY_FILLED" if result.remaining_quantity > 0 else result.state
        opened = replace(
            position,
            qty=float(result.filled_quantity),
            entry_price=float(result.average_fill_price),
            opened_at_ms=observed.execution_time_ms,
            notional=float(result.filled_quantity * result.average_fill_price),
            exchange_status=status,
            paper_open_intent_id=intent_id,
            entry_fees=float(result.fee_quote),
        )
        return opened, result

    def _next_close_attempt(self, opening_intent_id: str) -> int:
        row = self.connection.execute(
            """
            SELECT count(*) FROM paper_order_intent
            WHERE parent_inventory_id = ?
            """,
            [opening_intent_id],
        ).fetchone()
        return int(row[0]) + 1

    def close_position(
        self,
        position: OpenPosition,
        *,
        reason: str,
    ) -> tuple[ClosedTrade | None, PaperExecutionResult]:
        """Simulate a close against the verified opening and current book.

        Args:
            position: Local projection of the owned paper opening.
            reason: Operator or strategy reason attached to the close.

        Returns:
            Any closed fill and the paper order outcome.

        Raises:
            ValueError: The position, opening basis, book or execution is invalid.
            OSError: Market evidence is unavailable.
        """
        if not position.dry_run or position.owner != BOT_OWNER:
            raise ValueError("Binance paper close requires bot-owned paper position")
        if str(position.market_type).strip().lower() != self.market_type:
            raise ValueError("paper position market_type does not match the broker")
        if str(position.side).strip().upper() not in {"LONG", "SHORT"}:
            raise ValueError("paper position side must be LONG or SHORT")
        opening_intent_id = str(position.paper_open_intent_id or "").strip()
        if not opening_intent_id:
            raise ValueError("paper position has no opening intent proof")
        reconciliation = self.journal.reconcile(self.venue)
        if not reconciliation.can_close:
            raise ValueError(
                f"paper reconciliation blocks close: {reconciliation.diagnostic_summary()}"
            )
        owned = next(
            (
                item
                for item in reconciliation.inventory
                if item.opening_intent_id == opening_intent_id
            ),
            None,
        )
        if owned is None:
            raise ValueError("paper position has no remaining bot-owned inventory")
        position_quantity = Decimal(str(position.qty))
        tolerance = max(Decimal("0.000000000001"), position_quantity * Decimal("1e-8"))
        if abs(position_quantity - owned.remaining_quantity) > tolerance:
            raise ValueError("paper position quantity does not match owned inventory")
        validate_paper_close_basis(position, self.journal.current(opening_intent_id))
        observed = self._capture_book(position.symbol)
        side = "SELL" if str(position.side).upper() == "LONG" else "BUY"
        levels = observed.book.bids if side == "SELL" else observed.book.asks
        if not levels:
            raise ValueError("Binance BBO has no executable close level")
        attempt = self._next_close_attempt(opening_intent_id)
        close_intent_id = paper_intent_id(
            self.venue,
            position.id,
            "close",
            attempt=attempt,
        )
        intent = PaperOrderIntent(
            intent_id=close_intent_id,
            venue=self.venue,
            market_id=position.symbol,
            asset_id=position.symbol,
            symbol=position.symbol,
            outcome=str(position.side).upper(),
            side=side,
            order_type="FAK",
            limit_price=levels[0].price,
            quantity=Decimal(str(position.qty)),
            created_at_ms=observed.created_at_ms,
            expires_at_ms=observed.created_at_ms + self.order_ttl_ms,
            parent_inventory_id=opening_intent_id,
        )
        result = self.adapter.execute_aggressive(
            intent,
            observed.book,
            execution_time_ms=observed.execution_time_ms,
            submission_latency_ms=observed.submission_latency_ms,
            maximum_book_age_ms=self.maximum_book_age_ms,
            closing_position=True,
        )
        if result.filled_quantity <= 0:
            return None, result
        trade = project_paper_close(
            position,
            opening_intent_id=opening_intent_id,
            close_intent_id=close_intent_id,
            filled_quantity=result.filled_quantity,
            average_fill_price=result.average_fill_price,
            fee_quote=result.fee_quote,
            execution_time_ms=observed.execution_time_ms,
            state=result.state,
            reason=reason,
        )
        return trade, result


def validate_paper_close_basis(
    position: OpenPosition, opening: PaperOrderSnapshot
) -> None:
    """Check a local lot's basis against its retained Binance opening fill.

    Args:
        position: Owned Binance paper lot immediately before the close.
        opening: Verified execution snapshot for the original opening order.

    Raises:
        ValueError: The opening has no fill, or its price or proportional
            remaining fee disagrees with the local projection.
    """
    opened_quantity = float(opening.cumulative_filled_quantity)
    if opened_quantity <= 0 or position.entry_price != float(
        opening.average_fill_price
    ):
        raise ValueError("paper position entry price differs from the opening fill")
    remaining_share = min(1.0, position.qty / opened_quantity)
    expected_fees = float(opening.cumulative_fee_quote) * remaining_share
    if not math.isclose(position.entry_fees, expected_fees):
        raise ValueError(
            "paper position entry fees differ from the remaining opening fees"
        )


def project_paper_close(
    position: OpenPosition,
    *,
    opening_intent_id: str,
    close_intent_id: str,
    filled_quantity: Decimal,
    average_fill_price: Decimal,
    fee_quote: Decimal,
    execution_time_ms: int,
    state: str,
    reason: str,
) -> ClosedTrade:
    """Project the shared Binance paper close accounting from recorded facts.

    Args:
        position: Owned paper lot immediately before the close.
        opening_intent_id: Original opening recorded for the lot.
        close_intent_id: Child intent that supplied the fill.
        filled_quantity: Filled base units for this close.
        average_fill_price: Price in quote units per base unit.
        fee_quote: Exit fee in quote units.
        execution_time_ms: Retained UTC execution time in milliseconds.
        state: Retained paper execution status.
        reason: Operator or strategy reason stored with the projection.

    Returns:
        A local closed trade including its allocated entry fees, exit
        fees and realized P&L in quote units. The function performs no I/O.
    """
    quantity = float(filled_quantity)
    exit_price = float(average_fill_price)
    allocation = min(1.0, quantity / max(float(position.qty), 1e-18))
    entry_fee = max(0.0, float(position.entry_fees)) * allocation
    exit_fee = float(fee_quote)
    if str(position.side).upper() == "LONG":
        gross_pnl = (exit_price - float(position.entry_price)) * quantity
    else:
        gross_pnl = (float(position.entry_price) - exit_price) * quantity
    fees = entry_fee + exit_fee
    realized = gross_pnl - fees
    entry_notional = float(position.entry_price) * quantity
    return ClosedTrade(
        id=position.id,
        symbol=position.symbol,
        market_type=position.market_type,
        side=position.side,
        qty=quantity,
        entry_price=float(position.entry_price),
        exit_price=exit_price,
        leverage=float(position.leverage),
        opened_at_ms=int(position.opened_at_ms),
        closed_at_ms=execution_time_ms,
        realized_pnl=realized,
        realized_pnl_pct=(realized / entry_notional) if entry_notional > 0 else 0.0,
        fees=fees,
        reason=str(reason),
        strategy_profile=position.strategy_profile,
        objective=position.objective,
        dry_run=True,
        owner=position.owner,
        open_client_order_id=position.open_client_order_id,
        exchange_status=state,
        paper_open_intent_id=opening_intent_id,
        paper_close_intent_id=close_intent_id,
        ai_review_mode=position.ai_review_mode,
        ai_review_case_id=position.ai_review_case_id,
        ai_review_status=position.ai_review_status,
    )


@contextmanager
def read_binance_paper_journal(database: Path) -> Iterator[PaperOrderJournal]:
    """Hold one read-only database snapshot without creating or migrating it.

    Args:
        database: Existing paper journal path for the selected profile.

    Yields:
        The journal bound to one read transaction. Exiting the context
        releases the transaction and file handle.

    Raises:
        ValueError: The journal is missing, locked or unreadable.
        OSError: The journal path cannot be examined.
    """
    if not database.is_file():
        raise ValueError("Paper execution journal is unavailable.")
    try:
        with closing(duckdb.connect(str(database), read_only=True)) as connection:
            connection.begin()
            yield PaperOrderJournal(connection, initialize=False)
    except duckdb.Error:
        raise ValueError("Paper execution journal is unavailable.") from None


def inspect_binance_paper_positions(
    store: PositionsStore, database: Path, *, market_type: str
) -> PaperPositionReconciliation:
    """Inspect an existing paper journal using a read-only connection.

    Args:
        store: Position store for the same original paper profile.
        database: Existing Binance paper journal path for that profile.
        market_type: Binance product scope, either spot or futures.

    Returns:
        Verified counts and any retained close evidence. A prepared
        position replacement remains pending and is reported as such.

    Raises:
        ValueError: The product is unsupported or the journal is unavailable.
        OSError: The journal path cannot be examined.
    """
    if market_type not in {"spot", "futures"}:
        raise ValueError("Binance paper market_type must be spot or futures")
    with read_binance_paper_journal(database) as journal:
        reader = BinancePaperPositionReader(journal, market_type)
        return reader.reconcile_positions(store, recover_prepared=False)


__all__ = [
    "BinancePaperBroker",
    "PaperPositionReconciliation",
    "inspect_binance_paper_positions",
    "read_binance_paper_journal",
]
