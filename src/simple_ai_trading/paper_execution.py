"""Venue-neutral paper order lifecycle and conservative execution simulation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from decimal import Context, Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
import hashlib
import json
import re
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, Mapping

import duckdb

from .polymarket_fees import PolymarketFeeModel
from .positions import BOT_OWNER

if TYPE_CHECKING:
    from .paper_inventory_cash import PaperInventoryCash


PAPER_JOURNAL_SCHEMA_VERSION = "paper-order-journal-v1"
PAPER_EXECUTION_SCHEMA_VERSION = "conservative-paper-execution-v1"
ORDER_STATES = frozenset(
    {
        "INTENT",
        "SUBMITTED",
        "ACKNOWLEDGED",
        "PARTIAL",
        "FILLED",
        "CANCEL_PENDING",
        "CANCELLED",
        "EXPIRED",
        "REJECTED",
        "UNKNOWN",
        "CLOSE_PENDING",
    }
)
TERMINAL_ORDER_STATES = frozenset({"FILLED", "CANCELLED", "EXPIRED", "REJECTED"})
BLOCKING_ORDER_STATES = frozenset(
    {
        "INTENT",
        "SUBMITTED",
        "ACKNOWLEDGED",
        "PARTIAL",
        "CANCEL_PENDING",
        "UNKNOWN",
        "CLOSE_PENDING",
    }
)
_ORDER_TYPES = frozenset({"GTC", "GTD", "FOK", "FAK"})
_SIDES = frozenset({"BUY", "SELL"})
_SOURCES = frozenset({"execution", "reconciliation", "operator", "risk", "simulator"})
_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PAPER_DECIMAL_DIGITS = 128
_PAPER_DECIMAL_INPUT_CHARACTERS = 2 * _PAPER_DECIMAL_DIGITS + 16
# Preserve bounded base quantities when summing fills or applying inventory tolerance.
_PAPER_QUANTITY_PRECISION = 2 * _PAPER_DECIMAL_DIGITS + 32
# Keep quote values stable across the simulator and paper reports.
_PAPER_QUOTE_CONTEXT = Context(prec=28, rounding=ROUND_HALF_EVEN)
_PAPER_INTENT_COLUMNS = """
    intent_id, venue, market_id, asset_id, symbol, outcome, side, order_type,
    limit_price, quantity, created_at_ms, expires_at_ms, owner, parent_inventory_id
"""
_ALLOWED_TRANSITIONS = {
    "INTENT": frozenset({"SUBMITTED", "REJECTED", "CANCELLED"}),
    "SUBMITTED": frozenset(
        {
            "ACKNOWLEDGED",
            "PARTIAL",
            "FILLED",
            "CANCEL_PENDING",
            "CANCELLED",
            "EXPIRED",
            "REJECTED",
            "UNKNOWN",
            "CLOSE_PENDING",
        }
    ),
    "ACKNOWLEDGED": frozenset(
        {
            "PARTIAL",
            "FILLED",
            "CANCEL_PENDING",
            "CANCELLED",
            "EXPIRED",
            "UNKNOWN",
            "CLOSE_PENDING",
        }
    ),
    "PARTIAL": frozenset(
        {
            "PARTIAL",
            "FILLED",
            "CANCEL_PENDING",
            "CANCELLED",
            "EXPIRED",
            "UNKNOWN",
            "CLOSE_PENDING",
        }
    ),
    "CANCEL_PENDING": frozenset(
        {"PARTIAL", "FILLED", "CANCELLED", "UNKNOWN", "CLOSE_PENDING"}
    ),
    "UNKNOWN": frozenset(
        {
            "ACKNOWLEDGED",
            "PARTIAL",
            "FILLED",
            "CANCEL_PENDING",
            "CANCELLED",
            "EXPIRED",
            "REJECTED",
            "UNKNOWN",
            "CLOSE_PENDING",
        }
    ),
    "CLOSE_PENDING": frozenset({"PARTIAL", "FILLED", "UNKNOWN", "CLOSE_PENDING"}),
}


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


def _aggressive_execution_event_id(
    intent_id: str, execution_time_ms: int, book_sha256: str, state: str
) -> str:
    return _canonical_sha256(
        {
            "intent_id": intent_id,
            "stage": "execution",
            "execution_time_ms": execution_time_ms,
            "book_sha256": book_sha256,
            "state": state,
        }
    )


def _decimal(value: object, *, name: str, positive: bool = False) -> Decimal:
    """Validate paper amounts before producing their fixed-point receipt fields.

    Args:
        value: Decimal, number or decimal text from the paper input.
        name: Field name used in bounded error messages.
        positive: Require a value greater than zero.

    Returns:
        The exact finite decimal within the supported fixed-point width.

    Raises:
        ValueError: The input cannot be represented within the paper contract.
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite decimal")
    if isinstance(value, str) and len(value) > _PAPER_DECIMAL_INPUT_CHARACTERS:
        raise ValueError(f"{name} exceeds the paper decimal size limit")
    try:
        parsed = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite decimal") from exc
    if not parsed.is_finite() or (positive and parsed <= 0):
        qualifier = "positive " if positive else "finite "
        raise ValueError(f"{name} must be a {qualifier}decimal")
    if (
        parsed.adjusted() >= _PAPER_DECIMAL_DIGITS
        or int(parsed.as_tuple().exponent) < -_PAPER_DECIMAL_DIGITS
    ):
        raise ValueError(f"{name} exceeds the paper decimal size limit")
    return parsed


def _decimal_text(value: Decimal) -> str:
    return format(value, "f")


def _identifier(value: object, *, name: str) -> str:
    text = str(value or "").strip()
    if not _IDENTIFIER.fullmatch(text):
        raise ValueError(f"{name} is invalid")
    return text


@dataclass(frozen=True)
class PaperOrderIntent:
    """Immutable venue-neutral order intent owned by this bot."""

    intent_id: str
    venue: str
    market_id: str
    asset_id: str
    symbol: str
    outcome: str
    side: str
    order_type: str
    limit_price: Decimal
    quantity: Decimal
    created_at_ms: int
    expires_at_ms: int
    owner: str = BOT_OWNER
    parent_inventory_id: str = ""

    def validated(self) -> "PaperOrderIntent":
        """Normalize one immutable paper intent.

        Returns:
            Verified bot-owned intent with normalized identifiers, valid
            lifetime and positive bounded base quantity and quote price.

        Raises:
            ValueError: A required identity, timestamp or amount is invalid.
        """
        intent_id = _identifier(self.intent_id, name="intent_id")
        venue = _identifier(self.venue.lower(), name="venue")
        market_id = _identifier(self.market_id, name="market_id")
        asset_id = _identifier(self.asset_id, name="asset_id")
        symbol = _identifier(self.symbol.upper(), name="symbol")
        outcome = str(self.outcome or "").strip()
        if len(outcome) > 64 or any(ord(character) < 0x20 for character in outcome):
            raise ValueError("outcome is invalid")
        side = str(self.side or "").strip().upper()
        order_type = str(self.order_type or "").strip().upper()
        if side not in _SIDES:
            raise ValueError("side must be BUY or SELL")
        if order_type not in _ORDER_TYPES:
            raise ValueError("order_type must be GTC, GTD, FOK, or FAK")
        limit_price = _decimal(self.limit_price, name="limit_price", positive=True)
        quantity = _decimal(self.quantity, name="quantity", positive=True)
        created_at_ms = int(self.created_at_ms)
        expires_at_ms = int(self.expires_at_ms)
        if created_at_ms < 0 or expires_at_ms <= created_at_ms:
            raise ValueError("order intent timestamps are invalid")
        if self.owner != BOT_OWNER:
            raise ValueError("paper intents must use the shared bot owner")
        parent = str(self.parent_inventory_id or "").strip()
        if parent:
            parent = _identifier(parent, name="parent_inventory_id")
        return replace(
            self,
            intent_id=intent_id,
            venue=venue,
            market_id=market_id,
            asset_id=asset_id,
            symbol=symbol,
            outcome=outcome,
            side=side,
            order_type=order_type,
            limit_price=limit_price,
            quantity=quantity,
            created_at_ms=created_at_ms,
            expires_at_ms=expires_at_ms,
            parent_inventory_id=parent,
        )

    def payload(self) -> dict[str, object]:
        """Build the canonical source payload for an immutable paper intent.

        Returns:
            Canonical field mapping, including fixed-point price and quantity
            text and the current journal schema version.

        Raises:
            ValueError: The original intent values cannot be validated.
        """
        item = self.validated()
        return {
            "schema_version": PAPER_JOURNAL_SCHEMA_VERSION,
            "intent_id": item.intent_id,
            "venue": item.venue,
            "market_id": item.market_id,
            "asset_id": item.asset_id,
            "symbol": item.symbol,
            "outcome": item.outcome,
            "side": item.side,
            "order_type": item.order_type,
            "limit_price": _decimal_text(item.limit_price),
            "quantity": _decimal_text(item.quantity),
            "created_at_ms": item.created_at_ms,
            "expires_at_ms": item.expires_at_ms,
            "owner": item.owner,
            "parent_inventory_id": item.parent_inventory_id,
        }


@dataclass(frozen=True)
class PaperOrderTransition:
    """One immutable state transition for an existing paper order intent."""

    event_id: str
    state: str
    occurred_at_ms: int
    cumulative_filled_quantity: Decimal = Decimal("0")
    average_fill_price: Decimal = Decimal("0")
    cumulative_fee_quote: Decimal = Decimal("0")
    reason: str = ""
    source: str = "simulator"
    source_event_id: str = ""
    source_payload_sha256: str = ""

    def validated(self) -> "PaperOrderTransition":
        """Normalize a candidate transition before checking its order history.

        Returns:
            Immutable event with normalized state, source and cumulative
            amounts. A zero fill has a zero average price.

        Raises:
            ValueError: The state, amount, evidence identity or time is invalid.
        """
        event_id = _identifier(self.event_id, name="event_id")
        state = str(self.state or "").strip().upper()
        if state not in ORDER_STATES - {"INTENT"}:
            raise ValueError(f"unsupported paper order state: {state}")
        occurred_at_ms = int(self.occurred_at_ms)
        if occurred_at_ms < 0:
            raise ValueError("occurred_at_ms must be non-negative")
        filled = _decimal(
            self.cumulative_filled_quantity,
            name="cumulative_filled_quantity",
        )
        average = _decimal(self.average_fill_price, name="average_fill_price")
        fee = _decimal(self.cumulative_fee_quote, name="cumulative_fee_quote")
        if filled < 0 or average < 0 or fee < 0:
            raise ValueError("fill and fee values must be non-negative")
        if (filled == 0) != (average == 0):
            raise ValueError(
                "average fill price must be zero exactly when filled quantity is zero"
            )
        reason = str(self.reason or "").strip()
        if len(reason) > 500 or any(ord(character) < 0x20 for character in reason):
            raise ValueError("transition reason is invalid")
        source = str(self.source or "").strip().lower()
        if source not in _SOURCES:
            raise ValueError(f"unsupported transition source: {source}")
        source_event_id = str(self.source_event_id or "").strip()
        if source_event_id:
            source_event_id = _identifier(source_event_id, name="source_event_id")
        source_sha = str(self.source_payload_sha256 or "").strip().lower()
        if source_sha and not _SHA256.fullmatch(source_sha):
            raise ValueError("source_payload_sha256 is invalid")
        return replace(
            self,
            event_id=event_id,
            state=state,
            occurred_at_ms=occurred_at_ms,
            cumulative_filled_quantity=filled,
            average_fill_price=average,
            cumulative_fee_quote=fee,
            reason=reason,
            source=source,
            source_event_id=source_event_id,
            source_payload_sha256=source_sha,
        )


@dataclass(frozen=True)
class PaperOrderSnapshot:
    intent_id: str
    state: str
    sequence_number: int
    occurred_at_ms: int
    cumulative_filled_quantity: Decimal
    average_fill_price: Decimal
    cumulative_fee_quote: Decimal
    event_sha256: str

    @property
    def terminal(self) -> bool:
        """Return whether the retained lifecycle state is terminal."""
        return self.state in TERMINAL_ORDER_STATES

    @property
    def blocks_new_exposure(self) -> bool:
        """Return whether this order state blocks additional exposure."""
        return self.state in BLOCKING_ORDER_STATES


@dataclass(frozen=True)
class PaperOrderExecutionReceipt:
    """Original simulator execution event retained for a paper order."""

    event_id: str
    snapshot: PaperOrderSnapshot
    reason: str
    source_payload_sha256: str


@dataclass(frozen=True)
class PaperInventory:
    """Bot-owned paper inventory derived only from immutable order events."""

    opening_intent_id: str
    venue: str
    market_id: str
    asset_id: str
    symbol: str
    outcome: str
    opening_side: str
    opened_quantity: Decimal
    closed_quantity: Decimal
    remaining_quantity: Decimal


@dataclass(frozen=True)
class PaperInventorySettlement:
    settlement_id: str
    opening_intent_id: str
    venue: str
    quantity: Decimal
    payout_per_unit: Decimal
    fee_quote: Decimal
    occurred_at_ms: int
    source_event_id: str
    source_payload_sha256: str
    inventory_proof_sha256: str
    settlement_sha256: str


@dataclass(frozen=True)
class PaperReconciliationReport:
    venue: str
    inventory: tuple[PaperInventory, ...]
    blocking_intent_ids: tuple[str, ...]
    integrity_errors: tuple[str, ...]
    ownership_errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.integrity_errors and not self.ownership_errors

    @property
    def can_open(self) -> bool:
        return self.ok and not self.blocking_intent_ids

    @property
    def can_close(self) -> bool:
        return self.ok

    def diagnostic_summary(self) -> dict[str, int]:
        """Report obligation counts without copying durable journal evidence."""
        return {
            "open_inventory_count": sum(
                item.remaining_quantity > 0 for item in self.inventory
            ),
            "blocking_intent_count": len(self.blocking_intent_ids),
            "integrity_error_count": len(self.integrity_errors),
            "ownership_error_count": len(self.ownership_errors),
        }


def _iter_rows(cursor: duckdb.DuckDBPyConnection) -> Iterator[tuple[object, ...]]:
    """Yield the current result in bounded batches before the next query."""
    while batch := cursor.fetchmany(1024):
        yield from batch


class PaperOrderJournal:
    """Hash-chained append-only intent journal usable by every venue adapter."""

    def __init__(
        self, connection: duckdb.DuckDBPyConnection, *, initialize: bool = True
    ) -> None:
        self.connection = connection
        self._writing = False
        if initialize:
            self._init_schema()

    @contextmanager
    def write_transaction(self) -> Iterator[None]:
        """Commit a group of paper writes on this journal's connection.

        Yields:
            Control inside the active transaction. Nested journal calls
            share the outer commit and rollback.

        Raises:
            duckdb.Error: The transaction cannot begin, commit or roll back.
        """
        if self._writing:
            yield
            return
        self.connection.execute("BEGIN TRANSACTION")
        self._writing = True
        try:
            yield
            self.connection.execute("COMMIT")
        except BaseException:
            # A failed COMMIT can already have closed the transaction.
            with suppress(duckdb.TransactionException):
                self.connection.rollback()
            raise
        finally:
            self._writing = False

    def _init_schema(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_order_intent (
                intent_id VARCHAR PRIMARY KEY,
                schema_version VARCHAR NOT NULL,
                venue VARCHAR NOT NULL,
                market_id VARCHAR NOT NULL,
                asset_id VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                outcome VARCHAR NOT NULL,
                side VARCHAR NOT NULL,
                order_type VARCHAR NOT NULL,
                limit_price VARCHAR NOT NULL,
                quantity VARCHAR NOT NULL,
                created_at_ms BIGINT NOT NULL,
                expires_at_ms BIGINT NOT NULL,
                owner VARCHAR NOT NULL,
                parent_inventory_id VARCHAR NOT NULL,
                intent_sha256 VARCHAR NOT NULL
            );

            CREATE TABLE IF NOT EXISTS paper_order_event (
                event_id VARCHAR PRIMARY KEY,
                intent_id VARCHAR NOT NULL,
                sequence_number UINTEGER NOT NULL,
                state VARCHAR NOT NULL,
                occurred_at_ms BIGINT NOT NULL,
                cumulative_filled_quantity VARCHAR NOT NULL,
                average_fill_price VARCHAR NOT NULL,
                cumulative_fee_quote VARCHAR NOT NULL,
                reason VARCHAR NOT NULL,
                source VARCHAR NOT NULL,
                source_event_id VARCHAR NOT NULL,
                source_payload_sha256 VARCHAR NOT NULL,
                previous_event_sha256 VARCHAR NOT NULL,
                event_sha256 VARCHAR NOT NULL,
                UNIQUE(intent_id, sequence_number)
            );

            CREATE TABLE IF NOT EXISTS paper_inventory_settlement (
                settlement_id VARCHAR PRIMARY KEY,
                schema_version VARCHAR NOT NULL,
                opening_intent_id VARCHAR NOT NULL UNIQUE,
                venue VARCHAR NOT NULL,
                quantity VARCHAR NOT NULL,
                payout_per_unit VARCHAR NOT NULL,
                fee_quote VARCHAR NOT NULL,
                occurred_at_ms BIGINT NOT NULL,
                source_event_id VARCHAR NOT NULL,
                source_payload_sha256 VARCHAR NOT NULL,
                inventory_proof_sha256 VARCHAR NOT NULL,
                settlement_sha256 VARCHAR NOT NULL
            );
            """
        )

    @staticmethod
    def _initial_event(
        intent: PaperOrderIntent, intent_sha256: str
    ) -> dict[str, object]:
        payload = {
            "schema_version": PAPER_JOURNAL_SCHEMA_VERSION,
            "event_id": _canonical_sha256(
                {"intent_id": intent.intent_id, "intent_sha256": intent_sha256}
            ),
            "intent_id": intent.intent_id,
            "sequence_number": 1,
            "state": "INTENT",
            "occurred_at_ms": intent.created_at_ms,
            "cumulative_filled_quantity": "0",
            "average_fill_price": "0",
            "cumulative_fee_quote": "0",
            "reason": "",
            "source": "operator",
            "source_event_id": "",
            "source_payload_sha256": "",
            "previous_event_sha256": intent_sha256,
        }
        payload["event_sha256"] = _canonical_sha256(payload)
        return payload

    @staticmethod
    def _transition_payload(
        intent_id: str,
        sequence_number: int,
        previous_event_sha256: str,
        transition: PaperOrderTransition,
    ) -> dict[str, object]:
        payload = {
            "schema_version": PAPER_JOURNAL_SCHEMA_VERSION,
            "event_id": transition.event_id,
            "intent_id": intent_id,
            "sequence_number": int(sequence_number),
            "state": transition.state,
            "occurred_at_ms": transition.occurred_at_ms,
            "cumulative_filled_quantity": _decimal_text(
                transition.cumulative_filled_quantity
            ),
            "average_fill_price": _decimal_text(transition.average_fill_price),
            "cumulative_fee_quote": _decimal_text(transition.cumulative_fee_quote),
            "reason": transition.reason,
            "source": transition.source,
            "source_event_id": transition.source_event_id,
            "source_payload_sha256": transition.source_payload_sha256,
            "previous_event_sha256": previous_event_sha256,
        }
        payload["event_sha256"] = _canonical_sha256(payload)
        return payload

    def record_intent(self, intent: PaperOrderIntent) -> PaperOrderSnapshot:
        """Record the intent and its first event in one transaction.

        Args:
            intent: Immutable bot-owned order, including the venue and lifetime.

        Returns:
            The initial snapshot or current snapshot for an exact retry.

        Raises:
            ValueError: The intent is invalid or its identity already has a
                different payload.
            duckdb.Error: The transaction or retained read failed.
        """
        item = intent.validated()
        intent_payload = item.payload()
        intent_sha = _canonical_sha256(intent_payload)
        existing = self.connection.execute(
            "SELECT intent_sha256 FROM paper_order_intent WHERE intent_id = ?",
            [item.intent_id],
        ).fetchone()
        if existing is not None:
            if str(existing[0]) != intent_sha:
                raise ValueError(
                    "intent_id already exists with a different immutable payload"
                )
            return self.current(item.intent_id)
        initial = self._initial_event(item, intent_sha)
        with self.write_transaction():
            self.connection.execute(
                """
                INSERT INTO paper_order_intent VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                [
                    item.intent_id,
                    PAPER_JOURNAL_SCHEMA_VERSION,
                    item.venue,
                    item.market_id,
                    item.asset_id,
                    item.symbol,
                    item.outcome,
                    item.side,
                    item.order_type,
                    _decimal_text(item.limit_price),
                    _decimal_text(item.quantity),
                    item.created_at_ms,
                    item.expires_at_ms,
                    item.owner,
                    item.parent_inventory_id,
                    intent_sha,
                ],
            )
            self._insert_event(initial)
        return self.current(item.intent_id)

    def transition(
        self,
        intent_id: str,
        transition: PaperOrderTransition,
    ) -> PaperOrderSnapshot:
        """Validate and append one lifecycle event to a retained order.

        Args:
            intent_id: Identity of the existing order.
            transition: Immutable event with cumulative base and quote amounts.

        Returns:
            The appended or already-retained event snapshot.

        Raises:
            KeyError: The intent is missing.
            ValueError: The event conflicts with retained evidence or lifecycle.
            duckdb.Error: The transaction or retained read failed.
        """
        normalized_id = _identifier(intent_id, name="intent_id")
        item = transition.validated()
        intent_row = self.connection.execute(
            "SELECT quantity FROM paper_order_intent WHERE intent_id = ?",
            [normalized_id],
        ).fetchone()
        if intent_row is None:
            raise KeyError(f"unknown paper intent: {normalized_id}")
        existing = self.connection.execute(
            """
            SELECT intent_id, state, occurred_at_ms, cumulative_filled_quantity,
                   average_fill_price, cumulative_fee_quote, reason, source,
                   source_event_id, source_payload_sha256
            FROM paper_order_event WHERE event_id = ?
            """,
            [item.event_id],
        ).fetchone()
        if existing is not None:
            semantic = (
                normalized_id,
                item.state,
                item.occurred_at_ms,
                _decimal_text(item.cumulative_filled_quantity),
                _decimal_text(item.average_fill_price),
                _decimal_text(item.cumulative_fee_quote),
                item.reason,
                item.source,
                item.source_event_id,
                item.source_payload_sha256,
            )
            if tuple(
                str(value) if index not in {2} else int(value)
                for index, value in enumerate(existing)
            ) != tuple(
                str(value) if index not in {2} else int(value)
                for index, value in enumerate(semantic)
            ):
                raise ValueError(
                    "event_id already exists with a different immutable payload"
                )
            return self._snapshot_for_event(item.event_id)
        latest = self.current(normalized_id)
        payload = self._transition_payload(
            normalized_id,
            latest.sequence_number + 1,
            latest.event_sha256,
            item,
        )
        self._validate_transition(
            previous=latest,
            transition=item,
            order_quantity=_decimal(intent_row[0], name="quantity", positive=True),
        )
        with self.write_transaction():
            self._insert_event(payload)
        return self._snapshot_for_event(item.event_id)

    @staticmethod
    def _validate_transition(
        *,
        previous: PaperOrderSnapshot,
        transition: PaperOrderTransition,
        order_quantity: Decimal,
    ) -> None:
        allowed = _ALLOWED_TRANSITIONS.get(previous.state, frozenset())
        if transition.state not in allowed:
            raise ValueError(
                f"invalid paper order transition {previous.state}->{transition.state}"
            )
        if previous.state == "UNKNOWN" and transition.state != "UNKNOWN":
            if transition.source != "reconciliation":
                raise ValueError("only reconciliation may resolve an UNKNOWN order")
        if previous.state == "CLOSE_PENDING" and transition.state in {
            "PARTIAL",
            "FILLED",
        }:
            if transition.source != "reconciliation":
                raise ValueError(
                    "only reconciliation may apply a late CLOSE_PENDING fill"
                )
        if transition.occurred_at_ms < previous.occurred_at_ms:
            raise ValueError("paper order transition time regressed")
        with localcontext(Context(prec=_PAPER_QUANTITY_PRECISION)):
            filled = transition.cumulative_filled_quantity
            tolerance = max(
                Decimal("0.000000000001"), order_quantity * Decimal("1e-12")
            )
            if filled + tolerance < previous.cumulative_filled_quantity:
                raise ValueError("cumulative filled quantity regressed")
            if filled > order_quantity + tolerance:
                raise ValueError("cumulative filled quantity exceeds order quantity")
            if (
                transition.cumulative_fee_quote + tolerance
                < previous.cumulative_fee_quote
            ):
                raise ValueError("cumulative fee regressed")
            if abs(filled - previous.cumulative_filled_quantity) <= tolerance:
                if transition.average_fill_price != previous.average_fill_price:
                    raise ValueError("average fill price changed without a new fill")
                if transition.cumulative_fee_quote != previous.cumulative_fee_quote:
                    raise ValueError("cumulative fee changed without a new fill")
            if transition.state == "PARTIAL" and not (
                Decimal("0") < filled < order_quantity
            ):
                raise ValueError("PARTIAL requires a nonzero incomplete fill")
            if (
                transition.state == "FILLED"
                and abs(filled - order_quantity) > tolerance
            ):
                raise ValueError("FILLED requires the complete order quantity")
            if (
                transition.state == "CLOSE_PENDING"
                and filled >= order_quantity - tolerance
            ):
                raise ValueError("CLOSE_PENDING requires an unfilled remainder")

    def _insert_event(self, payload: dict[str, object]) -> None:
        self.connection.execute(
            """
            INSERT INTO paper_order_event VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            [
                payload["event_id"],
                payload["intent_id"],
                payload["sequence_number"],
                payload["state"],
                payload["occurred_at_ms"],
                payload["cumulative_filled_quantity"],
                payload["average_fill_price"],
                payload["cumulative_fee_quote"],
                payload["reason"],
                payload["source"],
                payload["source_event_id"],
                payload["source_payload_sha256"],
                payload["previous_event_sha256"],
                payload["event_sha256"],
            ],
        )

    def current(self, intent_id: str) -> PaperOrderSnapshot:
        """Read the paper order's latest stored event.

        Args:
            intent_id: Identity of the existing order.

        Returns:
            The current lifecycle state, quantities and hash-chain head.

        Raises:
            KeyError: The intent has no retained event.
            ValueError: The intent identity is invalid.
            duckdb.Error: The journal could not be read.
        """
        normalized = _identifier(intent_id, name="intent_id")
        row = self.connection.execute(
            """
            SELECT event_id, state, sequence_number, occurred_at_ms,
                   cumulative_filled_quantity, average_fill_price,
                   cumulative_fee_quote, event_sha256
            FROM paper_order_event
            WHERE intent_id = ?
            ORDER BY sequence_number DESC
            LIMIT 1
            """,
            [normalized],
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown paper intent: {normalized}")
        return self._snapshot(row, normalized)

    def execution_receipt(self, intent_id: str) -> PaperOrderExecutionReceipt:
        """Read the first aggressive simulator execution of an existing order.

        Args:
            intent_id: Identity of the simulated order.

        Returns:
            Its original receipt, including the hash and fill totals.

        Raises:
            ValueError: The order identity or original execution is unavailable.
            duckdb.Error: The journal could not be read.
        """
        normalized = _identifier(intent_id, name="intent_id")
        # The aggressive adapter writes INTENT, SUBMITTED, then execution.
        row = self.connection.execute(
            """
            SELECT event_id, state, sequence_number, occurred_at_ms,
                   cumulative_filled_quantity, average_fill_price,
                   cumulative_fee_quote, event_sha256, reason,
                   source_event_id, source_payload_sha256
            FROM paper_order_event
            WHERE intent_id = ? AND sequence_number = 3 AND source = 'simulator'
            """,
            [normalized],
        ).fetchone()
        if row is None:
            raise ValueError("paper order has no matching original execution event")
        source_sha256 = str(row[10])
        event_id = str(row[0])
        if (
            row[9] != source_sha256
            or not _SHA256.fullmatch(source_sha256)
            or event_id
            != _aggressive_execution_event_id(
                normalized, int(row[3]), source_sha256, str(row[1])
            )
        ):
            raise ValueError("paper original execution event has inconsistent evidence")
        return PaperOrderExecutionReceipt(
            event_id=event_id,
            snapshot=self._snapshot(row[:8], normalized),
            reason=str(row[8]),
            source_payload_sha256=source_sha256,
        )

    def _snapshot_for_event(self, event_id: str) -> PaperOrderSnapshot:
        row = self.connection.execute(
            """
            SELECT event_id, state, sequence_number, occurred_at_ms,
                   cumulative_filled_quantity, average_fill_price,
                   cumulative_fee_quote, event_sha256, intent_id
            FROM paper_order_event WHERE event_id = ?
            """,
            [event_id],
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown paper event: {event_id}")
        return self._snapshot(row[:8], str(row[8]))

    @staticmethod
    def _snapshot(row: tuple[object, ...], intent_id: str) -> PaperOrderSnapshot:
        return PaperOrderSnapshot(
            intent_id=intent_id,
            state=str(row[1]),
            sequence_number=int(row[2]),
            occurred_at_ms=int(row[3]),
            cumulative_filled_quantity=Decimal(str(row[4])),
            average_fill_price=Decimal(str(row[5])),
            cumulative_fee_quote=Decimal(str(row[6])),
            event_sha256=str(row[7]),
        )

    def integrity_errors(self) -> tuple[str, ...]:
        """Verify the retained paper journal's hash chains in bounded reads.

        Returns:
            Deterministically ordered diagnostics for invalid intent, event or
            settlement evidence. An empty tuple indicates a successful scan.

        Raises:
            duckdb.Error: A retained result cannot be read.
        """
        errors: list[str] = []
        heads: dict[str, tuple[int, str]] = {}
        parents: dict[str, str] = {}
        intents = self.connection.execute(
            """
            SELECT intent_id, schema_version, venue, market_id, asset_id, symbol,
                   outcome, side, order_type, limit_price, quantity, created_at_ms,
                   expires_at_ms, owner, parent_inventory_id, intent_sha256
            FROM paper_order_intent ORDER BY intent_id
            """
        )
        for row in _iter_rows(intents):
            payload = {
                "schema_version": str(row[1]),
                "intent_id": str(row[0]),
                "venue": str(row[2]),
                "market_id": str(row[3]),
                "asset_id": str(row[4]),
                "symbol": str(row[5]),
                "outcome": str(row[6]),
                "side": str(row[7]),
                "order_type": str(row[8]),
                "limit_price": str(row[9]),
                "quantity": str(row[10]),
                "created_at_ms": int(row[11]),
                "expires_at_ms": int(row[12]),
                "owner": str(row[13]),
                "parent_inventory_id": str(row[14]),
            }
            intent_sha = _canonical_sha256(payload)
            if intent_sha != str(row[15]):
                errors.append(f"intent_hash_mismatch:{row[0]}")
            intent_id = str(row[0])
            heads[intent_id] = 1, intent_sha
            parents[intent_id] = str(row[14])

        events = self.connection.execute(
            """
            SELECT event_id, intent_id, sequence_number, state, occurred_at_ms,
                   cumulative_filled_quantity, average_fill_price,
                   cumulative_fee_quote, reason, source, source_event_id,
                   source_payload_sha256, previous_event_sha256, event_sha256
            FROM paper_order_event ORDER BY intent_id, sequence_number
            """
        )
        detached: set[str] = set()
        for event in _iter_rows(events):
            intent_id = str(event[1])
            head = heads.get(intent_id)
            if head is None:
                detached.add(intent_id)
                continue
            expected_sequence, previous_sha = head
            sequence = int(event[2])
            event_payload = {
                "schema_version": PAPER_JOURNAL_SCHEMA_VERSION,
                "event_id": str(event[0]),
                "intent_id": intent_id,
                "sequence_number": sequence,
                "state": str(event[3]),
                "occurred_at_ms": int(event[4]),
                "cumulative_filled_quantity": str(event[5]),
                "average_fill_price": str(event[6]),
                "cumulative_fee_quote": str(event[7]),
                "reason": str(event[8]),
                "source": str(event[9]),
                "source_event_id": str(event[10]),
                "source_payload_sha256": str(event[11]),
                "previous_event_sha256": str(event[12]),
            }
            if sequence != expected_sequence:
                errors.append(f"event_sequence_gap:{intent_id}:{sequence}")
            if str(event[12]) != previous_sha:
                errors.append(f"event_chain_mismatch:{intent_id}:{sequence}")
            event_sha = str(event[13])
            if _canonical_sha256(event_payload) != event_sha:
                errors.append(f"event_hash_mismatch:{intent_id}:{sequence}")
            heads[intent_id] = expected_sequence + 1, event_sha
        errors.extend(
            f"event_intent_missing:{intent_id}" for intent_id in sorted(detached)
        )

        children: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for intent_id, (next_sequence, event_sha) in heads.items():
            if next_sequence == 1:
                errors.append(f"intent_has_no_events:{intent_id}")
                continue
            parent_id = parents[intent_id]
            if parent_id:
                children[parent_id].append((intent_id, event_sha))

        settlements = self.connection.execute(
            """
            SELECT settlement_id, schema_version, opening_intent_id, venue,
                   quantity, payout_per_unit, fee_quote, occurred_at_ms,
                   source_event_id, source_payload_sha256,
                   inventory_proof_sha256, settlement_sha256
            FROM paper_inventory_settlement ORDER BY settlement_id
            """
        )
        for row in _iter_rows(settlements):
            payload = {
                "schema_version": str(row[1]),
                "settlement_id": str(row[0]),
                "opening_intent_id": str(row[2]),
                "venue": str(row[3]),
                "quantity": str(row[4]),
                "payout_per_unit": str(row[5]),
                "fee_quote": str(row[6]),
                "occurred_at_ms": int(row[7]),
                "source_event_id": str(row[8]),
                "source_payload_sha256": str(row[9]),
                "inventory_proof_sha256": str(row[10]),
            }
            if str(row[1]) != PAPER_JOURNAL_SCHEMA_VERSION:
                errors.append(f"settlement_schema_mismatch:{row[0]}")
            try:
                settlement = self._validated_settlement_payload(payload)
            except ValueError as exc:
                errors.append(f"settlement_payload_invalid:{row[0]}:{exc}")
                continue
            if _canonical_sha256(settlement) != str(row[11]):
                errors.append(f"settlement_hash_mismatch:{row[0]}")
            opening_id = str(row[2])
            head = heads.get(opening_id)
            if head is None or head[0] == 1:
                errors.append(f"settlement_parent_missing:{row[0]}")
                continue
            inventory_proof = self._inventory_proof_hash(
                opening_id, [(opening_id, head[1]), *children.get(opening_id, [])]
            )
            if inventory_proof != str(row[10]):
                errors.append(f"settlement_inventory_proof_mismatch:{row[0]}")
        return tuple(errors)

    @staticmethod
    def _validated_settlement_payload(
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        settlement_id = _identifier(payload.get("settlement_id"), name="settlement_id")
        opening_id = _identifier(
            payload.get("opening_intent_id"), name="opening_intent_id"
        )
        venue = _identifier(str(payload.get("venue") or "").lower(), name="venue")
        quantity = _decimal(payload.get("quantity"), name="quantity", positive=True)
        payout = _decimal(payload.get("payout_per_unit"), name="payout_per_unit")
        fee = _decimal(payload.get("fee_quote"), name="fee_quote")
        occurred_at = int(payload.get("occurred_at_ms", -1))
        source_event_id = _identifier(
            payload.get("source_event_id"), name="source_event_id"
        )
        source_sha = str(payload.get("source_payload_sha256") or "").lower()
        inventory_sha = str(payload.get("inventory_proof_sha256") or "").lower()
        if payout < 0 or payout > 1:
            raise ValueError("settlement payout must lie in [0, 1]")
        if fee < 0:
            raise ValueError("settlement fee must be non-negative")
        if occurred_at < 0:
            raise ValueError("settlement timestamp must be non-negative")
        if not _SHA256.fullmatch(source_sha):
            raise ValueError("settlement source hash is invalid")
        if not _SHA256.fullmatch(inventory_sha):
            raise ValueError("settlement inventory proof is invalid")
        return {
            "schema_version": PAPER_JOURNAL_SCHEMA_VERSION,
            "settlement_id": settlement_id,
            "opening_intent_id": opening_id,
            "venue": venue,
            "quantity": _decimal_text(quantity),
            "payout_per_unit": _decimal_text(payout),
            "fee_quote": _decimal_text(fee),
            "occurred_at_ms": occurred_at,
            "source_event_id": source_event_id,
            "source_payload_sha256": source_sha,
            "inventory_proof_sha256": inventory_sha,
        }

    def _inventory_proof(self, opening_intent_id: str) -> str:
        normalized = _identifier(opening_intent_id, name="opening_intent_id")
        rows = self._current_rows()
        related = [
            (str(row[0]), str(row[19]))
            for row in rows
            if str(row[0]) == normalized or str(row[13]) == normalized
        ]
        if not any(intent_id == normalized for intent_id, _sha in related):
            raise KeyError(f"unknown paper intent: {normalized}")
        return self._inventory_proof_hash(normalized, related)

    @staticmethod
    def _inventory_proof_hash(
        opening_intent_id: str, related: list[tuple[str, str]]
    ) -> str:
        return _canonical_sha256(
            {
                "opening_intent_id": opening_intent_id,
                "current_order_events": sorted(related),
            }
        )

    def record_settlement(
        self,
        *,
        settlement_id: str,
        opening_intent_id: str,
        quantity: object,
        payout_per_unit: object,
        fee_quote: object,
        occurred_at_ms: int,
        source_event_id: str,
        source_payload_sha256: str,
    ) -> PaperInventorySettlement:
        """Settle proven inventory from one immutable external resolution.

        Args:
            settlement_id: Unique local settlement identity.
            opening_intent_id: Original bot-owned inventory identity.
            quantity: Complete remaining base quantity to settle.
            payout_per_unit: Resolved quote cash per unit of inventory.
            fee_quote: Attributable fee in quote units.
            occurred_at_ms: Resolution timestamp in Unix milliseconds.
            source_event_id: Stable identity of the external resolution.
            source_payload_sha256: Digest of the retained original resolution.

        Returns:
            Stored settlement receipt. Repeating the same evidence returns the
            original receipt and does not change inventory again.

        Raises:
            ValueError: Reconciliation, quantity, ownership or evidence conflicts.
            KeyError: The selected opening inventory is unknown.
        """
        opening_id = _identifier(opening_intent_id, name="opening_intent_id")
        resolution_id = _identifier(settlement_id, name="settlement_id")
        parent = self.intent(opening_id)
        report = self.reconcile(parent.venue)
        if not report.ok:
            raise ValueError("paper inventory cannot settle while reconciliation fails")
        existing = self.connection.execute(
            """
            SELECT settlement_id, opening_intent_id, inventory_proof_sha256,
                   settlement_sha256
            FROM paper_inventory_settlement
            WHERE settlement_id = ? OR opening_intent_id = ?
            LIMIT 2
            """,
            [resolution_id, opening_id],
        ).fetchall()
        if len(existing) > 1:
            raise ValueError("inventory already has different settlement evidence")
        recorded = (
            existing[0]
            if existing and existing[0][:2] == (resolution_id, opening_id)
            else None
        )
        if recorded is not None:
            requested = quantity
            inventory_proof = str(recorded[2])
        else:
            inventory = next(
                (
                    item
                    for item in report.inventory
                    if item.opening_intent_id == opening_id
                ),
                None,
            )
            if inventory is None or inventory.remaining_quantity <= 0:
                raise ValueError("paper inventory has no remaining quantity to settle")
            requested = _decimal(quantity, name="quantity", positive=True)
            with localcontext(Context(prec=_PAPER_QUANTITY_PRECISION)):
                tolerance = max(Decimal("0.000000000001"), requested * Decimal("1e-12"))
                if abs(requested - inventory.remaining_quantity) > tolerance:
                    raise ValueError(
                        "official settlement must consume all remaining inventory"
                    )
            if existing:
                raise ValueError("inventory already has different settlement evidence")
            rows = self._current_rows(parent.venue)
            unsafe = [
                str(row[0])
                for row in rows
                if (str(row[0]) == opening_id or str(row[13]) == opening_id)
                and str(row[14]) in BLOCKING_ORDER_STATES
                and str(row[14]) != "CLOSE_PENDING"
            ]
            if unsafe:
                raise ValueError("unresolved paper orders block inventory settlement")
            inventory_proof = self._inventory_proof(opening_id)
        payload = self._validated_settlement_payload(
            {
                "settlement_id": resolution_id,
                "opening_intent_id": opening_id,
                "venue": parent.venue,
                "quantity": requested,
                "payout_per_unit": payout_per_unit,
                "fee_quote": fee_quote,
                "occurred_at_ms": int(occurred_at_ms),
                "source_event_id": source_event_id,
                "source_payload_sha256": source_payload_sha256,
                "inventory_proof_sha256": inventory_proof,
            }
        )
        settlement_sha = _canonical_sha256(payload)
        if recorded is not None:
            if str(recorded[3]) != settlement_sha:
                raise ValueError("inventory already has different settlement evidence")
            return self.settlement(opening_id)
        if int(payload["occurred_at_ms"]) < self.current(opening_id).occurred_at_ms:
            raise ValueError("settlement occurred before the opening fill")
        self.connection.execute(
            """
            INSERT INTO paper_inventory_settlement VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            [
                payload["settlement_id"],
                payload["schema_version"],
                opening_id,
                payload["venue"],
                payload["quantity"],
                payload["payout_per_unit"],
                payload["fee_quote"],
                payload["occurred_at_ms"],
                payload["source_event_id"],
                payload["source_payload_sha256"],
                inventory_proof,
                settlement_sha,
            ],
        )
        return self.settlement(opening_id)

    def settlement(self, opening_intent_id: str) -> PaperInventorySettlement:
        """Read the stored proof and receipt for one settled inventory.

        Args:
            opening_intent_id: Original opening intent for the settled lot.

        Returns:
            The recorded resolution, base quantity and quote cash terms.

        Raises:
            KeyError: No settlement is recorded for that inventory.
            ValueError: The opening intent identifier is invalid.
            duckdb.Error: The journal could not be read.
        """
        normalized = _identifier(opening_intent_id, name="opening_intent_id")
        row = self.connection.execute(
            """
            SELECT settlement_id, opening_intent_id, venue, quantity,
                   payout_per_unit, fee_quote, occurred_at_ms, source_event_id,
                   source_payload_sha256, inventory_proof_sha256,
                   settlement_sha256
            FROM paper_inventory_settlement WHERE opening_intent_id = ?
            """,
            [normalized],
        ).fetchone()
        if row is None:
            raise KeyError(f"paper inventory is not settled: {normalized}")
        return PaperInventorySettlement(
            settlement_id=str(row[0]),
            opening_intent_id=str(row[1]),
            venue=str(row[2]),
            quantity=Decimal(str(row[3])),
            payout_per_unit=Decimal(str(row[4])),
            fee_quote=Decimal(str(row[5])),
            occurred_at_ms=int(row[6]),
            source_event_id=str(row[7]),
            source_payload_sha256=str(row[8]),
            inventory_proof_sha256=str(row[9]),
            settlement_sha256=str(row[10]),
        )

    def intent(self, intent_id: str) -> PaperOrderIntent:
        """Load one immutable intent from the journal.

        Args:
            intent_id: Stable identity of an opening or closing paper order.

        Returns:
            The validated order and immutable venue and parent identities.

        Raises:
            KeyError: The intent is missing.
            ValueError: The identifier or retained intent is invalid.
            duckdb.Error: The journal could not be read.
        """

        normalized = _identifier(intent_id, name="intent_id")
        row = self.connection.execute(
            f"SELECT {_PAPER_INTENT_COLUMNS} FROM paper_order_intent WHERE intent_id = ?",
            [normalized],
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown paper intent: {normalized}")
        return self._stored_intent(row)

    def _related_closes(self, opening_id: str) -> Iterator[PaperOrderIntent]:
        """Read retained child intents in stable identity order."""
        cursor = self.connection.execute(
            f"""
            SELECT {_PAPER_INTENT_COLUMNS}
            FROM paper_order_intent WHERE parent_inventory_id = ?
            ORDER BY intent_id
            """,
            [opening_id],
        )
        return (self._stored_intent(row) for row in _iter_rows(cursor))

    @staticmethod
    def _stored_intent(row: tuple[object, ...]) -> PaperOrderIntent:
        return PaperOrderIntent(
            intent_id=str(row[0]),
            venue=str(row[1]),
            market_id=str(row[2]),
            asset_id=str(row[3]),
            symbol=str(row[4]),
            outcome=str(row[5]),
            side=str(row[6]),
            order_type=str(row[7]),
            limit_price=Decimal(str(row[8])),
            quantity=Decimal(str(row[9])),
            created_at_ms=int(row[10]),
            expires_at_ms=int(row[11]),
            owner=str(row[12]),
            parent_inventory_id=str(row[13]),
        ).validated()

    def unapplied_close_candidates(
        self,
        opening_intent_id: str,
        *,
        venue: str,
        applied_intent_ids: Collection[str],
    ) -> tuple[PaperOrderSnapshot, ...]:
        """Read up to two distinct retained positive closes to detect ambiguity.

        Args:
            opening_intent_id: Original paper intent whose lot was reduced.
            venue: Exact venue partition for the retained close.
            applied_intent_ids: Close identifiers already booked in the
                verified local closed projection.

        Returns:
            At most two latest positive fill snapshots in intent order. A
            second candidate is enough to identify an ambiguous projection.

        Raises:
            ValueError: The original intent or venue is invalid.
            duckdb.Error: The retained journal cannot be queried.
        """
        parent = _identifier(opening_intent_id, name="opening_intent_id")
        scope = _identifier(venue, name="venue")
        rows = self.connection.execute(
            """
            WITH latest AS (
                SELECT e.event_id, e.state, e.sequence_number, e.occurred_at_ms,
                       e.cumulative_filled_quantity, e.average_fill_price,
                       e.cumulative_fee_quote, e.event_sha256, i.intent_id
                FROM paper_order_intent i
                JOIN paper_order_event e ON e.intent_id = i.intent_id
                WHERE i.parent_inventory_id = ? AND i.venue = ?
                      AND NOT list_contains(CAST(? AS VARCHAR[]), i.intent_id)
                QUALIFY row_number() OVER (
                    PARTITION BY i.intent_id ORDER BY e.sequence_number DESC
                ) = 1
            )
            SELECT * FROM latest
            WHERE state IN ('FILLED', 'CLOSE_PENDING')
                  AND regexp_matches(cumulative_filled_quantity, '[1-9]')
            ORDER BY intent_id LIMIT 2
            """,
            [parent, scope, sorted(applied_intent_ids)],
        ).fetchall()
        return tuple(self._snapshot(row[:8], str(row[8])) for row in rows)

    def _current_rows(self, venue: str | None = None) -> Iterator[tuple[object, ...]]:
        normalized_venue = None
        if venue is not None:
            normalized_venue = _identifier(str(venue).lower(), name="venue")
        cursor = self.connection.execute(
            """
            WITH ranked AS (
                SELECT *, row_number() OVER (
                    PARTITION BY intent_id ORDER BY sequence_number DESC
                ) AS current_rank
                FROM paper_order_event
            )
            SELECT i.intent_id, i.venue, i.market_id, i.asset_id, i.symbol,
                   i.outcome, i.side, i.order_type, i.limit_price, i.quantity,
                   i.created_at_ms, i.expires_at_ms, i.owner,
                   i.parent_inventory_id, e.state, e.occurred_at_ms,
                   e.cumulative_filled_quantity, e.average_fill_price,
                   e.cumulative_fee_quote, e.event_sha256
            FROM paper_order_intent AS i
            JOIN ranked AS e ON e.intent_id = i.intent_id AND e.current_rank = 1
            WHERE (? IS NULL OR i.venue = ? OR EXISTS (
                SELECT 1 FROM paper_order_intent AS parent
                WHERE parent.intent_id = i.parent_inventory_id
                  AND parent.venue = ?
            ))
            ORDER BY i.intent_id
            """,
            [normalized_venue, normalized_venue, normalized_venue],
        )
        return _iter_rows(cursor)

    def reconcile(self, venue: str | None = None) -> PaperReconciliationReport:
        """Derive bot-owned inventory and unresolved orders from the hash chain.

        Args:
            venue: A venue identifier, or None to reconcile every venue
                in the existing journal. Scoped checks include foreign closes
                and settlements claiming inventory from the selected venue.

        Returns:
            Open inventory in base units, blocking intents and integrity
            or ownership errors. Failed integrity leaves inventory unknown.

        Raises:
            ValueError: The venue identifier is invalid.
            duckdb.Error: The journal snapshot cannot be read.
        """
        with localcontext(Context(prec=_PAPER_QUANTITY_PRECISION)):
            return self._reconcile(venue)

    def _reconcile(self, venue: str | None) -> PaperReconciliationReport:
        normalized_venue = None
        if venue is not None:
            normalized_venue = _identifier(str(venue).lower(), name="venue")
        report_venue = "*" if normalized_venue is None else normalized_venue
        integrity_errors = self.integrity_errors()
        if integrity_errors:
            return PaperReconciliationReport(
                venue=report_venue,
                inventory=(),
                blocking_intent_ids=(),
                integrity_errors=integrity_errors,
                ownership_errors=(),
            )
        rows = list(self._current_rows(venue))
        by_id = {str(row[0]): row for row in rows}
        ownership_errors: list[str] = []
        closed_by_parent: dict[str, Decimal] = {}
        for row in rows:
            child_id = str(row[0])
            parent_id = str(row[13])
            if not parent_id:
                continue
            parent = by_id.get(parent_id)
            if parent is None:
                ownership_errors.append(f"close_parent_missing:{child_id}:{parent_id}")
                continue
            if str(parent[13]):
                ownership_errors.append(
                    f"close_parent_is_not_opening_intent:{child_id}"
                )
                continue
            if any(str(row[index]) != str(parent[index]) for index in (1, 2, 3, 4)):
                ownership_errors.append(f"close_parent_identity_mismatch:{child_id}")
                continue
            if str(row[6]) == str(parent[6]):
                ownership_errors.append(
                    f"close_side_does_not_reverse_parent:{child_id}"
                )
                continue
            closed_by_parent[parent_id] = closed_by_parent.get(
                parent_id, Decimal("0")
            ) + Decimal(str(row[16]))

        settlements = self.connection.execute(
            """
            SELECT settlement.settlement_id, settlement.opening_intent_id,
                   settlement.venue, settlement.quantity
            FROM paper_inventory_settlement AS settlement
            WHERE (? IS NULL OR settlement.venue = ? OR EXISTS (
                SELECT 1 FROM paper_order_intent AS parent
                WHERE parent.intent_id = settlement.opening_intent_id
                  AND parent.venue = ?
            ))
            ORDER BY settlement.settlement_id
            """,
            [normalized_venue, normalized_venue, normalized_venue],
        )
        for settlement_id, parent_id, settlement_venue, quantity in _iter_rows(
            settlements
        ):
            parent = by_id.get(str(parent_id))
            if parent is None:
                ownership_errors.append(
                    f"settlement_parent_missing:{settlement_id}:{parent_id}"
                )
                continue
            if str(parent[13]):
                ownership_errors.append(
                    f"settlement_parent_is_not_opening_intent:{settlement_id}"
                )
                continue
            if str(parent[1]) != str(settlement_venue):
                ownership_errors.append(
                    f"settlement_parent_venue_mismatch:{settlement_id}"
                )
                continue
            closed_by_parent[str(parent_id)] = closed_by_parent.get(
                str(parent_id), Decimal("0")
            ) + Decimal(str(quantity))

        inventory: list[PaperInventory] = []
        for row in rows:
            opening_id = str(row[0])
            if str(row[13]):
                continue
            opened = Decimal(str(row[16]))
            closed = closed_by_parent.get(opening_id, Decimal("0"))
            tolerance = max(Decimal("0.000000000001"), opened * Decimal("1e-12"))
            if closed > opened + tolerance:
                ownership_errors.append(f"inventory_overclosed:{opening_id}")
            if opened <= 0:
                continue
            inventory.append(
                PaperInventory(
                    opening_intent_id=opening_id,
                    venue=str(row[1]),
                    market_id=str(row[2]),
                    asset_id=str(row[3]),
                    symbol=str(row[4]),
                    outcome=str(row[5]),
                    opening_side=str(row[6]),
                    opened_quantity=opened,
                    closed_quantity=min(opened, closed),
                    remaining_quantity=max(Decimal("0"), opened - closed),
                )
            )
        remaining_by_opening = {
            item.opening_intent_id: item.remaining_quantity for item in inventory
        }
        blocking_items: list[str] = []
        for row in rows:
            if str(row[14]) not in BLOCKING_ORDER_STATES or (
                normalized_venue is not None and row[1] != normalized_venue
            ):
                continue
            parent_id = str(row[13])
            if (
                str(row[14]) == "CLOSE_PENDING"
                and parent_id
                and remaining_by_opening.get(parent_id, Decimal("0")) <= 0
            ):
                continue
            blocking_items.append(str(row[0]))
        blocking = tuple(blocking_items)
        return PaperReconciliationReport(
            venue=report_venue,
            inventory=tuple(inventory),
            blocking_intent_ids=blocking,
            integrity_errors=(),
            ownership_errors=tuple(sorted(set(ownership_errors))),
        )

    def inventory_cash(self, opening_intent_id: str) -> PaperInventoryCash:
        """Project recorded cash and basis from one long paper inventory.

        Args:
            opening_intent_id: Identity of the retained Spot or token opening.

        Returns:
            FIFO cash and basis through partial fills, closes and settlement,
            with the source event identities.

        Raises:
            KeyError: The originating intent is missing.
            ValueError: Ownership or cash evidence does not reconcile.
            duckdb.Error: The snapshot cannot be read.
        """
        from .paper_inventory_cash import derive_paper_inventory_cash

        return derive_paper_inventory_cash(self, opening_intent_id)

    def owned_quantity(self, opening_intent_id: str) -> Decimal:
        """Read remaining bot-owned base units after reconciling the journal.

        Args:
            opening_intent_id: Original opening intent for the selected lot.

        Returns:
            Remaining base quantity, or zero when no open inventory exists.

        Raises:
            ValueError: The identifier is invalid or ownership is unproven.
            duckdb.Error: The journal could not be read.
        """

        normalized = _identifier(opening_intent_id, name="opening_intent_id")
        report = self.reconcile()
        if not report.ok:
            detail = "; ".join((*report.integrity_errors, *report.ownership_errors))
            raise ValueError(f"paper ownership reconciliation failed: {detail}")
        for inventory in report.inventory:
            if inventory.opening_intent_id == normalized:
                return inventory.remaining_quantity
        return Decimal("0")


@dataclass(frozen=True)
class BookLevel:
    price: Decimal
    quantity: Decimal

    def validated(self) -> "BookLevel":
        """Validate one displayed bid or ask level.

        Returns:
            The validated level with exact quote price and base quantity.

        Raises:
            ValueError: Either number is outside the supported decimal range.
        """
        return BookLevel(
            price=_decimal(self.price, name="book price", positive=True),
            quantity=_decimal(self.quantity, name="book quantity", positive=True),
        )


@dataclass(frozen=True)
class PaperBookSnapshot:
    venue: str
    market_id: str
    asset_id: str
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]
    source_time_ms: int
    received_wall_ms: int
    received_monotonic_ns: int
    source_payload_sha256: str
    connected: bool = True
    gap_free: bool = True

    def validated(self) -> "PaperBookSnapshot":
        """Validate the observed market identity, sides and chronology fields.

        Returns:
            Normalized book with distinct best-to-worst prices on each side
            and its retained source digest.

        Raises:
            ValueError: The market identity, displayed depth, timestamps or
                source digest is invalid, or the book is crossed or locked.
        """
        venue = _identifier(self.venue.lower(), name="venue")
        market_id = _identifier(self.market_id, name="market_id")
        asset_id = _identifier(self.asset_id, name="asset_id")
        bids = tuple(level.validated() for level in self.bids)
        asks = tuple(level.validated() for level in self.asks)
        if tuple(sorted(bids, key=lambda level: level.price, reverse=True)) != bids:
            raise ValueError("bids must be sorted from best to worst")
        if tuple(sorted(asks, key=lambda level: level.price)) != asks:
            raise ValueError("asks must be sorted from best to worst")
        if len({level.price for level in bids}) != len(bids):
            raise ValueError("bid prices must be unique")
        if len({level.price for level in asks}) != len(asks):
            raise ValueError("ask prices must be unique")
        if bids and asks and bids[0].price >= asks[0].price:
            raise ValueError("book is crossed or locked")
        source_sha = str(self.source_payload_sha256 or "").strip().lower()
        if not _SHA256.fullmatch(source_sha):
            raise ValueError("book source_payload_sha256 is invalid")
        source_time_ms = int(self.source_time_ms)
        received_wall_ms = int(self.received_wall_ms)
        monotonic_ns = int(self.received_monotonic_ns)
        if min(source_time_ms, received_wall_ms, monotonic_ns) < 0:
            raise ValueError("book timestamps must be non-negative")
        return replace(
            self,
            venue=venue,
            market_id=market_id,
            asset_id=asset_id,
            bids=bids,
            asks=asks,
            source_time_ms=source_time_ms,
            received_wall_ms=received_wall_ms,
            received_monotonic_ns=monotonic_ns,
            source_payload_sha256=source_sha,
        )


@dataclass(frozen=True)
class PaperFill:
    price: Decimal
    quantity: Decimal
    fee_quote: Decimal
    liquidity_role: str


@dataclass(frozen=True)
class PaperExecutionResult:
    state: str
    filled_quantity: Decimal
    remaining_quantity: Decimal
    average_fill_price: Decimal
    fee_quote: Decimal
    fills: tuple[PaperFill, ...]
    reason: str
    source_payload_sha256: str


FeeFunction = Callable[[Decimal, Decimal, str], Decimal]


@dataclass(frozen=True)
class BinanceBpsFeeModel:
    """Binance fee adapter for the shared execution simulator."""

    maker_fee_bps: Decimal
    taker_fee_bps: Decimal

    def __call__(self, price: Decimal, quantity: Decimal, role: str) -> Decimal:
        """Calculate the Binance paper fee for one fill.

        Args:
            price: Order fill price in quote units per base unit.
            quantity: Executed base quantity.
            role: Liquidity role that selects the configured maker or taker rate.

        Returns:
            Fee in quote units under the caller's Decimal context.

        Raises:
            ValueError: A configured fee rate is invalid or negative.
        """
        maker = _decimal(self.maker_fee_bps, name="maker_fee_bps")
        taker = _decimal(self.taker_fee_bps, name="taker_fee_bps")
        if maker < 0 or taker < 0:
            raise ValueError("Binance fee rates must be non-negative")
        rate = maker if role == "maker" else taker
        return price * quantity * rate / Decimal("10000")


def simulate_aggressive_order(
    intent: PaperOrderIntent,
    book: PaperBookSnapshot,
    *,
    execution_time_ms: int,
    submission_latency_ms: int,
    maximum_book_age_ms: int,
    fee: FeeFunction,
    owned_quantity: Decimal | None = None,
    closing_position: bool = False,
) -> PaperExecutionResult:
    """Simulate a fill against displayed depth at one observed book snapshot.

    Args:
        intent: A validated FAK or FOK order with a limit price and quantity.
        book: Observed depth for the order's venue, market and asset.
        execution_time_ms: Simulated execution time in Unix milliseconds.
        submission_latency_ms: Positive minimum delay from intent creation.
        maximum_book_age_ms: Maximum snapshot age at execution in milliseconds.
        fee: Callback returning the nonnegative quote fee for each taker fill.
        owned_quantity: Maximum bot-owned base units available to close.
        closing_position: Retain an unfilled remainder as a pending close.

    Returns:
        The terminal or pending result with exact base quantities, fees, fills
        and observed book source identity.

    Raises:
        ValueError: Order, book or calculated fee data is invalid.
    """

    order, snapshot = _validated_aggressive_inputs(intent, book)
    return _simulate_aggressive(
        order,
        snapshot,
        execution_time_ms=execution_time_ms,
        submission_latency_ms=submission_latency_ms,
        maximum_book_age_ms=maximum_book_age_ms,
        fee=fee,
        owned_quantity=owned_quantity,
        closing_position=closing_position,
    )


def _validated_aggressive_inputs(
    intent: PaperOrderIntent, book: PaperBookSnapshot
) -> tuple[PaperOrderIntent, PaperBookSnapshot]:
    """Normalize an order and matching book before any journal write."""
    order = intent.validated()
    snapshot = book.validated()
    if order.order_type not in {"FOK", "FAK"}:
        raise ValueError("aggressive simulation requires FOK or FAK")
    if snapshot.venue != order.venue or snapshot.market_id != order.market_id:
        raise ValueError("book venue or market does not match the order intent")
    if snapshot.asset_id != order.asset_id:
        raise ValueError("book asset does not match the order intent")
    return order, snapshot


def _simulate_aggressive(
    order: PaperOrderIntent,
    snapshot: PaperBookSnapshot,
    *,
    execution_time_ms: int,
    submission_latency_ms: int,
    maximum_book_age_ms: int,
    fee: FeeFunction,
    owned_quantity: Decimal | None,
    closing_position: bool,
) -> PaperExecutionResult:
    """Walk a validated order and matching book under the execution constraints."""
    execution_time = int(execution_time_ms)
    latency = int(submission_latency_ms)
    max_age = int(maximum_book_age_ms)
    if latency <= 0:
        return _empty_execution(
            order, "REJECTED", "zero_or_negative_latency_prohibited", snapshot
        )
    if execution_time < order.created_at_ms + latency:
        return _empty_execution(
            order, "REJECTED", "submission_latency_not_elapsed", snapshot
        )
    if execution_time >= order.expires_at_ms:
        return _empty_execution(
            order, "EXPIRED", "order_expired_before_execution", snapshot
        )
    if not snapshot.connected or not snapshot.gap_free:
        return _empty_execution(
            order, "UNKNOWN", "book_connection_or_gap_unproven", snapshot
        )
    if snapshot.received_wall_ms > execution_time:
        return _empty_execution(
            order, "REJECTED", "future_book_snapshot_prohibited", snapshot
        )
    if max_age < 0 or execution_time - snapshot.received_wall_ms > max_age:
        return _empty_execution(order, "EXPIRED", "stale_book_snapshot", snapshot)
    if owned_quantity is not None:
        owned = _decimal(owned_quantity, name="owned_quantity")
        if owned < order.quantity:
            return _empty_execution(
                order, "REJECTED", "order_exceeds_bot_owned_inventory", snapshot
            )

    levels = snapshot.asks if order.side == "BUY" else snapshot.bids
    eligible = tuple(
        level
        for level in levels
        if (
            level.price <= order.limit_price
            if order.side == "BUY"
            else level.price >= order.limit_price
        )
    )
    quantity_math = Context(prec=_PAPER_QUANTITY_PRECISION)
    if order.order_type == "FOK":
        with localcontext(quantity_math):
            available = sum((level.quantity for level in eligible), start=Decimal("0"))
        if available < order.quantity:
            state = "CLOSE_PENDING" if closing_position else "CANCELLED"
            return _empty_execution(
                order, state, "insufficient_displayed_depth_for_fok", snapshot
            )

    remaining = order.quantity
    fills: list[PaperFill] = []
    # Quote metrics retain the simulator's established 28-digit representation.
    with localcontext(_PAPER_QUOTE_CONTEXT):
        for level in eligible:
            if remaining <= 0:
                break
            fill_quantity = min(remaining, level.quantity)
            fill_fee = _decimal(
                fee(level.price, fill_quantity, "taker"),
                name="calculated fee",
            )
            if fill_fee < 0:
                raise ValueError("fee model returned a negative fee")
            fills.append(PaperFill(level.price, fill_quantity, fill_fee, "taker"))
            remaining = quantity_math.subtract(remaining, fill_quantity)

        filled = quantity_math.subtract(order.quantity, remaining)
        notional = sum(
            (fill.price * fill.quantity for fill in fills), start=Decimal("0")
        )
        average = notional / filled if filled > 0 else Decimal("0")
        total_fee = sum((fill.fee_quote for fill in fills), start=Decimal("0"))
    if remaining <= 0:
        state = "FILLED"
        reason = "displayed_depth_walk_complete"
    elif closing_position:
        state = "CLOSE_PENDING"
        reason = "unfilled_bot_owned_close_remainder"
    else:
        state = "CANCELLED"
        reason = "fak_unfilled_remainder_cancelled"
    return PaperExecutionResult(
        state=state,
        filled_quantity=filled,
        remaining_quantity=max(Decimal("0"), remaining),
        average_fill_price=average,
        fee_quote=total_fee,
        fills=tuple(fills),
        reason=reason,
        source_payload_sha256=snapshot.source_payload_sha256,
    )


def _empty_execution(
    intent: PaperOrderIntent,
    state: str,
    reason: str,
    book: PaperBookSnapshot,
) -> PaperExecutionResult:
    return PaperExecutionResult(
        state=state,
        filled_quantity=Decimal("0"),
        remaining_quantity=intent.quantity,
        average_fill_price=Decimal("0"),
        fee_quote=Decimal("0"),
        fills=(),
        reason=reason,
        source_payload_sha256=book.source_payload_sha256,
    )


def paper_intent_id(
    venue: str,
    inventory_id: str,
    action: str,
    *,
    attempt: int = 1,
) -> str:
    """Derive a deterministic paper order identity.

    Args:
        venue: Identifier for the paper venue.
        inventory_id: Original inventory or proposed position identity.
        action: Open or close for that inventory.
        attempt: Positive attempt number for the same logical operation.

    Returns:
        Stable paper client identity with a digest of the normalized inputs.

    Raises:
        ValueError: A required identifier, action or attempt is invalid.
    """

    normalized_venue = _identifier(str(venue).lower(), name="venue")
    normalized_inventory = _identifier(inventory_id, name="inventory_id")
    normalized_action = str(action or "").strip().lower()
    if normalized_action not in {"open", "close"}:
        raise ValueError("paper intent action must be open or close")
    attempt_number = int(attempt)
    if attempt_number < 1:
        raise ValueError("paper intent attempt must be positive")
    digest = _canonical_sha256(
        {
            "venue": normalized_venue,
            "inventory_id": normalized_inventory,
            "action": normalized_action,
            "attempt": attempt_number,
        }
    )
    return f"paper-{normalized_venue}-{normalized_action}-{digest[:32]}"


def binance_book_ticker_snapshot(
    payload: Mapping[str, object],
    *,
    market_type: str,
    symbol: str,
    received_wall_ms: int,
    received_monotonic_ns: int,
) -> PaperBookSnapshot:
    """Normalize one observed Binance best-bid and best-ask response.

    Args:
        payload: Original book ticker fields for the selected symbol.
        market_type: Binance Spot or futures product.
        symbol: Exact requested instrument symbol.
        received_wall_ms: Receipt time in Unix milliseconds.
        received_monotonic_ns: Receipt time from the local monotonic clock.

    Returns:
        One displayed bid and ask with their exact quantities and a
        digest of the normalized source payload. Source time zero
        represents an absent usable exchange timestamp.

    Raises:
        ValueError: The product, symbol, price, quantity or timestamp
            fails snapshot validation.
    """

    normalized_market = str(market_type or "").strip().lower()
    if normalized_market not in {"spot", "futures"}:
        raise ValueError("Binance paper market_type must be spot or futures")
    normalized_symbol = _identifier(str(symbol).upper(), name="symbol")
    raw = dict(payload)
    payload_symbol = str(raw.get("symbol") or raw.get("s") or "").upper()
    if payload_symbol != normalized_symbol:
        raise ValueError("Binance book ticker symbol does not match the request")

    def level(price_name: str, quantity_name: str) -> BookLevel:
        return BookLevel(
            price=_decimal(raw.get(price_name), name=price_name, positive=True),
            quantity=_decimal(
                raw.get(quantity_name), name=quantity_name, positive=True
            ),
        )

    source_time_ms = 0
    for name in ("T", "E", "time"):
        value = raw.get(name)
        if value is None:
            continue
        try:
            candidate = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if candidate >= 0:
            source_time_ms = candidate
            break
    payload_json = _canonical_json(raw)
    return PaperBookSnapshot(
        venue=f"binance-{normalized_market}",
        market_id=normalized_symbol,
        asset_id=normalized_symbol,
        bids=(level("bidPrice", "bidQty"),),
        asks=(level("askPrice", "askQty"),),
        source_time_ms=source_time_ms,
        received_wall_ms=int(received_wall_ms),
        received_monotonic_ns=int(received_monotonic_ns),
        source_payload_sha256=hashlib.sha256(payload_json.encode("ascii")).hexdigest(),
    ).validated()


class ConservativePaperExecutionAdapter:
    """Single execution path shared by Binance and Polymarket paper orders."""

    execution_schema_version = PAPER_EXECUTION_SCHEMA_VERSION

    def __init__(
        self,
        journal: PaperOrderJournal,
        *,
        venue: str,
        fee: FeeFunction,
    ) -> None:
        self.journal = journal
        self.venue = _identifier(str(venue).lower(), name="venue")
        self.fee = fee

    def _validate_venue_order(
        self,
        intent: PaperOrderIntent,
        *,
        closing_position: bool,
    ) -> None:
        del intent, closing_position

    def execute_aggressive(
        self,
        intent: PaperOrderIntent,
        book: PaperBookSnapshot,
        *,
        execution_time_ms: int,
        submission_latency_ms: int,
        maximum_book_age_ms: int,
        closing_position: bool = False,
    ) -> PaperExecutionResult:
        """Record one initial paper execution against the retained journal.

        Args:
            intent: New venue-owned intent, with a parent for a close.
            book: The observed order book for the intent.
            execution_time_ms: Simulated execution time in Unix milliseconds.
            submission_latency_ms: Positive minimum delay from intent creation.
            maximum_book_age_ms: Maximum snapshot age at execution in milliseconds.
            closing_position: Enforce ownership and preserve any pending remainder.

        Returns:
            The same fill metrics and state recorded in the execution event.

        Raises:
            ValueError: Evidence is invalid or the intent has already advanced.
            duckdb.Error: The required journal evidence could not be read or saved.
        """
        order, snapshot = _validated_aggressive_inputs(intent, book)
        if order.venue != self.venue:
            raise ValueError("paper intent venue does not match the adapter")
        if bool(order.parent_inventory_id) != bool(closing_position):
            raise ValueError(
                "closing paper intents require exactly one parent inventory"
            )
        self._validate_venue_order(order, closing_position=closing_position)
        owned_quantity = None
        if closing_position:
            parent = self.journal.intent(order.parent_inventory_id)
            if parent.parent_inventory_id:
                raise ValueError("paper close parent must be an opening intent")
            if any(
                current != expected
                for current, expected in (
                    (order.venue, parent.venue),
                    (order.market_id, parent.market_id),
                    (order.asset_id, parent.asset_id),
                    (order.symbol, parent.symbol),
                )
            ):
                raise ValueError("paper close identity does not match parent inventory")
            if order.side == parent.side:
                raise ValueError("paper close side does not reverse parent inventory")
            owned_quantity = self.journal.owned_quantity(order.parent_inventory_id)
            if owned_quantity < order.quantity:
                raise ValueError("paper close exceeds bot-owned inventory")
        initial = self.journal.record_intent(order)
        if initial.state != "INTENT":
            raise ValueError(
                f"paper intent is already active or resolved: {initial.state}"
            )
        submitted_event_id = _canonical_sha256(
            {
                "intent_id": order.intent_id,
                "stage": "submitted",
                "book_sha256": snapshot.source_payload_sha256,
            }
        )
        self.journal.transition(
            order.intent_id,
            PaperOrderTransition(
                event_id=submitted_event_id,
                state="SUBMITTED",
                occurred_at_ms=order.created_at_ms,
                source="simulator",
                source_event_id=snapshot.source_payload_sha256,
                source_payload_sha256=snapshot.source_payload_sha256,
            ),
        )
        result = _simulate_aggressive(
            order,
            snapshot,
            execution_time_ms=execution_time_ms,
            submission_latency_ms=submission_latency_ms,
            maximum_book_age_ms=maximum_book_age_ms,
            fee=self.fee,
            owned_quantity=owned_quantity,
            closing_position=closing_position,
        )
        if (
            closing_position
            and result.remaining_quantity > 0
            and result.state != "UNKNOWN"
        ):
            result = replace(
                result,
                state="CLOSE_PENDING",
                reason=f"close_unresolved:{result.reason}",
            )
        final_event_id = _aggressive_execution_event_id(
            order.intent_id,
            int(execution_time_ms),
            snapshot.source_payload_sha256,
            result.state,
        )
        self.journal.transition(
            order.intent_id,
            PaperOrderTransition(
                event_id=final_event_id,
                state=result.state,
                occurred_at_ms=int(execution_time_ms),
                cumulative_filled_quantity=result.filled_quantity,
                average_fill_price=result.average_fill_price,
                cumulative_fee_quote=result.fee_quote,
                reason=result.reason,
                source="simulator",
                source_event_id=snapshot.source_payload_sha256,
                source_payload_sha256=snapshot.source_payload_sha256,
            ),
        )
        return result


class BinancePaperExecutionAdapter(ConservativePaperExecutionAdapter):
    def __init__(
        self,
        journal: PaperOrderJournal,
        *,
        market_type: str,
        maker_fee_bps: Decimal,
        taker_fee_bps: Decimal,
    ) -> None:
        normalized_market = str(market_type or "").strip().lower()
        if normalized_market not in {"spot", "futures"}:
            raise ValueError("Binance paper market_type must be spot or futures")
        self.market_type = normalized_market
        super().__init__(
            journal,
            venue=f"binance-{normalized_market}",
            fee=BinanceBpsFeeModel(maker_fee_bps, taker_fee_bps),
        )

    def _validate_venue_order(
        self,
        intent: PaperOrderIntent,
        *,
        closing_position: bool,
    ) -> None:
        if self.market_type == "spot" and not closing_position and intent.side != "BUY":
            raise ValueError("Binance spot paper execution prohibits naked short opens")


class PolymarketPaperExecutionAdapter(ConservativePaperExecutionAdapter):
    def __init__(
        self,
        journal: PaperOrderJournal,
        *,
        fee: PolymarketFeeModel,
    ) -> None:
        super().__init__(journal, venue="polymarket", fee=fee)

    def _validate_venue_order(
        self,
        intent: PaperOrderIntent,
        *,
        closing_position: bool,
    ) -> None:
        if intent.limit_price >= 1:
            raise ValueError("Polymarket paper price must be below one")
        expected_side = "SELL" if closing_position else "BUY"
        if intent.side != expected_side:
            raise ValueError("Polymarket paper execution prohibits naked token shorts")


@dataclass(frozen=True)
class PassiveQueueState:
    """Conditional virtual marker, not an authenticated owned-fill ledger."""

    intent_id: str
    asset_id: str
    side: str
    price: Decimal
    queue_ahead_quantity: Decimal
    remaining_quantity: Decimal
    filled_quantity: Decimal
    activated_at_ms: int
    expires_at_ms: int

    def validated(self) -> "PassiveQueueState":
        """Normalize a paper order's virtual queue marker.

        Returns:
            Verified marker with nonnegative queue and order quantities and
            a positive observed lifetime.

        Raises:
            ValueError: The marker's price, quantities, identity, side or
                timestamps are invalid.
        """
        side = str(self.side or "").upper()
        if side not in _SIDES:
            raise ValueError("passive queue side must be BUY or SELL")
        queue = _decimal(self.queue_ahead_quantity, name="queue_ahead_quantity")
        remaining = _decimal(self.remaining_quantity, name="remaining_quantity")
        filled = _decimal(self.filled_quantity, name="filled_quantity")
        if min(queue, remaining, filled) < 0 or remaining + filled <= 0:
            raise ValueError("passive queue quantities are invalid")
        activated = self.activated_at_ms
        expires = self.expires_at_ms
        if (
            type(activated) is not int
            or type(expires) is not int
            or activated < 0
            or expires <= activated
        ):
            raise ValueError("passive queue timestamps are invalid")
        return replace(
            self,
            intent_id=_identifier(self.intent_id, name="intent_id"),
            asset_id=_identifier(self.asset_id, name="asset_id"),
            side=side,
            price=_decimal(self.price, name="passive price", positive=True),
            queue_ahead_quantity=queue,
            remaining_quantity=remaining,
            filled_quantity=filled,
            activated_at_ms=activated,
            expires_at_ms=expires,
        )


@dataclass(frozen=True)
class AggressiveTradePrint:
    asset_id: str
    side: str
    price: Decimal
    quantity: Decimal
    occurred_at_ms: int
    source_payload_sha256: str


def apply_passive_trade_print(
    state: PassiveQueueState,
    trade: AggressiveTradePrint,
) -> tuple[PassiveQueueState, Decimal]:
    """Advance a virtual queue using a qualified aggressive trade print.

    Callers establish the initial queue and supply unique prints in causal
    order. The resulting fill describes the virtual queue simulation.

    Args:
        state: Current simulated order and queue quantities in base units.
        trade: Observed print with the asset, side, price and source identity.

    Returns:
        Updated queue state and the exact base quantity filled by this print.
        An ineligible print returns the current state and zero.

    Raises:
        ValueError: Required state or trade evidence is invalid.
    """

    current = state.validated()
    trade_asset = _identifier(trade.asset_id, name="trade asset_id")
    trade_side = str(trade.side or "").upper()
    price = _decimal(trade.price, name="trade price", positive=True)
    quantity = _decimal(trade.quantity, name="trade quantity", positive=True)
    occurred = trade.occurred_at_ms
    if type(occurred) is not int or occurred < 0:
        raise ValueError("trade occurred_at_ms must be a nonnegative integer")
    source_sha = str(trade.source_payload_sha256 or "").lower()
    if not _SHA256.fullmatch(source_sha):
        raise ValueError("trade source_payload_sha256 is invalid")
    required_taker_side = "SELL" if current.side == "BUY" else "BUY"
    if (
        trade_asset != current.asset_id
        or trade_side != required_taker_side
        or price != current.price
        or occurred <= current.activated_at_ms
        or occurred > current.expires_at_ms
    ):
        return current, Decimal("0")
    quantity_math = Context(prec=_PAPER_QUANTITY_PRECISION)
    queue_consumed = min(current.queue_ahead_quantity, quantity)
    queue_remaining = quantity_math.subtract(
        current.queue_ahead_quantity, queue_consumed
    )
    residual_print = quantity_math.subtract(quantity, queue_consumed)
    filled_now = min(current.remaining_quantity, residual_print)
    return (
        replace(
            current,
            queue_ahead_quantity=queue_remaining,
            remaining_quantity=quantity_math.subtract(
                current.remaining_quantity, filled_now
            ),
            filled_quantity=quantity_math.add(current.filled_quantity, filled_now),
        ),
        filled_now,
    )


def assert_shared_venue_execution_contract(adapters: Iterable[object]) -> None:
    """Verify simulator identity across venue adapters.

    Args:
        adapters: Objects that declare the shared execution schema version.

    Returns:
        None after all adapter identities match the shared schema.

    Raises:
        ValueError: An adapter declares a different or missing schema.
    """

    for adapter in adapters:
        if (
            getattr(adapter, "execution_schema_version", None)
            != PAPER_EXECUTION_SCHEMA_VERSION
        ):
            raise ValueError(
                "venue adapter does not use the shared paper execution contract"
            )


__all__ = [
    "AggressiveTradePrint",
    "BLOCKING_ORDER_STATES",
    "BinancePaperExecutionAdapter",
    "BinanceBpsFeeModel",
    "BookLevel",
    "ConservativePaperExecutionAdapter",
    "ORDER_STATES",
    "PAPER_EXECUTION_SCHEMA_VERSION",
    "PAPER_JOURNAL_SCHEMA_VERSION",
    "PaperBookSnapshot",
    "PaperExecutionResult",
    "PaperFill",
    "PaperInventory",
    "PaperInventorySettlement",
    "PaperOrderIntent",
    "PaperOrderJournal",
    "PaperOrderSnapshot",
    "PaperOrderTransition",
    "PaperReconciliationReport",
    "PassiveQueueState",
    "PolymarketFeeModel",
    "PolymarketPaperExecutionAdapter",
    "TERMINAL_ORDER_STATES",
    "apply_passive_trade_print",
    "assert_shared_venue_execution_contract",
    "binance_book_ticker_snapshot",
    "paper_intent_id",
    "simulate_aggressive_order",
]
