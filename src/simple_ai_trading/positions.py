"""Positions ledger + realized/unrealized P&L accounting for the autonomous loop.

The existing backtest and live-loop code keep the single-position contract
``max_open_positions=1`` in memory only.  Autonomous mode needs durable state
so a restart (or an operator running ``autonomous status`` from another shell)
can see exactly what is open and what has been realized.

Two JSON files live under ``data/autonomous/``:

* ``open_positions.json`` — a list of currently open positions.
* ``ledger.json`` — a list of every closed trade in chronological order.

Participating access is serialized through a recoverable paired replacement
record in ``binance_open_intents.sqlite3``. Do not edit enrolled JSON files
directly or run an older writer against this directory.

Entries are small and human-readable.  No credentials, no raw order IDs beyond
what the exchange already returned. Legacy numerical projections use floats;
optional native Spot receipts preserve exact decimal strings and are revalidated
when read. The files remain readable with ``python -m json.tool``.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import time
import uuid
from collections import Counter, defaultdict
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field, fields, replace
from hashlib import sha256
from itertools import chain
from pathlib import Path
from typing import Any, Mapping

from .assets import (
    DEFAULT_QUOTE_ASSET,
    SUPPORTED_MAJOR_QUOTE_ASSETS,
    normalize_symbol,
    symbol_base_for_supported_quote,
)
from .binance_open_intents import (
    BinanceOpenIntentJournal,
    LocalExecutionObligations,
    OpenIntentError,
)
from .position_transactions import (
    PositionRecoveryPending,
    PositionTransaction,
    position_transaction,
)
from .storage import write_json_atomic

BOT_OWNER = "simple_ai_trading"
BOT_CLIENT_ORDER_PREFIX = "sait"
_LIVE_FILLED_STATUSES = {"FILLED", "PARTIALLY_FILLED"}
_LIVE_UNSAFE_STATUSES = {
    "",
    "LOCAL",
    "PAPER",
    "PENDING_OPEN",
    "PENDING_CLOSE",
    "PENDING_CANCEL",
    "CANCELED",
    "CANCELLED",
    "REJECTED",
    "EXPIRED",
    "EXPIRED_IN_MATCH",
}
_LIVE_FUTURES_ACK_STATUSES = {"ACCEPTED", "NEW"}


@dataclass
class OpenPosition:
    """An open position on the exchange as tracked by this process."""

    id: str
    symbol: str
    market_type: str
    side: str  # "LONG" or "SHORT"
    qty: float
    entry_price: float
    leverage: float
    opened_at_ms: int
    notional: float
    strategy_profile: str = ""
    objective: str = ""
    dry_run: bool = True
    stop_loss_pct: float = 0.0
    take_profit_pct: float = 0.0
    owner: str = BOT_OWNER
    open_client_order_id: str = ""
    open_exchange_order_id: str = ""
    exchange_status: str = "local"
    paper_open_intent_id: str = ""
    entry_fees: float = 0.0
    ai_review_mode: str = ""
    ai_review_case_id: str = ""
    ai_review_status: str = ""
    spot_gross_entry_quantity: str = ""
    spot_entry_base_commission: str = ""
    spot_entry_cash_receipt: str = ""
    capital_policy_sha256: str = ""

    def unrealized_pnl(self, mark_price: float) -> float:
        if self.side == "LONG":
            return (mark_price - self.entry_price) * self.qty
        return (self.entry_price - mark_price) * self.qty

    def unrealized_pnl_pct(self, mark_price: float) -> float:
        if self.entry_price <= 0:
            return 0.0
        if self.side == "LONG":
            return (mark_price - self.entry_price) / self.entry_price
        return (self.entry_price - mark_price) / self.entry_price


@dataclass
class ClosedTrade:
    """A completed round-trip recorded in the ledger."""

    id: str
    symbol: str
    market_type: str
    side: str
    qty: float
    entry_price: float
    exit_price: float
    leverage: float
    opened_at_ms: int
    closed_at_ms: int
    realized_pnl: float
    realized_pnl_pct: float
    fees: float = 0.0
    reason: str = ""
    strategy_profile: str = ""
    objective: str = ""
    dry_run: bool = True
    owner: str = BOT_OWNER
    open_client_order_id: str = ""
    open_exchange_order_id: str = ""
    close_client_order_id: str = ""
    close_exchange_order_id: str = ""
    exchange_status: str = "local"
    paper_open_intent_id: str = ""
    paper_close_intent_id: str = ""
    paper_recovery_sha256: str = ""
    ai_review_mode: str = ""
    ai_review_case_id: str = ""
    ai_review_status: str = ""
    spot_gross_entry_quantity: str = ""
    spot_entry_base_commission: str = ""
    spot_entry_cash_receipt: str = ""
    spot_close_cash_receipt: str = ""

    def ledger_payload(self) -> dict[str, Any]:
        """Retain the original on-disk shape for closes without a recovery receipt."""
        row = asdict(self)
        if self.paper_recovery_sha256 == "":
            del row["paper_recovery_sha256"]
        return row


_OPEN_REQUIRED_FIELDS = frozenset(
    {
        "id",
        "symbol",
        "market_type",
        "side",
        "qty",
        "entry_price",
        "leverage",
        "opened_at_ms",
        "notional",
    }
)
_CLOSED_REQUIRED_FIELDS = frozenset(
    {
        "id",
        "symbol",
        "market_type",
        "side",
        "qty",
        "entry_price",
        "exit_price",
        "leverage",
        "opened_at_ms",
        "closed_at_ms",
        "realized_pnl",
        "realized_pnl_pct",
    }
)
_OPEN_KNOWN_FIELDS = frozenset(item.name for item in fields(OpenPosition))
_CLOSED_KNOWN_FIELDS = frozenset(item.name for item in fields(ClosedTrade))
_OPEN_REQUIRED_TEXT_FIELDS = frozenset({"id", "symbol", "market_type", "side"})
_OPEN_OPTIONAL_TEXT_FIELDS = frozenset(
    {
        "strategy_profile",
        "objective",
        "owner",
        "open_client_order_id",
        "open_exchange_order_id",
        "exchange_status",
        "paper_open_intent_id",
        "ai_review_mode",
        "ai_review_case_id",
        "ai_review_status",
        "spot_gross_entry_quantity",
        "spot_entry_base_commission",
        "spot_entry_cash_receipt",
        "capital_policy_sha256",
    }
)
_OPEN_REQUIRED_FINITE_FIELDS = frozenset({"qty", "entry_price", "leverage", "notional"})
_OPEN_OPTIONAL_FINITE_FIELDS = frozenset(
    {"stop_loss_pct", "take_profit_pct", "entry_fees"}
)
_OPEN_POSITIVE_FIELDS = frozenset({"qty", "entry_price", "leverage", "notional"})
_OPEN_NONNEGATIVE_FIELDS = frozenset({"entry_fees"})
_OPEN_MARKET_TYPES = frozenset({"spot", "futures"})
_OPEN_SIDES = frozenset({"LONG", "SHORT"})


def _finite_ledger_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _valid_open_ledger_values(entry: Mapping[str, Any]) -> bool:
    return (
        entry.keys() <= _OPEN_KNOWN_FIELDS
        and isinstance(entry["symbol"], str)
        and isinstance(entry["side"], str)
        and isinstance(entry.get("dry_run", True), bool)
        and all(
            _finite_ledger_number(entry[name]) is not None
            for name in _OPEN_REQUIRED_FINITE_FIELDS
        )
    )


def _valid_closed_ledger_values(entry: Mapping[str, Any]) -> bool:
    paper_recovery = entry.get("paper_recovery_sha256", "")
    return (
        entry.keys() <= _CLOSED_KNOWN_FIELDS
        and isinstance(entry["symbol"], str)
        and type(entry["closed_at_ms"]) is int
        and entry["closed_at_ms"] >= 0
        and _finite_ledger_number(entry["realized_pnl"]) is not None
        and _finite_ledger_number(entry.get("fees", 0.0)) is not None
        and (
            paper_recovery == ""
            or (
                isinstance(paper_recovery, str)
                and entry.get("dry_run") is True
                and bool(entry.get("paper_open_intent_id"))
                and bool(entry.get("paper_close_intent_id"))
                and re.fullmatch(r"[a-f0-9]{64}", paper_recovery) is not None
            )
        )
    )


@dataclass
class LedgerStats:
    """Aggregate statistics across closed trades + open unrealized exposure."""

    closed_trades: int
    wins: int
    losses: int
    realized_pnl: float
    realized_pnl_pct: float
    win_rate: float
    total_fees: float
    largest_win: float
    largest_loss: float
    open_positions: int
    unrealized_pnl: float
    unrealized_pnl_pct: float
    starting_reference_cash: float

    def asdict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LearningFeedbackReport:
    """Bounded post-trade feedback for safe retraining and review loops."""

    generated_at_ms: int
    lookback_trades: int
    closed_trades: int
    wins: int
    losses: int
    net_realized_pnl: float
    win_rate: float
    max_consecutive_losses: int
    worst_trade_pnl: float
    recurring_loss_reasons: dict[str, int]
    loss_by_symbol: dict[str, int]
    loss_by_side: dict[str, int]
    recommendations: tuple[str, ...]
    promotion_safe: bool
    notes: tuple[str, ...] = ()
    quote_asset: str | None = None
    source_ledger_sha256: str | None = None

    def asdict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("quote_asset", "source_ledger_sha256"):
            if payload[key] is None:
                del payload[key]
        return payload


def _unique_ledger_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Do not resolve ambiguous persisted keys by silently taking the last value."""
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate position ledger field")
        result[name] = value
    return result


def _reject_ledger_constant(value: str) -> None:
    raise ValueError("nonfinite position ledger value")


@dataclass(frozen=True)
class LocalPositionStatus:
    position_count: int
    ledger: str
    reconciliation: str
    obligations: LocalExecutionObligations | None


@dataclass
class PositionsStore:
    """Durable storage for open positions + closed trades ledger."""

    root: Path = field(default_factory=lambda: Path("data/autonomous"))

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    @property
    def open_path(self) -> Path:
        return self.root / "open_positions.json"

    @property
    def ledger_path(self) -> Path:
        return self.root / "ledger.json"

    @property
    def opening_intents(self) -> BinanceOpenIntentJournal:
        return BinanceOpenIntentJournal(self.root / "binance_open_intents.sqlite3")

    # ---- low-level I/O ------------------------------------------------------

    @staticmethod
    def _decode(body: bytes | None, *, strict: bool = False) -> list[dict[str, Any]]:
        if body is None:
            return []
        try:
            payload = json.loads(
                body.decode("utf-8"),
                **(
                    {
                        "object_pairs_hook": _unique_ledger_fields,
                        "parse_constant": _reject_ledger_constant,
                    }
                    if strict
                    else {}
                ),
            )
            if strict:
                # JSON exponent overflow (e.g. 1e999) does not use parse_constant.
                json.dumps(payload, allow_nan=False)
        except (ValueError, OSError) as failure:
            if strict:
                raise ValueError(
                    "position ledger is unreadable; refusing mutation"
                ) from None
            if not isinstance(failure, (json.JSONDecodeError, OSError)):
                raise
            return []
        if (
            not isinstance(payload, list)
            or strict
            and any(not isinstance(entry, dict) for entry in payload)
        ):
            if strict:
                raise ValueError("position ledger shape is invalid; refusing mutation")
            return []
        return [entry for entry in payload if isinstance(entry, dict)]

    def _load(
        self, path: Path, *, strict: bool = False, recover_prepared: bool = True
    ) -> list[dict[str, Any]]:
        with position_transaction(
            self.opening_intents, recover_prepared=recover_prepared
        ) as transaction:
            return self._decode(transaction.read(path), strict=strict)

    @staticmethod
    def _encode(payload: list[dict[str, Any]]) -> bytes:
        return (
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")

    # ---- public API ---------------------------------------------------------

    def load_open(
        self, *, strict: bool = False, recover_prepared: bool = True
    ) -> list[OpenPosition]:
        """Read positions from the profile's fenced open projection.

        Args:
            strict: Require every stored open record to satisfy the position schema.
            recover_prepared: Allow recovery to publish a committed position
                pair. Operator inspections supply False.

        Returns:
            The decoded open positions for one verified storage generation.

        Raises:
            PositionRecoveryPending: A committed pair awaits publication and
                recovery is disabled.
            ValueError: The transaction or strict projection validation failed.
        """
        entries = self._load(
            self.open_path, strict=strict, recover_prepared=recover_prepared
        )
        return self._open_entries(entries, strict=strict)

    def inspect_open_ledger(self) -> tuple[int, bool]:
        """Return the record count and presence from one read-only observation."""
        with position_transaction(
            self.opening_intents, recover_prepared=False
        ) as transaction:
            return self._inspect_open_projection(transaction)

    def _inspect_open_projection(
        self, transaction: PositionTransaction
    ) -> tuple[int, bool]:
        body = transaction.read(self.open_path)
        positions, errors = self._validated_open_bytes(body)
        if errors:
            raise ValueError("open position ledger failed validation")
        return len(positions), body is not None

    def inspect_local_status(self) -> LocalPositionStatus:
        """Observe ledger and pending intent counts together without publishing redo."""
        journal = self.opening_intents
        counts = None

        def observe_obligations(connection: sqlite3.Connection) -> None:
            nonlocal counts
            try:
                counts = journal._local_obligations(connection)
            except (OpenIntentError, sqlite3.Error):
                counts = None

        position_count, present = 0, False
        try:
            with position_transaction(
                journal, recover_prepared=False, before_recovery=observe_obligations
            ) as transaction:
                position_count, present = self._inspect_open_projection(transaction)
        except PositionRecoveryPending:
            ledger = "unavailable"
        except (OSError, ValueError):
            ledger = "invalid"
        else:
            if not present and counts is not None and counts.recorded_openings:
                ledger = "unavailable"
            else:
                ledger = "tracked" if position_count else "clear"

        reconciliation = "unavailable"
        if counts is not None:
            pending = [
                state
                for state, count in (
                    ("pending_open", counts.pending_openings),
                    ("pending_close", counts.pending_closes),
                    ("pending_roundtrip", counts.pending_roundtrips),
                )
                if count
            ]
            if len(pending) > 1:
                reconciliation = "pending_multiple"
            elif pending:
                reconciliation = pending[0]
            elif ledger in {"tracked", "clear"}:
                reconciliation = "none"
        return LocalPositionStatus(position_count, ledger, reconciliation, counts)

    def _open_entries(
        self, entries: list[dict[str, Any]], *, strict: bool
    ) -> list[OpenPosition]:
        if strict:
            if any(not self._valid_open_entry(entry) for entry in entries):
                raise ValueError("open ledger has incomplete rows; refusing mutation")
            identities = [entry["id"] for entry in entries]
            if any(
                not isinstance(value, str) or not value.strip() for value in identities
            ):
                raise ValueError("open ledger identity is invalid; refusing mutation")
            if len(set(identities)) != len(identities):
                raise ValueError("open ledger identity is ambiguous; refusing mutation")
            if any(not _valid_open_ledger_values(entry) for entry in entries):
                raise ValueError("open ledger contains invalid record values")
            return [OpenPosition(**entry) for entry in entries]
        return [
            OpenPosition(**entry) for entry in entries if self._valid_open_entry(entry)
        ]

    def load_ledger(self, *, strict: bool = False) -> list[ClosedTrade]:
        """Read closed trades from the profile's fenced projection.

        Args:
            strict: Require every stored row to satisfy the closed-trade schema.

        Returns:
            Closed trades from one generation, after replaying a committed
            replacement when required.

        Raises:
            ValueError: Paired storage or strict projection validation failed.
        """
        entries = self._load(self.ledger_path, strict=strict)
        return self._closed_entries(entries, strict=strict)

    def load_snapshot(
        self, *, strict: bool = False
    ) -> tuple[list[OpenPosition], list[ClosedTrade]]:
        """Read open and closed state from the same fenced generation.

        Args:
            strict: Require compatible record shapes and values in both projections.

        Returns:
            Open positions and closed trades from the verified paired snapshot.
            The writer may finish a previously committed replacement on entry.

        Raises:
            ValueError: The pair cannot be read, recovered or validated.
        """
        with position_transaction(self.opening_intents) as transaction:
            return self.snapshot_from_transaction(transaction, strict=strict)

    def load_reporting_snapshot(self) -> tuple[list[OpenPosition], list[ClosedTrade]]:
        """Read a portfolio report without publishing a pending replacement.

        Returns:
            Open positions and closed trades from the same verified pair.

        Raises:
            PositionRecoveryPending: A committed pair awaits publication.
            ValueError: An enrolled projection is missing, invalid or incomplete
                for previously saved learning evidence.
        """
        with position_transaction(
            self.opening_intents, recover_prepared=False
        ) as transaction:
            if transaction.read(self.ledger_path) is None:
                _saved_learning_feedback(self.learning_feedback_path, has_ledger=False)
            return self.snapshot_from_transaction(transaction)

    def load_snapshot_with_learning(
        self,
    ) -> tuple[tuple[list[OpenPosition], list[ClosedTrade]], LearningFeedbackReport]:
        """Read portfolio rows and learning evidence without publishing a pending pair.

        Returns:
            The verified open and closed projections with learning feedback
            evaluated against the same closed trades. Derived feedback can be
            saved only while the inspected journal generation is reserved.

        Raises:
            PositionRecoveryPending: A committed pair awaits publication.
            ValueError: The ledger or retained learning evidence is invalid.
        """
        with position_transaction(
            self.opening_intents, recover_prepared=False, reserve_writer=True
        ) as transaction:
            snapshot = self.snapshot_from_transaction(transaction)
            feedback = _load_learning_feedback_snapshot(
                self, transaction.read(self.ledger_path), trades=snapshot[1]
            )
            return snapshot, feedback

    def snapshot_from_transaction(
        self, transaction: PositionTransaction, *, strict: bool = True
    ) -> tuple[list[OpenPosition], list[ClosedTrade]]:
        """Decode the caller's already fenced position pair.

        Args:
            transaction: Existing position transaction belonging to this profile.
            strict: Require compatible record shapes and values in both files.

        Returns:
            The open positions and closed trades from the caller's snapshot.

        Raises:
            ValueError: The transaction belongs to another profile or the pair
                fails decoding or strict validation.
        """
        if (
            not isinstance(transaction, PositionTransaction)
            or transaction.root.resolve() != self.root.resolve()
        ):
            raise ValueError("position snapshot transaction belongs to another store")
        return (
            self._open_entries(
                self._decode(transaction.read(self.open_path), strict=strict),
                strict=strict,
            ),
            self._closed_entries(
                self._decode(transaction.read(self.ledger_path), strict=strict),
                strict=strict,
            ),
        )

    def _closed_entries(
        self, entries: list[dict[str, Any]], *, strict: bool
    ) -> list[ClosedTrade]:
        if strict:
            if any(not self._valid_closed_entry(entry) for entry in entries):
                raise ValueError("closed ledger has incomplete rows; refusing mutation")
            if any(not _valid_closed_ledger_values(entry) for entry in entries):
                raise ValueError("closed ledger contains invalid record values")
            return [ClosedTrade(**entry) for entry in entries]
        return [
            ClosedTrade(**entry) for entry in entries if self._valid_closed_entry(entry)
        ]

    def record_open(
        self, position: OpenPosition, *, create: bool = True
    ) -> OpenPosition:
        """Record inventory or replace the local record with the same position ID.

        Args:
            position: Position to publish in the open projection.
            create: Allow initialization of the paired writer if needed.

        Returns:
            The position as written to the open projection.

        Raises:
            ValueError: The position, paired storage or native entry facts are invalid.
        """
        return self._record_open(position, create=create, verify_new_spot=False)

    def record_acknowledged_open(self, position: OpenPosition) -> OpenPosition:
        """Publish a native acknowledgement into an already enrolled store.

        Args:
            position: Confirmed position carrying native opening evidence.

        Returns:
            The recorded position after the paired projection is published.

        Raises:
            ValueError: The position, original storage or Spot entry identities
                cannot be verified.
        """
        return self._record_open(position, create=False, verify_new_spot=True)

    def _record_open(
        self, position: OpenPosition, *, create: bool, verify_new_spot: bool
    ) -> OpenPosition:
        from .binance_spot_cash import (
            validate_spot_cash_record,
            verify_spot_open_identities,
        )
        from .binance_spot_receipts import native_spot_entry_net

        row = asdict(position)
        if not isinstance(position.id, str) or not position.id.strip():
            raise ValueError("open ledger identity is invalid; refusing mutation")
        if not _valid_open_ledger_values(row):
            raise ValueError("open ledger contains invalid record values")
        native_spot_entry_net(position)
        validate_spot_cash_record(position)
        with position_transaction(
            self.opening_intents, write=True, create=create
        ) as transaction:
            closed = self._closed_entries(
                self._decode(transaction.read(self.ledger_path), strict=True),
                strict=True,
            )
            existing = self._open_entries(
                self._decode(transaction.read(self.open_path), strict=True), strict=True
            )
            if verify_new_spot and position.market_type == "spot":
                verify_spot_open_identities(
                    chain(existing, closed), position, transaction=transaction
                )
            rows = [asdict(item) for item in existing if item.id != position.id]
            rows.append(row)
            transaction.replace({self.open_path.name: self._encode(rows)})
        return position

    def record_close(self, trade: ClosedTrade) -> ClosedTrade:
        """Append a complete close and remove the corresponding open position.

        Args:
            trade: Closed trade with any required native or paper intent evidence.

        Returns:
            The trade as written. Learning feedback is refreshed after publication.

        Raises:
            ValueError: The trade, execution identities or paired storage are invalid.
        """
        self._record_close_pair(trade)
        _refresh_learning_after_close(self)
        return trade

    def _record_close_pair(
        self,
        trade: ClosedTrade,
        *,
        remaining: OpenPosition | None = None,
        expected: OpenPosition | None = None,
        create: bool = True,
        expected_snapshot_sha256: str | None = None,
        observed_spot_trades: frozenset[str] = frozenset(),
    ) -> None:
        from .binance_spot_cash import (
            spot_trade_facts,
            validate_spot_cash_record,
            verify_spot_close_identities,
        )
        from .binance_spot_receipts import native_spot_entry_net

        row = trade.ledger_payload()
        if not _valid_closed_ledger_values(row):
            raise ValueError("closed ledger contains invalid record values")
        if trade.paper_close_intent_id and (
            trade.dry_run is not True or not trade.paper_open_intent_id
        ):
            raise ValueError("paper close intent is invalid")
        remainder = None if remaining is None else asdict(remaining)
        if remainder is not None and not _valid_open_ledger_values(remainder):
            raise ValueError("open ledger contains invalid record values")
        native_spot_entry_net(trade)
        validate_spot_cash_record(trade)
        if remaining is not None:
            native_spot_entry_net(remaining)
            validate_spot_cash_record(remaining)
        with position_transaction(
            self.opening_intents,
            write=True,
            create=create,
            recover_prepared=expected_snapshot_sha256 is None,
        ) as transaction:
            if expected_snapshot_sha256 is not None:
                if transaction.snapshot_sha256 != expected_snapshot_sha256:
                    raise ValueError(
                        "paper recovery position pair changed before application"
                    )
                if (
                    transaction.connection is None
                    or self.opening_intents._entry_block_reason(
                        transaction.connection, positions_present=True
                    )
                ):
                    raise ValueError(
                        "Signed execution obligations prevent paper close application."
                    )
            existing = self._closed_entries(
                self._decode(transaction.read(self.ledger_path), strict=True),
                strict=True,
            )
            opens = self._open_entries(
                self._decode(transaction.read(self.open_path), strict=True), strict=True
            )
            if expected is not None and [p for p in opens if p.id == expected.id] != [
                expected
            ]:
                raise ValueError("close position changed before recording")
            if trade.paper_close_intent_id and any(
                item.paper_close_intent_id == trade.paper_close_intent_id
                for item in existing
            ):
                raise ValueError("paper close intent is already recorded")
            if (
                trade.dry_run is False
                and trade.market_type == "spot"
                and trade.close_exchange_order_id
            ):
                verify_spot_close_identities(
                    chain(opens, existing),
                    transaction=transaction,
                    symbol=trade.symbol,
                    order_id=trade.close_exchange_order_id,
                    trade_ids=observed_spot_trades.union(
                        spot_trade_facts(trade.spot_close_cash_receipt)
                    ),
                )
            open_rows = [asdict(item) for item in opens if item.id != trade.id]
            if remainder is not None:
                open_rows.append(remainder)
            closed_rows = [item.ledger_payload() for item in existing]
            closed_rows.append(row)
            transaction.replace(
                {
                    self.ledger_path.name: self._encode(closed_rows),
                    self.open_path.name: self._encode(open_rows),
                }
            )

    @staticmethod
    def close_result_remainder(
        position: OpenPosition, trade: ClosedTrade
    ) -> OpenPosition | None:
        """Project a close's remaining position using the lot's original basis.

        Args:
            position: Open lot immediately before the fill.
            trade: Matching closed portion with its executed quantity.

        Returns:
            A copy with the remaining quantity, notional and entry fees,
            or None when execution fully consumes the lot.

        Raises:
            ValueError: The fill identity or quantity conflicts with the lot, or a
                signed residual cannot be represented exactly in the ledger.
        """

        from fractions import Fraction

        from .binance_spot_receipts import native_spot_entry_net

        if not isinstance(position.dry_run, bool):
            raise ValueError("open ledger contains invalid record values")
        if not isinstance(trade.dry_run, bool):
            raise ValueError("closed ledger contains invalid record values")
        if (
            trade.id != position.id
            or trade.symbol != position.symbol
            or trade.market_type != position.market_type
            or trade.side != position.side
            or (
                trade.dry_run != position.dry_run
                and (
                    position.open_exchange_order_id
                    or position.paper_open_intent_id
                    or trade.close_client_order_id
                    or trade.close_exchange_order_id
                    or trade.paper_close_intent_id
                )
            )
        ):
            raise ValueError("close fill does not match the selected position")
        if position.dry_run and (
            position.paper_open_intent_id != trade.paper_open_intent_id
            or (position.paper_open_intent_id and not trade.paper_close_intent_id)
        ):
            raise ValueError(
                "paper close opening intent differs or close intent is missing"
            )
        native_net = native_spot_entry_net(position)
        if native_net is not None:
            native_spot_entry_net(trade)
            if (
                trade.spot_gross_entry_quantity != position.spot_gross_entry_quantity
                or trade.spot_entry_base_commission
                != position.spot_entry_base_commission
                or trade.spot_entry_cash_receipt != position.spot_entry_cash_receipt
            ):
                raise ValueError(
                    "native close lost its original entry quantity evidence"
                )
        native_quantity = native_net is not None or position.dry_run is False
        open_qty = _finite_ledger_number(position.qty)
        close_qty = _finite_ledger_number(trade.qty)
        if open_qty is None or close_qty is None or min(open_qty, close_qty) <= 0:
            mode = "signed" if native_quantity else "paper"
            raise ValueError(f"{mode} close quantities must be finite and positive")
        if native_quantity:
            # Subtract the complete decimal projections, independent of the
            # caller's decimal context. A positive residual is never flatness.
            native_remainder = Fraction(str(position.qty)) - Fraction(str(trade.qty))
            if native_remainder < 0:
                raise ValueError("native close exceeds remaining owned inventory")
            if native_remainder == 0:
                return None
            remaining_qty = float(native_remainder)
            if Fraction(str(remaining_qty)) != native_remainder:
                raise ValueError("signed close remainder cannot be represented exactly")
        else:
            tolerance = max(1e-12, open_qty * 1e-8)
            if close_qty - open_qty > tolerance:
                raise ValueError("paper close exceeds remaining inventory")
            if close_qty >= open_qty - tolerance:
                return None
            remaining_qty = open_qty - close_qty

        return replace(
            position,
            qty=remaining_qty,
            notional=max(0.0, remaining_qty * float(position.entry_price)),
            exchange_status="PARTIALLY_FILLED",
            entry_fees=max(
                0.0,
                float(position.entry_fees) * (remaining_qty / max(open_qty, 1e-18)),
            ),
        )

    def record_close_result(
        self,
        position: OpenPosition,
        trade: ClosedTrade,
        *,
        create: bool = True,
        expected_snapshot_sha256: str | None = None,
        observed_spot_trades: frozenset[str] = frozenset(),
        publication_guard: AbstractContextManager[None] | None = None,
    ) -> ClosedTrade:
        """Record a close fill and any remaining lot in one paired replacement.

        Args:
            position: Exact open lot from which this fill reduces quantity.
            trade: Closed projection for the recorded fill.
            create: Allow creation of an absent paired writer. Signed
                dispatch supplies False to require original enrollment.
            expected_snapshot_sha256: Optional reviewed position pair
                digest for an explicit paper recovery. The writer compares
                it before publishing the replacement.
            observed_spot_trades: Exact Spot trade identities observed
                by the caller when verifying native fill ownership.
            publication_guard: Optional caller control interlock to hold for
                the paired ledger replacement.

        Returns:
            The close as written. Derived learning evidence is refreshed
            after paired publication.

        Raises:
            ValueError: The lot, ownership, quantities, reviewed snapshot
                or paired storage cannot be verified.
            OSError: The caller's publication interlock is unavailable.
        """
        remaining = self.close_result_remainder(position, trade)
        with publication_guard if publication_guard is not None else nullcontext():
            self._record_close_pair(
                trade,
                remaining=remaining,
                expected=position,
                create=create,
                expected_snapshot_sha256=expected_snapshot_sha256,
                observed_spot_trades=observed_spot_trades,
            )
        _refresh_learning_after_close(self)
        return trade

    def remove_open(self, position_id: str) -> bool:
        with position_transaction(self.opening_intents, write=True) as transaction:
            self._closed_entries(
                self._decode(transaction.read(self.ledger_path), strict=True),
                strict=True,
            )
            opens = self._open_entries(
                self._decode(transaction.read(self.open_path), strict=True), strict=True
            )
            filtered = [p for p in opens if p.id != position_id]
            if len(filtered) == len(opens):
                return False
            transaction.replace(
                {self.open_path.name: self._encode([asdict(p) for p in filtered])}
            )
            return True

    def find_open(self, position_id: str) -> OpenPosition | None:
        for position in self.load_open():
            if position.id == position_id:
                return position
        return None

    def open_integrity_errors(self) -> tuple[str, ...]:
        """Return lossless validation errors for the durable open-position ledger."""
        _, errors = self.load_validated_open()
        return errors

    def validated_open_from_transaction(
        self, transaction: PositionTransaction
    ) -> tuple[list[OpenPosition], tuple[str, ...]]:
        """Validate already fenced open bytes and retain exact schema errors."""
        return self._validated_open_bytes(transaction.read(self.open_path))

    def load_validated_open(
        self, *, verify_closed: bool = False
    ) -> tuple[list[OpenPosition], tuple[str, ...]]:
        """Read open positions and integrity issues from a fenced projection."""
        try:
            with position_transaction(self.opening_intents) as transaction:
                positions, errors = self.validated_open_from_transaction(transaction)
                if verify_closed and not errors:
                    try:
                        self._closed_entries(
                            self._decode(
                                transaction.read(self.ledger_path), strict=True
                            ),
                            strict=True,
                        )
                    except ValueError:
                        errors = ("closed_ledger_unavailable",)
                return positions, errors
        except (ValueError, OSError):
            return [], ("position_transaction_unresolved",)

    # ---- validation helpers -------------------------------------------------

    @staticmethod
    def _valid_open_entry(entry: dict[str, Any]) -> bool:
        if not _OPEN_REQUIRED_FIELDS.issubset(entry.keys()):
            return False
        return PositionsStore._valid_native_entry(entry, OpenPosition)

    @staticmethod
    def _valid_closed_entry(entry: dict[str, Any]) -> bool:
        if not _CLOSED_REQUIRED_FIELDS.issubset(entry.keys()):
            return False
        return PositionsStore._valid_native_entry(entry, ClosedTrade)

    @staticmethod
    def _valid_native_entry(entry: dict[str, Any], record_type: type) -> bool:
        if not any(
            entry.get(key, "") != ""
            for key in (
                "spot_gross_entry_quantity",
                "spot_entry_base_commission",
                "spot_entry_cash_receipt",
                "spot_close_cash_receipt",
            )
        ):
            return True
        from .binance_spot_cash import validate_spot_cash_record
        from .binance_spot_receipts import native_spot_entry_net

        try:
            record = record_type(**entry)
            native_spot_entry_net(record)
            validate_spot_cash_record(record)
        except (TypeError, ValueError):
            return False
        return True

    @classmethod
    def _validated_open_bytes(
        cls, body: bytes | None
    ) -> tuple[list[OpenPosition], tuple[str, ...]]:
        if body is None:
            return [], ()
        try:
            payload = json.loads(
                body.decode("utf-8"), object_pairs_hook=_unique_ledger_fields
            )
        except json.JSONDecodeError as exc:
            return [], (
                f"open_positions_json_invalid:line={exc.lineno}:column={exc.colno}",
            )
        except (ValueError, RecursionError):
            return [], ("open_positions_json_invalid_or_ambiguous",)
        if not isinstance(payload, list):
            return [], ("open_positions_payload_not_list",)

        errors: list[str] = []
        identities: set[str] = set()
        for index, entry in enumerate(payload):
            if not isinstance(entry, dict):
                errors.append(f"open_positions_entry_{index}_not_object")
                continue
            errors.extend(cls._open_entry_integrity_errors(index, entry))
            identity = entry.get("id")
            if isinstance(identity, str) and identity.strip():
                if identity in identities:
                    errors.append(f"open_positions_entry_{index}_duplicate_position_id")
                identities.add(identity)
        if errors:
            return [], tuple(errors)
        return [OpenPosition(**entry) for entry in payload], ()

    @staticmethod
    def _open_entry_integrity_errors(index: int, entry: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        keys = set(entry)
        missing = sorted(_OPEN_REQUIRED_FIELDS - keys)
        if missing:
            errors.append(
                f"open_positions_entry_{index}_missing_fields={','.join(missing)}"
            )
        unknown = keys - _OPEN_KNOWN_FIELDS
        if unknown:
            labels = sorted(
                key
                for key in unknown
                if len(key) <= 64 and key.isascii() and key.isidentifier()
            )[:8]
            detail = ",".join(labels) if labels else "unavailable"
            omitted = len(unknown) - len(labels)
            if omitted:
                detail += f" (+{omitted} omitted)"
            errors.append(f"open_positions_entry_{index}_unknown_fields={detail}")

        for name in sorted(_OPEN_REQUIRED_TEXT_FIELDS):
            if name not in entry:
                continue
            value = entry.get(name)
            if not isinstance(value, str):
                errors.append(f"open_positions_entry_{index}_non_string_field={name}")
                continue
            if not value.strip():
                errors.append(f"open_positions_entry_{index}_empty_text_field={name}")
        for name in sorted(_OPEN_OPTIONAL_TEXT_FIELDS):
            if name in entry and not isinstance(entry.get(name), str):
                errors.append(f"open_positions_entry_{index}_non_string_field={name}")

        market_type = entry.get("market_type")
        if "market_type" in entry and (
            not isinstance(market_type, str)
            or market_type.lower() not in _OPEN_MARKET_TYPES
        ):
            errors.append(f"open_positions_entry_{index}_invalid_market_type")
        side = entry.get("side")
        if "side" in entry and (
            not isinstance(side, str) or side.upper() not in _OPEN_SIDES
        ):
            errors.append(f"open_positions_entry_{index}_invalid_side")

        for name in sorted(_OPEN_REQUIRED_FINITE_FIELDS | _OPEN_OPTIONAL_FINITE_FIELDS):
            if name not in entry:
                continue
            number = _finite_ledger_number(entry.get(name))
            if number is None:
                errors.append(f"open_positions_entry_{index}_non_finite_number={name}")
                continue
            if name in _OPEN_POSITIVE_FIELDS and number <= 0.0:
                errors.append(
                    f"open_positions_entry_{index}_non_positive_number={name}"
                )
            if name in _OPEN_NONNEGATIVE_FIELDS and number < 0.0:
                errors.append(f"open_positions_entry_{index}_negative_number={name}")

        opened_at_ms = entry.get("opened_at_ms")
        if "opened_at_ms" in entry and (
            isinstance(opened_at_ms, bool)
            or not isinstance(opened_at_ms, int)
            or opened_at_ms < 0
        ):
            errors.append(f"open_positions_entry_{index}_invalid_opened_at_ms")
        if "dry_run" in entry and not isinstance(entry.get("dry_run"), bool):
            errors.append(f"open_positions_entry_{index}_non_boolean_field=dry_run")
        if not errors:
            try:
                from .binance_spot_cash import validate_spot_cash_record
                from .binance_spot_receipts import native_spot_entry_net

                position = OpenPosition(**entry)
                native_spot_entry_net(position)
                validate_spot_cash_record(position)
            except (TypeError, ValueError) as exc:
                errors.append(
                    f"open_positions_entry_{index}_constructor_failed:{exc.__class__.__name__}"
                )
        return errors

    @property
    def learning_feedback_path(self) -> Path:
        return self.root / "learning_feedback.json"


def new_position_id() -> str:
    """Generate a short, collision-resistant identifier for a position."""

    return uuid.uuid4().hex[:12]


def bot_client_order_id(
    position_id: str,
    action: str,
    *,
    attempt: int = 1,
) -> str:
    """Return a Binance-safe bot-owned client order id.

    Binance accepts a client order id on spot and USD-M futures orders.  The
    short deterministic id lets recovery code query an ambiguous order after a
    network failure without ever using a broad account-wide close.
    """

    attempt_number = int(attempt)
    if attempt_number < 1 or attempt_number > 999_999:
        raise ValueError("client order attempt must lie in [1, 999999]")
    clean_id = (
        "".join(ch for ch in str(position_id) if ch.isalnum())[:18] or new_position_id()
    )
    clean_action = "o" if str(action).lower().startswith("open") else "c"
    suffix = "" if attempt_number == 1 else f"-{attempt_number}"
    prefix = f"{BOT_CLIENT_ORDER_PREFIX}-{clean_action}-{clean_id}"
    return f"{prefix[: 36 - len(suffix)]}{suffix}"


def _normalized_exchange_status(status: object) -> str:
    return str(status or "").strip().upper().replace("-", "_").replace(" ", "_")


def bot_ownership_rejection_reason(position: OpenPosition) -> str | None:
    """Return why a position lacks enough proof for bot-managed live closing."""

    if position.dry_run:
        return None
    if str(position.owner or "") != BOT_OWNER:
        return "owner-unverified"
    client_id = str(position.open_client_order_id or "")
    if not client_id.startswith(f"{BOT_CLIENT_ORDER_PREFIX}-o-"):
        return "open-client-order-unverified"

    status = _normalized_exchange_status(position.exchange_status)
    if status in _LIVE_FILLED_STATUSES:
        return None
    if status in _LIVE_UNSAFE_STATUSES:
        from .binance_spot_cash import entry_cash_receipt
        from .binance_spot_receipts import SPOT_TERMINAL_PARTIAL_STATUSES

        if position.market_type == "spot" and status in SPOT_TERMINAL_PARTIAL_STATUSES:
            try:
                evidence = entry_cash_receipt(position)
            except OpenIntentError:
                return "exchange-fill-unverified"
            if evidence is not None and evidence.status == status:
                return None
        return "exchange-fill-unverified"

    exchange_order_id = str(position.open_exchange_order_id or "").strip()
    market_type = str(position.market_type or "").strip().lower()
    if (
        market_type == "futures"
        and exchange_order_id
        and status in _LIVE_FUTURES_ACK_STATUSES
    ):
        return None
    return f"exchange-status-unverified:{status.lower() or 'missing'}"


def is_bot_owned_position(position: OpenPosition) -> bool:
    """Return whether a live position has enough proof to be exchange-closed."""

    return bot_ownership_rejection_reason(position) is None


def now_ms(clock=time.time) -> int:
    """Current wall clock in milliseconds (injected for deterministic tests)."""

    return int(clock() * 1000)


def unrealized_pnl_usd(position: OpenPosition, mark_price: float) -> float:
    """Return the USD-denominated unrealized P&L for ``position`` at ``mark_price``."""

    return position.unrealized_pnl(mark_price)


def unrealized_pnl_pct(position: OpenPosition, mark_price: float) -> float:
    """Return the unrealized P&L as a fraction of entry notional."""

    return position.unrealized_pnl_pct(mark_price)


def compute_stats(
    store: PositionsStore,
    *,
    mark_price: float | None,
    starting_reference_cash: float = 1000.0,
    include_native_entry_costs: bool = False,
) -> LedgerStats:
    """Compute realized and unrealized statistics from one fenced position pair.

    Args:
        store: Original profile containing the position and closed ledgers.
        mark_price: Compatible quote price for open inventory, or None to
            report zero unrealized PnL pending a mark.
        starting_reference_cash: Cash denominator for realized return. A
            nonpositive value produces zero realized percentage.
        include_native_entry_costs: Use verified Spot entry cash and commissions
            when valuing remaining native inventory.

    Returns:
        Trade counts, closed cash totals and the requested inventory valuation.

    Raises:
        ValueError: Paired storage or the requested native cash valuation is invalid.
    """

    return compute_snapshot_stats(
        store.load_snapshot(),
        mark_price=mark_price,
        starting_reference_cash=starting_reference_cash,
        include_native_entry_costs=include_native_entry_costs,
    )


def compute_snapshot_stats(
    snapshot: tuple[list[OpenPosition], list[ClosedTrade]],
    *,
    mark_price: float | None,
    starting_reference_cash: float = 1000.0,
    include_native_entry_costs: bool = False,
) -> LedgerStats:
    """Value one already decoded position pair.

    Args:
        snapshot: Open positions and closed trades from one storage generation.
        mark_price: Price in the instrument and quote unit of the open positions,
            or None to leave the unrealized totals at zero.
        starting_reference_cash: Cash denominator for realized return. A
            nonpositive value produces zero realized percentage.
        include_native_entry_costs: Value available Spot cash receipts with their
            recorded entry commissions.

    Returns:
        Realized trading statistics and unrealized PnL at the supplied mark.

    Raises:
        ValueError: A required native cash receipt, fee asset or mark is invalid.
    """
    opens, closed = snapshot
    wins = sum(1 for t in closed if t.realized_pnl > 0)
    losses = sum(1 for t in closed if t.realized_pnl < 0)
    realized = sum(t.realized_pnl for t in closed)
    total_fees = sum(t.fees for t in closed)
    largest_win = max(
        (t.realized_pnl for t in closed if t.realized_pnl > 0), default=0.0
    )
    largest_loss = min(
        (t.realized_pnl for t in closed if t.realized_pnl < 0), default=0.0
    )
    unrealized = 0.0
    unrealized_pct = 0.0
    if mark_price is not None and opens:
        from .binance_spot_cash import native_spot_cash_mark

        entry_notional = 0.0
        for position in opens:
            cash_mark = (
                native_spot_cash_mark(position, mark_price)
                if include_native_entry_costs
                else None
            )
            if cash_mark is None:
                unrealized += position.unrealized_pnl(float(mark_price))
                entry_notional += abs(position.entry_price * position.qty)
            else:
                unrealized += float(cash_mark.pnl)
                entry_notional += float(cash_mark.entry_cost)
        if entry_notional > 0:
            unrealized_pct = unrealized / entry_notional
    realized_pct = (
        (realized / starting_reference_cash) if starting_reference_cash > 0 else 0.0
    )
    return LedgerStats(
        closed_trades=len(closed),
        wins=wins,
        losses=losses,
        realized_pnl=realized,
        realized_pnl_pct=realized_pct,
        win_rate=(wins / len(closed)) if closed else 0.0,
        total_fees=total_fees,
        largest_win=largest_win,
        largest_loss=largest_loss,
        open_positions=len(opens),
        unrealized_pnl=unrealized,
        unrealized_pnl_pct=unrealized_pct,
        starting_reference_cash=starting_reference_cash,
    )


def _recorded_quote_asset(symbol: str) -> str:
    normalized = normalize_symbol(symbol, default="")
    base = symbol_base_for_supported_quote(normalized)
    return normalized[len(base) :] if base else ""


def _max_consecutive_losses(trades: list[ClosedTrade]) -> int:
    longest = 0
    current = 0
    for trade in trades:
        if trade.realized_pnl < 0.0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _top_counter(counter: Counter[str], limit: int = 5) -> dict[str, int]:
    return {key: int(value) for key, value in counter.most_common(limit) if key}


def build_learning_feedback(
    trades: list[ClosedTrade],
    *,
    lookback_trades: int = 100,
    generated_at_ms: int | None = None,
) -> LearningFeedbackReport:
    """Build a bounded mistake-learning artifact from closed trades only."""

    lookback = max(1, int(lookback_trades))
    recent = sorted(trades, key=lambda trade: int(trade.closed_at_ms))[-lookback:]
    generated = int(generated_at_ms if generated_at_ms is not None else now_ms())
    wins = sum(1 for trade in recent if trade.realized_pnl > 0.0)
    losses = sum(1 for trade in recent if trade.realized_pnl < 0.0)
    quote_assets = {_recorded_quote_asset(trade.symbol) for trade in recent}
    quote_asset = next(iter(quote_assets)) if len(quote_assets) == 1 else ""
    net = sum(float(trade.realized_pnl) for trade in recent) if quote_asset else 0.0
    if not math.isfinite(net):
        quote_asset, net = "", 0.0
    loss_reasons: Counter[str] = Counter()
    loss_symbols: Counter[str] = Counter()
    loss_sides: Counter[str] = Counter()
    for trade in recent:
        reason = str(trade.reason or "unspecified")
        if trade.realized_pnl < 0.0:
            loss_reasons[reason] += 1
            loss_symbols[str(trade.symbol or "unknown")] += 1
            loss_sides[str(trade.side or "unknown")] += 1

    max_loss_streak = _max_consecutive_losses(recent)
    worst = min(float(trade.realized_pnl) for trade in recent) if quote_asset else 0.0
    recurring = Counter(
        {key: value for key, value in loss_reasons.items() if value >= 2}
    )
    recommendations: list[str] = []
    notes: list[str] = []
    if not recent:
        recommendations.append(
            "collect_more_closed_trade_outcomes_before_self_improvement"
        )
        notes.append("no_closed_trades")
    if max_loss_streak >= 2:
        recommendations.append(
            "trigger_cooldown_and_replay_recent_loss_streak_before_new_promotion"
        )
    if recent and not quote_asset:
        notes.append("unqualified_quote_basis")
        recommendations.append("qualify_single_quote_outcomes_before_model_promotion")
    elif net <= 0.0 and recent:
        recommendations.append(
            "require_retraining_or_model_lab_replay_before_promoting_this_profile"
        )
    if recurring:
        recommendations.append(
            "increase_penalty_for_recurring_exit_reason_or_market_mode"
        )
    if loss_symbols:
        symbol, count = loss_symbols.most_common(1)[0]
        if count >= 2:
            recommendations.append(f"review_symbol_specific_edge:{symbol}")
    if loss_sides:
        side, count = loss_sides.most_common(1)[0]
        if count >= 2:
            recommendations.append(f"review_side_specific_edge:{side}")
    if not recommendations:
        recommendations.append("continue_monitoring_no_retraining_change_required")
    promotion_safe = (
        bool(quote_asset) and net > 0.0 and max_loss_streak < 2 and not recurring
    )
    return LearningFeedbackReport(
        generated_at_ms=generated,
        lookback_trades=lookback,
        closed_trades=len(recent),
        wins=wins,
        losses=losses,
        net_realized_pnl=float(net),
        win_rate=(wins / len(recent)) if recent else 0.0,
        max_consecutive_losses=max_loss_streak,
        worst_trade_pnl=float(worst),
        recurring_loss_reasons=_top_counter(recurring),
        loss_by_symbol=_top_counter(loss_symbols),
        loss_by_side=_top_counter(loss_sides),
        recommendations=tuple(dict.fromkeys(recommendations)),
        promotion_safe=promotion_safe,
        notes=tuple(notes),
        quote_asset=quote_asset,
    )


def write_learning_feedback(
    store: PositionsStore,
    *,
    lookback_trades: int = 100,
    generated_at_ms: int | None = None,
) -> LearningFeedbackReport:
    """Persist derived feedback for one published position generation.

    Args:
        store: Original local profile that owns the position pair.
        lookback_trades: Maximum number of recent closed trades to evaluate.
        generated_at_ms: Optional report timestamp in Unix milliseconds.

    Returns:
        Feedback bound to the exact closed ledger read under the writer reservation.

    Raises:
        PositionRecoveryPending: A prepared replacement awaits publication.
        ValueError: The ledger or retained learning evidence is invalid.
    """
    with position_transaction(
        store.opening_intents, recover_prepared=False, reserve_writer=True
    ) as transaction:
        body = transaction.read(store.ledger_path)
        if body is None:
            _saved_learning_feedback(store.learning_feedback_path, has_ledger=False)
        report = _build_learning_feedback_snapshot(
            store,
            body,
            _learning_source_digest(body),
            lookback_trades=lookback_trades,
            generated_at_ms=generated_at_ms,
        )
        _persist_learning_feedback(store, report)
        return report


def _refresh_learning_after_close(store: PositionsStore) -> None:
    try:
        write_learning_feedback(store)
    except (OSError, ValueError):
        logging.getLogger(__name__).warning(
            "Learning feedback could not be refreshed after the close was recorded."
        )


def _learning_source_digest(body: bytes | None) -> str:
    digest = sha256(b"closed-position-ledger-v1\0")
    digest.update(b"\0" if body is None else b"\1")
    if body is not None:
        digest.update(body)
    return digest.hexdigest()


def _build_learning_feedback_snapshot(
    store: PositionsStore,
    body: bytes | None,
    source_digest: str,
    *,
    trades: list[ClosedTrade] | None = None,
    lookback_trades: int = 100,
    generated_at_ms: int | None = None,
) -> LearningFeedbackReport:
    if trades is None:
        trades = store._closed_entries(store._decode(body, strict=True), strict=True)
    return replace(
        build_learning_feedback(
            trades,
            lookback_trades=lookback_trades,
            generated_at_ms=generated_at_ms,
        ),
        source_ledger_sha256=source_digest,
    )


def _persist_learning_feedback(
    store: PositionsStore, report: LearningFeedbackReport
) -> None:
    write_json_atomic(
        store.learning_feedback_path, report.asdict(), indent=2, sort_keys=True
    )


def _int_counter_payload(raw: object) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    parsed: dict[str, int] = {}
    for key, value in raw.items():
        try:
            parsed[str(key)] = int(value)
        except (TypeError, ValueError):
            continue
    return parsed


def _string_tuple_payload(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(str(item) for item in raw)


def learning_feedback_from_mapping(
    payload: Mapping[str, Any],
) -> LearningFeedbackReport:
    """Parse a persisted learning-feedback artifact with bounded defaults."""

    if any(
        isinstance(payload.get(key), bool)
        for key in (
            "generated_at_ms",
            "lookback_trades",
            "closed_trades",
            "wins",
            "losses",
            "net_realized_pnl",
            "win_rate",
            "max_consecutive_losses",
            "worst_trade_pnl",
        )
    ):
        raise ValueError("learning feedback contains a Boolean number")
    raw_quote = payload.get("quote_asset")
    quote_asset = (
        raw_quote
        if isinstance(raw_quote, str)
        and (not raw_quote or raw_quote in SUPPORTED_MAJOR_QUOTE_ASSETS)
        else None
    )
    closed_trades = int(payload.get("closed_trades") or 0)
    net = float(payload.get("net_realized_pnl") or 0.0)
    worst = float(payload.get("worst_trade_pnl") or 0.0)
    win_rate = float(payload.get("win_rate") or 0.0)
    if not 0.0 <= win_rate <= 1.0:
        raise ValueError("learning feedback contains an invalid win rate")
    max_loss_streak = int(payload.get("max_consecutive_losses") or 0)
    recurring = _int_counter_payload(payload.get("recurring_loss_reasons"))
    if not math.isfinite(net) or not math.isfinite(worst):
        raise ValueError("learning feedback contains nonfinite cash amounts")
    source_digest = payload.get("source_ledger_sha256")
    if (
        not isinstance(source_digest, str)
        or len(source_digest) != 64
        or any(char not in "0123456789abcdef" for char in source_digest)
    ):
        source_digest = None
    return LearningFeedbackReport(
        generated_at_ms=int(payload.get("generated_at_ms") or 0),
        lookback_trades=int(payload.get("lookback_trades") or 100),
        closed_trades=closed_trades,
        wins=int(payload.get("wins") or 0),
        losses=int(payload.get("losses") or 0),
        net_realized_pnl=net,
        win_rate=win_rate,
        max_consecutive_losses=max_loss_streak,
        worst_trade_pnl=worst,
        recurring_loss_reasons=recurring,
        loss_by_symbol=_int_counter_payload(payload.get("loss_by_symbol")),
        loss_by_side=_int_counter_payload(payload.get("loss_by_side")),
        recommendations=_string_tuple_payload(payload.get("recommendations")),
        promotion_safe=(
            bool(quote_asset)
            and payload.get("promotion_safe") is True
            and closed_trades > 0
            and net > 0
            and 0 <= max_loss_streak < 2
            and not recurring
        ),
        notes=_string_tuple_payload(payload.get("notes")),
        quote_asset=quote_asset,
        source_ledger_sha256=source_digest,
    )


def load_learning_feedback_file(path: Path) -> LearningFeedbackReport | None:
    """Load a learning-feedback file without mutating ledgers or models."""

    try:
        payload = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_unique_ledger_fields,
            parse_constant=_reject_ledger_constant,
        )
        if isinstance(payload, Mapping):
            return learning_feedback_from_mapping(payload)
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        return None
    return None


def _is_empty_learning_feedback(report: LearningFeedbackReport | None) -> bool:
    if report is None or report.closed_trades != 0:
        return False
    empty = build_learning_feedback(
        [],
        lookback_trades=report.lookback_trades,
        generated_at_ms=report.generated_at_ms,
    )
    if report.source_ledger_sha256 is None:
        # Legacy empty reports preceded the source binding and quote unit.
        return report == replace(empty, quote_asset=None)
    return report == replace(empty, source_ledger_sha256=_learning_source_digest(None))


def _saved_learning_feedback(
    path: Path, *, has_ledger: bool
) -> LearningFeedbackReport | None:
    report = load_learning_feedback_file(path)
    if not has_ledger and not _is_empty_learning_feedback(report):
        try:
            path.lstat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError("closed ledger unavailable for learning feedback")
    return report


def load_learning_feedback(store: PositionsStore) -> LearningFeedbackReport:
    """Load feedback for the closed ledger visible after ordinary recovery.

    Args:
        store: Original local profile that owns the position and feedback files.

    Returns:
        Current ledger-bound feedback, reusing the existing report when its
        evidence matches. The ordinary recovery path can publish a prepared
        position pair before selecting the ledger.

    Raises:
        ValueError: The position pair or retained feedback is invalid.
    """

    with position_transaction(store.opening_intents) as transaction:
        return _load_learning_feedback_snapshot(
            store, transaction.read(store.ledger_path)
        )


def inspect_learning_feedback(store: PositionsStore) -> LearningFeedbackReport | None:
    """Inspect learning evidence from the currently published position pair.

    Args:
        store: Original local profile that owns the position and feedback files.

    Returns:
        Derived feedback from the verified closed ledger, or None when no
        ledger has been published and there is no retained feedback.

    Raises:
        PositionRecoveryPending: The position pair awaits publication.
        ValueError: The position pair or retained feedback is invalid.
    """
    with position_transaction(
        store.opening_intents, recover_prepared=False
    ) as transaction:
        body = transaction.read(store.ledger_path)
        if body is None:
            _saved_learning_feedback(store.learning_feedback_path, has_ledger=False)
            return None
        return _build_learning_feedback_snapshot(
            store, body, _learning_source_digest(body)
        )


def _load_learning_feedback_snapshot(
    store: PositionsStore,
    body: bytes | None,
    *,
    trades: list[ClosedTrade] | None = None,
) -> LearningFeedbackReport:
    source_digest = _learning_source_digest(body)
    loaded = _saved_learning_feedback(
        store.learning_feedback_path, has_ledger=body is not None
    )
    if (
        loaded is not None
        and loaded.quote_asset is not None
        and loaded.source_ledger_sha256 == source_digest
    ):
        verified = _build_learning_feedback_snapshot(
            store,
            body,
            source_digest,
            trades=trades,
            lookback_trades=loaded.lookback_trades,
            generated_at_ms=loaded.generated_at_ms,
        )
        if loaded == verified:
            return verified
    report = _build_learning_feedback_snapshot(
        store, body, source_digest, trades=trades
    )
    _persist_learning_feedback(store, report)
    return report


def render_learning_feedback(report: LearningFeedbackReport) -> list[str]:
    """Render post-trade learning feedback for operators and reports."""

    if report.closed_trades and not report.quote_asset:
        net = worst = "unavailable"
    else:
        unit = f" {report.quote_asset}" if report.quote_asset else ""
        net = f"{report.net_realized_pnl:+.2f}{unit}"
        worst = f"{report.worst_trade_pnl:+.2f}{unit}"
    lines = [
        "Learning feedback",
        (
            f"closed={report.closed_trades} wins={report.wins} losses={report.losses} "
            f"win_rate={report.win_rate:.0%} net_pnl={net}"
        ),
        (
            f"max_loss_streak={report.max_consecutive_losses} "
            f"worst_trade={worst} promotion_safe={report.promotion_safe}"
        ),
    ]
    if report.recurring_loss_reasons:
        reasons = ", ".join(
            f"{key}:{value}" for key, value in report.recurring_loss_reasons.items()
        )
        lines.append(f"recurring_loss_reasons={reasons}")
    if report.loss_by_symbol:
        symbols = ", ".join(
            f"{key}:{value}" for key, value in report.loss_by_symbol.items()
        )
        lines.append(f"loss_by_symbol={symbols}")
    for item in report.recommendations:
        lines.append(f"- {item}")
    return lines


def render_positions_table(
    positions: list[OpenPosition],
    *,
    mark_price: float | None,
) -> list[str]:
    """Return a 2D-aligned textual table of open positions.

    Returns an empty list if there is nothing to show so callers can branch on
    truthiness without peeking at the length.
    """

    if not positions:
        return []
    header = (
        f"{'#':>2} {'id':<12} {'own':<9} {'side':<5} {'qty':>10} "
        f"{'entry':>12} {'mark':>12} {'pnl$':>12} {'pnl%':>7}"
    )
    rows = [header]
    for idx, pos in enumerate(positions, start=1):
        mark_value = mark_price if mark_price is not None else pos.entry_price
        pnl_usd = pos.unrealized_pnl(mark_value) if mark_price is not None else 0.0
        pnl_pct = pos.unrealized_pnl_pct(mark_value) if mark_price is not None else 0.0
        ownership = (
            "paper"
            if pos.dry_run
            else ("verified" if is_bot_owned_position(pos) else "unknown")
        )
        rows.append(
            f"{idx:>2} {pos.id:<12} {ownership:<9} {pos.side:<5} "
            f"{pos.qty:>10.6f} {pos.entry_price:>12.2f} "
            f"{mark_value:>12.2f} {pnl_usd:>+12.2f} {pnl_pct:>+7.2%}"
        )
    return rows


def render_stats_lines(
    stats: LedgerStats, *, quote_asset: str = DEFAULT_QUOTE_ASSET
) -> list[str]:
    """Human-friendly rendering of ``LedgerStats`` suitable for the shell."""

    lines = [
        f"Closed trades  : {stats.closed_trades}  (wins {stats.wins}, losses {stats.losses})",
        f"Realized P&L   : {stats.realized_pnl:+.2f} {quote_asset}  ({stats.realized_pnl_pct:+.2%})",
        f"Win rate       : {stats.win_rate:.0%}",
        f"Total fees     : {stats.total_fees:.2f} {quote_asset}",
        f"Largest win    : {stats.largest_win:+.2f} {quote_asset}",
        f"Largest loss   : {stats.largest_loss:+.2f} {quote_asset}",
        f"Open positions : {stats.open_positions}",
        f"Unrealized P&L : {stats.unrealized_pnl:+.2f} {quote_asset}  ({stats.unrealized_pnl_pct:+.2%})",
    ]
    return lines


def render_operator_stats(
    snapshot: tuple[list[OpenPosition], list[ClosedTrade]],
) -> list[str]:
    """Render recorded cash amounts in their recognized quote units."""

    opens, closed = snapshot
    groups: dict[str, tuple[list[OpenPosition], list[ClosedTrade]]] = defaultdict(
        lambda: ([], [])
    )
    for position in opens:
        groups[_recorded_quote_asset(position.symbol)][0].append(position)
    for trade in closed:
        groups[_recorded_quote_asset(trade.symbol)][1].append(trade)
    unknown = groups.pop("", None)
    if not groups and unknown is None:
        return render_stats_lines(compute_snapshot_stats(snapshot, mark_price=None))

    lines: list[str] = []
    for quote, records in sorted(groups.items()):
        try:
            stats = compute_snapshot_stats(records, mark_price=None)
        except OverflowError:
            stats = None
        cash_unavailable = (
            stats is None
            or _finite_ledger_number(stats.realized_pnl) is None
            or _finite_ledger_number(stats.total_fees) is None
        )
        if len(groups) > 1 or unknown is not None or cash_unavailable:
            if lines:
                lines.append("")
            lines.append(f"{quote} statistics")
        if cash_unavailable:
            lines.extend(_unavailable_operator_totals(records))
        else:
            lines.extend(render_stats_lines(stats, quote_asset=quote))
    if unknown is not None:
        if lines:
            lines.append("")
        lines.append("Unqualified quote asset")
        lines.extend(_unavailable_operator_totals(unknown))
    return lines


def _unavailable_operator_totals(
    snapshot: tuple[list[OpenPosition], list[ClosedTrade]],
) -> list[str]:
    opens, closed = snapshot
    return [
        f"Closed trades  : {len(closed)}",
        f"Open positions : {len(opens)}",
        "Monetary totals unavailable",
    ]
