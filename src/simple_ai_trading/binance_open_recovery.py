"""Inspect, collect and explicitly resolve exact opening receipts under Stop."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from hashlib import sha256
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

from .binance_execution_scope import BinanceExecutionScope
from .binance_execution_payloads import encode_execution_payloads
from .binance_execution_storage import BinanceExecutionStorage
from .binance_open_intents import (
    BinanceOpenIntentJournal,
    OpenIntentError,
    validate_opening_client_id,
)
from .binance_owned_execution import _apply_open_order
from .binance_runtime_control import BinanceRuntimeControl, RuntimeControlError
from .binance_spot_cash import (
    entry_cash_receipt,
    spot_trade_facts,
    verify_spot_open_identities,
)
from .binance_spot_roundtrip_intents import verify_ordinary_spot_ownership
from .binance_spot_receipts import SPOT_TERMINAL_FILL_STATUSES
from .binance_terminal_fills import (
    TerminalFill,
    TerminalFillEvidence,
    terminal_fill_evidence_payload,
    terminal_spot_fill_rows,
    validate_terminal_fills,
    validate_terminal_order,
)
from .position_transactions import position_transaction
from .positions import OpenPosition, PositionsStore

if TYPE_CHECKING:
    from .api import BinanceClient


_COLUMNS = ("client_id", "request_json", "order_json", "trades_json", "evidence_json")
_ZERO_APPLICATION = "opening_zero_fill_application"
_SPOT_APPLICATION = "opening_spot_fill_application"


@dataclass(frozen=True)
class OpeningRecoveryInspection:
    scope: BinanceExecutionScope
    client_order_id: str | None = None
    symbol: str | None = None
    request_sha256: str | None = None
    recovery_sha256: str | None = None
    terminal_evidence: TerminalFillEvidence | None = None
    local_intent_state: str | None = None
    application_recorded: bool = False
    inventory_application_recorded: bool = False


@dataclass(frozen=True)
class FuturesOpeningReceipt:
    """Exact native opening receipt linked to the selected USD-M close."""

    client_order_id: str
    exchange_order_id: str
    request_sha256: str
    recovery_sha256: str
    filled_quantity: str
    quote_quantity: str
    margin_asset: str | None
    commissions: tuple[tuple[str, str], ...] = ()
    side: str | None = None
    commissions_by_trade: tuple[tuple[str, str, str], ...] = ()
    order_updated_at_ms: int | None = None
    fills: tuple[TerminalFill, ...] = ()
    order_created_at_ms: int | None = None

    def observation(self) -> dict[str, str | None]:
        """Describe the original opening identity and native quantities.

        Returns:
            Public receipt fields with native IDs, request and recovery digests,
            exact fill quantities, and any retained margin asset or side.
        """
        return {
            "client_order_id": self.client_order_id,
            "exchange_order_id": self.exchange_order_id,
            "request_sha256": self.request_sha256,
            "recovery_sha256": self.recovery_sha256,
            "filled_quantity": self.filled_quantity,
            "quote_quantity": self.quote_quantity,
            "margin_asset": self.margin_asset,
            "side": self.side,
        }


@dataclass(frozen=True)
class _OpeningSource:
    position: OpenPosition
    request: str
    state: str
    evidence: TerminalFillEvidence | None
    digest: str | None


def _encode(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _read_record(connection: sqlite3.Connection, client_id: str) -> tuple | None:
    columns = tuple(
        row[1] for row in connection.execute("PRAGMA table_info(opening_recovery)")
    )
    if not columns:
        return None
    if columns != _COLUMNS:
        raise OpenIntentError("opening recovery schema is not recognized")
    rows = connection.execute(
        "SELECT request_json, order_json, trades_json, evidence_json "
        "FROM opening_recovery WHERE client_id=? LIMIT 2",
        (client_id,),
    ).fetchall()
    if len(rows) > 1:
        raise OpenIntentError("opening recovery identity is ambiguous")
    return rows[0] if rows else None


def _retained(
    journal: BinanceOpenIntentJournal,
    position: OpenPosition,
    scope: BinanceExecutionScope,
) -> TerminalFillEvidence | None:
    with closing(journal._connect()) as connection:
        journal._bind_scope(connection, scope)
        record = _read_record(connection, position.open_client_order_id)
    if record is None:
        return None
    return _validate_retained(
        position, scope, journal._request(position, scope), record
    )


def _validate_retained(
    position: OpenPosition,
    scope: BinanceExecutionScope,
    request_json: str,
    record: tuple,
) -> TerminalFillEvidence:
    request, order, trades, encoded = record
    if request != request_json:
        raise OpenIntentError("retained recovery belongs to a different intent")
    evidence = validate_terminal_fills(
        position, scope, json.loads(order), json.loads(trades)
    )
    if encoded != _encode(terminal_fill_evidence_payload(evidence)):
        raise OpenIntentError("retained recovery evidence is inconsistent")
    return evidence


def _read_source(
    connection: sqlite3.Connection,
    position: OpenPosition,
    request: str,
    state: str,
    scope: BinanceExecutionScope,
) -> _OpeningSource:
    record = _read_record(connection, position.open_client_order_id)
    if record is None:
        return _OpeningSource(position, request, state, None, None)
    evidence = _validate_retained(position, scope, request, record)
    return _OpeningSource(
        position, request, state, evidence, sha256(_encode(record).encode()).hexdigest()
    )


def futures_opening_receipt_for_close(
    connection: sqlite3.Connection,
    journal: BinanceOpenIntentJournal,
    *,
    scope: BinanceExecutionScope,
    position: OpenPosition,
    closing_evidence: TerminalFillEvidence,
) -> FuturesOpeningReceipt | None:
    """Match a retained USD-M opening to the original lot of a terminal close.

    Args:
        connection: Connection holding the verified close's journal snapshot.
        journal: Original opening-intent journal in the same execution profile.
        scope: Enrolled USD-M venue, product and key identity.
        position: Original owned lot from the selected close request.
        closing_evidence: Verified positive terminal reduction for that lot.

    Returns:
        The original opening receipt and exact native amounts when the orders
        agree, or None when the supporting opening evidence is unavailable.
    """
    if scope.market_type != "futures" or closing_evidence.executed_quantity == "0":
        return None
    try:
        requested, request, state = journal._selected_request(
            connection, position.open_client_order_id, scope=scope
        )
        if state != "RECORDED" or (
            requested.id,
            requested.symbol,
            requested.market_type,
            requested.side,
        ) != (position.id, position.symbol, position.market_type, position.side):
            return None
        source = _read_source(connection, requested, request, state, scope)
        opening = source.evidence
        if opening is None or source.digest is None:
            return None
        open_order, close_order = opening.order, closing_evidence.order
        if (
            open_order.status != "FILLED"
            or open_order.order_id != position.open_exchange_order_id
            or open_order.order_id == close_order.order_id
            or open_order.updated_at_ms > close_order.created_at_ms
            or Decimal(close_order.original_quantity)
            > Decimal(opening.executed_quantity)
        ):
            return None
        margin_asset, close_asset = (
            opening.futures_margin_asset,
            closing_evidence.futures_margin_asset,
        )
        if (
            margin_asset is not None
            and close_asset is not None
            and margin_asset != close_asset
        ):
            return None
        if {fill.trade_id for fill in opening.fills}.intersection(
            fill.trade_id for fill in closing_evidence.fills
        ):
            return None
        return FuturesOpeningReceipt(
            position.open_client_order_id,
            open_order.order_id,
            sha256(request.encode()).hexdigest(),
            source.digest,
            opening.executed_quantity,
            opening.quote_quantity,
            margin_asset,
            commissions=opening.commissions,
            side=position.side,
            commissions_by_trade=tuple(
                (fill.trade_id, fill.commission_asset, fill.commission)
                for fill in opening.fills
            ),
            order_updated_at_ms=open_order.updated_at_ms,
            fills=opening.fills,
            order_created_at_ms=open_order.created_at_ms,
        )
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError, ArithmeticError):
        # The close receipt remains independently inspectable.
        return None


def _spot_terminal_position(source: _OpeningSource) -> OpenPosition:
    evidence = source.evidence
    if (
        evidence is None
        or source.position.market_type != "spot"
        or evidence.order.status not in SPOT_TERMINAL_FILL_STATUSES
    ):
        raise OpenIntentError("filled opening application requires a terminal Spot BUY")
    order = {
        "symbol": source.position.symbol,
        "side": "BUY",
        "type": "MARKET",
        "status": evidence.order.status,
        "orderId": evidence.order.order_id,
        "clientOrderId": source.position.open_client_order_id,
        "executedQty": evidence.executed_quantity,
        "origQty": evidence.order.original_quantity,
        "cummulativeQuoteQty": evidence.quote_quantity,
        "fills": terminal_spot_fill_rows(evidence),
    }
    position = _apply_open_order(source.position, order)
    cash = entry_cash_receipt(position)
    if cash is None or any(
        fee and asset not in {cash.base, cash.quote} for asset, fee in cash.commissions
    ):
        raise OpenIntentError("third-asset opening commission requires reconciliation")
    return position


def _same_spot_lot(existing: OpenPosition, projection: OpenPosition) -> bool:
    """Compare full fill lineage while accepting different decimal encodings."""
    return (
        replace(existing, spot_entry_cash_receipt=projection.spot_entry_cash_receipt)
        == projection
        and entry_cash_receipt(existing) == entry_cash_receipt(projection)
        and spot_trade_facts(existing.spot_entry_cash_receipt)
        == spot_trade_facts(projection.spot_entry_cash_receipt)
    )


def _application_rows(
    connection: sqlite3.Connection, table: str, fields: tuple[str, ...], client_id: str
) -> list[tuple]:
    # Both callers supply fixed schema identifiers.
    columns = tuple(row[1] for row in connection.execute(f"PRAGMA table_info({table})"))
    if not columns:
        return []
    if columns != ("client_id", *fields):
        raise OpenIntentError("opening application schema is not recognized")
    return connection.execute(
        f"SELECT {', '.join(fields)} FROM {table} WHERE client_id=? LIMIT 2",
        (client_id,),
    ).fetchall()


def _application_recorded(
    connection: sqlite3.Connection, source: _OpeningSource
) -> str | None:
    client_id = source.position.open_client_order_id
    zero_rows = _application_rows(
        connection, _ZERO_APPLICATION, ("source_sha256",), client_id
    )
    spot_rows = _application_rows(
        connection, _SPOT_APPLICATION, ("source_sha256", "position_json"), client_id
    )
    zero_fill = source.evidence is not None and source.evidence.executed_quantity == "0"
    if zero_rows and (
        zero_rows != [(source.digest,)] or source.state != "RECORDED" or not zero_fill
    ):
        raise OpenIntentError(
            "opening application conflicts with the original evidence"
        )
    if spot_rows and (
        zero_rows
        or source.state != "RECORDED"
        or spot_rows
        != [(source.digest, _encode(asdict(_spot_terminal_position(source))))]
    ):
        raise OpenIntentError(
            "opening application conflicts with the original evidence"
        )
    if not zero_rows and source.state == "RECORDED" and zero_fill:
        raise OpenIntentError("recorded opening has no zero-fill application receipt")
    if zero_rows:
        return _ZERO_APPLICATION
    return _SPOT_APPLICATION if spot_rows else None


def inspect_opening_recovery(
    journal: BinanceOpenIntentJournal, *, client_id: str | None = None
) -> OpeningRecoveryInspection:
    """Observe the original request and receipt in one local journal snapshot.

    Args:
        journal: Original opening-intent journal for the selected profile.
        client_id: Exact selection, or None to inspect the unresolved opening.

    Returns:
        Scoped observation with the local intent state and any retained receipt or
        application. A journal with no pending opening returns scope alone.

    Raises:
        OpenIntentError: The journal or selected evidence is unavailable or conflicts.
    """
    try:
        with closing(journal._connect()) as connection:
            connection.execute("BEGIN")
            scope = journal._original_scope(connection)
            if client_id is None:
                pending = journal._pending_request(connection, scope=scope)
                if pending is None:
                    return OpeningRecoveryInspection(scope)
                position, request = pending
                state = "UNKNOWN"
            else:
                position, request, state = journal._selected_request(
                    connection, client_id, scope=scope
                )
            source = _read_source(connection, position, request, state, scope)
            application = _application_recorded(connection, source)
            return OpeningRecoveryInspection(
                scope=scope,
                client_order_id=position.open_client_order_id,
                symbol=position.symbol,
                request_sha256=sha256(request.encode()).hexdigest(),
                recovery_sha256=source.digest,
                terminal_evidence=source.evidence,
                local_intent_state=state,
                application_recorded=application is not None,
                inventory_application_recorded=application == _SPOT_APPLICATION,
            )
    except OpenIntentError:
        raise
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError):
        raise OpenIntentError("opening recovery inspection is unavailable") from None


def apply_zero_fill_opening_recovery(
    store: PositionsStore,
    *,
    client_id: str,
    scope: BinanceExecutionScope,
    expected_recovery_sha256: str,
    control: BinanceRuntimeControl,
    execution_enrollment_path: Path | None = None,
) -> None:
    """Resolve the selected zero-fill opening under ownerless Stop.

    Args:
        store: Original owned position and journal directory.
        client_id: Exact pending or previously applied opening client ID.
        scope: Original enrolled product, origin and API-key identity.
        expected_recovery_sha256: Digest of the retained terminal receipt.
        control: Controller for the same profile with ownerless Stop latched.
        execution_enrollment_path: Existing execution enrollment override, if used.

    Returns:
        None after resolving the zero-fill intent or verifying its recorded result.

    Raises:
        OpenIntentError: The selected receipt, original ownership, or Stop conflicts.
    """
    apply_opening_recovery(
        store,
        client_id=client_id,
        scope=scope,
        expected_recovery_sha256=expected_recovery_sha256,
        control=control,
        execution_enrollment_path=execution_enrollment_path,
        allow_filled_spot=False,
    )


def apply_opening_recovery(
    store: PositionsStore,
    *,
    client_id: str,
    scope: BinanceExecutionScope,
    expected_recovery_sha256: str,
    control: BinanceRuntimeControl,
    execution_enrollment_path: Path | None = None,
    allow_filled_spot: bool = True,
) -> OpenPosition | None:
    """Commit an exact zero-fill resolution or a terminal Spot lot under Stop.

    Args:
        store: Original owned position and journal directory.
        client_id: Exact pending or previously applied opening client ID.
        scope: Original enrolled product, origin and API-key identity.
        expected_recovery_sha256: Digest of the retained terminal receipt.
        control: Controller for the same profile with ownerless Stop latched.
        execution_enrollment_path: Existing execution enrollment override, if used.
        allow_filled_spot: Admit supported terminal Spot acquisition in addition
            to zero-fill resolution.

    Returns:
        Newly applied or previously recorded Spot lot, or None for zero fills.

    Raises:
        OpenIntentError: Original ownership, Stop, evidence, or projections conflict.
    """
    validate_opening_client_id(client_id)
    if (
        not isinstance(scope, BinanceExecutionScope)
        or not isinstance(control, BinanceRuntimeControl)
        or not isinstance(expected_recovery_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_recovery_sha256) is None
    ):
        raise OpenIntentError(
            "opening application requires exact scope and evidence digest"
        )
    journal = store.opening_intents
    binding = BinanceExecutionStorage(journal, control, execution_enrollment_path)
    source: _OpeningSource
    recorded: str | None
    order_id: str
    projected: OpenPosition | None = None

    def verify_source(connection: sqlite3.Connection) -> None:
        nonlocal source, recorded, order_id, projected
        position, request, state = journal._selected_request(
            connection, client_id, scope=scope
        )
        source = _read_source(connection, position, request, state, scope)
        if source.digest != expected_recovery_sha256:
            raise OpenIntentError("opening evidence differs from the inspected digest")
        evidence = source.evidence
        if evidence is None or (
            evidence.executed_quantity != "0" and not allow_filled_spot
        ):
            raise OpenIntentError(
                "opening application requires exact terminal zero-fill evidence"
            )
        if evidence.executed_quantity != "0":
            projected = _spot_terminal_position(source)
            if evidence.order.status == "FILLED":
                journal.validate_result(source.position, projected)
        order_id = evidence.order.order_id
        recorded = _application_recorded(connection, source)
        if not recorded and source.state != "UNKNOWN":
            raise OpenIntentError(
                "recorded opening has no matching application receipt"
            )

    try:
        with control.stopped_recovery_guard():
            binding.verify(scope=scope)
            with position_transaction(
                journal, write=True, create=False, before_recovery=verify_source
            ) as transaction:
                connection = transaction.connection
                opens, closed = store.snapshot_from_transaction(transaction)
                symbol = source.position.symbol.strip().upper()
                if recorded == _SPOT_APPLICATION:
                    return projected
                if projected is None and any(
                    lot.id == source.position.id
                    or lot.open_client_order_id == client_id
                    or (
                        lot.open_exchange_order_id == order_id
                        and str(lot.symbol).strip().upper() == symbol
                        and str(lot.market_type).strip().lower() == scope.market_type
                    )
                    for lot in chain(opens, closed)
                ):
                    raise OpenIntentError(
                        "local inventory conflicts with the zero-fill opening"
                    )
                if recorded:
                    return projected
                prior = None
                if projected is not None:
                    prior = next(
                        (
                            lot
                            for lot in opens
                            if lot.id == projected.id and _same_spot_lot(lot, projected)
                        ),
                        None,
                    )
                    verify_spot_open_identities(
                        chain(opens, closed),
                        projected,
                        transaction=transaction,
                        prior=prior,
                    )
                elif scope.market_type == "spot":
                    verify_ordinary_spot_ownership(
                        transaction, symbol=symbol, order_id=order_id
                    )
                missing_projection = transaction.read(store.open_path) is None
                if missing_projection and (
                    any(trade.dry_run is not True for trade in closed)
                    or connection.execute(
                        "SELECT 1 FROM open_intent WHERE state='RECORDED' LIMIT 1"
                    ).fetchone()
                    is not None
                ):
                    raise OpenIntentError(
                        "prior live history requires its original opening projection"
                    )
                if projected is None:
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS opening_zero_fill_application ("
                        "client_id TEXT PRIMARY KEY, source_sha256 TEXT NOT NULL)"
                    )
                    connection.execute(
                        "INSERT INTO opening_zero_fill_application VALUES (?, ?)",
                        (client_id, source.digest),
                    )
                else:
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS opening_spot_fill_application ("
                        "client_id TEXT PRIMARY KEY, source_sha256 TEXT NOT NULL, position_json TEXT NOT NULL)"
                    )
                    connection.execute(
                        "INSERT INTO opening_spot_fill_application VALUES (?, ?, ?)",
                        (client_id, source.digest, _encode(asdict(projected))),
                    )
                changed = connection.execute(
                    "UPDATE open_intent SET state='RECORDED' "
                    "WHERE client_id=? AND request_json=? AND state='UNKNOWN'",
                    (client_id, source.request),
                )
                if changed.rowcount != 1:
                    raise OpenIntentError("opening changed before application commit")
                if projected is not None and prior is None:
                    rows = store._decode(transaction.read(store.open_path), strict=True)
                    transaction.replace(
                        {
                            store.open_path.name: store._encode(
                                [*rows, asdict(projected)]
                            )
                        }
                    )
                elif missing_projection:
                    # Preserve the missing-ledger safety check for any recorded
                    # opening. This enrolls an empty first projection atomically.
                    transaction.replace({store.open_path.name: store._encode([])})
                return projected
    except OpenIntentError:
        raise
    except RuntimeControlError:
        raise OpenIntentError("opening application requires ownerless Stop") from None
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError):
        raise OpenIntentError(
            "opening application could not complete; inspect retained state"
        ) from None


def collect_opening_recovery(
    client: BinanceClient,
    journal: BinanceOpenIntentJournal,
    *,
    expected_request_sha256: str | None = None,
) -> TerminalFillEvidence | None:
    """Retain one original pending opening's terminal receipt.

    Reuse an exact retained result before requesting a fresh order or trade page.

    Args:
        client: Reader bound to the original enrolled execution scope.
        journal: Original opening-intent journal for the selected profile.
        expected_request_sha256: Exact inspected request digest when supplied.

    Returns:
        Verified original receipt, or None if the journal has no pending opening.

    Raises:
        OpenIntentError: The order, original request, or retained evidence conflicts.
    """
    scope = client.execution_scope()
    position = journal.pending_position(scope=scope)
    if position is None:
        return None
    try:
        request_json = journal._request(position, scope)
        if (
            expected_request_sha256 is not None
            and sha256(request_json.encode()).hexdigest() != expected_request_sha256
        ):
            raise OpenIntentError(
                "opening request differs from the inspected collection digest"
            )
        retained = _retained(journal, position, scope)
        if retained is not None:
            return retained
        order = client.get_order(
            position.symbol,
            orig_client_order_id=position.open_client_order_id,
            expected_scope=scope,
        )
        terminal = validate_terminal_order(position, scope, order)
        trades = (
            []
            if terminal.executed_quantity == "0"
            else client.get_order_trades(
                position.symbol,
                order_id=terminal.order_id,
                expected_scope=scope,
            )
        )
        evidence = validate_terminal_fills(position, scope, order, trades)
        # Persist only validated execution fields, never arbitrary account payloads
        # or request headers. No native commission is converted into a quote fee.
        order_json, trades_json = encode_execution_payloads(scope, order, trades)
        encoded = _encode(terminal_fill_evidence_payload(evidence))
        with closing(journal._connect(write=True)) as connection, connection:
            journal._bind_scope(connection, scope)
            pending = connection.execute(
                "SELECT request_json FROM open_intent WHERE client_id=? AND state='UNKNOWN'",
                (position.open_client_order_id,),
            ).fetchone()
            if pending != (request_json,):
                raise OpenIntentError("opening changed while recovery was queried")
            previous = _read_record(connection, position.open_client_order_id)
            if previous is not None:
                if previous != (request_json, order_json, trades_json, encoded):
                    raise OpenIntentError("concurrent terminal observations conflict")
                return evidence
            connection.execute(
                "CREATE TABLE IF NOT EXISTS opening_recovery (client_id TEXT PRIMARY KEY, "
                "request_json TEXT NOT NULL, order_json TEXT NOT NULL, "
                "trades_json TEXT NOT NULL, evidence_json TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT INTO opening_recovery VALUES (?, ?, ?, ?, ?)",
                (
                    position.open_client_order_id,
                    request_json,
                    order_json,
                    trades_json,
                    encoded,
                ),
            )
        return evidence
    except (sqlite3.Error, OSError, TypeError, ValueError) as exc:
        if isinstance(exc, OpenIntentError):
            raise
        raise OpenIntentError(
            "opening recovery evidence could not be retained"
        ) from None
