"""Exact terminal close observations, without inventory application or rearm."""

from __future__ import annotations

import json
import hashlib
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import TYPE_CHECKING

from .binance_close_intents import (
    _request,
    has_close_intent_table,
    validate_closing_client_id,
)
from .binance_execution_scope import BinanceExecutionScope
from .binance_execution_payloads import encode_execution_payloads
from .binance_open_intents import OpenIntentError
from .binance_terminal_fills import (
    TerminalFillEvidence,
    _decimal,
    _text,
    execution_id,
    terminal_fill_evidence_payload,
    validate_terminal_fills,
    validate_terminal_order,
)
from .positions import OpenPosition, PositionsStore

if TYPE_CHECKING:
    from .api import BinanceClient

_COLUMNS = ("client_id", "request_json", "order_json", "trades_json", "evidence_json")


@dataclass(frozen=True)
class ClosingRecoveryEvidence:
    client_id: str
    execution: TerminalFillEvidence
    # Venue-reported futures PnL is not local lot PnL or an asset-qualified cash
    # movement. Instrument/margin identity and account attribution come later.
    futures_realized_pnl: str | None
    futures_realized_pnl_by_trade: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class _ClosingIntent:
    position: OpenPosition
    request: str
    state: str


def _encode(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _encode_evidence(value: ClosingRecoveryEvidence) -> str:
    return _encode(
        {
            "client_id": value.client_id,
            "execution": terminal_fill_evidence_payload(value.execution),
            "futures_realized_pnl": value.futures_realized_pnl,
        }
    )


def _selected_intent(
    connection: sqlite3.Connection,
    store: PositionsStore,
    scope: BinanceExecutionScope,
    client_id: str,
    *,
    pending_only: bool = False,
) -> _ClosingIntent | None:
    """Read and verify one exact close request in the caller's journal snapshot.

    Args:
        connection: Connection holding the read or writer transaction.
        store: Original position store and execution journal.
        scope: Original enrolled venue, product and key identity.
        client_id: Exact client ID of the owned reduction.
        pending_only: Select only an unresolved intent for collection.

    Returns:
        The original position, request bytes as text and journal state, or
        None if the selected intent is absent.

    Raises:
        OpenIntentError: The scope, journal schema, selection or request conflicts.
    """
    validate_closing_client_id(client_id)
    store.opening_intents._bind_scope(connection, scope)
    if not has_close_intent_table(connection):
        return None
    rows = connection.execute(
        "SELECT position_id, request_json, state FROM close_intent WHERE client_id=? LIMIT 2",
        (client_id,),
    ).fetchall()
    if not rows:
        return None
    if len(rows) != 1 or rows[0][2] not in {"UNKNOWN", "RECORDED"}:
        raise OpenIntentError("closing recovery intent is ambiguous")
    position_id, request_json, state = rows[0]
    if pending_only and state == "RECORDED":
        return None
    payload = json.loads(request_json)
    position = OpenPosition(**payload["opening"]["position_template"])
    expected = _request(store, position, client_id, scope, payload["reduce_only"])
    if position.id != position_id or request_json != expected:
        raise OpenIntentError("closing recovery request is inconsistent")
    return _ClosingIntent(position, request_json, state)


def _pending(
    connection: sqlite3.Connection,
    store: PositionsStore,
    scope: BinanceExecutionScope,
    client_id: str,
) -> tuple[OpenPosition, str] | None:
    """Return the original position and request for one pending close."""
    intent = _selected_intent(connection, store, scope, client_id, pending_only=True)
    return (intent.position, intent.request) if intent is not None else None


def _record(connection: sqlite3.Connection, client_id: str) -> tuple | None:
    columns = tuple(
        row[1] for row in connection.execute("PRAGMA table_info(closing_recovery)")
    )
    if not columns:
        return None
    if columns != _COLUMNS:
        raise OpenIntentError("closing recovery schema is not recognized")
    rows = connection.execute(
        "SELECT request_json, order_json, trades_json, evidence_json "
        "FROM closing_recovery WHERE client_id=? LIMIT 2",
        (client_id,),
    ).fetchall()
    if len(rows) > 1:
        raise OpenIntentError("closing recovery identity is ambiguous")
    return rows[0] if rows else None


def _evidence(
    position: OpenPosition,
    scope: BinanceExecutionScope,
    client_id: str,
    order: dict,
    trades: object,
) -> ClosingRecoveryEvidence:
    execution = validate_terminal_fills(
        position, scope, order, trades, closing_client_id=client_id
    )
    pnl = None
    pnl_by_trade: tuple[tuple[str, str], ...] = ()
    if scope.market_type == "futures":
        amounts = {
            execution_id(trade["id"]): _decimal(trade["realizedPnl"], signed=True)
            for trade in trades
        }
        with localcontext() as context:
            context.prec = 100
            pnl = _text(sum(amounts.values(), Decimal(0)))
        pnl_by_trade = tuple(
            (fill.trade_id, _text(amounts[fill.trade_id])) for fill in execution.fills
        )
    return ClosingRecoveryEvidence(client_id, execution, pnl, pnl_by_trade)


def _validate_retained(
    position: OpenPosition,
    scope: BinanceExecutionScope,
    client_id: str,
    request: str,
    record: tuple,
) -> tuple[dict, ClosingRecoveryEvidence]:
    retained_request, order_json, trades_json, encoded = record
    if retained_request != request:
        raise OpenIntentError("retained closing belongs to a different intent")
    order = json.loads(order_json)
    evidence = _evidence(position, scope, client_id, order, json.loads(trades_json))
    if encoded != _encode_evidence(evidence):
        raise OpenIntentError("retained terminal closing evidence changed")
    return order, evidence


def collect_closing_recovery(
    client: BinanceClient,
    store: PositionsStore,
    *,
    client_id: str,
    expected_request_sha256: str | None = None,
) -> ClosingRecoveryEvidence | None:
    """Retain one original pending close's terminal receipt.

    Reuse an exact retained result before requesting a fresh order or trade page.

    Args:
        client: Reader bound to the original enrolled execution scope.
        store: Original position store and execution journal.
        client_id: Exact client ID of the pending owned reduction.
        expected_request_sha256: Exact inspected request digest when supplied.

    Returns:
        Verified original receipt, or None when the selected pending close is absent.

    Raises:
        OpenIntentError: The order, original request, or retained evidence conflicts.
    """
    validate_closing_client_id(client_id)
    if expected_request_sha256 is not None and (
        not isinstance(expected_request_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_request_sha256) is None
    ):
        raise OpenIntentError("closing recovery request digest is invalid")
    journal = store.opening_intents
    if not journal.path.exists():
        return None
    scope = client.execution_scope()
    try:
        with closing(journal._connect()) as connection:
            connection.execute("BEGIN")
            pending = _pending(connection, store, scope, client_id)
            if pending is None:
                return None
            position, request_json = pending
            if expected_request_sha256 is not None and (
                hashlib.sha256(request_json.encode("utf-8")).hexdigest()
                != expected_request_sha256
            ):
                raise OpenIntentError("closing request changed before its order read")
            retained = _record(connection, client_id)
        if retained is not None:
            return _validate_retained(
                position, scope, client_id, request_json, retained
            )[1]
        order = client.get_order(
            position.symbol, orig_client_order_id=client_id, expected_scope=scope
        )
        terminal = validate_terminal_order(
            position, scope, order, closing_client_id=client_id
        )
        trades = (
            []
            if terminal.executed_quantity == "0"
            else client.get_order_trades(
                position.symbol, order_id=terminal.order_id, expected_scope=scope
            )
        )
        result = _evidence(position, scope, client_id, order, trades)
        order_json, trades_json = encode_execution_payloads(scope, order, trades)
        encoded = _encode_evidence(result)
        with closing(journal._connect(write=True)) as connection, connection:
            if _pending(connection, store, scope, client_id) != pending:
                raise OpenIntentError("closing changed while recovery was queried")
            previous = _record(connection, client_id)
            row = (request_json, order_json, trades_json, encoded)
            if previous is not None:
                if previous != row:
                    raise OpenIntentError("concurrent closing observations conflict")
                return result
            connection.execute(
                "CREATE TABLE IF NOT EXISTS closing_recovery (client_id TEXT PRIMARY KEY, "
                "request_json TEXT NOT NULL, order_json TEXT NOT NULL, "
                "trades_json TEXT NOT NULL, evidence_json TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT INTO closing_recovery VALUES (?, ?, ?, ?, ?)", (client_id, *row)
            )
        return result
    except (sqlite3.Error, OSError, TypeError, ValueError, KeyError) as exc:
        if isinstance(exc, OpenIntentError):
            raise
        raise OpenIntentError(
            "closing recovery evidence could not be retained"
        ) from None
