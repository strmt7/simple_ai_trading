"""Durable terminal observations; unresolved admission is deliberately retained."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

from .binance_execution_scope import BinanceExecutionScope
from .binance_execution_payloads import encode_execution_payloads
from .binance_open_intents import BinanceOpenIntentJournal, OpenIntentError
from .binance_terminal_fills import (
    TerminalFillEvidence,
    terminal_fill_evidence_payload,
    validate_terminal_fills,
    validate_terminal_order,
)
from .positions import OpenPosition

if TYPE_CHECKING:
    from .api import BinanceClient


_COLUMNS = ("client_id", "request_json", "order_json", "trades_json", "evidence_json")


@dataclass(frozen=True)
class OpeningRecoveryInspection:
    scope: BinanceExecutionScope
    client_order_id: str | None = None
    symbol: str | None = None
    request_sha256: str | None = None
    recovery_sha256: str | None = None
    terminal_evidence: TerminalFillEvidence | None = None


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


def inspect_opening_recovery(
    journal: BinanceOpenIntentJournal,
) -> OpeningRecoveryInspection:
    """Observe the original request and any terminal receipt in one local snapshot."""
    try:
        with closing(journal._connect()) as connection:
            connection.execute("BEGIN")
            scope = journal._original_scope(connection)
            pending = journal._pending_request(connection, scope=scope)
            if pending is None:
                return OpeningRecoveryInspection(scope)
            position, request = pending
            client_id = position.open_client_order_id
            record = _read_record(connection, client_id)
            if record is None:
                evidence, recovery_digest = None, None
            else:
                evidence = _validate_retained(position, scope, request, record)
                recovery_digest = sha256(_encode(record).encode()).hexdigest()
            return OpeningRecoveryInspection(
                scope=scope,
                client_order_id=client_id,
                symbol=position.symbol,
                request_sha256=sha256(request.encode()).hexdigest(),
                recovery_sha256=recovery_digest,
                terminal_evidence=evidence,
            )
    except OpenIntentError:
        raise
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError):
        raise OpenIntentError("opening recovery inspection is unavailable") from None


def collect_opening_recovery(
    client: BinanceClient,
    journal: BinanceOpenIntentJournal,
    *,
    expected_request_sha256: str | None = None,
) -> TerminalFillEvidence | None:
    """Query only the pending owned order, retain exact evidence, never submit/rearm."""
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
