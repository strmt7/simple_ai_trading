"""Apply retained close evidence once under ownerless Stop."""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
import sqlite3

from .binance_close_intents import (
    has_close_intent_table,
    validate_closing_client_id,
)
from .binance_close_recovery import (
    ClosingRecoveryEvidence,
    _ClosingIntent,
    _encode,
    _record,
    _selected_intent,
    _validate_retained,
)
from .binance_execution_scope import BinanceExecutionScope
from .binance_execution_storage import BinanceExecutionStorage
from .binance_open_intents import OpenIntentError
from .binance_open_recovery import (
    FuturesOpeningReceipt,
    futures_opening_receipt_for_close,
)
from .binance_owned_execution import _apply_close_order, close_trade_template
from .binance_runtime_control import BinanceRuntimeControl, RuntimeControlError
from .binance_spot_cash import (
    entry_cash_receipt,
    validate_spot_cash_record,
    verify_spot_close_identities,
)
from .binance_terminal_fills import terminal_spot_fill_rows
from .position_transactions import position_transaction
from .positions import (
    ClosedTrade,
    OpenPosition,
    PositionsStore,
    _refresh_learning_after_close,
)

_COLUMNS = (
    "client_id",
    "request_json",
    "source_sha256",
    "before_trade_json",
    "result_json",
    "application_sha256",
)
_PENDING_PAGE_SIZE = 64
_LOT_HISTORY_LIMIT = 64


@dataclass(frozen=True)
class ClosingApplicationResult:
    client_id: str
    terminal_status: str
    executed_quantity: str
    remaining_quantity: str
    inventory_applied: bool = True
    close_intent_resolved: bool = True
    rearmed: bool = False


@dataclass(frozen=True)
class FuturesLotHistory:
    """Exact quantity reconciliation from the retained local order chain."""

    prior_terminal_orders: int
    prior_execution: Fraction
    remaining_quantity: Fraction
    history_sha256: str
    prior_receipts: tuple[ClosingRecoveryEvidence, ...] = ()
    required_income_window: tuple[int, int] | None = None


@dataclass(frozen=True)
class ClosingRecoveryInspection:
    recovery_sha256: str | None
    local_intent_state: str
    application_recorded: bool
    request_sha256: str
    symbol: str
    terminal_evidence: ClosingRecoveryEvidence | None = None
    futures_opening_receipt: FuturesOpeningReceipt | None = None
    futures_lot_history: FuturesLotHistory | None = None


def pending_closing_client_ids(
    store: PositionsStore,
    *,
    scope: BinanceExecutionScope,
    after_client_id: str | None = None,
) -> tuple[tuple[str, ...], str | None]:
    """Read one bounded page of unresolved closing order identities.

    Args:
        store: Original local profile that owns the execution journal.
        scope: Original endpoint, market and account identity retained by the journal.
        after_client_id: Exclusive binary-order cursor from a prior page.

    Returns:
        Closing client IDs in binary order and the next cursor, or None
        when the page reaches the end.

    Raises:
        OpenIntentError: The cursor, scope or retained selection could
            not be verified.
    """
    cursor = (
        validate_closing_client_id(after_client_id)
        if after_client_id is not None
        else None
    )
    try:
        with closing(store.opening_intents._connect()) as connection:
            connection.execute("BEGIN")
            store.opening_intents._bind_scope(connection, scope)
            if not has_close_intent_table(connection):
                return (), None
            query = "SELECT client_id, state FROM close_intent WHERE state IS NOT 'RECORDED' "
            parameters: tuple[str | int, ...] = (_PENDING_PAGE_SIZE + 1,)
            if cursor is not None:
                query += "AND client_id COLLATE BINARY > ? "
                parameters = (cursor, *parameters)
            rows = connection.execute(
                query + "ORDER BY client_id COLLATE BINARY LIMIT ?",
                parameters,
            ).fetchall()
            client_ids = tuple(validate_closing_client_id(row[0]) for row in rows)
            if len(set(client_ids)) != len(client_ids) or any(
                state != "UNKNOWN" for _, state in rows
            ):
                raise OpenIntentError("unresolved closing selection is inconsistent")
            page = client_ids[:_PENDING_PAGE_SIZE]
            return page, page[-1] if len(client_ids) > _PENDING_PAGE_SIZE else None
    except (sqlite3.Error, OSError, TypeError, ValueError) as exc:
        if isinstance(exc, OpenIntentError):
            raise
        raise OpenIntentError("unresolved closing selection is unavailable") from None


@dataclass(frozen=True)
class _Source:
    position: OpenPosition
    request: str
    state: str
    order: dict
    evidence: ClosingRecoveryEvidence
    digest: str


def _source_from_retained(
    intent: _ClosingIntent,
    scope: BinanceExecutionScope,
    client_id: str,
    record: tuple | None,
) -> _Source:
    """Bind retained terminal evidence and its digest to the selected close."""
    if record is None:
        raise OpenIntentError("exact retained terminal closing evidence is required")
    order, evidence = _validate_retained(
        intent.position, scope, client_id, intent.request, record
    )
    digest = hashlib.sha256(_encode(record).encode()).hexdigest()
    return _Source(
        intent.position, intent.request, intent.state, order, evidence, digest
    )


def _source(
    connection: sqlite3.Connection,
    store: PositionsStore,
    scope: BinanceExecutionScope,
    client_id: str,
) -> _Source:
    """Read the exact close and terminal receipt in the caller's snapshot."""
    intent = _selected_intent(connection, store, scope, client_id)
    if intent is None:
        raise OpenIntentError("exact closing intent is required for application")
    return _source_from_retained(
        intent, scope, client_id, _record(connection, client_id)
    )


def _futures_lot_history(
    connection: sqlite3.Connection,
    store: PositionsStore,
    scope: BinanceExecutionScope,
    selected: _Source,
    opening: FuturesOpeningReceipt,
) -> FuturesLotHistory | None:
    """Reconcile one retained USD-M order chain in the caller's snapshot.

    Args:
        connection: Read snapshot used for the selected recovery evidence.
        store: Original position store and execution journal.
        scope: Verified enrolled USD-M execution scope.
        selected: Exact terminal close currently inspected.
        opening: Matched retained receipt for that close's original opening.

    Returns:
        Exact local receipt consumption and residual quantity, or None when
        the order chain cannot be reconciled. The chain is receipt evidence.
        Ledger application and account cash attribution remain separate.
    """
    current = selected.evidence.execution
    previous_end = opening.order_updated_at_ms
    if previous_end is None:
        return None
    try:
        siblings = connection.execute(
            "SELECT client_id FROM close_intent WHERE position_id=? AND client_id!=? LIMIT ?",
            (selected.position.id, selected.evidence.client_id, _LOT_HISTORY_LIMIT + 1),
        ).fetchall()
        if len(siblings) > _LOT_HISTORY_LIMIT:
            return None
        prior = []
        opening_ids = (opening.client_order_id, opening.exchange_order_id)
        for (client_id,) in siblings:
            sibling = _source(connection, store, scope, client_id)
            sibling_execution = sibling.evidence.execution
            if sibling_execution.order.created_at_ms > current.order.updated_at_ms:
                continue
            position = sibling.position
            if (
                sibling.state != "RECORDED"
                or (position.open_client_order_id, position.open_exchange_order_id)
                != opening_ids
                or (position.symbol, position.side)
                != (selected.position.symbol, selected.position.side)
                or sibling_execution.order.created_at_ms >= current.order.created_at_ms
            ):
                return None
            prior.append(sibling)

        prior.sort(key=lambda item: item.evidence.execution.order.created_at_ms)
        sources = (*prior, selected)
        full_quantity = remaining = Fraction(opening.filled_quantity)
        margin_asset = opening.margin_asset or current.futures_margin_asset
        order_ids = {opening.exchange_order_id}
        trade_ids = {trade_id for trade_id, _, _ in opening.commissions_by_trade}
        previous_start = None
        for source in sources:
            execution = source.evidence.execution
            order = execution.order
            new_trades = {fill.trade_id for fill in execution.fills}
            reported_asset = execution.futures_margin_asset
            if (
                order.order_id in order_ids
                or trade_ids.intersection(new_trades)
                or Fraction(order.original_quantity) != remaining
                or previous_end > order.created_at_ms
                or previous_start == order.created_at_ms
                or margin_asset is not None
                and reported_asset is not None
                and margin_asset != reported_asset
            ):
                return None
            previous_start = order.created_at_ms
            previous_end = order.updated_at_ms
            margin_asset = margin_asset or reported_asset
            order_ids.add(order.order_id)
            trade_ids.update(new_trades)
            remaining -= Fraction(execution.executed_quantity)
        identity = {
            "schema_version": 1,
            "execution_scope_sha256": scope.digest(),
            "opening_recovery_sha256": opening.recovery_sha256,
            "closing_recovery_sha256s": [source.digest for source in sources],
        }
        opening_start = opening.order_created_at_ms
        return FuturesLotHistory(
            len(prior),
            full_quantity - remaining - Fraction(current.executed_quantity),
            remaining,
            hashlib.sha256(_encode(identity).encode()).hexdigest(),
            tuple(source.evidence for source in prior),
            required_income_window=(
                (opening_start, current.order.updated_at_ms)
                if opening_start is not None
                else None
            ),
        )
    except (sqlite3.Error, OSError, KeyError, TypeError, ValueError, ArithmeticError):
        # Keep the selected receipt inspectable when adjacent records are unavailable.
        return None


def closing_recovery_sha256(
    store: PositionsStore, *, scope: BinanceExecutionScope, client_id: str
) -> str:
    """Read the digest for one exact retained terminal close.

    Args:
        store: Original local profile that owns the execution journal.
        scope: Verified execution scope for the retained closing intent.
        client_id: Exact bot-owned closing client order identity.

    Returns:
        Lowercase SHA-256 digest of the retained application evidence.

    Raises:
        OpenIntentError: The closing intent or evidence is unavailable
            or conflicts with the original scope.
    """
    try:
        with closing(store.opening_intents._connect()) as connection:
            connection.execute("BEGIN")
            return _source(connection, store, scope, client_id).digest
    except (sqlite3.Error, OSError, TypeError, ValueError, KeyError) as exc:
        if isinstance(exc, OpenIntentError):
            raise
        raise OpenIntentError("closing application evidence is unavailable") from None


def inspect_closing_recovery(
    store: PositionsStore, *, scope: BinanceExecutionScope, client_id: str
) -> ClosingRecoveryInspection:
    """Inspect one exact closing intent in a local read snapshot.

    Args:
        store: Original local profile that owns the execution journal.
        scope: Verified execution scope for the retained closing intent.
        client_id: Exact bot-owned closing client order identity.

    Returns:
        Request identity, current intent state and any verified terminal
        evidence and application status. A filled USD-M close may also include
        its matching original opening receipt and local terminal lot history.

    Raises:
        OpenIntentError: The selection or retained evidence is unavailable
            or conflicts with an existing receipt.
    """
    try:
        with closing(store.opening_intents._connect()) as connection:
            connection.execute("BEGIN")
            intent = _selected_intent(connection, store, scope, client_id)
            if intent is None:
                raise OpenIntentError("exact closing intent is required for inspection")
            application = _application_record(connection, client_id)
            record = _record(connection, client_id)
            request_digest = hashlib.sha256(intent.request.encode("utf-8")).hexdigest()
            if intent.state == "UNKNOWN" and record is None:
                if application is not None:
                    raise OpenIntentError("application receipt lacks terminal evidence")
                return ClosingRecoveryInspection(
                    None,
                    intent.state,
                    False,
                    request_digest,
                    intent.position.symbol,
                )
            source = _source_from_retained(intent, scope, client_id, record)
            if application is not None:
                _require_close_application_source(source)
                if _recorded_projection(source, client_id, application) is None:
                    raise OpenIntentError(
                        "application receipt conflicts with retained evidence"
                    )
            opening_receipt = futures_opening_receipt_for_close(
                connection,
                store.opening_intents,
                scope=scope,
                position=intent.position,
                closing_evidence=source.evidence.execution,
            )
            lot_history = (
                _futures_lot_history(connection, store, scope, source, opening_receipt)
                if opening_receipt is not None
                else None
            )
            return ClosingRecoveryInspection(
                source.digest,
                source.state,
                application is not None,
                request_digest,
                source.position.symbol,
                terminal_evidence=source.evidence,
                futures_opening_receipt=opening_receipt,
                futures_lot_history=lot_history,
            )
    except (
        sqlite3.Error,
        OSError,
        TypeError,
        ValueError,
        KeyError,
        ArithmeticError,
    ) as exc:
        if isinstance(exc, OpenIntentError):
            raise
        raise OpenIntentError("closing application inspection is unavailable") from None


def _previous_fills(source: _Source, prior: ClosedTrade) -> None:
    original = source.position
    for field in (
        "id",
        "symbol",
        "market_type",
        "side",
        "owner",
        "dry_run",
        "entry_price",
        "leverage",
        "opened_at_ms",
        "open_client_order_id",
        "open_exchange_order_id",
        "spot_entry_cash_receipt",
        "spot_gross_entry_quantity",
        "spot_entry_base_commission",
    ):
        if getattr(prior, field) != getattr(original, field):
            raise OpenIntentError("previous close differs from its original lot")
    validate_spot_cash_record(prior)
    execution = source.evidence.execution
    if prior.close_exchange_order_id != execution.order.order_id:
        raise OpenIntentError("previous close belongs to a different exchange order")
    terminal = {fill.trade_id: fill for fill in execution.fills}
    seen = set()
    for fill in json.loads(prior.spot_close_cash_receipt)["fills"]:
        identity = str(fill.get("tradeId", ""))
        observed = terminal.get(identity)
        if observed is None or identity in seen:
            raise OpenIntentError("previous close fill lineage is unresolved")
        seen.add(identity)
        for field, expected in (
            ("qty", observed.quantity),
            ("price", observed.price),
            ("commission", observed.commission),
        ):
            if Fraction(fill[field]) != Fraction(expected):
                raise OpenIntentError(
                    "previous close fill conflicts with terminal evidence"
                )
        if fill["commissionAsset"] != observed.commission_asset:
            raise OpenIntentError("previous close commission asset changed")


def _require_close_application_source(source: _Source) -> None:
    """Verify prerequisites that depend only on the retained close source.

    Args:
        source: Exact scoped request and terminal evidence.

    Returns:
        None when the source can proceed to ledger checks.

    Raises:
        OpenIntentError: This source lacks the required native cash or lot evidence.
    """
    original = source.position
    if original.market_type == "spot":
        if original.dry_run is not False or entry_cash_receipt(original) is None:
            raise OpenIntentError(
                "application requires an original native Spot cash receipt"
            )
    elif source.evidence.execution.executed_quantity != "0":
        raise OpenIntentError("USD-M fills require qualified cash and lot accounting")


def _projection(
    source: _Source, client_id: str, prior: ClosedTrade | None
) -> tuple[ClosedTrade | None, OpenPosition | None, ClosingApplicationResult]:
    """Project the ledger effects of a source that passed application admission.

    Args:
        source: Exact scoped request and admitted terminal evidence.
        client_id: Owned closing order ID from the selected request.
        prior: Existing partial projection for the same close, if present.

    Returns:
        The cumulative close, remaining position and application result.

    Raises:
        OpenIntentError: The earlier ledger projection conflicts with the receipt.
    """
    original = source.position
    execution = source.evidence.execution
    if prior is not None:
        if execution.executed_quantity == "0":
            raise OpenIntentError(
                "zero terminal execution conflicts with recorded close"
            )
        if prior.close_client_order_id != client_id:
            raise OpenIntentError("previous close client identity changed")
        _previous_fills(source, prior)
    if execution.executed_quantity == "0":
        cumulative, remaining = None, original
    else:
        order = dict(source.order)
        order["fills"] = terminal_spot_fill_rows(execution)
        template = replace(
            close_trade_template(
                original, original.entry_price, "terminal-close-recovery"
            ),
            closed_at_ms=execution.order.updated_at_ms,
        )
        cumulative = _apply_close_order(template, order, client_id)
        validate_spot_cash_record(cumulative)
        remaining = PositionsStore.close_result_remainder(original, cumulative)
    result = ClosingApplicationResult(
        client_id,
        execution.order.status,
        execution.executed_quantity,
        "0" if remaining is None else str(remaining.qty),
        inventory_applied=original.market_type == "spot",
    )
    return cumulative, remaining, result


def _application_record(
    connection: sqlite3.Connection, client_id: str
) -> tuple[str, str, str, str, str] | None:
    """Read the exact committed close application from a journal snapshot.

    Args:
        connection: Caller-owned transaction on the original execution journal.
        client_id: Exact owned closing order ID.

    Returns:
        The original request, source digest, prior projection, result and
        verified application digest, or None when no receipt exists.

    Raises:
        OpenIntentError: The application schema, identity or checksum conflicts.
    """
    columns = tuple(
        row[1] for row in connection.execute("PRAGMA table_info(closing_application)")
    )
    if not columns:
        return None
    if columns != _COLUMNS:
        raise OpenIntentError("closing application schema is not recognized")
    rows = connection.execute(
        "SELECT request_json, source_sha256, before_trade_json, result_json, application_sha256 FROM closing_application WHERE client_id=? LIMIT 2",
        (client_id,),
    ).fetchall()
    if len(rows) > 1:
        raise OpenIntentError("closing application identity is ambiguous")
    if (
        rows
        and hashlib.sha256(_encode(rows[0][:-1]).encode()).hexdigest() != rows[0][-1]
    ):
        raise OpenIntentError("closing application checksum conflicts with its receipt")
    return rows[0] if rows else None


def _recorded_projection(
    source: _Source, client_id: str, application: tuple[str, str, str, str, str]
) -> tuple[ClosedTrade | None, ClosingApplicationResult] | None:
    """Reconstruct a committed close result from its bound source and receipt.

    Args:
        source: Exact scoped request and admitted terminal evidence.
        client_id: Owned closing order ID from the selected request.
        application: Committed application row with its integrity check verified.

    Returns:
        Cumulative close and result expected in the committed position pair,
        or None when the receipt disagrees with the source or reconstructed result.
    """
    request, digest, before, encoded, _ = application
    if source.state != "RECORDED" or (request, digest) != (
        source.request,
        source.digest,
    ):
        return None
    prior = None if before == "null" else ClosedTrade(**json.loads(before))
    cumulative, _, result = _projection(source, client_id, prior)
    if encoded != _encode(asdict(result)):
        return None
    return cumulative, result


def apply_closing_recovery(
    store: PositionsStore,
    *,
    client_id: str,
    scope: BinanceExecutionScope,
    expected_recovery_sha256: str,
    control: BinanceRuntimeControl,
    execution_enrollment_path: Path | None = None,
) -> ClosingApplicationResult:
    """Reconcile a retained Spot close or zero-fill USD-M close under Stop.

    Spot application replaces a matching partial projection and commits paired
    redo with the receipt and resolved intent. Zero-fill USD-M resolution
    commits the receipt and resolved intent against the original owned lot.
    Feedback refresh follows the committed placement of the receipt.

    Args:
        store: Original position and execution journal profile.
        client_id: Exact owned closing client order ID.
        scope: Enrolled market and account identity for the original intent.
        expected_recovery_sha256: Digest returned by the prior inspection.
        control: Binance controller for that profile with durable Stop latched.
        execution_enrollment_path: Existing execution enrollment path when it
            differs from the profile default.

    Returns:
        Recorded application receipt, including terminal amount and local
        inventory status. A retry of the same applied evidence returns it again.

    Raises:
        OpenIntentError: Scoped source, state or application evidence could
            not be verified or committed.
    """
    validate_closing_client_id(client_id)
    if (
        not isinstance(scope, BinanceExecutionScope)
        or not isinstance(control, BinanceRuntimeControl)
        or not isinstance(expected_recovery_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_recovery_sha256) is None
    ):
        raise OpenIntentError(
            "closing application requires exact Spot scope or USD-M scope and evidence digest"
        )
    binding = BinanceExecutionStorage(
        store.opening_intents, control, execution_enrollment_path
    )
    try:
        with control.stopped_recovery_guard():
            binding.verify(scope=scope)
            source: _Source
            recorded: tuple[ClosedTrade | None, ClosingApplicationResult] | None = None

            def verify_source(connection: sqlite3.Connection) -> None:
                nonlocal source, recorded
                source = _source(connection, store, scope, client_id)
                if source.digest != expected_recovery_sha256:
                    raise OpenIntentError(
                        "closing evidence differs from the inspected digest"
                    )
                _require_close_application_source(source)
                application = _application_record(connection, client_id)
                if application is not None:
                    recorded = _recorded_projection(source, client_id, application)
                    if recorded is None:
                        raise OpenIntentError(
                            "retained closing application conflicts with accounting"
                        )
                elif source.state != "UNKNOWN":
                    raise OpenIntentError("recorded closing has no application receipt")

            with position_transaction(
                store.opening_intents,
                write=True,
                create=False,
                before_recovery=verify_source,
            ) as transaction:
                connection = transaction.connection
                opens = store._open_entries(
                    store._decode(transaction.read(store.open_path), strict=True),
                    strict=True,
                )
                closed = store._closed_entries(
                    store._decode(transaction.read(store.ledger_path), strict=True),
                    strict=True,
                )
                matches = [
                    trade
                    for trade in closed
                    if trade.close_client_order_id == client_id
                ]
                if len(matches) > 1:
                    raise OpenIntentError(
                        "multiple closing projections require independent reconciliation"
                    )
                if recorded is not None:
                    cumulative, result = recorded
                    if matches != ([] if cumulative is None else [cumulative]):
                        raise OpenIntentError(
                            "retained closing application conflicts with accounting"
                        )
                else:
                    prior = matches[0] if matches else None
                    cumulative, remaining, result = _projection(
                        source, client_id, prior
                    )
                    expected = (
                        source.position
                        if prior is None
                        else store.close_result_remainder(source.position, prior)
                    )
                    if [item for item in opens if item.id == source.position.id] != (
                        [] if expected is None else [expected]
                    ):
                        raise OpenIntentError(
                            "owned inventory changed before closing application"
                        )
                    if source.position.market_type == "spot":
                        execution = source.evidence.execution
                        verify_spot_close_identities(
                            chain(opens, closed),
                            transaction=transaction,
                            symbol=source.position.symbol,
                            order_id=execution.order.order_id,
                            trade_ids={fill.trade_id for fill in execution.fills},
                            prior=prior,
                        )
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS closing_application (client_id TEXT PRIMARY KEY, request_json TEXT NOT NULL, source_sha256 TEXT NOT NULL, before_trade_json TEXT NOT NULL, result_json TEXT NOT NULL, application_sha256 TEXT NOT NULL)"
                    )
                    receipt = (
                        source.request,
                        source.digest,
                        _encode(None if prior is None else asdict(prior)),
                        _encode(asdict(result)),
                    )
                    connection.execute(
                        "INSERT INTO closing_application VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            client_id,
                            *receipt,
                            hashlib.sha256(_encode(receipt).encode()).hexdigest(),
                        ),
                    )
                    changed = connection.execute(
                        "UPDATE close_intent SET state='RECORDED' WHERE client_id=? AND request_json=? AND state='UNKNOWN'",
                        (client_id, source.request),
                    )
                    if changed.rowcount != 1:
                        raise OpenIntentError(
                            "closing changed before application commit"
                        )
                    if result.inventory_applied:
                        after_open = [
                            item for item in opens if item.id != source.position.id
                        ]
                        if remaining is not None:
                            after_open.append(remaining)
                        after_closed = [
                            item
                            for item in closed
                            if item.close_client_order_id != client_id
                        ]
                        if cumulative is not None:
                            after_closed.append(cumulative)
                        after_closed.sort(
                            key=lambda item: (
                                item.closed_at_ms,
                                item.id,
                                item.close_client_order_id,
                            )
                        )
                        transaction.replace(
                            {
                                store.open_path.name: store._encode(
                                    [asdict(item) for item in after_open]
                                ),
                                store.ledger_path.name: store._encode(
                                    [item.ledger_payload() for item in after_closed]
                                ),
                            }
                        )
    except (
        RuntimeControlError,
        sqlite3.Error,
        OSError,
        TypeError,
        ValueError,
        KeyError,
        ArithmeticError,
    ) as exc:
        if isinstance(exc, OpenIntentError):
            raise
        raise OpenIntentError(
            "closing application could not complete; inspect retained state"
        ) from None
    if result.inventory_applied:
        _refresh_learning_after_close(store)
    return result


def apply_spot_closing_recovery(
    store: PositionsStore,
    *,
    client_id: str,
    scope: BinanceExecutionScope,
    expected_recovery_sha256: str,
    control: BinanceRuntimeControl,
    execution_enrollment_path: Path | None = None,
) -> ClosingApplicationResult:
    """Apply a retained Spot closing result while durable Stop holds.

    Args:
        store: Original position and execution journal profile.
        client_id: Exact owned closing client order ID.
        scope: Original enrolled Spot scope for the close.
        expected_recovery_sha256: Digest returned by prior inspection.
        control: Binance controller bound to the stopped profile.
        execution_enrollment_path: Original enrollment location when it
            differs from the profile default.

    Returns:
        Authoritative application receipt, including on an exact retry.

    Raises:
        OpenIntentError: The Spot scope, Stop state or recovery evidence
            could not be verified or applied.
    """
    validate_closing_client_id(client_id)
    if not isinstance(scope, BinanceExecutionScope) or scope.market_type != "spot":
        raise OpenIntentError(
            "closing application requires exact Spot scope and evidence digest"
        )
    return apply_closing_recovery(
        store,
        client_id=client_id,
        scope=scope,
        expected_recovery_sha256=expected_recovery_sha256,
        control=control,
        execution_enrollment_path=execution_enrollment_path,
    )
