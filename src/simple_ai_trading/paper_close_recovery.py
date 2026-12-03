"""Explicit accounting recovery for a retained Binance paper close."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import re
from typing import Literal

from .autonomous_control import (
    STATE_STOPPED,
    STATE_STOPPING,
    AutonomousControl,
    default_paper_journal_path,
)
from .binance_paper import (
    BinancePaperPositionReader,
    project_paper_close,
    read_binance_paper_journal,
)
from .paper_execution import PaperOrderIntent, PaperOrderSnapshot
from .position_transactions import position_transaction
from .positions import BOT_OWNER, ClosedTrade, PositionsStore

_ACCOUNTING_FIELDS = (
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
    "fees",
    "dry_run",
    "owner",
    "open_client_order_id",
    "exchange_status",
    "paper_open_intent_id",
    "paper_close_intent_id",
)


def _require_paper_stop(control: AutonomousControl) -> None:
    marker = control.read()
    timestamp = marker.get("ts_ms")
    if (
        marker.get("execution") != "paper"
        or marker.get("state") not in {STATE_STOPPING, STATE_STOPPED}
        or type(timestamp) is not int
        or timestamp <= 0
    ):
        raise ValueError("An existing paper Stop is required before applying recovery.")


def _accounting_receipt(source_sha256: str, trade: ClosedTrade) -> str:
    """Bind a recovered paper close's accounting to its reviewed source.

    Args:
        source_sha256: Digest of the reviewed position pair and terminal event.
        trade: Exact closed projection computed from the retained fill.

    Returns:
        SHA-256 of the versioned source and stable accounting fields.
    """
    body = {
        "schema_version": 2,
        "source_sha256": source_sha256,
        "accounting": {name: getattr(trade, name) for name in _ACCOUNTING_FIELDS},
    }
    return sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _matches_legacy_trade(
    trade: ClosedTrade,
    intent: PaperOrderIntent,
    event: PaperOrderSnapshot,
    opening: PaperOrderSnapshot,
    *,
    market_type: str,
) -> bool:
    """Verify the recoverable facts of a receipt written before accounting binding.

    Args:
        trade: Recorded local closed projection with a source-only receipt.
        intent: Original Bot-owned paper close intent.
        event: Verified terminal facts of the same close.
        opening: Retained order snapshot for the original paper lot.
        market_type: Product of the verified journal.

    Returns:
        True when the original identities, fills and recorded cash arithmetic agree.
    """
    quantity = float(event.cumulative_filled_quantity)
    exit_price = float(event.average_fill_price)
    entry_price = float(opening.average_fill_price)
    exit_fee = float(event.cumulative_fee_quote)
    if (
        trade.dry_run is not True
        or trade.owner != intent.owner
        or trade.market_type != market_type
        or trade.symbol != intent.symbol
        or trade.side != intent.outcome
        or trade.paper_open_intent_id != intent.parent_inventory_id
        or trade.exchange_status != event.state
        or trade.qty != quantity
        or trade.entry_price != entry_price
        or trade.exit_price != exit_price
        or trade.closed_at_ms != event.occurred_at_ms
        or not exit_fee <= trade.fees <= exit_fee + float(opening.cumulative_fee_quote)
    ):
        return False
    difference = (
        exit_price - entry_price if trade.side == "LONG" else entry_price - exit_price
    )
    realized = difference * quantity - trade.fees
    basis = entry_price * quantity
    return trade.realized_pnl == realized and trade.realized_pnl_pct == (
        realized / basis if basis > 0 else 0.0
    )


def apply_paper_close_recovery(
    store: PositionsStore,
    *,
    market_type: str,
    close_intent_id: str,
    expected_position_pair_sha256: str,
    expected_event_sha256: str,
) -> Literal["applied", "already_applied"]:
    """Apply one reviewed local paper fill without obtaining a new quote.

    Hold the original DuckDB journal read-only while verifying the
    evidence and writing the paired position projection under paper Stop.

    Args:
        store: Store rooted at the original autonomous paper profile.
        market_type: Binance product scope, either spot or futures.
        close_intent_id: Child close shown in the paper recovery report.
        expected_position_pair_sha256: Reviewed digest of both projections.
        expected_event_sha256: Reviewed digest of the retained fill event.

    Returns:
        applied when this call records the fill, or already_applied when
        the same reviewed evidence is already recorded.

    Raises:
        ValueError: Stop, journal integrity, reviewed evidence or the
            original position pair cannot be verified.
        OSError: The original storage cannot be read or written.
    """
    if market_type not in {"spot", "futures"}:
        raise ValueError("Binance paper market_type must be spot or futures")
    if not isinstance(close_intent_id, str) or not re.fullmatch(
        r"[A-Za-z0-9._:-]{1,128}", close_intent_id
    ):
        raise ValueError("Expected a paper close intent ID.")
    if not isinstance(expected_position_pair_sha256, str) or not re.fullmatch(
        r"[a-f0-9]{64}", expected_position_pair_sha256
    ):
        raise ValueError("Expected an exact position pair SHA-256.")
    if not isinstance(expected_event_sha256, str) or not re.fullmatch(
        r"[a-f0-9]{64}", expected_event_sha256
    ):
        raise ValueError("Expected an exact paper event SHA-256.")
    source_sha256 = sha256(
        f"{expected_position_pair_sha256}:{expected_event_sha256}:{close_intent_id}".encode(
            "ascii"
        )
    ).hexdigest()
    control = AutonomousControl(store.root / "state.json")
    _require_paper_stop(control)
    with read_binance_paper_journal(default_paper_journal_path(store.root)) as journal:
        reader = BinancePaperPositionReader(journal, market_type)
        with position_transaction(
            store.opening_intents, recover_prepared=False
        ) as snapshot:
            positions, closed = store.snapshot_from_transaction(snapshot)
            pair_sha = snapshot.snapshot_sha256
        report = reader.reconcile_snapshot(positions, closed, pair_sha)
        if not report.journal.ok:
            raise ValueError(
                "The retained paper execution journal failed integrity checks."
            )
        try:
            intent = journal.intent(close_intent_id)
            event = journal.current(close_intent_id)
        except KeyError:
            raise ValueError("The retained paper close event is unavailable.") from None
        if intent.venue != reader.venue or event.event_sha256 != expected_event_sha256:
            raise ValueError("The retained paper close event differs from the review.")
        applied = [t for t in closed if t.paper_close_intent_id == close_intent_id]
        if applied:
            if len(applied) == 1:
                (prior,) = applied
                if prior.paper_recovery_sha256 == source_sha256:
                    try:
                        opening = journal.current(intent.parent_inventory_id)
                    except KeyError:
                        opening = None
                    if opening is not None and _matches_legacy_trade(
                        prior, intent, event, opening, market_type=market_type
                    ):
                        return "already_applied"
                elif prior.paper_recovery_sha256 == _accounting_receipt(
                    source_sha256, prior
                ):
                    return "already_applied"
            raise ValueError(
                "The selected paper close already has a different projection."
            )
        if pair_sha != expected_position_pair_sha256:
            raise ValueError(
                "The position pair differs from the paper recovery review."
            )
        evidence = [
            item
            for item in report.retained_close_evidence
            if item.close_intent_id == close_intent_id
        ]
        if len(evidence) != 1:
            raise ValueError(
                "The retained paper close does not uniquely explain an open lot."
            )
        (witness,) = evidence
        expected_faults = {
            f"{reason}:{item.position_id}"
            for item in report.retained_close_evidence
            for reason in (
                "paper_position_quantity_mismatch",
                "paper_position_without_inventory",
            )
        }
        retained_closes = {
            item.close_intent_id for item in report.retained_close_evidence
        }
        projected_closes = {trade.paper_close_intent_id for trade in closed}
        if (
            not set(report.position_errors) <= expected_faults
            or set(report.journal.blocking_intent_ids)
            - retained_closes
            - projected_closes
        ):
            raise ValueError(
                "Other unresolved evidence prevents paper close application."
            )
        (position,) = [p for p in positions if p.id == witness.position_id]
        if (
            intent.parent_inventory_id != position.paper_open_intent_id
            or intent.owner != BOT_OWNER
            or intent.symbol != position.symbol
            or intent.outcome != position.side
            or intent.side != ("SELL" if position.side == "LONG" else "BUY")
            or event.state not in {"FILLED", "CLOSE_PENDING"}
            or not all(
                value.is_finite()
                for value in (
                    event.cumulative_filled_quantity,
                    event.average_fill_price,
                    event.cumulative_fee_quote,
                )
            )
            or event.cumulative_filled_quantity <= 0
            or event.average_fill_price <= 0
            or event.cumulative_fee_quote < 0
        ):
            raise ValueError(
                "The retained paper close facts differ from their owned lot."
            )
        trade = project_paper_close(
            position,
            opening_intent_id=intent.parent_inventory_id,
            close_intent_id=close_intent_id,
            filled_quantity=event.cumulative_filled_quantity,
            average_fill_price=event.average_fill_price,
            fee_quote=event.cumulative_fee_quote,
            execution_time_ms=event.occurred_at_ms,
            state=event.state,
            reason="retained paper close recovery",
        )
        _require_paper_stop(control)
        store.record_close_result(
            position,
            replace(
                trade, paper_recovery_sha256=_accounting_receipt(source_sha256, trade)
            ),
            expected_snapshot_sha256=expected_position_pair_sha256,
        )
        return "applied"
