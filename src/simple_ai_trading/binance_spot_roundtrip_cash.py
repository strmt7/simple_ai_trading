"""Value completed paired Spot cash and outstanding fees in their enrolled units."""

from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from itertools import chain
from typing import TYPE_CHECKING

from .assets import symbol_base_for_supported_quote
from .binance_open_intents import OpenIntentError
from .binance_spot_cash import recorded_spot_identities
from .binance_spot_roundtrip_intents import (
    SpotRoundtripRequest,
    _order_event_ms,
    _paired_identities,
    _require_distinct_legs,
    _require_unclaimed,
    completed_roundtrips,
    roundtrip_commissions,
    roundtrip_movements,
    roundtrip_pending,
)
from .capital_drawdown import QuoteCashSettlement

if TYPE_CHECKING:
    from .binance_open_intents import BinanceOpenIntentJournal
    from .position_transactions import PositionTransaction
    from .positions import ClosedTrade, OpenPosition


def matched_cash_settlement(
    request: SpotRoundtripRequest, record: dict, movements: dict[str, Fraction]
) -> QuoteCashSettlement:
    """Qualify cash when the pair restored every other explicitly allocated unit."""
    if record["phase"] != "COMPLETE":
        raise OpenIntentError("paired Spot cash requires a completed operation")
    if any(change for asset, change in movements.items() if asset != request.quote):
        raise OpenIntentError("paired Spot cash has residual nonquote asset movements")
    first, second = record["first"], record["second"]
    _require_distinct_legs(first, second)
    if any("tradeId" not in row for leg in (first, second) for row in leg["fills"]):
        raise OpenIntentError("paired Spot cash requires identified native fills")
    opened, closed = _order_event_ms(first), _order_event_ms(second)
    if (
        opened is None
        or closed is None
        or second.get("time", closed) < opened
        or closed < opened
    ):
        raise OpenIntentError(
            "paired Spot cash requires chronological native terminal times"
        )
    return QuoteCashSettlement(request.symbol, opened, closed, movements[request.quote])


def paired_cash_history(
    journal: BinanceOpenIntentJournal,
    transaction: PositionTransaction,
    snapshot: tuple[list[OpenPosition], list[ClosedTrade]],
    *,
    pending: dict | None = None,
) -> tuple[QuoteCashSettlement, ...]:
    """Bind each settlement once to the same journal, snapshot and native identities."""
    connection = transaction.connection
    if connection is None:
        return ()
    records = completed_roundtrips(connection)
    first = next(records, None)
    pending_ids = _paired_identities(pending) if pending is not None else set()
    if first is None and not pending_ids:
        return ()
    scope = asdict(journal._original_scope(connection))
    occupied = recorded_spot_identities(chain(*snapshot))
    _require_unclaimed(pending_ids, occupied)
    occupied.update(pending_ids)
    result = []
    for request, record in chain((first,) if first is not None else (), records):
        if record["scope"] != scope:
            raise OpenIntentError("paired Spot cash belongs to another execution scope")
        movements = roundtrip_movements(request, record)
        settled = matched_cash_settlement(request, record, movements)
        identities = _paired_identities(record)
        _require_unclaimed(identities, occupied)
        occupied.update(identities)
        result.append(settled)
    return tuple(result)


def paired_cash_for_policy(
    journal: BinanceOpenIntentJournal,
    transaction: PositionTransaction,
    snapshot: tuple[list[OpenPosition], list[ClosedTrade]],
    *,
    symbol: str,
) -> tuple[tuple[QuoteCashSettlement, ...], Fraction]:
    """Reserve already paid quote fees while the pair is still open."""
    connection = transaction.connection
    active = roundtrip_pending(connection) if connection is not None else None
    if active is not None and active["scope"] != asdict(
        journal._original_scope(connection)
    ):
        raise OpenIntentError(
            "active paired Spot cash belongs to another execution scope"
        )
    settlements = paired_cash_history(journal, transaction, snapshot, pending=active)
    fees = roundtrip_commissions(active) if active is not None else {}
    if not fees:
        return settlements, Fraction(0)
    base = symbol_base_for_supported_quote(symbol)
    quote = symbol[len(base) :] if base else ""
    if fees.keys() != {quote} or not symbol_base_for_supported_quote(
        active["request"]["symbol"], quote
    ):
        raise OpenIntentError(
            "active paired Spot fees require valuation in the policy quote asset"
        )
    return settlements, fees[quote]
