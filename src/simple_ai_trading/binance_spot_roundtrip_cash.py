"""Value completed paired Spot cash and outstanding fees in their enrolled units."""

from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from itertools import chain
from typing import TYPE_CHECKING

from .assets import symbol_base_for_supported_quote
from .binance_open_intents import OpenIntentError
from .binance_spot_cash import spot_trade_facts
from .binance_spot_roundtrip_intents import (
    SpotRoundtripRequest,
    _native_ids,
    _order_event_ms,
    _require_distinct_legs,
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


def _ordinary_identities(snapshot: tuple[list[OpenPosition], list[ClosedTrade]]):
    orders, trades = set(), set()
    for lot in chain(*snapshot):
        if lot.dry_run is not False or lot.market_type.strip().lower() != "spot":
            continue
        symbol = lot.symbol.strip().upper()
        for field in ("open_exchange_order_id", "close_exchange_order_id"):
            if order_id := getattr(lot, field, ""):
                orders.add((symbol, order_id))
        for field in ("spot_entry_cash_receipt", "spot_close_cash_receipt"):
            trades.update(
                (symbol, identity)
                for identity in spot_trade_facts(getattr(lot, field, ""))
            )
    return orders, trades


def paired_cash_history(
    journal: BinanceOpenIntentJournal,
    transaction: PositionTransaction,
    snapshot: tuple[list[OpenPosition], list[ClosedTrade]],
) -> tuple[QuoteCashSettlement, ...]:
    """Bind each settlement once to the same journal, snapshot and native identities."""
    connection = transaction.connection
    if connection is None:
        return ()
    records = completed_roundtrips(connection)
    first = next(records, None)
    if first is None:
        return ()
    scope = asdict(journal._original_scope(connection))
    seen_orders, seen_trades = _ordinary_identities(snapshot)
    result = []
    for request, record in chain((first,), records):
        if record["scope"] != scope:
            raise OpenIntentError("paired Spot cash belongs to another execution scope")
        movements = roundtrip_movements(request, record)
        settled = matched_cash_settlement(request, record, movements)
        for order in (record["first"], record["second"]):
            order_id, trade_ids = _native_ids(order)
            identity = (request.symbol, order_id)
            trades = {(request.symbol, item) for item in trade_ids}
            if identity in seen_orders or not trades.isdisjoint(seen_trades):
                raise OpenIntentError(
                    "paired Spot cash reuses a recorded native identity"
                )
            seen_orders.add(identity)
            seen_trades.update(trades)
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
    settlements = paired_cash_history(journal, transaction, snapshot)
    connection = transaction.connection
    active = roundtrip_pending(connection) if connection is not None else None
    if active is None:
        return settlements, Fraction(0)
    if active["scope"] != asdict(journal._original_scope(connection)):
        raise OpenIntentError(
            "active paired Spot cash belongs to another execution scope"
        )
    fees = roundtrip_commissions(active)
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
