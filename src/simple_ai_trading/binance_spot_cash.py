"""Receipt-derived Spot realized cash PnL, without guessed fee conversions.

Exact rational lot allocation avoids cumulative partial-close rounding. The
existing float fields are checked projections, not an account balance ledger.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import TYPE_CHECKING

from .assets import SUPPORTED_MAJOR_BASE_ASSETS, symbol_base_for_supported_quote
from .binance_acknowledgements import acknowledged_fill
from .binance_open_intents import OpenIntentError
from .binance_spot_receipts import (
    SPOT_TERMINAL_FILL_STATUSES,
    SPOT_TERMINAL_PARTIAL_STATUSES,
    native_spot_entry_net,
)
from .binance_terminal_fills import _decimal, execution_id
from .positions import _finite_ledger_number

if TYPE_CHECKING:
    from .position_transactions import PositionTransaction
    from .positions import ClosedTrade, OpenPosition

_ORDER_FIELDS = (
    "symbol",
    "side",
    "type",
    "status",
    "orderId",
    "clientOrderId",
    "executedQty",
    "origQty",
    "cummulativeQuoteQty",
    "fills",
)
_FILL_FIELDS = ("qty", "price", "commission", "commissionAsset", "tradeId", "quoteQty")
_SELL_RECEIPT_STATUSES = SPOT_TERMINAL_FILL_STATUSES | {"PARTIALLY_FILLED"}


def spot_trade_facts(encoded: str) -> dict[str, tuple[Decimal, Decimal, str, Decimal]]:
    """Return the identified fills of a validated native Spot cash receipt.

    Args:
        encoded: Canonical receipt JSON, or an empty string when absent.

    Returns:
        Fills keyed by native trade ID, with base quantity, quote price,
        commission asset and commission amount for each fill.
    """
    if not encoded:
        return {}
    return {
        execution_id(row["tradeId"]): (
            Decimal(row["qty"]),
            Decimal(row["price"]),
            row["commissionAsset"],
            Decimal(row["commission"]),
        )
        for row in json.loads(encoded)["fills"]
        if "tradeId" in row
    }


def recorded_spot_identities(
    inventory: Iterable[OpenPosition | ClosedTrade],
) -> set[tuple[str, str, str]]:
    """Collect native order and trade identities on ordinary live Spot lots.

    Args:
        inventory: Open positions and closed trades from the local projection.

    Returns:
        Tuples of symbol, identity kind and recorded exchange identifier.
    """
    identities = set()
    for lot in inventory:
        if lot.dry_run is not False or lot.market_type.strip().lower() != "spot":
            continue
        symbol = lot.symbol.strip().upper()
        for field in ("open_exchange_order_id", "close_exchange_order_id"):
            if order_id := getattr(lot, field, ""):
                identities.add((symbol, "order", order_id))
        for field in ("spot_entry_cash_receipt", "spot_close_cash_receipt"):
            identities.update(
                (symbol, "trade", trade_id)
                for trade_id in spot_trade_facts(getattr(lot, field, ""))
            )
    return identities


def verify_spot_open_identities(
    inventory: Iterable[OpenPosition | ClosedTrade],
    opening: OpenPosition,
    *,
    transaction: PositionTransaction,
    prior: OpenPosition | None = None,
) -> None:
    """Verify one native Spot buy is assigned to one local lot.

    Args:
        inventory: Existing open positions and closed trades to check.
        opening: Opening position with the proposed order and fill identities.
        transaction: Local transaction covering the paired ownership projections.
        prior: Existing copy of the exact lot being reconciled, if present.

    Raises:
        OpenIntentError: A local or paired claim conflicts with the opening.
    """
    from .binance_spot_roundtrip_intents import verify_ordinary_spot_ownership

    symbol = opening.symbol.strip().upper()
    order_id = opening.open_exchange_order_id
    trade_ids = spot_trade_facts(opening.spot_entry_cash_receipt).keys()
    for lot in inventory:
        if lot is prior:
            continue
        if (
            lot.id == opening.id
            or lot.open_client_order_id == opening.open_client_order_id
        ):
            raise OpenIntentError("local inventory conflicts with the Spot opening")
        if (
            str(lot.symbol).strip().upper() != symbol
            or str(lot.market_type).strip().lower() != "spot"
        ):
            continue
        if order_id in (
            lot.open_exchange_order_id,
            getattr(lot, "close_exchange_order_id", ""),
        ):
            raise OpenIntentError(
                "Spot opening order identity belongs to another local leg"
            )
        if trade_ids and any(
            not trade_ids.isdisjoint(spot_trade_facts(receipt))
            for receipt in (
                lot.spot_entry_cash_receipt,
                getattr(lot, "spot_close_cash_receipt", ""),
            )
        ):
            raise OpenIntentError(
                "Spot opening trade identity belongs to another local leg"
            )
    verify_ordinary_spot_ownership(
        transaction, symbol=symbol, order_id=order_id, trade_ids=trade_ids
    )


def verify_spot_close_identities(
    inventory: Iterable[OpenPosition | ClosedTrade],
    *,
    transaction: PositionTransaction,
    symbol: str,
    order_id: str,
    trade_ids: Set[str],
    prior: ClosedTrade | None = None,
) -> None:
    """Verify one native Spot sell and its fills belong to one local leg.

    Args:
        inventory: Existing open positions and closed trades to check.
        transaction: Local transaction covering the paired ownership projections.
        symbol: Exchange instrument whose identity scope is being checked.
        order_id: Native exchange order identifier.
        trade_ids: Native identifiers of the fills in that order.
        prior: Existing close record permitted to retain the same closing claim.

    Raises:
        OpenIntentError: A local or paired claim conflicts with the close.
    """
    from .binance_spot_roundtrip_intents import verify_ordinary_spot_ownership
    from .positions import ClosedTrade

    symbol = symbol.strip().upper()
    for lot in inventory:
        if (
            lot.dry_run is not False
            or lot.market_type.strip().lower() != "spot"
            or lot.symbol.strip().upper() != symbol
        ):
            continue
        if lot.open_exchange_order_id == order_id or (
            trade_ids
            and not trade_ids.isdisjoint(spot_trade_facts(lot.spot_entry_cash_receipt))
        ):
            raise OpenIntentError(
                "Spot closing identity is already recorded on an opening leg"
            )
        if (
            isinstance(lot, ClosedTrade)
            and lot is not prior
            and (
                lot.close_exchange_order_id == order_id
                or (
                    trade_ids
                    and not trade_ids.isdisjoint(
                        spot_trade_facts(lot.spot_close_cash_receipt)
                    )
                )
            )
        ):
            raise OpenIntentError(
                "Spot closing identity is already recorded on another closing leg"
            )
    verify_ordinary_spot_ownership(
        transaction, symbol=symbol, order_id=order_id, trade_ids=trade_ids
    )


@dataclass(frozen=True)
class SpotCashReceipt:
    status: str
    quantity: Fraction
    cash: Fraction
    base: str
    quote: str
    commissions: tuple[tuple[str, Fraction], ...]

    def fee(self, asset: str) -> Fraction:
        """Return the exact commission in a native asset.

        Args:
            asset: Base, quote or other recorded commission asset code.

        Returns:
            Total commission in the requested asset, or zero when absent.
        """
        return dict(self.commissions).get(asset, Fraction(0))


def _receipt(
    order: Mapping[str, object],
    *,
    symbol: str,
    side: str,
    client_id: str,
    order_id: str,
) -> SpotCashReceipt:
    base = symbol_base_for_supported_quote(symbol)
    quote = symbol[len(base) :] if isinstance(symbol, str) else ""
    status = order.get("status")
    if (
        base not in SUPPORTED_MAJOR_BASE_ASSETS
        or quote not in {"USDT", "USDC"}
        or order.get("symbol") != symbol
        or order.get("side") != side
        or side not in {"BUY", "SELL"}
        or order.get("type") != "MARKET"
        or not isinstance(status, str)
        or status
        not in (
            SPOT_TERMINAL_FILL_STATUSES if side == "BUY" else _SELL_RECEIPT_STATUSES
        )
        or order.get("clientOrderId") != client_id
        or not isinstance(client_id, str)
        or not re.fullmatch(r"sait-[oc]-[A-Za-z0-9_-]{1,29}", client_id)
        or not client_id.startswith("sait-o-" if side == "BUY" else "sait-c-")
        or execution_id(order.get("orderId")) != order_id
    ):
        raise OpenIntentError("native cash receipt identity is inconsistent")
    fill = acknowledged_fill(order, market_type="spot")
    rows = order.get("fills")
    if (
        fill is None
        or fill.quote_quantity is None
        or not isinstance(rows, list)
        or not rows
    ):
        raise OpenIntentError("native cash requires complete cash and commission rows")
    partial_buy = side == "BUY" and status in SPOT_TERMINAL_PARTIAL_STATUSES
    if partial_buy and (
        "origQty" not in order
        or "cummulativeQuoteQty" not in order
        or _decimal(fill.quantity) >= _decimal(order["origQty"])
        or any("tradeId" not in row for row in rows)
    ):
        raise OpenIntentError(
            "terminal partial Spot BUY requires exact quantity, cash and trade IDs"
        )
    fees: dict[str, Fraction] = {}
    for row in rows:
        if "commission" not in row or "commissionAsset" not in row:
            raise OpenIntentError("native cash commission evidence is incomplete")
        asset = row["commissionAsset"]
        fees[asset] = fees.get(asset, Fraction(0)) + Fraction(
            _decimal(row["commission"])
        )
    if partial_buy and any(
        fee for asset, fee in fees.items() if asset not in {base, quote}
    ):
        raise OpenIntentError("third-asset opening commission requires reconciliation")
    return SpotCashReceipt(
        order["status"],
        Fraction(fill.quantity),
        Fraction(fill.quote_quantity),
        base,
        quote,
        tuple(sorted(fees.items())),
    )


def encode_spot_cash_receipt(
    order: Mapping[str, object],
    *,
    symbol: str,
    side: str,
    client_id: str,
    order_id: str,
) -> str:
    """Serialize the validated native execution fields for the local ledger.

    Args:
        order: Native Spot market-order response carrying fill and cash fields.
        symbol: Expected exchange market symbol.
        side: Expected BUY or SELL order side.
        client_id: Expected bot-owned client order identity.
        order_id: Expected canonical native order identifier.

    Returns:
        Bounded canonical JSON containing the retained execution fields.

    Raises:
        OpenIntentError: The response conflicts with the expected identity
            or lacks the evidence required to retain its cash.
    """
    _receipt(order, symbol=symbol, side=side, client_id=client_id, order_id=order_id)
    return _encode_selected(order)


def _encode_selected(order: Mapping[str, object]) -> str:
    selected = {key: order[key] for key in _ORDER_FIELDS if key in order}
    selected["fills"] = [
        {key: row[key] for key in _FILL_FIELDS if key in row} for row in order["fills"]
    ]
    encoded = json.dumps(
        selected, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    if len(encoded) > 1_000_000:
        raise OpenIntentError("native cash receipt exceeds its storage bound")
    return encoded


def _load(
    text: object, *, symbol: str, side: str, client_id: str, order_id: str
) -> SpotCashReceipt:
    if not isinstance(text, str) or not 0 < len(text) <= 1_000_000:
        raise OpenIntentError("native cash receipt encoding is invalid")
    try:
        order = json.loads(text)
    except (ValueError, RecursionError):
        raise OpenIntentError("native cash receipt is unreadable") from None
    if not isinstance(order, dict):
        raise OpenIntentError("native cash receipt is not canonical")
    receipt = _receipt(
        order, symbol=symbol, side=side, client_id=client_id, order_id=order_id
    )
    if _encode_selected(order) != text:
        raise OpenIntentError("native cash receipt is not canonical")
    return receipt


def entry_cash_receipt(record: OpenPosition | ClosedTrade) -> SpotCashReceipt | None:
    """Read the retained entry receipt against its original inventory and price.

    Args:
        record: Open position or closed trade with optional native Spot cash.

    Returns:
        The validated entry receipt, or None when no native cash was retained.

    Raises:
        OpenIntentError: Entry evidence is inconsistent, unreadable or missing
            from a close that claims native cash.
    """
    text = getattr(record, "spot_entry_cash_receipt", "")
    if text == "":
        if getattr(record, "spot_close_cash_receipt", "") != "":
            raise OpenIntentError("native close cash lacks original entry evidence")
        return None
    net = native_spot_entry_net(record)
    if net is None:
        raise OpenIntentError("native cash lacks received inventory evidence")
    entry = _load(
        text,
        symbol=record.symbol,
        side="BUY",
        client_id=record.open_client_order_id,
        order_id=record.open_exchange_order_id,
    )
    if (
        entry.quantity != Fraction(record.spot_gross_entry_quantity)
        or entry.fee(entry.base) != Fraction(record.spot_entry_base_commission)
        or entry.quantity - entry.fee(entry.base) != Fraction(net)
        or record.entry_price != float(entry.cash / entry.quantity)
    ):
        raise OpenIntentError("native cash differs from original inventory or price")
    if (
        entry.status in SPOT_TERMINAL_PARTIAL_STATUSES
        and not hasattr(record, "realized_pnl")
        and record.exchange_status != entry.status
        and (
            record.exchange_status != "PARTIALLY_FILLED"
            or Decimal(str(record.qty)) >= net
        )
    ):
        raise OpenIntentError("terminal Spot entry status differs from its owned lot")
    return entry


@dataclass(frozen=True)
class SpotCashMark:
    """Quote-denominated marked cash, before unobserved liquidation costs."""

    quote: str
    entry_cost: Fraction
    marked_value: Fraction

    @property
    def pnl(self) -> Fraction:
        """Return the marked cash change in quote units.

        Returns:
            Marked position value less its allocated entry cash.
        """
        return self.marked_value - self.entry_cost

    @property
    def return_fraction(self) -> Fraction:
        """Return the marked cash change as a fraction of entry cost.

        Returns:
            Marked PnL divided by allocated entry cash.
        """
        return self.pnl / self.entry_cost


def native_spot_cash_mark(
    position: OpenPosition, mark_price: float
) -> SpotCashMark | None:
    """Allocate verified native entry cash to the remaining marked inventory.

    Args:
        position: Open lot with its original native Spot entry receipt.
        mark_price: Finite positive mark in the receipt's quote asset.

    Returns:
        Allocated entry cost and marked value in the native quote asset,
        or None when the position lacks a native entry receipt.

    Raises:
        OpenIntentError: The receipt, mark or commission denomination is invalid
            for quote-cash valuation.
    """
    entry = entry_cash_receipt(position)
    if entry is None:
        return None
    finite_mark = _finite_ledger_number(mark_price)
    if finite_mark is None or finite_mark <= 0:
        raise OpenIntentError("native cash mark must be finite and positive")
    if any(
        fee and asset not in {entry.base, entry.quote}
        for asset, fee in entry.commissions
    ):
        raise OpenIntentError("third-asset commission valuation remains unresolved")
    quantity = Fraction(Decimal(str(position.qty)))
    allocation = quantity / (entry.quantity - entry.fee(entry.base))
    return SpotCashMark(
        entry.quote,
        (entry.cash + entry.fee(entry.quote)) * allocation,
        quantity * Fraction(Decimal(str(mark_price))),
    )


def native_spot_cash_projection(record: ClosedTrade) -> tuple[float, float, float]:
    """Reconstruct one verified Spot close's quote cash projection.

    Args:
        record: Closed portion with its native entry and closing receipts.

    Returns:
        Realized quote PnL, allocated fees in quote units and PnL divided by
        allocated entry cash.

    Raises:
        OpenIntentError: A receipt or reported fill conflicts, the close exceeds
            the received inventory, or its fees require separate reconciliation.
    """
    entry = entry_cash_receipt(record)
    if entry is None:
        raise OpenIntentError("native cash projection requires entry evidence")
    close = _load(
        record.spot_close_cash_receipt,
        symbol=record.symbol,
        side="SELL",
        client_id=record.close_client_order_id,
        order_id=record.close_exchange_order_id,
    )
    if (
        close.status != record.exchange_status
        or close.quantity != Fraction(Decimal(str(record.qty)))
        or record.exit_price != float(close.cash / close.quantity)
    ):
        raise OpenIntentError(
            "native close quantity or price differs from cash receipt"
        )
    for leg in (entry, close):
        if any(
            fee and asset not in {leg.base, leg.quote} for asset, fee in leg.commissions
        ):
            raise OpenIntentError("third-asset commission valuation remains unresolved")
    if close.fee(close.base):
        raise OpenIntentError("SELL base commission requires inventory reconciliation")
    net = entry.quantity - entry.fee(entry.base)
    allocation = close.quantity / net
    if not 0 < allocation <= 1:
        raise OpenIntentError("native close exceeds original received inventory")
    cost = (entry.cash + entry.fee(entry.quote)) * allocation
    proceeds = close.cash - close.fee(close.quote)
    pnl = proceeds - cost
    fees = (
        entry.fee(entry.quote) + entry.fee(entry.base) * entry.cash / entry.quantity
    ) * allocation + close.fee(close.quote)
    return float(pnl), float(fees), float(pnl / cost)


def validate_spot_cash_record(record: OpenPosition | ClosedTrade) -> None:
    """Verify a persisted native Spot receipt and any closed cash projection.

    Args:
        record: Open position or closed trade carrying optional native cash evidence.

    Returns:
        None after checking the receipt and any realized values.

    Raises:
        OpenIntentError: The retained receipts or persisted accounting disagree.
    """
    if entry_cash_receipt(record) is None or not hasattr(record, "realized_pnl"):
        return
    pnl, fees, pct = native_spot_cash_projection(record)
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        for value in (record.realized_pnl, record.fees, record.realized_pnl_pct)
    ):
        raise OpenIntentError("native cash projections must be numeric")
    if (record.realized_pnl, record.fees, record.realized_pnl_pct) != (pnl, fees, pct):
        raise OpenIntentError("native cash projections differ from retained receipts")
