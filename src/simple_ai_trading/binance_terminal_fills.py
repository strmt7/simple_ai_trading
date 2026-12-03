"""Exact terminal execution evidence; not inventory reconciliation or rearm authority."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext

from .binance_close_intents import validate_closing_client_id
from .binance_execution_scope import BinanceExecutionScope, parse_execution_id
from .binance_open_intents import BinanceOpenIntentJournal, OpenIntentError
from .positions import OpenPosition


def _decimal(value: object, *, signed: bool = False) -> Decimal:
    # Venue decimal strings stay exact; accepting floats would hide prior loss.
    if not isinstance(value, str) or not re.fullmatch(
        r"-?\d{1,30}(?:\.\d{1,30})?", value, flags=re.ASCII
    ):
        raise OpenIntentError("execution decimal evidence is invalid")
    number = Decimal(value)
    if not signed and number < 0:
        raise OpenIntentError("execution quantity must not be negative")
    return number


def _text(number: Decimal) -> str:
    if not number:
        return "0"
    return (
        format(number, "f").rstrip("0").rstrip(".")
        if number.as_tuple().exponent < 0
        else str(number)
    )


def execution_id(value: object) -> str:
    """Return the canonical native order or trade identity.

    Args:
        value: Exact native integer or canonical digit string.

    Returns:
        Unsigned decimal identity with at most 30 digits.

    Raises:
        OpenIntentError: The value cannot bind an exact execution identity.
    """
    parsed = parse_execution_id(value)
    if parsed is not None:
        return parsed
    raise OpenIntentError("execution identity is invalid")


def _time(value: object) -> int:
    if type(value) is not int or not 0 < value < 10**16:
        raise OpenIntentError("execution timestamp is invalid")
    return value


@dataclass(frozen=True)
class TerminalOrder:
    order_id: str
    status: str
    original_quantity: str
    executed_quantity: str
    quote_quantity: str
    created_at_ms: int
    updated_at_ms: int


@dataclass(frozen=True)
class TerminalFill:
    trade_id: str
    price: str
    quantity: str
    quote_quantity: str
    commission: str
    commission_asset: str
    time_ms: int


@dataclass(frozen=True)
class TerminalFillEvidence:
    order: TerminalOrder
    fills: tuple[TerminalFill, ...]
    executed_quantity: str
    quote_quantity: str
    commissions: tuple[tuple[str, str], ...]
    futures_margin_asset: str | None = None


def terminal_fill_evidence_payload(evidence: TerminalFillEvidence) -> dict:
    """Serialize one verified fill receipt for storage and hashing.

    Args:
        evidence: Validated terminal order and fills in their native units.

    Returns:
        Receipt fields. Missing margin-asset evidence keeps the original schema
        and canonical identity.
    """
    payload = asdict(evidence)
    if evidence.futures_margin_asset is None:
        del payload["futures_margin_asset"]
    return payload


def terminal_fill_observation(evidence: TerminalFillEvidence) -> dict:
    """Summarize one verified fill receipt for inspection.

    Args:
        evidence: Validated terminal order and fills in their native units.

    Returns:
        Order status, executed and quote amounts, fill count, per-asset commission,
        and any complete reported margin-asset evidence.
    """
    observation = {
        "status": evidence.order.status,
        "executed_quantity": evidence.executed_quantity,
        "quote_quantity": evidence.quote_quantity,
        "fill_count": len(evidence.fills),
        "commissions": dict(evidence.commissions),
    }
    if evidence.futures_margin_asset is not None:
        observation["futures_reported_margin_asset"] = evidence.futures_margin_asset
    return observation


def terminal_spot_fill_rows(evidence: TerminalFillEvidence) -> list[dict[str, str]]:
    """Project retained Spot fills into the shared acknowledgement fields.

    Args:
        evidence: Verified terminal Spot receipt selected by the caller.

    Returns:
        Fill rows preserving native identity, quantities, quote cash and commission.
    """
    return [
        {
            "tradeId": fill.trade_id,
            "qty": fill.quantity,
            "price": fill.price,
            "quoteQty": fill.quote_quantity,
            "commission": fill.commission,
            "commissionAsset": fill.commission_asset,
        }
        for fill in evidence.fills
    ]


def validate_terminal_order(
    requested: OpenPosition,
    scope: BinanceExecutionScope,
    order: Mapping[str, object],
    *,
    closing_client_id: str | None = None,
) -> TerminalOrder:
    """Bind one terminal native order to its original owned request.

    Args:
        requested: Original position template with market, side and quantity.
        scope: Exact enrolled venue product and API-key identity.
        order: Reported venue order fields for the original request.
        closing_client_id: Exact owned close client ID for a reduction, if selected.

    Returns:
        Verified order ID, terminal state, quantities and Unix millisecond timestamps.

    Raises:
        OpenIntentError: An original identity, amount, terminal status or time differs.
    """
    if not isinstance(scope, BinanceExecutionScope):
        raise OpenIntentError("terminal recovery requires an execution scope")
    BinanceOpenIntentJournal._request(requested, scope)
    closing = closing_client_id is not None
    if closing:
        validate_closing_client_id(closing_client_id)
    client_id = closing_client_id if closing else requested.open_client_order_id
    side = "BUY" if (requested.side == "LONG") != closing else "SELL"
    if (
        not isinstance(order, Mapping)
        or requested.market_type == "spot"
        and requested.side != "LONG"
        or order.get("symbol") != requested.symbol
        or order.get("clientOrderId") != client_id
        or "origClientOrderId" in order
        and order["origClientOrderId"] != client_id
        or order.get("side") != side
        or order.get("type") != "MARKET"
        or order.get("status")
        not in ("FILLED", "CANCELED", "EXPIRED", "EXPIRED_IN_MATCH", "REJECTED")
    ):
        raise OpenIntentError("terminal order identity or state is unresolved")
    order_id = execution_id(order.get("orderId"))
    if (
        not closing
        and requested.open_exchange_order_id
        and requested.open_exchange_order_id != order_id
    ):
        raise OpenIntentError("terminal order differs from recorded exchange identity")
    if requested.market_type == "futures" and (
        order.get("positionSide") != "BOTH" or order.get("reduceOnly") is not closing
    ):
        raise OpenIntentError(
            "terminal order does not match one-way execution semantics"
        )
    original = _decimal(order.get("origQty"))
    executed = _decimal(order.get("executedQty"))
    quote = _decimal(
        order.get(
            "cummulativeQuoteQty" if requested.market_type == "spot" else "cumQuote"
        )
    )
    if (
        original <= 0
        or original != Decimal(f"{requested.qty:.8f}")
        or executed > original
        or order["status"] == "FILLED"
        and executed != original
        or order["status"] == "REJECTED"
        and executed != 0
        or (executed == 0) != (quote == 0)
    ):
        raise OpenIntentError("terminal cumulative quantities do not reconcile")
    created, updated = _time(order.get("time")), _time(order.get("updateTime"))
    if created > updated:
        raise OpenIntentError("terminal order chronology is inconsistent")
    return TerminalOrder(
        order_id,
        str(order["status"]),
        _text(original),
        _text(executed),
        _text(quote),
        created,
        updated,
    )


def validate_terminal_fills(
    requested: OpenPosition,
    scope: BinanceExecutionScope,
    order: Mapping[str, object],
    trades: object,
    *,
    closing_client_id: str | None = None,
) -> TerminalFillEvidence:
    """Reconcile one native trade page against the verified terminal order.

    Args:
        requested: Original position template with market, side and quantity.
        scope: Exact enrolled venue product and API-key identity.
        order: Reported venue order fields for the original request.
        trades: At most 1,000 native trade rows for the selected order.
        closing_client_id: Exact owned close client ID for a reduction, if selected.

    Returns:
        Exact cumulative evidence with ordered trade IDs, commission by asset and
        the reported futures margin asset when every fill identifies it.

    Raises:
        OpenIntentError: Native execution, chronology or cumulative totals conflict.
    """
    terminal = validate_terminal_order(
        requested, scope, order, closing_client_id=closing_client_id
    )
    if not isinstance(trades, list) or len(trades) > 1000:
        raise OpenIntentError(
            "terminal trade evidence exceeds its single-page contract"
        )
    fills: list[TerminalFill] = []
    seen: set[str] = set()
    commissions: dict[str, Decimal] = {}
    margin_assets: list[str] = []
    with localcontext() as context:
        context.prec = 100  # Bounds above plus <=1000 rows keep every sum exact.
        quantity, quote_quantity = Decimal(0), Decimal(0)
        for trade in trades:
            if not isinstance(trade, Mapping):
                raise OpenIntentError("terminal trade row is invalid")
            trade_id = execution_id(trade.get("id"))
            buyer_key, maker_key = (
                ("isBuyer", "isMaker")
                if scope.market_type == "spot"
                else ("buyer", "maker")
            )
            if (
                trade_id in seen
                or execution_id(trade.get("orderId")) != terminal.order_id
                or trade.get("symbol") != requested.symbol
                or trade.get(buyer_key) is not (order["side"] == "BUY")
                or trade.get(maker_key) is not False
            ):
                raise OpenIntentError("terminal trade identity or side is inconsistent")
            if scope.market_type == "futures" and (
                trade.get("side") != order["side"]
                or trade.get("positionSide") != "BOTH"
                or (
                    _decimal(trade.get("realizedPnl"), signed=True) != 0
                    and closing_client_id is None
                )
            ):
                raise OpenIntentError(
                    "trade cannot establish a closing-only execution"
                    if closing_client_id is not None
                    else "trade cannot establish an opening-only execution"
                )
            if scope.market_type == "futures" and "marginAsset" in trade:
                margin_asset = trade["marginAsset"]
                if not isinstance(margin_asset, str) or not re.fullmatch(
                    r"[A-Z0-9]{1,32}", margin_asset
                ):
                    raise OpenIntentError("trade margin asset is invalid")
                margin_assets.append(margin_asset)
            price, qty, quote = (
                _decimal(trade.get(key)) for key in ("price", "qty", "quoteQty")
            )
            commission = _decimal(trade.get("commission"), signed=True)
            asset = trade.get("commissionAsset")
            timestamp = _time(trade.get("time"))
            if (
                min(price, qty, quote) <= 0
                or not isinstance(asset, str)
                or not re.fullmatch(r"[A-Z0-9]{1,32}", asset)
                or not terminal.created_at_ms <= timestamp <= terminal.updated_at_ms
            ):
                raise OpenIntentError("trade price, fee asset or chronology is invalid")
            if price * qty != quote:
                # Do not invent a tolerance without the instrument's precision
                # contract. A rounded discrepancy needs explicit adjudication.
                raise OpenIntentError(
                    "trade price and quote require precision adjudication"
                )
            seen.add(trade_id)
            quantity += qty
            quote_quantity += quote
            commissions[asset] = commissions.get(asset, Decimal(0)) + commission
            fills.append(
                TerminalFill(
                    trade_id,
                    _text(price),
                    _text(qty),
                    _text(quote),
                    _text(commission),
                    asset,
                    timestamp,
                )
            )
        if quantity != Decimal(terminal.executed_quantity) or quote_quantity != Decimal(
            terminal.quote_quantity
        ):
            raise OpenIntentError(
                "trade page does not reconcile terminal cumulative totals"
            )
        if len(set(margin_assets)) > 1:
            raise OpenIntentError("trade margin assets differ across the order")
        return TerminalFillEvidence(
            terminal,
            tuple(sorted(fills, key=lambda fill: int(fill.trade_id))),
            _text(quantity),
            _text(quote_quantity),
            tuple(
                (asset, _text(amount)) for asset, amount in sorted(commissions.items())
            ),
            futures_margin_asset=(
                margin_assets[0]
                if margin_assets and len(margin_assets) == len(fills)
                else None
            ),
        )
