"""Describe retained closing fills and their receipt-based economics."""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
from typing import TYPE_CHECKING

from .binance_terminal_fills import _text, terminal_fill_observation
from .positions import _recorded_quote_asset

if TYPE_CHECKING:
    from .binance_close_application import FuturesLotHistory
    from .binance_close_recovery import ClosingRecoveryEvidence
    from .binance_open_recovery import FuturesOpeningReceipt
    from .binance_terminal_fills import TerminalFillEvidence


def _exact_fraction(value: Fraction) -> dict[str, str]:
    """Encode an exact fraction for a JSON observation.

    Args:
        value: Reduced signed amount.

    Returns:
        Numerator and positive denominator as decimal strings.
    """
    return {"numerator": str(value.numerator), "denominator": str(value.denominator)}


def _opening_observations(
    opening: FuturesOpeningReceipt,
    execution: TerminalFillEvidence,
    *,
    quote_asset: str,
    realized_pnl: str,
) -> dict[str, object]:
    """Allocate original USD-M amounts and describe compatible cash components.

    Args:
        opening: Matched original opening receipt with its full native fills.
        execution: Verified fills for the selected terminal close.
        quote_asset: Recognized quote asset of the selected instrument, if known.
        realized_pnl: Exact reported USD-M realized PnL before order commission.

    Returns:
        The opening allocation with exact original quote and commission
        amounts. Compatible margin assets allow a gross PnL comparison.
        When both gross amounts agree, also report realized PnL less both
        order fees by asset, including only the selected opening allocation.
    """
    proportion = Fraction(execution.executed_quantity) / Fraction(
        opening.filled_quantity
    )
    opening_quote = Fraction(opening.quote_quantity) * proportion
    opening_fees = {
        asset: Fraction(amount) * proportion for asset, amount in opening.commissions
    }
    allocation: dict[str, object] = {
        "schema_version": 1,
        "proportion": _exact_fraction(proportion),
        "quote_quantity": _exact_fraction(opening_quote),
        "commissions": {
            asset: _exact_fraction(amount) for asset, amount in opening_fees.items()
        },
    }
    observations: dict[str, object] = {"futures_opening_allocation": allocation}
    if not (
        quote_asset
        and quote_asset == opening.margin_asset == execution.futures_margin_asset
        and opening.side in {"LONG", "SHORT"}
    ):
        return observations
    difference = Fraction(execution.quote_quantity) - opening_quote
    derived = difference if opening.side == "LONG" else -difference
    reported = Fraction(realized_pnl)
    allocation["realized_pnl_comparison"] = {
        "asset": quote_asset,
        "from_matched_orders": _exact_fraction(derived),
        "reported": _exact_fraction(reported),
        "matches": derived == reported,
    }
    if derived != reported:
        return observations

    cash = {asset: -amount for asset, amount in opening_fees.items()}
    cash[quote_asset] = cash.get(quote_asset, Fraction(0)) + reported
    for asset, amount in execution.commissions:
        cash[asset] = cash.get(asset, Fraction(0)) - Fraction(amount)
    observations["futures_cash_before_funding"] = {
        "schema_version": 1,
        "amounts_by_asset": {
            asset: _exact_fraction(amount) for asset, amount in cash.items()
        },
    }
    return observations


def terminal_close_observation(
    evidence: ClosingRecoveryEvidence | None,
    *,
    futures_opening_receipt: FuturesOpeningReceipt | None = None,
    futures_lot_history: FuturesLotHistory | None = None,
    symbol: str = "",
) -> dict | None:
    """Describe a verified retained close receipt in its reported units.

    Args:
        evidence: Verified terminal receipt, or None when no receipt is retained.
        futures_opening_receipt: Matched original one-way USD-M opening, if available.
        futures_lot_history: Exact consumption from earlier retained local receipts,
            when all adjacent evidence could be reconciled.
        symbol: Canonical symbol from the verified close selection.

    Returns:
        Exact venue-reported fill amounts, or None when a receipt is absent.
        A filled USD-M receipt includes the same-asset order net only when all
        fills report one margin asset and every commission uses that asset.
        A matched original USD-M opening includes an exact proportional allocation.
        With compatible assets and agreeing gross PnL, the report also includes
        cash components before funding and independent income attribution.
        Verified local history adds the residual original opening amounts.
    """
    if evidence is None:
        return None
    execution = evidence.execution
    observation = terminal_fill_observation(execution)
    if evidence.futures_realized_pnl is not None:
        observation.update(
            futures_reported_realized_pnl=evidence.futures_realized_pnl,
            futures_reported_margin_asset=execution.futures_margin_asset,
        )
        margin_asset = execution.futures_margin_asset
        if (
            margin_asset is not None
            and execution.fills
            and len(execution.commissions) == 1
            and execution.commissions[0][0] == margin_asset
        ):
            with localcontext() as context:
                context.prec = 100
                net = Decimal(evidence.futures_realized_pnl) - Decimal(
                    execution.commissions[0][1]
                )
            observation["futures_order_net"] = {
                "asset": margin_asset,
                "amount": _text(net),
                "scope": "reported_realized_pnl_less_order_commission",
            }
        if futures_opening_receipt is not None:
            observation["futures_opening_receipt"] = (
                futures_opening_receipt.observation()
            )
            observation.update(
                _opening_observations(
                    futures_opening_receipt,
                    execution,
                    quote_asset=_recorded_quote_asset(symbol),
                    realized_pnl=evidence.futures_realized_pnl,
                )
            )
            if futures_lot_history is not None:
                opening = futures_opening_receipt
                history = futures_lot_history
                proportion = history.remaining_quantity / Fraction(
                    opening.filled_quantity
                )
                lot_observation: dict[str, object] = {
                    "schema_version": 1,
                    "selected_basis": "retained_terminal_receipts",
                    "history_sha256": history.history_sha256,
                    "prior_terminal_orders": history.prior_terminal_orders,
                    "prior_execution": _exact_fraction(history.prior_execution),
                    "remaining_quantity": _exact_fraction(history.remaining_quantity),
                    "remaining_opening_quote": _exact_fraction(
                        proportion * Fraction(opening.quote_quantity)
                    ),
                    "remaining_opening_commissions": {
                        asset: _exact_fraction(proportion * Fraction(amount))
                        for asset, amount in opening.commissions
                    },
                }
                if history.required_income_window is not None:
                    start, end = history.required_income_window
                    lot_observation["required_income_window"] = {
                        "start_time_ms": start,
                        "end_time_ms": end,
                    }
                observation["futures_lot_history"] = lot_observation
    return observation
