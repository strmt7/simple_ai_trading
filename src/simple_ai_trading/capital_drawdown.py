"""Exact settled-PnL peak retracement in one caller-qualified quote unit."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from .positions import ClosedTrade


def _cash(value: object) -> Fraction:
    if type(value) not in {int, float, Decimal, Fraction}:
        raise ValueError("drawdown cash must be a finite number")
    try:
        return Fraction(str(value))
    except (ValueError, OverflowError, ZeroDivisionError):
        raise ValueError("drawdown cash must be a finite number") from None


@dataclass(frozen=True)
class QuoteCashSettlement:
    symbol: str
    opened_at_ms: int
    closed_at_ms: int
    realized_pnl: Fraction


@dataclass(frozen=True)
class SettledCashDrawdown:
    settled_peak_pnl_quote: Fraction
    current_pnl_quote: Fraction
    drawdown_quote: Fraction
    reference_fraction: Fraction
    current_day_pnl_quote: Fraction
    maximum_trailing_losses: int


def settled_cash_drawdown(
    closed: Sequence[ClosedTrade | QuoteCashSettlement],
    *,
    unrealized_pnl_quote: object,
    reference_cash_quote: object,
    observed_at_ms: int,
) -> SettledCashDrawdown:
    """Reconstruct retained settled-PnL prefixes plus the current supplied mark.

    Equal-time settlements form one group; file order cannot fabricate a peak.
    The denominator is the supplied risk-capital reference, not peak equity.
    This is neither a complete marked-NAV high-water nor account/FX evidence.
    It cannot reconstruct omitted intermediate marks, fills or external flows.
    """
    reference = _cash(reference_cash_quote)
    if reference <= 0 or type(observed_at_ms) is not int or observed_at_ms < 0:
        raise ValueError("drawdown reference or observation time is invalid")
    grouped: dict[int, Fraction] = {}
    losing_times = []
    latest_nonloss = -1
    for trade in closed:
        stamp = trade.closed_at_ms
        if (
            type(stamp) is not int
            or type(trade.opened_at_ms) is not int
            or not 0 <= trade.opened_at_ms <= stamp <= observed_at_ms
        ):
            raise ValueError("settled cash chronology is invalid")
        amount = _cash(trade.realized_pnl)
        grouped[stamp] = grouped.get(stamp, Fraction(0)) + amount
        if amount < 0:
            losing_times.append(stamp)
        else:
            latest_nonloss = max(latest_nonloss, stamp)
    cumulative = peak = Fraction(0)
    for stamp in sorted(grouped):
        cumulative += grouped[stamp]
        peak = max(peak, cumulative)
    marking = _cash(unrealized_pnl_quote)
    current = cumulative + marking
    drawdown = max(Fraction(0), peak - current)
    day_start = observed_at_ms - observed_at_ms % 86_400_000
    today = marking + sum(cash for stamp, cash in grouped.items() if stamp >= day_start)
    # Across journals a shared timestamp establishes no order within that group.
    trailing = sum(stamp >= latest_nonloss for stamp in losing_times)
    return SettledCashDrawdown(
        peak, current, drawdown, drawdown / reference, today, trailing
    )
