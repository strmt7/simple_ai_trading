"""Shared supplied-snapshot cash-loss evaluation; no order or account authority."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Rational, Real

from .binance_open_intents import OpenIntentError
from .capital_drawdown import QuoteCashSettlement, settled_cash_drawdown
from .positions import ClosedTrade, OpenPosition


@dataclass(frozen=True)
class CapitalGuard:
    """Local capital decision for autonomous execution.

    An opening-only denial retains routine management of owned positions.
    A forced close sends existing positions to the reduction path.
    """

    allowed: bool
    reason: str
    daily_loss: float
    session_loss: float
    consecutive_losses: int
    force_close: bool = False
    realized_peak_drawdown: float | None = None
    capital_policy_sha256: str | None = None
    opening_only: bool = False


def finite_real_number(value: object) -> float | None:
    """Read a finite real decision value.

    Args:
        value: Candidate real number.

    Returns:
        The value as a finite float, or None for an unsupported value.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


@dataclass(frozen=True, slots=True)
class CapitalLossLimits:
    max_daily_loss_pct: float
    max_session_loss_pct: float
    max_drawdown_limit: float
    max_consecutive_losses: int
    reference_cash_quote: float

    def loss_limits_valid(self) -> bool:
        """Check that the configured fractions and loss-streak count are usable.

        Returns:
            Whether the loss limits are finite, nonnegative numbers.
        """
        values = tuple(
            finite_real_number(v)
            for v in (
                self.max_daily_loss_pct,
                self.max_session_loss_pct,
                self.max_drawdown_limit,
            )
        )
        return (
            all(v is not None and v >= 0 for v in values)
            and type(self.max_consecutive_losses) is int
            and self.max_consecutive_losses >= 0
        )


def utc_day_index(timestamp_ms: int) -> int:
    """Identify the UTC calendar day containing the supplied timestamp.

    Args:
        timestamp_ms: Epoch milliseconds in UTC.

    Returns:
        The day index relative to the Unix epoch.
    """
    return int(timestamp_ms // (24 * 60 * 60 * 1000))


def _reaches_loss_limit(loss: Fraction, threshold: float) -> bool:
    """Compare an exact loss fraction with a configured cash limit.

    Args:
        loss: Nonnegative loss as a fraction of the reference cash.
        threshold: Validated loss limit in the same units. Zero disables it.

    Returns:
        Whether the enabled limit was reached.
    """
    if threshold <= 0.0:
        return False
    limit = threshold if isinstance(threshold, Rational) else Fraction(str(threshold))
    return loss >= limit


def _unrealized_cash_for_policy(
    positions: Sequence[OpenPosition],
    mark: float | None,
) -> Fraction:
    """Value verified native Spot cash and legacy position marks.

    Args:
        positions: Open positions belonging to the caller-qualified instrument.
        mark: Mark price in the policy quote asset, when available.

    Returns:
        Total unrealized cash in the policy quote asset.

    Raises:
        OpenIntentError: A native receipt or its fees cannot be valued.
        ValueError: A legacy mark cannot be represented as finite cash.
    """
    if mark is None or not positions:
        return Fraction(0)
    from .binance_spot_cash import native_spot_cash_mark

    native_total = Fraction(0)
    legacy_total = 0.0
    for position in positions:
        cash_mark = native_spot_cash_mark(position, mark)
        if cash_mark is None:
            legacy_total += position.unrealized_pnl(mark)
        else:
            native_total += cash_mark.pnl
    return native_total + Fraction(str(legacy_total))


def evaluate_capital_snapshot(
    snapshot: tuple[list[OpenPosition], list[ClosedTrade]],
    mark_price: float | None,
    limits: CapitalLossLimits,
    *,
    now_ms_value: int,
    mark_symbol: str = "",
    mark_market_type: str = "",
    policy_digest: str | None = None,
    policy_blocked: bool = False,
    paired_settlements: tuple[QuoteCashSettlement, ...] = (),
    active_quote_fees: Fraction | None = None,
) -> CapitalGuard:
    """Evaluate cash loss limits from the caller's validated ledger snapshot.

    Args:
        snapshot: Open positions and closed trades from one ledger read.
        mark_price: Current price for the exact marked instrument, if supplied.
        limits: Effective loss limits and reference cash in the policy quote unit.
        now_ms_value: Evaluation time in UTC milliseconds.
        mark_symbol: Exchange symbol associated with the valuation.
        mark_market_type: Market type associated with the valuation.
        policy_digest: Activated policy revision to identify in the decision.
        policy_blocked: Whether the caller has disqualified policy admission.
        paired_settlements: Verified additional cash settlements in the policy unit.
        active_quote_fees: Exact fees already paid by an unsettled pair.

    Returns:
        The loss-limit decision, metrics and any required reduction.
    """
    if not limits.loss_limits_valid():
        return CapitalGuard(False, "risk-policy-loss-limits-unqualified", 0.0, 0.0, 0)
    mark = finite_real_number(mark_price)
    if mark is not None and mark <= 0:
        mark = None
    opens, closed = snapshot
    settlements = [*closed, *paired_settlements] if paired_settlements else closed
    consecutive_losses = 0
    for trade in reversed(closed):
        if trade.realized_pnl >= 0.0:
            break
        consecutive_losses += 1
    try:
        reference = float(limits.reference_cash_quote)
    except (TypeError, ValueError, OverflowError):
        reference = float("nan")
    if (
        isinstance(limits.reference_cash_quote, bool)
        or not math.isfinite(reference)
        or reference <= 0
    ):
        return CapitalGuard(
            False, "cash-valuation-reference-unqualified", 0.0, 0.0, consecutive_losses
        )
    # A scalar mark can value only its exact instrument. Closing inventory does
    # not erase the denomination of realized cash, including legacy records.
    if opens or settlements:
        if (
            not mark_symbol
            or mark_market_type not in {"spot", "futures"}
            or opens
            and (
                mark is None
                or any(
                    (position.symbol, position.market_type)
                    != (mark_symbol, mark_market_type)
                    for position in opens
                )
            )
        ):
            return CapitalGuard(
                False,
                "cash-valuation-instrument-unqualified",
                0.0,
                0.0,
                consecutive_losses,
            )
        from .assets import symbol_base_for_supported_quote

        base = symbol_base_for_supported_quote(mark_symbol)
        quote = mark_symbol[len(base) :] if base else ""
        if not quote or any(
            not symbol_base_for_supported_quote(symbol, quote)
            for symbol in {trade.symbol for trade in settlements}
        ):
            return CapitalGuard(
                False, "cash-valuation-quote-unqualified", 0.0, 0.0, consecutive_losses
            )
    try:
        marking = _unrealized_cash_for_policy(opens, mark)
        if abs(marking) > sys.float_info.max or not math.isfinite(
            sum(trade.realized_pnl for trade in closed)
        ):
            raise OverflowError("marked cash exceeds runtime numeric bounds")
    except OpenIntentError:
        return CapitalGuard(
            False, "cash-valuation-fees-unqualified", 0.0, 0.0, consecutive_losses
        )
    except (ValueError, TypeError, OverflowError):
        return CapitalGuard(
            False, "cash-valuation-nonfinite", 0.0, 0.0, consecutive_losses
        )
    if active_quote_fees is not None:
        if not isinstance(active_quote_fees, Fraction) or active_quote_fees < 0:
            return CapitalGuard(
                False, "cash-valuation-paired-unqualified", 0.0, 0.0, consecutive_losses
            )
        marking -= active_quote_fees
    try:
        cash_peak = settled_cash_drawdown(
            settlements,
            unrealized_pnl_quote=marking,
            reference_cash_quote=reference,
            observed_at_ms=now_ms_value,
        )
        reference_units = Fraction(str(reference))
        if (
            max(abs(cash_peak.current_day_pnl_quote), abs(cash_peak.current_pnl_quote))
            > sys.float_info.max
        ):
            raise OverflowError("settled cash exceeds runtime numeric bounds")
        daily_fraction = (
            max(Fraction(0), -cash_peak.current_day_pnl_quote) / reference_units
        )
        session_fraction = (
            max(Fraction(0), -cash_peak.current_pnl_quote) / reference_units
        )
        drawdown_fraction = cash_peak.reference_fraction
        daily_loss = float(daily_fraction)
        session_loss = float(session_fraction)
        drawdown = float(drawdown_fraction)
        consecutive_losses = cash_peak.maximum_trailing_losses
    except (ValueError, TypeError):
        return CapitalGuard(
            False, "cash-valuation-history-unqualified", 0.0, 0.0, consecutive_losses
        )
    except OverflowError:
        return CapitalGuard(
            False, "cash-valuation-nonfinite", 0.0, 0.0, consecutive_losses
        )
    if _reaches_loss_limit(daily_fraction, limits.max_daily_loss_pct):
        return CapitalGuard(
            False,
            f"daily-loss-lockout:{daily_loss:.2%}",
            daily_loss,
            session_loss,
            consecutive_losses,
            force_close=True,
            realized_peak_drawdown=drawdown,
            capital_policy_sha256=policy_digest,
        )
    if _reaches_loss_limit(session_fraction, limits.max_session_loss_pct):
        return CapitalGuard(
            False,
            f"session-loss-lockout:{session_loss:.2%}",
            daily_loss,
            session_loss,
            consecutive_losses,
            force_close=True,
            realized_peak_drawdown=drawdown,
            capital_policy_sha256=policy_digest,
        )
    if _reaches_loss_limit(drawdown_fraction, limits.max_drawdown_limit):
        return CapitalGuard(
            False,
            f"drawdown-lockout:{drawdown:.2%}",
            daily_loss,
            session_loss,
            consecutive_losses,
            force_close=True,
            realized_peak_drawdown=drawdown,
            capital_policy_sha256=policy_digest,
        )
    if (
        limits.max_consecutive_losses > 0
        and consecutive_losses >= limits.max_consecutive_losses
    ):
        return CapitalGuard(
            False,
            f"loss-streak-lockout:{consecutive_losses}",
            daily_loss,
            session_loss,
            consecutive_losses,
            force_close=False,
            realized_peak_drawdown=drawdown,
            capital_policy_sha256=policy_digest,
            opening_only=True,
        )
    return CapitalGuard(
        not policy_blocked,
        "risk-policy-activation-unqualified" if policy_blocked else "allowed",
        daily_loss,
        session_loss,
        consecutive_losses,
        realized_peak_drawdown=drawdown,
        capital_policy_sha256=policy_digest,
    )
