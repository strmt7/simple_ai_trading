"""Compare supplied USD-M income with retained orders for one lot."""

from __future__ import annotations

import json
import re
from bisect import bisect_left
from dataclasses import dataclass
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from .binance_open_intents import OpenIntentError
from .binance_terminal_fills import _decimal, _text, _time, execution_id
from .positions import _reject_ledger_constant, _unique_ledger_fields

if TYPE_CHECKING:
    from .binance_close_application import ClosingRecoveryInspection
    from .binance_close_recovery import ClosingRecoveryEvidence
    from .binance_terminal_fills import TerminalFill

_MAX_INCOME_BYTES = 2 * 1024 * 1024
_MAX_INCOME_ROWS = 4_000
_ExpectedCash = dict[tuple[str, str], tuple[Decimal, str]]


@dataclass(frozen=True)
class _Income:
    symbol: str
    kind: str
    asset: str
    amount: Decimal
    transaction_id: str
    trade_id: str | None
    time_ms: int


def _read_income_document(path: Path) -> tuple[dict, str]:
    """Read one bounded JSON object and return the digest of the supplied bytes."""
    try:
        if not path.is_file():
            raise OSError
        with path.open("rb") as stream:
            raw = stream.read(_MAX_INCOME_BYTES + 1)
    except OSError:
        raise OpenIntentError("local income evidence is unavailable") from None
    if len(raw) > _MAX_INCOME_BYTES:
        raise OpenIntentError("local income evidence exceeds the input limit")
    try:
        document = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_ledger_fields,
            parse_constant=_reject_ledger_constant,
        )
    except (UnicodeError, ValueError, RecursionError):
        raise OpenIntentError("local income evidence is not valid JSON") from None
    if not isinstance(document, dict):
        raise OpenIntentError("local income evidence must be an object")
    return document, sha256(raw).hexdigest()


def _income_row(row: object) -> _Income:
    """Validate the original transaction identity, trade reference and money fields."""
    if not isinstance(row, dict):
        raise OpenIntentError("local income row is invalid")
    symbol, kind, asset = row.get("symbol"), row.get("incomeType"), row.get("asset")
    if (
        not isinstance(symbol, str)
        or len(symbol) > 64
        or not isinstance(kind, str)
        or re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", kind) is None
        or not isinstance(asset, str)
        or re.fullmatch(r"[A-Z0-9]{1,32}", asset) is None
    ):
        raise OpenIntentError("local income row has invalid symbol, type or asset")
    time_ms = _time(row.get("time"))
    trade_id = row.get("tradeId")
    return _Income(
        symbol,
        kind,
        asset,
        _decimal(row.get("income"), signed=True),
        execution_id(row.get("tranId")),
        None if trade_id is None or trade_id == "" else execution_id(trade_id),
        time_ms,
    )


def _supplied_income_window(
    window: object,
    *,
    opening_created_at_ms: int | None,
    closing_updated_at_ms: int,
) -> tuple[int, int]:
    """Validate a supplied inclusive interval against the retained lot.

    Args:
        window: Unparsed local evidence window.
        opening_created_at_ms: Verified native creation time of the opening.
        closing_updated_at_ms: Verified native terminal update of the selected close.

    Returns:
        Inclusive start and end times in milliseconds.

    Raises:
        OpenIntentError: The window is invalid or omits part of the order history.
    """
    if not isinstance(window, dict) or set(window) != {"start_time_ms", "end_time_ms"}:
        raise OpenIntentError("local income evidence has an invalid window")
    try:
        start = _time(window["start_time_ms"])
        end = _time(window["end_time_ms"])
    except OpenIntentError:
        raise OpenIntentError("local income evidence has an invalid window") from None
    if start > end:
        raise OpenIntentError("local income evidence has an invalid window")
    if (
        opening_created_at_ms is None
        or start > opening_created_at_ms
        or end < closing_updated_at_ms
    ):
        raise OpenIntentError(
            "local income evidence window does not cover the retained order history"
        )
    return start, end


def _closing_cash(evidence: ClosingRecoveryEvidence) -> _ExpectedCash:
    """Derive expected income rows from a verified terminal close.

    Args:
        evidence: Retained USD-M terminal execution and reported realized PnL.

    Returns:
        Native commission and realized PnL indexed by income type and trade
        identity. A zero-fill receipt contributes no rows.

    Raises:
        OpenIntentError: A filled receipt lacks its margin asset or per-trade PnL.
    """
    fills = evidence.execution.fills
    if not fills:
        return {}
    margin_asset = evidence.execution.futures_margin_asset
    if margin_asset is None:
        raise OpenIntentError(
            "income comparison requires a filled USD-M receipt with margin evidence"
        )
    pnl = dict(evidence.futures_realized_pnl_by_trade)
    if pnl.keys() != {fill.trade_id for fill in fills}:
        raise OpenIntentError(
            "income comparison requires retained realized PnL per trade"
        )
    expected = {
        ("COMMISSION", fill.trade_id): (
            _decimal(fill.commission, signed=True).copy_negate(),
            fill.commission_asset,
        )
        for fill in fills
    }
    expected.update(
        {
            ("REALIZED_PNL", trade_id): (_decimal(amount, signed=True), margin_asset)
            for trade_id, amount in pnl.items()
        }
    )
    return expected


def _missing_nonzero(expected: _ExpectedCash, matched: set[tuple[str, str]]) -> int:
    """Count retained nonzero values without a matching supplied row.

    Args:
        expected: Verified cash by income type and trade ID for one group.
        matched: Exact identities matched in the supplied document.

    Returns:
        Number of nonzero rows missing from this group.
    """
    return sum(
        amount != 0 and key not in matched for key, (amount, _) in expected.items()
    )


def _funding_timing(
    rows: list[tuple[int, _Income]],
    *,
    opening_fills: tuple[TerminalFill, ...],
    opening_quantity: str,
    opening_completed_at_ms: int,
    closes: tuple[ClosingRecoveryEvidence, ...],
) -> list[dict[str, object]]:
    """Place supplied funding timestamps against retained local executions.

    Args:
        rows: Validated same-symbol funding rows and their input ordinals.
        opening_fills: Verified native fills of the original opening.
        opening_quantity: Exact native quantity of the matched opening receipt.
        opening_completed_at_ms: Terminal update time of the original opening.
        closes: Verified chronological close receipts up to the selected close.

    Returns:
        Per-row timing and exact local quantity where the timestamp falls
        strictly between known fill boundaries. Funding remains unattributed.
    """
    changes = [(fill.time_ms, _decimal(fill.quantity)) for fill in opening_fills]
    changes.extend(
        (fill.time_ms, _decimal(fill.quantity).copy_negate())
        for close in closes
        for fill in close.execution.fills
    )
    changes.sort()
    times: list[int] = []
    balances = [Decimal(0) if opening_fills else _decimal(opening_quantity)]
    with localcontext() as context:
        context.prec = 100
        for time_ms, change in changes:
            times.append(time_ms)
            balances.append(balances[-1] + change)

    terminal_end = closes[-1].execution.order.updated_at_ms
    observations = []
    for ordinal, income in rows:
        time_ms = income.time_ms
        index = bisect_left(times, time_ms)
        remaining = None
        if time_ms > terminal_end:
            timing = "after_selected_terminal_window"
        elif time_ms == opening_completed_at_ms or (
            index < len(times) and times[index] == time_ms
        ):
            timing = "at_execution_boundary"
        elif time_ms < opening_completed_at_ms and not index:
            timing = "before_opening_completion"
        else:
            timing = (
                "within_opening_execution"
                if time_ms < opening_completed_at_ms
                else "within_retained_window"
            )
            remaining = _text(balances[index])
        observations.append(
            {
                "income_row": ordinal,
                "time_ms": time_ms,
                "asset": income.asset,
                "amount": _text(income.amount),
                "timing": timing,
                "local_remaining_quantity": remaining,
            }
        )
    return observations


def inspect_futures_close_income(
    path: Path, inspection: ClosingRecoveryInspection, *, execution_scope_sha256: str
) -> dict[str, object]:
    """Compare supplied income with the selected local USD-M lot receipts.

    Args:
        path: Local JSON evidence bound to the exact scope and selected receipts.
        inspection: Verified local close and terminal fills from the original journal.
        execution_scope_sha256: Digest of that journal's enrolled execution scope.

    Returns:
        The input digest, match status and exact closing amounts by asset and
        type. Version 2 also compares original opening commissions and groups
        unattributed income by reason, native income type and asset. Version 3
        compares earlier retained reductions as a separate group and places
        same-symbol funding timestamps against retained local fills. Version 4
        also reports the supplied interval after verifying its bounds.

    Raises:
        OpenIntentError: Evidence is unavailable, invalid or conflicts with the close.
    """
    evidence = inspection.terminal_evidence
    if (
        evidence is None
        or inspection.recovery_sha256 is None
        or not evidence.execution.fills
    ):
        raise OpenIntentError(
            "income comparison requires a filled USD-M receipt with margin evidence"
        )
    closing_expected = _closing_cash(evidence)
    document, digest = _read_income_document(path)
    version = document.get("schema_version")
    if (
        type(version) is not int
        or version not in {1, 2, 3, 4}
        or document.get("execution_scope_sha256") != execution_scope_sha256
        or document.get("recovery_sha256") != inspection.recovery_sha256
    ):
        raise OpenIntentError(
            "local income evidence does not bind this scope and receipt"
        )
    rows = document.get("income")
    if not isinstance(rows, list) or len(rows) > _MAX_INCOME_ROWS:
        raise OpenIntentError("local income evidence has an invalid row list")

    opening_expected: _ExpectedCash = {}
    opening = inspection.futures_opening_receipt
    if version >= 2:
        if (
            opening is None
            or not opening.commissions_by_trade
            or document.get("opening_recovery_sha256") != opening.recovery_sha256
        ):
            raise OpenIntentError(
                "local income evidence does not bind a retained opening receipt"
            )
        opening_expected = {
            ("COMMISSION", trade_id): (
                _decimal(amount, signed=True).copy_negate(),
                asset,
            )
            for trade_id, asset, amount in opening.commissions_by_trade
        }
    history = inspection.futures_lot_history
    prior_expected: _ExpectedCash = {}
    if version >= 3:
        if (
            history is None
            or len(history.prior_receipts) != history.prior_terminal_orders
            or document.get("history_sha256") != history.history_sha256
        ):
            raise OpenIntentError(
                "local income evidence does not bind retained USD-M lot history"
            )
        for prior in history.prior_receipts:
            prior_expected.update(_closing_cash(prior))
    window = (
        _supplied_income_window(
            document.get("income_window"),
            opening_created_at_ms=opening.order_created_at_ms if opening else None,
            closing_updated_at_ms=evidence.execution.order.updated_at_ms,
        )
        if version == 4
        else None
    )
    expected = closing_expected | opening_expected | prior_expected
    transactions: set[tuple[str, str]] = set()
    matched: set[tuple[str, str]] = set()
    amounts: dict[str, dict[str, Decimal]] = {}
    prior_amounts: dict[str, dict[str, Decimal]] = {}
    opening_amounts: dict[str, Decimal] = {}
    unattributed_groups: dict[tuple[str, str, str], tuple[int, Decimal]] = {}
    funding_rows: list[tuple[int, _Income]] = []
    unattributed = 0
    with localcontext() as context:
        context.prec = 100
        for ordinal, row in enumerate(rows, start=1):
            income = _income_row(row)
            if window is not None and not window[0] <= income.time_ms <= window[1]:
                raise OpenIntentError("local income row is outside the supplied window")
            transaction = (income.kind, income.transaction_id)
            if transaction in transactions:
                raise OpenIntentError("local income evidence repeats a transaction")
            transactions.add(transaction)
            trade = (income.kind, income.trade_id or "")
            retained_cash = expected.get(trade)
            if not income.symbol:
                reason = "missing_symbol"
            elif income.symbol != inspection.symbol:
                reason = "different_symbol"
            elif income.trade_id is None:
                reason = "missing_trade_id"
            elif retained_cash is None:
                reason = "unmatched_trade_income"
            else:
                reason = None
            if reason is not None:
                unattributed += 1
                if version >= 2:
                    group = (reason, income.kind, income.asset)
                    count, total = unattributed_groups.get(group, (0, Decimal(0)))
                    unattributed_groups[group] = (count + 1, total + income.amount)
                if (
                    version >= 3
                    and income.kind == "FUNDING_FEE"
                    and income.symbol == inspection.symbol
                ):
                    funding_rows.append((ordinal, income))
                continue
            if trade in matched or (income.amount, income.asset) != retained_cash:
                raise OpenIntentError(
                    "local income evidence conflicts with retained trade cash"
                )
            matched.add(trade)
            if trade in opening_expected:
                opening_amounts[income.asset] = (
                    opening_amounts.get(income.asset, Decimal(0)) + income.amount
                )
            else:
                totals = prior_amounts if trade in prior_expected else amounts
                by_type = totals.setdefault(income.asset, {})
                by_type[income.kind] = (
                    by_type.get(income.kind, Decimal(0)) + income.amount
                )

    opening_matched = len(matched.intersection(opening_expected))
    prior_matched = len(matched.intersection(prior_expected))
    missing_opening = _missing_nonzero(opening_expected, matched)
    missing_closing = _missing_nonzero(closing_expected, matched)
    missing_prior = _missing_nonzero(prior_expected, matched)
    result: dict[str, object] = {
        "status": "incomplete"
        if missing_closing or missing_opening or missing_prior or unattributed
        else "matched",
        "income_evidence_sha256": digest,
        "matched_rows": len(matched) - opening_matched - prior_matched,
        "missing_nonzero_rows": missing_closing,
        "unattributed_rows": unattributed,
        "matched_amounts": {
            asset: {kind: _text(amount) for kind, amount in by_type.items()}
            for asset, by_type in amounts.items()
        },
    }
    if version >= 2:
        result["unattributed_groups"] = [
            {
                "reason": reason,
                "income_type": kind,
                "asset": asset,
                "row_count": count,
                "amount": _text(total),
            }
            for (reason, kind, asset), (count, total) in sorted(
                unattributed_groups.items()
            )
        ]
        result["opening_commissions"] = {
            "matched_rows": opening_matched,
            "missing_nonzero_rows": missing_opening,
            "matched_by_asset": {
                asset: _text(amount) for asset, amount in opening_amounts.items()
            },
        }
    if version >= 3 and history is not None:
        result["prior_closing_income"] = {
            "history_sha256": history.history_sha256,
            "matched_rows": prior_matched,
            "missing_nonzero_rows": missing_prior,
            "matched_amounts": {
                asset: {kind: _text(amount) for kind, amount in by_type.items()}
                for asset, by_type in prior_amounts.items()
            },
        }
        if (
            funding_rows
            and opening is not None
            and opening.order_updated_at_ms is not None
        ):
            result["funding_timing"] = _funding_timing(
                funding_rows,
                opening_fills=opening.fills,
                opening_quantity=opening.filled_quantity,
                opening_completed_at_ms=opening.order_updated_at_ms,
                closes=(*history.prior_receipts, evidence),
            )
    if window is not None:
        result["supplied_income_window"] = {
            "start_time_ms": window[0],
            "end_time_ms": window[1],
        }
    return result
