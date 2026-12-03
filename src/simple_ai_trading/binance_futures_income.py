"""Compare supplied USD-M income with one retained closing order."""

from __future__ import annotations

import json
import re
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

_MAX_INCOME_BYTES = 2 * 1024 * 1024
_MAX_INCOME_ROWS = 4_000


@dataclass(frozen=True)
class _Income:
    symbol: str
    kind: str
    asset: str
    amount: Decimal
    transaction_id: str
    trade_id: str | None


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
    _time(row.get("time"))
    trade_id = row.get("tradeId")
    return _Income(
        symbol,
        kind,
        asset,
        _decimal(row.get("income"), signed=True),
        execution_id(row.get("tranId")),
        None if trade_id is None or trade_id == "" else execution_id(trade_id),
    )


def inspect_futures_close_income(
    path: Path, inspection: ClosingRecoveryInspection, *, execution_scope_sha256: str
) -> dict[str, object]:
    """Compare supplied closing commissions and realized PnL by native trade ID.

    Args:
        path: Local JSON evidence with the exact scope and close receipt digests.
        inspection: Verified local close and terminal fills from the original journal.
        execution_scope_sha256: Digest of that journal's enrolled execution scope.

    Returns:
        The input digest, match status and exact matched amounts by asset and
        income type. Other supplied transactions remain unattributed.

    Raises:
        OpenIntentError: Evidence is unavailable, invalid or conflicts with the close.
    """
    evidence = inspection.terminal_evidence
    if (
        evidence is None
        or inspection.recovery_sha256 is None
        or evidence.execution.futures_margin_asset is None
        or not evidence.execution.fills
    ):
        raise OpenIntentError(
            "income comparison requires a filled USD-M receipt with margin evidence"
        )
    fills = evidence.execution.fills
    margin_asset = evidence.execution.futures_margin_asset
    pnl = dict(evidence.futures_realized_pnl_by_trade)
    if pnl.keys() != {fill.trade_id for fill in fills}:
        raise OpenIntentError(
            "income comparison requires retained realized PnL per trade"
        )
    document, digest = _read_income_document(path)
    if (
        type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
        or document.get("execution_scope_sha256") != execution_scope_sha256
        or document.get("recovery_sha256") != inspection.recovery_sha256
    ):
        raise OpenIntentError(
            "local income evidence does not bind this scope and receipt"
        )
    rows = document.get("income")
    if not isinstance(rows, list) or len(rows) > _MAX_INCOME_ROWS:
        raise OpenIntentError("local income evidence has an invalid row list")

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

    transactions: set[tuple[str, str]] = set()
    matched: set[tuple[str, str]] = set()
    amounts: dict[str, dict[str, Decimal]] = {}
    unattributed = 0
    with localcontext() as context:
        context.prec = 100
        for row in rows:
            income = _income_row(row)
            transaction = (income.kind, income.transaction_id)
            if transaction in transactions:
                raise OpenIntentError("local income evidence repeats a transaction")
            transactions.add(transaction)
            if income.symbol != inspection.symbol or income.trade_id is None:
                unattributed += 1
                continue
            key = (income.kind, income.trade_id)
            if key not in expected:
                unattributed += 1
                continue
            if key in matched or (income.amount, income.asset) != expected[key]:
                raise OpenIntentError(
                    "local income evidence conflicts with retained trade cash"
                )
            matched.add(key)
            by_type = amounts.setdefault(income.asset, {})
            by_type[income.kind] = by_type.get(income.kind, Decimal(0)) + income.amount

    missing = sum(
        amount != 0 and key not in matched for key, (amount, _) in expected.items()
    )
    return {
        "status": "incomplete" if missing or unattributed else "matched",
        "income_evidence_sha256": digest,
        "matched_rows": len(matched),
        "missing_nonzero_rows": missing,
        "unattributed_rows": unattributed,
        "matched_amounts": {
            asset: {kind: _text(amount) for kind, amount in by_type.items()}
            for asset, by_type in amounts.items()
        },
    }
