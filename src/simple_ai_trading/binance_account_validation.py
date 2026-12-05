"""Validate account quantity evidence before it can establish reconciled exposure."""

from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation


def _quantity(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    if number == 0.0 and isinstance(value, str):
        try:
            if not Decimal(value).is_zero():
                return None
        except InvalidOperation:
            return None
    return number


def _account_identity(value: object) -> str | None:
    if (
        not isinstance(value, str)
        or not value
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value)
    ):
        return None
    return value.upper()


def account_quantity_rejection(account: object, market_type: str) -> str | None:
    """Validate position quantities and exposure identities in one account snapshot.

    Args:
        account: Supplied account mapping with Spot balances or USD-M positions.
        market_type: Selected Spot or futures product.

    Returns:
        A reason code for the first invalid observation, or None for a valid snapshot.
    """
    if not isinstance(account, Mapping):
        return "account_payload_not_mapping"
    if market_type not in {"spot", "futures"}:
        return "account_market_type_invalid"
    futures = market_type == "futures"
    field = "positions" if futures else "balances"
    rows = account.get(field)
    if not isinstance(rows, list):
        return (
            "futures_positions_missing_or_not_list"
            if futures
            else "spot_balances_missing_or_not_list"
        )
    identity_field = "symbol" if futures else "asset"
    identities: set[tuple[str, str]] = set()
    one_way_by_symbol: dict[str, bool] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            return "account_quantity_row_not_mapping"
        identity = _account_identity(row.get(identity_field))
        if identity is None:
            return "account_quantity_identity_invalid"
        side = "SPOT"
        if futures:
            side = row.get("positionSide", "BOTH")
            if not isinstance(side, str) or side not in {"BOTH", "LONG", "SHORT"}:
                return "futures_position_side_invalid"
        key = (identity, side)
        if key in identities:
            return "account_quantity_identity_duplicate"
        identities.add(key)
        if futures:
            one_way = side == "BOTH"
            if one_way_by_symbol.setdefault(identity, one_way) != one_way:
                return "futures_position_modes_conflict"
            amount = _quantity(row.get("positionAmt"))
            if amount is None:
                return "futures_position_quantity_invalid"
            if (side == "LONG" and amount < 0) or (side == "SHORT" and amount > 0):
                return "futures_position_side_quantity_conflict"
        else:
            free = _quantity(row.get("free"))
            locked = _quantity(row.get("locked"))
            if (
                free is None
                or locked is None
                or free < 0
                or locked < 0
                or not math.isfinite(free + locked)
            ):
                return "spot_balance_quantity_invalid"
    return None


def futures_balance_rejection(account: Mapping[str, object]) -> str | None:
    """Validate unique wallet assets and finite amounts in a USD-M snapshot.

    Args:
        account: Supplied account mapping containing the exchange asset rows.

    Returns:
        A reason code for the first invalid observation, or None for valid wallet rows.
    """
    assets = account.get("assets")
    if not isinstance(assets, list):
        return "futures_assets_missing_or_not_list"
    seen: set[str] = set()
    for row in assets:
        asset = (
            _account_identity(row.get("asset")) if isinstance(row, Mapping) else None
        )
        if asset is None or asset in seen:
            return "futures_asset_identity_invalid"
        seen.add(asset)
        if any(
            _quantity(row.get(field)) is None
            for field in ("walletBalance", "availableBalance", "unrealizedProfit")
        ):
            return "futures_asset_balance_invalid"
    return None
