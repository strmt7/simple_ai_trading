"""Exact local input contract for market universe observations."""

from __future__ import annotations

from collections.abc import Iterable

from .assets import DEFAULT_QUOTE_ASSET, SUPPORTED_MAJOR_QUOTE_ASSETS, normalize_symbol


def normalize_universe_symbols(values: Iterable[str]) -> tuple[str, ...]:
    """Normalize an explicitly selected universe without inventing defaults.

    Args:
        values: Requested native symbols in selection order, or comma-separated text.

    Returns:
        Normalized distinct symbols in first-observed order.

    Raises:
        ValueError: The selection is empty or contains an invalid symbol identity.
    """
    if isinstance(values, str):
        values = values.split(",")
    normalized = tuple(
        dict.fromkeys(normalize_symbol(value, default="") for value in values)
    )
    if not normalized or "" in normalized:
        raise ValueError("market universe requires valid requested symbols")
    return normalized


def normalize_universe_quote(value: object) -> str:
    """Validate the selected supported native quote asset.

    Args:
        value: Requested quote asset, or an omitted value for the default.

    Returns:
        Canonical USDC or USDT quote asset.

    Raises:
        ValueError: The selected quote does not belong to the supported universe.
    """
    quote = str(value or DEFAULT_QUOTE_ASSET).strip().upper()
    if quote not in SUPPORTED_MAJOR_QUOTE_ASSETS:
        raise ValueError("market universe quote must be USDC or USDT")
    return quote
