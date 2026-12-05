"""Binance endpoint selection and errors shared by local and HTTP code."""

from __future__ import annotations

import os

from .binance_execution_scope import (
    BINANCE_FUTURES_DEMO,
    BINANCE_FUTURES_TESTNET,
    BINANCE_SPOT_DEMO,
    BINANCE_SPOT_TESTNET,
)

BINANCE_SPOT_LIVE = "https://api.binance.com"
BINANCE_FUTURES_LIVE = "https://fapi.binance.com"


class BinanceAPIError(RuntimeError):
    """Raised for invalid requests or failed Binance responses."""


def default_base_url(
    testnet: bool, market_type: str, *, demo: bool = False
) -> tuple[str, str]:
    """Resolve the configured Binance origin and its API path prefix.

    Args:
        testnet: Select the product's official testnet by default.
        market_type: Product, either spot or futures.
        demo: Select the official demo origin unless an override takes precedence.

    Returns:
        Origin and API path prefix. This function reads environment overrides
        and leaves validation of the resulting origin to the caller.
    """
    common_override = os.getenv("BINANCE_BASE_URL", "").strip()
    if market_type == "futures":
        futures_override = os.getenv("BINANCE_FUTURES_BASE_URL", "").strip()
        if futures_override:
            return futures_override, "fapi"
        if common_override:
            return common_override, "fapi"
        if demo:
            return BINANCE_FUTURES_DEMO, "fapi"
        return (BINANCE_FUTURES_TESTNET if testnet else BINANCE_FUTURES_LIVE, "fapi")
    spot_override = os.getenv("BINANCE_SPOT_BASE_URL", "").strip()
    if spot_override:
        return spot_override, "api"
    if common_override:
        return common_override, "api"
    if demo:
        return BINANCE_SPOT_DEMO, "api"
    return (BINANCE_SPOT_TESTNET if testnet else BINANCE_SPOT_LIVE, "api")


def has_api_credentials(runtime: object) -> bool:
    """Check whether the selected settings contain both credential values.

    Args:
        runtime: Settings object with Binance API key and secret fields.

    Returns:
        True when both fields contain text after trimming surrounding whitespace.
    """
    api_key = str(getattr(runtime, "api_key", "") or "").strip()
    api_secret = str(getattr(runtime, "api_secret", "") or "").strip()
    return bool(api_key and api_secret)


def credential_required_message(action: str) -> str:
    """Describe the missing-credentials step for a signed operator action.

    Args:
        action: Visible name of the command or operation.

    Returns:
        Text that directs the operator to connection settings.
    """
    return f"{action} requires Binance API key and secret in Connection settings."
