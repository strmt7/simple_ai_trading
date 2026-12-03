"""Shared operator messages, credential binding and read observations."""

from __future__ import annotations

from .binance_api_contract import default_base_url
from .binance_execution_scope import BinanceExecutionScope
from .binance_open_intents import OpenIntentError
from .binance_recovery_reads import RecoveryReadProgress


UNCONFIRMED_APPLICATION_MESSAGE = (
    "Application may have committed. Inspect the same client order ID. "
    "Retry only the local application."
)


def configured_credentials(
    scope: BinanceExecutionScope, load_runtime_fn
) -> tuple[str, str]:
    """Resolve configured credentials for an admitted recovery read.

    Args:
        scope: Original enrolled product, origin, and key identity.
        load_runtime_fn: Optional configuration loader. None selects the normal
            private runtime configuration.

    Returns:
        API key and API secret for the exact enrolled scope.

    Raises:
        OpenIntentError: The configured origin, product, or key identity differs.
    """
    if load_runtime_fn is None:
        from .config import load_runtime

        load_runtime_fn = load_runtime
    runtime = load_runtime_fn()
    origin, _ = default_base_url(
        runtime.testnet, runtime.market_type, demo=getattr(runtime, "demo", False)
    )
    if (
        runtime.market_type != scope.market_type
        or origin != scope.origin
        or BinanceExecutionScope.from_api_key(
            origin, runtime.market_type, runtime.api_key
        )
        != scope
    ):
        raise OpenIntentError("configured credentials differ from original scope")
    return runtime.api_key, runtime.api_secret


def mark_collection_unknown(payload: dict) -> None:
    """Clear post-collection evidence fields pending a fresh local inspection.

    Args:
        payload: Mutable operator report retaining any prior inspection status.
    """
    payload.update(
        collection_outcome="unknown",
        retained_evidence=None,
        recovery_sha256=None,
        terminal_observation=None,
    )


def read_payload(payload: dict, progress: RecoveryReadProgress) -> None:
    """Attach the conservative account-read status to the result in place.

    Args:
        payload: Mutable operator report receiving the read status fields.
        progress: Separate order and trade-page observations for this attempt.
    """
    states = (progress.order_state, progress.trades_state)
    payload.update(
        account_queried=True
        if "response_received" in states
        else None
        if "attempted" in states
        else False,
        order_read_state=progress.order_state,
        trades_read_state=progress.trades_state,
    )
