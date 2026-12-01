"""Shared operator credential binding and read observations for Binance recovery."""

from __future__ import annotations

from .api import _default_base_url
from .binance_execution_scope import BinanceExecutionScope
from .binance_open_intents import OpenIntentError
from .binance_recovery_reads import RecoveryReadProgress


def configured_credentials(scope: BinanceExecutionScope, load_runtime_fn):
    """Resolve private configuration only when the admitted collector calls it."""
    if load_runtime_fn is None:
        from .config import load_runtime

        load_runtime_fn = load_runtime
    runtime = load_runtime_fn()
    origin, _ = _default_base_url(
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


def read_payload(payload: dict, progress: RecoveryReadProgress) -> None:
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
