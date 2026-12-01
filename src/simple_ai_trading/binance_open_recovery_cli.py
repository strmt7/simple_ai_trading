"""Local inspection and explicitly admitted collection of a pending opening."""

from __future__ import annotations

import argparse

from .api import BinanceAPIError
from .binance_open_intents import OpenIntentError
from .binance_open_recovery import OpeningRecoveryInspection, inspect_opening_recovery
from .binance_recovery_cli_support import configured_credentials, read_payload
from .binance_recovery_reads import (
    RecoveryReadProgress,
    collect_stopped_opening_recovery,
)
from .binance_runtime_control import BinanceRuntimeControl, RuntimeControlError
from .binance_terminal_fills import terminal_fill_observation
from .positions import PositionsStore


def _inspection_payload(inspected: OpeningRecoveryInspection) -> dict:
    evidence = inspected.terminal_evidence
    return {
        "venue_origin": inspected.scope.origin,
        "market_type": inspected.scope.market_type,
        "execution_scope_sha256": inspected.scope.digest(),
        "client_order_id": inspected.client_order_id,
        "symbol": inspected.symbol,
        "request_sha256": inspected.request_sha256,
        "recovery_sha256": inspected.recovery_sha256,
        "retained_evidence": evidence is not None,
        "terminal_observation": terminal_fill_observation(evidence)
        if evidence is not None
        else None,
    }


def run_open_recovery(
    args: argparse.Namespace, *, load_runtime_fn=None
) -> tuple[int, dict]:
    action = args.action
    payload = {
        "schema_version": "owned-opening-operator-v1",
        "action": action,
        "order_submitted": False,
        "rearmed": False,
        "collection_outcome": "not_started" if action == "collect" else "not_requested",
    }
    progress = RecoveryReadProgress()
    read_payload(payload, progress)
    try:
        store = PositionsStore(args.data_dir)
        inspected = inspect_opening_recovery(store.opening_intents)
        payload.update(_inspection_payload(inspected))
        if action == "inspect":
            if any(
                value is not None
                for value in (
                    args.expected_scope_sha256,
                    args.expected_request_sha256,
                    args.read_timeout_seconds,
                )
            ):
                raise OpenIntentError(
                    "opening inspection accepts local selection options"
                )
            pending = inspected.client_order_id is not None
            payload.update(
                status="pending" if pending else "no_pending_opening",
                message=(
                    "Inspected the unresolved local opening."
                    if pending
                    else "The journal has no unresolved opening."
                ),
            )
            return 0, payload
        if (
            inspected.request_sha256 is None
            or args.expected_scope_sha256 != inspected.scope.digest()
            or args.expected_request_sha256 != inspected.request_sha256
        ):
            raise OpenIntentError(
                "collect requires the exact opening scope and request digests"
            )
        control = BinanceRuntimeControl(
            args.runtime_control or store.root / "binance_runtime_control.sqlite3",
            enrollment_path=args.runtime_enrollment,
        )
        collect_stopped_opening_recovery(
            store,
            scope=inspected.scope,
            expected_request_sha256=inspected.request_sha256,
            control=control,
            credential_provider=lambda: configured_credentials(
                inspected.scope, load_runtime_fn
            ),
            execution_enrollment_path=args.execution_enrollment,
            timeout_seconds=20
            if args.read_timeout_seconds is None
            else args.read_timeout_seconds,
            progress=progress,
        )
        read_payload(payload, progress)
        retained = inspect_opening_recovery(store.opening_intents)
        if (
            retained.scope != inspected.scope
            or retained.request_sha256 != inspected.request_sha256
            or retained.recovery_sha256 is None
        ):
            raise OpenIntentError(
                "collection returned without exact request-bound opening evidence"
            )
        payload.update(_inspection_payload(retained))
        payload.update(
            status="collected",
            collection_outcome="cached" if progress.retained_reused else "retained",
            message="Retained terminal opening evidence under Stop.",
        )
        return 0, payload
    except (OpenIntentError, RuntimeControlError, BinanceAPIError) as exc:
        read_payload(payload, progress)
        payload.update(status="unavailable", message=str(exc))
        if action == "collect" and progress.order_state != "not_started":
            payload["collection_outcome"] = "unknown"
            if payload.get("retained_evidence") is False:
                payload["retained_evidence"] = None
        return 2, payload
