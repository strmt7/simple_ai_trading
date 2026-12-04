"""Explicit local inspection, collection and terminal opening resolution."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys

from .binance_api_contract import BinanceAPIError
from .binance_open_intents import OpenIntentError
from .binance_open_recovery import (
    OpeningRecoveryInspection,
    apply_opening_recovery,
    inspect_opening_recovery,
)
from .binance_recovery_cli_support import (
    UNCONFIRMED_APPLICATION_MESSAGE,
    configured_credentials,
    mark_collection_unknown,
    read_payload,
)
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
        "local_intent_state": inspected.local_intent_state,
        "application_recorded": inspected.application_recorded,
        "inventory_application_recorded": inspected.inventory_application_recorded,
        "retained_evidence": evidence is not None,
        "terminal_observation": terminal_fill_observation(evidence)
        if evidence is not None
        else None,
    }


def run_open_recovery(
    args: argparse.Namespace, *, load_runtime_fn=None
) -> tuple[int, dict]:
    """Inspect, collect, or apply one operation in the selected opening journal.

    Args:
        args: Parsed action, profile, exact selection, and required digests.
        load_runtime_fn: Optional private configuration loader used only when
            an admitted collection needs an authenticated read.

    Returns:
        Exit code and structured result with read and application outcomes.
        If the application outcome is unknown, the post-attempt intent state
        and application receipt fields are null.
    """
    action = args.action
    payload = {
        "schema_version": "owned-opening-operator-v1",
        "action": action,
        "order_submitted": False,
        "rearmed": False,
        "application_outcome": "not_started" if action == "apply" else "not_requested",
        "collection_outcome": "not_started" if action == "collect" else "not_requested",
    }
    progress = RecoveryReadProgress()
    read_payload(payload, progress)
    try:
        if action == "apply" and args.client_order_id is None:
            raise OpenIntentError(
                "opening application requires the exact client order ID"
            )
        if action == "collect" and args.client_order_id is not None:
            raise OpenIntentError(
                "collection selects the unresolved opening by its request digest"
            )
        if action != "collect" and (
            args.expected_request_sha256 is not None
            or args.read_timeout_seconds is not None
        ):
            raise OpenIntentError("request digest and timeout apply to collection")
        if action != "apply" and args.expected_recovery_sha256 is not None:
            raise OpenIntentError("recovery digest applies to terminal application")
        store = PositionsStore(args.data_dir)
        inspected = inspect_opening_recovery(
            store.opening_intents, client_id=args.client_order_id
        )
        payload.update(_inspection_payload(inspected))
        cached_at_inspection = inspected.terminal_evidence is not None
        payload["retained_evidence_at_inspection"] = cached_at_inspection
        if action == "inspect":
            if args.expected_scope_sha256 is not None:
                raise OpenIntentError(
                    "opening inspection accepts local selection options"
                )
            if inspected.local_intent_state == "RECORDED":
                message = (
                    "The retained opening application is recorded."
                    if inspected.application_recorded
                    else "The selected opening is recorded in the local journal."
                )
                payload.update(status="recorded", message=message)
            elif inspected.local_intent_state == "UNKNOWN":
                payload.update(
                    status="pending", message="Inspected the unresolved local opening."
                )
            else:
                payload.update(
                    status="no_pending_opening",
                    message="The journal has no unresolved opening.",
                )
            return 0, payload
        if args.expected_scope_sha256 != inspected.scope.digest():
            raise OpenIntentError("action requires the exact opening scope digest")
        control = BinanceRuntimeControl(
            args.runtime_control or store.root / "binance_runtime_control.sqlite3",
            enrollment_path=args.runtime_enrollment,
        )
        if action == "apply":
            if (
                inspected.recovery_sha256 is None
                or args.expected_recovery_sha256 != inspected.recovery_sha256
            ):
                raise OpenIntentError(
                    "apply requires the exact retained opening evidence digest"
                )
            payload.update(
                application_outcome="unknown",
                application_recorded=None,
                inventory_application_recorded=None,
                local_intent_state=None,
            )
            position = apply_opening_recovery(
                store,
                client_id=args.client_order_id,
                scope=inspected.scope,
                expected_recovery_sha256=inspected.recovery_sha256,
                control=control,
                execution_enrollment_path=args.execution_enrollment,
            )
            payload.update(
                status="applied",
                application_outcome="applied",
                application_recorded=True,
                local_intent_state="RECORDED",
                opening_intent_resolved=True,
                inventory_applied=position is not None,
                inventory_application_recorded=position is not None,
                message=(
                    "Applied the retained terminal Spot opening under Stop."
                    if position is not None
                    else "Resolved the retained zero-fill opening under Stop."
                ),
            )
            if position is not None:
                payload.update(
                    exchange_order_id=position.open_exchange_order_id,
                    owned_quantity=f"{position.qty:.8f}".rstrip("0").rstrip("."),
                )
            return 0, payload
        if (
            inspected.request_sha256 is None
            or args.expected_request_sha256 != inspected.request_sha256
        ):
            raise OpenIntentError("collect requires the exact opening request digest")
        if cached_at_inspection:
            mark_collection_unknown(payload)
        collected = collect_stopped_opening_recovery(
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
            reuse_retained_only=cached_at_inspection,
        )
        read_payload(payload, progress)
        retained = inspect_opening_recovery(
            store.opening_intents, client_id=inspected.client_order_id
        )
        if (
            retained.scope != inspected.scope
            or retained.request_sha256 != inspected.request_sha256
            or retained.recovery_sha256 is None
            or retained.terminal_evidence != collected
        ):
            raise OpenIntentError(
                "Collected opening evidence changed or is unavailable. Inspect the original journal."
            )
        payload.update(_inspection_payload(retained))
        payload.update(
            status="collected",
            collection_outcome="cached" if progress.retained_reused else "retained",
            message="Retained terminal opening evidence under Stop.",
        )
        return 0, payload
    except (OpenIntentError, RuntimeControlError, BinanceAPIError) as exc:
        message = str(exc)
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError):
        message = (
            "Local opening recovery storage or scope is unavailable. "
            "Preserve the original files and inspect the same opening."
        )
    read_payload(payload, progress)
    payload.update(status="unavailable", message=message)
    if action == "collect" and (
        progress.retained_lookup_started
        or progress.retained_reused
        or progress.order_state != "not_started"
    ):
        mark_collection_unknown(payload)
    return 2, payload


def command_recover_open(args: argparse.Namespace, *, load_runtime_fn=None) -> int:
    """Render one opening recovery result for the selected profile.

    Args:
        args: Parsed opening recovery action, profile and output format.
        load_runtime_fn: Optional private configuration loader for collection.

    Returns:
        Zero for a completed action or two with an unavailable result on stderr.
    """
    status, payload = run_open_recovery(args, load_runtime_fn=load_runtime_fn)
    output = sys.stdout if status == 0 else sys.stderr
    if args.json:
        print(json.dumps(payload, indent=2), file=output)
    else:
        print(payload["message"], file=output)
        if payload["application_outcome"] == "unknown":
            print(f"  {UNCONFIRMED_APPLICATION_MESSAGE}", file=output)
        if status == 0 and payload.get("client_order_id") is not None:
            print(
                f"  {payload['market_type']} {payload['symbol']} client={payload['client_order_id']}",
                file=output,
            )
            print(f"  scope_sha256={payload['execution_scope_sha256']}", file=output)
            print(f"  request_sha256={payload['request_sha256']}", file=output)
            print(
                f"  recovery_sha256={payload['recovery_sha256'] or 'absent'}",
                file=output,
            )
    return status
