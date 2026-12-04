"""Explicit inspection, bounded collection and application of owned close evidence."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
import re
import sqlite3

from .binance_api_contract import BinanceAPIError
from .binance_close_application import (
    apply_closing_recovery,
    inspect_closing_recovery,
    pending_closing_client_ids,
)
from .binance_close_intents import validate_closing_client_id
from .binance_close_observation import (
    terminal_close_observation as _terminal_observation,
)
from .binance_execution_scope import BinanceExecutionScope
from .binance_open_intents import OpenIntentError
from .binance_recovery_cli_support import (
    UNCONFIRMED_APPLICATION_MESSAGE,
    configured_credentials as _configured_credentials,
    mark_collection_unknown,
    read_payload as _read_payload,
)
from .binance_runtime_control import BinanceRuntimeControl, RuntimeControlError
from .binance_recovery_reads import (
    RecoveryReadProgress,
    _validated_timeout,
    collect_stopped_closing_recovery,
)
from .positions import PositionsStore


def _original_scope(store: PositionsStore) -> tuple[BinanceExecutionScope, str]:
    journal = store.opening_intents
    with closing(journal._connect()) as connection:
        connection.execute("BEGIN")
        scope = journal._original_scope(connection)
    return scope, scope.digest()


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def run_close_recovery(
    args: argparse.Namespace, *, load_runtime_fn=None
) -> tuple[int, dict]:
    """Inspect, collect, or apply one operation in the selected close journal.

    Args:
        args: Parsed action, profile, exact selection, and required digests.
        load_runtime_fn: Optional private configuration loader used only when
            an admitted collection needs an authenticated read.

    Returns:
        Exit code and structured result with read and application outcomes.
        If the application outcome is unknown, the post-attempt intent state
        and application receipt fields are null.
    """
    selected_action = getattr(args, "action", "inspect")
    listing = getattr(args, "list_pending", False) is True
    action = "list_pending" if listing else selected_action
    payload = {
        "schema_version": "owned-close-operator-v2",
        "action": action,
        "account_queried": False,
        "order_submitted": False,
        "rearmed": False,
        "application_outcome": "not_requested" if action != "apply" else "not_started",
        "collection_outcome": "not_started" if action == "collect" else "not_requested",
    }
    progress = RecoveryReadProgress()
    _read_payload(payload, progress)
    try:
        if selected_action not in {"inspect", "collect", "apply"}:
            raise OpenIntentError("choose inspect, collect or apply explicitly")
        client_id = getattr(args, "client_order_id", None)
        after = getattr(args, "after_client_order_id", None)
        if listing:
            if client_id is not None or selected_action != "inspect":
                raise OpenIntentError("pending selection requires listing options")
            if after is not None:
                validate_closing_client_id(after)
        else:
            client_id = validate_closing_client_id(client_id)
            if after is not None:
                raise OpenIntentError("the page cursor requires pending selection")
        scope_digest = getattr(args, "expected_scope_sha256", None)
        recovery_digest = getattr(args, "expected_recovery_sha256", None)
        request_digest = getattr(args, "expected_request_sha256", None)
        timeout = getattr(args, "read_timeout_seconds", None)
        income_path = getattr(args, "income_evidence", None)
        if income_path is not None and action != "inspect":
            raise OpenIntentError("income evidence requires inspection of one close")
        if action == "apply" and not (
            _digest(scope_digest) and _digest(recovery_digest)
        ):
            raise OpenIntentError(
                "apply requires both exact digests from local inspection"
            )
        if action == "collect" and not (
            _digest(scope_digest) and _digest(request_digest)
        ):
            raise OpenIntentError(
                "collect requires exact scope and request inspection digests"
            )
        if action in {"inspect", "list_pending"} and any(
            value is not None
            for value in (scope_digest, recovery_digest, request_digest, timeout)
        ):
            selection = "listing" if listing else "inspection"
            raise OpenIntentError(
                f"{selection} does not accept collection/application-only options"
            )
        if (
            action == "apply" and (request_digest is not None or timeout is not None)
        ) or (action == "collect" and recovery_digest is not None):
            raise OpenIntentError("selected recovery action has incompatible options")
        if action == "collect":
            timeout = _validated_timeout(20.0 if timeout is None else timeout)
        directory = getattr(args, "data_dir", None)
        if not isinstance(directory, (str, Path)) or not str(directory):
            raise OpenIntentError("select an existing owned execution directory")
        store = PositionsStore(Path(directory))
        scope, observed_scope_digest = _original_scope(store)
        if listing:
            client_ids, next_cursor = pending_closing_client_ids(
                store, scope=scope, after_client_id=after
            )
            payload.update(
                status="listed",
                venue_origin=scope.origin,
                market_type=scope.market_type,
                execution_scope_sha256=observed_scope_digest,
                pending_client_order_ids=list(client_ids),
                next_after_client_order_id=next_cursor,
                message=f"Listed {len(client_ids)} unresolved local close IDs.",
            )
            return 0, payload
        inspection = inspect_closing_recovery(store, scope=scope, client_id=client_id)
        observed_recovery_digest = inspection.recovery_sha256
        cached_at_inspection = observed_recovery_digest is not None
        payload.update(
            client_order_id=client_id,
            venue_origin=scope.origin,
            market_type=scope.market_type,
            execution_scope_sha256=observed_scope_digest,
            recovery_sha256=observed_recovery_digest,
            request_sha256=inspection.request_sha256,
            symbol=inspection.symbol,
            retained_evidence=cached_at_inspection,
            retained_evidence_at_inspection=cached_at_inspection,
            local_intent_state=inspection.local_intent_state,
            application_recorded=inspection.application_recorded,
            terminal_observation=_terminal_observation(
                inspection.terminal_evidence,
                futures_opening_receipt=inspection.futures_opening_receipt,
                futures_lot_history=inspection.futures_lot_history,
                symbol=inspection.symbol,
            ),
        )
        if action == "inspect":
            if income_path is not None:
                from .binance_futures_income import inspect_futures_close_income

                payload["income_reconciliation"] = inspect_futures_close_income(
                    Path(income_path),
                    inspection,
                    execution_scope_sha256=observed_scope_digest,
                )
            payload.update(
                status="inspected",
                application_admission_checked=False,
                message=(
                    "Local application receipt committed; ledger projections were not inspected. No account state was queried."
                    if inspection.application_recorded
                    else "Retained evidence validated; application checks remain pending. No account state was queried."
                    if observed_recovery_digest is not None
                    else "Unresolved request inspected; terminal evidence is absent. No account state was queried."
                ),
            )
            return 0, payload
        if (
            scope_digest != observed_scope_digest
            or (action == "apply" and recovery_digest != observed_recovery_digest)
            or (action == "collect" and request_digest != inspection.request_sha256)
        ):
            raise OpenIntentError(
                "selected scope or retained evidence differs from the inspected digests"
            )
        control_path = (
            getattr(args, "runtime_control", None)
            or store.root / "binance_runtime_control.sqlite3"
        )
        control = BinanceRuntimeControl(
            control_path, enrollment_path=getattr(args, "runtime_enrollment", None)
        )
        if action == "collect":
            if cached_at_inspection:
                mark_collection_unknown(payload)
            collected = collect_stopped_closing_recovery(
                store,
                scope=scope,
                client_id=client_id,
                expected_request_sha256=request_digest,
                control=control,
                credential_provider=lambda: _configured_credentials(
                    scope, load_runtime_fn
                ),
                execution_enrollment_path=getattr(args, "execution_enrollment", None),
                timeout_seconds=timeout,
                progress=progress,
                reuse_retained_only=cached_at_inspection,
            )
            mark_collection_unknown(payload)
            _read_payload(payload, progress)
            retained = inspect_closing_recovery(store, scope=scope, client_id=client_id)
            if (
                retained.recovery_sha256 is None
                or retained.request_sha256 != request_digest
                or retained.terminal_evidence != collected
            ):
                raise OpenIntentError(
                    "Collected closing evidence changed or is unavailable. Inspect the original journal."
                )
            payload.update(
                status="collected",
                collection_outcome="cached" if progress.retained_reused else "retained",
                retained_evidence=True,
                recovery_sha256=retained.recovery_sha256,
                local_intent_state=retained.local_intent_state,
                application_recorded=retained.application_recorded,
                terminal_observation=_terminal_observation(
                    retained.terminal_evidence,
                    futures_opening_receipt=retained.futures_opening_receipt,
                    futures_lot_history=retained.futures_lot_history,
                    symbol=retained.symbol,
                ),
                message="Retained terminal evidence is available for separate application.",
            )
            return 0, payload
        payload.update(
            application_outcome="unknown",
            application_recorded=None,
            local_intent_state=None,
        )
        result = apply_closing_recovery(
            store,
            client_id=client_id,
            scope=scope,
            expected_recovery_sha256=recovery_digest,
            control=control,
            execution_enrollment_path=getattr(args, "execution_enrollment", None),
        )
        payload.update(
            status="applied",
            application_outcome="applied",
            application_recorded=True,
            local_intent_state="RECORDED",
            result=asdict(result),
            message=(
                "Applied retained closing evidence under Stop."
                if result.inventory_applied
                else "Resolved the retained zero-fill USD-M close under Stop."
            ),
        )
        return 0, payload
    except OpenIntentError as exc:
        payload.update(status="blocked", message=str(exc))
    except BinanceAPIError:
        payload.update(
            status="blocked",
            message="Recovery read failed or expired. Inspect retained state; no order was submitted.",
        )
    except RuntimeControlError:
        payload.update(
            status="blocked",
            message="Recovery requires available enrolled, ownerless, Stop-latched control. Preserve unresolved ownership and do not rearm.",
        )
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError):
        # Local paths and malformed retained payload values do not enter diagnostics.
        payload.update(
            status="blocked",
            message="Local recovery storage or scope is unavailable or malformed. Preserve the original files.",
        )
    if action == "collect" and progress.collection_started:
        mark_collection_unknown(payload)
    _read_payload(payload, progress)
    return 2, payload


def command_recover_close(args: argparse.Namespace, *, load_runtime_fn=None) -> int:
    """Render one closing recovery result for the selected profile.

    Args:
        args: Parsed closing recovery action, profile and output format.
        load_runtime_fn: Optional private configuration loader for collection.

    Returns:
        Zero for a completed action or two with a blocked result on stderr.
    """
    status, payload = run_close_recovery(args, load_runtime_fn=load_runtime_fn)
    output = sys.stdout if status == 0 else sys.stderr
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2), file=output)
    else:
        print(f"recover-close: {payload['status']} - {payload['message']}", file=output)
        if status == 0 and payload["action"] == "list_pending":
            for client_id in payload["pending_client_order_ids"]:
                print(f"  {client_id}", file=output)
            if payload["next_after_client_order_id"] is not None:
                print(
                    f"  next_after_client_order_id={payload['next_after_client_order_id']}",
                    file=output,
                )
        elif status == 0 and payload["action"] == "inspect":
            print(
                f"  {payload['market_type']} {payload['venue_origin']} client={payload['client_order_id']}",
                file=output,
            )
            print(
                f"  local_intent={payload['local_intent_state']} application_receipt={'committed' if payload['application_recorded'] else 'absent'}",
                file=output,
            )
            print(f"  scope_sha256={payload['execution_scope_sha256']}", file=output)
            print(f"  request_sha256={payload['request_sha256']}", file=output)
            print(
                f"  recovery_sha256={payload['recovery_sha256'] or 'absent'}",
                file=output,
            )
            terminal = payload.get("terminal_observation") or {}
            history = terminal.get("futures_lot_history", {})
            if required_window := history.get("required_income_window"):
                print(
                    f"  required_income_window start_time_ms={required_window['start_time_ms']} "
                    f"end_time_ms={required_window['end_time_ms']}",
                    file=output,
                )
            if income := payload.get("income_reconciliation"):
                print(
                    f"  income={income['status']} matched={income['matched_rows']} "
                    f"missing={income['missing_nonzero_rows']} unattributed={income['unattributed_rows']}",
                    file=output,
                )
                for name in ("opening_commissions", "prior_closing_income"):
                    if summary := income.get(name):
                        print(
                            f"  {name} matched={summary['matched_rows']} "
                            f"missing={summary['missing_nonzero_rows']}",
                            file=output,
                        )
                if window := income.get("supplied_income_window"):
                    print(
                        f"  supplied_income_window start_time_ms={window['start_time_ms']} "
                        f"end_time_ms={window['end_time_ms']}",
                        file=output,
                    )
        elif status == 0 and payload["action"] == "collect":
            print(
                f"  collection={payload['collection_outcome']} order_read={payload['order_read_state']} trades_read={payload['trades_read_state']}",
                file=output,
            )
            print(f"  recovery_sha256={payload['recovery_sha256']}", file=output)
        elif status == 0:
            result = payload["result"]
            print(
                f"  terminal={result['terminal_status']} executed={result['executed_quantity']} remaining={result['remaining_quantity']}",
                file=output,
            )
        elif payload["application_outcome"] == "unknown":
            print(f"  {UNCONFIRMED_APPLICATION_MESSAGE}", file=output)
        elif payload["action"] == "collect":
            print(
                f"  collection={payload['collection_outcome']} order_read={payload['order_read_state']} trades_read={payload['trades_read_state']}; inspect retained state before retrying; never resubmit the order.",
                file=output,
            )
    return status
