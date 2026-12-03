"""Local Polymarket status and durable operator controls."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .polymarket_live import PolymarketLiveError, PolymarketLiveOrderLedger
from .polymarket_live_activation import load_polymarket_live_activation
from .polymarket_runtime_control import PolymarketRuntimeControl


POLYMARKET_LOCAL_ACTIONS = frozenset(
    {
        "status",
        "inspect-control",
        "enroll-control",
        "recover-control-enrollment",
        "pause",
        "resume",
    }
)


_POLYMARKET_LIVE_STATUS_BOUNDARY: dict[str, object] = {
    "schema_version": "polymarket-live-operator-status-v2",
    "venue": "polymarket",
    "execution_mode": "authenticated_live_clob_v2",
    "execution_venue": "polymarket_clob_v2",
    "settlement_venue": "polymarket_polygon",
    "symbol": "BTC",
    "paper_execution": False,
    "paper_fallback_allowed": False,
    "binance_required_for_core_model": False,
    "binance_public_predictor_optional": True,
    "binance_public_predictor_data_allowed": True,
    "binance_public_predictor_trading_authority": False,
    "binance_credentials_allowed": False,
    "binance_account_authority": False,
    "binance_execution_authority": False,
    "binance_position_authority": False,
    "binance_risk_or_stop_authority": False,
}


def _local_status(
    path: Path,
    *,
    enrollment_path: str | None = None,
    ledger_for: Callable[[Path], PolymarketLiveOrderLedger] = PolymarketLiveOrderLedger,
) -> dict[str, object]:
    if not path.exists():
        return {
            **_POLYMARKET_LIVE_STATUS_BOUNDARY,
            "ledger": str(path),
            "ledger_exists": False,
            "open_owned_order_count": 0,
            "owned_position_count": 0,
            "unresolved_redemption_count": 0,
            "runtime_state": "unconfigured",
            "can_open": False,
            "reason": "authenticated_preflight_required",
        }
    ledger = ledger_for(path)
    try:
        runtime_control = PolymarketRuntimeControl(
            path, enrollment_path=enrollment_path
        ).snapshot()
    except PolymarketLiveError:
        runtime_control = None
    status = ledger.inspect_local_status()
    fields = asdict(status)
    fields["owned_position_quantity"] = format(status.owned_position_quantity, "f")
    return {
        **_POLYMARKET_LIVE_STATUS_BOUNDARY,
        "ledger": str(path),
        "ledger_exists": True,
        **fields,
        "runtime_state": "control_unavailable"
        if runtime_control is None
        else runtime_control.state,
        "runtime_control": None
        if runtime_control is None
        else runtime_control.asdict(),
        "can_open": False,
        "reason": "runtime_storage_enrollment_or_recovery_required"
        if runtime_control is None
        else "authenticated_preflight_and_promoted_model_required",
    }


def render_polymarket_operator_result(
    payload: Mapping[str, object], *, as_json: bool
) -> None:
    """Write one Polymarket operator result to standard output.

    Args:
        payload: Result fields from the selected local or venue action.
        as_json: Emit the complete result as JSON when True.
    """
    if as_json:
        print(json.dumps(dict(payload), indent=2, sort_keys=True, default=str))
        return
    action = str(payload.get("action") or "status")
    detail = " ".join(
        f"{key}={value}"
        for key, value in payload.items()
        if key not in {"schema_version", "action", "reconciliation", "runtime"}
    )
    print(f"polymarket-live: action={action}" + (f" {detail}" if detail else ""))
    reconciliation = payload.get("reconciliation")
    if isinstance(reconciliation, Mapping):
        print(
            "reconciliation: "
            f"ok={reconciliation.get('ok')} "
            f"can_open={reconciliation.get('can_open')} "
            f"can_close={reconciliation.get('can_close')} "
            f"errors={reconciliation.get('errors')}"
        )


def command_polymarket_local(
    args: argparse.Namespace,
    *,
    ledger_for: Callable[[Path], PolymarketLiveOrderLedger] = PolymarketLiveOrderLedger,
) -> int:
    """Read or update durable control for the selected local profile.

    Args:
        args: Parsed local action and original profile paths.
        ledger_for: Factory for the selected durable ownership ledger.

    Returns:
        Zero after rendering the action result, or two if the selected
        profile or control operation cannot be verified.
    """
    action = str(args.action)
    ledger_path = Path(args.ledger)
    try:
        if action == "status":
            payload = {
                "action": action,
                **_local_status(
                    ledger_path,
                    enrollment_path=getattr(args, "runtime_enrollment", None),
                    ledger_for=ledger_for,
                ),
            }
            if args.activation:
                activation = load_polymarket_live_activation(args.activation)
                payload.update(
                    {
                        "activation_path": str(activation.path),
                        "activation_sha256": (activation.activation.activation_sha256),
                        "activation_file_sha256": activation.file_sha256,
                        "activation_market_variant": (
                            activation.activation.market_variant
                        ),
                        "activation_risk_level": activation.activation.risk_level,
                    }
                )
            render_polymarket_operator_result(payload, as_json=bool(args.json))
            return 0

        runtime_control = PolymarketRuntimeControl(
            ledger_path, enrollment_path=getattr(args, "runtime_enrollment", None)
        )
        if action in {
            "inspect-control",
            "enroll-control",
            "recover-control-enrollment",
        }:
            if action == "inspect-control":
                result = runtime_control.inspect_storage()
            elif action == "enroll-control":
                result = runtime_control.provision_storage(
                    expected_record_sha256=getattr(
                        args, "expected_control_record_sha256", None
                    )
                ).asdict()
            else:
                result = runtime_control.recover_storage_enrollment(
                    expected_store_id=getattr(args, "expected_control_store_id", None),
                    expected_record_sha256=getattr(
                        args, "expected_control_record_sha256", None
                    ),
                ).asdict()
            render_polymarket_operator_result(
                {"action": action, "runtime_control": result}, as_json=bool(args.json)
            )
            return 0
        if action in {"pause", "resume"}:
            snapshot = runtime_control.set_paused(
                action == "pause",
                reason=f"operator_{action}",
            )
            payload = {
                "schema_version": "polymarket-live-operator-result-v1",
                "action": action,
                "venue": "polymarket",
                "symbol": "BTC",
                "runtime_control": snapshot.asdict(),
            }
            render_polymarket_operator_result(payload, as_json=bool(args.json))
            return 0
        raise ValueError("unsupported Polymarket local action")
    except Exception as exc:
        print(
            f"polymarket-live failed: {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
