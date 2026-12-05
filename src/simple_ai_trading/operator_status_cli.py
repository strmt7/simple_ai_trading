"""Configuration and compact operator status for installed entry points."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import sqlite3
import sys
from time import time_ns

from .ai_runtime import inspect_ollama_model_residency
from .compute import default_compute_backend, resolve_backend
from .config import (
    OperatorConfigurationError,
    load_operator_configuration,
    load_runtime,
    load_strategy,
)
from .json_contract import decode_strict_json
from .types import RuntimeConfig, StrategyConfig


_HEARTBEAT_MAX_BYTES = 64 * 1024
_SHADOW_ASSIST_STATES = (
    "shadow_idle",
    "shadow_pending",
    "shadow_approve",
    "shadow_veto",
    "shadow_cooldown",
    "shadow_failure",
)


def ai_provider_runtime_status(
    runtime: RuntimeConfig,
) -> tuple[str, dict[str, object]]:
    """Describe the selected local model provider's observed runtime state.

    Args:
        runtime: Selected runtime configuration.

    Returns:
        Compact display token and the corresponding provider observation.
    """
    if not runtime.ai_enabled:
        return "disabled", {"status": "disabled"}
    provider = str(runtime.ai_provider or "auto").lower()
    if provider not in {"auto", "local-gpu", "ollama"}:
        return "unsupported", {"status": "unsupported", "provider": provider}
    model = str(runtime.ai_model or "").strip()
    if not model or model == "auto":
        return "unselected", {"status": "unselected"}
    try:
        report = inspect_ollama_model_residency(
            "http://127.0.0.1:11434",
            model,
            1.0,
        )
    except ValueError as exc:
        return "unavailable", {"status": "unavailable", "error": str(exc)}
    token = (
        "hybrid"
        if report.status == "gpu_resident" and not report.fully_gpu_resident
        else {
            "gpu_resident": "gpu",
            "cpu_only": "cpu",
            "unloaded": "unloaded",
        }[report.status]
    )
    return token, report.asdict()


def command_status(args: argparse.Namespace) -> int:
    """Render compact operator status or the configured settings.

    Args:
        args: Parsed status options with an optional compact profile.

    Returns:
        The exit status from the selected report.
    """
    if getattr(args, "compact", False):
        return command_compact_status(args)
    return report_configuration(
        lambda: load_runtime(strict=True), lambda: load_strategy(strict=True)
    )


def report_configuration(
    load_runtime_fn: Callable[[], RuntimeConfig],
    load_strategy_fn: Callable[[], StrategyConfig],
) -> int:
    """Print the validated runtime and strategy settings as JSON.

    Args:
        load_runtime_fn: Loader for runtime settings.
        load_strategy_fn: Loader for strategy settings.

    Returns:
        Zero after rendering the public settings, or two on a loader error.
    """
    try:
        runtime, strategy = load_operator_configuration(
            load_runtime_fn, load_strategy_fn
        )
        document = json.dumps(
            {"runtime": runtime.public_dict(), "strategy": strategy.asdict()},
            indent=2,
            allow_nan=False,
        )
    except OperatorConfigurationError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (TypeError, ValueError, OverflowError, RecursionError):
        print("Local configuration is unavailable.", file=sys.stderr)
        return 2
    print(document)
    return 0


def _current_ai_assist_status(path: Path, control_clock_ms: int) -> str:
    """Read a bounded heartbeat without changing its original evidence."""
    try:
        with path.open("rb") as stream:
            body = stream.read(_HEARTBEAT_MAX_BYTES + 1)
        if len(body) > _HEARTBEAT_MAX_BYTES:
            return "gated"
        payload = decode_strict_json(body.decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return "gated"
    if not isinstance(payload, dict):
        return "gated"
    if "updated_at_ms" in payload:
        clock = payload["updated_at_ms"]
        if type(clock) is not int or not (
            control_clock_ms <= clock <= time_ns() // 1_000_000
        ):
            return "gated"
    status = payload.get("ai_assist_status")
    return (
        status
        if isinstance(status, str) and status in _SHADOW_ASSIST_STATES
        else "gated"
    )


def command_compact_status(args: argparse.Namespace) -> int:
    """Print one compact status line for the selected operator profile.

    Args:
        args: Parsed options with an optional autonomous profile directory.

    Returns:
        Zero after rendering status, or two if the selected profile or its
        durable Binance control cannot be read. A damaged local marker with
        no usable control state renders unknown.
    """
    from .autonomous_control import (
        STATE_PAUSED,
        STATE_RUNNING,
        STATE_STOPPING,
        AutonomousControl,
    )
    from .autonomous_operator_cli import (
        autonomous_profile_store,
        binance_control_required,
    )
    from .binance_runtime_control import BinanceRuntimeControl, RuntimeControlError
    from .command_contract import command_contract_digest

    data_dir = getattr(args, "data_dir", None)
    try:
        store = autonomous_profile_store(data_dir)
        runtime, strategy = load_operator_configuration(
            lambda: load_runtime(strict=True), lambda: load_strategy(strict=True)
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if runtime.testnet:
        environment = "testnet"
    elif runtime.demo:
        environment = "demo"
    elif runtime.dry_run:
        environment = "paper"
    else:
        environment = "non-mainnet"
    control = AutonomousControl(store.root / "state.json").read()
    state = str(control.get("state") or "UNKNOWN").lower()
    active_execution = str(control.get("execution") or "")
    control_clock_ms = int(control.get("ts_ms") or 0)
    if not control_clock_ms and (data_dir is not None or control.get("note")):
        state = "unknown"
    controller = BinanceRuntimeControl.for_positions_root(store.root)
    execution_hint = active_execution if data_dir is not None else None
    try:
        if binance_control_required(controller, store, execution=execution_hint):
            snapshot = controller.snapshot()
            if snapshot.state == "running":
                state = "paused" if snapshot.paused else "running"
                active_execution = "live"
            elif snapshot.state == "stop_requested" and (
                snapshot.lease_id or active_execution != "paper"
            ):
                state, active_execution = "stopping", "live"
            elif snapshot.state == "stopped" and active_execution == "live":
                state = "stopped"
            if active_execution == "live":
                control_clock_ms = max(control_clock_ms, snapshot.started_at_ms)
    except (RuntimeControlError, OSError, sqlite3.Error) as exc:
        print(f"Binance runtime status unavailable ({exc})", file=sys.stderr)
        return 2
    execution = (
        active_execution
        if state.upper() in {STATE_RUNNING, STATE_PAUSED, STATE_STOPPING}
        and active_execution in {"paper", "live"}
        else ("paper" if runtime.dry_run else "live")
    )
    local = store.inspect_local_status()
    counts = local.obligations
    pending_openings = "unavailable" if counts is None else counts.pending_openings
    pending_closes = "unavailable" if counts is None else counts.pending_closes
    roundtrips = "unavailable" if counts is None else counts.pending_roundtrips
    ai_runtime, _ = ai_provider_runtime_status(runtime)
    ai_assist = "disabled" if not runtime.ai_enabled else "gated"
    if runtime.ai_enabled and state.upper() in {
        STATE_RUNNING,
        STATE_PAUSED,
        STATE_STOPPING,
    }:
        ai_assist = _current_ai_assist_status(
            store.root / "heartbeat.json", control_clock_ms
        )
    compute = resolve_backend(
        str(runtime.compute_backend or default_compute_backend())
    ).kind
    print(
        f"environment={environment} bot_state={state} risk={strategy.risk_level} "
        f"leverage={strategy.leverage:g} ai={'enabled' if runtime.ai_enabled else 'disabled'} "
        f"ai_model={str(runtime.ai_model or 'unselected').strip() or 'unselected'} "
        f"ai_runtime={ai_runtime} ai_assist={ai_assist} compute={compute} "
        f"reinvest={'on' if strategy.reinvest_profits else 'off'} symbol={runtime.symbol} "
        f"market={runtime.market_type} execution={execution} positions={local.position_count} "
        f"ledger={local.ledger} obligations={local.reconciliation} "
        f"pending_openings={pending_openings} pending_closes={pending_closes} "
        f"pending_roundtrips={roundtrips} "
        f"ui_contract={command_contract_digest()}"
    )
    return 0
