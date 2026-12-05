"""Operator controls can read local state and latch Stop without the worker."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import sys
from typing import cast

from .autonomous_control import (
    STATE_PAUSED,
    STATE_RUNNING,
    STATE_STOPPED,
    STATE_STOPPING,
    AutonomousControl,
    AutonomousControlChanged,
    AutonomousControlUnavailable,
    AutonomousStopPending,
    default_paper_journal_path,
)
from .binance_execution_storage import BinanceExecutionStorage
from .binance_runtime_control import BinanceRuntimeControl, RuntimeControlError
from .position_transactions import (
    POSITION_RECOVERY_PENDING_MESSAGE,
    PositionRecoveryPending,
    position_transaction,
)
from .positions import (
    PositionsStore,
    render_learning_feedback,
    render_positions_table,
    render_operator_stats,
)


def binance_control_required(
    controller: BinanceRuntimeControl, store: PositionsStore, *, execution: object
) -> bool:
    """Determine whether the profile requires enrolled Binance authority.

    Args:
        controller: Runtime controller for the selected positions directory.
        store: Position and execution storage for that same profile.
        execution: Observed mode. Live mode requires authority immediately.

    Returns:
        True when live mode or any retained enrollment or interlock is observed.

    Raises:
        OSError: An existing path cannot be inspected.
    """
    if execution == "live":
        return True
    storage = BinanceExecutionStorage(store.opening_intents, controller)
    for path in (
        controller.ledger_path,
        controller.enrollment_path,
        controller.lock_path,
        controller.close_lock_path,
        cast(Path, storage.enrollment_path),
    ):
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        return True
    return False


def autonomous_profile_store(
    data_dir: str | Path | None, *, require_existing: bool = True
) -> PositionsStore:
    """Resolve the autonomous profile used by local commands.

    Args:
        data_dir: Selected profile path, or None for the application's default.
        require_existing: Require existing state for a selected path. Setup may
            opt out when creating a profile is part of the command.

    Returns:
        The position store for the selected profile. Resolution writes no state.

    Raises:
        ValueError: A selected path is blank, unreadable or has no observed state
            when existing state is required.
    """
    if data_dir is None:
        return PositionsStore()
    if not str(data_dir).strip():
        raise ValueError("Autonomous data directory must be nonempty.")
    store = PositionsStore(root=Path(data_dir).absolute())
    if require_existing:
        try:
            observed = any(
                path.exists()
                for path in (
                    store.root / "state.json",
                    store.open_path,
                    store.ledger_path,
                    store.opening_intents.path,
                    default_paper_journal_path(store.root),
                )
            ) or binance_control_required(
                BinanceRuntimeControl.for_positions_root(store.root),
                store,
                execution=None,
            )
        except OSError as exc:
            raise ValueError(
                f"Autonomous profile is unreadable ({exc})\nAutonomous data directory {store.root}"
            ) from exc
        if not observed:
            raise ValueError(
                f"No autonomous state in the selected profile.\nAutonomous data directory {store.root}"
            )
    return store


def command_autonomous(args: argparse.Namespace) -> int:
    """Route installed control and gate worker imports on an unresolved Stop.

    Args:
        args: Parsed autonomous command and profile selection.

    Returns:
        The control or worker exit status. 2 reports a profile or Stop gate.
    """
    if args.action != "start":
        return command_autonomous_control(args)
    try:
        store = autonomous_profile_store(
            getattr(args, "data_dir", None), require_existing=False
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        startup_marker = AutonomousControl(store.root / "state.json").startup_marker()
    except (AutonomousStopPending, AutonomousControlUnavailable) as exc:
        profile = BinanceRuntimeControl.for_positions_root(
            store.root
        ).ledger_path.parent
        print(
            f"Autonomous startup blocked: {exc}\nAutonomous data directory {profile}",
            file=sys.stderr,
        )
        return 2

    from .cli import command_autonomous as start_autonomous

    return start_autonomous(args, startup_marker=startup_marker)


_LOCAL_CONTROL_WRITE_FAILED = "Local control state could not be saved."


def _publish_local_control(
    control: AutonomousControl,
    state: str,
    *,
    note: str,
    expected_marker: dict[str, object] | None = None,
) -> dict[str, object] | None:
    """Publish local state for an operator command and retain its marker.

    Args:
        control: Local marker for the selected autonomous profile.
        state: Requested operator state.
        note: Explanation stored in the marker.
        expected_marker: Prior marker to compare under the interlock, if supplied.

    Returns:
        The published marker, or None when local storage is unavailable.

    Raises:
        AutonomousControlChanged: Another operator replaced the expected marker.
        AutonomousStopPending: An active state would replace a pending Stop.
    """
    try:
        return control.publish(state, note=note, expected_marker=expected_marker)
    except OSError:
        return None


def _finish_idle_paper_stop(
    store: PositionsStore,
    control: AutonomousControl,
    journal_path: Path,
    receipt: str,
    *,
    stop_marker: dict[str, object],
) -> int:
    from .binance_paper import read_binance_paper_journal

    try:
        with read_binance_paper_journal(journal_path) as journal:
            with position_transaction(
                store.opening_intents, recover_prepared=False
            ) as transaction:
                positions, _ = store.snapshot_from_transaction(transaction)
                report = journal.reconcile()
                inventory = sum(
                    item.remaining_quantity > 0 for item in report.inventory
                )
                blocking = len(report.blocking_intent_ids)
                errors = len(report.integrity_errors) + len(report.ownership_errors)
                if positions or inventory or blocking or errors:
                    detail = (
                        f"tracked_positions={len(positions)} "
                        f"paper-journal=inventory:{inventory},blocking:{blocking},errors:{errors}"
                    )
                elif _publish_local_control(
                    control,
                    STATE_STOPPED,
                    note="CLI stop; verified paper flat",
                    expected_marker=stop_marker,
                ):
                    print(f"autonomous: STOPPED; tracked_positions=0{receipt}")
                    return 0
                else:
                    detail = _LOCAL_CONTROL_WRITE_FAILED
    except AutonomousControlChanged as exc:
        detail = str(exc)
    except (OSError, ValueError):
        detail = "paper journal unavailable or position recovery pending"
    print(f"autonomous: STOPPING; close_incomplete {detail}{receipt}", file=sys.stderr)
    return 2


def command_autonomous_control(args: argparse.Namespace) -> int:
    """Report or request a control change within the selected profile.

    Args:
        args: Parsed pause, resume, stop or status action with an optional
            existing autonomous data directory.

    Returns:
        0 for a status report or recorded action. A recorded Stop can still
        have open reconciliation obligations. 2 indicates a failed control
        operation and reports any durable change already made.
    """
    action = args.action
    data_dir = getattr(args, "data_dir", None)
    try:
        store = autonomous_profile_store(data_dir)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    control = AutonomousControl(store.root / "state.json")
    controller = BinanceRuntimeControl.for_positions_root(store.root)
    receipt = f"\nAutonomous data directory {controller.ledger_path.parent}"
    if action in {"pause", "resume"}:
        paused = action == "pause"
        state = STATE_PAUSED if paused else STATE_RUNNING
        durable_applied = False
        try:
            previous = control.read()
            if previous.get("state") == STATE_STOPPING:
                raise AutonomousStopPending()
            execution = previous.get("execution")
            if binance_control_required(controller, store, execution=execution) and (
                execution != "paper" or controller.snapshot().state == "running"
            ):
                controller.set_paused(paused, reason=f"operator_{action}")
                durable_applied = True
            saved = _publish_local_control(
                control, state, note=f"CLI {action}", expected_marker=previous
            )
            detail = _LOCAL_CONTROL_WRITE_FAILED
        except (AutonomousStopPending, AutonomousControlChanged) as exc:
            saved = None
            detail = str(exc)
        except (RuntimeControlError, OSError, sqlite3.Error) as exc:
            print(
                f"autonomous: {action} blocked by Binance runtime control ({exc}){receipt}",
                file=sys.stderr,
            )
            return 2
        if not saved:
            durable_note = (
                f" Binance runtime control recorded {action}."
                if durable_applied
                else ""
            )
            print(
                f"autonomous: {action} incomplete. {detail}{durable_note}{receipt}",
                file=sys.stderr,
            )
            return 2
        print(f"autonomous: {state}{receipt if data_dir is not None else ''}")
        return 0
    if action == "stop":
        previous = control.read()
        previous_state = str(previous.get("state") or STATE_STOPPED)
        stop_epoch = None
        try:
            if binance_control_required(
                controller, store, execution=previous.get("execution")
            ):
                stop_epoch = controller.request_stop().stop_epoch
        except (RuntimeControlError, OSError, sqlite3.Error) as exc:
            local_saved = _publish_local_control(
                control, STATE_STOPPING, note="CLI stop"
            )
            state = STATE_STOPPING if local_saved else "Stop unavailable"
            if not local_saved:
                receipt += f"\n{_LOCAL_CONTROL_WRITE_FAILED}"
            print(
                f"autonomous: {state}; close_incomplete durable Binance Stop "
                f"unavailable ({exc}){receipt}",
                file=sys.stderr,
            )
            return 2
        if stop_epoch is not None:
            receipt += f"\nBinance Stop latched at epoch {stop_epoch}."
        stop_marker = _publish_local_control(control, STATE_STOPPING, note="CLI stop")
        if stop_marker is None:
            if stop_epoch is None:
                print(
                    f"autonomous: Stop unavailable. {_LOCAL_CONTROL_WRITE_FAILED}{receipt}",
                    file=sys.stderr,
                )
                return 2
            receipt += f"\n{_LOCAL_CONTROL_WRITE_FAILED}"
        positions, ledger_errors = store.load_validated_open(verify_closed=True)
        if ledger_errors:
            print(
                "autonomous: STOPPING; close_incomplete "
                f"ledger_errors={len(ledger_errors)} {', '.join(ledger_errors[:5])}{receipt}",
                file=sys.stderr,
            )
            return 2
        if not positions:
            intent_reason = store.opening_intents.entry_block_reason(
                positions_present=store.open_path.is_file()
            )
            if intent_reason:
                print(
                    f"autonomous: STOPPING; close_incomplete {intent_reason}{receipt}",
                    file=sys.stderr,
                )
                return 2
        journal_path = default_paper_journal_path(store.root)
        if (
            not positions
            and stop_epoch is None
            and stop_marker is not None
            and previous_state in {STATE_STOPPED, STATE_STOPPING}
            and previous.get("execution") != "live"
        ):
            try:
                has_paper_journal = journal_path.lstat() is not None
            except FileNotFoundError:
                has_paper_journal = False
            except OSError:
                has_paper_journal = True
            if has_paper_journal or previous.get("execution") == "paper":
                return _finish_idle_paper_stop(
                    store, control, journal_path, receipt, stop_marker=stop_marker
                )
        if previous_state == STATE_STOPPED:
            if positions:
                print(
                    "autonomous: STOPPING; close_incomplete "
                    f"tracked_positions={len(positions)} no active worker acknowledged the request; "
                    f"positions remain open and require reconciliation{receipt}",
                    file=sys.stderr,
                )
                return 2
            if stop_epoch is not None:
                print(
                    "autonomous: STOPPING; durable Stop latched, reconciliation pending "
                    f"tracked_positions=0{receipt}"
                )
                return 0
            try:
                completed = _publish_local_control(
                    control,
                    STATE_STOPPED,
                    note="CLI stop; already flat",
                    expected_marker=stop_marker,
                )
            except AutonomousControlChanged as exc:
                print(
                    f"autonomous: Stop completion superseded. {exc}{receipt}",
                    file=sys.stderr,
                )
                return 2
            if not completed:
                print(
                    f"autonomous: STOPPING. {_LOCAL_CONTROL_WRITE_FAILED}{receipt}",
                    file=sys.stderr,
                )
                return 2
            print(f"autonomous: STOPPED; tracked_positions=0{receipt}")
            return 0
        print(
            "autonomous: STOPPING; Stop request recorded "
            f"tracked_positions={len(positions)}{receipt}"
        )
        return 0
    payload = control.read()
    state = payload.get("state") if payload.get("ts_ms") else "UNAVAILABLE"
    show_profile = data_dir is not None
    try:
        if binance_control_required(
            controller, store, execution=payload.get("execution")
        ):
            snapshot = controller.snapshot()
            show_profile = True
            receipt += (
                f"\nBinance runtime state={snapshot.state} "
                f"paused={str(snapshot.paused).lower()} stop_epoch={snapshot.stop_epoch}"
            )
    except (RuntimeControlError, OSError, sqlite3.Error) as exc:
        print(f"Binance runtime status unavailable ({exc}){receipt}", file=sys.stderr)
        return 2
    print(
        f"state={state} note={payload.get('note') or ''} "
        f"execution={payload.get('execution') or 'unknown'} "
        f"ts_ms={payload.get('ts_ms')}{receipt if show_profile else ''}"
    )
    return 0


def _report_paper_recovery(store: PositionsStore, market_type: str) -> int:
    from .binance_paper import inspect_binance_paper_positions

    try:
        report = inspect_binance_paper_positions(
            store, default_paper_journal_path(store.root), market_type=market_type
        )
    except (OSError, ValueError):
        print(
            json.dumps(
                {
                    "status": "unavailable",
                    "message": "Paper execution journal is unavailable.",
                }
            ),
            file=sys.stderr,
        )
        return 2
    if report.retained_close_evidence:
        status = "retained_close_evidence"
    elif report.ok and not report.journal.blocking_intent_ids:
        status = "consistent"
    else:
        status = "unavailable"
    payload = {
        "status": status,
        "data_dir": str(store.root),
        "venue": report.venue,
        "position_pair_sha256": report.position_pair_sha256,
        "retained_closes": [asdict(item) for item in report.retained_close_evidence],
        "position_errors": len(report.position_errors),
        "position_recovery_pending": report.position_recovery_pending,
        "journal_errors": len(report.journal.integrity_errors)
        + len(report.journal.ownership_errors),
        "pending_intents": len(report.journal.blocking_intent_ids),
    }
    print(
        json.dumps(payload, indent=2),
        file=sys.stderr if status == "unavailable" else sys.stdout,
    )
    return 2 if status == "unavailable" else 0


def command_recover_paper_close(args: argparse.Namespace) -> int:
    """Apply or replay a verified local paper-close recovery.

    Args:
        args: Parsed profile, market, close intent and expected evidence digests.

    Returns:
        Zero after a completed recovery, or two when its evidence is unavailable.
    """
    from .paper_close_recovery import apply_paper_close_recovery

    try:
        store = autonomous_profile_store(args.data_dir)
        status = apply_paper_close_recovery(
            store,
            market_type=args.market,
            close_intent_id=args.close_intent_id,
            expected_position_pair_sha256=args.expected_position_pair_sha256,
            expected_event_sha256=args.expected_event_sha256,
        )
    except (OSError, ValueError) as exc:
        print(
            json.dumps({"status": "unavailable", "message": str(exc)}), file=sys.stderr
        )
        return 2
    print(json.dumps({"status": status, "close_intent_id": args.close_intent_id}))
    return 0


def command_positions(args: argparse.Namespace) -> int:
    """Report one selected position generation or its recovery evidence.

    Args:
        args: Parsed profile, statistics, learning or paper recovery options.

    Returns:
        0 for an available report. 2 indicates unavailable storage, pending
        position publication or incompatible options.
    """
    try:
        store = autonomous_profile_store(getattr(args, "data_dir", None))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    paper_market = getattr(args, "paper_recovery", None)
    if paper_market is not None:
        if args.stats or getattr(args, "learning", False):
            print("Select one position report.", file=sys.stderr)
            return 2
        return _report_paper_recovery(store, paper_market)
    try:
        snapshot = feedback = None
        if getattr(args, "learning", False):
            snapshot, feedback = store.load_snapshot_with_learning()
        elif args.stats:
            snapshot = store.load_reporting_snapshot()
        opens = (
            store.load_open(strict=True, recover_prepared=False)
            if snapshot is None
            else snapshot[0]
        )
    except PositionRecoveryPending:
        print(POSITION_RECOVERY_PENDING_MESSAGE, file=sys.stderr)
        return 2
    except (ValueError, OSError):
        print(
            "Position report unavailable. The local ledger could not be read.",
            file=sys.stderr,
        )
        return 2
    if not opens:
        print("(no open positions)")
    else:
        for row in render_positions_table(opens, mark_price=None):
            print(row)
    if args.stats and snapshot is not None:
        print("")
        for line in render_operator_stats(snapshot):
            print(line)
    if feedback is not None:
        print("")
        for line in render_learning_feedback(feedback):
            print(line)
    return 0


def command_close(args: argparse.Namespace) -> int:
    """Check a local close request without changing venue or ledger state.

    Args:
        args: Parsed scope and the requested position ID or all positions.

    Returns:
        0 when an all-positions request finds none. 1 indicates an unknown ID.
        2 reports unavailable evidence or refusal to erase an owned position.
    """
    try:
        store = autonomous_profile_store(getattr(args, "data_dir", None))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        opens = store.load_open(strict=True, recover_prepared=False)
    except PositionRecoveryPending:
        print(POSITION_RECOVERY_PENDING_MESSAGE, file=sys.stderr)
        return 2
    except (ValueError, OSError):
        print(
            "Position check unavailable. The local ledger could not be read.",
            file=sys.stderr,
        )
        return 2
    target = args.position_id
    if target.lower() == "all":
        if not opens:
            print("no open positions")
            return 0
        print(
            "refusing local-ledger erasure; use autonomous stop so every "
            "bot-owned position is closed and reconciled through its venue",
            file=sys.stderr,
        )
        return 2
    if all(position.id != target for position in opens):
        print(f"no open position with id {target!r}", file=sys.stderr)
        return 1
    print(
        f"refusing local-ledger erasure for position {target}; use autonomous "
        "stop so the venue close and ownership reconciliation remain atomic",
        file=sys.stderr,
    )
    return 2
