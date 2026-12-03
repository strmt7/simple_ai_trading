"""Local autonomous state shared by the worker and operator."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

from .positions import now_ms
from .runtime_control import RuntimeControlBlocked, _CrossProcessFileLock
from .storage import write_json_atomic


STATE_RUNNING = "RUNNING"
STATE_PAUSED = "PAUSED"
STATE_STOPPING = "STOPPING"
STATE_STOPPED = "STOPPED"
# A malformed JSON array or mapping must fail membership checks without raising.
_VALID_STATES = (STATE_RUNNING, STATE_PAUSED, STATE_STOPPING, STATE_STOPPED)
_VALID_EXECUTION_MODES = ("paper", "live")
DEFAULT_AUTONOMOUS_DIR = Path("data/autonomous")
_CONTROL_WRITE_TIMEOUT_SECONDS = 2.0


class AutonomousStopPending(ValueError):
    """An active state cannot replace an unresolved Stop request."""

    def __init__(self) -> None:
        super().__init__("Stop is unresolved.")


def default_paper_journal_path(
    positions_root: Path = DEFAULT_AUTONOMOUS_DIR,
) -> Path:
    """Return the journal path shared by worker and operator controls.

    Args:
        positions_root: Original autonomous profile directory.

    Returns:
        Paper journal path inside that profile, whether it exists or not.
    """

    return Path(positions_root) / "paper_execution.duckdb"


@dataclass
class AutonomousControl:
    """Thin filesystem-backed state machine used to pause / resume / stop."""

    path: Path = field(default_factory=lambda: DEFAULT_AUTONOMOUS_DIR / "state.json")

    def __post_init__(self) -> None:
        self.path = Path(self.path)

    def write(
        self,
        state: str,
        *,
        note: str = "",
        execution: str | None = None,
    ) -> None:
        """Atomically record a local state after checking any pending Stop.

        Competing writers serialize on the same profile marker interlock.

        Args:
            state: One of RUNNING, PAUSED, STOPPING or STOPPED.
            note: Operator or worker explanation stored with the state.
            execution: Paper or live. None preserves the existing mode.

        Raises:
            AutonomousStopPending: The request would replace a pending Stop
                with an active state.
            ValueError: The requested state or execution mode is invalid.
            OSError: The marker or its interlock could not be written.
        """
        if state not in _VALID_STATES:
            raise ValueError(f"Invalid state {state!r}")
        if execution is not None and execution not in _VALID_EXECUTION_MODES:
            raise ValueError(f"Invalid execution mode {execution!r}")
        lock_path = self.path.with_name(f"{self.path.name}.lock")
        try:
            with _CrossProcessFileLock(
                lock_path, timeout_seconds=_CONTROL_WRITE_TIMEOUT_SECONDS
            ):
                previous = self.read()
                if previous.get("state") == STATE_STOPPING and state in (
                    STATE_RUNNING,
                    STATE_PAUSED,
                ):
                    raise AutonomousStopPending()
                mode = execution if execution is not None else previous.get("execution")
                payload = {"state": state, "note": note, "ts_ms": now_ms()}
                if isinstance(mode, str) and mode in _VALID_EXECUTION_MODES:
                    payload["execution"] = mode
                write_json_atomic(self.path, payload, indent=2, sort_keys=True)
        except RuntimeControlBlocked as exc:
            raise OSError("Local autonomous state interlock is unavailable") from exc

    def read(self) -> dict[str, object]:
        """Read the same-directory atomically published marker.

        Returns:
            Marker fields. The fallback uses a zero timestamp when local
            evidence is missing or invalid. Durable venue control is separate.
        """
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"state": STATE_STOPPED, "note": "", "ts_ms": 0}
        except (OSError, ValueError, RecursionError):
            return {"state": STATE_STOPPED, "note": "read-error", "ts_ms": 0}
        if (
            not isinstance(payload, dict)
            or payload.get("state") not in _VALID_STATES
            or (
                payload.get("execution") is not None
                and payload.get("execution") not in _VALID_EXECUTION_MODES
            )
        ):
            return {"state": STATE_STOPPED, "note": "malformed", "ts_ms": 0}
        return payload

    def state(self) -> str:
        """Read the state projected by the local control marker.

        Returns:
            The saved state, or STOPPED when local evidence is unavailable.
        """
        return str(self.read().get("state") or STATE_STOPPED)
