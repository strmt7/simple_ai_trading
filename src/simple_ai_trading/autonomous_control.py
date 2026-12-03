"""Local autonomous state shared by the worker and operator."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

from .positions import now_ms
from .storage import write_json_atomic


STATE_RUNNING = "RUNNING"
STATE_PAUSED = "PAUSED"
STATE_STOPPING = "STOPPING"
STATE_STOPPED = "STOPPED"
# A malformed JSON array or mapping must fail membership checks without raising.
_VALID_STATES = (STATE_RUNNING, STATE_PAUSED, STATE_STOPPING, STATE_STOPPED)
_VALID_EXECUTION_MODES = ("paper", "live")
DEFAULT_AUTONOMOUS_DIR = Path("data/autonomous")


def default_paper_journal_path(
    positions_root: Path = DEFAULT_AUTONOMOUS_DIR,
) -> Path:
    """Return the one journal path shared by worker and operator controls."""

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
        if state not in _VALID_STATES:
            raise ValueError(f"Invalid state {state!r}")
        mode = execution
        if mode is None:
            current_mode = self.read().get("execution")
            mode = str(current_mode) if current_mode in _VALID_EXECUTION_MODES else None
        if mode is not None and mode not in _VALID_EXECUTION_MODES:
            raise ValueError(f"Invalid execution mode {mode!r}")
        payload = {"state": state, "note": note, "ts_ms": now_ms()}
        if mode is not None:
            payload["execution"] = mode
        write_json_atomic(self.path, payload, indent=2, sort_keys=True)

    def read(self) -> dict[str, object]:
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
        return str(self.read().get("state") or STATE_STOPPED)
