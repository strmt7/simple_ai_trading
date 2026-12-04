"""Local autonomous state shared by the worker and operator."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from .positions import now_ms
from .runtime_control import RuntimeControlBlocked, _CrossProcessFileLock
from .storage import write_bytes_atomic


STATE_RUNNING = "RUNNING"
STATE_PAUSED = "PAUSED"
STATE_STOPPING = "STOPPING"
STATE_STOPPED = "STOPPED"
# A malformed JSON array or mapping must fail membership checks without raising.
_VALID_STATES = (STATE_RUNNING, STATE_PAUSED, STATE_STOPPING, STATE_STOPPED)
_VALID_EXECUTION_MODES = ("paper", "live")
DEFAULT_AUTONOMOUS_DIR = Path("data/autonomous")
_CONTROL_WRITE_TIMEOUT_SECONDS = 2.0
_CONTROL_MARKER_MAX_BYTES = 64 * 1024


class AutonomousStopPending(ValueError):
    """An active state cannot replace an unresolved Stop request."""

    def __init__(self) -> None:
        super().__init__("Stop is unresolved.")


class PaperOpeningControlChanged(ValueError):
    """The observed paper opening authority changed before admission."""


class AutonomousControlUnavailable(OSError):
    """The original marker required by an operation is unreadable."""

    def __init__(self) -> None:
        super().__init__("Local autonomous control marker is unavailable.")


class AutonomousExecutionModeMismatch(ValueError):
    """The marker belongs to another execution mode."""


class AutonomousControlChanged(ValueError):
    """A newer control marker replaced the reviewed marker."""

    def __init__(self) -> None:
        super().__init__("Local autonomous control changed before publication.")


class _MalformedControlMarker(ValueError):
    """The local marker fields have an invalid shape."""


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


def _stopped_marker(note: str = "") -> dict[str, object]:
    return {"state": STATE_STOPPED, "note": note, "ts_ms": 0}


@dataclass
class AutonomousControl:
    """Filesystem-backed controls with an optional execution mode scope."""

    path: Path = field(default_factory=lambda: DEFAULT_AUTONOMOUS_DIR / "state.json")
    execution_scope: str | None = None

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if self.execution_scope not in (None, *_VALID_EXECUTION_MODES):
            raise ValueError(f"Invalid execution mode {self.execution_scope!r}")

    def write(
        self,
        state: str,
        *,
        note: str = "",
        execution: str | None = None,
    ) -> None:
        """Publish a marker for an existing control caller.

        Args:
            state: One of RUNNING, PAUSED, STOPPING or STOPPED.
            note: Operator or worker explanation stored with the state.
            execution: Paper or live. None uses the configured or existing mode.

        Raises:
            ValueError: The requested state or execution mode is invalid.
            OSError: A required marker or its interlock is unavailable.
        """
        self.publish(state, note=note, execution=execution)

    def publish(
        self,
        state: str,
        *,
        note: str = "",
        execution: str | None = None,
        expected_marker: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Atomically record a local state after checking any pending Stop.

        Competing writers serialize on the same profile marker interlock.

        Args:
            state: One of RUNNING, PAUSED, STOPPING or STOPPED.
            note: Operator or worker explanation stored with the state.
            execution: Paper or live. None uses the configured scope or
                preserves the existing mode for an unscoped control.
            expected_marker: Original marker observed before preparing the
                state change. None accepts the current verified state.

        Returns:
            The exact marker written while holding the interlock.

        Raises:
            AutonomousControlChanged: The observed marker has been replaced.
            AutonomousStopPending: The request would replace a pending Stop
                with an active state.
            ValueError: The state, note or mode is invalid, or the encoded
                marker exceeds its byte limit.
            AutonomousExecutionModeMismatch: The specified or stored mode
                conflicts with the configured scope.
            AutonomousControlUnavailable: The required original marker is unreadable.
            OSError: The marker or its interlock could not be written.
        """
        if state not in _VALID_STATES:
            raise ValueError(f"Invalid state {state!r}")
        if execution is not None and execution not in _VALID_EXECUTION_MODES:
            raise ValueError(f"Invalid execution mode {execution!r}")
        self._check_execution_scope(execution)
        if not isinstance(note, str):
            raise ValueError("Local autonomous control note must be text")
        if len(note) > _CONTROL_MARKER_MAX_BYTES:
            raise ValueError("Local autonomous control marker exceeds its byte limit")
        with self._interlock():
            if state in (STATE_RUNNING, STATE_PAUSED):
                previous = self._active_marker()
            elif self.execution_scope is not None or expected_marker is not None:
                previous = self._verified_marker()
            else:
                previous = self.read()
            if (
                expected_marker is not None
                and (previous or _stopped_marker()) != expected_marker
            ):
                raise AutonomousControlChanged()
            mode = execution or self.execution_scope or previous.get("execution")
            payload = {
                "state": state,
                "note": note,
                "ts_ms": now_ms(),
                "revision": uuid4().hex,
            }
            if isinstance(mode, str) and mode in _VALID_EXECUTION_MODES:
                payload["execution"] = mode
            body = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(
                "utf-8"
            )
            if len(body) > _CONTROL_MARKER_MAX_BYTES:
                raise ValueError(
                    "Local autonomous control marker exceeds its byte limit"
                )
            write_bytes_atomic(self.path, body)
            return payload

    def _check_execution_scope(self, mode: object) -> None:
        if self.execution_scope is not None and mode not in (
            None,
            self.execution_scope,
        ):
            raise AutonomousExecutionModeMismatch(
                f"Local autonomous control has execution mode {mode!r}. "
                f"This operation expects {self.execution_scope!r}."
            )

    @contextmanager
    def _interlock(self) -> Iterator[None]:
        lock_path = self.path.with_name(f"{self.path.name}.lock")
        try:
            with _CrossProcessFileLock(
                lock_path, timeout_seconds=_CONTROL_WRITE_TIMEOUT_SECONDS
            ):
                yield
        except RuntimeControlBlocked as exc:
            raise OSError("Local autonomous state interlock is unavailable") from exc

    @contextmanager
    def admit_paper_open(self, revision: str | dict[str, object]) -> Iterator[None]:
        """Fence local paper admission using a previously observed active state.

        Args:
            revision: Revision or complete paper control marker observed
                before preparing the opening. A complete legacy marker
                can lack an execution mode and revision.

        Yields:
            Permission for the local paper journal operation. Complete any
            market input requests before entering this context.

        Raises:
            PaperOpeningControlChanged: The original running paper marker is
                unavailable or has been replaced.
            AutonomousExecutionModeMismatch: The current marker belongs to another mode.
            OSError: The local interlock could not be acquired.
        """
        with self._interlock():
            current = self.read()
            if isinstance(revision, str):
                unchanged = (
                    bool(revision)
                    and current.get("execution") == "paper"
                    and current.get("revision") == revision
                )
            else:
                unchanged = (
                    current.get("execution") in (None, "paper") and current == revision
                )
            if current.get("state") != STATE_RUNNING or not unchanged:
                raise PaperOpeningControlChanged("Paper opening control changed.")
            yield

    def require_paper_stop(self) -> dict[str, object]:
        """Read the current verified paper Stop marker.

        Returns:
            The original STOPPING or STOPPED paper marker.

        Raises:
            ValueError: The marker is unavailable or lacks an active paper Stop.
        """
        marker = self.read()
        timestamp = marker.get("ts_ms")
        if (
            marker.get("execution") != "paper"
            or marker.get("state") not in {STATE_STOPPING, STATE_STOPPED}
            or type(timestamp) is not int
            or timestamp <= 0
        ):
            raise ValueError(
                "An existing paper Stop is required before applying recovery."
            )
        return marker

    @contextmanager
    def admit_paper_recovery(self, stopped_marker: dict[str, object]) -> Iterator[None]:
        """Fence the paired position publication under the reviewed paper Stop.

        Args:
            stopped_marker: Original marker observed before inspecting the journal.

        Yields:
            Permission to publish the reviewed local position pair while the
            same marker remains locked against participating writers.

        Raises:
            ValueError: Paper Stop is unavailable or changed after review.
            OSError: The local interlock could not be acquired.
        """
        with self._interlock():
            if self.require_paper_stop() != stopped_marker:
                raise ValueError("Paper Stop changed before recovery publication.")
            yield

    def _read_marker(self) -> dict[str, object] | None:
        try:
            with self.path.open("rb") as stream:
                body = stream.read(_CONTROL_MARKER_MAX_BYTES + 1)
        except FileNotFoundError:
            return None
        if len(body) > _CONTROL_MARKER_MAX_BYTES:
            raise ValueError("Local autonomous control marker exceeds its byte limit")
        payload = json.loads(body.decode("utf-8"))
        if isinstance(payload, dict):
            timestamp = payload.get("ts_ms", 0)
            mode = payload.get("execution")
            if (
                payload.get("state") in _VALID_STATES
                and (mode is None or mode in _VALID_EXECUTION_MODES)
                and isinstance(payload.get("note", ""), str)
                and type(timestamp) is int
                and timestamp >= 0
            ):
                return payload
        raise _MalformedControlMarker()

    def _verified_marker(self) -> dict[str, object]:
        """Read the original marker before a write that requires its provenance.

        Returns:
            Verified fields, or an empty mapping for a missing marker.

        Raises:
            AutonomousControlUnavailable: An existing marker could not be read.
            AutonomousExecutionModeMismatch: The marker belongs to another mode.
        """
        try:
            previous = self._read_marker() or {}
        except (OSError, ValueError, RecursionError) as exc:
            raise AutonomousControlUnavailable() from exc
        self._check_execution_scope(previous.get("execution"))
        return previous

    def _active_marker(self) -> dict[str, object]:
        previous = self._verified_marker()
        if previous.get("state") == STATE_STOPPING:
            raise AutonomousStopPending()
        return previous

    def require_startable(self) -> None:
        """Check the original local marker before acquiring worker resources.

        The worker checks the marker again under its write interlock before
        publishing a running state.

        Returns:
            None when the original marker permits startup.

        Raises:
            AutonomousStopPending: The marker contains an unresolved Stop.
            AutonomousControlUnavailable: An original marker could not be verified.
            AutonomousExecutionModeMismatch: The marker belongs to another mode.
        """
        self._active_marker()

    def startup_marker(
        self, *, expected_marker: dict[str, object] | None = None
    ) -> dict[str, object]:
        """Read the marker that admits preparation of one worker startup.

        Args:
            expected_marker: Marker observed at an earlier startup boundary.
                None admits the current marker.

        Returns:
            The verified marker, with a stopped snapshot for an empty profile.

        Raises:
            AutonomousControlChanged: The earlier marker has been replaced.
            AutonomousStopPending: The current marker contains an unresolved Stop.
            AutonomousControlUnavailable: An existing marker could not be verified.
            AutonomousExecutionModeMismatch: The marker belongs to another mode.
        """
        current = self._active_marker() or _stopped_marker()
        if expected_marker is not None and current != expected_marker:
            raise AutonomousControlChanged()
        return current

    def read(self) -> dict[str, object]:
        """Read and validate the bounded local marker without writing state.

        Returns:
            Marker fields. The fallback uses a zero timestamp when local
            evidence is missing or invalid. Durable venue control is separate.

        Raises:
            AutonomousExecutionModeMismatch: The marker belongs to another mode.
        """
        try:
            payload = self._read_marker()
        except _MalformedControlMarker:
            note = "malformed"
        except (OSError, ValueError, RecursionError):
            note = "read-error"
        else:
            if payload is not None:
                self._check_execution_scope(payload.get("execution"))
                return payload
            note = ""
        return _stopped_marker(note)

    def state(self) -> str:
        """Read the state projected by the local control marker.

        Returns:
            The saved state, or STOPPED when local evidence is unavailable.

        Raises:
            AutonomousExecutionModeMismatch: The marker belongs to another mode.
        """
        return str(self.read().get("state") or STATE_STOPPED)
