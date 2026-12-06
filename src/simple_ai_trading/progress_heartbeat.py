"""Bounded-silence progress heartbeats for long synchronous operations."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
import sys
import threading
import time

from .json_contract import canonical_json_text
from .storage import write_json_atomic


ProgressCallback = Callable[..., None]


def _progress_monotonic(value: object) -> float:
    """Admit a finite native monotonic clock value.

    Args:
        value: Recorded monotonic-clock value in seconds.

    Returns:
        Finite native float64 clock value.

    Raises:
        ValueError: Clock is coercive or nonfinite.
    """
    if (
        type(value) not in (int, float)
        or not -sys.float_info.max <= value <= sys.float_info.max
    ):
        raise ValueError("progress monotonic clock is invalid")
    return float(value)


def _progress_utc() -> str:
    """Return the current UTC wall-clock timestamp.

    Returns:
        UTC ISO-8601 timestamp.
    """
    return datetime.now(UTC).isoformat()


def _progress_stderr(text: str) -> None:
    """Emit the exact canonical progress line to process stderr.

    Args:
        text: Already serialized canonical JSON progress event.
    """
    print(text, file=sys.stderr, flush=True)


class AtomicProgressWriter:
    """Serialize strict local progress events across caller and heartbeat callbacks."""

    def __init__(
        self,
        path: str | Path,
        *,
        schema_version: str,
        research_round: int,
        wall_clock: Callable[[], str] = _progress_utc,
        monotonic: Callable[[], float] = time.monotonic,
        emit: Callable[[str], None] = _progress_stderr,
        writer: Callable[..., None] = write_json_atomic,
    ) -> None:
        """Initialize an independent progress sequence with explicit dependencies.

        Args:
            path: Distinct admitted local progress destination.
            schema_version: Registered progress schema string.
            research_round: Native positive research round identifier.
            wall_clock: UTC ISO-8601 wall-clock provider.
            monotonic: Finite monotonic time provider in seconds.
            emit: Canonical JSON line sink.
            writer: Atomic strict JSON publication function.

        Raises:
            ValueError: Schema, round, clock or dependency controls are invalid.
        """
        if (
            type(schema_version) is not str
            or not schema_version.strip()
            or type(research_round) is not int
            or not 1 <= research_round <= 1_000_000
            or not all(
                callable(value) for value in (wall_clock, monotonic, emit, writer)
            )
        ):
            raise ValueError("progress writer controls are invalid")
        self.path = Path(path)
        self.schema_version = schema_version
        self.research_round = research_round
        self._wall_clock = wall_clock
        self._monotonic = monotonic
        self._emit = emit
        self._writer = writer
        self.started = _progress_monotonic(monotonic())
        self.sequence = 0
        self._lock = threading.Lock()

    def __call__(self, event: str, **details: object) -> None:
        """Publish a strict progress event and advance its sequence after the write.

        Args:
            event: Nonempty native event or heartbeat phase name.
            **details: Finite canonical JSON diagnostics.

        Raises:
            ValueError: Event, clocks or JSON diagnostics are invalid.
            OSError: Atomic publication or line emission fails.
        """
        if type(event) is not str or not event.strip():
            raise ValueError("progress event is invalid")
        with self._lock:
            sequence = self.sequence + 1
            wall_clock = self._wall_clock()
            if type(wall_clock) is not str:
                raise ValueError("progress UTC clock is invalid")
            try:
                utc = datetime.fromisoformat(wall_clock)
            except ValueError as exc:
                raise ValueError("progress UTC clock is invalid") from exc
            if utc.utcoffset() != timedelta(0):
                raise ValueError("progress UTC clock is invalid")
            elapsed = _progress_monotonic(self._monotonic()) - self.started
            if not 0.0 <= elapsed <= sys.float_info.max:
                raise ValueError("progress monotonic elapsed time is invalid")
            payload = {
                "schema_version": self.schema_version,
                "round": self.research_round,
                "sequence": sequence,
                "event": event,
                "updated_at_utc": wall_clock,
                "total_elapsed_seconds": round(elapsed, 3),
                "details": details,
            }
            text = canonical_json_text(payload)
            self._writer(self.path, payload, indent=2, sort_keys=True, allow_nan=False)
            self.sequence = sequence
            self._emit(text)


@contextmanager
def progress_heartbeat(
    progress: ProgressCallback,
    *,
    phase: str,
    interval_seconds: float = 30.0,
    details: Mapping[str, object] | None = None,
) -> Iterator[None]:
    """Emit bounded periodic progress during one owned synchronous operation.

    Args:
        progress: Callable progress sink that returns promptly.
        phase: Nonempty native phase name.
        interval_seconds: Finite positive native interval in seconds within the platform timeout range.
        details: Optional native string-keyed diagnostics, excluding reserved
            heartbeat state, count and elapsed-time fields.

    Yields:
        Control to the protected synchronous operation.

    Raises:
        TypeError: The progress sink is not callable.
        ValueError: Phase, interval or diagnostics are invalid.
        RuntimeError: Heartbeat callback or bounded teardown fails when the
            protected operation itself succeeded.
    """

    if not callable(progress):
        raise TypeError("progress must be callable")
    if type(phase) is not str or not phase.strip():
        raise ValueError("heartbeat phase must be non-empty")
    if (
        type(interval_seconds) not in (int, float)
        or not 0.0 < interval_seconds <= threading.TIMEOUT_MAX
    ):
        raise ValueError("heartbeat interval must be finite and positive")
    interval = float(interval_seconds)
    if details is not None and (
        not isinstance(details, Mapping) or any(type(key) is not str for key in details)
    ):
        raise ValueError("heartbeat details must be a native string-keyed mapping")
    fixed_details = dict(details or {})
    reserved = {"state", "heartbeat_count", "elapsed_seconds"}
    if reserved & fixed_details.keys():
        raise ValueError("heartbeat details contain reserved fields")

    stop = threading.Event()
    callback_lock = threading.Lock()
    failures: list[BaseException] = []
    started = time.monotonic()

    def emit() -> None:
        heartbeat_count = 0
        while not stop.wait(interval):
            heartbeat_count += 1
            try:
                with callback_lock:
                    progress(
                        phase,
                        state="running",
                        heartbeat_count=heartbeat_count,
                        elapsed_seconds=round(time.monotonic() - started, 3),
                        **fixed_details,
                    )
            except BaseException as exc:  # pragma: no branch - one terminal path
                failures.append(exc)
                stop.set()
                return

    thread = threading.Thread(
        target=emit,
        name=f"progress-heartbeat-{phase}",
        daemon=True,
    )
    thread.start()
    body_error: BaseException | None = None
    try:
        yield
    except BaseException as exc:
        body_error = exc
        raise
    finally:
        stop.set()
        thread.join(timeout=5.0)
        if thread.is_alive():
            message = f"heartbeat thread did not stop for phase {phase}"
            if body_error is None:
                raise RuntimeError(message)
            body_error.add_note(message)
        elif failures:
            message = f"heartbeat callback failed for phase {phase}"
            if body_error is None:
                raise RuntimeError(message) from failures[0]
            body_error.add_note(f"{message}: {type(failures[0]).__name__}")


__all__ = ["AtomicProgressWriter", "ProgressCallback", "progress_heartbeat"]
