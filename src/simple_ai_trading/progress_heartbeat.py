"""Bounded-silence progress heartbeats for long synchronous operations."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
import threading
import time


ProgressCallback = Callable[..., None]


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


__all__ = ["ProgressCallback", "progress_heartbeat"]
