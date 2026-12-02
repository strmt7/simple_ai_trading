"""Launch and reap a session-owned process that exchanges socket messages."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
import os
from pathlib import Path
import signal
import socket
import subprocess  # nosec B404 - callers supply fixed interpreter commands
from tempfile import TemporaryFile

from .owned_worker_channel import BOOTSTRAP_HEADER, MAX_BOOTSTRAP_BYTES, MAX_SHARE_BYTES
from .windows_owned_job import CREATE_SUSPENDED, WindowsOwnedJob


def start_owned_socket_worker(
    command: Callable[[int], list[str]], payload: bytes, *, cwd: Path
) -> tuple[socket.socket, subprocess.Popen[bytes], WindowsOwnedJob | None]:
    """Return the original parent socket and process containment handles."""
    if not 0 < len(payload) <= MAX_BOOTSTRAP_BYTES:
        raise ValueError("worker bootstrap payload exceeds its byte limit")
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in {"SYSTEMROOT", "WINDIR"}
    }
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    connection, child = socket.socketpair()
    process = None
    job = None
    try:
        with child, TemporaryFile() as bootstrap:
            if os.name == "nt":
                job = WindowsOwnedJob()
                descriptor = -1
                options = {
                    "creationflags": subprocess.CREATE_NO_WINDOW | CREATE_SUSPENDED
                }
            else:
                descriptor = child.fileno()
                options = {"pass_fds": (descriptor,), "start_new_session": True}
                bootstrap.write(BOOTSTRAP_HEADER.pack(0, len(payload)))
                bootstrap.write(payload)
                bootstrap.flush()
                bootstrap.seek(0)
            process = subprocess.Popen(  # nosec B603
                command(descriptor),
                stdin=bootstrap,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                cwd=cwd,
                close_fds=True,
                **options,
            )
            if job is not None:
                share = child.share(process.pid)
                if not 0 < len(share) <= MAX_SHARE_BYTES:
                    raise RuntimeError("worker socket bootstrap size differs")
                bootstrap.write(BOOTSTRAP_HEADER.pack(len(share), len(payload)))
                bootstrap.write(share)
                bootstrap.write(payload)
                bootstrap.flush()
                bootstrap.seek(0)
                job.enroll_and_resume(process)
    except BaseException:
        close_owned_socket_worker(connection, process, job)
        raise
    return connection, process, job


def close_owned_socket_worker(
    connection: socket.socket | None,
    process: subprocess.Popen[bytes] | None,
    job: WindowsOwnedJob | None,
) -> None:
    """Close original handles and reap any child even after startup failure."""
    try:
        if connection is not None:
            with suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
            connection.close()
    finally:
        try:
            if job is not None:
                job.close()
        finally:
            if process is not None:
                try:
                    if job is None and os.name != "nt" and process.poll() is None:
                        with suppress(ProcessLookupError):
                            if os.getpgid(process.pid) != process.pid:
                                raise RuntimeError("worker process group differs")
                            os.killpg(process.pid, signal.SIGKILL)
                finally:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=2)
