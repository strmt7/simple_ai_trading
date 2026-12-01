"""Start an isolated Python worker with its controller's lifetime on Linux."""

from __future__ import annotations

import os
from pathlib import Path
import sys


def owned_worker_command(module: str, *arguments: str) -> list[str]:
    """Use a fixed package bootstrap and keep worker arguments separate."""
    return [
        sys.executable,
        "-I",
        "-B",
        str(Path(__file__).resolve()),
        str(os.getpid()),
        module,
        *arguments,
    ]


def bind_linux_worker_parent(expected_parent: int) -> None:
    if sys.platform != "linux":
        return
    if os.getppid() != expected_parent:
        raise RuntimeError("worker controller exited before startup")

    import ctypes
    import signal

    prctl = ctypes.CDLL(None, use_errno=True).prctl
    prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    prctl.restype = ctypes.c_int
    if prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "could not bind worker controller lifetime")
    # The controller could have exited before the kernel installed the signal.
    if os.getppid() != expected_parent:
        raise RuntimeError("worker controller exited during startup")


if __name__ == "__main__":
    import runpy

    bind_linux_worker_parent(int(sys.argv.pop(1)))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    runpy.run_module(sys.argv.pop(1), run_name="__main__")
