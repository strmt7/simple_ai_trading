"""Synthetic backend copied into the private Windows package smoke workspace."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def _hold_status(receipt: Path) -> int:
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(45)"],
        stdin=subprocess.DEVNULL,
    )
    try:
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps([os.getpid(), child.pid]), encoding="ascii")
        temporary.replace(receipt)
        child.wait(timeout=45)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)
    return 2


def _verify_status_processes(receipt: Path, *, wait_for_deadline: bool) -> None:
    deadline = time.monotonic() + 6
    while not receipt.is_file() and time.monotonic() < deadline:
        time.sleep(0.02)
    pids = json.loads(receipt.read_text(encoding="ascii"))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.WaitForMultipleObjects.argtypes = (
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.BOOL,
        wintypes.DWORD,
    )
    kernel.WaitForMultipleObjects.restype = wintypes.DWORD
    handles = []
    try:
        for pid in pids:
            handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            handles.append(handle)
            if kernel.WaitForSingleObject(handle, 0) != 258:  # WAIT_TIMEOUT
                raise RuntimeError("synthetic status process exited before the probe")
        if wait_for_deadline:
            # The GUI is still waiting for this compute command to finish.
            owned = (wintypes.HANDLE * len(handles))(*handles)
            if kernel.WaitForMultipleObjects(len(owned), owned, True, 21_000) != 0:
                raise RuntimeError("status deadline left a synthetic process alive")
    finally:
        for handle in handles:
            kernel.CloseHandle(handle)


def main() -> int:
    receipt = Path(os.environ["SAT_STATUS_SMOKE_RECEIPT"])
    if os.environ.get("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR") != os.environ.get(
        "SAT_STATUS_SMOKE_PROFILE"
    ):
        raise RuntimeError("synthetic backend received the wrong autonomous profile")
    match sys.argv[1:]:
        case ["status", "--compact"]:
            return _hold_status(receipt)
        case ["compute"]:
            _verify_status_processes(
                receipt,
                wait_for_deadline=os.environ["SAT_STATUS_SMOKE_CASE"] == "deadline",
            )
            print("compute=synthetic-status-probe")
        case ["api-budget", *_]:
            print("API budget: synthetic")
        case ["polymarket-live", "--action", "status"]:
            print("runtime_state=unconfigured")
        case _:
            raise RuntimeError("unexpected synthetic backend command")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
