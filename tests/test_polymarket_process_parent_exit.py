"""Exercise a real Linux worker during an incomplete loopback response."""

from __future__ import annotations

from contextlib import suppress
import ctypes
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys

import pytest


def _hold_http_request(origin: str, receipt: Path) -> None:
    def shutdown(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    from simple_ai_trading.polymarket_sdk_transport import PolymarketHttpProcess

    transport = PolymarketHttpProcess(
        base_url=origin, timeout_seconds=8, maximum_response_bytes=4096
    )
    try:
        transport.start()
        receipt.write_text(str(transport._process.pid), encoding="ascii")
        transport.request("GET", origin + "/held")
    finally:
        transport.close()


def _reap_adopted_worker(receipt: Path) -> None:
    if not receipt.is_file():
        return
    raw = receipt.read_text(encoding="ascii")
    if not raw:
        return
    child = int(raw)
    with suppress(ChildProcessError):
        # waitpid first proves the original worker belongs to this subreaper.
        if os.waitpid(child, os.WNOHANG)[0]:
            return
        descriptor = os.pidfd_open(child)
        try:
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(descriptor, signal.SIGKILL)
            os.waitpid(child, 0)
        finally:
            os.close(descriptor)


def _probe_controller_exit(receipt: Path) -> None:
    kernel = ctypes.CDLL(None, use_errno=True)
    if kernel.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "could not isolate probe child reaping")
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(5)
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        controller = subprocess.Popen(
            [sys.executable, __file__, "controller", origin, str(receipt)],
            stdin=subprocess.DEVNULL,
        )
        try:
            request, _ = listener.accept()
            with request:
                request.settimeout(2)
                with request.makefile("rb") as stream:
                    assert stream.readline(4096) == b"GET /held HTTP/1.1\r\n"
                    worker = os.pidfd_open(int(receipt.read_text(encoding="ascii")))
                    try:
                        assert not select.select([worker], [], [], 0)[0]
                        controller.kill()
                        assert controller.wait(timeout=2) == -signal.SIGKILL
                        assert select.select([worker], [], [], 1.5)[0], (
                            "HTTP worker remained alive after its controller died"
                        )
                    finally:
                        os.close(worker)
        finally:
            if controller.poll() is None:
                controller.terminate()
            try:
                controller.wait(timeout=2)
            except subprocess.TimeoutExpired:
                controller.kill()
                controller.wait(timeout=2)
            _reap_adopted_worker(receipt)


@pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(os, "pidfd_open"),
    reason="Linux parent-death and pidfd regression",
)
def test_stalled_http_worker_exits_when_its_controller_is_killed(
    tmp_path: Path,
) -> None:
    pytest.importorskip("py_clob_client_v2")
    result = subprocess.run(
        [sys.executable, __file__, "probe", str(tmp_path / "worker.pid")],
        check=False,
        capture_output=True,
        text=True,
        timeout=12,
    )
    assert result.returncode == 0, result.stderr


if __name__ == "__main__":
    if sys.argv[1] == "controller":
        _hold_http_request(sys.argv[2], Path(sys.argv[3]))
    else:
        _probe_controller_exit(Path(sys.argv[2]))
