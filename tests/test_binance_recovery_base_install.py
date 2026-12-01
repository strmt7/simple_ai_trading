"""Exercise the base-install and read deadline for exact-order recovery."""

from functools import partial
from hashlib import sha256
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic

import httpx
import pytest

from simple_ai_trading import owned_http_process as engine
from simple_ai_trading.binance_recovery_reads import _http_process
from simple_ai_trading.bounded_http import BoundedHttpTransport


_START_WITHOUT_VENUE_SDK = """
import importlib.abc
import sys

sys.path.insert(0, sys.argv[1])

class NoVenueSdk(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in {"py_clob_client_v2", "polymarket"} or (
            fullname.startswith("simple_ai_trading.polymarket_")
        ):
            raise ModuleNotFoundError("venue SDK unavailable in the base install")
        return None

sys.meta_path.insert(0, NoVenueSdk())
from simple_ai_trading.binance_recovery_reads import _http_process

worker = _http_process(
    base_url="http://127.0.0.1:1",
    timeout_seconds=5,
    maximum_response_bytes=4096,
    read_only=True,
    allowed_endpoints=("http://127.0.0.1:1/order",),
)
try:
    worker.start()
    child = worker._process
    assert child is not None and child.poll() is None
finally:
    worker.close()
assert child.poll() is not None
"""


def test_recovery_worker_starts_without_the_venue_sdk(tmp_path):
    source = Path(__file__).resolve().parents[1] / "src"
    result = subprocess.run(
        [sys.executable, "-I", "-c", _START_WITHOUT_VENUE_SDK, str(source)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("timeout", "byte_limit", "message"),
    [(float("nan"), 4096, "finite and positive"), (5, True, "positive integer")],
)
def test_recovery_worker_rejects_invalid_limits(timeout, byte_limit, message):
    with pytest.raises(ValueError, match=message):
        _http_process(
            base_url="http://127.0.0.1:1",
            timeout_seconds=timeout,
            maximum_response_bytes=byte_limit,
            read_only=True,
            allowed_endpoints=("http://127.0.0.1:1/order",),
        )


def test_read_worker_fences_expiry_and_retains_a_complete_native_rejection(monkeypatch):
    base_url = "http://127.0.0.1:1"
    endpoint = base_url + "/order"
    worker = _http_process(
        base_url=base_url,
        timeout_seconds=5,
        maximum_response_bytes=4096,
        read_only=True,
        allowed_endpoints=(endpoint,),
    )
    requests = []

    def reject(request):
        requests.append(request)
        return httpx.Response(422, text="offline upstream error")

    monkeypatch.setattr(
        engine,
        "BoundedHttpTransport",
        partial(BoundedHttpTransport, transport=httpx.MockTransport(reject)),
    )
    bootstrap = worker._bootstrap
    caller, child = socket.socketpair()
    with caller, child:
        caller.settimeout(3)
        child.settimeout(3)
        monkeypatch.setattr(engine, "read_bootstrap", lambda *_: (child, bootstrap))
        for sequence, deadline in enumerate((0, monotonic() + 10), start=1):
            body = engine._encode(
                {
                    "method": "GET",
                    "endpoint": endpoint,
                    "headers": {"X-MBX-APIKEY": "offline-placeholder"},
                    "data": None,
                    "params": None,
                    "deadline": deadline,
                },
                engine._MAX_REQUEST_BYTES,
            )
            caller.sendall(engine._HEADER.pack(sequence, len(body)) + body)
        caller.shutdown(socket.SHUT_WR)

        engine._worker(0)

        assert engine.receive_exact(caller, 32) == sha256(bootstrap).digest()
        assert engine._receive(caller, 4096) == (
            1,
            {
                "ok": False,
                "status_code": None,
                "value": "HTTP request expired before dispatch",
            },
        )
        assert engine._receive(caller, 4096) == (
            2,
            {"ok": False, "status_code": 422, "value": "offline upstream error"},
        )
    assert len(requests) == 1
    assert requests[0].method == "GET" and str(requests[0].url) == endpoint
