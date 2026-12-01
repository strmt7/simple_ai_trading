from __future__ import annotations

import ctypes
import errno
import os
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from simple_ai_trading import owned_worker


def test_parent_death_registration_is_linux_only(monkeypatch) -> None:
    parent = Mock()
    monkeypatch.setattr(owned_worker, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(owned_worker, "os", SimpleNamespace(getppid=parent))

    owned_worker.bind_linux_worker_parent(100)

    parent.assert_not_called()


def test_bootstrap_binds_parent_before_running_the_module(monkeypatch) -> None:
    calls = []

    def bind(*_args):
        calls.append("parent")
        return 0

    def run_module(module, *, run_name):
        assert module == "simple_ai_trading.polymarket_http_process"
        assert run_name == "__main__"
        assert sys.argv[1:] == ["42"]
        calls.append("worker")

    command = owned_worker.owned_worker_command(
        "simple_ai_trading.polymarket_http_process", "42"
    )
    assert command[:3] == [sys.executable, "-I", "-B"]
    assert command[4] == str(os.getpid())
    monkeypatch.setattr(sys, "argv", command[3:])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(os, "getppid", os.getpid)
    monkeypatch.setattr(ctypes, "CDLL", Mock(return_value=SimpleNamespace(prctl=bind)))
    monkeypatch.setattr(runpy, "run_module", run_module)

    runpy.run_path(command[3], run_name="__main__")

    assert calls == (["parent", "worker"] if sys.platform == "linux" else ["worker"])


def test_http_worker_uses_the_owned_bootstrap() -> None:
    pytest.importorskip("py_clob_client_v2")
    from simple_ai_trading.polymarket_http_process import PolymarketHttpProcess

    worker = PolymarketHttpProcess(
        base_url="http://127.0.0.1:8080", timeout_seconds=1, maximum_response_bytes=4096
    )

    assert worker._command(42) == owned_worker.owned_worker_command(
        "simple_ai_trading.polymarket_http_process", "42"
    )


def test_market_discovery_keeps_its_variant_and_observation_time() -> None:
    from simple_ai_trading.polymarket_market_discovery import (
        PolymarketOwnedMarketDiscovery,
    )

    worker = PolymarketOwnedMarketDiscovery()

    assert worker._command("fifteenminute", 1_800_000_000_000) == (
        owned_worker.owned_worker_command(
            "simple_ai_trading.polymarket_market_discovery",
            "fifteenminute",
            "1800000000000",
        )
    )


@pytest.mark.parametrize(
    ("parents", "result", "exception", "message"),
    [
        ([99], 0, RuntimeError, "controller exited before startup"),
        ([100], -1, OSError, "could not bind worker controller lifetime"),
        ([100, 99], 0, RuntimeError, "controller exited during startup"),
    ],
)
def test_linux_worker_fails_closed_if_parent_ownership_cannot_be_bound(
    monkeypatch, parents, result, exception, message
) -> None:
    prctl = Mock(return_value=result)
    monkeypatch.setattr(owned_worker, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        owned_worker, "os", SimpleNamespace(getppid=Mock(side_effect=parents))
    )
    monkeypatch.setattr(ctypes, "CDLL", Mock(return_value=SimpleNamespace(prctl=prctl)))
    monkeypatch.setattr(ctypes, "get_errno", Mock(return_value=errno.EPERM))

    with pytest.raises(exception, match=message):
        owned_worker.bind_linux_worker_parent(100)

    assert prctl.call_count == int(parents[0] == 100)
