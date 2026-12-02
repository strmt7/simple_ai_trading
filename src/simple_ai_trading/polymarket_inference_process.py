"""Own the lifecycle of a Polymarket numerical inference child."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
import socket
import subprocess  # nosec B404 - used for the owned process handle type
from threading import Event, Lock

from .owned_worker_channel import MAX_BOOTSTRAP_BYTES
from .owned_worker_process import close_owned_socket_worker, start_owned_socket_worker


_DIGEST_BYTES = 32


class PolymarketInferenceProcess:
    """Keep bootstrap, startup, failure and Stop teardown under one owner."""

    trading_authority = False

    def __init__(
        self,
        payload: bytes,
        *,
        label: str,
        timeout_seconds: float,
        startup_timeout_seconds: float = 15.0,
    ) -> None:
        if not 0 < len(payload) <= MAX_BOOTSTRAP_BYTES:
            raise ValueError(f"{label} inference bootstrap exceeds its byte limit")
        if not 0.05 <= timeout_seconds <= 3:
            raise ValueError(f"{label} inference timeout must lie in [0.05, 3] seconds")
        if not 0.05 <= startup_timeout_seconds <= 60:
            raise ValueError("Inference startup timeout must lie in [0.05, 60] seconds")
        self._payload = payload
        self._payload_digest = hashlib.sha256(payload).digest()
        self._label = label
        self._timeout = timeout_seconds
        self._startup_timeout = startup_timeout_seconds
        self._started = False
        self._connection: socket.socket | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._request_id = 0
        self._state_lock = Lock()
        self._exchange = Lock()
        self._fault = Event()

    def _command(self, descriptor: int) -> list[str]:
        raise NotImplementedError

    @property
    def available(self) -> bool:
        with self._state_lock:
            return (
                self._connection is not None
                and self._process is not None
                and self._process.poll() is None
                and not self._fault.is_set()
            )

    async def run(self, stop: asyncio.Event) -> None:
        if self._started:
            raise RuntimeError(f"{self._label} inference worker cannot be restarted")
        self._started = True
        if stop.is_set():
            self._payload = b""
            return
        connection = process = job = None
        try:
            connection, process, job = start_owned_socket_worker(
                self._command, self._payload, cwd=Path(__file__).resolve().parents[1]
            )
            with self._state_lock:
                self._process = process
            self._payload = b""
            await self._supervise(connection, process, stop)
        finally:
            self._payload = b""
            with self._state_lock:
                self._connection = None
                self._process = None
            close_owned_socket_worker(connection, process, job)

    async def _supervise(
        self,
        connection: socket.socket,
        process: subprocess.Popen[bytes],
        stop: asyncio.Event,
    ) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._startup_timeout
        connection.setblocking(False)
        ready = bytearray()
        while not stop.is_set():
            if process.poll() is not None or self._fault.is_set():
                raise RuntimeError(f"{self._label} inference worker failed")
            if len(ready) < _DIGEST_BYTES:
                if loop.time() >= deadline:
                    raise TimeoutError(
                        f"{self._label} inference startup deadline expired"
                    )
                try:
                    block = connection.recv(_DIGEST_BYTES - len(ready))
                except BlockingIOError:
                    pass
                else:
                    if not block:
                        raise RuntimeError(
                            f"{self._label} inference worker closed at startup"
                        )
                    ready.extend(block)
                    if len(ready) == _DIGEST_BYTES:
                        if ready != self._payload_digest:
                            raise RuntimeError(
                                f"{self._label} inference bootstrap binding differs"
                            )
                        with self._state_lock:
                            self._connection = connection
            try:
                await asyncio.wait_for(
                    stop.wait(), timeout=0.05 if len(ready) < _DIGEST_BYTES else 0.25
                )
            except TimeoutError:
                continue
