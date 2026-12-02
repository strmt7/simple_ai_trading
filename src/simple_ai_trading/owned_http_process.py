"""Session-owned HTTP execution with bounded IPC and no request replay."""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import socket
import struct
import subprocess  # nosec B404 - fixed isolated interpreter/module
import sys
from threading import Lock, TIMEOUT_MAX
from time import monotonic
from typing import Mapping

import httpx
from .bounded_http import (
    BoundedHttpTransport,
    HttpDispatchAdmission,
    HttpTransportError,
    resolve_http_deadline,
    validate_http_limits,
)
from .owned_worker import owned_worker_command
from .owned_worker_channel import read_bootstrap, receive_exact
from .owned_worker_process import close_owned_socket_worker, start_owned_socket_worker
from .windows_owned_job import WindowsOwnedJob


_HEADER = struct.Struct("!QI")
_MAX_REQUEST_BYTES = 1024 * 1024
_MAX_BOOTSTRAP_BYTES = 16 * 1024
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("HTTP worker frame contains duplicate fields")
        value[key] = item
    return value


def _reject_constant(_value):
    raise ValueError("HTTP worker frame contains a nonfinite constant")


def _decode(body: bytes):
    return json.loads(
        body, object_pairs_hook=_unique_object, parse_constant=_reject_constant
    )


def _encode(value, maximum_bytes: int) -> bytes:
    body = json.dumps(value, separators=(",", ":"), allow_nan=False).encode("ascii")
    if not 0 < len(body) <= maximum_bytes:
        raise ValueError("HTTP worker frame exceeds its byte limit")
    return body


def _receive(connection, maximum_bytes, *, deadline=None):
    header = receive_exact(connection, _HEADER.size, deadline=deadline)
    if not header:
        raise EOFError("HTTP worker channel closed")
    sequence, size = _HEADER.unpack(header)
    if not 0 < size <= maximum_bytes:
        raise ValueError("HTTP worker frame size differs")
    body = receive_exact(connection, size, deadline=deadline)
    if len(body) != size:
        raise EOFError("HTTP worker frame is incomplete")
    return sequence, _decode(body)


def _origin_key(value: str) -> str:
    url = httpx.URL(value)
    if (
        url.scheme not in {"http", "https"}
        or not url.host
        or url.userinfo
        or url.fragment
    ):
        raise ValueError("HTTP worker origin is invalid")
    return str(url.copy_with(path="/", query=None, fragment=None))


def _public_endpoints(values, origins, public_only):
    if not isinstance(values, (list, tuple)) or len(values) > 32:
        raise ValueError("HTTP public endpoint policy is invalid")
    if bool(values) != public_only:
        raise ValueError("HTTP public endpoint policy differs from its role")
    output = set()
    for value in values:
        if not isinstance(value, str):
            raise ValueError("HTTP public endpoint is invalid")
        url = httpx.URL(value)
        if _origin_key(value) not in origins or url.query:
            raise ValueError("HTTP public endpoint exceeds its origin policy")
        output.add(str(url))
    return frozenset(output)


class OwnedHttpProcess:
    """Own one persistent HTTP child and serialize bounded individual exchanges.

    A failed child is reaped before a later caller can start a fresh generation.
    No request is replayed. Errors after dispatch retain unknown status, leaving
    exact-order reconciliation and opening admission to the durable gateway.
    This is process containment, not a credential-security sandbox.
    """

    _user_agent = "simple-ai-trading"

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float,
        maximum_response_bytes: int,
        additional_origins: tuple[str, ...] = (),
        public_only: bool = False,
        read_only: bool = False,
        allowed_endpoints: tuple[str, ...] = (),
    ):
        origins = tuple(
            dict.fromkeys(_origin_key(url) for url in (base_url, *additional_origins))
        )
        if (
            not 1 <= len(origins) <= 8
            or type(public_only) is not bool
            or type(read_only) is not bool
        ):
            raise ValueError("HTTP worker origin policy is invalid")
        endpoints = _public_endpoints(
            allowed_endpoints, origins, public_only or read_only
        )
        self._timeout = validate_http_limits(timeout_seconds, maximum_response_bytes)
        self._maximum_reply = 6 * maximum_response_bytes + 16 * 1024
        self._bootstrap = _encode(
            {
                "base_urls": origins,
                "public_only": public_only,
                "read_only": read_only,
                "allowed_endpoints": sorted(endpoints),
                "timeout_seconds": self._timeout,
                "maximum_response_bytes": maximum_response_bytes,
                "user_agent": self._user_agent,
            },
            _MAX_BOOTSTRAP_BYTES,
        )
        self._exchange = Lock()
        self._state = Lock()
        self._closed = False
        self._sequence = 0
        self._connection: socket.socket | None = None
        self._process: subprocess.Popen | None = None
        self._job: WindowsOwnedJob | None = None

    @property
    def is_closed(self):
        with self._state:
            return self._closed

    def _command(self, descriptor):
        return owned_worker_command(
            "simple_ai_trading.owned_http_process", str(descriptor)
        )

    def _drop_child(self):
        with self._state:
            connection, process, job = self._connection, self._process, self._job
            self._connection = self._process = self._job = None
        close_owned_socket_worker(connection, process, job)

    def _connect(self, deadline):
        if monotonic() >= deadline:
            raise TimeoutError("HTTP startup deadline expired")
        with self._state:
            if self._closed:
                raise RuntimeError("HTTP transport is closed")
            if self._process is not None and self._process.poll() is None:
                return self._connection
        self._drop_child()
        try:
            with self._state:
                if self._closed:
                    raise RuntimeError("HTTP transport is closed")
                connection, process, job = start_owned_socket_worker(
                    self._command, self._bootstrap, cwd=_PACKAGE_ROOT
                )
                self._connection, self._process, self._job = connection, process, job
            ready = receive_exact(connection, 32, deadline=deadline)
            if ready != hashlib.sha256(self._bootstrap).digest():
                raise ValueError("HTTP bootstrap binding differs")
            return connection
        except BaseException:
            self._drop_child()
            raise

    def start(self, *, timeout_seconds=None):
        """Optionally initialize an explicit session before its first request."""
        timeout = self._timeout if timeout_seconds is None else timeout_seconds
        if not 0 < timeout <= TIMEOUT_MAX:
            raise ValueError("HTTP worker startup timeout is invalid")
        deadline = monotonic() + timeout
        if not self._exchange.acquire(timeout=timeout):
            raise HttpTransportError("HTTP transport capacity deadline exceeded")
        try:
            self._connect(deadline)
        finally:
            self._exchange.release()

    def request(
        self,
        method: str,
        endpoint: str,
        *,
        headers: Mapping[str, str] | None = None,
        data: object = None,
        params: Mapping[str, object] | None = None,
        deadline: float | None = None,
        admission: HttpDispatchAdmission | None = None,
        dispatch_deadline: float | None = None,
    ) -> object:
        now = monotonic()
        deadline = resolve_http_deadline(
            deadline, now=now, timeout_seconds=self._timeout
        )
        # Capacity and startup can use a narrower admission window. The
        # already-admitted request keeps its original response deadline.
        queue_deadline = (
            deadline if dispatch_deadline is None else min(deadline, dispatch_deadline)
        )
        # Use the pinned native query encoder before JSON IPC. Decimal, bool,
        # null and repeated values must retain HTTPX's exact wire semantics.
        query = httpx.QueryParams(params) if params is not None else None
        body = _encode(
            {
                "method": method,
                "endpoint": endpoint,
                "headers": dict(headers or {}),
                "data": data,
                "params": (
                    {key: query.get_list(key) for key in query}
                    if query is not None
                    else None
                ),
                "deadline": deadline,
            },
            _MAX_REQUEST_BYTES,
        )
        budget = queue_deadline - monotonic()
        if budget <= 0 or not self._exchange.acquire(timeout=min(budget, TIMEOUT_MAX)):
            if dispatch_deadline is not None and admission is not None:
                admission.assert_current()
            raise HttpTransportError("HTTP transport capacity deadline exceeded")
        try:
            try:
                connection = self._connect(queue_deadline)
            except Exception:
                if dispatch_deadline is not None and admission is not None:
                    admission.assert_current()
                raise HttpTransportError(
                    "HTTP response deadline exceeded or worker unavailable"
                ) from None
            # Check after serialized capacity and startup, before any order frame.
            # Callback failure does not invalidate an otherwise healthy child.
            if admission is not None:
                admission.assert_current()
            try:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError
                connection.settimeout(remaining)
                self._sequence += 1
                if admission is not None:
                    admission.begin_transmission()
                connection.sendall(_HEADER.pack(self._sequence, len(body)) + body)
                sequence, reply = _receive(
                    connection, self._maximum_reply, deadline=deadline
                )
                if (
                    monotonic() >= deadline
                    or sequence != self._sequence
                    or not isinstance(reply, dict)
                    or set(reply) != {"ok", "status_code", "value"}
                    or type(reply["ok"]) is not bool
                    or reply["status_code"] is not None
                    and (
                        type(reply["status_code"]) is not int
                        or not 100 <= reply["status_code"] <= 599
                    )
                    or reply["ok"]
                    and reply["status_code"] != 200
                ):
                    raise ValueError("HTTP response binding differs")
            except Exception:
                self._drop_child()
                # No partial/native error can be relabeled a definitive rejection.
                raise HttpTransportError(
                    "HTTP response deadline exceeded or worker unavailable"
                ) from None
            if not reply["ok"]:
                raise HttpTransportError(
                    reply["value"], status_code=reply["status_code"]
                )
            return reply["value"]
        finally:
            self._exchange.release()

    def close(self):
        with self._state:
            self._closed = True
        self._drop_child()


def _worker(descriptor):
    connection, bootstrap = read_bootstrap(descriptor, _MAX_BOOTSTRAP_BYTES)
    with connection:
        configuration = _decode(bootstrap)
        if not isinstance(configuration, dict) or set(configuration) != {
            "base_urls",
            "public_only",
            "read_only",
            "allowed_endpoints",
            "timeout_seconds",
            "maximum_response_bytes",
            "user_agent",
        }:
            raise ValueError("HTTP bootstrap fields differ")
        origins = configuration["base_urls"]
        public_only = configuration["public_only"]
        read_only = configuration["read_only"]
        if (
            not isinstance(origins, list)
            or not 1 <= len(origins) <= 8
            or type(public_only) is not bool
            or type(read_only) is not bool
            or not isinstance(configuration["user_agent"], str)
            or any(
                not isinstance(url, str) or _origin_key(url) != url for url in origins
            )
            or len(set(origins)) != len(origins)
        ):
            raise ValueError("HTTP bootstrap origin policy differs")
        endpoints = _public_endpoints(
            configuration["allowed_endpoints"], origins, public_only or read_only
        )
        with ExitStack() as owned:
            transports = {}
            for origin in origins:
                transport = BoundedHttpTransport(
                    base_url=origin,
                    timeout_seconds=configuration["timeout_seconds"],
                    maximum_response_bytes=configuration["maximum_response_bytes"],
                    user_agent=configuration["user_agent"],
                )
                owned.callback(transport.close)
                transports[origin] = transport
            maximum_reply = 6 * configuration["maximum_response_bytes"] + 16 * 1024
            connection.sendall(hashlib.sha256(bootstrap).digest())
            del bootstrap, configuration
            while True:
                try:
                    sequence, request = _receive(connection, _MAX_REQUEST_BYTES)
                except EOFError:
                    return
                if not isinstance(request, dict) or set(request) != {
                    "method",
                    "endpoint",
                    "headers",
                    "data",
                    "params",
                    "deadline",
                }:
                    raise ValueError("HTTP request fields differ")
                deadline = request.pop("deadline")
                transport = transports.get(_origin_key(request["endpoint"]))
                if (
                    transport is None
                    or (public_only or read_only)
                    and (
                        request["method"] != "GET"
                        or public_only
                        and request["headers"]
                        or request["data"] is not None
                        or str(httpx.URL(request["endpoint"]).copy_with(query=None))
                        not in endpoints
                    )
                ):
                    raise ValueError("HTTP request exceeds its origin or read policy")
                try:
                    if monotonic() >= deadline:
                        raise HttpTransportError("HTTP request expired before dispatch")
                    reply = {
                        "ok": True,
                        "status_code": 200,
                        "value": transport.request(**request),
                    }
                except HttpTransportError as exc:
                    reply = {
                        "ok": False,
                        "status_code": exc.status_code,
                        "value": exc.detail,
                    }
                body = _encode(reply, maximum_reply)
                connection.sendall(_HEADER.pack(sequence, len(body)) + body)
                del request, reply, body


if __name__ == "__main__":
    _worker(int(sys.argv[1]))
