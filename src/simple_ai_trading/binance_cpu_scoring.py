"""Bound Binance CPU features and scoring without sharing trading authority."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from hashlib import file_digest, sha256
from itertools import count
import json
import math
from pathlib import Path
from select import select
import socket
from struct import Struct
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import TypeVar

import requests

from .api import (
    BinanceAPIError,
    BinanceClient,
    Candle,
    _PublicDecisionTransport,
    _bind_public_decision_transport,
)
from .binance_cpu_features import (
    FEATURE_REPLY_BYTES,
    FEATURE_REQUEST_BYTES,
    PreparedRows,
    decode_prepared_rows,
    feature_reply,
    feature_request,
)
from .binance_cpu_public_reads import (
    PUBLIC_REPLY_BYTES,
    PUBLIC_REQUEST_BYTES,
    PublicReadSelection,
    market_read_reply,
    market_read_response,
)
from .model import TrainedModel, load_model, serialize_model
from .owned_worker import owned_worker_command
from .owned_worker_channel import read_bootstrap, receive_exact
from .owned_worker_process import close_owned_socket_worker, start_owned_socket_worker
from .types import RuntimeConfig, StrategyConfig


_FRAME = Struct("!I")
_FRAME_BYTES = 64 * 1024
_BOOTSTRAP_BYTES = 16 * 1024
_START_SECONDS = 15.0
_SCORE_SECONDS = 3.0
_FEATURE_SECONDS = 8.0
_CONTROL_POLL_SECONDS = 0.05
_Reply = TypeVar("_Reply")


class _ScoringStopped(RuntimeError):
    pass


def _encode(payload: object) -> bytes:
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()


def _packet(payload: object, maximum_bytes: int = _FRAME_BYTES) -> bytes:
    body = _encode(payload)
    if not 0 < len(body) <= maximum_bytes:
        raise ValueError("CPU score frame exceeds its byte limit")
    return _FRAME.pack(len(body)) + body


def _length(header: bytes, maximum_bytes: int = _FRAME_BYTES) -> int:
    (size,) = _FRAME.unpack(header)
    if not 0 < size <= maximum_bytes:
        raise ValueError("CPU score frame length is invalid")
    return size


def _model_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _worker(descriptor: int) -> None:
    channel, bootstrap = read_bootstrap(descriptor, _BOOTSTRAP_BYTES)
    with channel, ExitStack() as resources:
        config = json.loads(bootstrap)
        path = Path(config["path"])
        if _model_digest(path) != config["sha256"]:
            raise ValueError("CPU scoring model snapshot differs")
        model = load_model(path, expected_feature_version=None)
        if _model_digest(path) != config["sha256"]:
            raise ValueError("CPU scoring model snapshot changed during loading")
        market = (
            PublicReadSelection(**config["public_reads"])
            if "public_reads" in config
            else None
        )
        http = (
            resources.enter_context(requests.Session()) if market is not None else None
        )
        if http is not None:
            http.trust_env = False
            http.headers["User-Agent"] = "simple-ai-trading/0.1"
        channel.sendall(sha256(bootstrap).digest())
        for expected in count(1):
            header = receive_exact(channel, _FRAME.size)
            if not header:
                return
            size = _length(header, FEATURE_REQUEST_BYTES)
            request = json.loads(receive_exact(channel, size))
            if not (
                isinstance(request, dict)
                and type(request.get("sequence")) is int
                and request["sequence"] == expected
            ):
                raise ValueError("CPU score request differs from the accepted sequence")
            if set(request) == {"sequence", "public_read"}:
                if market is None or http is None or size > PUBLIC_REQUEST_BYTES:
                    raise ValueError(
                        "Market decision worker has no matching public read scope"
                    )
                result = market_read_reply(http, market, request["public_read"])
                channel.sendall(
                    _packet({"sequence": expected, **result}, PUBLIC_REPLY_BYTES)
                )
                continue
            if set(request) == {"sequence", "candles", "settings", "closed_before_ms"}:
                result = feature_reply(model, request)
                channel.sendall(
                    _packet({"sequence": expected, **result}, FEATURE_REPLY_BYTES)
                )
                continue
            if not (
                size <= _FRAME_BYTES
                and set(request) == {"sequence", "features"}
                and isinstance(request.get("features"), list)
                and len(request["features"]) == model.feature_dim
                and all(
                    type(value) in {int, float} and math.isfinite(value)
                    for value in request["features"]
                )
            ):
                raise ValueError("CPU score request differs from the accepted model")
            probability = model.predict_proba(tuple(request["features"]))
            channel.sendall(_packet({"sequence": expected, "probability": probability}))


class _ScoreSession:
    def __init__(self, stop_requested: Callable[[], bool]) -> None:
        self._stop_requested = stop_requested
        self._resources = None
        self._snapshot: TemporaryDirectory | None = None
        self._model: TrainedModel | None = None
        self._public_reads: PublicReadSelection | None = None
        self._sequence = 0

    def close(self) -> None:
        resources, self._resources = self._resources, None
        snapshot, self._snapshot = self._snapshot, None
        self._model = None
        try:
            if resources is not None:
                close_owned_socket_worker(*resources)
        finally:
            if snapshot is not None:
                snapshot.cleanup()

    def _wait(
        self, channel: socket.socket, deadline: float, *, write: bool = False
    ) -> None:
        while True:
            self._raise_if_stopped()
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("CPU score worker deadline expired")
            readers, writers, _ = select(
                [] if write else [channel],
                [channel] if write else [],
                [],
                min(remaining, _CONTROL_POLL_SECONDS),
            )
            if readers or writers:
                return

    def _raise_if_stopped(self) -> None:
        if self._stop_requested():
            raise _ScoringStopped("CPU decision interrupted by operator Stop")

    def wait(self, delay: float) -> None:
        deadline = monotonic() + delay
        while True:
            self._raise_if_stopped()
            remaining = deadline - monotonic()
            if remaining <= 0:
                return
            sleep(min(remaining, _CONTROL_POLL_SECONDS))

    def _read(self, channel: socket.socket, size: int, deadline: float) -> bytes:
        body = bytearray()
        while len(body) < size:
            self._wait(channel, deadline)
            try:
                block = channel.recv(size - len(body))
            except BlockingIOError:
                continue
            if not block:
                raise EOFError("CPU score worker closed before completing its response")
            body.extend(block)
        return bytes(body)

    def _send(self, channel: socket.socket, frame: bytes, deadline: float) -> None:
        remaining = memoryview(frame)
        while remaining:
            self._wait(channel, deadline, write=True)
            try:
                sent = channel.send(remaining)
            except BlockingIOError:
                continue
            if not sent:
                raise EOFError("CPU score worker closed during a request")
            remaining = remaining[sent:]

    def _connect(self, model: TrainedModel) -> socket.socket:
        if self._model is model and self._resources is not None:
            return self._resources[0]
        self.close()
        self._raise_if_stopped()
        deadline = monotonic() + _START_SECONDS
        snapshot = TemporaryDirectory(prefix="sat cpu scoring ")
        self._snapshot = snapshot
        source = Path(snapshot.name) / "model.json"
        serialize_model(model, source)
        binding: dict[str, object] = {
            "path": str(source),
            "sha256": _model_digest(source),
        }
        if self._public_reads is not None:
            binding["public_reads"] = asdict(self._public_reads)
        bootstrap = _encode(binding)
        self._raise_if_stopped()
        if monotonic() >= deadline:
            raise TimeoutError("CPU score worker startup deadline expired")
        self._resources = start_owned_socket_worker(
            lambda descriptor: owned_worker_command(__name__, str(descriptor)),
            bootstrap,
            cwd=Path(__file__).resolve().parents[1],
        )
        channel = self._resources[0]
        channel.setblocking(False)
        digest = sha256(bootstrap).digest()
        if self._read(channel, len(digest), deadline) != digest:
            raise ValueError("CPU score worker bootstrap binding differs")
        snapshot.cleanup()
        self._snapshot = None
        self._model = model
        self._sequence = 0
        return channel

    def _exchange(
        self,
        model: TrainedModel,
        request: dict[str, object],
        decode: Callable[[dict], _Reply],
        *,
        timeout: float = _SCORE_SECONDS,
        maximum_request: int = _FRAME_BYTES,
        maximum_reply: int = _FRAME_BYTES,
    ) -> _Reply:
        try:
            channel = self._connect(model)
            self._sequence += 1
            deadline = monotonic() + timeout
            self._send(
                channel,
                _packet({"sequence": self._sequence, **request}, maximum_request),
                deadline,
            )
            header = self._read(channel, _FRAME.size, deadline)
            result = json.loads(
                self._read(channel, _length(header, maximum_reply), deadline)
            )
            if not (
                isinstance(result, dict)
                and type(result.get("sequence")) is int
                and result["sequence"] == self._sequence
            ):
                raise ValueError("CPU score worker returned an invalid response")
            del result["sequence"]
            decoded = decode(result)
            self._raise_if_stopped()
            if monotonic() >= deadline:
                raise TimeoutError("CPU score worker deadline expired")
            return decoded
        except _ScoringStopped:
            # The loop handles owned reduction before closing this session.
            raise
        except BaseException:
            self.close()
            raise

    def score(self, model: TrainedModel, features: tuple[float, ...]) -> float:
        def probability(result: dict) -> float:
            value = result.get("probability")
            if (
                set(result) != {"probability"}
                or type(value) not in {int, float}
                or not 0 <= value <= 1
            ):
                raise ValueError("CPU score worker returned an invalid response")
            return float(value)

        return self._exchange(model, {"features": features}, probability)

    def prepare(
        self,
        model: TrainedModel,
        candles: Sequence[Candle],
        strategy: StrategyConfig,
        closed_before_ms: int,
    ) -> PreparedRows:
        return self._exchange(
            model,
            feature_request(candles, strategy, closed_before_ms),
            lambda result: decode_prepared_rows(
                result,
                maximum_rows=len(candles),
                closed_before_ms=closed_before_ms,
                feature_dim=model.feature_dim,
            ),
            timeout=_FEATURE_SECONDS,
            maximum_request=FEATURE_REQUEST_BYTES,
            maximum_reply=FEATURE_REPLY_BYTES,
        )

    def public_transport(
        self, client: BinanceClient, model: TrainedModel, selection: PublicReadSelection
    ) -> _PublicDecisionTransport:
        if self._public_reads is None:
            self.close()
            self._public_reads = selection
        elif self._public_reads != selection:
            raise BinanceAPIError(
                "Market decision read scope changed during the session"
            )

        def request(url: str, params: dict, timeout: float) -> requests.Response:
            try:
                selection.validate(url, params, timeout)
            except ValueError as exc:
                raise BinanceAPIError(str(exc)) from exc
            try:
                result = self._exchange(
                    model,
                    {"public_read": {"url": url, "params": params, "timeout": timeout}},
                    market_read_response,
                    timeout=timeout,
                    maximum_request=PUBLIC_REQUEST_BYTES,
                    maximum_reply=PUBLIC_REPLY_BYTES,
                )
            except (OSError, EOFError) as exc:
                raise requests.RequestException(
                    "Market decision read worker unavailable"
                ) from exc
            if isinstance(result, requests.RequestException):
                raise result
            return result

        return _PublicDecisionTransport(
            client,
            selection.endpoints,
            lambda: self._connect(model),
            request,
            self.wait,
        )


_active_session: ContextVar[_ScoreSession | None] = ContextVar(
    "binance_cpu_scoring", default=None
)


@contextmanager
def cpu_scoring_session(stop_requested: Callable[[], bool]) -> Iterator[None]:
    """Keep the worker within one synchronous autonomous execution session."""
    session = _ScoreSession(stop_requested)
    token = _active_session.set(session)
    try:
        yield
    finally:
        _active_session.reset(token)
        session.close()


def score_autonomous_model(model: TrainedModel, features: tuple[float, ...]) -> float:
    session = _active_session.get()
    if session is None or type(model) is not TrainedModel:
        return model.predict_proba(features)
    return session.score(model, features)


def prepare_autonomous_rows(
    model: TrainedModel | None,
    candles: Sequence[Candle],
    strategy: StrategyConfig,
    closed_before_ms: int,
) -> PreparedRows | None:
    session = _active_session.get()
    if session is None or type(model) is not TrainedModel:
        return None
    return session.prepare(model, candles, strategy, closed_before_ms)


@contextmanager
def autonomous_public_reads(
    client: BinanceClient, runtime: RuntimeConfig, model: TrainedModel | None
) -> Iterator[None]:
    session = _active_session.get()
    if (
        session is None
        or type(client) is not BinanceClient
        or type(model) is not TrainedModel
        or client.market_type != runtime.market_type
    ):
        yield
        return
    native = client.session
    if (
        type(native) is not requests.Session
        or "request" in vars(native)
        or native.auth is not None
        or native.cookies
    ):
        yield
        return
    settings = native.merge_environment_settings(client.base_url, {}, None, None, None)
    if (
        settings["cert"] is not None
        or settings["verify"] is not True
        or settings["proxies"]
    ):
        yield
        return
    scope = client.execution_scope()
    selection = PublicReadSelection(
        scope.origin, scope.market_type, runtime.symbol.upper(), runtime.interval
    )
    with _bind_public_decision_transport(
        session.public_transport(client, model, selection)
    ):
        yield


if __name__ == "__main__":
    _worker(int(sys.argv[1]))
