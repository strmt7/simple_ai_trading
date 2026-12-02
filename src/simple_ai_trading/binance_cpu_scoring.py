"""Bound the built-in Binance CPU score call without sharing trading authority."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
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
from time import monotonic

from .model import TrainedModel, load_model, serialize_model
from .owned_worker import owned_worker_command
from .owned_worker_channel import read_bootstrap, receive_exact
from .owned_worker_process import close_owned_socket_worker, start_owned_socket_worker


_FRAME = Struct("!I")
_FRAME_BYTES = 64 * 1024
_BOOTSTRAP_BYTES = 16 * 1024
_START_SECONDS = 15.0
_SCORE_SECONDS = 3.0
_CONTROL_POLL_SECONDS = 0.05


class _ScoringStopped(RuntimeError):
    pass


def _encode(payload: object) -> bytes:
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()


def _packet(payload: object) -> bytes:
    body = _encode(payload)
    if not 0 < len(body) <= _FRAME_BYTES:
        raise ValueError("CPU score frame exceeds its byte limit")
    return _FRAME.pack(len(body)) + body


def _length(header: bytes) -> int:
    (size,) = _FRAME.unpack(header)
    if not 0 < size <= _FRAME_BYTES:
        raise ValueError("CPU score frame length is invalid")
    return size


def _model_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _worker(descriptor: int) -> None:
    channel, bootstrap = read_bootstrap(descriptor, _BOOTSTRAP_BYTES)
    with channel:
        config = json.loads(bootstrap)
        path = Path(config["path"])
        if _model_digest(path) != config["sha256"]:
            raise ValueError("CPU scoring model snapshot differs")
        model = load_model(path, expected_feature_version=None)
        if _model_digest(path) != config["sha256"]:
            raise ValueError("CPU scoring model snapshot changed during loading")
        channel.sendall(sha256(bootstrap).digest())
        for expected in count(1):
            header = receive_exact(channel, _FRAME.size)
            if not header:
                return
            request = json.loads(receive_exact(channel, _length(header)))
            if not (
                isinstance(request, dict)
                and type(request.get("sequence")) is int
                and request["sequence"] == expected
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
            if self._stop_requested():
                raise _ScoringStopped("CPU scoring interrupted by operator Stop")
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
        if self._stop_requested():
            raise _ScoringStopped("CPU scoring interrupted by operator Stop")
        deadline = monotonic() + _START_SECONDS
        snapshot = TemporaryDirectory(prefix="sat cpu scoring ")
        self._snapshot = snapshot
        source = Path(snapshot.name) / "model.json"
        serialize_model(model, source)
        bootstrap = _encode({"path": str(source), "sha256": _model_digest(source)})
        if self._stop_requested():
            raise _ScoringStopped("CPU scoring interrupted by operator Stop")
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

    def score(self, model: TrainedModel, features: tuple[float, ...]) -> float:
        try:
            channel = self._connect(model)
            self._sequence += 1
            deadline = monotonic() + _SCORE_SECONDS
            self._send(
                channel,
                _packet({"sequence": self._sequence, "features": features}),
                deadline,
            )
            header = self._read(channel, _FRAME.size, deadline)
            result = json.loads(self._read(channel, _length(header), deadline))
            if not (
                isinstance(result, dict)
                and type(result.get("sequence")) is int
                and result["sequence"] == self._sequence
                and type(result.get("probability")) in {int, float}
                and 0 <= result["probability"] <= 1
            ):
                raise ValueError("CPU score worker returned an invalid response")
            return float(result["probability"])
        except _ScoringStopped:
            # The loop handles owned reduction before closing this session.
            raise
        except BaseException:
            self.close()
            raise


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


if __name__ == "__main__":
    _worker(int(sys.argv[1]))
