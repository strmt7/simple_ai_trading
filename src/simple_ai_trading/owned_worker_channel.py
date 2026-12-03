"""Read bounded bootstrap and socket frames for session-owned workers."""

from __future__ import annotations

import socket
import struct
import sys
from time import monotonic


BOOTSTRAP_HEADER = struct.Struct("!II")
MAX_SHARE_BYTES = 4_096
MAX_BOOTSTRAP_BYTES = 64 * 1024 * 1024
_MESSAGE_HEADER = struct.Struct("!I")


def receive_exact(
    peer: socket.socket, size: int, *, deadline: float | None = None
) -> bytes:
    received = bytearray()
    while len(received) < size:
        if deadline is not None:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("Worker response deadline expired")
            peer.settimeout(remaining)
        chunk = peer.recv(size - len(received))
        if not chunk:
            if received:
                raise EOFError("Worker received a truncated frame")
            return b""
        received.extend(chunk)
    return bytes(received)


class FramedWorkerSocket:
    """Exchange length-prefixed messages under an optional shared deadline."""

    def __init__(self, peer: socket.socket) -> None:
        self._peer = peer

    def send_bytes(self, payload: bytes, *, deadline: float | None = None) -> None:
        if deadline is not None:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("Worker request deadline expired")
            self._peer.settimeout(remaining)
        self._peer.sendall(_MESSAGE_HEADER.pack(len(payload)) + payload)

    def recv_bytes(self, limit: int, *, deadline: float | None = None) -> bytes:
        header = receive_exact(self._peer, _MESSAGE_HEADER.size, deadline=deadline)
        if not header:
            raise EOFError("Worker closed before a response")
        (size,) = _MESSAGE_HEADER.unpack(header)
        if size > limit:
            raise ValueError("Worker message exceeds its byte limit")
        payload = receive_exact(self._peer, size, deadline=deadline)
        if len(payload) != size:
            raise EOFError("Worker received a truncated frame")
        return payload

    def close(self) -> None:
        self._peer.close()


def read_bootstrap(descriptor: int, maximum_bytes: int) -> tuple[socket.socket, bytes]:
    with sys.stdin.buffer as source:
        share_size, payload_size = BOOTSTRAP_HEADER.unpack(
            source.read(BOOTSTRAP_HEADER.size)
        )
        if not (
            0 <= share_size <= MAX_SHARE_BYTES
            and 0 < payload_size <= min(maximum_bytes, MAX_BOOTSTRAP_BYTES)
        ):
            raise ValueError("Worker bootstrap bounds differ")
        share = source.read(share_size)
        payload = source.read(payload_size)
        if len(share) != share_size or len(payload) != payload_size or source.read(1):
            raise ValueError("Worker bootstrap size differs")
    connection = socket.fromshare(share) if share else socket.socket(fileno=descriptor)
    return connection, payload
