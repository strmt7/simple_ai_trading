"""Verify exact socket framing and the shared worker's bootstrap bounds."""

import io
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from simple_ai_trading import owned_worker_channel as channel


@pytest.mark.parametrize("body", [b"", b"x"])
def test_receive_distinguishes_clean_end_of_stream_from_truncation(body):
    sender, reader = socket.socketpair()
    with sender, reader:
        sender.sendall(body)
        sender.shutdown(socket.SHUT_WR)
        if body:
            with pytest.raises(EOFError, match="truncated frame"):
                channel.receive_exact(reader, 2)
        else:
            assert channel.receive_exact(reader, 2) == b""


def test_expired_frame_deadline_does_not_receive(monkeypatch):
    reader = Mock(spec=socket.socket)
    monkeypatch.setattr(channel, "monotonic", lambda: 10.0)

    with pytest.raises(TimeoutError, match="deadline expired"):
        channel.receive_exact(reader, 1, deadline=10.0)

    reader.recv.assert_not_called()


def test_bootstrap_opens_the_exact_socket_and_payload(monkeypatch):
    payload = b"abc"
    frame = channel.BOOTSTRAP_HEADER.pack(0, len(payload)) + payload
    monkeypatch.setattr(
        channel, "sys", SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(frame)))
    )
    sender, reader = socket.socketpair()
    with sender, reader:
        connection, actual = channel.read_bootstrap(reader.fileno(), len(payload))
        try:
            assert actual == payload
            sender.sendall(b"x")
            assert connection.recv(1) == b"x"
        finally:
            connection.detach()


@pytest.mark.parametrize(
    ("header", "payload", "message"),
    [
        ((0, 0), b"", "bounds differ"),
        ((0, 5), b"", "bounds differ"),
        ((4_097, 1), b"", "bounds differ"),
        ((0, 2), b"x", "size differs"),
        ((0, 1), b"xx", "size differs"),
    ],
)
def test_bootstrap_rejects_bad_bounds_and_partial_or_extra_bytes(
    monkeypatch, header, payload, message
):
    frame = channel.BOOTSTRAP_HEADER.pack(*header) + payload
    monkeypatch.setattr(
        channel, "sys", SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(frame)))
    )

    with pytest.raises(ValueError, match=message):
        channel.read_bootstrap(-1, 4)
