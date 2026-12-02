"""Exercise the shared process handoff without starting a venue client."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from simple_ai_trading import owned_worker_process as worker
from simple_ai_trading.owned_worker_channel import BOOTSTRAP_HEADER


@pytest.mark.parametrize("share", [b"socket share", b""])
def test_suspended_worker_receives_exact_bootstrap_and_releases_handles(
    monkeypatch, tmp_path, share
):
    connection, child = Mock(), MagicMock()
    child.share.return_value = share
    process = Mock(pid=41)
    process.poll.return_value = None
    job = Mock()
    launch = Mock(return_value=process)
    monkeypatch.setattr(worker.socket, "socketpair", lambda: (connection, child))
    monkeypatch.setattr(worker.subprocess, "Popen", launch)
    monkeypatch.setattr(
        worker.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False
    )
    monkeypatch.setattr(worker, "WindowsOwnedJob", lambda: job)
    monkeypatch.setattr(
        worker,
        "os",
        SimpleNamespace(
            name="nt",
            environ={"SYSTEMROOT": "windows-fixture", "PRIVATE_FIXTURE": "excluded"},
        ),
    )
    payload = b"model fixture"

    def resume(suspended):
        assert suspended is process
        assert launch.call_args.kwargs["stdin"].read() == (
            BOOTSTRAP_HEADER.pack(len(share), len(payload)) + share + payload
        )

    job.enroll_and_resume.side_effect = resume

    def command(fd):
        return ["fixed-interpreter", str(fd)]

    if share:
        handles = worker.start_owned_socket_worker(command, payload, cwd=tmp_path)
        assert handles == (connection, process, job)
        job.enroll_and_resume.assert_called_once_with(process)
        worker.close_owned_socket_worker(*handles)
    else:
        with pytest.raises(RuntimeError, match="socket bootstrap size"):
            worker.start_owned_socket_worker(command, payload, cwd=tmp_path)
        job.enroll_and_resume.assert_not_called()

    assert launch.call_args.args[0] == ["fixed-interpreter", "-1"]
    assert launch.call_args.kwargs["creationflags"] & worker.CREATE_SUSPENDED
    assert launch.call_args.kwargs["env"] == {
        "SYSTEMROOT": "windows-fixture",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    child.share.assert_called_once_with(process.pid)
    child.__exit__.assert_called_once()
    connection.close.assert_called_once()
    job.close.assert_called_once()
    process.wait.assert_called_once_with(timeout=2)


@pytest.mark.parametrize("group_state", ["gone", "different"])
def test_group_cleanup_reaps_only_the_original_child(monkeypatch, group_state):
    process = Mock(pid=42)
    gone = group_state == "gone"
    process.poll.side_effect = [None, 0 if gone else None]
    group = Mock(side_effect=ProcessLookupError if gone else None, return_value=43)
    signal_group = Mock()
    monkeypatch.setattr(
        worker, "os", SimpleNamespace(name="posix", getpgid=group, killpg=signal_group)
    )

    if gone:
        worker.close_owned_socket_worker(None, process, None)
        process.kill.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="process group differs"):
            worker.close_owned_socket_worker(None, process, None)
        process.kill.assert_called_once()

    group.assert_called_once_with(process.pid)
    signal_group.assert_not_called()
    process.wait.assert_called_once_with(timeout=2)


def test_empty_bootstrap_rejects_before_allocating_sockets(monkeypatch, tmp_path):
    pair = Mock(side_effect=AssertionError("invalid bootstrap allocated sockets"))
    monkeypatch.setattr(worker.socket, "socketpair", pair)

    with pytest.raises(ValueError, match="bootstrap payload"):
        worker.start_owned_socket_worker(Mock(), b"", cwd=tmp_path)

    pair.assert_not_called()
