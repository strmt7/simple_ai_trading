from __future__ import annotations

import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from simple_ai_trading import foundation_forecast, foundation_worker
from simple_ai_trading.foundation_worker_client import (
    FoundationWorkerError,
    FoundationWorkerSupervisor,
)
from simple_ai_trading import foundation_worker_client as worker_client


def test_supervisor_binds_foundation_startup_to_its_controller() -> None:
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
    )

    args = supervisor._command()

    assert args[args.index("--controller-pid") + 1] == str(os.getpid())


def test_foundation_worker_checks_ownership_before_loading_the_model(
    monkeypatch, capsys
) -> None:
    def reject(expected_parent):
        assert expected_parent == 101
        raise RuntimeError("synthetic controller exited")

    monkeypatch.setattr(foundation_worker, "bind_linux_worker_parent", reject)
    monkeypatch.setattr(
        foundation_forecast.KronosForecastEngine,
        "load",
        lambda **_kwargs: pytest.fail("model loaded after its controller exited"),
    )

    status = foundation_worker.worker_main(
        ["--model-size", "small", "--backend", "cpu", "--controller-pid", "101"]
    )

    assert status == 2
    assert json.loads(capsys.readouterr().out)["type"] == "startup_error"


def test_foundation_worker_limits_input_before_reading_the_whole_line(
    monkeypatch, capsys
) -> None:
    class Input(io.StringIO):
        def __iter__(self):
            pytest.fail("worker attempted to iterate unbounded input lines")

        def readline(self, size=-1):
            assert size == 17
            return super().readline(size)

    monkeypatch.setattr(foundation_worker, "MAX_REQUEST_BYTES", 16)
    monkeypatch.setattr(
        foundation_worker,
        "sys",
        SimpleNamespace(stdin=Input(" " * 24), stderr=sys.stderr),
    )
    monkeypatch.setattr(
        foundation_forecast.KronosForecastEngine,
        "load",
        lambda **_kwargs: SimpleNamespace(report=SimpleNamespace(asdict=dict)),
    )

    status = foundation_worker.worker_main(
        ["--model-size", "small", "--backend", "cpu"]
    )

    assert status == 2
    ready, denied = map(json.loads, capsys.readouterr().out.splitlines())
    assert ready["type"] == "ready"
    assert denied == {"type": "error", "message": "worker request exceeded byte limit"}


class _HungLauncher:
    pid = 101
    stdout = None
    stderr = None

    def __init__(self) -> None:
        self.stdin = io.StringIO()
        self.wait_calls = 0
        self.terminated = False
        self.killed = False

    def poll(self) -> None:
        return None

    def wait(self, timeout: float) -> int:
        assert timeout == 3.0
        self.wait_calls += 1
        if self.wait_calls == 1:
            raise subprocess.TimeoutExpired("foundation-worker", timeout)
        return 0

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def test_start_reaps_launcher_when_required_process_pipe_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
    )
    process = _HungLauncher()
    # This fixture exercises pipe cleanup, not a real Windows process handle.
    monkeypatch.setattr(
        "simple_ai_trading.foundation_worker_client.WindowsOwnedJob", _FakeJob
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: process)

    with pytest.raises(
        FoundationWorkerError, match="process pipes are unavailable"
    ) as error:
        supervisor.start()

    assert error.value.restartable is False
    assert process.stdin.closed is True
    assert process.wait_calls == 2
    assert process.terminated is True
    assert process.killed is False
    assert supervisor.process is None
    assert supervisor.pid is None


def test_stop_never_signals_an_unverified_runtime_pid_when_launcher_hangs(
    monkeypatch,
) -> None:
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
    )
    process = _HungLauncher()
    supervisor.process = process  # type: ignore[assignment]
    supervisor._runtime_pid = 202
    terminated_runtime_pids: list[int | None] = []
    monkeypatch.setattr(
        "os.kill", lambda pid, _signal: terminated_runtime_pids.append(pid)
    )

    supervisor.stop()

    assert terminated_runtime_pids == []
    assert process.terminated is True
    assert process.killed is False
    assert process.stdin.closed is True
    assert supervisor.process is None
    assert supervisor.pid is None


class _FakeJob:
    def __init__(self):
        self.closed = False

    def enroll_and_resume(self, process):
        pass

    def contains_pid(self, pid):
        return pid == 202

    def close(self):
        self.closed = True


def test_unsupported_windows_containment_prevents_process_launch(monkeypatch):
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
    )
    calls = []

    def unsupported():
        raise OSError("unsupported job")

    monkeypatch.setattr(
        worker_client, "os", SimpleNamespace(name="nt", getpid=os.getpid)
    )
    monkeypatch.setattr(worker_client, "WindowsOwnedJob", unsupported)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(OSError, match="unsupported job"):
        supervisor.start()
    assert calls == [] and supervisor.process is None and supervisor._job is None


def test_assignment_failure_reaps_suspended_owned_process(monkeypatch):
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
    )
    process = _HungLauncher()
    job = _FakeJob()

    def reject(_process):
        raise OSError("job assignment failed")

    monkeypatch.setattr(
        worker_client, "os", SimpleNamespace(name="nt", getpid=os.getpid)
    )
    monkeypatch.setattr(job, "enroll_and_resume", reject)
    monkeypatch.setattr(worker_client, "WindowsOwnedJob", lambda: job)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    with pytest.raises(OSError, match="job assignment failed"):
        supervisor.start()
    assert job.closed and process.terminated
    assert supervisor.process is None and supervisor._job is None


@pytest.mark.parametrize("pid", [True, "202", None])
def test_invalid_ready_runtime_id_cleans_up_job(monkeypatch, pid):
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
    )
    process = _HungLauncher()
    process.stdout, process.stderr = io.StringIO(), io.StringIO()
    job = _FakeJob()
    monkeypatch.setattr(
        worker_client, "os", SimpleNamespace(name="nt", getpid=os.getpid)
    )
    monkeypatch.setattr(worker_client, "WindowsOwnedJob", lambda: job)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(
        supervisor,
        "_message",
        lambda *args, **kwargs: {"type": "ready", "report": {}, "worker_pid": pid},
    )
    with pytest.raises(FoundationWorkerError, match="runtime PID"):
        supervisor.start()
    assert job.closed and process.terminated
    assert supervisor.process is None and supervisor._job is None


def test_non_windows_requires_original_child_identity_without_pid_signals(monkeypatch):
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
    )
    process = _HungLauncher()
    process.stdout, process.stderr = io.StringIO(), io.StringIO()
    monkeypatch.setattr(
        worker_client, "os", SimpleNamespace(name="posix", getpid=os.getpid)
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(
        supervisor,
        "_message",
        lambda *args, **kwargs: {"type": "ready", "report": {}, "worker_pid": 101},
    )
    assert supervisor.start() == {}
    supervisor.stop()
    assert process.terminated and supervisor._job is None


_REQUEST_CHILD = """
import json
import os
import sys
import time

mode = sys.argv[1]
if mode == "closed_input":
    os.close(sys.stdin.fileno())
print(json.dumps({"type": "ready", "worker_pid": os.getpid(), "report": {}}), flush=True)
if mode in ("write", "closed_input"):
    time.sleep(4)
    raise SystemExit
if mode == "shared_deadline":
    time.sleep(0.7)
request = json.loads(sys.stdin.readline())
if mode == "response":
    time.sleep(4)
    raise SystemExit
if mode == "shared_deadline":
    time.sleep(0.7)
result = {
    "type": "result", "id": request["id"], "worker_pid": os.getpid(),
    "predicted_closes": [[100.0]], "seconds": 0.1,
}
if mode == "override":
    result.update(json.loads(sys.argv[2]))
print(json.dumps(result), flush=True)
sys.stdin.read()
"""


def _predict_one(supervisor):
    return supervisor.predict(
        [object()],
        prediction_length=1,
        temperature=0.6,
        top_k=0,
        top_p=0.9,
        sample_count=1,
        seed=1,
    )


@pytest.mark.parametrize(
    "mode", ["normal", "write", "response", "shared_deadline", "closed_input"]
)
def test_owned_request_deadline_covers_upload_and_response(monkeypatch, mode):
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
        request_timeout_seconds=1,
    )
    executable = sys._base_executable if mode == "closed_input" else sys.executable
    monkeypatch.setattr(
        supervisor,
        "_command",
        lambda: [executable, "-u", "-c", _REQUEST_CHILD, mode],
    )
    monkeypatch.setattr(
        supervisor, "_context_payload", lambda _: {"values": "x" * 800_000}
    )
    with supervisor:
        process = supervisor.process
        assert process is not None
        started = time.monotonic()

        if mode == "normal":
            result = _predict_one(supervisor)
            assert result.predicted_closes == ((100.0,),)
            assert result.worker_pid == supervisor.pid
        else:
            message = (
                "request pipe failed" if mode == "closed_input" else "request timed out"
            )
            with pytest.raises(FoundationWorkerError, match=message) as error:
                _predict_one(supervisor)
            assert error.value.restartable
            assert supervisor.pid is None
            assert process.poll() is not None
            with pytest.raises(FoundationWorkerError, match="not running"):
                _predict_one(supervisor)
        assert time.monotonic() - started < 3


@pytest.mark.parametrize(
    ("overrides", "diagnostic", "restartable"),
    [
        ({"id": 2}, "protocol mismatch", False),
        ({"id": "1"}, "protocol mismatch", False),
        ({"type": "other"}, "protocol mismatch", False),
        ({"worker_pid": 0}, "PID changed", False),
        ({"predicted_closes": []}, "wrong prediction count", False),
        ({"predicted_closes": [100.0]}, "wrong prediction horizon", False),
        ({"predicted_closes": [[float("nan")]]}, "invalid numeric data", False),
        ({"predicted_closes": [[True]]}, "invalid numeric data", False),
        ({"seconds": -1}, "invalid numeric data", False),
        ({"type": "error", "id": 2}, "protocol mismatch", False),
        ({"type": "error", "message": "synthetic fault"}, "synthetic fault", True),
    ],
)
def test_invalid_response_reaps_the_worker_before_releasing_request_lock(
    monkeypatch, overrides, diagnostic, restartable
):
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
    )
    monkeypatch.setattr(
        supervisor,
        "_command",
        lambda: [
            sys.executable,
            "-u",
            "-c",
            _REQUEST_CHILD,
            "override",
            json.dumps(overrides),
        ],
    )
    monkeypatch.setattr(supervisor, "_context_payload", lambda _: {})
    original_stop = supervisor._stop
    aborted_under_lock = []

    def stop(*, abort=False):
        if abort:
            aborted_under_lock.append(supervisor._exchange.locked())
        original_stop(abort=abort)

    monkeypatch.setattr(supervisor, "_stop", stop)
    with supervisor:
        process = supervisor.process
        assert process is not None
        with pytest.raises(FoundationWorkerError, match=diagnostic) as error:
            _predict_one(supervisor)
        assert error.value.restartable is restartable
        assert aborted_under_lock == [True]
        assert process.poll() is not None
        assert supervisor.process is None
        assert supervisor.pid is None
        with pytest.raises(FoundationWorkerError, match="not running"):
            _predict_one(supervisor)


@pytest.mark.parametrize("lines", ["x" * 17 + "\n", "é" * 9 + "\n", "{}\n" * 3])
def test_worker_response_buffer_rejects_oversized_lines_and_unsolicited_backlog(
    monkeypatch, lines
):
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
    )
    monkeypatch.setattr(worker_client, "MAX_REQUEST_BYTES", 16)
    responses = queue.Queue(maxsize=2)
    overrun = threading.Event()
    supervisor._pump_stdout(io.StringIO(lines), responses, overrun)
    assert overrun.is_set()
    assert responses.qsize() <= 2
    supervisor._stdout = responses
    supervisor._stdout_overrun = overrun
    with pytest.raises(
        FoundationWorkerError, match="exceeded its response buffer"
    ) as error:
        supervisor._message(0)
    assert not error.value.restartable


def test_worker_rejects_oversized_request_before_sending(monkeypatch):
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
    )
    monkeypatch.setattr(
        supervisor,
        "_command",
        lambda: [sys.executable, "-u", "-c", _REQUEST_CHILD, "normal"],
    )
    with supervisor:
        monkeypatch.setattr(worker_client, "MAX_REQUEST_BYTES", 512)
        monkeypatch.setattr(
            supervisor, "_context_payload", lambda _: {"values": "x" * 1_024}
        )
        with pytest.raises(
            FoundationWorkerError, match="exceeded its byte limit"
        ) as error:
            _predict_one(supervisor)
        assert not error.value.restartable
        assert supervisor.process is not None
        monkeypatch.setattr(supervisor, "_context_payload", lambda _: {})
        assert _predict_one(supervisor).predicted_closes == ((100.0,),)


def test_worker_rejects_an_overlapping_exchange():
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
    )
    with supervisor._exchange:
        with pytest.raises(
            FoundationWorkerError, match="already has a pending request"
        ):
            _predict_one(supervisor)
    assert supervisor._request_id == 0


def test_worker_discards_a_response_dequeued_at_the_deadline(monkeypatch):
    supervisor = FoundationWorkerSupervisor(
        model_size="small",
        backend="cpu",
        source_cache_root=None,
        require_accelerator=False,
        request_timeout_seconds=1,
    )
    monkeypatch.setattr(
        supervisor,
        "_command",
        lambda: [sys.executable, "-u", "-c", _REQUEST_CHILD, "normal"],
    )
    monkeypatch.setattr(supervisor, "_context_payload", lambda _: {})
    with supervisor:
        read = supervisor._message
        now = [100.0]
        monkeypatch.setattr(
            worker_client, "time", SimpleNamespace(monotonic=lambda: now[0])
        )

        def delayed(timeout):
            result = read(timeout)
            now[0] += 1
            return result

        monkeypatch.setattr(supervisor, "_message", delayed)
        with pytest.raises(FoundationWorkerError, match="request timed out"):
            _predict_one(supervisor)
        assert supervisor.process is None


@pytest.mark.parametrize("timeout", [float("inf"), float("nan")])
def test_unbounded_worker_timeouts_reject_before_start(timeout):
    with pytest.raises(ValueError, match="timeouts must be finite"):
        FoundationWorkerSupervisor(
            model_size="small",
            backend="cpu",
            source_cache_root=None,
            require_accelerator=False,
            request_timeout_seconds=timeout,
        )
