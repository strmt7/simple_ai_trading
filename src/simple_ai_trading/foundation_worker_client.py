"""Supervisor for the process-isolated foundation-model worker."""

from __future__ import annotations

from contextlib import suppress
import json
import math
import os
import queue
import subprocess  # nosec B404 - fixed interpreter/module invocation, no shell
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .foundation_worker import MAX_REQUEST_BYTES
from .windows_owned_job import CREATE_SUSPENDED, WindowsOwnedJob


_STDERR_LINE_LIMIT = 4_096


def _finite_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("response value must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("response value must be finite")
    return number


@dataclass(frozen=True)
class WorkerPrediction:
    predicted_closes: tuple[tuple[float, ...], ...]
    worker_seconds: float
    worker_pid: int


class FoundationWorkerError(RuntimeError):
    def __init__(self, message: str, *, restartable: bool) -> None:
        super().__init__(message)
        self.restartable = bool(restartable)


class FoundationWorkerSupervisor:
    """Own one worker process and enforce bounded request deadlines."""

    def __init__(
        self,
        *,
        model_size: str,
        backend: str,
        source_cache_root: str | Path | None,
        require_accelerator: bool,
        startup_timeout_seconds: float = 120.0,
        request_timeout_seconds: float = 60.0,
    ) -> None:
        self.model_size = str(model_size)
        self.backend = str(backend)
        self.source_cache_root = (
            str(Path(source_cache_root).resolve())
            if source_cache_root is not None
            else None
        )
        self.require_accelerator = bool(require_accelerator)
        startup_timeout = float(startup_timeout_seconds)
        request_timeout = float(request_timeout_seconds)
        if not math.isfinite(startup_timeout) or not math.isfinite(request_timeout):
            raise ValueError("foundation worker timeouts must be finite")
        self.startup_timeout_seconds = max(1.0, startup_timeout)
        self.request_timeout_seconds = max(1.0, request_timeout)
        self.process: subprocess.Popen[str] | None = None
        self._job: WindowsOwnedJob | None = None
        self._runtime_pid: int | None = None
        self.report: dict[str, object] | None = None
        self._stdout: queue.Queue[str | None] = queue.Queue(maxsize=2)
        self._stdout_overrun = threading.Event()
        self._stderr: deque[str] = deque(maxlen=100)
        self._request_id = 0
        self._exchange = threading.Lock()
        self._sender: threading.Thread | None = None

    @property
    def pid(self) -> int | None:
        if self._runtime_pid is not None:
            return self._runtime_pid
        return self.process.pid if self.process is not None else None

    @property
    def launcher_pid(self) -> int | None:
        return self.process.pid if self.process is not None else None

    @property
    def stderr_tail(self) -> tuple[str, ...]:
        return tuple(self._stderr.copy())

    @staticmethod
    def _pump_stdout(
        stream: Any, target: queue.Queue[str | None], overrun: threading.Event
    ) -> None:
        try:
            for line in iter(lambda: stream.readline(MAX_REQUEST_BYTES + 1), ""):
                if len(line.encode("utf-8")) > MAX_REQUEST_BYTES:
                    overrun.set()
                    break
                target.put_nowait(line)
        except queue.Full:
            overrun.set()
        except (OSError, ValueError):
            pass
        finally:
            with suppress(queue.Full):
                target.put_nowait(None)

    @staticmethod
    def _pump_stderr(stream: Any, target: deque[str]) -> None:
        try:
            for line in iter(lambda: stream.readline(_STDERR_LINE_LIMIT), ""):
                target.append(line.rstrip())
        except (OSError, ValueError):
            pass

    def _command(self) -> list[str]:
        command = [
            sys.executable,
            "-u",
            "-m",
            "simple_ai_trading.foundation_worker",
            "--model-size",
            self.model_size,
            "--backend",
            self.backend,
            "--controller-pid",
            str(os.getpid()),
        ]
        if self.source_cache_root:
            command.extend(("--source-cache", self.source_cache_root))
        if self.require_accelerator:
            command.append("--require-accelerator")
        return command

    def start(self) -> dict[str, object]:
        self.stop()
        try:
            return self._start_owned_worker()
        except BaseException:
            # __exit__ is not invoked when __enter__/startup fails.
            self.stop()
            raise

    def _start_owned_worker(self) -> dict[str, object]:
        self._stdout = queue.Queue(maxsize=2)
        self._stdout_overrun = threading.Event()
        self._stderr = deque(maxlen=100)
        creation_flags = 0
        if os.name == "nt":
            self._job = WindowsOwnedJob()
            creation_flags = (
                int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) | CREATE_SUSPENDED
            )
        self.process = subprocess.Popen(  # nosec B603
            self._command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creation_flags,
        )
        process = self.process
        if self._job is not None:
            self._job.enroll_and_resume(process)
        stdin = process.stdin
        stdout = process.stdout
        stderr = process.stderr
        if stdin is None or stdout is None or stderr is None:
            self.stop()
            raise FoundationWorkerError(
                "foundation worker process pipes are unavailable",
                restartable=False,
            )
        threading.Thread(
            target=self._pump_stdout,
            args=(stdout, self._stdout, self._stdout_overrun),
            daemon=True,
            name="foundation-worker-stdout",
        ).start()
        threading.Thread(
            target=self._pump_stderr,
            args=(stderr, self._stderr),
            daemon=True,
            name="foundation-worker-stderr",
        ).start()
        message = self._message(self.startup_timeout_seconds, startup=True)
        if message.get("type") != "ready" or not isinstance(
            message.get("report"), dict
        ):
            self.stop()
            raise FoundationWorkerError(
                f"foundation worker did not become ready: {message}",
                restartable=False,
            )
        runtime_pid = message.get("worker_pid")
        if type(runtime_pid) is not int or runtime_pid <= 0:
            self.stop()
            raise FoundationWorkerError(
                "foundation worker omitted its runtime PID",
                restartable=False,
            )
        owned_runtime = (
            self._job.contains_pid(runtime_pid)
            if self._job is not None
            else runtime_pid == process.pid
        )
        if not owned_runtime:
            raise FoundationWorkerError(
                "foundation worker runtime is outside its owned process boundary",
                restartable=False,
            )
        self._runtime_pid = runtime_pid
        self.report = dict(message["report"])
        return self.report

    def _message(
        self, timeout_seconds: float, *, startup: bool = False
    ) -> dict[str, Any]:
        try:
            line = self._stdout.get(timeout=max(0.0, float(timeout_seconds)))
        except queue.Empty as exc:
            tail = " | ".join(self.stderr_tail[-3:])
            raise FoundationWorkerError(
                f"foundation worker {'startup' if startup else 'request'} timed out"
                + (f": {tail}" if tail else ""),
                restartable=not startup,
            ) from exc
        if self._stdout_overrun.is_set():
            raise FoundationWorkerError(
                "foundation worker exceeded its response buffer",
                restartable=False,
            )
        if line is None:
            code = self.process.poll() if self.process is not None else None
            tail = " | ".join(self.stderr_tail[-3:])
            raise FoundationWorkerError(
                f"foundation worker exited with code {code}"
                + (f": {tail}" if tail else ""),
                restartable=not startup,
            )
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise FoundationWorkerError(
                f"foundation worker emitted invalid JSON: {line[:200]!r}",
                restartable=False,
            ) from exc
        if not isinstance(payload, dict):
            raise FoundationWorkerError(
                "foundation worker response was not an object",
                restartable=False,
            )
        return payload

    def predict(
        self,
        contexts: Sequence[Any],
        *,
        prediction_length: int,
        temperature: float,
        top_k: int,
        top_p: float,
        sample_count: int,
        seed: int,
    ) -> WorkerPrediction:
        horizon = int(prediction_length)
        request: dict[str, object] = {
            "type": "predict",
            "prediction_length": horizon,
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "sample_count": int(sample_count),
            "seed": int(seed),
        }
        if not self._exchange.acquire(blocking=False):
            raise FoundationWorkerError(
                "foundation worker already has a pending request", restartable=False
            )
        try:
            process = self.process
            stream = process.stdin if process is not None else None
            if process is None or stream is None or process.poll() is not None:
                raise FoundationWorkerError(
                    "foundation worker is not running", restartable=True
                )
            self._request_id += 1
            request_id = self._request_id
            request["id"] = request_id
            request["contexts"] = [
                self._context_payload(context) for context in contexts
            ]
            # ensure_ascii is enabled by default, so the character and byte counts
            # agree with the worker's bound after text newline normalization.
            packet = json.dumps(request, separators=(",", ":"), allow_nan=False) + "\n"
            if len(packet) > MAX_REQUEST_BYTES:
                raise FoundationWorkerError(
                    "foundation worker request exceeded its byte limit",
                    restartable=False,
                )
            deadline = time.monotonic() + self.request_timeout_seconds
            errors: list[OSError | ValueError] = []

            def send() -> None:
                try:
                    stream.write(packet)
                    stream.flush()
                except (OSError, ValueError) as exc:
                    errors.append(exc)

            sender = threading.Thread(
                target=send, daemon=True, name="foundation-worker-request"
            )
            try:
                sender.start()
                self._sender = sender
                sender.join(timeout=max(0.0, deadline - time.monotonic()))
                if sender.is_alive():
                    raise FoundationWorkerError(
                        "foundation worker request timed out while sending",
                        restartable=True,
                    )
                if errors:
                    raise FoundationWorkerError(
                        "foundation worker request pipe failed",
                        restartable=True,
                    ) from errors[0]
                message = self._message(deadline - time.monotonic())
                prediction = self._decode_prediction(
                    message,
                    request_id=request_id,
                    context_count=len(contexts),
                    horizon=horizon,
                )
                if time.monotonic() >= deadline:
                    raise FoundationWorkerError(
                        "foundation worker request timed out", restartable=True
                    )
                return prediction
            except BaseException:
                self._stop(abort=True)
                raise
            finally:
                self._sender = None
        finally:
            self._exchange.release()

    @staticmethod
    def _context_payload(context: Any) -> dict[str, object]:
        frame = context.frame
        history_ms = (
            context.history_timestamps.astype("int64").to_numpy(dtype="int64")
            // 1_000_000
        )
        future_ms = (
            context.future_timestamps.astype("int64").to_numpy(dtype="int64")
            // 1_000_000
        )
        return {
            "columns": [str(column) for column in frame.columns],
            "values": frame.to_numpy(dtype="float32").tolist(),
            "history_ms": [int(value) for value in history_ms],
            "future_ms": [int(value) for value in future_ms],
        }

    def _decode_prediction(
        self,
        message: dict[str, Any],
        *,
        request_id: int,
        context_count: int,
        horizon: int,
    ) -> WorkerPrediction:
        kind = message.get("type")
        response_id = message.get("id")
        if (
            type(response_id) is not int
            or response_id != request_id
            or kind not in ("result", "error")
        ):
            raise FoundationWorkerError(
                "foundation worker protocol mismatch", restartable=False
            )
        if kind == "error":
            raise FoundationWorkerError(
                f"foundation worker inference failed with "
                f"{message.get('exception_type', 'Error')}: {message.get('message', '')}",
                restartable=True,
            )
        response_pid = message.get("worker_pid")
        if type(response_pid) is not int or response_pid != self._runtime_pid:
            raise FoundationWorkerError(
                "foundation worker runtime PID changed within a session",
                restartable=False,
            )
        raw_predictions = message.get("predicted_closes")
        if (
            not isinstance(raw_predictions, list)
            or len(raw_predictions) != context_count
        ):
            raise FoundationWorkerError(
                "foundation worker returned the wrong prediction count",
                restartable=False,
            )
        if any(
            not isinstance(values, list) or len(values) != horizon
            for values in raw_predictions
        ):
            raise FoundationWorkerError(
                "foundation worker returned the wrong prediction horizon",
                restartable=False,
            )
        try:
            predictions = tuple(
                tuple(_finite_number(value) for value in values)
                for values in raw_predictions
            )
            worker_seconds = _finite_number(message.get("seconds"))
            if worker_seconds < 0:
                raise ValueError("response duration must be nonnegative")
        except (OverflowError, ValueError) as exc:
            raise FoundationWorkerError(
                "foundation worker returned invalid numeric data", restartable=False
            ) from exc
        return WorkerPrediction(
            predicted_closes=predictions,
            worker_seconds=worker_seconds,
            worker_pid=response_pid,
        )

    def stop(self) -> None:
        self._stop()

    def _stop(self, *, abort: bool = False) -> None:
        if self._job is not None:
            # Kill only kernel-associated owned processes, never a reported PID.
            self._job.close()
            self._job = None
        process = self.process
        self.process = None
        self._runtime_pid = None
        self.report = None
        if process is None:
            return
        sender = self._sender
        abort = abort or (sender is not None and sender.is_alive())
        if abort:
            # Closing a buffered stream before killing the child can block on
            # the same lock as the sender that is waiting for pipe space.
            if process.poll() is None:
                with suppress(OSError):
                    process.kill()
        elif process.stdin is not None:
            with suppress(OSError):
                process.stdin.close()
        if process.poll() is None:
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    process.terminate()
                    process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        process.kill()
                        process.wait(timeout=3.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                except OSError:
                    pass
            except OSError:
                pass
        if sender is not None:
            sender.join(timeout=3.0)
        if (
            abort
            and process.stdin is not None
            and (sender is None or not sender.is_alive())
        ):
            with suppress(OSError):
                process.stdin.close()
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def __enter__(self) -> "FoundationWorkerSupervisor":
        self.start()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.stop()


__all__ = [
    "FoundationWorkerError",
    "FoundationWorkerSupervisor",
    "WorkerPrediction",
]
