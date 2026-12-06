from __future__ import annotations

import threading
import time

import pytest

from simple_ai_trading.progress_heartbeat import progress_heartbeat


def test_progress_heartbeat_emits_and_stops_deterministically() -> None:
    events: list[tuple[str, dict[str, object]]] = []
    three_events = threading.Event()

    def progress(phase: str, **details: object) -> None:
        events.append((phase, details))
        if len(events) >= 3:
            three_events.set()

    with progress_heartbeat(
        progress,
        phase="source-certificate",
        interval_seconds=0.01,
        details={"corpus": "training"},
    ):
        assert three_events.wait(timeout=1.0)

    count_at_exit = len(events)
    time.sleep(0.025)
    assert len(events) == count_at_exit
    assert len(events) >= 3
    assert [event[1]["heartbeat_count"] for event in events] == list(
        range(1, len(events) + 1)
    )
    assert all(event[0] == "source-certificate" for event in events)
    assert all(event[1]["corpus"] == "training" for event in events)
    assert all(event[1]["state"] == "running" for event in events)


def test_progress_heartbeat_surfaces_callback_failure() -> None:
    def broken_progress(_phase: str, **_details: object) -> None:
        raise OSError("status destination unavailable")

    with pytest.raises(RuntimeError, match="heartbeat callback failed"):
        with progress_heartbeat(
            broken_progress,
            phase="model-train",
            interval_seconds=0.005,
        ):
            time.sleep(0.02)


def test_progress_heartbeat_does_not_mask_body_failure() -> None:
    def broken_progress(_phase: str, **_details: object) -> None:
        raise OSError("status destination unavailable")

    with pytest.raises(ValueError, match="model failed"):
        with progress_heartbeat(
            broken_progress,
            phase="model-train",
            interval_seconds=0.005,
        ):
            time.sleep(0.012)
            raise ValueError("model failed")


@pytest.mark.parametrize("interval", [0.0, -1.0, float("inf"), float("nan")])
def test_progress_heartbeat_rejects_invalid_intervals(interval: float) -> None:
    with pytest.raises(ValueError, match="interval"):
        with progress_heartbeat(lambda *_args, **_kwargs: None, phase="x", interval_seconds=interval):
            pass


@pytest.mark.parametrize(
    "changes",
    [
        {"interval_seconds": "1"},
        {"interval_seconds": True},
        {"interval_seconds": 10**1000},
        {"interval_seconds": threading.TIMEOUT_MAX * 2},
        {"phase": True},
        {"details": [("key", "value")]},
        {"details": {1: "value"}},
    ],
)
def test_progress_heartbeat_admits_native_controls_before_thread_start(
    monkeypatch, changes
):
    from simple_ai_trading import progress_heartbeat as module

    monkeypatch.setattr(
        module.threading,
        "Thread",
        lambda *args, **kwargs: pytest.fail("invalid control reached thread start"),
    )
    options = {"phase": "synthetic", "interval_seconds": 1.0}
    with pytest.raises(ValueError):
        with module.progress_heartbeat(
            lambda *args, **kwargs: None, **(options | changes)
        ):
            pytest.fail("invalid controls entered protected body")


def test_progress_heartbeat_preserves_primary_error_with_bounded_teardown_note(
    monkeypatch,
):
    from simple_ai_trading import progress_heartbeat as module

    class Stalled:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def join(self, timeout):
            assert timeout == 5.0

        def is_alive(self):
            return True

    monkeypatch.setattr(module.threading, "Thread", Stalled)
    primary = ValueError("primary synthetic failure")
    with pytest.raises(ValueError) as raised:
        with module.progress_heartbeat(lambda *args, **kwargs: None, phase="synthetic"):
            raise primary
    assert raised.value is primary
    assert any("did not stop" in note for note in primary.__notes__)
    with pytest.raises(RuntimeError, match="did not stop"):
        with module.progress_heartbeat(lambda *args, **kwargs: None, phase="synthetic"):
            pass


def test_progress_heartbeat_retains_primary_with_callback_failure_note():
    from simple_ai_trading import progress_heartbeat as module

    caught = threading.Event()

    def broken(*args, **kwargs):
        caught.set()
        raise OSError("synthetic status unavailable")

    primary = ValueError("synthetic primary")
    with pytest.raises(ValueError) as raised:
        with module.progress_heartbeat(
            broken, phase="synthetic", interval_seconds=0.001
        ):
            assert caught.wait(timeout=1.0)
            raise primary
    assert raised.value is primary
    assert any(
        "heartbeat callback failed" in note and "OSError" in note
        for note in primary.__notes__
    )


def test_atomic_progress_writer_validates_and_publishes_exact_local_sequence(tmp_path):
    import json
    from simple_ai_trading import progress_heartbeat as module

    path = tmp_path / "progress.json"
    lines = []
    clock = iter([10.0, 11.25, 12.0, 13.0])
    writer = module.AtomicProgressWriter(
        path,
        schema_version="synthetic-progress-v1",
        research_round=72,
        wall_clock=lambda: "2026-12-06T00:00:00+00:00",
        monotonic=lambda: next(clock),
        emit=lines.append,
    )
    writer("first", rows=3)
    before = path.read_bytes()
    assert writer.sequence == 1
    assert json.loads(lines[0]) == json.loads(before)
    assert json.loads(before)["total_elapsed_seconds"] == 1.25
    with pytest.raises(ValueError):
        writer("invalid", value=float("nan"))
    assert writer.sequence == 1 and path.read_bytes() == before
    writer("second")
    assert writer.sequence == 2


@pytest.mark.parametrize(
    "controls",
    [
        {"schema_version": True},
        {"research_round": True},
        {"research_round": 0},
        {"emit": None},
        {"monotonic": lambda: float("inf")},
    ],
)
def test_atomic_progress_writer_rejects_invalid_controls(tmp_path, controls):
    from simple_ai_trading import progress_heartbeat as module

    options = {"schema_version": "synthetic-v1", "research_round": 72}
    with pytest.raises(ValueError):
        module.AtomicProgressWriter(tmp_path / "progress.json", **(options | controls))


@pytest.mark.parametrize(
    "wall", [True, "invalid", "2026-12-06T00:00:00", "2026-12-06T00:00:00+01:00"]
)
def test_atomic_progress_writer_rejects_invalid_utc_before_write(tmp_path, wall):
    from simple_ai_trading import progress_heartbeat as module

    path = tmp_path / "progress.json"
    writer = module.AtomicProgressWriter(
        path, schema_version="synthetic-v1", research_round=72, wall_clock=lambda: wall
    )
    with pytest.raises(ValueError, match="UTC clock"):
        writer("event")
    with pytest.raises(ValueError, match="event"):
        writer(True)
    assert writer.sequence == 0 and not path.exists()


def test_atomic_progress_writer_rejects_backwards_clock_and_preserves_failed_write(
    tmp_path,
):
    from simple_ai_trading import progress_heartbeat as module

    path = tmp_path / "progress.json"
    clock = iter([2.0, 1.0])
    writer = module.AtomicProgressWriter(
        path,
        schema_version="synthetic-v1",
        research_round=72,
        monotonic=lambda: next(clock),
    )
    with pytest.raises(ValueError, match="elapsed"):
        writer("event")
    assert not path.exists() and writer.sequence == 0

    def fail(*args, **kwargs):
        raise OSError("synthetic write")

    writer = module.AtomicProgressWriter(
        path, schema_version="synthetic-v1", research_round=72, writer=fail
    )
    with pytest.raises(OSError, match="synthetic write"):
        writer("event")
    assert not path.exists() and writer.sequence == 0


def test_atomic_progress_writer_default_emission_matches_persisted_event(
    tmp_path, capsys
):
    import json
    from simple_ai_trading import progress_heartbeat as module

    path = tmp_path / "progress.json"
    writer = module.AtomicProgressWriter(
        path, schema_version="synthetic-v1", research_round=72
    )
    writer("event")
    assert json.loads(capsys.readouterr().err) == json.loads(
        path.read_text(encoding="utf-8")
    )


def test_atomic_progress_writer_emission_failure_keeps_published_sequence(tmp_path):
    from simple_ai_trading import progress_heartbeat as module

    path = tmp_path / "progress.json"

    def fail(_text):
        raise OSError("synthetic stderr failure")

    writer = module.AtomicProgressWriter(
        path, schema_version="synthetic-v1", research_round=72, emit=fail
    )
    with pytest.raises(OSError, match="synthetic stderr failure"):
        writer("event")
    assert writer.sequence == 1 and path.is_file()
