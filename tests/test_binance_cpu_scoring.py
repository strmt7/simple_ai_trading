"""Exercise the normal CPU scoring route with a local synthetic venue."""

from collections import deque
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
from threading import Event, Thread
from unittest.mock import MagicMock, Mock

import pytest

from simple_ai_trading import binance_cpu_scoring as scoring, cli
from simple_ai_trading.autonomous import Decision, STATE_STOPPING, run_loop
from simple_ai_trading.features import ModelRow
from simple_ai_trading.model import TrainedModel, serialize_model
from simple_ai_trading.positions import PositionsStore, bot_client_order_id
from simple_ai_trading.reconciliation import ReconciliationReport
import test_autonomous as fixture


def _model():
    return TrainedModel(
        weights=[0.6, -0.3],
        bias=0.1,
        feature_dim=2,
        epochs=1,
        feature_means=[0.0, 0.0],
        feature_stds=[1.0, 1.0],
    )


def test_cpu_scores_reuse_the_worker_and_reap_it_on_scope_exit(monkeypatch):
    model = _model()
    snapshot_paths = []
    make_snapshot = scoring.TemporaryDirectory

    def retain_snapshot(**options):
        snapshot = make_snapshot(**options)
        snapshot_paths.append(Path(snapshot.name))
        return snapshot

    monkeypatch.setattr(scoring, "TemporaryDirectory", retain_snapshot)
    with scoring.cpu_scoring_session(lambda: False):
        session = scoring._active_session.get()
        for features in ((0.2, 0.3), (0.4, -0.2)):
            assert scoring.score_autonomous_model(
                model, features
            ) == model.predict_proba(features)
            assert session._sequence in {1, 2}
            if session._sequence == 1:
                process = session._resources[1]
                assert len(snapshot_paths) == 1 and not snapshot_paths[0].exists()
            else:
                assert session._resources[1] is process
    assert process.poll() is not None
    assert session._resources is None and session._snapshot is None
    assert scoring.score_autonomous_model(model, (0.4, -0.2)) == model.predict_proba(
        (0.4, -0.2)
    )


@pytest.mark.parametrize(
    "mode", ["ok", "wrong-sequence", "wrong-digest", "changed-model"]
)
def test_worker_binds_bootstrap_and_request_before_scoring(tmp_path, monkeypatch, mode):
    model = _model()
    source = tmp_path / "model.json"
    serialize_model(model, source)
    digest = scoring._model_digest(source)
    config = scoring._encode(
        {"path": str(source), "sha256": "0" * 64 if mode == "wrong-digest" else digest}
    )
    channel = MagicMock()
    monkeypatch.setattr(scoring, "read_bootstrap", lambda _fd, _cap: (channel, config))
    if mode == "changed-model":
        monkeypatch.setattr(
            scoring, "_model_digest", Mock(side_effect=[digest, "0" * 64])
        )
    request = scoring._packet(
        {"sequence": 2 if mode == "wrong-sequence" else 1, "features": [0.2, 0.3]}
    )
    frames = deque([request[:4], request[4:], b""])
    monkeypatch.setattr(
        scoring, "receive_exact", lambda _socket, _size: frames.popleft()
    )
    if mode == "ok":
        scoring._worker(-1)
        assert [call.args[0] for call in channel.sendall.call_args_list] == [
            sha256(config).digest(),
            scoring._packet(
                {"sequence": 1, "probability": model.predict_proba((0.2, 0.3))}
            ),
        ]
    else:
        with pytest.raises(ValueError, match="model|request"):
            scoring._worker(-1)


@pytest.mark.parametrize(
    "reply",
    [
        {"sequence": 2, "probability": 0.5},
        {"sequence": 1, "probability": True},
        {"sequence": 1, "probability": 2.0},
    ],
)
def test_response_mismatch_closes_the_worker(monkeypatch, reply):
    session = scoring._ScoreSession(lambda: False)
    frame = scoring._packet(reply)
    reads = deque([frame[:4], frame[4:]])
    monkeypatch.setattr(session, "_connect", Mock())
    monkeypatch.setattr(session, "_send", Mock())
    monkeypatch.setattr(session, "_read", lambda *_args: reads.popleft())
    closed = Mock()
    monkeypatch.setattr(session, "close", closed)

    with pytest.raises(ValueError, match="invalid response"):
        session.score(_model(), (0.2, 0.3))
    closed.assert_called_once()


def test_frame_size_and_wait_deadline_are_bounded():
    with pytest.raises(ValueError, match="byte limit"):
        scoring._packet("x" * (scoring._FRAME_BYTES + 1))
    with pytest.raises(ValueError, match="length is invalid"):
        scoring._length(scoring._FRAME.pack(0))
    session = scoring._ScoreSession(lambda: False)
    with pytest.raises(TimeoutError, match="deadline expired"):
        session._wait(Mock(), 0)


def test_score_channel_handles_partial_messages_and_closed_peers(monkeypatch):
    session = scoring._ScoreSession(lambda: False)
    monkeypatch.setattr(session, "_wait", Mock())
    channel = Mock()
    channel.recv.side_effect = [BlockingIOError(), b"a", b"b", b""]
    channel.send.side_effect = [BlockingIOError(), 1, 1, 0]
    assert session._read(channel, 2, 1) == b"ab"
    session._send(channel, b"ab", 1)
    assert bytes(channel.send.call_args.args[0]) == b"b"
    with pytest.raises(EOFError, match="completing its response"):
        session._read(channel, 2, 1)
    with pytest.raises(EOFError, match="during a request"):
        session._send(channel, b"ab", 1)


@pytest.mark.parametrize("stage", ["before-snapshot", "before-start", "expired"])
def test_cpu_worker_does_not_launch_after_stop_or_startup_deadline(monkeypatch, stage):
    checks = Mock(side_effect=[stage == "before-snapshot", stage == "before-start"])
    started = Mock(
        side_effect=AssertionError("worker launched after admission changed")
    )
    monkeypatch.setattr(scoring, "start_owned_socket_worker", started)
    if stage == "expired":
        monkeypatch.setattr(scoring, "monotonic", Mock(side_effect=[0, 60]))
    session = scoring._ScoreSession(checks)
    try:
        with pytest.raises(RuntimeError if stage != "expired" else TimeoutError):
            session.score(_model(), (0.2, 0.3))
        started.assert_not_called()
    finally:
        session.close()


def test_wrong_startup_digest_closes_worker_and_snapshot(monkeypatch):
    session = scoring._ScoreSession(lambda: False)
    connection, child = Mock(), Mock()
    child.poll.return_value = 0
    monkeypatch.setattr(
        scoring,
        "start_owned_socket_worker",
        lambda *_args, **_kwargs: (connection, child, None),
    )
    monkeypatch.setattr(session, "_read", lambda *_args: bytes(32))

    with pytest.raises(ValueError, match="bootstrap binding"):
        session.score(_model(), (0.2, 0.3))
    connection.close.assert_called_once()
    child.wait.assert_called_once_with(timeout=2)
    assert session._resources is None and session._snapshot is None


def test_failed_cpu_worker_cleanup_keeps_operator_stopping(
    tmp_path, monkeypatch, enrolled_binance_runtime
):
    client = fixture.FakeClient()
    config = fixture._make_config(tmp_path, dry_run=False, stop_after_iterations=1)
    store = PositionsStore(config.positions_root)
    enrolled_binance_runtime(store, client.execution_scope())

    @contextmanager
    def broken_cleanup(_requested):
        yield
        raise OSError("synthetic cleanup error")

    monkeypatch.setattr(scoring, "cpu_scoring_session", broken_cleanup)
    result = run_loop(
        client,
        replace(fixture._runtime(), compute_backend="cpu"),
        fixture._strategy(),
        config,
        decision_fn=lambda *_args: Decision("FLAT", 0.0, 100.0),
        reconcile_fn=lambda _client, runtime, _store: ReconciliationReport(
            ok=True,
            market_type=runtime.market_type,
            symbols_checked=[runtime.symbol],
            local_open_count=0,
            local_live_open_count=0,
            local_paper_open_count=0,
            exchange_exposure_count=0,
        ),
        clock=fixture._tick_clock(),
    )
    assert result.final_state == STATE_STOPPING
    assert client.orders == []


def test_built_in_cpu_scoring_reaches_owned_stop_while_the_worker_is_blocked(
    tmp_path, monkeypatch, enrolled_binance_runtime
):
    config = fixture._make_config(tmp_path, dry_run=False, stop_after_iterations=1)
    store = PositionsStore(config.positions_root)
    model = _model()
    strategy = fixture._strategy()
    marker = tmp_path / "score-requested"
    scratch_worker = tmp_path / "blocked_cpu_worker.py"
    scratch_worker.write_text(
        """from hashlib import sha256
from pathlib import Path
import sys
import time
from simple_ai_trading.owned_worker_channel import read_bootstrap, receive_exact
channel, bootstrap = read_bootstrap(int(sys.argv[1]), 16384)
with channel:
    channel.sendall(sha256(bootstrap).digest())
    length = int.from_bytes(receive_exact(channel, 4), 'big')
    assert receive_exact(channel, length)
    Path(sys.argv[2]).touch()
    time.sleep(60)
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        scoring,
        "owned_worker_command",
        lambda _module, fd: [
            sys.executable,
            "-I",
            str(scratch_worker),
            fd,
            str(marker),
        ],
    )
    started = []
    spawn = scoring.start_owned_socket_worker

    def retain_child(*args, **kwargs):
        handles = spawn(*args, **kwargs)
        started.append(handles[1])
        return handles

    monkeypatch.setattr(scoring, "start_owned_socket_worker", retain_child)

    class Venue(fixture.FakeClient):
        def get_klines(self, *_args, **_kwargs):
            return []

        def place_order(self, symbol, side, quantity, **kwargs):
            assert marker.is_file() and len(started) == 1
            assert side == "SELL" and started[0].poll() is None
            return super().place_order(symbol, side, quantity, **kwargs)

    venue = Venue(price=125.0)
    owned = fixture._make_position()
    owned = replace(
        owned,
        dry_run=False,
        exchange_status="FILLED",
        open_client_order_id=bot_client_order_id(owned.id, "open"),
    )
    fixture._stage_scoped_live_position(store, owned)
    authority = enrolled_binance_runtime(store, venue.execution_scope())
    monkeypatch.setattr(
        cli, "_load_live_start_model", lambda *_args, **_kwargs: (model, None, None)
    )
    monkeypatch.setattr(
        cli,
        "_live_rows_for_model",
        lambda *_args, **_kwargs: [ModelRow(1000, 125.0, (0.2, 0.3), 0)],
    )
    decision, error, _notice = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "synthetic-model.json",
        strategy=strategy,
        effective_dry_run=False,
    )
    assert error is None and decision is not None
    done = Event()
    stop_failures = []

    def stop_after_request():
        while not done.wait(0.01):
            if marker.exists():
                try:
                    authority.control.request_stop(reason="synthetic operator Stop")
                except Exception as exc:
                    stop_failures.append(exc)
                return

    def reconcile(_client, runtime, selected_store):
        active = len(selected_store.load_open(strict=True))
        return ReconciliationReport(
            ok=True,
            market_type=runtime.market_type,
            symbols_checked=[runtime.symbol],
            local_open_count=active,
            local_live_open_count=active,
            local_paper_open_count=0,
            exchange_exposure_count=active,
        )

    operator = Thread(target=stop_after_request)
    operator.start()
    try:
        result = run_loop(
            venue,
            replace(fixture._runtime(), compute_backend="cpu"),
            strategy,
            config,
            decision_fn=decision,
            reconcile_fn=reconcile,
            clock=fixture._tick_clock(),
            sleep=lambda _delay: pytest.fail("poll requested after Stop"),
        )
    finally:
        done.set()
        operator.join(timeout=5)

    assert not operator.is_alive() and not stop_failures
    assert result.exit_reason == "operator-stop" and result.closed_trades == 1
    assert result.opened_trades == 0 and not store.load_open(strict=True)
    assert len(started) == 1 and started[0].poll() is not None
    assert authority.control.snapshot().state == "stop_requested"
