"""Exercise the normal CPU scoring route with a local synthetic venue."""

from collections import deque
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from simple_ai_trading import binance_cpu_scoring as scoring, cli
from simple_ai_trading.advanced_model import (
    advanced_feature_signature,
    default_config_for,
)
from simple_ai_trading.api import Candle
from simple_ai_trading.autonomous import Decision, STATE_STOPPING, run_loop
from simple_ai_trading.binance_cpu_features import (
    MAX_CANDLES,
    decode_prepared_rows,
    feature_reply,
)
from simple_ai_trading.liquidity_session import liquidity_session_adjustment
from simple_ai_trading.model import TrainedModel, serialize_model
from simple_ai_trading.objective import available_objectives
from simple_ai_trading.positions import PositionsStore, bot_client_order_id
from simple_ai_trading.reconciliation import ReconciliationReport
from simple_ai_trading.regime import classify_market_regime
from simple_ai_trading.types import StrategyConfig
import test_autonomous as fixture


def _model(feature_dim=2, *, feature_signature=None):
    return TrainedModel(
        weights=[0.6 if index % 2 == 0 else -0.3 for index in range(feature_dim)],
        bias=0.1,
        feature_dim=feature_dim,
        epochs=1,
        feature_means=[0.0] * feature_dim,
        feature_stds=[1.0] * feature_dim,
        feature_signature=feature_signature,
    )


def _candles(count):
    out = []
    for index in range(count):
        start = 1_700_000_000_000 + 60_000 * index
        price = 100.0 + index / 169 + (index % 9) / 5
        out.append(
            Candle(
                start,
                price,
                price + 0.25,
                price - 0.25,
                price + 0.1,
                1.0 + index % 19,
                start + 59_999,
                quote_volume=100.0 + index / 3,
                trade_count=1 + index % 23,
            )
        )
    return out


@pytest.mark.parametrize("count,advanced", [(300, False), (1500, True)])
def test_cpu_feature_worker_preserves_latest_row_and_policy_inputs(count, advanced):
    strategy = StrategyConfig(feature_windows=(10, 20), label_threshold=0.004)
    candles = _candles(count)
    signature = None
    if advanced:
        config = default_config_for(
            available_objectives()[0], strategy.enabled_features
        )
        signature = advanced_feature_signature(config)
    reference = cli._live_rows_for_model(
        candles[:-1],
        strategy,
        _model(feature_signature=signature),
        compute_backend="cpu",
    )
    model = _model(len(reference[-1].features), feature_signature=signature)
    closed_before_ms = candles[-1].close_time - 1
    assert (
        scoring.prepare_autonomous_rows(model, candles, strategy, closed_before_ms)
        is None
    )

    with scoring.cpu_scoring_session(lambda: False):
        prepared = scoring.prepare_autonomous_rows(
            model, candles, strategy, closed_before_ms
        )
        assert prepared.latest == reference[-1]
        assert prepared.latest.timestamp < candles[-1].close_time
        assert len(prepared.market) == len(reference)
        for lookback in (8, 96, 512, 10_000):
            window = max(8, min(len(reference), lookback))
            current = replace(strategy, liquidity_lookback_bars=lookback)
            assert classify_market_regime(
                prepared.market[-window:]
            ) == classify_market_regime(reference[-window:])
            assert liquidity_session_adjustment(
                prepared.market, len(prepared.market) - 1, current, 0.62
            ) == liquidity_session_adjustment(
                reference, len(reference) - 1, current, 0.62
            )
        session = scoring._active_session.get()
        process = session._resources[1]
        assert scoring.score_autonomous_model(
            model, prepared.latest.features
        ) == model.predict_proba(reference[-1].features)
        assert session._sequence == 2 and session._resources[1] is process
    assert process.poll() is not None


def test_cpu_feature_worker_handles_empty_and_excess_batches():
    strategy = StrategyConfig()
    with scoring.cpu_scoring_session(lambda: False):
        result = scoring.prepare_autonomous_rows(_model(), [], strategy, 0)
        assert result.latest is None and not result.market
        with pytest.raises(ValueError, match="venue limit"):
            scoring.prepare_autonomous_rows(
                _model(), _candles(MAX_CANDLES + 1), strategy, 0
            )


def test_cpu_cli_matches_the_reference_decision_on_closed_inputs(monkeypatch, tmp_path):
    strategy = StrategyConfig(
        feature_windows=(10, 20),
        external_signals_enabled=False,
        telemetry_enabled=False,
    )
    model = _model(len(strategy.enabled_features))
    candles = _candles(120)
    cutoff = candles[-1].close_time - 1
    monkeypatch.setattr(cli, "time", SimpleNamespace(time=lambda: cutoff / 1000))
    monkeypatch.setattr(
        cli, "_load_live_start_model", lambda *a, **k: (model, None, None)
    )
    decision, error, _ = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "model.json", strategy=strategy, effective_dry_run=False
    )
    assert error is None and decision is not None
    runtime = replace(fixture._runtime(), compute_backend="cpu")
    reference = decision(
        SimpleNamespace(get_klines=lambda *a, **k: candles[:-1]),
        runtime,
        strategy,
        None,
    )
    with scoring.cpu_scoring_session(lambda: False):
        actual = decision(
            SimpleNamespace(get_klines=lambda *a, **k: candles), runtime, strategy, None
        )
    assert actual == reference
    assert actual.observed_at_ms == candles[-2].close_time


def test_cpu_feature_message_requires_the_full_envelope():
    with pytest.raises(ValueError, match="invalid rows"):
        decode_prepared_rows(
            {"earlier": []}, maximum_rows=0, closed_before_ms=0, feature_dim=1
        )
    with pytest.raises(ValueError, match="invalid"):
        feature_reply(
            _model(), {"candles": [[1]], "settings": 2, "closed_before_ms": -1}
        )


@pytest.mark.parametrize(
    "earlier, timestamp, feature_values, error",
    [
        ([], 2, (), "invalid rows"),
        ([[2, 100, 1]], 2, (0.25,), "invalid market observation"),
        ([], 3, (0.25,), "invalid market observation"),
        ([[1, 100, -1]], 2, (0.25,), "invalid market observation"),
    ],
)
def test_cpu_feature_reply_rejects_mismatched_results(
    earlier, timestamp, feature_values, error
):
    reply = {
        "latest": [
            timestamp,
            100.0,
            list(feature_values),
            0,
            2.0,
            None,
            None,
            0.0,
            0,
            0.0,
            0,
            0,
        ],
        "earlier": earlier,
    }
    with pytest.raises(ValueError, match=error):
        decode_prepared_rows(reply, maximum_rows=2, closed_before_ms=2, feature_dim=1)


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
    "mode", ["ok", "feature-batch", "wrong-sequence", "wrong-digest", "changed-model"]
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
    if mode == "feature-batch":
        request = scoring._packet(
            {"sequence": 1, **scoring.feature_request([], StrategyConfig(), 0)}
        )
    else:
        request = scoring._packet(
            {"sequence": 2 if mode == "wrong-sequence" else 1, "features": [0.2, 0.3]}
        )
    frames = deque([request[:4], request[4:], b""])
    monkeypatch.setattr(
        scoring, "receive_exact", lambda _socket, _size: frames.popleft()
    )
    if mode in {"ok", "feature-batch"}:
        scoring._worker(-1)
        reply = (
            {"sequence": 1, "latest": None, "earlier": []}
            if mode == "feature-batch"
            else {"sequence": 1, "probability": model.predict_proba((0.2, 0.3))}
        )
        assert [call.args[0] for call in channel.sendall.call_args_list] == [
            sha256(config).digest(),
            scoring._packet(reply),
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


@pytest.mark.parametrize("stopped", [False, True])
def test_cpu_reply_checks_stop_and_deadline_after_decoding(monkeypatch, stopped):
    session = scoring._ScoreSession(lambda: stopped)
    frame = scoring._packet({"sequence": 1, "probability": 0.5})
    reads = deque([frame[:4], frame[4:]])
    monkeypatch.setattr(session, "_connect", Mock())
    monkeypatch.setattr(session, "_send", Mock())
    monkeypatch.setattr(session, "_read", lambda *_args: reads.popleft())
    monkeypatch.setattr(session, "close", Mock())
    monkeypatch.setattr(
        scoring, "monotonic", Mock(side_effect=[0, scoring._SCORE_SECONDS])
    )
    with pytest.raises(scoring._ScoringStopped if stopped else TimeoutError):
        session.score(_model(), (0.2, 0.3))
    assert session.close.call_count == int(not stopped)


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


@pytest.mark.parametrize("phase", ["features", "score"])
def test_built_in_cpu_decision_reaches_owned_stop_while_the_worker_is_blocked(
    tmp_path, monkeypatch, enrolled_binance_runtime, phase
):
    config = fixture._make_config(tmp_path, dry_run=False, stop_after_iterations=1)
    store = PositionsStore(config.positions_root)
    strategy = fixture._strategy()
    model = _model(len(strategy.enabled_features))
    marker = tmp_path / "worker-blocked"
    scratch_worker = tmp_path / "blocked_cpu_worker.py"
    scratch_worker.write_text(
        """from pathlib import Path
import sys
import time
from simple_ai_trading import binance_cpu_scoring as scoring

def block(*_args):
    Path(sys.argv[2]).touch()
    time.sleep(60)

if sys.argv[3] == 'features':
    scoring.feature_reply = block
else:
    scoring.TrainedModel.predict_proba = block
scoring._worker(int(sys.argv[1]))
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
            phase,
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
            return _candles(120)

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
