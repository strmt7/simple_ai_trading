"""Exercise the normal Binance decision read paths without venue traffic."""

from __future__ import annotations

from base64 import b64encode
from collections import deque
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from io import BytesIO
import sys
from threading import Event, Thread
from unittest.mock import Mock

import pytest
import requests
from requests.structures import CaseInsensitiveDict

from simple_ai_trading import binance_cpu_scoring as scoring, cli
from simple_ai_trading.api import BinanceAPIError, BinanceClient
from simple_ai_trading.autonomous import run_loop
from simple_ai_trading.binance_cpu_public_reads import (
    PublicReadSelection,
    market_read_reply,
    market_read_response,
)
from simple_ai_trading.binance_execution_scope import (
    BINANCE_FUTURES_TESTNET,
    BINANCE_SPOT_TESTNET,
)
from simple_ai_trading.model import TrainedModel, serialize_model
from simple_ai_trading.positions import PositionsStore, bot_client_order_id
from simple_ai_trading.reconciliation import ReconciliationReport
from simple_ai_trading.types import RuntimeConfig, StrategyConfig
import test_autonomous as fixture


SPOT_CANDLES = "/api/v3/klines"
SPOT_PRICE = "/api/v3/ticker/price"
USD_M_CANDLES = "/fapi/v1/klines"
USD_M_PRICE = "/fapi/v1/ticker/price"
_FIXTURE_WORKER = """
from io import BytesIO
from pathlib import Path
import sys
import time

import requests
from requests.structures import CaseInsensitiveDict
from simple_ai_trading import binance_cpu_scoring as scoring

mode, origin, candles, price = sys.argv[3:7]
calls = 0

def fail(*args, **kwargs):
    raise AssertionError('the fixture worker may not contact a venue')

def get(self, url, *, params, timeout, allow_redirects, stream):
    global calls
    assert not self.trust_env and not self.auth and not allow_redirects and stream
    assert 'X-MBX-APIKEY' not in self.headers and timeout == 10
    assert url in {origin + candles, origin + price} and params['symbol'] == 'BTCUSDC'
    calls += 1
    marker = Path(sys.argv[2])
    update = marker.with_suffix('.next')
    update.write_text(str(calls), encoding='utf-8')
    update.replace(marker)
    if mode == 'blocked':
        time.sleep(60)
    response = requests.Response()
    response.status_code = 429 if calls == 1 else 200
    response.headers = CaseInsensitiveDict({'X-MBX-USED-WEIGHT-1M': str(calls)})
    if mode == 'errors' and calls < 4:
        if calls == 1:
            raise requests.ConnectTimeout('synthetic timeout')
        response.raw = BytesIO(b'not JSON' if calls == 2 else b'{"code":-1003,"msg":"synthetic code"}')
        return response
    if calls == 1:
        response.headers['Retry-After'] = '55' if mode == 'retry' else '0'
        body = b'{"code":-1003,"msg":"synthetic pacing"}'
    elif url.endswith('/klines'):
        assert params == {'symbol':'BTCUSDC','interval':'15m','limit':300}
        body = b'[[1700000000000,"100","103","98","102","5",1700000899999,"45",9,"2","18"]]'
    else:
        assert url.endswith('/ticker/price') and params == {'symbol':'BTCUSDC'}
        body = b'{"price":"127.2"}'
    response.raw = BytesIO(body)
    return response

requests.Session.request = fail
requests.Session.get = get
scoring._worker(int(sys.argv[1]))
"""


@pytest.fixture
def market(request, monkeypatch, tmp_path):
    market_type = getattr(request, "param", "spot")
    for name in (
        "BINANCE_BASE_URL",
        "BINANCE_SPOT_BASE_URL",
        "BINANCE_FUTURES_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        requests.Session,
        "request",
        lambda *a, **k: pytest.fail("unexpected venue call"),
    )
    client = BinanceClient(
        "offline-placeholder",
        "synthetic",
        market_type=market_type,
        max_calls_per_minute=2000,
    )
    client.session.trust_env = False
    runtime = RuntimeConfig(
        symbol="BTCUSDC", interval="15m", compute_backend="cpu", market_type=market_type
    )
    candles, price = (
        (SPOT_CANDLES, SPOT_PRICE)
        if market_type == "spot"
        else (USD_M_CANDLES, USD_M_PRICE)
    )
    model = TrainedModel([0.6], 0.1, 1, 1, [0.0], [1.0])
    marker = tmp_path / "attempts.txt"

    def launch(mode):
        script = tmp_path / "synthetic_public_reader.py"
        script.write_text(_FIXTURE_WORKER, encoding="utf-8")
        monkeypatch.setattr(
            scoring,
            "owned_worker_command",
            lambda _module, fd: [
                sys.executable,
                "-I",
                str(script),
                fd,
                str(marker),
                mode,
                client.base_url,
                candles,
                price,
            ],
        )

    yield client, runtime, model, marker, launch
    client.session.close()


@pytest.mark.parametrize("market", ["spot", "futures"], indirect=True)
def test_public_worker_keeps_native_retries_parser_and_rate_metadata(market):
    client, runtime, model, marker, launch = market
    launch("retry-and-price")
    with scoring.cpu_scoring_session(lambda: False):
        session = scoring._active_session.get()
        with scoring.autonomous_public_reads(client, runtime, model):
            candles = client.get_klines(runtime.symbol, runtime.interval, limit=300)
            assert len(candles) == 1 and candles[0].close == 102.0
            assert candles[0].trade_count == 9
            assert client.last_request_info["attempts"] == 2
            assert client.last_request_info["rate_limit_headers"] == {
                "X-MBX-USED-WEIGHT-1M": "2"
            }
            assert client.get_symbol_price(runtime.symbol)[0] == 127.2
            expected = SPOT_PRICE if runtime.market_type == "spot" else USD_M_PRICE
            assert client.last_request_info["path"] == expected
        process = session._resources[1]
        assert session._sequence == 3 and marker.read_text() == "3"
    assert process.poll() is not None


def test_spot_worker_keeps_transport_json_and_binance_code_retries(market, monkeypatch):
    client, runtime, model, marker, launch = market
    launch("errors")
    monkeypatch.setattr(scoring._ScoreSession, "wait", lambda *_: None)
    with scoring.cpu_scoring_session(lambda: False):
        with scoring.autonomous_public_reads(client, runtime, model):
            candles = client.get_klines(runtime.symbol, runtime.interval, limit=300)
    assert candles[0].close == 102.0 and marker.read_text() == "4"
    assert client.last_request_info["attempts"] == 4
    assert client.last_request_info["retries"] == 3


def test_public_decision_scope_leaves_other_api_routes_on_the_original_session(
    market, monkeypatch
):
    client, runtime, model, marker, _launch = market
    paths = []

    def request(method, url, **kwargs):
        paths.append((method, url, bool(kwargs["headers"]["X-MBX-APIKEY"])))
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(b"{}")
        return response

    with scoring.cpu_scoring_session(lambda: False):
        with scoring.autonomous_public_reads(client, runtime, model):
            monkeypatch.setattr(client.session, "request", request)
            assert client.ping() == {}
            assert (
                client._request(
                    "GET", SPOT_PRICE, {"symbol": runtime.symbol}, signed=True
                )
                == {}
            )
    assert [(method, signed) for method, _url, signed in paths] == [
        ("GET", False),
        ("GET", True),
    ]
    assert paths[0][1].endswith("/api/v3/ping") and not marker.exists()


@pytest.mark.parametrize("market", ["spot", "futures"], indirect=True)
def test_normal_decision_reads_the_fallback_price_from_the_owned_worker(
    market, monkeypatch, tmp_path
):
    client, runtime, model, marker, launch = market
    launch("retry-and-price")
    strategy = StrategyConfig(external_signals_enabled=False)
    monkeypatch.setattr(
        cli, "_load_live_start_model", lambda *a, **k: (model, None, None)
    )
    decide, error, _ = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "model.json", strategy=strategy, effective_dry_run=False
    )
    assert error is None and decide is not None
    with scoring.cpu_scoring_session(lambda: False):
        decision = decide(client, runtime, strategy, None)
    assert decision.side == "FLAT" and decision.mark_price == 127.2
    assert marker.read_text() == "3"


@pytest.mark.parametrize("market", ["spot", "futures"], indirect=True)
@pytest.mark.parametrize("mode", ["blocked", "retry"])
def test_stop_interrupts_public_response_wait_and_retry_delay(
    market, monkeypatch, mode
):
    client, runtime, model, marker, launch = market
    launch(mode)
    retry_waits = []
    monkeypatch.setattr(scoring, "sleep", retry_waits.append)
    stop = marker.exists if mode == "blocked" else lambda: bool(retry_waits)
    with scoring.cpu_scoring_session(stop):
        with scoring.autonomous_public_reads(client, runtime, model):
            session = scoring._active_session.get()
            with pytest.raises(scoring._ScoringStopped, match="operator Stop"):
                client.get_klines(runtime.symbol, runtime.interval, limit=300)
            process = session._resources[1]
            assert process.poll() is None and marker.read_text() == "1"
            if mode == "retry":
                assert retry_waits == [scoring._CONTROL_POLL_SECONDS]
    assert process.poll() is not None


def test_stop_interrupts_pacing_before_the_worker_sends_a_public_request(
    market, monkeypatch
):
    client, runtime, model, marker, launch = market
    launch("retry-and-price")
    client._rate_limit_at = datetime.now(timezone.utc) + timedelta(seconds=60)
    pauses = []
    monkeypatch.setattr(scoring, "sleep", pauses.append)
    with scoring.cpu_scoring_session(lambda: bool(pauses)):
        with scoring.autonomous_public_reads(client, runtime, model):
            with pytest.raises(scoring._ScoringStopped, match="operator Stop"):
                client.get_klines(runtime.symbol, runtime.interval, limit=300)
            assert not marker.exists() and pauses == [scoring._CONTROL_POLL_SECONDS]


@pytest.mark.parametrize("market", ["spot", "futures"], indirect=True)
def test_stop_reaches_the_owned_reduction_while_the_candle_reader_is_blocked(
    market, tmp_path, monkeypatch, enrolled_binance_runtime
):
    client, runtime, model, marker, launch = market
    launch("blocked")
    gateway = fixture.FakeClient(price=125.0)
    config = fixture._make_config(tmp_path, dry_run=False, stop_after_iterations=1)
    store = PositionsStore(config.positions_root)
    owned = fixture._make_position()
    owned = replace(
        owned,
        dry_run=False,
        market_type=runtime.market_type,
        exchange_status="FILLED",
        open_client_order_id=bot_client_order_id(owned.id, "open"),
    )
    scope = client.execution_scope()
    requested = replace(owned, exchange_status="PENDING_OPEN")
    owned = replace(owned, open_exchange_order_id="fixture-open")
    store.opening_intents.prepare(requested, scope=scope)
    store.record_open(owned)
    store.opening_intents.record_complete(requested, owned, scope=scope)
    authority = enrolled_binance_runtime(store, scope)
    started = []
    spawn = scoring.start_owned_socket_worker

    def retain_child(*args, **kwargs):
        handles = spawn(*args, **kwargs)
        started.append(handles[1])
        return handles

    def place_order(*args, **kwargs):
        assert marker.read_text() == "1" and started[0].poll() is None
        response = gateway.place_order(*args, **kwargs)
        if runtime.market_type == "futures":
            response["positionSide"] = "BOTH"
        return response

    monkeypatch.setattr(scoring, "start_owned_socket_worker", retain_child)
    monkeypatch.setattr(client, "get_exchange_info", lambda: {"rateLimits": []})
    monkeypatch.setattr(client, "place_order", place_order)
    monkeypatch.setattr(
        client,
        "get_symbol_price",
        lambda *_: pytest.fail("Stop made an optional price read"),
    )
    monkeypatch.setattr(
        cli, "_load_live_start_model", lambda *a, **k: (model, None, None)
    )
    strategy = StrategyConfig(external_signals_enabled=False)
    decision, error, _ = cli._build_autonomous_decision_fn(
        model_path=tmp_path / "model.json", strategy=strategy, effective_dry_run=False
    )
    assert error is None and decision is not None
    done = Event()
    stop_errors = []

    def request_stop():
        while not done.wait(0.01):
            if marker.exists():
                try:
                    authority.control.request_stop(reason="synthetic operator Stop")
                except Exception as exc:
                    stop_errors.append(exc)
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

    operator = Thread(target=request_stop)
    operator.start()
    try:
        result = run_loop(
            client,
            replace(
                fixture._runtime(),
                compute_backend="cpu",
                market_type=runtime.market_type,
            ),
            strategy,
            config,
            decision_fn=decision,
            reconcile_fn=reconcile,
            clock=fixture._tick_clock(),
            sleep=lambda _: pytest.fail("Stop reached a poll delay"),
        )
    finally:
        done.set()
        operator.join(timeout=5)
    assert not operator.is_alive() and not stop_errors
    assert result.exit_reason == "operator-stop" and result.closed_trades == 1
    assert result.opened_trades == 0 and not store.load_open(strict=True)
    assert [order["side"] for order in gateway.orders] == ["SELL"]
    assert gateway.orders[0]["reduceOnly"] == (runtime.market_type == "futures")
    assert store.load_ledger()[0].exit_price == 125.0
    assert len(started) == 1 and started[0].poll() is not None


def test_public_read_profile_keeps_custom_transport_and_venue_selection(market):
    client, runtime, model, _marker, _launch = market
    with scoring.cpu_scoring_session(lambda: False):
        session = scoring._active_session.get()
        with scoring.autonomous_public_reads(
            client, replace(runtime, market_type="futures"), model
        ):
            assert session._public_reads is None
        client.session.proxies["https"] = "http://proxy.example.invalid:9999"
        with scoring.autonomous_public_reads(client, runtime, model):
            assert session._public_reads is None
        client.session.proxies.clear()
        client.session.auth = ("off-scope", "synthetic")
        with scoring.autonomous_public_reads(client, runtime, model):
            assert session._public_reads is None


def test_active_spot_reader_rejects_changed_selection_and_reports_dead_peer(
    market, monkeypatch
):
    client, runtime, model, _marker, _launch = market
    with scoring.cpu_scoring_session(lambda: False):
        with scoring.autonomous_public_reads(client, runtime, model):
            session = scoring._active_session.get()
        with pytest.raises(BinanceAPIError, match="scope changed"):
            with scoring.autonomous_public_reads(
                client, replace(runtime, symbol="ETHUSDC"), model
            ):
                pytest.fail("a changed Spot selection was admitted")
        transport = session.public_transport(client, model, session._public_reads)
        monkeypatch.setattr(session, "_exchange", Mock(side_effect=EOFError))
        with pytest.raises(requests.RequestException, match="worker unavailable"):
            transport.request(
                BINANCE_SPOT_TESTNET + SPOT_PRICE, {"symbol": runtime.symbol}, 10
            )


@pytest.mark.parametrize("market", ["spot", "futures"], indirect=True)
def test_invalid_selection_preserves_the_public_endpoint_contract(market):
    client, runtime, model, marker, launch = market
    launch("retry-and-price")
    maximum = 1000 if runtime.market_type == "spot" else 1500
    with scoring.cpu_scoring_session(lambda: False):
        with scoring.autonomous_public_reads(client, runtime, model):
            with pytest.raises(BinanceAPIError, match=f"limit up to {maximum}"):
                client.get_klines(runtime.symbol, runtime.interval, limit=maximum + 1)
    assert not marker.exists()


def test_usdm_observation_binds_native_cadence_market_and_origin():
    with pytest.raises(ValueError, match="testnet or demo origin"):
        PublicReadSelection(BINANCE_SPOT_TESTNET, "futures", "BTCUSDC", "15m")
    with pytest.raises(ValueError, match="not supported on futures"):
        PublicReadSelection(BINANCE_FUTURES_TESTNET, "futures", "BTCUSDC", "1s")
    selection = PublicReadSelection(
        BINANCE_FUTURES_TESTNET, "futures", "BTCUSDC", "15m"
    )
    parameters = {"symbol": "BTCUSDC", "interval": "15m", "limit": 1500}
    selection.validate(BINANCE_FUTURES_TESTNET + USD_M_CANDLES, parameters, 10)
    with pytest.raises(ValueError, match="session selection"):
        selection.validate(BINANCE_FUTURES_TESTNET + SPOT_CANDLES, parameters, 10)


def test_worker_response_retains_body_and_never_treats_redirect_as_observation(
    monkeypatch,
):
    selection = PublicReadSelection(BINANCE_SPOT_TESTNET, "spot", "BTCUSDC", "15m")
    request = {
        "url": BINANCE_SPOT_TESTNET + SPOT_PRICE,
        "params": {"symbol": "BTCUSDC"},
        "timeout": 10,
    }
    result = requests.Response()
    result.status_code = 200
    result.encoding = "iso-8859-1"
    result.raw = BytesIO('{"fixture":"é"}'.encode("latin1"))
    result.headers = CaseInsensitiveDict(
        {"Retry-After": "2", "Set-Cookie": "synthetic"}
    )
    with requests.Session() as session:
        monkeypatch.setattr(session, "get", lambda *a, **k: result)
        restored = market_read_response(market_read_reply(session, selection, request))
        assert restored.json() == {"fixture": "é"}
        assert dict(restored.headers) == {"Retry-After": "2"}
        result.status_code = 302
        result.headers["Location"] = SPOT_CANDLES
        assert isinstance(
            market_read_response(market_read_reply(session, selection, request)),
            requests.RequestException,
        )


def test_spot_worker_rejects_invalid_scope_and_stream_bound(monkeypatch):
    with pytest.raises(ValueError, match="testnet or demo"):
        PublicReadSelection("https://example.invalid", "spot", "BTCUSDC", "15m")
    selection = PublicReadSelection(BINANCE_SPOT_TESTNET, "spot", "BTCUSDC", "15m")
    with pytest.raises(ValueError, match="session selection"):
        selection.validate(BINANCE_SPOT_TESTNET + SPOT_PRICE, {"symbol": "ETHUSDC"}, 10)
    with pytest.raises(ValueError, match="one selected symbol"):
        selection.validate(
            BINANCE_SPOT_TESTNET + SPOT_PRICE, {"symbol": "BTCUSDC", "symbols": []}, 10
        )
    with requests.Session() as session:
        with pytest.raises(ValueError, match="request fields"):
            market_read_reply(session, selection, {"params": {}})
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(b"x" * (1024 * 1024 + 1))
        monkeypatch.setattr(session, "get", lambda *a, **k: response)
        reply = market_read_reply(
            session,
            selection,
            {
                "url": BINANCE_SPOT_TESTNET + SPOT_PRICE,
                "params": {"symbol": "BTCUSDC"},
                "timeout": 10,
            },
        )
        assert isinstance(market_read_response(reply), requests.RequestException)


@pytest.mark.parametrize(
    "reply, reason",
    [
        ({"earlier": []}, "fields"),
        ({"status": False, "headers": {}, "encoding": None, "body": "eA=="}, "binding"),
    ],
)
def test_spot_reader_rejects_invalid_response_envelope(reply, reason):
    with pytest.raises(ValueError, match=reason):
        market_read_response(reply)


def test_spot_reader_enforces_the_decoded_body_limit():
    reply = {
        "status": 200,
        "headers": {},
        "encoding": None,
        "body": b64encode(bytes(1024 * 1024 + 1)).decode("ascii"),
    }
    with pytest.raises(ValueError, match="body limit"):
        market_read_response(reply)


@pytest.mark.parametrize("selected", [False, True])
def test_worker_uses_the_bound_public_selection(
    market, tmp_path, monkeypatch, selected
):
    _client, runtime, model, _marker, _launch = market
    source = tmp_path / "model.json"
    serialize_model(model, source)
    binding = {"path": str(source), "sha256": scoring._model_digest(source)}
    if selected:
        binding["public_reads"] = {
            "origin": BINANCE_SPOT_TESTNET,
            "market_type": "spot",
            "symbol": runtime.symbol,
            "interval": runtime.interval,
        }
    channel = Mock()
    channel.__enter__ = Mock(return_value=channel)
    channel.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(
        scoring, "read_bootstrap", lambda _fd, _cap: (channel, scoring._encode(binding))
    )
    frame = scoring._packet(
        {
            "sequence": 1,
            "public_read": {
                "url": BINANCE_SPOT_TESTNET + SPOT_PRICE,
                "params": {"symbol": runtime.symbol},
                "timeout": 10,
            },
        }
    )
    reads = deque([frame[:4], frame[4:], b""])
    monkeypatch.setattr(scoring, "receive_exact", lambda *_: reads.popleft())
    response = requests.Response()
    response.status_code = 200
    response.raw = BytesIO(b'{"price":"125"}')
    get = Mock(return_value=response)
    monkeypatch.setattr(requests.Session, "get", get)
    if selected:
        scoring._worker(-1)
        assert channel.sendall.call_count == 2
        get.assert_called_once()
    else:
        with pytest.raises(ValueError, match="no matching public read scope"):
            scoring._worker(-1)
        get.assert_not_called()
