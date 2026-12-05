from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import Decimal
from threading import Event, Thread
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
import json
import time

import pytest

from polymarket_worker_support import isolated_worker_script
from simple_ai_trading.polymarket import CLOB_BASE_URL
from simple_ai_trading.polymarket_live import (
    PolymarketLiveBlocked,
    PolymarketLiveCoordinator,
    PolymarketLiveOrderIntent,
    PolymarketLiveOrderLedger,
    PolymarketLiveRiskLimits,
    PolymarketLiveUnknownState,
    PolymarketPreparedOrder,
)
from simple_ai_trading.polymarket_live_stop import stop_owned_polymarket_exposure
from simple_ai_trading.polymarket_live_v2 import (
    OfficialPolymarketV2Venue,
    POLYMARKET_DATA_POSITIONS_URL,
    PolymarketLiveCredentials,
)
from simple_ai_trading.polymarket_order_dispatch import (
    PolymarketOrderNotSent,
    current_order_dispatch,
    order_dispatch_scope,
)
from simple_ai_trading.polymarket_runtime_control import PolymarketRuntimeControl
from simple_ai_trading.polymarket_stop_budget import (
    PolymarketStopTimedOut,
    current_stop_check,
    stop_budget_scope,
)

httpx = pytest.importorskip("httpx")
PolyApiException = pytest.importorskip("py_clob_client_v2.exceptions").PolyApiException
sdk_helpers = import_module("py_clob_client_v2.http_helpers.helpers")
bounded_http = import_module("simple_ai_trading.bounded_http")
transport_module = import_module("simple_ai_trading.polymarket_sdk_transport")
PolymarketSdkTransport = transport_module.PolymarketSdkTransport


class BodyStream(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __iter__(self):
        yield from self.chunks

    def close(self):
        self.closed = True


def _transport(handler, **kwargs):
    return PolymarketSdkTransport(
        base_url=CLOB_BASE_URL,
        timeout_seconds=kwargs.pop("timeout_seconds", 2),
        maximum_response_bytes=kwargs.pop("maximum_response_bytes", 1024),
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def test_admission_denial_leaves_reads_and_cancels_available_and_scope_is_restored():
    captured = []
    transport = _transport(
        lambda request: captured.append(request.method) or httpx.Response(200, json={})
    )

    def deny():
        raise RuntimeError("offline admission denial")

    try:
        with order_dispatch_scope(deny) as admission:
            assert transport.request("GET", CLOB_BASE_URL + "/offline") == {}
            assert transport.request("DELETE", CLOB_BASE_URL + "/order") == {}
            with pytest.raises(PolymarketOrderNotSent):
                transport.request("POST", CLOB_BASE_URL + "/order")
            assert admission.rejected_before_transmission
            assert captured == ["GET", "DELETE"]
        assert current_order_dispatch() is None
        assert transport.request("POST", CLOB_BASE_URL + "/order") == {}
        assert captured == ["GET", "DELETE", "POST"]
    finally:
        transport.close()


def test_nested_admission_scopes_restore_after_failure_and_do_not_leak_to_threads():
    with order_dispatch_scope(lambda: None) as outer:
        seen = []
        thread = Thread(target=lambda: seen.append(current_order_dispatch()))
        thread.start()
        thread.join(timeout=2)
        assert not thread.is_alive() and seen == [None]
        with pytest.raises(RuntimeError, match="offline scope failure"):
            with order_dispatch_scope(lambda: None) as inner:
                assert current_order_dispatch() is inner and inner is not outer
                raise RuntimeError("offline scope failure")
        assert current_order_dispatch() is outer
    assert current_order_dispatch() is None


@pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
def test_transport_preserves_signed_bytes_headers_and_phase_budgets(
    method, monkeypatch
):
    monkeypatch.setattr(bounded_http, "monotonic", lambda: 100.0)
    captured = []

    def handle(request):
        captured.append(request)
        return httpx.Response(200, json={"success": True})

    transport = _transport(handle, timeout_seconds=1.25)
    serialized = '{"unicode":"é","amount":"0.0100"}'
    try:
        assert transport.request(
            method,
            CLOB_BASE_URL + "/order",
            headers={"POLY_SIGNATURE": "offline-signature"},
            data=serialized,
            params={"cursor": "a+b"},
        ) == {"success": True}
        request = captured[0]
        assert len(captured) == 1
        assert request.content == serialized.encode("utf-8")
        assert request.headers["POLY_SIGNATURE"] == "offline-signature"
        assert request.headers["Accept-Encoding"] == "identity"
        assert request.url.params["cursor"] == "a+b"
        assert request.extensions["timeout"] == {
            key: 1.25 for key in ("connect", "read", "write", "pool")
        }
    finally:
        transport.close()


@pytest.mark.parametrize(
    "timeout",
    [True, None, float("inf"), 10**400],
    ids=["boolean", "null", "infinite", "outside-float-range"],
)
def test_sdk_timeout_is_validated_before_the_transport_is_created(timeout):
    with pytest.raises(ValueError, match="timeout must be finite and positive"):
        _transport(
            lambda request: pytest.fail("HTTP request reached fixture"),
            timeout_seconds=timeout,
        )


def test_read_deadline_caps_network_timeout_and_rejects_expired_dispatch(monkeypatch):
    from simple_ai_trading import bounded_http

    captured = []
    monkeypatch.setattr(bounded_http, "monotonic", lambda: 100.0)

    def handle(request):
        captured.append(request)
        return httpx.Response(200, json={"data": []})

    transport = _transport(handle, timeout_seconds=5)
    url = CLOB_BASE_URL + "/data/trades"
    try:
        assert transport.request("GET", url, deadline=100.5) == {"data": []}
        assert captured[0].extensions["timeout"] == {
            key: 0.5 for key in ("connect", "read", "write", "pool")
        }
        with pytest.raises(PolyApiException, match="deadline exceeded"):
            transport.request("GET", url, deadline=100.0)
        for invalid in [True, float("nan"), 10**400]:
            with pytest.raises(ValueError, match="caller deadline is invalid"):
                transport.request("GET", url, deadline=invalid)
        assert len(captured) == 1
    finally:
        transport.close()


@pytest.mark.parametrize(
    ("admission_duration", "native_budget"),
    [(0.75, 0.25), (1.0, None)],
    ids=["reduced-budget", "expired-before-dispatch"],
)
def test_injected_http_charges_admission_against_dispatch_deadline(
    monkeypatch, admission_duration, native_budget
):
    clock = [100.0]
    timeouts = []
    transmissions = []
    monkeypatch.setattr(bounded_http, "monotonic", lambda: clock[0])

    class Admission:
        def assert_current(self):
            clock[0] += admission_duration

        def begin_transmission(self):
            transmissions.append(clock[0])

    def handle(request):
        timeouts.append(request.extensions["timeout"])
        return httpx.Response(200, json={"result": "synthetic"})

    transport = _transport(handle, timeout_seconds=1)
    url = CLOB_BASE_URL + "/synthetic"
    try:
        if native_budget is None:
            with pytest.raises(bounded_http.HttpTransportError) as exc:
                transport._client.request("GET", url, admission=Admission())
            assert "deadline exceeded before dispatch" in exc.value.detail
            assert transmissions == timeouts == []
        else:
            assert transport._client.request("GET", url, admission=Admission()) == {
                "result": "synthetic"
            }
            assert transmissions == [100.75]
            assert timeouts == [
                {name: native_budget for name in ("connect", "read", "write", "pool")}
            ]
    finally:
        transport.close()


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308, 429, 500, 503])
def test_redirects_and_uncertain_responses_are_never_replayed(status):
    captured = []

    def handle(request):
        captured.append(request)
        return httpx.Response(
            status,
            headers={"Location": CLOB_BASE_URL + "/other"},
            json={"error": "offline"},
        )

    transport = _transport(handle)
    try:
        with pytest.raises(PolyApiException) as exc:
            transport.request("POST", CLOB_BASE_URL + "/order", data="{}")
        assert exc.value.status_code == status
        assert exc.value.error_msg == {"error": "offline"}
        assert len(captured) == 1
    finally:
        transport.close()


@pytest.mark.parametrize("mode", ["oversized", "encoded", "late", "interrupted"])
def test_incomplete_response_is_uncertain_and_always_closed(monkeypatch, mode):
    def chunks():
        yield b"{"
        if mode == "interrupted":
            raise httpx.ReadError("offline signed URL must not escape")
        yield b'"success":true}'

    stream = BodyStream(chunks())
    captured = []

    def handle(request):
        captured.append(request)
        return httpx.Response(
            422,
            headers={"content-encoding": "gzip"} if mode == "encoded" else {},
            stream=stream,
        )

    transport = _transport(
        handle, maximum_response_bytes=2 if mode == "oversized" else 1024
    )
    if mode == "late":
        clock = iter([0, 0, 0.5, 3])
        monkeypatch.setattr(bounded_http, "monotonic", lambda: next(clock))
    try:
        with pytest.raises(PolyApiException) as exc:
            transport.request("POST", CLOB_BASE_URL + "/order", data="{}")
        assert exc.value.status_code is None  # A partial 422 must not release UNKNOWN.
        assert "signed URL" not in str(exc.value)
        assert len(captured) == 1 and stream.closed
    finally:
        transport.close()


@pytest.mark.parametrize("status", [200, 422])
def test_body_parsing_past_deadline_cannot_become_acceptance_or_rejection(
    monkeypatch, status
):
    clock = [0.0]
    native_json = httpx.Response.json

    def late_json(response, **kwargs):
        value = native_json(response, **kwargs)
        clock[0] = 3.0
        return value

    monkeypatch.setattr(bounded_http, "monotonic", lambda: clock[0])
    monkeypatch.setattr(httpx.Response, "json", late_json)
    transport = _transport(
        lambda request: httpx.Response(status, json={"success": True})
    )
    try:
        with pytest.raises(PolyApiException, match="response deadline exceeded") as exc:
            transport.request("POST", CLOB_BASE_URL + "/order", data="{}")
        assert exc.value.status_code is None
    finally:
        transport.close()


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://foreign.invalid/order",
        "http://clob.polymarket.com/order",
        "https://offline:secret@clob.polymarket.com/order",
        CLOB_BASE_URL + "/order#fragment",
    ],
)
def test_transport_rejects_other_origins_before_dispatch(endpoint):
    captured = []
    transport = _transport(lambda request: captured.append(request))
    try:
        with pytest.raises(ValueError, match="configured origin"):
            transport.request("POST", endpoint)
        assert not captured
    finally:
        transport.close()


def _credentials():
    from eth_account import Account

    private_key = "0x" + "1" * 64  # Published synthetic offline fixture, never funded.
    return PolymarketLiveCredentials(
        private_key=private_key,
        api_key="offline-api-key",
        api_secret="b2ZmbGluZS1hcGktc2VjcmV0",
        api_passphrase="offline-passphrase",
        funder_address=Account.from_key(private_key).address.lower(),
        signature_type=0,
    )


def test_real_sdk_uses_isolated_transport_and_never_its_global_client(monkeypatch):
    native_transport = PolymarketSdkTransport
    captured, owned = [], []
    clock = [100.0]
    monkeypatch.setattr(bounded_http, "monotonic", lambda: clock[0])
    sdk_global = sdk_helpers._http_client

    def factory(**kwargs):
        def handle(request):
            captured.append(request)
            return httpx.Response(
                200,
                json={"success": True, "orderID": "0x" + "2" * 64, "status": "live"},
            )

        transport = native_transport(**kwargs, transport=httpx.MockTransport(handle))
        owned.append(transport)
        return transport

    def forbidden(*args, **kwargs):
        raise AssertionError("SDK global transport must not receive any request")

    monkeypatch.setattr(transport_module, "PolymarketSdkTransport", factory)
    monkeypatch.setattr(sdk_global, "request", forbidden)
    first = OfficialPolymarketV2Venue(_credentials(), timeout_seconds=1.5)
    second = OfficialPolymarketV2Venue(_credentials(), timeout_seconds=2.5)
    try:
        first._client.get_version = lambda: 2
        first._client.get_tick_size = lambda token: "0.01"
        now = int(time.time() * 1000)
        intent = PolymarketLiveOrderIntent(
            intent_id="sdk-transport-offline",
            bot_id="sdk-transport-offline",
            market_id="0x" + "1" * 64,
            token_id="1" * 40,
            symbol="BTC",
            outcome="Up",
            side="BUY",
            order_type="FAK",
            limit_price=Decimal("0.50"),
            quantity=Decimal("5"),
            fee_reserve_quote=Decimal("0.10"),
            created_at_ms=now,
            expires_at_ms=now + 120000,
        )
        prepared = first.prepare_order(
            intent, tick_size=Decimal("0.01"), neg_risk=False
        )
        checks = []

        def check_admission():
            checks.append("current")
            clock[0] += 0.125

        with order_dispatch_scope(check_admission) as admission:
            assert first.submit_order(prepared).accepted
            assert checks == ["current"] and not admission.rejected_before_transmission
        first._client._get(CLOB_BASE_URL + "/offline")
        first._client._delete(CLOB_BASE_URL + "/offline", data='{"id":"offline"}')
        assert [request.method for request in captured] == ["POST", "GET", "DELETE"]
        payload = json.loads(captured[0].content)
        assert payload["owner"] == "offline-api-key"
        assert payload["orderType"] == "FAK" and payload["deferExec"] is False
        assert "POLY_SIGNATURE" in captured[0].headers
        assert [request.extensions["timeout"]["read"] for request in captured] == [
            1.375,
            1.5,
            1.5,
        ]
        assert sdk_helpers._http_client is sdk_global
        first.close()
        assert owned[0]._client.is_closed and not owned[1]._client.is_closed
        second._client._get(CLOB_BASE_URL + "/offline")
        assert captured[-1].extensions["timeout"]["read"] == pytest.approx(2.5)
    finally:
        first.close()
        second.close()
    assert all(transport._client.is_closed for transport in owned)


@pytest.mark.parametrize("complete", [True, False])
def test_pinned_sdk_uses_the_same_budget_across_market_metadata_and_trade_pages(
    monkeypatch, complete
):
    from py_clob_client_v2.constants import END_CURSOR, INITIAL_CURSOR
    from py_clob_client_v2.endpoints import GET_CLOB_MARKET, TRADES
    from simple_ai_trading import bounded_http, polymarket_live_v2 as adapter

    tick = [100.0]
    calls = []
    market = "0x" + "1" * 64
    monkeypatch.setattr(adapter.time, "monotonic", lambda: tick[0])
    monkeypatch.setattr(bounded_http, "monotonic", lambda: tick[0])

    def handle(request):
        assert request.method == "GET"
        path = request.url.path
        cursor = request.url.params.get("next_cursor")
        calls.append((path, cursor, request.extensions["timeout"]["read"]))
        if path == GET_CLOB_MARKET + market:
            tick[0] += 0.25
            return httpx.Response(
                200,
                json={
                    "c": market,
                    "t": [{"t": "1" * 40, "o": "Up"}],
                    "mos": 5,
                    "mts": 0.01,
                    "fd": {"r": 0.07, "e": 1, "to": True},
                },
            )
        if path == TRADES:
            assert request.url.params["market"] == market
            assert "POLY_SIGNATURE" in request.headers
            tick[0] += 0.25
            page = {
                "next_cursor": "page-two" if cursor == INITIAL_CURSOR else END_CURSOR
            }
            if complete or cursor == INITIAL_CURSOR:
                page["data"] = []
            return httpx.Response(200, json=page)
        assert path == "/offline"
        return httpx.Response(200, json={})

    monkeypatch.setattr(
        transport_module,
        "PolymarketSdkTransport",
        lambda **settings: PolymarketSdkTransport(
            **settings, transport=httpx.MockTransport(handle)
        ),
    )
    venue = OfficialPolymarketV2Venue(_credentials(), timeout_seconds=1)
    try:
        if complete:
            assert (
                venue.fills_for_orders(("0x" + "2" * 64,), market_ids=(market,)) == ()
            )
        else:
            with pytest.raises(ValueError, match="trade page data is invalid"):
                venue.fills_for_orders(("0x" + "2" * 64,), market_ids=(market,))
        assert venue._client._get(CLOB_BASE_URL + "/offline") == {}
        assert calls == [
            (GET_CLOB_MARKET + market, None, 1.0),
            (TRADES, INITIAL_CURSOR, 0.75),
            (TRADES, "page-two", 0.5),
            ("/offline", None, 1.0),
        ]
    finally:
        venue.close()


@pytest.mark.parametrize(
    ("scenario", "error", "message"),
    [
        ("complete", None, ""),
        ("repeated", PolymarketLiveBlocked, "repeated a cursor"),
        ("bounded", PolymarketLiveBlocked, "exceeded its bound"),
        ("invalid-cursor", ValueError, "open-order page is invalid"),
        ("invalid-rows", ValueError, "open-order page is invalid"),
        ("duplicate", ValueError, "contains duplicates"),
    ],
)
def test_pinned_sdk_open_orders_require_complete_bounded_pages(
    monkeypatch, scenario, error, message
):
    from py_clob_client_v2.constants import END_CURSOR, INITIAL_CURSOR
    from py_clob_client_v2.endpoints import ORDERS
    from simple_ai_trading import bounded_http, polymarket_live_v2 as adapter

    credentials = _credentials()
    tick = [100.0]
    calls = []
    first, second = ("0x" + digit * 64 for digit in ("1", "2"))
    row = {
        "id": first,
        "market": "0x" + "3" * 64,
        "asset_id": "4" * 40,
        "maker_address": credentials.funder_address,
        "side": "BUY",
        "order_type": "GTC",
        "price": "0.5",
        "status": "LIVE",
        "original_size": "5",
    }
    monkeypatch.setattr(adapter.time, "monotonic", lambda: tick[0])
    monkeypatch.setattr(bounded_http, "monotonic", lambda: tick[0])
    monkeypatch.setattr(adapter, "_MAX_AUTHENTICATED_READ_PAGES", 2)

    def handle(request):
        assert request.method == "GET"
        path = request.url.path
        cursor = request.url.params.get("next_cursor")
        calls.append((path, cursor, request.extensions["timeout"]["read"]))
        if path == "/offline":
            return httpx.Response(200, json={})
        assert path == ORDERS and "POLY_SIGNATURE" in request.headers
        tick[0] += 0.25
        if cursor == INITIAL_CURSOR:
            return httpx.Response(200, json={"data": [row], "next_cursor": "page-two"})
        assert cursor == "page-two" and len(calls) == 2
        following = {
            "repeated": INITIAL_CURSOR,
            "bounded": "page-three",
            "invalid-cursor": " ",
        }.get(scenario, END_CURSOR)
        page = {"next_cursor": following}
        if scenario != "invalid-rows":
            page["data"] = [{**row, "id": first if scenario == "duplicate" else second}]
        return httpx.Response(200, json=page)

    monkeypatch.setattr(
        transport_module,
        "PolymarketSdkTransport",
        lambda **settings: PolymarketSdkTransport(
            **settings, transport=httpx.MockTransport(handle)
        ),
    )
    venue = OfficialPolymarketV2Venue(credentials, timeout_seconds=1)
    try:
        if error is None:
            assert tuple(order.order_id for order in venue.open_orders()) == (
                first,
                second,
            )
        else:
            with pytest.raises(error, match=message):
                venue.open_orders()
        assert venue._client._get(CLOB_BASE_URL + "/offline") == {}
        assert calls == [
            (ORDERS, INITIAL_CURSOR, 1.0),
            (ORDERS, "page-two", 0.75),
            ("/offline", None, 1.0),
        ]
    finally:
        venue.close()


def _resting_stop_order(ledger, order_id):
    now = int(time.time() * 1_000)
    intent = PolymarketLiveOrderIntent(
        intent_id="offline-stop-intent",
        bot_id="offline-stop-bot",
        market_id="0x" + "3" * 64,
        token_id="4" * 40,
        symbol="BTC",
        outcome="Up",
        side="BUY",
        order_type="GTD",
        limit_price=Decimal("0.5"),
        quantity=Decimal("5"),
        fee_reserve_quote=Decimal("0"),
        created_at_ms=now,
        expires_at_ms=now + 200_000,
    )
    prepared = PolymarketPreparedOrder(intent, order_id, intent.metadata, object())
    ledger.reserve_submission(
        prepared, observed_at_ms=now, expected_revision=ledger.revision()
    )
    ledger.transition(
        intent.intent_id,
        expected_states=("prepared",),
        state="live",
        observed_at_ms=now,
    )
    return intent


@pytest.mark.parametrize(
    "outcome", ["flat", "late-public", "late-cancel", "late-exact", "sdk-error"]
)
def test_stop_shares_one_cutoff_across_signed_and_public_reads(
    monkeypatch, tmp_path, outcome
):
    from py_clob_client_v2.constants import END_CURSOR
    from py_clob_client_v2.endpoints import GET_ORDER, ORDERS

    tick = [100.0]
    calls = []
    order_id = "0x" + "1" * 64

    def clock():
        return tick[0]

    monkeypatch.setattr(time, "monotonic", clock)
    monkeypatch.setattr(bounded_http, "monotonic", clock)

    def handle(request):
        assert request.method == "GET"
        path = request.url.path
        calls.append((path, request.extensions["timeout"]["read"]))
        if path == "/offline":
            return httpx.Response(200, json={})
        if path == GET_ORDER + order_id:
            assert outcome == "late-exact" and "POLY_SIGNATURE" in request.headers
            tick[0] += 0.75
            return httpx.Response(200, json={})
        assert path == ORDERS and "POLY_SIGNATURE" in request.headers
        tick[0] += 1 if outcome == "late-cancel" else 0.25
        if outcome == "sdk-error":
            return httpx.Response(429, json={"error": "offline limit"})
        return httpx.Response(200, json={"data": [], "next_cursor": END_CURSOR})

    class PublicSession:
        closed = False

        def get(self, url, *, params, timeout):
            assert url == POLYMARKET_DATA_POSITIONS_URL
            assert params["offset"] == 0
            calls.append(("positions", timeout))
            tick[0] += 0.75 if outcome == "late-public" else 0.25
            return httpx.Response(200, json=[], request=httpx.Request("GET", url))

        def close(self):
            self.closed = True

    monkeypatch.setattr(
        transport_module,
        "PolymarketSdkTransport",
        lambda **settings: PolymarketSdkTransport(
            **settings, transport=httpx.MockTransport(handle)
        ),
    )
    ledger_path = tmp_path / "stop.sqlite3"
    control = PolymarketRuntimeControl(ledger_path)
    control.provision_storage()
    ledger = PolymarketLiveOrderLedger(ledger_path)
    if outcome in {"late-cancel", "late-exact"}:
        intent = _resting_stop_order(ledger, order_id)
    session = PublicSession()
    venue = OfficialPolymarketV2Venue(
        _credentials(), session=session, timeout_seconds=5
    )
    coordinator = PolymarketLiveCoordinator(
        venue,
        ledger,
        risk_limits=PolymarketLiveRiskLimits(
            Decimal("10"), Decimal("20"), Decimal("50"), 2
        ),
    )
    try:
        settings = {
            "coordinator": coordinator,
            "ledger": ledger,
            "timeout_seconds": 1,
            "monotonic": clock,
            "runtime_control": control,
        }
        if outcome == "sdk-error":
            with pytest.raises(PolyApiException, match="offline limit"):
                stop_owned_polymarket_exposure(**settings)
        else:
            payload, status = stop_owned_polymarket_exposure(**settings)
            assert status == (0 if outcome == "flat" else 2)
            assert payload["completed"] is (outcome == "flat")
            assert payload["reason"] == ("" if outcome == "flat" else "stop_timeout")
            assert payload["cancelled_order_ids"] == []
            assert payload["submitted_close_intent_ids"] == []
        expected = [(ORDERS, 1.0)]
        if outcome in {"flat", "late-public"}:
            expected.append(("positions", 0.75))
        if outcome == "late-exact":
            expected.append((GET_ORDER + order_id, 0.75))
        if outcome in {"late-cancel", "late-exact"}:
            assert ledger.record(intent.intent_id).state == "live"
        assert venue._client._get(CLOB_BASE_URL + "/offline") == {}
        assert calls == [*expected, ("/offline", 5.0)]
    finally:
        venue.close()
    assert session.closed


@pytest.mark.parametrize(
    "outcome",
    ["late-reservation", "late-signature", "late-ack", "ambiguous", "unproved"],
)
def test_stop_cancel_checks_cutoff_before_transmission_and_retains_outcomes(
    monkeypatch, tmp_path, outcome
):
    from py_clob_client_v2.constants import END_CURSOR
    from py_clob_client_v2.endpoints import CANCEL_ORDERS, ORDERS

    tick = [100.0]
    calls = []
    order_id = "0x" + "1" * 64
    credentials = _credentials()
    ledger_path = tmp_path / "stop.sqlite3"
    control = PolymarketRuntimeControl(ledger_path)
    control.provision_storage()
    ledger = PolymarketLiveOrderLedger(ledger_path)
    intent = _resting_stop_order(ledger, order_id)

    def clock():
        return tick[0]

    monkeypatch.setattr(time, "monotonic", clock)
    monkeypatch.setattr(bounded_http, "monotonic", clock)

    def handle(request):
        method, path = request.method, request.url.path
        calls.append((method, path))
        assert "POLY_SIGNATURE" in request.headers
        if method == "GET":
            assert path == ORDERS
            tick[0] += 0.25
            order = {
                "id": order_id,
                "market": intent.market_id,
                "asset_id": intent.token_id,
                "maker_address": credentials.funder_address,
                "side": intent.side,
                "order_type": intent.order_type,
                "price": str(intent.limit_price),
                "status": "LIVE",
                "original_size": str(intent.quantity),
            }
            return httpx.Response(
                200, json={"data": [order], "next_cursor": END_CURSOR}
            )
        assert method == "DELETE" and path == CANCEL_ORDERS
        assert json.loads(request.content) == [order_id]
        if outcome == "ambiguous":
            raise httpx.ReadError("offline ambiguous cancellation", request=request)
        assert outcome == "late-ack"
        tick[0] += 1
        return httpx.Response(200, json={"canceled": [order_id], "not_canceled": {}})

    monkeypatch.setattr(
        transport_module,
        "PolymarketSdkTransport",
        lambda **settings: PolymarketSdkTransport(
            **settings, transport=httpx.MockTransport(handle)
        ),
    )

    class PublicSession:
        def get(self, *_args, **_kwargs):
            raise AssertionError("Stop began a new public read")

        def close(self):
            pass

    venue = OfficialPolymarketV2Venue(
        credentials, session=PublicSession(), timeout_seconds=5
    )
    try:
        if outcome == "late-reservation":
            transition = ledger.transition

            def slow_transition(*args, **kwargs):
                transition(*args, **kwargs)
                if kwargs["state"] == "cancel_pending":
                    tick[0] += 1

            monkeypatch.setattr(ledger, "transition", slow_transition)
        if outcome == "late-signature":
            make_headers = venue._client._l2_headers

            def slow_headers(method, *args, **kwargs):
                headers = make_headers(method, *args, **kwargs)
                if method == "DELETE":
                    tick[0] += 1
                return headers

            monkeypatch.setattr(venue._client, "_l2_headers", slow_headers)
        if outcome == "unproved":

            def without_proof(order_ids):
                assert order_ids == (order_id,)
                raise PolymarketOrderNotSent("fixture lacks transmission evidence")

            monkeypatch.setattr(venue, "cancel_orders", without_proof)

        coordinator = PolymarketLiveCoordinator(
            venue,
            ledger,
            risk_limits=PolymarketLiveRiskLimits(
                Decimal("10"), Decimal("20"), Decimal("50"), 2
            ),
        )
        settings = {
            "coordinator": coordinator,
            "ledger": ledger,
            "timeout_seconds": 1,
            "monotonic": clock,
            "runtime_control": control,
        }
        if outcome in {"ambiguous", "unproved"}:
            with pytest.raises(PolymarketLiveUnknownState, match="outcome is unknown"):
                stop_owned_polymarket_exposure(**settings)
            assert ledger.record(intent.intent_id).state == "cancel_unknown"
        else:
            payload, status = stop_owned_polymarket_exposure(**settings)
            assert status == 2 and payload["reason"] == "stop_timeout"
            assert payload["submitted_close_intent_ids"] == []
            record = ledger.record(intent.intent_id)
            if outcome == "late-ack":
                assert payload["cancelled_order_ids"] == [order_id]
                assert record.state == "cancelled"
            else:
                assert payload["cancelled_order_ids"] == []
                assert record.state == "live"
                assert record.failure_code == "cancel_deferred_stop_timeout"
        expected = [("GET", ORDERS)]
        if outcome in {"late-ack", "ambiguous"}:
            expected.append(("DELETE", CANCEL_ORDERS))
        assert calls == expected
        assert current_order_dispatch("DELETE") is None
    finally:
        venue.close()


@contextmanager
def _loopback_server(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        server.daemon_threads = True
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join(timeout=3)
            assert not thread.is_alive()


def test_owned_loopback_drip_exceeds_total_observed_deadline_without_idle_timeout():
    stopped, finished = Event(), Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            try:
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                for _ in range(100):
                    if stopped.wait(0.025):
                        break
                    self.wfile.write(b" ")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                finished.set()

    with _loopback_server(Handler) as origin:
        transport = PolymarketSdkTransport(
            base_url=origin, timeout_seconds=0.2, maximum_response_bytes=1024
        )
        try:
            transport._client.start(timeout_seconds=5)
            with pytest.raises(PolyApiException, match="response deadline exceeded"):
                transport.request("GET", origin + "/drip")
        finally:
            stopped.set()
            transport.close()
    assert finished.wait(timeout=3)


def test_owned_loopback_stop_budget_counts_startup_slot_wait(monkeypatch):
    from py_clob_client_v2.constants import END_CURSOR
    from py_clob_client_v2.endpoints import CLOSED_ONLY, ORDERS

    entered, release = Event(), Event()
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = self.path.partition("?")[0]
            paths.append(path)
            if path == CLOSED_ONLY:
                entered.set()
                if not release.wait(5):
                    return
                response = b'{"closed_only":false}'
            else:
                assert path == ORDERS
                response = json.dumps({"data": [], "next_cursor": END_CURSOR}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    with _loopback_server(Handler) as origin:
        venue_module = import_module("simple_ai_trading.polymarket_live_v2")
        monkeypatch.setattr(venue_module, "CLOB_BASE_URL", origin)
        venue = OfficialPolymarketV2Venue(_credentials(), timeout_seconds=5)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                startup = pool.submit(venue._client.get_closed_only_mode)
                try:
                    assert entered.wait(4)
                    with stop_budget_scope(time.monotonic() + 0.25, time.monotonic):
                        with pytest.raises(PolymarketStopTimedOut):
                            venue.open_orders()
                    assert paths == [CLOSED_ONLY]
                finally:
                    release.set()
                assert startup.result(timeout=3) == {"closed_only": False}
                assert venue.open_orders() == ()
                assert paths == [CLOSED_ONLY, ORDERS]
        finally:
            venue.close()


def test_owned_loopback_cancel_respects_admission_before_sending():
    from py_clob_client_v2.endpoints import CANCEL_ORDERS

    order_id = "0x" + "1" * 64
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_DELETE(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, request))
            response = json.dumps({"canceled": request, "not_canceled": {}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    def deny():
        raise TimeoutError("offline cancellation cutoff")

    with _loopback_server(Handler) as origin:
        endpoint = origin + CANCEL_ORDERS
        transport = PolymarketSdkTransport(
            base_url=origin, timeout_seconds=2, maximum_response_bytes=1024
        )
        try:
            transport._client.start(timeout_seconds=5)
            with order_dispatch_scope(deny, method="DELETE") as admission:
                with pytest.raises(PolymarketOrderNotSent):
                    transport.request("DELETE", endpoint, data=[order_id])
                assert admission.rejected_before_transmission
                assert not requests
            response = transport.request("DELETE", endpoint, data=[order_id])
            assert response == {"canceled": [order_id], "not_canceled": {}}
            assert requests == [(CANCEL_ORDERS, [order_id])]
        finally:
            transport.close()


def test_owned_write_queue_finishes_at_stop_admission_cutoff(monkeypatch):
    from py_clob_client_v2.endpoints import CANCEL_ORDERS, CLOSED_ONLY

    entered, release = Event(), Event()
    writes = []
    admitted_deadline = []
    order_id = "0x" + "1" * 64

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body):
            payload = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            assert self.path == CLOSED_ONLY
            entered.set()
            if release.wait(5):
                self.reply({"closed_only": False})

        def do_DELETE(self):
            assert self.path == CANCEL_ORDERS
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received_at = time.monotonic()
            writes.append((request, received_at))
            time.sleep(max(0.0, admitted_deadline[0] - received_at) + 0.05)
            self.reply({"canceled": request, "not_canceled": {}})

    with _loopback_server(Handler) as origin:
        venue_module = import_module("simple_ai_trading.polymarket_live_v2")
        monkeypatch.setattr(venue_module, "CLOB_BASE_URL", origin)
        venue = OfficialPolymarketV2Venue(_credentials(), timeout_seconds=5)
        try:

            def cancel_with_stop_cutoff():
                with stop_budget_scope(time.monotonic() + 0.25, time.monotonic):
                    check = current_stop_check()
                    assert check is not None
                    with order_dispatch_scope(check, method="DELETE") as admission:
                        with pytest.raises(PolymarketOrderNotSent):
                            venue.cancel_orders([order_id])
                    return admission.rejected_before_transmission

            with ThreadPoolExecutor(max_workers=2) as pool:
                startup = pool.submit(venue._client.get_closed_only_mode)
                try:
                    assert entered.wait(4)
                    queued = pool.submit(cancel_with_stop_cutoff)
                    assert queued.result(timeout=1)
                    assert writes == []
                finally:
                    release.set()
                assert startup.result(timeout=3) == {"closed_only": False}
                deadline = time.monotonic() + 1
                admitted_deadline.append(deadline)
                with stop_budget_scope(deadline, time.monotonic):
                    check = current_stop_check()
                    assert check is not None
                    with order_dispatch_scope(check, method="DELETE") as admission:
                        receipt = venue.cancel_orders([order_id])
                    assert time.monotonic() >= deadline
                assert receipt.cancelled_order_ids == (order_id,)
                assert not admission.rejected_before_transmission
                assert len(writes) == 1
                assert writes[0][0] == [order_id] and writes[0][1] < deadline
        finally:
            venue.close()


def test_owned_stop_dispatch_cold_start_uses_admission_cutoff(monkeypatch, tmp_path):
    from py_clob_client_v2.endpoints import CANCEL_ORDERS

    socket_open = tmp_path / "socket-open"
    script = """
from pathlib import Path
import sys
import time

sys.path.insert(0, sys.argv[1])
from simple_ai_trading.owned_worker_channel import read_bootstrap

connection, _ = read_bootstrap(int(sys.argv[2]), 16 * 1024)
with connection:
    Path(sys.argv[3]).touch()
    time.sleep(60)
"""
    monkeypatch.setattr(
        transport_module.PolymarketHttpProcess,
        "_command",
        lambda _self, descriptor: isolated_worker_script(
            script, str(descriptor), str(socket_open)
        ),
    )
    origin = "http://127.0.0.1:1"
    transport = PolymarketSdkTransport(
        base_url=origin, timeout_seconds=5, maximum_response_bytes=1024
    )
    try:
        with stop_budget_scope(time.monotonic() + 2, time.monotonic):
            check = current_stop_check()
            assert check is not None
            with order_dispatch_scope(check, method="DELETE") as admission:
                with pytest.raises(PolymarketOrderNotSent):
                    transport.request(
                        "DELETE", origin + CANCEL_ORDERS, data=["synthetic"]
                    )
            assert admission.rejected_before_transmission
        assert socket_open.exists()
        assert transport._client._process is None
    finally:
        transport.close()


def test_owned_http_counts_serialization_before_waiting_for_capacity(monkeypatch):
    worker = import_module("simple_ai_trading.owned_http_process")
    origin = "http://127.0.0.1:1"
    transport = worker.OwnedHttpProcess(
        base_url=origin, timeout_seconds=1, maximum_response_bytes=1024
    )
    tick = [100.0]
    encode = worker._encode

    def slow_encode(*args):
        result = encode(*args)
        tick[0] += 1
        return result

    monkeypatch.setattr(worker, "monotonic", lambda: tick[0])
    monkeypatch.setattr(worker, "_encode", slow_encode)
    transport._exchange = object()
    try:
        with pytest.raises(bounded_http.HttpTransportError) as error:
            transport.request("GET", origin + "/synthetic")
        assert error.value.detail == "HTTP transport capacity deadline exceeded"
        assert transport._process is None
    finally:
        transport.close()


def test_cancelled_sdk_construction_closes_both_owned_clients(monkeypatch):
    import py_clob_client_v2
    from simple_ai_trading import polymarket_live_v2 as venue_module

    native_transport = PolymarketSdkTransport
    native_session = venue_module._public_session
    owned, sessions = [], []

    def factory(**kwargs):
        result = native_transport(
            **kwargs, transport=httpx.MockTransport(lambda r: None)
        )
        owned.append(result)
        return result

    def session_factory(**kwargs):
        session = native_session(**kwargs)
        close = session.close
        session.was_closed = False

        def tracked_close():
            session.was_closed = True
            close()

        session.close = tracked_close
        sessions.append(session)
        return session

    def cancelled(*args, **kwargs):
        raise KeyboardInterrupt("offline construction cancelled")

    monkeypatch.setattr(transport_module, "PolymarketSdkTransport", factory)
    monkeypatch.setattr(venue_module, "_public_session", session_factory)
    monkeypatch.setattr(py_clob_client_v2.ClobClient, "__init__", cancelled)
    with pytest.raises(KeyboardInterrupt, match="construction cancelled"):
        OfficialPolymarketV2Venue(_credentials())
    assert len(owned) == len(sessions) == 1
    assert owned[0]._client.is_closed and sessions[0].was_closed


def test_venue_close_attempts_public_session_after_sdk_close_failure():
    class FailingClient:
        def close(self):
            raise RuntimeError("offline SDK cleanup failed")

    class Session:
        closed = False

        def close(self):
            self.closed = True

    session = Session()
    venue = OfficialPolymarketV2Venue(
        _credentials(), client=FailingClient(), session=session
    )
    with pytest.raises(RuntimeError, match="SDK cleanup failed"):
        venue.close()
    assert session.closed
