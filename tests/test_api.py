from __future__ import annotations

import pytest

from simple_ai_trading.api import BinanceAPIError, BinanceClient
from simple_ai_trading.api import SymbolConstraints


@pytest.mark.parametrize(
    "options", [{"max_calls_per_minute": "invalid"}, {"max_retries": "invalid"}]
)
def test_invalid_client_scalars_do_not_allocate_a_session(monkeypatch, options):
    from unittest.mock import Mock
    from simple_ai_trading import api

    factory = Mock(
        side_effect=AssertionError("invalid scalar must precede resource allocation")
    )
    monkeypatch.setattr(api.requests, "Session", factory)
    with pytest.raises(TypeError):
        BinanceClient("offline-key", "offline-secret", **options)
    factory.assert_not_called()


@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError])
def test_interrupted_client_session_setup_closes_owned_session(monkeypatch, failure):
    from unittest.mock import Mock
    from simple_ai_trading import api

    session = Mock()
    session.headers.update.side_effect = failure()
    monkeypatch.setattr(api.requests, "Session", Mock(return_value=session))
    with pytest.raises(failure):
        BinanceClient("offline-key", "offline-secret")
    session.close.assert_called_once()


def test_futures_leverage_bracket_parsing(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")
    calls: list[tuple[str, str]] = []

    def fake_request(method: str, path: str, params=None, signed: bool = False):
        calls.append((method, path))
        if path == "/fapi/v1/leverageBracket":
            return [
                {"symbol": "BTCUSDC", "brackets": [{"initialLeverage": "3", "maxLeverage": "75"}]},
            ]
        if path == "/fapi/v1/leverage":
            return {"symbol": params["symbol"], "leverage": params["leverage"]}
        raise AssertionError(f"unexpected endpoint: {path}")

    monkeypatch.setattr(client, "_request", fake_request)
    assert client.get_max_leverage("BTCUSDC") == 20
    response = client.set_leverage("BTCUSDC", 100)
    assert response["leverage"] == 20
    assert calls == [
        ("GET", "/fapi/v1/leverageBracket"),
        ("GET", "/fapi/v1/leverageBracket"),
        ("POST", "/fapi/v1/leverage"),
    ]


def test_futures_leverage_brackets_are_notional_aware(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")
    leverage_posts: list[int] = []

    def fake_request(method: str, path: str, params=None, signed: bool = False):
        if path == "/fapi/v1/leverageBracket":
            assert params["symbol"] == "BTCUSDC"
            return {
                "symbol": "BTCUSDC",
                "brackets": [
                    {"initialLeverage": "50", "notionalFloor": "0", "notionalCap": "1000"},
                    {"initialLeverage": "10", "notionalFloor": "1000", "notionalCap": "5000"},
                    {"initialLeverage": "5", "notionalFloor": "5000", "notionalCap": "10000"},
                ],
            }
        if path == "/fapi/v1/leverage":
            leverage_posts.append(params["leverage"])
            return {"symbol": params["symbol"], "leverage": params["leverage"]}
        raise AssertionError(f"unexpected endpoint: {path}")

    monkeypatch.setattr(client, "_request", fake_request)

    assert client.get_max_leverage_for_notional("BTCUSDC", 500.0) == 20
    assert client.get_max_leverage_for_notional("BTCUSDC", 2_500.0) == 10
    assert client.get_max_leverage_for_notional("BTCUSDC", 15_000.0) == 5
    assert client.set_leverage("BTCUSDC", 20, notional=2_500.0)["leverage"] == 10
    assert leverage_posts == [10]


def test_spot_leverage_methods_rejected() -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="spot")
    assert client.get_max_leverage("BTCUSDC") == 1
    with pytest.raises(BinanceAPIError):
        client.set_leverage("BTCUSDC", 10)


def test_symbol_constraints_and_normalize_quantity(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")

    def fake_request(method: str, path: str, params=None, signed: bool = False):
        if path == "/fapi/v1/exchangeInfo":
            return {
                "symbols": [
                    {
                        "symbol": "BTCUSDC",
                        "filters": [
                            {"filterType": "LOT_SIZE", "minQty": "0.001", "maxQty": "5", "stepSize": "0.001"},
                            {"filterType": "NOTIONAL", "minNotional": "10", "maxNotional": "3000"},
                        ],
                    }
                ]
            }
        raise AssertionError(f"unexpected endpoint: {path}")

    monkeypatch.setattr(client, "_request", fake_request)
    constraints = client.get_symbol_constraints("BTCUSDC")
    assert constraints == SymbolConstraints(
        symbol="BTCUSDC",
        min_qty=0.001,
        max_qty=5.0,
        step_size=0.001,
        min_notional=10.0,
        max_notional=3000.0,
    )

    normalized, parsed = client.normalize_quantity("BTCUSDC", 0.0004)
    assert normalized == 0.0
    assert parsed == constraints

    normalized, parsed = client.normalize_quantity("BTCUSDC", 3.2)
    assert normalized == 3.2
    assert parsed == constraints

    normalized, parsed = client.normalize_quantity("BTCUSDC", 10.0)
    assert normalized == 5.0
    assert parsed == constraints


def test_request_signed_requires_credentials() -> None:
    client = BinanceClient(api_key="", api_secret="", market_type="spot")

    with pytest.raises(BinanceAPIError, match="signed endpoint requires api_key/api_secret"):
        client._request("POST", "/api/v3/order", {"symbol": "BTCUSDC"}, signed=True)


def test_request_supports_unsigned_and_signed_paths(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures", recv_window_ms=12345)
    calls: list[tuple[str, str, dict]] = []

    class Response:
        status_code = 200
        text = ""

        def json(self):
            return {}

    def fake_request(method: str, url: str, params=None, timeout=None, headers=None):
        calls.append((method, url.split("?")[0], params or {}))
        if "?" in url:
            assert "signature=" in url
            assert "recvWindow=12345" in url
        return Response()

    monkeypatch.setattr(client.session, "request", fake_request)
    client._request("GET", "/fapi/v1/time", {"symbol": "BTCUSDC"})
    client._request("POST", "/fapi/v1/order", {"symbol": "BTCUSDC"}, signed=True)
    assert len(calls) == 2
    assert calls[0][0] == "GET"
    assert calls[0][1] == "https://testnet.binancefuture.com/fapi/v1/time"
    assert calls[1][1] == "https://testnet.binancefuture.com/fapi/v1/order"


def test_futures_commission_rate_is_symbol_specific_and_signed(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")

    def fake_request(method: str, path: str, params=None, signed: bool = False):
        assert (method, path, params, signed) == (
            "GET",
            "/fapi/v1/commissionRate",
            {"symbol": "BTCUSDT"},
            True,
        )
        return {
            "symbol": "BTCUSDT",
            "makerCommissionRate": "0.0002",
            "takerCommissionRate": "0.0004",
            "rpiCommissionRate": "0.00005",
        }

    monkeypatch.setattr(client, "_request", fake_request)
    rates = client.get_commission_rates("btcusdt")
    assert rates.market_type == "futures"
    assert rates.maker_bps == pytest.approx(2.0)
    assert rates.taker_bps == pytest.approx(4.0)
    assert rates.rpi_bps == pytest.approx(0.5)


def test_spot_commission_rate_includes_special_tax_and_worst_side(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="spot")

    def fake_request(method: str, path: str, params=None, signed: bool = False):
        assert (method, path, params, signed) == (
            "GET",
            "/api/v3/account/commission",
            {"symbol": "BTCUSDT"},
            True,
        )
        return {
            "symbol": "BTCUSDT",
            "standardCommission": {
                "maker": "0.0008",
                "taker": "0.0010",
                "buyer": "0.0001",
                "seller": "0.0002",
            },
            "specialCommission": {
                "maker": "0.0000",
                "taker": "0.0001",
                "buyer": "0.0000",
                "seller": "0.0001",
            },
            "taxCommission": {
                "maker": "0.00001",
                "taker": "0.00002",
                "buyer": "0.00001",
                "seller": "0.00003",
            },
        }

    monkeypatch.setattr(client, "_request", fake_request)
    rates = client.get_commission_rates("BTCUSDT")
    assert rates.market_type == "spot"
    assert rates.maker_bps == pytest.approx(11.4)
    assert rates.taker_bps == pytest.approx(14.5)


def test_commission_rate_rejects_malformed_or_wrong_symbol_payload(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")
    monkeypatch.setattr(
        client,
        "_request",
        lambda *_args, **_kwargs: {
            "symbol": "ETHUSDT",
            "makerCommissionRate": "0.0002",
            "takerCommissionRate": "0.0004",
        },
    )
    with pytest.raises(BinanceAPIError, match="Unexpected symbol"):
        client.get_commission_rates("BTCUSDT")

    monkeypatch.setattr(
        client,
        "_request",
        lambda *_args, **_kwargs: {
            "symbol": "BTCUSDT",
            "makerCommissionRate": "0.0002",
            "takerCommissionRate": "not-a-rate",
        },
    )
    with pytest.raises(BinanceAPIError, match="takerCommissionRate"):
        client.get_commission_rates("BTCUSDT")


def test_quantize_and_parse_filter_handle_invalid_inputs() -> None:
    assert BinanceClient._quantize_to_step(1.23, 0.0) == 1.23
    assert BinanceClient._quantize_to_step(1.23, -1.0) == 1.23
    assert BinanceClient._quantize_to_step(1.23, float("nan")) == 0.0

    assert BinanceClient._parse_filter([1, {"filterType": "X", "v": 1}, {"filterType": "Y"}], "Y") == {"filterType": "Y"}


def test_get_symbol_constraints_handles_non_list_filters_and_allocation_fallbacks(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")

    def fake_request(method: str, path: str, params=None, signed: bool = False):
        assert path == "/fapi/v1/exchangeInfo"
        return {"symbols": [{"symbol": "BTCUSDC", "filters": {"bad": 1}}]}

    monkeypatch.setattr(client, "_request", fake_request)
    with pytest.raises(BinanceAPIError, match="Unexpected symbol filters"):
        client.get_symbol_constraints("BTCUSDC")


def test_get_symbol_constraints_supports_market_lot_and_notional_fallbacks(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")

    def fake_request(method: str, path: str, params=None, signed: bool = False):
        if path == "/fapi/v1/exchangeInfo":
            return {
                "symbols": [
                    {
                        "symbol": "BTCUSDC",
                        "filters": [
                            {"filterType": "LOT_SIZE", "minQty": "0.001", "maxQty": "5", "stepSize": "0.001"},
                            {"filterType": "MARKET_LOT_SIZE", "minQty": "0.002", "maxQty": "3", "stepSize": "0.005"},
                            {"filterType": "MIN_NOTIONAL", "minNotional": "15"},
                        ]
                    }
                ]
            }
        raise AssertionError

    monkeypatch.setattr(client, "_request", fake_request)
    constraints = client.get_symbol_constraints("BTCUSDC")
    assert constraints.min_qty == 0.002
    assert constraints.max_qty == 3.0
    assert constraints.step_size == 0.005
    assert constraints.min_notional == 15.0
    assert constraints.max_notional == 0.0


def test_get_symbol_constraints_falls_back_to_market_lot_notional(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")

    def fake_request(method: str, path: str, params=None, signed: bool = False):
        if path == "/fapi/v1/exchangeInfo":
            return {
                "symbols": [
                    {
                        "symbol": "BTCUSDC",
                        "filters": [
                            {"filterType": "LOT_SIZE", "minQty": "0.1", "maxQty": "2", "stepSize": "0.1"},
                            {"filterType": "NOTIONAL", "minNotional": "5"},
                        ]
                    }
                ]
            }
        raise AssertionError

    monkeypatch.setattr(client, "_request", fake_request)
    constraints = client.get_symbol_constraints("BTCUSDC")
    assert constraints.min_qty == 0.1
    assert constraints.max_qty == 2.0
    assert constraints.max_notional == 0.0


def test_get_klines_rejects_bad_symbol_and_payload_shape(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s")
    with pytest.raises(BinanceAPIError, match="Symbol is required"):
        client.get_klines("", "15m")

    def bad_payload(method, path, params=None, signed=False):
        return {"symbol": "BTCUSDC"}

    monkeypatch.setattr(client, "_request", bad_payload)
    with pytest.raises(BinanceAPIError, match="Unexpected kline payload"):
        client.get_klines("BTCUSDC", "15m", limit=1)

    def short_row(method, path, params=None, signed=False):
        return [[1, "100", "101", "99", "100", "1"]]

    monkeypatch.setattr(client, "_request", short_row)
    with pytest.raises(BinanceAPIError, match="Unexpected kline row"):
        client.get_klines("BTCUSDC", "15m", limit=1)


@pytest.mark.parametrize("market_type", ["spot", "futures"])
def test_get_klines_retains_exact_trade_counts(
    monkeypatch: pytest.MonkeyPatch, market_type: str
) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type=market_type)
    row = [1000, "100", "101", "99", "100", "1", 1999, "100", "9007199254740993.0"]
    monkeypatch.setattr(client, "_request", lambda *_args, **_kwargs: [row])

    candles = client.get_klines("BTCUSDC", "15m", limit=1)

    assert candles[0].trade_count == 9_007_199_254_740_993
    assert candles[0].open_time == 1000
    assert candles[0].close_time == 1999


@pytest.mark.parametrize(
    ("index", "invalid", "field"),
    [
        pytest.param(1, True, "open", id="boolean-open"),
        pytest.param(5, 10**400, "volume", id="overflowing-volume"),
        pytest.param(7, "NaN", "quote_volume", id="nonfinite-quote"),
        pytest.param(7, None, "quote_volume", id="null-quote"),
        pytest.param(9, False, "taker_buy_base_volume", id="boolean-taker-base"),
        pytest.param(10, [], "taker_buy_quote_volume", id="list-taker-quote"),
    ],
)
def test_get_klines_rejects_malformed_native_amounts(
    monkeypatch: pytest.MonkeyPatch, index: int, invalid: object, field: str
) -> None:
    client = BinanceClient(api_key="k", api_secret="s")
    row: list[object] = [
        1000,
        "100",
        "101",
        "99",
        "100",
        "1",
        1999,
        "100",
        3,
        "0.5",
        "50",
    ]
    row[index] = invalid
    monkeypatch.setattr(client, "_request", lambda *_args, **_kwargs: [row])

    with pytest.raises(
        BinanceAPIError, match=f"Unexpected numeric value for kline {field}"
    ):
        client.get_klines("BTCUSDC", "15m", limit=1)


@pytest.mark.parametrize("legacy", [False, True])
def test_get_klines_keeps_valid_and_omitted_native_amounts(
    monkeypatch: pytest.MonkeyPatch, legacy: bool
) -> None:
    client = BinanceClient(api_key="k", api_secret="s")
    row = [1000, "100", "101", "99", "100", "1", 1999, "100", 3, "0.5", "50"]
    monkeypatch.setattr(
        client, "_request", lambda *_args, **_kwargs: [row[:7] if legacy else row]
    )

    (candle,) = client.get_klines("BTCUSDC", "15m", limit=1)

    assert candle.open == 100.0
    assert candle.volume == 1.0
    assert (
        candle.quote_volume,
        candle.trade_count,
        candle.taker_buy_base_volume,
        candle.taker_buy_quote_volume,
    ) == ((0.0, 0, 0.0, 0.0) if legacy else (100.0, 3, 0.5, 50.0))


def test_required_rest_price_and_commission_reject_booleans(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")
    response = {
        "symbol": "BTCUSDC",
        "price": True,
        "makerCommissionRate": "0.0002",
        "takerCommissionRate": False,
    }
    monkeypatch.setattr(client, "_request", lambda *_args, **_kwargs: response)

    with pytest.raises(
        BinanceAPIError, match="Unexpected numeric value for symbol price"
    ):
        client.get_symbol_price("BTCUSDC")
    with pytest.raises(
        BinanceAPIError, match="Unexpected numeric value for takerCommissionRate"
    ):
        client.get_commission_rates("BTCUSDC")


@pytest.mark.parametrize(
    ("index", "invalid", "field"),
    [(0, True, "open_time"), (6, 2**63, "close_time"), (8, "2.5", "trade_count")],
)
def test_get_klines_rejects_malformed_clock_and_count_fields(
    monkeypatch: pytest.MonkeyPatch, index: int, invalid: object, field: str
) -> None:
    client = BinanceClient(api_key="k", api_secret="s")
    row: list[object] = [1000, "100", "101", "99", "100", "1", 1999, "100", 3]
    row[index] = invalid
    monkeypatch.setattr(client, "_request", lambda *_args, **_kwargs: [row])

    with pytest.raises(
        BinanceAPIError, match=f"Unexpected numeric value for kline {field}"
    ):
        client.get_klines("BTCUSDC", "15m", limit=1)


def test_get_klines_passes_optional_range_filters(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s")
    started = {"value": False}

    def request(method, path, params=None, signed=False):
        if params is None:
            return []
        assert "startTime" in params
        assert "endTime" in params
        started["value"] = True
        return []

    monkeypatch.setattr(client, "_request", request)
    client.get_klines("BTCUSDC", "15m", start_time=111, end_time=222, limit=5)
    assert started["value"]


def test_exchange_info_helpers_and_symbol_price(monkeypatch) -> None:
    spot = BinanceClient(api_key="k", api_secret="s", market_type="spot", testnet=False)
    futures = BinanceClient(api_key="k", api_secret="s", market_type="futures", testnet=False)

    def request(method: str, path: str, params=None, signed: bool = False):
        if path == "/api/v3/time":
            return {"serverTime": 42}
        if path == "/api/v3/ticker/price":
            return {"symbol": params["symbol"], "price": "50000.0"}
        if path == "/fapi/v1/time":
            return {"serverTime": 77}
        if path == "/fapi/v1/ticker/price":
            return {"symbol": params["symbol"], "price": "50000.0"}
        raise AssertionError(path)

    monkeypatch.setattr(spot, "_request", request)
    assert spot.get_exchange_time() == {"serverTime": 42}
    assert isinstance(spot.get_symbol_price("BTCUSDC")[0], float)

    monkeypatch.setattr(futures, "_request", request)
    assert futures.get_exchange_time() == {"serverTime": 77}


def test_place_order_branches_and_leverage_clamping(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")

    call_log: list[tuple[str, str, dict]] = []

    class _FakeResponse:
        def __init__(self, params) -> None:
            self.status_code = 200
            self.params = params or {
                "symbol": "BTCUSDC",
                "side": "SELL",
                "type": "MARKET",
                "quantity": "0.1",
                "newClientOrderId": "sait-o-clamp",
            }
            self.text = '{"ok": true}'

        def json(self):
            return {
                "ok": True,
                **self.params,
                "orderId": 1,
                "clientOrderId": self.params.get("newClientOrderId"),
                "origQty": self.params.get("quantity"),
                "positionSide": "BOTH",
                "reduceOnly": False,
            }

    def request(method: str, url: str, params=None, timeout=None, headers=None):
        call_log.append((method, url, params or {}))
        return _FakeResponse(params)

    monkeypatch.setattr(client.session, "request", request)
    monkeypatch.setattr(client, "get_max_leverage", lambda _symbol: 2)

    result_dry = client.place_order(
        "BTCUSDC", "BUY", 0.123, dry_run=True, leverage=10.0
    )
    assert result_dry["dryRun"] is True
    assert result_dry["leverage"] == 10.0

    result_live = client.place_order(
        "BTCUSDC",
        "SELL",
        0.1,
        dry_run=False,
        leverage=10.0,
        client_order_id="sait-o-clamp",
    )
    assert result_live["ok"] is True
    assert call_log[-1][0] == "POST"
    assert "/fapi/v1/order" in call_log[-1][1]


def test_place_order_clamps_futures_leverage_by_notional_bracket(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")
    leverage_posts: list[int] = []
    order_posts = 0

    def fake_request(method: str, path: str, params=None, signed: bool = False):
        nonlocal order_posts
        if path == "/fapi/v1/leverageBracket":
            return [
                {
                    "symbol": "BTCUSDC",
                    "brackets": [
                        {
                            "initialLeverage": "20",
                            "notionalFloor": "0",
                            "notionalCap": "1000",
                        },
                        {
                            "initialLeverage": "8",
                            "notionalFloor": "1000",
                            "notionalCap": "10000",
                        },
                    ],
                }
            ]
        if path == "/fapi/v1/leverage":
            leverage_posts.append(params["leverage"])
            return {"symbol": params["symbol"], "leverage": params["leverage"]}
        if path == "/fapi/v1/order":
            order_posts += 1
            return {
                "ok": True,
                **params,
                "orderId": 1,
                "clientOrderId": params["newClientOrderId"],
                "origQty": params["quantity"],
                "status": "FILLED",
                "executedQty": params["quantity"],
                "positionSide": "BOTH",
                "reduceOnly": False,
            }
        raise AssertionError(f"unexpected endpoint: {path}")

    monkeypatch.setattr(client, "_request", fake_request)

    response = client.place_order(
        "BTCUSDC", "BUY", 0.1, dry_run=False, leverage=20.0, notional=2_500.0
    )

    assert response["status"] == "FILLED"
    assert leverage_posts == [8]
    assert order_posts == 1


def test_place_order_futures_open_fails_before_order_when_leverage_setup_fails(monkeypatch) -> None:
    client = BinanceClient(api_key="k", api_secret="s", market_type="futures")
    order_posts = 0

    def fake_request(method: str, path: str, params=None, signed: bool = False):
        nonlocal order_posts
        if path == "/fapi/v1/leverageBracket":
            return [{"symbol": "BTCUSDC", "brackets": [{"initialLeverage": "20"}]}]
        if path == "/fapi/v1/leverage":
            raise BinanceAPIError("leverage setup failed")
        if path == "/fapi/v1/order":
            order_posts += 1
            raise AssertionError("order must not submit after leverage setup fails")
        raise AssertionError(f"unexpected endpoint: {path}")

    monkeypatch.setattr(client, "_request", fake_request)

    with pytest.raises(BinanceAPIError, match="leverage setup failed"):
        client.place_order("BTCUSDC", "BUY", 0.1, dry_run=False, leverage=20.0, notional=2_500.0)

    assert order_posts == 0
