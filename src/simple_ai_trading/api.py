"""Binance HTTP client for free/public endpoints and constrained test trading calls."""

from __future__ import annotations

import json
import math
import re
import time
import hashlib
import hmac
import uuid
from decimal import Decimal, ROUND_DOWN, InvalidOperation
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, nullcontext
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Dict, List, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit

import requests

from .assets import MAX_AUTONOMOUS_LEVERAGE, is_supported_major_symbol
from .binance_api_contract import (
    BINANCE_FUTURES_LIVE as BINANCE_FUTURES_LIVE,
    BINANCE_SPOT_LIVE as BINANCE_SPOT_LIVE,
    BinanceAPIError as BinanceAPIError,
    default_base_url as _default_base_url,
)
from .binance_order_responses import (
    MarketOrderBinding,
    SpotQuoteOrderBinding,
    validate_queried_order,
)
from .binance_execution_scope import (
    BINANCE_FUTURES_DEMO,
    BINANCE_FUTURES_TESTNET,
    BINANCE_SPOT_DEMO,
    BINANCE_SPOT_TESTNET,
    BinanceExecutionScope,
    parse_execution_id,
)
from .market_data import Candle as Candle
from .market_data import parse_market_amount, parse_market_integer

_PUBLIC_CANDLE_ENDPOINT = {"spot": "/api/v3/klines", "futures": "/fapi/v1/klines"}
_PUBLIC_PRICE_ENDPOINT = {"spot": "/api/v3/ticker/price", "futures": "/fapi/v1/ticker/price"}
_MAX_FUTURES_LEVERAGE = int(MAX_AUTONOMOUS_LEVERAGE)
_RETRY_HTTP_STATUSES = {418, 429, 500, 502, 503, 504}
_RETRY_BAPI_CODES = {-1003, -1007}
_SENSITIVE_QUERY_FIELDS = {"signature", "timestamp", "recvWindow"}

JsonMap = dict[str, Any]

if TYPE_CHECKING:
    from .binance_spot_commissions import SpotCommissionSchedule
    from .types import RuntimeConfig


@dataclass(frozen=True)
class _PublicDecisionTransport:
    client: BinanceClient
    endpoints: frozenset[str]
    prepare: Callable[[], None]
    request: Callable[[str, dict, float], requests.Response]
    wait: Callable[[float], None]


_public_decision_transport: ContextVar[_PublicDecisionTransport | None] = ContextVar(
    "binance_public_decision_transport", default=None
)


@contextmanager
def _bind_public_decision_transport(transport: _PublicDecisionTransport):
    token = _public_decision_transport.set(transport)
    try:
        yield
    finally:
        _public_decision_transport.reset(token)


def _scope_kwargs(
    scope: BinanceExecutionScope | None,
) -> dict[str, BinanceExecutionScope]:
    return {} if scope is None else {"expected_scope": scope}


def _dispatch_kwargs(
    before_dispatch: Callable[[], None] | None,
) -> dict[str, Callable[[], None]]:
    return {} if before_dispatch is None else {"before_dispatch": before_dispatch}


def _extract_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    if not re.fullmatch(r"\d+(\.\d+)?", value.strip()):
        return None
    try:
        return max(0.0, float(value.strip()))
    except ValueError:
        return None


def _response_rate_limit_metadata(
    headers: Mapping[str, Any] | None,
) -> dict[str, object]:
    if not headers:
        return {"rate_limit_headers": {}}
    rate_limit_headers: dict[str, str] = {}
    retry_after = None
    for key, value in headers.items():
        header = str(key)
        normalized = header.lower()
        if normalized.startswith("x-mbx-used-weight") or normalized.startswith(
            "x-mbx-order-count"
        ):
            rate_limit_headers[header] = str(value)
        if normalized == "retry-after":
            retry_after = _extract_retry_after(str(value))
    metadata: dict[str, object] = {"rate_limit_headers": rate_limit_headers}
    if retry_after is not None:
        metadata["retry_after_seconds"] = float(retry_after)
    return metadata


def _redact_request_url(url: str) -> str:
    parts = urlsplit(url)
    if not parts.query:
        return parts.path or url
    query = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        query.append((key, "<redacted>" if key in _SENSITIVE_QUERY_FIELDS else value))
    return f"{parts.path}?{urlencode(query)}"


def _redact_sensitive_text(text: str, request_url: str | None = None) -> str:
    redacted = text
    if request_url:
        redacted = redacted.replace(request_url, _redact_request_url(request_url))
    for field in _SENSITIVE_QUERY_FIELDS:
        redacted = re.sub(
            rf"([?&]{re.escape(field)}=)[^&\s'\"<>)]*",
            r"\1<redacted>",
            redacted,
        )
    return redacted


def _normalized_host(url: str) -> str:
    return urlsplit(url).netloc.lower()


def classify_base_url(url: str) -> str:
    host = _normalized_host(url)
    if host in {
        _normalized_host(BINANCE_SPOT_TESTNET),
        _normalized_host(BINANCE_FUTURES_TESTNET),
    }:
        return "testnet"
    if host in {
        _normalized_host(BINANCE_SPOT_DEMO),
        _normalized_host(BINANCE_FUTURES_DEMO),
    }:
        return "demo"
    if host in {
        _normalized_host(BINANCE_SPOT_LIVE),
        _normalized_host(BINANCE_FUTURES_LIVE),
    }:
        return "live"
    return "custom"


def ensure_non_mainnet_base_url(url: str, *, testnet: bool, demo: bool) -> None:
    url = _validated_base_origin(url)
    classification = classify_base_url(url)
    if classification == "live" or ((testnet or demo) and classification == "custom"):
        raise BinanceAPIError(
            "Refusing non-mainnet runtime with unsafe Binance base URL. "
            "Remove BINANCE_*_BASE_URL overrides or use an official testnet/demo endpoint."
        )


def _validated_base_origin(url: str) -> str:
    """Require a transport origin, not URL components that can redirect signing."""
    invalid = "Refusing unsafe Binance base URL; use a bare HTTPS origin."
    if not isinstance(url, str) or any(
        c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url
    ):
        raise BinanceAPIError(invalid)
    try:
        parts = urlsplit(url)
        valid = (
            parts.scheme == "https"
            and bool(parts.hostname)
            and parts.username is None
            and parts.password is None
            and parts.path in {"", "/"}
            and not parts.query
            and not parts.fragment
            and "?" not in url
            and "#" not in url
            and "\\" not in url
        )
        # Accessing port also rejects malformed numeric ports before transport.
        _ = parts.port
    except ValueError:
        raise BinanceAPIError(invalid) from None
    if not valid:
        raise BinanceAPIError(invalid)
    return url.rstrip("/")


def _validated_client_order_id(value: str) -> str:
    """Reject ambiguous caller identities instead of changing their meaning."""
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 36
        or value != value.strip()
    ):
        raise BinanceAPIError(
            "client order ID must be a nonempty string of at most 36 characters "
            "without surrounding whitespace"
        )
    return value


@dataclass(frozen=True)
class SymbolConstraints:
    symbol: str
    min_qty: float
    max_qty: float
    step_size: float
    min_notional: float
    max_notional: float


@dataclass(frozen=True)
class CommissionRates:
    """Account- and symbol-specific commission rates returned by Binance."""

    symbol: str
    market_type: str
    maker_rate: float
    taker_rate: float
    source: str
    rpi_rate: float = 0.0

    @property
    def maker_bps(self) -> float:
        return self.maker_rate * 10_000.0

    @property
    def taker_bps(self) -> float:
        return self.taker_rate * 10_000.0

    @property
    def rpi_bps(self) -> float:
        return self.rpi_rate * 10_000.0


class BinanceClient:
    """Small HTTP client wrapping only the endpoints required by this tool."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        *,
        testnet: bool = True,
        demo: bool = False,
        market_type: str = "spot",
        timeout: int = 10,
        max_calls_per_minute: int = 1200,
        max_retries: int = 4,
        recv_window_ms: int = 5000,
    ):
        if market_type not in {"spot", "futures"}:
            raise ValueError("market_type must be 'spot' or 'futures'")

        self.api_key = api_key
        self.api_secret = api_secret.encode("utf-8")
        self.market_type = market_type
        self.testnet = bool(testnet)
        self.demo = bool(demo)
        self.base_url, self.api_prefix = _default_base_url(
            self.testnet, market_type, demo=self.demo
        )
        if self.testnet or self.demo:
            ensure_non_mainnet_base_url(
                self.base_url, testnet=self.testnet, demo=self.demo
            )
        self.timeout = timeout
        try:
            recv_window_ms = int(recv_window_ms)
        except (TypeError, ValueError):
            recv_window_ms = 5000
        self.recv_window_ms = max(1, min(60000, recv_window_ms))
        if max_calls_per_minute < 1:
            max_calls_per_minute = 1
        if max_calls_per_minute > 2000:
            max_calls_per_minute = 2000
        self._call_delay = 60.0 / max_calls_per_minute
        self._rate_limit_at: datetime = datetime.now(timezone.utc)
        self.max_retries = max(0, max_retries)
        self.last_request_info: Dict[str, object] = {
            "attempts": 0,
            "status": None,
            "retries": 0,
            "method": None,
            "path": None,
        }
        # Allocate the owned session only after scalar setup can no longer fail.
        # Cancellation during session configuration must release its adapters.
        session = requests.Session()
        try:
            # A redirect never grants permission to replay a signed write.
            session.max_redirects = 0
            session.headers.update({"User-Agent": "simple-ai-trading/0.1"})
        except BaseException:
            session.close()
            raise
        self.session = session

    def _record_request(
        self,
        attempt: int,
        response_status: int | None,
        method: str,
        path: str,
        url: str,
        last_error: str | None,
        response_headers: Mapping[str, Any] | None = None,
    ) -> None:
        self.last_request_info = {
            "attempts": attempt,
            "status": response_status,
            "retries": max(0, attempt - 1),
            "method": method,
            "path": path,
            "last_error": last_error,
            "url": _redact_request_url(url),
            **_response_rate_limit_metadata(response_headers),
        }

    def _throttle(self, wait: Callable[[float], None] | None = None) -> None:
        now = datetime.now(timezone.utc)
        min_interval = timedelta(seconds=self._call_delay)
        delay = (self._rate_limit_at - now).total_seconds()
        if delay > 0:
            (wait or time.sleep)(delay)
        self._rate_limit_at = datetime.now(timezone.utc) + min_interval

    @staticmethod
    def _is_retryable_code(raw_code: Any) -> bool:
        try:
            value = int(raw_code)
        except (TypeError, ValueError):
            return False
        return value in _RETRY_BAPI_CODES

    def _retry_delay(
        self,
        attempt: int,
        response_status: int | None,
        *,
        retry_after: float | None = None,
    ) -> float:
        if retry_after is not None:
            return min(60.0, max(0.0, retry_after))
        base = 0.5
        return min(30.0, base * (2 ** max(0, attempt)))

    def _ensure_signed_endpoint_allowed(self, base_url: str | None = None) -> None:
        origin = _validated_base_origin(self.base_url if base_url is None else base_url)
        if classify_base_url(origin) not in {"testnet", "demo"}:
            raise BinanceAPIError(
                "Signed Binance calls are disabled for mainnet/custom endpoints. "
                "Use the official testnet or demo endpoint."
            )

    def execution_scope(self) -> BinanceExecutionScope:
        """Capture a non-secret identity for a future durable signed operation."""
        origin = _validated_base_origin(self.base_url).lower()
        self._ensure_signed_endpoint_allowed(origin)
        if not self.api_secret:
            raise BinanceAPIError("signed endpoint requires api_key/api_secret")
        try:
            return BinanceExecutionScope.from_api_key(
                origin, self.market_type, self.api_key
            )
        except ValueError:
            raise BinanceAPIError("Binance execution scope is invalid") from None

    def _request(
        self,
        method: str,
        path: str,
        params: Mapping[str, Any] | None = None,
        signed: bool = False,
        *,
        expected_scope: BinanceExecutionScope | None = None,
        before_dispatch: Callable[[], None] | None = None,
    ) -> Any:
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            params = {}

        # Validate and use the same origin for every attempt of this operation.
        base_url = _validated_base_origin(self.base_url)
        if self.testnet or self.demo:
            ensure_non_mainnet_base_url(base_url, testnet=self.testnet, demo=self.demo)
        if (
            not isinstance(path, str)
            or not path.startswith("/")
            or path.startswith("//")
            or any(c in path for c in "?#\\")
            or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in path)
        ):
            raise BinanceAPIError(
                "Binance request path must be an absolute API path without URL components"
            )
        api_key, api_secret = self.api_key, self.api_secret
        if expected_scope is not None:
            try:
                actual_scope = BinanceExecutionScope.from_api_key(
                    base_url.lower(), self.market_type, api_key
                )
            except ValueError:
                raise BinanceAPIError("Binance execution scope is invalid") from None
            if not signed or actual_scope != expected_scope:
                raise BinanceAPIError(
                    "Binance execution scope differs from durable intent"
                )
        if signed:
            self._ensure_signed_endpoint_allowed(base_url)
        if before_dispatch is not None and (
            not signed or expected_scope is None or not callable(before_dispatch)
        ):
            raise BinanceAPIError("write admission requires an exact signed scope")

        public_transport = _public_decision_transport.get()
        if public_transport is not None and (
            public_transport.client is not self
            or signed
            or method.upper() != "GET"
            or path not in public_transport.endpoints
        ):
            public_transport = None
        retry_wait = time.sleep if public_transport is None else public_transport.wait

        # A failed response can follow an accepted write. The owning workflow
        # must reconcile the exact intent before deciding whether to resubmit.
        retry_budget = self.max_retries if method.upper() == "GET" else 0
        max_attempts = retry_budget + 1
        last_error = None
        response_status: int | None = None
        last_url: str | None = None

        for attempt in range(max_attempts):
            if public_transport is None:
                self._throttle()
            else:
                public_transport.prepare()
                self._throttle(public_transport.wait)
            if before_dispatch is not None:
                before_dispatch()

            if signed:
                if not api_key or not api_secret:
                    raise BinanceAPIError("signed endpoint requires api_key/api_secret")
                request_params = dict(params)
                request_params["timestamp"] = int(time.time() * 1000)
                request_params.setdefault("recvWindow", self.recv_window_ms)
                query = urlencode(sorted((k, v) for k, v in request_params.items()))
                signature = hmac.new(
                    api_secret, query.encode("utf-8"), hashlib.sha256
                ).hexdigest()
                query += f"&signature={signature}"
                url = f"{base_url}{path}?{query}"
                payload = None
            else:
                payload = dict(params)
                url = f"{base_url}{path}"
            last_url = url

            try:
                if public_transport is None:
                    response = self.session.request(
                        method,
                        url,
                        params=payload,
                        timeout=self.timeout,
                        # None explicitly removes any stale session-level key.
                        headers={"X-MBX-APIKEY": api_key if signed else None},
                    )
                else:
                    response = public_transport.request(url, payload, self.timeout)
            except requests.RequestException as err:
                last_error = _redact_sensitive_text(str(err), url)
                if attempt < retry_budget:
                    delay = self._retry_delay(attempt, response_status=response_status)
                    retry_wait(delay)
                    continue
                self._record_request(
                    attempt + 1, response_status, method, path, url, last_error
                )
                raise BinanceAPIError(f"Binance request failed: {last_error}") from err

            response_status = response.status_code
            response_headers = getattr(response, "headers", {}) or {}
            if response_status >= 400:
                retry_after = _extract_retry_after(response_headers.get("Retry-After"))
                response_text = _redact_sensitive_text(response.text, url)
                last_error = f"HTTP {response_status}: {response_text}"
                if response_status in _RETRY_HTTP_STATUSES and attempt < retry_budget:
                    delay = self._retry_delay(
                        attempt,
                        response_status=response_status,
                        retry_after=retry_after,
                    )
                    retry_wait(delay)
                    continue
                self._record_request(
                    attempt + 1,
                    response_status,
                    method,
                    path,
                    url,
                    last_error,
                    response_headers,
                )
                raise BinanceAPIError(
                    f"Binance returned {response.status_code}: {response_text}"
                )

            try:
                data = response.json()
            except json.JSONDecodeError as err:
                last_error = "Malformed response from Binance"
                if attempt < retry_budget:
                    delay = self._retry_delay(attempt, response_status=response_status)
                    retry_wait(delay)
                    continue
                self._record_request(
                    attempt + 1,
                    response_status,
                    method,
                    path,
                    url,
                    last_error,
                    response_headers,
                )
                raise BinanceAPIError("Malformed response from Binance") from err

            if isinstance(data, dict) and data.get("code") and data.get("msg"):
                if self._is_retryable_code(data.get("code")) and attempt < retry_budget:
                    code = data.get("code")
                    last_error = _redact_sensitive_text(
                        f"Binance API error {code}: {data['msg']}", url
                    )
                    delay = self._retry_delay(attempt, response_status=response_status)
                    retry_wait(delay)
                    continue
                api_error = _redact_sensitive_text(
                    f"Binance API error {data['code']}: {data['msg']}",
                    url,
                )
                self._record_request(
                    attempt + 1,
                    response_status,
                    method,
                    path,
                    url,
                    api_error,
                    response_headers,
                )
                raise BinanceAPIError(api_error)

            self._record_request(
                attempt + 1, response_status, method, path, url, None, response_headers
            )
            return data

        last_error = _redact_sensitive_text(last_error or "", last_url) or None
        self._record_request(
            max_attempts, response_status, method, path, last_url or path, last_error
        )
        raise BinanceAPIError(last_error or "Binance request failed")

    def _request_dict(
        self,
        method: str,
        path: str,
        params: Mapping[str, Any] | None = None,
        *,
        signed: bool = False,
        label: str,
        expected_scope: BinanceExecutionScope | None = None,
        before_dispatch: Callable[[], None] | None = None,
    ) -> JsonMap:
        payload = (
            self._request(
                method,
                path,
                params,
                signed=True,
                **_scope_kwargs(expected_scope),
                **_dispatch_kwargs(before_dispatch),
            )
            if signed
            else self._request(
                method,
                path,
                params,
                **_scope_kwargs(expected_scope),
                **_dispatch_kwargs(before_dispatch),
            )
        )
        if not isinstance(payload, dict):
            raise BinanceAPIError(f"Unexpected {label} payload")
        return payload

    def _request_list(
        self,
        method: str,
        path: str,
        params: Mapping[str, Any] | None = None,
        *,
        signed: bool = False,
        label: str,
        expected_scope: BinanceExecutionScope | None = None,
    ) -> list[Any]:
        payload = (
            self._request(
                method, path, params, signed=True, **_scope_kwargs(expected_scope)
            )
            if signed
            else self._request(method, path, params, **_scope_kwargs(expected_scope))
        )
        if not isinstance(payload, list):
            raise BinanceAPIError(f"Unexpected {label} payload")
        return payload

    def ping(self) -> JsonMap:
        endpoint = "/api/v3/ping" if self.market_type == "spot" else "/fapi/v1/ping"
        return self._request_dict("GET", endpoint, label="ping")

    def get_exchange_info(self) -> JsonMap:
        endpoint = (
            "/api/v3/exchangeInfo"
            if self.market_type == "spot"
            else "/fapi/v1/exchangeInfo"
        )
        return self._request_dict("GET", endpoint, label="exchangeInfo")

    @staticmethod
    def _parse_float(value: Any) -> float:
        if value is None:
            return 0.0
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return 0.0
        return parsed if math.isfinite(parsed) else 0.0

    @staticmethod
    def _parse_required_float(value: Any, label: str) -> float:
        try:
            return parse_market_amount(value)
        except ValueError as exc:
            raise BinanceAPIError(f"Unexpected numeric value for {label}") from exc

    @staticmethod
    def _parse_required_int(value: Any, label: str) -> int:
        """Read an exact integer from a required Binance response field.

        Args:
            value: Recorded numeric value or integral numeric text.
            label: Response field name used in API errors.

        Returns:
            The recorded integer within the supported storage range.

        Raises:
            BinanceAPIError: The response field contains an invalid integer.
        """
        try:
            return parse_market_integer(value, field=label)
        except ValueError as exc:
            raise BinanceAPIError(f"Unexpected numeric value for {label}") from exc

    @staticmethod
    def _parse_filter(filters: Sequence[object], filter_type: str) -> JsonMap:
        for item in filters:
            if not isinstance(item, dict):
                continue
            if item.get("filterType") == filter_type:
                return dict(item)
        return {}

    @staticmethod
    def _symbols_from_exchange_info(
        info: Mapping[str, Any], *, label: str = "exchangeInfo symbols"
    ) -> list[JsonMap]:
        symbols = info.get("symbols")
        if not isinstance(symbols, list):
            raise BinanceAPIError(f"Unexpected {label} payload")
        return [dict(item) for item in symbols if isinstance(item, dict)]

    @staticmethod
    def _quantize_to_step(value: float, step_size: float) -> float:
        try:
            value_dec = Decimal(str(value))
            if not value_dec.is_finite():
                return 0.0
            if value_dec <= 0:
                return 0.0
        except (InvalidOperation, ValueError, TypeError):
            return 0.0

        try:
            step = Decimal(str(step_size))
        except (InvalidOperation, ValueError, TypeError):
            return 0.0
        if not step.is_finite():
            return 0.0
        if step <= 0:
            return float(value_dec)

        normalized = (value_dec // step) * step
        try:
            return float(normalized.quantize(step, rounding=ROUND_DOWN))
        except (InvalidOperation, ValueError):
            return 0.0

    def get_symbol_constraints(self, symbol: str) -> SymbolConstraints:
        symbol = symbol.upper()
        info = self.get_exchange_info()
        symbols = [
            item
            for item in self._symbols_from_exchange_info(info)
            if item.get("symbol") == symbol
        ]
        if not symbols:
            raise BinanceAPIError(f"Unknown symbol in exchangeInfo: {symbol}")

        symbol_info = symbols[0]
        filters = symbol_info.get("filters", [])
        if not isinstance(filters, list):
            raise BinanceAPIError(f"Unexpected symbol filters for {symbol}")

        lot_filter = self._parse_filter(filters, "LOT_SIZE")
        market_lot_filter = self._parse_filter(filters, "MARKET_LOT_SIZE")

        min_qty = self._parse_float(
            market_lot_filter.get("minQty")
            if market_lot_filter
            else lot_filter.get("minQty")
        )
        max_qty = self._parse_float(
            market_lot_filter.get("maxQty")
            if market_lot_filter
            else lot_filter.get("maxQty")
        )
        step_size = self._parse_float(
            market_lot_filter.get("stepSize")
            if market_lot_filter
            else lot_filter.get("stepSize")
        )

        if min_qty <= 0:
            min_qty = self._parse_float(lot_filter.get("minQty"))
        if max_qty <= 0:
            max_qty = self._parse_float(lot_filter.get("maxQty"))
        if step_size <= 0:
            step_size = self._parse_float(lot_filter.get("stepSize"))

        if min_qty <= 0:
            min_qty = 0.0
        if max_qty <= 0:
            max_qty = 0.0
        if step_size <= 0:
            step_size = 0.0

        notional_filter = self._parse_filter(filters, "NOTIONAL")
        min_notional = (
            self._parse_float(notional_filter.get("minNotional"))
            if notional_filter
            else 0.0
        )
        max_notional = (
            self._parse_float(notional_filter.get("maxNotional"))
            if notional_filter
            else 0.0
        )

        if min_notional <= 0:
            min_notional_filter = self._parse_filter(filters, "MIN_NOTIONAL")
            min_notional = self._parse_float(min_notional_filter.get("minNotional"))
            if min_notional <= 0:
                min_notional = self._parse_float(min_notional_filter.get("notional"))

        if min_notional <= 0:
            min_notional = 0.0
        if max_notional <= 0:
            max_notional = 0.0

        return SymbolConstraints(
            symbol=symbol,
            min_qty=min_qty,
            max_qty=max_qty,
            step_size=step_size,
            min_notional=min_notional,
            max_notional=max_notional,
        )

    def normalize_quantity(
        self, symbol: str, quantity: float
    ) -> tuple[float, SymbolConstraints]:
        constraints = self.get_symbol_constraints(symbol)
        normalized = self._quantize_to_step(quantity, constraints.step_size)

        if normalized <= 0:
            return 0.0, constraints

        if normalized < constraints.min_qty:
            return 0.0, constraints

        if constraints.max_qty > 0:
            normalized = min(normalized, constraints.max_qty)
        return normalized, constraints

    def get_leverage_brackets(
        self, symbol: str, *, expected_scope: BinanceExecutionScope | None = None
    ) -> List[Dict[str, object]]:
        if self.market_type != "futures":
            raise BinanceAPIError(
                "Leverage brackets are available only in futures mode"
            )

        payload = self._request(
            "GET",
            "/fapi/v1/leverageBracket",
            {"symbol": symbol.upper()},
            signed=True,
            **_scope_kwargs(expected_scope),
        )
        if isinstance(payload, dict):
            payload_items = [payload]
        elif isinstance(payload, list):
            payload_items = payload
        else:
            raise BinanceAPIError("Unexpected leverage bracket payload")
        return [dict(item) for item in payload_items if isinstance(item, dict)]

    @staticmethod
    def _bracket_leverage(bracket: Dict[str, object]) -> int:
        values: list[int] = []
        for key in ("maxLeverage", "initialLeverage"):
            value = bracket.get(key)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                continue
            try:
                parsed = int(float(value))
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                values.append(parsed)
        return max(values) if values else 0

    def get_max_leverage(
        self, symbol: str, *, expected_scope: BinanceExecutionScope | None = None
    ) -> int:
        if self.market_type != "futures":
            return 1
        payload = self.get_leverage_brackets(symbol, **_scope_kwargs(expected_scope))
        symbol = symbol.upper()
        for item in payload:
            if not isinstance(item, dict) or item.get("symbol") != symbol:
                continue
            brackets = item.get("brackets")
            if not isinstance(brackets, list) or not brackets:
                continue
            max_leverage = 0
            for bracket in brackets:
                if not isinstance(bracket, dict):
                    continue
                parsed = self._bracket_leverage(bracket)
                if parsed > max_leverage:
                    max_leverage = parsed
            if max_leverage > 0:
                return min(max_leverage, _MAX_FUTURES_LEVERAGE)
        return _MAX_FUTURES_LEVERAGE

    def get_max_leverage_for_notional(
        self,
        symbol: str,
        notional: float | int | None,
        *,
        expected_scope: BinanceExecutionScope | None = None,
    ) -> int:
        if self.market_type != "futures":
            return 1
        try:
            notional_value = float(notional) if notional is not None else 0.0
        except (TypeError, ValueError, OverflowError):
            notional_value = 0.0
        if not math.isfinite(notional_value) or notional_value <= 0.0:
            return self.get_max_leverage(symbol, **_scope_kwargs(expected_scope))

        payload = self.get_leverage_brackets(symbol, **_scope_kwargs(expected_scope))
        symbol = symbol.upper()
        fallback_max = 0
        largest_floor_leverage: int | None = None
        largest_floor = float("-inf")
        for item in payload:
            if not isinstance(item, dict) or item.get("symbol") != symbol:
                continue
            brackets = item.get("brackets")
            if not isinstance(brackets, list) or not brackets:
                continue
            for bracket in brackets:
                if not isinstance(bracket, dict):
                    continue
                leverage = self._bracket_leverage(bracket)
                if leverage <= 0:
                    continue
                fallback_max = max(fallback_max, leverage)
                floor = max(0.0, self._parse_float(bracket.get("notionalFloor")))
                cap = self._parse_float(bracket.get("notionalCap"))
                cap = float("inf") if cap <= 0.0 else cap
                if floor <= notional_value <= cap:
                    return min(leverage, _MAX_FUTURES_LEVERAGE)
                if floor <= notional_value and floor >= largest_floor:
                    largest_floor = floor
                    largest_floor_leverage = leverage
        if largest_floor_leverage is not None:
            return min(largest_floor_leverage, _MAX_FUTURES_LEVERAGE)
        if fallback_max > 0:
            return min(fallback_max, _MAX_FUTURES_LEVERAGE)
        return _MAX_FUTURES_LEVERAGE

    def ensure_symbol(self, symbol: str) -> Dict[str, object]:
        symbol = str(symbol or "").upper()
        info = self.get_exchange_info()
        symbols = [
            item
            for item in self._symbols_from_exchange_info(info)
            if item.get("symbol") == symbol
        ]
        if not symbols:
            raise BinanceAPIError(
                f"{symbol} is unavailable on this endpoint. Check Binance support for the current market"
            )
        symbol_info = symbols[0]
        if symbol_info.get("status") != "TRADING":
            raise BinanceAPIError(
                f"{symbol} is not trading. Status: {symbol_info.get('status')}"
            )
        return symbol_info

    def ensure_btcusdc(self) -> Dict[str, object]:
        """Backward-compatible alias for legacy tests and scripts."""

        return self.ensure_symbol("BTCUSDC")

    @classmethod
    def _parse_kline_row(cls, row: object) -> Candle:
        if not isinstance(row, (list, tuple)) or len(row) < 7:
            raise BinanceAPIError("Unexpected kline row")
        return Candle(
            open_time=cls._parse_required_int(row[0], "kline open_time"),
            open=cls._parse_required_float(row[1], "kline open"),
            high=cls._parse_required_float(row[2], "kline high"),
            low=cls._parse_required_float(row[3], "kline low"),
            close=cls._parse_required_float(row[4], "kline close"),
            volume=cls._parse_required_float(row[5], "kline volume"),
            close_time=cls._parse_required_int(row[6], "kline close_time"),
            quote_volume=cls._parse_required_float(row[7], "kline quote_volume")
            if len(row) > 7
            else 0.0,
            trade_count=cls._parse_required_int(row[8], "kline trade_count")
            if len(row) > 8
            else 0,
            taker_buy_base_volume=cls._parse_required_float(
                row[9], "kline taker_buy_base_volume"
            )
            if len(row) > 9
            else 0.0,
            taker_buy_quote_volume=cls._parse_required_float(
                row[10], "kline taker_buy_quote_volume"
            )
            if len(row) > 10
            else 0.0,
        )

    def get_klines(
        self,
        symbol: str,
        interval: str,
        *,
        limit: int = 500,
        start_time: int | None = None,
        end_time: int | None = None,
    ) -> List[Candle]:
        """Read public Spot or Futures candlesticks for one series.

        Args:
            symbol: Exchange market symbol.
            interval: Binance candlestick interval.
            limit: Maximum number of records requested from the endpoint.
            start_time: Optional lower bound on candle opens in milliseconds.
            end_time: Optional upper bound on candle opens in milliseconds.

        Returns:
            Candles in response order with exact clocks and native trade counts.

        Raises:
            BinanceAPIError: The request fails or the response contains an
                invalid candle field.
        """
        symbol = str(symbol or "").upper()
        if not symbol:
            raise BinanceAPIError("Symbol is required")
        params: Dict[str, object] = {
            "symbol": symbol,
            "interval": interval,
            "limit": limit,
        }
        if start_time is not None:
            params["startTime"] = start_time
        if end_time is not None:
            params["endTime"] = end_time

        endpoint = _PUBLIC_CANDLE_ENDPOINT[self.market_type]
        payload = self._request_list("GET", endpoint, params=params, label="kline")
        return [self._parse_kline_row(row) for row in payload]

    def get_ticker_24h(self, symbol: str) -> Dict[str, object]:
        endpoint = (
            "/api/v3/ticker/24hr"
            if self.market_type == "spot"
            else "/fapi/v1/ticker/24hr"
        )
        return self._request_dict(
            "GET", endpoint, {"symbol": symbol.upper()}, label="24h ticker"
        )

    def get_all_tickers_24h(self) -> list[Dict[str, object]]:
        endpoint = (
            "/api/v3/ticker/24hr"
            if self.market_type == "spot"
            else "/fapi/v1/ticker/24hr"
        )
        return [
            dict(item)
            for item in self._request_list("GET", endpoint, label="24h tickers")
            if isinstance(item, dict)
        ]

    def get_book_ticker(self, symbol: str) -> Dict[str, object]:
        endpoint = (
            "/api/v3/ticker/bookTicker"
            if self.market_type == "spot"
            else "/fapi/v1/ticker/bookTicker"
        )
        return self._request_dict(
            "GET", endpoint, {"symbol": symbol.upper()}, label="book ticker"
        )

    def get_all_book_tickers(self) -> list[Dict[str, object]]:
        endpoint = (
            "/api/v3/ticker/bookTicker"
            if self.market_type == "spot"
            else "/fapi/v1/ticker/bookTicker"
        )
        return [
            dict(item)
            for item in self._request_list("GET", endpoint, label="book tickers")
            if isinstance(item, dict)
        ]

    def get_futures_premium_index(self, symbol: str) -> Dict[str, object]:
        if self.market_type != "futures":
            raise BinanceAPIError("Premium index is available only in futures mode")
        return self._request_dict(
            "GET",
            "/fapi/v1/premiumIndex",
            {"symbol": symbol.upper()},
            label="premium index",
        )

    def get_futures_open_interest(self, symbol: str) -> Dict[str, object]:
        if self.market_type != "futures":
            raise BinanceAPIError("Open interest is available only in futures mode")
        return self._request_dict(
            "GET",
            "/fapi/v1/openInterest",
            {"symbol": symbol.upper()},
            label="open interest",
        )

    def get_futures_funding_rate(
        self,
        symbol: str,
        *,
        limit: int = 100,
        start_time: int | None = None,
        end_time: int | None = None,
    ) -> List[Dict[str, object]]:
        if self.market_type != "futures":
            raise BinanceAPIError(
                "Funding rate history is available only in futures mode"
            )
        params: Dict[str, object] = {
            "symbol": symbol.upper(),
            "limit": max(1, min(1000, int(limit))),
        }
        if start_time is not None:
            params["startTime"] = int(start_time)
        if end_time is not None:
            params["endTime"] = int(end_time)
        payload = self._request_list(
            "GET", "/fapi/v1/fundingRate", params, label="funding rate"
        )
        return [dict(item) for item in payload if isinstance(item, dict)]

    def get_account(
        self, *, expected_scope: BinanceExecutionScope | None = None
    ) -> Dict[str, object]:
        endpoint = (
            "/api/v3/account" if self.market_type == "spot" else "/fapi/v2/account"
        )
        return self._request_dict(
            "GET",
            endpoint,
            {},
            signed=True,
            label="account",
            **_scope_kwargs(expected_scope),
        )

    @staticmethod
    def _validated_commission_rate(value: Any, label: str) -> float:
        rate = BinanceClient._parse_required_float(value, label)
        if rate < 0.0 or rate > 1.0:
            raise BinanceAPIError(f"Unexpected commission rate for {label}")
        return rate

    def get_commission_rates(self, symbol: str) -> CommissionRates:
        """Return conservative effective maker/taker rates for one account symbol."""

        normalized_symbol = str(symbol or "").strip().upper()
        if not normalized_symbol:
            raise BinanceAPIError("Commission-rate query requires a symbol")
        if self.market_type == "futures":
            payload = self._request_dict(
                "GET",
                "/fapi/v1/commissionRate",
                {"symbol": normalized_symbol},
                signed=True,
                label="futures commission rate",
            )
            response_symbol = str(payload.get("symbol") or "").strip().upper()
            if response_symbol != normalized_symbol:
                raise BinanceAPIError(
                    "Unexpected symbol in futures commission-rate response"
                )
            maker_rate = self._validated_commission_rate(
                payload.get("makerCommissionRate"),
                "makerCommissionRate",
            )
            taker_rate = self._validated_commission_rate(
                payload.get("takerCommissionRate"),
                "takerCommissionRate",
            )
            rpi_rate = self._validated_commission_rate(
                payload.get("rpiCommissionRate", 0.0),
                "rpiCommissionRate",
            )
            return CommissionRates(
                symbol=normalized_symbol,
                market_type="futures",
                maker_rate=maker_rate,
                taker_rate=taker_rate,
                rpi_rate=rpi_rate,
                source="binance_futures_user_commission_rate",
            )

        payload = self._spot_commission_payload(normalized_symbol)
        response_symbol = str(payload.get("symbol") or "").strip().upper()
        if response_symbol != normalized_symbol:
            raise BinanceAPIError("Unexpected symbol in spot commission-rate response")

        def total_rate(order_role: str) -> float:
            total = 0.0
            for component_name in (
                "standardCommission",
                "specialCommission",
                "taxCommission",
            ):
                component = payload.get(component_name)
                if not isinstance(component, Mapping):
                    raise BinanceAPIError(
                        f"Unexpected {component_name} commission payload"
                    )
                role_rate = self._validated_commission_rate(
                    component.get(order_role),
                    f"{component_name}.{order_role}",
                )
                buyer_rate = self._validated_commission_rate(
                    component.get("buyer"),
                    f"{component_name}.buyer",
                )
                seller_rate = self._validated_commission_rate(
                    component.get("seller"),
                    f"{component_name}.seller",
                )
                total += role_rate + max(buyer_rate, seller_rate)
            if total > 1.0:
                raise BinanceAPIError(
                    f"Unexpected aggregate spot {order_role} commission rate"
                )
            return total

        return CommissionRates(
            symbol=normalized_symbol,
            market_type="spot",
            maker_rate=total_rate("maker"),
            taker_rate=total_rate("taker"),
            source="binance_spot_user_commission_rate_conservative",
        )

    def _spot_commission_payload(
        self, symbol: str, *, expected_scope: BinanceExecutionScope | None = None
    ) -> JsonMap:
        return self._request_dict(
            "GET",
            "/api/v3/account/commission",
            {"symbol": symbol},
            signed=True,
            label="spot commission rate",
            **_scope_kwargs(expected_scope),
        )

    def get_spot_commission_schedule(
        self, symbol: str, *, expected_scope: BinanceExecutionScope
    ) -> SpotCommissionSchedule:
        """Retain exact side rates and routing; the caller must bind age/allocation."""
        from .binance_spot_commissions import parse_spot_commission_schedule

        normalized = str(symbol or "").strip().upper()
        if (
            self.market_type != "spot"
            or re.fullmatch(r"[A-Z0-9]{1,32}", normalized) is None
            or not is_supported_major_symbol(normalized)
        ):
            raise BinanceAPIError("Exact Spot commission query requires BTC/ETH/SOL")
        if (
            not isinstance(expected_scope, BinanceExecutionScope)
            or expected_scope.market_type != "spot"
            or self.execution_scope() != expected_scope
        ):
            raise BinanceAPIError("Spot commission execution scope differs")
        payload = self._spot_commission_payload(
            normalized, expected_scope=expected_scope
        )
        try:
            return parse_spot_commission_schedule(payload, symbol=normalized)
        except ValueError as exc:
            raise BinanceAPIError(str(exc)) from None

    def get_symbol_price(self, symbol: str) -> Tuple[float, int]:
        endpoint = _PUBLIC_PRICE_ENDPOINT[self.market_type]
        data = self._request_dict(
            "GET", endpoint, {"symbol": symbol}, label="symbol price"
        )
        return self._parse_required_float(data.get("price"), "symbol price"), int(
            time.time() * 1000
        )

    def set_leverage(
        self,
        symbol: str,
        leverage: int,
        *,
        notional: float | int | None = None,
        expected_scope: BinanceExecutionScope | None = None,
        before_dispatch: Callable[[], None] | None = None,
    ) -> Dict[str, object]:
        if self.market_type != "futures":
            raise BinanceAPIError("Leverage is available only in futures mode")
        leverage = int(leverage)
        if leverage < 1:
            leverage = 1
        max_leverage = self.get_max_leverage_for_notional(
            symbol, notional, **_scope_kwargs(expected_scope)
        )
        if leverage > max_leverage:
            leverage = max_leverage
        payload = {"symbol": symbol, "leverage": leverage}
        return self._request_dict(
            "POST",
            "/fapi/v1/leverage",
            payload,
            signed=True,
            label="leverage",
            **_scope_kwargs(expected_scope),
            **_dispatch_kwargs(before_dispatch),
        )

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        *,
        dry_run: bool,
        leverage: float = 1.0,
        notional: float | None = None,
        reduce_only: bool = False,
        client_order_id: str | None = None,
        expected_scope: BinanceExecutionScope | None = None,
        before_dispatch: Callable[[], None] | None = None,
    ) -> Dict[str, object]:
        symbol = str(symbol or "").upper()
        side = str(side or "").upper()
        try:
            quantity_value = float(quantity)
        except (TypeError, ValueError):
            quantity_value = float("nan")
        try:
            notional_value = float(notional) if notional is not None else None
        except (TypeError, ValueError, OverflowError):
            notional_value = None
        if notional_value is not None and not math.isfinite(notional_value):
            notional_value = None
        if not symbol:
            raise BinanceAPIError("Order symbol is required")
        if side not in {"BUY", "SELL"}:
            raise BinanceAPIError("Order side must be BUY or SELL")
        if not math.isfinite(quantity_value) or quantity_value <= 0.0:
            raise BinanceAPIError("Order quantity must be a positive finite value")
        payload = {
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "quantity": f"{quantity_value:.8f}",
        }
        if Decimal(payload["quantity"]) <= 0:
            raise BinanceAPIError(
                "Order quantity rounds to zero at transmission precision"
            )
        if type(reduce_only) is not bool:
            raise BinanceAPIError("Order reduce_only must be a boolean")
        if client_order_id is not None:
            payload["newClientOrderId"] = _validated_client_order_id(client_order_id)

        if dry_run:
            return {
                "dryRun": True,
                "symbol": symbol,
                "side": side,
                "type": "MARKET",
                "quantity": payload["quantity"],
                "leverage": leverage,
                "notional": notional_value if notional_value is not None else 0.0,
                "reduceOnly": bool(reduce_only),
                "clientOrderId": payload.get("newClientOrderId", ""),
            }

        self._ensure_signed_endpoint_allowed()

        # Unspecified IDs still need a locally known selector before transmission.
        # This in-memory binding is not a durable intent or restart recovery record.
        if "newClientOrderId" not in payload:
            payload["newClientOrderId"] = "sait-r-" + uuid.uuid4().hex[:29]
        try:
            binding = MarketOrderBinding(
                symbol,
                side,
                payload["quantity"],
                payload["newClientOrderId"],
                self.market_type,
                reduce_only,
            )
        except ValueError as exc:
            raise BinanceAPIError(str(exc)) from None
        if self.market_type == "spot":
            response = self._request_dict(
                "POST",
                "/api/v3/order",
                payload,
                signed=True,
                label="order",
                **_scope_kwargs(expected_scope),
                **_dispatch_kwargs(before_dispatch),
            )

        else:
            payload["newOrderRespType"] = "RESULT"
            if reduce_only:
                payload["reduceOnly"] = "true"
            # Fresh futures opens configure leverage immediately before submission.
            # Reduce-only closes must not mutate account leverage state.
            if not reduce_only:
                self.set_leverage(
                    symbol,
                    int(max(1, round(leverage))),
                    notional=notional_value,
                    **_scope_kwargs(expected_scope),
                    **_dispatch_kwargs(before_dispatch),
                )
            response = self._request_dict(
                "POST",
                "/fapi/v1/order",
                payload,
                signed=True,
                label="order",
                **_scope_kwargs(expected_scope),
                **_dispatch_kwargs(before_dispatch),
            )
        try:
            binding.validate(response)
        except ValueError as exc:
            raise BinanceAPIError(str(exc)) from None
        return response

    def place_spot_quote_buy(
        self,
        symbol: str,
        quote_quantity: str,
        *,
        dry_run: bool,
        client_order_id: str,
        expected_scope: BinanceExecutionScope,
        before_dispatch: Callable[[], None] | None = None,
    ) -> Dict[str, object]:
        """Submit an exact quote principal, excluding commissions and other costs.

        A durable caller must allocate cash and persist this exact client ID and
        amount before dispatch. This primitive proves neither that allocation nor
        terminal fees, acquired inventory or roundtrip recovery. No price-based
        conversion or automatic client ID is available on this path.
        """
        if self.market_type != "spot" or type(dry_run) is not bool:
            raise BinanceAPIError(
                "Quote BUY requires Spot and an explicit dry_run boolean"
            )
        if (
            not isinstance(expected_scope, BinanceExecutionScope)
            or expected_scope.market_type != "spot"
        ):
            raise BinanceAPIError("Quote BUY requires an explicit Spot execution scope")
        symbol = str(symbol or "").upper()
        if not is_supported_major_symbol(symbol):
            raise BinanceAPIError("Quote BUY supports only BTC/ETH/SOL in USDC/USDT")
        try:
            binding = SpotQuoteOrderBinding(
                symbol, quote_quantity, _validated_client_order_id(client_order_id)
            )
        except ValueError as exc:
            raise BinanceAPIError(str(exc)) from None
        payload = {
            "symbol": symbol,
            "side": "BUY",
            "type": "MARKET",
            "quoteOrderQty": binding.quote_quantity,
            "newClientOrderId": binding.client_order_id,
            "newOrderRespType": "FULL",
        }
        if dry_run:
            return {"dryRun": True, **payload, "clientOrderId": binding.client_order_id}
        if self.execution_scope() != expected_scope:
            raise BinanceAPIError("Quote BUY execution scope changed before dispatch")
        response = self._request_dict(
            "POST",
            "/api/v3/order",
            payload,
            signed=True,
            label="quote BUY order",
            expected_scope=expected_scope,
            **_dispatch_kwargs(before_dispatch),
        )
        try:
            binding.validate(response)
        except ValueError as exc:
            raise BinanceAPIError(str(exc)) from None
        return response

    def get_order(
        self,
        symbol: str,
        *,
        order_id: int | str | None = None,
        orig_client_order_id: str | None = None,
        expected_scope: BinanceExecutionScope | None = None,
        expected_order_binding: MarketOrderBinding
        | SpotQuoteOrderBinding
        | None = None,
    ) -> Dict[str, object]:
        symbol = str(symbol or "").upper()
        if not symbol:
            raise BinanceAPIError("Order symbol is required")
        params: Dict[str, object] = {"symbol": symbol}
        if order_id is not None:
            parsed_order_id = parse_execution_id(order_id)
            if parsed_order_id is None:
                raise BinanceAPIError(
                    "Order query identity must be an exact integer ID"
                )
            params["orderId"] = parsed_order_id
        if orig_client_order_id is not None:
            params["origClientOrderId"] = _validated_client_order_id(
                orig_client_order_id
            )
        if "orderId" not in params and "origClientOrderId" not in params:
            raise BinanceAPIError("Order query requires orderId or origClientOrderId")
        if expected_order_binding is not None and (
            not isinstance(
                expected_order_binding, (MarketOrderBinding, SpotQuoteOrderBinding)
            )
            or expected_order_binding.symbol != symbol
            or expected_order_binding.market_type != self.market_type
            or expected_order_binding.client_order_id != orig_client_order_id
        ):
            raise BinanceAPIError(
                "Order query binding differs from its selectors or product scope"
            )
        if isinstance(expected_order_binding, SpotQuoteOrderBinding) and (
            not isinstance(expected_scope, BinanceExecutionScope)
            or expected_scope.market_type != "spot"
        ):
            raise BinanceAPIError("Quote BUY recovery requires its explicit Spot scope")
        endpoint = "/api/v3/order" if self.market_type == "spot" else "/fapi/v1/order"
        response = self._request_dict(
            "GET",
            endpoint,
            params,
            signed=True,
            label="order status",
            **_scope_kwargs(expected_scope),
        )
        try:
            validate_queried_order(
                response,
                symbol=symbol,
                order_id=params.get("orderId"),
                client_order_id=orig_client_order_id,
            )
            if expected_order_binding is not None:
                expected_order_binding.validate(response)
        except ValueError as exc:
            raise BinanceAPIError(str(exc)) from None
        return response

    def get_order_trades(
        self,
        symbol: str,
        *,
        order_id: int | str,
        expected_scope: BinanceExecutionScope,
    ) -> list[Any]:
        """Read one exact-order page; cumulative reconciliation determines completeness."""
        if not isinstance(expected_scope, BinanceExecutionScope):
            raise BinanceAPIError("Order trades require an execution scope")
        if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9]{1,32}", symbol):
            raise BinanceAPIError("Order trade symbol is invalid")
        identity = parse_execution_id(order_id)
        if identity is None:
            raise BinanceAPIError("Order trade identity is invalid")
        params = {"symbol": symbol, "orderId": identity, "limit": 1000}
        endpoint = (
            "/api/v3/myTrades" if self.market_type == "spot" else "/fapi/v1/userTrades"
        )
        return self._request_list(
            "GET",
            endpoint,
            params,
            signed=True,
            label="order trades",
            expected_scope=expected_scope,
        )

    def get_exchange_time(self) -> Dict[str, object]:
        endpoint = "/api/v3/time" if self.market_type == "spot" else "/fapi/v1/time"
        return self._request_dict("GET", endpoint, label="exchange time")


def build_runtime_client(
    runtime: RuntimeConfig,
    *,
    factory: Callable[..., BinanceClient] = BinanceClient,
) -> BinanceClient:
    """Construct a Binance client for the selected market environment.

    Args:
        runtime: Selected market, account credentials and request limits.
        factory: Client constructor accepting the runtime's connection options.

    Returns:
        A client configured for the selected runtime.
    """
    return factory(
        api_key=runtime.api_key,
        api_secret=runtime.api_secret,
        testnet=runtime.testnet,
        demo=getattr(runtime, "demo", False),
        market_type=runtime.market_type,
        max_calls_per_minute=runtime.max_rate_calls_per_minute,
        recv_window_ms=getattr(runtime, "recv_window_ms", 5000),
    )


@contextmanager
def owned_market_client(client: BinanceClient) -> Iterator[BinanceClient]:
    """Keep the supplied market client alive and close its session on exit.

    Args:
        client: Client created for this command by the configured factory.

    Yields:
        The active client. Adapters without a session need no teardown.
    """
    session = getattr(client, "session", None)
    with closing(session) if session is not None else nullcontext():
        yield client
