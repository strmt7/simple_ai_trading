"""Bound the public observations used by the built-in Binance Spot decision."""

from __future__ import annotations

from base64 import b64decode, b64encode
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from math import isfinite

import requests
from requests.structures import CaseInsensitiveDict

from .binance_execution_scope import BINANCE_SPOT_DEMO, BINANCE_SPOT_TESTNET


SPOT_CANDLES = "/api/v3/klines"
SPOT_PRICE = "/api/v3/ticker/price"
SPOT_DECISION_READS = frozenset({SPOT_CANDLES, SPOT_PRICE})
SPOT_CANDLE_LIMIT = 1000
PUBLIC_REQUEST_BYTES = 16 * 1024
PUBLIC_REPLY_BYTES = 2 * 1024 * 1024
_PUBLIC_BODY_BYTES = 1024 * 1024


@dataclass(frozen=True)
class SpotReadSelection:
    origin: str
    symbol: str
    interval: str

    def __post_init__(self) -> None:
        if self.origin not in {BINANCE_SPOT_TESTNET, BINANCE_SPOT_DEMO}:
            raise ValueError(
                "Spot decision reads require the selected testnet or demo origin"
            )

    def validate(self, url: str, params: Mapping[str, object], timeout: float) -> None:
        if not (
            isinstance(url, str)
            and url in {self.origin + endpoint for endpoint in SPOT_DECISION_READS}
            and isinstance(params, dict)
            and params.get("symbol") == self.symbol
            and type(timeout) in {int, float}
            and isfinite(timeout)
            and timeout > 0
        ):
            raise ValueError("Spot decision read differs from its session selection")
        if url.endswith(SPOT_PRICE):
            if set(params) != {"symbol"}:
                raise ValueError("Spot decision price requires one selected symbol")
            return
        limit = params.get("limit")
        if not (
            set(params) == {"symbol", "interval", "limit"}
            and params.get("interval") == self.interval
            and type(limit) is int
            and 1 <= limit <= SPOT_CANDLE_LIMIT
        ):
            raise ValueError(
                "Spot decision candles require the selected interval and a limit up to 1000"
            )


def _retained_header(name: str) -> bool:
    lowered = name.lower()
    return lowered in {"content-type", "retry-after"} or lowered.startswith(
        ("x-mbx-used-weight", "x-mbx-order-count")
    )


def _capture_response(response: requests.Response) -> dict[str, object]:
    body = bytearray()
    for block in response.iter_content(chunk_size=64 * 1024):
        if len(body) + len(block) > _PUBLIC_BODY_BYTES:
            raise requests.RequestException(
                "Spot decision response exceeds the body limit"
            )
        body.extend(block)
    return {
        "status": response.status_code,
        "headers": {
            name: value
            for name, value in response.headers.items()
            if _retained_header(name)
        },
        "encoding": response.encoding,
        "body": b64encode(body).decode("ascii"),
    }


def market_read_reply(
    session: requests.Session, selection: SpotReadSelection, attempt: dict
) -> dict[str, object]:
    if not isinstance(attempt, dict) or set(attempt) != {"url", "params", "timeout"}:
        raise ValueError("Spot decision read request fields differ")
    url, params, timeout = attempt["url"], attempt["params"], attempt["timeout"]
    selection.validate(url, params, timeout)
    try:
        with session.get(
            url, params=params, timeout=timeout, allow_redirects=False, stream=True
        ) as response:
            if response.is_redirect:
                return {"error": "TooManyRedirects"}
            return _capture_response(response)
    except requests.RequestException as exc:
        return {"error": type(exc).__name__}


def market_read_response(reply: dict) -> requests.Response | requests.RequestException:
    if (
        set(reply) == {"error"}
        and isinstance(reply["error"], str)
        and reply["error"].isidentifier()
    ):
        return requests.RequestException(
            f"Spot decision read failed ({reply['error']})"
        )
    if set(reply) != {"status", "headers", "encoding", "body"}:
        raise ValueError("Spot decision response fields differ")
    status, headers, encoding, payload = (
        reply["status"],
        reply["headers"],
        reply["encoding"],
        reply["body"],
    )
    if not (
        type(status) is int
        and 100 <= status <= 599
        and isinstance(headers, dict)
        and all(
            isinstance(k, str) and _retained_header(k) and isinstance(v, str)
            for k, v in headers.items()
        )
        and (encoding is None or isinstance(encoding, str))
        and isinstance(payload, str)
        and len(payload) <= 4 * ((_PUBLIC_BODY_BYTES + 2) // 3)
    ):
        raise ValueError("Spot decision response binding differs")
    body = b64decode(payload, validate=True)
    if len(body) > _PUBLIC_BODY_BYTES:
        raise ValueError("Spot decision response exceeds the body limit")
    response = requests.Response()
    response.status_code = status
    response.headers = CaseInsensitiveDict(headers)
    response.encoding = encoding
    response.raw = BytesIO(body)
    return response
