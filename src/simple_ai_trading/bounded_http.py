"""Native HTTP exchanges with explicit origin and response bounds."""

from __future__ import annotations

import math
from time import monotonic
from typing import Mapping, Protocol

import httpx


class HttpTransportError(RuntimeError):
    """Keep retained HTTP error details out of the default diagnostic."""

    def __init__(self, detail: object, *, status_code: int | None = None) -> None:
        super().__init__("HTTP transport request failed")
        self.detail = detail
        self.status_code = status_code


class HttpDispatchAdmission(Protocol):
    def assert_current(self) -> None: ...

    def begin_transmission(self) -> None: ...


def validate_http_limits(timeout_seconds: float, maximum_response_bytes: int) -> float:
    timeout = float(timeout_seconds)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("HTTP timeout must be finite and positive")
    if (
        isinstance(maximum_response_bytes, bool)
        or not isinstance(maximum_response_bytes, int)
        or maximum_response_bytes <= 0
    ):
        raise ValueError("HTTP response byte limit must be a positive integer")
    return timeout


def check_http_origin(origin: httpx.URL, endpoint: str) -> httpx.URL:
    url = httpx.URL(endpoint)
    if (
        (url.scheme, url.host, url.port) != (origin.scheme, origin.host, origin.port)
        or url.userinfo
        or url.fragment
    ):
        raise ValueError("HTTP request differs from its configured origin")
    return url


class BoundedHttpTransport:
    """Execute one native request in the owned child or an injected fixture."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float,
        maximum_response_bytes: int,
        user_agent: str,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._origin = httpx.URL(base_url)
        self.timeout_seconds = validate_http_limits(
            timeout_seconds, maximum_response_bytes
        )
        self.maximum_response_bytes = maximum_response_bytes
        self._user_agent = user_agent
        self._client = httpx.Client(
            http2=True,
            timeout=httpx.Timeout(self.timeout_seconds),
            follow_redirects=False,
            transport=transport,
        )

    def request(
        self,
        method: str,
        endpoint: str,
        *,
        headers: Mapping[str, str] | None = None,
        data: object = None,
        params: Mapping[str, object] | None = None,
        admission: HttpDispatchAdmission | None = None,
    ) -> object:
        url = check_http_origin(self._origin, endpoint)
        request_headers = {
            "User-Agent": self._user_agent,
            "Accept": "*/*",
            "Connection": "keep-alive",
            "Content-Type": "application/json",
            **(headers or {}),
        }
        request_headers["Accept-Encoding"] = "identity"
        body = (
            {"content": data.encode("utf-8")}
            if isinstance(data, str)
            else {"json": data}
        )
        deadline = monotonic() + self.timeout_seconds
        if admission is not None:
            admission.assert_current()
        try:
            if admission is not None:
                admission.begin_transmission()
            with self._client.stream(
                method,
                url,
                headers=request_headers,
                params=params,
                timeout=self.timeout_seconds,
                **body,
            ) as response:
                self._check_deadline(deadline)
                if (
                    response.headers.get("content-encoding", "identity").lower()
                    != "identity"
                ):
                    raise HttpTransportError("HTTP response encoding is unsupported")
                chunks = bytearray()
                for chunk in response.iter_bytes():
                    self._check_deadline(deadline)
                    if len(chunk) > self.maximum_response_bytes - len(chunks):
                        raise HttpTransportError("HTTP response exceeds byte limit")
                    chunks.extend(chunk)
                self._check_deadline(deadline)
                retained = httpx.Response(
                    response.status_code,
                    headers=response.headers,
                    content=bytes(chunks),
                    request=response.request,
                )
            try:
                payload = retained.json()
            except ValueError:
                payload = retained.text
            self._check_deadline(deadline)
            if retained.status_code != 200:
                raise HttpTransportError(payload, status_code=retained.status_code)
            return payload
        except httpx.RequestError:
            raise HttpTransportError("HTTP transport request failed") from None

    @staticmethod
    def _check_deadline(deadline: float) -> None:
        if monotonic() >= deadline:
            raise HttpTransportError("HTTP response deadline exceeded")

    def close(self) -> None:
        self._client.close()

    @property
    def is_closed(self) -> bool:
        return self._client.is_closed
