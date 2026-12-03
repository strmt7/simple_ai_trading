"""Native HTTP exchanges with explicit origin and response bounds."""

from __future__ import annotations

from sys import float_info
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
    """Normalize an HTTP timeout and verify the response size limit.

    Args:
        timeout_seconds: Finite positive operation budget in seconds.
        maximum_response_bytes: Positive integer limit for retained bytes.

    Returns:
        The validated timeout in seconds.

    Raises:
        ValueError: A limit is missing or outside its supported domain.
    """
    try:
        timeout = float(timeout_seconds)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("HTTP timeout must be finite and positive") from None
    if isinstance(timeout_seconds, bool) or not 0 < timeout <= float_info.max:
        raise ValueError("HTTP timeout must be finite and positive")
    if (
        isinstance(maximum_response_bytes, bool)
        or not isinstance(maximum_response_bytes, int)
        or maximum_response_bytes <= 0
    ):
        raise ValueError("HTTP response byte limit must be a positive integer")
    return timeout


def check_http_origin(origin: httpx.URL, endpoint: str) -> httpx.URL:
    """Validate an endpoint against the configured scheme, host and port.

    Args:
        origin: Configured HTTP origin.
        endpoint: Request URL without embedded credentials or a fragment.

    Returns:
        The parsed endpoint after its origin matches.

    Raises:
        ValueError: The endpoint is outside the configured origin.
    """
    url = httpx.URL(endpoint)
    if (
        (url.scheme, url.host, url.port) != (origin.scheme, origin.host, origin.port)
        or url.userinfo
        or url.fragment
    ):
        raise ValueError("HTTP request differs from its configured origin")
    return url


def resolve_http_deadline(
    caller_deadline: float | None, *, now: float, timeout_seconds: float
) -> float:
    """Select the earlier of the caller and transport deadlines.

    Args:
        caller_deadline: Optional absolute monotonic time in seconds.
        now: Current time from the same monotonic clock.
        timeout_seconds: Validated positive transport budget in seconds.

    Returns:
        The absolute monotonic deadline for the request.

    Raises:
        ValueError: The supplied caller deadline is invalid.
        HttpTransportError: The deadline has already elapsed.
    """
    if caller_deadline is not None and (
        isinstance(caller_deadline, bool)
        or not isinstance(caller_deadline, (int, float))
        or not -float_info.max <= caller_deadline <= float_info.max
    ):
        raise ValueError("HTTP caller deadline is invalid")
    deadline = now + timeout_seconds
    if caller_deadline is not None:
        deadline = min(deadline, caller_deadline)
    if deadline <= now:
        raise HttpTransportError("HTTP response deadline exceeded before dispatch")
    return deadline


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
        deadline: float | None = None,
        admission: HttpDispatchAdmission | None = None,
    ) -> object:
        """Send one request and retain its bounded response.

        Args:
            method: HTTP method selected by the caller.
            endpoint: URL on the configured origin.
            headers: Additional request headers.
            data: Text body or JSON-compatible value.
            params: Query parameters.
            deadline: Optional absolute monotonic deadline in seconds.
            admission: Optional dispatch guard checked before transmission.

        Returns:
            The decoded JSON value or response text from a successful exchange.

        Raises:
            ValueError: The endpoint or caller deadline is invalid.
            HttpTransportError: The request fails, exceeds its deadline
                or byte limit, or returns an unsupported response.
        """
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
        now = monotonic()
        deadline = resolve_http_deadline(
            deadline, now=now, timeout_seconds=self.timeout_seconds
        )
        if admission is not None:
            admission.assert_current()
            now = monotonic()
            if now >= deadline:
                raise HttpTransportError(
                    "HTTP response deadline exceeded before dispatch"
                )
        try:
            if admission is not None:
                admission.begin_transmission()
            with self._client.stream(
                method,
                url,
                headers=request_headers,
                params=params,
                timeout=deadline - now,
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
