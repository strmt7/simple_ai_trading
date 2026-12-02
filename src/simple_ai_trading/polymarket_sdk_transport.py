"""Owned HTTP transport for the pinned optional Polymarket CLOB SDK."""

from __future__ import annotations

from typing import Mapping, Sequence

import httpx
from py_clob_client_v2.endpoints import CANCEL_ORDERS, POST_ORDER
from py_clob_client_v2.exceptions import PolyApiException

from .bounded_http import (
    BoundedHttpTransport,
    HttpDispatchAdmission,
    HttpTransportError,
    check_http_origin,
    validate_http_limits,
)
from .owned_http_process import OwnedHttpProcess, _origin_key
from .polymarket_order_dispatch import current_order_dispatch
from .polymarket_stop_budget import current_stop_deadline


_SDK_USER_AGENT = "py_clob_client_v2"
_BOUND_WRITE_PATHS = {"POST": POST_ORDER, "DELETE": CANCEL_ORDERS}


def _sdk_http_error(error: HttpTransportError) -> PolyApiException:
    translated = PolyApiException(error_msg="SDK transport request failed")
    translated.status_code = error.status_code
    translated.error_msg = error.detail
    return translated


class PolymarketHttpProcess(OwnedHttpProcess):
    """Preserve native SDK exceptions and the configured venue user agent."""

    _user_agent = _SDK_USER_AGENT

    def start(self, *, timeout_seconds=None):
        try:
            super().start(timeout_seconds=timeout_seconds)
        except HttpTransportError as error:
            raise _sdk_http_error(error) from None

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
        try:
            return super().request(
                method,
                endpoint,
                headers=headers,
                data=data,
                params=params,
                deadline=deadline,
                admission=admission,
                dispatch_deadline=(
                    current_stop_deadline() if admission is not None else None
                ),
            )
        except HttpTransportError as error:
            raise _sdk_http_error(error) from None


class PolymarketSdkTransport:
    """Own a terminatable HTTP child; injected offline transports stay local."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float,
        maximum_response_bytes: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._origin = httpx.URL(base_url)
        self.timeout_seconds = validate_http_limits(
            timeout_seconds, maximum_response_bytes
        )
        self.maximum_response_bytes = maximum_response_bytes
        if transport is None:
            self._client = PolymarketHttpProcess(
                base_url=base_url,
                timeout_seconds=self.timeout_seconds,
                maximum_response_bytes=maximum_response_bytes,
            )
        else:
            self._client = BoundedHttpTransport(
                base_url=base_url,
                timeout_seconds=self.timeout_seconds,
                maximum_response_bytes=maximum_response_bytes,
                user_agent=_SDK_USER_AGENT,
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
    ) -> object:
        url = check_http_origin(self._origin, endpoint)
        admission = (
            current_order_dispatch(method)
            if _BOUND_WRITE_PATHS.get(method) == url.path
            else None
        )
        options = {} if admission is None else {"admission": admission}
        try:
            return self._client.request(
                method,
                endpoint,
                headers=headers,
                data=data,
                params=params,
                deadline=deadline,
                **options,
            )
        except HttpTransportError as error:
            raise _sdk_http_error(error) from None

    def close(self) -> None:
        self._client.close()


class PolymarketPublicReadTransport:
    """Read an explicit endpoint set through one credential-free HTTP child."""

    def __init__(
        self,
        *,
        allowed_endpoints: Sequence[str],
        timeout_seconds: float,
        maximum_response_bytes: int,
    ) -> None:
        timeout = validate_http_limits(timeout_seconds, maximum_response_bytes)
        endpoints = tuple(httpx.URL(url) for url in allowed_endpoints)
        if not 1 <= len(endpoints) <= 32:
            raise ValueError("Public HTTP endpoint policy is invalid")
        origins = tuple(dict.fromkeys(_origin_key(str(url)) for url in endpoints))
        self._allowed = frozenset(str(url.copy_with(query=None)) for url in endpoints)
        self._client = PolymarketHttpProcess(
            base_url=origins[0],
            additional_origins=origins[1:],
            public_only=True,
            allowed_endpoints=tuple(sorted(self._allowed)),
            timeout_seconds=timeout,
            maximum_response_bytes=maximum_response_bytes,
        )

    def get_json(
        self,
        endpoint: str,
        *,
        params: Mapping[str, object] | None = None,
        deadline: float | None = None,
    ) -> object:
        url = httpx.URL(endpoint)
        if (
            url.userinfo
            or url.fragment
            or str(url.copy_with(query=None)) not in self._allowed
        ):
            raise ValueError("Public HTTP endpoint is not admitted")
        return self._client.request("GET", endpoint, params=params, deadline=deadline)

    def close(self) -> None:
        self._client.close()
