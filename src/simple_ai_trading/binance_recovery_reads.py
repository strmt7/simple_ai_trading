"""Bounded authenticated reads for recovery of an exact Binance order."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import hmac
from pathlib import Path
import re
import sqlite3
from threading import Lock
from time import monotonic, time
from typing import Callable
from urllib.parse import urlencode

from .binance_api_contract import BinanceAPIError
from .binance_order_responses import (
    MarketOrderBinding,
    SpotQuoteOrderBinding,
    validate_queried_order,
)
from .binance_close_recovery import (
    ClosingRecoveryEvidence,
    _pending,
    _record,
    collect_closing_recovery,
)
from .binance_close_intents import validate_closing_client_id
from .binance_execution_scope import BinanceExecutionScope, parse_execution_id
from .binance_execution_storage import BinanceExecutionStorage
from .binance_open_intents import OpenIntentError, validate_opening_client_id
from .binance_open_recovery import collect_opening_recovery, inspect_opening_recovery
from .binance_runtime_control import BinanceRuntimeControl
from .binance_terminal_fills import TerminalFillEvidence
from .positions import PositionsStore


@dataclass
class RecoveryReadProgress:
    """Track venue reads and local receipt lookup separately from application."""

    order_state: str = "not_started"
    trades_state: str = "not_started"
    retained_reused: bool = False
    retained_lookup_started: bool = False

    @property
    def collection_started(self) -> bool:
        """Return whether local receipt lookup or a venue read began."""
        return (
            self.retained_lookup_started
            or self.retained_reused
            or self.order_state != "not_started"
            or self.trades_state != "not_started"
        )


class _RetainedScope:
    """Validate cached evidence without constructing an authenticated reader."""

    def __init__(self, scope: BinanceExecutionScope):
        self._scope = scope

    def execution_scope(self):
        return self._scope

    def get_order(self, *args, **kwargs):
        raise OpenIntentError("cached evidence changed; inspect before collection")

    def get_order_trades(self, *args, **kwargs):
        raise OpenIntentError("cached evidence changed; inspect before collection")


def _validated_timeout(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 1 <= value <= 60
    ):
        raise OpenIntentError("recovery deadline must be between 1 and 60 seconds")
    return float(value)


def _http_process(**configuration):
    from .owned_http_process import OwnedHttpProcess

    return OwnedHttpProcess(**configuration)


class BinanceRecoveryReadClient:
    """Query one bound order and at most one trade page, without replay or writes.

    The shared HTTP engine owns its hidden child and hard response deadline.
    Signing stays in this process; the child receives only the signed GET.
    This is process containment, not a credential-security sandbox.
    """

    def __init__(
        self,
        *,
        scope: BinanceExecutionScope,
        symbol: str,
        client_id: str,
        api_key: str,
        api_secret: str,
        recv_window_ms: int = 5000,
        timeout_seconds: float = 20.0,
        progress: RecoveryReadProgress | None = None,
    ):
        """Bind one owned request and its deadline to a read-only HTTP worker.

        Args:
            scope: Original product, origin, and key identity.
            symbol: Canonical symbol from the original owned request.
            client_id: Exact original opening or closing client ID.
            api_key: Key matching the enrolled fingerprint.
            api_secret: Nonempty signing secret supplied for this read session.
            recv_window_ms: Signed request receive window from 1 to 60,000 ms.
            timeout_seconds: Aggregate order and trade read budget from 1 to 60 seconds.
            progress: Optional read observations to update during this session.

        Raises:
            OpenIntentError: The scope, selection, credentials or limits are invalid.
        """
        if not isinstance(scope, BinanceExecutionScope):
            raise OpenIntentError("recovery reads require the original execution scope")
        if (
            not isinstance(symbol, str)
            or re.fullmatch(r"[A-Z0-9]{1,32}", symbol) is None
        ):
            raise OpenIntentError("recovery symbol is invalid")
        if isinstance(client_id, str) and client_id.startswith("sait-o-"):
            validate_opening_client_id(client_id)
        else:
            validate_closing_client_id(client_id)
        if (
            not isinstance(api_key, str)
            or re.fullmatch(r"[\x21-\x7e]{1,256}", api_key) is None
            or not isinstance(api_secret, str)
            or not 0 < len(api_secret) <= 1024
            or api_secret != api_secret.strip()
        ):
            raise OpenIntentError("recovery requires explicitly supplied credentials")
        if (
            BinanceExecutionScope.from_api_key(scope.origin, scope.market_type, api_key)
            != scope
        ):
            raise OpenIntentError(
                "recovery credentials differ from the original key scope"
            )
        if type(recv_window_ms) is not int or not 1 <= recv_window_ms <= 60000:
            raise OpenIntentError("recovery receive window is invalid")
        timeout_seconds = _validated_timeout(timeout_seconds)
        prefix = "/api/v3" if scope.market_type == "spot" else "/fapi/v1"
        self._order_endpoint = scope.origin + prefix + "/order"
        self._trade_endpoint = (
            scope.origin
            + prefix
            + ("/myTrades" if scope.market_type == "spot" else "/userTrades")
        )
        self._scope, self._symbol, self._client_id = scope, symbol, client_id
        self._key, self._secret = api_key, api_secret.encode("utf-8")
        self._recv_window_ms = str(recv_window_ms)
        self._deadline = monotonic() + timeout_seconds
        self._order_read = self._trades_read = self._closed = False
        if progress is not None and not isinstance(progress, RecoveryReadProgress):
            raise OpenIntentError("recovery read progress is invalid")
        self._progress = progress if progress is not None else RecoveryReadProgress()
        self._order_id: str | None = None
        self._reads = Lock()
        self._http = _http_process(
            base_url=scope.origin,
            read_only=True,
            allowed_endpoints=(self._order_endpoint, self._trade_endpoint),
            timeout_seconds=timeout_seconds,
            maximum_response_bytes=2 * 1024 * 1024,
        )

    def execution_scope(self) -> BinanceExecutionScope:
        """Return the enrolled scope bound to this read session."""
        return self._scope

    def _selection(self, symbol, expected_scope):
        if self._closed or symbol != self._symbol or expected_scope != self._scope:
            raise OpenIntentError(
                "recovery read selection differs from its owned order"
            )

    def _get(self, endpoint, params):
        try:
            remaining = self._deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            # Sign after startup; no local clock correction or retry is inferred.
            self._http.start(timeout_seconds=min(5.0, remaining))
            if monotonic() >= self._deadline:
                raise TimeoutError
            params = {
                **params,
                "recvWindow": self._recv_window_ms,
                "timestamp": str(int(time() * 1000)),
            }
            params["signature"] = hmac.new(
                self._secret, urlencode(params).encode("ascii"), hashlib.sha256
            ).hexdigest()
            field = (
                "order_state" if endpoint == self._order_endpoint else "trades_state"
            )
            setattr(self._progress, field, "attempted")
            result = self._http.request(
                "GET",
                endpoint,
                headers={"X-MBX-APIKEY": self._key},
                params=params,
                deadline=self._deadline,
            )
            setattr(self._progress, field, "response_received")
            return result
        except Exception:
            # Neither upstream error bodies nor signed query details are diagnostics.
            self.close()
            raise BinanceAPIError(
                "Exact-order recovery read failed or expired; no order was submitted."
            ) from None

    def get_order(
        self,
        symbol,
        *,
        orig_client_order_id,
        expected_scope,
        expected_order_binding: MarketOrderBinding
        | SpotQuoteOrderBinding
        | None = None,
    ):
        """Read the selected owned order by its original client ID once.

        Args:
            symbol: Canonical symbol from the original request.
            orig_client_order_id: Exact client ID bound when the reader was created.
            expected_scope: Original enrolled scope.
            expected_order_binding: Optional full identity and order-shape constraint.

        Returns:
            Native order fields after exact identity validation.

        Raises:
            OpenIntentError: The selection, request count, or identity is invalid.
            BinanceAPIError: The bounded read or full order binding fails.
        """
        with self._reads:
            self._selection(symbol, expected_scope)
            if self._order_read or orig_client_order_id != self._client_id:
                raise OpenIntentError("recovery permits one exact owned order query")
            if expected_order_binding is not None and (
                not isinstance(
                    expected_order_binding, (MarketOrderBinding, SpotQuoteOrderBinding)
                )
                or expected_order_binding.symbol != symbol
                or expected_order_binding.market_type != self._scope.market_type
                or expected_order_binding.client_order_id != self._client_id
            ):
                raise OpenIntentError(
                    "recovery order binding differs from its selection"
                )
            self._order_read = True
        result = self._get(
            self._order_endpoint,
            {
                "symbol": symbol,
                "origClientOrderId": self._client_id,
            },
        )
        try:
            if not isinstance(result, dict):
                raise ValueError
            if expected_order_binding is None:
                validate_queried_order(
                    result,
                    symbol=symbol,
                    order_id=None,
                    client_order_id=self._client_id,
                )
            else:
                expected_order_binding.validate(result)
            self._order_id = parse_execution_id(result.get("orderId"))
            if self._order_id is None:
                raise ValueError
        except (ValueError, TypeError, KeyError):
            self.close()
            if expected_order_binding is not None:
                raise BinanceAPIError(
                    "Recovery order response differs from its original binding."
                ) from None
            raise OpenIntentError(
                "recovery order response identity is invalid"
            ) from None
        return result

    def get_order_trades(self, symbol, *, order_id, expected_scope):
        """Read at most one page of trades for the exact observed order.

        Args:
            symbol: Canonical symbol from the original request.
            order_id: Native order identity established by the order read.
            expected_scope: Original enrolled scope.

        Returns:
            Up to 1,000 native rows for subsequent terminal fill reconciliation.

        Raises:
            OpenIntentError: The order, scope, request count, or page shape is invalid.
            BinanceAPIError: The bounded read fails or exceeds its deadline.
        """
        with self._reads:
            self._selection(symbol, expected_scope)
            identity = parse_execution_id(order_id)
            if (
                self._trades_read
                or self._order_id is None
                or identity != self._order_id
            ):
                raise OpenIntentError(
                    "recovery trades require the exact observed order"
                )
            self._trades_read = True
        result = self._get(
            self._trade_endpoint,
            {
                "symbol": symbol,
                "orderId": identity,
                "limit": "1000",
            },
        )
        if not isinstance(result, list) or len(result) > 1000:
            self.close()
            raise OpenIntentError("recovery trade page is invalid or oversized")
        return result

    def close(self):
        """Clear the held credentials and close the owned HTTP worker.

        Raises:
            OpenIntentError: Owned worker cleanup cannot be verified.
        """
        self._closed = True
        self._key, self._secret = "", b""
        try:
            self._http.close()
        except Exception:
            raise OpenIntentError(
                "Recovery worker cleanup failed; preserve Stop and inspect owned process state."
            ) from None


def closing_collection_sha256(
    store: PositionsStore, *, scope: BinanceExecutionScope, client_id: str
) -> str:
    """Inspect the exact unresolved request in one noncreating journal snapshot.

    Args:
        store: Position store sharing the original close intent journal.
        scope: Account and product scope bound to that journal.
        client_id: Exact unresolved closing client order ID.

    Returns:
        The SHA-256 digest of the retained request.

    Raises:
        OpenIntentError: The identity or unresolved request is unavailable.
    """
    validate_closing_client_id(client_id)
    try:
        with closing(store.opening_intents._connect()) as connection:
            connection.execute("BEGIN")
            pending = _pending(connection, store, scope, client_id)
            if pending is None:
                raise OpenIntentError(
                    "an exact unresolved close is required for collection"
                )
            return hashlib.sha256(pending[1].encode("utf-8")).hexdigest()
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError) as exc:
        if isinstance(exc, OpenIntentError):
            raise
        raise OpenIntentError("closing collection request is unavailable") from None


def _collection_inputs(
    control,
    expected_request_sha256,
    timeout_seconds,
    credential_provider,
    api_key,
    api_secret,
    progress,
):
    if (
        not isinstance(control, BinanceRuntimeControl)
        or not isinstance(expected_request_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_request_sha256) is None
    ):
        raise OpenIntentError(
            "collection requires enrolled control and an exact request digest"
        )
    if progress is not None and not isinstance(progress, RecoveryReadProgress):
        raise OpenIntentError("recovery read progress is invalid")
    progress = progress if progress is not None else RecoveryReadProgress()
    if progress != RecoveryReadProgress():
        raise OpenIntentError("collection requires fresh read progress")
    timeout_seconds = _validated_timeout(timeout_seconds)
    if credential_provider is not None and (
        not callable(credential_provider)
        or api_key is not None
        or api_secret is not None
    ):
        raise OpenIntentError("choose one explicit recovery credential source")
    return progress, timeout_seconds


def _provided_credentials(credential_provider, api_key, api_secret):
    if credential_provider is None:
        return api_key, api_secret
    try:
        credentials = credential_provider()
        if not isinstance(credentials, tuple) or len(credentials) != 2:
            raise ValueError
        return credentials
    except Exception:
        raise OpenIntentError(
            "Configured recovery credentials are unavailable or differ from the original scope."
        ) from None


def collect_stopped_closing_recovery(
    store: PositionsStore,
    *,
    scope: BinanceExecutionScope,
    client_id: str,
    expected_request_sha256: str,
    control: BinanceRuntimeControl,
    api_key: str | None = None,
    api_secret: str | None = None,
    execution_enrollment_path: Path | None = None,
    timeout_seconds: float = 20.0,
    credential_provider: Callable[[], tuple[str, str]] | None = None,
    progress: RecoveryReadProgress | None = None,
    reuse_retained_only: bool = False,
) -> ClosingRecoveryEvidence:
    """Collect exact closing evidence while holding ownerless Stop.

    Reuse an existing retained receipt when it matches the request. A fresh
    collection is a separate authenticated read and retains its exact evidence
    for later application. The original Stop remains latched.

    Args:
        store: Store rooted at the original execution profile.
        scope: Exact account and product scope.
        client_id: Exact unresolved closing client order ID.
        expected_request_sha256: Digest from the original pending inspection.
        control: Runtime control holding the ownerless Stop guard.
        api_key: Explicit key for the pinned account.
        api_secret: Explicit secret accompanying the key.
        execution_enrollment_path: Existing ownership enrollment override.
        timeout_seconds: Aggregate recovery read budget in seconds.
        credential_provider: Optional supplier for one explicit credential
            pair. Supply either this provider or the key and secret.
        progress: Optional fresh progress object updated by this operation.
        reuse_retained_only: Require local receipt reuse when the caller already
            inspected retained evidence for this request.

    Returns:
        The retained terminal close evidence bound to the exact request.

    Raises:
        OpenIntentError: Ownership, Stop, request or terminal evidence is
            unavailable or incompatible.
    """
    progress, timeout_seconds = _collection_inputs(
        control,
        expected_request_sha256,
        timeout_seconds,
        credential_provider,
        api_key,
        api_secret,
        progress,
    )
    storage = BinanceExecutionStorage(
        store.opening_intents, control, execution_enrollment_path
    )
    with control.stopped_recovery_guard():
        storage.verify(scope=scope)
        if (
            closing_collection_sha256(store, scope=scope, client_id=client_id)
            != expected_request_sha256
        ):
            raise OpenIntentError(
                "closing request differs from the inspected collection digest"
            )
        with closing(store.opening_intents._connect()) as connection:
            connection.execute("BEGIN")
            pending = _pending(connection, store, scope, client_id)
            if (
                pending is None
                or hashlib.sha256(pending[1].encode("utf-8")).hexdigest()
                != expected_request_sha256
            ):
                raise OpenIntentError("closing request changed before collection")
            symbol = pending[0].symbol
            cached = _record(connection, client_id) is not None
        if cached or reuse_retained_only:
            progress.retained_lookup_started = True
            evidence = collect_closing_recovery(
                _RetainedScope(scope),
                store,
                client_id=client_id,
                expected_request_sha256=expected_request_sha256,
            )
            storage.verify(scope=scope)
            if evidence is None:
                raise OpenIntentError("cached closing changed; inspect the journal")
            progress.retained_reused = True
            return evidence
        api_key, api_secret = _provided_credentials(
            credential_provider, api_key, api_secret
        )
        # Loading private configuration is an external step; recheck enrollment
        # before constructing a reader. The collector rechecks the request too.
        storage.verify(scope=scope)
        with closing(
            BinanceRecoveryReadClient(
                scope=scope,
                symbol=symbol,
                client_id=client_id,
                api_key=api_key,
                api_secret=api_secret,
                timeout_seconds=timeout_seconds,
                progress=progress,
            )
        ) as client:
            evidence = collect_closing_recovery(
                client,
                store,
                client_id=client_id,
                expected_request_sha256=expected_request_sha256,
            )
        storage.verify(scope=scope)
        if evidence is None:
            raise OpenIntentError(
                "closing changed during collection; inspect the original journal"
            )
        if progress.order_state == "not_started":
            progress.retained_reused = True
        return evidence


def collect_stopped_opening_recovery(
    store: PositionsStore,
    *,
    scope: BinanceExecutionScope,
    expected_request_sha256: str,
    control: BinanceRuntimeControl,
    api_key: str | None = None,
    api_secret: str | None = None,
    execution_enrollment_path: Path | None = None,
    timeout_seconds: float = 20.0,
    credential_provider: Callable[[], tuple[str, str]] | None = None,
    progress: RecoveryReadProgress | None = None,
    reuse_retained_only: bool = False,
) -> TerminalFillEvidence:
    """Collect the original pending opening through an owned read-only worker.

    Reuse the retained terminal evidence if the exact match still holds.
    A fresh collection uses its own authenticated reader under ownerless Stop.

    Args:
        store: Store rooted at the original execution profile.
        scope: Exact account and product scope.
        expected_request_sha256: Digest from the original pending inspection.
        control: Runtime control holding the ownerless Stop guard.
        api_key: Explicit key for the pinned account.
        api_secret: Explicit secret accompanying the key.
        execution_enrollment_path: Existing ownership enrollment override.
        timeout_seconds: Aggregate recovery read budget in seconds.
        credential_provider: Optional supplier for one explicit credential
            pair. Supply either this provider or the key and secret.
        progress: Optional fresh progress object updated by this operation.
        reuse_retained_only: Require local receipt reuse when the caller already
            inspected retained evidence for this request.

    Returns:
        The retained opening fill evidence bound to the exact request.

    Raises:
        OpenIntentError: Ownership, Stop, request or terminal evidence is
            unavailable or incompatible.
    """
    progress, timeout_seconds = _collection_inputs(
        control,
        expected_request_sha256,
        timeout_seconds,
        credential_provider,
        api_key,
        api_secret,
        progress,
    )
    journal = store.opening_intents
    storage = BinanceExecutionStorage(journal, control, execution_enrollment_path)
    with control.stopped_recovery_guard():
        storage.verify(scope=scope)
        inspected = inspect_opening_recovery(journal)
        if (
            inspected.scope != scope
            or inspected.request_sha256 != expected_request_sha256
            or inspected.client_order_id is None
            or inspected.symbol is None
        ):
            raise OpenIntentError(
                "opening request differs from the inspected collection digest"
            )
        if inspected.terminal_evidence is not None or reuse_retained_only:
            progress.retained_lookup_started = True
            evidence = collect_opening_recovery(
                _RetainedScope(scope),
                journal,
                expected_request_sha256=expected_request_sha256,
            )
        else:
            api_key, api_secret = _provided_credentials(
                credential_provider, api_key, api_secret
            )
            storage.verify(scope=scope)
            with closing(
                BinanceRecoveryReadClient(
                    scope=scope,
                    symbol=inspected.symbol,
                    client_id=inspected.client_order_id,
                    api_key=api_key,
                    api_secret=api_secret,
                    timeout_seconds=timeout_seconds,
                    progress=progress,
                )
            ) as client:
                evidence = collect_opening_recovery(
                    client, journal, expected_request_sha256=expected_request_sha256
                )
        storage.verify(scope=scope)
        if evidence is None:
            raise OpenIntentError(
                "opening changed during collection; inspect the original journal"
            )
        progress.retained_reused = progress.order_state == "not_started"
        return evidence
