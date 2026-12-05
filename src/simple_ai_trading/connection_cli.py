"""Standalone runtime configuration and connection diagnostics."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import sys
from typing import TYPE_CHECKING

from .binance_api_contract import (
    BinanceAPIError,
    credential_required_message,
    has_api_credentials,
)
from .config import load_runtime, prompt_runtime, save_runtime
from .market_data import parse_market_integer
from .types import RuntimeConfig, config_paths

if TYPE_CHECKING:
    from .api import BinanceClient


def runtime_environment(runtime: RuntimeConfig) -> str:
    """Describe the selected runtime environment without contacting a venue.

    Args:
        runtime: Selected runtime configuration.

    Returns:
        Demo, testnet or mainnet in the established precedence order.
    """
    if getattr(runtime, "demo", False):
        return "demo"
    return "testnet" if runtime.testnet else "mainnet"


def allows_signed_execution(runtime: RuntimeConfig) -> bool:
    """Identify whether the selected environment permits signed diagnostics.

    Args:
        runtime: Selected runtime configuration.

    Returns:
        True for testnet or demo; false for ordinary mainnet settings.
    """
    return bool(runtime.testnet or getattr(runtime, "demo", False))


def credential_failure_message(action: str, exc: Exception) -> str:
    """Describe an unavailable signed account observation.

    Args:
        action: Operator command name.
        exc: Reported account observation failure.

    Returns:
        A diagnostic preserving the adapter's failure reason.
    """
    return f"{action} requires valid Binance API credentials: {exc}"


def ensure_runtime_symbol(runtime: RuntimeConfig, client: BinanceClient) -> None:
    """Qualify the selected symbol through the existing compatible adapter.

    Args:
        runtime: Selected symbol and market settings.
        client: Borrowed client with a symbol-validation method.

    Raises:
        BinanceAPIError: The selected symbol is unavailable.
    """
    ensure_symbol = getattr(client, "ensure_symbol", None)
    if callable(ensure_symbol):
        ensure_symbol(runtime.symbol)
    else:
        client.ensure_btcusdc()


def validated_account(client: BinanceClient) -> dict:
    """Read one account observation and retain only a valid object.

    Args:
        client: Borrowed signed account observation adapter.

    Returns:
        The original account object.

    Raises:
        BinanceAPIError: The account read failed or returned a non-object value.
    """
    account = client.get_account()
    if not isinstance(account, dict):
        raise BinanceAPIError("The exchange returned an invalid account response.")
    return account


def validate_runtime_connection(runtime: RuntimeConfig, client: BinanceClient) -> None:
    """Check the public connection and any selected account observation.

    Args:
        runtime: Selected market, symbol and credentials.
        client: Borrowed connection adapter.

    Raises:
        BinanceAPIError: A required connection or account observation failed.
    """
    client.ping()
    ensure_runtime_symbol(runtime, client)
    if has_api_credentials(runtime):
        validated_account(client)


def validate_configured_connection(runtime: RuntimeConfig) -> None:
    """Own the client used by explicit configuration validation.

    Args:
        runtime: Already selected runtime configuration.

    Raises:
        BinanceAPIError: The required connection or account observation failed.
    """
    from .api import build_runtime_client, owned_market_client

    with owned_market_client(build_runtime_client(runtime)) as client:
        validate_runtime_connection(runtime, client)


def command_configure(
    _: argparse.Namespace,
    *,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    prompt: Callable[[RuntimeConfig], RuntimeConfig] = prompt_runtime,
    saver: Callable[[RuntimeConfig], object] = save_runtime,
    validator: Callable[[RuntimeConfig], None] = validate_configured_connection,
) -> int:
    """Collect and atomically save one local runtime configuration.

    Args:
        _: Parsed command namespace; no command options are used.
        runtime_loader: Optional selected-profile adapter.
        prompt: Interactive settings adapter.
        saver: Atomic local publication adapter.
        validator: Optional explicit connection validation adapter.

    Returns:
        Zero after save and any requested validation; two if either is unavailable.
        A saved profile is retained if its subsequent connection validation fails.
    """
    try:
        current = (
            load_runtime(strict=True) if runtime_loader is None else runtime_loader()
        )
        selected = prompt(current)
        if not isinstance(selected, RuntimeConfig):
            raise ValueError("Runtime prompt did not return a configuration")
        if selected.market_type not in {"spot", "futures"}:
            raise ValueError("Runtime market must be spot or futures")
        saver(selected)
    except (EOFError, KeyboardInterrupt):
        print("Runtime configuration cancelled.", file=sys.stderr)
        return 2
    except (OSError, TypeError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Runtime configuration failed: {exc}", file=sys.stderr)
        return 2

    if selected.validate_account and has_api_credentials(selected):
        try:
            if not allows_signed_execution(selected):
                raise BinanceAPIError(
                    "Signed connection validation is available only on Binance testnet or demo."
                )
            validator(selected)
        except (OSError, TypeError, ValueError, RuntimeError, ImportError) as exc:
            print(f"Configuration saved, but validation failed: {exc}", file=sys.stderr)
            return 2

    print("Runtime config saved to", config_paths()["runtime"])
    print(
        f"market={selected.market_type} environment={runtime_environment(selected)} "
        f"testnet={selected.testnet} demo={getattr(selected, 'demo', False)} paper={selected.dry_run}"
    )
    if selected.market_type == "futures":
        print("futures-mode enabled; leverage can be set via strategy.leverage")
    return 0


def _account_json(account: dict) -> str:
    fields = ("updateTime", "canTrade", "accountType", "positions", "assets")
    try:
        return json.dumps(
            {field: account.get(field) for field in fields}, indent=2, allow_nan=False
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise BinanceAPIError(
            "The exchange returned an invalid account response."
        ) from exc


def connect_runtime(
    runtime: RuntimeConfig,
    *,
    client_factory: Callable[[RuntimeConfig], BinanceClient] | None = None,
) -> int:
    """Qualify and display one explicitly requested connection observation.

    Args:
        runtime: Selected market settings and credentials.
        client_factory: Optional owned client constructor.

    Returns:
        Zero after a qualified account read; two for an unavailable connection.
        An unavailable optional futures bracket is reported separately.
    """
    if not has_api_credentials(runtime):
        print(credential_required_message("Connect"), file=sys.stderr)
        return 2
    if not allows_signed_execution(runtime):
        print(
            "Connect validates signed credentials only on Binance testnet or demo. "
            "Enable testnet=true or demo=true before authenticating.",
            file=sys.stderr,
        )
        return 2
    if runtime.market_type not in {"spot", "futures"}:
        print(
            "Connection failed: runtime market must be spot or futures", file=sys.stderr
        )
        return 2
    max_leverage = None
    try:
        from .api import build_runtime_client, owned_market_client

        with owned_market_client(
            (client_factory or build_runtime_client)(runtime)
        ) as client:
            raw_time = client.get_exchange_time()
            server_time = parse_market_integer(
                raw_time.get("serverTime") if isinstance(raw_time, dict) else raw_time,
                field="exchange server time",
            )
            if server_time <= 0:
                raise ValueError("exchange server time must be positive")
            ensure_runtime_symbol(runtime, client)
            try:
                account_json = _account_json(validated_account(client))
            except BinanceAPIError as exc:
                print(credential_failure_message("Connect", exc), file=sys.stderr)
                return 2
            if runtime.market_type == "futures":
                try:
                    limit = parse_market_integer(
                        client.get_max_leverage(runtime.symbol),
                        field="maximum leverage",
                    )
                    if limit < 1:
                        raise ValueError("maximum leverage must be positive")
                    max_leverage = limit
                except (OSError, ValueError, TypeError, RuntimeError) as exc:
                    print(f"unable to fetch leverage bracket: {exc}", file=sys.stderr)
            endpoint = client.base_url
            if not isinstance(endpoint, str) or not endpoint:
                raise ValueError("connection endpoint is unavailable")
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        AttributeError,
        ImportError,
    ) as exc:
        print(f"Connection failed: {exc}", file=sys.stderr)
        return 2
    if max_leverage is not None:
        print(f"max leverage on {runtime.symbol}: {max_leverage}x")
    print("exchange: connected")
    print("market:", runtime.market_type)
    print("environment:", runtime_environment(runtime))
    print("testnet:", runtime.testnet)
    print("demo:", getattr(runtime, "demo", False))
    print("endpoint:", endpoint)
    print("server_time:", server_time)
    print("account:", account_json)
    return 0


def command_connect(
    _: argparse.Namespace,
    *,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    client_factory: Callable[[RuntimeConfig], BinanceClient] | None = None,
) -> int:
    """Read the selected local profile and qualify its connection.

    Args:
        _: Parsed command namespace; no command options are used.
        runtime_loader: Optional runtime profile adapter.
        client_factory: Optional owned client constructor.

    Returns:
        Zero for a qualified connection, two when the selected profile or
        connection is unavailable.
    """
    try:
        runtime = (
            load_runtime(strict=True) if runtime_loader is None else runtime_loader()
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"Connection failed: {exc}", file=sys.stderr)
        return 2
    return connect_runtime(runtime, client_factory=client_factory)
