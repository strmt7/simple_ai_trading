"""Load/save and prompt user configuration."""

from __future__ import annotations

import json
from dataclasses import fields
from getpass import getpass
from pathlib import Path
from typing import Any, Callable

from .assets import (
    DEFAULT_SYMBOL,
    is_supported_major_symbol,
    major_symbols_for_quote,
    normalize_symbol,
    normalize_symbols,
)
from .feature_contract import normalize_enabled_features
from .json_contract import decode_strict_json
from .storage import write_json_atomic
from .types import (
    RuntimeConfig,
    StrategyConfig,
    config_paths,
    parse_configuration_integer,
)

SUPPORTED_SYMBOL = DEFAULT_SYMBOL
_RUNTIME_FIELD_NAMES = frozenset(field.name for field in fields(RuntimeConfig))
_STRATEGY_FIELD_NAMES = frozenset(field.name for field in fields(StrategyConfig))


def _read_config_json(path: Path, *, strict: bool = False) -> dict[str, Any]:
    try:
        document = path.read_text(encoding="utf-8-sig")
        payload = decode_strict_json(document) if strict else json.loads(document)
        if not isinstance(payload, dict):
            raise ValueError("configuration must be a JSON object")
    except (OSError, ValueError, RecursionError, TypeError) as exc:
        if not strict or (isinstance(exc, FileNotFoundError) and not path.is_symlink()):
            return {}
        raise OperatorConfigurationError(
            "Local configuration is unavailable."
        ) from None
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    write_json_atomic(
        path, payload, indent=2, sort_keys=True, mode=0o600, allow_nan=False
    )


def _known_payload(payload: dict[str, Any], allowed_fields: frozenset[str]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key in allowed_fields}


def load_runtime(
    overrides: dict[str, Any] | None = None, *, strict: bool = False
) -> RuntimeConfig:
    """Load and normalize the saved runtime profile.

    Args:
        overrides: Recognized fields to apply over the saved values.
        strict: Reject unreadable, malformed, duplicate-key or nonfinite saved JSON.

    Returns:
        The runtime configuration after applying field defaults and overrides.

    Raises:
        OperatorConfigurationError: Strict loading could not read a valid profile.
        ValueError: The resulting configuration selects an unsupported backend.
    """
    payload = _read_config_json(config_paths()["runtime"], strict=strict)
    if overrides:
        payload.update(overrides)
    return RuntimeConfig(**_known_payload(payload, _RUNTIME_FIELD_NAMES))


def save_runtime(cfg: RuntimeConfig) -> RuntimeConfig:
    """Atomically save the runtime configuration to the local profile.

    Args:
        cfg: Runtime values to persist, including configured credentials.

    Returns:
        The supplied configuration after the write completes.

    Raises:
        OSError: The profile directory or file could not be written.
        ValueError: A mutated configuration contains a nonfinite numeric value.
    """
    _write_json(config_paths()["runtime"], cfg.asdict())
    return cfg


def load_strategy(*, strict: bool = False) -> StrategyConfig:
    """Load strategy settings and recover invalid saved fields.

    Args:
        strict: Reject unreadable, malformed, duplicate-key or nonfinite saved JSON.

    Returns:
        The normalized strategy. Missing files use defaults; unreadable files
        use defaults only in non-strict mode.
        Invalid feature selections or window pairs use their respective defaults.

    Raises:
        OperatorConfigurationError: Strict loading could not read the saved object.
    """
    payload = _read_config_json(config_paths()["strategy"], strict=strict)
    windows = payload.get("feature_windows")
    if isinstance(windows, (list, tuple)) and len(windows) == 2:
        try:
            payload["feature_windows"] = tuple(
                parse_configuration_integer(value) for value in windows
            )
        except (TypeError, ValueError, OverflowError):
            payload["feature_windows"] = (10, 40)
    else:
        payload["feature_windows"] = (10, 40)
    enabled_features = payload.get("enabled_features")
    if isinstance(enabled_features, (list, tuple)):
        try:
            payload["enabled_features"] = normalize_enabled_features(enabled_features)
        except ValueError:
            payload["enabled_features"] = normalize_enabled_features()
    else:
        payload["enabled_features"] = normalize_enabled_features()
    return StrategyConfig(**_known_payload(payload, _STRATEGY_FIELD_NAMES))


def save_strategy(cfg: StrategyConfig) -> StrategyConfig:
    """Atomically save strategy settings to the local profile.

    Args:
        cfg: The strategy configuration to persist.

    Returns:
        The supplied configuration after the write completes.

    Raises:
        OSError: The profile directory or file could not be written.
        ValueError: A mutated configuration contains a nonfinite numeric value.
    """
    _write_json(config_paths()["strategy"], cfg.asdict())
    return cfg


class OperatorConfigurationError(ValueError):
    """The local profile failed validation before an operator report."""


def load_operator_configuration(
    load_runtime_fn: Callable[[], RuntimeConfig],
    load_strategy_fn: Callable[[], StrategyConfig],
) -> tuple[RuntimeConfig, StrategyConfig]:
    """Load a profile for an operator report.

    Args:
        load_runtime_fn: Zero-argument runtime loader.
        load_strategy_fn: Zero-argument strategy loader called after runtime succeeds.

    Returns:
        The runtime and strategy profiles, in that order.

    Raises:
        OperatorConfigurationError: Either loader rejected its configuration.
    """
    try:
        return load_runtime_fn(), load_strategy_fn()
    except ValueError:
        raise OperatorConfigurationError(
            "Local configuration is unavailable."
        ) from None


def _coalesce_prompt(value: str, current: str) -> str:
    candidate = value.strip()
    return candidate or current


def _prompt_bool(value: str, current: bool) -> bool:
    token = value.strip().lower()
    if token in {"y", "yes", "true", "1", "on"}:
        return True
    if token in {"n", "no", "false", "0", "off"}:
        return False
    return current


def prompt_runtime(
    current: RuntimeConfig,
    key_getter: Callable[[str], str] = input,
    secret_getter: Callable[[str], str] = getpass,
) -> RuntimeConfig:
    """Collect runtime settings and credentials for the local profile.

    Args:
        current: Configuration supplying defaults and unprompted fields.
        key_getter: Callback accepting a prompt and returning ordinary input.
        secret_getter: Callback accepting a prompt and returning credential input.

    Returns:
        A new configuration using the supplied responses and existing defaults.
        The caller can persist it with save_runtime.
    """

    market = _coalesce_prompt(
        key_getter(f"Market type [spot/futures] [{current.market_type}]: "),
        current.market_type,
    ).lower()
    if market not in {"spot", "futures"}:
        market = current.market_type

    symbol = _coalesce_prompt(
        key_getter(f"Trading symbol [{current.symbol}]: "),
        current.symbol,
    )
    symbol = normalize_symbol(symbol, default=current.symbol)
    if not is_supported_major_symbol(symbol, current.quote_asset):
        symbol = current.symbol if is_supported_major_symbol(current.symbol, current.quote_asset) else major_symbols_for_quote(current.quote_asset)[0]
    symbols = tuple(
        item for item in normalize_symbols(current.symbols, default=major_symbols_for_quote(current.quote_asset))
        if is_supported_major_symbol(item, current.quote_asset)
    )
    if not symbols:
        symbols = major_symbols_for_quote(current.quote_asset)
    if symbol not in symbols:
        symbols = (symbol, *symbols)

    return RuntimeConfig(
        symbol=symbol,
        symbols=symbols,
        quote_asset=current.quote_asset,
        interval=_coalesce_prompt(
            key_getter(f"Kline interval [{current.interval}]: "),
            current.interval,
        ),
        market_type=market,
        testnet=_prompt_bool(
            key_getter(f"Use Binance testnet? (y/n) [{'y' if current.testnet else 'n'}]: "),
            current.testnet,
        ),
        demo=_prompt_bool(
            key_getter(f"Use Binance Demo Trading API? (y/n) [{'y' if current.demo else 'n'}]: "),
            current.demo,
        ),
        api_key=_coalesce_prompt(
            secret_getter("Binance API key (blank to keep): "),
            current.api_key,
        ),
        api_secret=_coalesce_prompt(
            secret_getter("Binance API secret (blank to keep): "),
            current.api_secret,
        ),
        dry_run=_prompt_bool(
            key_getter(f"Paper-trading mode? (y/n) [{'y' if current.dry_run else 'n'}]: "),
            current.dry_run,
        ),
        validate_account=_prompt_bool(
            key_getter(f"Validate API credentials at startup? (y/n) [{'y' if current.validate_account else 'n'}]: "),
            current.validate_account,
        ),
        max_rate_calls_per_minute=current.max_rate_calls_per_minute,
        recv_window_ms=current.recv_window_ms,
        compute_backend=current.compute_backend,
        ai_enabled=current.ai_enabled,
        ai_provider=current.ai_provider,
        ai_model=current.ai_model,
        ai_require_gpu=current.ai_require_gpu,
        ai_min_free_vram_gb=current.ai_min_free_vram_gb,
        ai_min_free_ram_gb=current.ai_min_free_ram_gb,
        ai_min_model_parameters_b=current.ai_min_model_parameters_b,
        ai_allow_paper_fallback=current.ai_allow_paper_fallback,
        managed_usdc=current.managed_usdc,
        managed_btc=current.managed_btc,
    )
