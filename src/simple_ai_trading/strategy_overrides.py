"""Persist and apply model-selected execution strategy overrides."""

from __future__ import annotations

import math
from typing import Any

from .types import StrategyConfig

StrategyOverrideValue = int | float

_EXECUTION_STRATEGY_OVERRIDE_TYPES: dict[str, type[int] | type[float]] = {
    "leverage": float,
    "risk_per_trade": float,
    "max_position_pct": float,
    "max_open_positions": int,
    "stop_loss_pct": float,
    "take_profit_pct": float,
    "signal_threshold": float,
    "cooldown_minutes": int,
    "min_position_hold_bars": int,
    "flat_signal_exit_grace_bars": int,
    "max_position_hold_bars": int,
    "max_trades_per_day": int,
    "max_drawdown_limit": float,
    "confidence_beta": float,
    "taker_fee_bps": float,
    "slippage_bps": float,
}
EXECUTION_STRATEGY_OVERRIDE_KEYS: tuple[str, ...] = tuple(
    _EXECUTION_STRATEGY_OVERRIDE_TYPES
)


def _clean_override_value(
    value: object, expected_type: type[int] | type[float]
) -> StrategyOverrideValue | None:
    """Qualify one decoded override against its configured numeric type.

    Args:
        value: Decoded field value or value captured from a strategy.
        expected_type: Whether the field accepts whole or fractional values.

    Returns:
        The admitted numeric value, or None when the field is invalid.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        integer = int(value)
        if expected_type is float:
            try:
                float(integer)
            except OverflowError:
                return None
        return integer
    if isinstance(value, float) and math.isfinite(value):
        if expected_type is int and not value.is_integer():
            return None
        return float(value)
    return None


def clean_strategy_overrides(raw: object) -> dict[str, StrategyOverrideValue]:
    """Read execution settings recorded in a model artifact.

    Args:
        raw: Decoded model override fields.

    Returns:
        Supported finite numeric overrides. Count and duration fields
        require whole values.
    """

    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, StrategyOverrideValue] = {}
    for key, value in raw.items():
        key_text = str(key)
        expected_type = _EXECUTION_STRATEGY_OVERRIDE_TYPES.get(key_text)
        if expected_type is None:
            continue
        clean_value = _clean_override_value(value, expected_type)
        if clean_value is not None:
            cleaned[key_text] = clean_value
    return cleaned


def strategy_overrides_from_config(strategy: StrategyConfig) -> dict[str, StrategyOverrideValue]:
    """Capture the execution fields needed to reproduce a model's backtest.

    Args:
        strategy: Effective strategy used to evaluate the model.

    Returns:
        The supported numeric settings suitable for model persistence.
    """

    payload = strategy.asdict()
    return {
        key: value
        for key, expected_type in _EXECUTION_STRATEGY_OVERRIDE_TYPES.items()
        if (value := _clean_override_value(payload.get(key), expected_type)) is not None
    }


def apply_strategy_overrides(
    strategy: StrategyConfig,
    overrides: object,
    *,
    protected_keys: set[str] | frozenset[str] | tuple[str, ...] = (),
) -> StrategyConfig:
    """Apply valid persisted execution settings to the selected strategy.

    Args:
        strategy: Base execution settings selected by the operator.
        overrides: Decoded model override fields.
        protected_keys: Settings that must keep their selected values.

    Returns:
        The effective configuration with admitted overrides applied.
    """

    cleaned = clean_strategy_overrides(overrides)
    protected = set(protected_keys)
    for key in protected:
        cleaned.pop(key, None)
    if not cleaned:
        return strategy
    payload = strategy.asdict()
    payload.update(cleaned)
    return StrategyConfig(**payload)


def apply_model_strategy_overrides(
    strategy: StrategyConfig,
    model: Any,
    *,
    protected_keys: set[str] | frozenset[str] | tuple[str, ...] = (),
) -> StrategyConfig:
    """Apply the execution overrides carried by a trained model.

    Args:
        strategy: Base execution settings selected by the operator.
        model: Model carrying the saved strategy override fields.
        protected_keys: Settings that must keep their selected values.

    Returns:
        The effective configuration with admitted overrides applied.
    """

    return apply_strategy_overrides(
        strategy,
        getattr(model, "strategy_overrides", {}),
        protected_keys=protected_keys,
    )
