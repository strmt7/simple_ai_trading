"""Validate and persist local strategy updates independently of model execution."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import sys
from typing import TYPE_CHECKING

from .assets import MAX_AUTONOMOUS_LEVERAGE
from .cli_parser import _STRATEGY_PROFILES
from .config import load_runtime, load_strategy, save_strategy
from .feature_contract import normalize_enabled_features
from .market_data import parse_market_amount
from .types import RuntimeConfig, StrategyConfig, parse_configuration_integer

if TYPE_CHECKING:
    from .api import BinanceClient

# Argument, strategy field, inclusive lower and optional upper bound.
_FLOAT_OPTIONS = (
    ("leverage", "leverage", 1.0, MAX_AUTONOMOUS_LEVERAGE),
    ("risk", "risk_per_trade", 0.0001, None),
    ("max_position", "max_position_pct", 0.0, 1.0),
    ("stop", "stop_loss_pct", 0.0, 0.99),
    ("take", "take_profit_pct", 0.0, 0.99),
    ("max_asset_allocation", "max_asset_allocation_pct", 0.01, 1.0),
    ("max_portfolio_risk", "max_portfolio_risk_pct", 0.0, 1.0),
    ("min_quote_volume_usdc", "min_quote_volume_usdc", 0.0, None),
    ("max_spread_bps", "max_spread_bps", 0.0, None),
    ("min_liquidity_score", "min_liquidity_score", 0.0, 1.0),
    ("max_regime_unpredictability", "max_regime_unpredictability", 0.0, 1.0),
    ("max_prediction_entropy", "max_prediction_entropy", 0.0, 1.0),
    ("min_model_confidence", "min_model_confidence", 0.0, 1.0),
    ("signal_threshold", "signal_threshold", 0.01, 0.99),
    ("max_drawdown", "max_drawdown_limit", 0.0, None),
    ("max_daily_loss", "max_daily_loss_pct", 0.0, 0.25),
    ("max_session_loss", "max_session_loss_pct", 0.0, 0.50),
    ("taker_fee_bps", "taker_fee_bps", 0.0, None),
    ("slippage_bps", "slippage_bps", 0.0, None),
    ("label_threshold", "label_threshold", 0.0001, None),
    ("confidence_beta", "confidence_beta", 0.0, 1.0),
    ("external_signal_max_adjustment", "external_signal_max_adjustment", 0.0, 0.20),
    ("external_signal_timeout", "external_signal_timeout_seconds", 0.1, 30.0),
    ("external_news_ai_timeout", "external_news_ai_timeout_seconds", 0.1, 30.0),
    ("external_provider_jitter", "external_signal_provider_jitter_seconds", 0.0, 30.0),
    ("external_poll_jitter", "external_signal_poll_jitter_seconds", 0.0, 60.0),
    ("source_grade_max_age_hours", "source_grade_max_age_hours", 0.0, 8760.0),
)
_INTEGER_OPTIONS = (
    ("max_open", "max_open_positions", 0, None),
    ("min_diversified_assets", "min_diversified_assets", 1, None),
    ("min_trade_count_24h", "min_trade_count_24h", 0, None),
    ("unpredictability_cooldown", "unpredictability_cooldown_minutes", 0, None),
    ("max_trades_per_day", "max_trades_per_day", 0, None),
    ("cooldown", "cooldown_minutes", 0, None),
    ("min_position_hold_bars", "min_position_hold_bars", 0, None),
    ("flat_signal_exit_grace_bars", "flat_signal_exit_grace_bars", 0, None),
    ("max_position_hold_bars", "max_position_hold_bars", 0, None),
    ("max_consecutive_losses", "max_consecutive_losses", 0, None),
    ("max_network_errors", "max_network_errors", 1, None),
    ("recovery_cooldown_seconds", "recovery_cooldown_seconds", 0, None),
    ("model_lookback", "model_lookback", 10, None),
    ("training_epochs", "training_epochs", 1, None),
    ("external_signal_min_providers", "external_signal_min_providers", 0, 120),
    ("external_signal_ttl", "external_signal_ttl_seconds", 0, None),
    ("external_news_provider_limit", "external_signal_news_provider_limit", 0, 120),
    ("external_provider_parallelism", "external_signal_provider_parallelism", 1, 64),
    ("source_grading_interval", "source_grading_interval_seconds", 60, None),
    ("source_grading_window_hours", "source_grading_window_hours", 1, None),
)


def parse_strategy_profile(raw: str) -> str:
    """Resolve a named strategy profile without applying any settings.

    Args:
        raw: Case-insensitive profile name; a blank name selects custom.

    Returns:
        The canonical supported profile name.

    Raises:
        ValueError: The name does not identify an available profile.
    """
    profile = raw.strip().lower() or "custom"
    if profile not in _STRATEGY_PROFILES:
        choices = "/".join(sorted(_STRATEGY_PROFILES))
        raise ValueError(f"Profile must be one of: {choices}.")
    return profile


def _bounded_options(args: argparse.Namespace) -> dict[str, object]:
    """Parse supplied numeric options before applying their established bounds.

    Args:
        args: Parsed namespace; absent or None values are not updates.

    Returns:
        Strategy field names and bounded numeric values.

    Raises:
        ValueError: An explicit value is not a finite amount or exact count.
    """
    updates: dict[str, object] = {}
    for options, parser in (
        (_FLOAT_OPTIONS, parse_market_amount),
        (_INTEGER_OPTIONS, parse_configuration_integer),
    ):
        for option, field, lower, upper in options:
            raw = getattr(args, option, None)
            if raw is None:
                continue
            try:
                value = parser(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"--{option.replace('_', '-')}: {exc}") from exc
            updates[field] = max(lower, value if upper is None else min(upper, value))
    return updates


def _feature_updates(
    args: argparse.Namespace, cfg: StrategyConfig
) -> dict[str, object]:
    updates: dict[str, object] = {}
    short = getattr(args, "feature_window_short", None)
    long = getattr(args, "feature_window_long", None)
    if short is not None or long is not None:
        short = max(
            1,
            parse_configuration_integer(
                cfg.feature_windows[0] if short is None else short
            ),
        )
        long = max(
            short + 1,
            parse_configuration_integer(
                cfg.feature_windows[1] if long is None else long
            ),
        )
        updates["feature_windows"] = (short, long)
    try:
        if getattr(args, "set_features", None):
            updates["enabled_features"] = normalize_enabled_features(
                [
                    part.strip()
                    for part in str(args.set_features).split(",")
                    if part.strip()
                ]
            )
        else:
            enabled = getattr(args, "enable_feature", None) or []
            disabled = getattr(args, "disable_feature", None) or []
            if enabled or disabled:
                selected = list(dict.fromkeys((*cfg.enabled_features, *enabled)))
                updates["enabled_features"] = normalize_enabled_features(
                    [feature for feature in selected if feature not in disabled]
                )
    except ValueError as exc:
        raise ValueError(f"Invalid feature selection: {exc}") from exc
    return updates


def strategy_updates(
    args: argparse.Namespace, cfg: StrategyConfig
) -> dict[str, object]:
    """Resolve a complete local update before acquiring any venue client.

    Args:
        args: Parsed strategy profile and explicit settings overrides.
        cfg: Current strategy, used for feature selection and window defaults.

    Returns:
        Profile defaults overlaid with validated and bounded explicit settings.

    Raises:
        ValueError: The requested profile, numeric value or feature selection is invalid.
    """
    try:
        profile = parse_strategy_profile(
            str(getattr(args, "profile", "custom") or "custom")
        )
    except ValueError as exc:
        raise ValueError(f"Invalid strategy profile: {exc}") from exc
    updates = dict(_STRATEGY_PROFILES[profile])
    updates.update(_bounded_options(args))
    if getattr(args, "risk_level", None) is not None:
        updates["risk_level"] = str(args.risk_level)
    if getattr(args, "reinvest_profits", False):
        updates["reinvest_profits"] = True
    if getattr(args, "no_reinvest_profits", False):
        if getattr(args, "reinvest_profits", False):
            raise ValueError("Conflicting profit reinvestment settings")
        updates["reinvest_profits"] = False
    for option, field in (
        ("external_signals", "external_signals_enabled"),
        ("external_news_ai", "external_news_ai_enabled"),
        ("source_grading", "source_grading_enabled"),
    ):
        if (value := getattr(args, option, None)) is not None:
            updates[field] = bool(value)
    for option, field in (
        ("external_news_ai_model", "external_news_ai_model"),
        ("external_news_ai_url", "external_news_ai_url"),
        ("telemetry_db", "telemetry_db_path"),
    ):
        if value := getattr(args, option, None):
            updates[field] = str(value)
    if getattr(args, "no_telemetry", None) is not None:
        updates["telemetry_enabled"] = not bool(args.no_telemetry)
    updates.update(_feature_updates(args, cfg))
    return updates


def command_strategy(
    args: argparse.Namespace,
    *,
    strategy_loader: Callable[[], StrategyConfig] | None = None,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    strategy_saver: Callable[[StrategyConfig], object] = save_strategy,
    client_factory: Callable[[RuntimeConfig], BinanceClient] | None = None,
) -> int:
    """Validate, optionally qualify explicit leverage, and save one local strategy.

    Args:
        args: Strategy profile and explicit settings.
        strategy_loader: Optional selected-strategy adapter.
        runtime_loader: Optional selected-runtime adapter.
        strategy_saver: Atomic local strategy publication adapter.
        client_factory: Optional owned venue client factory for explicit leverage.

    Returns:
        Zero after successful publication, or two on invalid input or failure.
    """
    try:
        cfg = (
            load_strategy(strict=True) if strategy_loader is None else strategy_loader()
        )
        runtime = (
            load_runtime(strict=True) if runtime_loader is None else runtime_loader()
        )
        updates = strategy_updates(args, cfg)
        candidate = StrategyConfig(**{**cfg.asdict(), **updates})
        rendered = json.dumps(candidate.asdict(), indent=2, allow_nan=False)
        if (
            getattr(args, "leverage", None) is not None
            and runtime.market_type == "futures"
            and runtime.api_key
            and runtime.api_secret
        ):
            from .api import BinanceAPIError, build_runtime_client, owned_market_client

            try:
                with owned_market_client(
                    (client_factory or build_runtime_client)(runtime)
                ) as client:
                    maximum = parse_configuration_integer(
                        client.get_max_leverage(runtime.symbol)
                    )
                    if maximum < 1:
                        raise ValueError("Venue leverage limit must be positive")
            except BinanceAPIError:
                # Preserve the established configured cap if the bracket is unavailable.
                print(
                    "Warning: unable to fetch leverage bracket; using configured cap.",
                    file=sys.stderr,
                )
                maximum = MAX_AUTONOMOUS_LEVERAGE
            candidate = StrategyConfig(
                **{**candidate.asdict(), "leverage": min(candidate.leverage, maximum)}
            )
            rendered = json.dumps(candidate.asdict(), indent=2, allow_nan=False)
        strategy_saver(candidate)
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        print(f"Strategy update failed: {exc}", file=sys.stderr)
        return 2
    print("Saved strategy settings.")
    if candidate.reinvest_profits:
        print(
            "WARNING: profit reinvestment is enabled; position sizing can compound losses as well as gains."
        )
    print(rendered)
    return 0
