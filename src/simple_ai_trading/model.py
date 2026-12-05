"""Pure-stdlib training and inference utilities."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable, List, Mapping, Sequence, Tuple, cast

from .compute import (
    BackendInfo,
    backend_fallback_allowed,
    require_backend,
    resolve_backend,
    torch_device_for_backend,
)
from .features import FEATURE_VERSION, ModelRow, feature_dimension as _feature_dimension
from .model_evidence import evidence_integer, evidence_number
from .storage import write_json_atomic
from .strategy_overrides import StrategyOverrideValue, clean_strategy_overrides
from .threshold_counts import ThresholdCounts
from .trade_tape_features import TRADE_TAPE_FEATURES_PER_WINDOW


MAX_SERIALIZED_LIGHTGBM_TREES = 512
MAX_SERIALIZED_LIGHTGBM_NODES = 300_000
MAX_SERIALIZED_LIGHTGBM_DEPTH = 64


def feature_dimension(enabled_features: Sequence[str] | None = None) -> int:
    return _feature_dimension(enabled_features)


def _clamp(x: float, low: float, high: float) -> float:
    if not math.isfinite(x):
        return low
    return low if x < low else (high if x > high else x)


def _param_float(params: dict[str, Any] | None, key: str, default: float, *, low: float, high: float) -> float:
    raw = params.get(key, default) if isinstance(params, dict) else default
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        value = float(default)
    if not math.isfinite(value):
        value = float(default)
    return _clamp(value, low, high)


def _param_int(params: dict[str, Any] | None, key: str, default: int, *, low: int, high: int) -> int:
    raw = params.get(key, default) if isinstance(params, dict) else default
    try:
        value = int(raw)
    except (TypeError, ValueError, OverflowError):
        value = int(default)
    return max(int(low), min(int(high), value))


def _order_flow_summary(values: Sequence[float], params: dict[str, Any] | None) -> dict[str, float]:
    start = _param_int(params, "order_flow_start", -1, low=-1, high=100_000)
    width = _param_int(params, "order_flow_width", 9, low=1, high=64)
    count = _param_int(params, "order_flow_window_count", 0, low=0, high=32)
    fallback = {
        "taker_buy_ratio": 0.5,
        "signed_base": 0.0,
        "signed_quote": 0.0,
        "trade_impulse": 0.0,
        "quote_impulse": 0.0,
        "quote_per_trade_impulse": 0.0,
        "no_trade_ratio": 0.0,
        "flow_return_alignment": 0.0,
        "signed_ratio_delta": 0.0,
        "mean_abs_signed_ratio": 0.0,
        "flow_persistence": 0.0,
        "flow_acceleration": 0.0,
        "price_flow_divergence": 0.0,
    }
    if start < 0 or count <= 0 or len(values) <= start:
        return fallback
    groups: list[Sequence[float]] = []
    for index in range(count):
        group_start = start + index * width
        group_end = group_start + width
        if group_end <= len(values):
            groups.append(values[group_start:group_end])
    if not groups:
        return fallback

    def mean_at(offset: int, default: float = 0.0) -> float:
        items = [
            float(group[offset])
            for group in groups
            if len(group) > offset and math.isfinite(float(group[offset]))
        ]
        return sum(items) / len(items) if items else default

    no_trade = max(0.0, min(1.0, mean_at(6, 0.0)))
    quality = 1.0 - no_trade
    return {
        "taker_buy_ratio": _clamp(mean_at(0, 0.5), 0.0, 1.0),
        "signed_base": _clamp(mean_at(1, 0.0) * quality, -1.0, 1.0),
        "signed_quote": _clamp(mean_at(2, 0.0) * quality, -1.0, 1.0),
        "trade_impulse": _clamp(mean_at(3, 0.0) * quality, -1.0, 1.0),
        "quote_impulse": _clamp(mean_at(4, 0.0) * quality, -1.0, 1.0),
        "quote_per_trade_impulse": _clamp(mean_at(5, 0.0) * quality, -1.0, 1.0),
        "no_trade_ratio": no_trade,
        "flow_return_alignment": _clamp(mean_at(7, 0.0), -1.0, 1.0),
        "signed_ratio_delta": _clamp(mean_at(8, 0.0) * quality, -1.0, 1.0),
        "mean_abs_signed_ratio": _clamp(mean_at(9, 0.0), 0.0, 1.0),
        "flow_persistence": _clamp(mean_at(10, 0.0), -1.0, 1.0),
        "flow_acceleration": _clamp(mean_at(11, 0.0) * quality, -1.0, 1.0),
        "price_flow_divergence": _clamp(mean_at(12, 0.0), -1.0, 1.0),
    }


def _higher_timeframe_summary(values: Sequence[float], params: dict[str, Any] | None) -> dict[str, float]:
    start = _param_int(params, "higher_timeframe_start", -1, low=-1, high=100_000)
    width = _param_int(params, "higher_timeframe_width", 8, low=1, high=64)
    count = _param_int(params, "higher_timeframe_window_count", 0, low=0, high=32)
    fallback = {
        "available": 0.0,
        "return": 0.0,
        "mean_gap": 0.0,
        "realized_volatility": 0.0,
        "range": 0.0,
        "drawdown": 0.0,
        "bounce": 0.0,
        "volume_impulse": 0.0,
        "trade_impulse": 0.0,
    }
    if start < 0 or count <= 0 or len(values) <= start:
        return fallback
    groups: list[Sequence[float]] = []
    for index in range(count):
        group_start = start + index * width
        group_end = group_start + width
        if group_end <= len(values):
            groups.append(values[group_start:group_end])
    if not groups:
        return fallback

    def mean_at(offset: int, default: float = 0.0) -> float:
        items = [
            float(group[offset])
            for group in groups
            if len(group) > offset and math.isfinite(float(group[offset]))
        ]
        return sum(items) / len(items) if items else default

    return {
        "available": 1.0,
        "return": _clamp(mean_at(0, 0.0), -1.0, 1.0),
        "mean_gap": _clamp(mean_at(1, 0.0), -1.0, 1.0),
        "realized_volatility": _clamp(abs(mean_at(2, 0.0)), 0.0, 1.0),
        "range": _clamp(abs(mean_at(3, 0.0)), 0.0, 2.0),
        "drawdown": _clamp(mean_at(4, 0.0), -1.0, 0.0),
        "bounce": _clamp(mean_at(5, 0.0), 0.0, 2.0),
        "volume_impulse": _clamp(mean_at(6, 0.0), -5.0, 5.0),
        "trade_impulse": _clamp(mean_at(7, 0.0), -5.0, 5.0),
    }


def _trade_tape_summary(values: Sequence[float], params: dict[str, Any] | None) -> dict[str, float]:
    start = _param_int(params, "trade_tape_start", -1, low=-1, high=100_000)
    width = _param_int(params, "trade_tape_width", TRADE_TAPE_FEATURES_PER_WINDOW, low=1, high=64)
    count = _param_int(params, "trade_tape_window_count", 0, low=0, high=32)
    fallback = {
        "available": 0.0,
        "quality": 0.0,
        "buy_notional_ratio": 0.5,
        "signed_notional": 0.0,
        "signed_count": 0.0,
        "notional_impulse": 0.0,
        "count_impulse": 0.0,
        "large_trade_share": 0.0,
        "vwap_gap": 0.0,
        "micro_range": 0.0,
        "micro_drift": 0.0,
        "no_tape_ratio": 1.0,
        "signed_acceleration": 0.0,
        "flow_return_alignment": 0.0,
    }
    if start < 0 or count <= 0 or len(values) <= start:
        return fallback
    groups: list[Sequence[float]] = []
    for index in range(count):
        group_start = start + index * width
        group_end = group_start + width
        if group_end <= len(values):
            groups.append(values[group_start:group_end])
    if not groups:
        return fallback

    def mean_at(offset: int, default: float = 0.0) -> float:
        items = [
            float(group[offset])
            for group in groups
            if len(group) > offset and math.isfinite(float(group[offset]))
        ]
        return sum(items) / len(items) if items else default

    no_tape = _clamp(mean_at(9, 1.0), 0.0, 1.0)
    quality = 1.0 - no_tape
    return {
        "available": 1.0,
        "quality": quality,
        "buy_notional_ratio": _clamp(mean_at(0, 0.5), 0.0, 1.0),
        "signed_notional": _clamp(mean_at(1, 0.0) * quality, -1.0, 1.0),
        "signed_count": _clamp(mean_at(2, 0.0) * quality, -1.0, 1.0),
        "notional_impulse": _clamp(mean_at(3, 0.0) * quality, -1.0, 1.0),
        "count_impulse": _clamp(mean_at(4, 0.0) * quality, -1.0, 1.0),
        "large_trade_share": _clamp(mean_at(5, 0.0), 0.0, 1.0),
        "vwap_gap": _clamp(mean_at(6, 0.0), -1.0, 1.0),
        "micro_range": _clamp(mean_at(7, 0.0), 0.0, 1.0),
        "micro_drift": _clamp(mean_at(8, 0.0), -1.0, 1.0),
        "no_tape_ratio": no_tape,
        "signed_acceleration": _clamp(mean_at(10, 0.0) * quality, -1.0, 1.0),
        "flow_return_alignment": _clamp(mean_at(11, 0.0), -1.0, 1.0),
    }


def _blend(left: float, right: float, weight: float) -> float:
    weight = _clamp(weight, 0.0, 1.0)
    value = (left * (1.0 - weight)) + (right * weight)
    return value if math.isfinite(value) else 0.0


@dataclass(frozen=True)
class _RuleAlphaState:
    momentum_1: float
    momentum_3: float
    momentum_10: float
    momentum_20: float
    ema_spread: float
    rsi: float
    ema_gap: float
    relative_atr: float
    volatility_20: float
    volume_ratio: float
    trend_acceleration: float
    gap_to_vwap: float
    volume_trend: float
    order_flow: dict[str, float]
    higher_timeframe: dict[str, float]


def _apply_rule_alpha_deadband(
    score: float,
    params: dict[str, Any] | None,
) -> float:
    deadband = _param_float(params, "deadband", 0.04, low=0.0, high=0.95)
    magnitude = abs(score)
    if magnitude <= deadband:
        return 0.0
    adjusted = (magnitude - deadband) / max(1e-9, 1.0 - deadband)
    return _clamp(math.copysign(adjusted, score), -1.0, 1.0)


def _empirical_feature_edge_score(
    values: Sequence[float],
    params: dict[str, Any] | None,
) -> float:
    feature_index = _param_int(
        params,
        "feature_index",
        0,
        low=0,
        high=max(0, len(values) - 1),
    )
    threshold = _param_float(
        params,
        "feature_threshold",
        0.0,
        low=-1e12,
        high=1e12,
    )
    scale = max(
        1e-9,
        abs(
            _param_float(
                params,
                "feature_scale",
                1.0,
                low=1e-12,
                high=1e12,
            )
        ),
    )
    tail_direction = (
        1.0
        if _param_float(
            params,
            "tail_direction",
            1.0,
            low=-1.0,
            high=1.0,
        )
        >= 0.0
        else -1.0
    )
    trade_side = (
        1.0
        if _param_float(
            params,
            "trade_side",
            1.0,
            low=-1.0,
            high=1.0,
        )
        >= 0.0
        else -1.0
    )
    confidence = _param_float(
        params,
        "edge_confidence",
        1.0,
        low=0.0,
        high=1.0,
    )
    slope = _param_float(
        params,
        "edge_slope",
        1.0,
        low=0.1,
        high=20.0,
    )
    value = float(values[feature_index]) if feature_index < len(values) else 0.0
    if not math.isfinite(value):
        value = threshold
    delta = tail_direction * (value - threshold) / scale

    if "second_feature_index" in (params or {}):
        second_index = _param_int(
            params,
            "second_feature_index",
            0,
            low=0,
            high=max(0, len(values) - 1),
        )
        second_threshold = _param_float(
            params,
            "second_feature_threshold",
            0.0,
            low=-1e12,
            high=1e12,
        )
        second_scale = max(
            1e-9,
            abs(
                _param_float(
                    params,
                    "second_feature_scale",
                    1.0,
                    low=1e-12,
                    high=1e12,
                )
            ),
        )
        second_tail = (
            1.0
            if _param_float(
                params,
                "second_tail_direction",
                1.0,
                low=-1.0,
                high=1.0,
            )
            >= 0.0
            else -1.0
        )
        second_value = (
            float(values[second_index])
            if second_index < len(values)
            else second_threshold
        )
        if not math.isfinite(second_value):
            second_value = second_threshold
        second_delta = second_tail * (second_value - second_threshold) / second_scale
        delta = min(delta, second_delta)

    strength = math.tanh(max(0.0, delta) * slope)
    score = trade_side * max(0.0, strength) * confidence
    return _apply_rule_alpha_deadband(score, params)


def _blend_rule_alpha_trade_tape(
    order_flow: dict[str, float],
    trade_tape: dict[str, float],
) -> dict[str, float]:
    if trade_tape["available"] <= 0.0:
        return order_flow

    tape_weight = _clamp(
        0.35 + 0.45 * trade_tape["quality"],
        0.0,
        0.80,
    )
    blended = dict(order_flow)
    blended["taker_buy_ratio"] = _clamp(
        _blend(
            order_flow["taker_buy_ratio"],
            trade_tape["buy_notional_ratio"],
            tape_weight,
        ),
        0.0,
        1.0,
    )
    blended["signed_base"] = _clamp(
        _blend(
            order_flow["signed_base"],
            trade_tape["signed_notional"],
            tape_weight,
        ),
        -1.0,
        1.0,
    )
    blended["signed_quote"] = _clamp(
        _blend(
            order_flow["signed_quote"],
            trade_tape["signed_notional"],
            tape_weight,
        ),
        -1.0,
        1.0,
    )
    blended["trade_impulse"] = _clamp(
        _blend(
            order_flow["trade_impulse"],
            trade_tape["count_impulse"],
            tape_weight,
        ),
        -1.0,
        1.0,
    )
    blended["quote_impulse"] = _clamp(
        _blend(
            order_flow["quote_impulse"],
            trade_tape["notional_impulse"],
            tape_weight,
        ),
        -1.0,
        1.0,
    )
    blended["quote_per_trade_impulse"] = _clamp(
        _blend(
            order_flow["quote_per_trade_impulse"],
            trade_tape["large_trade_share"],
            tape_weight,
        ),
        -1.0,
        1.0,
    )
    blended["no_trade_ratio"] = min(
        order_flow["no_trade_ratio"],
        trade_tape["no_tape_ratio"],
    )
    blended["flow_return_alignment"] = _clamp(
        _blend(
            order_flow["flow_return_alignment"],
            trade_tape["flow_return_alignment"],
            tape_weight,
        ),
        -1.0,
        1.0,
    )
    blended["signed_ratio_delta"] = _clamp(
        _blend(
            order_flow["signed_ratio_delta"],
            trade_tape["signed_acceleration"],
            tape_weight,
        ),
        -1.0,
        1.0,
    )
    blended["mean_abs_signed_ratio"] = _clamp(
        max(
            order_flow["mean_abs_signed_ratio"],
            abs(trade_tape["signed_notional"]),
        ),
        0.0,
        1.0,
    )
    blended["flow_acceleration"] = _clamp(
        _blend(
            order_flow["flow_acceleration"],
            trade_tape["signed_acceleration"],
            tape_weight,
        ),
        -1.0,
        1.0,
    )
    tape_divergence = math.tanh(
        (trade_tape["signed_notional"] * 2.0)
        - (trade_tape["micro_drift"] * 1.4)
        - (trade_tape["vwap_gap"] * 0.8)
    )
    blended["price_flow_divergence"] = _clamp(
        _blend(
            order_flow["price_flow_divergence"],
            tape_divergence,
            tape_weight,
        ),
        -1.0,
        1.0,
    )
    return blended


def _rule_alpha_state(
    values: Sequence[float],
    params: dict[str, Any] | None,
) -> _RuleAlphaState:
    padded = list(values[:13])
    while len(padded) < 13:
        padded.append(0.0)
    order_flow = _order_flow_summary(values, params)
    higher_timeframe = _higher_timeframe_summary(values, params)
    trade_tape = _trade_tape_summary(values, params)
    order_flow = _blend_rule_alpha_trade_tape(order_flow, trade_tape)
    return _RuleAlphaState(
        momentum_1=padded[0],
        momentum_3=padded[1],
        momentum_10=padded[2],
        momentum_20=padded[3],
        ema_spread=padded[4],
        rsi=_clamp(padded[5], 0.0, 1.0),
        ema_gap=padded[6],
        relative_atr=abs(padded[7]),
        volatility_20=abs(padded[8]),
        volume_ratio=padded[9],
        trend_acceleration=padded[10],
        gap_to_vwap=padded[11],
        volume_trend=padded[12],
        order_flow=order_flow,
        higher_timeframe=higher_timeframe,
    )


def _classic_rule_alpha_score(
    family: str,
    state: _RuleAlphaState,
) -> float | None:
    if family == "mean_reversion_vwap":
        return (
            0.36 * math.tanh((0.42 - state.rsi) * 5.4)
            - 0.30 * math.tanh(state.gap_to_vwap * 135.0)
            - 0.16 * math.tanh(state.momentum_3 * 185.0)
            + 0.10 * math.tanh(state.volume_ratio * 1.7)
            - 0.08 * math.tanh(state.ema_gap * 110.0)
        )
    if family == "trend_pullback":
        trend = (
            0.46 * math.tanh(state.momentum_20 * 95.0)
            + 0.26 * math.tanh(state.momentum_10 * 115.0)
            + 0.16 * math.tanh(state.ema_gap * 125.0)
            + 0.12 * math.tanh(state.volume_trend * 4.0)
        )
        pullback = -0.34 * math.tanh(state.momentum_3 * 180.0) - 0.18 * math.tanh(
            state.momentum_1 * 240.0
        )
        return trend + pullback + 0.10 * math.tanh(state.trend_acceleration * 260.0)
    if family == "volatility_breakout":
        direction = (
            0.44 * math.tanh(state.momentum_1 * 320.0)
            + 0.34 * math.tanh(state.momentum_3 * 190.0)
            + 0.14 * math.tanh(state.momentum_10 * 120.0)
            + 0.08 * math.tanh(state.trend_acceleration * 260.0)
        )
        expansion = 0.55 + 0.45 * math.tanh(
            (state.relative_atr + state.volatility_20) * 95.0 + state.volume_ratio * 1.1
        )
        return direction * expansion
    if family == "volume_flow_proxy":
        flow = (
            0.34 * math.tanh(state.volume_ratio * 2.3)
            + 0.28 * math.tanh(state.volume_trend * 4.5)
            + 0.22 * math.tanh(state.trend_acceleration * 260.0)
        )
        direction = (
            0.42 * math.tanh(state.momentum_1 * 300.0)
            + 0.34 * math.tanh(state.momentum_3 * 180.0)
            + 0.24 * math.tanh(state.momentum_10 * 120.0)
        )
        return direction * (0.55 + 0.45 * math.tanh(flow))
    return None


def _flow_rule_alpha_score(
    family: str,
    state: _RuleAlphaState,
) -> float | None:
    order_flow = state.order_flow
    if family == "order_flow_momentum":
        flow_pressure = (
            0.34 * math.tanh(order_flow["signed_base"] * 2.6)
            + 0.30 * math.tanh(order_flow["signed_quote"] * 2.6)
            + 0.16 * math.tanh(order_flow["signed_ratio_delta"] * 3.4)
            + 0.10 * math.tanh(order_flow["flow_return_alignment"] * 2.0)
            + 0.06 * math.tanh(order_flow["trade_impulse"] * 1.6)
            + 0.04 * math.tanh(order_flow["quote_impulse"] * 1.6)
        )
        price_confirmation = (
            0.36 * math.tanh(state.momentum_1 * 260.0)
            + 0.30 * math.tanh(state.momentum_3 * 170.0)
            + 0.18 * math.tanh(state.momentum_10 * 105.0)
            + 0.16 * math.tanh(state.ema_gap * 105.0)
        )
        liquidity_penalty = 0.18 * math.tanh(order_flow["no_trade_ratio"] * 4.0)
        return 0.62 * flow_pressure + 0.38 * price_confirmation - liquidity_penalty
    if family == "flow_reversion":
        exhaustion = (
            0.36 * math.tanh(order_flow["signed_base"] * 2.4)
            + 0.30 * math.tanh(order_flow["signed_quote"] * 2.4)
            + 0.16 * math.tanh(order_flow["quote_per_trade_impulse"] * 1.8)
        )
        stretched_price = (
            0.32 * math.tanh(state.gap_to_vwap * 145.0)
            + 0.24 * math.tanh(state.momentum_3 * 170.0)
            + 0.18 * math.tanh((state.rsi - 0.50) * 4.6)
        )
        return -0.58 * exhaustion * abs(stretched_price) - 0.42 * stretched_price
    if family == "flow_consensus_breakout":
        consensus = (
            0.22 * math.tanh(order_flow["signed_base"] * 2.8)
            + 0.20 * math.tanh(order_flow["signed_quote"] * 2.8)
            + 0.16 * math.tanh(order_flow["signed_ratio_delta"] * 3.2)
            + 0.14 * math.tanh(order_flow["flow_acceleration"] * 3.0)
            + 0.12 * math.tanh(order_flow["flow_persistence"] * 2.2)
            + 0.08 * math.tanh(order_flow["flow_return_alignment"] * 2.0)
            + 0.08 * math.tanh((order_flow["taker_buy_ratio"] - 0.5) * 5.0)
        )
        price_confirmation = (
            0.38 * math.tanh(state.momentum_1 * 280.0)
            + 0.30 * math.tanh(state.momentum_3 * 190.0)
            + 0.18 * math.tanh(state.momentum_10 * 120.0)
            + 0.14 * math.tanh(state.trend_acceleration * 250.0)
        )
        flow_quality = 1.0 - _clamp(
            order_flow["no_trade_ratio"],
            0.0,
            1.0,
        )
        flow_strength = 0.55 + 0.45 * math.tanh(
            order_flow["mean_abs_signed_ratio"] * 4.0
        )
        return (
            flow_quality
            * flow_strength
            * (0.68 * consensus + 0.32 * price_confirmation)
        )
    if family == "liquidity_absorption_reversal":
        absorption = (
            0.34 * math.tanh(order_flow["price_flow_divergence"] * 2.6)
            + 0.24 * math.tanh(order_flow["signed_base"] * 2.0)
            + 0.20 * math.tanh(order_flow["signed_quote"] * 2.0)
            - 0.12 * math.tanh(order_flow["flow_return_alignment"] * 2.0)
            + 0.10 * math.tanh(order_flow["mean_abs_signed_ratio"] * 3.0)
        )
        stretch = (
            0.34 * math.tanh(state.gap_to_vwap * 150.0)
            + 0.24 * math.tanh(state.momentum_3 * 180.0)
            + 0.18 * math.tanh(state.momentum_10 * 120.0)
            + 0.14 * math.tanh((state.rsi - 0.50) * 4.8)
        )
        return -0.58 * absorption - 0.42 * stretch
    if family == "micro_flow_scalp":
        flow_pressure = (
            0.24 * math.tanh(order_flow["signed_base"] * 3.2)
            + 0.22 * math.tanh(order_flow["signed_quote"] * 3.0)
            + 0.18 * math.tanh(order_flow["signed_ratio_delta"] * 4.0)
            + 0.14 * math.tanh(order_flow["flow_acceleration"] * 3.2)
            + 0.10 * math.tanh((order_flow["taker_buy_ratio"] - 0.5) * 6.0)
            + 0.08 * math.tanh(order_flow["trade_impulse"] * 2.0)
            + 0.04 * math.tanh(order_flow["quote_impulse"] * 2.0)
        )
        price_tape = (
            0.40 * math.tanh(state.momentum_1 * 360.0)
            + 0.30 * math.tanh(state.momentum_3 * 220.0)
            + 0.18 * math.tanh(state.trend_acceleration * 300.0)
            + 0.12 * math.tanh(state.ema_gap * 120.0)
        )
        liquidity_quality = 1.0 - _clamp(
            order_flow["no_trade_ratio"],
            0.0,
            1.0,
        )
        return liquidity_quality * (0.68 * flow_pressure + 0.32 * price_tape)
    if family == "vwap_snapback_scalp":
        stretch = (
            0.42 * math.tanh(state.gap_to_vwap * 180.0)
            + 0.24 * math.tanh(state.momentum_3 * 210.0)
            + 0.18 * math.tanh((state.rsi - 0.50) * 5.2)
            + 0.16 * math.tanh(state.ema_gap * 130.0)
        )
        exhaustion = (
            0.30 * math.tanh(order_flow["price_flow_divergence"] * 2.8)
            + 0.22 * math.tanh(order_flow["signed_ratio_delta"] * 3.0)
            - 0.18 * math.tanh(order_flow["flow_return_alignment"] * 2.4)
            + 0.16 * math.tanh(order_flow["mean_abs_signed_ratio"] * 3.2)
        )
        participation = 0.72 + 0.28 * math.tanh(
            order_flow["mean_abs_signed_ratio"] * 3.0
        )
        return -participation * (0.64 * stretch + 0.36 * exhaustion)
    if family == "liquidity_sweep_reversal":
        sweep = (
            0.28 * math.tanh(order_flow["signed_base"] * 3.2)
            + 0.24 * math.tanh(order_flow["signed_quote"] * 3.0)
            + 0.18 * math.tanh(order_flow["trade_impulse"] * 2.2)
            + 0.16 * math.tanh(order_flow["quote_impulse"] * 2.0)
            + 0.14 * math.tanh(order_flow["flow_acceleration"] * 2.8)
        )
        price_stretch = (
            0.34 * math.tanh(state.gap_to_vwap * 165.0)
            + 0.26 * math.tanh(state.momentum_3 * 190.0)
            + 0.20 * math.tanh(state.momentum_10 * 130.0)
            + 0.20 * math.tanh((state.rsi - 0.50) * 4.8)
        )
        divergence = math.tanh(order_flow["price_flow_divergence"] * 3.0)
        return (
            -0.52 * sweep * abs(price_stretch)
            - 0.30 * price_stretch
            - 0.18 * divergence
        )
    if family == "compression_breakout_scalp":
        direction = (
            0.42 * math.tanh(state.momentum_1 * 360.0)
            + 0.28 * math.tanh(state.momentum_3 * 230.0)
            + 0.18 * math.tanh(order_flow["signed_base"] * 2.6)
            + 0.12 * math.tanh(order_flow["flow_acceleration"] * 2.8)
        )
        compression = 1.0 - math.tanh((state.relative_atr + state.volatility_20) * 75.0)
        participation = (
            0.46
            + 0.24 * math.tanh(state.volume_ratio * 1.8)
            + 0.18 * math.tanh(abs(order_flow["signed_base"]) * 2.4)
            + 0.12 * math.tanh(order_flow["mean_abs_signed_ratio"] * 3.0)
        )
        liquidity_quality = 1.0 - 0.5 * _clamp(
            order_flow["no_trade_ratio"],
            0.0,
            1.0,
        )
        return (
            direction * (0.55 + 0.45 * compression) * participation * liquidity_quality
        )
    if family == "volume_synchronized_flow":
        flow_direction = (
            0.24 * math.tanh(order_flow["signed_base"] * 2.7)
            + 0.22 * math.tanh(order_flow["signed_quote"] * 2.7)
            + 0.16 * math.tanh(order_flow["signed_ratio_delta"] * 3.2)
            + 0.14 * math.tanh(order_flow["flow_acceleration"] * 2.8)
            + 0.10 * math.tanh((order_flow["taker_buy_ratio"] - 0.5) * 5.0)
            + 0.08 * math.tanh(order_flow["flow_persistence"] * 2.0)
            + 0.06 * math.tanh(order_flow["quote_per_trade_impulse"] * 1.8)
        )
        price_direction = (
            0.30 * math.tanh(state.momentum_1 * 280.0)
            + 0.24 * math.tanh(state.momentum_3 * 190.0)
            + 0.18 * math.tanh(state.momentum_10 * 115.0)
            + 0.14 * math.tanh(state.trend_acceleration * 240.0)
            + 0.08 * math.tanh(state.ema_gap * 105.0)
            - 0.06 * math.tanh(state.gap_to_vwap * 125.0)
        )
        participation = (
            0.42
            + 0.22 * math.tanh(state.volume_ratio * 1.6)
            + 0.18 * math.tanh(order_flow["trade_impulse"] * 1.8)
            + 0.18 * math.tanh(order_flow["quote_impulse"] * 1.8)
        )
        synchronization = 0.50 + 0.50 * math.tanh(
            order_flow["flow_return_alignment"] * 2.4
        )
        flow_strength = 0.58 + 0.42 * math.tanh(
            order_flow["mean_abs_signed_ratio"] * 3.4
        )
        liquidity_quality = 1.0 - _clamp(
            order_flow["no_trade_ratio"],
            0.0,
            1.0,
        )
        divergence_penalty = 0.18 * math.tanh(
            abs(order_flow["price_flow_divergence"]) * 2.8
        )
        direction_sign = flow_direction if flow_direction != 0.0 else price_direction
        return (
            liquidity_quality
            * flow_strength
            * (0.62 * synchronization * flow_direction + 0.38 * price_direction)
            * (0.72 + 0.28 * participation)
        ) - divergence_penalty * math.copysign(1.0, direction_sign)
    if family == "adaptive_tape_regime":
        trend = (
            0.30 * math.tanh(state.momentum_1 * 310.0)
            + 0.24 * math.tanh(state.momentum_3 * 210.0)
            + 0.18 * math.tanh(state.momentum_10 * 130.0)
            + 0.18 * math.tanh(order_flow["signed_base"] * 2.8)
            + 0.10 * math.tanh(order_flow["flow_acceleration"] * 2.8)
        )
        reversion = -(
            0.36 * math.tanh(state.gap_to_vwap * 155.0)
            + 0.24 * math.tanh(state.momentum_3 * 175.0)
            + 0.20 * math.tanh((state.rsi - 0.50) * 4.6)
            + 0.20 * math.tanh(order_flow["price_flow_divergence"] * 2.4)
        )
        persistence = math.tanh(
            order_flow["flow_persistence"] * 2.4
            + order_flow["flow_return_alignment"] * 1.8
        )
        trend_weight = 0.5 + 0.5 * persistence
        return trend_weight * trend + (1.0 - trend_weight) * reversion
    return None


def _regime_rule_alpha_score(
    family: str,
    state: _RuleAlphaState,
) -> float:
    order_flow = state.order_flow
    higher_timeframe = state.higher_timeframe
    if family == "higher_timeframe_alignment":
        if higher_timeframe["available"] <= 0.0:
            return 0.0
        broad_direction = (
            0.30 * math.tanh(higher_timeframe["return"] * 105.0)
            + 0.22 * math.tanh(higher_timeframe["mean_gap"] * 125.0)
            + 0.14 * math.tanh(higher_timeframe["bounce"] * 32.0)
            + 0.14 * math.tanh(higher_timeframe["drawdown"] * 32.0)
            + 0.10 * math.tanh(higher_timeframe["volume_impulse"] * 1.5)
            + 0.10 * math.tanh(higher_timeframe["trade_impulse"] * 1.5)
        )
        local_direction = (
            0.24 * math.tanh(state.momentum_1 * 300.0)
            + 0.22 * math.tanh(state.momentum_3 * 210.0)
            + 0.18 * math.tanh(state.momentum_10 * 130.0)
            + 0.14 * math.tanh(state.ema_gap * 115.0)
            + 0.12 * math.tanh(order_flow["signed_base"] * 2.4)
            + 0.10 * math.tanh(order_flow["flow_acceleration"] * 2.4)
        )
        same_direction = broad_direction * local_direction
        alignment = 0.42 + 0.58 * (0.5 + 0.5 * math.tanh(same_direction * 5.0))
        volatility_penalty = 0.35 * math.tanh(
            higher_timeframe["realized_volatility"] * 130.0
            + higher_timeframe["range"] * 32.0
        )
        participation = (
            0.64
            + 0.18 * math.tanh(higher_timeframe["volume_impulse"] * 1.4)
            + 0.18 * math.tanh(state.volume_ratio * 1.8)
        )
        flow_quality = 1.0 - 0.5 * _clamp(
            order_flow["no_trade_ratio"],
            0.0,
            1.0,
        )
        return (
            alignment
            * max(0.20, 1.0 - volatility_penalty)
            * participation
            * flow_quality
            * (0.54 * local_direction + 0.46 * broad_direction)
        )

    if family == "directional_regime_rider":
        broad_direction = (
            0.28 * math.tanh(state.momentum_20 * 115.0)
            + 0.20 * math.tanh(state.momentum_10 * 135.0)
            + 0.16 * math.tanh(state.ema_gap * 125.0)
        )
        if higher_timeframe["available"] > 0.0:
            broad_direction = (
                0.42 * math.tanh(higher_timeframe["return"] * 130.0)
                + 0.18 * math.tanh(higher_timeframe["mean_gap"] * 150.0)
                + 0.12 * math.tanh(higher_timeframe["volume_impulse"] * 1.4)
                + 0.12 * math.tanh(higher_timeframe["trade_impulse"] * 1.4)
                + 0.16 * broad_direction
            )
        local_confirmation = (
            0.30 * math.tanh(state.momentum_3 * 220.0)
            + 0.20 * math.tanh(state.momentum_1 * 320.0)
            + 0.18 * math.tanh(order_flow["signed_base"] * 2.6)
            + 0.14 * math.tanh(order_flow["flow_acceleration"] * 2.8)
            + 0.10 * math.tanh(order_flow["flow_persistence"] * 2.0)
            + 0.08 * math.tanh((order_flow["taker_buy_ratio"] - 0.5) * 5.0)
        )
        agreement = 0.55 + 0.45 * math.tanh(
            (broad_direction * local_confirmation) * 5.0
        )
        liquidity_quality = 1.0 - _clamp(
            order_flow["no_trade_ratio"],
            0.0,
            1.0,
        )
        volatility_drag = 0.30 * math.tanh(
            (
                state.relative_atr
                + state.volatility_20
                + higher_timeframe["realized_volatility"]
            )
            * 90.0
        )
        return (
            max(0.25, 1.0 - volatility_drag)
            * (0.70 * broad_direction + 0.30 * local_confirmation)
            * (0.70 + 0.30 * agreement)
            * (0.55 + 0.45 * liquidity_quality)
        )

    return (
        0.32 * math.tanh(state.momentum_20 * 90.0)
        + 0.27 * math.tanh(state.momentum_10 * 115.0)
        + 0.18 * math.tanh(state.momentum_3 * 165.0)
        - 0.11 * math.tanh(state.ema_spread * 95.0)
        + 0.08 * math.tanh(state.volume_ratio * 2.0)
        + 0.04 * math.tanh((state.relative_atr + state.volatility_20) * 85.0)
    )


def _rule_alpha_family_score(
    family: str,
    state: _RuleAlphaState,
) -> float:
    score = _classic_rule_alpha_score(family, state)
    if score is not None:
        return score
    score = _flow_rule_alpha_score(family, state)
    if score is not None:
        return score
    return _regime_rule_alpha_score(family, state)


def _rule_alpha_score_from_values(
    values: Sequence[float],
    params: dict[str, Any] | None,
) -> float:
    """Return a causal, interpretable long/short alpha score."""

    family = str((params or {}).get("family", "momentum_breakout")).strip().lower()
    if family == "empirical_feature_edge":
        return _empirical_feature_edge_score(values, params)
    score = _rule_alpha_family_score(
        family,
        _rule_alpha_state(values, params),
    )
    return _apply_rule_alpha_deadband(score, params)


class ModelLoadError(ValueError):
    """Raised when a model artifact is invalid or incompatible."""


class ModelFeatureMismatchError(ModelLoadError):
    """Raised when feature metadata diverges between model and current runtime."""


@dataclass
class EnsembleMember:
    weights: List[float]
    bias: float
    feature_means: List[float]
    feature_stds: List[float]
    seed: int = 7
    epochs: int = 0
    best_epoch: int | None = None
    training_loss: float | None = None
    validation_loss: float | None = None


@dataclass
class HybridPrototype:
    features: List[float]
    label: int
    timestamp: int = 0
    close: float = 0.0


@dataclass
class HybridExpert:
    name: str
    kind: str
    weight: float
    prototypes: List[HybridPrototype] = field(default_factory=list)
    k: int = 21
    bandwidth: float = 1.0
    alpha: float = 1.0
    feature_count: int = 13
    notes: str = ""
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _PayoffExpertPrediction:
    schema: str
    clip_bps: float
    deadband_bps: float
    signed_score: float | None = None
    long_score: float | None = None
    short_score: float | None = None
    long_enabled: bool = False
    short_enabled: bool = False


@dataclass
class TrainedModel:
    weights: List[float]
    bias: float
    feature_dim: int
    epochs: int
    feature_means: List[float]
    feature_stds: List[float]
    feature_version: str = FEATURE_VERSION
    feature_signature: str | None = None
    learning_rate: float = 0.05
    l2_penalty: float = 1e-4
    seed: int = 7
    class_weight_pos: float = 1.0
    class_weight_neg: float = 1.0
    focal_gamma: float = 0.0
    decision_threshold: float | None = None
    long_decision_threshold: float | None = None
    short_decision_threshold: float | None = None
    calibration_size: int = 0
    validation_size: int = 0
    training_cutoff_timestamp: int | None = None
    best_epoch: int | None = None
    training_loss: float | None = None
    validation_loss: float | None = None
    quality_score: float | None = None
    quality_warnings: List[str] = field(default_factory=list)
    probability_temperature: float = 1.0
    probability_inverted: bool = False
    probability_calibration_size: int = 0
    probability_log_loss_before: float | None = None
    probability_log_loss_after: float | None = None
    probability_brier_before: float | None = None
    probability_brier_after: float | None = None
    probability_ece_before: float | None = None
    probability_ece_after: float | None = None
    probability_calibration_backend_requested: str = "cpu"
    probability_calibration_backend_kind: str = "cpu"
    probability_calibration_backend_device: str = "cpu"
    probability_calibration_backend_reason: str = ""
    threshold_source: str | None = None
    threshold_calibration_score: float | None = None
    threshold_calibration_pnl: float | None = None
    threshold_calibration_trades: int = 0
    threshold_diagnostic_best_threshold: float | None = None
    threshold_diagnostic_best_score: float | None = None
    threshold_diagnostic_best_pnl: float | None = None
    threshold_diagnostic_best_trades: int = 0
    threshold_diagnostic_best_long_threshold: float | None = None
    threshold_diagnostic_best_short_threshold: float | None = None
    strategy_overrides: dict[str, StrategyOverrideValue] = field(default_factory=dict)
    ensemble_members: List[EnsembleMember] = field(default_factory=list)
    training_backend_requested: str = "cpu"
    training_backend_kind: str = "cpu"
    training_backend_device: str = "cpu"
    training_backend_vendor: str = "Python stdlib"
    training_backend_reason: str = ""
    feature_stats_backend_requested: str = "cpu"
    feature_stats_backend_kind: str = "cpu"
    feature_stats_backend_device: str = "cpu"
    feature_stats_backend_reason: str = ""
    model_family: str = "advanced_logistic"
    model_candidate_count: int = 1
    model_selected_candidate: str = "default"
    model_selection_score: float | None = None
    round_candidate_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    hybrid_base_weight: float = 1.0
    hybrid_experts: List[HybridExpert] = field(default_factory=list)
    hybrid_profile: str = ""
    hybrid_base_score: float | None = None
    hybrid_best_score: float | None = None
    hybrid_evaluated_profiles: int = 0
    hybrid_dense_mlp_attempt: dict[str, Any] = field(default_factory=dict)
    hybrid_payoff_ranker_attempt: list[dict[str, Any]] = field(default_factory=list)
    hybrid_payoff_ranker_failures: list[dict[str, Any]] = field(default_factory=list)
    hybrid_profile_attempts: list[dict[str, Any]] = field(default_factory=list)
    rule_alpha_profile: str = ""
    rule_alpha_family: str = ""
    rule_alpha_best_score: float | None = None
    rule_alpha_best_pnl: float | None = None
    rule_alpha_best_closed_trades: int = 0
    rule_alpha_best_win_rate: float | None = None
    rule_alpha_best_profit_factor: float | None = None
    rule_alpha_best_max_drawdown: float | None = None
    rule_alpha_best_exit_reason_counts: dict[str, int] = field(default_factory=dict)
    rule_alpha_best_side_counts: dict[str, int] = field(default_factory=dict)
    rule_alpha_best_reject_reason: str = ""
    rule_alpha_probability_inverted: bool = False
    rule_alpha_evaluated_candidates: int = 0
    rule_alpha_candidate_summary: dict[str, Any] = field(default_factory=dict)
    meta_label_policy: dict[str, Any] = field(default_factory=dict)
    selection_risk: dict[str, Any] = field(default_factory=dict)
    execution_validation: dict[str, Any] = field(default_factory=dict)

    def _normalize(self, features: Tuple[float, ...]) -> Tuple[float, ...]:
        if len(features) != self.feature_dim:
            raise ValueError("Feature dimension does not match this model")
        if not self.feature_stds:
            return features
        return tuple(
            (x - mean_) / std_ if std_ != 0 else (x - mean_)
            for x, mean_, std_ in zip(features, self.feature_means, self.feature_stds, strict=True)
        )

    def _linear_score(self, features: Tuple[float, ...]) -> float:
        score = self.bias
        for weight, value in zip(self.weights, self._normalize(features), strict=True):
            score += weight * value
        return _bounded_linear_score(score)

    def _member_probability(self, member: EnsembleMember, features: Tuple[float, ...]) -> float:
        score = _linear_score_with_stats(
            weights=member.weights,
            bias=member.bias,
            means=member.feature_means,
            stds=member.feature_stds,
            features=features,
            feature_dim=self.feature_dim,
        )
        return _sigmoid(_temperature_scaled_score(score, self.probability_temperature))

    def _base_probability(self, features: Tuple[float, ...]) -> float:
        if self.ensemble_members:
            probabilities = [self._member_probability(member, features) for member in self.ensemble_members]
            return sum(probabilities) / len(probabilities)
        score = _temperature_scaled_score(self._linear_score(features), self.probability_temperature)
        return _sigmoid(score)

    def _normalized_for_expert(self, features: Tuple[float, ...]) -> list[float]:
        return list(self._normalize(features))

    def _lorentzian_probability(self, expert: HybridExpert, features: Tuple[float, ...]) -> float | None:
        if not expert.prototypes:
            return None
        normalized = self._normalized_for_expert(features)
        distances: list[tuple[float, int]] = []
        for prototype in expert.prototypes:
            if len(prototype.features) != self.feature_dim:
                continue
            distance = 0.0
            for left, right in zip(normalized, prototype.features, strict=True):
                distance += math.log1p(abs(left - right))
            distances.append((distance / max(1, self.feature_dim), int(prototype.label)))
        if not distances:
            return None
        distances.sort(key=lambda item: item[0])
        neighbors = distances[: max(1, int(expert.k))]
        weighted_positive = 0.0
        total = 0.0
        for distance, label in neighbors:
            weight = 1.0 / max(1e-9, distance + 1e-6)
            weighted_positive += weight * float(1 if label else 0)
            total += weight
        return _clamp(weighted_positive / total if total else 0.5, 0.0, 1.0)

    def _kernel_probability(self, expert: HybridExpert, features: Tuple[float, ...]) -> float | None:
        if not expert.prototypes:
            return None
        normalized = self._normalized_for_expert(features)
        bandwidth = max(1e-6, float(expert.bandwidth))
        alpha = max(1e-6, float(expert.alpha))
        weighted_positive = 0.0
        total = 0.0
        for prototype in expert.prototypes:
            if len(prototype.features) != self.feature_dim:
                continue
            squared = 0.0
            for left, right in zip(normalized, prototype.features, strict=True):
                delta = left - right
                squared += delta * delta
            scaled = squared / max(1, self.feature_dim)
            weight = (1.0 + scaled / (2.0 * alpha * bandwidth * bandwidth)) ** (-alpha)
            weighted_positive += weight * float(1 if prototype.label else 0)
            total += weight
        return _clamp(weighted_positive / total if total else 0.5, 0.0, 1.0)

    @staticmethod
    def _technical_probability(
        expert: HybridExpert,
        features: Tuple[float, ...],
    ) -> float | None:
        if not features:
            return None
        values = list(features[: max(1, min(int(expert.feature_count), len(features)))])
        while len(values) < 13:
            values.append(0.0)
        momentum_1, momentum_3, momentum_10, momentum_20 = values[0], values[1], values[2], values[3]
        ema_spread = values[4]
        rsi = _clamp(values[5], 0.0, 1.0)
        ema_gap = values[6]
        relative_atr = abs(values[7])
        volatility_20 = abs(values[8])
        volume_ratio = values[9]
        trend_acceleration = values[10]
        gap_to_vwap = values[11]
        volume_trend = values[12]

        trend = (
            0.24 * math.tanh(momentum_20 * 80.0)
            + 0.20 * math.tanh(momentum_10 * 100.0)
            + 0.14 * math.tanh(momentum_3 * 140.0)
            - 0.16 * math.tanh(ema_spread * 90.0)
            + 0.10 * math.tanh(trend_acceleration * 240.0)
            + 0.06 * math.tanh(volume_trend * 4.0)
        )
        mean_reversion = (
            0.18 * math.tanh((0.38 - rsi) * 5.0)
            - 0.14 * math.tanh(gap_to_vwap * 150.0)
            - 0.08 * math.tanh(momentum_1 * 180.0)
        )
        breakout = (
            0.10 * math.tanh(volume_ratio * 2.5)
            + 0.10 * math.tanh((relative_atr + volatility_20) * 80.0)
            + 0.08 * math.tanh((momentum_10 + momentum_20) * 80.0)
            - 0.04 * math.tanh(abs(ema_gap) * 150.0)
        )
        score = trend + mean_reversion + breakout
        return _clamp(_sigmoid(score * 2.2), 0.0, 1.0)

    @staticmethod
    def _rule_alpha_probability(
        expert: HybridExpert,
        features: Tuple[float, ...],
    ) -> float | None:
        if not features:
            return None
        values = list(features[: max(1, min(int(expert.feature_count), len(features)))])
        while len(values) < 13:
            values.append(0.0)
        score = _rule_alpha_score_from_values(values, expert.params)
        sensitivity = _param_float(expert.params, "sensitivity", 7.0, low=0.1, high=30.0)
        bias = _param_float(expert.params, "bias", 0.0, low=-5.0, high=5.0)
        return _clamp(_sigmoid(score * sensitivity + bias), 0.0, 1.0)

    def _serialized_mlp_output(self, params: dict[str, Any], features: Tuple[float, ...]) -> float | None:
        layers = params.get("layers")
        if not isinstance(layers, list) or not layers:
            return None
        input_dim = _param_int(params, "input_dim", self.feature_dim, low=1, high=max(1, self.feature_dim))
        values = self._normalized_for_expert(features)[:input_dim]
        if len(values) != input_dim:
            return None
        for layer in layers:
            if not isinstance(layer, dict):
                return None
            raw_weights = layer.get("weights")
            raw_bias = layer.get("bias")
            if not isinstance(raw_weights, list) or not isinstance(raw_bias, list):
                return None
            try:
                bias_values = [float(value) for value in raw_bias]
                output_dim = len(bias_values)
                next_values: list[float] = []
                for output_index in range(output_dim):
                    score = bias_values[output_index]
                    for input_index, input_value in enumerate(values):
                        column = raw_weights[input_index]
                        if not isinstance(column, list) or output_index >= len(column):
                            return None
                        weight = float(column[output_index])
                        if not math.isfinite(weight):
                            return None
                        score += weight * float(input_value)
                    next_values.append(max(-50.0, min(50.0, score)))
            except (TypeError, ValueError, OverflowError):
                return None
            activation = str(layer.get("activation", "relu") or "relu").lower()
            if activation == "sigmoid":
                values = [_sigmoid(value) for value in next_values]
            elif activation == "tanh":
                values = [math.tanh(value) for value in next_values]
            elif activation == "linear":
                values = next_values
            else:
                values = [value if value > 0.0 else 0.0 for value in next_values]
            if not values:
                return None
        return float(values[0])

    def _dense_mlp_probability(self, expert: HybridExpert, features: Tuple[float, ...]) -> float | None:
        """Run a serialized dense MLP expert with stdlib math for live parity."""

        params = expert.params if isinstance(expert.params, dict) else {}
        raw_probability = self._serialized_mlp_output(params, features)
        if raw_probability is None:
            return None
        activation = str(params.get("output_activation", "sigmoid") or "sigmoid").lower()
        probability = raw_probability if activation == "sigmoid" else _sigmoid(raw_probability)
        return _clamp(float(probability), 0.0, 1.0)

    def _signed_payoff_mlp_ranker_score(
        self,
        expert: HybridExpert,
        features: Tuple[float, ...],
    ) -> float | None:
        params = expert.params if isinstance(expert.params, dict) else {}
        raw_score = self._serialized_mlp_output(params, features)
        if raw_score is None or not math.isfinite(raw_score):
            return None
        return _clamp(float(raw_score), -1.0, 1.0)

    @staticmethod
    def _signed_payoff_probability_from_score(
        params: dict[str, Any],
        score: float,
    ) -> float:
        clip_bps = _param_float(params, "clip_bps", 25.0, low=0.1, high=10_000.0)
        deadband_bps = _param_float(params, "deadband_bps", 0.0, low=0.0, high=clip_bps)
        deadband = min(0.95, deadband_bps / max(1e-9, clip_bps))
        magnitude = abs(score)
        if magnitude <= deadband:
            adjusted = 0.0
        else:
            adjusted = math.copysign((magnitude - deadband) / max(1e-9, 1.0 - deadband), score)
        sensitivity = _param_float(params, "sensitivity", 6.0, low=0.1, high=30.0)
        probability_bias = _param_float(params, "probability_bias", 0.0, low=-5.0, high=5.0)
        return _clamp(_sigmoid(adjusted * sensitivity + probability_bias), 0.0, 1.0)

    def _signed_payoff_mlp_ranker_probability(
        self,
        expert: HybridExpert,
        features: Tuple[float, ...],
    ) -> float | None:
        """Score a serialized nonlinear signed-payoff network as long/short probability."""

        params = expert.params if isinstance(expert.params, dict) else {}
        score = self._signed_payoff_mlp_ranker_score(expert, features)
        if score is None:
            return None
        return self._signed_payoff_probability_from_score(params, score)

    def _signed_payoff_ranker_score(
        self,
        expert: HybridExpert,
        features: Tuple[float, ...],
    ) -> float | None:

        params = expert.params if isinstance(expert.params, dict) else {}
        raw_weights = params.get("weights")
        if not isinstance(raw_weights, list) or not raw_weights:
            return None
        input_dim = _param_int(
            params,
            "input_dim",
            min(len(raw_weights), self.feature_dim),
            low=1,
            high=max(1, self.feature_dim),
        )
        if len(raw_weights) < input_dim:
            return None
        normalized = self._normalized_for_expert(features)[:input_dim]
        if len(normalized) != input_dim:
            return None
        try:
            score = float(params.get("bias", 0.0) or 0.0)
            for weight, value in zip(raw_weights[:input_dim], normalized, strict=True):
                weight_value = float(weight)
                if not math.isfinite(weight_value):
                    return None
                score += weight_value * float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(score):
            return None
        return _clamp(score, -1.0, 1.0)

    def _signed_payoff_ranker_probability(
        self,
        expert: HybridExpert,
        features: Tuple[float, ...],
    ) -> float | None:
        """Score signed after-cost payoff estimates as long/short probabilities."""

        params = expert.params if isinstance(expert.params, dict) else {}
        score = self._signed_payoff_ranker_score(expert, features)
        if score is None:
            return None
        return self._signed_payoff_probability_from_score(params, score)

    @staticmethod
    def _lightgbm_tree_value(tree: Any, values: Sequence[float]) -> float | None:
        node = tree
        for _depth in range(MAX_SERIALIZED_LIGHTGBM_DEPTH):
            if not isinstance(node, dict):
                return None
            if "leaf_value" in node:
                try:
                    leaf = float(node["leaf_value"])
                except (TypeError, ValueError, OverflowError):
                    return None
                return leaf if math.isfinite(leaf) else None
            try:
                feature_index = int(node["split_feature"])
                threshold = float(node["threshold"])
            except (KeyError, TypeError, ValueError, OverflowError):
                return None
            if feature_index < 0 or feature_index >= len(values) or not math.isfinite(threshold):
                return None
            decision_type = str(node.get("decision_type", "<=") or "<=")
            if decision_type != "<=":
                return None
            value = float(values[feature_index])
            go_left = bool(node.get("default_left", True)) if not math.isfinite(value) else value <= threshold
            node = node.get("left_child" if go_left else "right_child")
        return None

    def _signed_payoff_lightgbm_ranker_prediction(
        self,
        expert: HybridExpert,
        features: Tuple[float, ...],
    ) -> _PayoffExpertPrediction | None:
        """Evaluate normalized after-cost action values from serialized trees."""

        params = expert.params if isinstance(expert.params, dict) else {}
        input_dim = _param_int(params, "input_dim", self.feature_dim, low=1, high=max(1, self.feature_dim))
        normalized = self._normalized_for_expert(features)[:input_dim]
        if len(normalized) != input_dim:
            return None

        def ensemble_value(
            tree_key: str,
            average_key: str,
            *,
            clamp_action_value: bool = True,
        ) -> float | None:
            tree_info = params.get(tree_key)
            if (
                not isinstance(tree_info, list)
                or not tree_info
                or len(tree_info) > MAX_SERIALIZED_LIGHTGBM_TREES
            ):
                return None
            score = 0.0
            tree_count = 0
            for item in tree_info:
                if not isinstance(item, dict):
                    return None
                value = self._lightgbm_tree_value(item.get("tree_structure"), normalized)
                if value is None:
                    return None
                score += value
                tree_count += 1
            if bool(params.get(average_key, False)) and tree_count > 0:
                score /= float(tree_count)
            if not math.isfinite(score):
                return None
            return _clamp(score, -1.0, 1.0) if clamp_action_value else score

        clip_bps = _param_float(params, "clip_bps", 25.0, low=0.1, high=10_000.0)
        deadband_bps = _param_float(params, "deadband_bps", 0.0, low=0.0, high=clip_bps)
        payoff_tree_schema = str(params.get("payoff_tree_schema", "") or "")
        if payoff_tree_schema == "action_value_hurdle_v1":
            long_margin = ensemble_value(
                "long_classifier_tree_info",
                "long_classifier_average_output",
                clamp_action_value=False,
            )
            short_margin = ensemble_value(
                "short_classifier_tree_info",
                "short_classifier_average_output",
                clamp_action_value=False,
            )
            if long_margin is None or short_margin is None:
                return None

            def calibrated_action_value(side: str, raw_margin: float) -> float:
                if not bool(params.get(f"{side}_enabled", False)):
                    return -1.0
                slope = _param_float(params, f"{side}_calibration_slope", 0.0, low=0.0, high=100.0)
                intercept = _param_float(
                    params,
                    f"{side}_calibration_intercept",
                    0.0,
                    low=-100.0,
                    high=100.0,
                )
                positive_mean = _param_float(
                    params,
                    f"{side}_positive_mean",
                    0.0,
                    low=0.0,
                    high=1.0,
                )
                nonpositive_mean = _param_float(
                    params,
                    f"{side}_nonpositive_mean",
                    -1.0,
                    low=-1.0,
                    high=0.0,
                )
                profitable_probability = _sigmoid(slope * raw_margin + intercept)
                return _clamp(
                    profitable_probability * positive_mean
                    + (1.0 - profitable_probability) * nonpositive_mean,
                    -1.0,
                    1.0,
                )

            long_score = calibrated_action_value("long", long_margin)
            short_score = calibrated_action_value("short", short_margin)
            return _PayoffExpertPrediction(
                schema=payoff_tree_schema,
                clip_bps=clip_bps,
                deadband_bps=deadband_bps,
                long_score=long_score,
                short_score=short_score,
                long_enabled=bool(params.get("long_enabled", False)),
                short_enabled=bool(params.get("short_enabled", False)),
            )

        if payoff_tree_schema == "action_value_v1":
            tree_long_score = ensemble_value("long_tree_info", "long_average_output")
            tree_short_score = ensemble_value("short_tree_info", "short_average_output")
            if tree_long_score is None or tree_short_score is None:
                return None
            return _PayoffExpertPrediction(
                schema=payoff_tree_schema,
                clip_bps=clip_bps,
                deadband_bps=deadband_bps,
                long_score=tree_long_score,
                short_score=tree_short_score,
                long_enabled=True,
                short_enabled=True,
            )

        score = ensemble_value("tree_info", "average_output")
        if score is None:
            return None
        return _PayoffExpertPrediction(
            schema=payoff_tree_schema or "signed_action_value_v1",
            clip_bps=clip_bps,
            deadband_bps=deadband_bps,
            signed_score=score,
        )

    def _signed_payoff_lightgbm_ranker_probability(
        self,
        expert: HybridExpert,
        features: Tuple[float, ...],
    ) -> float | None:
        """Evaluate a numeric LightGBM ensemble without a runtime LightGBM dependency."""

        prediction = self._signed_payoff_lightgbm_ranker_prediction(
            expert,
            features,
        )
        if prediction is None:
            return None
        params = expert.params if isinstance(expert.params, dict) else {}
        if prediction.signed_score is not None:
            return self._signed_payoff_probability_from_score(
                params,
                prediction.signed_score,
            )
        long_score = prediction.long_score
        short_score = prediction.short_score
        if long_score is None or short_score is None:
            return None
        deadband = min(
            0.95,
            prediction.deadband_bps / max(1e-9, prediction.clip_bps),
        )
        best_score = max(long_score, short_score)
        if best_score <= deadband or abs(long_score - short_score) <= 1e-12:
            return 0.5
        adjusted = (best_score - deadband) / max(1e-9, 1.0 - deadband)
        sensitivity = _param_float(
            params,
            "sensitivity",
            6.0,
            low=0.1,
            high=30.0,
        )
        probability_bias = _param_float(
            params,
            "probability_bias",
            0.0,
            low=-5.0,
            high=5.0,
        )
        action_confidence = _clamp(
            _sigmoid(adjusted * sensitivity + probability_bias),
            0.5,
            1.0,
        )
        return (
            action_confidence
            if long_score > short_score
            else 1.0 - action_confidence
        )

    def _payoff_prediction_for_expert(
        self,
        expert: HybridExpert,
        features: Tuple[float, ...],
    ) -> _PayoffExpertPrediction | None:
        params = expert.params if isinstance(expert.params, dict) else {}
        clip_bps = _param_float(
            params,
            "clip_bps",
            25.0,
            low=0.1,
            high=10_000.0,
        )
        deadband_bps = _param_float(
            params,
            "deadband_bps",
            0.0,
            low=0.0,
            high=clip_bps,
        )
        if expert.kind == "signed_payoff_ranker":
            score = self._signed_payoff_ranker_score(expert, features)
            schema = "linear_signed_action_value_v1"
        elif expert.kind == "signed_payoff_mlp_ranker":
            score = self._signed_payoff_mlp_ranker_score(expert, features)
            schema = "mlp_signed_action_value_v1"
        elif expert.kind == "signed_payoff_lightgbm_ranker":
            return self._signed_payoff_lightgbm_ranker_prediction(
                expert,
                features,
            )
        else:
            return None
        if score is None:
            return None
        return _PayoffExpertPrediction(
            schema=schema,
            clip_bps=clip_bps,
            deadband_bps=deadband_bps,
            signed_score=score,
        )

    def predict_payoff_evidence(
        self,
        features: Tuple[float, ...],
        *,
        proposed_side: str,
        max_experts: int = 3,
    ) -> dict[str, Any]:
        """Return compact causal evidence from active after-cost payoff experts."""

        side = str(proposed_side).upper()
        if side not in {"LONG", "SHORT"}:
            side = ""
        active: list[tuple[float, HybridExpert]] = []
        for expert in self.hybrid_experts:
            if expert.kind not in {
                "signed_payoff_ranker",
                "signed_payoff_mlp_ranker",
                "signed_payoff_lightgbm_ranker",
            }:
                continue
            try:
                weight = float(expert.weight)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(weight) and weight > 0.0:
                active.append((weight, expert))
        active.sort(key=lambda item: (-item[0], item[1].name, item[1].kind))
        report_limit = max(1, min(4, int(max_experts)))
        records: list[dict[str, Any]] = []
        known_weight = 0.0
        weighted_proposal_value = 0.0
        total_active_weight = sum(item[0] for item in active)

        def optional_finite(params: dict[str, Any], key: str) -> float | None:
            try:
                value = float(params[key])
            except (KeyError, TypeError, ValueError, OverflowError):
                return None
            return value if math.isfinite(value) else None

        for weight, expert in active[:report_limit]:
            prediction = self._payoff_prediction_for_expert(expert, features)
            if prediction is None:
                continue
            long_bps: float | None = None
            short_bps: float | None = None
            if prediction.signed_score is not None:
                signed_bps = prediction.signed_score * prediction.clip_bps
                selected_expected_bps = abs(signed_bps)
                if selected_expected_bps <= prediction.deadband_bps:
                    selected_side = "FLAT"
                else:
                    selected_side = "LONG" if signed_bps > 0.0 else "SHORT"
            else:
                if prediction.long_enabled and prediction.long_score is not None:
                    long_bps = prediction.long_score * prediction.clip_bps
                if prediction.short_enabled and prediction.short_score is not None:
                    short_bps = prediction.short_score * prediction.clip_bps
                candidates = [
                    (candidate_side, value)
                    for candidate_side, value in (
                        ("LONG", long_bps),
                        ("SHORT", short_bps),
                    )
                    if value is not None
                ]
                if not candidates:
                    selected_side = "FLAT"
                    selected_expected_bps = 0.0
                else:
                    ordered = sorted(candidates, key=lambda item: item[1], reverse=True)
                    selected_side, selected_expected_bps = ordered[0]
                    if (
                        selected_expected_bps <= prediction.deadband_bps
                        or (
                            len(ordered) > 1
                            and abs(selected_expected_bps - ordered[1][1]) <= 1e-12
                        )
                    ):
                        selected_side = "FLAT"
            if not side:
                proposal_status = "not_requested"
            elif selected_side == "FLAT":
                proposal_status = "abstain"
            elif selected_side == side:
                proposal_status = "support"
            else:
                proposal_status = "oppose"
            if long_bps is not None or short_bps is not None:
                proposal_bps = long_bps if side == "LONG" else short_bps if side == "SHORT" else None
            elif proposal_status == "support":
                proposal_bps = selected_expected_bps
            else:
                proposal_bps = None
            if proposal_bps is not None:
                known_weight += weight
                weighted_proposal_value += weight * proposal_bps

            params = expert.params if isinstance(expert.params, dict) else {}
            validation_rows = max(
                0,
                int(optional_finite(params, "validation_rows") or 0.0),
            )
            validation_actionable_rows = max(
                0,
                int(
                    optional_finite(params, "validation_actionable_rows")
                    or 0.0
                ),
            )
            validation_edge_bps = optional_finite(
                params,
                "validation_actionable_realized_mean_edge_bps",
            )
            validation_supports_edge = bool(
                validation_rows > 0
                and validation_actionable_rows > 0
                and validation_edge_bps is not None
                and validation_edge_bps > 0.0
            )
            records.append(
                {
                    "name": str(expert.name)[:120],
                    "kind": str(expert.kind),
                    "schema": prediction.schema,
                    "weight": weight,
                    "horizon_seconds": max(
                        0.0,
                        optional_finite(params, "approx_horizon_seconds")
                        or 0.0,
                    ),
                    "clip_bps": prediction.clip_bps,
                    "deadband_bps": prediction.deadband_bps,
                    "selected_side": selected_side,
                    "selected_expected_after_cost_bps": selected_expected_bps,
                    "proposal_status": proposal_status,
                    "proposal_expected_after_cost_bps": proposal_bps,
                    "long_expected_after_cost_bps": long_bps,
                    "short_expected_after_cost_bps": short_bps,
                    "validation_rows": validation_rows,
                    "validation_actionable_rows": validation_actionable_rows,
                    "validation_actionable_mean_edge_bps": validation_edge_bps,
                    "validation_supports_after_cost_edge": validation_supports_edge,
                }
            )

        supporting = [item for item in records if item["proposal_status"] == "support"]
        validated_supporting = [
            item
            for item in supporting
            if item["validation_supports_after_cost_edge"] is True
        ]
        validation_edges = [
            float(item["validation_actionable_mean_edge_bps"])
            for item in validated_supporting
        ]
        validation_row_counts = [
            int(item["validation_actionable_rows"])
            for item in validated_supporting
        ]
        return {
            "schema_version": "active-after-cost-payoff-evidence-v1",
            "available": bool(records),
            "model_probability_inverted": bool(self.probability_inverted),
            "proposal_side": side,
            "active_expert_count": len(active),
            "reported_expert_count": len(records),
            "unreported_or_invalid_expert_count": max(0, len(active) - len(records)),
            "proposal_support_count": len(supporting),
            "proposal_oppose_count": sum(
                1 for item in records if item["proposal_status"] == "oppose"
            ),
            "proposal_abstain_count": sum(
                1 for item in records if item["proposal_status"] == "abstain"
            ),
            "validated_support_count": len(validated_supporting),
            "minimum_supporting_validation_rows": (
                min(validation_row_counts) if validation_row_counts else 0
            ),
            "minimum_supporting_validation_after_cost_edge_bps": (
                min(validation_edges) if validation_edges else None
            ),
            "proposal_value_weight_coverage": (
                known_weight / total_active_weight
                if total_active_weight > 0.0
                else 0.0
            ),
            "weighted_proposal_expected_after_cost_bps": (
                weighted_proposal_value / known_weight
                if known_weight > 0.0
                else None
            ),
            "experts": records,
        }

    def _expert_probability(self, expert: HybridExpert, features: Tuple[float, ...]) -> float | None:
        if expert.kind == "lorentzian_knn":
            return self._lorentzian_probability(expert, features)
        if expert.kind == "rational_quadratic_kernel":
            return self._kernel_probability(expert, features)
        if expert.kind == "technical_confluence":
            return self._technical_probability(expert, features)
        if expert.kind == "rule_alpha":
            return self._rule_alpha_probability(expert, features)
        if expert.kind == "dense_mlp":
            return self._dense_mlp_probability(expert, features)
        if expert.kind == "signed_payoff_ranker":
            return self._signed_payoff_ranker_probability(expert, features)
        if expert.kind == "signed_payoff_mlp_ranker":
            return self._signed_payoff_mlp_ranker_probability(expert, features)
        if expert.kind == "signed_payoff_lightgbm_ranker":
            return self._signed_payoff_lightgbm_ranker_probability(expert, features)
        return None

    def predict_proba(self, features: Tuple[float, ...]) -> float:
        """Score one feature vector with the model's CPU prediction path.

        Args:
            features: Feature values in the order used to train the model.

        Returns:
            The calibrated probability after blending any active experts.

        Raises:
            ValueError: The feature dimension, computed score or expert blend is invalid.
        """
        base_probability = self._base_probability(features)
        if not self.hybrid_experts:
            return _clamp(1.0 - base_probability if self.probability_inverted else base_probability, 0.0, 1.0)
        base_weight = max(0.0, float(self.hybrid_base_weight))
        weighted = base_probability * base_weight
        total = base_weight
        for expert in self.hybrid_experts:
            expert_weight = max(0.0, float(expert.weight))
            if expert_weight <= 0.0:
                continue
            probability = self._expert_probability(expert, features)
            if probability is None:
                continue
            weighted += expert_weight * probability
            total += expert_weight
        if not math.isfinite(weighted) or not math.isfinite(total):
            raise ValueError("model hybrid blend must be finite")
        probability = weighted / total if total > 0.0 else base_probability
        return _clamp(1.0 - probability if self.probability_inverted else probability, 0.0, 1.0)

    def predict(self, features: Tuple[float, ...], threshold: float) -> int:
        threshold = _clamp(threshold, 0.0, 1.0)
        return int(self.predict_proba(features) >= threshold)


def _bounded_linear_score(score: float) -> float:
    """Validate a computed logit before limiting its range.

    Args:
        score: Sum of the linear intercept and weighted normalized features.

    Returns:
        The finite logit limited to the range from -50 to 50.

    Raises:
        ValueError: Computing the score produced infinity or NaN.
    """
    if not math.isfinite(score):
        raise ValueError("model linear score must be finite")
    return max(-50.0, min(50.0, score))


def _linear_score_with_stats(
    *,
    weights: Sequence[float],
    bias: float,
    means: Sequence[float],
    stds: Sequence[float],
    features: Tuple[float, ...],
    feature_dim: int,
) -> float:
    """Calculate an ensemble member's bounded CPU logit.

    Args:
        weights: Fitted coefficient per normalized feature.
        bias: Fitted model intercept.
        means: Center of each input feature.
        stds: Scale of each input feature, with zero used for centering only.
        features: Input values in the member's training order.
        feature_dim: Expected number of input features.

    Returns:
        The finite logit in the model's supported prediction range.
    """
    if len(features) != feature_dim:
        raise ValueError("Feature dimension does not match this model")
    score = float(bias)
    for weight, value, mean_, std_ in zip(weights, features, means, stds, strict=True):
        normalized = (value - mean_) / std_ if std_ != 0 else (value - mean_)
        score += weight * normalized
    return _bounded_linear_score(score)


def _collect_feature_stats_cpu(rows: Sequence[ModelRow]) -> tuple[List[float], List[float]]:
    if not rows:
        raise ValueError("No rows to collect statistics")
    dim = len(rows[0].features)
    means = [0.0] * dim
    m2 = [0.0] * dim
    count = 0
    for row in rows:
        if len(row.features) != dim:
            raise ValueError("Feature dimension mismatch while collecting statistics")
        count += 1
        for index, raw_value in enumerate(row.features):
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError("Non-finite feature while collecting statistics")
            delta = value - means[index]
            means[index] += delta / float(count)
            m2[index] += delta * (value - means[index])
    stds = [
        math.sqrt(max(0.0, value / float(count))) if value > 1e-24 else 1.0
        for value in m2
    ]
    return [float(value) for value in means], [float(value) for value in stds]


def _collect_feature_stats_torch(
    rows: Sequence[ModelRow],
    *,
    backend: BackendInfo,
    batch_size: int,
) -> tuple[List[float], List[float]]:
    import torch  # type: ignore

    if not rows:
        raise ValueError("No rows to collect statistics")
    dim = len(rows[0].features)
    device = _torch_device_for_backend(backend)
    running_mean = torch.zeros(dim, dtype=torch.float32, device=device)
    running_m2 = torch.zeros(dim, dtype=torch.float32, device=device)
    count = 0
    batch = max(1, min(int(batch_size or len(rows)), len(rows)))
    for start in range(0, len(rows), batch):
        values = torch.tensor(
            [row.features for row in rows[start : start + batch]],
            dtype=torch.float32,
            device=device,
        )
        if values.ndim != 2 or int(values.shape[1]) != dim:
            raise ValueError("Feature dimension mismatch while collecting accelerated statistics")
        batch_count = int(values.shape[0])
        batch_mean = values.mean(dim=0)
        centered = values - batch_mean
        batch_m2 = torch.sum(centered * centered, dim=0)
        if count == 0:
            running_mean = batch_mean
            running_m2 = batch_m2
            count = batch_count
            continue
        total = count + batch_count
        delta = batch_mean - running_mean
        running_mean = running_mean + delta * (float(batch_count) / float(total))
        running_m2 = (
            running_m2
            + batch_m2
            + delta * delta * (float(count * batch_count) / float(total))
        )
        count = total
    variance = running_m2 / float(max(1, count))
    stds_t = torch.sqrt(torch.clamp(variance, min=0.0))
    stds_t = torch.where(torch.abs(stds_t) > 1e-12, stds_t, torch.ones_like(stds_t))
    means = [float(value) for value in running_mean.detach().cpu().tolist()]
    stds = [float(value) for value in stds_t.detach().cpu().tolist()]
    if not all(math.isfinite(value) for value in (*means, *stds)):
        raise ValueError("Accelerated feature statistics contain non-finite values")
    return means, stds


def collect_feature_stats(
    rows: Sequence[ModelRow],
    *,
    compute_backend: str | None = "cpu",
    batch_size: int = 8192,
    require_accelerated: bool = False,
) -> tuple[List[float], List[float], BackendInfo]:
    """Collect stable population statistics, using the requested accelerator when available."""

    backend = require_backend(
        resolve_backend(effective_training_backend_name(compute_backend))
    )
    if backend.kind != "cpu":
        try:
            means, stds = _collect_feature_stats_torch(
                rows,
                backend=backend,
                batch_size=batch_size,
            )
            return means, stds, backend
        except Exception as exc:
            if require_accelerated or not backend_fallback_allowed(backend):
                raise RuntimeError(
                    f"{backend.kind} feature-statistics collection failed: {type(exc).__name__}: {exc}"
                ) from exc
            backend = _fallback_backend(
                backend,
                f"{backend.kind} feature-statistics collection failed ({type(exc).__name__}); fell back to CPU",
            )
    elif require_accelerated:
        raise RuntimeError(backend.reason or "accelerated feature-statistics backend is unavailable")
    means, stds = _collect_feature_stats_cpu(rows)
    return means, stds, backend


def _collect_feature_stats(rows: Iterable[ModelRow]) -> tuple[List[float], List[float]]:
    rows_list = list(rows)
    means, stds, _backend = collect_feature_stats(rows_list, compute_backend="cpu")
    return means, stds


@dataclass(frozen=True)
class ClassificationReport:
    accuracy: float
    precision: float
    recall: float
    f1: float
    threshold: float
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int


@dataclass(frozen=True)
class ProbabilityStats:
    minimum: float
    maximum: float
    mean: float
    std: float

    def asdict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class ModelQualityReport:
    quality_score: float
    status: str
    warnings: List[str]
    train_accuracy: float
    validation_accuracy: float
    validation_f1: float
    validation_majority_baseline: float
    train_validation_gap: float
    validation_rows: int
    validation_positive_rate: float
    probability_stats: ProbabilityStats

    def asdict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["probability_stats"] = self.probability_stats.asdict()
        return payload


@dataclass(frozen=True)
class ProbabilityCalibrationReport:
    status: str
    warnings: List[str]
    rows: int
    temperature: float
    log_loss_before: float
    log_loss_after: float
    brier_before: float
    brier_after: float
    expected_calibration_error_before: float
    expected_calibration_error_after: float
    improved: bool
    calibration_backend_requested: str = "cpu"
    calibration_backend_kind: str = "cpu"
    calibration_backend_device: str = "cpu"
    calibration_backend_reason: str = ""

    def asdict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureDriftReport:
    status: str
    warnings: List[str]
    rows: int
    feature_dim: int
    max_abs_z: float
    mean_abs_z: float
    outlier_fraction: float
    warn_threshold: float
    fail_threshold: float
    mean_warn_threshold: float
    mean_fail_threshold: float

    def asdict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TemporalValidationSplit:
    train_rows: List[ModelRow]
    calibration_rows: List[ModelRow]
    validation_rows: List[ModelRow]


def _safe_division(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def validate_model_rows(
    rows: List[ModelRow],
    *,
    label: str = "training rows",
    expected_feature_dim: int | None = None,
) -> int:
    """Validate feature rows before fitting or scoring.

    The training code intentionally accepts light duck-typed row objects in
    tests and integrations, so this guard focuses on the contract actually used
    by the model: fixed finite feature vectors plus binary labels.
    """

    if not rows:
        raise ValueError(f"No {label} available")
    try:
        feature_dim = len(rows[0].features)
    except (AttributeError, TypeError):
        raise ValueError(f"{label} row 0 is missing features") from None
    if feature_dim == 0:
        raise ValueError("Rows must contain at least one feature")
    if expected_feature_dim is not None and feature_dim != expected_feature_dim:
        raise ValueError(
            f"{label} feature dimension mismatch: row 0 has {feature_dim}, expected {expected_feature_dim}"
        )

    for index, row in enumerate(rows):
        try:
            features = tuple(row.features)
        except (AttributeError, TypeError):
            raise ValueError(f"{label} row {index} is missing features") from None
        if len(features) != feature_dim:
            raise ValueError(
                f"{label} row {index} feature dimension mismatch: "
                f"got {len(features)}, expected {feature_dim}"
            )
        for value_index, value in enumerate(features):
            try:
                feature_value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{label} row {index} feature {value_index} is not numeric") from None
            if not math.isfinite(feature_value):
                raise ValueError(f"{label} row {index} feature {value_index} is not finite")
        try:
            row_label = int(row.label)
        except (AttributeError, TypeError, ValueError):
            raise ValueError(f"{label} row {index} label is not binary") from None
        if row_label not in {0, 1}:
            raise ValueError(f"{label} row {index} label is not binary")
    return feature_dim


def _normalize_rows(rows: List[ModelRow], means: List[float], stds: List[float]) -> List[Tuple[float, ...]]:
    return [tuple((x - m) / s for x, m, s in zip(r.features, means, stds, strict=True)) for r in rows]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def _class_weights(rows: List[ModelRow]) -> tuple[float, float]:
    """Return balanced class weights with unit mean over the training sample."""

    positives = sum(1 for row in rows if row.label == 1)
    negatives = len(rows) - positives
    if positives == 0:
        return 1.0, 1.0
    if negatives == 0:
        return 1.0, 1.0
    total = len(rows)
    pos_weight = float(total) / (2.0 * float(positives))
    neg_weight = float(total) / (2.0 * float(negatives))
    return pos_weight, neg_weight


def _focal_bce_logit_gradient(probability: float, label: int, gamma: float) -> float:
    """Return d focal-BCE / d logit for one binary sample.

    ``gamma=0`` reduces exactly to the normal BCE-with-logits gradient
    ``probability - label``. Positive gamma downweights already-easy samples
    while keeping the CPU fallback mathematically aligned with the torch loss.
    """

    p = _clamp(float(probability), 1e-9, 1.0 - 1e-9)
    g = max(0.0, float(gamma))
    if g <= 0.0:
        return p - float(1 if label else 0)
    if int(label) == 1:
        return g * p * ((1.0 - p) ** g) * math.log(p) - ((1.0 - p) ** (g + 1.0))
    return (p ** (g + 1.0)) - g * (p ** g) * (1.0 - p) * math.log(1.0 - p)


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = (2 * tp + fp + fn)
    if denom <= 0:
        return 0.0
    return (2.0 * tp) / denom


def _confusion(rows: List[ModelRow], model: TrainedModel, threshold: float) -> tuple[int, int, int, int]:
    tp = fp = tn = fn = 0
    for row in rows:
        pred = model.predict(row.features, threshold)
        label = row.label
        if pred == 1 and label == 1:
            tp += 1
        elif pred == 1 and label == 0:
            fp += 1
        elif pred == 0 and label == 0:
            tn += 1
        else:
            fn += 1
    return tp, fp, tn, fn


def _log_loss(
    rows: List[ModelRow],
    weights: List[float],
    bias: float,
    means: List[float],
    stds: List[float],
) -> float:
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        score = bias
        for weight, value, mean_, std_ in zip(weights, row.features, means, stds, strict=True):
            normalized = (value - mean_) / std_ if std_ != 0 else (value - mean_)
            score += weight * normalized
        probability = _clamp(_sigmoid(score), 1e-12, 1.0 - 1e-12)
        if int(row.label) == 1:
            total -= math.log(probability)
        else:
            total -= math.log(1.0 - probability)
    return total / len(rows)


def _focal_bce_loss_from_probability(probability: float, label: int, gamma: float) -> float:
    p = _clamp(float(probability), 1e-12, 1.0 - 1e-12)
    g = max(0.0, float(gamma))
    if int(label) == 1:
        return -math.log(p) * ((1.0 - p) ** g)
    return -math.log(1.0 - p) * (p ** g)


def _weighted_focal_log_loss(
    rows: List[ModelRow],
    weights: List[float],
    bias: float,
    means: List[float],
    stds: List[float],
    *,
    class_weight_pos: float,
    class_weight_neg: float,
    focal_gamma: float,
) -> float:
    """Training-selection objective for imbalanced cost-adjusted labels."""

    if not rows:
        return 0.0
    try:
        pos_weight = float(class_weight_pos)
    except (TypeError, ValueError, OverflowError):
        pos_weight = 1.0
    try:
        neg_weight = float(class_weight_neg)
    except (TypeError, ValueError, OverflowError):
        neg_weight = 1.0
    if not math.isfinite(pos_weight) or pos_weight <= 0.0:
        pos_weight = 1.0
    if not math.isfinite(neg_weight) or neg_weight <= 0.0:
        neg_weight = 1.0
    focal = max(0.0, float(focal_gamma))
    total = 0.0
    for row in rows:
        score = bias
        for weight, value, mean_, std_ in zip(weights, row.features, means, stds, strict=True):
            normalized = (value - mean_) / std_ if std_ != 0 else (value - mean_)
            score += weight * normalized
        probability = _sigmoid(score)
        sample_weight = pos_weight if int(row.label) == 1 else neg_weight
        total += sample_weight * _focal_bce_loss_from_probability(probability, int(row.label), focal)
    return total / len(rows)


def _coerce_temperature(temperature: Any) -> float:
    try:
        value = float(temperature)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value) or value <= 1e-6:
        return 1.0
    return value


def _temperature_scaled_score(score: float, temperature: object) -> float:
    value = _coerce_temperature(temperature)
    return max(-50.0, min(50.0, score / value))


def _member_probability_with_temperature(
    model: TrainedModel,
    member: EnsembleMember,
    features: Tuple[float, ...],
    *,
    temperature: float,
) -> float:
    score = _linear_score_with_stats(
        weights=member.weights,
        bias=member.bias,
        means=member.feature_means,
        stds=member.feature_stds,
        features=features,
        feature_dim=model.feature_dim,
    )
    return _sigmoid(_temperature_scaled_score(score, temperature))


def _model_probability(model: TrainedModel, features: Tuple[float, ...], *, temperature: float | None = None) -> float:
    chosen_temperature = model.probability_temperature if temperature is None else temperature
    if model.ensemble_members:
        probabilities = [
            _member_probability_with_temperature(model, member, features, temperature=chosen_temperature)
            for member in model.ensemble_members
        ]
        return sum(probabilities) / len(probabilities)
    return _sigmoid(_temperature_scaled_score(model._linear_score(features), chosen_temperature))


def _model_log_loss(rows: List[ModelRow], model: TrainedModel, *, temperature: float | None = None) -> float:
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        probability = _clamp(_model_probability(model, row.features, temperature=temperature), 1e-12, 1.0 - 1e-12)
        if int(row.label) == 1:
            total -= math.log(probability)
        else:
            total -= math.log(1.0 - probability)
    return total / len(rows)


def _brier_score(rows: List[ModelRow], model: TrainedModel, *, temperature: float | None = None) -> float:
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        probability = _model_probability(model, row.features, temperature=temperature)
        total += (probability - float(int(row.label))) ** 2
    return total / len(rows)


def _expected_calibration_error(
    rows: List[ModelRow],
    model: TrainedModel,
    *,
    temperature: float | None = None,
    bins: int = 5,
) -> float:
    if not rows:
        return 0.0
    bins = max(1, int(bins))
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for row in rows:
        probability = _clamp(_model_probability(model, row.features, temperature=temperature), 0.0, 1.0)
        index = min(bins - 1, int(probability * bins))
        buckets[index].append((probability, int(row.label)))
    error = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        avg_probability = mean(probability for probability, _label in bucket)
        positive_rate = mean(label for _probability, label in bucket)
        error += (len(bucket) / len(rows)) * abs(avg_probability - positive_rate)
    return float(error)


def assess_probability_calibration(rows: List[ModelRow], model: TrainedModel) -> ProbabilityCalibrationReport:
    """Measure current probability reliability without changing the model."""

    if not rows:
        return ProbabilityCalibrationReport(
            status="fail",
            warnings=["no rows available for probability calibration report"],
            rows=0,
            temperature=_coerce_temperature(getattr(model, "probability_temperature", 1.0)),
            log_loss_before=0.0,
            log_loss_after=0.0,
            brier_before=0.0,
            brier_after=0.0,
            expected_calibration_error_before=0.0,
            expected_calibration_error_after=0.0,
            improved=False,
            calibration_backend_requested="cpu",
            calibration_backend_kind="cpu",
            calibration_backend_device="cpu",
            calibration_backend_reason="no calibration rows",
        )
    validate_model_rows(rows, label="probability calibration rows", expected_feature_dim=model.feature_dim)
    temperature = _coerce_temperature(getattr(model, "probability_temperature", 1.0))
    log_loss_before = _model_log_loss(rows, model, temperature=1.0)
    log_loss_after = _model_log_loss(rows, model, temperature=temperature)
    brier_before = _brier_score(rows, model, temperature=1.0)
    brier_after = _brier_score(rows, model, temperature=temperature)
    ece_before = _expected_calibration_error(rows, model, temperature=1.0)
    ece_after = _expected_calibration_error(rows, model, temperature=temperature)
    improved = (
        abs(temperature - 1.0) > 1e-12
        and (
            log_loss_after < log_loss_before - 1e-6
            or brier_after < brier_before - 1e-6
        )
    )
    warnings: List[str] = []
    if len(rows) < 20:
        warnings.append("probability calibration sample has fewer than 20 rows")
    if rows and _positive_rate(rows) in {0.0, 1.0}:
        warnings.append("probability calibration labels contain only one class")
    return ProbabilityCalibrationReport(
        status="warn" if warnings else "ok",
        warnings=warnings,
        rows=len(rows),
        temperature=temperature,
        log_loss_before=float(log_loss_before),
        log_loss_after=float(log_loss_after),
        brier_before=float(brier_before),
        brier_after=float(brier_after),
        expected_calibration_error_before=float(ece_before),
        expected_calibration_error_after=float(ece_after),
        improved=bool(improved),
        calibration_backend_requested="cpu",
        calibration_backend_kind="cpu",
        calibration_backend_device="cpu",
        calibration_backend_reason="stdlib probability calibration assessment",
    )


def _temperature_scan_torch(  # pragma: no cover - exercised by host GPU smoke verification
    rows: List[ModelRow],
    model: TrainedModel,
    candidates: Sequence[float],
    *,
    backend: BackendInfo,
    batch_size: int,
) -> tuple[float, float, float]:
    import torch  # type: ignore

    if not candidates:
        raise ValueError("No temperature candidates to scan")
    device = _torch_device_for_backend(backend)
    batch = max(1, int(batch_size or 8192))
    temperatures = torch.tensor([float(value) for value in candidates], dtype=torch.float32, device=device)
    log_loss_sums = torch.zeros((len(candidates),), dtype=torch.float32, device=device)
    brier_sums = torch.zeros((len(candidates),), dtype=torch.float32, device=device)

    members = list(model.ensemble_members)
    model_specs = []
    if members:
        for member in members:
            model_specs.append((member.weights, member.bias, member.feature_means, member.feature_stds))
    else:
        model_specs.append((model.weights, model.bias, model.feature_means, model.feature_stds))

    model_tensors = []
    for weights, bias, means, stds in model_specs:
        weight_t = torch.tensor(list(weights), dtype=torch.float32, device=device)
        bias_t = torch.tensor(float(bias), dtype=torch.float32, device=device)
        mean_t = torch.tensor(list(means), dtype=torch.float32, device=device)
        std_t = torch.tensor(list(stds), dtype=torch.float32, device=device)
        std_t = torch.where(torch.abs(std_t) > 0.0, std_t, torch.ones_like(std_t))
        model_tensors.append((weight_t, bias_t, mean_t, std_t))

    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        features = torch.tensor([row.features for row in chunk], dtype=torch.float32, device=device)
        labels = torch.tensor(
            [float(1 if int(row.label) else 0) for row in chunk],
            dtype=torch.float32,
            device=device,
        ).reshape(-1, 1)
        probabilities = None
        for weight_t, bias_t, mean_t, std_t in model_tensors:
            normalized = (features - mean_t) / std_t
            logits = normalized.matmul(weight_t.reshape(-1, 1)).reshape(-1) + bias_t
            logits_by_temperature = torch.clamp(
                logits.reshape(-1, 1) / temperatures.reshape(1, -1),
                min=-50.0,
                max=50.0,
            )
            member_probabilities = torch.sigmoid(logits_by_temperature)
            probabilities = (
                member_probabilities
                if probabilities is None
                else probabilities + member_probabilities
            )
        if probabilities is None:  # pragma: no cover - model_tensors is always populated above
            raise RuntimeError("No probabilities were produced for temperature calibration")
        if len(model_tensors) > 1:
            probabilities = probabilities / float(len(model_tensors))
        probabilities = torch.clamp(probabilities, min=1e-6, max=1.0 - 1e-6)
        log_loss_sums = log_loss_sums + (
            -(labels * torch.log(probabilities) + (1.0 - labels) * torch.log(1.0 - probabilities))
        ).sum(dim=0)
        brier_sums = brier_sums + ((probabilities - labels) * (probabilities - labels)).sum(dim=0)

    row_count = max(1, len(rows))
    log_losses = [float(value) for value in (log_loss_sums / float(row_count)).detach().cpu().tolist()]
    briers = [float(value) for value in (brier_sums / float(row_count)).detach().cpu().tolist()]
    best_index = min(range(len(candidates)), key=lambda index: (log_losses[index], briers[index]))
    return float(candidates[best_index]), float(log_losses[best_index]), float(briers[best_index])


def calibrate_probability_temperature(
    rows: List[ModelRow],
    model: TrainedModel,
    *,
    min_temperature: float = 0.5,
    max_temperature: float = 5.0,
    steps: int = 46,
    compute_backend: str | None = None,
    batch_size: int = 8192,
) -> ProbabilityCalibrationReport:
    """Fit a one-parameter temperature calibrator on held-out rows."""

    base = assess_probability_calibration(rows, model)
    if base.status == "fail":
        return base
    warnings = list(base.warnings)
    if _positive_rate(rows) in {0.0, 1.0}:
        return ProbabilityCalibrationReport(
            status="fail",
            warnings=warnings,
            rows=base.rows,
            temperature=base.temperature,
            log_loss_before=base.log_loss_before,
            log_loss_after=base.log_loss_after,
            brier_before=base.brier_before,
            brier_after=base.brier_after,
            expected_calibration_error_before=base.expected_calibration_error_before,
            expected_calibration_error_after=base.expected_calibration_error_after,
            improved=False,
            calibration_backend_requested=base.calibration_backend_requested,
            calibration_backend_kind=base.calibration_backend_kind,
            calibration_backend_device=base.calibration_backend_device,
            calibration_backend_reason=base.calibration_backend_reason,
        )

    low = max(0.05, float(min_temperature))
    high = max(low, float(max_temperature))
    steps = max(2, int(steps))
    candidates = [low + (high - low) * i / (steps - 1) for i in range(steps)]
    current = _coerce_temperature(getattr(model, "probability_temperature", 1.0))
    if current not in candidates:
        candidates.append(current)
    best_temperature = current
    best_log_loss = base.log_loss_before
    best_brier = base.brier_before
    best_ece = base.expected_calibration_error_before
    backend = require_backend(
        resolve_backend(effective_training_backend_name(compute_backend))
    )
    if backend.kind != "cpu":
        try:
            best_temperature, best_log_loss, best_brier = _temperature_scan_torch(
                rows,
                model,
                candidates,
                backend=backend,
                batch_size=batch_size,
            )
            best_ece = _expected_calibration_error(rows, model, temperature=best_temperature)
        except Exception as exc:
            if not backend_fallback_allowed(backend):
                raise RuntimeError(
                    f"{backend.kind} temperature calibration failed: {exc.__class__.__name__}: {exc}"
                ) from exc
            backend = _fallback_backend(
                backend,
                f"{backend.kind} temperature calibration failed ({exc.__class__.__name__}); fell back to CPU",
            )

    if backend.kind == "cpu":
        for temperature in candidates:
            log_loss = _model_log_loss(rows, model, temperature=temperature)
            brier = _brier_score(rows, model, temperature=temperature)
            if log_loss < best_log_loss - 1e-12 or (abs(log_loss - best_log_loss) <= 1e-12 and brier < best_brier):
                best_temperature = float(temperature)
                best_log_loss = float(log_loss)
                best_brier = float(brier)
                best_ece = _expected_calibration_error(rows, model, temperature=temperature)

    improved = best_log_loss < base.log_loss_before - 1e-6 or best_brier < base.brier_before - 1e-6
    if not improved:
        warnings.append("temperature calibration did not improve held-out probability loss")
        best_temperature = current
        best_log_loss = base.log_loss_before
        best_brier = base.brier_before
        best_ece = base.expected_calibration_error_before
        if backend.kind != "cpu":
            best_ece = _expected_calibration_error(rows, model, temperature=best_temperature)
    return ProbabilityCalibrationReport(
        status="warn" if warnings else "ok",
        warnings=warnings,
        rows=base.rows,
        temperature=float(best_temperature),
        log_loss_before=base.log_loss_before,
        log_loss_after=float(best_log_loss),
        brier_before=base.brier_before,
        brier_after=float(best_brier),
        expected_calibration_error_before=base.expected_calibration_error_before,
        expected_calibration_error_after=float(best_ece),
        improved=bool(improved),
        calibration_backend_requested=backend.requested,
        calibration_backend_kind=backend.kind,
        calibration_backend_device=backend.device,
        calibration_backend_reason=backend.reason,
    )


def _positive_rate(rows: List[ModelRow]) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows if int(row.label) == 1) / len(rows)


def _probability_stats(rows: List[ModelRow], model: TrainedModel) -> ProbabilityStats:
    if not rows:
        return ProbabilityStats(0.0, 0.0, 0.0, 0.0)
    probabilities = [model.predict_proba(row.features) for row in rows]
    return ProbabilityStats(
        minimum=min(probabilities),
        maximum=max(probabilities),
        mean=mean(probabilities),
        std=pstdev(probabilities) if len(probabilities) > 1 else 0.0,
    )


def _majority_baseline(rows: List[ModelRow]) -> float:
    if not rows:
        return 0.0
    positives = sum(1 for row in rows if int(row.label) == 1)
    negatives = len(rows) - positives
    return max(positives, negatives) / len(rows)


def build_model_quality_report(
    train_rows: List[ModelRow],
    validation_rows: List[ModelRow],
    model: TrainedModel,
    threshold: float,
) -> ModelQualityReport:
    """Summarize whether a fitted model is credible enough for operator review."""

    if train_rows:
        validate_model_rows(train_rows, label="quality train rows", expected_feature_dim=model.feature_dim)
    if validation_rows:
        validate_model_rows(validation_rows, label="quality validation rows", expected_feature_dim=model.feature_dim)

    train_report = evaluate_classification(train_rows, model, threshold=threshold) if train_rows else None
    validation_report = evaluate_classification(validation_rows, model, threshold=threshold)
    baseline = _majority_baseline(validation_rows)
    probability_stats = _probability_stats(validation_rows, model)
    validation_positive_rate = _positive_rate(validation_rows)
    train_accuracy = float(train_report.accuracy) if train_report is not None else 0.0
    validation_accuracy = float(validation_report.accuracy)
    gap = max(0.0, train_accuracy - validation_accuracy)
    warnings: List[str] = []
    penalty = 0.0

    if len(validation_rows) < 20:
        warnings.append("validation sample has fewer than 20 rows")
        penalty += 0.20
    if validation_rows and validation_positive_rate in {0.0, 1.0}:
        warnings.append("validation labels contain only one class")
        penalty += 0.20
    if validation_rows and validation_accuracy + 0.02 < baseline:
        warnings.append("validation accuracy is below majority-class baseline")
        penalty += 0.25
    if gap > 0.25:
        warnings.append("train/validation accuracy gap suggests overfitting")
        penalty += min(0.25, gap - 0.25)
    if validation_rows and probability_stats.std < 0.01:
        warnings.append("validation probabilities are nearly constant")
        penalty += 0.15
    if validation_rows and validation_report.f1 == 0.0 and 0.0 < validation_positive_rate < 1.0:
        warnings.append("validation F1 is zero despite mixed labels")
        penalty += 0.20

    quality_score = _clamp(1.0 - penalty, 0.0, 1.0)
    if quality_score >= 0.75 and not warnings:
        status = "ok"
    elif quality_score >= 0.45:
        status = "warn"
    else:
        status = "fail"
    return ModelQualityReport(
        quality_score=quality_score,
        status=status,
        warnings=warnings,
        train_accuracy=train_accuracy,
        validation_accuracy=validation_accuracy,
        validation_f1=float(validation_report.f1),
        validation_majority_baseline=float(baseline),
        train_validation_gap=float(gap),
        validation_rows=len(validation_rows),
        validation_positive_rate=float(validation_positive_rate),
        probability_stats=probability_stats,
    )


def feature_drift_report(
    rows: List[ModelRow],
    model: TrainedModel,
    *,
    warn_z: float = 4.0,
    fail_z: float = 8.0,
    mean_warn_z: float | None = None,
    mean_fail_z: float | None = None,
    outlier_warn_fraction: float = 0.10,
    outlier_fail_fraction: float = 0.25,
) -> FeatureDriftReport:
    """Compare feature rows against the model's fitted normalization stats."""

    warn_z = max(0.1, float(warn_z))
    fail_z = max(warn_z, float(fail_z))
    mean_warn_threshold = max(
        0.1,
        float(mean_warn_z if mean_warn_z is not None else warn_z * 0.60),
    )
    mean_fail_threshold = max(
        mean_warn_threshold,
        float(mean_fail_z if mean_fail_z is not None else fail_z * 0.50),
    )
    outlier_warn_fraction = _clamp(float(outlier_warn_fraction), 0.0, 1.0)
    outlier_fail_fraction = _clamp(float(outlier_fail_fraction), outlier_warn_fraction, 1.0)
    feature_dim = int(getattr(model, "feature_dim", 0) or 0)
    warnings: List[str] = []
    if not rows:
        return FeatureDriftReport(
            status="fail",
            warnings=["no feature rows available for drift check"],
            rows=0,
            feature_dim=feature_dim,
            max_abs_z=0.0,
            mean_abs_z=0.0,
            outlier_fraction=0.0,
            warn_threshold=warn_z,
            fail_threshold=fail_z,
            mean_warn_threshold=mean_warn_threshold,
            mean_fail_threshold=mean_fail_threshold,
        )

    validate_model_rows(rows, label="drift rows", expected_feature_dim=feature_dim)
    means = list(getattr(model, "feature_means", []) or [])
    stds = list(getattr(model, "feature_stds", []) or [])
    if len(means) != feature_dim or len(stds) != feature_dim:
        return FeatureDriftReport(
            status="fail",
            warnings=["model feature statistics are incomplete"],
            rows=len(rows),
            feature_dim=feature_dim,
            max_abs_z=0.0,
            mean_abs_z=0.0,
            outlier_fraction=1.0,
            warn_threshold=warn_z,
            fail_threshold=fail_z,
            mean_warn_threshold=mean_warn_threshold,
            mean_fail_threshold=mean_fail_threshold,
        )

    z_values: List[float] = []
    for row in rows:
        for value, mean_, std_ in zip(row.features, means, stds, strict=True):
            denominator = float(std_) if abs(float(std_)) > 1e-12 else 1.0
            z_values.append(abs((float(value) - float(mean_)) / denominator))
    max_abs_z = max(z_values) if z_values else 0.0
    mean_abs_z = mean(z_values) if z_values else 0.0
    outliers = sum(1 for value in z_values if value >= warn_z)
    outlier_fraction = outliers / len(z_values) if z_values else 0.0

    status = "ok"
    catastrophic_multiplier = 1.5 if len(rows) == 1 else 3.0
    catastrophic_outlier = max_abs_z >= fail_z * catastrophic_multiplier
    broad_hard_outliers = max_abs_z >= fail_z and outlier_fraction >= outlier_warn_fraction
    if catastrophic_outlier or broad_hard_outliers:
        warnings.append("feature drift exceeds hard threshold")
        status = "fail"
    elif max_abs_z >= fail_z:
        warnings.append("isolated feature drift exceeds hard threshold")
        status = "warn"
    elif max_abs_z >= warn_z:
        warnings.append("feature drift exceeds warning threshold")
        status = "warn"
    if outliers > 0 and outlier_fraction >= outlier_fail_fraction:
        warnings.append("too many feature values are out-of-distribution")
        status = "fail"
    elif outliers > 0 and outlier_fraction >= outlier_warn_fraction:
        warnings.append("elevated out-of-distribution feature fraction")
        if status != "fail":
            status = "warn"
    if mean_abs_z >= mean_fail_threshold:
        warnings.append("broad feature drift exceeds mean hard threshold")
        status = "fail"
    elif mean_abs_z >= mean_warn_threshold:
        warnings.append("broad feature drift exceeds mean warning threshold")
        if status != "fail":
            status = "warn"

    return FeatureDriftReport(
        status=status,
        warnings=warnings,
        rows=len(rows),
        feature_dim=feature_dim,
        max_abs_z=float(max_abs_z),
        mean_abs_z=float(mean_abs_z),
        outlier_fraction=float(outlier_fraction),
        warn_threshold=warn_z,
        fail_threshold=fail_z,
        mean_warn_threshold=mean_warn_threshold,
        mean_fail_threshold=mean_fail_threshold,
    )


def confidence_adjusted_probability(probability: float, beta: float | None) -> float:
    """Shrink a probability toward neutral confidence without changing order."""

    try:
        value = float(probability)
    except (TypeError, ValueError):
        value = 0.5
    if not math.isfinite(value):
        value = 0.5
    value = _clamp(value, 0.0, 1.0)
    if beta is None:
        return value
    try:
        shrink = float(beta)
    except (TypeError, ValueError):
        shrink = 1.0
    if not math.isfinite(shrink):
        shrink = 1.0
    shrink = _clamp(shrink, 0.0, 1.0)
    return 0.5 + (value - 0.5) * shrink


def model_decision_threshold(model: TrainedModel, fallback: float) -> float:
    threshold = getattr(model, "decision_threshold", None)
    if threshold is None:
        threshold = fallback
    try:
        parsed = float(threshold)
    except (TypeError, ValueError):
        parsed = float(fallback)
    if not math.isfinite(parsed):
        parsed = float(fallback)
    if not math.isfinite(parsed):
        parsed = 0.5
    return _clamp(parsed, 0.0, 1.0)


def _optional_decision_threshold(value: object, *, low: float, high: float) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(cast(Any, value))
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(parsed):
        return None
    return _clamp(parsed, low, high)


def model_direction_thresholds(
    model: TrainedModel,
    fallback: float,
    *,
    market_type: str = "spot",
) -> tuple[float | None, float | None]:
    """Return long and short probability cutoffs for the current market.

    Futures models may persist asymmetric side thresholds. If neither side
    threshold is present, the legacy symmetric threshold is used: long when
    probability >= T and short when probability <= 1 - T. If either side
    threshold is present, missing sides are disabled so calibration can choose
    long-only or short-only behavior without relaxing the opposite side.
    """

    base = model_decision_threshold(model, fallback)
    if str(market_type).lower() != "futures":
        long_threshold = _optional_decision_threshold(
            getattr(model, "long_decision_threshold", None),
            low=0.0,
            high=1.0,
        )
        return (long_threshold if long_threshold is not None else base), None

    long_raw = getattr(model, "long_decision_threshold", None)
    short_raw = getattr(model, "short_decision_threshold", None)
    if long_raw is None and short_raw is None:
        long_threshold = max(0.5, base)
        return long_threshold, min(0.5, 1.0 - long_threshold)
    return (
        _optional_decision_threshold(long_raw, low=0.5, high=1.0),
        _optional_decision_threshold(short_raw, low=0.0, high=0.5),
    )


def market_direction_from_probability(
    probability: float,
    long_threshold: float | None,
    *,
    market_type: str,
    short_threshold: float | None = None,
    infer_symmetric_short: bool = False,
) -> int:
    """Map one probability to flat/long/short with shared fail-closed semantics."""

    try:
        score = float(probability)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(score) or abs(score - 0.5) <= 1e-12:
        return 0
    if str(market_type).lower() != "futures":
        if long_threshold is None:
            return 0
        return 1 if score >= _clamp(float(long_threshold), 0.0, 1.0) else 0

    long_cutoff = max(0.5, _clamp(float(long_threshold), 0.0, 1.0)) if long_threshold is not None else None
    short_cutoff = min(0.5, _clamp(float(short_threshold), 0.0, 1.0)) if short_threshold is not None else None
    if short_cutoff is None and infer_symmetric_short and long_cutoff is not None:
        short_cutoff = min(0.5, 1.0 - long_cutoff)
    if long_cutoff is not None and score >= long_cutoff:
        return 1
    if short_cutoff is not None and score <= short_cutoff:
        return -1
    return 0


def temporal_validation_split(
    rows: List[ModelRow],
    *,
    calibration_ratio: float = 0.15,
    validation_ratio: float = 0.15,
) -> TemporalValidationSplit:
    """Chronologically split rows so calibration and reported validation differ."""

    ordered = sorted(rows, key=lambda row: row.timestamp)
    total = len(ordered)
    if total < 3:
        return TemporalValidationSplit(ordered, [], [])

    calibration_ratio = _clamp(float(calibration_ratio), 0.0, 0.8)
    validation_ratio = _clamp(float(validation_ratio), 0.0, 0.8)
    calibration_size = max(1, int(total * calibration_ratio)) if calibration_ratio > 0.0 else 0
    validation_size = max(1, int(total * validation_ratio)) if validation_ratio > 0.0 else 0
    while calibration_size + validation_size >= total and (calibration_size > 0 or validation_size > 0):
        if validation_size >= calibration_size and validation_size > 0:
            validation_size -= 1
        else:
            calibration_size -= 1

    train_end = total - calibration_size - validation_size
    calibration_end = total - validation_size
    return TemporalValidationSplit(
        train_rows=ordered[:train_end],
        calibration_rows=ordered[train_end:calibration_end],
        validation_rows=ordered[calibration_end:],
    )


def calibrate_threshold(rows: List[ModelRow], model: TrainedModel, *, start: float = 0.1, end: float = 0.9,
                       steps: int = 17) -> float:
    """Pick a threshold that balances precision and recall for the current model."""
    if not rows:
        return 0.5
    if steps <= 1:
        return _clamp(0.5, 0.0, 1.0)

    best_threshold = 0.5
    best_f1 = -1.0
    if start < 0.0:
        start = 0.0
    if end > 1.0:
        end = 1.0
    if end <= start:
        end = min(1.0, start + 0.01)

    counts = None
    if type(model) is TrainedModel and not {"predict", "predict_proba"}.intersection(vars(model)):
        counts = ThresholdCounts.from_predictions(
            (model.predict_proba(row.features), row.label) for row in rows
        )

    for i in range(steps):
        threshold = start + (end - start) * i / (steps - 1)
        tp, fp, _, fn = (
            _confusion(rows, model, threshold)
            if counts is None
            else counts.at(_clamp(threshold, 0.0, 1.0))
        )
        score = _f1(tp, fp, fn)
        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    return best_threshold


def _with_backend_metadata(model: TrainedModel, backend: BackendInfo) -> TrainedModel:
    model.training_backend_requested = backend.requested
    model.training_backend_kind = backend.kind
    model.training_backend_device = backend.device
    model.training_backend_vendor = backend.vendor
    model.training_backend_reason = backend.reason
    return model


def _fallback_backend(requested: BackendInfo, reason: str) -> BackendInfo:
    return BackendInfo(
        requested=requested.requested,
        kind="cpu",
        device="cpu",
        vendor="portable CPU reference",
        reason=reason[:240],
        selection="deterministic_cpu_reference",
    )


def effective_training_backend_name(compute_backend: str | None) -> str:
    """Return the backend name used by training/scoring when callers omit it.

    Omitted values mean GPU-first auto-probing. CPU is used only when explicitly
    requested or when every GPU probe fails, and the resolved metadata records
    that fallback.
    """

    requested = str(compute_backend or "").strip().lower()
    return requested or "auto"


def _torch_device_for_backend(backend: BackendInfo):  # pragma: no cover - optional GPU runtime
    return torch_device_for_backend(backend)


def _maybe_promote_averaged_params(
    rows: List[ModelRow],
    validation_rows: List[ModelRow],
    weights: List[float],
    bias: float,
    means: List[float],
    stds: List[float],
    averaged_weights: List[float],
    averaged_bias: float,
    averaged_count: int,
    *,
    class_weight_pos: float,
    class_weight_neg: float,
    focal_gamma: float,
    min_delta: float,
) -> tuple[List[float], float]:
    if averaged_count <= 0:
        return weights, bias
    candidate_weights = [value / averaged_count for value in averaged_weights]
    candidate_bias = averaged_bias / averaged_count
    selector_rows = validation_rows if validation_rows else rows
    current_loss = _weighted_focal_log_loss(
        selector_rows,
        weights,
        bias,
        means,
        stds,
        class_weight_pos=class_weight_pos,
        class_weight_neg=class_weight_neg,
        focal_gamma=focal_gamma,
    )
    candidate_loss = _weighted_focal_log_loss(
        selector_rows,
        candidate_weights,
        candidate_bias,
        means,
        stds,
        class_weight_pos=class_weight_pos,
        class_weight_neg=class_weight_neg,
        focal_gamma=focal_gamma,
    )
    if candidate_loss < current_loss - float(min_delta):
        return candidate_weights, candidate_bias
    return weights, bias


def _train_torch(  # pragma: no cover - exercised by GPU smoke verification, not CI
    rows: List[ModelRow],
    *,
    epochs: int,
    learning_rate: float,
    seed: int,
    l2_penalty: float,
    feature_signature: str | None,
    validation_rows: List[ModelRow],
    early_stopping_rounds: int | None,
    min_delta: float,
    batch_size: int,
    backend: BackendInfo,
    focal_gamma: float = 0.0,
) -> TrainedModel:
    import torch  # type: ignore

    feature_dim = len(rows[0].features)
    device = _torch_device_for_backend(backend)
    x_train = torch.tensor([row.features for row in rows], dtype=torch.float32, device=device)
    means_t = x_train.mean(dim=0)
    centered_train = x_train - means_t
    stds_t = torch.sqrt(torch.mean(centered_train * centered_train, dim=0))
    stds_t = torch.where(torch.abs(stds_t) > 1e-6, stds_t, torch.ones_like(stds_t))
    x_train = centered_train / stds_t
    means = [float(value) for value in means_t.detach().cpu().tolist()]
    stds = [float(value) for value in stds_t.detach().cpu().tolist()]
    y_train = torch.tensor([float(row.label) for row in rows], dtype=torch.float32, device=device)
    if validation_rows:
        x_validation_raw = torch.tensor([row.features for row in validation_rows], dtype=torch.float32, device=device)
        x_validation = (x_validation_raw - means_t) / stds_t
        y_validation = torch.tensor([float(row.label) for row in validation_rows], dtype=torch.float32, device=device)
    else:
        x_validation = None
        y_validation = None

    rng = random.Random(seed)  # nosec B311
    initial_weights = [rng.uniform(-0.05, 0.05) for _ in range(feature_dim)]
    weights = torch.tensor(initial_weights, dtype=torch.float32, device=device, requires_grad=True)
    bias = torch.tensor(0.0, dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.SGD([weights, bias], lr=float(learning_rate))
    class_weight_pos, class_weight_neg = _class_weights(rows)
    if class_weight_pos <= 0.0 or class_weight_neg <= 0.0:
        class_weight_pos = 1.0
        class_weight_neg = 1.0

    best_weights_t = weights.detach().clone()
    best_bias_t = bias.detach().clone()
    best_epoch: int | None = None
    best_validation_loss = float("inf")
    rounds_without_improvement = 0
    patience = int(early_stopping_rounds or 0)
    batch = max(1, min(int(batch_size or len(rows)), len(rows)))
    pos_weight = torch.tensor(float(class_weight_pos), dtype=torch.float32, device=device)
    neg_weight = torch.tensor(float(class_weight_neg), dtype=torch.float32, device=device)
    focal = max(0.0, float(focal_gamma))
    averaged_weights_t = torch.zeros_like(weights)
    averaged_bias_t = torch.zeros_like(bias)
    averaged_count = 0
    average_start_epoch = max(1, int(epochs) // 2)

    def tensor_log_loss(x_values, y_values, weight_values, bias_value):
        logits = x_values.matmul(weight_values.reshape(-1, 1)).reshape(-1) + bias_value
        logits = torch.clamp(logits, min=-50.0, max=50.0)
        per_row_loss = torch.clamp(logits, min=0.0) - logits * y_values + torch.log1p(torch.exp(-torch.abs(logits)))
        return per_row_loss.mean()

    def tensor_selection_loss(x_values, y_values, weight_values, bias_value):
        logits = x_values.matmul(weight_values.reshape(-1, 1)).reshape(-1) + bias_value
        logits = torch.clamp(logits, min=-50.0, max=50.0)
        per_row_loss = torch.clamp(logits, min=0.0) - logits * y_values + torch.log1p(torch.exp(-torch.abs(logits)))
        if focal > 0.0:
            probabilities = torch.sigmoid(logits)
            pt = torch.where(y_values > 0.5, probabilities, 1.0 - probabilities)
            per_row_loss = per_row_loss * torch.pow(torch.clamp(1.0 - pt, min=0.0, max=1.0), focal)
        sample_weights = torch.where(y_values > 0.5, pos_weight, neg_weight)
        return (per_row_loss * sample_weights).mean()

    for epoch_index in range(1, int(epochs) + 1):
        for start in range(0, len(rows), batch):
            end = min(start + batch, len(rows))
            xb = x_train[start:end]
            yb = y_train[start:end]
            optimizer.zero_grad()
            logits = xb.matmul(weights.reshape(-1, 1)).reshape(-1) + bias
            # Stable BCE-with-logits written from tensor primitives supported by
            # CUDA, ROCm, DirectML, and MPS.
            per_row_loss = torch.clamp(logits, min=0.0) - logits * yb + torch.log1p(torch.exp(-torch.abs(logits)))
            if focal > 0.0:
                probabilities = torch.sigmoid(logits)
                pt = torch.where(yb > 0.5, probabilities, 1.0 - probabilities)
                per_row_loss = per_row_loss * torch.pow(torch.clamp(1.0 - pt, min=0.0, max=1.0), focal)
            sample_weights = torch.where(yb > 0.5, pos_weight, neg_weight)
            loss = (per_row_loss * sample_weights).mean() + 0.5 * float(l2_penalty) * torch.sum(weights * weights)
            loss.backward()
            optimizer.step()
        current_weights_t = weights.detach()
        current_bias_t = bias.detach()
        if epoch_index >= average_start_epoch:
            averaged_weights_t = averaged_weights_t + current_weights_t
            averaged_bias_t = averaged_bias_t + current_bias_t
            averaged_count += 1
        if x_validation is not None and y_validation is not None:
            current_loss = float(
                tensor_selection_loss(x_validation, y_validation, current_weights_t, current_bias_t)
                .detach()
                .cpu()
                .item()
            )
            if current_loss < best_validation_loss - float(min_delta):
                best_validation_loss = current_loss
                best_weights_t = current_weights_t.clone()
                best_bias_t = current_bias_t.clone()
                best_epoch = epoch_index
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1
                if patience > 0 and rounds_without_improvement >= patience:
                    break

    if x_validation is not None and best_epoch is not None:
        final_weights_t = best_weights_t
        final_bias_t = best_bias_t
    else:
        final_weights_t = weights.detach().clone()
        final_bias_t = bias.detach().clone()
    if averaged_count > 0:
        candidate_weights_t = averaged_weights_t / float(averaged_count)
        candidate_bias_t = averaged_bias_t / float(averaged_count)
        selector_x = x_validation if x_validation is not None else x_train
        selector_y = y_validation if y_validation is not None else y_train
        current_selector_loss = tensor_selection_loss(selector_x, selector_y, final_weights_t, final_bias_t)
        candidate_selector_loss = tensor_selection_loss(selector_x, selector_y, candidate_weights_t, candidate_bias_t)
        if float(candidate_selector_loss.detach().cpu().item()) < float(current_selector_loss.detach().cpu().item()) - float(min_delta):
            final_weights_t = candidate_weights_t.detach().clone()
            final_bias_t = candidate_bias_t.detach().clone()

    final_weights = [float(value) for value in final_weights_t.detach().cpu().tolist()]
    final_bias = float(final_bias_t.detach().cpu().item())
    training_loss = float(tensor_log_loss(x_train, y_train, final_weights_t, final_bias_t).detach().cpu().item())
    validation_loss = (
        float(tensor_log_loss(x_validation, y_validation, final_weights_t, final_bias_t).detach().cpu().item())
        if x_validation is not None and y_validation is not None
        else None
    )
    return TrainedModel(
        weights=final_weights,
        bias=final_bias,
        feature_dim=feature_dim,
        epochs=epochs,
        feature_means=means,
        feature_stds=stds,
        feature_signature=feature_signature,
        learning_rate=float(learning_rate),
        l2_penalty=float(l2_penalty),
        seed=int(seed),
        class_weight_pos=float(class_weight_pos),
        class_weight_neg=float(class_weight_neg),
        focal_gamma=float(focal),
        best_epoch=best_epoch,
        training_loss=float(training_loss),
        validation_loss=float(validation_loss) if validation_loss is not None else None,
    )


def train(rows: List[ModelRow], *, epochs: int = 200, learning_rate: float = 0.05,
          seed: int = 7, l2_penalty: float = 1e-4,
          feature_signature: str | None = None,
          validation_rows: List[ModelRow] | None = None,
          early_stopping_rounds: int | None = None,
          min_delta: float = 1e-6,
          compute_backend: str | None = None,
          batch_size: int = 8192,
          focal_gamma: float = 0.0) -> TrainedModel:
    feature_dim = validate_model_rows(rows)
    validation_rows = list(validation_rows or [])
    if validation_rows:
        validate_model_rows(
            validation_rows,
            label="validation rows",
            expected_feature_dim=feature_dim,
        )

    backend = require_backend(
        resolve_backend(effective_training_backend_name(compute_backend))
    )
    if backend.kind != "cpu":
        try:
            return _with_backend_metadata(
                _train_torch(
                    rows,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    seed=seed,
                    l2_penalty=l2_penalty,
                    feature_signature=feature_signature,
                    validation_rows=validation_rows,
                    early_stopping_rounds=early_stopping_rounds,
                    min_delta=min_delta,
                    batch_size=batch_size,
                    backend=backend,
                    focal_gamma=focal_gamma,
                ),
                backend,
            )
        except Exception as exc:
            backend_name = {
                "cuda": "CUDA",
                "directml": "DirectML",
                "mps": "MPS",
                "rocm": "ROCm",
                "xpu": "XPU",
            }.get(backend.kind, backend.kind)
            if not backend_fallback_allowed(backend):
                raise RuntimeError(
                    f"{backend_name} training failed: {exc.__class__.__name__}: {exc}"
                ) from exc
            backend = _fallback_backend(
                backend,
                f"{backend_name} training failed ({exc.__class__.__name__}); fell back to CPU",
            )

    means, stds = _collect_feature_stats(rows)
    normalized = _normalize_rows(rows, means, stds)

    rng = random.Random(seed)  # nosec B311
    weights = [rng.uniform(-0.05, 0.05) for _ in range(feature_dim)]
    bias = 0.0
    class_weight_pos, class_weight_neg = _class_weights(rows)
    if class_weight_pos <= 0.0 or class_weight_neg <= 0.0:
        class_weight_pos = 1.0
        class_weight_neg = 1.0
    focal = max(0.0, float(focal_gamma))

    indices = list(range(len(rows)))
    best_weights = list(weights)
    best_bias = bias
    best_epoch: int | None = None
    best_validation_loss = float("inf")
    rounds_without_improvement = 0
    patience = int(early_stopping_rounds or 0)
    averaged_weights = [0.0] * feature_dim
    averaged_bias = 0.0
    averaged_count = 0
    average_start_epoch = max(1, int(epochs) // 2)

    for epoch_index in range(1, int(epochs) + 1):
        rng.shuffle(indices)
        for idx in indices:
            row = rows[idx]
            x = normalized[idx]
            y = row.label
            score = bias + sum(w * xi for w, xi in zip(weights, x, strict=True))
            pred = _sigmoid(score)
            weight = class_weight_pos if y == 1 else class_weight_neg
            error = _focal_bce_logit_gradient(pred, y, focal) * weight
            for i, xi in enumerate(x):
                # L2 penalty and signed-gradient update
                grad = error * xi + l2_penalty * weights[i]
                weights[i] -= learning_rate * grad
            bias -= learning_rate * error
        if epoch_index >= average_start_epoch:
            averaged_weights = [left + right for left, right in zip(averaged_weights, weights, strict=True)]
            averaged_bias += bias
            averaged_count += 1
        if validation_rows:
            current_loss = _weighted_focal_log_loss(
                validation_rows,
                weights,
                bias,
                means,
                stds,
                class_weight_pos=class_weight_pos,
                class_weight_neg=class_weight_neg,
                focal_gamma=focal,
            )
            if current_loss < best_validation_loss - float(min_delta):
                best_validation_loss = current_loss
                best_weights = list(weights)
                best_bias = bias
                best_epoch = epoch_index
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1
                if patience > 0 and rounds_without_improvement >= patience:
                    break

    if validation_rows and best_epoch is not None:
        weights = best_weights
        bias = best_bias
    weights, bias = _maybe_promote_averaged_params(
        rows,
        validation_rows,
        weights,
        bias,
        means,
        stds,
        averaged_weights,
        averaged_bias,
        averaged_count,
        class_weight_pos=class_weight_pos,
        class_weight_neg=class_weight_neg,
        focal_gamma=focal,
        min_delta=min_delta,
    )

    training_loss = _log_loss(rows, weights, bias, means, stds)
    validation_loss = _log_loss(validation_rows, weights, bias, means, stds) if validation_rows else None

    return _with_backend_metadata(TrainedModel(
        weights=weights,
        bias=bias,
        feature_dim=feature_dim,
        epochs=epochs,
        feature_means=means,
        feature_stds=stds,
        feature_signature=feature_signature,
        learning_rate=float(learning_rate),
        l2_penalty=float(l2_penalty),
        seed=int(seed),
        class_weight_pos=float(class_weight_pos),
        class_weight_neg=float(class_weight_neg),
        focal_gamma=float(focal),
        best_epoch=best_epoch,
        training_loss=float(training_loss),
        validation_loss=float(validation_loss) if validation_loss is not None else None,
    ), backend)


def evaluate(rows: List[ModelRow], model: TrainedModel, threshold: float = 0.5) -> float:
    if not rows:
        return 0.0
    correct = 0
    threshold = _clamp(threshold, 0.0, 1.0)
    for row in rows:
        pred = model.predict(row.features, threshold)
        if pred == row.label:
            correct += 1
    return correct / len(rows)


def evaluate_confusion(rows: List[ModelRow], model: TrainedModel, threshold: float = 0.5) -> tuple[int, int, int, int]:
    return _confusion(rows, model, threshold)


def evaluate_classification(
    rows: List[ModelRow],
    model: TrainedModel,
    threshold: float = 0.5,
) -> ClassificationReport:
    if not rows:
        return ClassificationReport(
            accuracy=0.0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            threshold=_clamp(threshold, 0.0, 1.0),
            true_positive=0,
            false_positive=0,
            true_negative=0,
            false_negative=0,
        )
    tp, fp, tn, fn = _confusion(rows, model, threshold)
    total = tp + fp + tn + fn
    precision = _safe_division(tp, tp + fp)
    recall = _safe_division(tp, tp + fn)
    f1 = _f1(tp, fp, fn)
    accuracy = (tp + tn) / total
    return ClassificationReport(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        threshold=_clamp(threshold, 0.0, 1.0),
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
    )


def walk_forward_report(
    rows: List[ModelRow],
    *,
    train_window: int = 300,
    test_window: int = 60,
    step: int = 20,
    epochs: int = 80,
    calibrate: bool = False,
    learning_rate: float = 0.05,
    l2_penalty: float = 1e-4,
    compute_backend: str | None = None,
    batch_size: int = 8192,
) -> dict[str, object]:
    if len(rows) <= train_window + test_window:
        raise ValueError("Not enough rows for walk-forward evaluation")
    if train_window <= 0 or test_window <= 0 or step <= 0:
        raise ValueError("train_window, test_window, and step must be positive")

    scores: List[float] = []
    thresholds: List[float] = []
    calibration_sizes: List[int] = []
    for start in range(0, len(rows) - train_window - test_window + 1, step):
        train_rows = rows[start : start + train_window]
        test_rows = rows[start + train_window : start + train_window + test_window]
        fit_rows = train_rows
        calibration_rows: List[ModelRow] = []
        if calibrate and len(train_rows) >= 10:
            calibration_size = max(1, int(len(train_rows) * 0.2))
            fit_rows = train_rows[:-calibration_size]
            calibration_rows = train_rows[-calibration_size:]
        model = train(
            fit_rows,
            epochs=epochs,
            learning_rate=learning_rate,
            l2_penalty=l2_penalty,
            compute_backend=compute_backend,
            batch_size=batch_size,
        )
        threshold = 0.5
        if calibration_rows:
            threshold = calibrate_threshold(calibration_rows, model, start=0.05, end=0.95, steps=31)
        score = evaluate(test_rows, model, threshold=threshold)
        scores.append(score)
        thresholds.append(threshold)
        calibration_sizes.append(len(calibration_rows))

    return {
        "folds": len(scores),
        "average_score": mean(scores) if scores else 0.0,
        "scores": scores,
        "thresholds": thresholds,
        "calibration_sizes": calibration_sizes,
        "train_window": train_window,
        "test_window": test_window,
        "step": step,
        "learning_rate": float(learning_rate),
        "l2_penalty": float(l2_penalty),
        "compute_backend": compute_backend or "default",
        "batch_size": int(batch_size),
    }


def serialize_model(model: TrainedModel, path: str | Path) -> None:
    """Write a trained model as an atomic JSON artifact.

    Args:
        model: Model and retained training evidence to persist.
        path: Destination for the complete model artifact.
    """
    write_json_atomic(path, asdict(model), indent=2)


def ensemble_member_from_model(model: TrainedModel) -> EnsembleMember:
    return EnsembleMember(
        weights=list(model.weights),
        bias=float(model.bias),
        feature_means=list(model.feature_means),
        feature_stds=list(model.feature_stds),
        seed=int(model.seed),
        epochs=int(model.epochs),
        best_epoch=model.best_epoch,
        training_loss=model.training_loss,
        validation_loss=model.validation_loss,
    )


def _optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("not finite")
    return value


def _load_finite_model_value(raw: Any, field: str) -> float:
    """Read one persisted model coefficient or mixture weight.

    Args:
        raw: Decoded JSON value, including legacy numeric strings.
        field: Parameter location to identify in a load error.

    Returns:
        The finite numeric value used by the model scorer.

    Raises:
        ModelLoadError: The parameter is missing or cannot be read as a finite number.
    """
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ModelLoadError(
            f"Model payload {field} must contain finite numeric values"
        ) from exc
    if isinstance(raw, bool) or not math.isfinite(value):
        raise ModelLoadError(
            f"Model payload {field} must contain finite numeric values"
        )
    return value


def _load_ensemble_members(raw: Any, feature_dim: int) -> list[EnsembleMember]:
    """Read the fitted linear members stored in a model artifact.

    Args:
        raw: Decoded ensemble section, or None when no members were saved.
        feature_dim: Required length of each member's coefficient vectors.

    Returns:
        The validated members in their stored order.

    Raises:
        ModelLoadError: A member has invalid coefficients or training metadata.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ModelLoadError("Model payload ensemble_members must be an array")
    members: list[EnsembleMember] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ModelLoadError(f"Model payload ensemble member {index} is not an object")
        context = f"ensemble member {index}"
        weights = entry.get("weights")
        means = entry.get("feature_means")
        stds = entry.get("feature_stds")
        if not (
            isinstance(weights, list)
            and isinstance(means, list)
            and isinstance(stds, list)
        ):
            raise ModelLoadError(f"Model payload {context} coefficients must be arrays")
        if (
            len(weights) != feature_dim
            or len(means) != feature_dim
            or len(stds) != feature_dim
        ):
            raise ModelLoadError(f"Model payload {context} dimension mismatch")
        try:
            seed = int(entry.get("seed", 7))
            epochs = int(entry.get("epochs", 0))
            best_epoch = (
                int(entry["best_epoch"])
                if entry.get("best_epoch") is not None
                else None
            )
            training_loss = _optional_float(entry.get("training_loss"))
            validation_loss = _optional_float(entry.get("validation_loss"))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelLoadError(f"Model payload {context} is invalid") from exc
        members.append(
            EnsembleMember(
                weights=[
                    _load_finite_model_value(value, f"{context} weights")
                    for value in weights
                ],
                bias=_load_finite_model_value(entry.get("bias"), f"{context} bias"),
                feature_means=[
                    _load_finite_model_value(value, f"{context} feature_means")
                    for value in means
                ],
                feature_stds=[
                    _load_finite_model_value(value, f"{context} feature_stds")
                    for value in stds
                ],
                seed=seed,
                epochs=epochs,
                best_epoch=best_epoch,
                training_loss=training_loss,
                validation_loss=validation_loss,
            )
        )
    return members


def _load_hybrid_prototypes(raw: Any, feature_dim: int) -> list[HybridPrototype]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ModelLoadError("Model payload hybrid expert prototypes must be an array")
    prototypes: list[HybridPrototype] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ModelLoadError(f"Model payload hybrid prototype {index} is not an object")
        try:
            features = [float(value) for value in entry["features"]]
            label = int(entry.get("label", 0))
            timestamp = int(entry.get("timestamp", 0) or 0)
            close = float(entry.get("close", 0.0) or 0.0)
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelLoadError(f"Model payload hybrid prototype {index} is invalid") from exc
        if len(features) != feature_dim:
            raise ModelLoadError(f"Model payload hybrid prototype {index} dimension mismatch")
        prototypes.append(HybridPrototype(
            features=features,
            label=1 if label else 0,
            timestamp=timestamp,
            close=close,
        ))
    return prototypes


def _validate_lightgbm_expert_params(
    params: dict[str, Any],
    feature_dim: int,
    expert_index: int,
    *,
    tree_key: str = "tree_info",
) -> None:
    """Bound and validate serialized trees before they enter live inference."""

    try:
        input_dim = int(params.get("input_dim", feature_dim))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ModelLoadError(
            f"Model payload hybrid expert {expert_index} LightGBM input dimension is invalid"
        ) from exc
    if input_dim < 1 or input_dim > feature_dim:
        raise ModelLoadError(
            f"Model payload hybrid expert {expert_index} LightGBM input dimension mismatch"
        )
    tree_info = params.get(tree_key)
    if not isinstance(tree_info, list) or not tree_info:
        raise ModelLoadError(
            f"Model payload hybrid expert {expert_index} LightGBM trees are missing: {tree_key}"
        )
    if len(tree_info) > MAX_SERIALIZED_LIGHTGBM_TREES:
        raise ModelLoadError(
            f"Model payload hybrid expert {expert_index} exceeds the LightGBM tree limit"
        )

    total_nodes = 0
    for tree_index, tree in enumerate(tree_info):
        if not isinstance(tree, dict) or not isinstance(tree.get("tree_structure"), dict):
            raise ModelLoadError(
                f"Model payload hybrid expert {expert_index} LightGBM tree {tree_index} is invalid"
            )
        stack: list[tuple[dict[str, Any], int]] = [(tree["tree_structure"], 0)]
        while stack:
            node, depth = stack.pop()
            total_nodes += 1
            if total_nodes > MAX_SERIALIZED_LIGHTGBM_NODES:
                raise ModelLoadError(
                    f"Model payload hybrid expert {expert_index} exceeds the LightGBM node limit"
                )
            if depth >= MAX_SERIALIZED_LIGHTGBM_DEPTH:
                raise ModelLoadError(
                    f"Model payload hybrid expert {expert_index} exceeds the LightGBM depth limit"
                )
            if "leaf_value" in node:
                try:
                    leaf = float(node["leaf_value"])
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ModelLoadError(
                        f"Model payload hybrid expert {expert_index} has an invalid LightGBM leaf"
                    ) from exc
                if not math.isfinite(leaf):
                    raise ModelLoadError(
                        f"Model payload hybrid expert {expert_index} has a non-finite LightGBM leaf"
                    )
                continue
            try:
                split_feature = int(node["split_feature"])
                threshold = float(node["threshold"])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ModelLoadError(
                    f"Model payload hybrid expert {expert_index} has an invalid LightGBM split"
                ) from exc
            if split_feature < 0 or split_feature >= input_dim or not math.isfinite(threshold):
                raise ModelLoadError(
                    f"Model payload hybrid expert {expert_index} has an out-of-range LightGBM split"
                )
            if str(node.get("decision_type", "<=") or "<=") != "<=":
                raise ModelLoadError(
                    f"Model payload hybrid expert {expert_index} uses an unsupported LightGBM split"
                )
            left = node.get("left_child")
            right = node.get("right_child")
            if not isinstance(left, dict) or not isinstance(right, dict):
                raise ModelLoadError(
                    f"Model payload hybrid expert {expert_index} has incomplete LightGBM children"
                )
            stack.append((right, depth + 1))
            stack.append((left, depth + 1))


def _validate_action_value_hurdle_params(params: dict[str, Any], expert_index: int) -> None:
    """Reject incomplete or unsafe hurdle calibration metadata at load time."""

    for side in ("long", "short"):
        enabled = params.get(f"{side}_enabled")
        if not isinstance(enabled, bool):
            raise ModelLoadError(
                f"Model payload hybrid expert {expert_index} has an invalid {side} hurdle enable flag"
            )
        bounds = {
            f"{side}_calibration_slope": (0.0, 100.0),
            f"{side}_calibration_intercept": (-100.0, 100.0),
            f"{side}_positive_mean": (0.0, 1.0),
            f"{side}_nonpositive_mean": (-1.0, 0.0),
        }
        for key, (low, high) in bounds.items():
            try:
                value = float(params[key])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ModelLoadError(
                    f"Model payload hybrid expert {expert_index} has invalid hurdle metadata: {key}"
                ) from exc
            if not math.isfinite(value) or value < low or value > high:
                raise ModelLoadError(
                    f"Model payload hybrid expert {expert_index} has out-of-range hurdle metadata: {key}"
                )
        if enabled and float(params[f"{side}_calibration_slope"]) <= 0.0:
            raise ModelLoadError(
                f"Model payload hybrid expert {expert_index} enables an uncalibrated {side} hurdle"
            )


def _load_hybrid_experts(raw: Any, feature_dim: int) -> list[HybridExpert]:
    """Read the expert definitions stored in a model artifact.

    Args:
        raw: Decoded expert definitions, or None when no experts were saved.
        feature_dim: Expected dimension of an expert's inputs and prototypes.

    Returns:
        The validated experts in their stored order.

    Raises:
        ModelLoadError: A definition contains invalid weights or expert metadata.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ModelLoadError("Model payload hybrid_experts must be an array")
    experts: list[HybridExpert] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ModelLoadError(f"Model payload hybrid expert {index} is not an object")
        raw_weight = entry.get("weight")
        weight = (
            0.0
            if raw_weight is None or raw_weight == ""
            else _load_finite_model_value(raw_weight, f"hybrid expert {index} weight")
        )
        try:
            expert = HybridExpert(
                name=str(entry.get("name", f"expert_{index}") or f"expert_{index}"),
                kind=str(entry["kind"]),
                weight=max(0.0, weight),
                prototypes=_load_hybrid_prototypes(entry.get("prototypes", []), feature_dim),
                k=max(1, int(entry.get("k", 21) or 21)),
                bandwidth=max(1e-6, float(entry.get("bandwidth", 1.0) or 1.0)),
                alpha=max(1e-6, float(entry.get("alpha", 1.0) or 1.0)),
                feature_count=max(1, int(entry.get("feature_count", feature_dim) or feature_dim)),
                notes=str(entry.get("notes", "") or ""),
                params=dict(entry.get("params", {})) if isinstance(entry.get("params", {}), dict) else {},
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelLoadError(f"Model payload hybrid expert {index} is invalid") from exc
        if expert.kind == "signed_payoff_lightgbm_ranker":
            payoff_tree_schema = str(expert.params.get("payoff_tree_schema", "") or "")
            if payoff_tree_schema == "action_value_hurdle_v1":
                _validate_lightgbm_expert_params(
                    expert.params,
                    feature_dim,
                    index,
                    tree_key="long_classifier_tree_info",
                )
                _validate_lightgbm_expert_params(
                    expert.params,
                    feature_dim,
                    index,
                    tree_key="short_classifier_tree_info",
                )
                _validate_action_value_hurdle_params(expert.params, index)
            elif payoff_tree_schema == "action_value_v1":
                _validate_lightgbm_expert_params(
                    expert.params,
                    feature_dim,
                    index,
                    tree_key="long_tree_info",
                )
                _validate_lightgbm_expert_params(
                    expert.params,
                    feature_dim,
                    index,
                    tree_key="short_tree_info",
                )
            else:
                _validate_lightgbm_expert_params(expert.params, feature_dim, index)
        experts.append(expert)
    return experts


def _decode_model_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Decode saved model fields with unique names.

    Args:
        pairs: The ordered field names and decoded values.

    Returns:
        The model object in input order.

    Raises:
        ModelLoadError: A field name appears more than once.
    """
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ModelLoadError("Model JSON field names must be unique")
    return fields


def _saved_probability_metric(
    payload: Mapping[str, object],
    name: str,
    *,
    maximum: float | None = None,
    positive: bool = False,
    default: float | None = None,
) -> float | None:
    """Read a present, typed finite metric without coercing persisted evidence.

    Args:
        payload: Decoded model artifact object.
        name: Original quality or probability metric field.
        maximum: Optional inclusive upper bound.
        positive: Require a strictly positive value when present.
        default: Value for an omitted field; optional metrics default to None.

    Returns:
        Finite metric in its original units, or None for absent optional evidence.

    Raises:
        ModelLoadError: Present evidence has an invalid numeric type or range.
    """
    raw = payload.get(name, default)
    if raw is None and default is None:
        return None
    value = evidence_number(raw)
    if (
        value is None
        or value < 0.0
        or (positive and value == 0.0)
        or (maximum is not None and value > maximum)
    ):
        raise ModelLoadError(
            f"Model payload {name} must contain a valid finite numeric metric"
        )
    return value


def load_model(
    path: Path,
    *,
    expected_feature_version: str | None = FEATURE_VERSION,
    expected_feature_dim: int | None = None,
    expected_feature_signature: str | None = None,
) -> TrainedModel:
    """Load a persisted model and check its feature contract.

    Args:
        path: UTF-8 model JSON with an optional leading byte order mark.
        expected_feature_version: Required feature version, or None for any version.
        expected_feature_dim: Required feature vector size, if specified.
        expected_feature_signature: Required feature signature, if specified.

    Returns:
        The loaded model with legacy defaults for unavailable candidate evidence.

    Raises:
        OSError: The model file cannot be read.
        json.JSONDecodeError: The file contains invalid JSON syntax.
        ModelLoadError: The file has invalid UTF-8, exceeds the decoder's
            nesting limit, has repeated fields, or fails its model, feature
            or typed probability evidence checks.
    """
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8-sig"), object_pairs_hook=_decode_model_object
        )
    except UnicodeDecodeError as exc:
        raise ModelLoadError("Model file must contain UTF-8 JSON") from exc
    except RecursionError as exc:
        raise ModelLoadError("Model JSON nesting exceeds decoder limit") from exc
    if not isinstance(payload, dict):
        raise ModelLoadError("Model payload must be a JSON object")
    model_version = payload.get("feature_version")
    if not isinstance(model_version, str) or not model_version:
        raise ModelLoadError("Model metadata is missing `feature_version`; please retrain the model")

    if expected_feature_version is not None and model_version != expected_feature_version:
        raise ModelFeatureMismatchError(
            f"Feature version mismatch: model={model_version} runtime={expected_feature_version}"
        )
    payload_signature = payload.get("feature_signature")
    if expected_feature_signature is not None:
        if payload_signature is None:
            raise ModelFeatureMismatchError("Model metadata is missing `feature_signature`; please retrain the model")
        if str(payload_signature) != expected_feature_signature:
            raise ModelFeatureMismatchError(
                f"Feature signature mismatch: model={payload_signature} runtime={expected_feature_signature}"
            )

    raw_dim = payload.get("feature_dim")
    try:
        dim = int(raw_dim)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ModelLoadError(
            "Model payload feature_dim must be a positive integer"
        ) from exc
    if (
        dim <= 0
        or isinstance(raw_dim, bool)
        or (isinstance(raw_dim, float) and raw_dim != dim)
    ):
        raise ModelLoadError("Model payload feature_dim must be a positive integer")
    means = payload.get("feature_means")
    stds = payload.get("feature_stds")
    if means is None:
        raise ModelLoadError("Model payload missing feature_means")
    if stds is None:
        raise ModelLoadError("Model payload missing feature_stds")
    if not isinstance(means, list) or not isinstance(stds, list):
        raise ModelLoadError("Model payload feature stats must be arrays")

    if len(means) != dim:
        raise ModelLoadError("Model payload feature_dim does not match feature_means length")
    if len(stds) != dim:
        raise ModelLoadError("Model payload feature_dim does not match feature_stds length")

    if expected_feature_dim is not None and dim != expected_feature_dim:
        raise ModelFeatureMismatchError(
            f"Feature dimension mismatch: model={dim} expected={expected_feature_dim}"
        )

    weights = payload.get("weights")
    if not isinstance(weights, list):
        raise ModelLoadError("Model payload missing weights")
    if len(weights) != dim:
        raise ModelLoadError("Model payload weights length does not match feature_dim")

    candidate_count = evidence_integer(payload.get("model_candidate_count"))
    candidate_name = payload.get("model_selected_candidate")
    raw_base_weight = payload.get("hybrid_base_weight")
    return TrainedModel(
        weights=[_load_finite_model_value(value, "weights") for value in weights],
        bias=_load_finite_model_value(payload.get("bias"), "bias"),
        feature_dim=dim,
        epochs=int(payload["epochs"]),
        feature_version=str(model_version),
        feature_signature=str(payload_signature)
        if payload_signature is not None
        else None,
        feature_means=[
            _load_finite_model_value(value, "feature_means") for value in means
        ],
        feature_stds=[
            _load_finite_model_value(value, "feature_stds") for value in stds
        ],
        learning_rate=float(payload.get("learning_rate", 0.05)),
        l2_penalty=float(payload.get("l2_penalty", 1e-4)),
        seed=int(payload.get("seed", 7)),
        class_weight_pos=float(payload.get("class_weight_pos", 1.0)),
        class_weight_neg=float(payload.get("class_weight_neg", 1.0)),
        focal_gamma=max(0.0, float(payload.get("focal_gamma", 0.0) or 0.0)),
        decision_threshold=(
            float(payload["decision_threshold"])
            if payload.get("decision_threshold") is not None
            else None
        ),
        long_decision_threshold=(
            float(payload["long_decision_threshold"])
            if payload.get("long_decision_threshold") is not None
            else None
        ),
        short_decision_threshold=(
            float(payload["short_decision_threshold"])
            if payload.get("short_decision_threshold") is not None
            else None
        ),
        calibration_size=int(payload.get("calibration_size", 0)),
        validation_size=int(payload.get("validation_size", 0)),
        training_cutoff_timestamp=(
            int(payload["training_cutoff_timestamp"])
            if payload.get("training_cutoff_timestamp") is not None
            else None
        ),
        best_epoch=(
            int(payload["best_epoch"])
            if payload.get("best_epoch") is not None
            else None
        ),
        training_loss=(
            float(payload["training_loss"])
            if payload.get("training_loss") is not None
            else None
        ),
        validation_loss=(
            float(payload["validation_loss"])
            if payload.get("validation_loss") is not None
            else None
        ),
        quality_score=_saved_probability_metric(payload, "quality_score", maximum=1.0),
        quality_warnings=[
            str(value)
            for value in payload.get("quality_warnings", [])
            if isinstance(value, str)
        ],
        probability_temperature=cast(
            float,
            _saved_probability_metric(
                payload, "probability_temperature", positive=True, default=1.0
            ),
        ),
        probability_inverted=payload.get("probability_inverted") is True,
        probability_calibration_size=int(
            payload.get("probability_calibration_size", 0)
        ),
        probability_log_loss_before=_saved_probability_metric(
            payload, "probability_log_loss_before"
        ),
        probability_log_loss_after=_saved_probability_metric(
            payload, "probability_log_loss_after"
        ),
        probability_brier_before=_saved_probability_metric(
            payload, "probability_brier_before", maximum=1.0
        ),
        probability_brier_after=_saved_probability_metric(
            payload, "probability_brier_after", maximum=1.0
        ),
        probability_ece_before=_saved_probability_metric(
            payload, "probability_ece_before", maximum=1.0
        ),
        probability_ece_after=_saved_probability_metric(
            payload, "probability_ece_after", maximum=1.0
        ),
        probability_calibration_backend_requested=str(
            payload.get("probability_calibration_backend_requested", "cpu") or "cpu"
        ),
        probability_calibration_backend_kind=str(
            payload.get("probability_calibration_backend_kind", "cpu") or "cpu"
        ),
        probability_calibration_backend_device=str(
            payload.get("probability_calibration_backend_device", "cpu") or "cpu"
        ),
        probability_calibration_backend_reason=str(
            payload.get("probability_calibration_backend_reason", "") or ""
        ),
        threshold_source=(
            str(payload["threshold_source"])
            if payload.get("threshold_source") is not None
            else None
        ),
        threshold_calibration_score=(
            float(payload["threshold_calibration_score"])
            if payload.get("threshold_calibration_score") is not None
            else None
        ),
        threshold_calibration_pnl=(
            float(payload["threshold_calibration_pnl"])
            if payload.get("threshold_calibration_pnl") is not None
            else None
        ),
        threshold_calibration_trades=int(payload.get("threshold_calibration_trades", 0) or 0),
        threshold_diagnostic_best_threshold=(
            float(payload["threshold_diagnostic_best_threshold"])
            if payload.get("threshold_diagnostic_best_threshold") is not None
            else None
        ),
        threshold_diagnostic_best_score=(
            float(payload["threshold_diagnostic_best_score"])
            if payload.get("threshold_diagnostic_best_score") is not None
            else None
        ),
        threshold_diagnostic_best_pnl=(
            float(payload["threshold_diagnostic_best_pnl"])
            if payload.get("threshold_diagnostic_best_pnl") is not None
            else None
        ),
        threshold_diagnostic_best_trades=int(payload.get("threshold_diagnostic_best_trades", 0) or 0),
        threshold_diagnostic_best_long_threshold=(
            float(payload["threshold_diagnostic_best_long_threshold"])
            if payload.get("threshold_diagnostic_best_long_threshold") is not None
            else None
        ),
        threshold_diagnostic_best_short_threshold=(
            float(payload["threshold_diagnostic_best_short_threshold"])
            if payload.get("threshold_diagnostic_best_short_threshold") is not None
            else None
        ),
        strategy_overrides=clean_strategy_overrides(payload.get("strategy_overrides", {})),
        ensemble_members=_load_ensemble_members(payload.get("ensemble_members"), dim),
        training_backend_requested=str(payload.get("training_backend_requested", "cpu") or "cpu"),
        training_backend_kind=str(payload.get("training_backend_kind", "cpu") or "cpu"),
        training_backend_device=str(payload.get("training_backend_device", "cpu") or "cpu"),
        training_backend_vendor=str(payload.get("training_backend_vendor", "Python stdlib") or "Python stdlib"),
        training_backend_reason=str(payload.get("training_backend_reason", "") or ""),
        feature_stats_backend_requested=str(payload.get("feature_stats_backend_requested", "cpu") or "cpu"),
        feature_stats_backend_kind=str(payload.get("feature_stats_backend_kind", "cpu") or "cpu"),
        feature_stats_backend_device=str(payload.get("feature_stats_backend_device", "cpu") or "cpu"),
        feature_stats_backend_reason=str(payload.get("feature_stats_backend_reason", "") or ""),
        model_family=str(payload.get("model_family", "advanced_logistic") or "advanced_logistic"),
        model_candidate_count=max(1, candidate_count or 1),
        model_selected_candidate=(
            candidate_name
            if isinstance(candidate_name, str) and candidate_name
            else "default"
        ),
        model_selection_score=evidence_number(payload.get("model_selection_score")),
        round_candidate_diagnostics=[
            dict(item)
            for item in payload.get("round_candidate_diagnostics", [])
            if isinstance(item, dict)
        ],
        hybrid_base_weight=(
            1.0
            if raw_base_weight is None
            else max(
                0.0, _load_finite_model_value(raw_base_weight, "hybrid_base_weight")
            )
        ),
        hybrid_experts=_load_hybrid_experts(payload.get("hybrid_experts", []), dim),
        hybrid_profile=str(payload.get("hybrid_profile", "") or ""),
        hybrid_base_score=(
            float(payload["hybrid_base_score"])
            if payload.get("hybrid_base_score") is not None
            else None
        ),
        hybrid_best_score=(
            float(payload["hybrid_best_score"])
            if payload.get("hybrid_best_score") is not None
            else None
        ),
        hybrid_evaluated_profiles=max(0, int(payload.get("hybrid_evaluated_profiles", 0) or 0)),
        hybrid_dense_mlp_attempt=(
            dict(payload["hybrid_dense_mlp_attempt"])
            if isinstance(payload.get("hybrid_dense_mlp_attempt"), dict)
            else {}
        ),
        hybrid_payoff_ranker_attempt=[
            dict(item)
            for item in payload.get("hybrid_payoff_ranker_attempt", [])
            if isinstance(item, dict)
        ],
        hybrid_payoff_ranker_failures=[
            dict(item)
            for item in payload.get("hybrid_payoff_ranker_failures", [])
            if isinstance(item, dict)
        ],
        hybrid_profile_attempts=[
            dict(item)
            for item in payload.get("hybrid_profile_attempts", [])
            if isinstance(item, dict)
        ],
        rule_alpha_profile=str(payload.get("rule_alpha_profile", "") or ""),
        rule_alpha_family=str(payload.get("rule_alpha_family", "") or ""),
        rule_alpha_best_score=(
            float(payload["rule_alpha_best_score"])
            if payload.get("rule_alpha_best_score") is not None
            else None
        ),
        rule_alpha_best_pnl=(
            float(payload["rule_alpha_best_pnl"])
            if payload.get("rule_alpha_best_pnl") is not None
            else None
        ),
        rule_alpha_best_closed_trades=max(0, int(payload.get("rule_alpha_best_closed_trades", 0) or 0)),
        rule_alpha_best_win_rate=(
            float(payload["rule_alpha_best_win_rate"])
            if payload.get("rule_alpha_best_win_rate") is not None
            else None
        ),
        rule_alpha_best_profit_factor=(
            float(payload["rule_alpha_best_profit_factor"])
            if payload.get("rule_alpha_best_profit_factor") is not None
            else None
        ),
        rule_alpha_best_max_drawdown=(
            float(payload["rule_alpha_best_max_drawdown"])
            if payload.get("rule_alpha_best_max_drawdown") is not None
            else None
        ),
        rule_alpha_best_exit_reason_counts={
            str(key): max(0, int(value))
            for key, value in dict(payload.get("rule_alpha_best_exit_reason_counts", {})).items()
        } if isinstance(payload.get("rule_alpha_best_exit_reason_counts", {}), dict) else {},
        rule_alpha_best_side_counts={
            str(key): max(0, int(value))
            for key, value in dict(payload.get("rule_alpha_best_side_counts", {})).items()
        } if isinstance(payload.get("rule_alpha_best_side_counts", {}), dict) else {},
        rule_alpha_best_reject_reason=str(payload.get("rule_alpha_best_reject_reason", "") or ""),
        rule_alpha_probability_inverted=bool(payload.get("rule_alpha_probability_inverted") is True),
        rule_alpha_evaluated_candidates=max(0, int(payload.get("rule_alpha_evaluated_candidates", 0) or 0)),
        rule_alpha_candidate_summary=(
            dict(payload["rule_alpha_candidate_summary"])
            if isinstance(payload.get("rule_alpha_candidate_summary"), dict)
            else {}
        ),
        meta_label_policy=(
            dict(payload["meta_label_policy"])
            if isinstance(payload.get("meta_label_policy"), dict)
            else {}
        ),
        selection_risk=(
            dict(payload["selection_risk"])
            if isinstance(payload.get("selection_risk"), dict)
            else {}
        ),
        execution_validation=(
            dict(payload["execution_validation"])
            if isinstance(payload.get("execution_validation"), dict)
            else {}
        ),
    )
