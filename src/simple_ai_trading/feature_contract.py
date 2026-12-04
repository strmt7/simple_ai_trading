"""Feature identifiers accepted by strategy configuration and saved models."""

from __future__ import annotations

from collections.abc import Sequence


FEATURE_VERSION = "v1"

# Ordered feature names and count used by persistence checks.
FEATURE_NAMES = (
    "momentum_1",
    "momentum_3",
    "momentum_10",
    "momentum_20",
    "ema_spread",
    "rsi",
    "ema_gap",
    "relative_atr",
    "volatility_20",
    "volume_ratio",
    "trend_acceleration",
    "gap_to_vwap",
    "volume_trend",
)


def normalize_enabled_features(
    enabled_features: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Resolve the ordered feature selection used by a model.

    Args:
        enabled_features: Feature names in selection order, or None for all.

    Returns:
        Unique feature names in first-occurrence order.

    Raises:
        ValueError: A name is unknown or the explicit selection is empty.
    """
    if enabled_features is None:
        return tuple(FEATURE_NAMES)
    normalized: list[str] = []
    for name in enabled_features:
        feature_name = str(name)
        if feature_name not in FEATURE_NAMES:
            raise ValueError(f"Unknown feature: {feature_name}")
        if feature_name not in normalized:
            normalized.append(feature_name)
    if not normalized:
        raise ValueError("At least one feature must remain enabled")
    return tuple(normalized)
