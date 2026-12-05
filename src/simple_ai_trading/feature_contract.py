"""Feature identifiers accepted by strategy configuration and saved models."""

from __future__ import annotations

from collections.abc import Sequence
import re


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

_FEATURE_NAME_SET = frozenset(FEATURE_NAMES)
_FEATURE_VERSION_TOKEN = re.compile(r"[A-Za-z0-9_.-]+")


def normalize_enabled_features(
    enabled_features: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Resolve the ordered feature selection used by a model.

    Args:
        enabled_features: Feature names in selection order, or None for all.

    Returns:
        Unique feature names in first-occurrence order.

    Raises:
        ValueError: The selection is unordered, a name is invalid or the
            explicit selection is empty.
    """
    if enabled_features is None:
        return FEATURE_NAMES
    if not isinstance(enabled_features, Sequence) or isinstance(
        enabled_features, (str, bytes, bytearray)
    ):
        raise ValueError("Enabled features must be an ordered sequence of names")
    normalized: list[str] = []
    seen: set[str] = set()
    for name in enabled_features:
        if not isinstance(name, str):
            raise ValueError("Feature names must be strings")
        if name not in _FEATURE_NAME_SET:
            raise ValueError(f"Unknown feature: {name}")
        if name not in seen:
            seen.add(name)
            normalized.append(name)
    if not normalized:
        raise ValueError("At least one feature must remain enabled")
    return tuple(normalized)


def feature_signature(
    short_window: int,
    long_window: int,
    label_threshold: float,
    *,
    feature_version: str = FEATURE_VERSION,
    enabled_features: Sequence[str] | None = None,
) -> str:
    """Describe the exact ordered feature contract stored with a model.

    Args:
        short_window: Exact positive short rolling window in candles.
        long_window: Exact rolling window no shorter than the short window.
        label_threshold: Finite nonnegative fractional forward-return threshold.
        feature_version: Nonempty identifier without signature delimiters.
        enabled_features: Ordered names to retain, or None for all features.

    Returns:
        The established stable signature with selected names, windows and
        label threshold; valid prior signatures retain their original bytes.

    Raises:
        ValueError: A window, threshold, version or feature selection is invalid.
    """
    from .market_data import parse_market_amount, parse_market_integer

    short = parse_market_integer(short_window, field="short feature window")
    long = parse_market_integer(long_window, field="long feature window")
    if not 1 <= short <= long:
        raise ValueError("Feature windows must be positive and ordered")
    threshold = parse_market_amount(label_threshold)
    if threshold < 0.0:
        raise ValueError("Label threshold must be nonnegative")
    if not isinstance(feature_version, str) or not _FEATURE_VERSION_TOKEN.fullmatch(
        feature_version
    ):
        raise ValueError("Feature version must be a nonempty identifier")
    selected = normalize_enabled_features(enabled_features)
    return "|".join(
        [
            f"feature_version={feature_version}",
            f"feature_count={len(selected)}",
            f"feature_names={','.join(selected)}",
            f"short_window={short}",
            f"long_window={long}",
            f"label_threshold={threshold:.10g}",
        ]
    )
