"""Data-probed liquidity/session guards shared by backtest and live paths."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import math
from typing import Protocol

from .market_data import parse_market_amount, parse_market_integer
from .meta_label import MetaLabelDecision
from .types import StrategyConfig


@dataclass(frozen=True)
class LiquiditySessionAdjustment:
    """Threshold and size adjustment derived only from observed market data."""

    threshold: float
    size_multiplier: float
    low_liquidity: bool
    low_dynamic_session: bool

    @property
    def active(self) -> bool:
        """Check whether either observed risk condition applies.

        Returns:
            True when the liquidity or matching-session guard is active.
        """
        return bool(self.low_liquidity or self.low_dynamic_session)

    @property
    def reasons(self) -> tuple[str, ...]:
        """Describe the observed risk conditions in stable order.

        Returns:
            The applicable liquidity and matching-session reason labels.
        """
        reasons: list[str] = []
        if self.low_liquidity:
            reasons.append("low_liquidity_requires_stronger_signal_and_smaller_size")
        if self.low_dynamic_session:
            reasons.append("data_probed_liquidity_session_below_history")
        return tuple(reasons)


_Bucket = tuple[int, int, int]


@dataclass(frozen=True)
class _LiquidityPolicy:
    lookback: int
    dynamic: bool
    bucket_minutes: int
    min_samples: int
    volume_ratio: float
    threshold_add: float
    size_multiplier: float
    session_ratio: float
    session_threshold_add: float
    session_size_multiplier: float


def _bounded_ratio(value: object, field: str) -> float:
    amount = parse_market_amount(value)
    if not 0.0 <= amount <= 1.0:
        raise ValueError(f"{field} must be between zero and one")
    return amount


def _policy(cfg: StrategyConfig) -> _LiquidityPolicy | None:
    enabled = getattr(cfg, "liquidity_risk_enabled", True)
    if type(enabled) is not bool:
        raise ValueError("liquidity risk flag must be boolean")
    if not enabled:
        return None
    dynamic = getattr(cfg, "dynamic_liquidity_session_enabled", True)
    if type(dynamic) is not bool:
        raise ValueError("dynamic liquidity session flag must be boolean")
    lookback = parse_market_integer(
        getattr(cfg, "liquidity_lookback_bars", 96), field="liquidity lookback"
    )
    bucket = parse_market_integer(
        getattr(cfg, "dynamic_liquidity_bucket_minutes", 15), field="liquidity bucket"
    )
    samples = parse_market_integer(
        getattr(cfg, "dynamic_liquidity_session_min_samples", 8),
        field="session samples",
    )
    if (
        not 8 <= lookback <= 10_000
        or not 1 <= bucket <= 60
        or not 3 <= samples <= 10_000
    ):
        raise ValueError("liquidity lookback or session count is outside its range")
    return _LiquidityPolicy(
        lookback=lookback,
        dynamic=dynamic,
        bucket_minutes=bucket,
        min_samples=samples,
        volume_ratio=_bounded_ratio(
            getattr(cfg, "low_liquidity_volume_ratio", 0.35), "volume ratio"
        ),
        threshold_add=_bounded_ratio(
            getattr(cfg, "low_liquidity_signal_threshold_add", 0.04),
            "liquidity threshold",
        ),
        size_multiplier=_bounded_ratio(
            getattr(cfg, "low_liquidity_size_multiplier", 0.50), "liquidity size"
        ),
        session_ratio=_bounded_ratio(
            getattr(cfg, "low_session_liquidity_volume_ratio", 0.45), "session ratio"
        ),
        session_threshold_add=_bounded_ratio(
            getattr(cfg, "low_session_signal_threshold_add", 0.01), "session threshold"
        ),
        session_size_multiplier=_bounded_ratio(
            getattr(cfg, "low_session_size_multiplier", 0.85), "session size"
        ),
    )


def _clamp_threshold(value: float) -> float:
    return max(0.0, min(1.0, value))


def _median_sorted(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    midpoint = len(values) // 2
    if len(values) % 2:
        return values[midpoint]
    left, right = values[midpoint - 1], values[midpoint]
    total = left + right
    return total / 2.0 if math.isfinite(total) else left / 2.0 + right / 2.0


def _utc_liquidity_bucket(timestamp_ms: int, bucket_minutes: int) -> _Bucket | None:
    try:
        clock = parse_market_integer(timestamp_ms, field="liquidity observation clock")
        instant = datetime.fromtimestamp(clock // 1000, tz=timezone.utc)
    except (OSError, TypeError, ValueError, OverflowError):
        return None
    return instant.weekday(), instant.hour, instant.minute // bucket_minutes


class _LiquidityObservation(Protocol):
    @property
    def timestamp(self) -> int: ...

    @property
    def volume(self) -> float: ...


def _volume(row: _LiquidityObservation) -> float:
    value = getattr(row, "volume", 0.0)
    if value is None:
        return 0.0
    if type(value) is float and math.isfinite(value) and value >= 0.0:
        return value
    volume = parse_market_amount(value)
    if volume < 0.0:
        raise ValueError("liquidity volume must be nonnegative")
    return volume


def _adjustment(
    threshold: float,
    policy: _LiquidityPolicy,
    current: float,
    median: float,
    bucket_median: float,
) -> LiquiditySessionAdjustment:
    low_liquidity = median > 0.0 and current < median * policy.volume_ratio
    low_dynamic_session = (
        bucket_median > 0.0 and current < bucket_median * policy.session_ratio
    )
    multiplier = 1.0
    if low_liquidity:
        threshold += policy.threshold_add
        multiplier *= policy.size_multiplier
    if low_dynamic_session:
        threshold += policy.session_threshold_add
        multiplier *= policy.session_size_multiplier
    return LiquiditySessionAdjustment(
        threshold=_clamp_threshold(threshold),
        size_multiplier=multiplier,
        low_liquidity=low_liquidity,
        low_dynamic_session=low_dynamic_session,
    )


def liquidity_session_adjustment(
    rows: Sequence[_LiquidityObservation],
    index: int,
    cfg: StrategyConfig,
    base_threshold: float,
) -> LiquiditySessionAdjustment:
    """Evaluate one row from trailing per-symbol and UTC session liquidity.

    Args:
        rows: Ordered available observations for the same market stream.
        index: Exact current row index; only preceding rows form history.
        cfg: Strategy defining lookback, session bucket and risk adjustments.
        base_threshold: Finite unadjusted signal threshold.

    Returns:
        Threshold and size adjustment, or the unchanged clamped threshold
        when disabled or insufficient history is available.

    Raises:
        ValueError: The selected settings or a used volume are invalid.
    """
    threshold = parse_market_amount(base_threshold)
    policy = _policy(cfg)
    index = parse_market_integer(index, field="liquidity row index")
    inactive = LiquiditySessionAdjustment(
        _clamp_threshold(threshold), 1.0, False, False
    )
    if policy is None or index < policy.lookback or index >= len(rows):
        return inactive
    current_row = rows[index]
    current = _volume(current_row)
    current_bucket = (
        _utc_liquidity_bucket(current_row.timestamp, policy.bucket_minutes)
        if policy.dynamic
        else None
    )
    volumes: list[float] = []
    bucket_volumes: list[float] = []
    for row in rows[index - policy.lookback : index]:
        volume = _volume(row)
        volumes.append(volume)
        if (
            current_bucket is not None
            and _utc_liquidity_bucket(row.timestamp, policy.bucket_minutes)
            == current_bucket
        ):
            bucket_volumes.append(volume)
    bucket_median = (
        _median_sorted(sorted(bucket_volumes))
        if len(bucket_volumes) >= policy.min_samples
        else 0.0
    )
    return _adjustment(
        threshold, policy, current, _median_sorted(sorted(volumes)), bucket_median
    )


def iter_liquidity_session_adjustments(
    rows: Sequence[_LiquidityObservation],
    cfg: StrategyConfig,
    base_threshold: float,
) -> Iterator[LiquiditySessionAdjustment]:
    """Evaluate all rows with rolling sorted trailing and matching UTC windows.

    Each threshold uses only observations already preceding that row.
    One volume and optional clock are read per row; storage is bounded by
    the configured lookback.

    Args:
        rows: Ordered market observations in their causal replay order.
        cfg: Strategy defining lookback, sessions and risk adjustments.
        base_threshold: Finite unadjusted signal threshold.

    Yields:
        One adjustment per source row, in the same order.

    Raises:
        ValueError: The selected settings or a used volume are invalid.
    """
    threshold = parse_market_amount(base_threshold)
    policy = _policy(cfg)
    inactive = LiquiditySessionAdjustment(
        _clamp_threshold(threshold), 1.0, False, False
    )
    if policy is None or len(rows) <= policy.lookback:
        yield from (inactive for _ in rows)
        return

    window: deque[tuple[float, _Bucket | None]] = deque()
    volumes: list[float] = []
    buckets: dict[_Bucket, list[float]] = {}
    for row in rows:
        current = _volume(row)
        bucket = (
            _utc_liquidity_bucket(row.timestamp, policy.bucket_minutes)
            if policy.dynamic
            else None
        )
        if len(window) == policy.lookback:
            matching = buckets.get(bucket, ()) if bucket is not None else ()
            yield _adjustment(
                threshold,
                policy,
                current,
                _median_sorted(volumes),
                _median_sorted(matching)
                if len(matching) >= policy.min_samples
                else 0.0,
            )
            outgoing, old_bucket = window.popleft()
            volumes.pop(bisect_left(volumes, outgoing))
            if old_bucket is not None:
                entries = buckets[old_bucket]
                entries.pop(bisect_left(entries, outgoing))
                if not entries:
                    del buckets[old_bucket]
        else:
            yield inactive

        window.append((current, bucket))
        insort(volumes, current)
        if bucket is not None:
            insort(buckets.setdefault(bucket, []), current)


def apply_liquidity_session_meta(
    base: MetaLabelDecision,
    adjustment: LiquiditySessionAdjustment,
) -> MetaLabelDecision:
    """Combine a meta-label decision with observed liquidity/session risk.

    Args:
        base: Existing meta-label action, multiplier and evidence.
        adjustment: Observed liquidity/session threshold and size adjustment.

    Returns:
        Original decision if inactive, otherwise the size-reduced decision
        with the applicable reason labels and unchanged evidence fields.
    """
    if not adjustment.active:
        return base
    base_multiplier = _bounded_ratio(base.size_multiplier, "meta-label size")
    liquidity_multiplier = _bounded_ratio(adjustment.size_multiplier, "liquidity size")
    adjusted_multiplier = base_multiplier * liquidity_multiplier
    action = base.action
    if adjusted_multiplier <= 0.0:
        action = "skip"
    elif adjusted_multiplier < base_multiplier and action == "take":
        action = "downsize"
    reasons = [base.reason, *adjustment.reasons]
    return replace(
        base,
        enabled=True,
        action=action,
        size_multiplier=adjusted_multiplier,
        reason="; ".join(reason for reason in reasons if reason),
    )


__all__ = [
    "LiquiditySessionAdjustment",
    "apply_liquidity_session_meta",
    "iter_liquidity_session_adjustments",
    "liquidity_session_adjustment",
]
