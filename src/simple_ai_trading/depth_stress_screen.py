"""Frozen causal examples and inference for the Round 62 depth-stress screen."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import hmac
from typing import Sequence

import numpy as np

from .array_contract import (
    _exact_float64_population,
    _exact_float64_vector,
    _native_nonnegative_integer_population,
    _real_numeric_array,
    _require_finite_values,
    _write_canonical_little_endian_array,
)
from .json_contract import _is_native_sha256, canonical_json_text
from .depth_stress_model import DEPTH_STRESS_DESCRIPTOR_NAMES


DEPTH_STRESS_SCREEN_SCHEMA_VERSION = "depth-stress-screen-v1"
DEPTH_STRESS_HORIZONS_SECONDS = (60, 300)
DEPTH_STRESS_FEATURE_NAMES = (
    *DEPTH_STRESS_DESCRIPTOR_NAMES,
    "pre_state",
    *(f"{name}_change_one_snapshot" for name in DEPTH_STRESS_DESCRIPTOR_NAMES),
    *(f"{name}_change_60s" for name in DEPTH_STRESS_DESCRIPTOR_NAMES),
    *(f"{name}_change_300s" for name in DEPTH_STRESS_DESCRIPTOR_NAMES),
    "utc_hour_sin",
    "utc_hour_cos",
    "utc_day_of_week_sin",
    "utc_day_of_week_cos",
)
_BASE_FEATURE_COUNT = len(DEPTH_STRESS_FEATURE_NAMES) - 1
_MILLISECONDS_PER_DAY = 86_400_000
_MAX_UTC_MILLISECONDS = 253_402_300_799_999


def _canonical_json(payload: object) -> bytes:
    """Serialize the retained canonical ASCII metadata byte stream.

    Args:
        payload: Finite JSON-compatible depth evidence.

    Returns:
        Original canonical ASCII metadata bytes.
    """
    return canonical_json_text(payload).encode("ascii")


def _readonly_array(values: object, *, dtype: str) -> np.ndarray:
    output = np.array(values, dtype=dtype, order="C", copy=True)
    output.setflags(write=False)
    return output


def _array_digest(digest: object, name: str, values: np.ndarray) -> None:
    """Append the retained named-shape depth array stream without a full copy.

    Args:
        digest: Existing digest writer.
        name: Registered ASCII field label.
        values: Retained nonscalar numerical array and exact storage dtype.
    """
    _write_canonical_little_endian_array(
        digest, values, label=name, dtype=values.dtype.str
    )


def _month_ordinals(timestamp_ms: np.ndarray) -> np.ndarray:
    return (
        timestamp_ms.astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64)
    )


def utc_month_label(month_ordinal: int) -> str:
    """Convert a Unix-epoch-relative month ordinal to its UTC calendar label.

    Args:
        month_ordinal: Months elapsed since January 1970.

    Returns:
        Calendar month in YYYY-MM representation.

    Raises:
        ValueError: The ordinal cannot be represented as a calendar month.
    """
    if type(month_ordinal) is not int or not -23_628 <= month_ordinal <= 96_359:
        raise ValueError("UTC month ordinal must be a native calendar integer")
    try:
        return str(np.datetime64("1970-01", "M") + np.timedelta64(month_ordinal, "M"))
    except (OverflowError, ValueError) as exc:
        raise ValueError("UTC month ordinal is invalid") from exc


def _admit_depth_stress_timing(
    horizon_seconds: int, maximum_snapshot_age_seconds: int, maximum_gap_seconds: int
) -> None:
    """Admit the registered native example timing controls.

    Args:
        horizon_seconds: Registered forecast horizon in seconds.
        maximum_snapshot_age_seconds: Maximum accepted snapshot age in seconds.
        maximum_gap_seconds: Maximum contiguous source gap in seconds.

    Raises:
        ValueError: A clock control is not a registered native integer.
    """
    if (
        any(
            type(value) is not int
            for value in (
                horizon_seconds,
                maximum_snapshot_age_seconds,
                maximum_gap_seconds,
            )
        )
        or horizon_seconds not in DEPTH_STRESS_HORIZONS_SECONDS
        or not 1 <= maximum_snapshot_age_seconds <= 45
        or not maximum_snapshot_age_seconds < maximum_gap_seconds <= 90
    ):
        raise ValueError("depth-stress example timing contract is invalid")


@dataclass(frozen=True)
class DepthStressPanel:
    symbol: str
    timestamp_ms: np.ndarray
    descriptors: np.ndarray
    source_fingerprint: str

    def __post_init__(self) -> None:
        label = "depth-stress panel contract is invalid"
        if type(self.symbol) is not str or not _is_native_sha256(
            self.source_fingerprint
        ):
            raise ValueError(label)
        symbol = self.symbol.strip().upper()
        timestamps = _readonly_array(
            _native_nonnegative_integer_population(
                self.timestamp_ms, label, maximum=_MAX_UTC_MILLISECONDS
            ),
            dtype="<i8",
        )
        native_descriptors = _real_numeric_array(self.descriptors, 2, label)
        descriptors = _readonly_array(
            _exact_float64_vector(native_descriptors.reshape(-1), label).reshape(
                native_descriptors.shape
            ),
            dtype="<f8",
        )
        if (
            not symbol
            or not symbol.isalnum()
            or len(timestamps) < 30
            or np.any(timestamps <= 0)
            or np.any(np.diff(timestamps) <= 0)
            or descriptors.shape
            != (len(timestamps), len(DEPTH_STRESS_DESCRIPTOR_NAMES))
        ):
            raise ValueError(label)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "timestamp_ms", timestamps)
        object.__setattr__(self, "descriptors", descriptors)

    @property
    def month_ordinals(self) -> np.ndarray:
        """Derive UTC calendar month identifiers for retained snapshots.

        Returns:
            Int64 vector of month ordinals relative to January 1970.
        """
        return _month_ordinals(self.timestamp_ms)

    @property
    def panel_sha256(self) -> str:
        """Compute the source-bound exact depth descriptor panel fingerprint.

        Returns:
            Lowercase SHA-256 of the registered metadata and ordered clock/descriptor bytes.
        """
        digest = hashlib.sha256(
            _canonical_json(
                {
                    "schema_version": DEPTH_STRESS_SCREEN_SCHEMA_VERSION,
                    "symbol": self.symbol,
                    "source_fingerprint": self.source_fingerprint,
                }
            )
        )
        _array_digest(digest, "timestamp_ms", self.timestamp_ms)
        _array_digest(digest, "descriptors", self.descriptors)
        return digest.hexdigest()


@dataclass(frozen=True)
class DepthStressExamples:
    symbol: str
    horizon_seconds: int
    maximum_snapshot_age_seconds: int
    maximum_gap_seconds: int
    anchor_time_ms: np.ndarray
    pre_index: np.ndarray
    post_index: np.ndarray
    month_ordinal: np.ndarray
    utc_day: np.ndarray
    base_features: np.ndarray
    panel_sha256: str
    examples_sha256: str

    def __post_init__(self) -> None:
        _admit_depth_stress_timing(
            self.horizon_seconds,
            self.maximum_snapshot_age_seconds,
            self.maximum_gap_seconds,
        )
        label = "depth-stress examples contract is invalid"
        if (
            type(self.symbol) is not str
            or not self.symbol.isalnum()
            or self.symbol != self.symbol.strip().upper()
            or not _is_native_sha256(self.panel_sha256)
            or not _is_native_sha256(self.examples_sha256)
            or not isinstance(self.base_features, np.ndarray)
            or self.base_features.dtype.kind != "f"
            or self.base_features.dtype.itemsize != 4
            or np.ma.is_masked(self.base_features)
        ):
            raise ValueError(label)
        anchors = _readonly_array(
            _native_nonnegative_integer_population(
                self.anchor_time_ms, label, maximum=_MAX_UTC_MILLISECONDS
            ),
            dtype="<i8",
        )
        pre, post, months, days = (
            _readonly_array(
                _native_nonnegative_integer_population(values, label), dtype="<i8"
            )
            for values in (
                self.pre_index,
                self.post_index,
                self.month_ordinal,
                self.utc_day,
            )
        )
        features = _readonly_array(self.base_features, dtype="<f4")
        rows = len(anchors)
        if (
            rows < 1
            or any(len(values) != rows for values in (pre, post, months, days))
            or features.shape != (rows, _BASE_FEATURE_COUNT)
            or not np.all(np.isfinite(features))
            or np.any(anchors <= 0)
            or np.any(np.diff(anchors) <= 0)
            or np.any(anchors % (self.horizon_seconds * 1_000))
            or np.any(post <= pre)
            or not np.array_equal(months, _month_ordinals(anchors))
            or not np.array_equal(days, anchors // _MILLISECONDS_PER_DAY)
        ):
            raise ValueError(label)
        object.__setattr__(self, "anchor_time_ms", anchors)
        object.__setattr__(self, "pre_index", pre)
        object.__setattr__(self, "post_index", post)
        object.__setattr__(self, "month_ordinal", months)
        object.__setattr__(self, "utc_day", days)
        object.__setattr__(self, "base_features", features)
        expected = _examples_sha256(
            symbol=self.symbol,
            horizon_seconds=self.horizon_seconds,
            maximum_snapshot_age_seconds=self.maximum_snapshot_age_seconds,
            maximum_gap_seconds=self.maximum_gap_seconds,
            panel_sha256=self.panel_sha256,
            anchor_time_ms=anchors,
            pre_index=pre,
            post_index=post,
            month_ordinal=months,
            utc_day=days,
            base_features=features,
        )
        if not hmac.compare_digest(self.examples_sha256, expected):
            raise ValueError("depth-stress examples digest does not match its arrays")

    def feature_matrix(
        self,
        pre_states: Sequence[int] | np.ndarray,
        *,
        rows: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Insert registered pre-state codes into the retained causal feature population.

        Args:
            pre_states: Aligned state codes zero, one or two for each complete example.
            rows: Optional ordered row indexes; omission selects the complete population.

        Returns:
            Float32 matrix in registered descriptor/state/clock feature order.

        Raises:
            ValueError: State or row index population is invalid.
        """
        label = "depth-stress pre-state feature is invalid"
        states = _native_nonnegative_integer_population(pre_states, label, maximum=2)
        if states.shape != (len(self.anchor_time_ms),):
            raise ValueError(label)
        if rows is None:
            selected, selected_states = self.base_features, states
        else:
            label = "depth-stress feature row indexes are invalid"
            indexes = np.asarray(
                _native_nonnegative_integer_population(rows, label), dtype=np.int64
            )
            if not len(indexes) or np.any(indexes >= len(states)):
                raise ValueError(label)
            selected, selected_states = self.base_features[indexes], states[indexes]
        return np.column_stack(
            (selected[:, :3], selected_states.astype(np.float32), selected[:, 3:])
        ).astype(np.float32, copy=False)


def _examples_sha256(
    *,
    symbol: str,
    horizon_seconds: int,
    maximum_snapshot_age_seconds: int,
    maximum_gap_seconds: int,
    panel_sha256: str,
    anchor_time_ms: np.ndarray,
    pre_index: np.ndarray,
    post_index: np.ndarray,
    month_ordinal: np.ndarray,
    utc_day: np.ndarray,
    base_features: np.ndarray,
) -> str:
    contract = {
        "schema_version": DEPTH_STRESS_SCREEN_SCHEMA_VERSION,
        "symbol": symbol,
        "horizon_seconds": horizon_seconds,
        "maximum_snapshot_age_seconds": maximum_snapshot_age_seconds,
        "maximum_gap_seconds": maximum_gap_seconds,
        "feature_names": list(DEPTH_STRESS_FEATURE_NAMES),
        "panel_sha256": panel_sha256,
    }
    digest = hashlib.sha256(_canonical_json(contract))
    for name, values in (
        ("anchor_time_ms", anchor_time_ms),
        ("pre_index", pre_index),
        ("post_index", post_index),
        ("month_ordinal", month_ordinal),
        ("utc_day", utc_day),
        ("base_features", base_features),
    ):
        _array_digest(digest, name, values)
    return digest.hexdigest()


@dataclass(frozen=True)
class PairedLossComparison:
    rows: int
    blocks: int
    baseline_mean_loss: float
    challenger_mean_loss: float
    mean_loss_difference: float
    relative_improvement: float
    one_sided_p_value: float
    permutation_draws: int
    seed: int


def _snapshot_segments(
    timestamps: np.ndarray, months: np.ndarray, maximum_gap_seconds: int
) -> tuple[np.ndarray, np.ndarray]:
    """Identify exact chronological source segments without crossing UTC months.

    Args:
        timestamps: Admitted ordered source clocks in milliseconds.
        months: Aligned UTC month ordinals.
        maximum_gap_seconds: Inclusive allowed adjacent snapshot gap.

    Returns:
        Boolean segment starts and aligned integer segment identities.
    """
    breaks = np.concatenate(
        (
            np.asarray([True]),
            (np.diff(timestamps) > maximum_gap_seconds * 1_000)
            | (np.diff(months) != 0),
        )
    )
    return breaks, np.cumsum(breaks, dtype=np.int64) - 1


def _depth_base_features(
    panel: DepthStressPanel,
    anchors: np.ndarray,
    pre: np.ndarray,
    lag_60: np.ndarray,
    lag_300: np.ndarray,
) -> np.ndarray:
    """Build the registered exact causal descriptor and clock feature matrix.

    Args:
        panel: Admitted native source descriptors.
        anchors: Aligned eligible UTC millisecond anchors.
        pre: Latest causal pre-snapshot row indexes.
        lag_60: Aligned causal 60-second reference indexes.
        lag_300: Aligned causal 300-second reference indexes.

    Returns:
        Float32 causal descriptor and UTC-clock feature columns in registered order.

    Raises:
        ValueError: Derived features are not finite in registered storage.
    """
    immediate = pre - 1
    current = panel.descriptors[pre]
    hour_angle = (
        2.0 * np.pi * ((anchors % _MILLISECONDS_PER_DAY) / _MILLISECONDS_PER_DAY)
    )
    utc_day = anchors // _MILLISECONDS_PER_DAY
    day_of_week = (utc_day + 3) % 7
    weekday_angle = 2.0 * np.pi * day_of_week / 7.0
    with np.errstate(over="ignore", invalid="ignore"):
        base_features = np.column_stack(
            (
                current,
                current - panel.descriptors[immediate],
                current - panel.descriptors[lag_60],
                current - panel.descriptors[lag_300],
                np.sin(hour_angle),
                np.cos(hour_angle),
                np.sin(weekday_angle),
                np.cos(weekday_angle),
            )
        ).astype(np.float32)
    _require_finite_values(
        base_features, "depth-stress derived features are non-finite"
    )
    return base_features


def _causal_example_indexes(
    timestamps: np.ndarray,
    months: np.ndarray,
    horizon: int,
    maximum_age: int,
    maximum_gap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select every registered complete chronological causal example.

    Args:
        timestamps: Ordered admitted source UTC millisecond clocks.
        months: Aligned source UTC month ordinals.
        horizon: Registered non-overlapping horizon in seconds.
        maximum_age: Inclusive maximum snapshot age in seconds.
        maximum_gap: Inclusive maximum source segment gap in seconds.

    Returns:
        Complete anchors, pre/post indexes, and 60-/300-second causal references.

    Raises:
        ValueError: The source has no eligible or complete causal examples.
    """
    segment_break, segment_id = _snapshot_segments(timestamps, months, maximum_gap)
    starts = np.flatnonzero(segment_break)
    ends = np.concatenate((starts[1:] - 1, np.asarray([len(timestamps) - 1])))
    horizon_ms = horizon * 1_000
    anchor_parts: list[np.ndarray] = []
    for start, end in zip(starts, ends, strict=True):
        first = ((int(timestamps[start]) + horizon_ms - 1) // horizon_ms) * horizon_ms
        last = int(timestamps[end]) - horizon_ms
        if first <= last:
            anchor_parts.append(np.arange(first, last + 1, horizon_ms, dtype=np.int64))
    if not anchor_parts:
        raise ValueError("depth-stress panel has no eligible anchors")
    anchors = np.concatenate(anchor_parts)
    pre = np.searchsorted(timestamps, anchors, side="right") - 1
    post_target = anchors + horizon_ms
    post = np.searchsorted(timestamps, post_target, side="left")
    lag_60_target = anchors - 60_000
    lag_300_target = anchors - 300_000
    lag_60 = np.searchsorted(timestamps, lag_60_target, side="right") - 1
    lag_300 = np.searchsorted(timestamps, lag_300_target, side="right") - 1
    immediate = pre - 1
    in_bounds = (pre >= 1) & (post < len(timestamps)) & (lag_60 >= 0) & (lag_300 >= 0)
    anchors = anchors[in_bounds]
    pre = pre[in_bounds]
    post = post[in_bounds]
    post_target = post_target[in_bounds]
    lag_60_target = lag_60_target[in_bounds]
    lag_300_target = lag_300_target[in_bounds]
    lag_60 = lag_60[in_bounds]
    lag_300 = lag_300[in_bounds]
    immediate = immediate[in_bounds]
    maximum_age_ms = maximum_age * 1_000
    valid = (
        (anchors - timestamps[pre] <= maximum_age_ms)
        & (post_target <= timestamps[post])
        & (timestamps[post] - post_target <= maximum_age_ms)
        & (lag_60_target - timestamps[lag_60] <= maximum_age_ms)
        & (lag_300_target - timestamps[lag_300] <= maximum_age_ms)
        & (segment_id[pre] == segment_id[post])
        & (segment_id[pre] == segment_id[immediate])
        & (segment_id[pre] == segment_id[lag_60])
        & (segment_id[pre] == segment_id[lag_300])
    )
    anchors = anchors[valid]
    pre = pre[valid]
    post = post[valid]
    lag_60 = lag_60[valid]
    lag_300 = lag_300[valid]
    if not len(anchors):
        raise ValueError("depth-stress panel has no complete causal examples")
    return anchors, pre, post, lag_60, lag_300


def _verify_example_panel_clocks(
    panel: DepthStressPanel, examples: DepthStressExamples, panel_months: np.ndarray
) -> None:
    """Verify the complete source-selected example population and causal features.

    Args:
        panel: Admitted source-bound snapshot panel.
        examples: Retained example population already bound to that panel digest.
        panel_months: Aligned admitted source UTC month ordinals.

    Raises:
        ValueError: A retained anchor, source index, snapshot age or segment differs.
    """
    label = "depth-stress example source clocks differ"
    try:
        anchors, pre, post, lag_60, lag_300 = _causal_example_indexes(
            panel.timestamp_ms,
            panel_months,
            examples.horizon_seconds,
            examples.maximum_snapshot_age_seconds,
            examples.maximum_gap_seconds,
        )
    except ValueError as exc:
        raise ValueError(label) from exc
    if (
        not np.array_equal(anchors, examples.anchor_time_ms)
        or not np.array_equal(pre, examples.pre_index)
        or not np.array_equal(post, examples.post_index)
    ):
        raise ValueError(label)
    for start in range(0, len(anchors), 65_536):
        selected = slice(start, start + 65_536)
        expected = _depth_base_features(
            panel, anchors[selected], pre[selected], lag_60[selected], lag_300[selected]
        )
        if not np.array_equal(
            expected.astype("<f4", copy=False).view("<u4"),
            examples.base_features[selected].view("<u4"),
        ):
            raise ValueError("depth-stress example causal features differ")


def build_depth_stress_examples(
    panel: DepthStressPanel,
    *,
    horizon_seconds: int,
    maximum_snapshot_age_seconds: int = 45,
    maximum_gap_seconds: int = 90,
) -> DepthStressExamples:
    """Build non-overlapping causal examples without crossing month or data gaps.

    Args:
        panel: Source-bound immutable depth snapshot panel.
        horizon_seconds: Registered observation horizon in seconds, 60 or 300.
        maximum_snapshot_age_seconds: Inclusive tolerated snapshot age in seconds.
        maximum_gap_seconds: Largest contiguous source gap in seconds.

    Returns:
        Immutable aligned anchor/pre/post indexes, UTC identifiers, causal
        descriptors and exact source-bound example fingerprint.

    Raises:
        ValueError: Timing contract or complete causal example population is invalid.
    """

    _admit_depth_stress_timing(
        horizon_seconds, maximum_snapshot_age_seconds, maximum_gap_seconds
    )
    if not isinstance(panel, DepthStressPanel):
        raise ValueError("depth-stress examples require a registered panel")
    horizon, maximum_age, maximum_gap = (
        horizon_seconds,
        maximum_snapshot_age_seconds,
        maximum_gap_seconds,
    )
    timestamps = panel.timestamp_ms
    months = panel.month_ordinals
    anchors, pre, post, lag_60, lag_300 = _causal_example_indexes(
        timestamps, months, horizon, maximum_age, maximum_gap
    )
    base_features = _depth_base_features(panel, anchors, pre, lag_60, lag_300)
    utc_day = anchors // _MILLISECONDS_PER_DAY
    anchor_months = _month_ordinals(anchors)
    panel_sha256 = panel.panel_sha256
    examples_sha256 = _examples_sha256(
        symbol=panel.symbol,
        horizon_seconds=horizon,
        maximum_snapshot_age_seconds=maximum_age,
        maximum_gap_seconds=maximum_gap,
        panel_sha256=panel_sha256,
        anchor_time_ms=anchors,
        pre_index=pre,
        post_index=post,
        month_ordinal=anchor_months,
        utc_day=utc_day,
        base_features=base_features,
    )
    return DepthStressExamples(
        symbol=panel.symbol,
        horizon_seconds=horizon,
        maximum_snapshot_age_seconds=maximum_age,
        maximum_gap_seconds=maximum_gap,
        anchor_time_ms=anchors,
        pre_index=pre,
        post_index=post,
        month_ordinal=anchor_months,
        utc_day=utc_day,
        base_features=base_features,
        panel_sha256=panel_sha256,
        examples_sha256=examples_sha256,
    )


def paired_blocked_permutation_test(
    baseline_loss: Sequence[float] | np.ndarray,
    challenger_loss: Sequence[float] | np.ndarray,
    block_ids: Sequence[int] | np.ndarray,
    *,
    draws: int = 10_000,
    seed: int = 20260717,
) -> PairedLossComparison:
    """Compare paired losses using the frozen UTC-day sign-permutation test.

    Args:
        baseline_loss: Finite nonnegative rowwise baseline losses.
        challenger_loss: Aligned finite nonnegative challenger losses.
        block_ids: Aligned native nonnegative UTC-day block identifiers.
        draws: Native integer permutation count from 100 through 1000000.
        seed: Native nonnegative deterministic random seed.

    Returns:
        Exact population counts, pooled losses, relative improvement and
        one-sided blocked permutation p-value.

    Raises:
        ValueError: Populations, controls or derived arithmetic are invalid.
    """
    label = "paired blocked loss evidence is invalid"
    baseline = _exact_float64_population(baseline_loss, label)
    challenger = _exact_float64_population(challenger_loss, label)
    blocks = np.asarray(
        _native_nonnegative_integer_population(block_ids, label), dtype=np.int64
    )
    if (
        baseline.shape != challenger.shape
        or baseline.shape != blocks.shape
        or len(baseline) < 30
        or np.any(baseline < 0.0)
        or np.any(challenger < 0.0)
        or type(draws) is not int
        or not 100 <= draws <= 1_000_000
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError(label)
    draw_count = draws
    with np.errstate(over="ignore", invalid="ignore"):
        baseline_mean = float(np.mean(baseline))
        challenger_mean = float(np.mean(challenger))
    if not all(math.isfinite(value) for value in (baseline_mean, challenger_mean)):
        raise ValueError("paired blocked loss means are non-finite")
    if not baseline_mean > 0.0:
        raise ValueError("baseline mean loss must be positive")
    relative = (baseline_mean - challenger_mean) / baseline_mean
    if not math.isfinite(relative):
        raise ValueError("paired blocked relative improvement is non-finite")
    unique_blocks, inverse = np.unique(blocks, return_inverse=True)
    if len(unique_blocks) < 10:
        raise ValueError("paired blocked test requires at least ten blocks")
    difference = challenger - baseline
    with np.errstate(over="ignore", invalid="ignore"):
        block_sums = np.bincount(
            inverse, weights=difference, minlength=len(unique_blocks)
        )
        observed = float(np.sum(block_sums) / len(difference))
    _require_finite_values(block_sums, "paired blocked loss sums are non-finite")
    if not math.isfinite(observed):
        raise ValueError("paired blocked observed loss difference is non-finite")
    rng = np.random.default_rng(seed)
    lower_or_equal = 0
    completed = 0
    while completed < draw_count:
        batch = min(512, draw_count - completed)
        signs = rng.integers(0, 2, size=(batch, len(block_sums)), dtype=np.int8)
        signs = signs.astype(np.float64) * 2.0 - 1.0
        with np.errstate(over="ignore", invalid="ignore"):
            permuted = signs @ block_sums / len(difference)
        _require_finite_values(
            permuted, "paired blocked permutation values are non-finite"
        )
        lower_or_equal += int(np.count_nonzero(permuted <= observed))
        completed += batch
    return PairedLossComparison(
        rows=len(difference),
        blocks=len(unique_blocks),
        baseline_mean_loss=baseline_mean,
        challenger_mean_loss=challenger_mean,
        mean_loss_difference=challenger_mean - baseline_mean,
        relative_improvement=relative,
        one_sided_p_value=(lower_or_equal + 1.0) / (draw_count + 1.0),
        permutation_draws=draw_count,
        seed=seed,
    )


def benjamini_hochberg_q_values(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Adjust a native p-value population using Benjamini-Hochberg.

    Args:
        p_values: Nonempty native p-value vector or scalar sequence in [0, 1].

    Returns:
        Float64 adjusted q-values in the original population order.

    Raises:
        ValueError: The native finite probability population is invalid.
    """
    values = _exact_float64_population(p_values, "p-values are invalid")
    if not len(values) or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("p-values are invalid")
    order = np.argsort(values, kind="stable")
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1, dtype=np.float64)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.clip(adjusted, 0.0, 1.0)
    return output


__all__ = [
    "DEPTH_STRESS_FEATURE_NAMES",
    "DEPTH_STRESS_HORIZONS_SECONDS",
    "DEPTH_STRESS_SCREEN_SCHEMA_VERSION",
    "DepthStressExamples",
    "DepthStressPanel",
    "PairedLossComparison",
    "benjamini_hochberg_q_values",
    "build_depth_stress_examples",
    "paired_blocked_permutation_test",
    "utc_month_label",
]
