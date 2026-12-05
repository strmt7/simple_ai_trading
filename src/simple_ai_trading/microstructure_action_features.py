"""Direction-canonical long/short action features for shared models."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Sequence

import numpy as np

from .microstructure_features import MICROSTRUCTURE_FEATURE_NAMES


ACTION_FEATURE_SCHEMA_VERSION = "direction-canonical-action-features-v1"
_SIGNED_FEATURES = frozenset(
    {
        "return_1s_bps",
        "return_5s_bps",
        "return_15s_bps",
        "return_30s_bps",
        "return_60s_bps",
        "return_120s_bps",
        "return_300s_bps",
        "return_900s_bps",
        "l1_imbalance",
        "close_l1_imbalance",
        "imbalance_10s_mean",
        "imbalance_60s_mean",
        "imbalance_300s_mean",
        "microprice_offset_bps",
        "normalized_ofi",
        "ofi_10s_mean",
        "ofi_60s_mean",
        "ofi_300s_mean",
        "ofi_delta_5s",
        "ofi_delta_15s",
        "ofi_delta_30s",
        "ofi_delta_60s",
        "trade_imbalance",
        "trade_imbalance_10s_mean",
        "trade_imbalance_60s_mean",
        "trade_imbalance_300s_mean",
        "trade_imbalance_delta_5s",
        "trade_imbalance_delta_15s",
        "trade_imbalance_delta_30s",
        "trade_imbalance_delta_60s",
        "signed_flow_10s",
        "signed_flow_60s",
        "signed_flow_300s",
        "trade_close_vs_mid_bps",
        "l1_imbalance_delta_5s",
        "l1_imbalance_delta_15s",
        "l1_imbalance_delta_30s",
        "l1_imbalance_delta_60s",
        "microprice_delta_5s_bps",
        "microprice_delta_15s_bps",
        "microprice_delta_30s_bps",
        "microprice_delta_60s_bps",
        "return_60s_vol_units",
        "return_300s_vol_units",
        "return_900s_vol_units",
        "intrasecond_close_location",
        "return_1800s_bps",
        "return_3600s_bps",
        "return_1800s_vol_units",
        "return_3600s_vol_units",
        "signed_pressure_to_opposing_depth_10s",
        "signed_pressure_to_opposing_depth_60s",
        "signed_pressure_to_opposing_depth_300s",
    }
)
_BID_DEPTH_FEATURE = "log_bid_l1_depth_quote"
_ASK_DEPTH_FEATURE = "log_ask_l1_depth_quote"
_SUPPORTING_DEPTH_FEATURE = "log_supporting_l1_depth_quote"
_OPPOSING_DEPTH_FEATURE = "log_opposing_l1_depth_quote"


def _registered_signed_indexes(names: Sequence[str]) -> np.ndarray:
    if not _SIGNED_FEATURES < set(names):
        raise RuntimeError("action feature signed contract is incomplete")
    indexes = np.asarray(
        [index for index, name in enumerate(names) if name in _SIGNED_FEATURES],
        dtype=np.int64,
    )
    indexes.flags.writeable = False
    return indexes


_SIGNED_INDEXES = _registered_signed_indexes(MICROSTRUCTURE_FEATURE_NAMES)
_DIRECTION_MULTIPLIERS = np.ones(len(MICROSTRUCTURE_FEATURE_NAMES), dtype=np.float32)
_DIRECTION_MULTIPLIERS[_SIGNED_INDEXES] = -1.0
_DIRECTION_MULTIPLIERS.flags.writeable = False
_BID_INDEX = MICROSTRUCTURE_FEATURE_NAMES.index(_BID_DEPTH_FEATURE)
_ASK_INDEX = MICROSTRUCTURE_FEATURE_NAMES.index(_ASK_DEPTH_FEATURE)


def _canonical_feature_names() -> tuple[str, ...]:
    output: list[str] = []
    for name in MICROSTRUCTURE_FEATURE_NAMES:
        if name in _SIGNED_FEATURES:
            output.append(f"action_aligned_{name}")
        elif name == _BID_DEPTH_FEATURE:
            output.append(_SUPPORTING_DEPTH_FEATURE)
        elif name == _ASK_DEPTH_FEATURE:
            output.append(_OPPOSING_DEPTH_FEATURE)
        else:
            output.append(name)
    return tuple(output)


ACTION_CONDITIONAL_FEATURE_NAMES = _canonical_feature_names()


def _canonicalization_sha256() -> str:
    payload = {
        "schema_version": ACTION_FEATURE_SCHEMA_VERSION,
        "source_feature_names": MICROSTRUCTURE_FEATURE_NAMES,
        "action_feature_names": ACTION_CONDITIONAL_FEATURE_NAMES,
        "signed_features": sorted(_SIGNED_FEATURES),
        "depth_mapping": {
            "long": {
                "supporting": _BID_DEPTH_FEATURE,
                "opposing": _ASK_DEPTH_FEATURE,
            },
            "short": {
                "supporting": _ASK_DEPTH_FEATURE,
                "opposing": _BID_DEPTH_FEATURE,
            },
        },
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


ACTION_CANONICALIZATION_SHA256 = _canonicalization_sha256()


@dataclass(frozen=True)
class ActionConditionalFeatureBatch:
    """Paired event-major action rows: long then short for every event."""

    schema_version: str
    canonicalization_sha256: str
    feature_names: tuple[str, ...]
    action_side: np.ndarray
    features: np.ndarray

    @property
    def event_rows(self) -> int:
        """Count original events represented by paired rows.

        Returns:
            Number of original source events, each containing two side rows.
        """
        return len(self.action_side) // 2


def _validate_source_features(
    features: np.ndarray,
    feature_names: Sequence[str],
) -> np.ndarray:
    if feature_names is not MICROSTRUCTURE_FEATURE_NAMES and (
        isinstance(feature_names, (str, bytes))
        or not isinstance(feature_names, (Sequence, np.ndarray))
        or isinstance(feature_names, np.ndarray)
        and feature_names.ndim != 1
        or any(not isinstance(name, str) for name in feature_names)
        or tuple(feature_names) != MICROSTRUCTURE_FEATURE_NAMES
    ):
        raise ValueError("action feature source contract is unsupported")
    if (
        not isinstance(features, np.ndarray)
        or features.ndim != 2
        or features.shape[0] <= 0
        or features.shape[1] != len(MICROSTRUCTURE_FEATURE_NAMES)
        or features.dtype.kind not in "fiu"
        or np.ma.isMaskedArray(features)
        and np.any(np.ma.getmaskarray(features))
    ):
        raise ValueError("action feature source matrix is invalid")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        values = np.asarray(features, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("action feature source matrix is invalid")
    return values


def _mirror_feature_columns(values: np.ndarray, output: np.ndarray) -> None:
    output *= _DIRECTION_MULTIPLIERS
    output[:, _BID_INDEX] = values[:, _ASK_INDEX]
    output[:, _ASK_INDEX] = values[:, _BID_INDEX]


def build_action_conditional_features(
    features: np.ndarray,
    feature_names: Sequence[str] = MICROSTRUCTURE_FEATURE_NAMES,
) -> ActionConditionalFeatureBatch:
    """Map each event to parameter-shared long and short action rows.

    Args:
        features: Finite source feature matrix in the registered column order.
        feature_names: Exact canonical source feature identities.

    Returns:
        Event-major long and short feature rows, sides and canonicalization identity.

    Raises:
        ValueError: Source feature identity or numerical matrix is invalid.
    """

    values = _validate_source_features(features, feature_names)
    rows, columns = values.shape
    paired = np.empty((rows * 2, columns), dtype=np.float32)
    paired[0::2] = values
    paired[1::2] = values
    _mirror_feature_columns(values, paired[1::2])
    action_side = np.tile(np.asarray([1, -1], dtype=np.int8), rows)
    return ActionConditionalFeatureBatch(
        schema_version=ACTION_FEATURE_SCHEMA_VERSION,
        canonicalization_sha256=ACTION_CANONICALIZATION_SHA256,
        feature_names=ACTION_CONDITIONAL_FEATURE_NAMES,
        action_side=action_side,
        features=paired,
    )


def mirror_microstructure_direction(
    features: np.ndarray,
    feature_names: Sequence[str] = MICROSTRUCTURE_FEATURE_NAMES,
) -> np.ndarray:
    """Construct the exact directional mirror used by equivariance tests.

    Args:
        features: Finite source feature matrix in the registered column order.
        feature_names: Exact canonical source feature identities.

    Returns:
        Independent mirrored float32 matrix with signed features inverted
        and bid and ask depth columns exchanged.

    Raises:
        ValueError: Source feature identity or numerical matrix is invalid.
    """

    values = _validate_source_features(features, feature_names)
    mirrored = np.array(values, dtype=np.float32, copy=True)
    _mirror_feature_columns(values, mirrored)
    return mirrored


__all__ = [
    "ACTION_CANONICALIZATION_SHA256",
    "ACTION_CONDITIONAL_FEATURE_NAMES",
    "ACTION_FEATURE_SCHEMA_VERSION",
    "ActionConditionalFeatureBatch",
    "build_action_conditional_features",
    "mirror_microstructure_direction",
]
