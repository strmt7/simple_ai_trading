from __future__ import annotations

import numpy as np
import pytest

from simple_ai_trading.microstructure_action_features import (
    ACTION_CANONICALIZATION_SHA256,
    ACTION_CONDITIONAL_FEATURE_NAMES,
    ACTION_FEATURE_SCHEMA_VERSION,
    build_action_conditional_features,
    mirror_microstructure_direction,
)
from simple_ai_trading.microstructure_features import MICROSTRUCTURE_FEATURE_NAMES


def test_action_features_are_event_major_symmetric_and_depth_aware() -> None:
    source = np.arange(
        2 * len(MICROSTRUCTURE_FEATURE_NAMES), dtype=np.float32
    ).reshape(2, -1)
    batch = build_action_conditional_features(source)

    assert batch.schema_version == ACTION_FEATURE_SCHEMA_VERSION
    assert batch.canonicalization_sha256 == ACTION_CANONICALIZATION_SHA256
    assert len(batch.canonicalization_sha256) == 64
    assert batch.event_rows == 2
    assert batch.features.shape == (4, len(MICROSTRUCTURE_FEATURE_NAMES))
    assert batch.feature_names == ACTION_CONDITIONAL_FEATURE_NAMES
    assert batch.action_side.tolist() == [1, -1, 1, -1]

    return_index = MICROSTRUCTURE_FEATURE_NAMES.index("return_60s_bps")
    bid_index = MICROSTRUCTURE_FEATURE_NAMES.index("log_bid_l1_depth_quote")
    ask_index = MICROSTRUCTURE_FEATURE_NAMES.index("log_ask_l1_depth_quote")
    spread_index = MICROSTRUCTURE_FEATURE_NAMES.index("spread_bps")
    assert batch.features[0, return_index] == source[0, return_index]
    assert batch.features[1, return_index] == -source[0, return_index]
    assert batch.features[0, bid_index] == source[0, bid_index]
    assert batch.features[0, ask_index] == source[0, ask_index]
    assert batch.features[1, bid_index] == source[0, ask_index]
    assert batch.features[1, ask_index] == source[0, bid_index]
    assert batch.features[1, spread_index] == source[0, spread_index]


def test_action_feature_directional_mirror_is_exactly_equivariant() -> None:
    rng = np.random.default_rng(32)
    source = rng.normal(size=(17, len(MICROSTRUCTURE_FEATURE_NAMES))).astype(
        np.float32
    )
    original = build_action_conditional_features(source)
    mirrored = build_action_conditional_features(
        mirror_microstructure_direction(source)
    )

    np.testing.assert_array_equal(original.features[0::2], mirrored.features[1::2])
    np.testing.assert_array_equal(original.features[1::2], mirrored.features[0::2])


def test_action_features_fail_closed_on_contract_or_numeric_drift() -> None:
    source = np.ones((2, len(MICROSTRUCTURE_FEATURE_NAMES)), dtype=np.float32)
    with pytest.raises(ValueError, match="source contract"):
        build_action_conditional_features(source[:, :-1], MICROSTRUCTURE_FEATURE_NAMES[:-1])
    source[0, 0] = np.nan
    with pytest.raises(ValueError, match="source matrix"):
        build_action_conditional_features(source)


@pytest.mark.parametrize(
    "kind", ["bool", "str", "object", "list", "overflow", "masked", "empty", "vector"]
)
def test_action_feature_transforms_require_actual_finite_representable_source_matrix(
    kind,
):
    source = np.ones((2, len(MICROSTRUCTURE_FEATURE_NAMES)))
    malformed = {
        "bool": source.astype(bool),
        "str": source.astype(str),
        "object": source.astype(object),
        "list": source.tolist(),
        "overflow": np.full_like(source, 1e100),
        "masked": np.ma.array(source, mask=np.ones_like(source, dtype=bool)),
        "empty": source[:0],
        "vector": source[0],
    }[kind]
    for transform in (
        build_action_conditional_features,
        mirror_microstructure_direction,
    ):
        with pytest.raises(ValueError, match="source matrix"):
            transform(malformed)


def test_action_feature_transforms_require_actual_ordered_feature_names():
    class _Name:
        def __init__(self, value):
            self.value = value

        def __str__(self):
            return self.value

    source = np.ones((2, len(MICROSTRUCTURE_FEATURE_NAMES)))
    invalid = (
        tuple(_Name(name) for name in MICROSTRUCTURE_FEATURE_NAMES),
        set(MICROSTRUCTURE_FEATURE_NAMES),
        np.array(MICROSTRUCTURE_FEATURE_NAMES).reshape(1, -1),
    )
    for transform in (
        build_action_conditional_features,
        mirror_microstructure_direction,
    ):
        for names in invalid:
            with pytest.raises(ValueError, match="source contract"):
                transform(source, names)


def test_action_canonicalization_preserves_valid_numeric_widths_and_source():
    source = np.arange(3 * len(MICROSTRUCTURE_FEATURE_NAMES), dtype=np.uint16).reshape(
        3, -1
    )
    original = source.copy()
    batch = build_action_conditional_features(
        source, list(MICROSTRUCTURE_FEATURE_NAMES)
    )
    baseline = build_action_conditional_features(source.astype(np.float32))
    np.testing.assert_array_equal(batch.features, baseline.features)
    np.testing.assert_array_equal(batch.action_side, baseline.action_side)
    np.testing.assert_array_equal(
        mirror_microstructure_direction(source, np.array(MICROSTRUCTURE_FEATURE_NAMES)),
        baseline.features[1::2],
    )
    np.testing.assert_array_equal(source, original)


def test_action_signed_column_registry_is_complete_and_immutable():
    from simple_ai_trading.microstructure_action_features import (
        _registered_signed_indexes,
    )

    indexes = _registered_signed_indexes(MICROSTRUCTURE_FEATURE_NAMES)
    assert indexes.size > 0 and not indexes.flags.writeable
    with pytest.raises(RuntimeError, match="signed contract"):
        _registered_signed_indexes(())


def test_action_feature_broadcast_preserves_exact_signed_zero_and_subnormal_bytes():
    from simple_ai_trading.microstructure_action_features import _SIGNED_FEATURES

    source = np.resize(
        np.array(
            [
                0.0,
                -0.0,
                np.nextafter(np.float32(0), np.float32(1)),
                np.float32(-1e-37),
                1.0,
                -1.0,
            ],
            dtype=np.float32,
        ),
        (8, len(MICROSTRUCTURE_FEATURE_NAMES)),
    )
    signed = [
        i
        for i, name in enumerate(MICROSTRUCTURE_FEATURE_NAMES)
        if name in _SIGNED_FEATURES
    ]
    bid = MICROSTRUCTURE_FEATURE_NAMES.index("log_bid_l1_depth_quote")
    ask = MICROSTRUCTURE_FEATURE_NAMES.index("log_ask_l1_depth_quote")
    expected = source.copy()
    expected[:, signed] *= -1.0
    expected[:, bid] = source[:, ask]
    expected[:, ask] = source[:, bid]
    mirror = mirror_microstructure_direction(source)
    paired = build_action_conditional_features(source)
    assert mirror.tobytes() == expected.tobytes() == paired.features[1::2].tobytes()
    assert paired.features[0::2].tobytes() == source.tobytes()
