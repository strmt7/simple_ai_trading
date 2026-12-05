"""Exact research-only shared action prediction and ensemble contracts."""

from dataclasses import replace

import numpy as np
import pytest

from simple_ai_trading.microstructure_shared_action_lightgbm import (
    SharedActionPredictionBatch,
    ensemble_shared_action_predictions,
)


def _member():
    return SharedActionPredictionBatch(
        endpoint_indexes=np.array([1, 2, 3], dtype=np.int64),
        long_mean_bps=np.array([1.0, -1.0, 0.0]),
        short_mean_bps=np.array([-1.0, 1.0, 0.0]),
        long_profitable_probability=np.array([0.6, 0.4, 0.5]),
        short_profitable_probability=np.array([0.4, 0.6, 0.5]),
        long_lower_bps=np.full(3, -2.0),
        short_lower_bps=np.full(3, -2.0),
        long_upper_bps=np.full(3, 2.0),
        short_upper_bps=np.full(3, 2.0),
        signed_advantage_bps=np.array([1.0, 1.0, 0.0]),
        action_preference_side=np.array([1, -1, 0], dtype=np.int8),
        advantage_preference_side=np.array([1, 1, 0], dtype=np.int8),
        side_consensus=np.array([True, False, False]),
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("endpoint_indexes", np.array([1.0, 2.0, 3.0])),
        ("endpoint_indexes", np.array([0, 1, 2**63], dtype=np.uint64)),
        ("endpoint_indexes", np.array([-1, 1, 2])),
        ("endpoint_indexes", np.array([1, 1, 2])),
        ("endpoint_indexes", np.array([], dtype=np.int64)),
        ("long_mean_bps", np.ones(3, dtype=bool)),
        ("long_mean_bps", np.ones(3, dtype=object)),
        ("long_mean_bps", np.array(["1", "2", "3"])),
        ("long_mean_bps", np.ones(2)),
        ("long_mean_bps", np.full(3, np.inf)),
        ("long_profitable_probability", np.full(3, 1.1)),
        ("short_profitable_probability", np.full(3, -0.1)),
        ("long_lower_bps", np.full(3, 3.0)),
        ("short_upper_bps", np.full(3, -3.0)),
        ("action_preference_side", np.array([1.0, -1.0, 0.0])),
        ("action_preference_side", np.array([1, 257, 0])),
        ("action_preference_side", np.array([1, 1, 0])),
        ("advantage_preference_side", np.array([1, -1, 0])),
        ("side_consensus", np.array([True, True, False])),
        ("side_consensus", np.array([1, 0, 0])),
        ("side_consensus", [True, False, False]),
    ],
)
def test_shared_prediction_requires_exact_numerical_and_consensus_evidence(
    field, value
):
    with pytest.raises(ValueError, match="shared-action prediction batch"):
        replace(_member(), **{field: value})


def test_shared_prediction_preserves_exact_preference_for_extreme_finite_values():
    member = _member()
    with np.errstate(all="raise"):
        changed = replace(
            member,
            long_mean_bps=np.array([1e308, -1e308, 0]),
            short_mean_bps=np.array([-1e308, 1e308, 0]),
            endpoint_indexes=member.endpoint_indexes.astype(np.uint16),
        )
    np.testing.assert_array_equal(changed.action_preference_side, [1, -1, 0])
    assert changed.rows == 3


def test_shared_ensemble_requalifies_mutable_member_arrays_and_endpoint_identity():
    first = _member()
    second = _member()
    output = ensemble_shared_action_predictions((first, second))
    np.testing.assert_array_equal(output.side_consensus_member_ratio, [1.0, 0.0, 0.0])
    assert output.member_count == 2 and output.trading_authority is False
    second.side_consensus[1] = True
    with pytest.raises(ValueError, match="shared-action prediction batch"):
        ensemble_shared_action_predictions((first, second))
    with pytest.raises(ValueError, match="endpoint identities differ"):
        ensemble_shared_action_predictions(
            (first, replace(_member(), endpoint_indexes=np.array([2, 3, 4])))
        )
