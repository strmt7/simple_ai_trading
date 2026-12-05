"""Exact research-only action prediction and ensemble contracts."""

from dataclasses import replace

import numpy as np
import pytest

from simple_ai_trading.microstructure_action_policy import ActionPolicySpec
from simple_ai_trading.microstructure_direction_screen import DirectionScreenPrediction
from simple_ai_trading.microstructure_outcome_lightgbm import (
    _validate_indexes,
    _validate_weights,
)
from simple_ai_trading.microstructure_selective_action_lightgbm import (
    SelectiveActionPredictionBatch,
    ensemble_selective_action_predictions,
)
from simple_ai_trading.microstructure_selective_action_policy import (
    SelectiveActionPolicySpec,
    derive_selective_action_scores,
)
from simple_ai_trading.microstructure_three_action_lightgbm import (
    ThreeActionPredictionBatch,
    as_selective_action_ensemble,
    ensemble_three_action_predictions,
)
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


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("member_count", 2.0),
        ("member_count", True),
        ("member_count", 3),
        ("trading_authority", 0),
        ("execution_claim", None),
        ("profitability_claim", ""),
        ("signed_advantage_mean_bps", np.ones(3, dtype=bool)),
        ("signed_advantage_mean_bps", np.ones(2)),
        ("signed_advantage_epistemic_std_bps", np.full(3, -1.0)),
        ("advantage_long_member_ratio", np.array([1.0, 1.1, 0.0])),
        ("advantage_short_member_ratio", np.ones(3)),
        ("side_consensus_member_ratio", np.ones(3)),
        ("side_consensus_member_ratio", np.full(3, np.nan)),
    ],
)
def test_shared_ensemble_requires_exact_authority_counts_and_agreement(field, value):
    batch = ensemble_shared_action_predictions((_member(), _member()))
    with pytest.raises(ValueError, match="shared-action ensemble batch"):
        replace(batch, **{field: value})


def test_shared_ensemble_requires_qualified_nested_authority_and_endpoint_identity():
    batch = ensemble_shared_action_predictions((_member(), _member()))
    for changed in (
        replace(batch.action_values, trading_authority=0),
        replace(
            batch.action_values, endpoint_indexes=batch.endpoint_indexes.astype(float)
        ),
        replace(batch.action_values, member_count=2.0),
        None,
    ):
        with pytest.raises(ValueError, match="shared-action ensemble batch"):
            replace(batch, action_values=changed)


def test_shared_policy_requalifies_mutable_ensemble_and_rejects_derived_overflow():
    from simple_ai_trading.microstructure_action_policy import ActionPolicySpec
    from simple_ai_trading.microstructure_shared_action_policy import (
        derive_shared_action_scores,
    )

    batch = ensemble_shared_action_predictions((_member(), _member()))
    spec = ActionPolicySpec("regular", 2.0, 0.5, 0.5, 1e308, -3.0)
    scores = derive_shared_action_scores(batch, spec)
    assert scores.side.tolist() == [1, 0, 0]
    batch.side_consensus_member_ratio[1] = 1.0
    # This ratio is allowed because the advantage preference is nonzero.
    # A zero-advantage endpoint cannot have consensus.
    batch.side_consensus_member_ratio[2] = 1.0
    with pytest.raises(ValueError, match="shared-action ensemble batch"):
        derive_shared_action_scores(batch, spec)
    valid = ensemble_shared_action_predictions((_member(), _member()))
    extreme = replace(valid, signed_advantage_epistemic_std_bps=np.full(3, 1e308))
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="advantage strength"):
            derive_shared_action_scores(extreme, spec)


def test_antisymmetric_advantage_preserves_ordinary_and_extreme_finite_values():
    from simple_ai_trading.microstructure_shared_action_lightgbm import (
        _antisymmetric_advantage,
    )

    forward = np.array([2.0, -3.0, 0.0, 1e308, -1e308])
    mirrored = np.array([1.0, 2.0, -0.0, -1e308, 1e308])
    with np.errstate(all="raise"):
        actual = _antisymmetric_advantage(forward, mirrored, 5)
        opposite = _antisymmetric_advantage(mirrored, forward, 5)
    np.testing.assert_array_equal(actual, np.array([0.5, -2.5, 0.0, 1e308, -1e308]))
    np.testing.assert_array_equal(actual, -opposite)


@pytest.mark.parametrize(
    "values", [np.array([True]), np.array([np.nan]), np.array([1, 2]), np.array(["1"])]
)
def test_antisymmetric_advantage_requires_aligned_finite_real_predictions(values):
    from simple_ai_trading.microstructure_shared_action_lightgbm import (
        _antisymmetric_advantage,
    )

    with pytest.raises(ValueError, match="signed advantage"):
        _antisymmetric_advantage(values, np.ones(1), 1)
    with pytest.raises(ValueError, match="signed advantage"):
        _antisymmetric_advantage(np.ones(1), values, 1)


def test_shared_ensemble_advantage_reductions_remain_representable_for_extreme_members():
    first = replace(
        _member(),
        signed_advantage_bps=np.array([1e308, 1e308, 1e-300]),
        advantage_preference_side=np.array([1, 1, 1]),
        side_consensus=np.array([True, False, False]),
    )
    second = replace(
        _member(),
        signed_advantage_bps=np.array([1e308, -1e308, -1e-300]),
        advantage_preference_side=np.array([1, -1, -1]),
        side_consensus=np.array([True, True, False]),
    )
    with np.errstate(all="raise"):
        result = ensemble_shared_action_predictions((first, second))
    np.testing.assert_array_equal(result.signed_advantage_mean_bps, [1e308, 0.0, 0.0])
    np.testing.assert_array_equal(
        result.signed_advantage_epistemic_std_bps, [0.0, 1e308, 1e-300]
    )
    assert result.trading_authority is False


def test_shared_ensemble_requires_ordered_actual_prediction_members():
    member = _member()
    for invalid in (None, "xx", iter((member, member)), [member, object()]):
        with pytest.raises(ValueError, match="ensemble member"):
            ensemble_shared_action_predictions(invalid)


def test_shared_prediction_rejects_masked_clock_and_numerical_values():
    member = _member()
    for field in ("endpoint_indexes", "long_mean_bps", "signed_advantage_bps"):
        value = getattr(member, field)
        masked = np.ma.array(value, mask=[False, True, False])
        with pytest.raises(ValueError, match="shared-action prediction"):
            replace(member, **{field: masked})
    unmasked = replace(
        member,
        endpoint_indexes=np.ma.array(member.endpoint_indexes, mask=False),
        long_mean_bps=np.ma.array(member.long_mean_bps, mask=False),
    )
    output = ensemble_shared_action_predictions((member, unmasked))
    np.testing.assert_array_equal(output.endpoint_indexes, member.endpoint_indexes)
    assert type(output.endpoint_indexes) is np.ndarray


def test_action_side_and_consensus_evidence_cannot_hide_masked_cells():
    from simple_ai_trading.microstructure_architecture import (
        GrossActionScoreBatch,
        _gross_score_arrays,
    )

    member = _member()
    for field in (
        "action_preference_side",
        "advantage_preference_side",
        "side_consensus",
    ):
        value = getattr(member, field)
        with pytest.raises(ValueError, match="shared-action prediction"):
            replace(member, **{field: np.ma.array(value, mask=[False, True, False])})
    score = GrossActionScoreBatch(
        np.array([1, 2, 3]),
        np.array([1, -1, 0]),
        np.array([1.0, 1.0, 0.0]),
        "mean",
        "basis_points",
    )
    with pytest.raises(ValueError, match="gross test"):
        _gross_score_arrays(
            replace(score, side=np.ma.array(score.side, mask=[False, True, False])),
            "gross test",
        )
    actual = _gross_score_arrays(
        replace(score, side=np.ma.array(score.side, mask=False)), "gross test"
    )
    np.testing.assert_array_equal(actual[1], score.side)
    assert type(actual[1]) is np.ndarray


def _direction_member():
    long_probability = np.array([0.7, 0.2, 0.5])
    short_probability = np.array([0.3, 0.8, 0.5])
    return DirectionScreenPrediction(
        endpoint_indexes=np.array([1, 3, 7]),
        long_superiority_probability=long_probability,
        short_superiority_probability=short_probability,
        conditional_long_probability=long_probability
        / (long_probability + short_probability),
        direction_score=long_probability - short_probability,
        selected_side=np.array([1, -1, 0], dtype=np.int8),
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("endpoint_indexes", np.array([1.0, 3.0, 7.0])),
        ("endpoint_indexes", np.array([1, 3, 2**63], dtype=np.uint64)),
        ("endpoint_indexes", np.array([-1, 3, 7])),
        ("endpoint_indexes", np.array([1, 1, 7])),
        ("endpoint_indexes", np.array(1)),
        ("long_superiority_probability", ["0.7", "0.2", "0.5"]),
        (
            "long_superiority_probability",
            np.ma.array([0.7, 0.2, 0.5], mask=[False, True, False]),
        ),
        ("long_superiority_probability", np.array([0.7, 0.2])),
        ("direction_score", np.zeros(3)),
        ("selected_side", np.array([1.0, -1.0, 0.0])),
        ("selected_side", [1, -1, 0]),
        ("selected_side", np.ma.array([1, -1, 0], mask=[True, False, False])),
        ("promotion_permitted", 0),
        ("trading_authority", np.bool_(False)),
        ("execution_claim", None),
    ],
)
def test_direction_prediction_requires_exact_identity_and_authority(field, value):
    with pytest.raises(ValueError, match="direction-screen prediction contract"):
        replace(_direction_member(), **{field: value})


def test_direction_prediction_preserves_exact_probability_relations_and_rejects_zero_mass():
    member = _direction_member()
    with np.errstate(all="raise"):
        changed = replace(
            member, endpoint_indexes=np.ma.array(member.endpoint_indexes, mask=False)
        )
        np.testing.assert_array_equal(changed.selected_side, member.selected_side)
        with pytest.raises(ValueError, match="direction-screen prediction contract"):
            replace(
                member,
                long_superiority_probability=np.zeros(3),
                short_superiority_probability=np.zeros(3),
            )


@pytest.mark.parametrize(
    "value",
    [
        [0, 2],
        np.array([0.0, 2.0]),
        np.array([False, True]),
        np.array(["0", "2"]),
        np.array([0, 2], dtype=object),
        np.array([0, 2**63], dtype=np.uint64),
        np.array([-1, 2]),
        np.array([2, 2]),
        np.array([2, 1]),
        np.array([0, 5]),
        np.array([0]),
        np.array([]),
        np.array([[0, 2]]),
        np.ma.array([0, 2], mask=[True, False]),
    ],
)
def test_lightgbm_shared_role_endpoints_require_exact_integer_evidence(value):
    with pytest.raises(ValueError, match="role endpoints"):
        _validate_indexes(value, rows=5, label="role", minimum_rows=2)


@pytest.mark.parametrize(
    "value",
    [
        [1.0, 2.0],
        np.array([True, True]),
        np.array(["1", "2"]),
        np.array([1.0, 2.0], dtype=object),
        np.array([1.0]),
        np.array([[1.0, 2.0]]),
        np.array([1.0, np.inf]),
        np.array([1.0, -1.0]),
        np.array([1.0, 1e100]),
        np.array([1.0, 1e-100]),
        np.ma.array([1.0, 2.0], mask=[False, True]),
    ],
)
def test_lightgbm_shared_role_weights_require_positive_representable_real_evidence(
    value,
):
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="role sample weights"):
            _validate_weights(value, rows=2, label="role")


def test_lightgbm_shared_role_vectors_preserve_exact_supported_inputs():
    indexes = np.array([0, 2, 4], dtype=np.uint32)
    np.testing.assert_array_equal(
        _validate_indexes(indexes, rows=5, label="role", minimum_rows=2), indexes
    )
    weights = np.array([1.0, 2.0, 0.5], dtype=np.float32)
    assert _validate_weights(weights, rows=3, label="role") is weights
    np.testing.assert_array_equal(
        _validate_weights(np.ma.array(weights, mask=False), rows=3, label="role"),
        weights,
    )
    np.testing.assert_array_equal(
        _validate_weights(None, rows=3, label="role"), np.ones(3, dtype=np.float32)
    )
    with pytest.raises(ValueError, match="role endpoints"):
        _validate_indexes(
            np.array([], dtype=np.int64), rows=5, label="role", minimum_rows=0
        )


def _selective_member():
    member = _member()
    opportunity = np.full(3, 0.8)
    direction = np.array([0.75, 0.25, 0.5])
    return SelectiveActionPredictionBatch(
        endpoint_indexes=member.endpoint_indexes,
        long_mean_bps=member.long_mean_bps,
        short_mean_bps=member.short_mean_bps,
        long_profitable_probability=opportunity * direction,
        short_profitable_probability=opportunity * (1 - direction),
        abstain_probability=1 - opportunity,
        opportunity_probability=opportunity,
        conditional_long_probability=direction,
        long_lower_bps=member.long_lower_bps,
        short_lower_bps=member.short_lower_bps,
        long_upper_bps=member.long_upper_bps,
        short_upper_bps=member.short_upper_bps,
        action_preference_side=member.action_preference_side,
        direction_preference_side=np.array([1, -1, 0], dtype=np.int8),
        side_consensus=np.array([True, True, False]),
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("endpoint_indexes", np.array([1.5, 2.0, 3.0])),
        ("endpoint_indexes", np.array([1, 2, 2**63], dtype=np.uint64)),
        ("endpoint_indexes", [1, 2, 3]),
        ("long_mean_bps", np.array([True, False, False])),
        ("long_mean_bps", np.ma.array([1.0, -1.0, 0.0], mask=[True, False, False])),
        ("opportunity_probability", np.array([0.8, 0.8, 0.8], dtype=object)),
        ("opportunity_probability", np.array([0.8, 0.8])),
        ("long_lower_bps", np.full(3, 3.0)),
        ("direction_preference_side", np.array([1.0, -1.0, 0.0])),
        ("direction_preference_side", np.array([257, 255, 0], dtype=np.int64)),
        ("action_preference_side", np.ma.array([1, -1, 0], mask=[True, False, False])),
        ("side_consensus", [True, True, False]),
        ("side_consensus", np.ma.array([True, True, False], mask=[True, False, False])),
    ],
)
def test_selective_prediction_requires_exact_identity_real_values_and_agreement(
    field, value
):
    with pytest.raises(ValueError, match="selective-action prediction batch"):
        replace(_selective_member(), **{field: value})


def test_selective_prediction_checks_mean_preference_without_subtraction_overflow():
    with np.errstate(all="raise"):
        changed = replace(
            _selective_member(),
            long_mean_bps=np.array([1e308, -1e308, 0.0]),
            short_mean_bps=np.array([-1e308, 1e308, 0.0]),
        )
        np.testing.assert_array_equal(changed.action_preference_side, [1, -1, 0])


def _three_action_member():
    selective = _selective_member()
    return ThreeActionPredictionBatch(
        endpoint_indexes=selective.endpoint_indexes,
        long_mean_bps=selective.long_mean_bps,
        short_mean_bps=selective.short_mean_bps,
        long_profitable_probability=np.array([0.7, 0.4, 0.6]),
        short_profitable_probability=np.array([0.4, 0.7, 0.6]),
        long_action_probability=selective.long_profitable_probability,
        abstain_action_probability=selective.abstain_probability,
        short_action_probability=selective.short_profitable_probability,
        opportunity_probability=selective.opportunity_probability,
        conditional_long_probability=selective.conditional_long_probability,
        long_lower_bps=selective.long_lower_bps,
        short_lower_bps=selective.short_lower_bps,
        long_upper_bps=selective.long_upper_bps,
        short_upper_bps=selective.short_upper_bps,
        action_preference_side=selective.action_preference_side,
        decision_preference_side=selective.direction_preference_side,
        side_consensus=selective.side_consensus,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("endpoint_indexes", np.array([1.5, 2.0, 3.0])),
        ("endpoint_indexes", np.array([1, 2, 2**63], dtype=np.uint64)),
        ("endpoint_indexes", [1, 2, 3]),
        ("long_mean_bps", np.array([True, False, False])),
        ("long_mean_bps", np.ma.array([1.0, -1.0, 0.0], mask=[True, False, False])),
        ("long_action_probability", np.array([0.6, 0.2, 0.4], dtype=object)),
        ("long_action_probability", np.array([0.6, 0.2])),
        ("short_upper_bps", np.full(3, -3.0)),
        ("decision_preference_side", np.array([1.0, -1.0, 0.0])),
        ("decision_preference_side", np.array([257, 255, 0], dtype=np.int64)),
        ("action_preference_side", np.ma.array([1, -1, 0], mask=[True, False, False])),
        ("side_consensus", [True, True, False]),
        ("side_consensus", np.ma.array([True, True, False], mask=[True, False, False])),
    ],
)
def test_three_action_prediction_requires_exact_identity_and_distinct_probability_evidence(
    field, value
):
    with pytest.raises(ValueError, match="three-action prediction batch"):
        replace(_three_action_member(), **{field: value})


def test_three_action_prediction_preserves_finite_preference_and_requires_opportunity_mass():
    with np.errstate(all="raise"):
        changed = replace(
            _three_action_member(),
            long_mean_bps=np.array([1e308, -1e308, 0.0]),
            short_mean_bps=np.array([-1e308, 1e308, 0.0]),
        )
        np.testing.assert_array_equal(changed.action_preference_side, [1, -1, 0])
        with pytest.raises(ValueError, match="three-action prediction batch"):
            replace(
                changed,
                long_action_probability=np.zeros(3),
                short_action_probability=np.zeros(3),
                abstain_action_probability=np.ones(3),
                opportunity_probability=np.zeros(3),
                decision_preference_side=np.zeros(3, dtype=np.int8),
                side_consensus=np.zeros(3, dtype=bool),
            )


@pytest.mark.parametrize(
    ("create", "combine", "label"),
    [
        (_selective_member, ensemble_selective_action_predictions, "selective-action"),
        (_three_action_member, ensemble_three_action_predictions, "three-action"),
    ],
)
def test_factorized_ensemble_rechecks_mutable_members_and_admits_ordered_batches(
    create, combine, label
):
    first, second = create(), create()
    assert combine([first, second]).member_count == 2
    for invalid in (
        (first,),
        (first, object()),
        iter((first, second)),
        {1: first, 2: second},
    ):
        with pytest.raises(ValueError, match=label):
            combine(invalid)
    second.opportunity_probability[0] = 0.25
    with pytest.raises(ValueError, match=label + " prediction batch"):
        combine((first, second))


def _selective_ensemble():
    return ensemble_selective_action_predictions(
        [_selective_member(), _selective_member()]
    )


def _selective_policy():
    return SelectiveActionPolicySpec(
        ActionPolicySpec(
            profile="regular",
            epistemic_penalty=0.5,
            minimum_profitable_probability=0.6,
            minimum_member_agreement=0.5,
            maximum_epistemic_std_bps=2.0,
            minimum_lower_bound_bps=-6.0,
        ),
        0.575,
    )


def test_selective_ensemble_and_policy_recheck_typed_probability_and_nested_evidence():
    with pytest.raises(ValueError, match="selective-action policy ensemble contract"):
        derive_selective_action_scores(object(), _selective_policy())
    ensemble = _selective_ensemble()
    for field, value in (
        ("opportunity_member_probabilities", np.full((2, 3), 1.1)),
        ("member_count", 2.0),
        ("trading_authority", 0),
        ("side_consensus_member_ratio", np.array([1.0, 1.0, 1.0])),
        (
            "opportunity_member_probabilities",
            ensemble.opportunity_member_probabilities.astype(object),
        ),
        (
            "opportunity_member_probabilities",
            np.ma.array(
                ensemble.opportunity_member_probabilities,
                mask=[[True, False, False], [False, False, False]],
            ),
        ),
        (
            "opportunity_probability_mean",
            np.ma.array(
                ensemble.opportunity_probability_mean, mask=[True, False, False]
            ),
        ),
        ("action_values", replace(ensemble.action_values, execution_claim=None)),
        (
            "action_values",
            replace(ensemble.action_values, endpoint_indexes=np.array([1.0, 2.0, 3.0])),
        ),
    ):
        with pytest.raises(ValueError, match="selective-action ensemble batch"):
            replace(ensemble, **{field: value})
    derive_selective_action_scores(ensemble, _selective_policy())
    ensemble.opportunity_member_probabilities[0, 0] = 0.1
    with pytest.raises(ValueError, match="selective-action policy ensemble contract"):
        derive_selective_action_scores(ensemble, _selective_policy())


def test_selective_policy_does_not_route_unrepresentable_adjusted_strength():
    ensemble = _selective_ensemble()
    action = replace(
        ensemble.action_values,
        long_mean_bps=np.full(3, -1e308),
        long_epistemic_std_bps=np.full(3, 1e308),
    )
    ensemble = replace(ensemble, action_values=action)
    spec = _selective_policy()
    spec = replace(
        spec, action_policy=replace(spec.action_policy, epistemic_penalty=5.0)
    )
    with np.errstate(all="raise"):
        with pytest.raises(
            ValueError, match="selective-action policy ensemble contract"
        ):
            derive_selective_action_scores(ensemble, spec)


def test_three_action_ensemble_and_adapter_bind_distinct_member_probability_evidence():
    with pytest.raises(ValueError, match="three-action ensemble batch"):
        as_selective_action_ensemble(object())
    ensemble = ensemble_three_action_predictions(
        [_three_action_member(), _three_action_member()]
    )
    for field, value in (
        ("member_count", 2.0),
        ("trading_authority", 0),
        ("side_consensus_member_ratio", np.ones(3)),
        (
            "long_action_member_probabilities",
            ensemble.long_action_member_probabilities.astype(object),
        ),
        (
            "short_action_member_probabilities",
            np.ma.array(
                ensemble.short_action_member_probabilities,
                mask=[[True, False, False], [False, False, False]],
            ),
        ),
        (
            "long_action_probability_mean",
            np.ma.array(
                ensemble.long_action_probability_mean, mask=[True, False, False]
            ),
        ),
        ("action_values", replace(ensemble.action_values, execution_claim=None)),
        (
            "action_values",
            replace(ensemble.action_values, endpoint_indexes=np.array([1.0, 2.0, 3.0])),
        ),
    ):
        with pytest.raises(ValueError, match="three-action ensemble batch"):
            replace(ensemble, **{field: value})
    converted = as_selective_action_ensemble(ensemble)
    np.testing.assert_array_equal(
        converted.conditional_long_probability_mean,
        ensemble.conditional_long_probability_mean,
    )
    ensemble.long_action_member_probabilities[0, 0] = 0.1
    with pytest.raises(ValueError, match="three-action ensemble batch"):
        as_selective_action_ensemble(ensemble)


def test_shared_ensemble_constructor_rechecks_nested_action_value_evidence():
    from simple_ai_trading.microstructure_shared_action_policy import (
        derive_shared_action_scores,
    )

    with pytest.raises(ValueError, match="shared-action ensemble batch"):
        derive_shared_action_scores(object(), _selective_policy().action_policy)
    ensemble = ensemble_shared_action_predictions([_member(), _member()])
    for field, value in (
        ("long_mean_bps", np.array([np.nan, 1.0, 0.0])),
        ("long_profitable_probability", np.array([1.1, 0.2, 0.5])),
        ("long_lower_bps", np.array([3.0, 3.0, 3.0])),
        ("long_epistemic_std_bps", np.array([-1.0, 0.0, 0.0])),
        ("endpoint_indexes", np.ma.array([1, 2, 3], mask=[True, False, False])),
    ):
        with pytest.raises(ValueError, match="shared-action ensemble batch"):
            replace(
                ensemble,
                action_values=replace(ensemble.action_values, **{field: value}),
            )
    spec = _selective_policy().action_policy
    derive_shared_action_scores(ensemble, spec)
    ensemble.action_values.long_profitable_probability[0] = np.nan
    with pytest.raises(ValueError, match="shared-action ensemble batch"):
        derive_shared_action_scores(ensemble, spec)


def _lightgbm_specs():
    from simple_ai_trading.microstructure_direction_screen import DirectionScreenSpec
    from simple_ai_trading.microstructure_outcome_lightgbm import (
        LightGBMHurdleSpec,
        _MODEL_FAMILY as outcome_family,
    )
    from simple_ai_trading.microstructure_selective_action_lightgbm import (
        SelectiveActionLightGBMSpec,
        _MODEL_FAMILY as selective_family,
    )
    from simple_ai_trading.microstructure_shared_action_lightgbm import (
        SharedActionLightGBMSpec,
        _MODEL_FAMILY as shared_family,
    )
    from simple_ai_trading.microstructure_three_action_lightgbm import (
        ThreeActionLightGBMSpec,
        _MODEL_FAMILY as three_family,
    )

    base = dict(
        learning_rate=0.05,
        num_leaves=15,
        max_depth=4,
        min_data_in_leaf=32,
        feature_fraction=0.82,
        bagging_fraction=0.82,
        bagging_freq=1,
        lambda_l1=0.005,
        lambda_l2=0.025,
        max_bin=63,
        num_boost_round=12,
        early_stopping_rounds=5,
        gpu_use_dp_required=True,
    )
    yield DirectionScreenSpec(**base)
    base.update(
        candidate_id="synthetic-valid-spec",
        lower_quantile=0.1,
        upper_quantile=0.9,
        calibration_fraction=0.5,
    )
    for cls, family in (
        (LightGBMHurdleSpec, outcome_family),
        (SelectiveActionLightGBMSpec, selective_family),
        (SharedActionLightGBMSpec, shared_family),
        (ThreeActionLightGBMSpec, three_family),
    ):
        yield cls(family=family, **base)


def test_lightgbm_specifications_share_exact_serializable_scalar_admission():
    from dataclasses import asdict
    import json

    for spec in _lightgbm_specs():
        payload = asdict(spec)
        assert json.loads(json.dumps(payload)) == payload
        for field, value in (
            ("num_leaves", 15.5),
            ("max_depth", "4"),
            ("bagging_freq", True),
            ("max_bin", np.int64(63)),
            ("lambda_l1", np.nan),
            ("lambda_l2", np.inf),
            ("lambda_l1", True),
            ("learning_rate", "0.05"),
            ("feature_fraction", np.array(0.82)),
            ("lambda_l2", 10**400),
            ("gpu_use_dp_required", 1),
        ):
            with pytest.raises(ValueError, match="specification is invalid"):
                replace(spec, **{field: value})


def test_direction_utility_weights_require_actual_aligned_finite_inputs():
    from simple_ai_trading.microstructure_direction_screen import (
        _opportunity_mask,
        utility_margin_multiplier,
    )

    values = np.array([1.0, -1.0, 0.0])
    for invalid in (
        [1.0, -1.0, 0.0],
        values.astype(object),
        values.astype(bool),
        values[:1],
        values.reshape(-1, 1),
        np.array([np.nan, 0.0, 1.0]),
        np.ma.array(values, mask=[True, False, False]),
    ):
        with pytest.raises(ValueError, match="utility arrays"):
            utility_margin_multiplier(values, invalid, 1.0)
        with pytest.raises(ValueError, match="utility arrays"):
            _opportunity_mask(values, invalid)
    for scale in (True, 0.0, -1.0, np.nan, np.inf, "1", 10**400):
        with pytest.raises(ValueError, match="utility-margin scale"):
            utility_margin_multiplier(values, values, scale)


def test_direction_utility_weights_preserve_ordinary_and_extreme_clipped_results():
    from simple_ai_trading.microstructure_direction_screen import (
        utility_margin_multiplier,
    )

    long = np.array([0.0, 5.0, 10.0, 30.0, 100.0])
    short = np.zeros(5)
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(
            utility_margin_multiplier(long, short, 10.0), [0.5, 0.5, 1.0, 3.0, 3.0]
        )
        np.testing.assert_array_equal(
            utility_margin_multiplier(
                np.array([1e308, -1e308]), np.array([-1e308, 1e308]), 1e308
            ),
            [2.0, 2.0],
        )
        np.testing.assert_array_equal(
            utility_margin_multiplier(
                np.array([1e308, 1e308]), np.array([-1e308, 1e308]), 1e-308
            ),
            [3.0, 0.5],
        )


def test_lightgbm_model_artifact_reader_preserves_bounded_strict_json(tmp_path):
    from simple_ai_trading.microstructure_outcome_lightgbm import _read_model_artifact

    path = tmp_path / "model.json"
    with pytest.raises(ValueError, match="artifact"):
        _read_model_artifact(path, 100, "model")
    with pytest.raises(ValueError, match="artifact"):
        _read_model_artifact(tmp_path, 100, "model")
    path.write_bytes(b'{"model":{"version":1},"value":0.5}')
    assert _read_model_artifact(path, path.stat().st_size, "model") == {
        "model": {"version": 1},
        "value": 0.5,
    }
    with pytest.raises(ValueError, match="size or structure"):
        _read_model_artifact(path, path.stat().st_size - 1, "model")
    for raw in (
        b"",
        b"[]",
        b'{"version":1,"version":2}',
        b'{"nested":{"x":1,"x":2}}',
        b'{"value":NaN}',
        b'{"value":1e999}',
        b'{"value":}',
        b"\xff",
    ):
        path.write_bytes(raw)
        with pytest.raises(ValueError, match="artifact"):
            _read_model_artifact(path, 100, "model")


def test_lightgbm_model_artifact_reader_rejects_unstable_or_unreadable_local_file(
    tmp_path, monkeypatch
):
    from pathlib import Path
    from types import SimpleNamespace
    from simple_ai_trading import microstructure_outcome_lightgbm as model

    path = tmp_path / "model.json"
    path.write_text("{}", encoding="utf-8")
    original = model.os.fstat
    with monkeypatch.context() as patch:
        patch.setattr(
            model.os,
            "fstat",
            lambda fd: SimpleNamespace(st_mode=original(fd).st_mode, st_size=3),
        )
        with pytest.raises(ValueError, match="size or structure"):
            model._read_model_artifact(path, 100, "model")
    with monkeypatch.context() as patch:

        def unreadable(*args, **kwargs):
            raise OSError("unavailable local fixture")

        patch.setattr(Path, "open", unreadable)
        with pytest.raises(ValueError, match="unreadable"):
            model._read_model_artifact(path, 100, "model")


def test_direction_screen_feature_identity_does_not_coerce_names():
    from simple_ai_trading.microstructure_direction_screen import (
        _selected_feature_indexes,
    )
    from simple_ai_trading.microstructure_features import MICROSTRUCTURE_FEATURE_NAMES

    names = MICROSTRUCTURE_FEATURE_NAMES[:2]
    np.testing.assert_array_equal(_selected_feature_indexes(names), [0, 1])
    for invalid in (
        names[0],
        iter(names),
        [1, *names],
        np.array(names),
        [names[0], names[0]],
    ):
        with pytest.raises(ValueError, match="selected feature contract"):
            _selected_feature_indexes(invalid)


def test_lightgbm_native_artifact_binding_preserves_json_types_and_nested_identity():
    from dataclasses import dataclass
    from simple_ai_trading.microstructure_outcome_lightgbm import (
        _native_artifact_fields_match,
    )

    @dataclass(frozen=True)
    class Evidence:
        counts: dict[str, int]
        values: tuple[float, bool, str, None]

    evidence = Evidence({"rows": 3}, (-0.0, False, "source", None))
    raw = {"counts": {"rows": 3}, "values": [-0.0, False, "source", None]}
    assert _native_artifact_fields_match(raw, evidence)
    for changed in (
        {**raw, "counts": {"rows": "3"}},
        {**raw, "counts": {"rows": 3.0}},
        {**raw, "values": [0.0, False, "source", None]},
        {**raw, "values": [-0.0, 0, "source", None]},
        {**raw, "values": [-0.0, False, "source"]},
        {**raw, "unexpected": 1},
    ):
        assert not _native_artifact_fields_match(changed, evidence)
    assert not _native_artifact_fields_match({"rows": 3}, {"rows": True})
    assert not _native_artifact_fields_match([1], {"rows": 1})


def test_streaming_model_digest_matches_canonical_serialization_exactly():
    import hashlib
    import json
    from simple_ai_trading.microstructure_outcome_lightgbm import (
        _canonical_value_sha256,
    )

    payload = {
        "booster": {"z": "line\n" * 100, "a": "unicode \u03bb \U0001f680"},
        "fields": (None, False, 1, -0.0, 1e-300, 1e308),
    }
    expected = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()
    assert _canonical_value_sha256(payload) == expected
    with pytest.raises(ValueError):
        _canonical_value_sha256({"invalid": float("nan")})


def test_lightgbm_target_contract_digest_matches_canonical_frozen_schema():
    import hashlib
    import json
    from dataclasses import asdict
    from types import SimpleNamespace
    from simple_ai_trading.microstructure_barriers import (
        ADAPTIVE_BARRIER_SCHEMA_VERSION,
        ADAPTIVE_BARRIER_TARGET_MODE,
        AdaptiveBarrierSpec,
    )
    from simple_ai_trading.microstructure_outcome_lightgbm import (
        _target_contract_sha256,
    )

    spec = AdaptiveBarrierSpec(
        horizon_seconds=900,
        volatility_feature_name="realized_volatility_300s_bps",
        stop_volatility_multiple=1.0,
        take_volatility_multiple=1.5,
        minimum_stop_bps=18.0,
        maximum_stop_bps=60.0,
        minimum_take_bps=27.0,
        maximum_take_bps=90.0,
        base_protection_delay_ms=250,
        stress_protection_delay_ms=750,
        trigger_execution_slippage_bps=1.0,
    )
    targets = SimpleNamespace(
        schema_version=ADAPTIVE_BARRIER_SCHEMA_VERSION,
        target_mode=ADAPTIVE_BARRIER_TARGET_MODE,
        spec=spec,
    )
    expected = hashlib.sha256(
        json.dumps(
            {
                "schema_version": targets.schema_version,
                "target_mode": targets.target_mode,
                "spec": asdict(spec),
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()
    assert _target_contract_sha256(targets) == expected
