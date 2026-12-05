"""Consensus gating for shared action-conditional value ensembles."""

from __future__ import annotations

import numpy as np

from .microstructure_action_policy import (
    ActionPolicySpec,
    ActionScoreBatch,
    _derive_action_scores_from_arrays,
)
from .microstructure_shared_action_lightgbm import (
    SharedActionEnsembleBatch,
    _shared_ensemble_arrays,
)


SHARED_ACTION_POLICY_SCHEMA_VERSION = "shared-action-consensus-policy-v1"


def derive_shared_action_scores(
    ensemble: SharedActionEnsembleBatch,
    spec: ActionPolicySpec,
) -> ActionScoreBatch:
    """Require action-value and antisymmetric advantage heads to agree.

    Args:
        ensemble: Aligned action values and signed advantage consensus estimates.
        spec: Frozen research policy with uncertainty and member agreement limits.

    Returns:
        Original endpoint identities and scores filtered by advantage consensus.

    Raises:
        ValueError: Action or advantage output shape is inconsistent.
    """

    action_arrays, advantage_arrays = _shared_ensemble_arrays(ensemble)
    mean, std, long_agreement, short_agreement, consensus = advantage_arrays
    base = _derive_action_scores_from_arrays(action_arrays, spec)
    side = np.asarray(base.side, dtype=np.int8)
    with np.errstate(over="ignore", invalid="ignore"):
        advantage_strength = np.abs(mean) - spec.epistemic_penalty * std
    if not np.all(np.isfinite(advantage_strength)):
        raise ValueError("shared-action policy advantage strength is non-finite")
    advantage_side = np.sign(mean).astype(np.int8)
    agreement = np.where(side == 1, long_agreement, short_agreement)
    accepted = (
        np.asarray(base.eligible, dtype=bool)
        & (side == advantage_side)
        & (advantage_strength > 0.0)
        & (std <= spec.maximum_epistemic_std_bps)
        & (agreement >= spec.minimum_member_agreement)
        & (consensus >= spec.minimum_member_agreement)
    )
    filtered_side = np.where(accepted, side, 0).astype(np.int8)
    filtered_strength = np.where(
        accepted,
        np.asarray(base.strength_bps, dtype=np.float64),
        0.0,
    )
    return ActionScoreBatch(
        endpoint_indexes=np.asarray(base.endpoint_indexes, dtype=np.int64).copy(),
        side=filtered_side,
        strength_bps=filtered_strength,
        eligible=accepted,
        profile=base.profile,
    )


__all__ = [
    "SHARED_ACTION_POLICY_SCHEMA_VERSION",
    "derive_shared_action_scores",
]
