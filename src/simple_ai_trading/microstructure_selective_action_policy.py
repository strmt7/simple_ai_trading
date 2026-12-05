"""Fail-closed policy gates for factorized selective-action ensembles."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .microstructure_action_policy import ActionPolicySpec, ActionScoreBatch
from .microstructure_selective_action_lightgbm import (
    SelectiveActionEnsembleBatch,
    _selective_ensemble_arrays,
)


SELECTIVE_ACTION_POLICY_SCHEMA_VERSION = "selective-action-consensus-policy-v1"


@dataclass(frozen=True)
class SelectiveActionPolicySpec:
    """Frozen risk controls plus a conditional-direction confidence floor."""

    action_policy: ActionPolicySpec
    minimum_conditional_direction_confidence: float

    def __post_init__(self) -> None:
        confidence = float(self.minimum_conditional_direction_confidence)
        if not math.isfinite(confidence) or not 0.5 < confidence < 1.0:
            raise ValueError("conditional-direction confidence is outside bounds")

    @property
    def profile(self) -> str:
        """Expose the frozen underlying policy profile.

        Returns:
            Risk profile of the underlying action policy.
        """
        return self.action_policy.profile


def _validated_arrays(
    ensemble: SelectiveActionEnsembleBatch,
) -> tuple[np.ndarray, ...]:
    action, vectors, matrices = _selective_ensemble_arrays(
        ensemble, "selective-action policy ensemble contract is invalid"
    )
    return (
        *action[:5],
        action[7],
        action[8],
        *action[11:13],
        vectors[0],
        vectors[2],
        vectors[6],
        *matrices,
    )


def derive_selective_action_scores(
    ensemble: SelectiveActionEnsembleBatch,
    spec: SelectiveActionPolicySpec,
) -> ActionScoreBatch:
    """Select a side only when the precommitted ensemble gates agree.

    Args:
        ensemble: Factorized action, opportunity and conditional-direction outputs.
        spec: Frozen research policy and conditional-direction confidence floor.

    Returns:
        Endpoint-aligned research scores, with ineligible endpoints flat.

    Raises:
        ValueError: The factorized ensemble contract is inconsistent.
    """

    (
        endpoints,
        long_mean,
        short_mean,
        long_std,
        short_std,
        long_lower,
        short_lower,
        long_positive_ratio,
        short_positive_ratio,
        opportunity_probability,
        conditional_long_probability,
        side_consensus_ratio,
        opportunity_members,
        direction_members,
    ) = _validated_arrays(ensemble)
    base = spec.action_policy
    direction_floor = float(spec.minimum_conditional_direction_confidence)
    opportunity_floor = float(base.minimum_profitable_probability)
    agreement_floor = float(base.minimum_member_agreement)

    with np.errstate(over="ignore", invalid="ignore"):
        long_strength = long_mean - float(base.epistemic_penalty) * long_std
        short_strength = short_mean - float(base.epistemic_penalty) * short_std
    if not np.all(np.isfinite(long_strength)) or not np.all(
        np.isfinite(short_strength)
    ):
        raise ValueError("selective-action policy ensemble contract is invalid")
    opportunity_agreement = np.mean(
        opportunity_members >= opportunity_floor,
        axis=0,
    )
    long_direction_agreement = np.mean(
        direction_members >= direction_floor,
        axis=0,
    )
    short_direction_agreement = np.mean(
        direction_members <= 1.0 - direction_floor,
        axis=0,
    )
    common = (
        (opportunity_probability >= opportunity_floor)
        & (opportunity_agreement >= agreement_floor)
        & (side_consensus_ratio >= agreement_floor)
    )
    long_eligible = (
        common
        & (long_strength > 0.0)
        & (long_std <= float(base.maximum_epistemic_std_bps))
        & (long_lower >= float(base.minimum_lower_bound_bps))
        & (long_positive_ratio >= agreement_floor)
        & (conditional_long_probability >= direction_floor)
        & (long_direction_agreement >= agreement_floor)
    )
    short_eligible = (
        common
        & (short_strength > 0.0)
        & (short_std <= float(base.maximum_epistemic_std_bps))
        & (short_lower >= float(base.minimum_lower_bound_bps))
        & (short_positive_ratio >= agreement_floor)
        & (conditional_long_probability <= 1.0 - direction_floor)
        & (short_direction_agreement >= agreement_floor)
    )
    choose_long = long_eligible & (~short_eligible | (long_strength >= short_strength))
    choose_short = short_eligible & ~choose_long
    side = np.zeros(len(endpoints), dtype=np.int8)
    side[choose_long] = 1
    side[choose_short] = -1
    strength = np.zeros(len(endpoints), dtype=np.float64)
    strength[choose_long] = long_strength[choose_long]
    strength[choose_short] = short_strength[choose_short]
    return ActionScoreBatch(
        endpoint_indexes=endpoints.copy(),
        side=side,
        strength_bps=strength,
        eligible=side != 0,
        profile=base.profile,
    )


__all__ = [
    "SELECTIVE_ACTION_POLICY_SCHEMA_VERSION",
    "SelectiveActionPolicySpec",
    "derive_selective_action_scores",
]
