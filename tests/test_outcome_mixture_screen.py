from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

import tools.run_outcome_mixture_screen as screen
from tools.run_outcome_mixture_screen import (
    _validate_git_blob_binding,
    load_outcome_mixture_design,
)


ROOT = Path(__file__).resolve().parents[1]
DESIGN = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-017-outcome-mixture-design.json"
)
DESIGN18 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-018-ranked-outcome-mixture-design.json"
)
DESIGN19 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-019-depth-normalized-order-flow-design.json"
)
DESIGN20 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-020-parameter-matched-side-tower-design.json"
)
DESIGN21 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-021-pairwise-net-return-ranking-design.json"
)
DESIGN21_V2 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-021-pairwise-net-return-ranking-design-v2.json"
)
DESIGN21_V3 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-021-pairwise-net-return-ranking-design-v3.json"
)
DESIGN22 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-022-additive-pairwise-ranking-design.json"
)
DESIGN23 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-023-causal-temporal-attention-design.json"
)
DESIGN23_V2 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-023-causal-temporal-attention-design-v2.json"
)
DESIGN24 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-024-utc-session-local-ranking-design.json"
)
DESIGN25 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-025-soft-mixture-of-experts-design.json"
)
DESIGN26 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-026-nested-multiscale-soft-experts-design.json"
)
DESIGN27 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-027-300s-horizon-alignment-design.json"
)
DESIGN28 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-028-sampled-aggregate-depth-design.json"
)
DESIGN29 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-029-1800s-horizon-cost-amortization-design.json"
)
DESIGN30 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-030-lightgbm-hurdle-architecture-design.json"
)
DESIGN30_V2 = (
    ROOT
    / "docs"
    / "model-research"
    / "action-value"
    / "round-030-lightgbm-hurdle-architecture-design-v2.json"
)


def _git(*arguments: str) -> bytes:
    return subprocess.run(
        ["git", *arguments],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout


def _binding(*, path: str = "pyproject.toml", sha256: str | None = None):
    commit = _git("rev-parse", "HEAD").decode("ascii").strip()
    digest = hashlib.sha256(_git("show", f"{commit}:{path}")).hexdigest()
    return {
        "hash_mode": "git_blob_sha256_v1",
        "commit": commit,
        "files": [{"path": path, "sha256": sha256 or digest}],
    }


def test_git_blob_binding_is_cross_platform_and_current() -> None:
    _validate_git_blob_binding(_binding())


def test_git_blob_binding_rejects_hash_and_path_tampering() -> None:
    with pytest.raises(ValueError, match="implementation changed"):
        _validate_git_blob_binding(_binding(sha256="0" * 64))
    unsafe = _binding()
    unsafe["files"][0]["path"] = "../README.md"
    with pytest.raises(ValueError, match="path is unsafe"):
        _validate_git_blob_binding(unsafe)


def test_git_blob_binding_rejects_incomplete_contract() -> None:
    binding = _binding()
    binding["hash_mode"] = "workspace_bytes"
    with pytest.raises(ValueError, match="binding is incomplete"):
        _validate_git_blob_binding(binding)


@pytest.mark.usefixtures("original_research_git")
def test_round17_design_is_hash_bound_to_historical_implementation() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN, require_current=False)

    assert (
        design_sha256
        == "963ecc6d9fa384969992bed36addff0cfceb3e057fbe43a91725e15d037db1ee"
    )
    assert design["implementation"]["hash_mode"] == "git_blob_sha256_v1"
    assert design["implementation"]["commit"] == (
        "016b6890db4cf34610848aac3bf5effd428c0ef2"
    )
    assert design["design_revision"] == 2
    assert design["model"]["ranking_loss_weight"] == 0.0
    assert design["reserved_terminal"] == {
        "date": "2023-07-07",
        "included_in_dataset": False,
        "access_permitted": False,
    }
    assert design["leverage_applied"] is False


def test_round17_design_rejects_hash_tampering(tmp_path: Path) -> None:
    payload = json.loads(DESIGN.read_text(encoding="utf-8"))
    payload["model"]["expected_value_loss_weight"] = 0.5
    source = tmp_path / "tampered.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="design hash is invalid"):
        load_outcome_mixture_design(source, require_current=False)


@pytest.mark.usefixtures("original_research_git")
def test_round18_design_is_historical_and_changes_only_the_ranking_ablation() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN18, require_current=False)
    predecessor, _predecessor_sha256 = load_outcome_mixture_design(
        DESIGN, require_current=False
    )

    assert (
        design_sha256
        == "024b1146d3330e9306470dd29a3ec7c49c686e0fb66ad9c20c7be2d02afb5c40"
    )
    assert design["round"] == 18
    assert design["model"]["ranking_loss_weight"] == 0.1
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == predecessor[section]


def test_round19_contract_changes_only_the_causal_feature_family() -> None:
    contract = screen._ROUND_CONTRACTS[19]

    assert contract["design_revisions"] == {1, 2}
    assert contract["purposes"][2] == (
        "consumed_data_depth_normalized_order_flow_outcome_mixture_screen"
    )
    assert contract["ranking_loss_weight"] == 0.1
    assert contract["feature_version"] == "l1-tape-causal-v8"
    assert contract["predecessors"][2]["round"] == 18
    assert contract["predecessors"][2]["publication_sha256"] == (
        "1086ae098eb77679023c36dd3b42355aef52f6daa8de720b41c718ecaa00d378"
    )


def test_round20_contract_is_parameter_matched_and_changes_only_architecture() -> None:
    contract = screen._ROUND_CONTRACTS[20]

    assert contract["side_tower_mode"] == "independent"
    assert contract["hidden_dim"] == 88
    assert contract["residual_blocks"] == 2
    assert contract["trainable_parameter_count"] == 145_914
    assert abs(contract["trainable_parameter_count"] / 147_722 - 1.0) < 0.02
    assert contract["ranking_loss_weight"] == 0.1
    assert contract["feature_version"] == "l1-tape-causal-v8"
    assert contract["predecessor"]["round"] == 19
    assert contract["predecessor"]["publication_sha256"] == (
        "2b72894744be750357c5913ffe2b71787c3f70e595e41e08753f0a93bfc61c86"
    )


def test_round21_contract_changes_only_the_net_return_ranking_surrogate() -> None:
    contract = screen._ROUND_CONTRACTS[21]

    assert contract["design_revisions"] == {1, 2, 3}
    assert contract["purposes"][3] == (
        "consumed_data_pairwise_net_return_ranking_reproducible_artifact_screen"
    )
    assert contract["ranking_loss_mode"] == "pairwise_net_return"
    assert contract["ranking_loss_weight"] == 0.1
    assert contract["side_tower_mode"] == "independent"
    assert contract["hidden_dim"] == 88
    assert contract["residual_blocks"] == 2
    assert contract["trainable_parameter_count"] == 145_914
    assert contract["feature_version"] == "l1-tape-causal-v8"
    assert contract["predecessors"][3]["round"] == 20
    assert contract["predecessors"][3]["publication_sha256"] == (
        "3e8a22398871f80020743ee9987a670cfbf50292e351fa018f513c3c535c2033"
    )
    assert "CPU fallback" in contract["predecessors"][2]["finding"]
    assert "nonstable Safetensors" in contract["predecessors"][3]["finding"]


def test_round22_contract_adds_a_bounded_pairwise_ranking_term() -> None:
    contract = screen._ROUND_CONTRACTS[22]

    assert contract["ranking_loss_mode"] == "correlation"
    assert contract["ranking_loss_weight"] == 0.1
    assert contract["pairwise_ranking_loss_weight"] == 0.02
    assert contract["side_tower_mode"] == "independent"
    assert contract["hidden_dim"] == 88
    assert contract["trainable_parameter_count"] == 145_914
    assert contract["feature_version"] == "l1-tape-causal-v8"
    assert contract["predecessor"]["round"] == 21
    assert contract["predecessor"]["publication_sha256"] == (
        "c497c916945f89bd61bf4edf489b66684c67e22cf34882226914b943c5393afd"
    )


def test_round23_contract_changes_only_bounded_temporal_context() -> None:
    contract = screen._ROUND_CONTRACTS[23]

    assert contract["design_revisions"] == {1, 2}
    assert contract["purposes"][2] == (
        "consumed_data_causal_temporal_attention_aligned_weight_screen"
    )
    assert contract["temporal_pooling_mode"] == "causal_attention"
    assert contract["sequence_length"] == 7
    assert contract["trainable_parameter_count"] == 146_090
    assert contract["ranking_loss_mode"] == "correlation"
    assert contract["ranking_loss_weight"] == 0.1
    assert contract["pairwise_ranking_loss_weight"] == 0.02
    assert contract["side_tower_mode"] == "independent"
    assert contract["hidden_dim"] == 88
    assert contract["feature_version"] == "l1-tape-causal-v8"
    assert contract["predecessors"][2]["round"] == 22
    assert contract["predecessors"][2]["publication_sha256"] == (
        "85d052845e77bced2185f89078fa5f032a89ac5dfca27461a366a75e550301bf"
    )
    assert "No model artifact or report" in contract["predecessors"][2]["finding"]


def test_round24_contract_changes_only_the_ranking_scope() -> None:
    contract = screen._ROUND_CONTRACTS[24]

    assert contract["design_revisions"] == {1}
    assert contract["ranking_scope"] == "utc_session"
    assert contract["temporal_pooling_mode"] == "causal_attention"
    assert contract["sequence_length"] == 7
    assert contract["trainable_parameter_count"] == 146_090
    assert contract["ranking_loss_mode"] == "correlation"
    assert contract["ranking_loss_weight"] == 0.1
    assert contract["pairwise_ranking_loss_weight"] == 0.02
    assert contract["side_tower_mode"] == "independent"
    assert contract["hidden_dim"] == 88
    assert contract["feature_version"] == "l1-tape-causal-v8"
    assert contract["predecessor"]["round"] == 23
    assert contract["predecessor"]["publication_sha256"] == (
        "d0b589af0b339ac0e76ff098e687175cabcc3233acbbf28784a6efff91762c80"
    )


@pytest.mark.usefixtures("original_research_git")
def test_round19_design_is_historical_and_preserves_sealed_controls() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN19, require_current=False)
    predecessor, _predecessor_sha256 = load_outcome_mixture_design(
        DESIGN18, require_current=False
    )

    assert design_sha256 == (
        "2a2c2e1c52d7dd0a6c8ac1a34e26defe3ec436a5051fcc49ed2172ef9f87ca77"
    )
    assert design["round"] == 19
    assert design["implementation"]["commit"] == (
        "123d6edf69411a3c942b6c7ce3a511706c5f0ccb"
    )
    assert screen.MICROSTRUCTURE_FEATURE_VERSION == "l1-tape-causal-v8"
    assert design["model"]["ranking_loss_weight"] == 0.1
    assert design["model"]["candidate_id"] == (
        "depth-normalized-order-flow-conditional-outcome-mixture"
    )
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == predecessor[section]


@pytest.mark.usefixtures("original_research_git")
def test_round20_design_is_historical_and_changes_only_side_architecture() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN20, require_current=False)
    predecessor, _predecessor_sha256 = load_outcome_mixture_design(
        DESIGN19, require_current=False
    )

    assert design_sha256 == (
        "a6f4e82d82474d673c8495f9775f9d974b95a9cc2a8d497f7f45bce29ad965bb"
    )
    assert design["round"] == 20
    assert design["implementation"]["commit"] == (
        "99279b0c4127a04cd2d9c530b67cecdbd32815a8"
    )
    assert design["model"]["candidate_id"] == (
        "parameter-matched-independent-side-outcome-mixture"
    )
    assert design["model"]["side_tower_mode"] == "independent"
    assert design["model"]["hidden_dim"] == 88
    assert design["model"]["residual_blocks"] == 2
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == predecessor[section]


@pytest.mark.usefixtures("original_research_git")
def test_round21_revision1_is_historical_and_changes_only_ranking_mode() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN21, require_current=False)
    predecessor, _predecessor_sha256 = load_outcome_mixture_design(
        DESIGN20, require_current=False
    )

    assert design_sha256 == (
        "e097162b1fda42439e3528526b37405a3f0d843f3e9490fc258ecdca90da200a"
    )
    assert design["round"] == 21
    assert design["implementation"]["commit"] == (
        "439487491b70fb2e932e19088b38564b6e26ffee"
    )
    assert design["model"]["candidate_id"] == (
        "pairwise-ranked-independent-side-outcome-mixture"
    )
    assert design["model"]["ranking_loss_mode"] == "pairwise_net_return"
    assert set(design["model"]) == set(predecessor["model"]) | {"ranking_loss_mode"}
    for name, value in predecessor["model"].items():
        if name != "candidate_id":
            assert design["model"][name] == value
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == predecessor[section]


@pytest.mark.usefixtures("original_research_git")
def test_round21_revision2_is_historical_and_preserves_economic_contract() -> None:
    design, design_sha256 = load_outcome_mixture_design(
        DESIGN21_V2, require_current=False
    )
    revision1, _revision1_sha256 = load_outcome_mixture_design(
        DESIGN21, require_current=False
    )

    assert design_sha256 == (
        "b0697ec5d4c7df8ec14ed1bc46add327c6f1b0162a372802f1affd5ebcb8cb4a"
    )
    assert design["round"] == 21
    assert design["design_revision"] == 2
    assert design["implementation"]["commit"] == (
        "29daa3ac5f88becd4e1f8e8ded6ef1cd2d4fad2d"
    )
    assert "CPU fallback" in design["predecessor_evidence"]["finding"]
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "model",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == revision1[section]


@pytest.mark.usefixtures("original_research_git")
def test_round21_revision3_is_historical_and_preserves_economic_contract() -> None:
    design, design_sha256 = load_outcome_mixture_design(
        DESIGN21_V3, require_current=False
    )
    revision2, _revision2_sha256 = load_outcome_mixture_design(
        DESIGN21_V2, require_current=False
    )

    assert design_sha256 == (
        "afcebb4d1d079bb91755bb14da4ed8684af141bf829941443509b803bbe4b9eb"
    )
    assert design["round"] == 21
    assert design["design_revision"] == 3
    assert design["implementation"]["commit"] == (
        "53a3c8cce6f07998e89eae3622b1af8d71dc1073"
    )
    assert "nonstable Safetensors" in design["predecessor_evidence"]["finding"]
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "model",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == revision2[section]


@pytest.mark.usefixtures("original_research_git")
def test_round22_design_is_historical_and_preserves_non_loss_contracts() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN22, require_current=False)
    predecessor, _predecessor_sha256 = load_outcome_mixture_design(
        DESIGN21_V3, require_current=False
    )

    assert design_sha256 == (
        "1704a184751b473fdb550140cb3650451a535b0aeb4c696e2262941aa915f462"
    )
    assert design["round"] == 22
    assert design["implementation"]["commit"] == (
        "aed90af9b4ab7f012e5bf874a1dcd06492567206"
    )
    assert design["model"]["candidate_id"] == (
        "calibration-preserving-additive-pairwise-outcome-mixture"
    )
    assert design["model"]["ranking_loss_mode"] == "correlation"
    assert design["model"]["ranking_loss_weight"] == 0.1
    assert design["model"]["pairwise_ranking_loss_weight"] == 0.02
    assert set(design["model"]) == set(predecessor["model"]) | {
        "pairwise_ranking_loss_weight"
    }
    unchanged_model_fields = set(predecessor["model"]) - {
        "candidate_id",
        "ranking_loss_mode",
    }
    for name in unchanged_model_fields:
        assert design["model"][name] == predecessor["model"][name]
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == predecessor[section]


@pytest.mark.usefixtures("original_research_git")
def test_round23_revision1_is_historical_and_changes_only_temporal_pooling() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN23, require_current=False)
    predecessor, _predecessor_sha256 = load_outcome_mixture_design(
        DESIGN22, require_current=False
    )

    assert design_sha256 == (
        "fc2e1407de6786fcf091d5129b5fb4a76bca12e240a4086f9842ac9787f16509"
    )
    assert design["round"] == 23
    assert design["implementation"]["commit"] == (
        "2b9716d5432dbcfdbb99ba836138873c2b40aa16"
    )
    assert design["model"]["candidate_id"] == (
        "causal-temporal-attention-outcome-mixture"
    )
    assert design["model"]["sequence_length"] == 7
    assert design["model"]["temporal_pooling_mode"] == "causal_attention"
    assert set(design["model"]) == set(predecessor["model"]) | {"temporal_pooling_mode"}
    for name, value in predecessor["model"].items():
        if name not in {"candidate_id", "sequence_length"}:
            assert design["model"][name] == value
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == predecessor[section]


@pytest.mark.usefixtures("original_research_git")
def test_round23_revision2_is_historical_and_preserves_experiment_contract() -> None:
    design, design_sha256 = load_outcome_mixture_design(
        DESIGN23_V2, require_current=False
    )
    revision1, _revision1_sha256 = load_outcome_mixture_design(
        DESIGN23, require_current=False
    )

    assert design_sha256 == (
        "cb65cb8d0e0f56763dca31e88b7cd572f826534c4bbf36200207ef8e1bb5a207"
    )
    assert design["round"] == 23
    assert design["design_revision"] == 2
    assert design["implementation"]["commit"] == (
        "8968af93c78e33e59435521bc36d30da23fc6dfc"
    )
    assert "No model artifact or report" in design["predecessor_evidence"]["finding"]
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "model",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == revision1[section]


@pytest.mark.usefixtures("original_research_git")
def test_round24_design_is_historical_and_changes_only_ranking_scope() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN24, require_current=False)
    predecessor, _predecessor_sha256 = load_outcome_mixture_design(
        DESIGN23_V2, require_current=False
    )

    assert design_sha256 == (
        "f7ed8bff1f1e96a0c99ae0b50dd6682f4319f9258269411f7e90fc237b01708c"
    )
    assert design["round"] == 24
    assert design["implementation"]["commit"] == (
        "80c1a7e5176a5b91c0b3ca7ab3672b7fe22c1ca6"
    )
    assert design["model"]["candidate_id"] == (
        "utc-session-local-ranking-outcome-mixture"
    )
    assert design["model"]["ranking_scope"] == "utc_session"
    assert set(design["model"]) == set(predecessor["model"]) | {"ranking_scope"}
    for name, value in predecessor["model"].items():
        if name != "candidate_id":
            assert design["model"][name] == value
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == predecessor[section]
    research = {item["url"]: item["use"] for item in design["research_basis"]}
    assert (
        "natural crypto market close"
        in research["https://proceedings.mlr.press/v267/liu25cb.html"]
    )


@pytest.mark.usefixtures("original_research_git")
def test_round25_design_is_historical_parameter_matched_and_globally_ranked() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN25, require_current=False)
    round23, _round23_sha256 = load_outcome_mixture_design(
        DESIGN23_V2, require_current=False
    )
    predecessor, _predecessor_sha256 = load_outcome_mixture_design(
        DESIGN24, require_current=False
    )

    assert design_sha256 == (
        "b6fda893c8b615e0aa754e733103ec6d65e41ba8c7bfefd1618add7780f0fe71"
    )
    assert design["round"] == 25
    assert design["implementation"]["commit"] == (
        "b8a2a38be90374e3fdf67a04e93773b28c32a766"
    )
    assert design["model"]["candidate_id"] == (
        "soft-mixture-of-experts-temporal-outcome-mixture"
    )
    assert design["model"]["representation_mode"] == "soft_mixture_of_experts"
    assert design["model"]["expert_count"] == 2
    assert design["model"]["router_balance_loss_weight"] == 0.02
    assert "ranking_scope" not in design["model"]
    assert screen._ROUND_CONTRACTS[25]["ranking_scope"] == "global_batch"
    assert screen._ROUND_CONTRACTS[25]["trainable_parameter_count"] == 146_974
    assert set(design["model"]) == set(round23["model"]) | {
        "representation_mode",
        "expert_count",
        "router_balance_loss_weight",
    }
    for name, value in round23["model"].items():
        if name != "candidate_id":
            assert design["model"][name] == value
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == predecessor[section]
    research = {item["url"]: item["use"] for item in design["research_basis"]}
    assert (
        "mechanism-level motivation rather than model validation"
        in research["https://proceedings.mlr.press/v267/liu25an.html"]
    )
    assert (
        "do not establish a high-frequency financial or after-cost edge"
        in research["https://proceedings.mlr.press/v238/ni24a.html"]
    )
    assert (
        "Recent non-peer-reviewed evidence"
        in research["https://arxiv.org/abs/2603.01820"]
    )


@pytest.mark.usefixtures("original_research_git")
def test_round26_design_is_historical_and_changes_only_expert_context() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN26, require_current=False)
    predecessor, _predecessor_sha256 = load_outcome_mixture_design(
        DESIGN25, require_current=False
    )

    assert design_sha256 == (
        "84112245cf1c6a7e93b678bdfea9f97e329772731bc2bdec97990773b6f92837"
    )
    assert design["round"] == 26
    assert design["implementation"]["commit"] == (
        "7375fc6bf77d59f68f1ff5d431ddadf9e48be8ab"
    )
    assert design["model"]["candidate_id"] == (
        "nested-multiscale-soft-expert-outcome-mixture"
    )
    assert design["model"]["expert_temporal_context_mode"] == ("nested_recent_full")
    assert set(design["model"]) == set(predecessor["model"]) | {
        "expert_temporal_context_mode"
    }
    for name, value in predecessor["model"].items():
        if name != "candidate_id":
            assert design["model"][name] == value
    assert screen._ROUND_CONTRACTS[26]["trainable_parameter_count"] == 146_974
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == predecessor[section]
    research = {item["url"]: item["use"] for item in design["research_basis"]}
    assert (
        "local detail and broader temporal dependencies"
        in research["https://openreview.net/forum?id=lJkOCMP2aW"]
    )
    assert (
        "fine and coarse temporal observations"
        in research["https://openreview.net/forum?id=7oLshfEIC2"]
    )
    assert (
        "do not validate the fixed 900-second net-return target"
        in research["https://arxiv.org/abs/2105.10430"]
    )


@pytest.mark.usefixtures("original_research_git")
def test_round27_design_is_historical_and_changes_only_the_horizon() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN27, require_current=False)
    predecessor, _predecessor_sha256 = load_outcome_mixture_design(
        DESIGN26, require_current=False
    )

    assert design_sha256 == (
        "466e23010e639b5535ee10a06ea0549512b4058dc97136077a8015d712211136"
    )
    assert design["round"] == 27
    assert design["implementation"]["commit"] == (
        "0a0d73d08750041f77015f30f347bfa512c1e7d2"
    )
    assert design["execution"]["horizon_seconds"] == 300
    assert design["barrier_targets"]["horizon_seconds"] == 300
    assert screen._ROUND_CONTRACTS[27]["horizon_seconds"] == 300
    assert design["model"]["candidate_id"] == (
        "300s-horizon-nested-soft-expert-outcome-mixture"
    )
    assert set(design["model"]) == set(predecessor["model"])
    for name, value in predecessor["model"].items():
        if name != "candidate_id":
            assert design["model"][name] == value
    for section in (
        "data",
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == predecessor[section]
    for section in ("execution", "barrier_targets"):
        assert set(design[section]) == set(predecessor[section])
        for name, value in predecessor[section].items():
            if name != "horizon_seconds":
                assert design[section][name] == value
    research = {item["url"]: item["use"] for item in design["research_basis"]}
    assert (
        "precommitted 300-second net-return target"
        in research["https://arxiv.org/abs/2105.10430"]
    )
    assert (
        "shorter fixed lifecycle as a falsifiable alignment change"
        in research["https://arxiv.org/abs/1409.2618"]
    )


@pytest.mark.usefixtures("original_research_git")
def test_round28_design_is_historical_and_changes_only_sampled_depth_inputs() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN28, require_current=False)
    baseline, _baseline_sha256 = load_outcome_mixture_design(
        DESIGN26, require_current=False
    )

    assert design_sha256 == (
        "1e2ba9a09a277587f96abd309d07d91ab61f6706ca715a4b3dca275bccd0df7d"
    )
    assert design["round"] == 28
    assert design["implementation"]["commit"] == (
        "a4a3c7f684c777558046ec00483c5da129fbbd62"
    )
    assert design["execution"]["horizon_seconds"] == 900
    assert design["barrier_targets"]["horizon_seconds"] == 900
    assert design["data"]["required_data_types"] == [
        "bookTicker",
        "trades",
        "bookDepth",
    ]
    assert design["predecessor_evidence"]["round"] == 27
    assert screen._ROUND_CONTRACTS[28]["feature_version"] == (
        "l1-tape-aggregate-depth-causal-v9"
    )
    assert screen._ROUND_CONTRACTS[28]["trainable_parameter_count"] == 148_910
    assert design["model"]["candidate_id"] == (
        "sampled-aggregate-depth-nested-soft-expert-outcome-mixture"
    )
    assert set(design["model"]) == set(baseline["model"])
    for name, value in baseline["model"].items():
        if name != "candidate_id":
            assert design["model"][name] == value
    assert set(design["data"]) == set(baseline["data"])
    for name, value in baseline["data"].items():
        if name != "required_data_types":
            assert design["data"][name] == value
    for section in (
        "execution",
        "barrier_targets",
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == baseline[section]
    research = {item["url"]: item["use"] for item in design["research_basis"]}
    official_basis = research["https://github.com/binance/binance-public-data"]
    assert "sampled cumulative depth/notional percentage bands" in official_basis
    assert "does not relabel them as a full event-level order book" in official_basis


@pytest.mark.usefixtures("original_research_git")
def test_round29_historical_design_changes_only_the_horizon() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN29, require_current=False)
    baseline, _baseline_sha256 = load_outcome_mixture_design(
        DESIGN26, require_current=False
    )

    assert design_sha256 == (
        "d76f65e2653449df40e263e98718ffea365f292e569694b0349d85c884e39163"
    )
    assert design["round"] == 29
    assert design["implementation"]["commit"] == (
        "2174b7f86bdf26b1ab09313e71e62eb1a94fc45b"
    )
    assert design["execution"]["horizon_seconds"] == 1_800
    assert design["barrier_targets"]["horizon_seconds"] == 1_800
    assert design["data"]["required_data_types"] == ["bookTicker", "trades"]
    assert design["predecessor_evidence"] == screen._ROUND_CONTRACTS[29]["predecessor"]
    assert screen._ROUND_CONTRACTS[29]["feature_version"] == "l1-tape-causal-v8"
    assert screen._ROUND_CONTRACTS[29]["trainable_parameter_count"] == 146_974
    assert design["model"]["candidate_id"] == (
        "1800s-horizon-nested-soft-expert-outcome-mixture"
    )
    assert set(design["model"]) == set(baseline["model"])
    for name, value in baseline["model"].items():
        if name != "candidate_id":
            assert design["model"][name] == value
    assert design["data"] == baseline["data"]
    for section in (
        "runtime_resources",
        "event_sampler",
        "training",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == baseline[section]
    for section in ("execution", "barrier_targets"):
        assert set(design[section]) == set(baseline[section])
        for name, value in baseline[section].items():
            if name != "horizon_seconds":
                assert design[section][name] == value
    research = {item["url"]: item["use"] for item in design["research_basis"]}
    assert (
        "do not validate the precommitted 1800-second net-return target"
        in research["https://arxiv.org/abs/2105.10430"]
    )
    assert (
        "neither selects 1800 seconds nor establishes profitability"
        in research["https://arxiv.org/abs/1409.2618"]
    )
    assert (
        "reported returns are not imported as validation"
        in research["https://doi.org/10.2139/ssrn.6795938"]
    )


@pytest.mark.usefixtures("original_research_git")
def test_round30_revision1_design_is_historical_and_changes_only_the_model_family() -> (
    None
):
    design, design_sha256 = load_outcome_mixture_design(DESIGN30, require_current=False)
    baseline, _baseline_sha256 = load_outcome_mixture_design(
        DESIGN26, require_current=False
    )
    contract = screen._ROUND_CONTRACTS[30]

    assert design_sha256 == (
        "535b11675c6c2c8563d0157b340a63d22576df932a6a40421026a08f5d357d42"
    )
    assert design["round"] == 30
    assert design["implementation"]["commit"] == (
        "55c429e6f5960497b8615d31e52905dd3907f54b"
    )
    assert design["predecessor_evidence"] == contract["predecessors"][1]
    assert design["model"] == contract["model"]
    assert design["training"] == contract["training"]
    assert contract["trainer"] == "lightgbm_hurdle"
    assert contract["feature_version"] == "l1-tape-causal-v8"
    assert contract["booster_count_per_member"] == 10
    assert design["execution"]["horizon_seconds"] == 900
    assert design["barrier_targets"]["horizon_seconds"] == 900
    assert design["data"]["required_data_types"] == ["bookTicker", "trades"]
    assert design["runtime_resources"]["training_data_mode"] == (
        "bounded_host_table_opencl_histogram"
    )
    assert design["runtime_resources"]["compute_backend"] == "directml"
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "event_sampler",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert design[section] == baseline[section]
    for name, value in baseline["runtime_resources"].items():
        if name != "training_data_mode":
            assert design["runtime_resources"][name] == value
    implementation_paths = {item["path"] for item in design["implementation"]["files"]}
    assert len(implementation_paths) == len(design["implementation"]["files"])
    assert "src/simple_ai_trading/microstructure_outcome_lightgbm.py" in (
        implementation_paths
    )
    assert "src/simple_ai_trading/probability_calibration.py" in implementation_paths
    assert "src/simple_ai_trading/lightgbm_backend.py" in implementation_paths
    research = {item["url"]: item["use"] for item in design["research_basis"]}
    assert (
        "do not establish a financial or after-cost edge"
        in research[
            "https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html"
        ]
    )
    assert (
        "reported returns are not imported as validation"
        in research["https://arxiv.org/abs/2606.00060"]
    )
    assert (
        "makes no distributional calibration claim"
        in research["https://doi.org/10.3982/ECTA7880"]
    )


@pytest.mark.usefixtures("original_research_git")
def test_round30_revision2_archived_design_preserves_exact_types() -> None:
    design, design_sha256 = load_outcome_mixture_design(DESIGN30_V2)
    revision1, _revision1_sha256 = load_outcome_mixture_design(
        DESIGN30, require_current=False
    )
    baseline, _baseline_sha256 = load_outcome_mixture_design(
        DESIGN26, require_current=False
    )
    contract = screen._ROUND_CONTRACTS[30]

    assert design_sha256 == (
        "2adfba2a377666e204b22d926d3d757a6b3c1a20d58c67a3455dabfedbad9623"
    )
    assert design["design_revision"] == 2
    assert design["implementation"]["commit"] == (
        "ea18acbca8244002d0e5c6910d793e303126502b"
    )
    assert design["predecessor_evidence"] == contract["predecessors"][2]
    assert design["model"] == revision1["model"] == contract["model"]
    assert design["training"] == revision1["training"] == contract["training"]
    for section in (
        "data",
        "execution",
        "barrier_targets",
        "event_sampler",
        "threshold_policy",
        "risk_profiles",
        "evaluation",
        "reserved_terminal",
    ):
        assert json.dumps(
            design[section], sort_keys=True, separators=(",", ":")
        ) == json.dumps(baseline[section], sort_keys=True, separators=(",", ":"))
    assert isinstance(design["execution"]["taker_fee_bps_per_side"], float)
    assert isinstance(design["barrier_targets"]["maximum_stop_bps"], float)
    assert isinstance(
        design["risk_profiles"][0]["calibration_gates"]["maximum_drawdown_bps"],
        float,
    )


def test_round30_current_gate_requires_original_source_checkout(
    use_archived_implementation,
) -> None:
    with pytest.raises(
        ValueError, match="implementation binding failed|implementation changed"
    ):
        load_outcome_mixture_design(DESIGN30_V2, require_current=True)
    binding = json.loads(DESIGN30_V2.read_text(encoding="utf-8"))["implementation"]
    use_archived_implementation(screen, binding)
    design, _ = load_outcome_mixture_design(DESIGN30_V2, require_current=True)
    assert design["implementation"] == binding


def test_round30_revision2_rejects_numeric_type_drift(tmp_path: Path) -> None:
    payload = json.loads(DESIGN30_V2.read_text(encoding="utf-8"))
    assert isinstance(payload["barrier_targets"]["maximum_stop_bps"], float)
    payload["barrier_targets"]["maximum_stop_bps"] = 60
    canonical = dict(payload)
    canonical.pop("design_sha256")
    payload["design_sha256"] = hashlib.sha256(
        json.dumps(
            canonical,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()
    source = tmp_path / "numeric-type-drift.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="shared JSON type contract drifted"):
        load_outcome_mixture_design(source, require_current=False)


@pytest.mark.parametrize(
    ("section", "field", "value", "match"),
    [
        (
            "runtime_resources",
            "training_data_mode",
            "bounded_device_preload_when_below_512MiB",
            "shared safety contract drifted",
        ),
        (
            "runtime_resources",
            "compute_backend",
            "cpu",
            "shared safety contract drifted",
        ),
        ("execution", "total_latency_ms", 751, "shared safety contract drifted"),
        ("barrier_targets", "horizon_seconds", 901, "shared safety contract drifted"),
        ("model", "num_leaves", 48, "model contract drifted"),
        (
            "training",
            "calibration_role",
            "unpurged_early_stop",
            "design contract is invalid",
        ),
    ],
)
@pytest.mark.usefixtures("original_research_git")
def test_round30_design_rejects_runtime_model_or_training_drift(
    tmp_path: Path,
    section: str,
    field: str,
    value: object,
    match: str,
) -> None:
    payload = json.loads(DESIGN30.read_text(encoding="utf-8"))
    payload[section][field] = value
    canonical = dict(payload)
    canonical.pop("design_sha256")
    payload["design_sha256"] = hashlib.sha256(
        json.dumps(
            canonical,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()
    source = tmp_path / "unsafe-round30-design.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        load_outcome_mixture_design(source, require_current=False)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("data", "required_data_types", ["bookTicker", "trades"]),
        (
            "data",
            "required_data_types",
            ["bookTicker", "bookDepth", "trades"],
        ),
        ("execution", "horizon_seconds", 300),
        ("execution", "taker_fee_bps_per_side", 4.0),
    ],
)
def test_round28_depth_override_rejects_source_or_safety_drift(
    tmp_path: Path, section: str, field: str, value: object
) -> None:
    payload = json.loads(DESIGN28.read_text(encoding="utf-8"))
    payload[section][field] = value
    canonical = dict(payload)
    canonical.pop("design_sha256")
    payload["design_sha256"] = hashlib.sha256(
        json.dumps(
            canonical,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()
    source = tmp_path / "unsafe-depth-design.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="shared safety contract drifted"):
        load_outcome_mixture_design(source, require_current=False)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("execution", "total_latency_ms", 751),
        ("execution", "horizon_seconds", 301),
        ("barrier_targets", "horizon_seconds", 301),
        ("barrier_targets", "minimum_stop_bps", 17.0),
    ],
)
def test_round27_horizon_override_rejects_other_safety_drift(
    tmp_path: Path, section: str, field: str, value: object
) -> None:
    payload = json.loads(DESIGN27.read_text(encoding="utf-8"))
    payload[section][field] = value
    canonical = dict(payload)
    canonical.pop("design_sha256")
    payload["design_sha256"] = hashlib.sha256(
        json.dumps(
            canonical,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()
    source = tmp_path / "unsafe-horizon-design.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="shared safety contract drifted"):
        load_outcome_mixture_design(source, require_current=False)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("data", "required_data_types", ["bookTicker", "trades", "bookDepth"]),
        ("execution", "total_latency_ms", 751),
        ("execution", "horizon_seconds", 1_801),
        ("barrier_targets", "horizon_seconds", 1_801),
        ("barrier_targets", "minimum_stop_bps", 17.0),
    ],
)
def test_round29_horizon_override_rejects_data_or_safety_drift(
    tmp_path: Path, section: str, field: str, value: object
) -> None:
    payload = json.loads(DESIGN29.read_text(encoding="utf-8"))
    payload[section][field] = value
    canonical = dict(payload)
    canonical.pop("design_sha256")
    payload["design_sha256"] = hashlib.sha256(
        json.dumps(
            canonical,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()
    source = tmp_path / "unsafe-round29-design.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="shared safety contract drifted"):
        load_outcome_mixture_design(source, require_current=False)


@pytest.mark.usefixtures("original_research_git")
def test_profile_evaluation_calls_the_sealed_threshold_api(monkeypatch) -> None:
    design, _design_sha256 = load_outcome_mixture_design(DESIGN, require_current=False)
    score = SimpleNamespace(eligible=np.zeros(4, dtype=bool))
    selection = SimpleNamespace(
        accepted=False,
        threshold_bps=None,
        asdict=lambda: {"accepted": False, "threshold_bps": None},
    )
    trace = SimpleNamespace(
        metrics=SimpleNamespace(trades=0, total_net_bps=0.0),
        asdict=lambda: {"metrics": {"trades": 0, "total_net_bps": 0.0}},
    )
    calls: list[tuple[tuple[float, ...], tuple[int, ...], object, float]] = []

    monkeypatch.setattr(screen, "derive_action_scores", lambda *_args: score)

    def select(
        _dataset,
        _targets,
        _score,
        *,
        quantiles,
        expected_days,
        gates,
        drawdown_penalty,
    ):
        calls.append((quantiles, expected_days, gates, drawdown_penalty))
        return selection

    monkeypatch.setattr(screen, "select_barrier_threshold", select)
    monkeypatch.setattr(screen, "_empty_profile_trace", lambda *_args, **_kwargs: trace)

    results, survivors = screen._evaluate_profiles(
        design=design,
        dataset=object(),
        targets=object(),
        calibration_prediction=object(),
        policy_prediction=object(),
        progress=lambda *_args, **_kwargs: None,
    )

    assert len(results) == 3
    assert survivors == []
    assert len(calls) == 3
    assert all(call[0] == (0.5, 0.7, 0.85, 0.95) for call in calls)
    assert all(call[3] == 0.5 for call in calls)


def test_router_diagnostics_report_allocation_concentration_and_entropy() -> None:
    prediction = SimpleNamespace(
        rows=4,
        long_router_weights=np.asarray(
            [[0.8, 0.2], [0.7, 0.3], [0.4, 0.6], [0.1, 0.9]]
        ),
        short_router_weights=np.asarray(
            [[0.5, 0.5], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8]]
        ),
    )

    diagnostics = screen._router_diagnostics(prediction)

    assert diagnostics is not None
    assert diagnostics["expert_count"] == 2
    np.testing.assert_allclose(
        diagnostics["long"]["mean_expert_allocation"], [0.5, 0.5]
    )
    np.testing.assert_allclose(
        diagnostics["long"]["dominant_expert_row_fraction"], [0.5, 0.5]
    )
    assert 0.0 < diagnostics["long"]["mean_normalized_routing_entropy"] < 1.0
    assert (
        screen._router_diagnostics(
            SimpleNamespace(rows=4, long_router_weights=None, short_router_weights=None)
        )
        is None
    )
    with pytest.raises(ValueError, match="incomplete"):
        screen._router_diagnostics(
            SimpleNamespace(
                rows=4,
                long_router_weights=prediction.long_router_weights,
                short_router_weights=None,
            )
        )
