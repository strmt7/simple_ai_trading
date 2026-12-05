from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "docs/model-research/action-value"
ARTIFACT = RESEARCH / (
    "round-074-v136-directml-pretraining-host-preflight-2026-08-10.json"
)
MODEL_DESIGN = RESEARCH / "round-074-event-sequence-model-design-v136.json"
PROBE = ROOT / "tools/probe_round74_v136_pretraining_directml.py"
FROZEN_PROBE = RESEARCH / "evidence/round-074-v136-probe-source.py.txt"
FROZEN_SOURCE_REVISION = "cfb54173f1a3b91d2312b9c5f0b2bda7bd620fd8"
FILE_SHA256 = "95d4c9416c80f1232e54241c012f57ee5303a0cadd5cc1ce0cd51f04a802eef6"
PREFLIGHT_SHA256 = "ee63e32cb6b20c2f65bfb6c3567773c21366481fd2746fdcc95c0606b18946fe"
CURRENT_PROBE_SHA256 = (
    "d9e77e09d585fa312be5f2bc895ed8a7e86efe1f53dd75a7db469c03cd88fa26"
)


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
    ).hexdigest()


def _canonical_source_bytes_sha256(content: bytes) -> str:
    return hashlib.sha256(
        content.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    ).hexdigest()


def _canonical_file_sha256(path: Path) -> str:
    return _canonical_source_bytes_sha256(path.read_bytes())


def _frozen_source_sha256(filename: str) -> str:
    # Resolve the exact retained source object, not the changing release worktree.
    # The historical receipt cannot qualify subsequent source revisions.
    content = subprocess.run(
        [
            "git",
            "cat-file",
            "blob",
            f"{FROZEN_SOURCE_REVISION}:src/simple_ai_trading/{filename}",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
        timeout=15,
    ).stdout
    return _canonical_source_bytes_sha256(content)


def _strings(value: object) -> list[str]:
    if isinstance(value, dict):
        return [item for child in value.values() for item in _strings(child)]
    if isinstance(value, list):
        return [item for child in value for item in _strings(child)]
    return [value] if isinstance(value, str) else []


def test_round74_v136_directml_preflight_is_self_hashed_and_source_bound() -> None:
    assert hashlib.sha256(ARTIFACT.read_bytes()).hexdigest() == FILE_SHA256
    value = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    canonical = dict(value)
    claimed = canonical.pop("preflight_sha256")
    assert claimed == PREFLIGHT_SHA256
    assert claimed == _canonical_sha256(canonical)
    sources = value["source_binding"]
    assert sources["model_design_file_sha256"] == _canonical_file_sha256(MODEL_DESIGN)
    for filename in (
        "impact_absorption_event_pretraining.py",
        "impact_absorption_event_model.py",
        "impact_absorption_event_features.py",
        "distributional_tcn_model.py",
    ):
        assert sources[filename] == _frozen_source_sha256(filename)
    assert sources["probe_round74_v136_pretraining_directml.py"] == (
        _canonical_file_sha256(FROZEN_PROBE)
    )
    assert _canonical_file_sha256(PROBE) == CURRENT_PROBE_SHA256
    assert ast.dump(ast.parse(PROBE.read_text(encoding="utf-8"))) == ast.dump(
        ast.parse(FROZEN_PROBE.read_text(encoding="utf-8"))
    )
    assert not any(Path(text).is_absolute() for text in _strings(value))


def test_round74_v136_directml_preflight_covers_every_production_view() -> None:
    value = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    assert value["status"] == (
        "passed_target_free_directml_forward_backward_optimizer_probe"
    )
    assert value["backend"]["kind"] == "directml"
    assert value["backend"]["accelerated"] is True
    assert value["backend"]["vendor"] == "AMD Radeon RX 9070 XT"
    assert value["backend"]["cpu_fallback_warning_count"] == 0
    assert value["backend"]["warning_count"] == 0
    protocol = value["protocol"]
    assert protocol["candidate_ids"] == [
        "causal_event_tcn",
        "causal_event_attention",
    ]
    assert protocol["feature_views"] == [
        "clock_neutral",
        "full",
        "market_state_clock_neutral",
        "market_state_with_clock",
    ]
    assert protocol["candidate_feature_view_combinations"] == 8
    assert protocol["objective_schema_version"] == (
        "round-074-causal-next-event-pretraining-v5"
    )
    assert protocol["continuous_loss_dimensions"] == (
        "unmasked_continuous_features_only"
    )
    assert protocol["masked_target_policy"] == ("exclude_from_loss_not_zero_impute")
    results = value["results"]
    assert len(results) == 8
    assert {(result["candidate_id"], result["feature_view"]) for result in results} == {
        (candidate, feature_view)
        for candidate in protocol["candidate_ids"]
        for feature_view in protocol["feature_views"]
    }
    for result in results:
        assert result["active_continuous_output_count"] >= 1
        assert result["active_perturbation_minimum_loss_delta"] > 0.0
        assert result["all_optimized_gradients_finite"] is True
        assert result["gradient_norm_before_clip"] > 0.0
        assert result["optimizer_step_completed"] is True
        if result["masked_perturbation_applicable"]:
            assert result["masked_continuous_output_count"] >= 1
            assert result["masked_perturbation_max_abs_loss_delta"] == 0.0
        else:
            assert result["feature_view"] == "full"
            assert result["masked_perturbation_max_abs_loss_delta"] is None
    assert value["evidence_boundary"] == {
        "ai_uplift_tested": False,
        "database_opened": False,
        "financial_edge_tested": False,
        "market_data_used": False,
        "model_selection_output_used": False,
        "predictive_accuracy_tested": False,
        "profitability_claim": False,
        "realized_financial_target_used": False,
        "trading_authority": False,
    }
