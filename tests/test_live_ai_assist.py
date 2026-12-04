from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from simple_ai_trading.advanced_model import (
    advanced_feature_signature,
    default_config_for,
)
from simple_ai_trading.autonomous import (
    AutonomousConfig,
    Decision,
    _close_to_trade,
    _entry_gate,
    _open_position_from_decision,
)
from simple_ai_trading.live_ai_assist import (
    AIAssistedDecisionFunction,
    AsyncLiveAIEntryReviewer,
    LiveAIEntryDecision,
    OllamaLiveAIEntryProvider,
    _parse_provider_decision,
    build_live_ai_entry_case,
    minimum_exact_case_window_seconds,
)
from simple_ai_trading import live_ai_assist as live_ai_assist_module
from simple_ai_trading.positions import PositionsStore
from simple_ai_trading.types import RuntimeConfig, StrategyConfig
from simple_ai_trading.objective import get_objective


_DIGEST = "a" * 64
_MODEL_NAME = "qwen3:8b"
_METADATA_DIGEST = "c" * 64
_PARAMETER_COUNT = 8_200_000_000
_PARAMETER_SIZE = "8.2B"
_FINGERPRINT = "b" * 64
_FEATURE_SIGNATURE = advanced_feature_signature(
    replace(
        default_config_for("conservative", StrategyConfig().enabled_features),
        label_threshold=0.0015,
        label_stop_threshold=0.0015,
    )
)


def _model_identity_kwargs() -> dict[str, object]:
    return {
        "model_name": _MODEL_NAME,
        "model_metadata_sha256": _METADATA_DIGEST,
        "model_parameter_count": _PARAMETER_COUNT,
        "model_parameter_size": _PARAMETER_SIZE,
    }


def test_exact_case_window_accounts_for_submission_and_revisit_polls() -> None:
    assert (
        minimum_exact_case_window_seconds(
            poll_seconds=30.0,
            provider_timeout_seconds=10.0,
        )
        == 60.0
    )
    assert (
        minimum_exact_case_window_seconds(
            poll_seconds=10.0,
            provider_timeout_seconds=45.0,
        )
        == 60.0
    )
    with pytest.raises(ValueError, match="poll interval"):
        minimum_exact_case_window_seconds(
            poll_seconds=0.0,
            provider_timeout_seconds=10.0,
        )
    with pytest.raises(ValueError, match="provider timeout"):
        minimum_exact_case_window_seconds(
            poll_seconds=1.0,
            provider_timeout_seconds=float("nan"),
        )


def _approval_strategy() -> StrategyConfig:
    return StrategyConfig(
        taker_fee_bps=4.0,
        slippage_bps=2.0,
        max_spread_bps=5.0,
    )


def _payoff_proposal_evidence() -> dict[str, object]:
    return {
        "schema_version": "active-after-cost-payoff-evidence-v1",
        "available": True,
        "proposal_side": "LONG",
        "proposal_support_count": 1,
        "validated_support_count": 1,
        "minimum_supporting_validation_rows": 80,
        "minimum_supporting_validation_after_cost_edge_bps": 2.5,
        "proposal_value_weight_coverage": 1.0,
        "weighted_proposal_expected_after_cost_bps": 3.2,
    }


def _approval_evidence() -> dict[str, object]:
    return {
        "signal": {"after_cost_margin_bps": 3.2},
        "proposal": {"after_cost_payoff": _payoff_proposal_evidence()},
        "cost_model": {
            "configured_round_trip_cost_floor_bps": 13.0,
            "model_gross_label_barrier_bps": 15.0,
        },
        "model_validation": {
            "available": True,
            "probability_calibration": {
                "sample_count": 128,
                "brier_after": 0.20,
                "ece_after": 0.10,
            },
            "selection_risk": {"passed": True, "effective_trials": 24},
            "labeling": {
                "available": True,
                "gross_label_barrier_bps": 15.0,
            },
            "terminal_holdout": {
                "passed": True,
                "accepted": True,
                "liquidation_events": 0,
                "mean_after_cost_sample_return_bps": 2.0,
                "bootstrap_lower_mean_return": 0.0001,
                "market_edge": {
                    "accepted": True,
                    "sample_count": 40,
                    "minimum_sample_count": 6,
                    "financial_sanity_allowed": True,
                },
            },
            "execution_validation": {
                "passed": True,
                "walk_forward_passed": True,
                "stress_passed": True,
                "temporal_passed": True,
                "portfolio_passed": True,
                "microstructure_passed": True,
                "microstructure_seconds": 1_728_000,
                "microstructure_sequence_gaps": 0,
            },
        },
    }


def _validated_model_artifact() -> SimpleNamespace:
    return SimpleNamespace(
        model_family="advanced_logistic",
        model_selected_candidate="candidate-a",
        feature_signature=_FEATURE_SIGNATURE,
        probability_calibration_size=128,
        probability_log_loss_after=0.50,
        probability_brier_after=0.20,
        probability_ece_after=0.10,
        selection_risk={
            "passed": True,
            "effective_trials": 24,
            "deflated_score": 0.12,
            "terminal_holdout": {
                "passed": True,
                "result": {
                    "accepted": True,
                    "closed_trades": 40,
                    "realized_pnl": 12.0,
                    "max_drawdown": 0.03,
                    "total_fees": 5.0,
                    "edge_vs_buy_hold": 8.0,
                    "liquidation_events": 0,
                    "market_edge": {
                        "accepted": True,
                        "sample_count": 40,
                        "min_sample_count": 6,
                        "mean_sample_return": 0.0002,
                        "bootstrap_lower_mean_return": 0.0001,
                        "sign_test_p_value": 0.02,
                        "max_sign_test_p_value": 0.30,
                        "profit_factor": 1.4,
                        "min_profit_factor": 1.0,
                        "downside_return_risk_ratio": 0.8,
                        "min_downside_return_risk_ratio": 0.45,
                        "financial_sanity_allowed": True,
                    },
                },
            },
        },
        execution_validation={
            "passed": True,
            "walk_forward_gate": {
                "passed": True,
                "fold_count": 3,
                "worst_realized_pnl": 1.0,
                "worst_max_drawdown": 0.02,
            },
            "stress": {"accepted": True},
            "temporal_robustness": {"accepted": True},
            "portfolio": {"accepted": True},
            "data_coverage": {
                "used_duration_years": 2.0,
                "coverage_ratio": 1.0,
                "gap_count": 0,
            },
            "microstructure_replay": {
                "passed": True,
                "captured_seconds": 1_728_000,
                "sequence_gap_count": 0,
            },
        },
        predict_payoff_evidence=lambda _features, *, proposed_side: {
            **_payoff_proposal_evidence(),
            "proposal_side": proposed_side,
        },
    )


def _case(*, observed_at_ms: int = 1_000, model_digest: str = _DIGEST):
    return build_live_ai_entry_case(
        symbol="BTCUSDC",
        market_type="futures",
        interval="15m",
        observed_at_ms=observed_at_ms,
        proposed_side="LONG",
        ml_confidence=0.72,
        maximum_risk_multiplier=0.4,
        **_model_identity_kwargs(),
        model_digest=model_digest,
        terminal_model_fingerprint=_FINGERPRINT,
        evidence=_approval_evidence(),
    )


def _approval() -> LiveAIEntryDecision:
    return LiveAIEntryDecision(
        action="approve",
        risk_multiplier=0.4,
        confidence=0.8,
        reason_codes=("edge_after_costs", "liquidity_acceptable"),
        summary="After-cost edge and liquidity evidence are coherent.",
        valid=True,
        response_sha256="c" * 64,
        observed_model_digest=_DIGEST,
        model_residency_status="gpu_resident",
        prompt_tokens=100,
        output_tokens=20,
    )


def _wait_for_review(reviewer: AsyncLiveAIEntryReviewer, case, expected: str):
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        review = reviewer.review(case)
        if review.status == expected:
            return review
        time.sleep(0.005)
    pytest.fail(f"AI review did not reach {expected}")


def test_case_identity_is_deterministic_and_tamper_evident() -> None:
    first = _case()
    second = _case()
    assert first.case_id == second.case_id

    tampered = object.__new__(type(first))
    object.__setattr__(tampered, "case_id", first.case_id)
    for name, value in first.__dict__.items():
        if name != "case_id":
            object.__setattr__(tampered, name, value)
    object.__setattr__(tampered, "ml_confidence", 0.99)
    with pytest.raises(ValueError, match="identity mismatch"):
        tampered.validated()

    metadata_tampered = replace(first, model_metadata_sha256="d" * 64)
    with pytest.raises(ValueError, match="identity mismatch"):
        metadata_tampered.validated()

    with pytest.raises(ValueError, match="model identity"):
        replace(first, model_parameter_count=8_200_000_000.5).validated()


def test_assisted_decision_rejects_unvalidated_model_identity() -> None:
    invalid_identity = _model_identity_kwargs()
    invalid_identity["model_parameter_size"] = "8.2B\nforged"

    with pytest.raises(ValueError, match="model parameter identity"):
        AIAssistedDecisionFunction(
            lambda *_args: None,
            SimpleNamespace(),  # type: ignore[arg-type]
            **invalid_identity,
            model_digest=_DIGEST,
            terminal_model_fingerprint=_FINGERPRINT,
        )


def test_provider_parser_is_exact_and_semantically_fail_closed() -> None:
    content = json.dumps(
        {
            "action": "approve",
            "risk_multiplier": 0.4,
            "confidence": 0.8,
            "reason_codes": ["edge_after_costs"],
            "summary": "Evidence covers modeled cost.",
        }
    )
    response = {
        "model": "qwen3:14b",
        "done": True,
        "done_reason": "stop",
        "message": {"content": content},
        "prompt_eval_count": 3968,
        "eval_count": 128,
    }
    parsed = _parse_provider_decision(
        json.dumps(response).encode("utf-8"), expected_model="qwen3:14b"
    )
    assert parsed.action == "approve"
    assert parsed.risk_multiplier == 0.4
    assert (parsed.prompt_tokens, parsed.output_tokens) == (3968, 128)

    invalid_contents = (
        content.replace('"action": "approve"', '"action": "APPROVE"'),
        content.replace('"summary":', '"extra": 1, "summary":'),
        content.replace(
            '"action": "approve"',
            '"action": "veto", "action": "approve"',
        ),
        content.replace('"risk_multiplier": 0.4', '"risk_multiplier": 1.1'),
        content.replace('"edge_after_costs"', '"model_uncertainty"'),
    )
    for invalid in invalid_contents:
        with pytest.raises(ValueError):
            _parse_provider_decision(
                json.dumps({**response, "message": {"content": invalid}}).encode(
                    "utf-8"
                ),
                expected_model="qwen3:14b",
            )


@pytest.mark.parametrize(
    "done, reason",
    [
        (True, "length"),
        (True, "error"),
        (True, "unknown"),
        (True, "STOP"),
        (True, ""),
        (True, None),
        (True, False),
        (True, 1),
        (True, "missing"),
        (False, "stop"),
        (1, "stop"),
    ],
)
def test_provider_parser_rejects_non_natural_completion(
    done: object, reason: object
) -> None:
    payload = {
        "model": "qwen3:14b",
        "done": done,
        "done_reason": reason,
        "message": {
            "content": json.dumps(
                {
                    "action": "approve",
                    "risk_multiplier": 0.4,
                    "confidence": 0.8,
                    "reason_codes": ["edge_after_costs"],
                    "summary": "Syntactically complete but unqualified response.",
                }
            )
        },
    }
    if reason == "missing":
        payload.pop("done_reason")
    with pytest.raises(ValueError, match="incomplete|natural completion"):
        _parse_provider_decision(
            json.dumps(payload).encode("utf-8"), expected_model="qwen3:14b"
        )


def test_approval_requires_bound_after_cost_model_evidence() -> None:
    unsupported = build_live_ai_entry_case(
        symbol="BTCUSDC",
        market_type="futures",
        interval="15m",
        observed_at_ms=1_000,
        proposed_side="LONG",
        ml_confidence=0.72,
        maximum_risk_multiplier=0.4,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
        evidence={"cost_model": {}},
    )

    with pytest.raises(ValueError, match="bound model evidence"):
        _approval().validated_for(unsupported)


def test_approval_requires_current_validated_after_cost_edge() -> None:
    evidence = _approval_evidence()
    payoff = evidence["proposal"]["after_cost_payoff"]
    payoff["weighted_proposal_expected_after_cost_bps"] = -0.1
    unsupported = build_live_ai_entry_case(
        symbol="BTCUSDC",
        market_type="futures",
        interval="15m",
        observed_at_ms=1_000,
        proposed_side="LONG",
        ml_confidence=0.72,
        maximum_risk_multiplier=0.4,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
        evidence=evidence,
    )

    with pytest.raises(ValueError, match="bound model evidence"):
        _approval().validated_for(unsupported)


def test_approval_accepts_current_meta_bucket_with_positive_block_bound() -> None:
    evidence = _approval_evidence()
    evidence.pop("proposal")
    evidence["meta_label"] = {
        "enabled": True,
        "evidence_schema_version": "meta-label-after-cost-v3",
        "action": "take",
        "validation_minimum_sample_count": 30,
        "validation_sample_count": 36,
        "validation_minimum_precision": 0.60,
        "validation_precision": 0.75,
        "expected_after_cost_return": 0.002,
        "expected_after_cost_pnl_quote": 24.0,
        "validation_bootstrap_samples": 2_000,
        "validation_bootstrap_confidence": 0.95,
        "validation_bootstrap_block_length": 6,
        "validation_bootstrap_lower_after_cost_return": 0.0004,
    }
    case = build_live_ai_entry_case(
        symbol="BTCUSDC",
        market_type="futures",
        interval="15m",
        observed_at_ms=1_000,
        proposed_side="LONG",
        ml_confidence=0.72,
        maximum_risk_multiplier=0.4,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
        evidence=evidence,
    )

    assert _approval().validated_for(case).action == "approve"


def test_model_validation_summary_is_compact_and_unit_explicit() -> None:
    artifact = _validated_model_artifact()

    evidence = live_ai_assist_module._model_validation_evidence(artifact)

    assert evidence["terminal_holdout"]["mean_after_cost_sample_return_bps"] == 2.0
    assert evidence["execution_validation"]["microstructure_seconds"] == 1_728_000
    assert len(json.dumps(evidence, separators=(",", ":"))) < 2_500


def test_ineligible_model_evidence_never_consumes_provider_tokens(
    tmp_path: Path,
) -> None:
    provider_calls: list[str] = []

    def provider(case):
        provider_calls.append(case.case_id)
        return _approval()

    reviewer = AsyncLiveAIEntryReviewer(
        provider,
        audit_path=tmp_path / "ai-entry.jsonl",
    )

    def base_decision(*_args):
        return Decision(
            side="LONG",
            confidence=0.72,
            mark_price=100.0,
            observed_at_ms=1_000,
        )

    assisted = AIAssistedDecisionFunction(
        base_decision,
        reviewer,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
    )

    decision = assisted(
        None,
        RuntimeConfig(symbol="BTCUSDC", market_type="futures", interval="15m"),
        _approval_strategy(),
        None,
    )

    assert decision.ai_assist_status == "shadow_failure"
    assert decision.ai_assist_action == "veto"
    assert "deterministic model evidence" in decision.ai_assist_reason
    assert provider_calls == []
    assert assisted.close(1.0)


@pytest.mark.parametrize(
    ("expected_return", "expected_pnl", "bootstrap_lower"),
    [
        (-0.001, -2.0, 0.0001),
        (0.002, 24.0, 0.0),
    ],
)
def test_invalid_meta_label_bucket_never_consumes_provider_tokens(
    tmp_path: Path,
    expected_return: float,
    expected_pnl: float,
    bootstrap_lower: float,
) -> None:
    provider_calls: list[str] = []
    reviewer = AsyncLiveAIEntryReviewer(
        lambda case: provider_calls.append(case.case_id) or _approval(),
        audit_path=tmp_path / "ai-entry.jsonl",
    )

    def base_decision(*_args):
        return Decision(
            side="LONG",
            confidence=0.72,
            mark_price=100.0,
            observed_at_ms=1_000,
            model_features=(0.1,),
            meta_label_enabled=True,
            meta_label_evidence_schema_version="meta-label-after-cost-v3",
            meta_label_action="take",
            meta_label_validation_minimum_sample_count=30,
            meta_label_validation_minimum_precision=0.60,
            meta_label_validation_sample_count=36,
            meta_label_validation_precision=0.75,
            meta_label_expected_after_cost_return=expected_return,
            meta_label_expected_after_cost_pnl=expected_pnl,
            meta_label_validation_bootstrap_samples=2_000,
            meta_label_validation_bootstrap_confidence=0.95,
            meta_label_validation_bootstrap_block_length=6,
            meta_label_validation_bootstrap_lower_after_cost_return=(bootstrap_lower),
        )

    base_decision._model_artifact = _validated_model_artifact()
    assisted = AIAssistedDecisionFunction(
        base_decision,
        reviewer,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
    )

    decision = assisted(
        None,
        RuntimeConfig(symbol="BTCUSDC", market_type="futures", interval="15m"),
        _approval_strategy(),
        None,
    )

    assert decision.ai_assist_status == "shadow_failure"
    assert decision.ai_assist_action == "veto"
    assert provider_calls == []
    assert assisted.close(1.0)


def test_nonpositive_current_payoff_never_consumes_provider_tokens(
    tmp_path: Path,
) -> None:
    provider_calls: list[str] = []
    reviewer = AsyncLiveAIEntryReviewer(
        lambda case: provider_calls.append(case.case_id) or _approval(),
        audit_path=tmp_path / "ai-entry.jsonl",
    )
    model_artifact = _validated_model_artifact()
    negative_payoff = _payoff_proposal_evidence()
    negative_payoff["weighted_proposal_expected_after_cost_bps"] = -0.1
    model_artifact.predict_payoff_evidence = lambda _features, *, proposed_side: {
        **negative_payoff,
        "proposal_side": proposed_side,
    }

    def base_decision(*_args):
        return Decision(
            side="LONG",
            confidence=0.72,
            mark_price=100.0,
            observed_at_ms=1_000,
            model_features=(0.1,),
        )

    base_decision._model_artifact = model_artifact
    assisted = AIAssistedDecisionFunction(
        base_decision,
        reviewer,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
    )
    decision = assisted(
        None,
        RuntimeConfig(symbol="BTCUSDC", market_type="futures", interval="15m"),
        _approval_strategy(),
        None,
    )

    assert decision.ai_assist_status == "shadow_failure"
    assert decision.ai_assist_action == "veto"
    assert provider_calls == []
    assert assisted.close(1.0)


def test_supplied_payoff_evidence_must_match_promoted_model(
    tmp_path: Path,
) -> None:
    provider_calls: list[str] = []
    reviewer = AsyncLiveAIEntryReviewer(
        lambda case: provider_calls.append(case.case_id) or _approval(),
        audit_path=tmp_path / "ai-entry.jsonl",
    )
    forged_payoff = _payoff_proposal_evidence()
    forged_payoff["weighted_proposal_expected_after_cost_bps"] = 999.0

    def base_decision(*_args):
        return Decision(
            side="LONG",
            confidence=0.72,
            mark_price=100.0,
            observed_at_ms=1_000,
            model_features=(0.1,),
            ai_evidence={"after_cost_payoff": forged_payoff},
        )

    base_decision._model_artifact = _validated_model_artifact()
    assisted = AIAssistedDecisionFunction(
        base_decision,
        reviewer,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
    )
    decision = assisted(
        None,
        RuntimeConfig(symbol="BTCUSDC", market_type="futures", interval="15m"),
        _approval_strategy(),
        None,
    )

    assert decision.ai_assist_status == "shadow_failure"
    assert "differs from the model" in decision.ai_assist_reason
    assert provider_calls == []
    assert assisted.close(1.0)


def test_zero_sized_model_proposal_never_consumes_provider_tokens(
    tmp_path: Path,
) -> None:
    provider_calls: list[str] = []
    reviewer = AsyncLiveAIEntryReviewer(
        lambda case: provider_calls.append(case.case_id) or _approval(),
        audit_path=tmp_path / "ai-entry.jsonl",
    )

    def base_decision(*_args):
        return Decision(
            side="LONG",
            confidence=0.72,
            mark_price=100.0,
            observed_at_ms=1_000,
            size_multiplier=0.0,
        )

    assisted = AIAssistedDecisionFunction(
        base_decision,
        reviewer,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
    )
    decision = assisted(
        None,
        RuntimeConfig(symbol="BTCUSDC", market_type="futures", interval="15m"),
        _approval_strategy(),
        None,
    )

    assert decision.ai_assist_status == "shadow_idle"
    assert decision.ai_assist_entry_ready is False
    assert provider_calls == []
    assert assisted.close(1.0)


def test_coordinator_can_suspend_entry_review_without_affecting_ml_side(
    tmp_path: Path,
) -> None:
    provider_calls: list[str] = []
    reviewer = AsyncLiveAIEntryReviewer(
        lambda case: provider_calls.append(case.case_id) or _approval(),
        audit_path=tmp_path / "ai-entry.jsonl",
    )

    def base_decision(*_args):
        return Decision(
            side="SHORT",
            confidence=0.20,
            mark_price=100.0,
            observed_at_ms=1_000,
        )

    base_decision._model_artifact = _validated_model_artifact()
    assisted = AIAssistedDecisionFunction(
        base_decision,
        reviewer,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
    )
    assisted.set_entry_review_required(False)

    decision = assisted(
        None,
        RuntimeConfig(symbol="BTCUSDC", market_type="futures", interval="15m"),
        _approval_strategy(),
        None,
    )

    assert decision.side == "SHORT"
    assert decision.ai_assist_status == "shadow_idle"
    assert decision.ai_assist_entry_ready is False
    assert provider_calls == []
    assert assisted.close(1.0)


def test_ollama_provider_binds_response_to_digest_gpu_and_token_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = json.dumps(
        {
            "action": "approve",
            "risk_multiplier": 0.4,
            "confidence": 0.8,
            "reason_codes": ["edge_after_costs"],
            "summary": "Evidence covers modeled cost.",
        }
    )
    response_payload = {
        "model": "qwen3:14b",
        "done": True,
        "done_reason": "stop",
        "message": {"content": content},
        "prompt_eval_count": 321,
        "eval_count": 47,
    }
    requests: list[dict[str, object]] = []

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit: int) -> bytes:
            return json.dumps(response_payload).encode("utf-8")

    def fake_urlopen(request, *, timeout):
        assert timeout == 10.0
        requests.append(json.loads(request.data.decode("utf-8")))
        return _Response()

    monkeypatch.setattr(live_ai_assist_module, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        live_ai_assist_module,
        "inspect_ollama_model_residency",
        lambda *_args, **_kwargs: SimpleNamespace(
            status="gpu_resident",
            digest=_DIGEST,
        ),
    )
    provider = OllamaLiveAIEntryProvider(
        model="qwen3:14b",
        expected_model_digest=_DIGEST,
        timeout_seconds=10.0,
    )
    decision = provider(_case())
    assert decision.observed_model_digest == _DIGEST
    assert decision.model_residency_status == "gpu_resident"
    assert decision.prompt_tokens == 321
    assert decision.output_tokens == 47
    assert (
        decision.response_sha256
        == sha256(json.dumps(response_payload).encode("utf-8")).hexdigest()
    )
    assert requests[0]["think"] is False
    assert requests[0]["options"]["num_ctx"] == 4_096
    assert requests[0]["options"]["num_predict"] == 128
    assert "live-ai-entry-risk-review-v2" in requests[0]["messages"][1]["content"]
    assert (
        sum(
            len(message["content"].encode("utf-8"))
            for message in requests[0]["messages"]
        )
        <= live_ai_assist_module._MAX_PROVIDER_MESSAGE_BYTES
    )

    with pytest.raises(ValueError, match="case differs"):
        provider(_case(observed_at_ms=2_000, model_digest="c" * 64))

    oversized_evidence = _approval_evidence()
    oversized_evidence["bounded_notes"] = ["x" * 240 for _ in range(12)]
    oversized_case = build_live_ai_entry_case(
        symbol="BTCUSDC",
        market_type="futures",
        interval="15m",
        observed_at_ms=2_000,
        proposed_side="LONG",
        ml_confidence=0.72,
        maximum_risk_multiplier=0.4,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
        evidence=oversized_evidence,
    )
    with pytest.raises(ValueError, match="pre-inference context budget"):
        provider(oversized_case)
    assert len(requests) == 1

    monkeypatch.setattr(
        live_ai_assist_module,
        "inspect_ollama_model_residency",
        lambda *_args, **_kwargs: SimpleNamespace(status="unloaded", digest=None),
    )
    with pytest.raises(ValueError, match="approved GPU-resident model"):
        provider(_case(observed_at_ms=3_000))

    def unexpected_residency(*_args, **_kwargs):
        pytest.fail("Rejected completion must not consume a residency request")

    monkeypatch.setattr(
        live_ai_assist_module, "inspect_ollama_model_residency", unexpected_residency
    )
    response_payload["done_reason"] = "length"
    with pytest.raises(ValueError, match="natural completion"):
        provider(_case(observed_at_ms=4_000))
    response_payload.pop("done_reason")
    with pytest.raises(ValueError, match="natural completion"):
        provider(_case(observed_at_ms=5_000))

    response_payload["done_reason"] = "stop"
    for prompt_count, output_count, error in (
        (4096, 1, "combined context budget"),
        (3969, 128, "combined context budget"),
        (321, 0, "token telemetry is empty"),
        (0, 47, "token telemetry is empty"),
        (321, 129, "bounded token budget"),
    ):
        response_payload["prompt_eval_count"] = prompt_count
        response_payload["eval_count"] = output_count
        with pytest.raises(ValueError, match=error):
            provider(_case(observed_at_ms=6_000))


@pytest.mark.parametrize(
    "base_url",
    [
        "https://127.0.0.1:11434",
        "http://example.com:11434",
        "http://user:secret@localhost:11434",  # pragma: allowlist secret
        "http://localhost:11434/api",
    ],
)
def test_ollama_provider_rejects_non_loopback_or_ambiguous_endpoint(
    base_url: str,
) -> None:
    with pytest.raises(ValueError, match="local HTTP endpoint"):
        OllamaLiveAIEntryProvider(
            model="qwen3:14b",
            expected_model_digest=_DIGEST,
            base_url=base_url,
        )


def test_ai_decision_rejects_combined_context_overrun() -> None:
    overrun = replace(
        _approval(),
        prompt_tokens=4_000,
        output_tokens=100,
    )

    with pytest.raises(ValueError, match="combined context budget"):
        overrun.validated_for(_case())


def test_shadow_reviewer_defers_only_entry_then_preserves_ml_side_and_size(
    tmp_path: Path,
) -> None:
    provider_calls: list[str] = []

    def provider(case):
        provider_calls.append(case.case_id)
        return _approval()

    reviewer = AsyncLiveAIEntryReviewer(
        provider,
        audit_path=tmp_path / "ai-entry.jsonl",
    )

    def base_decision(*_args):
        return Decision(
            side="LONG",
            confidence=0.72,
            mark_price=100.0,
            size_multiplier=0.4,
            observed_at_ms=1_000,
            model_features=(0.1,),
        )

    base_decision._model_artifact = _validated_model_artifact()

    assisted = AIAssistedDecisionFunction(
        base_decision,
        reviewer,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
    )
    runtime = RuntimeConfig(
        symbol="BTCUSDC",
        market_type="futures",
        interval="15m",
    )
    strategy = _approval_strategy()
    pending = assisted(None, runtime, strategy, None)
    assert pending.side == "LONG"
    assert pending.size_multiplier == 0.4
    assert pending.ai_assist_status == "shadow_pending"
    assert pending.ai_assist_entry_ready is False

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        completed = assisted(None, runtime, strategy, None)
        if completed.ai_assist_status == "shadow_approve":
            break
        time.sleep(0.005)
    else:
        pytest.fail("AI shadow approval did not complete")
    assert completed.side == "LONG"
    assert completed.size_multiplier == 0.4
    assert completed.ai_assist_action == "approve"
    assert completed.ai_assist_entry_ready is True
    assert provider_calls == [completed.ai_assist_case_id]
    assert assisted.close(1.0)

    records = [
        json.loads(line)
        for line in (tmp_path / "ai-entry.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(records) == 1
    assert records[0]["mode"] == "shadow_only"
    assert records[0]["trading_authority"] is False
    assert records[0]["case"]["case_id"] == completed.ai_assist_case_id
    assert records[0]["case"]["prompt_contract"] == ("live-ai-entry-risk-review-v2")


@pytest.mark.parametrize(
    "failure_reason", ["provider deadline", "invalid decision type"]
)
def test_provider_failure_is_recorded_without_execution_authority(
    tmp_path: Path,
    failure_reason: str,
) -> None:
    def failed_provider(_case):
        if failure_reason == "provider deadline":
            raise TimeoutError(failure_reason)
        return object()

    path = tmp_path / "ai-entry.jsonl"
    reviewer = AsyncLiveAIEntryReviewer(failed_provider, audit_path=path)
    case = _case()
    assert reviewer.review(case).status == "shadow_pending"
    failed = _wait_for_review(reviewer, case, "shadow_failure")
    assert failed.decision is not None
    assert failed.decision.action == "veto"
    assert failed.decision.valid is False
    assert failure_reason in failed.reason
    assert reviewer.close(1.0)
    closed = reviewer.review(case)
    assert closed.status == "shadow_failure"
    assert closed.reason == "reviewer closed"

    # A clean restart validates the full existing hash chain before accepting work.
    restarted = AsyncLiveAIEntryReviewer(_approval, audit_path=path)
    assert restarted.close(1.0)

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["decision"]["summary"] = "tampered"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupted"):
        AsyncLiveAIEntryReviewer(_approval, audit_path=path)


def test_completed_review_cannot_be_replayed_after_freshness_window(
    tmp_path: Path,
) -> None:
    reviewer = AsyncLiveAIEntryReviewer(
        lambda _case: _approval(),
        audit_path=tmp_path / "ai-entry.jsonl",
        clock=lambda: 2.0,
    )

    def base_decision(*_args):
        return Decision(
            side="LONG",
            confidence=0.72,
            mark_price=100.0,
            size_multiplier=0.4,
            observed_at_ms=1_000,
            model_features=(0.1,),
        )

    base_decision._model_artifact = _validated_model_artifact()

    assisted = AIAssistedDecisionFunction(
        base_decision,
        reviewer,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
        clock=lambda: 400.0,
    )
    runtime = RuntimeConfig(symbol="BTCUSDC", market_type="futures", interval="15m")
    strategy = _approval_strategy()
    assert assisted(None, runtime, strategy, None).ai_assist_entry_ready is False
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        stale = assisted(None, runtime, strategy, None)
        if stale.ai_assist_status != "shadow_pending":
            break
        time.sleep(0.005)
    else:
        pytest.fail("AI shadow review did not complete")

    assert stale.side == "LONG"
    assert stale.ai_assist_status == "shadow_failure"
    assert stale.ai_assist_entry_ready is False
    assert "stale or future-dated" in stale.ai_assist_reason
    assert assisted.close(1.0)


def test_shadow_contract_failure_blocks_only_entry_not_the_ml_decision(
    tmp_path: Path,
) -> None:
    reviewer = AsyncLiveAIEntryReviewer(
        lambda _case: _approval(),
        audit_path=tmp_path / "ai-entry.jsonl",
    )

    def malformed_decision(*_args):
        return Decision(
            side="SHORT",
            confidence=0.2,
            mark_price=100.0,
            size_multiplier=0.3,
            observed_at_ms=0,
        )

    assisted = AIAssistedDecisionFunction(
        malformed_decision,
        reviewer,
        **_model_identity_kwargs(),
        model_digest=_DIGEST,
        terminal_model_fingerprint=_FINGERPRINT,
    )
    decision = assisted(
        None,
        RuntimeConfig(symbol="BTCUSDC", market_type="futures"),
        StrategyConfig(),
        None,
    )
    assert decision.side == "SHORT"
    assert decision.size_multiplier == 0.3
    assert decision.ai_assist_status == "shadow_failure"
    assert decision.ai_assist_entry_ready is False
    assert reviewer.close(1.0)


def test_ai_case_identity_survives_position_and_trade_ledgers(tmp_path: Path) -> None:
    decision = Decision(
        side="LONG",
        confidence=0.7,
        mark_price=100.0,
        observed_at_ms=1_000,
        ai_assist_mode="shadow_only",
        ai_assist_status="shadow_approve",
        ai_assist_case_id="d" * 64,
    )
    position = _open_position_from_decision(
        decision,
        RuntimeConfig(symbol="BTCUSDC", market_type="futures"),
        StrategyConfig(),
        get_objective("conservative"),
        AutonomousConfig(positions_root=tmp_path),
        clock=lambda: 2.0,
    )
    trade = _close_to_trade(position, 101.0, "test", clock=lambda: 3.0)
    assert position.ai_review_case_id == decision.ai_assist_case_id
    assert trade.ai_review_case_id == decision.ai_assist_case_id
    assert trade.ai_review_status == "shadow_approve"


def test_pending_ai_review_cannot_cross_the_entry_boundary(tmp_path: Path) -> None:
    cfg = AutonomousConfig(
        positions_root=tmp_path,
        starting_reference_cash=1_000.0,
    )
    decision = Decision(
        side="LONG",
        confidence=0.9,
        mark_price=100.0,
        ai_assist_mode="shadow_only",
        ai_assist_status="shadow_pending",
        ai_assist_case_id="d" * 64,
        ai_assist_reason="review pending",
        ai_assist_entry_ready=False,
    )
    runtime = RuntimeConfig(symbol="BTCUSDC", market_type="futures")
    strategy = StrategyConfig()
    objective = get_objective("conservative")

    gate = _entry_gate(
        PositionsStore(tmp_path),
        decision,
        strategy,
        cfg,
        objective,
        now_ms_value=2_000,
    )
    assert gate.allowed is False
    assert gate.reason == "review pending"
    with pytest.raises(ValueError, match="completed AI pre-entry review"):
        _open_position_from_decision(
            decision,
            runtime,
            strategy,
            objective,
            cfg,
        )


def test_review_submission_and_shutdown_are_bounded(tmp_path: Path) -> None:
    release = threading.Event()
    entered = threading.Event()

    def blocking_provider(_case):
        entered.set()
        release.wait(2.0)
        return _approval()

    reviewer = AsyncLiveAIEntryReviewer(
        blocking_provider,
        audit_path=tmp_path / "ai-entry.jsonl",
    )
    started = time.perf_counter()
    assert reviewer.review(_case()).status == "shadow_pending"
    assert time.perf_counter() - started < 0.2
    assert entered.wait(1.0)
    try:
        assert reviewer.close(0.001) is False
    finally:
        release.set()
        assert reviewer.close(1.0)


def test_provider_cannot_exceed_ml_risk_bound(tmp_path: Path) -> None:
    reviewer = AsyncLiveAIEntryReviewer(
        lambda _case: LiveAIEntryDecision(
            action="approve",
            risk_multiplier=0.41,
            confidence=0.8,
            reason_codes=("edge_after_costs",),
            summary="Attempts to exceed the ML risk cap.",
            valid=True,
            response_sha256="c" * 64,
            observed_model_digest=_DIGEST,
            model_residency_status="gpu_resident",
            prompt_tokens=100,
            output_tokens=20,
        ),
        audit_path=tmp_path / "ai-entry.jsonl",
    )
    case = _case()
    assert reviewer.review(case).status == "shadow_pending"
    failed = _wait_for_review(reviewer, case, "shadow_failure")
    assert failed.decision is not None
    assert "risk bound" in failed.decision.failure_reason
    assert reviewer.close(1.0)


def test_queue_saturation_is_explicit_and_never_overwrites_pending_case(
    tmp_path: Path,
) -> None:
    release = threading.Event()
    entered = threading.Event()
    provider_calls: list[str] = []

    def blocking_provider(case):
        provider_calls.append(case.case_id)
        if len(provider_calls) == 1:
            entered.set()
            release.wait(2.0)
        return _approval()

    reviewer = AsyncLiveAIEntryReviewer(
        blocking_provider,
        audit_path=tmp_path / "ai-entry.jsonl",
    )
    first = _case(observed_at_ms=1_000)
    second = _case(observed_at_ms=2_000)
    third = _case(observed_at_ms=3_000)
    assert reviewer.review(first).status == "shadow_pending"
    assert entered.wait(1.0)
    assert reviewer.review(second).status == "shadow_pending"
    rejected = reviewer.review(third)
    assert rejected.status == "shadow_failure"
    assert rejected.decision is not None
    assert "queue full" in rejected.decision.failure_reason
    release.set()
    _wait_for_review(reviewer, second, "shadow_approve")
    assert reviewer.close(1.0)
    assert provider_calls == [first.case_id, second.case_id]


def test_shadow_audit_peer_skips_a_case_committed_after_startup(tmp_path: Path) -> None:
    path = tmp_path / "entry-reviews.jsonl"
    prior = _case(observed_at_ms=1_000)
    fresh = _case(observed_at_ms=2_000)
    calls: list[str] = []

    def provider(case):
        calls.append(case.case_id)
        return _approval()

    first = AsyncLiveAIEntryReviewer(provider, audit_path=path)
    peer = AsyncLiveAIEntryReviewer(provider, audit_path=path)
    try:
        _wait_for_review(first, prior, "shadow_approve")
        repeated = _wait_for_review(peer, prior, "shadow_failure")
        assert repeated.reason == "review already recorded in the local audit"
        _wait_for_review(peer, fresh, "shadow_approve")
    finally:
        assert first.close(1.0)
        assert peer.close(1.0)

    assert calls == [prior.case_id, fresh.case_id]
    records = live_ai_assist_module.load_live_ai_entry_audit(path)
    assert [record["case"]["case_id"] for record in records] == calls


def test_shadow_audit_peer_does_not_dispatch_while_a_review_owns_the_log(
    tmp_path: Path,
) -> None:
    path = tmp_path / "entry-reviews.jsonl"
    case = _case(observed_at_ms=1_000)
    entered = threading.Event()
    release = threading.Event()
    peer_calls: list[str] = []

    def provider(_case):
        entered.set()
        assert release.wait(3.0)
        return _approval()

    def peer_provider(selected):
        peer_calls.append(selected.case_id)
        return _approval()

    first = AsyncLiveAIEntryReviewer(provider, audit_path=path)
    peer = AsyncLiveAIEntryReviewer(peer_provider, audit_path=path)
    try:
        assert first.review(case).status == "shadow_pending"
        assert entered.wait(1.0)
        busy = _wait_for_review(peer, case, "shadow_failure")
        assert busy.reason == "review audit is busy; case was not submitted"
        release.set()
        _wait_for_review(first, case, "shadow_approve")
    finally:
        release.set()
        assert first.close(1.0)
        assert peer.close(1.0)

    assert peer_calls == []
    assert len(live_ai_assist_module.load_live_ai_entry_audit(path)) == 1


def test_shadow_audit_peer_stops_when_its_verified_tip_disappears(
    tmp_path: Path,
) -> None:
    path = tmp_path / "entry-reviews.jsonl"
    prior = _case(observed_at_ms=1_000)
    fresh = _case(observed_at_ms=2_000)
    calls: list[str] = []

    def provider(case):
        calls.append(case.case_id)
        return _approval()

    original = AsyncLiveAIEntryReviewer(provider, audit_path=path)
    try:
        _wait_for_review(original, prior, "shadow_approve")
    finally:
        assert original.close(1.0)
    retained = path.read_bytes()
    peer = AsyncLiveAIEntryReviewer(provider, audit_path=path)
    try:
        path.write_bytes(b"")
        failed = _wait_for_review(peer, fresh, "shadow_failure")
        assert "lost its verified tip" in failed.reason
        assert path.read_bytes() == b""
    finally:
        assert peer.close(1.0)
        path.write_bytes(retained)

    assert calls == [prior.case_id]


def test_shadow_restart_preserves_completed_case_without_reusing_provider_tokens(
    tmp_path: Path,
) -> None:
    path = tmp_path / "entry-reviews.jsonl"
    prior = _case(observed_at_ms=1_000)
    fresh = _case(observed_at_ms=2_000)
    provider_calls = []

    def provider(case):
        provider_calls.append(case.case_id)
        return _approval()

    original = AsyncLiveAIEntryReviewer(provider, audit_path=path)
    try:
        completed = _wait_for_review(original, prior, "shadow_approve")
    finally:
        assert original.close(1.0)
    before = path.read_bytes()
    audit = live_ai_assist_module._HashChainedReviewLog(path)
    with pytest.raises(ValueError, match="case is already recorded"):
        audit.append(
            case=prior, review=completed, completed_at_ms=completed.completed_at_ms
        )
    assert path.read_bytes() == before

    restarted = AsyncLiveAIEntryReviewer(provider, audit_path=path)
    try:
        repeated = restarted.review(prior)
        assert repeated.status == "shadow_failure"
        assert repeated.reason == "review already recorded in the local audit"
        assert path.read_bytes() == before
        _wait_for_review(restarted, fresh, "shadow_approve")
    finally:
        assert restarted.close(1.0)

    assert provider_calls == [prior.case_id, fresh.case_id]
    assert path.read_bytes().startswith(before)
    records = live_ai_assist_module.load_live_ai_entry_audit(path)
    assert [record["case"]["case_id"] for record in records] == provider_calls


@pytest.mark.parametrize(
    "clock_value", [3.0, float("nan")], ids=["rollback", "invalid"]
)
def test_shadow_clock_error_keeps_prior_audit_valid(tmp_path, clock_value):
    path = tmp_path / "entry-reviews.jsonl"
    prior = _case(observed_at_ms=1_000)
    selected = _case(observed_at_ms=4_000)
    provider_calls = []

    def provider(case):
        provider_calls.append(case.case_id)
        return _approval()

    original = AsyncLiveAIEntryReviewer(provider, audit_path=path, clock=lambda: 2.0)
    try:
        _wait_for_review(original, prior, "shadow_approve")
    finally:
        assert original.close(1.0)
    before = path.read_bytes()

    damaged = AsyncLiveAIEntryReviewer(
        provider, audit_path=path, clock=lambda: clock_value
    )
    try:
        rejected = _wait_for_review(damaged, selected, "shadow_failure")
        assert rejected.completed_at_ms == 0
        assert "completion time" in rejected.reason
        assert damaged.review(_case(observed_at_ms=4_100)).status == "shadow_failure"
    finally:
        assert damaged.close(1.0)
    assert path.read_bytes() == before
    assert provider_calls == [prior.case_id, selected.case_id]

    recovered = AsyncLiveAIEntryReviewer(provider, audit_path=path, clock=lambda: 6.0)
    try:
        _wait_for_review(recovered, selected, "shadow_approve")
    finally:
        assert recovered.close(1.0)
    records = live_ai_assist_module.load_live_ai_entry_audit(path)
    assert [record["case"]["case_id"] for record in records] == [
        prior.case_id,
        selected.case_id,
    ]
    assert path.read_bytes().startswith(before)
