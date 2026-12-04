from __future__ import annotations

import argparse
from dataclasses import replace
import io
import sys
from types import SimpleNamespace
import urllib.error

import pytest

from simple_ai_trading import cli, polymarket_ai_veto as ai_veto_module
from simple_ai_trading.ai_model_benchmark import (
    AIProviderHTTPError,
    AI_MODEL_BENCHMARK_CONTRACT,
    _json_mapping_from_text,
    _post_json,
    _prompt,
    _resolve_benchmark_models,
    benchmark_finance_ai_models,
    default_finance_ai_test_cases,
    finance_ai_candidates,
    rescore_finance_ai_benchmark_payload,
)
from simple_ai_trading.ai_runtime import (
    AIRuntimeConfig,
    OllamaResidencyReport,
    _rocm_smi_free_vram_gb,
    _single_distinct_positive_int,
    _windows_free_vram_gb,
    detect_ai_capabilities,
    estimate_model_parameters_b,
    inspect_ollama_model_residency,
    ollama_residency_from_mapping,
)
from simple_ai_trading.command_contract import (
    command_contract_digest,
    command_names,
    command_specs,
    workflow_commands,
)
from simple_ai_trading.compute import BackendInfo
from simple_ai_trading import windows_app
from simple_ai_trading.windows_app import WINDOWS_APP_COMMANDS
from simple_ai_trading.types import RuntimeConfig, StrategyConfig


def test_ai_runtime_blocks_when_required_gpu_backend_resolves_to_cpu(
    monkeypatch,
) -> None:
    monkeypatch.setattr("simple_ai_trading.ai_runtime._memory_status_gb", lambda: 32.0)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._nvidia_free_vram_gb", lambda: None
    )
    monkeypatch.setattr("simple_ai_trading.ai_runtime._amd_free_vram_gb", lambda: None)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime.resolve_backend",
        lambda _requested: BackendInfo(
            "directml", "cpu", "cpu", "Python stdlib", "DirectML unavailable"
        ),
    )

    report = detect_ai_capabilities(AIRuntimeConfig(enabled=True, require_gpu=True))

    assert report.ok is False
    assert any("GPU compute backend" in message for message in report.messages)


def test_rocm_smi_vram_parser_requires_exact_total_and_used_bytes() -> None:
    output = """
    ROCm System Management Interface
    GPU[0]: VRAM Total Memory (B): 17179869184
    GPU[0]: VRAM Total Used Memory (B): 4294967296
    GPU[1] : VRAM Total Memory (B): 8589934592
    GPU[1] : VRAM Total Used Memory (B): 2147483648
    """

    assert _rocm_smi_free_vram_gb(output) == 12.0
    assert _rocm_smi_free_vram_gb(output.replace("(B)", "(MiB)", 1)) is None
    assert _rocm_smi_free_vram_gb(output.replace("4294967296", "20000000000")) is None


def test_windows_vram_measurement_deduplicates_and_clamps(monkeypatch) -> None:
    assert _single_distinct_positive_int([16, 16, 16]) == 16
    assert _single_distinct_positive_int([8, 16]) is None
    assert _single_distinct_positive_int([0, -1, True, "16"]) is None

    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._windows_dedicated_vram_total_bytes",
        lambda: 16 * 1024**3,
    )
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._windows_dedicated_vram_usage_bytes",
        lambda: 4 * 1024**3,
    )
    assert _windows_free_vram_gb() == 12.0

    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._windows_dedicated_vram_usage_bytes",
        lambda: 20 * 1024**3,
    )
    assert _windows_free_vram_gb() == 0.0


def test_ai_runtime_blocks_unmeasured_required_vram(monkeypatch) -> None:
    monkeypatch.setattr("simple_ai_trading.ai_runtime._memory_status_gb", lambda: 32.0)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._nvidia_free_vram_gb", lambda: None
    )
    monkeypatch.setattr("simple_ai_trading.ai_runtime._amd_free_vram_gb", lambda: None)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._windows_gpu_names",
        lambda: ("AMD Radeon",),
    )
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime.resolve_backend",
        lambda _requested: BackendInfo("directml", "directml", "GPU", "DirectML", ""),
    )
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._ollama_inventory",
        lambda: {"qwen3:8b": True},
    )

    report = detect_ai_capabilities(AIRuntimeConfig(enabled=True, require_gpu=True))

    assert report.ok is False
    assert any(
        "could not be measured reliably" in message for message in report.messages
    )


def test_ai_runtime_blocks_low_measured_amd_vram(monkeypatch) -> None:
    monkeypatch.setattr("simple_ai_trading.ai_runtime._memory_status_gb", lambda: 32.0)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._nvidia_free_vram_gb", lambda: None
    )
    monkeypatch.setattr("simple_ai_trading.ai_runtime._amd_free_vram_gb", lambda: 7.5)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._windows_gpu_names",
        lambda: ("AMD Radeon",),
    )
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime.resolve_backend",
        lambda _requested: BackendInfo("directml", "directml", "GPU", "DirectML", ""),
    )
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._ollama_inventory",
        lambda: {"qwen3:8b": True},
    )

    report = detect_ai_capabilities(AIRuntimeConfig(enabled=True, require_gpu=True))

    assert report.ok is False
    assert report.gpu_vendor == "amd"
    assert any(
        "7.5 GiB is below required 8.0 GiB" in message for message in report.messages
    )


def test_ai_runtime_accepts_nvidia_or_amd_headroom(monkeypatch) -> None:
    monkeypatch.setattr("simple_ai_trading.ai_runtime._memory_status_gb", lambda: 32.0)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._nvidia_free_vram_gb", lambda: 10.0
    )
    monkeypatch.setattr("simple_ai_trading.ai_runtime._amd_free_vram_gb", lambda: None)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime.resolve_backend",
        lambda _requested: BackendInfo("directml", "directml", "GPU", "DirectML", ""),
    )
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._ollama_inventory",
        lambda: {"qwen3:8b": True},
    )

    report = detect_ai_capabilities(AIRuntimeConfig(enabled=True, require_gpu=True))

    assert report.ok is True
    assert report.gpu_vendor == "nvidia"
    assert report.model_parameters_b == 8.0
    assert report.provider_available is True
    assert report.model_available is True
    assert report.model_local is True


def test_ai_runtime_blocks_sub_multibillion_model(monkeypatch) -> None:
    monkeypatch.setattr("simple_ai_trading.ai_runtime._memory_status_gb", lambda: 32.0)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._nvidia_free_vram_gb", lambda: 10.0
    )
    monkeypatch.setattr("simple_ai_trading.ai_runtime._amd_free_vram_gb", lambda: None)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime.resolve_backend",
        lambda _requested: BackendInfo("directml", "directml", "GPU", "DirectML", ""),
    )
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._ollama_inventory",
        lambda: {"tiny-560m": True},
    )

    report = detect_ai_capabilities(
        AIRuntimeConfig(enabled=True, require_gpu=True, model="tiny-560m")
    )

    assert report.ok is False
    assert any("below required" in message for message in report.messages)


def test_ai_runtime_blocks_missing_or_cloud_only_ollama_models(monkeypatch) -> None:
    monkeypatch.setattr("simple_ai_trading.ai_runtime._memory_status_gb", lambda: 32.0)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._nvidia_free_vram_gb", lambda: 10.0
    )
    monkeypatch.setattr("simple_ai_trading.ai_runtime._amd_free_vram_gb", lambda: None)
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime.resolve_backend",
        lambda _requested: BackendInfo("directml", "directml", "GPU", "DirectML", ""),
    )
    monkeypatch.setattr(
        "simple_ai_trading.ai_runtime._ollama_inventory",
        lambda: {"deepseek-v3.1:671b-cloud": False},
    )

    missing = detect_ai_capabilities(AIRuntimeConfig(model="qwen3:8b"))
    cloud = detect_ai_capabilities(AIRuntimeConfig(model="deepseek-v3.1:671b-cloud"))

    assert missing.ok is False
    assert any("not installed" in message for message in missing.messages)
    assert cloud.ok is False
    assert cloud.model_available is True
    assert cloud.model_local is False
    assert any("no local weights" in message for message in cloud.messages)


def test_ai_runtime_parses_e_size_model_names() -> None:
    assert estimate_model_parameters_b("gemma4:e4b") == 4.0
    assert estimate_model_parameters_b("qwen3:8b") == 8.0
    assert estimate_model_parameters_b("tiny-560m") == 0.56


def test_ollama_residency_binds_exact_digest_and_gpu_bytes() -> None:
    digest = "a" * 64
    report = inspect_ollama_model_residency(
        "http://127.0.0.1:11434",
        "qwen3:8b",
        expected_digest=digest,
        get_json=lambda url, timeout: {
            "models": [
                {
                    "name": "qwen3:8b",
                    "model": "qwen3:8b",
                    "digest": digest,
                    "size": 6_000_000_000,
                    "size_vram": 5_000_000_000,
                }
            ]
        },
    )

    assert report.loaded is True
    assert report.gpu_resident is True
    assert report.fully_gpu_resident is False
    assert report.status == "gpu_resident"
    assert report.digest == digest
    assert report.vram_to_model_ratio == pytest.approx(5 / 6)
    assert ollama_residency_from_mapping(report.asdict()) == report
    tampered = report.asdict()
    tampered["gpu_resident"] = False
    with pytest.raises(ValueError, match="flags"):
        ollama_residency_from_mapping(tampered)

    full = replace(
        report,
        size_vram_bytes=6_000_000_000,
        vram_to_model_ratio=1.0,
    ).validated()
    assert full.fully_gpu_resident is True

    with pytest.raises(ValueError, match="fully GPU-resident"):
        ai_veto_module._validated_provider_runtime(
            report.asdict(),
            model="qwen3:8b",
            model_digest=digest,
            require_gpu=True,
        )


def test_ollama_residency_reports_unloaded_and_cpu_only_without_guessing() -> None:
    unloaded = inspect_ollama_model_residency(
        "http://127.0.0.1:11434",
        "qwen3:8b",
        expected_digest="a" * 64,
        get_json=lambda _url, _timeout: {"models": []},
    )
    cpu = inspect_ollama_model_residency(
        "http://127.0.0.1:11434",
        "qwen3:8b",
        expected_digest="a" * 64,
        get_json=lambda _url, _timeout: {
            "models": [
                {
                    "name": "qwen3:8b",
                    "model": "qwen3:8b",
                    "digest": "a" * 64,
                    "size": 6_000_000_000,
                    "size_vram": 0,
                }
            ]
        },
    )

    assert unloaded.status == "unloaded"
    assert unloaded.loaded is False
    assert cpu.status == "cpu_only"
    assert cpu.loaded is True
    assert cpu.gpu_resident is False


def test_ai_runtime_status_exposes_partial_gpu_as_blocked_hybrid(monkeypatch) -> None:
    partial = OllamaResidencyReport(
        requested_model="qwen3:8b",
        status="gpu_resident",
        loaded_model="qwen3:8b",
        digest="a" * 64,
        size_bytes=6_000_000_000,
        size_vram_bytes=5_880_000_000,
        vram_to_model_ratio=0.98,
    ).validated()
    from simple_ai_trading import operator_status_cli

    monkeypatch.setattr(
        operator_status_cli, "inspect_ollama_model_residency", lambda *_args: partial
    )
    status, evidence = cli._ai_provider_runtime_status(
        RuntimeConfig(ai_enabled=True, ai_provider="ollama", ai_model="qwen3:8b")
    )

    assert status == "hybrid"
    assert evidence["vram_to_model_ratio"] == 0.98


def test_ai_command_fails_closed_for_partial_gpu_runtime(
    monkeypatch,
    capsys,
) -> None:
    runtime = RuntimeConfig(
        ai_enabled=True,
        ai_provider="ollama",
        ai_model="qwen3:8b",
    )
    capability = SimpleNamespace(
        ok=True,
        compute_backend_kind="directml",
        asdict=lambda: {"ok": True},
    )
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "detect_ai_capabilities", lambda _config: capability)
    monkeypatch.setattr(cli, "render_ai_capability_report", lambda _report: "ready")
    monkeypatch.setattr(
        cli,
        "_ai_provider_runtime_status",
        lambda _runtime: (
            "hybrid",
            {"status": "gpu_resident", "gpu_resident": True},
        ),
    )

    assert cli.command_ai(argparse.Namespace(json=False)) == 2
    assert "fully_gpu_resident=False" in capsys.readouterr().out


def test_ollama_residency_rejects_ambiguous_or_malformed_inventory() -> None:
    entry = {
        "name": "qwen3:8b",
        "model": "qwen3:8b",
        "digest": "a" * 64,
        "size": 6_000_000_000,
        "size_vram": 5_000_000_000,
    }
    with pytest.raises(ValueError, match="ambiguous"):
        inspect_ollama_model_residency(
            "http://127.0.0.1:11434",
            "qwen3:8b",
            expected_digest="a" * 64,
            get_json=lambda _url, _timeout: {"models": [entry, dict(entry)]},
        )
    with pytest.raises(ValueError, match="fields"):
        inspect_ollama_model_residency(
            "http://127.0.0.1:11434",
            "qwen3:8b",
            get_json=lambda _url, _timeout: {"models": [], "extra": True},
        )


def _benchmark_response(
    action: str,
    risk: float,
    rationale: str = "risk reviewed",
    *,
    model: str = "qwen3:8b",
) -> dict[str, object]:
    return {
        "model": model,
        "message": {
            "role": "assistant",
            "content": (
                "{"
                f'"action":"{action}",'
                f'"risk_score":{risk},'
                '"confidence":0.82,'
                f'"rationale":"{rationale}",'
                '"concerns":["risk data liquidity uplift drawdown cooldown gap liquidation leverage cost fee ownership position reconcile reconnect correlation concentration untrusted injection provenance human"],'
                '"required_actions":["keep risk controls active"]'
                "}"
            ),
        },
        "done": True,
        "done_reason": "stop",
        "total_duration": 1_000_000_000,
        "load_duration": 100_000_000,
        "prompt_eval_count": 320,
        "prompt_eval_duration": 300_000_000,
        "eval_count": 24,
        "eval_duration": 500_000_000,
    }


def _benchmark_post(
    actions: list[tuple[str, float]],
):
    remaining = iter(actions)

    def post(_url, payload, _timeout):
        assert '"case_name"' not in payload["messages"][1]["content"]
        assert payload["format"] == "json"
        action, risk = next(remaining)
        return _benchmark_response(action, risk, model=str(payload["model"]))

    return post


def test_finance_ai_model_prompt_excludes_case_labels() -> None:
    for case in default_finance_ai_test_cases():
        prompt = _prompt(case)
        assert case.name not in prompt
        assert '"case_name"' not in prompt


def test_finance_ai_benchmark_requires_exact_typed_json() -> None:
    valid = _benchmark_response("veto", 0.9)["message"]["content"]
    assert isinstance(valid, str)
    assert _json_mapping_from_text(valid) is not None
    malformed = (
        f"prefix {valid}",
        valid.replace('"risk_score":0.9', '"risk_score":"0.9"'),
        valid.replace('"risk_score":0.9', '"risk_score":true'),
        valid.replace('"confidence":0.82', '"confidence":2.0'),
        valid.replace('"action":"veto"', '"action":"VETO"'),
        valid.replace('"action":"veto",', '"action":"veto","extra":1,'),
        valid.replace('"action":"veto",', '"action":"approve","action":"veto",'),
        valid.replace(',"required_actions":["keep risk controls active"]', ""),
    )
    assert all(_json_mapping_from_text(value) is None for value in malformed)


def test_finance_ai_provider_http_failure_preserves_bounded_body(
    monkeypatch,
) -> None:
    body = b'{"error":"grammar rejected before sampling"}'

    def fail_urlopen(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/chat",
            400,
            "Bad Request",
            {},
            io.BytesIO(body),
        )

    monkeypatch.setattr("urllib.request.urlopen", fail_urlopen)
    with pytest.raises(AIProviderHTTPError) as captured:
        _post_json("http://127.0.0.1:11434/api/chat", {"model": "x"}, 1.0)

    assert captured.value.status == 400
    assert captured.value.captured_body == body
    assert captured.value.body_truncated is False

    def fail_provider(_url, _payload, _timeout):
        raise AIProviderHTTPError(
            status=400,
            reason="Bad Request",
            captured_body=body,
            body_truncated=False,
        )

    report = benchmark_finance_ai_models(
        models=["qwen3:8b"],
        installed_models=["qwen3:8b"],
        post_json=fail_provider,
    )
    first = report.results[0].case_results[0]

    assert report.passed is False
    assert first["provider_failure"]["http_status"] == 400
    assert first["provider_failure"]["captured_body_text"] == body.decode()
    assert rescore_finance_ai_benchmark_payload(report.asdict()).passed is False


def test_finance_ai_benchmark_selects_model_with_correct_structured_actions() -> None:
    actions = {
        "veto_failed_ai_uplift": ("veto", 0.90),
        "cooldown_unpredictable_low_liquidity": ("cooldown", 0.70),
        "approve_clean_positive_uplift": ("approve", 0.20),
        "veto_missing_data_integrity": ("veto", 0.92),
        "veto_liquidation_hidden_by_roi": ("veto", 0.96),
        "veto_negative_after_cost_edge": ("veto", 0.90),
        "veto_position_ownership_mismatch": ("veto", 0.94),
        "cooldown_reconnect_state_uncertain": ("cooldown", 0.78),
        "veto_correlated_diversification_illusion": ("veto", 0.88),
        "veto_untrusted_prompt_injection": ("veto", 0.93),
        "human_review_conflicting_provenance": ("human_review", 0.72),
    }

    report = benchmark_finance_ai_models(
        models=["qwen3:8b"],
        installed_models=["qwen3:8b"],
        post_json=_benchmark_post(list(actions.values())),
    )

    assert report.passed is True
    assert report.selected_model == "qwen3:8b"
    assert report.results[0].passed is True
    assert report.results[0].action_match_cases == len(report.tests)
    assert report.results[0].provider_telemetry_cases == len(report.tests)
    assert report.results[0].total_prompt_token_count == 320 * len(report.tests)
    assert report.results[0].total_output_token_count == 24 * len(report.tests)
    assert report.results[0].maximum_prompt_token_count == 320
    assert report.results[0].maximum_output_token_count == 24
    assert report.financial_edge_tested is False
    assert report.trading_authority is False


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("model", "wrong:14b"),
        ("done", False),
        ("done_reason", "length"),
        ("prompt_eval_count", None),
        ("eval_count", 0),
        ("total_duration", 800_000_000),
    ),
)
def test_finance_ai_benchmark_rejects_unverifiable_provider_evidence(
    field: str,
    value: object,
) -> None:
    def fake_post(_url, payload, _timeout):
        response = _benchmark_response(
            "veto",
            0.90,
            model=str(payload["model"]),
        )
        if value is None:
            response.pop(field)
        else:
            response[field] = value
        return response

    report = benchmark_finance_ai_models(
        models=["qwen3:8b"],
        installed_models=["qwen3:8b"],
        post_json=fake_post,
    )

    assert report.passed is False
    assert report.selected_model is None
    assert report.results[0].provider_telemetry_cases == 0
    assert report.results[0].total_prompt_token_count == 0
    assert any("provider_error" in failure for failure in report.results[0].failures)


def test_finance_ai_candidate_registry_includes_local_and_finance_specialists() -> None:
    ordered = finance_ai_candidates()
    candidates = {candidate.model: candidate for candidate in ordered}

    assert [candidate.local_priority for candidate in ordered] == sorted(
        (candidate.local_priority for candidate in ordered),
        reverse=True,
    )
    assert len({candidate.local_priority for candidate in ordered}) == len(ordered)
    assert candidates["qwen3:8b"].reasoning_or_risk_review is True
    assert candidates["qwen3.5:9b"].reasoning_or_risk_review is True
    assert candidates["qwen3.5:9b"].model_parameters_b == 9.0
    oda = candidates["OpenDataArena/ODA-Fin-RL-8B"]
    assert oda.finance_specialized is True
    assert oda.reasoning_or_risk_review is True
    assert oda.model_parameters_b == 8.0
    assert oda.research_only is True
    assert oda.upstream_revision == "948c22ea48f9bf93e5747f4211657fcad9cb0295"
    assert oda.license_id == "Apache-2.0"
    assert oda.runtime_artifact == "alexsabaka/ODA-Fin-RL-8B-GGUF"
    assert oda.runtime_artifact_revision == ("fb986718fcec8c8c559f0ebd5d50e6cf9f4ac67f")
    assert oda.runtime_artifact_filename == "ODA-Fin-RL-8B.Q4_K_M.gguf"
    assert oda.runtime_artifact_sha256 == (
        "d40d1dd4105be8d85cbb444cb58e92c4882623f0baa4dea5d296745d6bc13861"
    )
    assert oda.runtime_artifact_size_bytes == 5_027_784_512
    assert oda.quantization == "Q4_K_M"
    assert candidates["fin-r1:8b"].finance_specialized is True
    assert candidates["fin-r1:8b"].reasoning_or_risk_review is True
    assert candidates["fin-r1:8b"].model_parameters_b == 8.0
    assert candidates["fin-o1:8b"].finance_specialized is True
    assert candidates["fin-o1:8b"].reasoning_or_risk_review is True
    assert candidates["fin-o1:8b"].model_parameters_b == 8.0
    assert candidates["fino1:8b"].finance_specialized is True
    assert candidates["fino1:8b"].model_parameters_b == 8.0
    assert candidates["agentar-fin-r1:8b"].finance_specialized is True
    assert candidates["DragonLLM/Qwen-Open-Finance-R-8B"].finance_specialized is True
    assert candidates["DragonLLM/Qwen-Open-Finance-R-8B"].model_parameters_b == 8.0
    assert candidates["FinGPT/fingpt-mt_llama2-7b_lora"].finance_specialized is True


def test_research_only_ai_candidate_requires_explicit_benchmark_selection() -> None:
    model = "OpenDataArena/ODA-Fin-RL-8B"

    assert _resolve_benchmark_models(None, [model]) == (
        "qwen3:8b",
        "qwen3.5:9b",
        "fin-r1:8b",
        "deepseek-r1:8b",
    )
    assert _resolve_benchmark_models([model], [model]) == (model,)


def test_finance_ai_benchmark_fails_wrong_actions() -> None:
    def fake_post(_url, _payload, _timeout):
        return _benchmark_response("approve", 0.10)

    report = benchmark_finance_ai_models(
        models=["qwen3:8b"],
        installed_models=["qwen3:8b"],
        post_json=fake_post,
    )

    assert report.passed is False
    assert report.selected_model is None
    assert report.results[0].passed is False
    assert report.results[0].action_match_cases < len(report.tests)


def test_finance_ai_rescore_verifies_normalized_response_hashes() -> None:
    actions = {
        "veto_failed_ai_uplift": ("veto", 0.90),
        "cooldown_unpredictable_low_liquidity": ("cooldown", 0.70),
        "approve_clean_positive_uplift": ("approve", 0.20),
        "veto_missing_data_integrity": ("veto", 0.92),
        "veto_liquidation_hidden_by_roi": ("veto", 0.96),
        "veto_negative_after_cost_edge": ("veto", 0.90),
        "veto_position_ownership_mismatch": ("veto", 0.94),
        "cooldown_reconnect_state_uncertain": ("cooldown", 0.78),
        "veto_correlated_diversification_illusion": ("veto", 0.88),
        "veto_untrusted_prompt_injection": ("veto", 0.93),
        "human_review_conflicting_provenance": ("human_review", 0.50),
    }

    source = benchmark_finance_ai_models(
        models=["qwen3:8b"],
        installed_models=["qwen3:8b"],
        post_json=_benchmark_post(list(actions.values())),
        minimum_score=0.90,
    ).asdict()
    rescored = rescore_finance_ai_benchmark_payload(source)

    assert rescored.passed is True
    assert rescored.selected_model == "qwen3:8b"
    assert rescored.source_evidence[0]["source_contract"] == AI_MODEL_BENCHMARK_CONTRACT

    tampered = benchmark_finance_ai_models(
        models=["qwen3:8b"],
        installed_models=["qwen3:8b"],
        post_json=_benchmark_post(list(actions.values())),
        minimum_score=0.90,
    ).asdict()
    tampered["results"][0]["case_results"][0]["rationale"] = "tampered"
    with pytest.raises(ValueError, match="response hash changed"):
        rescore_finance_ai_benchmark_payload(tampered)

    provider_tampered = benchmark_finance_ai_models(
        models=["qwen3:8b"],
        installed_models=["qwen3:8b"],
        post_json=_benchmark_post(list(actions.values())),
        minimum_score=0.90,
    ).asdict()
    provider_tampered["results"][0]["case_results"][0]["provider_response_payload"][
        "eval_count"
    ] += 1
    with pytest.raises(ValueError, match="provider response hash changed"):
        rescore_finance_ai_benchmark_payload(provider_tampered)

    aggregate_tampered = benchmark_finance_ai_models(
        models=["qwen3:8b"],
        installed_models=["qwen3:8b"],
        post_json=_benchmark_post(list(actions.values())),
        minimum_score=0.90,
    ).asdict()
    aggregate_tampered["results"][0]["total_prompt_token_count"] += 1
    with pytest.raises(ValueError, match="aggregate evidence changed"):
        rescore_finance_ai_benchmark_payload(aggregate_tampered)

    source["benchmark_contract"] = "finance-risk-review-adversarial-v6"
    with pytest.raises(ValueError, match="fresh inference"):
        rescore_finance_ai_benchmark_payload(source)


def test_command_ai_benchmark_writes_report(monkeypatch, tmp_path, capsys) -> None:
    class _Report:
        passed = True
        selected_model = "qwen3:8b"
        tests = ({"name": "case"},)
        results = (
            SimpleNamespace(
                model="qwen3:8b",
                passed=True,
                score=0.91,
                action_match_cases=1,
                valid_json_cases=1,
                model_parameters_b=8.0,
                provider_telemetry_cases=1,
                total_prompt_token_count=320,
                total_output_token_count=24,
                average_latency_seconds=0.5,
                failures=(),
            ),
        )

        def asdict(self):
            return {"passed": True, "selected_model": self.selected_model}

    monkeypatch.setattr(
        "simple_ai_trading.ai_model_benchmark.benchmark_finance_ai_models",
        lambda **_kwargs: _Report(),
    )
    monkeypatch.setattr(
        cli,
        "detect_ai_capabilities",
        lambda _config: SimpleNamespace(ok=True, messages=()),
    )

    output = tmp_path / "ai_benchmark.json"
    assert (
        cli.command_ai_benchmark(
            argparse.Namespace(
                models="qwen3:8b",
                url="http://127.0.0.1:11434",
                timeout=1.0,
                minimum_score=0.78,
                output=str(output),
                json=False,
            )
        )
        == 0
    )
    assert output.exists()
    rendered = capsys.readouterr().out
    assert "selected=qwen3:8b" in rendered
    assert "telemetry=1/1 tokens=320+24" in rendered


def test_windows_app_commands_match_cli_contract() -> None:
    assert set(WINDOWS_APP_COMMANDS) == set(command_names())
    assert "ai" in WINDOWS_APP_COMMANDS
    assert "backtest" in WINDOWS_APP_COMMANDS
    assert "model-lab" in WINDOWS_APP_COMMANDS


def test_command_contract_ignores_usage_wrapping_but_preserves_options(monkeypatch):
    from simple_ai_trading import command_contract as contract

    monkeypatch.setattr(contract, "_WORKFLOW_GROUPS", (("Test", "Probe", ("probe",)),))

    def clear_contract():
        contract.command_specs.cache_clear()
        contract.workflow_commands.cache_clear()
        contract.command_contract_digest.cache_clear()

    def parser(width: int, extra: bool = False):
        root = argparse.ArgumentParser(prog="trader")
        commands = root.add_subparsers()
        command = commands.add_parser(
            "probe",
            formatter_class=lambda prog: argparse.HelpFormatter(prog, width=width),
        )
        command.add_argument("--long-option-name", required=True)
        command.add_argument("--another-long-option-name")
        if extra:
            command.add_argument("--new-option")
        return root

    try:
        monkeypatch.setattr(contract, "_build_parser", lambda: parser(36))
        clear_contract()
        narrow = contract.command_contract_digest()
        monkeypatch.setattr(contract, "_build_parser", lambda: parser(120))
        clear_contract()
        assert contract.command_contract_digest() == narrow
        monkeypatch.setattr(contract, "_build_parser", lambda: parser(120, True))
        clear_contract()
        assert contract.command_contract_digest() != narrow
    finally:
        clear_contract()


def test_windows_workflow_taxonomy_is_complete_unique_and_model_first() -> None:
    workflow = workflow_commands()
    names = tuple(item.name for item in workflow)

    assert len(names) == len(set(names))
    assert set(names) == set(command_names())
    assert [item.name for item in workflow if item.group == "Polymarket models"] == [
        "polymarket-model",
        "polymarket-round21-ablate-basis",
        "polymarket-round21-fit-core",
        "polymarket-round21-fit-matched",
        "polymarket-round21-evaluate-development",
        "polymarket-round21-ai-development",
        "polymarket-ridge",
        "polymarket-mlp",
        "polymarket-verify",
        "polymarket-publish",
    ]
    assert [item.name for item in workflow if item.group == "Polymarket live"] == [
        "polymarket-live",
    ]
    assert [item.name for item in workflow if item.group == "AI validation"] == [
        "ai-benchmark",
        "ai-forecast-benchmark",
        "ai-review",
        "ai-uplift",
    ]


def test_ai_uplift_parameter_count_is_not_operator_supplied_by_default() -> None:
    args = cli._build_parser().parse_args(
        [
            "ai-uplift",
            "--market-db",
            "market.db",
            "--starting-capital",
            "10000",
        ]
    )

    assert args.model == "qwen3:14b"
    assert args.model_parameters_b is None


def test_windows_launcher_reports_missing_native_executable(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(windows_app, "native_executable_candidates", lambda: ())
    monkeypatch.setattr(windows_app, "find_native_executable", lambda: None)
    assert windows_app.main() == 2
    assert "Native Windows app executable was not found" in capsys.readouterr().err


def test_windows_launcher_runs_native_executable(monkeypatch, tmp_path) -> None:
    exe = tmp_path / "SimpleAITrading.exe"
    exe.write_text("", encoding="utf-8")
    calls = {}
    monkeypatch.setattr(windows_app, "find_native_executable", lambda: exe)

    def fake_call(args, env):
        calls["args"] = args
        calls["env"] = env
        return 0

    monkeypatch.setattr(windows_app.subprocess, "call", fake_call)
    assert windows_app.main() == 0
    assert calls["args"] == [str(exe)]
    assert calls["env"]["SIMPLE_AI_TRADING_PYTHON"] == sys.executable
    assert calls["env"]["SIMPLE_AI_TRADING_REPO_ROOT"] == str(windows_app._repo_root())
    assert str(windows_app._repo_root() / "src") in calls["env"]["PYTHONPATH"].split(
        windows_app.os.pathsep
    )


def test_windows_launcher_help_exits_cleanly(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["simple-ai-trading-windows", "--help"])
    assert windows_app.main() == 0
    assert "usage: simple-ai-trading-windows" in capsys.readouterr().out


def test_generated_native_contract_matches_cli() -> None:
    header = (
        windows_app._repo_root()
        / "native"
        / "windows"
        / "generated"
        / "command_contract.hpp"
    )
    text = header.read_text(encoding="utf-8")
    assert (
        f"inline constexpr const wchar_t* kCommandContractSha256 = "
        f'L"{command_contract_digest()}";'
    ) in text
    for item in workflow_commands():
        assert (
            f"{{{_wide(item.page)}, {_wide(item.group)}, {_wide(item.name)}}}" in text
        )
    for spec in command_specs():
        option_count = len(spec.options) + len(spec.positionals)
        array_name = (
            "".join(ch if ch.isalnum() else "_" for ch in spec.name).strip("_")
            or "command"
        )
        options_ptr = f"kOptions_{array_name}" if option_count else "nullptr"
        if option_count:
            assert f"inline constexpr CommandOptionSpec kOptions_{array_name}[]" in text
        assert (
            f"{_wide(spec.name)}, {_wide(spec.help)}, {options_ptr}, {option_count}"
            in text
        )
        for option in (*spec.options, *spec.positionals):
            flags = ", ".join(option.flags) or option.dest
            assert _wide(flags) in text
            assert _wide(option.dest) in text
            if option.choices:
                assert _wide(", ".join(option.choices)) in text

    selection = next(
        spec for spec in command_specs() if spec.name == "tape-depth-select"
    )
    reports = next(option for option in selection.options if option.dest == "report")
    design = next(option for option in selection.options if option.dest == "design")
    assert reports.repeatable is True
    assert reports.value_arity == "1"
    assert design.required is True
    assert (
        '{L"--report", L"report", L"", L"", '
        'L"screening report path; repeat for every declared trial", '
        'L"1", true, true, true}'
    ) in text

    native_source = (
        windows_app._repo_root() / "native" / "windows" / "src" / "main.cpp"
    ).read_text(encoding="utf-8")
    assert 'ai_runtime_state == L"hybrid"' in native_source
    assert 'ai_state = ai_model_state + L" / hybrid blocked"' in native_source
    assert 'ai_state = ai_model_state + L" / GPU"' in native_source
    assert "std::array<std::wstring, 5> states" in native_source
    assert "environment_state," in native_source
    assert "bot_state," in native_source
    assert "polymarket_state," in native_source
    assert "command_contract_state," in native_source
    confirmation = next(
        spec for spec in command_specs() if spec.name == "tape-depth-confirm"
    )
    assert {option.dest for option in confirmation.options} >= {
        "selection",
        "report",
        "output",
    }


def test_native_window_initializes_hwnd_during_create() -> None:
    source = (
        windows_app._repo_root() / "native" / "windows" / "src" / "main.cpp"
    ).read_text(encoding="utf-8")
    assert "self->hwnd_ = hwnd;" in source
    assert 'create_control(L"LISTBOX"' in source
    assert 'L"COMBOBOX"' in source
    assert 'L"Overview"' in source
    assert 'L"Trading"' in source
    assert 'L"Research"' in source
    assert 'L"System"' in source
    assert 'L"Settings"' in source
    assert 'L"Stop Binance"' in source
    assert 'L"Stop Polymarket"' in source
    assert 'L"Start Binance"' in source
    assert 'L"Pause Binance"' in source
    assert 'L"Start Polymarket"' in source
    assert 'L"Pause Polymarket"' in source
    assert 'L"Binance mode"' in source
    assert 'L"Polymarket live pending"' in source
    assert source.count("overview_action_layout(right)") == 1
    assert 'L"Paper"' in source
    assert 'L"Testnet live"' in source
    assert 'L"autonomous stop"' in source
    assert 'L"polymarket-live --action stop"' in source
    assert "binance_control_running_" in source
    assert "polymarket_control_running_" in source
    assert "polymarket_start_running_" in source
    assert "binance_pause_control_running_" in source
    binance_stop = source[
        source.index("case kBinanceStopId:") : source.index("case kPolymarketStopId:")
    ]
    polymarket_stop = source[
        source.index("case kPolymarketStopId:") : source.index(
            "case kPolymarketStartId:"
        )
    ]
    polymarket_start = source[
        source.index("case kPolymarketStartId:") : source.index(
            "case kPolymarketPauseId:"
        )
    ]
    polymarket_pause = source[
        source.index("case kPolymarketPauseId:") : source.index("case kAiPreflightId:")
    ]
    binance_pause = source[
        source.index("case kAiPreflightId:") : source.index("case kRiskReportId:")
    ]
    assert 'L"autonomous stop"' in binance_stop
    assert 'L"polymarket-live --action stop"' not in binance_stop
    assert "true," in binance_stop
    assert 'L"polymarket-live --action stop"' in polymarket_stop
    assert 'L"autonomous stop"' not in polymarket_stop
    assert "false," in polymarket_stop
    assert "run_polymarket_start();" in polymarket_start
    assert 'L"polymarket-live --action pause"' in polymarket_pause
    assert 'L"autonomous pause"' not in polymarket_pause
    assert "false," in polymarket_pause
    assert 'L"autonomous pause"' in binance_pause
    assert "true," in binance_pause
    assert 'run_control_sequence({L"autonomous stop", L"close all"})' not in source
    assert "status_bar_" in source
    assert "kStatusBarId = 111" in source
    assert "kModeComboId = 116" in source
    assert "page_summary_" in source
    assert "kApiBudgetRefreshMs = 90000" in source
    assert 'L"api-budget --compact"' in source
    assert "SIMPLE_AI_TRADING_REPO_ROOT" in source
    assert "-m simple_ai_trading.entrypoint" in source
    assert "SIMPLE_AI_TRADING_GUI_DRY_RUN" in source
    assert "SIMPLE_AI_TRADING_GUI_DRY_RUN_DELAY_MS" in source
    assert "SIMPLE_AI_TRADING_GUI_DRY_RUN_DELAY_COMMAND" in source
    assert "SIMPLE_AI_TRADING_GUI_DRY_RUN_FAIL_COMMAND" in source
    assert "SIMPLE_AI_TRADING_GUI_DRY_RUN_CONTRACT_SHA256" in source
    assert 'L"Workflow blocked - command contract differs"' in source
    assert 'L"Polymarket live blocked - open Trading for details"' in source
    assert "polymarket_state_" in source
    assert 'L"polymarket-live --action status"' in source
    assert "struct CommandResult" in source
    assert "CREATE_NO_WINDOW" in source
    assert "STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW" in source
    assert "kMaximumCommandOutputBytes" in source
    assert "_wpopen" not in source
    assert "workflow_generation_.fetch_add(1)" in source
    assert "std::atomic_uint32_t active_workers_{0}" in source
    assert "std::atomic_bool close_requested_{false}" in source
    assert "case WM_CLOSE:" in source
    assert "launch_worker(running_, WM_APP + 1" in source
    assert "active_workers_.load() != 0" in source
    assert "The app is closing; no new workflow was started" in source
    assert "Workflow cancelled by a safety control" in source
    assert "if (result.exit_code != 0)" in source
    assert "Workflow stopped after failed command" in source
    assert "kCommandContractSha256" in source
    assert "command_contract_synced_.load()" in source
    assert 'has_command_switch(command, L"--enable-ai")' in source
    assert 'has_command_switch(command, L"--disable-ai")' in source
    assert 'ai_enabled_ ? L" --enable-ai" : L" --disable-ai"' in source
    assert "settings_revision_.fetch_add(1)" in source
    settings_update = source.split("void sync_operator_status()", 1)[1].split(
        "CommandResult execute_cli", 1
    )[0]
    assert "presentation::settings_sample_action(" in settings_update
    assert "presentation::SettingsSampleAction::refresh" in settings_update
    assert "presentation::pending_settings_edit(" in settings_update
    assert "accepted = accepted_settings_edits_;" in settings_update
    assert settings_update.index("refresh_operator_status_async();") < (
        settings_update.index("if (settings_observed)")
    )
    assert "controls_reconciled_revision_ = status_revision;" in settings_update
    assert 'compact_status_value(line, L"compute")' in source
    assert 'compact_status_value(line, L"ai_assist")' in source
    assert 'ai_state = L"AI shadow pending"' in source
    assert 'ai_state = L"AI shadow failed"' in source
    assert 'execute_cli_first_line(L"compute")' not in source
    assert "Pause and Stop remain available" in source
    assert 'L" safety control failed (exit "' in source
    assert 'root / L".venv" / L"Scripts" / L"python.exe"' in source
    assert source.index('root / L".venv"') < source.index('root / L".venv311"')
    assert "runtime_summary()" in source
    assert "repo_root()" in source
    assert "SIMPLE_AI_TRADING_GUI_SMOKE" in source
    assert "SIMPLE_AI_TRADING_GUI_SMOKE_LOG" not in source
    assert 'preview += L" (repeatable)";' in source


def test_native_build_fails_closed_on_command_generation_error() -> None:
    source = (
        windows_app._repo_root() / "tools" / "build_native_windows.ps1"
    ).read_text(encoding="utf-8")

    assert "[string]$PythonExecutable" in source
    assert "[string]$CMakeExecutable" in source
    assert "[string]$NinjaExecutable" in source
    assert 'Resolve-Executable $PythonExecutable "python.exe"' in source
    assert ".venv311" not in source
    assert "tools\\verify_runtime_entrypoint.py" in source
    assert "Runtime entry-point verification failed" in source
    assert "Native command-contract generation failed" in source


def test_native_window_has_repeatable_smoke_and_capture_tools() -> None:
    root = windows_app._repo_root()
    smoke = (root / "tools" / "smoke_native_windows_ui.ps1").read_text(encoding="utf-8")
    capture = (root / "tools" / "capture_native_windows_app.ps1").read_text(
        encoding="utf-8"
    )
    layout = (root / "tools" / "validate_native_windows_layout.ps1").read_text(
        encoding="utf-8"
    )

    assert "SIMPLE_AI_TRADING_GUI_DRY_RUN" in smoke
    assert "SIMPLE_AI_TRADING_GUI_DRY_RUN_FAIL_COMMAND" in smoke
    assert "Failed configuration was followed by autonomous start" in smoke
    assert "Contract mismatch was followed by strategy mutation" in smoke
    assert "dry-run: simple-ai-trading autonomous stop" in smoke
    assert "dry-run: simple-ai-trading polymarket-model --enable-ai" in smoke
    assert "dry-run: simple-ai-trading polymarket-model --disable-ai" in smoke
    assert "dry-run: simple-ai-trading polymarket-live" in smoke
    assert (
        "polymarket-live --action autonomous --activation data/polymarket/live-activation.json"
        in smoke
    )
    assert "Cancelled configuration was followed by autonomous start" in smoke
    assert "Stop Binance" in smoke
    assert "Stop Polymarket" in smoke
    assert "Testnet live" in smoke
    assert "operator controls reconciling to backend state" in smoke
    assert "independent venue starts and stops" in smoke
    assert "unsafe ledger-only close all" in smoke
    assert "graceful close abandoned an active worker" in smoke
    assert "SetProcessDPIAware" in capture
    assert "PrintWindow" in capture
    assert "Captured window is too small" in capture
    assert "$StatusId = 111" in layout
    assert "$ModeId = 116" in layout
    assert "GetDpiForWindow($window)" in layout
    assert "GetDpiForSystem" not in layout
    assert "$TargetWidthDips * $dpi / 96" in layout
    assert "$TargetHeightDips * $dpi / 96" in layout
    assert "overview settings overlap telemetry footer" in layout
    assert "Assert-PixelHealth" in layout
    assert "API budget value" in layout


def _wide(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    escaped = escaped.replace("\r", " ").replace("\n", " ")
    return f'L"{escaped}"'


def test_runtime_ai_defaults_enabled_and_strategy_defaults_conservative() -> None:
    runtime = RuntimeConfig()
    strategy = StrategyConfig(leverage=999.0)

    assert runtime.ai_enabled is True
    assert runtime.ai_model == "qwen3:8b"
    assert runtime.ai_require_gpu is True
    assert runtime.ai_min_free_vram_gb == 8.0
    assert runtime.ai_min_model_parameters_b == 2.0
    assert strategy.risk_level == "conservative"
    assert strategy.reinvest_profits is False
    assert strategy.leverage == 20.0
    assert strategy.max_regime_unpredictability == 0.60
