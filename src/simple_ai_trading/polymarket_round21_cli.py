"""Shared CLI/Windows controls for the independent Polymarket Round 21 workflow."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

import duckdb

from .polymarket_ai_veto import PolymarketAIVetoConfig
from .polymarket_round21_corpus_store import publish_round21_core_corpus
from .polymarket import PolymarketPublicClient
from .polymarket_recorder import PolymarketEvidenceStore
from .polymarket_round21_ai_operator import run_round21_development_ai_program
from .polymarket_round21_ai_selection import POLYMARKET_ROUND21_AI_CANDIDATES
from .polymarket_round21_ablation import (
    load_round21_probability_basis_ablation_result,
)
from .polymarket_round21_one_use import (
    build_round21_pretest_manifest,
    create_round21_one_use_claim,
    load_round21_completed_sealed_bundle,
)
from .polymarket_round21_operator import (
    assemble_round21_core_development,
    assemble_round21_matched_development,
    evaluate_round21_core_probability_basis,
    fit_round21_core_baseline,
    fit_round21_matched_optional_candidate,
)
from .polymarket_round21_economic_operator import (
    replay_round21_development_economics,
)
from .polymarket_round21_model import load_round21_development_artifact
from .polymarket_round21_sealed import build_round21_sealed_result_bundle
from .polymarket_round21_sealed_operator import (
    evaluate_round21_terminal_sealed_once,
)
from .polymarket_round21_shadow_runtime import (
    build_polymarket_round21_shadow_runtime_stack,
)
from .polymarket_round21_shadow_store import Round21ProspectiveShadowStore
from .polymarket_round21_sidecar_terminal import (
    build_round21_sidecar_terminal_manifest,
    load_round21_sidecar_terminal_manifest,
    write_round21_sidecar_terminal_manifest,
)
from .polymarket_round21_terminal import (
    build_round21_terminal_transport_manifest,
    load_round21_terminal_transport_manifest,
    write_round21_terminal_transport_manifest,
)
from .storage import write_json_atomic
from .polymarket_round21_cli_arguments import register_round21_parsers


def register_polymarket_round21_commands(
    subparsers: argparse._SubParsersAction,  # noqa: SLF001 - argparse has no public type
) -> None:
    register_round21_parsers(globals().__getitem__, subparsers)


def command_polymarket_round21_terminal(args: argparse.Namespace) -> int:
    output = Path(args.output)
    try:
        manifest = build_round21_terminal_transport_manifest(
            repository=Path(args.repository),
            plan_path=Path(args.campaign_plan),
            state_root=Path(args.state_root),
            observed_at_ms=args.observed_at_ms,
        )
        write_round21_terminal_transport_manifest(output, manifest)
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            f"polymarket-round21-terminal failed: {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        print(
            "Round 21 terminal transport sealed: "
            f"manifest={manifest['manifest_sha256']} "
            f"eligible_runs={len(manifest['eligible_run_ids'])} "
            f"output={output} authority=false"
        )
    return 0


def command_polymarket_round21_sidecar_terminal(args: argparse.Namespace) -> int:
    output = Path(args.output)
    try:
        manifest = build_round21_sidecar_terminal_manifest(
            plan_path=Path(args.campaign_plan),
            state_root=Path(args.state_root),
            observed_at_ms=args.observed_at_ms,
        )
        write_round21_sidecar_terminal_manifest(output, manifest)
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            "polymarket-round21-sidecar-terminal failed: "
            f"{exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        print(
            "Round 21 public Binance sidecar sealed: "
            f"manifest={manifest['manifest_sha256']} "
            f"eligible_runs={len(manifest['eligible_run_ids'])} "
            f"output={output} authority=false"
        )
    return 0


def command_polymarket_round21_corpus(args: argparse.Namespace) -> int:
    try:
        transport = load_round21_terminal_transport_manifest(
            Path(args.terminal_transport_manifest)
        )
        manifest = publish_round21_core_corpus(
            repository=Path(args.repository),
            source_database=Path(args.source_database),
            terminal_transport_manifest=transport,
            publication_directory=Path(args.publication_directory),
            observed_at_ms=args.observed_at_ms,
        )
    except (duckdb.Error, OSError, RuntimeError, ValueError) as exc:
        print(
            f"polymarket-round21-corpus failed: {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        print(
            "Round 21 core corpus published: "
            f"manifest={manifest['manifest_sha256']} "
            "authority=false"
        )
    return 0


def command_polymarket_round21_ablate_basis(args: argparse.Namespace) -> int:
    output = Path(args.output)
    try:
        if output.exists() or output.is_symlink():
            raise ValueError("probability-basis ablation output already exists")
        transport = load_round21_terminal_transport_manifest(
            Path(args.terminal_transport_manifest)
        )
        ablation = evaluate_round21_core_probability_basis(
            repository=Path(args.repository),
            publication_directory=Path(args.publication_directory),
            source_database=Path(args.source_database),
            terminal_transport_manifest=transport,
        )
        write_json_atomic(output, ablation, indent=2, sort_keys=True)
        file_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    except (duckdb.Error, OSError, RuntimeError, ValueError) as exc:
        print(
            f"polymarket-round21-ablate-basis failed: {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    result = {
        "schema_version": "polymarket-round21-basis-ablation-operator-result-v1",
        "result_path": str(output.resolve()),
        "result_file_sha256": file_sha256,
        "result_sha256": ablation["result_sha256"],
        "basis_accepted": ablation["basis_accepted"],
        "next_action": ablation["next_action"],
        "development_targets_accessed": True,
        "sealed_test_accessed": False,
        "economic_evaluation_completed": False,
        "profitability_claim": False,
        "paper_trading_authority": False,
        "live_trading_authority": False,
    }
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            "Round 21 probability basis evaluated: "
            f"accepted={str(ablation['basis_accepted']).lower()} "
            f"result={ablation['result_sha256']} file={file_sha256} "
            "profitability=false authority=false"
        )
    return 0


def command_polymarket_round21_fit_core(args: argparse.Namespace) -> int:
    output = Path(args.output)
    try:
        if output.exists() or output.is_symlink():
            raise ValueError("core-baseline output already exists")
        transport = load_round21_terminal_transport_manifest(
            Path(args.terminal_transport_manifest)
        )
        basis_ablation = load_round21_probability_basis_ablation_result(
            Path(args.basis_ablation_result)
        )
        artifact = fit_round21_core_baseline(
            publication_directory=Path(args.publication_directory),
            source_database=Path(args.source_database),
            terminal_transport_manifest=transport,
            basis_ablation_result=basis_ablation,
            compute_backend=str(args.compute_backend),
        )
        write_json_atomic(output, artifact, indent=2, sort_keys=True)
        file_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    except (duckdb.Error, OSError, RuntimeError, ValueError) as exc:
        print(
            f"polymarket-round21-fit-core failed: {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    result = {
        "schema_version": "polymarket-round21-core-fit-operator-result-v1",
        "artifact_path": str(output.resolve()),
        "artifact_file_sha256": file_sha256,
        "artifact_sha256": artifact["artifact_sha256"],
        "population_layer": "core",
        "optional_binance_comparison_completed": False,
        "sealed_test_accessed": False,
        "profitability_claim": False,
        "paper_trading_authority": False,
        "live_trading_authority": False,
    }
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            "Round 21 core baseline fitted: "
            f"artifact={result['artifact_sha256']} "
            f"file={file_sha256} optional_comparison=false authority=false"
        )
    return 0


def command_polymarket_round21_fit_matched(args: argparse.Namespace) -> int:
    output = Path(args.output)
    try:
        if output.exists() or output.is_symlink():
            raise ValueError("matched-model output already exists")
        transport = load_round21_terminal_transport_manifest(
            Path(args.terminal_transport_manifest)
        )
        sidecar_terminal = load_round21_sidecar_terminal_manifest(
            Path(args.sidecar_terminal_manifest)
        )
        basis_ablation = load_round21_probability_basis_ablation_result(
            Path(args.basis_ablation_result)
        )
        artifact = fit_round21_matched_optional_candidate(
            publication_directory=Path(args.publication_directory),
            source_database=Path(args.source_database),
            terminal_transport_manifest=transport,
            sidecar_database=Path(args.sidecar_database),
            sidecar_terminal_manifest=sidecar_terminal,
            basis_ablation_result=basis_ablation,
            compute_backend=str(args.compute_backend),
        )
        write_json_atomic(output, artifact, indent=2, sort_keys=True)
        file_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    except (duckdb.Error, OSError, RuntimeError, ValueError) as exc:
        print(
            f"polymarket-round21-fit-matched failed: {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    result = {
        "schema_version": "polymarket-round21-matched-fit-operator-result-v1",
        "artifact_path": str(output.resolve()),
        "artifact_file_sha256": file_sha256,
        "artifact_sha256": artifact["artifact_sha256"],
        "trained_layers": artifact["trained_layers"],
        "matched_predictive_comparison_completed": True,
        "economic_evaluation_completed": False,
        "sealed_test_accessed": False,
        "profitability_claim": False,
        "paper_trading_authority": False,
        "live_trading_authority": False,
    }
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            "Round 21 matched predictor candidates fitted: "
            f"artifact={result['artifact_sha256']} file={file_sha256} "
            "economic_evaluation=false authority=false"
        )
    return 0


def _load_round21_development_inputs(
    args: argparse.Namespace,
) -> tuple[dict[str, object], dict[str, object], object, str]:
    transport = load_round21_terminal_transport_manifest(
        Path(args.terminal_transport_manifest)
    )
    artifact = load_round21_development_artifact(Path(args.model_artifact))
    selected_layer = str(args.selected_layer)
    trained_layers = tuple(artifact["trained_layers"])
    if selected_layer not in trained_layers:
        raise ValueError("selected layer is unavailable in the model artifact")
    if trained_layers == ("core",):
        assembly = assemble_round21_core_development(
            publication_directory=Path(args.publication_directory),
            source_database=Path(args.source_database),
            terminal_transport_manifest=transport,
        )
    else:
        sidecar_database = str(args.sidecar_database or "").strip()
        sidecar_manifest_path = str(args.sidecar_terminal_manifest or "").strip()
        if not sidecar_database or not sidecar_manifest_path:
            raise ValueError(
                "matched model artifacts require the exact sidecar database "
                "and terminal manifest"
            )
        sidecar_terminal = load_round21_sidecar_terminal_manifest(
            Path(sidecar_manifest_path)
        )
        assembly = assemble_round21_matched_development(
            publication_directory=Path(args.publication_directory),
            source_database=Path(args.source_database),
            terminal_transport_manifest=transport,
            sidecar_database=Path(sidecar_database),
            sidecar_terminal_manifest=sidecar_terminal,
        )
    return transport, artifact, assembly, selected_layer


def command_polymarket_round21_evaluate_development(args: argparse.Namespace) -> int:
    output = Path(args.output)

    def progress(stage: str, payload: dict[str, object]) -> None:
        count = int(payload.get("condition_count", 0))
        if stage == "condition_replayed" and count != 1 and count % 100:
            return
        details = " ".join(f"{key}={value}" for key, value in payload.items())
        print(f"Round 21 development economics: {stage} {details}", file=sys.stderr)

    try:
        if output.exists() or output.is_symlink():
            raise ValueError("development-economic output already exists")
        transport, artifact, assembly, selected_layer = (
            _load_round21_development_inputs(args)
        )
        result = replay_round21_development_economics(
            source_database=Path(args.source_database),
            terminal_transport_manifest=transport,
            partition_policy=assembly.partition_policy,
            development_panels=(
                assembly.train,
                assembly.tune_calibration,
                assembly.tune_selection,
            ),
            development_model_artifact=artifact,
            core_publication_manifest_sha256=assembly.publication_manifest_sha256,
            selected_population_layer=selected_layer,
            initial_capital_quote=args.initial_capital_quote,
            minimum_edge_per_share=args.minimum_edge_per_share,
            builder_taker_fee_bps=args.builder_taker_fee_bps,
            progress=progress,
        )
        payload = result.asdict()
        write_json_atomic(output, payload, indent=2, sort_keys=True)
        file_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    except (duckdb.Error, OSError, RuntimeError, ValueError) as exc:
        print(
            "polymarket-round21-evaluate-development failed: "
            f"{exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            "Round 21 development economics complete: "
            f"result={result.result_sha256} file={file_sha256} "
            f"conditions={result.source_condition_count} "
            f"all_selected_gates={str(result.development_gate_passed).lower()} "
            "profitability_claim=false authority=false"
        )
    return 0


def command_polymarket_round21_ai_development(args: argparse.Namespace) -> int:
    output = Path(args.output)
    source_database = Path(args.source_database)
    cache_database = Path(args.ai_cache_database)
    sealed_requested = bool(args.acknowledge_one_use_test_access)
    sealed_paths = {
        "one-use store": args.one_use_store,
        "pretest output": args.pretest_output,
        "claim output": args.claim_output,
        "sealed output": args.sealed_output,
    }

    def progress(stage: str, payload: dict[str, object]) -> None:
        condition_count = int(payload.get("condition_count", 0))
        case = int(payload.get("case", 0))
        if (
            stage == "condition_replayed"
            and condition_count != 1
            and condition_count % 100
        ):
            return
        if stage == "polymarket_ai_veto" and case != 1 and case % 10:
            return
        details = " ".join(f"{key}={value}" for key, value in payload.items())
        print(f"Round 21 development AI: {stage} {details}", file=sys.stderr)

    try:
        if output.exists() or output.is_symlink():
            raise ValueError("development-AI output already exists")
        if sealed_requested != all(
            value is not None for value in sealed_paths.values()
        ):
            raise ValueError(
                "one-use sealed evaluation requires the acknowledgement, store, "
                "pretest, claim, and sealed output together"
            )
        if not sealed_requested and any(
            value is not None for value in sealed_paths.values()
        ):
            raise ValueError(
                "sealed evaluation paths require --acknowledge-one-use-test-access"
            )
        if sealed_requested:
            for name, value in sealed_paths.items():
                path = Path(str(value))
                if path.exists() or path.is_symlink():
                    raise ValueError(f"{name} already exists")
        if source_database.resolve() == cache_database.resolve():
            raise ValueError("AI cache database must be separate from source evidence")
        risk_path = Path(args.risk_benchmark_evidence)
        if not risk_path.is_file():
            raise ValueError("AI risk benchmark evidence is unavailable")
        risk_sha256 = hashlib.sha256(risk_path.read_bytes()).hexdigest()
        transport, artifact, assembly, selected_layer = (
            _load_round21_development_inputs(args)
        )
        expected_digests = {
            "qwen3.5:9b": str(args.qwen3_5_9b_digest).strip().lower(),
            "fin-r1:8b": str(args.fin_r1_8b_digest).strip().lower(),
            "fino1:8b": str(args.fino1_8b_digest).strip().lower(),
        }
        configs = tuple(
            PolymarketAIVetoConfig(
                model=model,
                base_url=str(args.ollama_url),
                timeout_seconds=float(args.ai_timeout_seconds),
                minimum_approval_confidence=float(args.ai_minimum_confidence),
                maximum_advisory_latency_seconds=float(args.ai_maximum_latency_seconds),
            )
            for model in POLYMARKET_ROUND21_AI_CANDIDATES
        )
        with PolymarketEvidenceStore(
            cache_database,
            memory_limit="512MB",
            threads=1,
        ) as cache_store:
            result = run_round21_development_ai_program(
                source_database=source_database,
                terminal_transport_manifest=transport,
                partition_policy=assembly.partition_policy,
                development_panels=(
                    assembly.train,
                    assembly.tune_calibration,
                    assembly.tune_selection,
                ),
                development_model_artifact=artifact,
                core_publication_manifest_sha256=(assembly.publication_manifest_sha256),
                selected_population_layer=selected_layer,
                risk_benchmark_evidence_sha256=risk_sha256,
                configs=configs,
                expected_model_digests=expected_digests,
                cache_store=cache_store,
                initial_capital_quote=args.initial_capital_quote,
                minimum_edge_per_share=args.minimum_edge_per_share,
                builder_taker_fee_bps=args.builder_taker_fee_bps,
                progress=progress,
            )
        pretest = None
        claim = None
        nominated_report = None
        nominated_comparison = None
        if sealed_requested:
            optional_terminal_sha256 = None
            if selected_layer != "core":
                sidecar_terminal = load_round21_sidecar_terminal_manifest(
                    args.sidecar_terminal_manifest
                )
                optional_terminal_sha256 = str(sidecar_terminal["manifest_sha256"])
            pretest = build_round21_pretest_manifest(
                args.repository,
                selected_population_layer=selected_layer,
                core_corpus_publication_directory=args.publication_directory,
                optional_campaign_terminal_sha256=optional_terminal_sha256,
                development_model_artifact=artifact,
                development_economic_matrix=result.economic_result.selected_matrix,
                development_optional_comparison=(
                    result.economic_result.optional_comparison
                ),
                development_ai_selection=result.candidate_selection,
            )
            claim = create_round21_one_use_claim(pretest)
            nominee = result.candidate_selection.nominated_model
            if nominee is not None:
                nominated_report = next(
                    value
                    for value in result.benchmark_result.reports
                    if value.config.model == nominee
                )
                nominated_comparison = next(
                    value
                    for value in result.replay_result.comparisons
                    if value.model == nominee
                )
        write_json_atomic(output, result.asdict(), indent=2, sort_keys=True)
        file_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
        sealed_outcome = None
        sealed_file_sha256 = None
        if sealed_requested:
            if pretest is None or claim is None:
                raise AssertionError("Round 21 sealed pretest is unavailable")
            write_json_atomic(
                Path(str(args.pretest_output)),
                pretest.asdict(),
                indent=2,
                sort_keys=True,
            )
            write_json_atomic(
                Path(str(args.claim_output)),
                claim.asdict(),
                indent=2,
                sort_keys=True,
            )
            sidecar_terminal = (
                None
                if selected_layer == "core"
                else load_round21_sidecar_terminal_manifest(
                    args.sidecar_terminal_manifest
                )
            )
            with PolymarketEvidenceStore(
                cache_database,
                memory_limit="512MB",
                threads=1,
            ) as cache_store:
                sealed_outcome = evaluate_round21_terminal_sealed_once(
                    store_path=Path(str(args.one_use_store)),
                    claim=claim,
                    pretest=pretest,
                    publication_directory=args.publication_directory,
                    source_database=source_database,
                    terminal_transport_manifest=transport,
                    development_model_artifact=artifact,
                    development_ai_report=nominated_report,
                    development_ai_comparison=nominated_comparison,
                    sidecar_database=(
                        None if selected_layer == "core" else args.sidecar_database
                    ),
                    sidecar_terminal_manifest=sidecar_terminal,
                    initial_capital_quote=args.initial_capital_quote,
                    minimum_edge_per_share=args.minimum_edge_per_share,
                    builder_taker_fee_bps=args.builder_taker_fee_bps,
                    cache_store=cache_store,
                    progress=progress,
                )
            sealed_payload = build_round21_sealed_result_bundle(sealed_outcome.result)
            sealed_path = Path(str(args.sealed_output))
            write_json_atomic(
                sealed_path,
                sealed_payload,
                indent=2,
                sort_keys=True,
            )
            sealed_file_sha256 = hashlib.sha256(sealed_path.read_bytes()).hexdigest()
    except (duckdb.Error, OSError, RuntimeError, ValueError) as exc:
        print(
            "polymarket-round21-ai-development failed: "
            f"{exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    summary = {
        "schema_version": "polymarket-round21-ai-development-operator-v1",
        "result_sha256": result.result_sha256,
        "artifact_file_sha256": file_sha256,
        "condition_count": result.economic_result.source_condition_count,
        "candidate_count": len(result.replay_result.comparisons),
        "qualified_candidate_count": (
            result.candidate_selection.qualified_candidate_count
        ),
        "nominated_model": result.candidate_selection.nominated_model,
        "target_accessed": sealed_requested,
        "sealed_candidate_accepted": (
            None if sealed_outcome is None else sealed_outcome.result.candidate_accepted
        ),
        "sealed_ai_enabled_candidate": (
            None
            if sealed_outcome is None
            else sealed_outcome.result.ai_enabled_candidate
        ),
        "sealed_artifact_file_sha256": sealed_file_sha256,
        "profitability_claim": False,
        "paper_trading_authority": False,
        "live_trading_authority": False,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            "Round 21 development AI complete: "
            f"result={result.result_sha256} file={file_sha256} "
            f"conditions={result.economic_result.source_condition_count} "
            f"qualified={result.candidate_selection.qualified_candidate_count} "
            f"nominee={result.candidate_selection.nominated_model or 'none'} "
            f"sealed={str(sealed_requested).lower()} "
            f"accepted={str(None if sealed_outcome is None else sealed_outcome.result.candidate_accepted).lower()} "
            "profitability_claim=false authority=false"
        )
    return 0


def command_polymarket_round21_recover_sealed(args: argparse.Namespace) -> int:
    store = Path(args.one_use_store)
    output = Path(args.output)
    try:
        if store.is_symlink() or not store.is_file():
            raise ValueError("completed one-use store is unavailable")
        if output.exists() or output.is_symlink():
            raise ValueError("sealed recovery output already exists")
        bundle = load_round21_completed_sealed_bundle(store)
        write_json_atomic(output, bundle, indent=2, sort_keys=True)
        file_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
        print(
            "polymarket-round21-recover-sealed failed: "
            f"{exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    result = bundle["result"]
    summary = {
        "schema_version": "polymarket-round21-sealed-recovery-v1",
        "result_sha256": result["result_sha256"],
        "candidate_accepted": result["candidate_accepted"],
        "ai_enabled_candidate": result["ai_enabled_candidate"],
        "artifact_file_sha256": file_sha256,
        "test_access_reopened": False,
        "profitability_claim": False,
        "paper_trading_authority": False,
        "live_trading_authority": False,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            "Round 21 sealed result recovered: "
            f"result={summary['result_sha256']} file={file_sha256} "
            "test_access_reopened=false authority=false"
        )
    return 0


def _required_shadow_argument(value: object, *, name: str) -> str:
    selected = str(value or "").strip()
    if not selected:
        raise ValueError(f"{name} is required for shadow run")
    return selected


def _shadow_payload(audit: object, *, action: str) -> dict[str, object]:
    run = audit.run
    terminal = audit.terminal
    return {
        "schema_version": "polymarket-round21-shadow-operator-result-v1",
        "action": action,
        "venue": "polymarket",
        "asset": "BTC",
        "market_variant": "fiveminute",
        "run_id": run.run_id,
        "source_model_artifact_sha256": run.source_model_artifact_sha256,
        "sealed_result_sha256": run.sealed_result_sha256,
        "population_layer": run.population_layer,
        "started_at_ms": run.started_at_ms,
        "run_sha256": run.run_sha256,
        "prediction_count": audit.prediction_count,
        "observed_count": audit.observed_count,
        "abstention_count": audit.abstention_count,
        "last_record_sha256": audit.last_record_sha256,
        "terminal": {
            "status": terminal.status,
            "reason": terminal.reason,
            "finished_at_ms": terminal.finished_at_ms,
            "terminal_sha256": terminal.terminal_sha256,
        },
        "integrity_passed": audit.integrity_passed,
        "target_accessed": False,
        "credentials_used": False,
        "account_connected": False,
        "binance_execution_connected": False,
        "grants_execution_authority": False,
        "profitability_claim": False,
        "paper_trading_authority": False,
        "live_trading_authority": False,
    }


def _render_shadow(payload: dict[str, object], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    terminal = payload["terminal"]
    print(
        "Round 21 no-order shadow: "
        f"action={payload['action']} run={payload['run_id']} "
        f"status={terminal['status']} predictions={payload['prediction_count']} "
        "authority=false"
    )


def command_polymarket_round21_shadow(args: argparse.Namespace) -> int:
    action = str(args.action)
    database = Path(args.shadow_database)
    public_client: PolymarketPublicClient | None = None
    stack = None
    try:
        if action == "audit":
            if not database.is_file():
                raise ValueError("shadow database is unavailable for audit")
            with Round21ProspectiveShadowStore(database) as store:
                run_id = str(args.run_id or "").strip()
                if not run_id:
                    run_ids = store.run_ids()
                    if len(run_ids) != 1:
                        raise ValueError(
                            "run-id is required unless exactly one shadow run exists"
                        )
                    run_id = run_ids[0]
                audit = store.audit_run(run_id)
        else:
            duration = float(args.duration_seconds)
            if not 5 <= duration <= 2_592_000:
                raise ValueError("duration-seconds must lie in [5, 2592000]")
            public_client = PolymarketPublicClient()
            stack = build_polymarket_round21_shadow_runtime_stack(
                public_client=public_client,
                model_artifact_path=_required_shadow_argument(
                    args.model_artifact,
                    name="model-artifact",
                ),
                expected_model_file_sha256=_required_shadow_argument(
                    args.model_file_sha256,
                    name="model-file-sha256",
                ),
                evaluation_report_path=_required_shadow_argument(
                    args.evaluation_report,
                    name="evaluation-report",
                ),
                expected_evaluation_file_sha256=_required_shadow_argument(
                    args.evaluation_file_sha256,
                    name="evaluation-file-sha256",
                ),
                shadow_database_path=database,
                run_id=args.run_id,
                discovery_interval_seconds=float(args.discovery_seconds),
                poll_interval_seconds=float(args.poll_seconds),
                queue_capacity=int(args.queue_capacity),
            )
            scheduled_end_ms = int(time.time_ns() // 1_000_000 + duration * 1_000)
            audit = asyncio.run(
                stack.runner.run(
                    asyncio.Event(),
                    scheduled_end_ms=scheduled_end_ms,
                )
            )
        payload = _shadow_payload(audit, action=action)
        _render_shadow(payload, as_json=bool(args.json))
        return 0
    except KeyboardInterrupt:
        print("polymarket-round21-shadow interrupted", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, sqlite3.Error, TypeError, ValueError) as exc:
        print(
            f"polymarket-round21-shadow failed: {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    finally:
        if stack is not None:
            stack.close()
        if public_client is not None:
            public_client.session.close()


__all__ = [
    "command_polymarket_round21_ablate_basis",
    "command_polymarket_round21_ai_development",
    "command_polymarket_round21_corpus",
    "command_polymarket_round21_fit_core",
    "command_polymarket_round21_recover_sealed",
    "command_polymarket_round21_shadow",
    "command_polymarket_round21_terminal",
    "register_polymarket_round21_commands",
]
