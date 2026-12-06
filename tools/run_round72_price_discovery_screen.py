"""Run the frozen Round 72 spot/perpetual predictive-skill screen."""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import gc
import io
from importlib import metadata
from itertools import combinations
from pathlib import Path
import sys
import threading
import time
from typing import Sequence

from simple_ai_trading.array_contract import _finite_native_float64_number
from simple_ai_trading.compute import SUPPORTED_COMPUTE_BACKENDS
from simple_ai_trading.microstructure_warehouse import _MEMORY_LIMIT_PATTERN
from simple_ai_trading.price_discovery_dataset import build_price_discovery_datasets
from simple_ai_trading.json_contract import (
    _is_native_sha256,
    canonical_json_sha256 as _canonical_sha256,
    canonical_json_text as _canonical_json,
    decode_strict_json,
)
from simple_ai_trading.price_discovery_evaluation import (
    _validated_corpus_certificate,
    evaluate_price_discovery_primary,
)
from simple_ai_trading.price_discovery_model import run_price_discovery_models
from simple_ai_trading.progress_heartbeat import progress_heartbeat
from simple_ai_trading.spot_perpetual_corpus import (
    SpotPerpetualCorpusStore,
    load_frozen_round72_contract,
)
from simple_ai_trading.storage import (
    paths_refer_to_same_file,
    write_bytes_atomic,
    write_json_atomic,
)


DESIGN_DEFAULT = Path(
    "docs/model-research/action-value/round-072-spot-perpetual-price-discovery-design.json"
)
INVENTORY_DEFAULT = Path(
    "docs/model-research/action-value/round-072-spot-perpetual-inventory.json"
)
IMPLEMENTATION_DEFAULT = Path(
    "docs/model-research/action-value/round-072-price-discovery-implementation.json"
)
WAREHOUSE_DEFAULT = Path("data/microstructure.duckdb")
CORPUS_REPORT_DEFAULT = Path("data/round72-spot-perpetual-corpus-ingestion.json")
OUTPUT_DEFAULT = Path("data/round72-price-discovery-evaluation.json")
METRICS_DEFAULT = Path("data/round72-price-discovery-metrics.csv")
PROGRESS_DEFAULT = Path("data/round72-price-discovery.progress.json")


class ProgressWriter:
    """Serialized local progress receipts for one owned screen invocation."""

    def __init__(self, path: Path) -> None:
        """Initialize one independent progress sequence.

        Args:
            path: Admitted distinct local progress document destination.
        """
        self.path = path
        self.started = time.monotonic()
        self.sequence = 0
        self._lock = threading.Lock()

    def __call__(self, event: str, **details: object) -> None:
        """Publish one ordered local progress event and matching stderr line.

        Args:
            event: Registered event or heartbeat phase name.
            **details: JSON-compatible event diagnostics.

        Raises:
            OSError: Local receipt or stderr publication fails.
            ValueError: Diagnostics are not finite canonical JSON.
        """
        if type(event) is not str or not event.strip():
            raise ValueError("Round 72 progress event is invalid")
        with self._lock:
            sequence = self.sequence + 1
            payload = {
                "schema_version": "round-072-price-discovery-progress-v1",
                "round": 72,
                "sequence": sequence,
                "event": event,
                "updated_at_utc": datetime.now(UTC).isoformat(),
                "total_elapsed_seconds": round(time.monotonic() - self.started, 3),
                "details": details,
            }
            text = _canonical_json(payload)
            write_json_atomic(
                self.path, payload, indent=2, sort_keys=True, allow_nan=False
            )
            self.sequence = sequence
            print(text, file=sys.stderr, flush=True)


def _load_corpus_report(
    path: Path,
    *,
    inventory_sha256: str,
    warehouse_path: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    label = "Round 72 corpus completion report is invalid"
    try:
        with path.open("rb") as handle:
            raw = handle.read(1_048_577)
        if len(raw) > 1_048_576:
            raise ValueError(label)
        value = decode_strict_json(raw.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ValueError(label) from exc
    if not isinstance(value, dict):
        raise ValueError(label)
    canonical = dict(value)
    observed_hash = canonical.pop("report_sha256", "")
    reported_path = value.get("warehouse_path")
    if (
        not _is_native_sha256(observed_hash)
        or not _is_native_sha256(inventory_sha256)
        or type(reported_path) is not str
        or not reported_path.strip()
        or type(value.get("round")) is not int
        or value["round"] != 72
        or any(
            type(value.get(name)) is not int or value[name] != expected
            for name, expected in (
                ("completed_days", 69),
                ("completed_files", 414),
                ("completed_compressed_bytes", 5_964_131_852),
            )
        )
        or observed_hash != _canonical_sha256(canonical)
        or value.get("schema_version") != "round-072-spot-perpetual-corpus-ingestion-v1"
        or value.get("status") != "complete"
        or value.get("inventory_sha256") != inventory_sha256
        or Path(reported_path).resolve() != warehouse_path
        or any(
            value.get(name) is not False
            for name in (
                "raw_aggregate_trades_retained",
                "selected_archives_retained",
                "profitability_claim",
                "execution_or_fill_claim",
                "trading_authority",
            )
        )
    ):
        raise ValueError(label)
    try:
        certificate, _ = _validated_corpus_certificate(
            value.get("corpus_certificate"), inventory_sha256=inventory_sha256
        )
    except ValueError as exc:
        raise ValueError(label) from exc
    return value, certificate


def _package_versions() -> dict[str, str]:
    output: dict[str, str] = {}
    for name in ("duckdb", "lightgbm", "numba", "numpy", "scipy"):
        try:
            output[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            output[name] = "not-installed"
    return output


def _write_csv_atomic(path: Path, rows: list[dict[str, object]]) -> None:
    """Publish the exact ordered metrics CSV without replacing an existing file.

    Args:
        path: Unused final CSV destination.
        rows: Nonempty native rows with identical ordered column names.

    Raises:
        ValueError: Metrics rows are empty or their column order differs.
        OSError: The unused destination cannot be atomically published.
    """
    if not rows:
        raise ValueError("Round 72 metrics CSV cannot be empty")
    fields = tuple(rows[0])
    if any(tuple(row) != fields for row in rows):
        raise ValueError("Round 72 metrics CSV columns differ")
    with io.StringIO(newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        payload = handle.getvalue().encode("utf-8")
    write_bytes_atomic(path, payload, replace_existing=False)


def _metrics_rows(report: dict[str, object]) -> list[dict[str, object]]:
    report_sha256 = str(report["report_sha256"])
    rows: list[dict[str, object]] = []
    for raw in report["layer_reports"]:
        layer = dict(raw)
        head = str(layer["head"])
        if head == "binary_direction":
            comparisons = layer["prevalence_comparison"]
            for metric in ("log_loss", "brier_score"):
                value = comparisons[metric]
                rows.append(
                    {
                        "record_type": "layer_vs_uninformed_control",
                        "symbol": layer["symbol"],
                        "horizon_seconds": layer["horizon_seconds"],
                        "feature_layer": layer["feature_layer"],
                        "head": head,
                        "metric": metric,
                        "model_value": value["model"],
                        "baseline_value": value["training_prevalence_baseline"],
                        "relative_improvement": value["relative_improvement"],
                        "q_value": "",
                        "passed": "",
                        "evaluation_report_sha256": report_sha256,
                    }
                )
        else:
            controls = layer["controls"]
            for metric in ("mean_squared_error", "mean_absolute_error"):
                value = controls[metric]
                rows.append(
                    {
                        "record_type": "layer_vs_uninformed_control",
                        "symbol": layer["symbol"],
                        "horizon_seconds": layer["horizon_seconds"],
                        "feature_layer": layer["feature_layer"],
                        "head": head,
                        "metric": metric,
                        "model_value": value["model"],
                        "baseline_value": value["zero_return"],
                        "relative_improvement": value["skill_vs_zero"],
                        "q_value": "",
                        "passed": "",
                        "evaluation_report_sha256": report_sha256,
                    }
                )
    for raw in report["feature_comparisons"]:
        comparison = dict(raw)
        rows.append(
            {
                "record_type": "spot_perpetual_vs_perpetual_only",
                "symbol": comparison["symbol"],
                "horizon_seconds": comparison["horizon_seconds"],
                "feature_layer": "spot_perpetual",
                "head": comparison["head"],
                "metric": comparison["metric"],
                "model_value": comparison["challenger_mean_loss"],
                "baseline_value": comparison["baseline_mean_loss"],
                "relative_improvement": comparison["relative_improvement"],
                "q_value": comparison["q_value"],
                "passed": comparison["passed"],
                "evaluation_report_sha256": report_sha256,
            }
        )
    return rows


_SCREEN_PATH_FIELDS = (
    "design",
    "inventory",
    "implementation",
    "warehouse",
    "corpus_report",
    "output",
    "metrics",
    "progress",
)


def _screen_paths(arguments: argparse.Namespace) -> dict[str, Path]:
    """Resolve distinct screen paths without writing any input or output.

    Args:
        arguments: Parsed native input, warehouse and destination paths.

    Returns:
        Resolved paths keyed by their registered roles.

    Raises:
        ValueError: Path roles alias by name or existing filesystem identity.
        OSError: An existing file identity cannot be safely determined.
    """
    paths = {
        name: Path(getattr(arguments, name)).resolve() for name in _SCREEN_PATH_FIELDS
    }
    protected = paths["warehouse"].with_name(paths["warehouse"].name + ".wal")
    if any(
        paths_refer_to_same_file(left, right)
        for left, right in combinations((*paths.values(), protected), 2)
    ):
        raise ValueError("Round 72 screen paths must be distinct")
    return paths


def _require_unused_destinations(
    arguments: argparse.Namespace, paths: dict[str, Path]
) -> None:
    """Reject occupied final report destinations without modifying prior evidence.

    Args:
        arguments: Original parsed destination names.
        paths: Resolved distinct role paths.

    Raises:
        ValueError: A final report or metrics destination is already occupied.
    """
    if any(
        paths[name].exists() or Path(getattr(arguments, name)).is_symlink()
        for name in ("output", "metrics")
    ):
        raise ValueError("Round 72 screen final output destinations are occupied")


def _admit_runtime_controls(
    arguments: argparse.Namespace,
) -> tuple[str, str, int, float]:
    """Validate native screen controls before any source access.

    Args:
        arguments: Parsed backend, warehouse memory, thread and heartbeat controls.

    Returns:
        Registered normalized backend and memory limit, native thread count
        and finite heartbeat interval in seconds.

    Raises:
        ValueError: A control is coercive, unsupported or outside its bound.
    """
    if (
        type(arguments.compute_backend) is not str
        or arguments.compute_backend.strip().lower() not in SUPPORTED_COMPUTE_BACKENDS
        or type(arguments.memory_limit) is not str
        or not _MEMORY_LIMIT_PATTERN.fullmatch(arguments.memory_limit.strip())
        or type(arguments.threads) is not int
        or not 1 <= arguments.threads <= 32
        or not _finite_native_float64_number(arguments.heartbeat_seconds)
        or not 1.0 <= arguments.heartbeat_seconds <= 300.0
    ):
        raise ValueError("Round 72 screen runtime limits are invalid")
    return (
        arguments.compute_backend.strip().lower(),
        arguments.memory_limit.strip().upper(),
        arguments.threads,
        float(arguments.heartbeat_seconds),
    )


def _publish_screen_outputs(
    output_path: Path, metrics_path: Path, report: dict[str, object]
) -> None:
    """Publish CSV evidence first and the complete report as the final marker.

    Args:
        output_path: Unused final evaluation report destination.
        metrics_path: Unused final metrics CSV destination.
        report: Complete validated non-authoritative evaluation report.

    Raises:
        OSError: A final name is occupied or cannot be published safely.
        ValueError: Report metrics or strict JSON serialization differ.
    """
    rows = _metrics_rows(report)
    # A CSV without the final report is incomplete evidence. Never replace
    # a competing file or remove prior/partial evidence on failure.
    _write_csv_atomic(metrics_path, rows)
    write_json_atomic(
        output_path,
        report,
        indent=2,
        sort_keys=True,
        allow_nan=False,
        replace_existing=False,
    )


def run(arguments: argparse.Namespace) -> dict[str, object]:
    """Execute the exact frozen development-only price discovery screen.

    Args:
        arguments: Parsed distinct contract, read-only warehouse and unused
            final output paths plus native bounded runtime controls.

    Returns:
        Complete non-authoritative primary evaluation report; final report
        publication occurs only after metrics CSV publication.

    Raises:
        ValueError: Source, path, native runtime, model or report evidence differs.
        OSError: A source read or safe local output publication fails.
    """
    paths = _screen_paths(arguments)
    (
        design_path,
        inventory_path,
        implementation_path,
        warehouse_path,
        corpus_report_path,
        output_path,
        metrics_path,
        progress_path,
    ) = (paths[name] for name in _SCREEN_PATH_FIELDS)
    _require_unused_destinations(arguments, paths)
    backend, memory_limit, threads, heartbeat_seconds = _admit_runtime_controls(
        arguments
    )
    contract = load_frozen_round72_contract(design_path, inventory_path)
    corpus_report, certificate = _load_corpus_report(
        corpus_report_path,
        inventory_sha256=contract.inventory_sha256,
        warehouse_path=warehouse_path,
    )
    progress = ProgressWriter(progress_path)
    progress(
        "round72_screen_started",
        warehouse=str(warehouse_path),
        corpus_report_sha256=corpus_report["report_sha256"],
        inventory_sha256=contract.inventory_sha256,
        compute_backend=backend,
        memory_limit=memory_limit,
        threads=threads,
        package_versions=_package_versions(),
    )

    def forward(event: str, details: dict[str, object]) -> None:
        progress(event, **dict(details))

    with SpotPerpetualCorpusStore(
        warehouse_path,
        memory_limit=memory_limit,
        threads=threads,
        read_only=True,
    ) as store:
        with progress_heartbeat(
            progress,
            phase="round72_build_development_features",
            interval_seconds=heartbeat_seconds,
            details={
                "development_last_month": "2026-03",
                "terminal_months_excluded": ["2026-04", "2026-05", "2026-06"],
            },
        ):
            bundle = build_price_discovery_datasets(
                store,
                contract,
                implementation_path=implementation_path,
                progress=forward,
            )
    progress(
        "round72_development_features_complete",
        dataset_bundle_sha256=bundle.bundle_sha256,
        rows_by_symbol={value.symbol: value.rows for value in bundle.symbols},
        total_feature_bytes=bundle.total_feature_bytes,
        terminal_holdout_months_excluded=list(bundle.terminal_holdout_months_excluded),
    )
    with progress_heartbeat(
        progress,
        phase="round72_fit_primary_models",
        interval_seconds=heartbeat_seconds,
        details={"expected_models": 216},
    ):
        predictions = run_price_discovery_models(
            bundle,
            implementation_path=implementation_path,
            compute_backend=backend,
            progress=forward,
        )
    progress(
        "round72_primary_models_complete",
        model_run_sha256=predictions.run_sha256,
        models=len(predictions.blocks),
        backend_kind=predictions.backend_kind,
        backend_device=predictions.backend_device,
    )
    with progress_heartbeat(
        progress,
        phase="round72_statistical_gate",
        interval_seconds=heartbeat_seconds,
        details={"permutation_draws": 10_000, "bootstrap_draws": 10_000},
    ):
        report = evaluate_price_discovery_primary(
            predictions,
            implementation_path=implementation_path,
            corpus_certificate=certificate,
            progress=forward,
        )
    _publish_screen_outputs(output_path, metrics_path, report)
    progress(
        "round72_screen_completed",
        report_sha256=report["report_sha256"],
        metrics_path=str(metrics_path),
        primary_gate_passed=report["primary_gate_passed"],
        decision=report["decision"],
        profitability_claim=False,
    )
    del predictions, bundle
    gc.collect()
    return report


def build_parser() -> argparse.ArgumentParser:
    """Construct the registered standalone research screen CLI.

    Returns:
        Parser with distinct local path defaults and bounded runtime controls.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", default=str(DESIGN_DEFAULT))
    parser.add_argument("--inventory", default=str(INVENTORY_DEFAULT))
    parser.add_argument("--implementation", default=str(IMPLEMENTATION_DEFAULT))
    parser.add_argument("--warehouse", default=str(WAREHOUSE_DEFAULT))
    parser.add_argument("--corpus-report", default=str(CORPUS_REPORT_DEFAULT))
    parser.add_argument("--output", default=str(OUTPUT_DEFAULT))
    parser.add_argument("--metrics", default=str(METRICS_DEFAULT))
    parser.add_argument("--progress", default=str(PROGRESS_DEFAULT))
    parser.add_argument("--compute-backend", default="auto")
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--heartbeat-seconds", type=float, default=30.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI without changing prior or aliased research evidence.

    Args:
        argv: Optional explicit command-line arguments; omission uses process CLI.

    Returns:
        Exit code 0 for a passed research gate, 2 for a rejected gate, 1
        for a failed invocation, or 130 for interruption.
    """
    arguments = build_parser().parse_args(argv)
    started = time.monotonic()
    try:
        report = run(arguments)
    except KeyboardInterrupt:
        event = "round72_screen_interrupted"
        status = 130
        error = "KeyboardInterrupt"
    except Exception as exc:
        event = "round72_screen_failed"
        status = 1
        error = f"{type(exc).__name__}: {exc}"
    else:
        print(_canonical_json(report))
        return 0 if report["primary_gate_passed"] is True else 2
    payload = {
        "schema_version": "round-072-price-discovery-progress-v1",
        "round": 72,
        "event": event,
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "total_elapsed_seconds": round(time.monotonic() - started, 3),
        "details": {"error": error, "evaluation_report_published": False},
    }
    try:
        # Failed input admission must never turn a progress destination
        # alias into an overwrite of the original research evidence.
        paths = _screen_paths(arguments)
        _require_unused_destinations(arguments, paths)
        write_json_atomic(paths["progress"], payload, indent=2, sort_keys=True)
    except Exception:
        pass
    print(_canonical_json(payload), file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
