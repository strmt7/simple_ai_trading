"""Ingest the exact frozen Round 72 spot/perpetual flow corpus."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import combinations
from pathlib import Path
import sys
import time

import requests

from simple_ai_trading.array_contract import _finite_native_float64_number
from simple_ai_trading.microstructure_warehouse import (
    _MEMORY_LIMIT_PATTERN,
    create_archive_http_session,
)
from simple_ai_trading.json_contract import (
    _is_native_sha256,
    canonical_json_sha256 as _canonical_sha256,
)
from simple_ai_trading.progress_heartbeat import (
    AtomicProgressWriter,
    progress_heartbeat,
)
from simple_ai_trading.spot_perpetual_corpus import (
    FlowDayIngestResult,
    FrozenFlowContract,
    FrozenFlowDay,
    SpotPerpetualCorpusStore,
    load_frozen_round72_contract,
    validate_frozen_round72_certificate,
)
from simple_ai_trading.spot_perpetual_flow import SECONDS_PER_DAY
from simple_ai_trading.storage import (
    path_overlaps_duckdb_storage,
    paths_refer_to_same_file,
    write_json_atomic,
)


DESIGN_DEFAULT = Path(
    "docs/model-research/action-value/round-072-spot-perpetual-price-discovery-design.json"
)
INVENTORY_DEFAULT = Path(
    "docs/model-research/action-value/round-072-spot-perpetual-inventory.json"
)
WAREHOUSE_DEFAULT = Path("data/microstructure.duckdb")
OUTPUT_DEFAULT = Path("data/round72-spot-perpetual-corpus-ingestion.json")
PROGRESS_DEFAULT = Path("data/round72-spot-perpetual-corpus-ingestion.progress.json")
_REPORT_SCHEMA = "round-072-spot-perpetual-corpus-ingestion-v1"


class ProgressWriter(AtomicProgressWriter):
    """Serialized local progress receipts for one owned ingestion invocation."""

    def __init__(self, path: Path) -> None:
        """Initialize one independent progress sequence.

        Args:
            path: Admitted distinct local progress document destination.
        """
        super().__init__(
            path,
            schema_version="round-072-corpus-ingestion-progress-v1",
            research_round=72,
            wall_clock=lambda: datetime.now(UTC).isoformat(),
            monotonic=lambda: time.monotonic(),
            emit=lambda text: print(text, file=sys.stderr, flush=True),
            writer=lambda *args, **kwargs: write_json_atomic(*args, **kwargs),
        )


class ProgressThrottle:
    def __init__(
        self,
        writer: ProgressWriter,
        *,
        period: str,
        day_index: int,
        total_days: int,
        interval_seconds: float,
    ) -> None:
        """Initialize bounded native source-day progress throttling.

        Args:
            writer: Callable strict local progress sink.
            period: Canonical selected UTC source date.
            day_index: Native one-based source-day position.
            total_days: Native complete source-day count.
            interval_seconds: Finite positive native emit interval in seconds.

        Raises:
            ValueError: Source-day identity, counts or progress controls differ.
        """
        if (
            not callable(writer)
            or type(period) is not str
            or type(day_index) is not int
            or type(total_days) is not int
            or not 1 <= day_index <= total_days <= 1_000_000
            or not _finite_native_float64_number(interval_seconds)
            or not 0.0 < interval_seconds <= 300.0
        ):
            raise ValueError("Round 72 source progress controls are invalid")
        try:
            if date.fromisoformat(period).isoformat() != period:
                raise ValueError("noncanonical source date")
        except ValueError as exc:
            raise ValueError("Round 72 source progress period is invalid") from exc
        self.writer = writer
        self.period = period
        self.day_index = day_index
        self.total_days = total_days
        self.interval_seconds = interval_seconds
        self.last_emit: float | None = None

    def __call__(self, phase: str, current: int, total: int | None) -> None:
        """Emit the first, completed or interval-admitted source progress event.

        Args:
            phase: Nonempty native source operation name.
            current: Native nonnegative completed unit count.
            total: Optional native nonnegative expected unit count.

        Raises:
            ValueError: Operation identity or native counts are invalid.
            OSError: Progress publication fails.
        """
        if (
            type(phase) is not str
            or not phase.strip()
            or type(current) is not int
            or not 0 <= current < 2**63
            or (
                total is not None and (type(total) is not int or not 0 <= total < 2**63)
            )
        ):
            raise ValueError("Round 72 source progress population is invalid")
        now = time.monotonic()
        finished = total is not None and current >= total
        if (
            not finished
            and self.last_emit is not None
            and now - self.last_emit < self.interval_seconds
        ):
            return
        self.writer(
            "source_progress",
            period=self.period,
            day_index=self.day_index,
            total_days=self.total_days,
            phase=phase,
            current=current,
            total=total,
        )
        self.last_emit = now


def _terminal_report(
    *,
    status: str,
    event: str,
    error: str,
    started_at_utc: str,
) -> dict[str, object]:
    """Build a non-authoritative failed or interrupted ingestion receipt.

    Args:
        status: Retained terminal status.
        event: Registered terminal progress event name.
        error: Diagnostic text from the originating operation.
        started_at_utc: UTC ISO-8601 invocation start time.

    Returns:
        Canonical hash-bound terminal report.
    """
    without_hash: dict[str, object] = {
        "schema_version": _REPORT_SCHEMA,
        "round": 72,
        "status": status,
        "event": event,
        "started_at_utc": started_at_utc,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "profitability_claim": False,
        "trading_authority": False,
        "error": error,
    }
    return {**without_hash, "report_sha256": _canonical_sha256(without_hash)}


_INGESTION_PATH_FIELDS = (
    "design",
    "inventory",
    "warehouse",
    "cache_root",
    "output",
    "progress",
)


def _ingestion_paths(arguments: argparse.Namespace) -> dict[str, Path]:
    """Resolve all native local ingestion paths and protect warehouse companions.

    Args:
        arguments: Parsed source, warehouse, cache and destination paths.

    Returns:
        Resolved source, warehouse, cache and report roles.
    """
    paths = {
        name: Path(getattr(arguments, name)).resolve()
        for name in _INGESTION_PATH_FIELDS
    }
    return paths


def _ingestion_destination_is_protected(
    path: Path, arguments: argparse.Namespace, paths: dict[str, Path]
) -> bool:
    """Protect local source, warehouse companions and all archive cache descendants."""
    return (
        path_overlaps_duckdb_storage(path, Path(arguments.warehouse))
        or any(
            paths_refer_to_same_file(path, paths[name])
            for name in ("design", "inventory", "cache_root")
        )
        or path.resolve().is_relative_to(paths["cache_root"])
    )


def _output_occupied(arguments: argparse.Namespace, output_path: Path) -> bool:
    """Determine whether the requested final evidence name is already occupied.

    Args:
        arguments: Original parsed output name.
        output_path: Resolved final output path.

    Returns:
        Whether an existing file, directory or dangling symbolic link is present.
    """
    return output_path.exists() or Path(arguments.output).is_symlink()


def _admit_ingestion_controls(
    arguments: argparse.Namespace,
) -> tuple[str, int, int, float, float, int]:
    """Admit native bounded ingestion controls without opening any sources.

    Args:
        arguments: Parsed memory, thread, retry, heartbeat, timeout and byte controls.

    Returns:
        Normalized memory limit, thread and retry counts, heartbeat and timeout
        in seconds, and exact maximum uncompressed bytes.

    Raises:
        ValueError: A native runtime limit or registered memory string differs.
    """
    if (
        type(arguments.memory_limit) is not str
        or not _MEMORY_LIMIT_PATTERN.fullmatch(arguments.memory_limit.strip())
        or type(arguments.threads) is not int
        or not 1 <= arguments.threads <= 32
        or type(arguments.network_retries) is not int
        or not 1 <= arguments.network_retries <= 100
        or not _finite_native_float64_number(arguments.heartbeat_seconds)
        or not 1.0 <= arguments.heartbeat_seconds <= 300.0
        or not _finite_native_float64_number(arguments.timeout)
        or not 1.0 <= arguments.timeout <= 900.0
        or type(arguments.maximum_uncompressed_gb) is not int
        or not 1 <= arguments.maximum_uncompressed_gb <= 16
    ):
        raise ValueError("Round 72 ingestion runtime limits are invalid")
    return (
        arguments.memory_limit.strip().upper(),
        arguments.threads,
        arguments.network_retries,
        float(arguments.heartbeat_seconds),
        float(arguments.timeout),
        arguments.maximum_uncompressed_gb * 1024**3,
    )


def _admit_day_result(
    result: FlowDayIngestResult, day: FrozenFlowDay, contract: FrozenFlowContract
) -> None:
    """Verify native completed/reused source-day evidence before aggregating it.

    Args:
        result: Retained day ingestion or exact reuse result.
        day: Registered selected source day.
        contract: Frozen source inventory and stream contract.

    Raises:
        ValueError: Result identity, native population or completion status differs.
    """
    label = "Round 72 ingestion day result differs"
    if not isinstance(result, FlowDayIngestResult):
        raise ValueError(label)
    if (
        not _is_native_sha256(result.day_id)
        or result.day_id != day.contract_sha256(contract.inventory_sha256)
        or type(result.period) is not str
        or result.period != day.period
        or type(result.status) is not str
        or result.status not in ("complete", "skipped")
        or any(
            type(value) is not int or not 0 < value < 2**63
            for value in (
                result.source_count,
                result.flow_rows,
                result.compressed_bytes,
                result.uncompressed_bytes,
            )
        )
        or result.source_count != len(day.archives)
        or result.flow_rows != len(contract.symbols) * SECONDS_PER_DAY
        or result.compressed_bytes != day.compressed_bytes
        or result.uncompressed_bytes <= result.compressed_bytes
        or not _is_native_sha256(result.combined_flow_sha256)
    ):
        raise ValueError(label)


def run(arguments: argparse.Namespace) -> dict[str, object]:
    """Ingest only the registered frozen corpus after explicit operator approval.

    Args:
        arguments: Parsed distinct source, warehouse, cache and unused
            destination paths plus bounded native resource and retry controls.

    Returns:
        Complete hash-bound source corpus report with no trading authority.

    Raises:
        ValueError: A frozen source, runtime, result or certificate contract differs.
        OSError: Local evidence or warehouse operations fail.
        requests.RequestException: The bounded source retry policy is exhausted.
    """
    started_at_utc = datetime.now(UTC).isoformat()
    paths = _ingestion_paths(arguments)
    if (
        any(
            paths_refer_to_same_file(left, right)
            for left, right in combinations(paths.values(), 2)
        )
        or any(
            path_overlaps_duckdb_storage(path, Path(arguments.warehouse))
            for name, path in paths.items()
            if name != "warehouse"
        )
        or any(
            path.is_relative_to(paths["cache_root"])
            for name, path in paths.items()
            if name != "cache_root"
        )
    ):
        raise ValueError("Round 72 ingestion paths must be distinct")
    (
        design_path,
        inventory_path,
        warehouse_path,
        cache_root,
        output_path,
        progress_path,
    ) = (paths[name] for name in _INGESTION_PATH_FIELDS)
    if _output_occupied(arguments, output_path):
        raise ValueError("Round 72 ingestion output destination is occupied")
    (
        memory_limit,
        threads,
        retries,
        heartbeat_seconds,
        timeout_seconds,
        maximum_uncompressed_bytes,
    ) = _admit_ingestion_controls(arguments)
    contract = load_frozen_round72_contract(design_path, inventory_path)
    progress = ProgressWriter(progress_path)
    progress(
        "frozen_contract_verified",
        design_sha256=contract.design_sha256,
        inventory_sha256=contract.inventory_sha256,
        days=len(contract.days),
        files=contract.expected_files,
        compressed_bytes=contract.selected_compressed_bytes,
        expected_flow_rows=contract.expected_rows,
    )

    completed_days = 0
    ingested_days = 0
    reused_days = 0
    completed_files = 0
    completed_bytes = 0
    day_results: list[dict[str, object]] = []
    with (
        SpotPerpetualCorpusStore(
            warehouse_path,
            cache_root=cache_root,
            memory_limit=memory_limit,
            threads=threads,
        ) as store,
        create_archive_http_session() as session,
    ):
        for day_index, day in enumerate(contract.days, start=1):
            throttle = ProgressThrottle(
                progress,
                period=day.period,
                day_index=day_index,
                total_days=len(contract.days),
                interval_seconds=heartbeat_seconds,
            )
            result = None
            for attempt in range(1, retries + 1):
                try:
                    with progress_heartbeat(
                        progress,
                        phase="spot_perpetual_day_ingestion",
                        interval_seconds=heartbeat_seconds,
                        details={
                            "period": day.period,
                            "day_index": day_index,
                            "total_days": len(contract.days),
                            "attempt": attempt,
                        },
                    ):
                        result = store.ingest_day(
                            day,
                            inventory_sha256=contract.inventory_sha256,
                            timeout_seconds=timeout_seconds,
                            maximum_uncompressed_bytes=maximum_uncompressed_bytes,
                            session=session,
                            progress=throttle,
                        )
                    break
                except requests.RequestException as exc:
                    if attempt >= retries:
                        raise
                    delay = min(300.0, float(2 ** min(attempt, 8)))
                    progress(
                        "network_retry",
                        period=day.period,
                        day_index=day_index,
                        total_days=len(contract.days),
                        attempt=attempt,
                        retry_in_seconds=delay,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    time.sleep(delay)
            if result is None:
                raise RuntimeError("Round 72 day ingestion ended without a result")
            _admit_day_result(result, day, contract)
            completed_days += 1
            completed_files += result.source_count
            completed_bytes += result.compressed_bytes
            if result.status == "skipped":
                reused_days += 1
            else:
                ingested_days += 1
            day_results.append(
                {
                    "day_id": result.day_id,
                    "period": result.period,
                    "status": result.status,
                    "source_count": result.source_count,
                    "flow_rows": result.flow_rows,
                    "compressed_bytes": result.compressed_bytes,
                    "uncompressed_bytes": result.uncompressed_bytes,
                    "combined_flow_sha256": result.combined_flow_sha256,
                }
            )
            progress(
                "day_completed",
                period=day.period,
                day_index=day_index,
                total_days=len(contract.days),
                status=result.status,
                completed_days=completed_days,
                ingested_days=ingested_days,
                reused_days=reused_days,
                completed_files=completed_files,
                completed_compressed_bytes=completed_bytes,
                planned_compressed_bytes=contract.selected_compressed_bytes,
            )

        with progress_heartbeat(
            progress,
            phase="spot_perpetual_corpus_certification",
            interval_seconds=heartbeat_seconds,
            details={
                "days": len(contract.days),
                "expected_flow_rows": contract.expected_rows,
            },
        ):
            certificate = store.certify_corpus(contract, verify_fingerprints=True)
        certificate, _ = validate_frozen_round72_certificate(
            certificate, inventory_sha256=contract.inventory_sha256
        )
        if (
            certificate["day_count"] != len(contract.days)
            or certificate["source_count"] != contract.expected_files
            or certificate["flow_rows"] != contract.expected_rows
            or certificate["compressed_bytes"] != contract.selected_compressed_bytes
            or completed_days != certificate["day_count"]
            or completed_files != certificate["source_count"]
            or completed_bytes != certificate["compressed_bytes"]
        ):
            raise ValueError("Round 72 corpus certificate totals differ")
        store.connect().execute("CHECKPOINT")

    retained_selected_archives = []
    for day in contract.days:
        for archive in day.archives:
            market = "spot" if archive.market_type == "spot" else "usdm"
            candidate = (
                cache_root
                / "binance"
                / market
                / "aggTrades"
                / archive.symbol
                / Path(archive.url).name
            )
            if candidate.exists():
                retained_selected_archives.append(str(candidate))
    if retained_selected_archives:
        raise ValueError("Round 72 selected ZIPs remain after certified ingestion")

    without_hash: dict[str, object] = {
        "schema_version": _REPORT_SCHEMA,
        "round": 72,
        "status": "complete",
        "started_at_utc": started_at_utc,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "design_path": str(design_path),
        "design_sha256": contract.design_sha256,
        "inventory_path": str(inventory_path),
        "inventory_sha256": contract.inventory_sha256,
        "inventory_file_sha256": contract.inventory_file_sha256,
        "warehouse_path": str(warehouse_path),
        "warehouse_bytes": warehouse_path.stat().st_size,
        "completed_days": completed_days,
        "ingested_days": ingested_days,
        "reused_days": reused_days,
        "completed_files": completed_files,
        "completed_compressed_bytes": completed_bytes,
        "raw_aggregate_trades_retained": False,
        "selected_archives_retained": False,
        "profitability_claim": False,
        "execution_or_fill_claim": False,
        "trading_authority": False,
        "day_results": day_results,
        "corpus_certificate": certificate,
    }
    report = {**without_hash, "report_sha256": _canonical_sha256(without_hash)}
    write_json_atomic(
        output_path,
        report,
        indent=2,
        sort_keys=True,
        allow_nan=False,
        replace_existing=False,
    )
    progress(
        "round72_spot_perpetual_corpus_complete",
        report_sha256=report["report_sha256"],
        days=completed_days,
        files=completed_files,
        flow_rows=certificate["flow_rows"],
        warehouse_bytes=without_hash["warehouse_bytes"],
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    """Construct the registered standalone corpus ingestion CLI.

    Returns:
        Parser with distinct local paths and bounded native resource controls.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", default=str(DESIGN_DEFAULT))
    parser.add_argument("--inventory", default=str(INVENTORY_DEFAULT))
    parser.add_argument("--warehouse", default=str(WAREHOUSE_DEFAULT))
    parser.add_argument("--cache-root", default="data/archive-cache")
    parser.add_argument("--output", default=str(OUTPUT_DEFAULT))
    parser.add_argument("--progress", default=str(PROGRESS_DEFAULT))
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--network-retries", type=int, default=12)
    parser.add_argument("--heartbeat-seconds", type=float, default=30.0)
    parser.add_argument("--maximum-uncompressed-gb", type=int, default=8)
    return parser


def _write_terminal_artifacts(
    arguments: argparse.Namespace,
    report: dict[str, object],
) -> None:
    """Publish terminal evidence only at independently admitted unused names.

    Args:
        arguments: Parsed original file and cache role paths.
        report: Strict hash-bound failed or interrupted report.

    Raises:
        OSError: An admitted local destination cannot be safely published.
    """
    paths = _ingestion_paths(arguments)
    output_path, progress_path = paths["output"], paths["progress"]
    shared = paths_refer_to_same_file(output_path, progress_path)
    safe_output = not shared and not _ingestion_destination_is_protected(
        output_path, arguments, paths
    )
    if safe_output and _output_occupied(arguments, output_path):
        return
    if safe_output:
        write_json_atomic(
            output_path,
            report,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            replace_existing=False,
        )
    if not shared and not _ingestion_destination_is_protected(
        progress_path, arguments, paths
    ):
        ProgressWriter(progress_path)(
            str(report["event"]),
            report_sha256=report["report_sha256"],
            error=report["error"],
        )


def main() -> int:
    """Run the explicit standalone ingestion CLI and preserve primary failures.

    Returns:
        Exit code 0 on completion or 130 on interruption.

    Raises:
        Exception: The original ingestion failure, with receipt failure notes
            when secondary local publication could not complete.
    """
    arguments = build_parser().parse_args()
    started_at_utc = datetime.now(UTC).isoformat()
    try:
        run(arguments)
    except KeyboardInterrupt:
        report = _terminal_report(
            status="interrupted",
            event="round72_spot_perpetual_corpus_interrupted",
            error="KeyboardInterrupt",
            started_at_utc=started_at_utc,
        )
        try:
            _write_terminal_artifacts(arguments, report)
        except Exception as artifact_error:
            print(
                f"Round 72 interruption receipt failed: {artifact_error}",
                file=sys.stderr,
            )
        return 130
    except Exception as exc:
        report = _terminal_report(
            status="failed",
            event="round72_spot_perpetual_corpus_failed",
            error=f"{type(exc).__name__}: {exc}",
            started_at_utc=started_at_utc,
        )
        try:
            _write_terminal_artifacts(arguments, report)
        except Exception as artifact_error:
            exc.add_note(
                f"Round 72 failure receipt could not be published: {artifact_error}"
            )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
