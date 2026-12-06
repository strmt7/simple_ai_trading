#!/usr/bin/env python3
"""Resume checksummed BTC-only one-second corpus ingestion."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import UTC, date, datetime
from itertools import combinations
import json
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from simple_ai_trading.polymarket_btc_history import (  # noqa: E402
    POLYMARKET_BTC_HISTORY_RESEARCH_ROUND,
    POLYMARKET_BTC_HISTORY_SYMBOLS,
    load_polymarket_btc_history_contract,
)
from simple_ai_trading.json_contract import (  # noqa: E402
    _is_native_sha256,
    canonical_json_sha256 as _canonical_sha256,
)
from simple_ai_trading.progress_heartbeat import progress_heartbeat  # noqa: E402
from simple_ai_trading.storage import (  # noqa: E402
    paths_refer_to_same_file,
    write_bytes_atomic,
)
from simple_ai_trading.spot_perpetual_corpus import (  # noqa: E402
    FlowDayIngestResult,
    FrozenFlowContract,
    FrozenFlowDay,
    SpotPerpetualCorpusStore,
)


DEFAULT_INVENTORY = (
    ROOT
    / "docs"
    / "model-research"
    / "polymarket"
    / "round-015-btc-5m-full-history-inventory-v1.json"
)
DEFAULT_INVENTORY_SHA256 = (
    "f68c0dc7709c98f342d04bacbd1b120c87ee07712ab0aeedbb3e1915cb8e77e2"
)
DEFAULT_DATABASE = ROOT / "data" / "polymarket-btc-flow-history-v1.duckdb"
DEFAULT_CACHE = ROOT / "data" / "archive-cache-polymarket-btc"
DEFAULT_STATUS_OUTPUT = (
    ROOT
    / "docs"
    / "model-research"
    / "polymarket"
    / "round-015-btc-5m-history-ingestion-status.json"
)


def _emit(event: str, **payload: object) -> None:
    """Emit one strict structured local progress event.

    Args:
        event: Native event identifier.
        payload: Named event population and diagnostic fields.

    Raises:
        ValueError: Event payload cannot be represented as finite JSON.
    """
    print(
        json.dumps(
            {"event": event, "observed_at_ms": time.time_ns() // 1_000_000, **payload},
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ),
        flush=True,
    )


def _arguments() -> argparse.Namespace:
    """Parse the standalone BTC history CLI request.

    Returns:
        Native CLI arguments for explicit status, run or status publication.

    Raises:
        SystemExit: CLI syntax or mutually exclusive controls differ.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Ingest the frozen BTC-only archive inventory one resumable UTC "
            "day at a time; raw ZIPs are deleted after each atomic commit."
        )
    )
    parser.add_argument("phase", choices=("status", "run", "publish-status"))
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--maximum-days", type=int, default=0)
    parser.add_argument(
        "--maximum-compressed-bytes",
        type=int,
        default=0,
        help=(
            "preflight batch cap from the frozen inventory; the first pending "
            "day is allowed to exceed the cap so one-day progress remains possible"
        ),
    )
    parser.add_argument(
        "--period",
        default="",
        help="ingest exactly one frozen YYYY-MM-DD period",
    )
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--memory-limit", default="2GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--status-output", type=Path, default=DEFAULT_STATUS_OUTPUT)
    values = parser.parse_args()
    if values.maximum_days < 0:
        parser.error("--maximum-days cannot be negative")
    if values.maximum_compressed_bytes < 0:
        parser.error("--maximum-compressed-bytes cannot be negative")
    if values.period and values.maximum_days:
        parser.error("--period and --maximum-days are mutually exclusive")
    return values


def _status_snapshot(
    store: SpotPerpetualCorpusStore,
    contract: FrozenFlowContract,
    *,
    verify_fingerprints: bool,
) -> tuple[dict[str, object], frozenset[str], tuple[dict[str, object], ...]]:
    """Verify one complete retained subset and derive all status populations.

    Args:
        store: Owned local BTC-only warehouse.
        contract: Exact frozen BTC history source contract.
        verify_fingerprints: Reconstruct all persisted stream fingerprints when true.

    Returns:
        Admitted status mapping, immutable completed periods and latest three receipts.

    Raises:
        ValueError: Retained source, fact, clock or population identity differs.
    """
    rows = (
        store.connect()
        .execute(
            """
        SELECT period, day_id, source_count, flow_rows, compressed_bytes,
               combined_flow_sha256, status, is_current, research_round
        FROM spot_perpetual_flow_day_manifest
        WHERE inventory_sha256 = ? ORDER BY period
        """,
            [contract.inventory_sha256],
        )
        .fetchall()
    )
    expected = {day.period: day for day in contract.days}
    selected = []
    latest = []
    previous = ""
    for row in rows:
        period = row[0]
        day = expected.get(period)
        if (
            day is None
            or period <= previous
            or row[1] != day.contract_sha256(contract.inventory_sha256)
            or row[2] != 2
            or row[3] != 86_400
            or row[4] != day.compressed_bytes
            or not _is_native_sha256(row[5])
            or row[6] != "complete"
            or row[7] is not True
            or row[8] != POLYMARKET_BTC_HISTORY_RESEARCH_ROUND
        ):
            raise ValueError(
                "BTC history completed manifest differs from frozen inventory"
            )
        previous = period
        selected.append(day)
        latest.append(
            {
                "period": period,
                "source_count": row[2],
                "flow_rows": row[3],
                "compressed_bytes": row[4],
                "combined_flow_sha256": row[5],
            }
        )
    completed = len(selected)
    compressed = sum(day.compressed_bytes for day in selected)
    if selected:
        subset = replace(
            contract,
            days=tuple(selected),
            selected_compressed_bytes=compressed,
        )
        certificate = store.certify_corpus(
            subset, verify_fingerprints=verify_fingerprints
        )
        if (
            certificate["day_count"] != completed
            or certificate["source_count"] != completed * 2
            or certificate["flow_rows"] != completed * 86_400
            or certificate["compressed_bytes"] != compressed
        ):
            raise ValueError("BTC history certified status totals differ")
    return (
        {
            "expected_days": len(contract.days),
            "completed_days": completed,
            "remaining_days": len(contract.days) - completed,
            "flow_rows": completed * 86_400,
            "compressed_source_bytes": compressed,
            "first_completed_day": selected[0].period if selected else None,
            "last_completed_day": selected[-1].period if selected else None,
            "raw_archive_retained": False,
        },
        frozenset(day.period for day in selected),
        tuple(latest[-3:]),
    )


def _certified_status_with_progress(
    store: SpotPerpetualCorpusStore,
    contract: FrozenFlowContract,
    *,
    verify_fingerprints: bool,
) -> tuple[dict[str, object], frozenset[str], tuple[dict[str, object], ...]]:
    """Keep long retained status verification observable without changing its evidence.

    Args:
        store: Owned local BTC-only warehouse.
        contract: Exact local source selection contract.
        verify_fingerprints: Require exact retained stream fingerprint replay.

    Returns:
        The same certified status, completed periods and latest source receipts.

    Raises:
        ValueError: Retained source or fact populations differ.
        RuntimeError: The owned heartbeat cannot publish or finish.
    """
    with progress_heartbeat(
        _emit,
        phase="history_status_certification",
        interval_seconds=30.0,
        details={"days": len(contract.days), "exact_fingerprints": verify_fingerprints},
    ):
        return _status_snapshot(
            store, contract, verify_fingerprints=verify_fingerprints
        )


def _validate_batch_controls(
    maximum_days: object, maximum_compressed_bytes: object
) -> None:
    """Admit batch limits without numeric coercion.

    Args:
        maximum_days: Native day cap; zero means unlimited.
        maximum_compressed_bytes: Native frozen compressed-byte cap; zero means unlimited.

    Raises:
        ValueError: A limit is nonnative, negative or exceeds its bound.
    """
    if any(
        type(value) is not int or not 0 <= value < 2**63
        for value in (maximum_days, maximum_compressed_bytes)
    ):
        raise ValueError("BTC history batch limits must be native nonnegative integers")


def _validate_runtime(args: argparse.Namespace) -> None:
    """Admit native runtime controls before source or warehouse access.

    Args:
        args: Parsed standalone local runtime arguments.

    Raises:
        ValueError: Phase, range, resource or timeout control differs.
    """
    if type(args.phase) is not str or args.phase not in (
        "status",
        "run",
        "publish-status",
    ):
        raise ValueError("BTC history phase is invalid")
    _validate_batch_controls(args.maximum_days, args.maximum_compressed_bytes)
    if type(args.period) is not str or (args.period and args.maximum_days):
        raise ValueError("BTC history period and day limit are invalid")
    if args.period:
        _status_period(args.period)
    if (
        type(args.timeout_seconds) not in (int, float)
        or not 1 <= args.timeout_seconds <= 900
    ):
        raise ValueError("BTC history timeout is outside 1..900 seconds")
    if type(args.threads) is not int or not 1 <= args.threads <= 32:
        raise ValueError("BTC history threads are outside 1..32")
    if type(args.memory_limit) is not str or not re.fullmatch(
        r"[1-9][0-9]*(?:MB|GB)", args.memory_limit.strip(), re.IGNORECASE
    ):
        raise ValueError("BTC history memory limit is invalid")


class _HistoryProgress:
    def __init__(self, period: str) -> None:
        """Bind one native day progress scope.

        Args:
            period: Canonical UTC source-day period.

        Raises:
            ValueError: Period is not a canonical native UTC date.
        """
        self._period = _status_period(period)
        self._last_phase: str | None = None
        self._last_emit: float | None = None

    def __call__(self, phase: str, current: int, total: int | None) -> None:
        """Emit first and completed source progress without throttling them.

        Args:
            phase: Native source phase name.
            current: Native completed unit count.
            total: Native expected unit count, or None when unknown.

        Raises:
            ValueError: A progress field is nonnative or inconsistent.
        """
        if (
            type(phase) is not str
            or not phase
            or type(current) is not int
            or not 0 <= current < 2**63
            or (
                total is not None
                and (type(total) is not int or not current <= total < 2**63)
            )
        ):
            raise ValueError("BTC history progress population is invalid")
        now = time.monotonic()
        if (
            self._last_emit is not None
            and self._last_phase == phase
            and now - self._last_emit < 2.0
            and (total is None or current != total)
        ):
            return
        _emit(
            "history_progress",
            phase=phase,
            period=self._period,
            current=current,
            total=total,
        )
        self._last_phase = phase
        self._last_emit = now


def _validate_history_day_result(
    result: FlowDayIngestResult, day: FrozenFlowDay, inventory_sha256: str
) -> None:
    """Admit one completed or exactly reused source-day receipt.

    Args:
        result: Native completed source-day record.
        day: Expected frozen source-day contract.
        inventory_sha256: Bound lowercase inventory identity.

    Raises:
        ValueError: Receipt status, source identity, counts or digest differs.
    """
    if (
        type(result) is not FlowDayIngestResult
        or not _is_native_sha256(result.day_id)
        or type(result.period) is not str
        or type(result.status) is not str
        or result.day_id != day.contract_sha256(inventory_sha256)
        or result.period != day.period
        or result.status not in ("complete", "skipped")
        or type(result.source_count) is not int
        or result.source_count != 2
        or type(result.flow_rows) is not int
        or result.flow_rows != 86_400
        or type(result.compressed_bytes) is not int
        or result.compressed_bytes != day.compressed_bytes
        or type(result.uncompressed_bytes) is not int
        or not 0 < result.uncompressed_bytes < 2**63
        or not _is_native_sha256(result.combined_flow_sha256)
    ):
        raise ValueError(
            "BTC history completed day result differs from frozen inventory"
        )


def _select_ingestion_batch(
    days: tuple[FrozenFlowDay, ...],
    *,
    completed_periods: frozenset[str],
    maximum_days: int,
    maximum_compressed_bytes: int,
) -> tuple[tuple[FrozenFlowDay, ...], int]:
    """Select a chronological bounded pending source-day batch.

    Args:
        days: Expected ordered frozen day contracts.
        completed_periods: Already certified source-day identifiers.
        maximum_days: Native day limit; zero means unlimited.
        maximum_compressed_bytes: Native compressed-byte cap; the first pending day may exceed it.

    Returns:
        Ordered selected days and their total planned compressed bytes.

    Raises:
        ValueError: Native limits or day populations differ.
    """
    _validate_batch_controls(maximum_days, maximum_compressed_bytes)
    if type(days) is not tuple or type(completed_periods) is not frozenset:
        raise ValueError("BTC history batch populations are invalid")
    for period in completed_periods:
        _status_period(period)
    previous = ""
    for day in days:
        if (
            type(day) is not FrozenFlowDay
            or _status_period(day.period) <= previous
            or type(day.compressed_bytes) is not int
            or not 0 < day.compressed_bytes < 2**63
        ):
            raise ValueError("BTC history batch day identities differ")
        previous = day.period
    selected: list[FrozenFlowDay] = []
    planned_bytes = 0
    for day in days:
        if day.period in completed_periods:
            continue
        if maximum_days and len(selected) >= maximum_days:
            break
        next_bytes = planned_bytes + day.compressed_bytes
        if (
            selected
            and maximum_compressed_bytes
            and next_bytes > maximum_compressed_bytes
        ):
            break
        if next_bytes >= 2**63:
            raise ValueError(
                "BTC history planned compressed bytes exceed the native bound"
            )
        selected.append(day)
        planned_bytes = next_bytes
    return tuple(selected), planned_bytes


def _repository_path(path: Path, *, label: str) -> str:
    """Resolve a local evidence path to its portable repository identity.

    Args:
        path: Requested local evidence path.
        label: Caller-specific diagnostic label.

    Returns:
        Repository-relative POSIX path.

    Raises:
        ValueError: The resolved path is outside the repository.
    """
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"{label} must remain inside the repository") from exc


def _status_period(value: object) -> str:
    """Admit a native canonical completed UTC day.

    Args:
        value: Native YYYY-MM-DD date text.

    Returns:
        The unchanged admitted canonical UTC day.

    Raises:
        ValueError: Date identity differs.
    """
    if type(value) is not str:
        raise ValueError("BTC history completed day period must be native text")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("BTC history completed day period differs") from exc
    if parsed.isoformat() != value:
        raise ValueError("BTC history completed day period differs")
    return value


def _status_timestamp(value: object) -> str:
    """Admit a native canonical UTC publication timestamp.

    Args:
        value: Exact UTC ISO-8601 text ending in Z.

    Returns:
        The unchanged admitted canonical timestamp.

    Raises:
        ValueError: Timestamp identity differs.
    """
    if type(value) is not str or not value.endswith("Z"):
        raise ValueError("BTC history status timestamp must be canonical UTC")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("BTC history status timestamp must be canonical UTC") from exc
    if parsed.tzinfo != UTC or parsed.isoformat().replace("+00:00", "Z") != value:
        raise ValueError("BTC history status timestamp must be canonical UTC")
    return value


def _status_artifact(
    *,
    status: dict[str, object],
    latest_batch: tuple[dict[str, object], ...],
    inventory_path: Path,
    inventory_sha256: str,
    database_path: Path,
    cache_root: Path,
    generated_at_utc: str,
) -> dict[str, object]:
    """Build checksummed non-authoritative completed-history evidence.

    Args:
        status: Verified completed subset and source totals.
        latest_batch: Up to three newest exact completed-day records.
        inventory_path: Local source inventory path.
        inventory_sha256: Exact admitted source inventory identity.
        database_path: Local retained corpus warehouse.
        cache_root: Archive cache expected to be empty.
        generated_at_utc: Canonical UTC evidence timestamp.

    Returns:
        Complete local status artifact and canonical payload digest.

    Raises:
        ValueError: Source, population, timestamp, cache or path evidence differs.
    """
    if (
        not isinstance(status, dict)
        or set(status)
        != {
            "expected_days",
            "completed_days",
            "remaining_days",
            "flow_rows",
            "compressed_source_bytes",
            "first_completed_day",
            "last_completed_day",
            "raw_archive_retained",
        }
        or status.get("raw_archive_retained") is not False
    ):
        raise ValueError("BTC history status native fields differ")
    count_fields = (
        "expected_days",
        "completed_days",
        "remaining_days",
        "flow_rows",
        "compressed_source_bytes",
    )
    if any(
        type(status[name]) is not int or not 0 <= status[name] < 2**63
        for name in count_fields
    ):
        raise ValueError("BTC history status native counts differ")
    if not _is_native_sha256(inventory_sha256):
        raise ValueError("BTC history status inventory identity differs")
    _status_timestamp(generated_at_utc)
    completed = status["completed_days"]
    expected = status["expected_days"]
    remaining = status["remaining_days"]
    flow_rows = status["flow_rows"]
    compressed = status["compressed_source_bytes"]
    if not 0 < expected or completed + remaining != expected:
        raise ValueError("BTC history status day arithmetic differs")
    if flow_rows != completed * 86_400:
        raise ValueError("BTC history status row arithmetic differs")
    first = status["first_completed_day"]
    last = status["last_completed_day"]
    if completed == 0:
        if first is not None or last is not None or compressed != 0:
            raise ValueError("BTC history empty completed population differs")
    else:
        first = _status_period(first)
        last = _status_period(last)
        if (
            date.fromisoformat(last) - date.fromisoformat(first)
        ).days + 1 < completed or compressed <= 0:
            raise ValueError("BTC history completed day range differs")
    expected_latest = min(3, completed)
    if type(latest_batch) is not tuple or len(latest_batch) != expected_latest:
        raise ValueError("BTC history latest batch count differs from completed days")
    if any(
        not isinstance(item, dict)
        or set(item)
        != {
            "period",
            "source_count",
            "flow_rows",
            "compressed_bytes",
            "combined_flow_sha256",
        }
        for item in latest_batch
    ):
        raise ValueError("BTC history latest batch manifest differs")
    periods = tuple(_status_period(item["period"]) for item in latest_batch)
    if periods != tuple(sorted(set(periods))):
        raise ValueError("BTC history latest batch chronology differs")
    if periods and periods[-1] != last:
        raise ValueError("BTC history latest batch does not reach status end")
    if periods and (
        periods[0] < first or (completed == len(periods) and periods[0] != first)
    ):
        raise ValueError("BTC history latest batch does not match status start")
    for item in latest_batch:
        if (
            type(item["source_count"]) is not int
            or item["source_count"] != 2
            or type(item["flow_rows"]) is not int
            or item["flow_rows"] != 86_400
            or type(item["compressed_bytes"]) is not int
            or not 0 < item["compressed_bytes"] < 2**63
            or not _is_native_sha256(item["combined_flow_sha256"])
        ):
            raise ValueError("BTC history latest batch manifest differs")
    latest_bytes = sum(item["compressed_bytes"] for item in latest_batch)
    if latest_bytes > compressed or (
        completed == len(periods) and latest_bytes != compressed
    ):
        raise ValueError("BTC history latest batch compressed byte totals differ")

    if cache_root.exists() and any(path.is_file() for path in cache_root.rglob("*")):
        raise ValueError("BTC history archive cache is not empty")
    cache_files = 0
    database_bytes = database_path.stat().st_size
    if database_bytes <= 0:
        raise ValueError("BTC history database is empty")

    artifact: dict[str, object] = {
        "schema_version": "polymarket-btc-flow-history-ingestion-status-v1",
        "generated_at_utc": generated_at_utc,
        "inventory_path": _repository_path(inventory_path, label="inventory"),
        "inventory_sha256": inventory_sha256,
        "local_database_path": _repository_path(database_path, label="database"),
        "local_database_tracked": False,
        "database_bytes": database_bytes,
        "expected_days": expected,
        "completed_days": completed,
        "remaining_days": remaining,
        "flow_rows": flow_rows,
        "compressed_source_bytes": compressed,
        "first_completed_day": status["first_completed_day"],
        "last_completed_day": status["last_completed_day"],
        "raw_archive_retained": False,
        "archive_cache_files": cache_files,
        "status_probe_changed_database_mtime": False,
        "latest_batch": list(latest_batch),
        "stderr_bytes": 0,
        "dataset_frozen": False,
        "model_training_started": False,
        "test_targets_accessed": False,
        "profitability_claim": False,
        "paper_authority": False,
        "live_authority": False,
    }
    return {**artifact, "artifact_sha256": _canonical_sha256(artifact)}


def _write_status_artifact(path: Path, artifact: dict[str, object]) -> None:
    """Publish synchronized strict status JSON atomically.

    Args:
        path: Local output path, not a symlink.
        artifact: Complete finite status evidence mapping.

    Raises:
        ValueError: Destination is a symlink or evidence is nonfinite.
    """
    if path.is_symlink():
        raise ValueError("BTC history status output cannot be a symlink")
    payload = (
        json.dumps(
            artifact,
            ensure_ascii=True,
            indent=2,
            sort_keys=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    write_bytes_atomic(path, payload)


def _validate_history_paths(
    *,
    inventory: Path,
    database: Path,
    cache_root: Path,
    output: Path | None,
) -> None:
    """Protect input, output and warehouse companion roles before access.

    Args:
        inventory: Frozen local inventory path.
        database: Local warehouse path.
        cache_root: Owned raw archive cache directory.
        output: Optional local status destination.

    Raises:
        ValueError: Paths alias or overlap protected locations.
    """
    if output is not None and output.is_symlink():
        raise ValueError("BTC history status output cannot be a symlink")
    paths = [inventory, database, cache_root]
    if output is not None:
        paths.append(output)
    if any(
        paths_refer_to_same_file(left, right) for left, right in combinations(paths, 2)
    ):
        raise ValueError("BTC history paths must be distinct")
    companions = {
        candidate.with_name(candidate.name + suffix)
        for candidate in (database, database.resolve())
        for suffix in (".wal", ".writer.lock")
    }
    if any(
        paths_refer_to_same_file(path, companion)
        for path in paths
        for companion in companions
    ):
        raise ValueError("BTC history paths must not alias warehouse companions")
    cache = cache_root.resolve()
    if cache.exists() and not cache.is_dir():
        raise ValueError("BTC history cache root must be a directory")
    if any(cache in path.resolve().parents for path in paths if path != cache_root):
        raise ValueError(
            "BTC history input and output must remain outside the archive cache"
        )


def _validate_status_destination(
    *,
    output: Path,
    inventory: Path,
    database: Path,
    cache_root: Path,
) -> None:
    """Admit the status destination and canonical source identities.

    Args:
        output: Requested local completion status path.
        inventory: Local source inventory path.
        database: Local warehouse path.
        cache_root: Owned archive cache root.

    Raises:
        ValueError: Destination aliases protected paths or canonical roles differ.
    """
    _validate_history_paths(
        inventory=inventory, database=database, cache_root=cache_root, output=output
    )
    if output.resolve() != DEFAULT_STATUS_OUTPUT.resolve():
        return
    actual = tuple(path.resolve() for path in (inventory, database, cache_root))
    expected = tuple(
        path.resolve() for path in (DEFAULT_INVENTORY, DEFAULT_DATABASE, DEFAULT_CACHE)
    )
    if actual != expected:
        raise ValueError(
            "canonical BTC history status requires canonical inventory, "
            "database, and cache paths"
        )


def main() -> int:
    """Run one explicit BTC history status or ingestion operation.

    Returns:
        Zero after the requested local operation completes.

    Raises:
        ValueError: Native inputs, retained corpus or completion evidence differs.
    """
    args = _arguments()
    _validate_runtime(args)
    if args.phase in {"run", "publish-status"}:
        _validate_status_destination(
            output=args.status_output,
            inventory=args.inventory,
            database=args.database,
            cache_root=args.cache_root,
        )
        _repository_path(args.inventory, label="inventory")
        _repository_path(args.database, label="database")
    else:
        _validate_history_paths(
            inventory=args.inventory,
            database=args.database,
            cache_root=args.cache_root,
            output=None,
        )
    contract = load_polymarket_btc_history_contract(args.inventory)
    if (
        args.inventory.resolve() == DEFAULT_INVENTORY.resolve()
        and contract.inventory_sha256 != DEFAULT_INVENTORY_SHA256
    ):
        raise ValueError("BTC history canonical frozen inventory identity differs")
    if args.period:
        selected_days = tuple(day for day in contract.days if day.period == args.period)
        if len(selected_days) != 1:
            raise ValueError("--period is outside the frozen BTC history")
    else:
        selected_days = contract.days
    processed = 0
    publication_status: dict[str, object] | None = None
    publication_batch: tuple[dict[str, object], ...] = ()
    with SpotPerpetualCorpusStore(
        args.database,
        cache_root=args.cache_root,
        memory_limit=args.memory_limit,
        threads=args.threads,
        symbols=POLYMARKET_BTC_HISTORY_SYMBOLS,
        research_round=POLYMARKET_BTC_HISTORY_RESEARCH_ROUND,
        read_only=args.phase in {"status", "publish-status"},
    ) as store:
        current_status, completed_periods, current_batch = (
            _certified_status_with_progress(
                store, contract, verify_fingerprints=args.phase != "run"
            )
        )
        _emit(
            "history_status",
            **current_status,
        )
        if args.phase == "status":
            return 0
        if args.phase == "publish-status":
            publication_status = current_status
            publication_batch = current_batch
        if args.phase == "run":
            selected_days, planned_bytes = _select_ingestion_batch(
                selected_days,
                completed_periods=completed_periods,
                maximum_days=args.maximum_days,
                maximum_compressed_bytes=args.maximum_compressed_bytes,
            )
            _emit(
                "history_batch_selected",
                maximum_compressed_bytes=args.maximum_compressed_bytes,
                maximum_days=args.maximum_days,
                planned_compressed_bytes=planned_bytes,
                selected_days=len(selected_days),
            )
            indices = {day.period: index for index, day in enumerate(contract.days)}
            for day in selected_days:
                inventory_index = indices[day.period]
                result = store.ingest_day(
                    day,
                    inventory_sha256=contract.inventory_sha256,
                    timeout_seconds=args.timeout_seconds,
                    progress=_HistoryProgress(day.period),
                )
                _validate_history_day_result(result, day, contract.inventory_sha256)
                if result.status == "skipped":
                    continue
                processed += 1
                _emit(
                    "history_day_complete",
                    day_index=inventory_index,
                    period=result.period,
                    source_count=result.source_count,
                    flow_rows=result.flow_rows,
                    compressed_bytes=result.compressed_bytes,
                    combined_flow_sha256=result.combined_flow_sha256,
                )
            publication_status, _, publication_batch = _certified_status_with_progress(
                store, contract, verify_fingerprints=True
            )
            _emit(
                "history_run_complete",
                processed_days=processed,
                **publication_status,
            )
    if publication_status is not None and (
        args.phase == "publish-status" or processed > 0
    ):
        generated_at = (
            datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        )
        artifact = _status_artifact(
            status=publication_status,
            latest_batch=publication_batch,
            inventory_path=args.inventory,
            inventory_sha256=contract.inventory_sha256,
            database_path=args.database,
            cache_root=args.cache_root,
            generated_at_utc=generated_at,
        )
        _write_status_artifact(args.status_output, artifact)
        _emit(
            "history_status_published",
            artifact_sha256=artifact["artifact_sha256"],
            completed_days=artifact["completed_days"],
            output=str(args.status_output),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
