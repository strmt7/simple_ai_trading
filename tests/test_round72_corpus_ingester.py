from __future__ import annotations

from pathlib import Path

import pytest

from tools.ingest_round72_spot_perpetual_corpus import (
    _terminal_report,
    _write_terminal_artifacts,
    build_parser,
)


def test_round72_ingester_runtime_defaults_are_bounded() -> None:
    arguments = build_parser().parse_args([])

    assert arguments.memory_limit == "4GB"
    assert arguments.threads == 8
    assert arguments.network_retries == 12
    assert arguments.maximum_uncompressed_gb == 8


def test_terminal_report_cannot_overwrite_the_warehouse(tmp_path: Path) -> None:
    warehouse = tmp_path / "warehouse.duckdb"
    warehouse.write_bytes(b"database-evidence")
    progress = tmp_path / "progress.json"
    arguments = build_parser().parse_args(
        [
            "--design",
            str(tmp_path / "design.json"),
            "--inventory",
            str(tmp_path / "inventory.json"),
            "--warehouse",
            str(warehouse),
            "--output",
            str(warehouse),
            "--progress",
            str(progress),
        ]
    )
    report = _terminal_report(
        status="failed",
        event="round72_spot_perpetual_corpus_failed",
        error="ValueError: path alias",
        started_at_utc="2026-07-22T00:00:00+00:00",
    )

    _write_terminal_artifacts(arguments, report)

    assert warehouse.read_bytes() == b"database-evidence"
    assert progress.is_file()


@pytest.mark.parametrize("alias", ["hard_link", "warehouse_wal", "cache_root"])
def test_round72_ingestion_terminal_artifacts_protect_original_files_and_cache(
    tmp_path, alias
):
    import os
    from tools import ingest_round72_spot_perpetual_corpus as runner

    design = tmp_path / "design.json"
    design.write_bytes(b"synthetic-design")
    warehouse = tmp_path / "warehouse.duckdb"
    warehouse.write_bytes(b"synthetic-warehouse")
    cache = tmp_path / "cache"
    cache.mkdir()
    output = tmp_path / "terminal.json"
    progress = tmp_path / "progress.json"
    if alias == "hard_link":
        os.link(design, output)
        protected = output
    elif alias == "warehouse_wal":
        progress = warehouse.with_name(warehouse.name + ".wal")
        progress.write_bytes(b"synthetic-wal")
        protected = progress
    else:
        output = cache
        protected = cache
    before = protected.read_bytes() if protected.is_file() else None
    args = runner.build_parser().parse_args(
        [
            "--design",
            str(design),
            "--inventory",
            str(tmp_path / "inventory.json"),
            "--warehouse",
            str(warehouse),
            "--cache-root",
            str(cache),
            "--output",
            str(output),
            "--progress",
            str(progress),
        ]
    )
    report = runner._terminal_report(
        status="failed",
        event="synthetic_failure",
        error="synthetic",
        started_at_utc="2026-12-06T00:00:00+00:00",
    )
    runner._write_terminal_artifacts(args, report)
    if before is not None:
        assert protected.read_bytes() == before
    else:
        assert protected.is_dir() and not list(protected.iterdir())
    assert design.read_bytes() == b"synthetic-design"
    assert warehouse.read_bytes() == b"synthetic-warehouse"


def test_round72_ingestion_path_alias_is_rejected_before_source_loading(
    tmp_path, monkeypatch
):
    from tools import ingest_round72_spot_perpetual_corpus as runner

    warehouse = tmp_path / "warehouse.duckdb"
    args = runner.build_parser().parse_args(
        ["--warehouse", str(warehouse), "--cache-root", str(warehouse)]
    )
    monkeypatch.setattr(
        runner,
        "load_frozen_round72_contract",
        lambda *args: pytest.fail("aliased path reached source loading"),
    )
    with pytest.raises(ValueError, match="paths must be distinct"):
        runner.run(args)


def test_round72_ingestion_preserves_existing_final_and_progress_before_source(
    tmp_path, monkeypatch
):
    from tools import ingest_round72_spot_perpetual_corpus as runner

    output, progress = tmp_path / "report.json", tmp_path / "progress.json"
    output.write_bytes(b"prior synthetic corpus")
    progress.write_bytes(b"prior synthetic progress")
    args = runner.build_parser().parse_args(
        ["--output", str(output), "--progress", str(progress)]
    )
    monkeypatch.setattr(
        runner,
        "load_frozen_round72_contract",
        lambda *args: pytest.fail("occupied destination reached source loading"),
    )
    with pytest.raises(ValueError, match="occupied"):
        runner.run(args)
    report = runner._terminal_report(
        status="failed",
        event="synthetic_failure",
        error="synthetic",
        started_at_utc="2026-12-06T00:00:00+00:00",
    )
    runner._write_terminal_artifacts(args, report)
    assert output.read_bytes() == b"prior synthetic corpus"
    assert progress.read_bytes() == b"prior synthetic progress"


def test_round72_ingestion_preserves_primary_failure_and_interrupt_exit_when_receipt_fails(
    monkeypatch,
):
    from tools import ingest_round72_spot_perpetual_corpus as runner
    from types import SimpleNamespace

    args = runner.build_parser().parse_args([])
    monkeypatch.setattr(
        runner, "build_parser", lambda: SimpleNamespace(parse_args=lambda: args)
    )

    def fail_receipt(*args):
        raise OSError("synthetic receipt failure")

    monkeypatch.setattr(runner, "_write_terminal_artifacts", fail_receipt)
    primary = ValueError("synthetic primary failure")

    def fail_run(*args):
        raise primary

    monkeypatch.setattr(runner, "run", fail_run)
    with pytest.raises(ValueError) as raised:
        runner.main()
    assert raised.value is primary
    assert any("synthetic receipt failure" in note for note in primary.__notes__)

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "run", interrupt)
    assert runner.main() == 130


@pytest.mark.parametrize(
    "scenario",
    ["complete", "retry", "coercive_count", "source_digest", "aggregate_drift"],
)
def test_round72_ingestion_stubbed_local_flow_preserves_exact_controls_and_output(
    tmp_path, monkeypatch, scenario
):
    import hashlib
    import json
    from contextlib import nullcontext
    from datetime import date, timedelta
    from types import SimpleNamespace
    from tools import ingest_round72_spot_perpetual_corpus as runner
    from simple_ai_trading.spot_perpetual_corpus import FlowDayIngestResult

    paths = {
        name: tmp_path / name
        for name in (
            "design",
            "inventory",
            "warehouse",
            "cache_root",
            "output",
            "progress",
        )
    }
    paths["warehouse"].write_bytes(b"synthetic warehouse")
    total = 5_964_131_852
    base, remainder = divmod(total, 69)
    periods = [
        (date(2020, 10, 19) + timedelta(days=i)).isoformat() for i in range(68)
    ] + ["2026-06-22"]
    symbols = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    archives = tuple(
        SimpleNamespace(
            market_type=market,
            symbol=symbol,
            url="https://example.invalid/synthetic.zip",
        )
        for market in ("spot", "usdm")
        for symbol in symbols
    )
    days = tuple(
        SimpleNamespace(
            period=period,
            archives=archives,
            compressed_bytes=base + int(i < remainder),
            contract_sha256=lambda inventory, period=period: hashlib.sha256(
                period.encode()
            ).hexdigest(),
        )
        for i, period in enumerate(periods)
    )
    contract = SimpleNamespace(
        days=days,
        symbols=symbols,
        design_sha256="a" * 64,
        inventory_sha256="e8c505132716c68ad753cbdd93b23094b778d9067c8a6c9381fad0e20cdd662c",
        inventory_file_sha256="c" * 64,
        expected_files=414,
        selected_compressed_bytes=total,
        expected_rows=17_884_800,
    )
    certificate = {
        "schema_version": "spot-perpetual-corpus-certificate-v1",
        "research_round": 72,
        "inventory_sha256": contract.inventory_sha256,
        "status": "complete",
        "day_count": 69,
        "source_count": 414,
        "symbol_count": 3,
        "flow_rows": 17_884_800,
        "compressed_bytes": total,
        "uncompressed_bytes": total * 2,
        "first_period": periods[0],
        "last_period": periods[-1],
        "manifest_fingerprint": "d" * 64,
        "source_fingerprint": "e" * 64,
    }
    if scenario == "coercive_count":
        certificate["day_count"] = 69.0
    elif scenario == "source_digest":
        certificate["source_fingerprint"] = "E" * 64
    observed = []

    class Store:
        attempts = 0

        def ingest_day(
            self,
            value,
            *,
            timeout_seconds,
            maximum_uncompressed_bytes,
            progress,
            **kwargs,
        ):
            assert value in days
            assert timeout_seconds == 2.5 and maximum_uncompressed_bytes == 2 * 1024**3
            self.attempts += 1
            if scenario == "retry" and self.attempts == 1:
                raise runner.requests.RequestException("synthetic retry")
            progress("synthetic", 1, 1)
            return FlowDayIngestResult(
                day_id=hashlib.sha256(value.period.encode()).hexdigest(),
                period=value.period,
                status="complete",
                source_count=5
                if scenario == "aggregate_drift" and value is days[0]
                else 6,
                flow_rows=259200,
                compressed_bytes=value.compressed_bytes,
                uncompressed_bytes=value.compressed_bytes * 2,
                combined_flow_sha256="f" * 64,
            )

        def certify_corpus(self, value, *, verify_fingerprints=False):
            assert value is contract
            assert verify_fingerprints is True
            return certificate

        def connect(self):
            return SimpleNamespace(execute=lambda query: observed.append(query))

    def store(path, *, cache_root, memory_limit, threads):
        assert path == paths["warehouse"].resolve()
        assert cache_root == paths["cache_root"].resolve()
        assert memory_limit == "4GB" and threads == 3
        return nullcontext(Store())

    def heartbeat(*args, interval_seconds, **kwargs):
        observed.append(interval_seconds)
        return nullcontext()

    monkeypatch.setattr(runner, "load_frozen_round72_contract", lambda *args: contract)
    monkeypatch.setattr(runner, "SpotPerpetualCorpusStore", store)
    monkeypatch.setattr(
        runner, "create_archive_http_session", lambda: nullcontext(object())
    )
    monkeypatch.setattr(runner, "progress_heartbeat", heartbeat)
    monkeypatch.setattr(runner.time, "sleep", lambda delay: observed.append(delay))
    cli = [
        part
        for name, path in paths.items()
        for part in ("--" + name.replace("_", "-"), str(path))
    ]
    cli += [
        "--memory-limit",
        " 4gb ",
        "--threads",
        "3",
        "--timeout",
        "2.5",
        "--heartbeat-seconds",
        "2.5",
        "--maximum-uncompressed-gb",
        "2",
        "--network-retries",
        "2" if scenario == "retry" else "1",
    ]
    args = runner.build_parser().parse_args(cli)
    if scenario not in ("complete", "retry"):
        with pytest.raises(ValueError, match="corpus certificate|day result"):
            runner.run(args)
        assert "CHECKPOINT" not in observed
        assert not paths["output"].exists()
    else:
        report = runner.run(args)
        assert report["completed_days"] == 69 and report["status"] == "complete"
        assert report == json.loads(paths["output"].read_text(encoding="utf-8"))
        assert observed[-1] == "CHECKPOINT"
        assert observed.count(2.5) == (71 if scenario == "retry" else 70)
        assert observed.count(2.0) == int(scenario == "retry")
    assert paths["warehouse"].read_bytes() == b"synthetic warehouse"


@pytest.mark.parametrize(
    "name,value",
    [
        ("memory_limit", True),
        ("memory_limit", "0GB"),
        ("threads", 8.0),
        ("network_retries", "12"),
        ("network_retries", True),
        ("heartbeat_seconds", "30"),
        ("timeout", float("nan")),
        ("timeout", 901.0),
        ("maximum_uncompressed_gb", 8.0),
    ],
)
def test_round72_ingestion_requires_native_runtime_controls_before_any_source(
    tmp_path, monkeypatch, name, value
):
    from tools import ingest_round72_spot_perpetual_corpus as runner

    args = runner.build_parser().parse_args(["--output", str(tmp_path / "report.json")])
    setattr(args, name, value)
    monkeypatch.setattr(
        runner,
        "load_frozen_round72_contract",
        lambda *args: pytest.fail("invalid control reached source loading"),
    )
    with pytest.raises(ValueError, match="runtime limits"):
        runner.run(args)


@pytest.mark.parametrize(
    "change",
    [
        {"status": "unknown"},
        {"period": "2020-10-20"},
        {"day_id": "b" * 64},
        {"source_count": 6.0},
        {"flow_rows": 259201},
        {"compressed_bytes": 11},
        {"uncompressed_bytes": 10},
        {"combined_flow_sha256": "A" * 64},
    ],
)
def test_round72_ingestion_admits_exact_day_result_before_aggregation(change):
    from dataclasses import replace
    from types import SimpleNamespace
    from simple_ai_trading.spot_perpetual_corpus import FlowDayIngestResult
    from tools import ingest_round72_spot_perpetual_corpus as runner

    day = SimpleNamespace(
        period="2020-10-19",
        archives=tuple(range(6)),
        compressed_bytes=10,
        contract_sha256=lambda *args: "a" * 64,
    )
    contract = SimpleNamespace(
        inventory_sha256="c" * 64, symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT")
    )
    result = FlowDayIngestResult(
        "a" * 64, day.period, "complete", 6, 259200, 10, 20, "d" * 64
    )
    runner._admit_day_result(result, day, contract)
    with pytest.raises(ValueError, match="day result"):
        runner._admit_day_result(replace(result, **change), day, contract)
    with pytest.raises(ValueError, match="day result"):
        runner._admit_day_result(None, day, contract)


def test_round72_ingestion_progress_uses_shared_strict_atomic_writer(tmp_path):
    from simple_ai_trading.progress_heartbeat import AtomicProgressWriter
    from tools.ingest_round72_spot_perpetual_corpus import ProgressWriter

    assert issubclass(ProgressWriter, AtomicProgressWriter)
    path = tmp_path / "progress.json"
    writer = ProgressWriter(path)
    writer("first", rows=1)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        writer("invalid", value=float("nan"))
    assert writer.sequence == 1 and path.read_bytes() == before


def test_round72_ingestion_throttle_emits_first_and_completed_events_even_at_clock_origin(
    monkeypatch,
):
    from tools import ingest_round72_spot_perpetual_corpus as runner

    events = []
    times = iter([0.0, 0.1, 0.2, 1.3])
    from types import SimpleNamespace

    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: next(times)))
    throttle = runner.ProgressThrottle(
        lambda event, **details: events.append((event, details)),
        period="2020-10-19",
        day_index=1,
        total_days=69,
        interval_seconds=1.0,
    )
    throttle("source", 0, 10)
    throttle("source", 2, 10)
    throttle("source", 10, 10)
    throttle("next", 1, None)
    assert [details["current"] for _, details in events] == [0, 10, 1]


@pytest.mark.parametrize(
    "change",
    [
        {"period": "20201019"},
        {"period": "invalid"},
        {"day_index": True},
        {"total_days": 0},
        {"interval_seconds": "1"},
        {"interval_seconds": float("nan")},
    ],
)
def test_round72_ingestion_throttle_rejects_native_control_drift(change):
    from tools import ingest_round72_spot_perpetual_corpus as runner

    options = {
        "period": "2020-10-19",
        "day_index": 1,
        "total_days": 69,
        "interval_seconds": 1.0,
    }
    with pytest.raises(ValueError):
        runner.ProgressThrottle(lambda *args, **kwargs: None, **(options | change))


@pytest.mark.parametrize(
    "phase,current,total",
    [(True, 0, 1), ("x", 1.0, 2), ("x", True, 2), ("x", -1, None), ("x", 1, "2")],
)
def test_round72_ingestion_throttle_rejects_coercive_progress_population(
    phase, current, total
):
    from tools import ingest_round72_spot_perpetual_corpus as runner

    throttle = runner.ProgressThrottle(
        lambda *args, **kwargs: pytest.fail("invalid event reached writer"),
        period="2020-10-19",
        day_index=1,
        total_days=69,
        interval_seconds=1.0,
    )
    with pytest.raises(ValueError, match="population"):
        throttle(phase, current, total)


def test_round72_ingestion_throttle_retains_retry_after_failed_publication(monkeypatch):
    from tools import ingest_round72_spot_perpetual_corpus as runner

    calls = []
    times = iter([0.0, 0.1])
    from types import SimpleNamespace

    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: next(times)))

    def writer(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("synthetic write failure")

    throttle = runner.ProgressThrottle(
        writer, period="2020-10-19", day_index=1, total_days=69, interval_seconds=10.0
    )
    with pytest.raises(OSError):
        throttle("source", 0, 10)
    throttle("source", 1, 10)
    assert calls == [1, 1]


def test_round72_ingestion_public_interfaces_have_named_contracts():
    import inspect
    import re
    from tools import ingest_round72_spot_perpetual_corpus as runner

    for function in (
        runner.run,
        runner.build_parser,
        runner.main,
        runner.ProgressWriter.__init__,
        runner.ProgressWriter.__call__,
        runner.ProgressThrottle.__init__,
        runner.ProgressThrottle.__call__,
    ):
        signature = inspect.signature(function)
        doc = inspect.getdoc(function)
        assert doc
        for name in signature.parameters:
            if name != "self":
                assert re.search(rf"^\s+\*{{0,2}}{name}:", doc, re.M)
        if signature.return_annotation not in (None, "None", inspect.Signature.empty):
            assert "Returns:" in doc.splitlines()


def test_round72_ingestion_distinct_paths_reach_source_admission(tmp_path, monkeypatch):
    from tools import ingest_round72_spot_perpetual_corpus as runner

    design = tmp_path / "design.json"
    inventory = tmp_path / "inventory.json"
    args = runner.build_parser().parse_args(
        [
            "--design",
            str(design),
            "--inventory",
            str(inventory),
            "--warehouse",
            str(tmp_path / "warehouse.duckdb"),
            "--cache-root",
            str(tmp_path / "cache"),
            "--output",
            str(tmp_path / "report.json"),
            "--progress",
            str(tmp_path / "progress.json"),
        ]
    )

    def reject_source(design_path, inventory_path):
        assert (design_path, inventory_path) == (design, inventory)
        raise RuntimeError("synthetic source admission")

    monkeypatch.setattr(runner, "load_frozen_round72_contract", reject_source)
    with pytest.raises(RuntimeError, match="synthetic source admission"):
        runner.run(args)


@pytest.mark.parametrize(
    "role", [".writer.lock", ".writer.lock.recovery", ".tmp", "cache"]
)
def test_round72_ingestion_companion_roles_protect_terminal_destination_before_source(
    tmp_path, monkeypatch, role
):
    from tools import ingest_round72_spot_perpetual_corpus as runner

    warehouse = tmp_path / "warehouse.duckdb"
    warehouse.write_bytes(b"generated warehouse")
    cache = tmp_path / "cache"
    if role == "cache":
        cache.mkdir()
        progress = cache / "progress.json"
    else:
        progress = warehouse.with_name(warehouse.name + role)
        if role == ".tmp":
            progress.mkdir()
            progress = progress / "spill.json"
    progress.write_bytes(b"retained owned evidence")
    output = tmp_path / "failure.json"
    args = runner.build_parser().parse_args(
        [
            "--design",
            str(tmp_path / "design.json"),
            "--inventory",
            str(tmp_path / "inventory.json"),
            "--warehouse",
            str(warehouse),
            "--cache-root",
            str(cache),
            "--output",
            str(output),
            "--progress",
            str(progress),
        ]
    )
    monkeypatch.setattr(
        runner,
        "load_frozen_round72_contract",
        lambda *args: pytest.fail("protected path reached source"),
    )
    with pytest.raises(ValueError, match="paths must be distinct"):
        runner.run(args)
    report = runner._terminal_report(
        status="failed",
        event="generated",
        error="synthetic",
        started_at_utc="2026-12-06T00:00:00+00:00",
    )
    runner._write_terminal_artifacts(args, report)
    assert output.is_file() and progress.read_bytes() == b"retained owned evidence"
    assert warehouse.read_bytes() == b"generated warehouse"
