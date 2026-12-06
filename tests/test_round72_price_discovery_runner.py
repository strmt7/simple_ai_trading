from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.run_round72_price_discovery_screen import (
    CORPUS_REPORT_DEFAULT,
    METRICS_DEFAULT,
    OUTPUT_DEFAULT,
    _canonical_sha256,
    _load_corpus_report,
    _metrics_rows,
    build_parser,
)


INVENTORY_SHA256 = "e8c505132716c68ad753cbdd93b23094b778d9067c8a6c9381fad0e20cdd662c"


def _certificate() -> dict[str, object]:
    return {
        "schema_version": "spot-perpetual-corpus-certificate-v1",
        "research_round": 72,
        "inventory_sha256": INVENTORY_SHA256,
        "status": "complete",
        "day_count": 69,
        "source_count": 414,
        "symbol_count": 3,
        "flow_rows": 17_884_800,
        "compressed_bytes": 5_964_131_852,
        "uncompressed_bytes": 10_000_000_000,
        "first_period": "2020-10-19",
        "last_period": "2026-06-22",
        "manifest_fingerprint": "a" * 64,
        "source_fingerprint": "b" * 64,
    }


def _corpus_report(warehouse: Path) -> dict[str, object]:
    without_hash: dict[str, object] = {
        "schema_version": "round-072-spot-perpetual-corpus-ingestion-v1",
        "round": 72,
        "status": "complete",
        "warehouse_path": str(warehouse),
        "inventory_sha256": INVENTORY_SHA256,
        "completed_days": 69,
        "completed_files": 414,
        "completed_compressed_bytes": 5_964_131_852,
        "raw_aggregate_trades_retained": False,
        "selected_archives_retained": False,
        "profitability_claim": False,
        "execution_or_fill_claim": False,
        "trading_authority": False,
        "corpus_certificate": _certificate(),
    }
    return {**without_hash, "report_sha256": _canonical_sha256(without_hash)}


def test_round72_runner_requires_hash_bound_complete_corpus_report(
    tmp_path: Path,
) -> None:
    warehouse = (tmp_path / "microstructure.duckdb").resolve()
    path = tmp_path / "corpus.json"
    report = _corpus_report(warehouse)
    path.write_text(json.dumps(report), encoding="utf-8")

    loaded, certificate = _load_corpus_report(
        path,
        inventory_sha256=INVENTORY_SHA256,
        warehouse_path=warehouse,
    )

    assert loaded["report_sha256"] == report["report_sha256"]
    assert certificate == _certificate()

    report["completed_files"] = 413
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="completion report"):
        _load_corpus_report(
            path,
            inventory_sha256=INVENTORY_SHA256,
            warehouse_path=warehouse,
        )


def test_round72_runner_metrics_rows_keep_report_provenance() -> None:
    report = {
        "report_sha256": "c" * 64,
        "layer_reports": [
            {
                "symbol": "BTCUSDT",
                "horizon_seconds": 30,
                "feature_layer": "spot_perpetual",
                "head": "binary_direction",
                "prevalence_comparison": {
                    "log_loss": {
                        "model": 0.60,
                        "training_prevalence_baseline": 0.69,
                        "relative_improvement": 0.13,
                    },
                    "brier_score": {
                        "model": 0.20,
                        "training_prevalence_baseline": 0.25,
                        "relative_improvement": 0.20,
                    },
                },
            }
        ],
        "feature_comparisons": [
            {
                "symbol": "BTCUSDT",
                "horizon_seconds": 30,
                "head": "binary_direction",
                "metric": "log_loss",
                "challenger_mean_loss": 0.60,
                "baseline_mean_loss": 0.61,
                "relative_improvement": 0.016,
                "q_value": 0.01,
                "passed": True,
            }
        ],
    }

    rows = _metrics_rows(report)

    assert len(rows) == 3
    assert all(row["evaluation_report_sha256"] == "c" * 64 for row in rows)
    assert rows[-1]["record_type"] == "spot_perpetual_vs_perpetual_only"


def test_round72_runner_defaults_are_non_overlapping() -> None:
    arguments = build_parser().parse_args([])

    assert Path(arguments.corpus_report) == CORPUS_REPORT_DEFAULT
    assert Path(arguments.output) == OUTPUT_DEFAULT
    assert Path(arguments.metrics) == METRICS_DEFAULT
    assert len(
        {
            arguments.design,
            arguments.inventory,
            arguments.implementation,
            arguments.warehouse,
            arguments.corpus_report,
            arguments.output,
            arguments.metrics,
            arguments.progress,
        }
    ) == 8

@pytest.mark.parametrize("alias", ["same_path", "hard_link", "warehouse_wal"])
def test_round72_runner_failure_progress_never_replaces_protected_path(tmp_path, alias):
    from tools.run_round72_price_discovery_screen import main
    import os

    design = tmp_path / "design.json"
    warehouse = tmp_path / "warehouse.duckdb"
    design.write_bytes(b"synthetic-design-evidence")
    warehouse.write_bytes(b"synthetic-warehouse-evidence")
    if alias == "same_path":
        progress = design
    elif alias == "hard_link":
        progress = tmp_path / "progress.json"
        os.link(design, progress)
    else:
        progress = warehouse.with_name(warehouse.name + ".wal")
        progress.write_bytes(b"synthetic-companion-evidence")
    original = progress.read_bytes()
    assert (
        main(
            [
                "--design",
                str(design),
                "--warehouse",
                str(warehouse),
                "--progress",
                str(progress),
            ]
        )
        == 1
    )
    assert progress.read_bytes() == original
    assert design.read_bytes() == b"synthetic-design-evidence"
    assert warehouse.read_bytes() == b"synthetic-warehouse-evidence"


def test_round72_runner_failure_progress_writes_only_distinct_destination(tmp_path):
    from tools.run_round72_price_discovery_screen import main

    missing = tmp_path / "missing-design.json"
    progress = tmp_path / "safe-progress.json"
    assert (
        main(
            [
                "--design",
                str(missing),
                "--progress",
                str(progress),
                "--output",
                str(tmp_path / "safe-output.json"),
                "--metrics",
                str(tmp_path / "safe-metrics.csv"),
            ]
        )
        == 1
    )
    assert not missing.exists()
    assert (
        json.loads(progress.read_text(encoding="utf-8"))["event"]
        == "round72_screen_failed"
    )


@pytest.mark.parametrize(
    "change",
    [
        {"round": 72.0},
        {"completed_days": 69.0},
        {"completed_files": 414.0},
        {"completed_compressed_bytes": 5_964_131_852.0},
        {"warehouse_path": True},
        {"corpus_certificate": _certificate() | {"symbol_count": 3.0}},
        {"corpus_certificate": _certificate() | {"source_fingerprint": "A" * 64}},
        {"corpus_certificate": _certificate() | {"first_period": "2020-10-20"}},
    ],
)
def test_round72_runner_rejects_rehashed_non_native_corpus_report(tmp_path, change):
    warehouse = (tmp_path / "warehouse.duckdb").resolve()
    path = tmp_path / "corpus.json"
    report = _corpus_report(warehouse) | change
    report.pop("report_sha256")
    report["report_sha256"] = _canonical_sha256(report)
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="completion report"):
        _load_corpus_report(
            path, inventory_sha256=INVENTORY_SHA256, warehouse_path=warehouse
        )


@pytest.mark.parametrize(
    "document",
    [
        b'{"status":"complete","status":"complete"}',
        b'{"value": NaN}',
        b'{"value": 1e309}',
        b"[]",
        b"\xff",
        b" " * 1_048_577,
    ],
)
def test_round72_runner_rejects_malformed_or_oversized_corpus_report(
    tmp_path, document
):
    warehouse = (tmp_path / "warehouse.duckdb").resolve()
    path = tmp_path / "corpus.json"
    path.write_bytes(document)
    with pytest.raises(ValueError, match="completion report"):
        _load_corpus_report(
            path, inventory_sha256=INVENTORY_SHA256, warehouse_path=warehouse
        )


@pytest.mark.parametrize(
    "name,value",
    [
        ("threads", "8"),
        ("threads", True),
        ("threads", 0),
        ("heartbeat_seconds", "30"),
        ("heartbeat_seconds", float("nan")),
        ("compute_backend", True),
        ("compute_backend", "unknown"),
        ("memory_limit", True),
        ("memory_limit", "0GB"),
    ],
)
def test_round72_runner_admits_native_runtime_limits_before_reading_sources(
    tmp_path, monkeypatch, name, value
):
    from tools import run_round72_price_discovery_screen as runner

    args = runner.build_parser().parse_args(
        [
            "--output",
            str(tmp_path / "result.json"),
            "--metrics",
            str(tmp_path / "metrics.csv"),
        ]
    )
    setattr(args, name, value)
    monkeypatch.setattr(
        runner,
        "load_frozen_round72_contract",
        lambda *args: pytest.fail("invalid control reached source loading"),
    )
    with pytest.raises(ValueError, match="runtime limits"):
        runner.run(args)


@pytest.mark.parametrize("destination", ["output", "metrics"])
def test_round72_runner_preserves_occupied_report_and_prior_progress(
    tmp_path, monkeypatch, destination
):
    from tools import run_round72_price_discovery_screen as runner

    output = tmp_path / "result.json"
    metrics = tmp_path / "metrics.csv"
    progress = tmp_path / "progress.json"
    occupied = output if destination == "output" else metrics
    occupied.write_bytes(b"retained synthetic report")
    progress.write_bytes(b"retained synthetic progress")
    monkeypatch.setattr(
        runner,
        "load_frozen_round72_contract",
        lambda *args: pytest.fail("occupied destination reached source loading"),
    )
    args = [
        "--output",
        str(output),
        "--metrics",
        str(metrics),
        "--progress",
        str(progress),
    ]
    assert runner.main(args) == 1
    assert occupied.read_bytes() == b"retained synthetic report"
    assert progress.read_bytes() == b"retained synthetic progress"

def test_round72_runner_metrics_csv_retains_exact_bytes_and_never_clobbers(tmp_path):
    from tools import run_round72_price_discovery_screen as runner

    target = tmp_path / "metrics.csv"
    rows = [
        {"symbol": "BTC,USDT", "value": "é"},
        {"symbol": "ETHUSDT", "value": "line\nvalue"},
    ]
    runner._write_csv_atomic(target, rows)
    expected = 'symbol,value\n"BTC,USDT",é\nETHUSDT,"line\nvalue"\n'.encode()
    assert target.read_bytes() == expected
    with pytest.raises(FileExistsError):
        runner._write_csv_atomic(target, rows)
    assert target.read_bytes() == expected
    assert list(tmp_path.iterdir()) == [target]


def test_round72_runner_final_report_is_publication_marker_and_preserves_competing_file(
    tmp_path, monkeypatch
):
    from tools import run_round72_price_discovery_screen as runner

    output, metrics = tmp_path / "report.json", tmp_path / "metrics.csv"
    report = {"report_sha256": "a" * 64, "primary_gate_passed": False}
    monkeypatch.setattr(
        runner, "_metrics_rows", lambda *args: [{"metric": "synthetic", "value": 1}]
    )
    original = runner._write_csv_atomic

    def competing(path, rows):
        assert not output.exists()
        original(path, rows)
        output.write_bytes(b"competing synthetic evidence")

    monkeypatch.setattr(runner, "_write_csv_atomic", competing)
    with pytest.raises(FileExistsError):
        runner._publish_screen_outputs(output, metrics, report)
    assert metrics.read_bytes() == b"metric,value\nsynthetic,1\n"
    assert output.read_bytes() == b"competing synthetic evidence"
    monkeypatch.setattr(runner, "_write_csv_atomic", original)
    output = tmp_path / "report2.json"
    metrics = tmp_path / "metrics2.csv"
    runner._publish_screen_outputs(output, metrics, report)
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert metrics.read_bytes() == b"metric,value\nsynthetic,1\n"


@pytest.mark.parametrize("rows", [[], [{"a": 1}, {"b": 2}]])
def test_round72_runner_rejects_incomplete_metrics_before_publication(tmp_path, rows):
    from tools import run_round72_price_discovery_screen as runner

    target = tmp_path / "new" / "metrics.csv"
    with pytest.raises(ValueError, match="metrics CSV"):
        runner._write_csv_atomic(target, rows)
    assert not target.parent.exists()

def test_round72_runner_public_interfaces_have_named_contracts():
    import ast
    import inspect
    import re
    from tools import run_round72_price_discovery_screen as runner

    for function in (
        runner.run,
        runner.build_parser,
        runner.main,
        runner.ProgressWriter.__init__,
        runner.ProgressWriter.__call__,
    ):
        signature = inspect.signature(function)
        doc = inspect.getdoc(function)
        assert doc
        for name in signature.parameters:
            if name != "self":
                assert re.search(rf"^\s+\*{{0,2}}{name}:", doc, re.M)
        if signature.return_annotation not in (None, "None", inspect.Signature.empty):
            assert "Returns:" in doc.splitlines()
    assert ast.get_docstring(ast.parse(inspect.getsource(runner)))


def test_round72_runner_progress_rejects_invalid_event_or_nonfinite_details_before_write(
    tmp_path,
):
    from tools import run_round72_price_discovery_screen as runner

    path = tmp_path / "progress.json"
    progress = runner.ProgressWriter(path)
    progress("first", value=1)
    first = path.read_bytes()
    for event, value in ((True, 1), ("", 1), ("invalid", float("nan"))):
        with pytest.raises(ValueError):
            progress(event, value=value)
        assert progress.sequence == 1
        assert path.read_bytes() == first
    progress("second", value=2)
    assert json.loads(path.read_text(encoding="utf-8"))["sequence"] == 2


def test_round72_runner_progress_does_not_advance_on_failed_atomic_write(
    tmp_path, monkeypatch
):
    from tools import run_round72_price_discovery_screen as runner

    path = tmp_path / "progress.json"
    progress = runner.ProgressWriter(path)
    progress("first")
    first = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("synthetic write failure")

    with monkeypatch.context() as patch:
        patch.setattr(runner, "write_json_atomic", fail)
        with pytest.raises(OSError, match="synthetic write failure"):
            progress("failed")
    assert progress.sequence == 1
    assert path.read_bytes() == first
    progress("second")
    assert json.loads(path.read_text(encoding="utf-8"))["sequence"] == 2


def test_round72_runner_executes_only_admitted_controls_in_stubbed_local_flow(
    tmp_path, monkeypatch
):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from tools import run_round72_price_discovery_screen as runner

    paths = {
        name: tmp_path / (name + ".json")
        for name in (
            "design",
            "inventory",
            "implementation",
            "warehouse",
            "corpus_report",
            "output",
            "metrics",
            "progress",
        )
    }
    paths["corpus_report"].write_text(
        json.dumps(_corpus_report(paths["warehouse"].resolve())), encoding="utf-8"
    )
    contract = SimpleNamespace(inventory_sha256=INVENTORY_SHA256)
    bundle = SimpleNamespace(
        bundle_sha256="a" * 64,
        symbols=[SimpleNamespace(symbol="BTCUSDT", rows=10)],
        total_feature_bytes=40,
        terminal_holdout_months_excluded=("2026-04", "2026-05", "2026-06"),
    )
    predictions = SimpleNamespace(
        run_sha256="b" * 64,
        blocks=(object(),),
        backend_kind="cpu",
        backend_device="cpu",
    )
    report = {
        "report_sha256": "c" * 64,
        "primary_gate_passed": False,
        "decision": "synthetic-rejection",
    }
    observed = []
    monkeypatch.setattr(runner, "load_frozen_round72_contract", lambda *args: contract)

    def store(path, *, memory_limit, threads, read_only):
        assert path == paths["warehouse"].resolve()
        assert (memory_limit, threads, read_only) == ("4GB", 3, True)
        return nullcontext(object())

    def heartbeat(*args, interval_seconds, **kwargs):
        observed.append(interval_seconds)
        return nullcontext()

    def datasets(*args, progress, **kwargs):
        progress("synthetic_dataset", {"rows": 10})
        return bundle

    def models(*args, compute_backend, progress, **kwargs):
        assert compute_backend == "cpu"
        progress("synthetic_model", {"rows": 10})
        return predictions

    def evaluate(*args, corpus_certificate, **kwargs):
        assert corpus_certificate == _certificate()
        return report

    monkeypatch.setattr(runner, "SpotPerpetualCorpusStore", store)
    monkeypatch.setattr(runner, "progress_heartbeat", heartbeat)
    monkeypatch.setattr(runner, "build_price_discovery_datasets", datasets)
    monkeypatch.setattr(runner, "run_price_discovery_models", models)
    monkeypatch.setattr(runner, "evaluate_price_discovery_primary", evaluate)
    monkeypatch.setattr(
        runner, "_metrics_rows", lambda *args: [{"metric": "synthetic", "rows": 10}]
    )
    cli = [
        part
        for name, path in paths.items()
        for part in ("--" + name.replace("_", "-"), str(path))
    ]
    cli += [
        "--compute-backend",
        " CPU ",
        "--memory-limit",
        " 4gb ",
        "--threads",
        "3",
        "--heartbeat-seconds",
        "2.5",
    ]
    assert runner.main(cli) == 2
    assert observed == [2.5, 2.5, 2.5]
    assert json.loads(paths["output"].read_text(encoding="utf-8")) == report
    assert paths["metrics"].read_bytes() == b"metric,rows\nsynthetic,10\n"
    assert (
        json.loads(paths["progress"].read_text(encoding="utf-8"))["event"]
        == "round72_screen_completed"
    )
    assert not paths["warehouse"].exists()


def test_round72_screen_progress_uses_shared_atomic_writer():
    from simple_ai_trading.progress_heartbeat import AtomicProgressWriter
    from tools.run_round72_price_discovery_screen import ProgressWriter

    assert issubclass(ProgressWriter, AtomicProgressWriter)


@pytest.mark.parametrize("suffix", [".writer.lock", ".writer.lock.recovery", ".tmp"])
def test_round72_screen_companion_roles_preserve_owned_evidence_on_terminal_failure(
    tmp_path, suffix
):
    from tools.run_round72_price_discovery_screen import main

    warehouse = tmp_path / "warehouse.duckdb"
    warehouse.write_bytes(b"generated warehouse")
    progress = warehouse.with_name(warehouse.name + suffix)
    if suffix == ".tmp":
        progress.mkdir()
        progress = progress / "spill.json"
    progress.write_bytes(b"retained companion")
    assert (
        main(
            [
                "--design",
                str(tmp_path / "missing-design.json"),
                "--warehouse",
                str(warehouse),
                "--progress",
                str(progress),
            ]
        )
        == 1
    )
    assert progress.read_bytes() == b"retained companion"
    assert warehouse.read_bytes() == b"generated warehouse"
