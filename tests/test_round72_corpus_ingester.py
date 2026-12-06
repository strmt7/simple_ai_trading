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
