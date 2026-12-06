from __future__ import annotations

from pathlib import Path
import sys

import pytest

from simple_ai_trading.polymarket_btc_history import (
    POLYMARKET_BTC_HISTORY_RESEARCH_ROUND,
    POLYMARKET_BTC_HISTORY_SYMBOLS,
)
from simple_ai_trading.spot_perpetual_corpus import SpotPerpetualCorpusStore


ROOT = Path(__file__).parents[1]
TOOL_PATH = ROOT / "tools" / "ingest_polymarket_btc_history.py"
INVENTORY_PATH = (
    ROOT
    / "docs"
    / "model-research"
    / "polymarket"
    / "round-015-btc-5m-full-history-inventory-v1.json"
)


def _tool() -> object:
    from tools import ingest_polymarket_btc_history

    return ingest_polymarket_btc_history


def test_history_status_opens_existing_database_read_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = tmp_path / "history.duckdb"
    cache = tmp_path / "cache"
    with SpotPerpetualCorpusStore(
        database,
        cache_root=cache,
        memory_limit="256MB",
        threads=1,
        symbols=POLYMARKET_BTC_HISTORY_SYMBOLS,
        research_round=POLYMARKET_BTC_HISTORY_RESEARCH_ROUND,
    ):
        pass
    modified_before = database.stat().st_mtime_ns
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(TOOL_PATH),
            "status",
            "--inventory",
            str(INVENTORY_PATH),
            "--database",
            str(database),
            "--cache-root",
            str(cache),
            "--memory-limit",
            "256MB",
            "--threads",
            "1",
        ],
    )

    assert _tool().main() == 0

    assert '"event":"history_status"' in capsys.readouterr().out
    assert database.stat().st_mtime_ns == modified_before


def test_history_paths_reject_canonical_rehashed_inventory_before_database(monkeypatch):
    from types import SimpleNamespace

    runner = _tool()
    args = SimpleNamespace(
        phase="status",
        inventory=runner.DEFAULT_INVENTORY,
        database=runner.DEFAULT_DATABASE,
        cache_root=runner.DEFAULT_CACHE,
        maximum_days=0,
        maximum_compressed_bytes=0,
        period="",
        timeout_seconds=10,
        threads=1,
        memory_limit="4GB",
    )
    monkeypatch.setattr(runner, "_arguments", lambda: args)
    monkeypatch.setattr(
        runner,
        "load_polymarket_btc_history_contract",
        lambda path: SimpleNamespace(inventory_sha256="a" * 64),
    )
    monkeypatch.setattr(
        runner,
        "SpotPerpetualCorpusStore",
        lambda *args, **kwargs: pytest.fail("opened database"),
    )
    with pytest.raises(ValueError, match="canonical frozen inventory identity"):
        runner.main()


def test_certified_status_reconciles_generated_manifest_and_exact_fact_population(
    tmp_path, monkeypatch
):
    from dataclasses import replace
    from simple_ai_trading.spot_perpetual_corpus import FrozenFlowContract
    from test_spot_perpetual_corpus import _verified_day

    runner = _tool()
    day, verified = _verified_day(tmp_path)
    sources = tuple(source for source in verified if source.archive.symbol == "BTCUSDT")
    archives = tuple(source.archive for source in sources)
    day = replace(
        day,
        archives=archives,
        compressed_bytes=sum(archive.expected_bytes for archive in archives),
    )
    contract = FrozenFlowContract(
        "b" * 64, "a" * 64, "c" * 64, day.compressed_bytes, (day,), ("BTCUSDT",)
    )
    database = tmp_path / "generated.duckdb"
    with SpotPerpetualCorpusStore(
        database,
        cache_root=tmp_path / "cache",
        memory_limit="512MB",
        threads=1,
        symbols=("BTCUSDT",),
        research_round=15,
    ) as store:
        result = store.commit_verified_day(
            day, inventory_sha256=contract.inventory_sha256, sources=sources
        )
        status, periods, latest = runner._status_snapshot(
            store, contract, verify_fingerprints=True
        )
        assert status["completed_days"] == 1 and periods == {day.period}
        assert latest[0]["combined_flow_sha256"] == result.combined_flow_sha256
        original = store.certify_corpus
        monkeypatch.setattr(
            store,
            "certify_corpus",
            lambda *args, **kwargs: {
                "day_count": 0,
                "source_count": 0,
                "flow_rows": 0,
                "compressed_bytes": 0,
            },
        )
        with pytest.raises(ValueError, match="certified status totals"):
            runner._status_snapshot(store, contract, verify_fingerprints=True)
        monkeypatch.setattr(store, "certify_corpus", original)
        connection = store.connect()
        connection.execute("BEGIN TRANSACTION")
        try:
            connection.execute(
                "UPDATE spot_perpetual_flow_day_manifest SET period = '2024-01-03' WHERE day_id = ?",
                [result.day_id],
            )
            with pytest.raises(ValueError, match="completed manifest"):
                runner._status_snapshot(store, contract, verify_fingerprints=False)
        finally:
            connection.execute("ROLLBACK")
        connection.execute(
            "UPDATE spot_perpetual_flow_1s SET spot_open = 101, spot_high = 101, spot_low = 101, spot_close = 101 WHERE day_id = ?",
            [result.day_id],
        )
        assert (
            runner._status_snapshot(store, contract, verify_fingerprints=False)[0]
            == status
        )
        with pytest.raises(ValueError, match="retained fact fingerprint"):
            runner._status_snapshot(store, contract, verify_fingerprints=True)


def test_history_native_runtime_stubbed_run_checks_exact_results_and_publication(
    monkeypatch, tmp_path
):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from simple_ai_trading.spot_perpetual_corpus import FlowDayIngestResult
    from simple_ai_trading.polymarket_btc_history import (
        load_polymarket_btc_history_contract,
    )
    from test_polymarket_btc_history import _generated_history_inventory
    import json

    runner = _tool()
    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps(_generated_history_inventory()))
    contract = load_polymarket_btc_history_contract(inventory)
    args = SimpleNamespace(
        phase="run",
        inventory=runner.ROOT / "data/generated-inventory.json",
        database=runner.ROOT / "data/generated-history.duckdb",
        cache_root=runner.ROOT / "data/generated-cache",
        status_output=runner.ROOT / "data/generated-status.json",
        maximum_days=0,
        maximum_compressed_bytes=0,
        period="",
        timeout_seconds=10,
        memory_limit="4GB",
        threads=1,
    )
    monkeypatch.setattr(runner, "_arguments", lambda: args)
    monkeypatch.setattr(
        runner, "load_polymarket_btc_history_contract", lambda path: contract
    )
    events = []
    completed = []
    receipts = []

    class Store:
        def ingest_day(self, day, *, inventory_sha256, timeout_seconds, progress):
            assert (
                timeout_seconds == 10 and inventory_sha256 == contract.inventory_sha256
            )
            progress("synthetic", 1, 1)
            completed.append(day.period)
            return FlowDayIngestResult(
                day.contract_sha256(inventory_sha256),
                day.period,
                "complete",
                2,
                86400,
                day.compressed_bytes,
                day.compressed_bytes * 2,
                "a" * 64,
            )

    def snapshot(store, supplied, *, verify_fingerprints):
        assert supplied is contract
        assert verify_fingerprints is bool(completed)
        return {"completed_days": len(completed)}, frozenset(completed), ()

    monkeypatch.setattr(
        runner, "SpotPerpetualCorpusStore", lambda *args, **kwargs: nullcontext(Store())
    )
    monkeypatch.setattr(runner, "_status_snapshot", snapshot)
    monkeypatch.setattr(
        runner, "_emit", lambda event, **fields: events.append((event, fields))
    )
    monkeypatch.setattr(
        runner,
        "_status_artifact",
        lambda **kwargs: {"artifact_sha256": "b" * 64, "completed_days": 2},
    )
    monkeypatch.setattr(
        runner, "_write_status_artifact", lambda *args: receipts.append(args)
    )
    assert runner.main() == 0
    assert completed == [day.period for day in contract.days]
    assert [
        data["day_index"] for event, data in events if event == "history_day_complete"
    ] == [0, 1]
    assert len(receipts) == 1


def test_history_runner_named_contracts_cover_inputs_outputs_and_errors():
    from inspect import getdoc, signature

    runner = _tool()
    functions = [
        runner._emit,
        runner._arguments,
        runner._status_snapshot,
        runner._certified_status_with_progress,
        runner._validate_batch_controls,
        runner._validate_runtime,
        runner._HistoryProgress.__init__,
        runner._HistoryProgress.__call__,
        runner._validate_history_day_result,
        runner._select_ingestion_batch,
        runner._repository_path,
        runner._status_period,
        runner._status_timestamp,
        runner._status_artifact,
        runner._write_status_artifact,
        runner._validate_history_paths,
        runner._validate_status_destination,
        runner.main,
    ]
    for function in functions:
        doc = getdoc(function) or ""
        sig = signature(function)
        arguments = [name for name in sig.parameters if name != "self"]
        if arguments:
            assert "Args:" in doc and all(name + ":" in doc for name in arguments)
        if sig.return_annotation not in (None, "None"):
            assert "Returns:" in doc
        assert "Raises:" in doc


def test_history_paths_run_preflights_portable_roles_before_source(monkeypatch):
    from types import SimpleNamespace

    runner = _tool()
    args = SimpleNamespace(
        phase="run",
        inventory=runner.ROOT / "data/generated-inventory.json",
        database=runner.ROOT / "data/generated-history.duckdb",
        cache_root=runner.ROOT / "data/generated-cache",
        status_output=runner.ROOT / "data/generated-status.json",
        maximum_days=0,
        maximum_compressed_bytes=0,
        period="",
        timeout_seconds=10,
        threads=1,
        memory_limit="4GB",
    )
    monkeypatch.setattr(runner, "_arguments", lambda: args)

    def reject(path):
        assert path == args.inventory
        raise RuntimeError("synthetic source admission")

    monkeypatch.setattr(runner, "load_polymarket_btc_history_contract", reject)
    with pytest.raises(RuntimeError, match="synthetic source admission"):
        runner.main()


@pytest.mark.parametrize(
    "phase,period", [("run", ""), ("run", "2026-02-13"), ("publish-status", "")]
)
def test_certified_status_cli_uses_one_verified_snapshot_and_exact_completion(
    monkeypatch, tmp_path, phase, period
):
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace
    from simple_ai_trading.polymarket_btc_history import (
        load_polymarket_btc_history_contract,
    )
    from simple_ai_trading.spot_perpetual_corpus import FlowDayIngestResult
    from test_polymarket_btc_history import _generated_history_inventory

    runner = _tool()
    path = tmp_path / "generated.json"
    path.write_text(json.dumps(_generated_history_inventory()))
    contract = load_polymarket_btc_history_contract(path)
    args = SimpleNamespace(
        phase=phase,
        inventory=runner.ROOT / "data/generated-inventory.json",
        database=runner.ROOT / "data/generated-history.duckdb",
        cache_root=runner.ROOT / "data/generated-cache",
        status_output=runner.ROOT / "data/generated-status.json",
        maximum_days=0,
        maximum_compressed_bytes=0,
        period=period,
        timeout_seconds=10,
        threads=1,
        memory_limit="4GB",
    )
    monkeypatch.setattr(runner, "_arguments", lambda: args)
    monkeypatch.setattr(
        runner, "load_polymarket_btc_history_contract", lambda path: contract
    )
    observed = []
    processed = []
    receipts = []

    class Store:
        def ingest_day(self, day, *, inventory_sha256, timeout_seconds, progress):
            processed.append(day.period)
            progress("generated", 1, 1)
            return FlowDayIngestResult(
                day.contract_sha256(inventory_sha256),
                day.period,
                "complete",
                2,
                86400,
                day.compressed_bytes,
                day.compressed_bytes * 2,
                "a" * 64,
            )

    def snapshot(store, value, *, verify_fingerprints):
        assert value is contract
        observed.append(verify_fingerprints)
        return {"completed_days": len(processed)}, frozenset(processed), ()

    monkeypatch.setattr(
        runner, "SpotPerpetualCorpusStore", lambda *args, **kwargs: nullcontext(Store())
    )
    monkeypatch.setattr(runner, "_status_snapshot", snapshot)
    monkeypatch.setattr(runner, "_emit", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runner,
        "_status_artifact",
        lambda **kwargs: {
            "artifact_sha256": "b" * 64,
            "completed_days": len(processed),
        },
    )
    monkeypatch.setattr(
        runner, "_write_status_artifact", lambda *args: receipts.append(args)
    )
    assert runner.main() == 0
    assert observed == ([True] if phase == "publish-status" else [False, True])
    assert processed == (
        []
        if phase == "publish-status"
        else ([period] if period else [day.period for day in contract.days])
    )
    assert len(receipts) == 1


def test_history_certification_uses_bounded_shared_progress_context(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    runner = _tool()
    store = object()
    contract = SimpleNamespace(days=(1, 2))
    evidence = ({"completed_days": 2}, frozenset({"a", "b"}), ())
    observed = []

    @contextmanager
    def heartbeat(sink, *, phase, interval_seconds, details):
        assert sink is runner._emit
        observed.append((phase, interval_seconds, details))
        yield
        observed.append("finished")

    def snapshot(supplied_store, supplied_contract, *, verify_fingerprints):
        assert supplied_store is store and supplied_contract is contract
        assert verify_fingerprints is True
        observed.append("verified")
        return evidence

    monkeypatch.setattr(runner, "progress_heartbeat", heartbeat, raising=False)
    monkeypatch.setattr(runner, "_status_snapshot", snapshot)
    assert (
        runner._certified_status_with_progress(
            store, contract, verify_fingerprints=True
        )
        == evidence
    )
    assert observed == [
        ("history_status_certification", 30.0, {"days": 2, "exact_fingerprints": True}),
        "verified",
        "finished",
    ]
