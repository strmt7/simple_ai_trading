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
