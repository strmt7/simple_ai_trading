"""Verify native compact status against local execution journal snapshots."""

import argparse

import pytest

from simple_ai_trading import cli
from simple_ai_trading.binance_spot_roundtrip_intents import (
    SpotRoundtripJournal,
    SpotRoundtripRequest,
)
from simple_ai_trading.positions import OpenPosition, PositionsStore
from simple_ai_trading.position_transactions import position_transaction
from simple_ai_trading.types import RuntimeConfig, StrategyConfig
from test_binance_close_recovery import _scope, _stage


@pytest.mark.parametrize(
    "source,expected",
    [
        ("missing", "unavailable"),
        ("damaged", "unavailable"),
        ("empty", "none"),
        ("opening", "pending_open"),
        ("closing", "pending_close"),
        ("roundtrip", "pending_roundtrip"),
        ("prepared", "unavailable"),
    ],
)
def test_compact_status_observes_local_obligations_without_account_access(
    tmp_path, monkeypatch, capsys, leave_position_recovery_pending, source, expected
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli, "load_runtime", lambda: RuntimeConfig(compute_backend="cpu")
    )
    monkeypatch.setattr(cli, "load_strategy", StrategyConfig)
    monkeypatch.setattr(
        cli, "_ai_provider_runtime_status", lambda _runtime: ("unavailable", {})
    )
    monkeypatch.setattr(
        cli,
        "_build_client",
        lambda *a, **k: pytest.fail("status accessed a venue client"),
    )
    store = PositionsStore()
    journal = store.opening_intents
    scope = _scope()
    if source == "damaged":
        journal.path.parent.mkdir(parents=True)
        journal.path.write_bytes(b"not a SQLite journal")
    elif source == "empty":
        with position_transaction(journal, write=True) as transaction:
            journal._prepare_scope(transaction, scope)
    elif source == "opening":
        journal.prepare(
            OpenPosition(
                id="offline-status",
                symbol="BTCUSDT",
                market_type="spot",
                side="LONG",
                qty=0.001,
                entry_price=100_000,
                leverage=1,
                opened_at_ms=1,
                notional=100,
                dry_run=False,
                open_client_order_id="sait-o-offline-status",
            ),
            scope=scope,
        )
    elif source == "closing":
        _stage(store.root)
    elif source == "roundtrip":
        SpotRoundtripJournal(journal).prepare(
            SpotRoundtripRequest("a" * 29, "BTCUSDT", "buy-sell", "100", "0", "100"),
            scope=scope,
        )
    elif source == "prepared":
        leave_position_recovery_pending(journal, scope)
    before = journal.path.read_bytes() if journal.path.is_file() else None

    assert cli.command_status(argparse.Namespace(compact=True)) == 0
    line = capsys.readouterr().out
    assert f"obligations={expected} " in line
    if source in {"opening", "roundtrip"}:
        assert "positions=0 ledger=clear" in line
    if source == "prepared":
        assert "positions=0 ledger=unavailable" in line
        assert not store.open_path.exists() and not store.ledger_path.exists()
    if before is None:
        assert not journal.path.exists()
    else:
        assert journal.path.read_bytes() == before
