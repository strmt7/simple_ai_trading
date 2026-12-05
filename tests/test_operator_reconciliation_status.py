"""Verify native compact status against local execution journal snapshots."""

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace

import pytest

from simple_ai_trading import cli, operator_status_cli
from simple_ai_trading.binance_close_intents import prepare_close
from simple_ai_trading.binance_spot_roundtrip_intents import (
    SpotRoundtripJournal,
    SpotRoundtripRequest,
)
from simple_ai_trading.positions import OpenPosition, PositionsStore
from simple_ai_trading.position_transactions import position_transaction
from simple_ai_trading.types import RuntimeConfig, StrategyConfig
from test_binance_close_recovery import _scope, _stage
from test_binance_open_recovery import _case


@pytest.mark.parametrize(
    "source,expected,counts",
    [
        ("missing", "unavailable", None),
        ("damaged", "unavailable", None),
        ("damaged_close", "unavailable", None),
        ("empty", "none", (0, 0, 0)),
        ("opening", "pending_open", (1, 0, 0)),
        ("closing", "pending_close", (0, 1, 0)),
        ("overlap", "pending_multiple", (1, 1, 0)),
        ("roundtrip", "pending_roundtrip", (0, 0, 1)),
        ("prepared", "unavailable", (0, 0, 0)),
        ("missing_recorded_projection", "unavailable", (0, 0, 0)),
        ("invalid_open_quantity", "unavailable", (0, 0, 0)),
        ("invalid_policy_digest", "unavailable", (0, 0, 0)),
    ],
)
def test_compact_status_observes_local_obligations_without_account_access(
    tmp_path,
    monkeypatch,
    capsys,
    leave_position_recovery_pending,
    source,
    expected,
    counts,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        operator_status_cli,
        "load_runtime",
        lambda **_kwargs: RuntimeConfig(compute_backend="cpu"),
    )
    monkeypatch.setattr(
        operator_status_cli, "load_strategy", lambda **_kwargs: StrategyConfig()
    )
    monkeypatch.setattr(
        operator_status_cli,
        "ai_provider_runtime_status",
        lambda _runtime: ("unavailable", {}),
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
    elif source in {"overlap", "damaged_close", "missing_recorded_projection"}:
        requested, _, _, _ = _case()
        journal.prepare(requested, scope=scope)
        position = replace(
            requested, exchange_status="FILLED", open_exchange_order_id="123"
        )
        if source != "missing_recorded_projection":
            store.record_open(position)
        journal.record_complete(requested, position, scope=scope)
        if source == "overlap":
            second = replace(
                requested, id="unresolved-opening", open_client_order_id="sait-o-second"
            )
            journal.prepare(second, scope=scope)
            prepare_close(
                store,
                position,
                client_id="sait-c-first",
                scope=scope,
                reduce_only=False,
            )
        elif source == "damaged_close":
            with closing(sqlite3.connect(journal.path)) as conn, conn:
                conn.execute("CREATE TABLE close_intent (unrecognized TEXT)")
    elif source == "roundtrip":
        SpotRoundtripJournal(journal).prepare(
            SpotRoundtripRequest("a" * 29, "BTCUSDT", "buy-sell", "100", "0", "100"),
            scope=scope,
        )
    elif source == "prepared":
        leave_position_recovery_pending(journal, scope)
    elif source in {"invalid_open_quantity", "invalid_policy_digest"}:
        requested, _, _, _ = _case()
        with position_transaction(journal, write=True) as transaction:
            journal._prepare_scope(transaction, scope)
        invalid = (
            {"qty": 10**400}
            if source == "invalid_open_quantity"
            else {"capital_policy_sha256": 42}
        )
        row = asdict(
            replace(requested, dry_run=True, open_client_order_id="", **invalid)
        )
        store.open_path.write_text(json.dumps([row]), encoding="utf-8")
    before = journal.path.read_bytes() if journal.path.is_file() else None
    files = (store.open_path, store.ledger_path)
    projections = tuple(path.read_bytes() if path.is_file() else None for path in files)

    assert cli.command_status(argparse.Namespace(compact=True)) == 0
    line = capsys.readouterr().out
    assert f"obligations={expected} " in line
    for key, value in zip(
        ("pending_openings", "pending_closes", "pending_roundtrips"),
        counts if counts is not None else ("unavailable",) * 3,
    ):
        assert f"{key}={value} " in line
    if source in {"opening", "roundtrip"}:
        assert "positions=0 ledger=clear" in line
    if source in {"overlap", "damaged_close"}:
        assert "positions=1 ledger=tracked" in line
        assert store.inspect_open_ledger() == (1, True)
    if source == "missing_recorded_projection":
        assert "positions=0 ledger=unavailable" in line
    if source in {"invalid_open_quantity", "invalid_policy_digest"}:
        assert "positions=0 ledger=invalid" in line
    if source == "prepared":
        assert "positions=0 ledger=unavailable" in line
        assert not store.open_path.exists() and not store.ledger_path.exists()
    if before is None:
        assert not journal.path.exists()
    else:
        assert journal.path.read_bytes() == before
    assert (
        tuple(path.read_bytes() if path.is_file() else None for path in files)
        == projections
    )
