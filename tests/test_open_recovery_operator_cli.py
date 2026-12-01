"""The opening recovery command observes one original local journal."""

import json
import sqlite3
from contextlib import closing
from hashlib import sha256

import pytest

from simple_ai_trading import cli
from simple_ai_trading.binance_open_intents import OpenIntentError
from simple_ai_trading.binance_open_recovery import (
    collect_opening_recovery,
    inspect_opening_recovery,
)
from simple_ai_trading.command_contract import workflow_commands
from simple_ai_trading.position_transactions import position_transaction
from simple_ai_trading.positions import PositionsStore
from test_binance_open_recovery import _Client, _case


@pytest.mark.parametrize(
    "state", ["pending", "retained", "clear", "missing", "corrupt"]
)
def test_recover_open_inspects_local_journal_without_credentials(
    tmp_path, monkeypatch, capsys, state
):
    store = PositionsStore(tmp_path / "owned")
    journal = store.opening_intents
    requested, scope, order, trades = _case("futures")
    if state in {"pending", "retained", "corrupt"}:
        journal.prepare(requested, scope=scope)
    if state in {"retained", "corrupt"}:
        trades[0]["marginAsset"] = "USDT"
        collect_opening_recovery(_Client(scope, order, trades), journal)
    if state == "clear":
        with position_transaction(journal, write=True) as transaction:
            journal._prepare_scope(transaction, scope)
    elif state == "corrupt":
        with closing(sqlite3.connect(journal.path)) as conn, conn:
            conn.execute("UPDATE opening_recovery SET evidence_json='{}'")
    before = journal.path.read_bytes() if journal.path.is_file() else None

    def forbidden(*_args, **_kwargs):
        pytest.fail("local opening inspection accessed signed configuration")

    monkeypatch.setattr(cli, "load_runtime", forbidden)
    monkeypatch.setattr(cli, "_build_client", forbidden)
    expected_error = state in {"missing", "corrupt"}
    assert cli.main(["recover-open", "--data-dir", str(store.root), "--json"]) == (
        2 if expected_error else 0
    )
    output = capsys.readouterr()
    result = json.loads(output.err if expected_error else output.out)
    assert result["account_queried"] is False
    if expected_error:
        assert result["status"] == "unavailable"
    else:
        assert (
            result["venue_origin"] == scope.origin
            and result["market_type"] == "futures"
        )
        assert len(result["execution_scope_sha256"]) == 64
        if state == "clear":
            assert result["status"] == "no_pending_opening"
            assert result["client_order_id"] is None
        else:
            assert result["status"] == "pending"
            assert result["client_order_id"] == requested.open_client_order_id
            request = journal._request(requested, scope)
            assert result["request_sha256"] == sha256(request.encode()).hexdigest()
        if state == "retained":
            assert len(result["recovery_sha256"]) == 64
            assert result["terminal_observation"] == {
                "status": "FILLED",
                "executed_quantity": "0.002",
                "quote_quantity": "100",
                "fill_count": 1,
                "commissions": {"BTC": "0.000002"},
                "futures_reported_margin_asset": "USDT",
            }
        else:
            assert result["recovery_sha256"] is None
            assert result["terminal_observation"] is None
    if before is None:
        assert not store.root.exists()
    else:
        assert journal.path.read_bytes() == before
    assert not store.open_path.exists() and not store.ledger_path.exists()


def test_native_risk_contract_registers_owned_opening_inspection():
    spec = next(item for item in workflow_commands() if item.name == "recover-open")
    assert (spec.page, spec.group) == ("Risk", "Owned opening recovery")


def test_recover_open_plain_output_identifies_the_exact_request(tmp_path, capsys):
    requested, scope, _, _ = _case()
    store = PositionsStore(tmp_path)
    store.opening_intents.prepare(requested, scope=scope)

    assert cli.main(["recover-open", "--data-dir", str(store.root)]) == 0
    output = capsys.readouterr().out
    assert f"client={requested.open_client_order_id}" in output
    assert f"scope_sha256={scope.digest()}" in output
    assert "recovery_sha256=absent" in output


@pytest.mark.parametrize(
    "damage,message",
    [
        ("unbound", "original execution scope"),
        ("multiple", "multiple unresolved openings"),
        ("legacy", "legacy opening"),
        ("foreign_scope", "different execution scope"),
        ("foreign_id", "intent payload is inconsistent"),
    ],
)
def test_opening_inspection_refuses_ambiguous_or_unbound_requests(
    tmp_path, damage, message
):
    requested, scope, _, _ = _case()
    journal = PositionsStore(tmp_path).opening_intents
    journal.prepare(requested, scope=scope)
    with closing(sqlite3.connect(journal.path)) as conn, conn:
        request = json.loads(
            conn.execute("SELECT request_json FROM open_intent").fetchone()[0]
        )
        if damage == "unbound":
            conn.execute("DELETE FROM execution_scope")
        elif damage == "multiple":
            conn.execute(
                "INSERT INTO open_intent SELECT 'sait-o-other', 'other', request_json, state FROM open_intent"
            )
        elif damage == "foreign_id":
            conn.execute("UPDATE open_intent SET client_id='sait-o-other'")
        else:
            if damage == "legacy":
                request["intent_version"] = 1
            else:
                request["execution_scope"]["credential_fingerprint"] = "0" * 64
            conn.execute(
                "UPDATE open_intent SET request_json=?", (json.dumps(request),)
            )
    before = journal.path.read_bytes()
    with pytest.raises(OpenIntentError, match=message):
        inspect_opening_recovery(journal)
    assert journal.path.read_bytes() == before
