"""The opening recovery command observes one original local journal."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from hashlib import sha256

import pytest

from simple_ai_trading import binance_open_recovery_cli, binance_recovery_reads, cli
from simple_ai_trading.binance_open_intents import OpenIntentError
from simple_ai_trading.binance_open_recovery import (
    apply_opening_recovery,
    collect_opening_recovery,
    inspect_opening_recovery,
)
from simple_ai_trading.command_contract import workflow_commands
from simple_ai_trading.position_transactions import position_transaction
from simple_ai_trading.positions import PositionsStore
from simple_ai_trading.types import RuntimeConfig
from test_binance_open_recovery import _Client, _case
from test_binance_recovery_reads import native_reads as native_reads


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


def _collection_args(store, capsys):
    argv = ["recover-open", "--data-dir", str(store.root), "--json"]
    assert cli.main(argv) == 0
    inspected = json.loads(capsys.readouterr().out)
    return argv + [
        "--action",
        "collect",
        "--expected-scope-sha256",
        inspected["execution_scope_sha256"],
        "--expected-request-sha256",
        inspected["request_sha256"],
    ]


def _recovery_runtime(monkeypatch, product):
    for name in (
        "BINANCE_BASE_URL",
        "BINANCE_SPOT_BASE_URL",
        "BINANCE_FUTURES_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    return RuntimeConfig(
        market_type=product,
        testnet=True,
        api_key="offline-placeholder",
        api_secret="offline-secret",
    )


@pytest.mark.parametrize("product", ["spot", "futures"])
def test_real_cli_collects_only_the_selected_opening_and_reuses_local_evidence(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime, native_reads, product
):
    requested, scope, order, trades = _case(product)
    store = PositionsStore(tmp_path)
    store.opening_intents.prepare(requested, scope=scope)
    control = enrolled_binance_runtime(store, scope, start=False).control
    marker = native_reads[0](order, trades)
    collect = _collection_args(store, capsys)

    def forbidden(*_args, **_kwargs):
        pytest.fail("rejected or cached opening collection loaded credentials")

    monkeypatch.setattr(cli, "load_runtime", forbidden)
    assert cli.main([*collect[:-1], "0" * 64]) == 2
    rejected = json.loads(capsys.readouterr().err)
    assert rejected["account_queried"] is False and not marker.exists()

    runtime = _recovery_runtime(monkeypatch, product)
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    stopped = control.snapshot()
    assert cli.main(collect) == 0
    result = json.loads(capsys.readouterr().out)
    assert (
        result["collection_outcome"] == "retained" and result["account_queried"] is True
    )
    assert result["client_order_id"] == requested.open_client_order_id
    assert result["terminal_observation"]["executed_quantity"] == "0.002"
    assert len(marker.read_text().splitlines()) == 2
    assert store.opening_intents.pending_position(scope=scope) == requested
    assert control.snapshot() == stopped

    monkeypatch.setattr(cli, "load_runtime", forbidden)
    assert cli.main(collect) == 0
    cached = json.loads(capsys.readouterr().out)
    assert (
        cached["collection_outcome"] == "cached" and cached["account_queried"] is False
    )
    assert cached["recovery_sha256"] == result["recovery_sha256"]
    assert len(marker.read_text().splitlines()) == 2
    assert not store.open_path.exists() and not store.ledger_path.exists()


def test_opening_collection_reports_the_exact_receipt_after_interleaved_application(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime, native_reads
):
    requested, scope, order, trades = _case()
    store = PositionsStore(tmp_path)
    journal = store.opening_intents
    journal.prepare(requested, scope=scope)
    control = enrolled_binance_runtime(store, scope, start=False).control
    marker = native_reads[0](order, trades)
    collect = _collection_args(store, capsys)
    runtime = _recovery_runtime(monkeypatch, "spot")
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    collect_original = binance_open_recovery_cli.collect_stopped_opening_recovery

    def collect_then_apply(*args, **kwargs):
        result = collect_original(*args, **kwargs)
        retained = inspect_opening_recovery(journal)
        apply_opening_recovery(
            store,
            client_id=requested.open_client_order_id,
            scope=scope,
            expected_recovery_sha256=retained.recovery_sha256,
            control=control,
        )
        return result

    monkeypatch.setattr(
        binance_open_recovery_cli,
        "collect_stopped_opening_recovery",
        collect_then_apply,
    )
    stopped = control.snapshot()
    assert cli.main(collect) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["client_order_id"] == requested.open_client_order_id
    assert result["local_intent_state"] == "RECORDED"
    assert result["application_recorded"] is True
    assert result["application_outcome"] == "not_requested"
    assert result["collection_outcome"] == "retained"
    assert result["retained_evidence"] is True
    assert len(result["recovery_sha256"]) == 64
    assert len(marker.read_text().splitlines()) == 2
    assert control.snapshot() == stopped


def test_opening_collection_fails_locally_when_initial_cache_disappears(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime
):
    requested, scope, order, trades = _case()
    store = PositionsStore(tmp_path)
    journal = store.opening_intents
    journal.prepare(requested, scope=scope)
    control = enrolled_binance_runtime(store, scope, start=False).control
    collect_opening_recovery(_Client(scope, order, trades), journal)
    collect = _collection_args(store, capsys)
    collect_original = binance_open_recovery_cli.collect_stopped_opening_recovery

    def collect_after_loss(*args, **kwargs):
        with closing(sqlite3.connect(journal.path)) as connection, connection:
            connection.execute("DELETE FROM opening_recovery")
        return collect_original(*args, **kwargs)

    monkeypatch.setattr(
        binance_open_recovery_cli,
        "collect_stopped_opening_recovery",
        collect_after_loss,
    )
    monkeypatch.setattr(
        cli, "load_runtime", lambda: pytest.fail("missing cache loaded credentials")
    )
    stopped = control.snapshot()
    assert cli.main(collect) == 2
    result = json.loads(capsys.readouterr().err)
    assert result["collection_outcome"] == "unknown"
    assert result["retained_evidence_at_inspection"] is True
    assert result["retained_evidence"] is None
    assert result["recovery_sha256"] is result["terminal_observation"] is None
    assert result["account_queried"] is False
    assert result["order_read_state"] == result["trades_read_state"] == "not_started"
    assert "inspect" in result["message"].lower()
    assert journal.pending_position(scope=scope) == requested
    assert control.snapshot() == stopped


@pytest.mark.parametrize("change", ["lost", "replaced", "lost_during_lookup"])
def test_opening_collection_rechecks_a_cache_that_appeared_after_inspection(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime, change
):
    requested, scope, order, trades = _case()
    store = PositionsStore(tmp_path)
    journal = store.opening_intents
    journal.prepare(requested, scope=scope)
    control = enrolled_binance_runtime(store, scope, start=False).control
    collect = _collection_args(store, capsys)
    collect_original = binance_open_recovery_cli.collect_stopped_opening_recovery

    def remove_receipt():
        with closing(sqlite3.connect(journal.path)) as connection, connection:
            connection.execute("DELETE FROM opening_recovery")

    def collect_after_receipt_loss(*args, **kwargs):
        remove_receipt()
        return collect_opening_recovery(*args, **kwargs)

    def collect_then_change(*args, **kwargs):
        collect_opening_recovery(_Client(scope, order, trades), journal)
        if change == "lost_during_lookup":
            monkeypatch.setattr(
                binance_recovery_reads,
                "collect_opening_recovery",
                collect_after_receipt_loss,
            )
            return collect_original(*args, **kwargs)
        evidence = collect_original(*args, **kwargs)
        remove_receipt()
        if change == "replaced":
            changed_order = dict(order, updateTime=order["updateTime"] + 1)
            replacement = collect_opening_recovery(
                _Client(scope, changed_order, trades), journal
            )
            assert replacement != evidence
        return evidence

    monkeypatch.setattr(
        binance_open_recovery_cli,
        "collect_stopped_opening_recovery",
        collect_then_change,
    )
    monkeypatch.setattr(
        cli, "load_runtime", lambda: pytest.fail("cached evidence loaded credentials")
    )
    stopped = control.snapshot()

    assert cli.main(collect) == 2
    result = json.loads(capsys.readouterr().err)
    assert result["retained_evidence_at_inspection"] is False
    assert result["collection_outcome"] == "unknown"
    assert result["retained_evidence"] is None
    assert result["recovery_sha256"] is result["terminal_observation"] is None
    assert result["account_queried"] is False
    assert control.snapshot() == stopped
    assert journal.pending_position(scope=scope) == requested
    assert (inspect_opening_recovery(journal).terminal_evidence is not None) is (
        change == "replaced"
    )


@pytest.mark.parametrize("failure", ["read_error", "changed_request"])
def test_opening_collection_failures_preserve_uncertainty_and_close_the_worker(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime, native_reads, failure
):
    requested, scope, order, trades = _case()
    store = PositionsStore(tmp_path)
    journal = store.opening_intents
    journal.prepare(requested, scope=scope)
    control = enrolled_binance_runtime(store, scope, start=False).control
    marker = native_reads[0](
        order, trades, "reject" if failure == "read_error" else "normal"
    )
    collect = _collection_args(store, capsys)
    runtime = _recovery_runtime(monkeypatch, "spot")

    def load_configuration():
        if failure == "changed_request":
            revised = replace(requested, opened_at_ms=requested.opened_at_ms + 1)
            with closing(sqlite3.connect(journal.path)) as conn, conn:
                conn.execute(
                    "UPDATE open_intent SET request_json=?",
                    (journal._request(revised, scope),),
                )
        return runtime

    monkeypatch.setattr(cli, "load_runtime", load_configuration)
    stopped = control.snapshot()
    assert cli.main(collect) == 2
    unavailable = json.loads(capsys.readouterr().err)
    assert unavailable["trades_read_state"] == "not_started"
    if failure == "read_error":
        assert unavailable["collection_outcome"] == "unknown"
        assert unavailable["account_queried"] is None
        assert unavailable["retained_evidence"] is None
        assert unavailable["order_read_state"] == "attempted"
        assert marker.read_text().splitlines() == ["GET /api/v3/order"]
    else:
        assert unavailable["collection_outcome"] == "not_started"
        assert unavailable["account_queried"] is False
        assert not marker.exists()
    assert journal.entry_block_reason() == "unresolved_opening_intents=1"
    assert control.snapshot() == stopped
    assert not store.open_path.exists() and not store.ledger_path.exists()


def test_opening_collector_return_without_retained_evidence_reports_unknown(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime
):
    requested, scope, _, _ = _case()
    store = PositionsStore(tmp_path)
    store.opening_intents.prepare(requested, scope=scope)
    control = enrolled_binance_runtime(store, scope, start=False).control
    collect = _collection_args(store, capsys)
    monkeypatch.setattr(
        binance_open_recovery_cli,
        "collect_stopped_opening_recovery",
        lambda *a, **kw: None,
    )
    stopped = control.snapshot()

    assert cli.main(collect) == 2
    result = json.loads(capsys.readouterr().err)
    assert result["collection_outcome"] == "unknown"
    assert result["retained_evidence"] is None
    assert result["account_queried"] is False
    assert control.snapshot() == stopped


def test_opening_read_reports_uncertainty_after_a_local_retention_error(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime, native_reads
):
    from simple_ai_trading import binance_open_recovery_cli as operator

    requested, scope, order, trades = _case()
    store = PositionsStore(tmp_path)
    journal = store.opening_intents
    journal.prepare(requested, scope=scope)
    control = enrolled_binance_runtime(store, scope, start=False).control
    stopped = control.snapshot()
    marker = native_reads[0](order, trades, "normal")
    collect = _collection_args(store, capsys)
    runtime = _recovery_runtime(monkeypatch, "spot")
    monkeypatch.setattr(cli, "load_runtime", lambda: runtime)
    real_collect = operator.collect_stopped_opening_recovery
    private_detail = "fixture-path-retention-error"

    def interrupted(*args, **kwargs):
        real_collect(*args, **kwargs)
        raise OSError(private_detail)

    monkeypatch.setattr(operator, "collect_stopped_opening_recovery", interrupted)
    assert cli.main(collect) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and private_detail not in captured.err
    report = json.loads(captured.err)
    assert report["status"] == "unavailable"
    assert report["collection_outcome"] == "unknown"
    assert report["account_queried"] is True
    assert (
        report["order_read_state"] == report["trades_read_state"] == "response_received"
    )
    assert report["retained_evidence"] is None
    assert report["order_submitted"] is False and report["rearmed"] is False
    assert marker.read_text().splitlines() == [
        "GET /api/v3/order",
        "GET /api/v3/myTrades",
    ]
    assert len(inspect_opening_recovery(journal).recovery_sha256) == 64
    assert control.snapshot() == stopped
    assert not store.open_path.exists() and not store.ledger_path.exists()
