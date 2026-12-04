"""Real operator flow with synthetic native responses and no account access."""

import argparse
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from simple_ai_trading import cli
from simple_ai_trading import binance_close_application_cli as operator
from simple_ai_trading import binance_recovery_reads as reads
from simple_ai_trading.binance_open_intents import OpenIntentError
from test_binance_close_application import CLIENT_ID, stage
from test_binance_close_recovery import _scope, _stage
from test_binance_recovery_reads import native_reads as native_reads


@pytest.fixture(autouse=True)
def isolated_configuration(monkeypatch):
    for name in (
        "BINANCE_BASE_URL",
        "BINANCE_SPOT_BASE_URL",
        "BINANCE_FUTURES_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)

    def forbidden(*args, **kwargs):
        pytest.fail("implicit credentials or ordinary client construction")

    monkeypatch.setattr(cli, "load_runtime", forbidden)
    monkeypatch.setattr(cli, "_build_client", forbidden)


def pending(tmp_path, enroll, **options):
    store, control, opened = stage(tmp_path, enroll, **options)
    with sqlite3.connect(store.opening_intents.path) as connection:
        row = connection.execute(
            "SELECT order_json, trades_json FROM closing_recovery WHERE client_id=?",
            (CLIENT_ID,),
        ).fetchone()
        connection.execute(
            "DELETE FROM closing_recovery WHERE client_id=?", (CLIENT_ID,)
        )
    return store, control, opened, json.loads(row[0]), json.loads(row[1])


def args(store, **changes):
    result = dict(data_dir=store.root, client_order_id=CLIENT_ID, action="inspect")
    result.update(changes)
    return argparse.Namespace(**result)


def selection(store, **changes):
    code, inspected = operator.run_close_recovery(args(store))
    assert code == 0
    return args(
        store,
        action="collect",
        expected_scope_sha256=inspected["execution_scope_sha256"],
        expected_request_sha256=inspected["request_sha256"],
        **changes,
    )


def runtime(**changes):
    values = dict(
        market_type="spot",
        testnet=True,
        demo=False,
        api_key="offline-application",
        api_secret="offline-secret",
    )
    values.update(changes)
    return SimpleNamespace(**values)


def test_pending_inspection_needs_no_terminal_record_or_credentials(
    tmp_path, enrolled_binance_runtime, monkeypatch
):
    store, _, _, _, _ = pending(tmp_path, enrolled_binance_runtime)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    monkeypatch.setattr(
        operator,
        "_configured_credentials",
        lambda *_: pytest.fail("loaded credentials"),
    )
    status, result = operator.run_close_recovery(args(store))
    assert status == 0 and result["status"] == "inspected"
    assert result["local_intent_state"] == "UNKNOWN"
    assert result["recovery_sha256"] is None and result["retained_evidence"] is False
    assert result["terminal_observation"] is None
    assert result["application_recorded"] is False
    assert result["account_queried"] is False
    assert len(result["request_sha256"]) == 64 and result["symbol"] == "BTCUSDT"
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}


@pytest.mark.parametrize("quantity", ["0", "0.6", "1"])
def test_real_cli_inspect_collect_cache_and_apply(
    tmp_path, enrolled_binance_runtime, native_reads, monkeypatch, capsys, quantity
):
    store, control, _, order, trades = pending(
        tmp_path, enrolled_binance_runtime, quantity=quantity
    )
    marker = native_reads[0](order, trades, api_key="offline-application")
    argv = [
        "recover-close",
        "--data-dir",
        str(store.root),
        "--client-order-id",
        CLIENT_ID,
        "--json",
    ]
    assert cli.main(argv) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["retained_evidence"] is False
    calls = []

    def load():
        calls.append("configured")
        assert control.snapshot().state == "stop_requested"
        return runtime()

    monkeypatch.setattr(cli, "load_runtime", load)
    collect = argv + [
        "--action",
        "collect",
        "--expected-scope-sha256",
        inspected["execution_scope_sha256"],
        "--expected-request-sha256",
        inspected["request_sha256"],
    ]
    before, stopped = store.load_snapshot(strict=True), control.snapshot()
    assert cli.main(collect) == 0
    collected = json.loads(capsys.readouterr().out)
    assert collected["collection_outcome"] == "retained"
    assert collected["account_queried"] is True
    assert collected["order_read_state"] == "response_received"
    assert collected["trades_read_state"] == (
        "not_started" if quantity == "0" else "response_received"
    )
    assert collected["application_outcome"] == "not_requested"
    assert collected["terminal_observation"]["executed_quantity"] == quantity
    assert store.load_snapshot(strict=True) == before
    assert control.snapshot() == stopped
    assert len(marker.read_text().splitlines()) == (1 if quantity == "0" else 2)

    monkeypatch.setattr(
        cli, "load_runtime", lambda: pytest.fail("cached command loaded credentials")
    )
    assert cli.main(collect) == 0
    cached = json.loads(capsys.readouterr().out)
    assert (
        cached["collection_outcome"] == "cached" and cached["account_queried"] is False
    )
    assert cached["order_read_state"] == cached["trades_read_state"] == "not_started"
    assert calls == ["configured"] and len(native_reads[1]) == 1

    apply = argv + [
        "--action",
        "apply",
        "--expected-scope-sha256",
        collected["execution_scope_sha256"],
        "--expected-recovery-sha256",
        collected["recovery_sha256"],
    ]
    assert cli.main(apply) == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["application_outcome"] == "applied"
    assert (
        applied["account_queried"]
        is applied["order_submitted"]
        is applied["rearmed"]
        is False
    )
    assert applied["result"]["executed_quantity"] == quantity
    assert control.snapshot().state == "stop_requested"
    assert cli.main(apply) == 0
    assert json.loads(capsys.readouterr().out) == applied


@pytest.mark.parametrize(
    ("side", "scenario"),
    [
        ("LONG", "zero"),
        ("SHORT", "zero"),
        ("LONG", "filled"),
        ("SHORT", "changed_lot"),
        ("LONG", "conflicting_projection"),
    ],
)
def test_usd_m_operator_resolves_only_exact_zero_fill_closes(
    tmp_path,
    enrolled_binance_runtime,
    native_reads,
    monkeypatch,
    capsys,
    side,
    scenario,
):
    from dataclasses import replace

    from simple_ai_trading import binance_close_application as application
    from simple_ai_trading import positions
    from simple_ai_trading.binance_owned_execution import (
        _apply_close_order,
        close_trade_template,
    )

    store, original, client_id, order, trades = _stage(tmp_path, "futures", side)
    scope = _scope("futures")
    control = enrolled_binance_runtime(store, scope, start=False).control
    partial = dict(order, status="PARTIALLY_FILLED", executedQty="0.001", cumQuote="55")
    if scenario != "filled":
        order.update(status="EXPIRED", executedQty="0", cumQuote="0")
        trades = []
    else:
        trades[0]["marginAsset"] = "USDT"
    marker = native_reads[0](order, trades)
    argv = [
        "recover-close",
        "--data-dir",
        str(store.root),
        "--client-order-id",
        client_id,
        "--json",
    ]
    assert cli.main(argv) == 0
    inspected = json.loads(capsys.readouterr().out)
    monkeypatch.setattr(
        cli,
        "load_runtime",
        lambda: runtime(market_type="futures", api_key="offline-placeholder"),
    )
    assert (
        cli.main(
            argv
            + [
                "--action",
                "collect",
                "--expected-scope-sha256",
                inspected["execution_scope_sha256"],
                "--expected-request-sha256",
                inspected["request_sha256"],
            ]
        )
        == 0
    )
    collected = json.loads(capsys.readouterr().out)
    assert collected["collection_outcome"] == "retained"
    expected_reads = ["GET /fapi/v1/order"]
    if scenario == "filled":
        expected_reads.append("GET /fapi/v1/userTrades")
        assert collected["terminal_observation"] == {
            "status": "FILLED",
            "executed_quantity": "0.002",
            "quote_quantity": "110",
            "fill_count": 1,
            "commissions": {"USDT": "0.11"},
            "futures_reported_realized_pnl": "10" if side == "LONG" else "-10",
            "futures_reported_margin_asset": "USDT",
            "futures_order_net": {
                "asset": "USDT",
                "amount": "9.89" if side == "LONG" else "-10.11",
                "scope": "reported_realized_pnl_less_order_commission",
            },
        }
    else:
        assert (
            collected["terminal_observation"]["futures_reported_margin_asset"] is None
        )
    assert marker.read_text().splitlines() == expected_reads
    monkeypatch.setattr(
        cli, "load_runtime", lambda: pytest.fail("application loaded credentials")
    )
    assert cli.main(argv) == 0
    reviewed = json.loads(capsys.readouterr().out)
    assert reviewed["terminal_observation"] == collected["terminal_observation"]
    assert reviewed["account_queried"] is False
    if scenario == "changed_lot":
        store.record_open(replace(original, qty=0.001, notional=50), create=False)
    elif scenario == "conflicting_projection":
        previous = _apply_close_order(
            close_trade_template(original, 55000, "partial"), partial, client_id
        )
        store.record_close_result(original, previous, create=False)

    def ledger_bytes():
        return [
            path.read_bytes() if path.exists() else None
            for path in (store.open_path, store.ledger_path)
        ]

    monkeypatch.setattr(
        positions,
        "write_learning_feedback",
        lambda *_: pytest.fail("USD-M application wrote learning feedback"),
    )
    before, stopped = ledger_bytes(), control.snapshot()
    apply = argv + [
        "--action",
        "apply",
        "--expected-scope-sha256",
        inspected["execution_scope_sha256"],
        "--expected-recovery-sha256",
        collected["recovery_sha256"],
    ]
    if scenario == "zero":
        with pytest.raises(OpenIntentError, match="exact Spot scope"):
            application.apply_spot_closing_recovery(
                store,
                client_id=client_id,
                scope=scope,
                expected_recovery_sha256=collected["recovery_sha256"],
                control=control,
            )
        assert cli.main(apply) == 0
        applied = json.loads(capsys.readouterr().out)
        assert applied["result"] == {
            "client_id": client_id,
            "terminal_status": "EXPIRED",
            "executed_quantity": "0",
            "remaining_quantity": str(original.qty),
            "inventory_applied": False,
            "close_intent_resolved": True,
            "rearmed": False,
        }
        assert applied["local_intent_state"] == "RECORDED"
        assert applied["account_queried"] is applied["order_submitted"] is False
        assert cli.main(apply) == 0
        assert json.loads(capsys.readouterr().out) == applied
        assert store.load_open(strict=True) == [original]
        assert store.opening_intents.entry_block_reason() is None
    else:
        messages = {
            "filled": "USD-M fills require qualified cash and lot accounting",
            "changed_lot": "owned inventory changed before closing application",
            "conflicting_projection": "zero terminal execution conflicts with recorded close",
        }
        assert cli.main(apply) == 2
        blocked = json.loads(capsys.readouterr().err)
        assert blocked["message"] == messages[scenario]
        assert blocked["application_outcome"] == "unknown"
        assert blocked["local_intent_state"] is None
        assert blocked["application_recorded"] is None
        assert cli.main(argv) == 0
        retained = json.loads(capsys.readouterr().out)
        assert retained["local_intent_state"] == "UNKNOWN"
        assert retained["application_recorded"] is False
        assert (
            store.opening_intents.entry_block_reason() == "unresolved_closing_intents=1"
        )
    assert control.snapshot() == stopped
    assert ledger_bytes() == before
    assert marker.read_text().splitlines() == expected_reads


@pytest.mark.parametrize(
    "failure", ["digest", "scope", "owner", "enrollment", "timeout"]
)
def test_local_admission_precedes_private_configuration(
    tmp_path, enrolled_binance_runtime, native_reads, failure
):
    store, control, _, order, trades = pending(tmp_path, enrolled_binance_runtime)
    native_reads[0](order, trades, api_key="offline-application")
    selected = selection(store)
    if failure == "digest":
        selected.expected_request_sha256 = "0" * 64
    elif failure == "scope":
        selected.expected_scope_sha256 = "0" * 64
    elif failure == "owner":
        assert control.complete_stale_stop(exposure_closed=True)
        control.acquire()
        control.request_stop(reason="synthetic owner remains unresolved")
    elif failure == "enrollment":
        store.opening_intents.path.with_name(
            store.opening_intents.path.name + ".binance_execution.enrollment.json"
        ).unlink()
    else:
        selected.read_timeout_seconds = float("nan")
    status, result = operator.run_close_recovery(
        selected,
        load_runtime_fn=lambda: pytest.fail(
            "loaded credentials before local admission"
        ),
    )
    assert status == 2 and result["account_queried"] is False
    assert not native_reads[1]


@pytest.mark.parametrize(
    "changes",
    [
        {"api_key": "rotated"},
        {"market_type": "futures"},
        {"testnet": False},
        {"demo": True},
        {"api_secret": ""},
    ],
)
def test_changed_current_configuration_cannot_query_original_scope(
    tmp_path, enrolled_binance_runtime, native_reads, changes
):
    store, _, _, order, trades = pending(tmp_path, enrolled_binance_runtime)
    native_reads[0](order, trades, api_key="offline-application")
    status, result = operator.run_close_recovery(
        selection(store), load_runtime_fn=lambda: runtime(**changes)
    )
    assert status == 2 and result["account_queried"] is False
    assert not native_reads[1]


@pytest.mark.parametrize("mode", ["stall-order", "stall-trades", "exit", "reject"])
def test_cli_faults_preserve_read_and_retention_uncertainty(
    tmp_path, enrolled_binance_runtime, native_reads, mode
):
    store, control, _, order, trades = pending(tmp_path, enrolled_binance_runtime)
    native_reads[0](order, trades, mode, api_key="offline-application")
    status, result = operator.run_close_recovery(
        selection(store, read_timeout_seconds=3), load_runtime_fn=runtime
    )
    assert status == 2 and result["collection_outcome"] == "unknown"
    assert result["account_queried"] is (True if mode == "stall-trades" else None)
    assert result["retained_evidence"] is None
    assert "PRIVATE-SENTINEL" not in json.dumps(result)
    assert control.snapshot().state == "stop_requested"
    assert len(native_reads[1]) == 1


def test_post_retention_failure_does_not_claim_absence_or_apply(
    tmp_path, enrolled_binance_runtime, native_reads, monkeypatch
):
    store, control, _, order, trades = pending(tmp_path, enrolled_binance_runtime)
    native_reads[0](order, trades, api_key="offline-application")
    real = operator.collect_stopped_closing_recovery

    def interrupted(*a, **kw):
        real(*a, **kw)
        raise OpenIntentError("collection completion is uncertain")

    monkeypatch.setattr(operator, "collect_stopped_closing_recovery", interrupted)
    status, result = operator.run_close_recovery(
        selection(store), load_runtime_fn=runtime
    )
    assert status == 2 and result["account_queried"] is True
    assert (
        result["collection_outcome"] == "unknown"
        and result["retained_evidence"] is None
    )
    assert result["application_outcome"] == "not_requested"
    assert operator.run_close_recovery(args(store))[1]["retained_evidence"] is True
    assert control.snapshot().state == "stop_requested"


def test_close_collection_rechecks_the_exact_returned_terminal_evidence(
    tmp_path, enrolled_binance_runtime, native_reads, monkeypatch
):
    from simple_ai_trading.binance_close_recovery import collect_closing_recovery
    from test_binance_close_recovery import _Client

    store, control, _, order, trades = pending(tmp_path, enrolled_binance_runtime)
    scope, _ = operator._original_scope(store)
    marker = native_reads[0](order, trades, api_key="offline-application")
    real_collect = operator.collect_stopped_closing_recovery

    def collect_then_replace(*args, **kwargs):
        evidence = real_collect(*args, **kwargs)
        with sqlite3.connect(store.opening_intents.path) as connection:
            connection.execute(
                "DELETE FROM closing_recovery WHERE client_id=?", (CLIENT_ID,)
            )
        changed_order = dict(order, updateTime=order["updateTime"] + 1)
        replacement = collect_closing_recovery(
            _Client(changed_order, trades, scope=scope), store, client_id=CLIENT_ID
        )
        assert replacement != evidence
        return evidence

    monkeypatch.setattr(
        operator, "collect_stopped_closing_recovery", collect_then_replace
    )
    stopped = control.snapshot()
    status, result = operator.run_close_recovery(
        selection(store), load_runtime_fn=runtime
    )

    assert status == 2
    assert result["collection_outcome"] == "unknown"
    assert result["retained_evidence"] is None
    assert result["recovery_sha256"] is result["terminal_observation"] is None
    assert result["account_queried"] is True
    assert result["application_outcome"] == "not_requested"
    assert len(marker.read_text().splitlines()) == 2
    assert control.snapshot() == stopped
    assert operator.run_close_recovery(args(store))[1]["retained_evidence"] is True


@pytest.mark.parametrize("mutation", ["request", "enrollment"])
def test_private_configuration_step_cannot_bypass_fresh_local_binding(
    tmp_path, enrolled_binance_runtime, native_reads, mutation
):
    store, _, _, order, trades = pending(tmp_path, enrolled_binance_runtime)
    native_reads[0](order, trades, api_key="offline-application")

    def changed():
        if mutation == "request":
            with sqlite3.connect(store.opening_intents.path) as connection:
                connection.execute(
                    "UPDATE close_intent SET request_json=request_json || ' '"
                )
        else:
            store.opening_intents.path.with_name(
                store.opening_intents.path.name + ".binance_execution.enrollment.json"
            ).unlink()
        return runtime()

    status, result = operator.run_close_recovery(
        selection(store), load_runtime_fn=changed
    )
    assert status == 2 and result["account_queried"] is False
    assert result["collection_outcome"] == "not_started"
    assert result["retained_evidence"] is False
    assert not native_reads[1]


@pytest.mark.parametrize(
    "changes",
    [
        {"expected_scope_sha256": None},
        {"expected_request_sha256": None},
        {"expected_recovery_sha256": "0" * 64},
        {"read_timeout_seconds": 0},
        {"read_timeout_seconds": 61},
        {"read_timeout_seconds": True},
    ],
)
def test_collect_rejects_incomplete_or_incompatible_options(
    tmp_path, enrolled_binance_runtime, changes
):
    store, _, _, _, _ = pending(tmp_path, enrolled_binance_runtime)
    selected = selection(store)
    for key, value in changes.items():
        setattr(selected, key, value)
    status, result = operator.run_close_recovery(
        selected,
        load_runtime_fn=lambda: pytest.fail("invalid options loaded credentials"),
    )
    assert status == 2 and result["collection_outcome"] == "not_started"
    assert result["account_queried"] is False


@pytest.mark.parametrize("failure", ["exception", "override"])
def test_private_configuration_failures_never_echo_sensitive_values(
    tmp_path, enrolled_binance_runtime, native_reads, monkeypatch, failure
):
    store, _, _, order, trades = pending(tmp_path, enrolled_binance_runtime)
    native_reads[0](order, trades, api_key="offline-application")

    def load():
        if failure == "exception":
            raise RuntimeError("PRIVATE-SENTINEL")
        return runtime()

    if failure == "override":
        monkeypatch.setenv(
            "BINANCE_SPOT_BASE_URL", "https://private.invalid/PRIVATE-SENTINEL"
        )
    status, result = operator.run_close_recovery(selection(store), load_runtime_fn=load)
    assert status == 2 and result["account_queried"] is False
    assert result["collection_outcome"] == "not_started"
    assert result["retained_evidence"] is False
    assert "PRIVATE-SENTINEL" not in json.dumps(result)
    assert not native_reads[1]


@pytest.mark.parametrize(
    "progress", [object(), reads.RecoveryReadProgress(order_state="attempted")]
)
def test_api_rejects_invalid_or_reused_progress_before_loading_credentials(
    tmp_path, enrolled_binance_runtime, progress
):
    store, control, _, _, _ = pending(tmp_path, enrolled_binance_runtime)
    selected = selection(store)
    scope, _ = operator._original_scope(store)
    with pytest.raises(OpenIntentError, match="progress"):
        reads.collect_stopped_closing_recovery(
            store,
            scope=scope,
            client_id=CLIENT_ID,
            expected_request_sha256=selected.expected_request_sha256,
            control=control,
            progress=progress,
            credential_provider=lambda: pytest.fail(
                "invalid progress loaded credentials"
            ),
        )


def test_provider_must_return_one_explicit_credential_pair(
    tmp_path, enrolled_binance_runtime
):
    store, control, _, _, _ = pending(tmp_path, enrolled_binance_runtime)
    scope, _ = operator._original_scope(store)
    with pytest.raises(OpenIntentError, match="credentials are unavailable"):
        reads.collect_stopped_closing_recovery(
            store,
            scope=scope,
            client_id=CLIENT_ID,
            expected_request_sha256=selection(store).expected_request_sha256,
            control=control,
            credential_provider=lambda: ["PRIVATE-SENTINEL"],
        )
    with pytest.raises(OpenIntentError, match="one explicit"):
        reads.collect_stopped_closing_recovery(
            store,
            scope=scope,
            client_id=CLIENT_ID,
            expected_request_sha256=selection(store).expected_request_sha256,
            control=control,
            credential_provider=runtime,
            api_key="synthetic",
        )


@pytest.mark.parametrize("digest", ["0" * 64, "", 1, "A" * 64])
def test_core_collection_binds_request_before_any_order_read(
    tmp_path, enrolled_binance_runtime, digest
):
    from simple_ai_trading.binance_close_recovery import collect_closing_recovery

    store, _, _, _, _ = pending(tmp_path, enrolled_binance_runtime)
    scope, _ = operator._original_scope(store)
    client = reads._RetainedScope(scope)
    with pytest.raises(OpenIntentError, match="request"):
        collect_closing_recovery(
            client, store, client_id=CLIENT_ID, expected_request_sha256=digest
        )


@pytest.mark.parametrize("phase", ["before_guard", "cached_read"])
def test_cached_record_disappearing_cannot_load_credentials_or_start_a_reader(
    tmp_path, enrolled_binance_runtime, monkeypatch, phase
):
    store, control, _ = stage(tmp_path, enrolled_binance_runtime)
    stopped = control.snapshot()
    owner, attribute = (
        (operator, "collect_stopped_closing_recovery")
        if phase == "before_guard"
        else (reads, "collect_closing_recovery")
    )
    real = getattr(owner, attribute)

    def lost(*args, **kwargs):
        with sqlite3.connect(store.opening_intents.path) as connection:
            connection.execute("DELETE FROM closing_recovery")
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, attribute, lost)
    code, result = operator.run_close_recovery(
        selection(store),
        load_runtime_fn=lambda: pytest.fail("cached record accessed credentials"),
    )
    assert code == 2 and result["account_queried"] is False
    assert result["collection_outcome"] == "unknown"
    assert result["retained_evidence_at_inspection"] is True
    assert result["retained_evidence"] is None
    assert result["recovery_sha256"] is result["terminal_observation"] is None
    assert result["order_read_state"] == result["trades_read_state"] == "not_started"
    assert "inspect" in result["message"].lower()
    assert control.snapshot() == stopped


def test_generated_native_options_bind_the_real_parser():
    from simple_ai_trading.command_contract import (
        command_contract_digest,
        command_specs,
    )

    spec = next(item for item in command_specs() if item.name == "recover-close")
    action = next(item for item in spec.options if "--action" in item.flags)
    assert set(action.choices) == {"inspect", "collect", "apply"}
    assert {
        "--expected-request-sha256",
        "--read-timeout-seconds",
        "--list-pending",
        "--after-client-order-id",
        "--income-evidence",
    } <= {flag for item in spec.options for flag in item.flags}
    header = (
        Path(__file__).resolve().parents[1]
        / "native/windows/generated/command_contract.hpp"
    ).read_text(encoding="utf-8")
    assert command_contract_digest() in header
    assert 'L"inspect, collect, apply"' in header


@pytest.mark.parametrize(
    ("case", "exit_code", "status", "matched", "missing", "unattributed"),
    [
        ("matched", 0, "matched", 2, 0, 0),
        ("missing", 0, "incomplete", 1, 1, 0),
        ("funding", 0, "incomplete", 2, 0, 1),
        ("funding_with_trade_id", 0, "incomplete", 2, 0, 1),
        ("other_trade_id", 0, "incomplete", 2, 0, 1),
        ("other_symbol", 0, "incomplete", 2, 0, 1),
        ("no_trade_id", 0, "incomplete", 1, 1, 1),
        ("duplicate_transaction", 2, "blocked", 0, 0, 0),
        ("duplicate_trade_cash", 2, "blocked", 0, 0, 0),
        ("wrong_amount", 2, "blocked", 0, 0, 0),
        ("wrong_asset", 2, "blocked", 0, 0, 0),
        ("swapped_pnl", 2, "blocked", 0, 0, 0),
        ("other_fee_asset", 0, "matched", 2, 0, 0),
        ("zero_pnl", 0, "matched", 1, 0, 0),
        ("wrong_scope", 2, "blocked", 0, 0, 0),
        ("wrong_receipt", 2, "blocked", 0, 0, 0),
        ("missing_margin", 2, "blocked", 0, 0, 0),
        ("missing_per_trade", 2, "blocked", 0, 0, 0),
    ],
)
def test_inspect_reconciles_only_supplied_usd_m_close_income(
    tmp_path,
    capsys,
    monkeypatch,
    case,
    exit_code,
    status,
    matched,
    missing,
    unattributed,
):
    from dataclasses import replace
    from hashlib import sha256

    from simple_ai_trading.binance_close_recovery import collect_closing_recovery
    from test_binance_close_recovery import _Client

    store, position, client_id, order, trades = _stage(tmp_path, "futures")
    if case != "missing_margin":
        trades[0]["marginAsset"] = "USDT"
    if case == "other_fee_asset":
        trades[0].update(commissionAsset="BNB", commission="-0.11")
    elif case == "zero_pnl":
        trades[0]["realizedPnl"] = "0"
    elif case == "swapped_pnl":
        trades[0].update(
            qty="0.001", quoteQty="55", commission="0.055", realizedPnl="3"
        )
        trades.append(dict(trades[0], id=1, realizedPnl="7"))
    collect_closing_recovery(
        _Client(order, trades, product="futures"), store, client_id=client_id
    )
    argv = [
        "recover-close",
        "--data-dir",
        str(store.root),
        "--client-order-id",
        client_id,
        "--json",
    ]
    assert cli.main(argv) == 0
    inspected = json.loads(capsys.readouterr().out)
    commission = {
        "symbol": position.symbol,
        "incomeType": "COMMISSION",
        "asset": "USDT",
        "income": "-0.11",
        "tranId": 19,
        "tradeId": "0",
        "time": 15,
    }
    pnl = dict(commission, incomeType="REALIZED_PNL", income="10")
    rows = [commission, pnl]
    if case in {"missing", "zero_pnl"}:
        rows.pop()
    elif case == "funding":
        rows.append(dict(pnl, incomeType="FUNDING_FEE", tradeId="", income="-1"))
    elif case == "funding_with_trade_id":
        rows.append(dict(pnl, incomeType="FUNDING_FEE", income="-1"))
    elif case == "other_trade_id":
        rows.append(dict(pnl, tranId=21, tradeId="1", income="20"))
    elif case == "other_symbol":
        rows.append(dict(pnl, symbol="ETHUSDT", tranId=21))
    elif case == "no_trade_id":
        pnl.pop("tradeId")
    elif case == "duplicate_transaction":
        rows.append(dict(commission))
    elif case == "duplicate_trade_cash":
        rows.append(dict(commission, tranId=20))
    elif case == "wrong_amount":
        commission["income"] = "0.11"
    elif case == "wrong_asset":
        pnl["asset"] = "USDC"
    elif case == "swapped_pnl":
        commission["income"] = "-0.055"
        pnl["income"] = "7"
        rows.extend(
            [
                dict(commission, tranId=20, tradeId="1"),
                dict(pnl, tranId=20, tradeId="1", income="3"),
            ]
        )
    elif case == "other_fee_asset":
        commission.update(asset="BNB", income="0.11")
    envelope = {
        "schema_version": 1,
        "execution_scope_sha256": "0" * 64
        if case == "wrong_scope"
        else inspected["execution_scope_sha256"],
        "recovery_sha256": "0" * 64
        if case == "wrong_receipt"
        else inspected["recovery_sha256"],
        "income": rows,
    }
    path = tmp_path / "supplied income.json"
    raw = json.dumps(envelope).encode()
    path.write_bytes(raw)
    journal = store.opening_intents.path
    before = journal.read_bytes()
    if case == "missing_per_trade":
        inspect = operator.inspect_closing_recovery

        def inspect_without_per_trade(*args, **kwargs):
            original = inspect(*args, **kwargs)
            return replace(
                original,
                terminal_evidence=replace(
                    original.terminal_evidence, futures_realized_pnl_by_trade=()
                ),
            )

        monkeypatch.setattr(
            operator, "inspect_closing_recovery", inspect_without_per_trade
        )

    assert cli.main([*argv, "--income-evidence", str(path)]) == exit_code
    output = capsys.readouterr()
    report = json.loads(output.err if exit_code else output.out)
    assert (
        report["account_queried"]
        is report["order_submitted"]
        is report["rearmed"]
        is False
    )
    assert report["application_outcome"] == "not_requested"
    if exit_code:
        assert report["status"] == status
        assert "income_reconciliation" not in report
        assert str(path) not in report["message"]
    else:
        assert report["status"] == "inspected"
        assert report["application_admission_checked"] is False
        assert report["local_intent_state"] == "UNKNOWN"
        result = report["income_reconciliation"]
        assert result["status"] == status
        assert result["income_evidence_sha256"] == sha256(raw).hexdigest()
        assert result["matched_rows"] == matched
        assert result["missing_nonzero_rows"] == missing
        assert result["unattributed_rows"] == unattributed
        expected_amounts = (
            {"USDT": {"REALIZED_PNL": "10"}, "BNB": {"COMMISSION": "0.11"}}
            if case == "other_fee_asset"
            else {
                "USDT": {
                    "COMMISSION": "-0.11",
                    **({"REALIZED_PNL": "10"} if matched == 2 else {}),
                },
            }
        )
        assert result["matched_amounts"] == expected_amounts
        if case == "matched":
            assert (
                cli.main(
                    [
                        flag
                        for flag in [*argv, "--income-evidence", str(path)]
                        if flag != "--json"
                    ]
                )
                == 0
            )
            assert (
                "income=matched matched=2 missing=0 unattributed=0"
                in capsys.readouterr().out
            )
    assert journal.read_bytes() == before
    assert store.load_snapshot() == ([position], [])


@pytest.mark.parametrize(
    "options", [["--list-pending"], ["--action", "collect"], ["--action", "apply"]]
)
def test_income_option_does_not_enter_collection_or_application(
    tmp_path, capsys, options
):
    selector = [] if "--list-pending" in options else ["--client-order-id", CLIENT_ID]
    assert (
        cli.main(
            [
                "recover-close",
                "--data-dir",
                str(tmp_path / "absent"),
                "--json",
                "--income-evidence",
                str(tmp_path / "income.json"),
                *selector,
                *options,
            ]
        )
        == 2
    )
    report = json.loads(capsys.readouterr().err)
    assert report["message"] == "income evidence requires inspection of one close"
    assert report["account_queried"] is False
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize(
    ("case", "exit_code", "status", "opening_matches"),
    [
        ("matched", 0, "matched", 1),
        ("shared_asset", 0, "matched", 1),
        ("missing_opening_fee", 0, "incomplete", 0),
        ("unattributed_groups", 0, "incomplete", 1),
        ("wrong_opening_digest", 2, "blocked", 0),
        ("missing_opening_receipt", 2, "blocked", 0),
        ("wrong_opening_fee", 2, "blocked", 0),
        ("duplicate_transaction_across_legs", 2, "blocked", 0),
        ("version_one", 0, "incomplete", 0),
        ("version_three_first_close", 0, "matched", 1),
    ],
)
def test_income_inspection_keeps_original_opening_commissions_separate(
    tmp_path, capsys, case, exit_code, status, opening_matches
):
    from simple_ai_trading.binance_close_recovery import collect_closing_recovery
    from simple_ai_trading.binance_open_recovery import collect_opening_recovery
    from test_binance_close_recovery import _Client
    from test_binance_open_recovery import _case

    opening_asset = "USDT" if case == "shared_asset" else "BNB"

    def retain_opening(journal, position):
        if case == "missing_opening_receipt":
            return
        _, _, order, trades = _case("futures")
        order.update(
            orderId=987,
            clientOrderId=position.open_client_order_id,
            time=2,
            updateTime=8,
        )
        trades[0].update(
            orderId=987,
            id=700,
            commission="0.03",
            commissionAsset=opening_asset,
            marginAsset="USDT",
            time=5,
        )
        collect_opening_recovery(_Client(order, trades, product="futures"), journal)

    store, position, client_id, order, trades = _stage(
        tmp_path, "futures", retain_opening=retain_opening
    )
    order.update(status="CANCELED", executedQty="0.001", cumQuote="55")
    trades[0].update(
        qty="0.001",
        quoteQty="55",
        commission="0.055",
        marginAsset="USDT",
        realizedPnl="5",
    )
    collect_closing_recovery(
        _Client(order, trades, product="futures"), store, client_id=client_id
    )
    argv = [
        "recover-close",
        "--data-dir",
        str(store.root),
        "--client-order-id",
        client_id,
        "--json",
    ]
    assert cli.main(argv) == 0
    inspected = json.loads(capsys.readouterr().out)
    closing_commission = {
        "symbol": position.symbol,
        "incomeType": "COMMISSION",
        "asset": "USDT",
        "income": "-0.055",
        "tranId": 19,
        "tradeId": "0",
        "time": 15,
    }
    rows = [
        closing_commission,
        dict(closing_commission, incomeType="REALIZED_PNL", income="5"),
    ]
    if case != "missing_opening_fee":
        rows.append(
            dict(
                closing_commission,
                asset=opening_asset,
                income="-0.02" if case == "wrong_opening_fee" else "-0.03",
                tranId=19 if case == "duplicate_transaction_across_legs" else 21,
                tradeId="700",
                time=5,
            )
        )
    if case == "unattributed_groups":
        rows.extend(
            [
                dict(closing_commission, symbol="ETHUSDT", income="-99", tranId=22),
                dict(
                    closing_commission,
                    symbol="",
                    incomeType="TRANSFER",
                    income="4",
                    tranId=23,
                ),
                dict(
                    closing_commission,
                    incomeType="FUNDING_FEE",
                    income="-0.2",
                    tranId=24,
                    tradeId="",
                ),
                dict(
                    closing_commission,
                    incomeType="FUNDING_FEE",
                    income="0.05",
                    tranId=25,
                    tradeId=None,
                ),
                dict(
                    closing_commission,
                    incomeType="FUNDING_FEE",
                    income="-0.07",
                    asset="BNB",
                    tranId=26,
                    tradeId="",
                ),
                dict(
                    closing_commission,
                    incomeType="COMMISSION_REBATE",
                    income="0.007",
                    tranId=27,
                ),
            ]
        )
    version = {"version_one": 1, "version_three_first_close": 3}.get(case, 2)
    document = {
        "schema_version": version,
        "execution_scope_sha256": inspected["execution_scope_sha256"],
        "recovery_sha256": inspected["recovery_sha256"],
        "income": rows,
    }
    if case != "version_one":
        observation = inspected["terminal_observation"]
        opening = observation.get("futures_opening_receipt")
        document["opening_recovery_sha256"] = (
            "0" * 64
            if case == "wrong_opening_digest" or opening is None
            else opening["recovery_sha256"]
        )
        if version == 3:
            document["history_sha256"] = observation["futures_lot_history"][
                "history_sha256"
            ]
    path = tmp_path / "paired-income.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    journal_file = store.opening_intents.path
    before = journal_file.read_bytes()

    assert cli.main([*argv, "--income-evidence", str(path)]) == exit_code
    output = capsys.readouterr()
    report = json.loads(output.err if exit_code else output.out)
    assert (
        report["account_queried"]
        is report["order_submitted"]
        is report["rearmed"]
        is False
    )
    assert report["application_outcome"] == "not_requested"
    if exit_code:
        assert report["status"] == status
    else:
        comparison = report["income_reconciliation"]
        assert comparison["status"] == status
        assert comparison["matched_rows"] == 2
        assert comparison["matched_amounts"] == {
            "USDT": {"COMMISSION": "-0.055", "REALIZED_PNL": "5"}
        }
        if case == "version_one":
            assert "opening_commissions" not in comparison
            assert "unattributed_groups" not in comparison
            assert comparison["unattributed_rows"] == 1
        else:
            assert comparison["opening_commissions"] == {
                "matched_rows": opening_matches,
                "missing_nonzero_rows": 1 - opening_matches,
                "matched_by_asset": {opening_asset: "-0.03"} if opening_matches else {},
            }
            assert report["terminal_observation"]["futures_opening_allocation"][
                "commissions"
            ] == {
                opening_asset: {"numerator": "3", "denominator": "200"},
            }
            expected_groups = []
            if case == "unattributed_groups":
                expected_groups = [
                    ("different_symbol", "COMMISSION", "USDT", 1, "-99"),
                    ("missing_symbol", "TRANSFER", "USDT", 1, "4"),
                    ("missing_trade_id", "FUNDING_FEE", "BNB", 1, "-0.07"),
                    ("missing_trade_id", "FUNDING_FEE", "USDT", 2, "-0.15"),
                    ("unmatched_trade_income", "COMMISSION_REBATE", "USDT", 1, "0.007"),
                ]
            assert comparison["unattributed_rows"] == sum(
                count for _, _, _, count, _ in expected_groups
            )
            assert comparison["unattributed_groups"] == [
                {
                    "reason": reason,
                    "income_type": kind,
                    "asset": asset,
                    "row_count": count,
                    "amount": amount,
                }
                for reason, kind, asset, count, amount in expected_groups
            ]
            if version == 3:
                assert comparison["prior_closing_income"] == {
                    "history_sha256": document["history_sha256"],
                    "matched_rows": 0,
                    "missing_nonzero_rows": 0,
                    "matched_amounts": {},
                }
        if case == "matched":
            args = [
                arg
                for arg in [*argv, "--income-evidence", str(path)]
                if arg != "--json"
            ]
            assert cli.main(args) == 0
            assert "opening_commissions matched=1 missing=0" in capsys.readouterr().out
    assert journal_file.read_bytes() == before
    assert store.load_snapshot() == ([position], [])


@pytest.mark.parametrize(
    "case",
    [
        "unavailable",
        "oversize",
        "duplicate_keys",
        "nonobject",
        "invalid_list",
        "invalid_row",
        "invalid_asset",
    ],
)
def test_local_income_document_is_bounded_and_validated(tmp_path, capsys, case):
    from simple_ai_trading.binance_close_recovery import collect_closing_recovery
    from test_binance_close_recovery import _Client

    store, _, client_id, order, trades = _stage(tmp_path, "futures")
    trades[0]["marginAsset"] = "USDT"
    collect_closing_recovery(
        _Client(order, trades, product="futures"), store, client_id=client_id
    )
    argv = [
        "recover-close",
        "--data-dir",
        str(store.root),
        "--client-order-id",
        client_id,
        "--json",
    ]
    assert cli.main(argv) == 0
    inspected = json.loads(capsys.readouterr().out)
    path = tmp_path / "private-marker.json"
    document = {
        "schema_version": 1,
        "execution_scope_sha256": inspected["execution_scope_sha256"],
        "recovery_sha256": inspected["recovery_sha256"],
        "income": [],
    }
    if case == "oversize":
        with path.open("wb") as stream:
            stream.truncate(2 * 1024 * 1024 + 1)
    elif case == "duplicate_keys":
        path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
    elif case == "nonobject":
        path.write_text("[]", encoding="utf-8")
    elif case != "unavailable":
        document["income"] = {
            "invalid_list": {},
            "invalid_row": [False],
            "invalid_asset": [
                {"symbol": "BTCUSDT", "incomeType": "COMMISSION", "asset": "☃"}
            ],
        }[case]
        path.write_text(json.dumps(document), encoding="utf-8")

    assert cli.main([*argv, "--income-evidence", str(path)]) == 2
    output = capsys.readouterr().err
    assert "private-marker" not in output
    assert json.loads(output)["account_queried"] is False


def test_plain_cli_read_failure_reports_uncertainty_without_error_payload(
    tmp_path, enrolled_binance_runtime, monkeypatch, capsys
):
    from simple_ai_trading.api import BinanceAPIError

    store, _, _, _, _ = pending(tmp_path, enrolled_binance_runtime)
    selected = selection(store)

    def failed(*a, **kw):
        kw["progress"].order_state = "attempted"
        raise BinanceAPIError("PRIVATE-SENTINEL")

    monkeypatch.setattr(operator, "collect_stopped_closing_recovery", failed)
    assert (
        cli.main(
            [
                "recover-close",
                "--data-dir",
                str(store.root),
                "--client-order-id",
                CLIENT_ID,
                "--action",
                "collect",
                "--expected-scope-sha256",
                selected.expected_scope_sha256,
                "--expected-request-sha256",
                selected.expected_request_sha256,
            ]
        )
        == 2
    )
    text = capsys.readouterr()
    assert not text.out and "order_read=attempted" in text.err
    assert "PRIVATE-SENTINEL" not in text.err


@pytest.mark.parametrize("action", ["collect", "apply"])
def test_control_errors_are_operator_blocks_with_private_diagnostics_hidden(
    tmp_path, enrolled_binance_runtime, monkeypatch, action
):
    from simple_ai_trading.binance_runtime_control import RuntimeControlError

    store, _, _ = stage(tmp_path, enrolled_binance_runtime)
    _, inspected = operator.run_close_recovery(args(store))

    def denied(*a, **kw):
        raise RuntimeControlError("PRIVATE-SENTINEL")

    if action == "collect":
        selected = selection(store)
        monkeypatch.setattr(operator, "collect_stopped_closing_recovery", denied)
    else:
        selected = args(
            store,
            action="apply",
            expected_scope_sha256=inspected["execution_scope_sha256"],
            expected_recovery_sha256=inspected["recovery_sha256"],
        )
        monkeypatch.setattr(operator, "apply_closing_recovery", denied)
    code, result = operator.run_close_recovery(selected)
    assert code == 2 and result["status"] == "blocked"
    assert result["account_queried"] is False
    assert "PRIVATE-SENTINEL" not in json.dumps(result)


def test_application_receipt_without_terminal_source_is_not_pending_admission(
    tmp_path, enrolled_binance_runtime
):
    store, _, _ = stage(tmp_path, enrolled_binance_runtime)
    _, inspected = operator.run_close_recovery(args(store))
    code, _ = operator.run_close_recovery(
        args(
            store,
            action="apply",
            expected_scope_sha256=inspected["execution_scope_sha256"],
            expected_recovery_sha256=inspected["recovery_sha256"],
        )
    )
    assert code == 0
    with sqlite3.connect(store.opening_intents.path) as connection:
        connection.execute("UPDATE close_intent SET state='UNKNOWN'")
        connection.execute("DELETE FROM closing_recovery")
    code, result = operator.run_close_recovery(args(store))
    assert code == 2 and "lacks terminal evidence" in result["message"]


def test_no_read_adapter_cannot_query_a_changed_cached_record(
    tmp_path, enrolled_binance_runtime
):
    store, _, _, _, _ = pending(tmp_path, enrolled_binance_runtime)
    scope, _ = operator._original_scope(store)
    client = reads._RetainedScope(scope)
    with pytest.raises(OpenIntentError, match="cached evidence changed"):
        client.get_order_trades("BTCUSDT", order_id="2", expected_scope=scope)


def test_collection_without_retained_evidence_is_not_reported_successful(
    tmp_path, enrolled_binance_runtime, monkeypatch
):
    store, _, _, _, _ = pending(tmp_path, enrolled_binance_runtime)
    monkeypatch.setattr(
        operator, "collect_stopped_closing_recovery", lambda *a, **kw: None
    )
    code, result = operator.run_close_recovery(selection(store))
    assert code == 2 and result["collection_outcome"] == "unknown"
    assert result["retained_evidence"] is None and result["account_queried"] is False


@pytest.mark.parametrize(
    ("margin_asset", "commissions", "reported_pnl", "expected"),
    [
        (None, (("USDT", "0.01"),), "0.01", None),
        ("USDT", (("BNB", "0.01"),), "0.01", None),
        ("USDT", (("BNB", "0.01"), ("USDT", "0.01")), "0.01", None),
        (
            "USDT",
            (("USDT", "0.000000000000000000000001"),),
            "0.00000000000000000000001",
            "0.000000000000000000000009",
        ),
        (
            "USDT",
            (("USDT", "0.01"),),
            "1000000000000000000000000000000",
            "999999999999999999999999999999.99",
        ),
    ],
)
def test_usd_m_order_net_requires_complete_same_asset_fees(
    margin_asset, commissions, reported_pnl, expected
):
    from simple_ai_trading.binance_close_recovery import ClosingRecoveryEvidence
    from simple_ai_trading.binance_terminal_fills import (
        TerminalFill,
        TerminalFillEvidence,
        TerminalOrder,
    )

    (fee_asset, fee_amount) = commissions[0]
    fill = TerminalFill("1", "5", "1", "5", fee_amount, fee_asset, 1)
    execution = TerminalFillEvidence(
        TerminalOrder("1", "FILLED", "1", "1", "5", 1, 1),
        (fill,),
        "1",
        "5",
        commissions,
        futures_margin_asset=margin_asset,
    )
    evidence = ClosingRecoveryEvidence("offline-id", execution, reported_pnl)

    report = operator._terminal_observation(evidence)

    assert report["commissions"] == dict(commissions)
    if expected is None:
        assert "futures_order_net" not in report
    else:
        assert report["futures_order_net"]["amount"] == expected
        assert report["futures_order_net"]["asset"] == "USDT"
