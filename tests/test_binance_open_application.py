"""Explicit terminal zero-fill continuation through the owned opening operator."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from simple_ai_trading import cli, position_transactions
from simple_ai_trading.binance_open_intents import OpenIntentError
from simple_ai_trading.binance_open_recovery import (
    apply_zero_fill_opening_recovery,
    collect_opening_recovery,
    inspect_opening_recovery,
)
from simple_ai_trading.positions import PositionsStore
from test_binance_open_recovery import _Client, _case


def _stage(
    tmp_path, enrolled_binance_runtime, *, product="spot", filled=False, active=False
):
    store = PositionsStore(tmp_path)
    position, scope, order, trades = _case(product)
    if not filled:
        quote_field = "cummulativeQuoteQty" if product == "spot" else "cumQuote"
        order.update(status="EXPIRED", executedQty="0", **{quote_field: "0"})
        trades = []
    journal = store.opening_intents
    journal.prepare(position, scope=scope)
    control = enrolled_binance_runtime(store, scope, start=active).control
    collect_opening_recovery(_Client(scope, order, trades), journal)
    return store, position, scope, control


def _inspect(store, capsys, client_id=None):
    args = ["recover-open", "--data-dir", str(store.root), "--json"]
    if client_id is not None:
        args += ["--client-order-id", client_id]
    assert cli.main(args) == 0
    return json.loads(capsys.readouterr().out)


def _apply_args(store, inspected):
    return [
        "recover-open",
        "--data-dir",
        str(store.root),
        "--json",
        "--action",
        "apply",
        "--client-order-id",
        inspected["client_order_id"],
        "--expected-scope-sha256",
        inspected["execution_scope_sha256"],
        "--expected-recovery-sha256",
        inspected["recovery_sha256"],
    ]


@pytest.mark.parametrize("product,existing", [("spot", False), ("futures", True)])
def test_zero_fill_resolves_exact_opening_once_without_account_or_rearm(
    tmp_path, enrolled_binance_runtime, monkeypatch, capsys, product, existing
):
    store, position, scope, control = _stage(
        tmp_path, enrolled_binance_runtime, product=product
    )
    if existing:
        store.record_open(
            replace(position, id="paper-lot", dry_run=True, open_client_order_id="")
        )
    before_open = store.open_path.read_bytes() if existing else None
    journal = store.opening_intents
    stopped = control.snapshot()

    def forbidden(*_args, **_kwargs):
        pytest.fail("zero-fill application loaded credentials or constructed a client")

    monkeypatch.setattr(cli, "load_runtime", forbidden)
    monkeypatch.setattr(cli, "_build_client", forbidden)
    pending = _inspect(store, capsys)
    assert pending["terminal_observation"]["executed_quantity"] == "0"
    args = _apply_args(store, pending)
    assert cli.main(args) == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["opening_intent_resolved"] and applied["application_recorded"]
    assert applied["local_intent_state"] == "RECORDED"
    assert applied["inventory_applied"] is False
    assert applied["account_queried"] is False
    assert applied["order_submitted"] is False and applied["rearmed"] is False
    assert applied["recovery_sha256"] == pending["recovery_sha256"]
    open_bytes = before_open if existing else store._encode([])
    assert store.open_path.read_bytes() == open_bytes
    assert not store.ledger_path.exists()
    assert (
        journal.entry_block_reason(positions_present=store.open_path.exists()) is None
    )
    assert journal.pending_position(scope=scope) is None
    assert _inspect(store, capsys)["status"] == "no_pending_opening"
    assert (
        _inspect(store, capsys, position.open_client_order_id)["application_recorded"]
        is True
    )
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out) == applied
    assert store.open_path.read_bytes() == open_bytes
    with pytest.raises(OpenIntentError):
        journal.prepare(position, scope=scope, create=False)
    assert control.snapshot() == stopped


@pytest.mark.parametrize(
    "obstacle,message",
    [
        ("filled", "zero-fill"),
        ("active", "Stop"),
        ("digest", "digest"),
        ("local_lot", "inventory"),
        ("local_exchange_order", "inventory"),
        ("local_normalized_exchange_order", "inventory"),
        ("no_projection", "projection"),
    ],
)
def test_zero_fill_requires_stop_exact_receipt_and_consistent_owned_inventory(
    tmp_path, enrolled_binance_runtime, capsys, obstacle, message
):
    normalized_case = obstacle == "local_normalized_exchange_order"
    store, position, scope, control = _stage(
        tmp_path,
        enrolled_binance_runtime,
        product="futures" if normalized_case else "spot",
        filled=obstacle == "filled",
        active=obstacle == "active",
    )
    journal = store.opening_intents
    if obstacle == "local_lot":
        store.record_open(replace(position, open_exchange_order_id="123"))
    if obstacle == "local_exchange_order" or normalized_case:
        store.record_open(
            replace(
                position,
                id="unexpected-lot",
                open_client_order_id="sait-o-unexpected",
                open_exchange_order_id="123",
                symbol=position.symbol.lower() if normalized_case else position.symbol,
                market_type=position.market_type.upper()
                if normalized_case
                else position.market_type,
            )
        )
    if obstacle == "no_projection":
        earlier = replace(
            position, id="another-position", open_client_order_id="sait-o-another"
        )
        with closing(sqlite3.connect(journal.path)) as conn, conn:
            conn.execute(
                "INSERT INTO open_intent VALUES (?, ?, ?, 'RECORDED')",
                (
                    earlier.open_client_order_id,
                    earlier.id,
                    journal._request(earlier, scope),
                ),
            )
    args = _apply_args(store, _inspect(store, capsys))
    if obstacle == "digest":
        args[-1] = "0" * 64
    before = journal.path.read_bytes()
    stopped = control.snapshot()
    assert cli.main(args) == 2
    rejected = json.loads(capsys.readouterr().err)
    assert message in rejected["message"]
    assert rejected["account_queried"] is False and rejected["rearmed"] is False
    assert journal.path.read_bytes() == before
    assert journal.pending_position(scope=scope) == position
    assert control.snapshot() == stopped


def test_committed_application_receipt_survives_interrupted_first_projection(
    tmp_path, enrolled_binance_runtime, monkeypatch, capsys
):
    store, position, scope, control = _stage(tmp_path, enrolled_binance_runtime)
    stopped = control.snapshot()
    args = _apply_args(store, _inspect(store, capsys))

    def interrupt(_path, _body):
        raise OSError("offline interruption before publishing the empty projection")

    with monkeypatch.context() as patch:
        patch.setattr(position_transactions, "write_bytes_atomic", interrupt)
        assert cli.main(args) == 2
        uncertain = json.loads(capsys.readouterr().err)
        assert uncertain["application_outcome"] == "unknown"
    assert not store.open_path.exists()
    selected = _inspect(store, capsys, position.open_client_order_id)
    assert selected["application_recorded"] is True
    assert not store.open_path.exists()
    with pytest.raises(OpenIntentError, match="inspected digest"):
        apply_zero_fill_opening_recovery(
            store,
            client_id=position.open_client_order_id,
            scope=scope,
            expected_recovery_sha256="0" * 64,
            control=control,
        )
    assert not store.open_path.exists()
    assert cli.main(args) == 0
    assert store.open_path.read_bytes() == store._encode([])
    assert control.snapshot() == stopped


@pytest.mark.parametrize(
    "damage,message",
    [
        ("DELETE FROM opening_zero_fill_application", "has no zero-fill"),
        (
            "UPDATE opening_zero_fill_application SET source_sha256='broken'",
            "conflicts",
        ),
        (
            "ALTER TABLE opening_zero_fill_application ADD COLUMN extra TEXT",
            "schema is not recognized",
        ),
    ],
)
def test_selected_opening_inspection_refuses_inconsistent_application_receipts(
    tmp_path, enrolled_binance_runtime, capsys, damage, message
):
    store, position, _, _ = _stage(tmp_path, enrolled_binance_runtime)
    assert cli.main(_apply_args(store, _inspect(store, capsys))) == 0
    capsys.readouterr()
    with closing(sqlite3.connect(store.opening_intents.path)) as conn, conn:
        conn.execute(damage)
    before = store.opening_intents.path.read_bytes()
    assert (
        cli.main(
            [
                "recover-open",
                "--data-dir",
                str(store.root),
                "--client-order-id",
                position.open_client_order_id,
                "--json",
            ]
        )
        == 2
    )
    assert message in json.loads(capsys.readouterr().err)["message"]
    assert store.opening_intents.path.read_bytes() == before


@pytest.mark.parametrize(
    "options,message",
    [
        (["--action", "apply"], "exact client order ID"),
        (
            ["--action", "collect", "--client-order-id", "sait-o-recovery-one"],
            "selects the unresolved opening",
        ),
        (["--expected-request-sha256", "0" * 64], "apply to collection"),
        (["--expected-recovery-sha256", "0" * 64], "applies to terminal application"),
        (["--expected-scope-sha256", "0" * 64], "local selection"),
        (["--action", "collect"], "exact opening scope digest"),
    ],
)
def test_opening_actions_require_their_own_selection_options(
    tmp_path, enrolled_binance_runtime, capsys, options, message
):
    store, _, _, _ = _stage(tmp_path, enrolled_binance_runtime)
    before = store.opening_intents.path.read_bytes()
    assert (
        cli.main(["recover-open", "--data-dir", str(store.root), "--json", *options])
        == 2
    )
    result = json.loads(capsys.readouterr().err)
    assert message in result["message"] and result["account_queried"] is False
    assert store.opening_intents.path.read_bytes() == before


@pytest.mark.parametrize("damage", ["missing_id", "multiple", "unknown_state"])
def test_selection_rejects_missing_or_inconsistent_original_intents(
    tmp_path, enrolled_binance_runtime, damage
):
    store, position, _, _ = _stage(tmp_path, enrolled_binance_runtime)
    journal = store.opening_intents
    client_id = position.open_client_order_id
    if damage == "missing_id":
        client_id = "sait-o-nonexistent"
        message = "selected opening intent is missing"
    else:
        with closing(sqlite3.connect(journal.path)) as conn, conn:
            if damage == "multiple":
                conn.execute(
                    "INSERT INTO open_intent SELECT 'sait-o-other', 'other', "
                    "request_json, state FROM open_intent"
                )
                message = "multiple unresolved openings"
            else:
                conn.execute("PRAGMA ignore_check_constraints=ON")
                conn.execute("UPDATE open_intent SET state='INVALID'")
                client_id = None
                message = "opening intent state is invalid"
    with pytest.raises(OpenIntentError, match=message):
        inspect_opening_recovery(journal, client_id=client_id)


def test_refused_intent_transition_rolls_back_its_application_receipt(
    tmp_path, enrolled_binance_runtime, capsys
):
    store, position, scope, control = _stage(tmp_path, enrolled_binance_runtime)
    journal = store.opening_intents
    with pytest.raises(OpenIntentError, match="exact scope and evidence digest"):
        apply_zero_fill_opening_recovery(
            store,
            client_id=position.open_client_order_id,
            scope=scope,
            expected_recovery_sha256="incomplete",
            control=control,
        )
    with closing(sqlite3.connect(journal.path)) as conn, conn:
        conn.execute(
            "CREATE TRIGGER retain_intent BEFORE UPDATE ON open_intent "
            "BEGIN SELECT RAISE(IGNORE); END"
        )
    before = journal.path.read_bytes()
    args = _apply_args(store, _inspect(store, capsys))
    assert cli.main(args) == 2
    assert "changed before application commit" in capsys.readouterr().err
    assert journal.path.read_bytes() == before
    assert journal.pending_position(scope=scope) == position
    assert not store.open_path.exists()
