"""Explicit terminal application through the owned opening operator."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from fractions import Fraction

import pytest

from simple_ai_trading import cli, position_transactions
from simple_ai_trading.binance_open_intents import OpenIntentError
from simple_ai_trading.binance_open_recovery import (
    apply_opening_recovery,
    apply_zero_fill_opening_recovery,
    collect_opening_recovery,
    inspect_opening_recovery,
)
from simple_ai_trading.binance_owned_execution import (
    _apply_close_order,
    _apply_open_order,
    close_trade_template,
)
from simple_ai_trading.binance_spot_cash import entry_cash_receipt
from simple_ai_trading.positions import PositionsStore, is_bot_owned_position
from test_binance_open_recovery import _Client, _case


def _stage(
    tmp_path,
    enrolled_binance_runtime,
    *,
    product="spot",
    filled=False,
    active=False,
    case=None,
    pair_orders=None,
):
    store = PositionsStore(tmp_path)
    position, scope, order, trades = _case(product) if case is None else case
    if not filled:
        quote_field = "cummulativeQuoteQty" if product == "spot" else "cumQuote"
        order.update(status="EXPIRED", executedQty="0", **{quote_field: "0"})
        trades = []
    journal = store.opening_intents
    if pair_orders is not None:
        from test_spot_roundtrip_cash import settle
        from test_spot_roundtrip_intents import request
        from simple_ai_trading.binance_spot_roundtrip_intents import (
            SpotRoundtripJournal,
        )

        settle(
            SpotRoundtripJournal(journal),
            request(symbol=position.symbol),
            orders=pair_orders,
            scope=scope,
        )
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
        ("filled_futures", "terminal Spot BUY"),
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
        product="futures"
        if normalized_case or obstacle == "filled_futures"
        else "spot",
        filled=obstacle == "filled_futures",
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


def test_recorded_opening_without_receipt_preserves_prepared_positions(
    tmp_path, enrolled_binance_runtime, monkeypatch
):
    from test_binance_close_application import (
        _position_state_bytes,
        _prepare_unpublished_open,
    )

    store, position, scope, control = _stage(
        tmp_path, enrolled_binance_runtime, filled=True
    )
    client_id = position.open_client_order_id
    inspection = inspect_opening_recovery(store.opening_intents, client_id=client_id)
    with closing(sqlite3.connect(store.opening_intents.path)) as connection, connection:
        connection.execute(
            "UPDATE open_intent SET state='RECORDED' WHERE client_id=?", (client_id,)
        )
    paper = replace(
        position, id="unrelated-paper-lot", open_client_order_id="", dry_run=True
    )
    interrupted = _prepare_unpublished_open(store, paper, monkeypatch)
    stopped = control.snapshot()
    with pytest.raises(
        OpenIntentError, match="recorded opening has no matching application receipt"
    ):
        apply_opening_recovery(
            store,
            client_id=client_id,
            scope=scope,
            expected_recovery_sha256=inspection.recovery_sha256,
            control=control,
        )
    assert _position_state_bytes(store) == interrupted
    assert control.snapshot() == stopped
    assert store.load_snapshot(strict=True) == ([paper], [])


@pytest.mark.parametrize("filled", [False, True])
def test_committed_application_receipt_survives_interrupted_first_projection(
    tmp_path, enrolled_binance_runtime, monkeypatch, capsys, filled
):
    store, position, scope, control = _stage(
        tmp_path, enrolled_binance_runtime, filled=filled
    )
    stopped = control.snapshot()
    args = _apply_args(store, _inspect(store, capsys))

    def interrupt(_path, _body):
        raise OSError("offline interruption before publishing the first projection")

    with monkeypatch.context() as patch:
        patch.setattr(position_transactions, "write_bytes_atomic", interrupt)
        assert cli.main(args) == 2
        uncertain = json.loads(capsys.readouterr().err)
        assert uncertain["application_outcome"] == "unknown"
        assert uncertain["application_recorded"] is None
        assert uncertain["inventory_application_recorded"] is None
        assert uncertain["local_intent_state"] is None
        assert cli.main([item for item in args if item != "--json"]) == 2
        assert "Application may have committed" in capsys.readouterr().err
    assert not store.open_path.exists()
    selected = _inspect(store, capsys, position.open_client_order_id)
    assert selected["application_recorded"] is True
    assert selected["inventory_application_recorded"] is filled
    assert not store.open_path.exists()
    with pytest.raises(OpenIntentError, match="inspected digest"):
        apply_opening_recovery(
            store,
            client_id=position.open_client_order_id,
            scope=scope,
            expected_recovery_sha256="0" * 64,
            control=control,
        )
    assert not store.open_path.exists()
    assert cli.main(args) == 0
    assert len(store.load_open(strict=True)) == int(filled)
    assert control.snapshot() == stopped


@pytest.mark.parametrize(
    ("fee_asset", "fee", "net"),
    [("BTC", "0.000002", "0.001998"), ("USDT", "0.10", "0.002")],
)
def test_fully_filled_spot_applies_exact_native_owned_inventory(
    tmp_path, enrolled_binance_runtime, monkeypatch, capsys, fee_asset, fee, net
):
    case = _case()
    case[3][0].update(commission=fee, commissionAsset=fee_asset)
    store, position, scope, control = _stage(
        tmp_path, enrolled_binance_runtime, filled=True, case=case
    )
    unrelated = replace(
        position, id="unrelated-paper", dry_run=True, open_client_order_id=""
    )
    store.record_open(unrelated)

    def forbidden(*_args, **_kwargs):
        pytest.fail("local Spot application attempted to access the account")

    monkeypatch.setattr(cli, "load_runtime", forbidden)
    monkeypatch.setattr(cli, "_build_client", forbidden)
    stopped = control.snapshot()
    pending = _inspect(store, capsys)
    assert pending["terminal_observation"]["executed_quantity"] == "0.002"
    assert pending["inventory_application_recorded"] is False
    args = _apply_args(store, pending)
    assert cli.main(args) == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["inventory_applied"] is True
    assert applied["opening_intent_resolved"] and applied["application_recorded"]
    assert applied["owned_quantity"] == net
    assert applied["exchange_order_id"] == "123"
    assert not any(
        applied[field] for field in ("order_submitted", "account_queried", "rearmed")
    )
    preserved, recovered = store.load_open(strict=True)
    assert preserved == unrelated
    assert str(recovered.qty) == net
    assert recovered.id == position.id and is_bot_owned_position(recovered)
    cash = entry_cash_receipt(recovered)
    assert cash is not None and cash.cash == Fraction(100)
    assert cash.fee(fee_asset) == Fraction(fee)
    assert store.opening_intents.pending_position(scope=scope) is None
    before = store.open_path.read_bytes()
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out) == applied
    assert store.open_path.read_bytes() == before
    assert control.snapshot() == stopped


def _prior_spot_projection(position, order, native_fill):
    return _apply_open_order(
        position,
        order
        | {
            "fills": [
                {
                    "tradeId": native_fill["id"],
                    "qty": "0.00200000",
                    "price": "50000.00",
                    "commission": native_fill["commission"],
                    "commissionAsset": native_fill["commissionAsset"],
                }
            ],
        },
    )


def test_filled_spot_can_resolve_an_already_published_identical_lot(
    tmp_path, enrolled_binance_runtime, capsys
):
    case = _case()
    store, position, _, _ = _stage(
        tmp_path, enrolled_binance_runtime, filled=True, case=case
    )
    previous = _prior_spot_projection(position, case[2], case[3][0])
    store.record_open(previous)
    before = store.open_path.read_bytes()

    assert cli.main(_apply_args(store, _inspect(store, capsys))) == 0
    assert json.loads(capsys.readouterr().out)["inventory_applied"] is True
    assert store.open_path.read_bytes() == before
    assert store.load_open(strict=True) == [previous]


def test_filled_spot_cannot_use_the_zero_fill_api_or_replace_missing_receipts(
    tmp_path, enrolled_binance_runtime, capsys
):
    store, position, scope, control = _stage(
        tmp_path, enrolled_binance_runtime, filled=True
    )
    inspected = _inspect(store, capsys)
    with pytest.raises(OpenIntentError, match="exact terminal zero-fill evidence"):
        apply_zero_fill_opening_recovery(
            store,
            client_id=position.open_client_order_id,
            scope=scope,
            expected_recovery_sha256=inspected["recovery_sha256"],
            control=control,
        )
    assert not store.open_path.exists()
    args = _apply_args(store, inspected)
    assert cli.main(args) == 0
    capsys.readouterr()
    with closing(sqlite3.connect(store.opening_intents.path)) as connection, connection:
        connection.execute("DELETE FROM opening_spot_fill_application")
    before = (store.open_path.read_bytes(), store.opening_intents.path.read_bytes())
    assert cli.main(args) == 2
    assert "no matching application receipt" in capsys.readouterr().err
    assert (
        store.open_path.read_bytes(),
        store.opening_intents.path.read_bytes(),
    ) == before


@pytest.mark.parametrize(
    "status", ["FILLED", "CANCELED", "EXPIRED", "EXPIRED_IN_MATCH"]
)
def test_terminal_spot_application_replay_preserves_a_later_owned_close(
    tmp_path, enrolled_binance_runtime, capsys, status
):
    case = _case()
    _, _, order, trades = case
    partial = status != "FILLED"
    if partial:
        order.update(status=status, executedQty="0.001", cummulativeQuoteQty="50")
        trades[0].update(qty="0.001", quoteQty="50")
    store, requested, _, control = _stage(
        tmp_path, enrolled_binance_runtime, filled=True, case=case
    )
    before_control = control.snapshot()
    args = _apply_args(store, _inspect(store, capsys))
    assert cli.main(args) == 0
    original_result = json.loads(capsys.readouterr().out)
    (opened,) = store.load_open(strict=True)
    quantity, cash = ("0.000998", "49.90") if partial else ("0.001998", "99.90")
    assert original_result["owned_quantity"] == quantity
    assert original_result["terminal_observation"]["status"] == status
    assert opened.exchange_status == status and is_bot_owned_position(opened)
    if partial:
        with pytest.raises(OpenIntentError, match="opening fill remains unresolved"):
            store.opening_intents.validate_result(requested, opened)
        with pytest.raises(OpenIntentError, match="status differs"):
            entry_cash_receipt(replace(opened, exchange_status="FILLED"))
        remaining = replace(opened, exchange_status="PARTIALLY_FILLED", qty=0.0005)
        assert entry_cash_receipt(remaining).status == status
        assert not is_bot_owned_position(replace(opened, spot_entry_cash_receipt=""))
        assert not is_bot_owned_position(replace(opened, exchange_status="REJECTED"))
        invalid = json.loads(opened.spot_entry_cash_receipt)
        del invalid["fills"][0]["tradeId"]
        assert not is_bot_owned_position(
            replace(opened, spot_entry_cash_receipt=json.dumps(invalid))
        )
    closing_id = "sait-c-recovery-one"
    close = _apply_close_order(
        close_trade_template(opened, 50_000, "offline fixture"),
        {
            "symbol": opened.symbol,
            "orderId": 124,
            "clientOrderId": closing_id,
            "side": "SELL",
            "type": "MARKET",
            "status": "FILLED",
            "origQty": quantity,
            "executedQty": quantity,
            "cummulativeQuoteQty": cash,
            "fills": [
                {
                    "tradeId": 1,
                    "qty": quantity,
                    "price": "50000",
                    "commission": "0",
                    "commissionAsset": "USDT",
                }
            ],
        },
        closing_id,
    )
    assert close.realized_pnl == -0.1
    store.record_close(close)
    before = (store.open_path.read_bytes(), store.ledger_path.read_bytes())

    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out) == original_result
    assert store.load_open(strict=True) == []
    assert (store.open_path.read_bytes(), store.ledger_path.read_bytes()) == before
    assert control.snapshot() == before_control


@pytest.mark.parametrize(
    ("obstacle", "error"),
    [
        ("nonpartial_cancel", "requires exact quantity"),
        ("partial_third_fee", "third-asset"),
        ("third_fee", "third-asset"),
        ("unrepresentable_fee", "represented on the wire"),
        ("wrong_fill_identity", "inventory conflicts"),
        ("reused_trade", "trade identity belongs to another"),
        ("reused_close_order", "order identity belongs to another"),
    ],
)
def test_spot_application_preserves_unknown_when_native_lineage_is_incomplete(
    tmp_path, enrolled_binance_runtime, capsys, obstacle, error
):
    case = _case()
    prior_request, _, order, trades = case
    if obstacle == "nonpartial_cancel":
        order.update(status="EXPIRED")
    if obstacle == "partial_third_fee":
        order.update(status="EXPIRED", executedQty="0.001", cummulativeQuoteQty="50")
        trades[0].update(qty="0.001", quoteQty="50")
    if obstacle in {"third_fee", "partial_third_fee"}:
        trades[0]["commissionAsset"] = "BNB"
    if obstacle == "unrepresentable_fee":
        trades[0]["commission"] = "0.000000001"
    store, position, scope, control = _stage(
        tmp_path, enrolled_binance_runtime, filled=True, case=case
    )
    if obstacle == "wrong_fill_identity":
        store.record_open(
            _prior_spot_projection(position, order, trades[0] | {"id": 1})
        )
    if obstacle in {"reused_trade", "reused_close_order"}:
        foreign = replace(
            prior_request, id="another-spot", open_client_order_id="sait-o-another-spot"
        )
        foreign_order = order | {
            "orderId": 124,
            "clientOrderId": foreign.open_client_order_id,
        }
        foreign_fill = (
            trades[0] if obstacle == "reused_trade" else trades[0] | {"id": 1}
        )
        opened = store.record_open(
            _prior_spot_projection(foreign, foreign_order, foreign_fill)
        )
        if obstacle == "reused_close_order":
            closing_id = "sait-c-another-spot"
            store.record_close(
                _apply_close_order(
                    close_trade_template(opened, 50_000, "offline fixture"),
                    {
                        "symbol": opened.symbol,
                        "orderId": order["orderId"],
                        "clientOrderId": closing_id,
                        "side": "SELL",
                        "type": "MARKET",
                        "status": "FILLED",
                        "executedQty": "0.001998",
                        "cummulativeQuoteQty": "99.90",
                        "fills": [
                            {
                                "tradeId": 2,
                                "qty": "0.001998",
                                "price": "50000",
                                "commission": "0",
                                "commissionAsset": "USDT",
                            }
                        ],
                    },
                    closing_id,
                )
            )
    before = store.open_path.read_bytes() if store.open_path.exists() else None
    before_closed = (
        store.ledger_path.read_bytes() if store.ledger_path.exists() else None
    )
    journal = store.opening_intents
    journal_before = journal.path.read_bytes()
    stopped = control.snapshot()

    assert cli.main(_apply_args(store, _inspect(store, capsys))) == 2
    assert error in json.loads(capsys.readouterr().err)["message"]
    assert (
        store.open_path.read_bytes() if store.open_path.exists() else None
    ) == before
    assert (
        store.ledger_path.read_bytes() if store.ledger_path.exists() else None
    ) == before_closed
    assert journal.path.read_bytes() == journal_before
    assert journal.pending_position(scope=scope) == position
    assert control.snapshot() == stopped


@pytest.mark.parametrize(
    "damage,message,filled",
    [
        ("DELETE FROM opening_zero_fill_application", "has no zero-fill", False),
        (
            "UPDATE opening_zero_fill_application SET source_sha256='broken'",
            "conflicts",
            False,
        ),
        (
            "ALTER TABLE opening_zero_fill_application ADD COLUMN extra TEXT",
            "schema is not recognized",
            False,
        ),
        (
            "UPDATE opening_spot_fill_application SET position_json='{}'",
            "conflicts",
            True,
        ),
    ],
)
def test_selected_opening_inspection_refuses_inconsistent_application_receipts(
    tmp_path, enrolled_binance_runtime, capsys, damage, message, filled
):
    store, position, _, _ = _stage(tmp_path, enrolled_binance_runtime, filled=filled)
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


@pytest.mark.parametrize(
    ("filled", "pair_orders"),
    [(False, (123, 124)), (True, (123, 124)), (True, (0, 124))],
)
def test_opening_application_retains_stop_on_paired_identity_conflict(
    tmp_path, enrolled_binance_runtime, filled, pair_orders
):
    store, position, scope, control = _stage(
        tmp_path, enrolled_binance_runtime, filled=filled, pair_orders=pair_orders
    )
    inspected = inspect_opening_recovery(
        store.opening_intents, client_id=position.open_client_order_id
    )
    before = store.opening_intents.path.read_bytes()
    snapshot = control.snapshot()
    apply = apply_opening_recovery if filled else apply_zero_fill_opening_recovery
    with pytest.raises(OpenIntentError, match="reuses a paired native identity"):
        apply(
            store,
            client_id=position.open_client_order_id,
            scope=scope,
            expected_recovery_sha256=inspected.recovery_sha256,
            control=control,
        )
    assert store.opening_intents.path.read_bytes() == before
    assert store.load_snapshot(strict=True) == ([], [])
    assert control.snapshot() == snapshot
