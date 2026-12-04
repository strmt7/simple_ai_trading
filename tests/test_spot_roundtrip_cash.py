"""Replay original paired receipts through the enrolled journal without a venue."""

from dataclasses import asdict, replace
from fractions import Fraction
import sqlite3

import pytest

from simple_ai_trading import binance_spot_roundtrip_intents as intents
from simple_ai_trading.binance_open_intents import OpenIntentError
from simple_ai_trading.binance_spot_roundtrip_cash import (
    matched_cash_settlement,
    paired_cash_for_policy,
    paired_cash_history,
)
from simple_ai_trading.binance_capital_state import (
    CapitalLossLimits,
    evaluate_capital_snapshot,
)
from simple_ai_trading.binance_spot_roundtrip_cli import _describe
from simple_ai_trading.capital_drawdown import QuoteCashSettlement
from simple_ai_trading.position_transactions import position_transaction
from test_spot_roundtrip_intents import (
    SCOPE,
    journal,
    position,
    receipt,
    record,
    request,
    second,
)


def settle(
    rounds,
    req,
    *,
    orders=(42, 43),
    times=(1000, 1001),
    anonymous=False,
    first_fee_asset="BTC",
    scope=SCOPE,
):
    rounds.prepare(req, scope=scope)
    buy = receipt(req, fee="0.01", fee_asset=first_fee_asset, order_id=orders[0])
    if times[0] is not None:
        buy["transactTime"] = times[0]
    if anonymous:
        del buy["fills"][0]["tradeId"]
    record(rounds, req, buy, scope=scope)
    quantity = "0.99" if first_fee_asset == "BTC" else "1"
    second(rounds, req, quantity, scope=scope)
    sell = receipt(
        req,
        first=False,
        amount=quantity,
        quantity=quantity,
        fee="0.5",
        fee_asset=req.quote,
        order_id=orders[1],
    )
    if times[1] is not None:
        sell.update(time=times[1], updateTime=times[1])
    record(rounds, req, sell, first=False, scope=scope)
    revision, _ = rounds.pending(scope=scope)
    rounds.complete(req.operation_id, scope=scope, expected_revision=revision)
    return rounds.operation(req.operation_id, scope=scope)


def history(rounds, snapshot=None):
    with position_transaction(rounds.journal, create=False) as transaction:
        return paired_cash_history(
            rounds.journal, transaction, ([], []) if snapshot is None else snapshot
        )


def policy_cash(rounds, symbol="BTCUSDC"):
    with position_transaction(rounds.journal, create=False) as transaction:
        return paired_cash_for_policy(
            rounds.journal, transaction, ([], []), symbol=symbol
        )


def test_original_fee_reserve_is_replaced_once_by_completed_matched_cash(tmp_path):
    rounds, req = journal(tmp_path), request("sell-buy", initial_quote_allocation="0")
    assert policy_cash(rounds) == ((), 0) and not rounds.journal.path.exists()
    rounds.prepare(req, scope=SCOPE)
    assert _describe(rounds.pending(scope=SCOPE)[1])["observed_commissions"] is None
    sale = {**receipt(req, fee="1"), "transactTime": 1000}
    record(rounds, req, sale)
    assert policy_cash(journal(tmp_path), "ETHUSDC") == ((), Fraction(1))
    for symbol in ("BTCUSDT", ""):
        with pytest.raises(OpenIntentError, match="policy quote asset"):
            policy_cash(rounds, symbol)
    second(rounds, req, "99")
    buy = receipt(req, first=False, amount="99", price="99", fee_asset="BTC")
    record(rounds, req, {**buy, "updateTime": 1001}, first=False)
    revision, pending = rounds.pending(scope=SCOPE)
    assert _describe(pending)["observed_commissions"] == {"USDC": "1"}
    assert policy_cash(rounds) == ((), 1)
    rounds.complete(req.operation_id, scope=SCOPE, expected_revision=revision)
    expected = (QuoteCashSettlement("BTCUSDC", 1000, 1001, Fraction(0)),)
    assert policy_cash(journal(tmp_path)) == policy_cash(rounds) == (expected, 0)


def test_pending_fee_retains_original_scope_and_units(tmp_path, monkeypatch):
    rounds, req = journal(tmp_path), request()
    rounds.prepare(req, scope=SCOPE)
    record(rounds, req, receipt(req, fee="0.001", fee_asset="BTC"))
    assert _describe(rounds.pending(scope=SCOPE)[1])["observed_commissions"] == {
        "BTC": "1/1000"
    }
    with pytest.raises(OpenIntentError, match="policy quote asset"):
        policy_cash(rounds)
    foreign = replace(SCOPE, credential_fingerprint="e" * 64)
    monkeypatch.setattr(type(rounds.journal), "_original_scope", lambda *_: foreign)
    with pytest.raises(OpenIntentError, match="another execution scope"):
        policy_cash(rounds)


@pytest.mark.parametrize("fees", [Fraction(-1), 1.0])
def test_open_costs_require_nonnegative_exact_fees(fees):
    guard = evaluate_capital_snapshot(
        ([], []),
        None,
        CapitalLossLimits(1, 1, 1, 2, 1000),
        now_ms_value=1000,
        active_quote_fees=fees,
    )
    assert not guard.allowed and guard.reason == "cash-valuation-paired-unqualified"


@pytest.mark.parametrize(
    ("limit_field", "reason"),
    [
        ("max_daily_loss_pct", "daily-loss-lockout"),
        ("max_session_loss_pct", "session-loss-lockout"),
        ("max_drawdown_limit", "drawdown-lockout"),
    ],
)
@pytest.mark.parametrize("delta", [-1, 0, 1], ids=["below", "at", "above"])
def test_paired_cash_compares_exact_values_at_loss_limit(
    limit_field: str,
    reason: str,
    delta: int,
) -> None:
    limits = replace(CapitalLossLimits(0, 0, 0, 0, 1000), **{limit_field: 0.01})
    loss = Fraction(10) + Fraction(delta, 10**18)
    settlement = QuoteCashSettlement("BTCUSDC", 1, 2, -loss)

    guard = evaluate_capital_snapshot(
        ([], []),
        None,
        limits,
        now_ms_value=2,
        mark_symbol="BTCUSDC",
        mark_market_type="spot",
        paired_settlements=(settlement,),
    )

    assert (
        guard.daily_loss == guard.session_loss == guard.realized_peak_drawdown == 0.01
    )
    if delta < 0:
        assert guard.allowed and not guard.force_close
    else:
        assert not guard.allowed and guard.force_close
        assert guard.reason.startswith(reason)


def test_commission_report_rejects_an_unidentified_asset():
    with pytest.raises(OpenIntentError, match="commission asset"):
        intents.roundtrip_commissions(
            {"first": {"fills": [{"commission": "1"}]}, "second": None}
        )


def test_matched_receipts_project_exact_cash_once_without_creating_a_position(tmp_path):
    rounds, req = journal(tmp_path), request()
    assert history(rounds) == () and not rounds.journal.path.exists()
    stored = settle(rounds, req)
    assert stored["format"] == 4 and stored["first"]["transactTime"] == 1000
    expected = (QuoteCashSettlement("BTCUSDC", 1000, 1001, Fraction(-3, 2)),)
    assert history(journal(tmp_path)) == history(rounds) == expected
    assert rounds.operation(req.operation_id, scope=SCOPE) == stored
    assert not (tmp_path / "ledger.json").exists()


def test_observed_partial_movements_do_not_settle_a_pending_pair(tmp_path):
    rounds, req = journal(tmp_path), request()
    rounds.prepare(req, scope=SCOPE)
    record(rounds, req, receipt(req, quantity="0.5", status="PARTIALLY_FILLED"))
    _, pending = rounds.pending(scope=SCOPE)
    changes = intents.roundtrip_movements(req, pending)
    assert changes == {"BTC": Fraction(1, 2), "USDC": -50}
    with pytest.raises(OpenIntentError, match="completed operation"):
        matched_cash_settlement(req, pending, changes)
    assert history(rounds) == ()


def test_settlement_time_ties_preserve_loss_streak_and_net_the_cash_peak():
    limits = CapitalLossLimits(1, 1, 1, 2, 1000)
    events = tuple(
        QuoteCashSettlement("BTCUSDC", 1, stamp, Fraction(amount))
        for stamp, amount in ((3, -1), (2, -1), (2, 10), (1, -3))
    )
    for settlements in (events, tuple(reversed(events))):
        guard = evaluate_capital_snapshot(
            ([], []),
            None,
            limits,
            now_ms_value=3,
            mark_symbol="BTCUSDC",
            mark_market_type="spot",
            paired_settlements=settlements,
        )
        assert guard.reason == "loss-streak-lockout:2"
        assert guard.session_loss == 0
        assert guard.realized_peak_drawdown == pytest.approx(0.001)
    guard = evaluate_capital_snapshot(
        ([], []),
        None,
        limits,
        now_ms_value=3,
        mark_symbol="BTCUSDC",
        mark_market_type="spot",
        paired_settlements=(replace(events[0], realized_pnl=Fraction(10**400)),),
    )
    assert guard.reason == "cash-valuation-nonfinite"


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"times": (None, None)}, "chronological"),
        ({"times": (1000, 999)}, "chronological"),
        ({"anonymous": True}, "identified native fills"),
        ({"first_fee_asset": "BNB"}, "residual nonquote"),
    ],
)
def test_unqualified_cash_leaves_original_completed_record_available(
    tmp_path, changes, reason
):
    rounds = journal(tmp_path)
    req = request(fee_asset_allocations=(("BNB", "1"),))
    stored = settle(rounds, req, **changes)
    with pytest.raises(OpenIntentError, match=reason):
        history(journal(tmp_path))
    assert rounds.operation(req.operation_id, scope=SCOPE) == stored
    reported = _describe(stored)
    assert reported["matched_cash_settlement"] is None
    assert reason in reported["cash_settlement_status"]


@pytest.mark.parametrize("collision", ["order", "fill"])
def test_paired_cash_cannot_reuse_another_recorded_native_leg(tmp_path, collision):
    rounds = journal(tmp_path)
    settle(rounds, request())
    req = request(operation_id="b" * 29)
    stored = settle(rounds, req, orders=(44, 45))
    # Earlier versions could issue this checksum-valid completed record.
    if collision == "order":
        stored["second"]["orderId"] = 42
    else:
        stored["first"]["fills"][0]["tradeId"] = "43"
    body = intents._json(stored)
    with sqlite3.connect(rounds.journal.path) as db:
        db.execute(
            "UPDATE spot_roundtrip SET record_json=?,record_sha256=? WHERE operation_id=?",
            (body, intents._sha(body), req.operation_id),
        )
    with pytest.raises(OpenIntentError, match="reuses a recorded native identity"):
        history(rounds)
    assert rounds.operation(req.operation_id, scope=SCOPE) == stored


def test_owned_reduction_can_use_distinct_receipts_with_undated_prior_cash(tmp_path):
    rounds = journal(tmp_path)
    settle(rounds, request(), times=(None, None))
    # An existing owner's unique close can be recorded against its original pair.
    req = request(operation_id="b" * 29)
    stored = settle(rounds, req, orders=(44, 45))
    assert stored["phase"] == "COMPLETE"
    with pytest.raises(OpenIntentError, match="chronological"):
        history(rounds)


def test_identity_comparison_requires_the_original_execution_scope(tmp_path):
    rounds = journal(tmp_path)
    settle(rounds, request())
    req = request(operation_id="b" * 29)
    rounds.prepare(req, scope=SCOPE)
    record(rounds, req, receipt(req, order_id=44))
    _, pending = rounds.pending(scope=SCOPE)
    foreign = replace(SCOPE, credential_fingerprint="d" * 64)
    with position_transaction(journal(tmp_path / "absent").journal, create=False) as tx:
        with pytest.raises(OpenIntentError, match="original transaction"):
            intents.verify_roundtrip_ownership(tx, pending)
    with position_transaction(rounds.journal, create=False) as tx:
        with pytest.raises(OpenIntentError, match="another execution scope"):
            intents.verify_roundtrip_ownership(
                tx, {**pending, "scope": asdict(foreign)}
            )


def test_ordinary_native_legs_share_id_scope_with_paired_cash(tmp_path):
    rounds = journal(tmp_path)
    settle(rounds, request())
    lot = position(open_exchange_order_id="42", exchange_status="FILLED", dry_run=False)
    assert history(
        rounds, ([replace(lot, symbol="ETHUSDC"), replace(lot, dry_run=True)], [])
    )
    with pytest.raises(OpenIntentError, match="reuses a recorded native identity"):
        history(rounds, ([lot], []))


def test_cash_replay_checks_original_scope_and_budgets(tmp_path, monkeypatch):
    rounds = journal(tmp_path)
    stored = settle(rounds, request())
    with position_transaction(rounds.journal, create=False) as transaction:
        db = transaction.connection
        with monkeypatch.context() as patched:
            patched.setattr(intents, "_MAX_CASH_RECORDS", 0)
            with pytest.raises(OpenIntentError, match="budget"):
                tuple(intents.completed_roundtrips(db))
        with monkeypatch.context() as patched:
            patched.setattr(intents, "_MAX_CASH_HISTORY_BYTES", 1)
            with pytest.raises(OpenIntentError, match="budget"):
                tuple(intents.completed_roundtrips(db))
        for expected in (0, 2):
            db.execute(
                "UPDATE spot_roundtrip_control SET completed_count=?", (expected,)
            )
            with pytest.raises(OpenIntentError, match="count differs"):
                tuple(intents.completed_roundtrips(db))
        db.rollback()
        with pytest.raises(OpenIntentError, match="original transaction"):
            tuple(intents.completed_roundtrips(db))
    foreign = replace(SCOPE, credential_fingerprint="e" * 64)
    assert stored["scope"] != asdict(foreign)
    monkeypatch.setattr(type(rounds.journal), "_original_scope", lambda *_: foreign)
    with pytest.raises(OpenIntentError, match="another execution scope"):
        history(rounds)


@pytest.mark.parametrize(
    "changed",
    [
        {"time": 1001, "updateTime": 1002},
        {"time": 1000, "updateTime": 1000},
        {"transactTime": 1004},
        {"time": 1000, "updateTime": False},
        {"time": 1005, "updateTime": 1002},
    ],
)
def test_changed_native_chronology_cannot_replace_the_original_partial(
    tmp_path, changed
):
    rounds, req = journal(tmp_path), request()
    rounds.prepare(req, scope=SCOPE)
    partial = receipt(req, quantity="0.5", status="PARTIALLY_FILLED")
    record(rounds, req, {**partial, "time": 1000, "updateTime": 1001})
    before = rounds.pending(scope=SCOPE)
    with pytest.raises(OpenIntentError):
        record(rounds, req, {**partial, **changed})
    assert rounds.pending(scope=SCOPE) == before
    with pytest.raises(OpenIntentError, match="timestamp evidence"):
        intents._validate_record({**before[1], "format": 1})


def test_ordinary_native_ownership_uses_observed_pending_legs_and_original_transaction(
    tmp_path,
):
    rounds = journal(tmp_path)
    req = request()
    rounds.prepare(req, scope=SCOPE)
    record(rounds, req, receipt(req))
    with position_transaction(rounds.journal, create=False) as transaction:
        with pytest.raises(OpenIntentError, match="reuses a paired native identity"):
            intents.verify_ordinary_spot_ownership(
                transaction, symbol=req.symbol, order_id="42"
            )
        intents.verify_ordinary_spot_ownership(
            transaction, symbol="ETHUSDC", order_id="42"
        )
    with position_transaction(
        journal(tmp_path / "absent").journal, create=False
    ) as transaction:
        with pytest.raises(OpenIntentError, match="original transaction"):
            intents.verify_ordinary_spot_ownership(
                transaction, symbol=req.symbol, order_id="42"
            )
