"""Branch-coverage tests for the positions module."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest

from simple_ai_trading.positions import (
    BOT_CLIENT_ORDER_PREFIX,
    ClosedTrade,
    LedgerStats,
    OpenPosition,
    PositionsStore,
    bot_client_order_id,
    bot_ownership_rejection_reason,
    build_learning_feedback,
    compute_stats,
    is_bot_owned_position,
    load_learning_feedback,
    load_learning_feedback_file,
    new_position_id,
    now_ms,
    render_learning_feedback,
    render_operator_stats,
    render_positions_table,
    render_stats_lines,
    unrealized_pnl_pct,
    unrealized_pnl_usd,
    write_learning_feedback,
)


def _long(qty=1.0, entry=100.0, id_="abc") -> OpenPosition:
    return OpenPosition(
        id=id_, symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=qty, entry_price=entry, leverage=1.0, opened_at_ms=0, notional=qty * entry,
    )


def _short(qty=1.0, entry=100.0, id_="def") -> OpenPosition:
    return OpenPosition(
        id=id_, symbol="BTCUSDC", market_type="spot", side="SHORT",
        qty=qty, entry_price=entry, leverage=1.0, opened_at_ms=0, notional=qty * entry,
    )


def _closed_with_pnl(value) -> ClosedTrade:
    return ClosedTrade(
        id="abc",
        symbol="BTCUSDC",
        market_type="spot",
        side="LONG",
        qty=1,
        entry_price=100,
        exit_price=110,
        leverage=1,
        opened_at_ms=0,
        closed_at_ms=1,
        realized_pnl=value,
        realized_pnl_pct=0.1,
    )


@pytest.mark.parametrize(
    "value",
    [True, "10.0", 10**400, None],
    ids=["boolean", "text", "out-of-range", "null"],
)
def test_invalid_closed_cash_is_rejected_before_projection_and_on_read(tmp_path, value):
    store = PositionsStore(tmp_path / "current")
    store.record_open(_long())
    position = store.open_path.read_bytes()
    trade = _closed_with_pnl(value)

    with pytest.raises(ValueError, match="invalid record values"):
        store.record_close(trade)
    assert store.open_path.read_bytes() == position
    assert not store.ledger_path.exists()
    assert not store.learning_feedback_path.exists()

    legacy = PositionsStore(tmp_path / "legacy")
    legacy.root.mkdir()
    raw = json.dumps([asdict(trade)]).encode("utf-8")
    legacy.ledger_path.write_bytes(raw)
    with pytest.raises(ValueError, match="invalid record values"):
        legacy.load_ledger(strict=True)
    assert legacy.ledger_path.read_bytes() == raw
    assert not legacy.opening_intents.path.exists()


def test_boolean_open_quantity_is_rejected_before_projection_and_on_read(tmp_path):
    store = PositionsStore(tmp_path)
    invalid = replace(_long(), qty=True)
    with pytest.raises(ValueError, match="invalid record values"):
        store.record_open(invalid)
    assert not store.opening_intents.path.exists()
    raw = json.dumps([asdict(invalid)]).encode("utf-8")
    store.open_path.write_bytes(raw)
    with pytest.raises(ValueError, match="invalid record values"):
        store.load_open(strict=True)
    assert store.open_path.read_bytes() == raw


def test_missing_identity_does_not_create_position_storage(tmp_path):
    store = PositionsStore(tmp_path)
    with pytest.raises(ValueError, match="identity is invalid"):
        store.record_open(_long(id_=""))
    assert not store.opening_intents.path.exists()
    assert not store.open_path.exists()


def test_incomplete_closed_row_does_not_become_an_empty_snapshot(tmp_path):
    store = PositionsStore(tmp_path)
    raw = b'[{"id":"missing-values"}]'
    store.ledger_path.write_bytes(raw)
    with pytest.raises(ValueError, match="closed ledger has incomplete rows"):
        store.load_snapshot(strict=True)
    assert store.ledger_path.read_bytes() == raw
    assert not store.opening_intents.path.exists()


def test_invalid_partial_remainder_preserves_original_projection(tmp_path):
    store = PositionsStore(tmp_path)
    position = store.record_open(_long())
    open_body = store.open_path.read_bytes()
    invalid = replace(position, dry_run="false")
    trade = replace(_closed_with_pnl(5), qty=0.5)
    with pytest.raises(ValueError, match="open ledger contains invalid record values"):
        store.record_close_result(invalid, trade)
    assert store.open_path.read_bytes() == open_body
    assert not store.ledger_path.exists()


@pytest.mark.parametrize(
    ("cash", "fees", "count"),
    [(1e308, 0.0, 2), (10**308, 0.0, 2_048), (1.0, 1e308, 2)],
    ids=["float", "integer", "fees"],
)
def test_operator_stats_mark_overflowing_cash_unavailable(cash, fees, count):
    row = replace(_closed_with_pnl(cash), fees=fees)
    lines = render_operator_stats(([], [row] * count))
    assert "USDC statistics" in lines
    assert f"Closed trades  : {count}" in lines
    assert "Monetary totals unavailable" in lines
    assert all("inf" not in line for line in lines)


def test_unrealized_long_and_short():
    long = _long(qty=2.0, entry=100.0)
    assert long.unrealized_pnl(110.0) == pytest.approx(20.0)
    assert long.unrealized_pnl_pct(110.0) == pytest.approx(0.10)
    short = _short(qty=1.0, entry=100.0)
    assert short.unrealized_pnl(80.0) == pytest.approx(20.0)
    assert short.unrealized_pnl_pct(80.0) == pytest.approx(0.20)


def test_unrealized_entry_zero_guard():
    weird = OpenPosition(
        id="z", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=1.0, entry_price=0.0, leverage=1.0, opened_at_ms=0, notional=0.0,
    )
    assert weird.unrealized_pnl_pct(100.0) == 0.0


def test_module_level_helpers():
    pos = _long()
    assert unrealized_pnl_usd(pos, 150.0) == pytest.approx(50.0)
    assert unrealized_pnl_pct(pos, 150.0) == pytest.approx(0.5)


def test_bot_client_order_id_and_ownership() -> None:
    pos = _long(id_="abc123")
    pos.dry_run = False
    assert is_bot_owned_position(pos) is False
    assert bot_ownership_rejection_reason(pos) == "open-client-order-unverified"
    pos.open_client_order_id = bot_client_order_id(pos.id, "open")
    assert pos.open_client_order_id.startswith(f"{BOT_CLIENT_ORDER_PREFIX}-o-")
    assert bot_ownership_rejection_reason(pos) == "exchange-fill-unverified"
    assert is_bot_owned_position(pos) is False
    pos.exchange_status = "FILLED"
    assert bot_ownership_rejection_reason(pos) is None
    assert is_bot_owned_position(pos) is True


def test_live_ownership_requires_exchange_fill_or_safe_futures_ack() -> None:
    spot = _long(id_="spot-live")
    spot.dry_run = False
    spot.market_type = "spot"
    spot.open_client_order_id = bot_client_order_id(spot.id, "open")
    spot.exchange_status = "accepted"
    spot.open_exchange_order_id = "123"

    assert bot_ownership_rejection_reason(spot) == "exchange-status-unverified:accepted"
    assert is_bot_owned_position(spot) is False

    futures = _long(id_="futures-live")
    futures.dry_run = False
    futures.market_type = "futures"
    futures.open_client_order_id = bot_client_order_id(futures.id, "open")
    futures.exchange_status = "NEW"
    assert bot_ownership_rejection_reason(futures) == "exchange-status-unverified:new"

    futures.open_exchange_order_id = "987"
    assert bot_ownership_rejection_reason(futures) is None
    assert is_bot_owned_position(futures) is True


def test_store_record_load_and_remove(tmp_path):
    store = PositionsStore(root=tmp_path)
    assert store.load_open() == []
    assert store.load_ledger() == []
    pos = _long(id_="p1")
    store.record_open(pos)
    assert [p.id for p in store.load_open()] == ["p1"]
    assert store.find_open("p1") == pos
    assert store.find_open("missing") is None
    assert store.remove_open("p1") is True
    assert store.remove_open("p1") is False
    assert store.load_open() == []


def test_store_dedupes_open_by_id(tmp_path):
    store = PositionsStore(root=tmp_path)
    store.record_open(_long(entry=100.0, id_="p1"))
    store.record_open(_long(entry=110.0, id_="p1"))
    opens = store.load_open()
    assert len(opens) == 1
    assert opens[0].entry_price == 110.0


def test_store_record_close_removes_matching_open(tmp_path):
    store = PositionsStore(root=tmp_path)
    store.record_open(_long(id_="same"))
    trade = ClosedTrade(
        id="same", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=1.0, entry_price=100.0, exit_price=110.0, leverage=1.0,
        opened_at_ms=0, closed_at_ms=10, realized_pnl=10.0, realized_pnl_pct=0.1,
    )
    store.record_close(trade)
    assert store.load_ledger()[0].id == "same"
    assert store.load_open() == []
    assert store.learning_feedback_path.exists()


def test_store_record_close_result_preserves_partial_open_remainder(tmp_path):
    store = PositionsStore(root=tmp_path)
    position = _long(qty=2.0, entry=100.0, id_="partial")
    position.dry_run = False
    position.open_client_order_id = bot_client_order_id(position.id, "open")
    position.exchange_status = "FILLED"
    store.record_open(position)
    trade = ClosedTrade(
        id="partial", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=0.75, entry_price=100.0, exit_price=110.0, leverage=1.0,
        opened_at_ms=0, closed_at_ms=10, realized_pnl=7.5, realized_pnl_pct=0.075,
        exchange_status="PARTIALLY_FILLED",
    )

    store.record_close_result(position, trade)

    ledger = store.load_ledger()
    assert len(ledger) == 1
    assert ledger[0].qty == pytest.approx(0.75)
    opens = store.load_open()
    assert len(opens) == 1
    assert opens[0].id == "partial"
    assert opens[0].qty == pytest.approx(1.25)
    assert opens[0].notional == pytest.approx(125.0)
    assert bot_ownership_rejection_reason(opens[0]) is None


def test_store_ignores_malformed_json(tmp_path):
    store = PositionsStore(root=tmp_path)
    store.open_path.parent.mkdir(parents=True, exist_ok=True)
    store.open_path.write_text("{", encoding="utf-8")
    assert store.load_open() == []
    store.open_path.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    assert store.load_open() == []


def test_store_ignores_incomplete_open_entries(tmp_path):
    store = PositionsStore(root=tmp_path)
    store.open_path.parent.mkdir(parents=True, exist_ok=True)
    store.open_path.write_text(
        json.dumps([{"id": "x"}, {"symbol": "BTCUSDC"}]), encoding="utf-8"
    )
    assert store.load_open() == []


def test_store_ignores_incomplete_closed_entries(tmp_path):
    store = PositionsStore(root=tmp_path)
    store.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    store.ledger_path.write_text(
        json.dumps([{"id": "bad"}, "not-a-dict"]), encoding="utf-8"
    )
    assert store.load_ledger() == []


def test_load_open_filters_dicts_only(tmp_path):
    store = PositionsStore(root=tmp_path)
    store.open_path.parent.mkdir(parents=True, exist_ok=True)
    store.open_path.write_text(json.dumps(["not-a-dict", 42]), encoding="utf-8")
    assert store.load_open() == []


def test_open_integrity_errors_do_not_silently_treat_corruption_as_empty(tmp_path):
    store = PositionsStore(root=tmp_path)
    store.open_path.parent.mkdir(parents=True, exist_ok=True)
    store.open_path.write_text("{invalid", encoding="utf-8")

    assert store.load_open() == []
    assert store.open_integrity_errors()[0].startswith("open_positions_json_invalid:")


def test_new_position_id_shape():
    a, b = new_position_id(), new_position_id()
    assert len(a) == 12
    assert a != b


def test_now_ms_with_injected_clock():
    assert now_ms(lambda: 1.5) == 1500


def test_compute_stats_empty_ledger(tmp_path):
    store = PositionsStore(root=tmp_path)
    stats = compute_stats(store, mark_price=None)
    assert stats.closed_trades == 0
    assert stats.realized_pnl == 0.0
    assert stats.unrealized_pnl == 0.0
    assert stats.win_rate == 0.0
    assert stats.open_positions == 0


def test_compute_stats_with_ledger_and_open(tmp_path):
    store = PositionsStore(root=tmp_path)
    # winning + losing closed trades
    store.record_close(ClosedTrade(
        id="w", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=1.0, entry_price=100.0, exit_price=110.0, leverage=1.0,
        opened_at_ms=0, closed_at_ms=1, realized_pnl=10.0, realized_pnl_pct=0.1,
        fees=0.5,
    ))
    store.record_close(ClosedTrade(
        id="l", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=1.0, entry_price=100.0, exit_price=95.0, leverage=1.0,
        opened_at_ms=0, closed_at_ms=1, realized_pnl=-5.0, realized_pnl_pct=-0.05,
        fees=0.25,
    ))
    store.record_open(_long(qty=1.0, entry=100.0, id_="open"))
    stats = compute_stats(store, mark_price=120.0, starting_reference_cash=1000.0)
    assert stats.closed_trades == 2
    assert stats.wins == 1
    assert stats.losses == 1
    assert stats.realized_pnl == pytest.approx(5.0)
    assert stats.realized_pnl_pct == pytest.approx(0.005)
    assert stats.win_rate == pytest.approx(0.5)
    assert stats.total_fees == pytest.approx(0.75)
    assert stats.largest_win == pytest.approx(10.0)
    assert stats.largest_loss == pytest.approx(-5.0)
    assert stats.open_positions == 1
    assert stats.unrealized_pnl == pytest.approx(20.0)
    assert stats.unrealized_pnl_pct == pytest.approx(0.2)


def test_compute_stats_zero_starting_cash(tmp_path):
    store = PositionsStore(root=tmp_path)
    store.record_close(ClosedTrade(
        id="a", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=1.0, entry_price=100.0, exit_price=110.0, leverage=1.0,
        opened_at_ms=0, closed_at_ms=1, realized_pnl=10.0, realized_pnl_pct=0.1,
    ))
    stats = compute_stats(store, mark_price=None, starting_reference_cash=0.0)
    assert stats.realized_pnl_pct == 0.0


def test_compute_stats_open_zero_entry_notional(tmp_path):
    """Entry notional could be zero if a corrupt record slipped past validation."""

    store = PositionsStore(root=tmp_path)
    store.record_open(OpenPosition(
        id="zero", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=0.0, entry_price=0.0, leverage=1.0, opened_at_ms=0, notional=0.0,
    ))
    stats = compute_stats(store, mark_price=100.0)
    assert stats.unrealized_pnl_pct == 0.0


def test_learning_feedback_flags_recurring_losses(tmp_path):
    store = PositionsStore(root=tmp_path)
    for idx, pnl in enumerate((-3.0, -2.0, 4.0), start=1):
        store.record_close(ClosedTrade(
            id=f"t{idx}", symbol="ETHUSDC", market_type="futures", side="SHORT",
            qty=1.0, entry_price=100.0, exit_price=101.0, leverage=2.0,
            opened_at_ms=idx, closed_at_ms=idx, realized_pnl=pnl,
            realized_pnl_pct=pnl / 100.0, reason="auto-stop-loss",
        ))

    report = load_learning_feedback(store)
    lines = render_learning_feedback(report)

    assert report.closed_trades == 3
    assert report.max_consecutive_losses == 2
    assert report.recurring_loss_reasons["auto-stop-loss"] == 2
    assert report.promotion_safe is False
    assert any("trigger_cooldown" in item for item in report.recommendations)
    assert any("Learning feedback" in line for line in lines)


def test_learning_feedback_empty_report_is_safe_and_bounded():
    report = build_learning_feedback([], generated_at_ms=123)

    assert report.generated_at_ms == 123
    assert report.closed_trades == 0
    assert report.promotion_safe is False
    assert report.recommendations == ("collect_more_closed_trade_outcomes_before_self_improvement",)


def test_learning_feedback_requires_a_single_quote_for_promotion(tmp_path):
    store = PositionsStore(tmp_path)
    usdc = ClosedTrade(
        id="winner",
        symbol="BTCUSDC",
        market_type="spot",
        side="LONG",
        qty=1,
        entry_price=100,
        exit_price=120,
        leverage=1,
        opened_at_ms=1,
        closed_at_ms=2,
        realized_pnl=20,
        realized_pnl_pct=0.2,
    )
    store.record_close(usdc)
    single = load_learning_feedback(store)
    assert single.quote_asset == "USDC"
    assert single.net_realized_pnl == 20
    assert single.promotion_safe is True
    assert any("net_pnl=+20.00 USDC" in row for row in render_learning_feedback(single))
    legacy_sidecar = single.asdict()
    del legacy_sidecar["quote_asset"]
    store.learning_feedback_path.write_text(
        json.dumps(legacy_sidecar), encoding="utf-8"
    )
    first_ledger = store.ledger_path.read_bytes()
    rebuilt = load_learning_feedback(store)
    assert rebuilt.quote_asset == "USDC"
    assert rebuilt.promotion_safe is True
    assert store.ledger_path.read_bytes() == first_ledger
    invalid_sidecar = rebuilt.asdict()
    invalid_sidecar["generated_at_ms"] = float("inf")
    store.learning_feedback_path.write_text(
        json.dumps(invalid_sidecar), encoding="utf-8"
    )
    assert load_learning_feedback_file(store.learning_feedback_path) is None
    assert load_learning_feedback(store).promotion_safe is True
    assert store.ledger_path.read_bytes() == first_ledger

    usdt = replace(usdc, id="loss", symbol="ETHUSDT", realized_pnl=-5)
    store.record_close(usdt)
    mixed = load_learning_feedback(store)
    assert (mixed.closed_trades, mixed.wins, mixed.losses) == (2, 1, 1)
    assert mixed.promotion_safe is False
    assert mixed.quote_asset == ""
    assert "unqualified_quote_basis" in mixed.notes
    assert any("net_pnl=unavailable" in row for row in render_learning_feedback(mixed))

    huge = replace(usdc, realized_pnl=1e308)
    overflow = build_learning_feedback([huge, replace(huge, id="second")])
    assert overflow.closed_trades == 2
    assert overflow.promotion_safe is False
    assert overflow.net_realized_pnl == 0
    assert any(
        "net_pnl=unavailable" in row for row in render_learning_feedback(overflow)
    )


def test_legacy_or_nonboolean_learning_feedback_cannot_authorize_promotion(tmp_path):
    source = tmp_path / "feedback.json"
    payload = {
        "closed_trades": 1,
        "wins": 1,
        "net_realized_pnl": 5,
        "promotion_safe": True,
    }
    source.write_text(json.dumps(payload), encoding="utf-8")
    old = source.read_bytes()
    legacy = load_learning_feedback_file(source)
    assert legacy is not None
    assert legacy.quote_asset is None
    assert legacy.net_realized_pnl == 5
    assert legacy.promotion_safe is False
    assert source.read_bytes() == old

    payload.update(quote_asset="USDC", promotion_safe="false")
    source.write_text(json.dumps(payload), encoding="utf-8")
    rejected = load_learning_feedback_file(source)
    assert rejected is not None
    assert rejected.quote_asset == "USDC"
    assert rejected.promotion_safe is False

    payload.update(net_realized_pnl="inf", promotion_safe=True)
    source.write_text(json.dumps(payload), encoding="utf-8")
    assert load_learning_feedback_file(source) is None
    payload["net_realized_pnl"] = True
    source.write_text(json.dumps(payload), encoding="utf-8")
    assert load_learning_feedback_file(source) is None


def test_learning_feedback_rebuilds_an_old_positive_sidecar_after_a_close(tmp_path):
    store = PositionsStore(tmp_path)
    winner = ClosedTrade(
        id="winner",
        symbol="BTCUSDC",
        market_type="spot",
        side="LONG",
        qty=1,
        entry_price=100,
        exit_price=110,
        leverage=1,
        opened_at_ms=1,
        closed_at_ms=2,
        realized_pnl=10,
        realized_pnl_pct=0.1,
    )
    store.record_close(winner)
    previous = load_learning_feedback(store)
    assert previous.promotion_safe is True
    assert previous.source_ledger_sha256
    stale = store.learning_feedback_path.read_bytes()

    loss = replace(
        winner,
        id="loss",
        opened_at_ms=3,
        closed_at_ms=4,
        exit_price=80,
        realized_pnl=-20,
        realized_pnl_pct=-0.2,
    )
    store.record_close(loss)
    store.learning_feedback_path.write_bytes(stale)
    latest_ledger = store.ledger_path.read_bytes()
    latest_journal = store.opening_intents.path.read_bytes()
    report = load_learning_feedback(store)

    assert report.closed_trades == 2 and report.net_realized_pnl == -10
    assert report.promotion_safe is False
    assert report.source_ledger_sha256 != previous.source_ledger_sha256
    assert load_learning_feedback_file(store.learning_feedback_path) == report
    assert store.ledger_path.read_bytes() == latest_ledger
    assert store.opening_intents.path.read_bytes() == latest_journal


def test_learning_feedback_rederives_cash_attached_to_the_correct_ledger_digest(
    tmp_path,
):
    store = PositionsStore(tmp_path)
    store.record_close(_closed_with_pnl(-10))
    valid = load_learning_feedback(store)
    assert valid.source_ledger_sha256
    assert valid.net_realized_pnl == -10
    ledger = store.ledger_path.read_bytes()
    journal = store.opening_intents.path.read_bytes()
    edited = valid.asdict()
    edited.update(
        net_realized_pnl=500,
        worst_trade_pnl=500,
        max_consecutive_losses=0,
        promotion_safe=True,
        wins=1,
        losses=0,
        win_rate=1.0,
    )
    store.learning_feedback_path.write_text(json.dumps(edited), encoding="utf-8")

    verified = load_learning_feedback(store)

    assert verified.net_realized_pnl == -10
    assert verified.promotion_safe is False
    assert verified.source_ledger_sha256 == valid.source_ledger_sha256
    assert load_learning_feedback_file(store.learning_feedback_path) == verified
    assert store.ledger_path.read_bytes() == ledger
    assert store.opening_intents.path.read_bytes() == journal


def test_learning_feedback_keeps_a_verified_saved_lookback(tmp_path, monkeypatch):
    from simple_ai_trading import positions

    store = PositionsStore(tmp_path)
    store.record_close(_closed_with_pnl(-10))
    saved = write_learning_feedback(store, lookback_trades=50, generated_at_ms=123)

    def unexpected_write(*_args):
        raise AssertionError("verified feedback should be reused")

    monkeypatch.setattr(positions, "_persist_learning_feedback", unexpected_write)
    assert load_learning_feedback(store) == saved


@pytest.mark.parametrize(
    "extra",
    [b'"net_realized_pnl": 22', b'"win_rate": 1e309'],
    ids=["duplicate-cash-key", "unrepresentable-win-rate"],
)
def test_archived_learning_feedback_rejects_ambiguous_values(tmp_path, extra):
    archive = tmp_path / "feedback.json"
    original = (
        b'{"closed_trades":1,"wins":1,"quote_asset":"USDC",'
        b'"net_realized_pnl":-5,"promotion_safe":true,' + extra + b"}"
    )
    archive.write_bytes(original)

    assert load_learning_feedback_file(archive) is None
    assert archive.read_bytes() == original


@pytest.mark.parametrize("valid_sidecar", [False, True])
@pytest.mark.parametrize("action", ["load", "positions", "write"])
def test_learning_preserves_saved_evidence_when_its_ledger_is_missing(
    tmp_path, valid_sidecar, action
):
    archived = PositionsStore(tmp_path / "archived")
    archived.record_close(_closed_with_pnl(5))
    store = PositionsStore(tmp_path / "selected")
    store.root.mkdir()
    original = (
        archived.learning_feedback_path.read_bytes()
        if valid_sidecar
        else b'{"closed_trades":'
    )
    store.learning_feedback_path.write_bytes(original)

    with pytest.raises(
        ValueError, match="closed ledger unavailable for learning feedback"
    ):
        if action == "positions":
            store.load_snapshot_with_learning()
        elif action == "write":
            write_learning_feedback(store)
        else:
            load_learning_feedback(store)

    assert store.learning_feedback_path.read_bytes() == original
    assert not store.ledger_path.exists()
    assert not store.opening_intents.path.exists()


@pytest.mark.parametrize(
    "original",
    [b"{}", b'{"closed_trades":0,"net_realized_pnl":55}'],
    ids=["incomplete-object", "inconsistent-empty-report"],
)
def test_learning_does_not_replace_an_unverified_empty_sidecar(tmp_path, original):
    store = PositionsStore(tmp_path)
    store.learning_feedback_path.write_bytes(original)

    with pytest.raises(
        ValueError, match="closed ledger unavailable for learning feedback"
    ):
        load_learning_feedback(store)

    assert store.learning_feedback_path.read_bytes() == original


def test_learning_upgrades_complete_legacy_empty_feedback(tmp_path):
    store = PositionsStore(tmp_path)
    legacy = build_learning_feedback([], generated_at_ms=17).asdict()
    assert "source_ledger_sha256" not in legacy
    legacy.pop("quote_asset")
    store.learning_feedback_path.write_text(json.dumps(legacy), encoding="utf-8")

    report = load_learning_feedback(store)

    assert report.closed_trades == 0
    assert report.source_ledger_sha256
    assert not store.ledger_path.exists()


def test_learning_preserves_empty_feedback_bound_to_a_lost_ledger(tmp_path):
    store = PositionsStore(tmp_path)
    store.ledger_path.write_bytes(b"[]")
    report = write_learning_feedback(store)
    assert report.closed_trades == 0
    original = store.learning_feedback_path.read_bytes()
    store.ledger_path.rename(tmp_path / "archived-ledger.json")

    with pytest.raises(
        ValueError, match="closed ledger unavailable for learning feedback"
    ):
        write_learning_feedback(store)

    assert store.learning_feedback_path.read_bytes() == original


def test_learning_reuses_empty_feedback_before_the_first_close(tmp_path):
    store = PositionsStore(tmp_path)
    empty = load_learning_feedback(store)

    assert empty.closed_trades == 0
    assert load_learning_feedback(store) == empty
    assert not store.ledger_path.exists()


def test_render_positions_table_empty_and_populated():
    assert render_positions_table([], mark_price=None) == []
    rows = render_positions_table([_long(id_="p1"), _short(id_="p2")], mark_price=110.0)
    assert any("p1" in row for row in rows)
    assert any("p2" in row for row in rows)
    assert any("paper" in row for row in rows)
    # mark_price None branch
    rows_none = render_positions_table([_long(id_="p3")], mark_price=None)
    assert any("p3" in row for row in rows_none)


def test_render_stats_lines_format():
    stats = LedgerStats(
        closed_trades=2, wins=1, losses=1, realized_pnl=5.0, realized_pnl_pct=0.005,
        win_rate=0.5, total_fees=0.25, largest_win=10.0, largest_loss=-5.0,
        open_positions=1, unrealized_pnl=20.0, unrealized_pnl_pct=0.2,
        starting_reference_cash=1000.0,
    )
    lines = render_stats_lines(stats)
    assert any("Closed trades" in line for line in lines)
    assert any("Realized P&L" in line for line in lines)
    payload = stats.asdict()
    assert payload["closed_trades"] == 2


def test_operator_stats_use_each_recorded_quote_and_preserve_unqualified_counts():
    usdc = ClosedTrade(
        id="usdc",
        symbol="BTCUSDC",
        market_type="spot",
        side="LONG",
        qty=1,
        entry_price=100,
        exit_price=120,
        leverage=1,
        opened_at_ms=1,
        closed_at_ms=2,
        realized_pnl=20,
        realized_pnl_pct=0.2,
        fees=1,
    )
    usdt = replace(usdc, id="usdt", symbol="ETHUSDT", realized_pnl=-20, fees=2)
    unknown = replace(usdc, id="unknown", symbol="SOLBUSD", realized_pnl=90, fees=3)
    single = render_operator_stats(([], [usdt]))
    assert "Realized P&L   : -20.00 USDT  (-2.00%)" in single
    assert "Total fees     : 2.00 USDT" in single

    unrelated = replace(_long(), symbol="SOLBUSD")
    mixed = render_operator_stats(([unrelated], [usdc, usdt, unknown]))
    assert "USDC statistics" in mixed and "USDT statistics" in mixed
    assert [row for row in mixed if row.startswith("Realized P&L")] == [
        "Realized P&L   : +20.00 USDC  (+2.00%)",
        "Realized P&L   : -20.00 USDT  (-2.00%)",
    ]
    assert mixed[-4:] == [
        "Unqualified quote asset",
        "Closed trades  : 1",
        "Open positions : 1",
        "Monetary totals unavailable",
    ]

    empty = render_operator_stats(([], []))
    assert "Closed trades  : 0  (wins 0, losses 0)" in empty
    assert "Realized P&L   : +0.00 USDC  (+0.00%)" in empty


def test_position_integrity_diagnostic_bounds_untrusted_values_and_field_names(
    tmp_path, capsys
):
    from simple_ai_trading import entrypoint

    store = PositionsStore(tmp_path)
    row = asdict(_long())
    row["market_type"] = "private-market-content-" * 300
    row["side"] = "private-side-content"
    row["private-key-content\\n"] = "unused"
    row["manual_override"] = False
    original = json.dumps([row]).encode("utf-8")
    store.open_path.write_bytes(original)

    result = entrypoint.main(["autonomous", "stop", "--data-dir", str(store.root)])

    assert result == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "private-" not in output.err
    assert "invalid_market_type" in output.err and "invalid_side" in output.err
    assert "unknown_fields=manual_override" in output.err
    assert len(output.err) < 1000
    assert store.open_path.read_bytes() == original


@pytest.mark.parametrize("opening_id", ["forged-paper-open", ""])
def test_paper_close_requires_the_original_opening_intent(tmp_path, opening_id):
    from simple_ai_trading.binance_owned_execution import close_trade_template

    store = PositionsStore(tmp_path)
    position = replace(
        _long(id_="paper-position"), paper_open_intent_id="original-paper-open"
    )
    store.record_open(position)
    original_open = store.open_path.read_bytes()
    trade = replace(
        close_trade_template(position, 111.0, "offline close"),
        paper_open_intent_id=opening_id,
        paper_close_intent_id="paper-close-source",
    )

    with pytest.raises(ValueError, match="paper close opening intent differs"):
        store.record_close_result(position, trade)
    if not opening_id:
        with pytest.raises(ValueError, match="paper close intent is invalid"):
            store.record_close(trade)

    assert store.open_path.read_bytes() == original_open
    assert not store.ledger_path.exists()


def test_paper_close_intent_cannot_be_applied_to_two_lots(tmp_path):
    from simple_ai_trading.binance_owned_execution import close_trade_template

    store = PositionsStore(tmp_path)
    first = replace(_long(id_="paper-first"), paper_open_intent_id="paper-open-first")
    second = replace(
        _long(id_="paper-second"), paper_open_intent_id="paper-open-second"
    )
    store.record_open(first)
    store.record_open(second)
    trade = replace(
        close_trade_template(first, 111.0, "offline close"),
        paper_open_intent_id=first.paper_open_intent_id,
        paper_close_intent_id="paper-close-source",
    )
    store.record_close_result(first, trade)
    original = (store.open_path.read_bytes(), store.ledger_path.read_bytes())
    reused = replace(
        close_trade_template(second, 111.0, "offline close"),
        paper_open_intent_id=second.paper_open_intent_id,
        paper_close_intent_id=trade.paper_close_intent_id,
    )

    with pytest.raises(ValueError, match="paper close intent is already recorded"):
        store.record_close_result(second, reused)

    assert (store.open_path.read_bytes(), store.ledger_path.read_bytes()) == original
    assert store.load_snapshot(strict=True) == ([second], [trade])
