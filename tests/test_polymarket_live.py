from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
import sqlite3
from threading import Barrier, Event, Thread
import time
from typing import Callable, Sequence

import pytest

import simple_ai_trading.polymarket_live as polymarket_live_module
from simple_ai_trading.polymarket_live import (
    PolymarketCancelResult,
    PolymarketCloseQuote,
    PolymarketConditionAccounting,
    PolymarketFundingPreflight,
    PolymarketLedgerRiskEvidence,
    PolymarketLedgerRevision,
    PolymarketLiveBlocked,
    PolymarketLiveCoordinator,
    PolymarketLiveError,
    PolymarketLiveOrderIntent,
    PolymarketLiveOrderLedger,
    PolymarketLiveRiskLimits,
    PolymarketLiveUnknownState,
    PolymarketOpeningApproval,
    PolymarketOwnedInventory,
    PolymarketOwnedLot,
    PolymarketPreparedOrder,
    PolymarketReconciliation,
    PolymarketRealizedPnlEvent,
    PolymarketRemoteFill,
    PolymarketRemoteOrder,
    PolymarketRemotePosition,
    PolymarketSubmission,
    PolymarketVenuePreflight,
    PolymarketVenueRejected,
    PolymarketVenueTemporarilyUnavailable,
    PolymarketWalletCapitalShortfall,
)
from simple_ai_trading.polymarket_live_runtime import (
    PolymarketLiveRuntimeGuard,
    PolymarketUserStreamConsumer,
)
from simple_ai_trading.polymarket_live_risk import (
    PolymarketLiveRiskService,
    polymarket_live_risk_profile,
)
from simple_ai_trading.polymarket_live_stop import stop_owned_polymarket_exposure
from simple_ai_trading.polymarket_stop_budget import stop_budget_scope
from simple_ai_trading.polymarket_live_v2 import PolymarketLiveCredentials
from simple_ai_trading.polymarket_runtime_control import (
    PolymarketRuntimeControl,
    PolymarketRuntimeLeaseInterlock,
)
from simple_ai_trading.polymarket_round21_policy import round21_risk_profile
from simple_ai_trading.polymarket_order_dispatch import (
    PolymarketOrderNotSent,
    current_order_dispatch,
)


NOW_MS = int(time.time() * 1_000)
MARKET_ID = "0x" + "1" * 64
TOKEN_ID = "1" * 40
WALLET = "0x" + "a" * 40
RISK_LIMITS = PolymarketLiveRiskLimits(
    maximum_order_quote=Decimal("10"),
    maximum_token_quantity=Decimal("20"),
    maximum_total_at_risk_quote=Decimal("10"),
    maximum_active_markets=1,
    maximum_intent_age_ms=30_000,
)


@pytest.fixture(autouse=True)
def _refresh_test_wall_clock() -> None:
    global NOW_MS
    NOW_MS = int(time.time() * 1_000)


@pytest.mark.parametrize("profile_name", ["conservative", "regular", "aggressive"])
def test_live_and_round21_risk_profiles_cannot_drift(profile_name: str) -> None:
    live = polymarket_live_risk_profile(profile_name)
    research = round21_risk_profile(profile_name)

    assert live.maximum_event_loss_capital_fraction == (
        research.maximum_event_loss_capital_fraction
    )
    assert live.maximum_daily_loss_capital_fraction == (
        research.maximum_daily_loss_capital_fraction
    )
    assert live.maximum_drawdown_capital_fraction == (
        research.maximum_drawdown_capital_fraction
    )
    assert live.loss_cluster_cooldown_minutes == (
        research.loss_cluster_cooldown_minutes
    )


def _order_id(seed: int) -> str:
    return "0x" + f"{seed:064x}"


def _intent(
    seed: int = 1,
    *,
    quantity: str = "1",
    side: str = "BUY",
    closing_only: bool = False,
) -> PolymarketLiveOrderIntent:
    return PolymarketLiveOrderIntent(
        intent_id=f"intent-{seed:04d}",
        bot_id="polymarket-live-bot",
        market_id=MARKET_ID,
        token_id=TOKEN_ID,
        symbol="BTC",
        outcome="Up",
        side=side,
        order_type="FAK",
        limit_price=Decimal("0.51"),
        quantity=Decimal(quantity),
        fee_reserve_quote=Decimal("0.10"),
        created_at_ms=NOW_MS,
        expires_at_ms=NOW_MS + 120_000,
        parent_intent_id="intent-0001" if closing_only else "",
        closing_only=closing_only,
    )


def _remote_order(
    intent: PolymarketLiveOrderIntent,
    order_id: str,
    *,
    matched: str = "0",
) -> PolymarketRemoteOrder:
    return PolymarketRemoteOrder(
        order_id=order_id,
        market_id=intent.market_id,
        token_id=intent.token_id,
        maker_address=WALLET,
        side=intent.side,
        order_type=intent.order_type,
        price=intent.limit_price,
        status="LIVE",
        original_quantity=intent.quantity,
        matched_quantity=Decimal(matched),
    )


def _fill(
    intent: PolymarketLiveOrderIntent,
    order_id: str,
    *,
    seed: int = 1,
    quantity: str = "1",
    price: str = "0.51",
    status: str = "CONFIRMED",
) -> PolymarketRemoteFill:
    return PolymarketRemoteFill(
        trade_id=f"trade-{seed:04d}",
        order_id=order_id,
        market_id=intent.market_id,
        token_id=intent.token_id,
        side=intent.side,
        quantity=Decimal(quantity),
        price=Decimal(price),
        status=status,
        observed_at_ms=NOW_MS + seed,
        role="TAKER",
        reported_fee_rate_bps=0,
        fee_rate=Decimal("0"),
        fee_exponent=1,
        fee_quote=Decimal("0"),
        fee_schedule_sha256="a" * 64,
        transaction_hash="0x" + "d" * 64,
    )


class FakeVenue:
    def __init__(self) -> None:
        self.wallet_address = WALLET
        self.open: tuple[PolymarketRemoteOrder, ...] = ()
        self.remote_positions: tuple[PolymarketRemotePosition, ...] = ()
        self.fills: tuple[PolymarketRemoteFill, ...] = ()
        self.exact_orders: tuple[PolymarketRemoteOrder, ...] = ()
        self.exact_order_calls: list[tuple[str, ...]] = []
        self.geoblocked = False
        self.closed_only = False
        self.protocol_version = 2
        self.clock_skew_ms = 0
        self.submit_calls = 0
        self.cancel_calls: list[tuple[str, ...]] = []
        self.submit_error: Exception | None = None
        self.submission_factory: (
            Callable[[PolymarketPreparedOrder], PolymarketSubmission] | None
        ) = None
        self.before_submit: Callable[[PolymarketPreparedOrder], None] | None = None
        self.before_open_orders: Callable[[], None] | None = None
        self.before_cancel: Callable[[tuple[str, ...]], None] | None = None
        self.cancel_result: PolymarketCancelResult | None = None
        self.cancel_error: Exception | None = None
        self.funding_balance = Decimal("100")
        self.funding_allowance = Decimal("100")
        self.close_quotes: list[PolymarketCloseQuote] = []
        self.close_quote_calls: list[tuple[str, str, Decimal, int]] = []

    def preflight(self) -> PolymarketVenuePreflight:
        return PolymarketVenuePreflight(
            protocol_version=self.protocol_version,
            server_time_ms=NOW_MS,
            observed_at_ms=NOW_MS + self.clock_skew_ms,
            geoblocked=self.geoblocked,
            country="US",
            region="NY",
            closed_only=self.closed_only,
            wallet_address=WALLET,
            open_orders=self.open,
            positions=self.remote_positions,
        )

    def prepare_order(
        self,
        intent: PolymarketLiveOrderIntent,
        *,
        tick_size: Decimal,
        neg_risk: bool,
    ) -> PolymarketPreparedOrder:
        del tick_size, neg_risk
        suffix = intent.intent_id.rsplit("-", 1)[-1]
        order_id = (
            _order_id(int(suffix))
            if suffix.isdigit()
            else "0x" + hashlib.sha256(intent.intent_id.encode("ascii")).hexdigest()
        )
        return PolymarketPreparedOrder(
            intent=intent,
            expected_order_id=order_id,
            metadata=intent.metadata,
            opaque_signed_order={
                "signature": "signed-order-must-never-enter-the-ledger",
            },
        )

    def submit_order(self, prepared: PolymarketPreparedOrder) -> PolymarketSubmission:
        self.submit_calls += 1
        if self.before_submit is not None:
            self.before_submit(prepared)
        if self.submit_error is not None:
            raise self.submit_error
        if self.submission_factory is not None:
            return self.submission_factory(prepared)
        return PolymarketSubmission(
            accepted=True,
            order_id=prepared.expected_order_id,
            status="live",
        )

    def open_orders(self) -> tuple[PolymarketRemoteOrder, ...]:
        if self.before_open_orders is not None:
            self.before_open_orders()
        return self.open

    def fills_for_orders(
        self,
        order_ids: Sequence[str],
        *,
        market_ids: Sequence[str],
    ) -> tuple[PolymarketRemoteFill, ...]:
        del market_ids
        requested = set(order_ids)
        return tuple(fill for fill in self.fills if fill.order_id in requested)

    def orders_by_id(
        self,
        order_ids: Sequence[str],
    ) -> tuple[PolymarketRemoteOrder, ...]:
        requested = tuple(order_ids)
        self.exact_order_calls.append(requested)
        requested_set = set(requested)
        return tuple(
            order for order in self.exact_orders if order.order_id in requested_set
        )

    def close_quote(
        self,
        *,
        market_id: str,
        token_id: str,
        quantity: Decimal,
        maximum_book_age_ms: int,
    ) -> PolymarketCloseQuote:
        self.close_quote_calls.append(
            (market_id, token_id, quantity, maximum_book_age_ms)
        )
        if self.close_quotes:
            return self.close_quotes.pop(0)
        return PolymarketCloseQuote(
            market_id=market_id,
            token_id=token_id,
            quantity=quantity,
            limit_price=Decimal("0.49"),
            average_price=Decimal("0.49"),
            fee_quote=Decimal("0"),
            net_quote=Decimal("0.49") * quantity,
            fee_rate=Decimal("0"),
            fee_exponent=1,
            tick_size=Decimal("0.01"),
            minimum_order_size=Decimal("0.1"),
            neg_risk=False,
            source_time_ms=int(time.time() * 1_000),
            observed_at_ms=int(time.time() * 1_000),
            book_payload_sha256="a" * 64,
        )

    def positions(self) -> tuple[PolymarketRemotePosition, ...]:
        return self.remote_positions

    def collateral_balance(self) -> Decimal:
        return self.funding_balance

    def funding(
        self,
        intent: PolymarketLiveOrderIntent,
        *,
        neg_risk: bool,
    ) -> PolymarketFundingPreflight:
        del neg_risk
        return PolymarketFundingPreflight(
            asset_type="COLLATERAL" if intent.side == "BUY" else "CONDITIONAL",
            token_id="" if intent.side == "BUY" else intent.token_id,
            available_balance=self.funding_balance,
            available_allowance=self.funding_allowance,
        )

    def cancel_orders(self, order_ids: Sequence[str]) -> PolymarketCancelResult:
        requested = tuple(order_ids)
        self.cancel_calls.append(requested)
        if self.before_cancel is not None:
            self.before_cancel(requested)
        if self.cancel_error is not None:
            raise self.cancel_error
        return self.cancel_result or PolymarketCancelResult(requested, ())


def _seed_live_order(
    ledger: PolymarketLiveOrderLedger,
    venue: FakeVenue,
    intent: PolymarketLiveOrderIntent,
) -> PolymarketPreparedOrder:
    prepared = venue.prepare_order(intent, tick_size=Decimal("0.01"), neg_risk=False)
    ledger.reserve(prepared, observed_at_ms=NOW_MS)
    ledger.transition(
        intent.intent_id,
        expected_states=("prepared",),
        state="live",
        observed_at_ms=NOW_MS + 1,
        remote_status="LIVE",
    )
    return prepared


@pytest.mark.parametrize("order_type", ["GTC", "IOC", ""])
def test_live_intent_rejects_unbounded_order_types(order_type: str) -> None:
    with pytest.raises(ValueError, match="FAK, FOK, or GTD"):
        replace(_intent(), order_type=order_type)


def test_live_credentials_never_render_secrets() -> None:
    credentials = PolymarketLiveCredentials(
        private_key="0x" + "1" * 64,
        api_key="api-key-secret",
        api_secret="api-secret-value",
        api_passphrase="passphrase-secret",
        funder_address=WALLET,
        signature_type=0,
    )

    rendered = repr(credentials)

    assert "api-key-secret" not in rendered
    assert "api-secret-value" not in rendered
    assert "passphrase-secret" not in rendered
    assert "0x" + "1" * 64 not in rendered


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"limit_price": Decimal("0.495")}, "venue tick"),
        ({"quantity": Decimal("4.9")}, "venue minimum"),
        ({"source_time_ms": 0}, "chronology"),
        ({"book_payload_sha256": "bad"}, "payload hash"),
    ],
)
def test_close_quote_value_object_rejects_invalid_evidence(
    changes: dict[str, object],
    message: str,
) -> None:
    values: dict[str, object] = {
        "market_id": MARKET_ID,
        "token_id": TOKEN_ID,
        "quantity": Decimal("5"),
        "limit_price": Decimal("0.49"),
        "average_price": Decimal("0.49"),
        "fee_quote": Decimal("0"),
        "net_quote": Decimal("2.45"),
        "fee_rate": Decimal("0"),
        "fee_exponent": 1,
        "tick_size": Decimal("0.01"),
        "minimum_order_size": Decimal("5"),
        "neg_risk": False,
        "source_time_ms": NOW_MS,
        "observed_at_ms": NOW_MS + 1,
        "book_payload_sha256": "a" * 64,
        **changes,
    }
    with pytest.raises(ValueError, match=message):
        PolymarketCloseQuote(**values)  # type: ignore[arg-type]


def test_owned_lot_cannot_reserve_more_than_it_owns() -> None:
    with pytest.raises(ValueError, match="exceeds lot"):
        PolymarketOwnedLot(
            parent_intent_id="intent-0001",
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            reserved_close_quantity=Decimal("1.1"),
            provisional=False,
        )


def test_condition_accounting_rebuilds_cumulative_realized_event_loss(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "condition-accounting.sqlite3")
    venue = FakeVenue()
    parent = replace(
        _intent(quantity="2"),
        limit_price=Decimal("0.50"),
        fee_reserve_quote=Decimal("0.02"),
    )
    parent_prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(
        replace(
            _fill(
                parent,
                parent_prepared.expected_order_id,
                quantity="2",
                price="0.50",
            ),
            reported_fee_rate_bps=100,
            fee_rate=Decimal("0.01"),
            fee_quote=Decimal("0.02"),
        )
    )
    ledger.transition(
        parent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 2,
        remote_status="MATCHED",
        matched_quantity=Decimal("2"),
    )
    close = replace(
        _intent(2, quantity="2", side="SELL", closing_only=True),
        limit_price=Decimal("0.40"),
        fee_reserve_quote=Decimal("0.01"),
    )
    close_prepared = _seed_live_order(ledger, venue, close)
    ledger.record_fill(
        replace(
            _fill(
                close,
                close_prepared.expected_order_id,
                seed=2,
                quantity="2",
                price="0.40",
            ),
            reported_fee_rate_bps=100,
            fee_rate=Decimal("0.01"),
            fee_quote=Decimal("0.01"),
        )
    )
    ledger.transition(
        close.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 3,
        remote_status="MATCHED",
        matched_quantity=Decimal("2"),
    )

    accounting = ledger.condition_accounting(MARKET_ID)

    assert isinstance(accounting, PolymarketConditionAccounting)
    assert accounting.gross_buy_cost_quote == Decimal("1.02")
    assert accounting.gross_sell_proceeds_quote == Decimal("0.79")
    assert accounting.net_cash_outflow_quote == Decimal("0.23")
    assert accounting.up_quantity == 0
    assert accounting.down_quantity == 0
    assert accounting.maximum_loss_quote == Decimal("0.23")
    realized = ledger.realized_pnl_events()
    assert len(realized) == 1
    assert realized[0].source == "sell_fill"
    assert realized[0].proceeds_quote == Decimal("0.79")
    assert realized[0].consumed_cost_basis_quote == Decimal("1.02")
    assert realized[0].pnl_quote == Decimal("-0.23")
    assert ledger.revision().sequence > 0

    service = PolymarketLiveRiskService(ledger, risk_capital_quote=Decimal("1000"))
    settlement_ms = realized[0].observed_at_ms
    with pytest.raises(
        PolymarketLiveBlocked, match="predates verified cash settlement"
    ):
        service.capture(MARKET_ID, observed_at_ms=settlement_ms - 1)
    capture = service.capture(MARKET_ID, observed_at_ms=settlement_ms)
    assert capture.state.daily_realized_pnl_quote == Decimal("-0.23")
    assert capture.state.ledger_revision == ledger.revision()
    assert capture.state.drawdown_capital_fraction == Decimal("0.00023")
    with localcontext() as context:
        context.prec = 3
        independent_reader = PolymarketLiveRiskService(
            ledger,
            risk_capital_quote=Decimal("1000"),
        )
        assert (
            independent_reader.capture(MARKET_ID, observed_at_ms=settlement_ms)
            == capture
        )
        assert replace(capture.state) == capture.state


@pytest.mark.parametrize("clock", [True, 1.5, "1", 0])
def test_live_risk_requires_an_exact_positive_observation_clock(tmp_path, clock):
    ledger = PolymarketLiveOrderLedger(tmp_path / "live-risk.sqlite3")
    service = PolymarketLiveRiskService(ledger, risk_capital_quote=Decimal("1000"))
    with pytest.raises(ValueError, match="observation time is invalid"):
        service.capture(MARKET_ID, observed_at_ms=clock)


def _capture_same_time_pnl(tmp_path, monkeypatch, cash_amounts):
    ledger = PolymarketLiveOrderLedger(tmp_path / "coincident-cash.sqlite3")
    events = tuple(
        PolymarketRealizedPnlEvent(
            event_id=f"synthetic-close-{index}",
            condition_id=f"0x{index + 2:064x}",
            source="sell_fill",
            observed_at_ms=NOW_MS,
            proceeds_quote=max(Decimal("0"), amount),
            consumed_cost_basis_quote=max(Decimal("0"), -amount),
            pnl_quote=amount,
        )
        for index, amount in enumerate(map(Decimal, cash_amounts))
    )
    evidence = PolymarketLedgerRiskEvidence(ledger.revision(), (), events)
    monkeypatch.setattr(ledger, "risk_evidence", lambda **_kwargs: evidence)
    return (
        PolymarketLiveRiskService(
            ledger,
            risk_capital_quote=Decimal("1000"),
        )
        .capture(MARKET_ID, observed_at_ms=NOW_MS)
        .state
    )


@pytest.mark.parametrize("cash_amounts", [("-50", "50"), ("50", "-50")])
def test_live_risk_same_timestamp_peak_is_independent_of_event_ids(
    tmp_path, monkeypatch, cash_amounts
):
    state = _capture_same_time_pnl(tmp_path, monkeypatch, cash_amounts)
    assert state.settled_equity_quote == Decimal("1000")
    assert state.settled_peak_equity_quote == Decimal("1050")
    assert state.drawdown_capital_fraction == Decimal("0.05")
    assert "drawdown_limit_reached" in state.entry_block_reasons


@pytest.mark.parametrize(
    "cash_amounts", [("-0.1", "0.05", "-0.1"), ("0.05", "-0.1", "-0.1")]
)
def test_live_risk_same_timestamp_cooldown_is_independent_of_condition_ids(
    tmp_path, monkeypatch, cash_amounts
):
    state = _capture_same_time_pnl(tmp_path, monkeypatch, cash_amounts)
    assert state.consecutive_losing_conditions == 2
    assert state.cooldown_active
    assert state.entry_block_reasons == ("loss_cluster_cooldown_active",)


def test_live_risk_reuses_settled_metrics_until_revision_or_policy_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    midnight_ms = 86_400_000
    before_midnight = midnight_ms - 100
    capital = Decimal("1000")
    ledger = PolymarketLiveOrderLedger(tmp_path / "settled-cache.sqlite3")

    def loss(
        index: int, amount: str, observed_at_ms: int
    ) -> PolymarketRealizedPnlEvent:
        return PolymarketRealizedPnlEvent(
            event_id=f"settled-{index}",
            condition_id=f"0x{index + 2:064x}",
            source="sell_fill",
            observed_at_ms=observed_at_ms,
            proceeds_quote=Decimal("0"),
            consumed_cost_basis_quote=Decimal(amount),
            pnl_quote=-Decimal(amount),
        )

    class CashEvents(tuple):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    events = CashEvents(
        [loss(0, "0.5", before_midnight), loss(1, "1", before_midnight)]
    )
    first_revision = PolymarketLedgerRevision(1, "a" * 64)
    evidence = PolymarketLedgerRiskEvidence(first_revision, (), events)
    revisions = []

    def verify_evidence(*, unchanged_since):
        revisions.append(unchanged_since)
        return None if unchanged_since == evidence.revision else evidence

    monkeypatch.setattr(ledger, "risk_evidence", verify_evidence)
    service = PolymarketLiveRiskService(ledger, risk_capital_quote=capital)
    first = service.capture(MARKET_ID, observed_at_ms=before_midnight).state
    assert (
        first.daily_realized_pnl_quote
        == first.lifetime_realized_pnl_quote
        == Decimal("-1.5")
    )
    assert first.consecutive_losing_conditions == 2 and first.cooldown_active
    scans_after_first = events.scans
    assert scans_after_first > 0

    next_day = service.capture(MARKET_ID, observed_at_ms=midnight_ms).state
    assert next_day.daily_realized_pnl_quote == 0
    assert next_day.lifetime_realized_pnl_quote == Decimal("-1.5")
    assert next_day.cooldown_active
    at_expiry = service.capture(MARKET_ID, observed_at_ms=first.cooldown_until_ms).state
    assert at_expiry.entry_allowed and not at_expiry.cooldown_active
    assert events.scans == scans_after_first
    assert revisions == [None, first_revision, first_revision]

    service.risk_capital_quote = Decimal("500")
    recapped = service.capture(MARKET_ID, observed_at_ms=first.cooldown_until_ms).state
    assert recapped.settled_equity_quote == Decimal("498.5")
    assert recapped.drawdown_capital_fraction == Decimal("0.003")
    assert events.scans > scans_after_first

    second_revision = PolymarketLedgerRevision(2, "b" * 64)
    evidence = PolymarketLedgerRiskEvidence(
        second_revision, (), (*events, loss(2, "5", first.cooldown_until_ms + 1))
    )
    with pytest.raises(
        PolymarketLiveBlocked, match="predates verified cash settlement"
    ):
        service.capture(MARKET_ID, observed_at_ms=first.cooldown_until_ms)
    with pytest.raises(
        PolymarketLiveBlocked, match="requires current portfolio approval"
    ):
        service.opening_approval(recapped)
    after_settlement = service.capture(
        MARKET_ID, observed_at_ms=first.cooldown_until_ms + 1
    ).state
    assert after_settlement.ledger_revision == second_revision
    assert after_settlement.daily_realized_pnl_quote == Decimal("-5")
    assert after_settlement.lifetime_realized_pnl_quote == Decimal("-6.5")
    assert after_settlement.cooldown_active
    assert "daily_loss_limit_reached" in after_settlement.entry_block_reasons
    assert revisions[-3:] == [first_revision, first_revision, None]


def test_live_risk_rebuilds_daily_drawdown_and_loss_cluster_cooldown(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live-risk.sqlite3")
    venue = FakeVenue()

    def seed_loss(*, condition_id: str, token_id: str, seed: int) -> None:
        parent = replace(
            _intent(seed),
            market_id=condition_id,
            token_id=token_id,
            limit_price=Decimal("0.50"),
            fee_reserve_quote=Decimal("0"),
        )
        prepared = _seed_live_order(ledger, venue, parent)
        ledger.record_fill(
            _fill(
                parent,
                prepared.expected_order_id,
                seed=seed,
                price="0.50",
            )
        )
        ledger.transition(
            parent.intent_id,
            expected_states=("live",),
            state="filled",
            observed_at_ms=NOW_MS + seed * 10,
            remote_status="MATCHED",
            matched_quantity=Decimal("1"),
        )
        close = replace(
            _intent(seed + 1, side="SELL", closing_only=True),
            market_id=condition_id,
            token_id=token_id,
            parent_intent_id=parent.intent_id,
            limit_price=Decimal("0.40"),
            fee_reserve_quote=Decimal("0"),
        )
        close_prepared = _seed_live_order(ledger, venue, close)
        ledger.record_fill(
            _fill(
                close,
                close_prepared.expected_order_id,
                seed=seed + 1,
                price="0.40",
            )
        )
        ledger.transition(
            close.intent_id,
            expected_states=("live",),
            state="filled",
            observed_at_ms=NOW_MS + (seed + 1) * 10,
            remote_status="MATCHED",
            matched_quantity=Decimal("1"),
        )

    seed_loss(
        condition_id="0x" + "2" * 64,
        token_id="2" * 40,
        seed=10,
    )
    seed_loss(
        condition_id="0x" + "3" * 64,
        token_id="3" * 40,
        seed=20,
    )
    observed_at_ms = NOW_MS + 1_000
    capture = PolymarketLiveRiskService(
        ledger,
        risk_capital_quote=Decimal("1000"),
        risk_profile="conservative",
    ).capture(
        "0x" + "4" * 64,
        observed_at_ms=observed_at_ms,
    )

    assert capture.state.daily_realized_pnl_quote == Decimal("-0.2")
    assert capture.state.lifetime_realized_pnl_quote == Decimal("-0.2")
    assert capture.state.drawdown_capital_fraction == Decimal("0.0002")
    assert capture.state.consecutive_losing_conditions == 2
    assert capture.state.cooldown_active is True
    assert capture.state.entry_allowed is False
    assert capture.state.entry_block_reasons == ("loss_cluster_cooldown_active",)
    assert capture.condition_accounting.confirmed_fill_count == 0

    breached = PolymarketLiveRiskService(
        ledger,
        risk_capital_quote=Decimal("10"),
        risk_profile="conservative",
    ).capture(
        "0x" + "4" * 64,
        observed_at_ms=observed_at_ms,
    )
    assert breached.state.maximum_current_condition_downside_quote == 0
    assert breached.state.entry_block_reasons == (
        "daily_loss_limit_reached",
        "drawdown_limit_reached",
        "loss_cluster_cooldown_active",
        "event_or_portfolio_risk_headroom_exhausted",
    )


def test_condition_accounting_blocks_provisional_fill_economics(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "condition-provisional.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    ledger.record_fill(
        _fill(
            intent,
            prepared.expected_order_id,
            status="MINED",
        )
    )
    ledger.transition(
        intent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 2,
        remote_status="MATCHED",
        matched_quantity=Decimal("1"),
    )

    with pytest.raises(PolymarketLiveBlocked, match="confirmed fee-verified"):
        ledger.condition_accounting(MARKET_ID)


def test_risk_ceiling_recognizes_a_loss_reducing_opposite_outcome_buy(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "paired-risk.sqlite3")
    venue = FakeVenue()
    up = replace(_intent(), fee_reserve_quote=Decimal("0"))
    prepared = _seed_live_order(ledger, venue, up)
    ledger.record_fill(_fill(up, prepared.expected_order_id))
    ledger.transition(
        up.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 2,
        remote_status="MATCHED",
        matched_quantity=Decimal("1"),
    )
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            redeemable=False,
        ),
    )
    limits = PolymarketLiveRiskLimits(
        maximum_order_quote=Decimal("0.55"),
        maximum_token_quantity=Decimal("2"),
        maximum_total_at_risk_quote=Decimal("0.55"),
        maximum_active_markets=1,
        maximum_intent_age_ms=30_000,
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=limits)
    down = replace(
        _intent(2),
        token_id="2" * 40,
        outcome="Down",
        fee_reserve_quote=Decimal("0"),
    )

    record = coordinator.submit(
        down,
        tick_size=Decimal("0.01"),
        neg_risk=False,
    )

    assert record.state == "live"
    assert venue.submit_calls == 1


def test_realized_event_loss_cannot_disappear_before_same_event_reentry(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "reentry-risk.sqlite3")
    venue = FakeVenue()
    parent = replace(_intent(), fee_reserve_quote=Decimal("0"))
    parent_prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(_fill(parent, parent_prepared.expected_order_id))
    ledger.transition(
        parent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 2,
        remote_status="MATCHED",
        matched_quantity=Decimal("1"),
    )
    close = replace(
        _intent(2, side="SELL", closing_only=True),
        limit_price=Decimal("0.40"),
        fee_reserve_quote=Decimal("0"),
    )
    close_prepared = _seed_live_order(ledger, venue, close)
    ledger.record_fill(
        _fill(
            close,
            close_prepared.expected_order_id,
            seed=2,
            price="0.40",
        )
    )
    ledger.transition(
        close.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 3,
        remote_status="MATCHED",
        matched_quantity=Decimal("1"),
    )
    limits = PolymarketLiveRiskLimits(
        maximum_order_quote=Decimal("0.55"),
        maximum_token_quantity=Decimal("2"),
        maximum_total_at_risk_quote=Decimal("0.60"),
        maximum_active_markets=1,
        maximum_intent_age_ms=30_000,
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=limits)

    with pytest.raises(PolymarketLiveBlocked, match="capital-at-risk ceiling"):
        coordinator.submit(
            replace(_intent(3), fee_reserve_quote=Decimal("0")),
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )

    assert ledger.condition_accounting(MARKET_ID).maximum_loss_quote == Decimal("0.11")
    assert venue.submit_calls == 0


def test_opening_admission_rechecks_pending_orders_created_during_signing(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    original_prepare = venue.prepare_order

    def prepare_with_interleaved_submission(intent, *, tick_size, neg_risk):
        prepared = original_prepare(intent, tick_size=tick_size, neg_risk=neg_risk)
        if intent.intent_id == _intent(1).intent_id:
            coordinator.submit(_intent(2), tick_size=tick_size, neg_risk=neg_risk)
        return prepared

    venue.prepare_order = prepare_with_interleaved_submission
    with pytest.raises(PolymarketLiveBlocked, match="unresolved"):
        coordinator.submit(_intent(1), tick_size=Decimal("0.01"), neg_risk=False)

    assert venue.submit_calls == 1
    assert [record.intent.intent_id for record in ledger.records()] == [
        _intent(2).intent_id
    ]


@pytest.mark.parametrize("phase", ["initial", "signing", "reservation", "journal"])
@pytest.mark.parametrize("error_type", [PolymarketLiveBlocked, PolymarketVenueRejected])
def test_revoked_source_cannot_dispatch_after_execution_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    error_type: type[Exception],
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "source-check.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    revoked = phase == "initial"
    target, method = {
        "initial": (venue, "prepare_order"),
        "signing": (venue, "prepare_order"),
        "reservation": (ledger, "reserve_submission"),
        "journal": (ledger, "transition"),
    }[phase]
    original = getattr(target, method)

    def revoke_after_preparation(*args, **kwargs):
        nonlocal revoked
        result = original(*args, **kwargs)
        revoked = True
        return result

    monkeypatch.setattr(target, method, revoke_after_preparation)

    def assert_source_admission() -> None:
        if revoked:
            raise error_type("public source changed")

    with pytest.raises(error_type, match="public source changed"):
        coordinator.submit(
            _intent(),
            tick_size=Decimal("0.01"),
            neg_risk=False,
            source_admission_check=assert_source_admission,
        )

    assert venue.submit_calls == 0
    records = ledger.records()
    if phase == "initial":
        assert records == ()
    else:
        assert len(records) == 1
        assert records[0].state == "rejected"
        assert records[0].failure_code == "source_admission_revoked_before_dispatch"
        assert ledger.open_owned_order_ids() == ()


def test_current_source_admission_reaches_dispatch(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "source-check.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    checks = []

    result = coordinator.submit(
        _intent(),
        tick_size=Decimal("0.01"),
        neg_risk=False,
        source_admission_check=lambda: checks.append("current"),
    )

    assert checks == ["current", "current"]
    assert venue.submit_calls == 1 and result.state == "live"


@pytest.mark.parametrize("denial", ["after_send", "unproven"])
def test_unproven_unsent_exception_cannot_erase_transmission_obligations(
    tmp_path: Path, denial: str
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "dispatch-proof.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    revoked = False

    def assert_current():
        if revoked:
            raise PolymarketLiveBlocked("offline source revoked after simulated send")

    def submit(prepared):
        nonlocal revoked
        admission = current_order_dispatch()
        assert admission is not None
        if denial == "unproven":
            raise PolymarketOrderNotSent("unproven adapter assertion")
        admission.begin_transmission()
        revoked = True
        admission.assert_current()
        raise AssertionError("revoked source must raise")

    venue.submit_order = submit
    intent = _intent()
    with pytest.raises(PolymarketLiveUnknownState, match="no retry"):
        coordinator.submit(
            intent,
            tick_size=Decimal("0.01"),
            neg_risk=False,
            source_admission_check=assert_current,
        )
    assert ledger.record(intent.intent_id).state == "unknown"
    assert current_order_dispatch() is None


def test_unsent_denial_cannot_overwrite_conflicting_authenticated_order_state(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "dispatch-conflict.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    revoked = False

    def assert_current():
        if revoked:
            raise PolymarketLiveBlocked("offline source revoked")

    def submit(prepared):
        nonlocal revoked
        ledger.transition(
            prepared.intent.intent_id,
            expected_states=("submitting",),
            state="live",
            observed_at_ms=NOW_MS,
            remote_status="live",
        )
        revoked = True
        admission = current_order_dispatch()
        assert admission is not None
        admission.assert_current()
        raise AssertionError("revoked source must raise")

    venue.submit_order = submit
    result = coordinator.submit(
        _intent(),
        tick_size=Decimal("0.01"),
        neg_risk=False,
        source_admission_check=assert_current,
    )
    assert result.state == "live" and not result.failure_code
    assert current_order_dispatch() is None


def test_opening_rejects_completed_fill_created_during_signing(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "filled-during-signing.sqlite3")
    venue = FakeVenue()
    limits = replace(
        RISK_LIMITS,
        maximum_order_quote=Decimal("0.65"),
        maximum_total_at_risk_quote=Decimal("0.70"),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=limits)
    original_prepare = venue.prepare_order

    def prepare(intent, *, tick_size, neg_risk):
        prepared = original_prepare(intent, tick_size=tick_size, neg_risk=neg_risk)
        if intent.intent_id == _intent(1).intent_id:
            admitted = coordinator.submit(
                _intent(2), tick_size=tick_size, neg_risk=neg_risk
            )
            ledger.record_fill(_fill(admitted.intent, admitted.expected_order_id))
            ledger.transition(
                admitted.intent.intent_id,
                expected_states=("live",),
                state="filled",
                observed_at_ms=NOW_MS + 2,
                remote_status="MATCHED",
                matched_quantity=Decimal("1"),
            )
        return prepared

    venue.prepare_order = prepare
    with pytest.raises(PolymarketLiveBlocked, match="ledger changed"):
        coordinator.submit(_intent(1), tick_size=Decimal("0.01"), neg_risk=False)
    assert venue.submit_calls == 1
    assert len(ledger.records()) == 1
    assert ledger.condition_accounting(MARKET_ID).maximum_loss_quote == Decimal("0.51")


def test_opening_rejects_risk_limits_changed_during_signing(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "changed-limits.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    original_prepare = venue.prepare_order

    def prepare(intent, *, tick_size, neg_risk):
        prepared = original_prepare(intent, tick_size=tick_size, neg_risk=neg_risk)
        coordinator.risk_limits = replace(
            RISK_LIMITS, maximum_order_quote=Decimal("0.50")
        )
        return prepared

    venue.prepare_order = prepare
    with pytest.raises(PolymarketLiveBlocked, match="risk limits changed"):
        coordinator.submit(_intent(), tick_size=Decimal("0.01"), neg_risk=False)
    assert venue.submit_calls == 0
    assert not ledger.records()


def _confirmed_admission_parent(ledger, venue):
    parent = _intent(1)
    prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(_fill(parent, prepared.expected_order_id))
    ledger.transition(
        parent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 2,
        remote_status="MATCHED",
        matched_quantity=Decimal("1"),
    )
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            redeemable=False,
        ),
    )
    return parent


def test_risk_cold_and_warm_reads_verify_the_chain_once(tmp_path, monkeypatch):
    ledger = PolymarketLiveOrderLedger(tmp_path / "risk evidence.sqlite3")
    _confirmed_admission_parent(ledger, FakeVenue())
    verify = ledger._verify_event_chain
    replayed_snapshots = []

    def observe_verification(connection):
        replayed_snapshots.append(ledger._revision(connection))
        verify(connection)

    monkeypatch.setattr(ledger, "_verify_event_chain", observe_verification)
    risk = PolymarketLiveRiskService(ledger, risk_capital_quote=Decimal("1000"))
    cold = risk.capture(MARKET_ID, observed_at_ms=NOW_MS)
    assert replayed_snapshots == [cold.state.ledger_revision]
    assert cold.condition_accounting.up_cost_basis_quote == Decimal("0.51")
    warm = risk.capture(MARKET_ID, observed_at_ms=NOW_MS)
    assert warm == cold
    assert replayed_snapshots == [cold.state.ledger_revision] * 2

    with closing(sqlite3.connect(ledger.path, isolation_level=None)) as connection:
        connection.execute(
            "UPDATE polymarket_live_audit SET payload_sha256 = ? WHERE sequence = 1",
            ("0" * 64,),
        )
    with pytest.raises(PolymarketLiveError, match="audit hash chain differs"):
        risk.capture(MARKET_ID, observed_at_ms=NOW_MS)


def test_risk_read_binds_approval_to_its_snapshot_during_writer_commit(
    tmp_path, monkeypatch
):
    path = tmp_path / "risk approval.sqlite3"
    observer = PolymarketLiveOrderLedger(path)
    writer = PolymarketLiveOrderLedger(path)
    venue = FakeVenue()
    before = observer.revision()
    prepared = venue.prepare_order(_intent(), tick_size=Decimal("0.01"), neg_risk=False)
    original_revision = observer._revision
    reserved = False

    def revision_with_intervening_reservation(connection):
        nonlocal reserved
        revision = original_revision(connection)
        if not reserved:
            reserved = True
            writer.reserve(prepared, observed_at_ms=NOW_MS)
        return revision

    monkeypatch.setattr(observer, "_revision", revision_with_intervening_reservation)
    risk = PolymarketLiveRiskService(observer, risk_capital_quote=Decimal("1000"))
    capture = risk.capture(MARKET_ID, observed_at_ms=NOW_MS)
    assert capture.state.ledger_revision == before
    assert capture.condition_accounting.confirmed_fill_count == 0
    approval = risk.opening_approval(capture.state)
    assert writer.revision() != approval.ledger_revision
    coordinator = PolymarketLiveCoordinator(venue, observer, risk_limits=RISK_LIMITS)
    with pytest.raises(
        PolymarketLiveBlocked, match="ledger changed after opening approval"
    ):
        coordinator.submit(
            _intent(2),
            tick_size=Decimal("0.01"),
            neg_risk=False,
            opening_approval=approval,
        )
    assert venue.submit_calls == 0
    with pytest.raises(PolymarketLiveBlocked, match="active or unknown order"):
        risk.capture(MARKET_ID, observed_at_ms=NOW_MS)


def test_close_rechecks_lot_reserved_during_signing(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "close-during-signing.sqlite3")
    venue = FakeVenue()
    _confirmed_admission_parent(ledger, venue)
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    original_prepare = venue.prepare_order

    def prepare(intent, *, tick_size, neg_risk):
        prepared = original_prepare(intent, tick_size=tick_size, neg_risk=neg_risk)
        if intent.intent_id == _intent(2).intent_id:
            coordinator.submit(
                _intent(3, side="SELL", closing_only=True),
                tick_size=tick_size,
                neg_risk=neg_risk,
            )
        return prepared

    venue.prepare_order = prepare
    with pytest.raises(PolymarketLiveBlocked, match="unreserved bot-owned lot"):
        coordinator.submit(
            _intent(2, side="SELL", closing_only=True),
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )
    assert venue.submit_calls == 1
    assert len(ledger.records()) == 2
    lot = ledger.owned_lots()[0]
    assert lot.quantity == lot.reserved_close_quantity == Decimal("1")


def test_close_stays_available_after_unrelated_opening_reservation(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "unrelated-order.sqlite3")
    venue = FakeVenue()
    _confirmed_admission_parent(ledger, venue)
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    original_prepare = venue.prepare_order

    def prepare(intent, *, tick_size, neg_risk):
        prepared = original_prepare(intent, tick_size=tick_size, neg_risk=neg_risk)
        unrelated = replace(_intent(9), market_id="0x" + "2" * 64, token_id="2" * 40)
        ledger.reserve(
            original_prepare(unrelated, tick_size=tick_size, neg_risk=neg_risk),
            observed_at_ms=NOW_MS,
        )
        return prepared

    venue.prepare_order = prepare
    admitted = coordinator.submit(
        _intent(2, side="SELL", closing_only=True),
        tick_size=Decimal("0.01"),
        neg_risk=False,
    )
    assert admitted.state == "live" and venue.submit_calls == 1
    assert ledger.owned_lots()[0].reserved_close_quantity == Decimal("1")


def test_owned_lot_read_keeps_one_snapshot_when_another_connection_reserves_a_close(
    tmp_path: Path,
) -> None:
    path = tmp_path / "read-snapshot.sqlite3"
    reader, writer = PolymarketLiveOrderLedger(path), PolymarketLiveOrderLedger(path)
    venue = FakeVenue()
    _confirmed_admission_parent(reader, venue)
    prepared = venue.prepare_order(
        _intent(2, side="SELL", closing_only=True),
        tick_size=Decimal("0.01"),
        neg_risk=False,
    )
    original_records = reader._records
    changed = False

    def records_after_other_writer(connection):
        nonlocal changed
        if not changed:
            writer.reserve(prepared, observed_at_ms=NOW_MS)
            changed = True
        return original_records(connection)

    reader._records = records_after_other_writer
    snapshot = reader.owned_lots()[0]
    assert changed
    assert snapshot.quantity == Decimal("1")
    assert snapshot.reserved_close_quantity == Decimal("0")
    assert writer.owned_lots()[0].reserved_close_quantity == Decimal("1")


def test_distinct_connections_cannot_reserve_the_same_close_lot_twice(
    tmp_path: Path,
) -> None:
    path = tmp_path / "concurrent-closes.sqlite3"
    ledgers = (PolymarketLiveOrderLedger(path), PolymarketLiveOrderLedger(path))
    venue = FakeVenue()
    _confirmed_admission_parent(ledgers[0], venue)
    prepared = tuple(
        venue.prepare_order(
            _intent(i, side="SELL", closing_only=True),
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )
        for i in (2, 3)
    )
    barrier = Barrier(2)

    def reserve(index):
        barrier.wait(timeout=5)
        try:
            ledgers[index].reserve_submission(
                prepared[index], observed_at_ms=NOW_MS, expected_revision=None
            )
        except PolymarketLiveBlocked as error:
            assert "unreserved bot-owned lot" in str(error)
            return "blocked"
        return "reserved"

    with ThreadPoolExecutor(max_workers=2) as workers:
        outcomes = list(workers.map(reserve, (0, 1)))
    assert sorted(outcomes) == ["blocked", "reserved"]
    assert ledgers[0].owned_lots()[0].reserved_close_quantity == Decimal("1")
    assert len(ledgers[0].records()) == 2


def test_risk_limit_update_is_ordered_after_opening_dispatch(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "policy-order.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    started, finished = Event(), Event()
    stricter = replace(RISK_LIMITS, maximum_order_quote=Decimal("0.50"))
    updater = None

    def update():
        started.set()
        coordinator.risk_limits = stricter
        finished.set()

    def before_submit(prepared):
        nonlocal updater
        updater = Thread(target=update)
        updater.start()
        assert started.wait(timeout=5)
        assert not finished.wait(timeout=0.1)

    venue.before_submit = before_submit
    try:
        admitted = coordinator.submit(
            _intent(), tick_size=Decimal("0.01"), neg_risk=False
        )
    finally:
        if updater is not None:
            updater.join(timeout=5)
    assert finished.is_set() and updater is not None and not updater.is_alive()
    assert coordinator.risk_limits == stricter
    assert admitted.state == "live" and venue.submit_calls == 1


def test_opening_cannot_omit_its_approval_revision(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "missing-revision.sqlite3")
    prepared = FakeVenue().prepare_order(
        _intent(), tick_size=Decimal("0.01"), neg_risk=False
    )
    with pytest.raises(ValueError, match="approved ledger revision"):
        ledger.reserve_submission(
            prepared, observed_at_ms=NOW_MS, expected_revision=None
        )
    assert not ledger.records()


def test_gateway_does_not_replace_an_outdated_portfolio_approval(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "portfolio-approval.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    approved = PolymarketOpeningApproval(
        ledger.revision(), Decimal("100"), Decimal("0")
    )
    failed = venue.prepare_order(_intent(2), tick_size=Decimal("0.01"), neg_risk=False)
    ledger.reserve(failed, observed_at_ms=NOW_MS)
    ledger.transition(
        failed.intent.intent_id,
        expected_states=("prepared",),
        state="failed",
        observed_at_ms=NOW_MS,
        failure_code="synthetic_change_after_approval",
    )
    assert not ledger.open_owned_order_ids()

    with pytest.raises(
        PolymarketLiveBlocked, match="ledger changed after opening approval"
    ):
        coordinator.submit(
            _intent(),
            tick_size=Decimal("0.01"),
            neg_risk=False,
            opening_approval=approved,
        )

    assert venue.submit_calls == 0
    assert [record.intent for record in ledger.records()] == [failed.intent]
    coordinator.submit(
        _intent(),
        tick_size=Decimal("0.01"),
        neg_risk=False,
        opening_approval=replace(approved, ledger_revision=ledger.revision()),
    )
    assert venue.submit_calls == 1


def test_opening_rechecks_wallet_support_with_verified_owned_basis(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "wallet-support.sqlite3")
    venue = FakeVenue()
    _confirmed_admission_parent(ledger, venue)
    risk = PolymarketLiveRiskService(ledger, risk_capital_quote=Decimal("1000"))
    approval = risk.opening_approval(
        risk.capture(MARKET_ID, observed_at_ms=NOW_MS).state
    )
    assert approval.owned_cost_basis_quote == Decimal("0.51")
    with localcontext() as context:
        context.prec = 1
        assert (
            risk.opening_approval(risk.capture(MARKET_ID, observed_at_ms=NOW_MS).state)
            == approval
        )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    intent = _intent(2)

    venue.funding_balance = Decimal("999.48")
    with localcontext() as context:
        context.prec = 3
        with pytest.raises(PolymarketWalletCapitalShortfall) as blocked:
            coordinator.submit(
                intent,
                tick_size=Decimal("0.01"),
                neg_risk=False,
                opening_approval=approval,
            )
    assert blocked.value.supported_capital_quote == Decimal("999.99")
    assert venue.submit_calls == 0 and len(ledger.records()) == 1

    venue.funding_balance = Decimal("999.49")
    coordinator.submit(
        intent,
        tick_size=Decimal("0.01"),
        neg_risk=False,
        opening_approval=approval,
    )
    assert venue.submit_calls == 1


def test_opening_approval_also_fences_an_existing_reservation(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "stale-prepared.sqlite3")
    prepared = FakeVenue().prepare_order(
        _intent(), tick_size=Decimal("0.01"), neg_risk=False
    )
    approved = ledger.revision()
    ledger.reserve(prepared, observed_at_ms=NOW_MS)

    with pytest.raises(
        PolymarketLiveBlocked, match="ledger changed after opening approval"
    ):
        ledger.reserve_submission(
            prepared, observed_at_ms=NOW_MS, expected_revision=approved
        )

    assert ledger.record(prepared.intent.intent_id).state == "prepared"


def test_distinct_ledger_connections_admit_only_one_concurrent_opening(
    tmp_path: Path,
) -> None:
    path = tmp_path / "live.sqlite3"
    ledgers = (PolymarketLiveOrderLedger(path), PolymarketLiveOrderLedger(path))
    venue = FakeVenue()
    prepared = tuple(
        venue.prepare_order(_intent(i), tick_size=Decimal("0.01"), neg_risk=False)
        for i in (1, 2)
    )
    barrier = Barrier(2)
    revision = ledgers[0].revision()

    def reserve(index):
        barrier.wait(timeout=5)
        try:
            ledgers[index].reserve_submission(
                prepared[index], observed_at_ms=NOW_MS, expected_revision=revision
            )
        except PolymarketLiveBlocked as error:
            assert "unresolved" in str(error)
            return "blocked"
        return "reserved"

    with ThreadPoolExecutor(max_workers=2) as workers:
        outcomes = list(workers.map(reserve, (0, 1)))
    assert sorted(outcomes) == ["blocked", "reserved"]
    assert len(ledgers[0].records()) == 1
    admitted = ledgers[0].records()[0]
    assert admitted.state == "prepared"
    original = next(
        p for p in prepared if p.intent.intent_id == admitted.intent.intent_id
    )
    ledgers[1].reserve_submission(
        original, observed_at_ms=NOW_MS, expected_revision=ledgers[1].revision()
    )
    assert len(ledgers[1].records()) == 1


def test_submission_reserves_expected_hash_before_network_and_stores_no_signature(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    observed_states: list[str] = []

    def before_submit(prepared: PolymarketPreparedOrder) -> None:
        record = ledger.record(prepared.intent.intent_id)
        observed_states.append(record.state)
        assert record.expected_order_id == prepared.expected_order_id

    venue.before_submit = before_submit
    record = coordinator.submit(_intent(), tick_size=Decimal("0.01"), neg_risk=False)

    assert record.state == "live"
    assert observed_states == ["submitting"]
    database = (tmp_path / "live.sqlite3").read_bytes()
    assert b"signed-order-must-never-enter-the-ledger" not in database


def test_dispatch_mode_is_rechecked_inside_final_guard_before_reservation(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "dispatch-mode.sqlite3")
    venue = FakeVenue()
    checks = 0

    def assert_dispatch_available() -> None:
        nonlocal checks
        checks += 1
        if checks == 2:
            raise PolymarketLiveBlocked("venue entered post-only mode")

    venue.assert_order_dispatch_available = assert_dispatch_available  # type: ignore[attr-defined]
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveBlocked, match="post-only mode"):
        coordinator.submit(
            _intent(),
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )

    assert checks == 2
    assert venue.submit_calls == 0
    assert ledger.records() == ()


def test_fill_price_cannot_violate_signed_limit_economics(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "fill-limit.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)

    with pytest.raises(PolymarketLiveBlocked, match="signed limit"):
        ledger.record_fill(
            _fill(
                intent,
                prepared.expected_order_id,
                price="0.52",
            )
        )

    assert ledger.order_fill_evidence(prepared.expected_order_id).quantity == 0


def test_ambiguous_submission_is_never_retried_and_blocks_exposure(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    venue.submit_error = TimeoutError("transport ambiguity")
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveUnknownState, match="no retry"):
        coordinator.submit(_intent(), tick_size=Decimal("0.01"), neg_risk=False)

    assert venue.submit_calls == 1
    assert ledger.record("intent-0001").state == "unknown"
    assert coordinator.preflight().can_open is False


def test_submission_response_order_id_mismatch_is_unknown(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "submission-id-mismatch.sqlite3")
    venue = FakeVenue()
    venue.submission_factory = lambda _prepared: PolymarketSubmission(
        accepted=True,
        order_id=_order_id(999),
        status="live",
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveUnknownState, match="order ID differs"):
        coordinator.submit(
            _intent(),
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )

    record = ledger.record(_intent().intent_id)
    assert record.state == "unknown"
    assert record.failure_code == "venue_order_id_mismatch"


@pytest.mark.parametrize("transport_error", [False, True])
def test_authenticated_stream_can_resolve_http_submission_race(
    tmp_path: Path,
    transport_error: bool,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / f"race-{transport_error}.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    def before_submit(prepared: PolymarketPreparedOrder) -> None:
        ledger.transition(
            prepared.intent.intent_id,
            expected_states=("submitting",),
            state="live",
            observed_at_ms=int(time.time() * 1_000),
            remote_status="PLACEMENT",
        )

    venue.before_submit = before_submit
    if transport_error:
        venue.submit_error = TimeoutError("response lost after placement")

    record = coordinator.submit(
        _intent(),
        tick_size=Decimal("0.01"),
        neg_risk=False,
    )

    assert record.state == "live"
    assert record.remote_status == "PLACEMENT"
    assert venue.submit_calls == 1


def test_proven_venue_rejection_is_terminal(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    venue.submit_error = PolymarketVenueRejected("proven rejection")
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    record = coordinator.submit(
        _intent(),
        tick_size=Decimal("0.01"),
        neg_risk=False,
    )

    assert record.state == "rejected"
    assert venue.submit_calls == 1


def test_foreign_order_and_position_block_without_being_touched(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    venue.open = (_remote_order(intent, _order_id(99)),)
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("2"),
            redeemable=False,
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    gate = coordinator.preflight()

    assert gate.can_open is False
    assert gate.can_close is False
    assert gate.foreign_order_ids == (_order_id(99),)
    assert gate.foreign_position_token_ids == (TOKEN_ID,)
    assert venue.cancel_calls == []


def test_proven_temporary_cancel_unavailability_preserves_owned_order_state(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "cancel-restart.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.open = (_remote_order(intent, prepared.expected_order_id),)
    venue.cancel_error = PolymarketVenueTemporarilyUnavailable(
        "matching engine restart"
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveBlocked, match="cancellation was deferred"):
        coordinator.cancel_owned_open_orders()

    record = ledger.record(intent.intent_id)
    assert record.state == "live"
    assert record.failure_code == "cancel_deferred_venue_unavailable"
    assert venue.cancel_calls == [(prepared.expected_order_id,)]


def test_cancellation_targets_only_exact_owned_open_order_ids(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.open = (
        _remote_order(intent, prepared.expected_order_id),
        _remote_order(intent, _order_id(99)),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    result = coordinator.cancel_owned_open_orders()

    assert result.cancelled_order_ids == (prepared.expected_order_id,)
    assert venue.cancel_calls == [(prepared.expected_order_id,)]
    assert ledger.record(intent.intent_id).state == "cancelled"


def test_cancelled_partial_order_waits_for_exact_fill_evidence(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "partial-cancel.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.open = (
        _remote_order(
            intent,
            prepared.expected_order_id,
            matched="0.4",
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveUnknownState, match="lack terminal"):
        coordinator.cancel_owned_open_orders()

    record = ledger.record(intent.intent_id)
    assert record.state == "matched_pending"
    assert record.matched_quantity == Decimal("0.4")
    assert record.failure_code == "cancelled_order_awaiting_exact_fill_evidence"


def test_cancelled_partial_order_can_close_after_exact_confirmed_fill(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "confirmed-partial-cancel.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    ledger.record_fill(
        _fill(
            intent,
            prepared.expected_order_id,
            quantity="0.4",
            status="CONFIRMED",
        )
    )
    venue.open = (
        _remote_order(
            intent,
            prepared.expected_order_id,
            matched="0.4",
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    result = coordinator.cancel_owned_open_orders()

    assert result.cancelled_order_ids == (prepared.expected_order_id,)
    record = ledger.record(intent.intent_id)
    assert record.state == "filled"
    assert record.matched_quantity == Decimal("0.4")


@pytest.mark.parametrize(
    "result",
    [
        PolymarketCancelResult((_order_id(1), _order_id(2)), ()),
        PolymarketCancelResult((), (_order_id(1), _order_id(2))),
    ],
)
def test_cancel_result_rejects_duplicate_ids(
    result: PolymarketCancelResult,
) -> None:
    values = (result.cancelled_order_ids[0],) * 2 if result.cancelled_order_ids else ()
    failures = (result.failed_order_ids[0],) * 2 if result.failed_order_ids else ()
    with pytest.raises(ValueError, match="duplicates"):
        PolymarketCancelResult(values, failures)


def test_venue_cancel_failure_is_unknown_and_blocks_normally_returning(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "cancel-failed.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.open = (_remote_order(intent, prepared.expected_order_id),)
    venue.cancel_result = PolymarketCancelResult(
        (),
        (prepared.expected_order_id,),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveUnknownState, match="lack terminal"):
        coordinator.cancel_owned_open_orders()

    assert ledger.record(intent.intent_id).state == "cancel_unknown"


def test_incomplete_or_unrequested_cancel_response_fails_closed(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "cancel-response.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.open = (_remote_order(intent, prepared.expected_order_id),)
    venue.cancel_result = PolymarketCancelResult((), ())
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveUnknownState, match="incomplete"):
        coordinator.cancel_owned_open_orders()

    assert ledger.record(intent.intent_id).state == "cancel_unknown"

    second_ledger = PolymarketLiveOrderLedger(tmp_path / "cancel-unrequested.sqlite3")
    second_venue = FakeVenue()
    second_intent = _intent(2)
    second_prepared = _seed_live_order(
        second_ledger,
        second_venue,
        second_intent,
    )
    second_venue.open = (
        _remote_order(second_intent, second_prepared.expected_order_id),
    )
    second_venue.cancel_result = PolymarketCancelResult((_order_id(99),), ())
    second_coordinator = PolymarketLiveCoordinator(
        second_venue,
        second_ledger,
        risk_limits=RISK_LIMITS,
    )

    with pytest.raises(PolymarketLiveBlocked, match="unrequested"):
        second_coordinator.cancel_owned_open_orders()


def test_pending_cancel_is_not_blindly_retried(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "cancel-pending.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    ledger.transition(
        intent.intent_id,
        expected_states=("live",),
        state="cancel_pending",
        observed_at_ms=NOW_MS + 2,
        remote_status="LIVE",
    )
    venue.open = (_remote_order(intent, prepared.expected_order_id),)
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveUnknownState, match="terminal"):
        coordinator.cancel_owned_open_orders()

    assert venue.cancel_calls == []


def test_cancel_transport_error_never_retries(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "cancel-timeout.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.open = (_remote_order(intent, prepared.expected_order_id),)
    venue.cancel_error = TimeoutError("response lost")
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveUnknownState, match="outcome is unknown"):
        coordinator.cancel_owned_open_orders()

    assert venue.cancel_calls == [(prepared.expected_order_id,)]
    assert ledger.record(intent.intent_id).state == "cancel_unknown"


@pytest.mark.parametrize("remote_present", [False, True])
def test_cancel_snapshot_compare_and_swap_conflict_stays_fail_closed(
    tmp_path: Path,
    remote_present: bool,
) -> None:
    ledger = PolymarketLiveOrderLedger(
        tmp_path / f"cancel-cas-{remote_present}.sqlite3"
    )
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.open = (
        (_remote_order(intent, prepared.expected_order_id),) if remote_present else ()
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    def before_open_orders() -> None:
        venue.before_open_orders = None
        ledger.transition(
            intent.intent_id,
            expected_states=("live",),
            state="partial",
            observed_at_ms=int(time.time() * 1_000),
            remote_status="UPDATE",
            matched_quantity=Decimal("0.5"),
        )

    venue.before_open_orders = before_open_orders

    with pytest.raises(PolymarketLiveUnknownState, match="terminal"):
        coordinator.cancel_owned_open_orders()

    assert venue.cancel_calls == []
    assert ledger.record(intent.intent_id).state == "partial"


@pytest.mark.parametrize("response_lost", [False, True])
def test_cancel_stream_race_after_submit_never_masks_uncertainty(
    tmp_path: Path,
    response_lost: bool,
) -> None:
    ledger = PolymarketLiveOrderLedger(
        tmp_path / f"cancel-post-race-{response_lost}.sqlite3"
    )
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.open = (_remote_order(intent, prepared.expected_order_id),)
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    def before_cancel(order_ids: tuple[str, ...]) -> None:
        assert order_ids == (prepared.expected_order_id,)
        ledger.transition(
            intent.intent_id,
            expected_states=("cancel_pending",),
            state="cancelled" if response_lost else "live",
            observed_at_ms=int(time.time() * 1_000),
            remote_status="CANCELLATION" if response_lost else "UPDATE",
        )

    venue.before_cancel = before_cancel
    if response_lost:
        venue.cancel_error = TimeoutError("response lost")

    with pytest.raises(PolymarketLiveUnknownState):
        coordinator.cancel_owned_open_orders()

    assert venue.cancel_calls == [(prepared.expected_order_id,)]
    assert ledger.record(intent.intent_id).state == (
        "cancelled" if response_lost else "live"
    )


def test_missing_owned_order_during_cancel_is_recorded_as_unknown(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    first = _intent(1)
    second = _intent(2)
    first_prepared = _seed_live_order(ledger, venue, first)
    _seed_live_order(ledger, venue, second)
    venue.open = (_remote_order(first, first_prepared.expected_order_id),)
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveUnknownState, match="absent"):
        coordinator.cancel_owned_open_orders()

    assert venue.cancel_calls == [(first_prepared.expected_order_id,)]
    assert ledger.record(first.intent_id).state == "cancelled"
    assert ledger.record(second.intent_id).state == "cancel_unknown"


@pytest.mark.parametrize(
    "evidence", ["full", "stream", "partial", "provisional", "late", "unrequested"]
)
def test_stop_recovers_missing_order_only_from_timely_full_confirmed_fills(
    tmp_path: Path, evidence: str
) -> None:
    path = tmp_path / "restart.sqlite3"
    control = PolymarketRuntimeControl(path)
    control.provision_storage()
    assert control.complete_stale_stop(exposure_closed=True)
    original_lease = control.acquire()
    before_restart = PolymarketLiveOrderLedger(path)
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(before_restart, venue, intent)
    after_restart = PolymarketLiveOrderLedger(path)
    replacement = PolymarketRuntimeControl(path)
    requested = replacement.request_stop(reason="operator_stop")
    assert requested.lease_id == original_lease
    confirmed = evidence in {"full", "stream"}
    matching_quantity = "0.4" if evidence == "partial" else "1"
    venue.fills = (
        _fill(
            intent,
            prepared.expected_order_id,
            quantity=matching_quantity,
            status="MATCHED" if evidence == "provisional" else "CONFIRMED",
        ),
    )
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=intent.market_id,
            token_id=intent.token_id,
            quantity=Decimal(matching_quantity),
            redeemable=False,
        ),
    )
    coordinator = PolymarketLiveCoordinator(
        venue, after_restart, risk_limits=RISK_LIMITS
    )
    clock = [0.0]

    def fetch_fills(order_ids, *, market_ids):
        if evidence == "late":
            clock[0] = 2.0
        if evidence == "unrequested":
            return (replace(venue.fills[0], order_id=_order_id(42)),)
        if (
            evidence == "stream"
            and after_restart.record(intent.intent_id).state == "cancel_unknown"
        ):
            after_restart.record_fill(venue.fills[0])
            after_restart.transition(
                intent.intent_id,
                expected_states=("cancel_unknown",),
                state="filled",
                observed_at_ms=NOW_MS + 2,
                remote_status="CONFIRMED",
                matched_quantity=intent.quantity,
            )
        return FakeVenue.fills_for_orders(venue, order_ids, market_ids=market_ids)

    def simulate_matched_close(close):
        assert close.intent.closing_only
        assert close.intent.parent_intent_id == intent.intent_id
        assert close.intent.quantity == intent.quantity
        venue.fills += (
            _fill(
                close.intent,
                close.expected_order_id,
                seed=2,
                price=str(close.intent.limit_price),
            ),
        )
        venue.remote_positions = ()
        return PolymarketSubmission(True, close.expected_order_id, "matched")

    venue.submission_factory = simulate_matched_close
    venue.fills_for_orders = fetch_fills
    settings = {
        "coordinator": coordinator,
        "ledger": after_restart,
        "runtime_control": replacement,
        "timeout_seconds": 2,
        "monotonic": lambda: clock[0],
        "sleep": lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    }
    if evidence in {"partial", "provisional"}:
        with pytest.raises(PolymarketLiveUnknownState, match="lack terminal"):
            stop_owned_polymarket_exposure(**settings)
        assert after_restart.record(intent.intent_id).state == "cancel_unknown"
        assert after_restart.order_fill_evidence(
            prepared.expected_order_id
        ).quantity == Decimal(matching_quantity)
    elif evidence == "unrequested":
        with pytest.raises(PolymarketLiveBlocked, match="unrequested order"):
            stop_owned_polymarket_exposure(**settings)
        assert after_restart.record(intent.intent_id).state == "cancel_unknown"
        assert not after_restart.order_fill_evidence(
            prepared.expected_order_id
        ).has_active_fills
    else:
        payload, status = stop_owned_polymarket_exposure(**settings)
        if confirmed:
            assert status == 0 and payload["completed"]
            assert len(payload["submitted_close_intent_ids"]) == 1
            assert after_restart.record(intent.intent_id).state == "filled"
            assert after_restart.owned_inventory() == ()
        else:
            assert status == 2 and payload["reason"] == "stop_timeout"
            assert after_restart.record(intent.intent_id).state == "cancel_unknown"
            assert not after_restart.order_fill_evidence(
                prepared.expected_order_id
            ).has_active_fills
    assert venue.cancel_calls == []
    assert venue.submit_calls == int(confirmed)
    assert replacement.snapshot().lease_id == original_lease
    assert replacement.snapshot().state == "stop_requested"


def test_authenticated_stream_can_close_before_cancel_compare_and_swap(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "cancel-before-cas.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.open = (_remote_order(intent, prepared.expected_order_id),)
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    def before_open_orders() -> None:
        venue.before_open_orders = None
        ledger.transition(
            intent.intent_id,
            expected_states=("live",),
            state="cancelled",
            observed_at_ms=int(time.time() * 1_000),
            remote_status="CANCELLATION",
        )

    venue.before_open_orders = before_open_orders

    result = coordinator.cancel_owned_open_orders()

    assert result == PolymarketCancelResult((), ())
    assert venue.cancel_calls == []
    assert ledger.record(intent.intent_id).state == "cancelled"


def test_authenticated_stream_can_close_while_cancel_response_is_in_flight(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "cancel-in-flight.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.open = (_remote_order(intent, prepared.expected_order_id),)
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    def before_cancel(order_ids: tuple[str, ...]) -> None:
        assert order_ids == (prepared.expected_order_id,)
        ledger.transition(
            intent.intent_id,
            expected_states=("cancel_pending",),
            state="cancelled",
            observed_at_ms=int(time.time() * 1_000),
            remote_status="CANCELLATION",
        )

    venue.before_cancel = before_cancel

    result = coordinator.cancel_owned_open_orders()

    assert result.cancelled_order_ids == (prepared.expected_order_id,)
    assert venue.cancel_calls == [(prepared.expected_order_id,)]
    assert ledger.record(intent.intent_id).state == "cancelled"


@pytest.mark.parametrize("order_type", ["FAK", "GTD"])
def test_reconciliation_never_associates_fill_by_token_only(
    tmp_path: Path, order_type: str
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    first = replace(_intent(1), order_type=order_type)
    second = replace(_intent(2), order_type=order_type)
    first_prepared = _seed_live_order(ledger, venue, first)
    _seed_live_order(ledger, venue, second)
    venue.fills = (_fill(first, first_prepared.expected_order_id),)
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            redeemable=False,
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    gate = coordinator.reconcile()

    assert ledger.record(first.intent_id).state == "filled"
    assert ledger.record(first.intent_id).matched_quantity == Decimal("1")
    assert ledger.record(second.intent_id).state == "unknown"
    assert "unknown_order_state" in gate.errors


@pytest.mark.parametrize("legacy_terminal", [False, True])
def test_resting_partial_needs_terminal_evidence_before_new_exposure(
    tmp_path: Path, legacy_terminal: bool
) -> None:
    path = tmp_path / "resting-order.sqlite3"
    ledger = PolymarketLiveOrderLedger(path)
    venue = FakeVenue()
    intent = replace(_intent(), order_type="GTD")
    prepared = _seed_live_order(ledger, venue, intent)
    venue.fills = (_fill(intent, prepared.expected_order_id, quantity="0.4"),)
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=intent.market_id,
            token_id=intent.token_id,
            quantity=Decimal("0.4"),
            redeemable=False,
        ),
    )
    if legacy_terminal:
        ledger.record_fill(venue.fills[0])
        ledger.transition(
            intent.intent_id,
            expected_states=("live",),
            state="filled",
            observed_at_ms=NOW_MS + 2,
            remote_status="CONFIRMED",
            matched_quantity="0.4",
        )
    ledger = PolymarketLiveOrderLedger(path)
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    assert (
        ledger.record(intent.intent_id).needs_terminal_order_evidence is legacy_terminal
    )
    assert ledger.open_owned_order_ids() == (prepared.expected_order_id,)
    assert coordinator.preflight().can_open is False
    with pytest.raises(PolymarketLiveBlocked, match="active or unknown order"):
        ledger.realized_pnl_events()
    with pytest.raises(PolymarketLiveBlocked, match="active or unknown order"):
        ledger.condition_accounting(intent.market_id)
    second = venue.prepare_order(_intent(2), tick_size=Decimal("0.01"), neg_risk=False)
    with pytest.raises(PolymarketLiveBlocked, match="unresolved owned order"):
        ledger.reserve_submission(
            second, observed_at_ms=NOW_MS + 3, expected_revision=ledger.revision()
        )

    pending = coordinator.reconcile()

    assert pending.can_open is False
    assert ledger.record(intent.intent_id).state == "matched_pending"
    assert ledger.record(intent.intent_id).matched_quantity == Decimal("0.4")
    assert venue.exact_order_calls[-1] == (prepared.expected_order_id,)

    venue.exact_orders = (
        replace(
            _remote_order(intent, prepared.expected_order_id, matched="0.4"),
            status="CANCELED",
        ),
    )
    assert coordinator.reconcile().can_open is True
    assert ledger.record(intent.intent_id).state == "filled"
    assert ledger.record(intent.intent_id).remote_status == "CANCELED"
    assert ledger.open_owned_order_ids() == ()


@pytest.mark.parametrize("settlement_path", ["reconcile", "stop"])
def test_resting_order_retains_prior_terminal_quantity_during_missing_status(
    tmp_path: Path, settlement_path: str
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "resting-terminal.sqlite3")
    venue = FakeVenue()
    intent = replace(_intent(), order_type="GTD")
    prepared = _seed_live_order(ledger, venue, intent)
    venue.exact_orders = (
        replace(
            _remote_order(intent, prepared.expected_order_id, matched="0.4"),
            status="CANCELED",
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    assert coordinator.reconcile().can_open is False
    terminal = ledger.record(intent.intent_id)
    assert terminal.state == "matched_pending"

    venue.exact_orders = ()
    assert coordinator.reconcile().can_open is False
    assert ledger.record(intent.intent_id) == terminal
    venue.fills = (_fill(intent, prepared.expected_order_id, quantity="0.4"),)
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=intent.market_id,
            token_id=intent.token_id,
            quantity=Decimal("0.4"),
            redeemable=False,
        ),
    )
    if settlement_path == "stop":
        with stop_budget_scope(time.monotonic() + 2, time.monotonic):
            assert coordinator.cancel_owned_open_orders() == PolymarketCancelResult(
                (), ()
            )
    else:
        assert coordinator.reconcile().can_open is True
    assert ledger.record(intent.intent_id).state == "filled"
    assert ledger.record(intent.intent_id).remote_status == "CANCELED"
    assert venue.cancel_calls == []


def test_resting_cancel_reservation_preserves_concurrent_partial_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "resting-cancel-race.sqlite3")
    venue = FakeVenue()
    intent = replace(_intent(), order_type="GTD")
    prepared = _seed_live_order(ledger, venue, intent)
    venue.open = (_remote_order(intent, prepared.expected_order_id),)
    transition = ledger.transition

    def update_before_reservation(intent_id, **kwargs):
        if kwargs["state"] == "cancel_pending":
            transition(
                intent_id,
                expected_states=("live",),
                state="partial",
                observed_at_ms=NOW_MS + 2,
                remote_status="LIVE",
                matched_quantity="0.4",
            )
        transition(intent_id, **kwargs)

    monkeypatch.setattr(ledger, "transition", update_before_reservation)
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveUnknownState, match="lack terminal"):
        coordinator.cancel_owned_open_orders()

    assert ledger.record(intent.intent_id).state == "partial"
    assert ledger.record(intent.intent_id).matched_quantity == Decimal("0.4")
    assert venue.cancel_calls == []


@pytest.mark.parametrize(
    ("remote_status", "expected_state"),
    [
        ("ORDER_STATUS_CANCELED", "cancelled"),
        ("ORDER_STATUS_CANCELED_MARKET_RESOLVED", "expired"),
        ("ORDER_STATUS_INVALID", "rejected"),
    ],
)
def test_exact_terminal_order_proves_zero_fill_without_open_snapshot(
    tmp_path: Path,
    remote_status: str,
    expected_state: str,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / f"{expected_state}.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.exact_orders = (
        replace(
            _remote_order(intent, prepared.expected_order_id),
            status=remote_status,
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    gate = coordinator.reconcile()

    assert venue.exact_order_calls == [(prepared.expected_order_id,)]
    assert ledger.record(intent.intent_id).state == expected_state
    assert "unknown_order_state" not in gate.errors


def test_terminal_partial_match_waits_for_exact_confirmed_fill(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "terminal-partial.sqlite3")
    venue = FakeVenue()
    intent = _intent(quantity="1")
    prepared = _seed_live_order(ledger, venue, intent)
    venue.exact_orders = (
        replace(
            _remote_order(intent, prepared.expected_order_id, matched="0.4"),
            status="ORDER_STATUS_CANCELED",
        ),
    )
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("0.4"),
            redeemable=False,
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    first_gate = coordinator.reconcile()

    first = ledger.record(intent.intent_id)
    assert first.state == "matched_pending"
    assert first.matched_quantity == Decimal("0.4")
    assert first.failure_code == "terminal_order_awaiting_exact_fill_evidence"
    assert "unknown_order_state" not in first_gate.errors
    assert "provisional_fill_state" not in first_gate.errors

    venue.fills = (
        _fill(
            intent,
            prepared.expected_order_id,
            quantity="0.4",
            status="MATCHED",
        ),
    )
    second_gate = coordinator.reconcile()
    assert ledger.record(intent.intent_id).state == "matched_pending"
    assert "provisional_fill_state" in second_gate.errors

    venue.fills = (
        _fill(
            intent,
            prepared.expected_order_id,
            quantity="0.4",
            status="CONFIRMED",
        ),
    )
    final_gate = coordinator.reconcile()

    final = ledger.record(intent.intent_id)
    assert final.state == "filled"
    assert final.matched_quantity == Decimal("0.4")
    assert final.failure_code == ""
    assert final_gate.ok is True


def test_unsupported_exact_order_status_stays_unknown(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "unsupported-status.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.exact_orders = (
        replace(
            _remote_order(intent, prepared.expected_order_id),
            status="ORDER_STATUS_UNDOCUMENTED",
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    gate = coordinator.reconcile()

    record = ledger.record(intent.intent_id)
    assert record.state == "unknown"
    assert record.failure_code == "unsupported_remote_order_status"
    assert "unknown_order_state" in gate.errors


def test_unrequested_exact_order_response_is_rejected(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "foreign-exact.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    _seed_live_order(ledger, venue, intent)
    venue.exact_orders = (_remote_order(intent, _order_id(999)),)
    venue.orders_by_id = lambda order_ids: venue.exact_orders  # type: ignore[method-assign]
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveBlocked, match="unrequested"):
        coordinator.reconcile()


def test_duplicate_exact_order_response_is_rejected(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "duplicate-exact.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    exact = _remote_order(intent, prepared.expected_order_id)
    venue.orders_by_id = lambda order_ids: (exact, exact)  # type: ignore[method-assign]
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveBlocked, match="duplicate"):
        coordinator.reconcile()


@pytest.mark.parametrize(
    ("remote_factory", "fill", "failure_code"),
    [
        (
            lambda intent, order_id: replace(
                _remote_order(intent, order_id),
                token_id="2" * 40,
            ),
            None,
            "remote_order_identity_mismatch",
        ),
        (
            lambda intent, order_id: replace(
                _remote_order(intent, order_id),
                maker_address="0x" + "b" * 40,
            ),
            None,
            "remote_order_identity_mismatch",
        ),
        (
            lambda intent, order_id: replace(
                _remote_order(intent, order_id),
                order_type="FOK",
            ),
            None,
            "remote_order_identity_mismatch",
        ),
        (
            lambda intent, order_id: replace(
                _remote_order(intent, order_id),
                price=Decimal("0.52"),
            ),
            None,
            "remote_order_identity_mismatch",
        ),
        (
            lambda intent, order_id: _remote_order(intent, order_id),
            ("0.2", "CONFIRMED"),
            "remote_order_fill_quantity_mismatch",
        ),
        (
            lambda intent, order_id: replace(
                _remote_order(intent, order_id, matched="0.2"),
                status="ORDER_STATUS_INVALID",
            ),
            None,
            "invalid_order_has_fill_evidence",
        ),
        (
            lambda intent, order_id: replace(
                _remote_order(intent, order_id),
                status="ORDER_STATUS_MATCHED",
            ),
            None,
            "terminal_order_fill_quantity_mismatch",
        ),
    ],
)
def test_exact_order_contradictions_remain_unknown(
    tmp_path: Path,
    remote_factory: Callable[
        [PolymarketLiveOrderIntent, str],
        PolymarketRemoteOrder,
    ],
    fill: tuple[str, str] | None,
    failure_code: str,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / f"{failure_code}.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    if fill is not None:
        ledger.record_fill(
            _fill(
                intent,
                prepared.expected_order_id,
                quantity=fill[0],
                status=fill[1],
            )
        )
        venue.remote_positions = (
            PolymarketRemotePosition(
                market_id=MARKET_ID,
                token_id=TOKEN_ID,
                quantity=Decimal(fill[0]),
                redeemable=False,
            ),
        )
    venue.exact_orders = (remote_factory(intent, prepared.expected_order_id),)
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    gate = coordinator.reconcile()

    record = ledger.record(intent.intent_id)
    assert record.state == "unknown"
    assert record.failure_code == failure_code
    assert "unknown_order_state" in gate.errors


def test_cancel_uses_exact_live_proof_but_never_queries_foreign_ids(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "exact-live-cancel.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.exact_orders = (
        replace(
            _remote_order(intent, prepared.expected_order_id),
            status="ORDER_STATUS_LIVE",
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    result = coordinator.cancel_owned_open_orders()

    assert venue.exact_order_calls == [(prepared.expected_order_id,)]
    assert venue.cancel_calls == [(prepared.expected_order_id,)]
    assert result.cancelled_order_ids == (prepared.expected_order_id,)
    assert ledger.record(intent.intent_id).state == "cancelled"


def test_cancel_rejects_duplicate_exact_order_evidence(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "duplicate-cancel-exact.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    exact = _remote_order(intent, prepared.expected_order_id)
    venue.orders_by_id = lambda order_ids: (exact, exact)  # type: ignore[method-assign]
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveBlocked, match="duplicate"):
        coordinator.cancel_owned_open_orders()

    assert venue.cancel_calls == []


def test_cancel_accepts_exact_zero_fill_terminal_proof_without_retry(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "exact-terminal-cancel.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    venue.exact_orders = (
        replace(
            _remote_order(intent, prepared.expected_order_id),
            status="ORDER_STATUS_CANCELED",
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    result = coordinator.cancel_owned_open_orders()

    assert result == PolymarketCancelResult((), ())
    assert venue.cancel_calls == []
    assert ledger.record(intent.intent_id).state == "cancelled"


def test_unresolved_redemption_blocks_reconciled_exposure(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "redemption-gate.sqlite3")
    ledger.reserve_redemption(
        MARKET_ID,
        (
            PolymarketOwnedInventory(
                market_id=MARKET_ID,
                token_id=TOKEN_ID,
                quantity=Decimal("1"),
                provisional=False,
            ),
        ),
        observed_at_ms=NOW_MS,
    )
    venue = FakeVenue()
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            redeemable=True,
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    gate = coordinator.preflight()

    assert gate.can_open is False
    assert "unknown_redemption_state" in gate.errors


def test_fill_economics_are_immutable_and_cumulative_quantity_is_capped(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    intent = _intent(quantity="1")
    prepared = _seed_live_order(ledger, venue, intent)
    first = _fill(
        intent,
        prepared.expected_order_id,
        quantity="0.75",
        status="MINED",
    )
    ledger.record_fill(first)

    with pytest.raises(PolymarketLiveBlocked, match="economics differ"):
        ledger.record_fill(replace(first, price=Decimal("0.52"), status="CONFIRMED"))
    with pytest.raises(PolymarketLiveBlocked, match="cumulative fills"):
        ledger.record_fill(
            _fill(
                intent,
                prepared.expected_order_id,
                seed=2,
                quantity="0.5",
                status="MATCHED",
            )
        )

    evidence = ledger.order_fill_evidence(prepared.expected_order_id)
    assert evidence.quantity == Decimal("0.75")
    assert evidence.all_active_fills_confirmed is False


def test_stream_fill_accounting_upgrades_once_and_blocks_open_until_verified(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "fill-accounting.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    verified = _fill(intent, prepared.expected_order_id)
    stream_only = replace(
        verified,
        fee_rate=None,
        fee_exponent=None,
        fee_quote=None,
        fee_schedule_sha256="",
    )
    ledger.record_fill(stream_only)
    ledger.transition(
        intent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 10,
        remote_status="CONFIRMED",
        matched_quantity=Decimal("1"),
    )
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            redeemable=False,
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    blocked = coordinator.reconcile()

    assert ledger.unverified_fill_accounting_count() == 1
    assert blocked.can_open is False
    assert blocked.can_close is True
    assert "unverified_fill_accounting" in blocked.errors

    ledger.record_fill(verified)
    admitted = coordinator.reconcile()

    assert ledger.unverified_fill_accounting_count() == 0
    assert "unverified_fill_accounting" not in admitted.errors
    with pytest.raises(PolymarketLiveBlocked, match="fee accounting differs"):
        ledger.record_fill(
            replace(
                verified,
                fee_rate=Decimal("0.07"),
                fee_quote=Decimal("0.01"),
                fee_schedule_sha256="b" * 64,
            )
        )


def test_v1_fill_ledger_migrates_without_inventing_fee_accounting(
    tmp_path: Path,
) -> None:
    path = tmp_path / "legacy-live.sqlite3"
    ledger = PolymarketLiveOrderLedger(path)
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    ledger.record_fill(_fill(intent, prepared.expected_order_id))

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys=OFF")
        connection.execute(
            """
            CREATE TABLE polymarket_live_fills_v1 (
                trade_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                market_id TEXT NOT NULL,
                token_id TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity TEXT NOT NULL,
                price TEXT NOT NULL,
                status TEXT NOT NULL,
                observed_at_ms INTEGER NOT NULL,
                fill_sha256 TEXT NOT NULL,
                PRIMARY KEY (trade_id, order_id)
            )
            """
        )
        for row in connection.execute("SELECT * FROM polymarket_live_fills").fetchall():
            payload = {
                "trade_id": str(row["trade_id"]),
                "order_id": str(row["order_id"]),
                "market_id": str(row["market_id"]),
                "token_id": str(row["token_id"]),
                "side": str(row["side"]),
                "quantity": str(row["quantity"]),
                "price": str(row["price"]),
                "status": str(row["status"]),
                "observed_at_ms": int(row["observed_at_ms"]),
            }
            payload_json = json.dumps(
                payload,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
                allow_nan=False,
            )
            connection.execute(
                """
                INSERT INTO polymarket_live_fills_v1
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    *payload.values(),
                    hashlib.sha256(payload_json.encode("ascii")).hexdigest(),
                ],
            )
        connection.execute("DROP TABLE polymarket_live_fills")
        connection.execute(
            "ALTER TABLE polymarket_live_fills_v1 RENAME TO polymarket_live_fills"
        )
        connection.execute(
            """
            UPDATE polymarket_live_metadata SET value = 'polymarket-live-ledger-v1'
            WHERE key = 'schema_version'
            """
        )
        connection.commit()
    finally:
        connection.close()

    migrated = PolymarketLiveOrderLedger(path)

    assert migrated.unverified_fill_accounting_count() == 1
    assert migrated.order_fill_evidence(
        prepared.expected_order_id
    ).all_active_fills_confirmed
    connection = sqlite3.connect(path)
    try:
        version = connection.execute(
            """
            SELECT value FROM polymarket_live_metadata
            WHERE key = 'schema_version'
            """
        ).fetchone()
        row = connection.execute(
            """
            SELECT role, accounting_state, fee_rate, fee_exponent, fee_quote
            FROM polymarket_live_fills
            """
        ).fetchone()
    finally:
        connection.close()
    assert version == ("polymarket-live-ledger-v3",)
    assert row == ("UNKNOWN", "UNKNOWN", "", 0, "")


def test_order_and_fill_snapshot_corruption_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "live.sqlite3"
    ledger = PolymarketLiveOrderLedger(path)
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    ledger.record_fill(_fill(intent, prepared.expected_order_id))
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "UPDATE polymarket_live_fills SET quantity = '9' WHERE order_id = ?",
            [prepared.expected_order_id],
        )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(PolymarketLiveError, match="fill snapshot hash"):
        ledger.owned_inventory()

    second_path = tmp_path / "orders.sqlite3"
    second = PolymarketLiveOrderLedger(second_path)
    second_prepared = _seed_live_order(second, venue, _intent(2))
    connection = sqlite3.connect(second_path)
    try:
        connection.execute(
            "UPDATE polymarket_live_orders SET state = 'filled' "
            "WHERE expected_order_id = ?",
            [second_prepared.expected_order_id],
        )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(PolymarketLiveError, match="order snapshot hash"):
        second.records()


@pytest.mark.parametrize(
    ("attribute", "value", "expected_error"),
    [
        ("geoblocked", True, "geoblocked"),
        ("closed_only", True, "closed_only"),
        ("protocol_version", 1, "unsupported_clob_protocol"),
        ("clock_skew_ms", 6_000, "clock_skew"),
    ],
)
def test_preflight_fails_closed_on_venue_safety_gates(
    tmp_path: Path,
    attribute: str,
    value: object,
    expected_error: str,
) -> None:
    venue = FakeVenue()
    setattr(venue, attribute, value)
    coordinator = PolymarketLiveCoordinator(
        venue,
        PolymarketLiveOrderLedger(tmp_path / "live.sqlite3"),
        risk_limits=RISK_LIMITS,
    )

    gate = coordinator.preflight()

    assert gate.can_open is False
    assert expected_error in gate.errors


def test_live_execution_requires_a_dedicated_wallet(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dedicated wallet"):
        PolymarketLiveCoordinator(
            FakeVenue(),
            PolymarketLiveOrderLedger(tmp_path / "live.sqlite3"),
            risk_limits=RISK_LIMITS,
            require_dedicated_wallet=False,
        )


def test_hard_risk_limits_block_stale_and_oversized_open_intents(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    coordinator = PolymarketLiveCoordinator(
        FakeVenue(),
        ledger,
        risk_limits=RISK_LIMITS,
    )
    stale = replace(
        _intent(),
        created_at_ms=int(time.time() * 1_000) - 31_000,
        expires_at_ms=int(time.time() * 1_000) + 30_000,
    )

    with pytest.raises(PolymarketLiveBlocked, match="execution TTL"):
        coordinator.submit(stale, tick_size=Decimal("0.01"), neg_risk=False)
    with pytest.raises(PolymarketLiveBlocked, match="quote ceiling"):
        coordinator.submit(
            _intent(quantity="20"),
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )

    assert ledger.records() == ()


@pytest.mark.parametrize(
    ("expires_after_ms", "signing_delay_ms", "expected_error"),
    (
        (120_000, RISK_LIMITS.maximum_intent_age_ms + 1, "execution TTL"),
        (1_000, 1_001, "already expired"),
    ),
)
def test_intent_is_rechecked_after_signing_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    expires_after_ms: int,
    signing_delay_ms: int,
    expected_error: str,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "signing-delay.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(
        venue,
        ledger,
        risk_limits=RISK_LIMITS,
    )
    clock_ms = [NOW_MS]
    monkeypatch.setattr(
        polymarket_live_module.time,
        "time",
        lambda: clock_ms[0] / 1_000,
    )
    prepare = venue.prepare_order

    def delayed_prepare(
        intent: PolymarketLiveOrderIntent,
        *,
        tick_size: Decimal,
        neg_risk: bool,
    ) -> PolymarketPreparedOrder:
        prepared = prepare(intent, tick_size=tick_size, neg_risk=neg_risk)
        clock_ms[0] += signing_delay_ms
        return prepared

    venue.prepare_order = delayed_prepare  # type: ignore[method-assign]
    intent = replace(_intent(), expires_at_ms=NOW_MS + expires_after_ms)

    with pytest.raises(PolymarketLiveBlocked, match=expected_error):
        coordinator.submit(
            intent,
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )

    assert ledger.records() == ()
    assert venue.submit_calls == 0


def test_aggregate_capital_at_risk_blocks_repeated_small_orders(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "aggregate-risk.sqlite3")
    venue = FakeVenue()
    limits = PolymarketLiveRiskLimits(
        maximum_order_quote=Decimal("1"),
        maximum_token_quantity=Decimal("20"),
        maximum_total_at_risk_quote=Decimal("1"),
        maximum_active_markets=1,
        maximum_intent_age_ms=30_000,
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=limits)
    parent = _intent(1)
    prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(_fill(parent, prepared.expected_order_id))
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            redeemable=False,
        ),
    )
    coordinator.reconcile()

    with pytest.raises(PolymarketLiveBlocked, match="capital-at-risk"):
        coordinator.submit(
            _intent(2),
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )

    assert venue.submit_calls == 0


def test_active_market_ceiling_blocks_cross_contract_accumulation(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "active-markets.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(
        venue,
        ledger,
        risk_limits=RISK_LIMITS,
    )
    parent = _intent(1)
    prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(_fill(parent, prepared.expected_order_id))
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            redeemable=False,
        ),
    )
    coordinator.reconcile()
    other_market = replace(
        _intent(2),
        market_id="0x" + "2" * 64,
        token_id="2" * 40,
    )

    with pytest.raises(PolymarketLiveBlocked, match="active-market ceiling"):
        coordinator.submit(
            other_market,
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )

    assert venue.submit_calls == 0


@pytest.mark.parametrize("field", ["funding_balance", "funding_allowance"])
def test_order_requires_sufficient_exact_asset_funding(
    tmp_path: Path,
    field: str,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / f"{field}.sqlite3")
    venue = FakeVenue()
    setattr(venue, field, Decimal("0.60"))
    coordinator = PolymarketLiveCoordinator(
        venue,
        ledger,
        risk_limits=RISK_LIMITS,
    )

    with pytest.raises(PolymarketLiveBlocked, match="balance or exchange allowance"):
        coordinator.submit(
            _intent(),
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )

    assert venue.submit_calls == 0
    assert ledger.records() == ()


def test_sell_cannot_be_created_without_bot_owned_parent() -> None:
    with pytest.raises(ValueError, match="must close bot-owned"):
        _intent(side="SELL")


def test_closing_order_requires_matching_confirmed_owned_inventory(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(
        venue,
        ledger,
        risk_limits=RISK_LIMITS,
    )

    with pytest.raises(PolymarketLiveBlocked, match="parent is not bot-owned"):
        coordinator.submit(
            _intent(2, side="SELL", closing_only=True),
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )

    parent = _intent(1)
    prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(_fill(parent, prepared.expected_order_id))
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            redeemable=False,
        ),
    )
    coordinator.reconcile()

    close = coordinator.submit(
        _intent(2, side="SELL", closing_only=True),
        tick_size=Decimal("0.01"),
        neg_risk=False,
    )

    assert close.intent.parent_intent_id == parent.intent_id
    assert close.intent.closing_only is True
    assert close.state == "live"


def test_owned_lots_bind_close_capacity_to_exact_parent(tmp_path: Path) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "parent-lots.sqlite3")
    venue = FakeVenue()
    first = _intent(1, quantity="0.4")
    second = _intent(2, quantity="1")
    first_prepared = _seed_live_order(ledger, venue, first)
    second_prepared = _seed_live_order(ledger, venue, second)
    ledger.record_fill(
        _fill(first, first_prepared.expected_order_id, quantity="0.4", seed=1)
    )
    ledger.record_fill(
        _fill(second, second_prepared.expected_order_id, quantity="1", seed=2)
    )
    for intent in (first, second):
        ledger.transition(
            intent.intent_id,
            expected_states=("live",),
            state="filled",
            observed_at_ms=NOW_MS + 10,
            remote_status="MATCHED",
            matched_quantity=intent.quantity,
        )
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1.4"),
            redeemable=False,
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    close = replace(
        _intent(3, quantity="0.5", side="SELL", closing_only=True),
        parent_intent_id=first.intent_id,
    )

    with pytest.raises(PolymarketLiveBlocked, match="unreserved bot-owned lot"):
        coordinator.submit(close, tick_size=Decimal("0.01"), neg_risk=False)

    assert ledger.owned_lots() == (
        PolymarketOwnedLot(
            parent_intent_id=first.intent_id,
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("0.4"),
            reserved_close_quantity=Decimal("0"),
            provisional=False,
        ),
        PolymarketOwnedLot(
            parent_intent_id=second.intent_id,
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            reserved_close_quantity=Decimal("0"),
            provisional=False,
        ),
    )


def test_open_close_reserves_parent_lot_and_cancellation_releases_it(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "close-reservation.sqlite3")
    venue = FakeVenue()
    parent = _intent(1)
    prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(_fill(parent, prepared.expected_order_id))
    ledger.transition(
        parent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 10,
        remote_status="MATCHED",
        matched_quantity=Decimal("1"),
    )
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            redeemable=False,
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    first_close = replace(
        _intent(2, quantity="0.6", side="SELL", closing_only=True),
        parent_intent_id=parent.intent_id,
    )

    submitted = coordinator.submit(
        first_close,
        tick_size=Decimal("0.01"),
        neg_risk=False,
    )
    lot = ledger.owned_lots()[0]
    assert lot.reserved_close_quantity == Decimal("0.6")
    assert lot.available_quantity == Decimal("0.4")

    second_close = replace(
        _intent(3, quantity="0.5", side="SELL", closing_only=True),
        parent_intent_id=parent.intent_id,
    )
    with pytest.raises(PolymarketLiveBlocked, match="unreserved bot-owned lot"):
        coordinator.submit(
            second_close,
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )

    ledger.transition(
        submitted.intent.intent_id,
        expected_states=("live",),
        state="cancelled",
        observed_at_ms=NOW_MS + 20,
        remote_status="CANCELED",
    )
    assert ledger.owned_lots()[0].available_quantity == Decimal("1")


def test_partial_close_fill_is_provisional_and_reserves_only_remainder(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "partial-close-lot.sqlite3")
    venue = FakeVenue()
    parent = _intent(1)
    parent_prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(_fill(parent, parent_prepared.expected_order_id))
    ledger.transition(
        parent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 10,
        remote_status="MATCHED",
        matched_quantity=Decimal("1"),
    )
    close = replace(
        _intent(2, quantity="0.6", side="SELL", closing_only=True),
        parent_intent_id=parent.intent_id,
    )
    close_prepared = _seed_live_order(ledger, venue, close)
    ledger.record_fill(
        _fill(
            close,
            close_prepared.expected_order_id,
            quantity="0.2",
            seed=2,
            status="MATCHED",
        )
    )

    provisional = ledger.owned_lots()[0]
    assert provisional.quantity == Decimal("0.8")
    assert provisional.reserved_close_quantity == Decimal("0.4")
    assert provisional.provisional is True
    assert provisional.available_quantity == Decimal("0")

    ledger.record_fill(
        _fill(
            close,
            close_prepared.expected_order_id,
            quantity="0.2",
            seed=2,
            status="CONFIRMED",
        )
    )
    confirmed = ledger.owned_lots()[0]
    assert confirmed.quantity == Decimal("0.8")
    assert confirmed.reserved_close_quantity == Decimal("0.4")
    assert confirmed.provisional is False
    assert confirmed.available_quantity == Decimal("0.4")


def test_owned_close_uses_fresh_polymarket_quote_for_exact_parent_lot(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "owned-close.sqlite3")
    venue = FakeVenue()
    parent = _intent(1, quantity="5")
    prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(_fill(parent, prepared.expected_order_id, quantity="5"))
    ledger.transition(
        parent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 10,
        remote_status="MATCHED",
        matched_quantity=Decimal("5"),
    )
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("5"),
            redeemable=False,
        ),
    )
    observed = int(time.time() * 1_000)
    venue.close_quotes = [
        PolymarketCloseQuote(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("5"),
            limit_price=Decimal("0.47"),
            average_price=Decimal("0.47"),
            fee_quote=Decimal("0.08719"),
            net_quote=Decimal("2.26281"),
            fee_rate=Decimal("0.07"),
            fee_exponent=1,
            tick_size=Decimal("0.01"),
            minimum_order_size=Decimal("5"),
            neg_risk=True,
            source_time_ms=observed - 20,
            observed_at_ms=observed,
            book_payload_sha256="b" * 64,
        )
    ]
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    closes = coordinator.submit_owned_close_orders(maximum_book_age_ms=500)

    assert venue.close_quote_calls == [(MARKET_ID, TOKEN_ID, Decimal("5"), 500)]
    assert len(closes) == 1
    close = closes[0]
    assert close.intent.side == "SELL"
    assert close.intent.closing_only is True
    assert close.intent.parent_intent_id == parent.intent_id
    assert close.intent.quantity == Decimal("5")
    assert close.intent.limit_price == Decimal("0.47")
    assert close.intent.fee_reserve_quote == Decimal("0.08719")
    assert close.intent.order_type == "FAK"
    assert close.state == "live"


@pytest.mark.parametrize(
    "outcome", ["late-discovery", "late-quote", "late-wire", "late-ack"]
)
def test_stop_reduction_preserves_only_dispatches_started_before_cutoff(
    tmp_path, monkeypatch, outcome
):
    from simple_ai_trading.polymarket_live_stop import stop_owned_polymarket_exposure
    from simple_ai_trading.polymarket_order_dispatch import current_order_dispatch
    from simple_ai_trading.polymarket_runtime_control import PolymarketRuntimeControl
    from simple_ai_trading.polymarket_stop_budget import budgeted_stop_read

    path = tmp_path / "owned-stop-reduction.sqlite3"
    control = PolymarketRuntimeControl(path)
    control.provision_storage()
    ledger = PolymarketLiveOrderLedger(path)
    venue = FakeVenue()
    for seed in (1, 2):
        parent = _intent(seed, quantity="5")
        prepared = _seed_live_order(ledger, venue, parent)
        ledger.record_fill(
            _fill(parent, prepared.expected_order_id, seed=seed, quantity="5")
        )
        ledger.transition(
            parent.intent_id,
            expected_states=("live",),
            state="filled",
            observed_at_ms=NOW_MS + 10,
            remote_status="MATCHED",
            matched_quantity=Decimal("5"),
        )
    venue.remote_positions = (
        PolymarketRemotePosition(MARKET_ID, TOKEN_ID, Decimal("10"), False),
    )
    observed = int(time.time() * 1_000)
    venue.close_quotes = [
        PolymarketCloseQuote(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("5"),
            limit_price=Decimal("0.47"),
            average_price=Decimal("0.47"),
            fee_quote=Decimal("0.08719"),
            net_quote=Decimal("2.26281"),
            fee_rate=Decimal("0.07"),
            fee_exponent=1,
            tick_size=Decimal("0.01"),
            minimum_order_size=Decimal("5"),
            neg_risk=True,
            source_time_ms=observed - 20,
            observed_at_ms=observed,
            book_payload_sha256="b" * 64,
        )
    ]
    tick = [100.0]
    reads = []
    sent = []

    def clock():
        return tick[0]

    if outcome == "late-discovery":
        open_orders = venue.open_orders

        def delayed_open_orders():
            with budgeted_stop_read(None) as deadline:
                assert deadline == 101.0
                reads.append("open-orders")
                if len(reads) == 2:
                    tick[0] += 1
                return open_orders()

        monkeypatch.setattr(venue, "open_orders", delayed_open_orders)

    if outcome == "late-quote":
        close_quote = venue.close_quote

        def delayed_quote(**kwargs):
            with budgeted_stop_read(None) as deadline:
                assert deadline == 101.0
                result = close_quote(**kwargs)
                tick[0] += 1
                return result

        monkeypatch.setattr(venue, "close_quote", delayed_quote)

    def dispatch(prepared):
        admission = current_order_dispatch()
        assert admission is not None
        if outcome == "late-wire":
            tick[0] += 1
        admission.assert_current()
        admission.begin_transmission()
        sent.append(prepared.intent.intent_id)
        assert outcome == "late-ack"
        tick[0] += 1

    venue.before_submit = dispatch
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)
    payload, status = stop_owned_polymarket_exposure(
        coordinator=coordinator,
        ledger=ledger,
        timeout_seconds=1,
        monotonic=clock,
        runtime_control=control,
    )

    assert status == 2 and payload["reason"] == "stop_timeout"
    assert payload["submitted_close_intent_ids"] == sent
    assert payload["remaining_owned_quantity"] == "10"
    closes = [record for record in ledger.records() if record.intent.closing_only]
    if outcome == "late-ack":
        assert len(sent) == 1 and len(closes) == 1
        assert closes[0].state == "live"
    elif outcome == "late-wire":
        assert sent == [] and len(closes) == 1
        assert closes[0].state == "rejected"
        assert closes[0].failure_code == "admission_revoked_before_http_dispatch"
    else:
        assert sent == [] and closes == []
    assert len(venue.close_quote_calls) == (0 if outcome == "late-discovery" else 1)


@pytest.mark.parametrize("source_revoked", [False, True])
def test_targeted_close_binds_exact_parent_quantity_and_policy_hash(
    tmp_path: Path,
    source_revoked: bool,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "targeted-close.sqlite3")
    venue = FakeVenue()
    parent = _intent(1, quantity="5")
    prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(_fill(parent, prepared.expected_order_id, quantity="5"))
    ledger.transition(
        parent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 10,
        remote_status="MATCHED",
        matched_quantity=Decimal("5"),
    )
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("5"),
            redeemable=False,
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    def assert_source_admission() -> None:
        if source_revoked:
            raise PolymarketLiveBlocked("public source changed")

    request = {
        "parent_intent_id": parent.intent_id,
        "quantity": Decimal("2"),
        "action_binding_sha256": "b" * 64,
        "maximum_book_age_ms": 500,
        "source_admission_check": assert_source_admission,
    }
    if source_revoked:
        with pytest.raises(PolymarketLiveBlocked, match="public source changed"):
            coordinator.submit_owned_close_order(**request)
        assert venue.submit_calls == 0
        assert len(ledger.records()) == 1
        return

    record, quote = coordinator.submit_owned_close_order(**request)

    assert venue.close_quote_calls == [(MARKET_ID, TOKEN_ID, Decimal("2"), 500)]
    assert record.intent.intent_id.startswith("policy-close-")
    assert record.intent.parent_intent_id == parent.intent_id
    assert record.intent.quantity == Decimal("2")
    assert record.intent.closing_only is True
    assert quote.quantity == Decimal("2")


def test_targeted_close_never_exceeds_exact_owned_parent(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "targeted-close-bound.sqlite3")
    venue = FakeVenue()
    parent = _intent(1, quantity="1")
    prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(_fill(parent, prepared.expected_order_id, quantity="1"))
    ledger.transition(
        parent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 10,
        remote_status="MATCHED",
        matched_quantity=Decimal("1"),
    )
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("1"),
            redeemable=False,
        ),
    )
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveBlocked, match="confirmed unreserved"):
        coordinator.submit_owned_close_order(
            parent_intent_id=parent.intent_id,
            quantity=Decimal("1.000001"),
            action_binding_sha256="b" * 64,
        )

    assert venue.close_quote_calls == []
    assert venue.submit_calls == 0


def test_owned_close_rejects_stale_or_mismatched_quote_without_signing(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "bad-close-quote.sqlite3")
    venue = FakeVenue()
    parent = _intent(1, quantity="5")
    prepared = _seed_live_order(ledger, venue, parent)
    ledger.record_fill(_fill(parent, prepared.expected_order_id, quantity="5"))
    ledger.transition(
        parent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 10,
        remote_status="MATCHED",
        matched_quantity=Decimal("5"),
    )
    venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("5"),
            redeemable=False,
        ),
    )
    observed = int(time.time() * 1_000)
    venue.close_quotes = [
        PolymarketCloseQuote(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("5"),
            limit_price=Decimal("0.47"),
            average_price=Decimal("0.47"),
            fee_quote=Decimal("0"),
            net_quote=Decimal("2.35"),
            fee_rate=Decimal("0"),
            fee_exponent=1,
            tick_size=Decimal("0.01"),
            minimum_order_size=Decimal("5"),
            neg_risk=False,
            source_time_ms=observed - 2_000,
            observed_at_ms=observed,
            book_payload_sha256="c" * 64,
        )
    ]
    coordinator = PolymarketLiveCoordinator(venue, ledger, risk_limits=RISK_LIMITS)

    with pytest.raises(PolymarketLiveBlocked, match="freshness"):
        coordinator.submit_owned_close_orders(maximum_book_age_ms=500)

    assert venue.submit_calls == 0


def test_owned_close_validates_bounds_gate_prior_orders_and_provisional_lots(
    tmp_path: Path,
) -> None:
    empty = PolymarketLiveCoordinator(
        FakeVenue(),
        PolymarketLiveOrderLedger(tmp_path / "empty-close.sqlite3"),
        risk_limits=RISK_LIMITS,
    )
    with pytest.raises(ValueError, match="maximum_book_age_ms"):
        empty.submit_owned_close_orders(maximum_book_age_ms=99)

    foreign_venue = FakeVenue()
    foreign_venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id="2" * 40,
            quantity=Decimal("1"),
            redeemable=False,
        ),
    )
    foreign = PolymarketLiveCoordinator(
        foreign_venue,
        PolymarketLiveOrderLedger(tmp_path / "foreign-close.sqlite3"),
        risk_limits=RISK_LIMITS,
    )
    with pytest.raises(PolymarketLiveBlocked, match="foreign_positions"):
        foreign.submit_owned_close_orders()

    open_ledger = PolymarketLiveOrderLedger(tmp_path / "open-close.sqlite3")
    open_venue = FakeVenue()
    open_intent = _intent()
    open_prepared = _seed_live_order(open_ledger, open_venue, open_intent)
    open_venue.open = (_remote_order(open_intent, open_prepared.expected_order_id),)
    open_coordinator = PolymarketLiveCoordinator(
        open_venue,
        open_ledger,
        risk_limits=RISK_LIMITS,
    )
    with pytest.raises(PolymarketLiveBlocked, match="prior bot orders"):
        open_coordinator.submit_owned_close_orders()

    provisional_ledger = PolymarketLiveOrderLedger(
        tmp_path / "provisional-close.sqlite3"
    )
    provisional_venue = FakeVenue()
    parent = _intent(1, quantity="5")
    prepared = _seed_live_order(provisional_ledger, provisional_venue, parent)
    provisional_ledger.record_fill(
        _fill(
            parent,
            prepared.expected_order_id,
            quantity="5",
            status="MATCHED",
        )
    )
    provisional_ledger.transition(
        parent.intent_id,
        expected_states=("live",),
        state="filled",
        observed_at_ms=NOW_MS + 10,
        remote_status="MATCHED",
        matched_quantity=Decimal("5"),
    )
    provisional_venue.remote_positions = (
        PolymarketRemotePosition(
            market_id=MARKET_ID,
            token_id=TOKEN_ID,
            quantity=Decimal("5"),
            redeemable=False,
        ),
    )
    provisional = PolymarketLiveCoordinator(
        provisional_venue,
        provisional_ledger,
        risk_limits=RISK_LIMITS,
    )
    with pytest.raises(PolymarketLiveBlocked, match="confirmed unreserved"):
        provisional.submit_owned_close_orders()


def test_reserving_same_intent_id_with_different_order_hash_is_blocked(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "intent-rebind.sqlite3")
    venue = FakeVenue()
    prepared = venue.prepare_order(
        _intent(),
        tick_size=Decimal("0.01"),
        neg_risk=False,
    )
    ledger.reserve(prepared, observed_at_ms=NOW_MS)

    with pytest.raises(PolymarketLiveBlocked, match="bound differently"):
        ledger.reserve(
            replace(prepared, expected_order_id=_order_id(999)),
            observed_at_ms=NOW_MS + 1,
        )


def test_runtime_guard_requires_fresh_stream_for_open_but_not_owned_close() -> None:
    clock = [0]
    guard = PolymarketLiveRuntimeGuard(
        maximum_stream_age_ms=15_000,
        maximum_reconciliation_age_ms=30_000,
        monotonic_ns=lambda: clock[0],
    )
    clean = PolymarketReconciliation(
        ok=True,
        can_open=True,
        can_close=True,
        foreign_order_ids=(),
        foreign_position_token_ids=(),
        missing_position_token_ids=(),
        blocking_intent_ids=(),
        errors=(),
    )
    guard.note_reconciliation(clean)

    with pytest.raises(PolymarketLiveBlocked, match="user stream"):
        guard.assert_submission_allowed(closing_only=False)
    guard.assert_submission_allowed(closing_only=True)

    guard.note_stream_liveness()
    guard.note_reconciliation(
        clean,
        checkpoint=guard.reconciliation_checkpoint(),
    )
    guard.assert_submission_allowed(closing_only=False)
    clock[0] = 16_000_000_000

    with pytest.raises(PolymarketLiveBlocked, match="user stream"):
        guard.assert_submission_allowed(closing_only=False)
    guard.assert_submission_allowed(closing_only=True)


def test_runtime_guard_requires_post_connect_reconciliation() -> None:
    guard = PolymarketLiveRuntimeGuard()
    clean = PolymarketReconciliation(
        ok=True,
        can_open=True,
        can_close=True,
        foreign_order_ids=(),
        foreign_position_token_ids=(),
        missing_position_token_ids=(),
        blocking_intent_ids=(),
        errors=(),
    )
    checkpoint = guard.reconciliation_checkpoint()
    guard.note_reconciliation(clean, checkpoint=checkpoint)
    guard.note_stream_liveness()

    with pytest.raises(PolymarketLiveBlocked, match="reconciliation is stale"):
        guard.assert_submission_allowed(closing_only=False)
    guard.note_reconciliation(clean, checkpoint=checkpoint)
    with pytest.raises(PolymarketLiveBlocked, match="reconciliation is stale"):
        guard.assert_submission_allowed(closing_only=True)

    guard.note_reconciliation(
        clean,
        checkpoint=guard.reconciliation_checkpoint(),
    )
    guard.assert_submission_allowed(closing_only=False)
    guard.assert_submission_allowed(closing_only=True)


def test_runtime_guard_requires_post_reconnect_reconciliation() -> None:
    guard = PolymarketLiveRuntimeGuard()
    clean = PolymarketReconciliation(
        ok=True,
        can_open=True,
        can_close=True,
        foreign_order_ids=(),
        foreign_position_token_ids=(),
        missing_position_token_ids=(),
        blocking_intent_ids=(),
        errors=(),
    )
    guard.note_stream_liveness()
    guard.note_reconciliation(
        clean,
        checkpoint=guard.reconciliation_checkpoint(),
    )
    stale_checkpoint = guard.reconciliation_checkpoint()
    guard.note_stream_disconnected("network_loss")
    guard.note_stream_liveness()
    guard.note_reconciliation(clean, checkpoint=stale_checkpoint)

    with pytest.raises(PolymarketLiveBlocked, match="reconciliation is stale"):
        guard.assert_submission_allowed(closing_only=False)
    with pytest.raises(PolymarketLiveBlocked, match="reconciliation is stale"):
        guard.assert_submission_allowed(closing_only=True)


def test_coordinator_rejects_reconciliation_that_straddles_reconnect(
    tmp_path: Path,
) -> None:
    guard = PolymarketLiveRuntimeGuard()
    venue = FakeVenue()
    coordinator = PolymarketLiveCoordinator(
        venue,
        PolymarketLiveOrderLedger(tmp_path / "stream-epoch-race.sqlite3"),
        risk_limits=RISK_LIMITS,
        runtime_authority=guard,
    )
    guard.note_stream_liveness()
    coordinator.reconcile()
    guard.assert_submission_allowed(closing_only=False)

    def reconnect_during_reconciliation() -> None:
        guard.note_stream_disconnected("network_loss")
        guard.note_stream_liveness()

    venue.before_open_orders = reconnect_during_reconciliation
    result = coordinator.reconcile()

    assert result.ok is True
    assert guard.snapshot().soft_fault == "reconciliation_superseded_by_stream_epoch"
    with pytest.raises(PolymarketLiveBlocked, match="reconciliation is stale"):
        guard.assert_submission_allowed(closing_only=False)
    with pytest.raises(PolymarketLiveBlocked, match="reconciliation is stale"):
        guard.assert_submission_allowed(closing_only=True)


def test_stopped_runtime_ignores_late_reconciliation() -> None:
    guard = PolymarketLiveRuntimeGuard()
    checkpoint = guard.reconciliation_checkpoint()
    guard.mark_stopped()
    terminal = guard.snapshot()
    guard.note_reconciliation(
        PolymarketReconciliation(
            ok=True,
            can_open=True,
            can_close=True,
            foreign_order_ids=(),
            foreign_position_token_ids=(),
            missing_position_token_ids=(),
            blocking_intent_ids=(),
            errors=(),
        ),
        checkpoint=checkpoint,
    )
    assert guard.snapshot() == terminal
    guard.note_reconciliation_failure("synthetic_late_failure", checkpoint=checkpoint)
    assert guard.snapshot() == terminal


def test_runtime_hard_fault_blocks_open_and_close() -> None:
    guard = PolymarketLiveRuntimeGuard()
    guard.note_stream_liveness()
    guard.note_reconciliation(
        PolymarketReconciliation(
            ok=True,
            can_open=True,
            can_close=True,
            foreign_order_ids=(),
            foreign_position_token_ids=(),
            missing_position_token_ids=(),
            blocking_intent_ids=(),
            errors=(),
        )
    )
    guard.note_hard_fault("foreign_order_stream_event")

    with pytest.raises(PolymarketLiveBlocked, match="hard faults"):
        guard.assert_submission_allowed(closing_only=False)
    with pytest.raises(PolymarketLiveBlocked, match="hard faults"):
        guard.assert_submission_allowed(closing_only=True)


def test_coordinator_runtime_authority_blocks_network_submission_until_live(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    guard = PolymarketLiveRuntimeGuard()
    coordinator = PolymarketLiveCoordinator(
        venue,
        ledger,
        risk_limits=RISK_LIMITS,
        runtime_authority=guard,
    )

    with pytest.raises(PolymarketLiveBlocked, match="user stream"):
        coordinator.submit(
            _intent(),
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )
    assert venue.submit_calls == 0
    guard.note_stream_liveness()

    record = coordinator.submit(
        _intent(),
        tick_size=Decimal("0.01"),
        neg_risk=False,
    )

    assert record.state == "live"
    assert venue.submit_calls == 1


def test_durable_stop_is_ordered_after_final_network_dispatch(
    tmp_path: Path,
) -> None:
    path = tmp_path / "live.sqlite3"
    ledger = PolymarketLiveOrderLedger(path)
    venue = FakeVenue()
    control = PolymarketRuntimeControl(path)
    control.provision_storage()
    assert control.complete_stale_stop(exposure_closed=True)
    lease = control.acquire(owner_process_id=101)
    guard = PolymarketLiveRuntimeGuard(
        opening_interlock=PolymarketRuntimeLeaseInterlock(control, lease)
    )
    coordinator = PolymarketLiveCoordinator(
        venue,
        ledger,
        risk_limits=RISK_LIMITS,
        runtime_authority=guard,
    )
    guard.note_stream_liveness()
    coordinator.preflight()
    stop_started = Event()
    stop_finished = Event()
    stopper: Thread | None = None

    def request_stop() -> None:
        stop_started.set()
        control.request_stop(reason="operator_stop")
        stop_finished.set()

    def before_submit(_prepared: PolymarketPreparedOrder) -> None:
        nonlocal stopper
        stopper = Thread(target=request_stop)
        stopper.start()
        assert stop_started.wait(timeout=5)
        assert not stop_finished.wait(timeout=0.1)

    venue.before_submit = before_submit
    record = coordinator.submit(
        _intent(),
        tick_size=Decimal("0.01"),
        neg_risk=False,
    )
    assert stopper is not None
    stopper.join(timeout=5)

    assert record.state == "live"
    assert not stopper.is_alive()
    assert stop_finished.is_set()
    assert control.snapshot().state == "stop_requested"
    calls = venue.submit_calls
    with pytest.raises(PolymarketLiveBlocked, match="does not permit"):
        coordinator.submit(
            _intent(seed=2),
            tick_size=Decimal("0.01"),
            neg_risk=False,
        )
    assert venue.submit_calls == calls


def test_user_stream_applies_only_exact_owned_order_and_fill_events(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    guard = PolymarketLiveRuntimeGuard()
    consumer = PolymarketUserStreamConsumer(ledger, guard)
    timestamp = str(int(time.time()))
    order_event = {
        "event_type": "order",
        "type": "UPDATE",
        "id": prepared.expected_order_id,
        "market": MARKET_ID,
        "asset_id": TOKEN_ID,
        "side": "BUY",
        "original_size": "1",
        "size_matched": "0.25",
        "timestamp": timestamp,
    }
    trade_event = {
        "event_type": "trade",
        "type": "TRADE",
        "id": "stream-trade-0001",
        "taker_order_id": prepared.expected_order_id,
        "market": MARKET_ID,
        "asset_id": TOKEN_ID,
        "side": "BUY",
        "size": "0.25",
        "price": "0.50",
        "status": "CONFIRMED",
        "last_update": timestamp,
        "trader_side": "TAKER",
        "fee_rate_bps": "0",
        "transaction_hash": "0x" + "d" * 64,
        "maker_orders": [],
    }

    assert consumer.handle(json.dumps(order_event)) == 1
    assert consumer.handle(json.dumps(trade_event)) == 1

    record = ledger.record(intent.intent_id)
    evidence = ledger.order_fill_evidence(prepared.expected_order_id)
    assert record.state == "partial"
    assert record.matched_quantity == Decimal("0.25")
    assert evidence.quantity == Decimal("0.25")
    assert evidence.all_active_fills_confirmed is True
    assert ledger.unverified_fill_accounting_count() == 1
    assert guard.snapshot().hard_faults == ()


@pytest.mark.parametrize("status", ["DELAYED", "UNMATCHED"])
def test_user_stream_keeps_documented_nonterminal_order_status_open(
    tmp_path: Path,
    status: str,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / f"{status.lower()}.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    guard = PolymarketLiveRuntimeGuard()
    consumer = PolymarketUserStreamConsumer(ledger, guard)
    event = {
        "event_type": "order",
        "type": "UPDATE",
        "status": status,
        "id": prepared.expected_order_id,
        "market": MARKET_ID,
        "asset_id": TOKEN_ID,
        "side": "BUY",
        "original_size": "1",
        "size_matched": "0",
        "timestamp": str(int(time.time())),
    }

    assert consumer.handle(json.dumps(event)) == 1

    record = ledger.record(intent.intent_id)
    assert record.state == "live"
    assert record.remote_status == status
    assert record.blocks_new_exposure is True
    assert guard.snapshot().hard_faults == ()


@pytest.mark.parametrize(
    ("event_type", "status", "expected_fault"),
    [
        ("UPDATE", "FUTURE_STATUS", "owned_order_stream_unsupported_status"),
        ("UPDATE", "CANCELED", "owned_order_stream_event_status_mismatch"),
        ("CANCELLATION", "LIVE", "owned_order_stream_event_status_mismatch"),
    ],
)
def test_user_stream_fails_closed_on_invalid_order_status_semantics(
    tmp_path: Path,
    event_type: str,
    status: str,
    expected_fault: str,
) -> None:
    ledger = PolymarketLiveOrderLedger(
        tmp_path / f"{event_type.lower()}-{status.lower()}.sqlite3"
    )
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    guard = PolymarketLiveRuntimeGuard()
    consumer = PolymarketUserStreamConsumer(ledger, guard)
    event = {
        "event_type": "order",
        "type": event_type,
        "status": status,
        "id": prepared.expected_order_id,
        "market": MARKET_ID,
        "asset_id": TOKEN_ID,
        "side": "BUY",
        "original_size": "1",
        "size_matched": "0",
        "timestamp": str(int(time.time())),
    }

    assert consumer.handle(json.dumps(event)) == 1

    record = ledger.record(intent.intent_id)
    assert record.state == "live"
    assert record.remote_status == "LIVE"
    assert guard.snapshot().hard_faults == (expected_fault,)


def test_user_stream_accepts_matched_not_broadcasted_until_finality(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "matched-not-broadcast.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    guard = PolymarketLiveRuntimeGuard()
    consumer = PolymarketUserStreamConsumer(ledger, guard)
    event = {
        "event_type": "trade",
        "type": "TRADE",
        "id": "stream-trade-prebroadcast-0001",
        "taker_order_id": prepared.expected_order_id,
        "market": MARKET_ID,
        "asset_id": TOKEN_ID,
        "side": "BUY",
        "size": "0.25",
        "price": "0.50",
        "status": "TRADE_STATUS_MATCHED_NOT_BROADCASTED",
        "last_update": str(int(time.time())),
        "trader_side": "TAKER",
        "fee_rate_bps": "0",
        "transaction_hash": None,
        "maker_orders": [],
    }

    assert consumer.handle(json.dumps(event)) == 1

    evidence = ledger.order_fill_evidence(prepared.expected_order_id)
    assert evidence.quantity == Decimal("0.25")
    assert evidence.has_active_fills is True
    assert evidence.all_active_fills_confirmed is False
    assert guard.snapshot().hard_faults == ()


def test_user_stream_cancellation_with_unresolved_match_remains_blocking(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "matched-cancel.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    guard = PolymarketLiveRuntimeGuard()
    consumer = PolymarketUserStreamConsumer(ledger, guard)
    cancellation = {
        "event_type": "order",
        "type": "CANCELLATION",
        "id": prepared.expected_order_id,
        "market": MARKET_ID,
        "asset_id": TOKEN_ID,
        "side": "BUY",
        "original_size": "1",
        "size_matched": "0.25",
        "timestamp": str(int(time.time())),
    }

    assert consumer.handle(json.dumps(cancellation)) == 1

    record = ledger.record(intent.intent_id)
    assert record.state == "matched_pending"
    assert record.blocks_new_exposure is True
    assert record.matched_quantity == Decimal("0.25")
    assert guard.snapshot().hard_faults == ()


def test_user_stream_cancellation_closes_only_after_exact_confirmed_fill(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "confirmed-cancel.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    ledger.record_fill(
        _fill(
            intent,
            prepared.expected_order_id,
            quantity="0.25",
            status="CONFIRMED",
        )
    )
    guard = PolymarketLiveRuntimeGuard()
    consumer = PolymarketUserStreamConsumer(ledger, guard)
    cancellation = {
        "event_type": "order",
        "type": "CANCELLATION",
        "id": prepared.expected_order_id,
        "market": MARKET_ID,
        "asset_id": TOKEN_ID,
        "side": "BUY",
        "original_size": "1",
        "size_matched": "0.25",
        "timestamp": str(int(time.time())),
    }

    assert consumer.handle(json.dumps(cancellation)) == 1

    record = ledger.record(intent.intent_id)
    assert record.state == "filled"
    assert record.matched_quantity == Decimal("0.25")
    assert guard.snapshot().hard_faults == ()


def test_user_stream_never_regresses_owned_matched_quantity(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "regressed-match.sqlite3")
    venue = FakeVenue()
    intent = _intent()
    prepared = _seed_live_order(ledger, venue, intent)
    ledger.transition(
        intent.intent_id,
        expected_states=("live",),
        state="partial",
        observed_at_ms=NOW_MS + 2,
        remote_status="UPDATE",
        matched_quantity=Decimal("0.50"),
    )
    guard = PolymarketLiveRuntimeGuard()
    consumer = PolymarketUserStreamConsumer(ledger, guard)
    regressed = {
        "event_type": "order",
        "type": "UPDATE",
        "id": prepared.expected_order_id,
        "market": MARKET_ID,
        "asset_id": TOKEN_ID,
        "side": "BUY",
        "original_size": "1",
        "size_matched": "0.25",
        "timestamp": str(int(time.time())),
    }

    assert consumer.handle(json.dumps(regressed)) == 1

    record = ledger.record(intent.intent_id)
    assert record.state == "partial"
    assert record.matched_quantity == Decimal("0.50")
    assert guard.snapshot().hard_faults == (
        "owned_order_stream_matched_quantity_regressed",
    )


def test_foreign_user_stream_event_latches_without_touching_ledger(
    tmp_path: Path,
) -> None:
    ledger = PolymarketLiveOrderLedger(tmp_path / "live.sqlite3")
    guard = PolymarketLiveRuntimeGuard()
    consumer = PolymarketUserStreamConsumer(ledger, guard)
    foreign = {
        "event_type": "order",
        "type": "PLACEMENT",
        "id": _order_id(99),
        "market": MARKET_ID,
        "asset_id": TOKEN_ID,
        "side": "BUY",
        "original_size": "1",
        "size_matched": "0",
        "timestamp": str(int(time.time())),
    }

    assert consumer.handle(json.dumps(foreign)) == 1

    assert ledger.records() == ()
    assert guard.snapshot().hard_faults == ("foreign_order_stream_event",)
