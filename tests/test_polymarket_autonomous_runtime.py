from __future__ import annotations

import ast
import asyncio
from dataclasses import replace
from decimal import Decimal, localcontext
import inspect
import json
import os
from pathlib import Path
import sys
from threading import Event
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from polymarket_live_support import build_polymarket_live_promotion_fixture
from polymarket_worker_support import isolated_worker_script
from test_polymarket_live import FakeVenue, _confirmed_admission_parent
import simple_ai_trading.polymarket_autonomous_runtime as runtime_module
import simple_ai_trading.polymarket_market_discovery as discovery_module
from simple_ai_trading.polymarket import (
    PolymarketFeeSchedule,
    PolymarketFifteenMinuteMarket,
    PolymarketFiveMinuteMarket,
)
from simple_ai_trading.polymarket_autonomous import (
    PolymarketAutonomousLockProposal,
    PolymarketAutonomousOpenProposal,
    PolymarketAutonomousReduceProposal,
)
from simple_ai_trading.polymarket_autonomous_runtime import (
    PolymarketAutonomousDecision,
    PolymarketAutonomousSupervisor,
)
from simple_ai_trading.polymarket_live import (
    PolymarketLedgerRevision,
    PolymarketLiveBlocked,
    PolymarketLiveOrderLedger,
    PolymarketWalletCapitalShortfall,
)
from simple_ai_trading.polymarket_live_risk import PolymarketLiveRiskState
from simple_ai_trading.polymarket_live_runtime import PolymarketLiveRuntimeGuard
from simple_ai_trading.polymarket_runtime_control import (
    PolymarketRuntimeControl,
    PolymarketRuntimeControlService,
    PolymarketRuntimeLeaseInterlock,
)
from simple_ai_trading.polymarket_live_promotion import (
    VerifiedPolymarketLivePromotion,
    load_polymarket_live_promotion,
)
from simple_ai_trading.polymarket_live_qualification import (
    VerifiedPolymarketLifecycleQualification,
)


EVENT_START_MS = 1_800_000_000_000
EVENT_END_MS = EVENT_START_MS + 300_000
NOW_MS = EVENT_START_MS + 120_000
MARKET_ID = "0x" + "1" * 64
NEXT_MARKET_ID = "0x" + "2" * 64
OWNED_MARKET_ID = "0x" + "3" * 64
TOKEN_ID = "1" * 40
DOWN_TOKEN_ID = "2" * 40


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def _promotion(
    root: Path,
    *,
    market_variant: str = "fiveminute",
) -> VerifiedPolymarketLivePromotion:
    payload = build_polymarket_live_promotion_fixture(
        root,
        now_ms=NOW_MS,
        market_variant=market_variant,
        created_at_ms=NOW_MS - 86_400_000,
    )
    promotion_path = root / "promotion.json"
    promotion_path.write_text(_canonical(payload), encoding="ascii")
    return load_polymarket_live_promotion(
        promotion_path,
        evidence_root=root,
        require_live_authority=True,
        observed_at_ms=NOW_MS,
    )


def _market(
    *,
    condition_id: str = MARKET_ID,
    start_ms: int = EVENT_START_MS,
    horizon_minutes: int = 5,
) -> PolymarketFiveMinuteMarket:
    market_type = (
        PolymarketFiveMinuteMarket
        if horizon_minutes == 5
        else PolymarketFifteenMinuteMarket
    )
    return market_type(
        asset="BTC",
        market_id="123",
        condition_id=condition_id,
        slug=(
            f"btc-updown-5m-{start_ms // 1000}"
            if horizon_minutes == 5
            else f"btc-updown-15m-{start_ms // 1000}"
        ),
        question="Bitcoin Up or Down",
        event_start_ms=start_ms,
        end_ms=start_ms + horizon_minutes * 60_000,
        up_token_id=TOKEN_ID,
        down_token_id=DOWN_TOKEN_ID,
        tick_size=Decimal("0.01"),
        minimum_order_size=Decimal("5"),
        fee_schedule=PolymarketFeeSchedule(
            enabled=True,
            rate=Decimal("0.25"),
            exponent=2,
            taker_only=True,
            rebate_rate=Decimal("0"),
        ),
        liquidity_quote=Decimal("10000"),
        volume_quote=Decimal("100000"),
        resolution_source="https://www.binance.com/en/price/bitcoin",
        gamma_payload_sha256="4" * 64,
        gamma_payload_json="{}",
    )


def _proposal(
    promotion: VerifiedPolymarketLivePromotion,
) -> PolymarketAutonomousOpenProposal:
    horizon_minutes = 5 if promotion.promotion.market_variant == "fiveminute" else 15
    return PolymarketAutonomousOpenProposal(
        proposal_id="runtime-test-proposal",
        input_sha256="5" * 64,
        model_artifact_sha256=promotion.promotion.model_artifact.sha256,
        promotion_sha256=promotion.promotion.promotion_sha256,
        market_id=MARKET_ID,
        token_id=TOKEN_ID,
        symbol="BTC",
        market_variant=promotion.promotion.market_variant,
        outcome="Up",
        selected_outcome_probability=Decimal("0.7"),
        requested_quantity=Decimal("5"),
        risk_state_sha256=_empty_risk_state().risk_state_sha256,
        maximum_projected_inventory_downside_quote=Decimal("10"),
        event_start_time_ms=EVENT_START_MS,
        event_end_time_ms=EVENT_START_MS + horizon_minutes * 60_000,
        decision_time_ms=NOW_MS - 100,
        expires_at_ms=NOW_MS + 900,
    )


def _empty_risk_state() -> PolymarketLiveRiskState:
    return PolymarketLiveRiskState(
        condition_id=MARKET_ID,
        risk_profile="conservative",
        risk_capital_quote=Decimal("10000"),
        observed_at_ms=NOW_MS,
        utc_day_index=NOW_MS // 86_400_000,
        ledger_revision=PolymarketLedgerRevision(0, "0" * 64),
        realized_event_count=0,
        realized_condition_count=0,
        daily_realized_pnl_quote=Decimal("0"),
        lifetime_realized_pnl_quote=Decimal("0"),
        settled_equity_quote=Decimal("10000"),
        settled_peak_equity_quote=Decimal("10000"),
        drawdown_capital_fraction=Decimal("0"),
        consecutive_losing_conditions=0,
        cooldown_until_ms=0,
        cooldown_active=False,
        current_condition_inventory_downside_quote=Decimal("0"),
        other_condition_inventory_downside_quote=Decimal("0"),
        total_inventory_downside_quote=Decimal("0"),
        maximum_current_condition_downside_quote=Decimal("10"),
        entry_allowed=True,
        entry_block_reasons=(),
    )


def _reduction(
    promotion: VerifiedPolymarketLivePromotion,
) -> PolymarketAutonomousReduceProposal:
    return PolymarketAutonomousReduceProposal(
        proposal_id="runtime-reduction-proposal",
        input_sha256="6" * 64,
        model_artifact_sha256=promotion.promotion.model_artifact.sha256,
        promotion_sha256=promotion.promotion.promotion_sha256,
        market_id=MARKET_ID,
        token_id=TOKEN_ID,
        symbol="BTC",
        market_variant=promotion.promotion.market_variant,
        outcome="Up",
        parent_intent_id="poly-open-parent-0001",
        maximum_outcome_probability=Decimal("0.6"),
        requested_quantity=Decimal("5"),
        event_start_time_ms=EVENT_START_MS,
        event_end_time_ms=EVENT_END_MS,
        decision_time_ms=NOW_MS - 100,
        expires_at_ms=NOW_MS + 900,
    )


def _lock(
    promotion: VerifiedPolymarketLivePromotion,
) -> PolymarketAutonomousLockProposal:
    return PolymarketAutonomousLockProposal(
        proposal_id="runtime-lock-proposal",
        input_sha256="7" * 64,
        model_artifact_sha256=promotion.promotion.model_artifact.sha256,
        promotion_sha256=promotion.promotion.promotion_sha256,
        market_id=MARKET_ID,
        token_id=DOWN_TOKEN_ID,
        symbol="BTC",
        market_variant=promotion.promotion.market_variant,
        outcome="Down",
        owned_outcome="Up",
        requested_quantity=Decimal("5"),
        event_start_time_ms=EVENT_START_MS,
        event_end_time_ms=EVENT_END_MS,
        decision_time_ms=NOW_MS - 100,
        expires_at_ms=NOW_MS + 900,
    )


class _Stream:
    def __init__(self, ledger: object, guard: object) -> None:
        self.consumer = SimpleNamespace(ledger=ledger, runtime_guard=guard)
        self._markets: set[str] = set()

    @property
    def markets(self) -> tuple[str, ...]:
        return tuple(sorted(self._markets))

    async def subscribe_markets(self, markets: tuple[str, ...]) -> tuple[str, ...]:
        changed = tuple(sorted(set(markets) - self._markets))
        self._markets.update(markets)
        return changed

    async def unsubscribe_markets(self, markets: tuple[str, ...]) -> tuple[str, ...]:
        changed = tuple(sorted(set(markets) & self._markets))
        self._markets.difference_update(markets)
        return changed

    async def run(self, stop: asyncio.Event) -> None:
        await stop.wait()


def _supervisor(
    tmp_path: Path,
    *,
    provider: object,
    decision_data: object | None = None,
    markets: tuple[PolymarketFiveMinuteMarket, ...] | None = None,
    market_variant: str = "fiveminute",
    wallet_balance: Decimal = Decimal("10000"),
    durable_control: bool = False,
) -> PolymarketAutonomousSupervisor:
    promotion = _promotion(
        tmp_path / "promotion",
        market_variant=market_variant,
    )
    ledger = PolymarketLiveOrderLedger(tmp_path / "ledger.sqlite3")
    if durable_control:
        control = PolymarketRuntimeControl(ledger.path)
        control.provision_storage()
        assert control.complete_stale_stop(exposure_closed=True)
        guard = PolymarketLiveRuntimeGuard(
            opening_interlock=PolymarketRuntimeLeaseInterlock(
                control, control.acquire()
            )
        )
    else:
        guard = SimpleNamespace(mark_stopped=lambda: None)
    coordinator = SimpleNamespace(
        ledger=ledger,
        runtime_authority=guard,
        venue=SimpleNamespace(collateral_balance=lambda: wallet_balance),
        preflight=lambda: SimpleNamespace(can_close=True, errors=()),
    )
    reconciliation = SimpleNamespace(
        coordinator=coordinator,
        runtime_guard=guard,
        run=lambda stop: stop.wait(),
    )
    stream = _Stream(ledger, guard)
    selected = markets or (
        _market(),
        _market(
            condition_id=NEXT_MARKET_ID,
            start_ms=EVENT_END_MS,
        ),
    )
    client = SimpleNamespace(
        discover_five_minute_markets=lambda **_kwargs: selected,
        discover_fifteen_minute_markets=lambda **_kwargs: selected,
    )
    return PolymarketAutonomousSupervisor(
        public_client=client,  # type: ignore[arg-type]
        coordinator=coordinator,  # type: ignore[arg-type]
        ledger=ledger,
        runtime_guard=guard,  # type: ignore[arg-type]
        user_stream=stream,  # type: ignore[arg-type]
        reconciliation=reconciliation,  # type: ignore[arg-type]
        promotion=promotion,
        lifecycle_qualification=Mock(spec=VerifiedPolymarketLifecycleQualification),
        decision_provider=provider,  # type: ignore[arg-type]
        risk_capital_quote=Decimal("10000"),
        risk_level="conservative",
        decision_data_service=decision_data,  # type: ignore[arg-type]
        decision_interval_seconds=0.25,
        decision_timeout_seconds=0.1,
        clock_ms=lambda: NOW_MS,
    )


def test_runtime_imports_no_binance_execution_module() -> None:
    tree = ast.parse(inspect.getsource(runtime_module))
    imports = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    imports.extend(
        str(node.module or "")
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    )
    assert all("binance" not in name.lower() for name in imports)


def test_decision_rejects_duplicate_proposals(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="source admission check must be callable"):
        PolymarketAutonomousDecision(source_admission_check=False)
    proposal = _proposal(_promotion(tmp_path))
    reduction = _reduction(_promotion(tmp_path / "reduce"))
    with pytest.raises(ValueError, match="duplicate"):
        PolymarketAutonomousDecision(proposals=(proposal, proposal))
    with pytest.raises(ValueError, match="open and close"):
        PolymarketAutonomousDecision(
            proposals=(proposal,),
            close_owned_exposure=True,
        )
    with pytest.raises(ValueError, match="mix"):
        PolymarketAutonomousDecision(
            proposals=(proposal,),
            reductions=(reduction,),
        )


def test_discovery_subscribes_current_next_and_owned_market(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        supervisor = _supervisor(
            tmp_path,
            provider=SimpleNamespace(decide=lambda **_kwargs: None),
        )
        supervisor._owned_market_ids = lambda: {  # type: ignore[method-assign]
            OWNED_MARKET_ID
        }

        active = await supervisor._discover_and_subscribe(
            observed_at_ms=NOW_MS,
        )

        assert tuple(market.condition_id for market in active) == (MARKET_ID,)
        assert supervisor.snapshot().subscribed_market_ids == (
            MARKET_ID,
            NEXT_MARKET_ID,
            OWNED_MARKET_ID,
        )
        assert supervisor.snapshot().binance_execution_connected is False

    asyncio.run(run())


def test_discovery_reuses_current_identity_but_refreshes_at_rollover(
    tmp_path: Path,
) -> None:
    supervisor = _supervisor(
        tmp_path,
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
    )
    markets = (
        _market(),
        _market(condition_id=NEXT_MARKET_ID, start_ms=EVENT_END_MS),
    )
    discover = Mock(return_value=markets)
    supervisor.public_client.discover_five_minute_markets = discover

    async def run() -> None:
        first = await supervisor._discover_and_subscribe(observed_at_ms=NOW_MS)
        cached = await supervisor._discover_and_subscribe(observed_at_ms=NOW_MS + 1_000)
        rolled = await supervisor._discover_and_subscribe(
            observed_at_ms=EVENT_END_MS + 1
        )

        assert first == cached == (markets[0],)
        assert rolled == (markets[1],)

    asyncio.run(run())
    assert discover.call_count == 2


def test_verified_fifteen_minute_promotion_selects_only_fifteen_minute_discovery(
    tmp_path: Path,
) -> None:
    current = _market(horizon_minutes=15)
    following = _market(
        condition_id=NEXT_MARKET_ID,
        start_ms=EVENT_START_MS + 900_000,
        horizon_minutes=15,
    )
    supervisor = _supervisor(
        tmp_path,
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
        markets=(current, following),
        market_variant="fifteenminute",
    )

    async def run() -> None:
        active = await supervisor._discover_and_subscribe(
            observed_at_ms=NOW_MS,
        )
        assert active == (current,)

    asyncio.run(run())

    snapshot = supervisor.snapshot()
    assert snapshot.market_variant == "fifteenminute"
    assert snapshot.horizon_minutes == 15
    assert snapshot.discovered_market_ids == (MARKET_ID, NEXT_MARKET_ID)


def test_pause_or_stop_prevents_a_late_model_submission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    promotion = _promotion(tmp_path / "proposal")
    proposal = _proposal(promotion)
    supervisor = _supervisor(
        tmp_path / "runtime",
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
    )
    submitted = False

    def submit(*_args: object, **_kwargs: object) -> object:
        nonlocal submitted
        submitted = True
        return object()

    monkeypatch.setattr(runtime_module, "submit_promoted_open", submit)

    async def run() -> None:
        supervisor.pause()
        await supervisor._apply_decision(
            PolymarketAutonomousDecision(proposals=(proposal,)),
            _market(),
            observed_at_ms=NOW_MS,
        )
        supervisor.resume()
        supervisor.request_stop()
        await supervisor._apply_decision(
            PolymarketAutonomousDecision(proposals=(proposal,)),
            _market(),
            observed_at_ms=NOW_MS,
        )

    asyncio.run(run())

    assert submitted is False


def test_decisions_wait_for_the_owned_numerical_worker(tmp_path: Path) -> None:
    provider = SimpleNamespace(decide=Mock(return_value=PolymarketAutonomousDecision()))
    supervisor = _supervisor(tmp_path, provider=provider)
    worker = SimpleNamespace(available=False)
    supervisor.forecast_worker = worker

    async def exercise():
        assert await supervisor._decision((_market(),), observed_at_ms=NOW_MS) is None
        provider.decide.assert_not_called()
        worker.available = True
        assert (
            await supervisor._decision((_market(),), observed_at_ms=NOW_MS) is not None
        )

    asyncio.run(exercise())
    provider.decide.assert_called_once()


def test_wallet_shortfall_blocks_further_openings_for_the_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor = _supervisor(tmp_path, provider=SimpleNamespace())
    supervisor._wallet_capital_gate_passed = True
    market = _market()
    state = supervisor._portfolio(market, observed_at_ms=NOW_MS).risk_state
    proposal = replace(
        _proposal(supervisor.promotion),
        risk_state_sha256=state.risk_state_sha256,
        proposal_sha256="",
    )
    submit = Mock(side_effect=PolymarketWalletCapitalShortfall(Decimal("100")))
    monkeypatch.setattr(runtime_module, "submit_promoted_open", submit)

    async def run() -> None:
        decision = PolymarketAutonomousDecision(proposals=(proposal,))
        await supervisor._apply_decision(decision, market, observed_at_ms=NOW_MS)
        snapshot = supervisor.snapshot()
        assert not snapshot.entry_allowed and not snapshot.wallet_capital_gate_passed
        assert snapshot.wallet_capital_support_quote == "100"
        assert snapshot.last_fault == (
            "current wallet cannot support configured Polymarket risk capital"
        )
        await supervisor._apply_decision(decision, market, observed_at_ms=NOW_MS)

    asyncio.run(run())

    submit.assert_called_once()
    assert (
        submit.call_args.kwargs["opening_approval"].ledger_revision
        == state.ledger_revision
    )
    assert supervisor.snapshot().submitted_opens == 0


@pytest.mark.parametrize("commit_before_snapshot", [True, False])
def test_portfolio_uses_one_verified_inventory_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    commit_before_snapshot: bool,
) -> None:
    supervisor = _supervisor(tmp_path, provider=SimpleNamespace())
    ledger = supervisor.ledger
    writer = PolymarketLiveOrderLedger(ledger.path)
    original_evidence = ledger.risk_evidence
    verify = ledger._verify_event_chain
    parent = None
    verified = []

    def publish():
        nonlocal parent
        if parent is None:
            parent = _confirmed_admission_parent(writer, FakeVenue())

    def publish_before_accounting(**kwargs):
        if commit_before_snapshot:
            publish()
        return original_evidence(**kwargs)

    def observe_verification(connection):
        verified.append(ledger._revision(connection))
        if not commit_before_snapshot:
            publish()
        verify(connection)

    monkeypatch.setattr(ledger, "risk_evidence", publish_before_accounting)
    monkeypatch.setattr(ledger, "_verify_event_chain", observe_verification)

    portfolio = supervisor._portfolio(_market(), observed_at_ms=NOW_MS)

    assert parent is not None
    assert verified == [portfolio.risk_state.ledger_revision]
    if not commit_before_snapshot:
        assert portfolio.lots == ()
        assert portfolio.accounting.up_quantity == 0
        portfolio = supervisor._portfolio(_market(), observed_at_ms=NOW_MS)
        assert verified == [verified[0], portfolio.risk_state.ledger_revision]
        assert verified[0] != verified[1]
    (lot,) = portfolio.lots
    assert lot.parent_intent_id == parent.intent_id
    assert lot.quantity == portfolio.accounting.up_quantity == Decimal("1")


@pytest.mark.parametrize("transition", ["open", "lock", "reduce"])
def test_source_admission_reaches_each_promoted_execution_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transition: str
) -> None:
    supervisor = _supervisor(tmp_path, provider=SimpleNamespace())
    supervisor._wallet_capital_gate_passed = True
    market = _market()
    state = supervisor._portfolio(market, observed_at_ms=NOW_MS).risk_state
    proposals = {
        "open": replace(
            _proposal(supervisor.promotion),
            risk_state_sha256=state.risk_state_sha256,
            proposal_sha256="",
        ),
        "lock": _lock(supervisor.promotion),
        "reduce": _reduction(supervisor.promotion),
    }
    supervisor._owned_market_ids = lambda: (
        set() if transition == "open" else {MARKET_ID}
    )

    def assert_source_admission() -> None:
        raise PolymarketLiveBlocked("public source changed")

    submit = Mock(
        side_effect=lambda *_args, **kwargs: kwargs["source_admission_check"]()
    )
    action = {"open": "open", "lock": "lock", "reduce": "reduction"}[transition]
    monkeypatch.setattr(runtime_module, "submit_promoted_" + action, submit)
    field_name = {"open": "proposals", "lock": "locks", "reduce": "reductions"}[
        transition
    ]
    decision = PolymarketAutonomousDecision(
        **{field_name: (proposals[transition],)},
        source_admission_check=assert_source_admission,
    )

    asyncio.run(supervisor._apply_decision(decision, market, observed_at_ms=NOW_MS))

    submit.assert_called_once()
    assert submit.call_args.kwargs["source_admission_check"] is assert_source_admission
    assert supervisor.snapshot().last_fault == "public source changed"


def test_pause_still_allows_a_model_requested_close(tmp_path: Path) -> None:
    supervisor = _supervisor(
        tmp_path,
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
    )
    closed = False
    supervisor._owned_market_ids = lambda: {MARKET_ID}  # type: ignore[method-assign]

    async def close_owned() -> bool:
        nonlocal closed
        closed = True
        return True

    supervisor._close_owned = close_owned  # type: ignore[method-assign]
    supervisor.pause()
    source_check = Mock(side_effect=PolymarketLiveBlocked("public source changed"))
    asyncio.run(
        supervisor._apply_decision(
            PolymarketAutonomousDecision(
                close_owned_exposure=True, source_admission_check=source_check
            ),
            _market(),
            observed_at_ms=NOW_MS,
        )
    )

    assert closed is True
    source_check.assert_not_called()


def test_parent_bound_reduction_is_dispatched_without_close_all(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    promotion = _promotion(tmp_path / "proposal")
    reduction = _reduction(promotion)
    supervisor = _supervisor(
        tmp_path / "runtime",
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
    )
    supervisor._owned_market_ids = lambda: {MARKET_ID}  # type: ignore[method-assign]
    submitted: list[PolymarketAutonomousReduceProposal] = []

    class Result:
        pass

    def submit(
        proposal: PolymarketAutonomousReduceProposal,
        *_args: object,
        **_kwargs: object,
    ) -> Result:
        submitted.append(proposal)
        return Result()

    monkeypatch.setattr(runtime_module, "PolymarketAutonomousReduceResult", Result)
    monkeypatch.setattr(runtime_module, "submit_promoted_reduction", submit)

    asyncio.run(
        supervisor._apply_decision(
            PolymarketAutonomousDecision(reductions=(reduction,)),
            _market(),
            observed_at_ms=NOW_MS,
        )
    )

    assert submitted == [reduction]
    assert supervisor.snapshot().submitted_reductions == 1
    assert supervisor.snapshot().requested_closes == 0


def test_risk_reducing_lock_is_dispatched_without_binance_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    promotion = _promotion(tmp_path / "proposal")
    lock = _lock(promotion)
    supervisor = _supervisor(
        tmp_path / "runtime",
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
    )
    supervisor._owned_market_ids = lambda: {MARKET_ID}  # type: ignore[method-assign]
    submitted: list[PolymarketAutonomousLockProposal] = []

    class Result:
        pass

    def submit(
        proposal: PolymarketAutonomousLockProposal,
        *_args: object,
        **_kwargs: object,
    ) -> Result:
        submitted.append(proposal)
        return Result()

    monkeypatch.setattr(runtime_module, "PolymarketAutonomousLockResult", Result)
    monkeypatch.setattr(runtime_module, "submit_promoted_lock", submit)

    asyncio.run(
        supervisor._apply_decision(
            PolymarketAutonomousDecision(locks=(lock,)),
            _market(),
            observed_at_ms=NOW_MS,
        )
    )

    snapshot = supervisor.snapshot()
    assert submitted == [lock]
    assert snapshot.submitted_locks == 1
    assert snapshot.binance_execution_connected is False


def test_timed_out_model_is_not_started_twice(tmp_path: Path) -> None:
    calls = 0
    release = Event()

    class Provider:
        def decide(self, **_kwargs: object) -> PolymarketAutonomousDecision:
            nonlocal calls
            calls += 1
            release.wait(timeout=2)
            return PolymarketAutonomousDecision()

    async def run() -> tuple[object, object]:
        supervisor = _supervisor(tmp_path, provider=Provider())
        first = await supervisor._decision((_market(),), observed_at_ms=NOW_MS)
        second = await supervisor._decision((_market(),), observed_at_ms=NOW_MS)
        release.set()
        await asyncio.sleep(0.05)
        return first, second

    first, second = asyncio.run(run())

    assert first is None
    assert second is None
    assert calls == 1


def test_expired_decision_cannot_close_exposure_in_the_next_market(
    tmp_path: Path,
) -> None:
    release = Event()
    calls = []
    closed = []

    def decide(*, markets, **_kwargs):
        calls.append(markets[0].condition_id)
        if len(calls) == 1:
            if not release.wait(timeout=5):
                raise RuntimeError("synthetic decision was not released")
            return PolymarketAutonomousDecision(close_owned_exposure=True)
        return PolymarketAutonomousDecision(reasons=("fresh-context",))

    supervisor = _supervisor(tmp_path, provider=SimpleNamespace(decide=decide))
    later = _market(condition_id=NEXT_MARKET_ID, start_ms=EVENT_END_MS)

    async def close() -> bool:
        closed.append(NEXT_MARKET_ID)
        return True

    supervisor._close_owned = close  # type: ignore[method-assign]

    async def run() -> None:
        try:
            assert (
                await supervisor._decision((_market(),), observed_at_ms=NOW_MS) is None
            )
            pending = supervisor._pending_decision
            assert pending is not None and not pending.done()
            assert (
                await supervisor._decision((later,), observed_at_ms=EVENT_END_MS + 1000)
                is None
            )
            assert calls == [MARKET_ID]
            release.set()
            await asyncio.wait_for(asyncio.shield(pending), timeout=2)
            fresh = await supervisor._decision(
                (later,), observed_at_ms=EVENT_END_MS + 1000
            )
            assert fresh is not None
            supervisor._owned_market_ids = lambda: {NEXT_MARKET_ID}  # type: ignore[method-assign]
            await supervisor._apply_decision(
                fresh, later, observed_at_ms=EVENT_END_MS + 1000
            )
            assert fresh.reasons == ("fresh-context",)
        finally:
            release.set()

    asyncio.run(run())
    assert calls == [MARKET_ID, NEXT_MARKET_ID] and closed == []
    assert supervisor.snapshot().decisions == 1


@pytest.mark.parametrize(
    "control", ["pause_resume", "stop", "durable_pause_resume", "durable_stop"]
)
def test_control_transition_revokes_in_flight_result(
    tmp_path: Path, control: str
) -> None:
    release = Event()

    async def run() -> None:
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()

        def decide(**_kwargs):
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(timeout=5):
                raise RuntimeError("synthetic decision was not released")
            return PolymarketAutonomousDecision(close_owned_exposure=True)

        supervisor = _supervisor(
            tmp_path,
            provider=SimpleNamespace(decide=decide),
            durable_control=control.startswith("durable_"),
        )
        supervisor.decision_timeout_seconds = 2
        waiter = asyncio.create_task(
            supervisor._decision((_market(),), observed_at_ms=NOW_MS)
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            if control == "pause_resume":
                supervisor.pause()
                supervisor.resume()
            elif control == "stop":
                supervisor.request_stop()
            else:
                # This handle acts as the external operator before the polling
                # loop can observe either transition.
                writer = PolymarketRuntimeControl(supervisor.ledger.path)
                if control == "durable_pause_resume":
                    writer.set_paused(True, reason="operator_pause")
                    writer.set_paused(False, reason="operator_resume")
                else:
                    writer.request_stop()
            release.set()
            assert await waiter is None
            assert supervisor.snapshot().decisions == 0
        finally:
            release.set()
            await asyncio.gather(waiter, return_exceptions=True)

    asyncio.run(run())


def test_durable_pause_blocks_evaluation_before_the_poll(tmp_path: Path) -> None:
    provider = Mock()
    supervisor = _supervisor(tmp_path, provider=provider, durable_control=True)
    writer = PolymarketRuntimeControl(supervisor.ledger.path)
    writer.set_paused(True, reason="operator_pause")

    decision = asyncio.run(supervisor._decision((_market(),), observed_at_ms=NOW_MS))

    assert decision is None
    provider.decide.assert_not_called()
    assert supervisor.snapshot().paused is False


@pytest.mark.parametrize(
    "phase",
    ["fresh_after_resume", "unchanged_pause_epoch", "completed", "source", "signing"],
)
def test_durable_pause_epoch_reaches_the_opening_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    from simple_ai_trading.polymarket_live import PolymarketLiveCoordinator
    import test_polymarket_live as live_fixtures

    provider = SimpleNamespace()
    supervisor = _supervisor(tmp_path, provider=provider, durable_control=True)
    # This test exercises durable pause-epoch revocation, not the independent
    # provider scheduling deadline. Allow bounded headroom on loaded CI hosts.
    supervisor.decision_timeout_seconds = 2
    ledger = supervisor.ledger
    guard = supervisor.runtime_guard
    writer = PolymarketRuntimeControl(ledger.path)
    monkeypatch.setattr(live_fixtures, "NOW_MS", int(time.time() * 1_000))
    venue = live_fixtures.FakeVenue()
    coordinator = PolymarketLiveCoordinator(
        venue, ledger, risk_limits=live_fixtures.RISK_LIMITS, runtime_authority=guard
    )
    guard.note_stream_liveness()
    coordinator.reconcile()
    intent = live_fixtures._intent()

    def pause_and_resume() -> None:
        writer.set_paused(True, reason="operator_pause")
        writer.set_paused(False, reason="operator_resume")

    def check_source() -> None:
        if writer.snapshot().pause_epoch == 0:
            pause_and_resume()

    provider.decide = lambda **_: PolymarketAutonomousDecision(
        proposals=(_proposal(supervisor.promotion),),
        source_admission_check=check_source if phase == "source" else None,
    )
    if phase == "fresh_after_resume":
        pause_and_resume()
    decision = asyncio.run(supervisor._decision((_market(),), observed_at_ms=NOW_MS))
    assert decision is not None, supervisor._last_fault
    if phase == "completed":
        pause_and_resume()
    elif phase == "unchanged_pause_epoch":
        assert writer.set_paused(False, reason="already_resumed").pause_epoch == 0
    elif phase == "signing":
        prepare = venue.prepare_order

        def prepare_then_pause(*args, **kwargs):
            prepared = prepare(*args, **kwargs)
            pause_and_resume()
            return prepared

        venue.prepare_order = prepare_then_pause

    def send():
        return coordinator.submit(
            intent,
            tick_size=Decimal("0.01"),
            neg_risk=False,
            source_admission_check=decision.source_admission_check,
        )

    if phase in {"fresh_after_resume", "unchanged_pause_epoch"}:
        assert send().state == "live"
        assert venue.submit_calls == 1
        return

    with pytest.raises(PolymarketLiveBlocked, match="runtime pause epoch changed"):
        send()
    assert writer.snapshot().paused is False
    assert supervisor.snapshot().paused is False
    assert venue.submit_calls == 0
    if phase == "signing":
        record = ledger.record(intent.intent_id)
        assert record.state == "rejected"
        assert record.failure_code == "source_admission_revoked_before_dispatch"
    else:
        assert ledger.records() == ()


@pytest.mark.parametrize(
    "phase", ["current", "before_admission", "source_check", "signing", "dispatch"]
)
def test_completed_decision_keeps_its_generation_through_gateway_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    from simple_ai_trading.polymarket_live import PolymarketLiveCoordinator
    from simple_ai_trading.polymarket_sdk_transport import current_order_dispatch
    import test_polymarket_live as live_fixtures

    provider = SimpleNamespace()
    supervisor = _supervisor(tmp_path, provider=provider)
    ledger = supervisor.ledger
    monkeypatch.setattr(live_fixtures, "NOW_MS", int(time.time() * 1_000))
    venue = live_fixtures.FakeVenue()
    coordinator = PolymarketLiveCoordinator(
        venue, ledger, risk_limits=live_fixtures.RISK_LIMITS
    )
    intent = live_fixtures._intent()
    source_checks: list[str] = []

    def pause_and_resume() -> None:
        supervisor.pause()
        supervisor.resume()

    def check_source() -> None:
        source_checks.append("checked")
        if phase == "source_check":
            pause_and_resume()

    provider.decide = lambda **_: PolymarketAutonomousDecision(
        proposals=(_proposal(supervisor.promotion),),
        source_admission_check=check_source
        if phase in {"current", "source_check"}
        else None,
    )
    decision = asyncio.run(supervisor._decision((_market(),), observed_at_ms=NOW_MS))
    assert decision is not None
    if phase == "before_admission":
        pause_and_resume()
    elif phase == "signing":
        prepare = venue.prepare_order

        def prepare_then_pause(*args, **kwargs):
            prepared = prepare(*args, **kwargs)
            pause_and_resume()
            return prepared

        venue.prepare_order = prepare_then_pause
    elif phase == "dispatch":
        submit = venue.submit_order

        def pause_before_transmission(prepared):
            admission = current_order_dispatch()
            assert admission is not None
            pause_and_resume()
            admission.assert_current()
            admission.begin_transmission()
            return submit(prepared)

        venue.submit_order = pause_before_transmission

    def send():
        return coordinator.submit(
            intent,
            tick_size=Decimal("0.01"),
            neg_risk=False,
            source_admission_check=decision.source_admission_check,
        )

    if phase == "current":
        assert send().state == "live"
        assert source_checks == ["checked", "checked"]
        assert venue.submit_calls == 1
        return

    message = (
        "admission was revoked before HTTP dispatch"
        if phase == "dispatch"
        else "decision generation was revoked"
    )
    with pytest.raises(PolymarketLiveBlocked, match=message):
        send()
    assert venue.submit_calls == 0
    assert supervisor.snapshot().paused is False
    if phase in {"signing", "dispatch"}:
        record = ledger.record(intent.intent_id)
        assert record.state == "rejected"
        assert record.failure_code == (
            "admission_revoked_before_http_dispatch"
            if phase == "dispatch"
            else "source_admission_revoked_before_dispatch"
        )
    else:
        assert ledger.records() == ()


def test_cancelled_waiter_retires_late_error_without_overlapping_provider(
    tmp_path: Path,
) -> None:
    release = Event()
    calls = 0

    async def run() -> None:
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()

        def decide(**_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                loop.call_soon_threadsafe(entered.set)
                release.wait(timeout=5)
                raise RuntimeError("late synthetic error")
            return PolymarketAutonomousDecision(reasons=("fresh",))

        supervisor = _supervisor(tmp_path, provider=SimpleNamespace(decide=decide))
        supervisor.decision_timeout_seconds = 2
        waiter = asyncio.create_task(
            supervisor._decision((_market(),), observed_at_ms=NOW_MS)
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            pending = supervisor._pending_decision
            assert pending is not None and not pending.done()
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert (
                await supervisor._decision((_market(),), observed_at_ms=NOW_MS) is None
            )
            assert calls == 1
            release.set()
            done, _ = await asyncio.wait({pending}, timeout=2)
            assert done == {pending} and supervisor._pending_decision is None
            fresh = await supervisor._decision((_market(),), observed_at_ms=NOW_MS)
            assert fresh is not None and fresh.reasons == ("fresh",)
        finally:
            release.set()
            await asyncio.gather(waiter, return_exceptions=True)

    asyncio.run(run())
    assert calls == 2


def test_stop_retries_until_owned_exposure_is_closed(tmp_path: Path) -> None:
    supervisor = _supervisor(
        tmp_path,
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
    )
    owned = {MARKET_ID}
    attempts = 0
    supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]

    async def close_owned() -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            owned.clear()
            return True
        return False

    supervisor._close_owned = close_owned  # type: ignore[method-assign]
    supervisor.request_stop()

    async def run() -> None:
        await asyncio.wait_for(supervisor.run(), timeout=2)

    asyncio.run(run())

    assert attempts == 2
    assert supervisor.snapshot().stop_completed is True


@pytest.mark.parametrize("before_stop", [False, True])
def test_stop_requires_verified_close_after_local_inventory_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before_stop: bool
) -> None:
    supervisor = _supervisor(tmp_path, provider=SimpleNamespace(decide=Mock()))
    owned = {MARKET_ID}
    calls = []
    monkeypatch.setattr(supervisor, "_owned_market_ids", lambda: set(owned))

    def close(**_kwargs: object) -> tuple[dict[str, object], int]:
        calls.append(supervisor.snapshot().stop_completed)
        if len(calls) == 1:
            owned.clear()
            return {"completed": False, "reason": "stop_timeout"}, 2
        return {"completed": True}, 0

    monkeypatch.setattr(runtime_module, "stop_owned_polymarket_exposure", close)

    async def run() -> None:
        if before_stop:
            assert await supervisor._close_owned() is False
        supervisor.request_stop()
        await asyncio.wait_for(supervisor.run(), timeout=2)

    asyncio.run(run())

    assert calls == [False, False]
    snapshot = supervisor.snapshot()
    assert snapshot.requested_closes == 2
    assert snapshot.completed_closes == 1
    assert snapshot.stop_completed is True
    assert snapshot.last_fault == ""
    supervisor.decision_provider.decide.assert_not_called()


def test_stop_reaches_owned_close_while_provider_is_blocked(tmp_path: Path) -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        decision_started = asyncio.Event()
        recovery_started = asyncio.Event()
        release_provider = Event()
        provider_finished = Event()
        owned = {MARKET_ID}
        provider_state_during_recovery = []

        def decide(**_kwargs: object) -> PolymarketAutonomousDecision:
            loop.call_soon_threadsafe(decision_started.set)
            try:
                assert release_provider.wait(timeout=5)
                return PolymarketAutonomousDecision()
            finally:
                provider_finished.set()

        async def close() -> bool:
            provider_state_during_recovery.append(provider_finished.is_set())
            owned.clear()
            recovery_started.set()
            return True

        supervisor = _supervisor(tmp_path, provider=SimpleNamespace(decide=decide))
        supervisor.decision_timeout_seconds = 4
        supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]
        supervisor._close_owned = close  # type: ignore[method-assign]
        runtime = asyncio.create_task(supervisor.run())
        try:
            await asyncio.wait_for(decision_started.wait(), timeout=2)
            supervisor.request_stop()
            await asyncio.wait_for(recovery_started.wait(), timeout=2)
            assert provider_state_during_recovery == [False]
        finally:
            supervisor.request_stop()
            release_provider.set()
            await asyncio.wait_for(runtime, timeout=3)
        assert supervisor.snapshot().stop_completed is True
        assert supervisor.snapshot().decisions == 0

    asyncio.run(run())


def test_stop_closes_owned_exposure_when_public_discovery_fails(
    tmp_path: Path,
) -> None:
    supervisor = _supervisor(
        tmp_path,
        provider=SimpleNamespace(decide=Mock()),
    )
    owned = {OWNED_MARKET_ID}
    discover = supervisor._discover_and_subscribe
    discovery_calls = 0

    async def discover_until_stop(
        *, observed_at_ms: int
    ) -> tuple[PolymarketFiveMinuteMarket, ...]:
        nonlocal discovery_calls
        discovery_calls += 1
        if discovery_calls == 1:
            markets = await discover(observed_at_ms=observed_at_ms)
            supervisor.request_stop()
            return markets
        raise ConnectionError("public market discovery unavailable")

    async def close_owned() -> bool:
        owned.clear()
        return True

    supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]
    supervisor._discover_and_subscribe = discover_until_stop  # type: ignore[method-assign]
    supervisor._close_owned = close_owned  # type: ignore[method-assign]

    async def run() -> None:
        await asyncio.wait_for(supervisor.run(), timeout=2)

    asyncio.run(run())
    assert discovery_calls == 1
    assert not owned
    assert supervisor.snapshot().stop_completed is True
    supervisor.decision_provider.decide.assert_not_called()


@pytest.mark.parametrize("phase", ["startup", "rollover"])
def test_stop_reaps_owned_discovery_child_before_closing_exposure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        first_decision = asyncio.Event()
        child_launched = asyncio.Event()
        recovery_started = asyncio.Event()
        owned = {OWNED_MARKET_ID}
        observed = NOW_MS
        calls = 0
        children = []
        close_exit_codes = []
        active = _market()
        upcoming = _market(condition_id=NEXT_MARKET_ID, start_ms=EVENT_END_MS)
        worker = discovery_module.PolymarketOwnedMarketDiscovery()
        popen = discovery_module.subprocess.Popen
        ready = tmp_path / "discovery-started"
        finished = tmp_path / "discovery-finished"

        def start(*args, **kwargs):
            child = popen(*args, **kwargs)
            children.append(child)
            child_launched.set()
            return child

        def decide(**_kwargs):
            loop.call_soon_threadsafe(first_decision.set)
            return PolymarketAutonomousDecision()

        async def discover(**kwargs):
            nonlocal calls
            calls += 1
            if phase == "rollover" and calls == 1:
                return active, upcoming
            return await worker.discover(**kwargs)

        async def close() -> bool:
            close_exit_codes.append(children[0].poll())
            owned.clear()
            recovery_started.set()
            return True

        monkeypatch.setattr(discovery_module.subprocess, "Popen", start)
        monkeypatch.setattr(
            worker,
            "_command",
            lambda *_args: [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import sys,time; from pathlib import Path; "
                "Path(sys.argv[1]).touch(); time.sleep(60); Path(sys.argv[2]).touch()",
                str(ready),
                str(finished),
            ],
        )
        supervisor = _supervisor(tmp_path, provider=SimpleNamespace(decide=decide))
        control = PolymarketRuntimeControl(supervisor.ledger.path)
        control.provision_storage()
        assert control.complete_stale_stop(exposure_closed=True)
        lease = control.acquire()
        supervisor.durable_control_service = PolymarketRuntimeControlService(
            control, lease_id=lease, stop_poll_interval_seconds=0.1
        )
        supervisor.market_discovery = SimpleNamespace(discover=discover)
        supervisor._clock_ms = lambda: observed
        supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]
        supervisor._close_owned = close  # type: ignore[method-assign]
        task = asyncio.create_task(supervisor.run())
        try:
            if phase == "rollover":
                await asyncio.wait_for(first_decision.wait(), timeout=3)
                observed = EVENT_END_MS + 1
            await asyncio.wait_for(child_launched.wait(), timeout=3)
            async with asyncio.timeout(3):
                while not ready.is_file():
                    await asyncio.sleep(0.02)
            assert len(children) == 1 and children[0].poll() is None
            control.request_stop(reason="synthetic_external_stop")
            assert control.snapshot().state == "stop_requested"
            await asyncio.wait_for(recovery_started.wait(), timeout=2)
        finally:
            supervisor.request_stop()
            await asyncio.wait_for(task, timeout=4)

        assert len(close_exit_codes) == 1 and close_exit_codes[0] is not None
        assert not finished.exists()
        assert first_decision.is_set() is (phase == "rollover")
        assert supervisor.snapshot().stop_completed is True

    asyncio.run(run())


def test_persisted_stop_reaps_active_round16_inference_before_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from simple_ai_trading import polymarket_round16_worker as worker_module
    from simple_ai_trading import polymarket_inference_process as process_module
    from simple_ai_trading.polymarket_round16_shadow import (
        ROUND16_FEATURE_NAMES,
        VerifiedRound16ShadowPredictor,
    )

    async def run() -> None:
        predictor = VerifiedRound16ShadowPredictor(
            candidate={"test": "synthetic stalled inference"},
            candidate_id="fixture",
            pretest_envelope_sha256="1" * 64,
            evaluation_envelope_sha256="2" * 64,
            dataset_sha256="3" * 64,
            pretest_file_sha256="4" * 64,
            evaluation_file_sha256="5" * 64,
            feature_support={},
            settlement_controls={},
        )
        worker = worker_module.PolymarketRound16InferenceWorker(
            predictor, timeout_seconds=3
        )
        marker = tmp_path / "forecast-entered"
        finished = tmp_path / "forecast-returned"
        recovery_started = asyncio.Event()
        inference_finished = Event()
        children = []
        owned = {OWNED_MARKET_ID}
        popen = process_module.subprocess.Popen
        script = """
import os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from simple_ai_trading import polymarket_round16_worker as module
assert 'TRADING_WORKER_TEST_SECRET' not in os.environ
calls = 0
def stall(candidate, features):
    global calls
    calls += 1
    if calls > 1:
        Path(sys.argv[3]).touch()
        time.sleep(60)
        Path(sys.argv[4]).touch()
    return 0.61
module._predict_up_probability = stall
module._worker(int(sys.argv[2]))
"""

        def launch(*args, **kwargs):
            child = popen(*args, **kwargs)
            children.append(child)
            return child

        def decide(**_kwargs):
            try:
                worker.predict(np.zeros(len(ROUND16_FEATURE_NAMES), dtype=np.float32))
                return PolymarketAutonomousDecision()
            finally:
                if marker.is_file():
                    inference_finished.set()

        async def close() -> bool:
            assert len(children) == 1 and children[0].poll() is not None
            owned.clear()
            recovery_started.set()
            return True

        monkeypatch.setenv("TRADING_WORKER_TEST_SECRET", "fixture")
        monkeypatch.setattr(process_module.subprocess, "Popen", launch)
        monkeypatch.setattr(
            worker,
            "_command",
            lambda descriptor: isolated_worker_script(
                script, str(descriptor), str(marker), str(finished)
            ),
        )
        supervisor = _supervisor(
            tmp_path,
            provider=SimpleNamespace(decide=decide),
            markets=(_market(horizon_minutes=15),),
            market_variant="fifteenminute",
        )
        supervisor.forecast_worker = worker
        supervisor.decision_timeout_seconds = 3
        control = PolymarketRuntimeControl(supervisor.ledger.path)
        control.provision_storage()
        assert control.complete_stale_stop(exposure_closed=True)
        lease = control.acquire()
        supervisor.durable_control_service = PolymarketRuntimeControlService(
            control, lease_id=lease, stop_poll_interval_seconds=0.1
        )
        supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]
        supervisor._close_owned = close  # type: ignore[method-assign]
        task = asyncio.create_task(supervisor.run())
        try:
            async with asyncio.timeout(12):
                while not marker.is_file():
                    if task.done():
                        await task
                        pytest.fail("supervisor returned before inference started")
                    await asyncio.sleep(0.02)
            assert len(children) == 1 and children[0].poll() is None
            if os.name == "posix":
                assert os.getpgid(children[0].pid) == children[0].pid
            control.request_stop(reason="synthetic_external_forecast_stop")
            assert control.snapshot().state == "stop_requested"
            await asyncio.wait_for(recovery_started.wait(), timeout=2)
        finally:
            supervisor.request_stop()
            await asyncio.wait_for(task, timeout=4)

        assert await asyncio.to_thread(inference_finished.wait, 4)
        assert not finished.exists()
        snapshot = supervisor.snapshot()
        assert snapshot.stop_completed is True and snapshot.decisions == 0

    asyncio.run(run())


def test_close_failure_is_retained_as_retriable_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor = _supervisor(
        tmp_path,
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
    )

    def fail_close(**_kwargs: object) -> object:
        raise ConnectionError("network unavailable")

    monkeypatch.setattr(
        runtime_module,
        "stop_owned_polymarket_exposure",
        fail_close,
    )

    assert asyncio.run(supervisor._close_owned()) is False
    assert supervisor.snapshot().last_fault == (
        "owned_exposure_close_failure:ConnectionError"
    )


def test_critical_service_failure_drains_owned_exposure_before_exit(
    tmp_path: Path,
) -> None:
    supervisor = _supervisor(
        tmp_path,
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
    )
    owned = {MARKET_ID}
    attempts = 0
    supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]

    async def close_owned() -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            owned.clear()
            return True
        return False

    async def failed_stream(_stop: asyncio.Event) -> None:
        raise ConnectionError("authenticated stream failed")

    supervisor._close_owned = close_owned  # type: ignore[method-assign]
    supervisor.user_stream.run = failed_stream  # type: ignore[method-assign]

    with pytest.raises(
        RuntimeError,
        match=("critical_service_exit:authenticated_user_stream:ConnectionError"),
    ):
        asyncio.run(supervisor.run())

    assert attempts == 2
    assert supervisor.snapshot().stop_completed is True


def test_stop_waits_for_in_flight_forced_close_before_recovery(tmp_path: Path) -> None:
    supervisor = _supervisor(tmp_path, provider=SimpleNamespace(decide=Mock()))
    supervisor._clock_ms = lambda: EVENT_END_MS - 10_000
    owned = {OWNED_MARKET_ID}
    supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]

    async def run() -> None:
        close_started = asyncio.Event()
        release_close = asyncio.Event()
        stop_requested = asyncio.Event()
        request_stop = supervisor.request_stop
        close_calls = 0
        overlapped = False

        def observe_stop() -> None:
            request_stop()
            stop_requested.set()

        async def close_owned() -> bool:
            nonlocal close_calls, overlapped
            close_calls += 1
            if close_calls == 1:
                close_started.set()
                await release_close.wait()
                return False
            overlapped = not release_close.is_set()
            owned.clear()
            return True

        async def failed_stream(_stop: asyncio.Event) -> None:
            await close_started.wait()
            raise ConnectionError("authenticated stream failed during close")

        supervisor.request_stop = observe_stop  # type: ignore[method-assign]
        supervisor._close_owned = close_owned  # type: ignore[method-assign]
        supervisor.user_stream.run = failed_stream  # type: ignore[method-assign]
        task = asyncio.create_task(supervisor.run())
        try:
            await asyncio.wait_for(stop_requested.wait(), timeout=2)
        finally:
            release_close.set()
            with pytest.raises(RuntimeError, match="critical_service_exit"):
                await asyncio.wait_for(task, timeout=2)

        assert close_calls == 2
        assert not overlapped
        assert supervisor.snapshot().stop_completed is True

    asyncio.run(run())


@pytest.mark.parametrize("phase", ["preflight", "collateral"])
def test_persisted_stop_reaches_owned_close_during_authenticated_startup(
    tmp_path: Path, phase: str
) -> None:
    supervisor = _supervisor(tmp_path, provider=SimpleNamespace(decide=Mock()))
    control = PolymarketRuntimeControl(supervisor.ledger.path)
    control.provision_storage()
    assert control.complete_stale_stop(exposure_closed=True)
    lease = control.acquire()
    supervisor.durable_control_service = PolymarketRuntimeControlService(
        control, lease_id=lease, stop_poll_interval_seconds=0.1
    )
    entered = Event()
    release = Event()
    owned = {OWNED_MARKET_ID}
    supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]
    supervisor.user_stream.run = AsyncMock()  # type: ignore[method-assign]
    supervisor.reconciliation.run = AsyncMock()  # type: ignore[method-assign]

    def block(value: object) -> object:
        entered.set()
        assert release.wait(10), "test did not release its startup reader"
        return value

    preflight = SimpleNamespace(can_close=True, errors=())
    collateral = Decimal("10000")
    supervisor.coordinator.preflight = Mock(
        side_effect=lambda: block(preflight) if phase == "preflight" else preflight,
    )
    supervisor.coordinator.venue.collateral_balance = Mock(
        side_effect=lambda: block(collateral) if phase == "collateral" else collateral,
    )

    async def run() -> None:
        recovery = asyncio.Event()

        async def close() -> bool:
            owned.clear()
            recovery.set()
            return True

        supervisor._close_owned = close  # type: ignore[method-assign]
        task = asyncio.create_task(supervisor.run())
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            control.request_stop(reason="synthetic_stop_during_startup_read")
            assert control.snapshot().state == "stop_requested"
            await asyncio.wait_for(recovery.wait(), timeout=2)
            await asyncio.wait_for(asyncio.shield(task), timeout=2)
            assert not release.is_set()
        finally:
            release.set()
            supervisor.request_stop()
            await asyncio.wait_for(task, timeout=2)

    asyncio.run(run())
    assert supervisor.snapshot().stop_completed is True
    assert supervisor.snapshot().wallet_capital_gate_passed is False
    supervisor.user_stream.run.assert_not_called()
    supervisor.reconciliation.run.assert_not_called()
    supervisor.decision_provider.decide.assert_not_called()
    if phase == "preflight":
        supervisor.coordinator.venue.collateral_balance.assert_not_called()


@pytest.mark.parametrize("phase", ["preflight", "collateral"])
def test_startup_read_returning_with_stop_cannot_publish_capital(
    tmp_path: Path, phase: str
) -> None:
    supervisor = _supervisor(tmp_path, provider=SimpleNamespace(decide=Mock()))

    async def run() -> None:
        loop = asyncio.get_running_loop()

        def preflight() -> object:
            if phase == "preflight":
                loop.call_soon_threadsafe(supervisor.request_stop)
            return SimpleNamespace(can_close=True, errors=())

        def collateral() -> Decimal:
            loop.call_soon_threadsafe(supervisor.request_stop)
            return Decimal("10000")

        supervisor.coordinator.preflight = preflight  # type: ignore[method-assign]
        supervisor.coordinator.venue.collateral_balance = Mock(side_effect=collateral)
        await supervisor._load_startup_capital()

    asyncio.run(run())
    snapshot = supervisor.snapshot()
    assert snapshot.stop_requested is True
    assert snapshot.wallet_capital_gate_passed is False
    assert supervisor.coordinator.venue.collateral_balance.call_count == (
        0 if phase == "preflight" else 1
    )


def test_durable_control_failure_during_startup_drains_owned_exposure(
    tmp_path: Path,
) -> None:
    supervisor = _supervisor(tmp_path, provider=SimpleNamespace(decide=Mock()))
    entered = Event()
    release = Event()
    owned = {OWNED_MARKET_ID}

    def preflight() -> object:
        entered.set()
        assert release.wait(10), "test did not release its startup reader"
        return SimpleNamespace(can_close=True, errors=())

    async def failed_control(_stop: asyncio.Event, **_callbacks: object) -> None:
        assert await asyncio.to_thread(entered.wait, 2)
        raise ConnectionError("synthetic durable control failure")

    async def close() -> bool:
        assert not release.is_set()
        owned.clear()
        return True

    supervisor.coordinator.preflight = preflight  # type: ignore[method-assign]
    supervisor.durable_control_service = SimpleNamespace(run=failed_control)
    supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]
    supervisor._close_owned = close  # type: ignore[method-assign]

    async def run() -> None:
        try:
            with pytest.raises(
                RuntimeError,
                match="critical_service_exit:durable_runtime_control:ConnectionError",
            ) as error:
                await asyncio.wait_for(supervisor.run(), timeout=2)
            assert isinstance(error.value.__cause__, ConnectionError)
        finally:
            release.set()

    asyncio.run(run())
    assert supervisor.snapshot().stop_completed is True
    supervisor.decision_provider.decide.assert_not_called()


@pytest.mark.parametrize(
    ("can_close", "balance", "message"),
    [
        (False, "10000", "supervision preflight failed"),
        (True, "NaN", "invalid collateral balance"),
        (True, "-1", "invalid collateral balance"),
    ],
)
def test_invalid_authenticated_startup_never_admits_decisions(
    tmp_path: Path, can_close: bool, balance: str, message: str
) -> None:
    supervisor = _supervisor(
        tmp_path,
        provider=SimpleNamespace(decide=Mock()),
        wallet_balance=Decimal(balance),
    )
    supervisor.coordinator.preflight = Mock(
        return_value=SimpleNamespace(can_close=can_close, errors=("synthetic",))
    )
    with pytest.raises(PolymarketLiveBlocked, match=message):
        asyncio.run(supervisor.run())
    assert supervisor.snapshot().wallet_capital_gate_passed is False
    supervisor.decision_provider.decide.assert_not_called()


def test_startup_network_failure_drains_owned_exposure_before_exit(
    tmp_path: Path,
) -> None:
    supervisor = _supervisor(
        tmp_path,
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
    )
    owned = {MARKET_ID}
    attempts = 0
    supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]
    supervisor.coordinator.preflight = Mock(  # type: ignore[method-assign]
        side_effect=ConnectionError("startup network unavailable")
    )

    async def close_owned() -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            owned.clear()
            return True
        return False

    supervisor._close_owned = close_owned  # type: ignore[method-assign]

    with pytest.raises(ConnectionError, match="startup network unavailable"):
        asyncio.run(supervisor.run())

    assert attempts == 2
    assert supervisor.snapshot().stop_completed is True
    assert supervisor.snapshot().stop_requested is True
    assert supervisor.snapshot().last_fault == "startup_failure:ConnectionError"


def test_initial_discovery_failure_still_drains_owned_exposure(tmp_path: Path) -> None:
    supervisor = _supervisor(tmp_path, provider=SimpleNamespace(decide=Mock()))
    owned = {OWNED_MARKET_ID}

    async def unavailable(**_kwargs: object) -> None:
        raise ConnectionError("public discovery unavailable at startup")

    async def close() -> bool:
        owned.clear()
        return True

    supervisor.market_discovery = SimpleNamespace(discover=unavailable)
    supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]
    supervisor._close_owned = close  # type: ignore[method-assign]

    async def run() -> None:
        async with asyncio.timeout(3):
            await supervisor.run()

    with pytest.raises(
        ConnectionError, match="public discovery unavailable at startup"
    ):
        asyncio.run(run())

    assert supervisor.snapshot().stop_completed is True
    assert supervisor.snapshot().last_fault == "startup_failure:ConnectionError"
    supervisor.decision_provider.decide.assert_not_called()


def test_forced_exit_window_never_opens_new_exposure(tmp_path: Path) -> None:
    calls = 0

    class Provider:
        def decide(self, **_kwargs: object) -> PolymarketAutonomousDecision:
            nonlocal calls
            calls += 1
            return PolymarketAutonomousDecision()

    supervisor = _supervisor(tmp_path, provider=Provider())
    supervisor._clock_ms = lambda: EVENT_END_MS - 10_000

    async def run() -> None:
        services_stop = asyncio.Event()
        task = asyncio.create_task(supervisor._model_loop(services_stop))
        await asyncio.sleep(0.05)
        services_stop.set()
        await task

    asyncio.run(run())

    assert calls == 0


def test_decision_skips_model_when_cutoff_has_already_arrived(tmp_path: Path) -> None:
    provider = Mock()
    supervisor = _supervisor(tmp_path, provider=provider)
    market = _market()
    cutoff = market.end_ms - supervisor.forced_exit_seconds * 1_000
    supervisor._clock_ms = lambda: cutoff

    decision = asyncio.run(supervisor._decision((market,), observed_at_ms=cutoff - 1))

    assert decision is None
    assert supervisor._pending_decision is None
    provider.decide.assert_not_called()


def test_stop_after_decision_leaves_owned_reduction_to_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = SimpleNamespace(decide=Mock(return_value=PolymarketAutonomousDecision()))
    supervisor = _supervisor(tmp_path, provider=provider)
    cutoff = EVENT_END_MS - supervisor.forced_exit_seconds * 1_000
    observed_at_ms = cutoff - 1_000
    supervisor._clock_ms = lambda: observed_at_ms
    monkeypatch.setattr(supervisor, "_owned_market_ids", lambda: {OWNED_MARKET_ID})
    close = AsyncMock(return_value=True)
    monkeypatch.setattr(supervisor, "_close_owned", close)

    async def stop_after_decision(*_args: object, **_kwargs: object) -> None:
        nonlocal observed_at_ms
        observed_at_ms = cutoff
        supervisor.request_stop()

    monkeypatch.setattr(supervisor, "_apply_decision", stop_after_decision)

    async def run() -> None:
        await asyncio.wait_for(supervisor._model_loop(asyncio.Event()), timeout=3)

    asyncio.run(run())
    provider.decide.assert_called_once()
    close.assert_not_awaited()


@pytest.mark.parametrize("decision_timeout", [0.1, 3.0])
def test_stalled_decision_does_not_delay_forced_exit(
    tmp_path: Path, decision_timeout: float
) -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        evaluation_started = asyncio.Event()
        evaluation_released = Event()
        close_started = asyncio.Event()
        owned = {OWNED_MARKET_ID}

        def decide(**_kwargs: object) -> PolymarketAutonomousDecision:
            loop.call_soon_threadsafe(evaluation_started.set)
            if not evaluation_released.wait(timeout=5):
                raise TimeoutError("synthetic strategy wait expired")
            return PolymarketAutonomousDecision()

        async def close() -> bool:
            owned.clear()
            close_started.set()
            return True

        supervisor = _supervisor(tmp_path, provider=SimpleNamespace(decide=decide))
        supervisor.decision_interval_seconds = 3.0
        supervisor.decision_timeout_seconds = decision_timeout
        forced_exit_at = EVENT_END_MS - supervisor.forced_exit_seconds * 1_000
        started = loop.time()
        supervisor._clock_ms = lambda: (
            forced_exit_at - 600 + int((loop.time() - started) * 1_000)
        )
        supervisor._owned_market_ids = lambda: set(owned)  # type: ignore[method-assign]
        supervisor._close_owned = close  # type: ignore[method-assign]
        task = asyncio.create_task(supervisor.run())
        try:
            await asyncio.wait_for(evaluation_started.wait(), timeout=1.5)
            await asyncio.wait_for(close_started.wait(), timeout=1.5)
            assert not evaluation_released.is_set()
            assert supervisor._clock_ms() >= forced_exit_at
            pending = supervisor._pending_decision
            assert pending is not None and not pending.done()
        finally:
            supervisor.request_stop()
            pending = supervisor._pending_decision
            evaluation_released.set()
            await asyncio.wait_for(task, timeout=3)
            if pending is not None:
                # The retirement callback can still be queued when the
                # provider task is already done.
                finished, _ = await asyncio.wait({pending}, timeout=1)
                assert finished == {pending}
                pending.result()

        assert supervisor.snapshot().stop_completed
        assert supervisor.snapshot().decisions == 0
        assert supervisor._pending_decision is None

    asyncio.run(run())


@pytest.mark.parametrize("crosses_cutoff", [False, True])
def test_opening_admission_keeps_forced_exit_cutoff_through_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crosses_cutoff: bool
) -> None:
    from simple_ai_trading import polymarket_live as live_module
    from simple_ai_trading.polymarket_sdk_transport import current_order_dispatch
    from test_polymarket_autonomous import _Venue as QuoteVenue
    import test_polymarket_live as live_fixtures

    provider = SimpleNamespace()
    supervisor = _supervisor(tmp_path, provider=provider)
    market = _market()
    supervisor.forced_exit_seconds = 45
    cutoff = market.end_ms - supervisor.forced_exit_seconds * 1_000
    observed_at_ms = cutoff - 500
    supervisor._clock_ms = lambda: observed_at_ms
    provider.decide = lambda *, portfolio, **_kwargs: PolymarketAutonomousDecision(
        proposals=(
            replace(
                _proposal(supervisor.promotion),
                risk_state_sha256=portfolio.risk_state.risk_state_sha256,
                decision_time_ms=observed_at_ms,
                expires_at_ms=observed_at_ms + 900,
                proposal_sha256="",
            ),
        )
    )
    monkeypatch.setattr(
        live_module, "time", SimpleNamespace(time=lambda: observed_at_ms / 1_000)
    )
    monkeypatch.setattr(live_fixtures, "NOW_MS", observed_at_ms)
    venue = live_fixtures.FakeVenue()
    venue.funding_balance = Decimal("10000")
    venue.open_quote = QuoteVenue(observed_at_ms=observed_at_ms).open_quote
    supervisor.coordinator = live_module.PolymarketLiveCoordinator(
        venue, supervisor.ledger, risk_limits=live_fixtures.RISK_LIMITS
    )
    supervisor._wallet_capital_gate_passed = True
    submit = venue.submit_order

    def submit_at_dispatch(prepared):
        nonlocal observed_at_ms
        admission = current_order_dispatch()
        assert admission is not None
        if crosses_cutoff:
            observed_at_ms = cutoff
        admission.assert_current()
        admission.begin_transmission()
        return submit(prepared)

    venue.submit_order = submit_at_dispatch

    async def evaluate_and_apply() -> None:
        decision = await supervisor._decision((market,), observed_at_ms=observed_at_ms)
        assert decision is not None
        await supervisor._apply_decision(
            decision, market, observed_at_ms=observed_at_ms
        )

    asyncio.run(evaluate_and_apply())
    (record,) = supervisor.ledger.records()
    if not crosses_cutoff:
        assert record.state == "live"
        assert venue.submit_calls == 1
        return

    assert venue.submit_calls == 0
    assert record.state == "rejected"
    assert record.failure_code == "admission_revoked_before_http_dispatch"
    assert supervisor.snapshot().blocked_opens == 1


@pytest.mark.parametrize("transition", ["locks", "reductions"])
def test_elapsed_cutoff_blocks_inventory_buy_and_preserves_owned_sale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transition: str
) -> None:
    provider = SimpleNamespace()
    supervisor = _supervisor(tmp_path, provider=provider)
    market = _market()
    observed_at_ms = market.end_ms - supervisor.forced_exit_seconds * 1_000 - 500
    supervisor._clock_ms = lambda: observed_at_ms
    proposal = (
        _lock(supervisor.promotion)
        if transition == "locks"
        else _reduction(supervisor.promotion)
    )
    provider.decide = lambda **_kwargs: PolymarketAutonomousDecision(
        **{transition: (proposal,)}
    )

    async def run() -> None:
        loop = asyncio.get_running_loop()
        monotonic = loop.time
        elapsed = 0.0
        monkeypatch.setattr(loop, "time", lambda: monotonic() + elapsed)
        decision = await supervisor._decision((market,), observed_at_ms=observed_at_ms)
        assert decision is not None and decision.source_admission_check is not None
        elapsed = 0.5

        if transition == "locks":
            with pytest.raises(PolymarketLiveBlocked, match="forced-exit window"):
                decision.source_admission_check()
        else:
            decision.source_admission_check()

    asyncio.run(run())


def test_model_revalidates_action_groups_before_dispatch(tmp_path: Path) -> None:
    provider = SimpleNamespace()
    supervisor = _supervisor(tmp_path, provider=provider)
    lock = _lock(supervisor.promotion)
    reduction = _reduction(supervisor.promotion)
    with pytest.raises(ValueError, match="cannot mix Polymarket transition types"):
        PolymarketAutonomousDecision(locks=(lock,), reductions=(reduction,))

    malformed = PolymarketAutonomousDecision(locks=(lock,))
    # Inject a producer fault after construction to exercise admission itself.
    object.__setattr__(malformed, "reductions", (reduction,))
    provider.decide = Mock(return_value=malformed)

    with pytest.raises(ValueError, match="cannot mix Polymarket transition types"):
        asyncio.run(supervisor._decision((_market(),), observed_at_ms=NOW_MS))
    provider.decide.assert_called_once()
    assert supervisor.snapshot().decisions == 0


def test_run_with_pre_requested_stop_never_invokes_model(tmp_path: Path) -> None:
    calls = 0

    class Provider:
        def decide(self, **_kwargs: object) -> PolymarketAutonomousDecision:
            nonlocal calls
            calls += 1
            return PolymarketAutonomousDecision()

    supervisor = _supervisor(tmp_path, provider=Provider())
    supervisor.request_stop()
    asyncio.run(supervisor.run())

    assert calls == 0
    assert supervisor.snapshot().stop_completed is True
    assert supervisor.snapshot().stop_requested is True
    assert supervisor.snapshot().wallet_capital_gate_passed is False
    assert supervisor.snapshot().wallet_capital_support_quote == "0"


def test_wallet_capital_gate_fails_closed_without_blocking_supervision(
    tmp_path: Path,
) -> None:
    supervisor = _supervisor(
        tmp_path,
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
        wallet_balance=Decimal("9999.99"),
    )
    with localcontext() as context:
        context.prec = 3
        asyncio.run(supervisor.run(duration_seconds=0.01))

    snapshot = supervisor.snapshot()
    assert snapshot.stop_completed is True
    assert snapshot.wallet_capital_gate_passed is False
    assert snapshot.wallet_capital_support_quote == "9999.99"
    assert snapshot.entry_allowed is False


def test_run_supervises_non_authoritative_predictor_data_service(
    tmp_path: Path,
) -> None:
    started = False
    stopped = False

    class PredictorData:
        trading_authority = False

        async def run(self, stop: asyncio.Event) -> None:
            nonlocal started, stopped
            started = True
            await stop.wait()
            stopped = True

    supervisor = _supervisor(
        tmp_path,
        provider=SimpleNamespace(decide=lambda **_kwargs: None),
        decision_data=PredictorData(),
    )
    asyncio.run(supervisor.run(duration_seconds=0.01))

    assert started is True
    assert stopped is True
    assert supervisor.snapshot().binance_execution_connected is False


def test_predictor_data_service_with_authority_is_rejected(
    tmp_path: Path,
) -> None:
    class PredictorData:
        trading_authority = True

        async def run(self, stop: asyncio.Event) -> None:
            await stop.wait()

    with pytest.raises(PolymarketLiveBlocked, match="no trading authority"):
        _supervisor(
            tmp_path,
            provider=SimpleNamespace(decide=lambda **_kwargs: None),
            decision_data=PredictorData(),
        )


def test_unexpected_predictor_data_exit_stops_before_model_decision(
    tmp_path: Path,
) -> None:
    calls = 0

    class Provider:
        def decide(self, **_kwargs: object) -> PolymarketAutonomousDecision:
            nonlocal calls
            calls += 1
            return PolymarketAutonomousDecision()

    class PredictorData:
        trading_authority = False

        async def run(self, _stop: asyncio.Event) -> None:
            raise ConnectionError("predictor feed failed")

    supervisor = _supervisor(
        tmp_path,
        provider=Provider(),
        decision_data=PredictorData(),
    )

    with pytest.raises(
        RuntimeError,
        match="critical_service_exit:predictor_market_data:ConnectionError",
    ):
        asyncio.run(supervisor.run())

    assert calls == 0
    assert supervisor.snapshot().stop_requested is True
    assert supervisor.snapshot().stop_completed is True


def test_unexpected_safety_service_exit_stops_before_model_decision(
    tmp_path: Path,
) -> None:
    calls = 0

    class Provider:
        def decide(self, **_kwargs: object) -> PolymarketAutonomousDecision:
            nonlocal calls
            calls += 1
            return PolymarketAutonomousDecision()

    supervisor = _supervisor(tmp_path, provider=Provider())

    async def failed_stream(_stop: asyncio.Event) -> None:
        raise ConnectionError("authenticated stream failed")

    supervisor.user_stream.run = failed_stream  # type: ignore[method-assign]

    with pytest.raises(
        RuntimeError,
        match=("critical_service_exit:authenticated_user_stream:ConnectionError"),
    ):
        asyncio.run(supervisor.run())

    assert calls == 0
    assert supervisor.snapshot().stop_requested is True
    assert supervisor.snapshot().stop_completed is True
    assert supervisor.snapshot().last_fault == (
        "critical_service_exit:authenticated_user_stream:ConnectionError"
    )
