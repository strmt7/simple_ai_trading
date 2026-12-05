"""Branch-coverage tests for the objective scoring module."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from simple_ai_trading.assets import DEFAULT_AGGRESSIVE_LEVERAGE
from simple_ai_trading.backtest import BacktestResult
from simple_ai_trading import objective as obj


def _sample_stdev(values: tuple[float, ...]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _profit_factor(gross_profit: float, gross_loss: float) -> float:
    if gross_loss > 0.0:
        return gross_profit / gross_loss
    if gross_profit > 0.0:
        return 999.0
    return 0.0


def _max_consecutive_losses(pnls: tuple[float, ...]) -> int:
    longest = 0
    current = 0
    for pnl in pnls:
        if pnl < 0.0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _scaled_pnls(total: float, count: int = 10) -> tuple[float, ...]:
    if count <= 0:
        return ()
    if total < 0.0:
        return tuple(total / count for _ in range(count))
    weights = tuple(float(index + 1) for index in range(count))
    scaled = [total * weight / sum(weights) for weight in weights]
    scaled[-1] += total - sum(scaled)
    return tuple(scaled)


def _trade_log(pnls: tuple[float, ...], returns: tuple[float, ...]) -> tuple[dict[str, object], ...]:
    trades: list[dict[str, object]] = []
    for index, (net_pnl, return_pct) in enumerate(zip(pnls, returns, strict=True)):
        entry_fee = 0.05
        exit_fee = 0.05
        realized = net_pnl + entry_fee + exit_fee
        trades.append({
            "opened_at": int(index * 120_000),
            "closed_at": int(index * 120_000 + 60_000),
            "side": 1,
            "gross_notional": 500.0,
            "entry_price": 100.0,
            "exit_mark_price": max(0.01, 100.0 + realized),
            "realized_pnl": float(realized),
            "net_pnl": float(net_pnl),
            "return_pct": float(return_pct),
            "entry_fee": entry_fee,
            "exit_fee": exit_fee,
            "exit_reason": "take_profit_close" if net_pnl > 0.0 else "stop_loss_close",
        })
    return tuple(trades)


def _equity_curve(starting_cash: float, pnls: tuple[float, ...]) -> tuple[dict[str, float | int], ...]:
    equity = float(starting_cash)
    peak = equity
    points: list[dict[str, float | int]] = [{
        "timestamp": 0,
        "equity": equity,
        "drawdown": 0.0,
        "position_side": 0,
    }]
    for index, pnl in enumerate(pnls, start=1):
        equity += pnl
        peak = max(peak, equity)
        drawdown = 1.0 if equity <= 0.0 and peak > 0.0 else ((peak - equity) / peak if peak else 0.0)
        points.append({
            "timestamp": int(index * 120_000),
            "equity": float(equity),
            "drawdown": float(drawdown),
            "position_side": 0,
        })
    return tuple(points)


def _result(**overrides) -> BacktestResult:
    starting_cash = float(overrides.get("starting_cash", 1000.0))
    requested_realized = float(overrides.get("realized_pnl", 100.0))
    requested_closed_trades = int(overrides.get("closed_trades", overrides.get("trades", 10)))
    pnls = tuple(float(value) for value in overrides.get("trade_pnls", _scaled_pnls(requested_realized, requested_closed_trades)))
    return_denominator = max(1.0, abs(starting_cash))
    returns = tuple(float(value) for value in overrides.get("trade_returns", tuple(value / return_denominator for value in pnls)))
    gross_profit = sum(value for value in pnls if value > 0.0)
    gross_loss = abs(sum(value for value in pnls if value < 0.0))
    realized_pnl = float(overrides.get("realized_pnl", sum(pnls)))
    ending_cash = float(overrides.get("ending_cash", starting_cash + realized_pnl))
    buy_hold_pnl = float(overrides.get("buy_hold_pnl", 80.0))
    edge_vs_buy_hold = float(overrides.get("edge_vs_buy_hold", realized_pnl - buy_hold_pnl))
    closed_trades = int(overrides.get("closed_trades", len(pnls)))
    trades = int(overrides.get("trades", closed_trades))
    curve = tuple(overrides.get("equity_curve", _equity_curve(starting_cash, pnls)))
    max_drawdown = max(float(point["drawdown"]) for point in curve) if curve else 0.0
    base = dict(
        starting_cash=starting_cash,
        ending_cash=ending_cash,
        realized_pnl=realized_pnl,
        win_rate=(sum(1 for value in pnls if value > 0.0) / len(pnls) if pnls else 0.0),
        trades=trades,
        max_drawdown=max_drawdown,
        closed_trades=closed_trades,
        gross_exposure=500.0,
        total_fees=0.1 * len(pnls),
        stopped_by_drawdown=False,
        max_exposure=500.0,
        trades_per_day_cap_hit=0,
        equity_curve=curve,
        trade_pnls=pnls,
        trade_returns=returns,
        trade_log=_trade_log(pnls, returns) if len(pnls) == len(returns) else (),
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        profit_factor=_profit_factor(gross_profit, gross_loss),
        expectancy=sum(pnls) / len(pnls) if pnls else 0.0,
        average_trade_return=sum(returns) / len(returns) if returns else 0.0,
        trade_return_stdev=_sample_stdev(returns),
        max_consecutive_losses=_max_consecutive_losses(pnls),
        buy_hold_pnl=buy_hold_pnl,
        edge_vs_buy_hold=edge_vs_buy_hold,
    )
    base.update(overrides)
    return BacktestResult(**base)


def test_available_and_describe():
    names = obj.available_objectives()
    assert set(names) == {"conservative", "regular", "aggressive"}
    described = obj.describe_objectives()
    assert {entry["name"] for entry in described} == {"conservative", "regular", "aggressive"}
    assert all("summary" in entry for entry in described)
    assert obj.RISKY.max_drawdown_rejection <= 0.30
    assert obj.RISKY.training is not None
    assert obj.RISKY.training.max_position_pct <= 0.25
    assert obj.RISKY.training.leverage == pytest.approx(DEFAULT_AGGRESSIVE_LEVERAGE)


def test_get_objective_lookups():
    assert obj.get_objective("DEFAULT").name == "conservative"
    assert obj.get_objective("balanced").name == "regular"
    assert obj.get_objective("risky").name == "aggressive"
    with pytest.raises(ValueError):
        obj.get_objective("")
    with pytest.raises(ValueError):
        obj.get_objective("nonesuch")


def test_scorer_paths_basic():
    result = _result()
    assert math.isfinite(obj.CONSERVATIVE.score(result))
    assert math.isfinite(obj.RISKY.score(result))
    assert obj.DEFAULT.accepts(result) is True
    assert obj.DEFAULT.name == "conservative"


def test_stopped_by_drawdown_penalty_paths():
    r = _result(stopped_by_drawdown=True, closed_trades=10, max_drawdown=0.10)
    for spec in (obj.CONSERVATIVE, obj.DEFAULT, obj.RISKY):
        # scorer still returns a float; acceptance may differ
        assert isinstance(spec.score(r), float)


def test_conservative_rejects_on_drawdown():
    r = _result(max_drawdown=0.5)
    assert obj.CONSERVATIVE.accepts(r) is False


def test_conservative_rejects_on_stopped_by_drawdown():
    r = _result(stopped_by_drawdown=True)
    assert obj.CONSERVATIVE.accepts(r) is False


def test_objectives_reject_liquidation_events():
    r = _result(stopped_by_liquidation=True, liquidation_events=1, liquidation_loss=25.0)

    for spec in (obj.CONSERVATIVE, obj.REGULAR, obj.AGGRESSIVE):
        assert spec.accepts(r) is False
        assert "liquidation_events>0" in spec.rejection_reasons(r)


def test_min_closed_trades_gate():
    unexplained = _result(closed_trades=3)
    risk_gated = _result(closed_trades=3, regime_entry_skips=6)

    assert obj.CONSERVATIVE.accepts(unexplained) is False
    assert "closed_trades<5" in obj.CONSERVATIVE.rejection_reasons(unexplained)
    assert obj.CONSERVATIVE.accepts(risk_gated) is True


def test_min_realized_pnl_gate():
    r = _result(realized_pnl=-0.01, closed_trades=10)
    assert obj.REGULAR.accepts(r) is False
    ranked = obj.rank_candidates([({"id": "negative"}, r)], obj.REGULAR)
    assert "realized_pnl<=0.0" in ranked[0]["reject_reason"]


def test_positive_pnl_negative_buy_hold_edge_is_rejected():
    r = _result(
        realized_pnl=25.0,
        buy_hold_pnl=80.0,
        edge_vs_buy_hold=-55.0,
        closed_trades=10,
    )

    assert obj.REGULAR.accepts(r) is False
    ranked = obj.rank_candidates([({"id": "underperformer"}, r)], obj.REGULAR)
    assert ranked[0]["accepted"] is False
    assert ranked[0]["score"] == float("-inf")
    assert "edge_vs_buy_hold<0.0" in ranked[0]["reject_reason"]
    assert "market_edge_pct<0.003" in ranked[0]["reject_reason"]
    assert obj.DEFAULT.reject_reason(r) == "edge_vs_buy_hold<0.0; market_edge_pct<0.002"


def test_rejection_reasons_are_stable_machine_labels():
    r = _result(realized_pnl=-1.0, closed_trades=3, buy_hold_pnl=1.0, edge_vs_buy_hold=-2.0)

    reasons = obj.REGULAR.rejection_reasons(r)

    for expected in ("realized_pnl<=0.0", "edge_vs_buy_hold<0.0", "market_edge_pct<0.003"):
        assert expected in reasons


def test_market_edge_must_clear_material_threshold() -> None:
    barely_profitable = _result(realized_pnl=10.0, buy_hold_pnl=9.5, edge_vs_buy_hold=0.5)

    reasons = obj.REGULAR.rejection_reasons(barely_profitable)

    assert "market_edge_pct<0.003" in reasons
    assert obj.REGULAR.accepts(barely_profitable) is False


def test_path_quality_gates_reject_fragile_profitable_models():
    weak_factor = _result(profit_factor=1.04)
    weak_expectancy = _result(expectancy=0.0)
    long_loss_streak = _result(max_consecutive_losses=6)

    assert "profit_factor<1.1" in obj.CONSERVATIVE.rejection_reasons(weak_factor)
    assert "expectancy<=0.0" in obj.REGULAR.rejection_reasons(weak_expectancy)
    assert "max_consecutive_losses>5" in obj.REGULAR.rejection_reasons(long_loss_streak)


def test_path_quality_rejects_single_outlier_profit_concentration():
    outlier_path = _result(
        realized_pnl=103.0,
        ending_cash=1103.0,
        trade_pnls=(80.0, -1.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0),
        gross_profit=104.0,
        gross_loss=1.0,
        profit_factor=104.0,
        expectancy=10.3,
        max_consecutive_losses=1,
        buy_hold_pnl=80.0,
        edge_vs_buy_hold=23.0,
    )

    assert "single_trade_profit_share>0.55" in obj.CONSERVATIVE.rejection_reasons(outlier_path)
    assert "single_trade_profit_share>0.65" in obj.REGULAR.rejection_reasons(outlier_path)
    assert "single_trade_profit_share>0.75" in obj.AGGRESSIVE.rejection_reasons(outlier_path)


def test_path_quality_concentration_gate_requires_complete_trade_pnl_evidence():
    incomplete_path = _result(
        closed_trades=6,
        trade_pnls=(80.0,),
        gross_profit=80.0,
        gross_loss=0.0,
        profit_factor=999.0,
        expectancy=13.0,
        max_consecutive_losses=0,
    )

    assert all(
        not reason.startswith("single_trade_profit_share>")
        for reason in obj.AGGRESSIVE.rejection_reasons(incomplete_path)
    )


def test_path_quality_gates_reject_legacy_payloads_without_trade_evidence():
    legacy = _result(
        trade_pnls=(),
        trade_returns=(),
        gross_profit=0.0,
        gross_loss=0.0,
        profit_factor=0.0,
        expectancy=0.0,
        max_consecutive_losses=0,
    )

    assert obj.CONSERVATIVE.accepts(legacy) is False
    assert "realized_pnl<=0.0" in obj.CONSERVATIVE.rejection_reasons(legacy)


def test_path_quality_gates_reject_stale_path_quality_metrics():
    raw_path = _result(
        closed_trades=3,
        trade_pnls=(10.0, -20.0, -1.0),
        trade_returns=(0.010, -0.020, -0.001),
        gross_profit=0.0,
        gross_loss=0.0,
        profit_factor=0.0,
        expectancy=0.0,
        max_consecutive_losses=0,
    )
    stale_winner = _result(
        closed_trades=4,
        trade_pnls=(6.0, 7.0, 8.0, 9.0),
        trade_returns=(0.006, 0.007, 0.008, 0.009),
        gross_profit=0.0,
        gross_loss=0.0,
        profit_factor=0.0,
        expectancy=0.0,
        max_consecutive_losses=0,
    )

    reasons = obj.REGULAR.rejection_reasons(raw_path)

    assert "profit_factor<1.05" in reasons
    assert "expectancy<=0.0" in reasons
    assert obj.REGULAR.accepts(stale_winner) is False
    assert "financial_sanity_failed" in obj.REGULAR.rejection_reasons(stale_winner)


def test_trade_frequency_gate_allows_risk_gated_inactivity_without_forcing_trades() -> None:
    days = 5
    pnls = (20.0, 20.0, 20.0, 20.0, 20.0)
    returns = (0.02, 0.02, 0.02, 0.02, 0.02)
    daily_log = tuple(
        {
            **trade,
            "opened_at": day * 86_400_000,
            "closed_at": day * 86_400_000 + 60_000,
        }
        for day, trade in enumerate(_trade_log(pnls, returns))
    )
    sparse_safe = _result(
        closed_trades=5,
        trade_pnls=pnls,
        trade_returns=returns,
        equity_curve=(
            {"timestamp": 0, "equity": 1000.0, "drawdown": 0.0, "position_side": 0},
            {"timestamp": days * 86_400_000, "equity": 1100.0, "drawdown": 0.0, "position_side": 0},
        ),
        trade_log=daily_log,
        regime_entry_skips=20,
    )
    sparse_unexplained = _result(
        closed_trades=5,
        trade_pnls=pnls,
        trade_returns=returns,
        equity_curve=sparse_safe.equity_curve,
        trade_log=sparse_safe.trade_log,
        regime_entry_skips=0,
    )

    assert obj.CONSERVATIVE.accepts(sparse_safe) is True
    assert "trades_per_day<2.0" in obj.CONSERVATIVE.rejection_reasons(sparse_unexplained)


def test_safe_and_return_ratio_non_finite():
    assert obj._safe(float("nan")) == 0.0
    assert obj._safe(1.2) == pytest.approx(1.2)
    r = _result(starting_cash=0.0, realized_pnl=10.0)
    assert obj._return_ratio(r) == 0.0
    r2 = _result(realized_pnl=float("nan"))
    # scorer should absorb NaN â†’ 0 via _safe
    assert math.isfinite(obj.CONSERVATIVE.score(r2))


def test_max_drawdown_rejection_one_never_rejects_on_drawdown():
    # Manually craft an objective with rejection=1.0 â€” never rejects on drawdown
    spec = replace(obj.DEFAULT, max_drawdown_rejection=1.0, min_closed_trades=0)
    curve = (
        {"timestamp": 0, "equity": 1000.0, "drawdown": 0.0, "position_side": 0},
        {"timestamp": 60_000, "equity": 10.0, "drawdown": 0.99, "position_side": 0},
        {"timestamp": 120_000, "equity": 1100.0, "drawdown": 0.0, "position_side": 0},
    )
    assert spec.accepts(_result(max_drawdown=0.99, equity_curve=curve)) is True


def test_rank_candidates_orders_accepted_first():
    winning = _result(realized_pnl=500.0, closed_trades=10)
    losing = _result(realized_pnl=-100.0, buy_hold_pnl=0.0, edge_vs_buy_hold=-100.0, closed_trades=1)
    ranked = obj.rank_candidates(
        [({"id": "loser"}, losing), ({"id": "winner"}, winning)],
        obj.CONSERVATIVE,
    )
    assert ranked[0]["params"]["id"] == "winner"
    assert ranked[0]["accepted"] is True
    assert ranked[1]["accepted"] is False
    assert ranked[1]["score"] == float("-inf")
    assert ranked[1]["reject_reason"]


def test_rank_candidates_records_stopped_by_drawdown_reason():
    bad = _result(stopped_by_drawdown=True, max_drawdown=0.3, closed_trades=5)
    ranked = obj.rank_candidates([({"id": "x"}, bad)], obj.CONSERVATIVE)
    assert "stopped_by_drawdown" in ranked[0]["reject_reason"]


def test_rank_candidates_hard_gate_fallback_reason():
    # Build a fake objective where the only rejection is a hard gate we can't
    # describe via the declared reasons â€” forces the "hard-gate-failed" default.
    class _Custom(obj.ObjectiveSpec):
        pass

    spec = replace(obj.DEFAULT, min_closed_trades=0, max_drawdown_rejection=1.0)
    # accepts is overridden implicitly by replace? No â€” but we can use a subclass
    def never(_):
        return False

    spec_obj = replace(spec)  # keep dataclass happy
    # attach an accepts-always-False shim by wrapping
    class _Wrap:
        def __init__(self, inner):
            self._inner = inner
            self.name = inner.name
            self.label = inner.label
            self.summary = inner.summary
            self.long_description = inner.long_description
            self.min_closed_trades = inner.min_closed_trades
            self.min_realized_pnl = inner.min_realized_pnl
            self.max_drawdown_rejection = inner.max_drawdown_rejection
            self.scorer = inner.scorer
            self.training = inner.training

        def score(self, result):
            return 0.0

        def accepts(self, _result):
            return False

    wrapped = _Wrap(spec_obj)
    ranked = obj.rank_candidates([({"id": "x"}, _result())], wrapped)
    assert ranked[0]["reject_reason"] == "hard-gate-failed"


def test_objective_training_dataclass_defaults_present():
    for spec in (obj.CONSERVATIVE, obj.DEFAULT, obj.RISKY):
        assert spec.training is not None
        assert spec.training.epochs > 0
        assert spec.min_realized_pnl == pytest.approx(0.0)


def test_rank_candidates_evaluates_registered_gate_once_per_result(monkeypatch):
    original = obj.ObjectiveSpec.rejection_reasons
    evaluated = []

    def track(spec, result):
        evaluated.append(result)
        return original(spec, result)

    monkeypatch.setattr(obj.ObjectiveSpec, "rejection_reasons", track)
    rejected = _result(realized_pnl=-100.0, buy_hold_pnl=0.0)
    accepted = _result()
    ranked = obj.rank_candidates(
        [({"id": "bad"}, rejected), ({"id": "good"}, accepted)], obj.REGULAR
    )
    assert evaluated == [rejected, accepted]
    assert [row["params"]["id"] for row in ranked] == ["good", "bad"]
    assert ranked[0]["reject_reason"] is None
    assert ranked[1]["reject_reason"] == "; ".join(original(obj.REGULAR, rejected))
    assert ranked[1]["raw_score"] == obj.REGULAR.score(rejected)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_rank_candidates_rejects_unavailable_raw_score(score):
    accepted = _result()
    spec = replace(obj.REGULAR, scorer=lambda _result: score)
    ranked = obj.rank_candidates([({"id": "result"}, accepted)], spec)
    assert ranked == [
        {
            "params": {"id": "result"},
            "score": float("-inf"),
            "raw_score": None,
            "result": accepted,
            "accepted": False,
            "reject_reason": "objective_score_unavailable",
        }
    ]


def test_rank_candidates_retains_existing_gate_reasons_for_unavailable_score():
    rejected = _result(realized_pnl=-100.0, buy_hold_pnl=0.0)
    spec = replace(obj.REGULAR, scorer=lambda _result: float("nan"))
    ranked = obj.rank_candidates([({}, rejected)], spec)
    assert ranked[0]["reject_reason"] == "; ".join(
        [*obj.REGULAR.rejection_reasons(rejected), "objective_score_unavailable"]
    )
    assert ranked[0]["raw_score"] is None


@pytest.mark.parametrize("score", [True, "5", 10**400])
def test_rank_candidates_rejects_unrepresentable_custom_score(score):
    class CustomObjective:
        def score(self, _result):
            return score

        def accepts(self, _result):
            return True

    result = _result()
    ranked = obj.rank_candidates([({}, result)], CustomObjective())
    assert ranked[0]["accepted"] is False
    assert ranked[0]["score"] == float("-inf")
    assert ranked[0]["raw_score"] is None
    assert ranked[0]["reject_reason"] == "objective_score_unavailable"


def test_rank_candidates_preserves_stable_order_at_equal_scores_and_rejections():
    winning = _result()
    losing = _result(realized_pnl=-100.0, buy_hold_pnl=0.0)
    rows = [
        ({"id": "bad1"}, losing),
        ({"id": "good1"}, winning),
        ({"id": "bad2"}, losing),
        ({"id": "good2"}, winning),
    ]
    ranked = obj.rank_candidates(rows, replace(obj.REGULAR, scorer=lambda _: 0.5))
    assert [row["params"]["id"] for row in ranked] == [
        "good1",
        "good2",
        "bad1",
        "bad2",
    ]
    assert [row["raw_score"] for row in ranked] == [0.5] * 4


def test_rank_candidates_preserves_custom_acceptance_and_reason_contract():
    class CustomObjective:
        def score(self, _result):
            return 1.0

        def accepts(self, _result):
            return False

        def rejection_reasons(self, _result):
            return ["custom-gate"]

    ranked = obj.rank_candidates([({}, _result())], CustomObjective())
    assert ranked[0]["accepted"] is False
    assert ranked[0]["raw_score"] == 1.0
    assert ranked[0]["reject_reason"] == "custom-gate"
