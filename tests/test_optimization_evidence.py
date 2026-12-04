from __future__ import annotations

import json
import gzip
import sqlite3
import statistics
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from simple_ai_trading.api import Candle
from simple_ai_trading.assets import DEFAULT_REGULAR_LEVERAGE
from simple_ai_trading.backtest import BacktestResult
from simple_ai_trading.execution_simulation import SymbolExecutionProfile
from simple_ai_trading.features import FeatureAccelerationError, ModelRow
from simple_ai_trading import optimization_evidence as oe
from simple_ai_trading.market_store import AggTrade, MarketDataStore
from simple_ai_trading.model import HybridExpert, TrainedModel
from simple_ai_trading.objective import get_objective
from simple_ai_trading.types import StrategyConfig


def _candle(index: int, *, interval_ms: int = 1000, close: float = 100.0) -> Candle:
    open_time = index * interval_ms
    return Candle(
        open_time=open_time,
        open=close,
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        volume=10.0,
        close_time=open_time + interval_ms - 1,
        quote_volume=close * 10.0,
        trade_count=100,
    )


def _passing_edge_preflight(*_args, **_kwargs) -> dict[str, object]:
    evidence = {
        "signal_count": 100,
        "net_mean_edge_bps": 1.0,
        "hit_rate": 0.60,
        "severe_regime_blocked_signal_count": 0,
    }
    return {
        "evaluated": True,
        "reject_reason": None,
        "min_training_signals": 20,
        "min_selection_signals": 5,
        "training": dict(evidence),
        "selection": dict(evidence),
    }


def _evidence(
    symbol: str,
    *,
    accepted: bool,
    roi_pct: float,
    closed_trades: int,
    realized_pnl: float | None = None,
) -> oe.BacktestEvidence:
    pnl = roi_pct * 10.0 if realized_pnl is None else realized_pnl
    return oe.BacktestEvidence(
        round_id="round-test",
        symbol=symbol,
        objective="conservative",
        risk_level="conservative",
        leverage=5.0,
        effective_leverage=5.0,
        leverage_applies=True,
        risk_per_trade=0.005,
        max_position_pct=0.1,
        max_drawdown_limit_pct=10.0,
        accepted=accepted,
        reason=None if accepted else "test rejection",
        start_utc="2026-01-01T00:00:00Z",
        end_utc="2026-01-02T00:00:00Z",
        duration_years=1.0 / 365.25,
        candles=1000,
        rows=500,
        training_rows=400,
        training_positive_rate_pct=50.0,
        model_candidate_count=3,
        model_selected_candidate="default",
        model_selection_score=1.0,
        candidate_diagnostics_path="candidate-diagnostics.csv",
        model_training_backend_kind="directml",
        model_training_backend_device="privateuseone:0",
        probability_calibration_backend_kind="directml",
        probability_calibration_backend_device="privateuseone:0",
        threshold_source="round_selection_backtest",
        threshold_calibration_score=1.0,
        threshold_calibration_pnl=pnl,
        threshold_calibration_trades=max(0, closed_trades),
        threshold_diagnostic_best_threshold=0.66,
        threshold_diagnostic_best_score=1.0,
        threshold_diagnostic_best_pnl=pnl,
        threshold_diagnostic_best_trades=max(0, closed_trades),
        decision_threshold=0.66,
        round_selection_gate_passed=accepted,
        round_selection_reject_reason=None if accepted else "test selection rejection",
        model_quality_warnings="",
        meta_label_policy_reason=None,
        starting_cash=1000.0,
        ending_cash=1000.0 + pnl,
        realized_pnl=pnl,
        roi_pct=roi_pct,
        buy_hold_pnl=-50.0,
        buy_hold_roi_pct=-5.0,
        edge_vs_buy_hold=pnl + 50.0,
        market_edge_pct=max(0.0, roi_pct),
        max_drawdown_pct=1.0,
        trades=closed_trades,
        closed_trades=closed_trades,
        win_rate_pct=60.0 if closed_trades else 0.0,
        total_fees=1.0 if closed_trades else 0.0,
        profit_factor=1.4 if accepted else 0.0,
        expectancy=pnl / closed_trades if closed_trades else 0.0,
        avg_trade_return_pct=roi_pct / closed_trades if closed_trades else 0.0,
        max_consecutive_losses=1 if closed_trades else 0,
        low_liquidity_sample_rate_pct=0.0,
        weekend_sample_rate_pct=0.0,
        scoring_backend_kind="directml",
        scoring_backend_device="privateuseone:0",
        chart_path="chart.svg",
        timeline_csv_path="timeline.csv",
    )


def test_round_model_candidates_prioritize_path_aware_scalps_for_default_promotion_count() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)

    candidates = oe._round_model_candidates(objective, strategy, feature_cfg, 5)
    names = [candidate.name for candidate in candidates]

    assert names == [
        "default",
        "path_scalp_30s_forward",
        "path_scalp_30s_downside",
        "path_scalp_90s_forward",
        "path_scalp_90s_downside",
    ]
    assert candidates[1].feature_cfg.label_mode == "triple_barrier"
    assert candidates[1].focal_gamma == pytest.approx(0.0)
    assert candidates[1].feature_cfg.label_lookahead >= 30
    assert candidates[1].feature_cfg.label_volatility_window == 0
    assert candidates[1].feature_cfg.label_volatility_multiplier == pytest.approx(0.0)
    assert candidates[2].feature_cfg.label_mode == "downside_triple_barrier"
    assert candidates[2].focal_gamma == pytest.approx(0.0)
    assert candidates[2].feature_cfg.label_lookahead >= 30
    assert candidates[3].feature_cfg.label_mode == "triple_barrier"
    assert candidates[3].feature_cfg.label_lookahead >= 90
    assert candidates[4].feature_cfg.label_mode == "downside_triple_barrier"
    cost_floor = oe._round_trip_cost_label_floor(strategy)
    assert candidates[1].feature_cfg.label_threshold >= cost_floor
    assert candidates[2].feature_cfg.label_threshold >= cost_floor
    assert candidates[1].min_position_hold_bars == 2
    assert candidates[1].flat_signal_exit_grace_bars == 2
    assert candidates[1].max_position_hold_bars == candidates[1].feature_cfg.label_lookahead
    assert candidates[2].min_position_hold_bars == 2
    assert candidates[2].flat_signal_exit_grace_bars == 2
    assert all(candidate.signal_threshold >= 0.56 for candidate in candidates)
    activity_strategy = oe._strategy_for_round_candidate(strategy, candidates[1])
    downside_strategy = oe._strategy_for_round_candidate(strategy, candidates[2])
    assert activity_strategy.cooldown_minutes == 0
    assert activity_strategy.liquidity_lookback_bars >= 96
    assert activity_strategy.min_position_hold_bars == 2
    assert activity_strategy.flat_signal_exit_grace_bars == candidates[1].feature_cfg.label_lookahead
    assert activity_strategy.max_position_hold_bars == candidates[1].feature_cfg.label_lookahead
    assert downside_strategy.stop_loss_pct < strategy.stop_loss_pct
    assert downside_strategy.take_profit_pct < strategy.take_profit_pct
    assert downside_strategy.cooldown_minutes == 0
    assert downside_strategy.min_position_hold_bars == 2
    assert downside_strategy.flat_signal_exit_grace_bars == candidates[2].feature_cfg.label_lookahead
    assert downside_strategy.max_position_hold_bars == candidates[2].feature_cfg.label_lookahead

    wider = oe._round_model_candidates(objective, strategy, feature_cfg, 7)
    assert [candidate.name for candidate in wider[5:7]] == [
        "day_trade_frequency_probe_forward",
        "day_trade_frequency_probe_downside",
    ]
    assert wider[5].feature_cfg.label_mode == "forward_return"
    assert wider[6].feature_cfg.label_mode == "downside_forward_return"


def test_round_model_candidates_enable_trade_tape_only_with_real_rows() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)

    without_tape = oe._round_model_candidates(
        objective,
        strategy,
        feature_cfg,
        9,
        market_type="futures",
        has_trade_tape=False,
    )
    with_tape = oe._round_model_candidates(
        objective,
        strategy,
        feature_cfg,
        9,
        market_type="futures",
        has_trade_tape=True,
    )

    assert all("trade_tape" not in candidate.name for candidate in without_tape)
    assert [candidate.name for candidate in with_tape[:7]] == [
        "trade_tape_trend_5m_forward",
        "trade_tape_trend_5m_downside",
        "trade_tape_trend_15m_forward",
        "trade_tape_trend_15m_downside",
        "trade_tape_path_90s_forward",
        "trade_tape_path_90s_downside",
        "trade_tape_imbalance_60s_forward",
    ]
    tape_candidates = [candidate for candidate in with_tape if candidate.name.startswith("trade_tape")]
    assert tape_candidates
    assert all(candidate.feature_cfg.trade_tape_windows for candidate in tape_candidates)
    assert all(
        candidate.feature_cfg.trade_tape_features_per_window == oe.TRADE_TAPE_FEATURES_PER_WINDOW
        for candidate in tape_candidates
    )


def test_round_model_candidates_support_exact_ordered_research_selection() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)

    candidates = oe._round_model_candidates(
        objective,
        strategy,
        feature_cfg,
        requested=1,
        market_type="futures",
        has_trade_tape=True,
        requested_names=("trade_tape_scalp_15s_forward", "trade_tape_imbalance_60s_forward"),
    )

    assert [candidate.name for candidate in candidates] == [
        "trade_tape_scalp_15s_forward",
        "trade_tape_imbalance_60s_forward",
    ]
    with pytest.raises(ValueError, match="Unknown round model candidate"):
        oe._round_model_candidates(
            objective,
            strategy,
            feature_cfg,
            requested=1,
            requested_names=("not-a-real-candidate",),
        )


def test_named_duration_candidates_scale_seconds_to_observed_candle_bars() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)

    per_second = oe._round_model_candidates(
        objective,
        strategy,
        feature_cfg,
        requested=1,
        requested_names=("cost_aware_60m_forward",),
        bar_interval_ms=1_000,
    )[0]
    per_minute = oe._round_model_candidates(
        objective,
        strategy,
        feature_cfg,
        requested=1,
        requested_names=("cost_aware_60m_forward",),
        bar_interval_ms=60_000,
    )[0]

    assert per_second.feature_cfg.label_lookahead == 3_600
    assert per_second.min_position_hold_bars == 300
    assert per_second.flat_signal_exit_grace_bars == 90
    assert per_minute.feature_cfg.label_lookahead == 60
    assert per_minute.max_position_hold_bars == 60
    assert per_minute.min_position_hold_bars == 5
    assert per_minute.flat_signal_exit_grace_bars == 2
    assert oe._median_candle_interval_ms([_candle(index, interval_ms=60_000) for index in range(8)]) == 60_000


def test_edge_preflight_excludes_severe_regime_locked_labels() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(
        StrategyConfig(max_regime_unpredictability=0.60, liquidity_lookback_bars=8),
        objective,
    )
    feature_cfg = replace(
        oe.default_config_for(objective.name, strategy.enabled_features),
        label_lookahead=1,
        label_mode="forward_return",
        label_threshold=0.0001,
    )
    candidate = oe.RoundModelCandidate(
        name="severe-regime-preflight",
        feature_cfg=feature_cfg,
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.60,
    )
    rows = [
        ModelRow(timestamp=index * 1000, close=100.0 + index * 0.1, features=(1.0,), label=1)
        for index in range(20)
    ]

    stats = oe._candidate_edge_preflight_stats(
        rows,
        candidate,
        strategy,
        regime_scores=[0.95] * len(rows),
    )

    assert stats["signal_count"] == 0
    assert stats["severe_regime_blocked_signal_count"] > 0


def test_round_feature_cache_key_separates_trade_tape_feature_space() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    tape_cfg = replace(feature_cfg, trade_tape_windows=(3, 10, 30), trade_tape_features_per_window=12)

    assert oe._round_feature_cache_key(feature_cfg) != oe._round_feature_cache_key(tape_cfg)


def test_objective_defaults_use_day_trading_regime_cooldown() -> None:
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), get_objective("conservative"))

    assert strategy.unpredictability_cooldown_minutes == 12
    assert strategy.max_regime_unpredictability == pytest.approx(0.68)


def test_round_candidate_regime_lookback_scales_with_label_horizon() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(liquidity_lookback_bars=96), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    candidates = oe._round_model_candidates(objective, strategy, feature_cfg, 19)
    long_horizon = next(candidate for candidate in candidates if candidate.name == "cost_aware_30m_forward")

    candidate_strategy = oe._strategy_for_round_candidate(strategy, long_horizon)

    assert long_horizon.feature_cfg.label_lookahead >= 1800
    assert candidate_strategy.liquidity_lookback_bars >= 600
    assert candidate_strategy.liquidity_lookback_bars <= 1800


def test_round_candidate_price_barriers_do_not_shrink_with_leverage() -> None:
    objective = get_objective("conservative")
    feature_cfg = oe.default_config_for(objective.name, StrategyConfig().enabled_features)
    low_leverage = oe.strategy_with_objective_defaults(StrategyConfig(leverage=1.0), objective)
    high_leverage = replace(low_leverage, leverage=15.0)
    candidate = oe._round_model_candidates(
        objective,
        low_leverage,
        feature_cfg,
        1,
        market_type="futures",
    )[0]

    low = oe._strategy_for_round_candidate_market(low_leverage, candidate, market_type="futures")
    high = oe._strategy_for_round_candidate_market(high_leverage, candidate, market_type="futures")

    assert high.stop_loss_pct == pytest.approx(low.stop_loss_pct)
    assert high.take_profit_pct == pytest.approx(low.take_profit_pct)


def test_chronological_calibration_sample_spans_selection_without_randomness() -> None:
    rows = [
        ModelRow(timestamp=index, close=100.0, features=(float(index),), label=index % 2)
        for index in range(101)
    ]

    sample = oe._chronological_calibration_sample(rows, max_rows=11)
    second = oe._chronological_calibration_sample(rows, max_rows=11)

    assert [row.timestamp for row in sample] == [row.timestamp for row in second]
    assert len(sample) == 11
    assert sample[0].timestamp == 0
    assert sample[-1].timestamp == 100
    assert all(left.timestamp < right.timestamp for left, right in zip(sample, sample[1:]))


def test_chronological_split_purges_future_label_overlap() -> None:
    rows = [
        ModelRow(timestamp=index, close=100.0, features=(float(index),), label=index % 2)
        for index in range(100)
    ]

    training, selection, validation, purge_bars = oe._purged_train_selection_validation_split(
        rows,
        label_lookahead=8,
        label_entry_offset=1,
    )

    assert purge_bars == 9
    assert len(training) == 41
    assert len(selection) == 16
    assert len(validation) == 25
    assert training[-1].timestamp + purge_bars < selection[0].timestamp
    assert selection[-1].timestamp + purge_bars < validation[0].timestamp


def test_round_model_candidates_cover_order_flow_before_micro_family() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)

    candidates = oe._round_model_candidates(objective, strategy, feature_cfg, 9)
    names = [candidate.name for candidate in candidates]

    assert names == [
        "default",
        "path_scalp_30s_forward",
        "path_scalp_30s_downside",
        "path_scalp_90s_forward",
        "path_scalp_90s_downside",
        "day_trade_frequency_probe_forward",
        "day_trade_frequency_probe_downside",
        "cost_aware_5m_forward",
        "cost_aware_5m_downside",
    ]
    assert candidates[1].feature_cfg.label_mode == "triple_barrier"
    assert candidates[2].feature_cfg.label_mode == "downside_triple_barrier"
    assert candidates[5].feature_cfg.label_mode == "forward_return"
    assert candidates[6].feature_cfg.label_mode == "downside_forward_return"
    assert candidates[7].feature_cfg.label_mode == "forward_return"
    assert candidates[7].feature_cfg.label_lookahead >= 300
    assert candidates[8].feature_cfg.label_mode == "downside_forward_return"
    assert candidates[8].feature_cfg.label_lookahead >= 300


def test_downside_positive_labels_are_oriented_to_short_side() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    downside = oe.RoundModelCandidate(
        name="downside-test",
        feature_cfg=replace(feature_cfg, label_mode="downside_event_volatility_triple_barrier"),
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.56,
    )
    forward = oe.RoundModelCandidate(
        name="forward-test",
        feature_cfg=replace(feature_cfg, label_mode="triple_barrier"),
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.56,
    )
    model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        quality_warnings=["existing"],
    )

    oe._orient_candidate_model_for_market_side(model, downside)
    oe._orient_candidate_model_for_market_side(model, downside)

    assert model.probability_inverted is True
    assert model.quality_warnings.count("downside_positive_label_oriented_to_short_side") == 1
    assert "existing" in model.quality_warnings

    forward_model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )
    oe._orient_candidate_model_for_market_side(forward_model, forward)

    assert forward_model.probability_inverted is False
    assert "downside_positive_label_oriented_to_short_side" not in forward_model.quality_warnings


def test_downside_candidates_skip_generic_probability_inversion_variant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(timestamp=index * 60_000, close=100.0 + index, features=(1.0,), label=index % 2)
        for index in range(120)
    ]
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = replace(
        oe.default_config_for(objective.name, strategy.enabled_features),
        label_mode="downside_triple_barrier",
    )
    candidate = oe.RoundModelCandidate(
        name="downside-test",
        feature_cfg=feature_cfg,
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.56,
    )
    model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )
    backtest_inversions: list[bool] = []
    phases: list[str] = []

    monkeypatch.setattr(oe, "make_advanced_rows", lambda *_args, **_kwargs: list(rows))
    monkeypatch.setattr(
        oe,
        "train_advanced",
        lambda *_args, **_kwargs: (model, SimpleNamespace(row_count=len(rows), positive_rate=0.5)),
    )
    monkeypatch.setattr(
        oe,
        "calibrate_probability_temperature",
        lambda *_args, **_kwargs: SimpleNamespace(status="fail"),
    )
    observed: dict[str, object] = {}

    def fake_threshold(_rows, threshold_model, *_args, **_kwargs):
        observed["allowed_sides"] = _kwargs.get("allowed_sides")
        observed["long_threshold"] = getattr(threshold_model, "long_decision_threshold", "missing")
        observed["short_threshold"] = getattr(threshold_model, "short_decision_threshold", "missing")
        return SimpleNamespace(
            accepted=False,
            threshold=0.56,
            score=-1.0,
            realized_pnl=-1.0,
            closed_trades=1,
            best_threshold=0.56,
            best_score=-1.0,
            best_realized_pnl=-1.0,
            best_closed_trades=1,
            best_long_threshold=None,
            best_short_threshold=0.56,
            scoring_backend_kind="directml",
            scoring_backend_device="privateuseone:0",
            scoring_backend_reason="",
        )

    monkeypatch.setattr(oe, "calibrate_threshold_for_backtest", fake_threshold)

    def fake_run_backtest(_rows, candidate_model, *_args, **_kwargs):
        backtest_inversions.append(bool(getattr(candidate_model, "probability_inverted", False)))
        return BacktestResult(
            starting_cash=1000.0,
            ending_cash=999.0,
            realized_pnl=-1.0,
            win_rate=0.0,
            trades=1,
            max_drawdown=0.01,
            closed_trades=1,
            gross_exposure=100.0,
            total_fees=1.0,
            stopped_by_drawdown=False,
            max_exposure=100.0,
            trades_per_day_cap_hit=0,
            buy_hold_pnl=0.0,
            edge_vs_buy_hold=-1.0,
            gross_profit=0.0,
            gross_loss=1.0,
            profit_factor=0.0,
            expectancy=-1.0,
            max_consecutive_losses=1,
            scoring_backend_kind="directml",
            scoring_backend_device="privateuseone:0",
        )

    monkeypatch.setattr(oe, "run_backtest", fake_run_backtest)

    result = oe._evaluate_round_model_candidate(
        [_candle(index) for index in range(120)],
        strategy,
        objective,
        candidate,
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="directml",
        batch_size=1024,
        require_gpu=False,
        status_callback=lambda phase, _payload: phases.append(phase),
    )

    assert backtest_inversions == [True]
    assert "inversion_backtest_skipped" in phases
    assert "inversion_backtest_complete" not in phases
    assert result.model.probability_inverted is True
    assert observed["allowed_sides"] == "short"
    assert observed["long_threshold"] is None
    assert observed["short_threshold"] == pytest.approx(0.44)


def test_sparse_label_candidate_skips_training_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(timestamp=index * 1000, close=100.0, features=(0.0,), label=0)
        for index in range(120)
    ]
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    candidate = oe.RoundModelCandidate(
        name="sparse-test",
        feature_cfg=feature_cfg,
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.56,
    )
    phases: list[str] = []

    monkeypatch.setattr(oe, "make_advanced_rows", lambda *_args, **_kwargs: list(rows))

    def fail_train(*_args, **_kwargs):
        raise AssertionError("sparse labels must not reach train_advanced")

    monkeypatch.setattr(oe, "train_advanced", fail_train)

    result = oe._evaluate_round_model_candidate(
        [_candle(index) for index in range(120)],
        strategy,
        objective,
        candidate,
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="cpu",
        batch_size=1024,
        require_gpu=False,
        status_callback=lambda phase, _payload: phases.append(phase),
    )

    assert "training_skipped_sparse_label" in phases
    assert result.score == float("-inf")
    assert result.selection_reject_reason == f"training_positive_rows<{oe.MIN_TRAINING_CLASS_ROWS}"
    assert result.report.row_count == len(result.training_rows)
    assert result.report.positive_rate == pytest.approx(0.0)
    assert result.selection_result.closed_trades == 0
    assert result.selection_result.starting_cash == pytest.approx(1000.0)
    assert result.selection_result.ending_cash == pytest.approx(1000.0)
    assert result.model.decision_threshold == pytest.approx(1.0)
    assert result.model.long_decision_threshold == pytest.approx(1.0)
    assert result.model.threshold_source == "round_selection_rejected_sparse_label_no_entry"
    assert "round_candidate_sparse_label_training_skipped" in result.model.quality_warnings


def test_no_edge_candidate_skips_training_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(
            timestamp=index * 1000,
            close=200.0 - index * 0.01,
            features=(1.0,),
            label=1 if index % 2 == 0 else 0,
        )
        for index in range(1_500)
    ]
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(taker_fee_bps=0.0, slippage_bps=0.0), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    candidate = oe.RoundModelCandidate(
        name="no-edge-test",
        feature_cfg=replace(feature_cfg, label_mode="forward_return", label_lookahead=8),
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.56,
    )
    phases: list[tuple[str, dict[str, object]]] = []

    monkeypatch.setattr(oe, "make_advanced_rows", lambda *_args, **_kwargs: list(rows))

    def fail_train(*_args, **_kwargs):
        raise AssertionError("no-edge labels must not reach train_advanced")

    monkeypatch.setattr(oe, "train_advanced", fail_train)

    result = oe._evaluate_round_model_candidate(
        [_candle(index) for index in range(1_500)],
        strategy,
        objective,
        candidate,
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="cpu",
        batch_size=1024,
        require_gpu=False,
        status_callback=lambda phase, payload: phases.append((phase, dict(payload))),
    )

    phase_names = [phase for phase, _payload in phases]
    preflight = next(payload for phase, payload in phases if phase == "training_edge_preflight_complete")
    assert "training_skipped_edge_preflight" in phase_names
    assert preflight["evaluated"] is True
    assert preflight["training_net_edge_bps"] < 0.0
    assert result.score == float("-inf")
    assert result.selection_reject_reason == "edge_preflight_training_net_edge<=0"
    assert result.model.threshold_source == "round_selection_rejected_edge_preflight_no_entry"
    assert result.model.model_family == "advanced_logistic:edge_preflight_no_entry"
    assert result.model.edge_preflight_evaluated is True
    assert result.model.edge_preflight_training_signal_count >= oe.MIN_EDGE_PREFLIGHT_SIGNAL_ROWS
    assert result.model.edge_preflight_selection_signal_count >= objective.min_closed_trades
    assert result.model.edge_preflight_training_net_edge_bps < 0.0
    assert "round_candidate_edge_preflight_training_skipped" in result.model.quality_warnings


def test_triple_barrier_edge_preflight_uses_path_payoff_not_horizon_close() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(
        StrategyConfig(taker_fee_bps=0.0, slippage_bps=0.0),
        objective,
    )
    feature_cfg = replace(
        oe.default_config_for(objective.name, strategy.enabled_features),
        label_mode="triple_barrier",
        label_threshold=0.006,
        label_lookahead=8,
    )
    candidate = oe.RoundModelCandidate(
        name="path-payoff-test",
        feature_cfg=feature_cfg,
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.56,
    )
    rows = [
        ModelRow(
            timestamp=index * 1000,
            close=200.0 - index * 0.05,
            features=(1.0,),
            label=1 if index < 80 else 0,
        )
        for index in range(120)
    ]

    stats = oe._candidate_edge_preflight_stats(rows, candidate, strategy)

    assert stats["path_barrier_label"] is True
    assert stats["signal_count"] >= 70
    assert stats["net_mean_edge_bps"] < 0.0
    assert stats["hit_rate"] == pytest.approx(0.0)


def test_edge_preflight_uses_symbol_profile_cost_floor_for_barrier_labels() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(
        StrategyConfig(taker_fee_bps=1.0, slippage_bps=5.0),
        objective,
    )
    feature_cfg = replace(
        oe.default_config_for(objective.name, strategy.enabled_features),
        label_mode="triple_barrier",
        label_threshold=0.0017,
        label_lookahead=8,
    )
    candidate = oe.RoundModelCandidate(
        name="profile-floor-test",
        feature_cfg=feature_cfg,
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.56,
    )
    rows = [
        ModelRow(
            timestamp=index * 1000,
            close=100.0 * (1.0 + 0.0003 * index),
            features=(1.0,),
            label=1,
            quote_volume=2_000_000.0,
            trade_count=1_000,
        )
        for index in range(120)
    ]
    profile = SymbolExecutionProfile(
        "BTCUSDT",
        spread_bps=0.1,
        quote_volume=2_000_000_000.0,
        trade_count=2_000_000,
        liquidity_score=1.0,
        latency_ms=0,
        liquidity_haircut=0.0,
    )

    generic = oe._candidate_edge_preflight_stats(rows, candidate, strategy)
    profiled = oe._candidate_edge_preflight_stats(rows, candidate, strategy, symbol_profile=profile)

    assert generic["net_mean_edge_bps"] < 0.0
    assert profiled["net_mean_edge_bps"] > 0.0
    assert profiled["cost_floor_bps"] < generic["cost_floor_bps"]


def test_forward_edge_preflight_uses_next_executable_entry_price() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(
        StrategyConfig(taker_fee_bps=1.0, slippage_bps=1.0),
        objective,
    )
    feature_cfg = replace(
        oe.default_config_for(objective.name, strategy.enabled_features),
        label_mode="forward_return",
        label_threshold=0.001,
        label_lookahead=2,
        label_entry_offset=1,
    )
    candidate = oe.RoundModelCandidate(
        name="next-entry-preflight-test",
        feature_cfg=feature_cfg,
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.56,
    )
    closes = [100.0, 110.0, 105.0, 100.0, 99.0, 98.0, 97.0, 96.0]
    rows = [
        ModelRow(
            timestamp=index * 1000,
            close=close,
            features=(1.0,),
            label=1 if index == 0 else 0,
        )
        for index, close in enumerate(closes)
    ]

    stats = oe._candidate_edge_preflight_stats(rows, candidate, strategy)

    assert stats["signal_count"] == 1
    assert stats["label_entry_offset"] == 1
    assert stats["net_mean_edge_bps"] < 0.0


def test_round_model_candidates_do_not_train_on_sub_cost_intraday_labels() -> None:
    objective = get_objective("conservative")
    strategy = StrategyConfig(
        signal_threshold=0.66,
        taker_fee_bps=1.0,
        slippage_bps=5.0,
    )
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)

    candidates = oe._round_model_candidates(objective, strategy, feature_cfg, 3)
    round_trip_floor = oe._round_trip_cost_label_floor(strategy)
    execution_floor = oe.rule_alpha_take_profit_floor_pct(strategy)
    cost_floor = max(round_trip_floor, execution_floor)

    assert round_trip_floor == pytest.approx(0.0015)
    assert execution_floor > round_trip_floor
    assert [candidate.name for candidate in candidates] == [
        "default",
        "path_scalp_30s_forward",
        "path_scalp_30s_downside",
    ]
    assert all(candidate.feature_cfg.label_threshold >= cost_floor for candidate in candidates)
    assert candidates[1].feature_cfg.label_threshold == pytest.approx(cost_floor + 0.0002)
    assert candidates[2].feature_cfg.label_threshold == pytest.approx(cost_floor + 0.0002)
    assert candidates[1].feature_cfg.label_lookahead >= 30
    assert candidates[2].feature_cfg.label_lookahead >= 30


def test_round_candidate_execution_uses_cost_aware_stop_take_floor() -> None:
    objective = get_objective("conservative")
    strategy = StrategyConfig(
        stop_loss_pct=0.010,
        take_profit_pct=0.022,
        taker_fee_bps=1.0,
        slippage_bps=5.0,
    )
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    candidate = oe._round_model_candidates(objective, strategy, feature_cfg, 3)[1]

    candidate_strategy = oe._strategy_for_round_candidate(strategy, candidate)

    assert strategy.take_profit_pct * candidate.take_profit_multiplier < oe.rule_alpha_take_profit_floor_pct(strategy)
    assert candidate_strategy.stop_loss_pct >= oe.rule_alpha_stop_loss_floor_pct(strategy)
    assert candidate_strategy.take_profit_pct >= oe.rule_alpha_take_profit_floor_pct(strategy)
    assert candidate_strategy.take_profit_pct > candidate_strategy.stop_loss_pct


def test_futures_round_candidates_keep_price_barriers_independent_from_leverage() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)

    spot_candidates = oe._round_model_candidates(
        objective,
        strategy,
        feature_cfg,
        24,
        market_type="spot",
    )
    futures_candidates = oe._round_model_candidates(
        objective,
        strategy,
        feature_cfg,
        24,
        market_type="futures",
    )
    spot_candidate = next(candidate for candidate in spot_candidates if candidate.name == "cost_aware_5m_forward")
    futures_candidate = next(candidate for candidate in futures_candidates if candidate.name == "cost_aware_5m_forward")
    spot_strategy = oe._strategy_for_round_candidate_market(strategy, spot_candidate, market_type="spot")
    futures_strategy = oe._strategy_for_round_candidate_market(strategy, futures_candidate, market_type="futures")

    assert strategy.leverage == pytest.approx(5.0)
    assert futures_candidate.feature_cfg.label_threshold == pytest.approx(spot_candidate.feature_cfg.label_threshold)
    assert futures_strategy.stop_loss_pct == pytest.approx(spot_strategy.stop_loss_pct)
    assert futures_strategy.take_profit_pct == pytest.approx(spot_strategy.take_profit_pct)
    assert futures_strategy.stop_loss_pct >= oe.rule_alpha_stop_loss_floor_pct(strategy)
    assert futures_strategy.take_profit_pct >= oe.rule_alpha_take_profit_floor_pct(strategy)
    assert futures_strategy.take_profit_pct > futures_strategy.stop_loss_pct


def test_round_candidates_use_symbol_specific_execution_cost_floor() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    profile = SymbolExecutionProfile(
        "BTCUSDT",
        spread_bps=0.02,
        quote_volume=10_000_000_000.0,
        trade_count=4_000_000,
        liquidity_score=1.0,
        latency_ms=strategy.latency_buffer_ms,
        liquidity_haircut=strategy.testnet_liquidity_haircut,
    )

    generic_candidates = oe._round_model_candidates(
        objective,
        strategy,
        feature_cfg,
        24,
        market_type="futures",
    )
    specific_candidates = oe._round_model_candidates(
        objective,
        strategy,
        feature_cfg,
        24,
        market_type="futures",
        symbol_profile=profile,
    )
    generic = next(candidate for candidate in generic_candidates if candidate.name == "path_scalp_30s_forward")
    specific = next(candidate for candidate in specific_candidates if candidate.name == "path_scalp_30s_forward")

    assert specific.feature_cfg.label_threshold < generic.feature_cfg.label_threshold
    assert specific.feature_cfg.label_threshold >= oe.rule_alpha_take_profit_floor_pct(
        strategy,
        symbol_profile=profile,
    )


def test_futures_one_second_optimization_requires_prefilled_agg_trades_data(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="futures 1s optimization requires prefilled aggTrades-derived candles"):
        oe.build_round_evidence(
            round_id="round-test",
            client=SimpleNamespace(),
            strategy=StrategyConfig(),
            quote_asset="USDT",
            symbols=["BTCUSDT"],
            interval="1s",
            market_type="futures",
            require_prefilled_data=False,
            data_root=tmp_path / "data",
            docs_root=tmp_path / "docs",
            db_path=tmp_path / "market.sqlite",
        )


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), True])
def test_market_data_health_rejects_invalid_coverage_threshold_before_read(
    tmp_path: Path, threshold
) -> None:
    db_path = tmp_path / "untouched.sqlite"
    with pytest.raises(ValueError, match="minimum coverage ratio must be finite"):
        oe.market_data_health_for_symbol(
            db_path=db_path,
            symbol="BTCUSDC",
            market_type="spot",
            interval="1s",
            min_coverage_ratio=threshold,
        )
    assert not db_path.exists()


@pytest.mark.parametrize("min_rows", [0, 1])
def test_optimizer_health_preserves_a_missing_database_path(
    tmp_path: Path, min_rows: int
) -> None:
    db_path = tmp_path / "absent" / "market.sqlite"
    report = oe.market_data_health_for_symbol(
        db_path=db_path,
        symbol="BTCUSDC",
        market_type="spot",
        interval="1s",
        start_ms=1000,
        end_ms=3000,
        min_rows=min_rows,
        min_coverage_ratio=0,
        max_gap_count=3,
    )
    assert report["status"] == "block"
    assert report["rows"] == 0
    assert report["expected_rows"] == report["gap_count"] == 3
    assert not db_path.parent.exists()
    assert "database_unavailable" in report["reasons"]


def test_optimizer_reads_legacy_candles_without_schema_setup(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy.sqlite"
    with closing(sqlite3.connect(db_path)) as connection:
        connection.executescript(
            """
            CREATE TABLE candles (
                symbol TEXT, market_type TEXT, interval TEXT, open_time INTEGER,
                open REAL, high REAL, low REAL, close REAL, volume REAL,
                close_time INTEGER, source TEXT, ingested_at_ms INTEGER, quote_volume REAL,
                PRIMARY KEY (symbol, market_type, interval, open_time)
            );
            INSERT INTO candles VALUES (
                'BTCUSDC', 'spot', '1s', 1000, 100, 101, 99, 100, 1, 1999, 'legacy', 2000, 99.5
            );
            """
        )
    original = db_path.read_bytes()
    report = oe.market_data_health_for_symbol(
        db_path=db_path,
        symbol="BTCUSDC",
        market_type="spot",
        interval="1s",
        min_rows=1,
    )
    assert report["status"] == "ok"
    assert report["rows"] == 1
    assert report["archive_status_counts"] == {}
    candles = oe.fetch_full_history(
        _SelectionClient(),
        "BTCUSDC",
        "1s",
        db_path=db_path,
        market_type="spot",
        allow_network_backfill=False,
    )
    assert candles == [Candle(1000, 100, 101, 99, 100, 1, 1999, quote_volume=99.5)]
    assert db_path.read_bytes() == original


@pytest.mark.parametrize("with_failed_archive", [False, True])
def test_empty_health_windows_block_even_with_relaxed_thresholds(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    with_failed_archive: bool,
) -> None:
    from simple_ai_trading import entrypoint

    db_path = tmp_path / "market.sqlite"
    symbol, market_type, interval = "BTCUSDC", "spot", "1s"
    with MarketDataStore(db_path) as store:
        store.upsert_candles(symbol, market_type, interval, [_candle(1)])
        if with_failed_archive:
            url = "https://example.test/known-archive.zip"
            assert store.begin_archive_file(
                url=url,
                symbol=symbol,
                market_type=market_type,
                interval=interval,
                period="1970-01-01",
            )
            assert store.complete_archive_file(
                url=url,
                status="error",
                rows_inserted=0,
                bytes_downloaded=123,
                sha256="a" * 64,
            )
    health = oe.market_data_health_for_symbol(
        db_path=db_path,
        symbol=symbol,
        market_type=market_type,
        interval=interval,
        min_rows=0,
        min_coverage_ratio=0,
        max_gap_count=1,
        start_ms=2000,
        end_ms=2000,
    )
    result = entrypoint.main(
        [
            "data-health",
            "--db",
            str(db_path),
            "--symbol",
            symbol,
            "--market",
            market_type,
            "--interval",
            interval,
            "--min-rows",
            "0",
            "--min-coverage-ratio",
            "0",
            "--max-gap-count",
            "1",
            "--start-ms",
            "2000",
            "--end-ms",
            "2000",
            "--json",
        ]
    )
    assert result == 2
    (item,) = json.loads(capsys.readouterr().out)["items"]
    expected_reasons = ["no_candles_in_window"]
    if with_failed_archive:
        expected_reasons.append("archive_errors:1")
    for report in (health, item):
        assert report["status"] == "block"
        assert report["rows"] == 0
        assert report["expected_rows"] == report["gap_count"] == 1
        assert report["reasons"] == expected_reasons
        assert report["warnings"] == []


@pytest.mark.parametrize(
    ("relative_url", "expected_status"),
    [
        ("data/spot/daily/klines/ETHUSDC/1s/ETHUSDC-1s-2026-01-01.zip", "ok"),
        ("data/spot/daily/aggTrades/ETHUSDC/ETHUSDC-aggTrades-2026-01-01.zip", "ok"),
        ("data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip", "block"),
        ("data/futures/um/daily/klines/ETHUSDC/1s/ETHUSDC-1s-2026-01-01.zip", "block"),
        ("data/spot/daily/klines/ETHUSDC/1m/ETHUSDC-1m-2026-01-01.zip", "block"),
        ("data/spot/daily/klines/ETHUSDC/1s/ETHUSDC-1s-2026-01-02.zip", "block"),
        ("data/spot/daily/trades/ETHUSDC/ETHUSDC-trades-2026-01-01.zip", "block"),
        ("legacy-fixture.zip", "ok"),
    ],
    ids=[
        "native",
        "derived",
        "symbol",
        "market",
        "interval",
        "period",
        "product",
        "custom",
    ],
)
def test_market_health_checks_the_scope_of_a_retained_archive(
    tmp_path: Path, relative_url: str, expected_status: str
) -> None:
    db_path = tmp_path / "retained-archive.sqlite"
    url = f"https://data.binance.vision/{relative_url}"
    series = dict(symbol="ETHUSDC", market_type="spot", interval="1s")
    opened = 1_767_225_600_000
    with MarketDataStore(db_path) as store:
        store.upsert_candles(
            **series, candles=[Candle(opened, 100, 101, 99, 100, 1, opened + 999)]
        )
        assert store.begin_archive_file(url=url, **series, period="2026-01-01")
        assert store.complete_archive_file(
            url=url,
            status="complete",
            rows_inserted=1,
            rows_validated=1,
            bytes_downloaded=123,
            sha256="a" * 64,
            checksum_sha256="A" * 64,
            checksum_status="verified",
        )
    options = dict(
        db_path=db_path, min_rows=1, start_ms=opened, end_ms=opened, **series
    )
    strict = oe.market_data_health_for_symbol(**options, require_verified_checksum=True)
    observed = oe.market_data_health_for_symbol(
        **options, require_verified_checksum=False
    )
    assert strict["status"] == expected_status
    assert observed["status"] == "ok"
    assert strict["completed_verified_archive_count"] == int(expected_status == "ok")
    assert strict["checksum_status_counts"] == {"verified": 1}
    if expected_status == "block":
        assert "archive_scope_mismatches:1" in strict["reasons"]
        assert "archive_scope_mismatches:1" in observed["warnings"]


def test_market_data_health_reads_coverage_and_archives_from_one_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "archive-health-snapshot.sqlite"
    url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s/BTCUSDT-1s-1970-01-01.zip"
    digest = "a" * 64
    committed = False

    with MarketDataStore(db_path) as writer:
        writer.upsert_candles("BTCUSDT", "spot", "1s", [_candle(0), _candle(1)])

        class InterposedStore(MarketDataStore):
            def coverage_quality(self, *args, **kwargs):
                nonlocal committed
                result = super().coverage_quality(*args, **kwargs)
                if not committed:
                    committed = True
                    writer.upsert_candles("BTCUSDT", "spot", "1s", [_candle(2)])
                    writer.begin_archive_file(
                        url=url,
                        symbol="BTCUSDT",
                        market_type="spot",
                        interval="1s",
                        period="1970-01-01",
                    )
                    writer.complete_archive_file(
                        url=url,
                        status="complete",
                        rows_inserted=3,
                        bytes_downloaded=1234,
                        sha256=digest,
                        checksum_sha256=digest,
                        checksum_status="verified",
                    )
                return result

        monkeypatch.setattr(oe, "MarketDataStore", InterposedStore)
        settings = dict(
            db_path=db_path,
            symbol="BTCUSDT",
            market_type="spot",
            interval="1s",
            min_rows=2,
            require_verified_checksum=True,
        )
        current = oe.market_data_health_for_symbol(**settings)
        updated = oe.market_data_health_for_symbol(**settings)

    assert current["rows"] == 2
    assert current["status"] == "block"
    assert current["checksum_status_counts"] == {}
    assert "no_verified_archive_checksum" in current["reasons"]
    assert updated["rows"] == 3
    assert updated["status"] == "ok"
    assert updated["checksum_status_counts"] == {"verified": 1}


@pytest.mark.parametrize(
    ("archive_status", "rows_inserted", "checksum_status", "digest_matches"),
    [
        ("error", 3, "verified", True),
        ("started", 3, "verified", True),
        ("complete", 0, "verified", True),
        ("error", 3, "mismatch", False),
        ("complete", 3, "verified", False),
    ],
)
def test_market_data_health_requires_verified_archive_with_imported_rows(
    tmp_path: Path,
    archive_status: str,
    rows_inserted: int,
    checksum_status: str,
    digest_matches: bool,
) -> None:
    db_path = tmp_path / "archive-health-completion.sqlite"
    url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s/BTCUSDT-1s-1970-01-01.zip"
    digest = "a" * 64
    archive_key = dict(
        url=url,
        symbol="BTCUSDT",
        market_type="spot",
        interval="1s",
        period="1970-01-01",
    )
    with MarketDataStore(db_path) as store:
        store.upsert_candles(
            "BTCUSDT", "spot", "1s", [_candle(index) for index in range(3)]
        )
        store.begin_archive_file(**archive_key)
        store.complete_archive_file(
            url=url,
            status="complete" if archive_status == "started" else archive_status,
            rows_inserted=rows_inserted,
            bytes_downloaded=1234,
            sha256=digest,
            checksum_sha256=digest if digest_matches else "b" * 64,
            checksum_status=checksum_status,
        )
        if archive_status == "started":
            store.begin_archive_file(**archive_key)

    report = oe.market_data_health_for_symbol(
        db_path=db_path,
        symbol="BTCUSDT",
        market_type="spot",
        interval="1s",
        min_rows=3,
        require_verified_checksum=True,
    )

    assert report["status"] == "block"
    assert report["checksum_status_counts"] == {checksum_status: 1}
    assert report["completed_verified_archive_count"] == 0
    assert "no_verified_archive_checksum" in report["reasons"]
    if not digest_matches:
        assert "checksum_mismatches:1" in report["reasons"]


@pytest.mark.parametrize(
    ("completion_evidence", "expected_status"),
    [
        ({}, "pass"),
        ({"completed_verified_archive_count": 1}, "pass"),
        ({"completed_verified_archive_count": 0}, "block"),
        ({"completed_verified_archive_count": True}, "block"),
        ({"completed_verified_archive_count": "1"}, "block"),
    ],
)
def test_promotion_grade_contract_requires_supported_archive_completion(
    completion_evidence: dict[str, object], expected_status: str
) -> None:
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    health = [
        {
            "symbol": symbol,
            "status": "ok",
            "interval": "1s",
            "market_type": "spot",
            "gap_count": 0,
            "coverage_ratio": 1.0,
            "span_years": 1.0,
            "checksum_status_counts": {"verified": 1},
            **(completion_evidence if symbol == "BTCUSDT" else {}),
        }
        for symbol in symbols
    ]

    contract = oe.promotion_grade_contract(
        market_type="spot",
        quote_asset="USDT",
        interval="1s",
        selected_symbols=symbols,
        data_health=health,
        critical_analysis={"verdict": "pass"},
        require_prefilled_data=True,
        require_verified_checksum=True,
        min_data_rows=100,
        min_data_years=0.0,
        min_coverage_ratio=0.995,
        max_gap_count=0,
        require_gpu=False,
        backend_kind="cpu",
    )

    assert contract["status"] == expected_status
    if expected_status == "block":
        assert contract["reasons"] == ["data_health_missing_verified_checksum:BTCUSDT"]


@pytest.mark.parametrize(
    ("value", "end_of_day", "expected_ms"),
    [
        ("2039-01-01T00:00:00.002Z", False, 2_177_452_800_002),
        ("2039-01-01T00:00:00.002", False, 2_177_452_800_002),
        ("2039-01-01T05:30:00.003+05:30", False, 2_177_452_800_003),
        ("9999-12-31", True, 253_402_300_799_999),
        ("1969-12-31T23:59:59.999500Z", False, 0),
        (" -1000 ", False, -1000),
        (" ", False, None),
        (None, False, None),
    ],
)
def test_evidence_timestamps_use_exact_utc_milliseconds(
    value: object,
    end_of_day: bool,
    expected_ms: int | None,
) -> None:
    assert oe.parse_evidence_timestamp_ms(value, end_of_day=end_of_day) == expected_ms


@pytest.mark.parametrize(
    "value",
    [True, 2**63, str(2**63), "1.5", "0001-01-01T00:00:00+01:00"],
)
def test_evidence_timestamps_reject_unsupported_values(value: object) -> None:
    with pytest.raises(ValueError, match="evidence timestamp"):
        oe.parse_evidence_timestamp_ms(value)


def test_optimization_health_retains_unrenderable_request_clocks(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "market.sqlite"
    with MarketDataStore(db_path):
        pass
    latest = 2**63 - 1
    health = oe.market_data_health_for_symbol(
        db_path=db_path,
        symbol="BTCUSDC",
        market_type="spot",
        interval="1s",
        start_ms=latest,
        end_ms=latest,
    )
    assert health["status"] == "block"
    assert health["requested_start_ms"] == health["requested_end_ms"] == latest
    assert health["requested_start_utc"] is health["requested_end_utc"] is None


def test_market_data_health_supports_bounded_verified_window(tmp_path: Path) -> None:
    db_path = tmp_path / "market.sqlite"
    start_ms = oe.parse_evidence_timestamp_ms("2024-06-01")
    end_ms = oe.parse_evidence_timestamp_ms("2024-06-01", end_of_day=True)
    assert start_ms is not None
    assert end_ms is not None
    with MarketDataStore(db_path) as store:
        store.upsert_candles(
            "BTCUSDT",
            "futures",
            "1s",
            [
                Candle(0, 100, 100, 100, 100, 1, 999, quote_volume=100, trade_count=1),
                Candle(start_ms, 100, 101, 99, 100, 1, start_ms + 999, quote_volume=100, trade_count=1),
                Candle(start_ms + 1000, 100, 101, 99, 100, 1, start_ms + 1999, quote_volume=100, trade_count=1),
            ],
        )
        url = "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-06-01.zip"
        store.begin_archive_file(
            url=url,
            symbol="BTCUSDT",
            market_type="futures",
            interval="1s",
            period="2024-06-01",
        )
        store.complete_archive_file(
            url=url,
            status="complete",
            rows_inserted=2,
            bytes_downloaded=123,
            sha256="a" * 64,
            checksum_sha256="a" * 64,
            checksum_status="verified",
        )

    full = oe.market_data_health_for_symbol(
        db_path=db_path,
        symbol="BTCUSDT",
        market_type="futures",
        interval="1s",
        min_rows=2,
        min_coverage_ratio=0.995,
        max_gap_count=0,
        require_verified_checksum=True,
    )
    bounded = oe.market_data_health_for_symbol(
        db_path=db_path,
        symbol="BTCUSDT",
        market_type="futures",
        interval="1s",
        min_rows=2,
        min_coverage_ratio=0.995,
        max_gap_count=0,
        require_verified_checksum=True,
        start_ms=start_ms,
        end_ms=start_ms + 1000,
    )

    assert full["status"] == "block"
    assert "gap_count_above_max" in ";".join(str(item) for item in full["reasons"])
    assert bounded["status"] == "ok"
    assert bounded["rows"] == 2
    assert bounded["gap_count"] == 0
    assert bounded["coverage_ratio"] == pytest.approx(1.0)
    assert bounded["checksum_status_counts"]["verified"] == 1
    assert bounded["requested_start_utc"] == "2024-06-01T00:00:00Z"


def test_critical_round_analysis_rejects_zero_trade_abstention() -> None:
    analysis = oe.critical_round_analysis(
        [
            _evidence("ETHUSDT", accepted=False, roi_pct=0.0, closed_trades=0),
            _evidence("BTCUSDT", accepted=False, roi_pct=0.0, closed_trades=0),
        ]
    )

    assert analysis["verdict"] == "fail"
    assert "all_symbols_zero_closed_trades" in analysis["failures"]
    assert "all_symbols_nonpositive_roi" in analysis["failures"]
    assert "invalid_no_trade_abstention" in str(analysis["interpretation"])
    assert analysis["total_closed_trades"] == 0


def test_critical_round_analysis_accepts_traded_positive_round() -> None:
    analysis = oe.critical_round_analysis(
        [
            _evidence("ETHUSDT", accepted=True, roi_pct=2.5, closed_trades=12),
            _evidence("BTCUSDT", accepted=True, roi_pct=1.0, closed_trades=8),
        ]
    )

    assert analysis["verdict"] == "pass"
    assert analysis["failures"] == []
    assert analysis["accepted_symbol_count"] == 2
    assert analysis["total_closed_trades"] == 20


class _SelectionClient:
    def get_exchange_info(self) -> dict[str, object]:
        return {
            "symbols": [
                {
                    "symbol": "BTCUSDT",
                    "status": "TRADING",
                    "baseAsset": "BTC",
                    "quoteAsset": "USDT",
                }
            ]
        }

    def get_all_tickers_24h(self) -> list[dict[str, object]]:
        return [
            {
                "symbol": "BTCUSDT",
                "quoteVolume": "2500000000",
                "count": "1200000",
                "lastPrice": "60000",
                "weightedAvgPrice": "59800",
                "highPrice": "61200",
                "lowPrice": "58500",
            }
        ]

    def get_all_book_tickers(self) -> list[dict[str, object]]:
        return [
            {
                "symbol": "BTCUSDT",
                "bidPrice": "60000.00",
                "bidQty": "50",
                "askPrice": "60001.00",
                "askQty": "45",
            }
        ]


class _MajorSelectionClient(_SelectionClient):
    def get_exchange_info(self) -> dict[str, object]:
        return {
            "symbols": [
                {"symbol": "BTCUSDT", "status": "TRADING", "baseAsset": "BTC", "quoteAsset": "USDT"},
                {"symbol": "ETHUSDT", "status": "TRADING", "baseAsset": "ETH", "quoteAsset": "USDT"},
                {"symbol": "SOLUSDT", "status": "TRADING", "baseAsset": "SOL", "quoteAsset": "USDT"},
            ]
        }

    def get_all_tickers_24h(self) -> list[dict[str, object]]:
        return [
            {
                "symbol": symbol,
                "quoteVolume": str(2_500_000_000 // index),
                "count": str(1_200_000 // index),
                "lastPrice": str(price),
                "weightedAvgPrice": str(price),
                "highPrice": str(price * 1.02),
                "lowPrice": str(price * 0.98),
            }
            for index, (symbol, price) in enumerate(
                (("BTCUSDT", 60000.0), ("ETHUSDT", 3000.0), ("SOLUSDT", 150.0)),
                start=1,
            )
        ]

    def get_all_book_tickers(self) -> list[dict[str, object]]:
        return [
            {
                "symbol": symbol,
                "bidPrice": str(price),
                "bidQty": "1000",
                "askPrice": str(price * 1.00001),
                "askQty": "1000",
            }
            for symbol, price in (("BTCUSDT", 60000.0), ("ETHUSDT", 3000.0), ("SOLUSDT", 150.0))
        ]


class _LowLiquidityClient(_SelectionClient):
    def get_all_tickers_24h(self) -> list[dict[str, object]]:
        return [
            {
                "symbol": "BTCUSDT",
                "quoteVolume": "1000",
                "count": "12",
                "lastPrice": "60000",
                "weightedAvgPrice": "59800",
                "highPrice": "61200",
                "lowPrice": "58500",
            }
        ]

    def get_all_book_tickers(self) -> list[dict[str, object]]:
        return [
            {
                "symbol": "BTCUSDT",
                "bidPrice": "60000.00",
                "bidQty": "1",
                "askPrice": "60150.00",
                "askQty": "1",
            }
        ]


class _MixedLiquidityClient(_SelectionClient):
    def get_exchange_info(self) -> dict[str, object]:
        return {
            "symbols": [
                {"symbol": "BTCUSDT", "status": "TRADING", "baseAsset": "BTC", "quoteAsset": "USDT"},
                {"symbol": "SMALLUSDT", "status": "TRADING", "baseAsset": "SMALL", "quoteAsset": "USDT"},
            ]
        }

    def get_all_tickers_24h(self) -> list[dict[str, object]]:
        return [
            {
                "symbol": "BTCUSDT",
                "quoteVolume": "2500000000",
                "count": "1200000",
                "lastPrice": "60000",
                "weightedAvgPrice": "59800",
                "highPrice": "61200",
                "lowPrice": "58500",
            },
            {
                "symbol": "SMALLUSDT",
                "quoteVolume": "12000000",
                "count": "12000",
                "lastPrice": "2.0",
                "weightedAvgPrice": "2.0",
                "highPrice": "2.4",
                "lowPrice": "1.8",
            },
        ]

    def get_all_book_tickers(self) -> list[dict[str, object]]:
        return [
            {
                "symbol": "BTCUSDT",
                "bidPrice": "60000.00",
                "bidQty": "50",
                "askPrice": "60001.00",
                "askQty": "45",
            },
            {
                "symbol": "SMALLUSDT",
                "bidPrice": "2.00",
                "bidQty": "50000",
                "askPrice": "2.002",
                "askQty": "50000",
            },
        ]


def test_select_top_liquidity_symbols_defaults_to_strict_live_eligible() -> None:
    strict = oe.select_top_liquidity_symbols(_MixedLiquidityClient(), StrategyConfig(), count=2)
    research = oe.select_top_liquidity_symbols(
        _MixedLiquidityClient(),
        StrategyConfig(),
        count=2,
        strict_only=False,
    )

    assert [item.symbol for item in strict] == ["BTCUSDT"]
    assert all(item.strict_default_eligible for item in strict)
    assert [item.symbol for item in research] == ["BTCUSDT"]


def test_optimization_selections_reject_crossed_quotes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _MixedLiquidityClient()
    books = client.get_all_book_tickers()
    assert books[0]["symbol"] == "BTCUSDT"
    books[0]["askPrice"] = "59999.00"
    monkeypatch.setattr(client, "get_all_book_tickers", lambda: books)
    strategy = StrategyConfig()

    assert oe.select_top_liquidity_symbols(client, strategy) == []
    (explicit,) = oe.select_named_symbols(client, strategy, ["BTCUSDT"])
    assert not explicit.strict_default_eligible
    assert explicit.reasons == ("spread_above_default_live_gate",)


def test_select_named_symbols_rejects_non_major_assets_even_when_liquid() -> None:
    selected = oe.select_named_symbols(
        _MixedLiquidityClient(),
        StrategyConfig(),
        ["BTCUSDT", "SMALLUSDT"],
        quote_asset="USDT",
    )

    by_symbol = {item.symbol: item for item in selected}
    assert by_symbol["BTCUSDT"].strict_default_eligible is True
    assert by_symbol["SMALLUSDT"].strict_default_eligible is False
    assert "unsupported_non_major_asset" in by_symbol["SMALLUSDT"].reasons


def test_build_round_evidence_blocks_strict_liquidity_shortfall_before_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_fetch(*_args, **_kwargs):
        raise AssertionError("fetch should not start when strict liquidity selection is short")

    monkeypatch.setattr(oe, "fetch_full_history", fail_fetch)

    with pytest.raises(ValueError, match="strict_liquidity_selection_shortfall"):
        oe.build_round_evidence(
            round_id="round-test-strict-shortfall",
            client=_MixedLiquidityClient(),
            strategy=StrategyConfig(),
            quote_asset="USDT",
            symbol_count=2,
            interval="1m",
            market_type="futures",
            objective_name="conservative",
            data_root=tmp_path / "data" / "optimization",
            docs_root=tmp_path / "docs" / "optimization",
            db_path=tmp_path / "market.sqlite",
        )


def test_market_data_health_accepts_verified_contiguous_archive(tmp_path: Path) -> None:
    db_path = tmp_path / "market.sqlite"
    archive_url = "https://data.binance.vision/data/spot/daily/klines/ETHUSDT/1s/ETHUSDT-1s-2026-01-01.zip"
    with MarketDataStore(db_path) as store:
        store.upsert_candles("ETHUSDT", "spot", "1s", [_candle(0), _candle(1), _candle(2)], source="binance_archive")
        store.begin_archive_file(
            url=archive_url,
            symbol="ETHUSDT",
            market_type="spot",
            interval="1s",
            period="2026-01-01",
            started_at_ms=1,
        )
        store.complete_archive_file(
            url=archive_url,
            status="complete",
            rows_inserted=3,
            bytes_downloaded=1234,
            sha256="a" * 64,
            checksum_sha256="a" * 64,
            checksum_status="verified",
            completed_at_ms=2,
        )

    health = oe.market_data_health_for_symbol(
        db_path=db_path,
        symbol="ethusdt",
        market_type="spot",
        interval="1s",
        min_rows=3,
        min_coverage_ratio=1.0,
        require_verified_checksum=True,
    )

    assert health["status"] == "ok"
    assert health["rows"] == 3
    assert health["gap_count"] == 0
    assert health["coverage_ratio"] == 1.0
    assert health["archive_status_counts"] == {"complete": 1}
    assert health["checksum_status_counts"] == {"verified": 1}
    assert health["reasons"] == []


def test_market_data_health_warns_when_archive_error_is_superseded(tmp_path: Path) -> None:
    db_path = tmp_path / "market.sqlite"
    good_url = "https://data.binance.vision/data/spot/daily/klines/ETHUSDT/1s/ETHUSDT-1s-2026-01-01.zip"
    bad_url = "https://data.binance.vision/data/spot/monthly/klines/ETHUSDT/1s/ETHUSDT-1s-2026-01.zip"
    with MarketDataStore(db_path) as store:
        store.upsert_candles("ETHUSDT", "spot", "1s", [_candle(0), _candle(1), _candle(2)], source="binance_archive")
        store.begin_archive_file(
            url=good_url,
            symbol="ETHUSDT",
            market_type="spot",
            interval="1s",
            period="2026-01-01",
        )
        store.complete_archive_file(
            url=good_url,
            status="complete",
            rows_inserted=3,
            bytes_downloaded=1234,
            sha256="a" * 64,
            checksum_sha256="a" * 64,
            checksum_status="verified",
        )
        store.begin_archive_file(
            url=bad_url,
            symbol="ETHUSDT",
            market_type="spot",
            interval="1s",
            period="2026-01",
        )
        store.complete_archive_file(
            url=bad_url,
            status="error",
            rows_inserted=0,
            bytes_downloaded=0,
            sha256="",
            checksum_status="missing",
            error="missing checksum sidecar",
        )

    options = dict(
        db_path=db_path,
        symbol="ethusdt",
        market_type="spot",
        interval="1s",
        min_rows=3,
        min_coverage_ratio=1.0,
        require_verified_checksum=True,
    )

    health = oe.market_data_health_for_symbol(**options)
    assert health["status"] == "ok"
    assert health["reasons"] == []
    assert health["warnings"] == ["superseded_archive_errors:1"]

    blocked = oe.market_data_health_for_symbol(**options, min_span_years=1)
    assert blocked["status"] == "block"
    assert any(
        reason.startswith("span_years_below_min:") for reason in blocked["reasons"]
    )
    assert "archive_errors:1" in blocked["reasons"]
    assert blocked["warnings"] == []


def test_market_data_health_blocks_span_below_min_years(tmp_path: Path) -> None:
    db_path = tmp_path / "market.sqlite"
    archive_url = "https://data.binance.vision/data/spot/daily/klines/ETHUSDT/1s/ETHUSDT-1s-2026-01-01.zip"
    with MarketDataStore(db_path) as store:
        store.upsert_candles("ETHUSDT", "spot", "1s", [_candle(0), _candle(1), _candle(2)], source="binance_archive")
        store.begin_archive_file(
            url=archive_url,
            symbol="ETHUSDT",
            market_type="spot",
            interval="1s",
            period="2026-01-01",
        )
        store.complete_archive_file(
            url=archive_url,
            status="complete",
            rows_inserted=3,
            bytes_downloaded=1234,
            sha256="a" * 64,
            checksum_sha256="a" * 64,
            checksum_status="verified",
        )

    health = oe.market_data_health_for_symbol(
        db_path=db_path,
        symbol="ethusdt",
        market_type="spot",
        interval="1s",
        min_rows=3,
        min_coverage_ratio=1.0,
        require_verified_checksum=True,
        min_span_years=0.001,
    )

    assert health["status"] == "block"
    assert health["span_years"] < 0.001
    assert any(str(reason).startswith("span_years_below_min:") for reason in health["reasons"])


def test_select_data_healthy_top_liquidity_symbols_skips_unhealthy_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = [
        oe.SelectedSymbol(
            rank=index,
            symbol=symbol,
            quote_volume=1_000_000_000.0 / index,
            trade_count=1_000_000,
            spread_bps=1.0,
            liquidity_score=1.0,
            selection_score=10.0 - index,
            strict_default_eligible=True,
            tier="strict-live-eligible-at-selection",
            reasons=(),
        )
        for index, symbol in enumerate(("BADUSDT", "GOOD1USDT", "GOOD2USDT"), start=1)
    ]

    monkeypatch.setattr(oe, "select_top_liquidity_symbols", lambda *_args, **_kwargs: candidates)

    def fake_health(**kwargs):
        symbol = str(kwargs["symbol"])
        if symbol == "BADUSDT":
            return {
                "status": "block",
                "symbol": symbol,
                "rows": 500,
                "coverage_ratio": 0.50,
                "gap_count": 12,
                "reasons": ["rows_below_min:500/1000"],
            }
        return {
            "status": "ok",
            "symbol": symbol,
            "rows": 2000,
            "coverage_ratio": 1.0,
            "gap_count": 0,
            "reasons": [],
        }

    monkeypatch.setattr(oe, "market_data_health_for_symbol", fake_health)

    selected, rejections = oe.select_data_healthy_top_liquidity_symbols(
        _SelectionClient(),
        StrategyConfig(),
        quote_asset="USDT",
        count=2,
        market_type="futures",
        interval="1m",
        db_path=tmp_path / "market.sqlite",
        min_rows=1000,
        require_verified_checksum=True,
    )

    assert [item.symbol for item in selected] == ["GOOD1USDT", "GOOD2USDT"]
    assert [item.rank for item in selected] == [1, 2]
    assert rejections == [
        {
            "selection_rank": 1,
            "symbol": "BADUSDT",
            "tier": "strict-live-eligible-at-selection",
            "rows": 500,
            "span_years": 0.0,
            "coverage_ratio": 0.5,
            "gap_count": 12,
            "reasons": ["rows_below_min:500/1000"],
        }
    ]


def test_render_comparison_svg_decimates_visual_points_without_losing_span() -> None:
    points = [
        oe.EquityPoint(index, 1000.0 + (index % 17) - index * 0.001, (index % 31) / 1000.0, index * 60_000)
        for index in range(20_000)
    ]
    baseline = [
        oe.EquityPoint(index, 1000.0 + index * 0.0005, 0.0, index * 60_000)
        for index in range(20_000)
    ]

    svg = oe.render_comparison_svg(points, baseline, title="Large Round")

    assert len(svg) < 1_500_000
    assert "Rendered" in svg
    assert "full-resolution graph data is in CSV" in svg
    assert "1970-01-01" in svg
    assert "1970-01-14" in svg


def test_rolling_liquidity_flags_filtered_matches_bruteforce() -> None:
    start = 1_704_067_200_000
    candles = []
    for index in range(240):
        close = 100.0 + index * 0.02
        open_time = start + index * 60_000
        volume = 15.0 + (index % 11)
        quote_volume = close * volume
        trades = 120 + (index % 17)
        if index in {111, 137, 201}:
            quote_volume *= 0.1
            trades = 4
        candles.append(
            Candle(
                open_time=open_time,
                open=close,
                high=close + 0.5,
                low=close - 0.5,
                close=close,
                volume=volume,
                close_time=open_time + 59_999,
                quote_volume=quote_volume,
                trade_count=trades,
            )
        )

    def bucket(timestamp_ms: int) -> tuple[int, int, int]:
        dt = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc)
        return dt.weekday(), dt.hour, dt.minute // 15

    def brute_force(window: int) -> dict[int, dict[str, float | int | bool | str]]:
        quote_volumes = [max(0.0, float(candle.quote_volume)) for candle in candles]
        trade_counts = [max(0, int(candle.trade_count)) for candle in candles]
        output: dict[int, dict[str, float | int | bool | str]] = {}
        for index, candle in enumerate(candles):
            start_index = max(0, index - window)
            window_volumes = quote_volumes[start_index:index]
            window_trades = trade_counts[start_index:index]
            current_bucket = bucket(int(candle.close_time))
            bucket_volumes = [
                quote_volumes[prior]
                for prior in range(start_index, index)
                if bucket(int(candles[prior].close_time)) == current_bucket
            ]
            bucket_trades = [
                trade_counts[prior]
                for prior in range(start_index, index)
                if bucket(int(candles[prior].close_time)) == current_bucket
            ]
            median_volume = statistics.median(window_volumes) if window_volumes else 0.0
            median_trades = statistics.median(window_trades) if window_trades else 0.0
            bucket_median_volume = statistics.median(bucket_volumes) if len(bucket_volumes) >= 8 else 0.0
            bucket_median_trades = statistics.median(bucket_trades) if len(bucket_trades) >= 8 else 0.0
            close_time = int(candle.close_time)
            dt = datetime.fromtimestamp(close_time / 1000.0, tz=timezone.utc)
            low_volume = bool(median_volume > 0 and quote_volumes[index] < median_volume * 0.35)
            low_trades = bool(median_trades > 0 and trade_counts[index] < median_trades * 0.35)
            low_bucket_volume = bool(bucket_median_volume > 0 and quote_volumes[index] < bucket_median_volume * 0.45)
            low_bucket_trades = bool(bucket_median_trades > 0 and trade_counts[index] < bucket_median_trades * 0.45)
            output[close_time] = {
                "quote_volume": float(quote_volumes[index]),
                "trade_count": int(trade_counts[index]),
                "rolling_quote_volume_median": float(median_volume),
                "rolling_trade_count_median": float(median_trades),
                "clock_bucket": f"{current_bucket[0]}:{current_bucket[1]:02d}:{current_bucket[2]:02d}",
                "clock_bucket_quote_volume_median": float(bucket_median_volume),
                "clock_bucket_trade_count_median": float(bucket_median_trades),
                "data_probed_low_session_flag": bool(low_bucket_volume or low_bucket_trades),
                "low_liquidity_flag": bool(low_volume or low_trades or low_bucket_volume or low_bucket_trades),
                "weekend_flag": bool(dt.weekday() >= 5),
                "utc_hour": int(dt.hour),
                "utc_weekday": int(dt.weekday()),
            }
        return output

    wanted = {candles[index].close_time for index in (32, 111, 137, 201, 239)}
    expected = brute_force(32)
    actual = oe._rolling_liquidity_flags(candles, window=32, timestamps=wanted)

    assert set(actual) == wanted
    assert actual == {timestamp: expected[timestamp] for timestamp in sorted(wanted)}


def test_portfolio_timeline_streaming_aggregate_matches_row_inputs() -> None:
    rows = [
        [
            {
                "timestamp_ms": 1_700_000_000_000,
                "strategy_equity": 1000.0,
                "baseline_equity": 990.0,
                "strategy_drawdown": 0.01,
                "low_liquidity_flag": "false",
            },
            {
                "timestamp_ms": 1_700_000_060_000,
                "strategy_equity": 1010.0,
                "baseline_equity": 991.0,
                "strategy_drawdown": 0.0,
                "low_liquidity_flag": "true",
            },
        ],
        [
            {
                "timestamp_ms": 1_700_000_000_000,
                "strategy_equity": 980.0,
                "baseline_equity": 995.0,
                "strategy_drawdown": 0.02,
                "low_liquidity_flag": "true",
            }
        ],
    ]

    timeline = oe._portfolio_timeline(rows)

    assert timeline[0]["symbols_reporting"] == 2
    assert timeline[0]["mean_strategy_equity"] == pytest.approx(990.0)
    assert timeline[0]["mean_baseline_equity"] == pytest.approx(992.5)
    assert timeline[0]["mean_drawdown"] == pytest.approx(0.015)
    assert timeline[0]["low_liquidity_symbol_count"] == 1
    assert timeline[1]["symbols_reporting"] == 1
    assert timeline[1]["low_liquidity_symbol_count"] == 1


def test_write_csv_supports_compressed_graph_data(tmp_path: Path) -> None:
    output = tmp_path / "timeline.csv.gz"

    oe._write_csv(
        output,
        [{"timestamp_ms": 1, "strategy_equity": 1000.0}],
        ("timestamp_ms", "strategy_equity"),
    )

    with gzip.open(output, "rt", encoding="utf-8", newline="") as handle:
        payload = handle.read()
    assert "timestamp_ms,strategy_equity" in payload
    assert "1,1000.0" in payload


@pytest.mark.parametrize("with_other_table", [False, True])
def test_fetch_full_history_refuses_network_backfill_when_prefill_required(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_other_table: bool,
) -> None:
    db_path = tmp_path / "profile" / "empty.sqlite"
    original = None
    if with_other_table:
        db_path.parent.mkdir()
        with closing(sqlite3.connect(db_path)) as connection:
            connection.execute("CREATE TABLE metadata(schema_version INTEGER)")
        original = db_path.read_bytes()
    called = False

    def fail_sync(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("network backfill should not run")

    monkeypatch.setattr(oe, "sync_market_data", fail_sync)

    with pytest.raises(ValueError, match="no prefilled candles"):
        oe.fetch_full_history(
            _SelectionClient(),
            "BTCUSDT",
            "1s",
            db_path=db_path,
            market_type="spot",
            allow_network_backfill=False,
        )

    assert called is False
    if original is None:
        assert not db_path.parent.exists()
    else:
        assert db_path.read_bytes() == original


def test_full_history_checks_coverage_of_the_rows_it_returns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "market.sqlite"
    returned = [_candle(0), _candle(1)]
    inserted_after_read = _candle(3)

    def backfill(*_a: object, **_k: object) -> SimpleNamespace:
        with MarketDataStore(db_path) as writer:
            writer.upsert_candles("BTCUSDC", "spot", "1s", returned)
        return SimpleNamespace(status="ok")

    fetch = MarketDataStore.fetch_candles
    inserted = False

    def fetch_and_publish(store: MarketDataStore, *args, **kwargs) -> list[Candle]:
        nonlocal inserted
        candles = fetch(store, *args, **kwargs)
        if candles and not inserted:
            with MarketDataStore(db_path) as writer:
                writer.upsert_candles("BTCUSDC", "spot", "1s", [inserted_after_read])
            inserted = True
        return candles

    monkeypatch.setattr(oe, "sync_market_data", backfill)
    monkeypatch.setattr(MarketDataStore, "fetch_candles", fetch_and_publish)
    candles = oe.fetch_full_history(
        _SelectionClient(), "BTCUSDC", "1s", db_path=db_path
    )
    assert candles == returned
    assert inserted
    with MarketDataStore(db_path, read_only=True) as reader:
        assert reader.fetch_candles("BTCUSDC", "spot", "1s") == [
            *returned,
            inserted_after_read,
        ]


@pytest.mark.parametrize(
    ("retained_slots", "end_ms", "message"),
    [
        pytest.param(None, None, "no candles available", id="no-synchronized-database"),
        pytest.param((3,), 1000, "no candles available", id="outside-selection"),
        pytest.param((0, 2), None, "market database has 1 gaps", id="gap-after-sync"),
    ],
)
def test_full_history_rejects_failed_backfill_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retained_slots: tuple[int, ...] | None,
    end_ms: int | None,
    message: str,
) -> None:
    db_path = tmp_path / "market.sqlite"
    retained = [_candle(index) for index in retained_slots or ()]

    def backfill(*_args: object, **_kwargs: object) -> SimpleNamespace:
        if retained:
            with MarketDataStore(db_path) as writer:
                writer.upsert_candles("BTCUSDC", "spot", "1s", retained)
        return SimpleNamespace(status="ok")

    monkeypatch.setattr(oe, "sync_market_data", backfill)
    with pytest.raises(ValueError, match=message):
        oe.fetch_full_history(
            _SelectionClient(),
            "BTCUSDC",
            "1s",
            db_path=db_path,
            end_ms=end_ms,
        )

    if retained:
        with MarketDataStore(db_path, read_only=True) as reader:
            assert reader.fetch_candles("BTCUSDC", "spot", "1s") == retained
    else:
        assert not db_path.exists()


@pytest.mark.parametrize("with_legacy_schema", [False, True])
def test_missing_optimization_tape_remains_unmodified(
    tmp_path: Path,
    with_legacy_schema: bool,
) -> None:
    db_path = tmp_path / "profile" / "market.sqlite"
    original = None
    if with_legacy_schema:
        db_path.parent.mkdir()
        with closing(sqlite3.connect(db_path)) as prior:
            prior.execute("CREATE TABLE metadata(schema_version INTEGER)")
        original = db_path.read_bytes()

    options = dict(db_path=db_path, symbol="BTCUSDC", market_type="spot")
    assert oe.fetch_aggregate_trades_for_window(**options) == []
    assert oe.fetch_aggregate_trade_buckets_for_window(**options) == []
    if original is None:
        assert not db_path.parent.exists()
    else:
        assert db_path.read_bytes() == original


def test_optimization_reads_tape_without_writer_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "market.sqlite"
    trade = AggTrade("BTCUSDC", "spot", 10, 100, 2, 20, 20, 1500, False)
    with MarketDataStore(db_path) as store:
        store.upsert_agg_trades("BTCUSDC", "spot", [trade])
    original = db_path.read_bytes()

    def reject_writer_setup(*_args: object) -> None:
        raise AssertionError("an optimization tape read opened the writer")

    monkeypatch.setattr(MarketDataStore, "_init_schema", reject_writer_setup)
    options = dict(
        db_path=db_path,
        symbol="BTCUSDC",
        market_type="spot",
        start_ms=1200,
        end_ms=1700,
    )
    assert oe.fetch_aggregate_trades_for_window(**options) == [trade]
    (bucket,) = oe.fetch_aggregate_trade_buckets_for_window(**options, bucket_ms=1000)
    assert bucket.open_time == 1000
    assert bucket.total_notional == bucket.buy_notional == 200.0
    assert db_path.read_bytes() == original


def test_train_round_model_uses_selection_slice_not_holdout_for_threshold_and_inversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(
            timestamp=index * 60_000,
            close=100.0 + index,
            features=(1.0,),
            label=index % 2,
        )
        for index in range(100)
    ]
    model = TrainedModel(
        weights=[-1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )
    observed: dict[str, object] = {"run_lengths": [], "phases": []}
    monkeypatch.setattr(oe, "make_advanced_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "make_advanced_inference_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "label_advanced_rows", lambda _candles, _cfg, _feature_rows, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "_candidate_edge_preflight", _passing_edge_preflight)

    def fake_train_advanced(train_rows, _feature_cfg, **kwargs):
        observed["train_rows"] = len(train_rows)
        observed["train_validation_rows"] = len(kwargs["validation_rows"])
        return model, SimpleNamespace(row_count=len(train_rows), positive_rate=1.0)

    monkeypatch.setattr(oe, "train_advanced", fake_train_advanced)
    monkeypatch.setattr(
        oe,
        "calibrate_probability_temperature",
        lambda calibration_rows, _model, **_kwargs: SimpleNamespace(status="fail", rows=len(calibration_rows)),
    )

    def fake_threshold(selection_rows, _model, _strategy, **_kwargs):
        observed["threshold_rows"] = len(selection_rows)
        if _kwargs.get("status_callback") is not None:
            _kwargs["status_callback"](
                "threshold_calibration_progress",
                {
                    "threshold_count": 1,
                    "seen_variants": 1,
                    "replayed_variants": 1,
                    "skipped_sparse_variants": 0,
                    "current_threshold": 0.77,
                    "long_threshold": 0.77,
                    "short_threshold": None,
                },
            )
        return SimpleNamespace(
            accepted=True,
            threshold=0.77,
            score=2.0,
            realized_pnl=12.0,
            closed_trades=7,
            scoring_backend_kind="directml",
            scoring_backend_device="privateuseone:0",
            scoring_backend_reason="",
        )

    monkeypatch.setattr(oe, "calibrate_threshold_for_backtest", fake_threshold)

    def result_for(realized_pnl: float) -> BacktestResult:
        closed_trades = 8
        if realized_pnl < 0.0:
            trade_pnls = tuple(realized_pnl / closed_trades for _ in range(closed_trades))
        else:
            trade_pnls = tuple(realized_pnl / closed_trades for _ in range(closed_trades))
        trade_returns = tuple(value / 1000.0 for value in trade_pnls)
        gross_profit = sum(value for value in trade_pnls if value > 0.0)
        gross_loss = abs(sum(value for value in trade_pnls if value < 0.0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0.0 else (999.0 if gross_profit > 0.0 else 0.0)
        ending_cash = 1000.0 + realized_pnl
        max_drawdown = 0.01 if realized_pnl >= 0.0 else max(0.01, abs(realized_pnl) / 1000.0)
        final_drawdown = 0.0 if ending_cash >= 1000.0 else (1000.0 - ending_cash) / 1000.0
        equity_curve = (
            {"timestamp": 0, "equity": 1000.0, "drawdown": 0.0, "position_side": 0},
            {"timestamp": 60_000, "equity": 1000.0 * (1.0 - max_drawdown), "drawdown": max_drawdown, "position_side": 0},
            {"timestamp": 120_000, "equity": ending_cash, "drawdown": final_drawdown, "position_side": 0},
        )
        trade_log = tuple(
            {
                "opened_at": int(index * 120_000),
                "closed_at": int(index * 120_000 + 60_000),
                "side": 1,
                "gross_notional": 100.0,
                "entry_price": 100.0,
                "exit_mark_price": max(0.01, 100.0 + pnl + 0.1),
                "realized_pnl": float(pnl + 0.1),
                "net_pnl": float(pnl),
                "return_pct": float(ret),
                "entry_fee": 0.05,
                "exit_fee": 0.05,
                "exit_reason": "take_profit_close" if pnl > 0.0 else "stop_loss_close",
            }
            for index, (pnl, ret) in enumerate(zip(trade_pnls, trade_returns, strict=True))
        )
        return BacktestResult(
            starting_cash=1000.0,
            ending_cash=ending_cash,
            realized_pnl=realized_pnl,
            win_rate=sum(1 for value in trade_pnls if value > 0.0) / closed_trades,
            trades=closed_trades,
            max_drawdown=max_drawdown,
            closed_trades=closed_trades,
            gross_exposure=100.0,
            total_fees=0.1 * closed_trades,
            stopped_by_drawdown=False,
            max_exposure=100.0,
            trades_per_day_cap_hit=0,
            buy_hold_pnl=1.0,
            edge_vs_buy_hold=realized_pnl - 1.0,
            equity_curve=equity_curve,
            trade_pnls=trade_pnls,
            trade_returns=trade_returns,
            trade_log=trade_log,
            gross_profit=gross_profit,
            gross_loss=gross_loss,
            profit_factor=profit_factor,
            expectancy=realized_pnl / 8.0,
            average_trade_return=sum(trade_returns) / len(trade_returns),
            trade_return_stdev=0.0,
            max_consecutive_losses=closed_trades if realized_pnl < 0.0 else 0,
        )

    def fake_run_backtest(selection_rows, candidate_model, *_args, **_kwargs):
        observed["run_lengths"].append(len(selection_rows))  # type: ignore[index]
        return result_for(20.0 if candidate_model.probability_inverted else 10.0)

    monkeypatch.setattr(oe, "run_backtest", fake_run_backtest)

    def status_callback(phase, payload):
        observed["phases"].append((phase, dict(payload)))  # type: ignore[index]

    selected_model, _report, _all_rows, holdout_rows = oe.train_round_model(
        [_candle(index) for index in range(100)],
        StrategyConfig(),
        get_objective("conservative"),
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="auto",
        batch_size=1024,
        status_callback=status_callback,
        model_candidate_count=1,
        model_candidate_names=("default",),
    )

    assert observed["train_rows"] == 41
    assert observed["train_validation_rows"] == 16
    assert observed["threshold_rows"] == 16
    assert observed["run_lengths"] == [16, 16]
    assert len(holdout_rows) == 25
    assert selected_model.decision_threshold == pytest.approx(0.77)
    assert selected_model.threshold_source == "round_selection_backtest"
    assert selected_model.probability_inverted is True
    phases = [item[0] for item in observed["phases"]]  # type: ignore[index]
    ordered_phases = [phase for phase in phases if phase != "threshold_calibration_progress"]
    assert ordered_phases[:14] == [
        "feature_cache_generation_started",
        "feature_cache_generation_complete",
        "feature_relabel_started",
        "feature_generation_complete",
        "chronological_split_complete",
        "training_edge_preflight_complete",
        "training_started",
        "training_complete",
        "probability_calibration_started",
        "probability_calibration_complete",
        "threshold_calibration_started",
        "threshold_calibration_complete",
        "selection_backtest_complete",
        "inversion_backtest_complete",
    ]
    assert "threshold_calibration_progress" in phases
    assert "hybrid_model_zoo_skipped" in phases
    assert "rule_alpha_model_zoo_started" in phases
    assert "rule_alpha_model_zoo_complete" in phases


def test_rule_alpha_zoo_skips_hard_no_entry_base_without_scored_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    candidate = oe._round_model_candidates(objective, strategy, feature_cfg, 1)[0]
    model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )
    model.round_selection_gate_passed = False
    model.threshold_evaluated_thresholds = 0
    model.threshold_diagnostic_best_trades = 0
    selection_result = BacktestResult(
        starting_cash=1000.0,
        ending_cash=1000.0,
        realized_pnl=0.0,
        win_rate=0.0,
        trades=0,
        max_drawdown=0.0,
        closed_trades=0,
        gross_exposure=0.0,
        total_fees=0.0,
        stopped_by_drawdown=False,
        max_exposure=0.0,
        trades_per_day_cap_hit=0,
    )
    candidate_result = oe.RoundModelCandidateResult(
        candidate=candidate,
        score=0.0,
        model=model,
        report=SimpleNamespace(row_count=1000, positive_rate=0.05),
        selection_result=selection_result,
        selection_reject_reason="edge_preflight_training_net_edge<=0",
        training_rows=[],
        selection_rows=[ModelRow(timestamp=0, close=100.0, features=(0.0,), label=0)],
        rows=[],
        validation_rows=[],
    )
    phases: list[tuple[str, dict[str, object]]] = []

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("rule-alpha search should not run for a hard no-entry base")

    monkeypatch.setattr(oe, "optimize_rule_alpha_model_zoo", fail_if_called)

    updated = oe._select_rule_alpha_model_zoo_if_accepted(
        candidate_result,
        strategy,
        objective,
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="auto",
        batch_size=1024,
        status_callback=lambda phase, payload: phases.append((phase, dict(payload))),
    )

    assert updated.model is model
    assert "rule_alpha_model_zoo_skipped_hard_no_entry_base" in updated.model.quality_warnings
    assert phases == [
        (
            "rule_alpha_model_zoo_skipped",
            {
                "reason": "base_candidate_has_no_scored_selection_evidence",
                "selection_rows": 1,
            },
        )
    ]


def test_rule_alpha_zoo_uses_requested_candidate_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    candidate = oe._round_model_candidates(objective, strategy, feature_cfg, 1)[0]
    model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )
    model.round_selection_gate_passed = False
    model.threshold_evaluated_thresholds = 3
    selection_result = BacktestResult(
        starting_cash=1000.0,
        ending_cash=999.0,
        realized_pnl=-1.0,
        win_rate=0.0,
        trades=3,
        max_drawdown=0.01,
        closed_trades=3,
        gross_exposure=100.0,
        total_fees=1.0,
        stopped_by_drawdown=False,
        max_exposure=100.0,
        trades_per_day_cap_hit=0,
        buy_hold_pnl=0.0,
        edge_vs_buy_hold=-1.0,
    )
    rows = [ModelRow(timestamp=index, close=100.0 + index, features=(1.0,), label=index % 2) for index in range(20)]
    result = oe.RoundModelCandidateResult(
        candidate=candidate,
        score=-1.0,
        model=model,
        report=SimpleNamespace(row_count=20, positive_rate=0.5),
        selection_result=selection_result,
        selection_reject_reason="test",
        training_rows=rows,
        selection_rows=rows,
        rows=rows,
        validation_rows=rows,
    )
    observed: dict[str, object] = {}

    def fake_optimize(*_args, **kwargs):
        observed["max_candidates"] = kwargs["max_candidates"]
        observed["empirical_max_feature_count"] = kwargs["empirical_max_feature_count"]
        return SimpleNamespace(
            evaluated_candidates=0,
            candidate_results=[],
            candidate_summary={},
            best_candidate=None,
            best_result=None,
            best_score=float("-inf"),
            best_reject_reason="none",
            best_probability_inverted=False,
            accepted=False,
            model=None,
        )

    monkeypatch.setattr(oe, "optimize_rule_alpha_model_zoo", fake_optimize)

    oe._select_rule_alpha_model_zoo_if_accepted(
        result,
        strategy,
        objective,
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="auto",
        batch_size=1024,
        rule_alpha_max_candidates=17,
        rule_alpha_empirical_max_features=29,
    )

    assert observed["max_candidates"] == 17
    assert observed["empirical_max_feature_count"] == 29


def test_train_round_model_parks_rejected_selection_in_no_entry_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(timestamp=index * 60_000, close=100.0 + index, features=(1.0,), label=index % 2)
        for index in range(100)
    ]
    model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )
    monkeypatch.setattr(oe, "make_advanced_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "make_advanced_inference_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "label_advanced_rows", lambda _candles, _cfg, _feature_rows, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "_candidate_edge_preflight", _passing_edge_preflight)
    monkeypatch.setattr(
        oe,
        "train_advanced",
        lambda train_rows, _feature_cfg, **_kwargs: (
            model,
            SimpleNamespace(row_count=len(train_rows), positive_rate=1.0),
        ),
    )
    monkeypatch.setattr(
        oe,
        "calibrate_probability_temperature",
        lambda calibration_rows, _model, **_kwargs: SimpleNamespace(status="fail", rows=len(calibration_rows)),
    )
    monkeypatch.setattr(
        oe,
        "calibrate_threshold_for_backtest",
        lambda *_args, **_kwargs: SimpleNamespace(
            accepted=False,
            threshold=0.66,
            score=-1.0,
            realized_pnl=-1.0,
            closed_trades=0,
            scoring_backend_kind="directml",
            scoring_backend_device="privateuseone:0",
            scoring_backend_reason="",
        ),
    )
    monkeypatch.setattr(
        oe,
        "run_backtest",
        lambda *_args, **_kwargs: BacktestResult(
            starting_cash=1000.0,
            ending_cash=999.0,
            realized_pnl=-1.0,
            win_rate=0.0,
            trades=1,
            max_drawdown=0.01,
            closed_trades=1,
            gross_exposure=100.0,
            total_fees=1.0,
            stopped_by_drawdown=False,
            max_exposure=100.0,
            trades_per_day_cap_hit=0,
            buy_hold_pnl=1.0,
            edge_vs_buy_hold=-2.0,
            profit_factor=0.0,
            expectancy=-1.0,
            max_consecutive_losses=1,
        ),
    )

    selected_model, _report, _all_rows, holdout_rows = oe.train_round_model(
        [_candle(index) for index in range(100)],
        StrategyConfig(),
        get_objective("conservative"),
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="auto",
        batch_size=1024,
    )

    assert len(holdout_rows) == 25
    assert selected_model.threshold_source == "round_selection_rejected_no_entry"
    assert selected_model.decision_threshold == pytest.approx(1.0)
    assert selected_model.long_decision_threshold == pytest.approx(1.0)
    assert selected_model.short_decision_threshold is None
    assert selected_model.round_selection_gate_passed is False
    assert "closed_trades<5" in selected_model.round_selection_reject_reason
    assert "round_selection_gate_failed_diagnostic_holdout_only" in selected_model.quality_warnings
    assert "round_selection_failed_no_entry_enforced" in selected_model.quality_warnings
    assert getattr(selected_model, "meta_label_policy", {}) == {}


def test_train_round_model_uses_rejected_best_threshold_for_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(timestamp=index * 60_000, close=100.0 + index, features=(1.0,), label=index % 2)
        for index in range(100)
    ]
    model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )
    monkeypatch.setattr(oe, "make_advanced_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "make_advanced_inference_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "label_advanced_rows", lambda _candles, _cfg, _feature_rows, **_kwargs: list(rows))
    monkeypatch.setattr(
        oe,
        "train_advanced",
        lambda train_rows, _feature_cfg, **_kwargs: (
            model,
            SimpleNamespace(row_count=len(train_rows), positive_rate=1.0),
        ),
    )
    monkeypatch.setattr(
        oe,
        "calibrate_probability_temperature",
        lambda calibration_rows, _model, **_kwargs: SimpleNamespace(status="fail", rows=len(calibration_rows)),
    )
    monkeypatch.setattr(
        oe,
        "calibrate_threshold_for_backtest",
        lambda *_args, **_kwargs: SimpleNamespace(
            accepted=False,
            threshold=0.50,
            score=-50.0,
            realized_pnl=0.0,
            closed_trades=0,
            best_threshold=0.61,
            best_score=-9.0,
            best_realized_pnl=-8.0,
            best_closed_trades=4,
            scoring_backend_kind="directml",
            scoring_backend_device="privateuseone:0",
            scoring_backend_reason="",
        ),
    )

    def fake_run_backtest(_rows, candidate_model, *_args, **_kwargs):
        uses_no_entry_threshold = abs(float(candidate_model.decision_threshold or 0.0) - 1.0) <= 1e-12
        realized = 0.0 if uses_no_entry_threshold else -8.0
        closed = 0 if uses_no_entry_threshold else 4
        return BacktestResult(
            starting_cash=1000.0,
            ending_cash=1000.0 + realized,
            realized_pnl=realized,
            win_rate=0.25 if closed else 0.0,
            trades=closed,
            max_drawdown=0.01,
            closed_trades=closed,
            gross_exposure=100.0 if closed else 0.0,
            total_fees=1.0 if closed else 0.0,
            stopped_by_drawdown=False,
            max_exposure=100.0 if closed else 0.0,
            trades_per_day_cap_hit=0,
            buy_hold_pnl=0.0,
            edge_vs_buy_hold=realized,
            profit_factor=0.5 if closed else 0.0,
            expectancy=realized / closed if closed else 0.0,
            max_consecutive_losses=2 if closed else 0,
        )

    monkeypatch.setattr(oe, "run_backtest", fake_run_backtest)

    selected_model, _report, _all_rows, holdout_rows = oe.train_round_model(
        [_candle(index) for index in range(100)],
        StrategyConfig(),
        get_objective("conservative"),
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="auto",
        batch_size=1024,
    )

    assert len(holdout_rows) == 25
    assert selected_model.round_selection_gate_passed is False
    assert selected_model.threshold_source == "round_selection_rejected_no_entry_diagnostic_recorded"
    assert selected_model.decision_threshold == pytest.approx(1.0)
    assert selected_model.long_decision_threshold == pytest.approx(1.0)
    assert selected_model.short_decision_threshold is None
    assert selected_model.threshold_calibration_trades == 4
    assert selected_model.threshold_calibration_pnl == pytest.approx(-8.0)
    assert selected_model.threshold_diagnostic_best_threshold == pytest.approx(0.61)
    assert selected_model.threshold_diagnostic_best_trades == 4
    assert selected_model.threshold_diagnostic_best_pnl == pytest.approx(-8.0)


def test_train_round_model_promotes_accepted_hybrid_model_zoo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(
            timestamp=index * 60_000,
            close=100.0 + index * 0.01,
            features=(1.0, -1.0),
            label=index % 2,
        )
        for index in range(100)
    ]
    base_model = TrainedModel(
        weights=[0.1, -0.1],
        bias=0.0,
        feature_dim=2,
        epochs=1,
        feature_means=[0.0, 0.0],
        feature_stds=[1.0, 1.0],
    )
    observed: dict[str, object] = {}

    monkeypatch.setattr(oe, "make_advanced_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "make_advanced_inference_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "label_advanced_rows", lambda _candles, _cfg, _feature_rows, **_kwargs: list(rows))
    monkeypatch.setattr(
        oe,
        "train_advanced",
        lambda train_rows, _feature_cfg, **_kwargs: (
            base_model,
            SimpleNamespace(row_count=len(train_rows), positive_rate=0.5),
        ),
    )
    monkeypatch.setattr(
        oe,
        "calibrate_probability_temperature",
        lambda calibration_rows, _model, **_kwargs: SimpleNamespace(status="fail", rows=len(calibration_rows)),
    )
    monkeypatch.setattr(
            oe,
            "calibrate_threshold_for_backtest",
            lambda *_args, **_kwargs: SimpleNamespace(
                accepted=True,
                threshold=0.66,
                score=0.10,
                realized_pnl=12.0,
                closed_trades=6,
                best_threshold=0.66,
                best_score=0.10,
                best_realized_pnl=12.0,
                best_closed_trades=6,
                best_long_threshold=0.66,
                best_short_threshold=0.34,
                scoring_backend_kind="directml",
            scoring_backend_device="privateuseone:0",
            scoring_backend_reason="",
            ),
        )

    def profitable_backtest(per_trade_pnl: float) -> BacktestResult:
        closed_trades = 6
        trade_pnls = tuple([per_trade_pnl] * closed_trades)
        realized_pnl = sum(trade_pnls)
        total_fees = 0.1 * closed_trades
        trade_returns = tuple(value / 1000.0 for value in trade_pnls)
        trade_log = tuple(
            {
                "opened_at": int(index * 120_000),
                "closed_at": int(index * 120_000 + 60_000),
                "side": 1,
                "gross_notional": 100.0,
                "entry_price": 100.0,
                "exit_mark_price": 100.0 + per_trade_pnl + 0.1,
                "realized_pnl": float(per_trade_pnl + 0.1),
                "net_pnl": float(per_trade_pnl),
                "return_pct": float(trade_returns[index]),
                "entry_fee": 0.05,
                "exit_fee": 0.05,
                "exit_reason": "take_profit_close",
            }
            for index in range(closed_trades)
        )
        ending_cash = 1000.0 + realized_pnl
        equity_curve = (
            {"timestamp": 0, "equity": 1000.0, "drawdown": 0.0, "position_side": 0},
            {"timestamp": 60_000, "equity": 999.0, "drawdown": 0.001, "position_side": 0},
            {"timestamp": 120_000, "equity": ending_cash, "drawdown": 0.0, "position_side": 0},
        )
        return BacktestResult(
            starting_cash=1000.0,
            ending_cash=ending_cash,
            realized_pnl=realized_pnl,
            win_rate=1.0,
            trades=closed_trades,
            max_drawdown=0.001,
            closed_trades=closed_trades,
            gross_exposure=100.0,
            total_fees=total_fees,
            stopped_by_drawdown=False,
            max_exposure=100.0,
            trades_per_day_cap_hit=0,
            buy_hold_pnl=0.0,
            edge_vs_buy_hold=realized_pnl,
            equity_curve=equity_curve,
            trade_pnls=trade_pnls,
            trade_returns=trade_returns,
            trade_log=trade_log,
            gross_profit=realized_pnl,
            gross_loss=0.0,
            profit_factor=999.0,
            expectancy=realized_pnl / closed_trades,
            average_trade_return=sum(trade_returns) / len(trade_returns),
            trade_return_stdev=0.0,
            max_consecutive_losses=0,
        )

    def accepted_base_backtest(_rows, _candidate_model, *_args, **_kwargs):
        return profitable_backtest(2.0)

    def accepted_hybrid_backtest() -> BacktestResult:
        return profitable_backtest(4.0)

    def fake_hybrid(model, training_rows, selection_rows, strategy, **kwargs):
        observed["training_rows"] = len(training_rows)
        observed["selection_rows"] = len(selection_rows)
        observed["market_type"] = kwargs.get("market_type")
        model.model_family = "adaptive_hybrid_model_zoo"
        model.hybrid_base_weight = 0.68
        model.hybrid_experts = [
            HybridExpert(
                name="dense",
                kind="dense_mlp",
                weight=0.25,
                prototypes=[],
                k=13,
                params={
                    "training_backend_kind": "directml",
                    "training_rows": 50,
                    "validation_rows": 25,
                    "sampled_rows": 75,
                    "positive_rows": 30,
                    "validation_loss": 0.42,
                },
            )
        ]
        return SimpleNamespace(
            accepted=True,
            model=model,
            base_score=-1.0,
            best_score=0.25,
            best_profile="guarded_neighbors",
            evaluated_profiles=4,
            best_result=accepted_hybrid_backtest(),
        )

    monkeypatch.setattr(oe, "run_backtest", accepted_base_backtest)
    monkeypatch.setattr(oe, "optimize_hybrid_model_zoo", fake_hybrid)

    selected_model, _report, _all_rows, holdout_rows = oe.train_round_model(
        [_candle(index) for index in range(100)],
        StrategyConfig(),
        get_objective("conservative"),
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="auto",
        batch_size=1024,
    )

    assert len(holdout_rows) == 25
    assert observed == {"training_rows": 47, "selection_rows": 22, "market_type": "futures"}
    assert selected_model.round_selection_gate_passed is True
    assert selected_model.round_selection_reject_reason == ""
    assert selected_model.model_family == "adaptive_hybrid_model_zoo"
    assert selected_model.hybrid_profile == "guarded_neighbors"
    assert selected_model.hybrid_best_score == pytest.approx(0.25)
    assert selected_model.hybrid_evaluated_profiles == 4
    assert selected_model.model_selection_score == pytest.approx(0.25)
    assert "round_hybrid_model_zoo_selected" in selected_model.quality_warnings
    diagnostic = next(item for item in selected_model.round_candidate_diagnostics if item["selected"] is True)
    assert diagnostic["model_family"] == "adaptive_hybrid_model_zoo"
    assert diagnostic["hybrid_profile"] == "guarded_neighbors"
    assert diagnostic["hybrid_expert_count"] == 1
    assert diagnostic["hybrid_dense_mlp_attempted"] is True
    assert diagnostic["hybrid_dense_mlp_selected"] is True
    assert diagnostic["hybrid_dense_mlp_present"] is True
    assert diagnostic["hybrid_dense_mlp_backend_kind"] == "directml"
    assert diagnostic["hybrid_dense_mlp_training_rows"] == 50
    assert diagnostic["hybrid_dense_mlp_positive_rate_pct"] == pytest.approx(40.0)
    assert diagnostic["hybrid_dense_mlp_validation_loss"] == pytest.approx(0.42)
    assert diagnostic["selection_realized_pnl"] == pytest.approx(24.0)


def test_hybrid_model_zoo_rejection_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(timestamp=index * 60_000, close=100.0, features=(1.0, -1.0), label=index % 2)
        for index in range(90)
    ]
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    candidate = oe.RoundModelCandidate(
        name="default",
        feature_cfg=oe.default_config_for(objective.name, strategy.enabled_features),
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.66,
    )
    model = TrainedModel(
        weights=[0.1, -0.1],
        bias=0.0,
        feature_dim=2,
        epochs=1,
        feature_means=[0.0, 0.0],
        feature_stds=[1.0, 1.0],
    )
    result = BacktestResult(
        starting_cash=1000.0,
        ending_cash=999.0,
        realized_pnl=-1.0,
        win_rate=0.0,
        trades=1,
        max_drawdown=0.01,
        closed_trades=1,
        gross_exposure=100.0,
        total_fees=1.0,
        stopped_by_drawdown=False,
        max_exposure=100.0,
        trades_per_day_cap_hit=0,
        buy_hold_pnl=0.0,
        edge_vs_buy_hold=-1.0,
        gross_profit=0.0,
        gross_loss=1.0,
        profit_factor=0.0,
        expectancy=-1.0,
        max_consecutive_losses=1,
    )
    candidate_result = oe.RoundModelCandidateResult(
        candidate=candidate,
        score=-1.0,
        model=model,
        report=SimpleNamespace(),
        selection_result=result,
        selection_reject_reason="selection_gate_failed",
        training_rows=rows[:60],
        selection_rows=rows[60:80],
        rows=[],
        validation_rows=rows[80:],
    )
    phases: list[tuple[str, dict[str, object]]] = []

    def rejected_hybrid(*_args, **_kwargs):
        return SimpleNamespace(
            accepted=False,
            model=model,
            base_score=-1.0,
            best_score=float("-inf"),
            best_profile="base_only",
            evaluated_profiles=4,
            best_result=None,
        )

    monkeypatch.setattr(oe, "optimize_hybrid_model_zoo", rejected_hybrid)

    updated = oe._select_hybrid_model_zoo_if_accepted(
        candidate_result,
        strategy,
        objective,
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="directml",
        batch_size=1024,
        status_callback=lambda phase, payload: phases.append((phase, dict(payload))),
    )

    assert updated is not candidate_result
    assert updated.selection_result is result
    assert updated.model.hybrid_profile == "base_only"
    assert updated.model.hybrid_base_score == pytest.approx(-1.0)
    assert updated.model.hybrid_best_score is None
    assert updated.model.hybrid_evaluated_profiles == 4
    assert oe._hybrid_model_zoo_was_evaluated(updated.model) is True
    assert "round_hybrid_model_zoo_rejected" in updated.model.quality_warnings
    assert [phase for phase, _payload in phases] == [
        "hybrid_model_zoo_started",
        "hybrid_model_zoo_complete",
    ]
    assert phases[-1][1]["accepted"] is False


def test_train_round_model_does_not_repeat_candidate_hybrid_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(timestamp=index * 60_000, close=100.0, features=(1.0, -1.0), label=index % 2)
        for index in range(100)
    ]
    model = TrainedModel(
        weights=[0.1, -0.1],
        bias=0.0,
        feature_dim=2,
        epochs=1,
        feature_means=[0.0, 0.0],
        feature_stds=[1.0, 1.0],
    )
    model.round_selection_gate_passed = False
    model.threshold_diagnostic_best_trades = 6
    model.edge_preflight_training_net_edge_bps = 1.0
    model.edge_preflight_selection_net_edge_bps = 1.0
    selection_result = BacktestResult(
        starting_cash=1000.0,
        ending_cash=999.0,
        realized_pnl=-1.0,
        win_rate=0.0,
        trades=6,
        max_drawdown=0.01,
        closed_trades=6,
        gross_exposure=100.0,
        total_fees=1.0,
        stopped_by_drawdown=False,
        max_exposure=100.0,
        trades_per_day_cap_hit=0,
        buy_hold_pnl=0.0,
        edge_vs_buy_hold=-1.0,
        profit_factor=0.0,
        expectancy=-1.0 / 6.0,
        max_consecutive_losses=2,
    )
    monkeypatch.setattr(oe, "make_advanced_inference_rows", lambda *_args, **_kwargs: list(rows))

    def fake_evaluate(_candles, _strategy, _objective, candidate, **_kwargs):
        return oe.RoundModelCandidateResult(
            candidate=candidate,
            score=-1.0,
            model=model,
            report=SimpleNamespace(row_count=len(rows), positive_rate=0.5),
            selection_result=selection_result,
            selection_reject_reason="selection_gate_failed",
            training_rows=rows[:50],
            selection_rows=rows[50:75],
            rows=rows,
            validation_rows=rows[75:],
        )

    calls = 0

    def fake_hybrid(result, *_args, **_kwargs):
        nonlocal calls
        calls += 1
        result.model.hybrid_evaluated_profiles = 4
        result.model.hybrid_profile_attempts = [{"profile": "base_only", "accepted": False}]
        return result

    monkeypatch.setattr(oe, "_evaluate_round_model_candidate", fake_evaluate)
    monkeypatch.setattr(oe, "_select_hybrid_model_zoo_if_accepted", fake_hybrid)
    monkeypatch.setattr(oe, "_select_rule_alpha_model_zoo_if_accepted", lambda result, *_args, **_kwargs: result)
    phases: list[str] = []

    oe.train_round_model(
        [_candle(index, interval_ms=60_000) for index in range(100)],
        StrategyConfig(),
        get_objective("conservative"),
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="auto",
        batch_size=1024,
        model_candidate_count=1,
        status_callback=lambda phase, _payload: phases.append(phase),
    )

    assert calls == 1
    assert "hybrid_model_zoo_reused_candidate_result" in phases


def test_hybrid_model_zoo_uses_expanded_feature_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    feature_dim = 231
    rows = [
        ModelRow(
            timestamp=index * 1000,
            close=100.0,
            features=tuple([0.0] * feature_dim),
            label=index % 2,
        )
        for index in range(90)
    ]
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    candidate = oe.RoundModelCandidate(
        name="expanded-feature-hybrid",
        feature_cfg=oe.default_config_for(objective.name, strategy.enabled_features),
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.66,
    )
    model = TrainedModel(
        weights=[0.0] * feature_dim,
        bias=0.0,
        feature_dim=feature_dim,
        epochs=1,
        feature_means=[0.0] * feature_dim,
        feature_stds=[1.0] * feature_dim,
    )
    result = BacktestResult(
        starting_cash=1000.0,
        ending_cash=999.0,
        realized_pnl=-1.0,
        win_rate=0.0,
        trades=1,
        max_drawdown=0.01,
        closed_trades=1,
        gross_exposure=100.0,
        total_fees=1.0,
        stopped_by_drawdown=False,
        max_exposure=100.0,
        trades_per_day_cap_hit=0,
        buy_hold_pnl=0.0,
        edge_vs_buy_hold=-1.0,
    )
    candidate_result = oe.RoundModelCandidateResult(
        candidate=candidate,
        score=-1.0,
        model=model,
        report=SimpleNamespace(),
        selection_result=result,
        selection_reject_reason="selection_gate_failed",
        training_rows=rows[:60],
        selection_rows=rows[60:80],
        rows=[],
        validation_rows=rows[80:],
    )
    observed: dict[str, object] = {}

    def rejected_hybrid(_model, _training_rows, _selection_rows, _strategy, **kwargs):
        observed["feature_count"] = kwargs["feature_count"]
        return SimpleNamespace(
            accepted=False,
            model=model,
            base_score=-1.0,
            best_score=float("-inf"),
            best_profile="base_only",
            evaluated_profiles=1,
            best_result=None,
        )

    monkeypatch.setattr(oe, "optimize_hybrid_model_zoo", rejected_hybrid)

    oe._select_hybrid_model_zoo_if_accepted(
        candidate_result,
        strategy,
        objective,
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="directml",
        batch_size=1024,
    )

    assert observed["feature_count"] == feature_dim


def test_hybrid_model_zoo_can_rescue_rejected_base_candidate_from_diagnostic_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(timestamp=index * 60_000, close=100.0, features=(1.0, -1.0), label=index % 2)
        for index in range(90)
    ]
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    candidate = oe.RoundModelCandidate(
        name="default",
        feature_cfg=oe.default_config_for(objective.name, strategy.enabled_features),
        epochs=1,
        learning_rate=0.01,
        l2_penalty=0.0,
        signal_threshold=0.66,
    )
    model = TrainedModel(
        weights=[0.1, -0.1],
        bias=0.0,
        feature_dim=2,
        epochs=1,
        feature_means=[0.0, 0.0],
        feature_stds=[1.0, 1.0],
    )
    model.round_selection_gate_passed = False
    model.threshold_diagnostic_best_threshold = 0.61
    model.threshold_diagnostic_best_long_threshold = 0.61
    model.threshold_diagnostic_best_short_threshold = 0.39
    candidate_result = oe.RoundModelCandidateResult(
        candidate=candidate,
        score=-1.0,
        model=model,
        report=SimpleNamespace(),
        selection_result=BacktestResult(
            starting_cash=1000.0,
            ending_cash=1000.0,
            realized_pnl=0.0,
            win_rate=0.0,
            trades=0,
            max_drawdown=0.0,
            closed_trades=0,
            gross_exposure=0.0,
            total_fees=0.0,
            stopped_by_drawdown=False,
            max_exposure=0.0,
            trades_per_day_cap_hit=0,
        ),
        selection_reject_reason="selection_gate_failed",
        training_rows=rows[:60],
        selection_rows=rows[60:80],
        rows=[],
        validation_rows=rows[80:],
    )
    phases: list[tuple[str, dict[str, object]]] = []

    best_result = BacktestResult(
        starting_cash=1000.0,
        ending_cash=1025.0,
        realized_pnl=25.0,
        win_rate=0.75,
        trades=8,
        max_drawdown=0.01,
        closed_trades=8,
        gross_exposure=200.0,
        total_fees=2.0,
        stopped_by_drawdown=False,
        max_exposure=200.0,
        trades_per_day_cap_hit=0,
        buy_hold_pnl=0.0,
        edge_vs_buy_hold=25.0,
        gross_profit=28.0,
        gross_loss=3.0,
        profit_factor=9.0,
        expectancy=25.0 / 8.0,
        max_consecutive_losses=1,
    )

    def accepted_hybrid(search_model, *_args, **_kwargs):
        assert search_model.decision_threshold == pytest.approx(0.61)
        assert search_model.long_decision_threshold == pytest.approx(0.61)
        assert search_model.short_decision_threshold == pytest.approx(0.39)
        assert search_model.round_selection_gate_passed is True
        assert search_model.round_selection_reject_reason == ""
        search_model.model_family = "adaptive_hybrid_model_zoo"
        search_model.hybrid_experts = [
            HybridExpert(name="rescue", kind="technical_confluence", weight=1.0, feature_count=2)
        ]
        return SimpleNamespace(
            accepted=True,
            model=search_model,
            base_score=-1.0,
            best_score=0.25,
            best_profile="technical_tiebreaker",
            evaluated_profiles=4,
            best_result=best_result,
        )

    monkeypatch.setattr(oe, "optimize_hybrid_model_zoo", accepted_hybrid)

    updated = oe._select_hybrid_model_zoo_if_accepted(
        candidate_result,
        strategy,
        objective,
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="directml",
        batch_size=1024,
        status_callback=lambda phase, payload: phases.append((phase, dict(payload))),
    )

    assert updated.selection_result is best_result
    assert updated.model.hybrid_profile == "technical_tiebreaker"
    assert updated.model.hybrid_base_score == pytest.approx(-1.0)
    assert updated.model.hybrid_best_score == pytest.approx(0.25)
    assert updated.model.hybrid_evaluated_profiles == 4
    assert updated.model.round_selection_gate_passed is True
    assert updated.model.round_selection_reject_reason == ""
    assert "round_hybrid_model_zoo_selected" in updated.model.quality_warnings
    assert "round_hybrid_model_zoo_rescued_rejected_base" in updated.model.quality_warnings
    assert [phase for phase, _payload in phases] == [
        "hybrid_model_zoo_started",
        "hybrid_model_zoo_complete",
    ]
    assert phases[0][1]["base_selection_failed"] is True
    assert phases[-1][1]["accepted"] is True


def test_round_model_candidates_include_risk_gated_signal_diversity() -> None:
    strategy = StrategyConfig(signal_threshold=0.66)
    objective = get_objective("conservative")
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)

    candidates = oe._round_model_candidates(objective, strategy, feature_cfg, requested=oe.DEFAULT_ROUND_MODEL_CANDIDATES)

    assert [candidate.name for candidate in candidates[:3]] == [
        "default",
        "path_scalp_30s_forward",
        "path_scalp_30s_downside",
    ]
    assert len(candidates) == oe.DEFAULT_ROUND_MODEL_CANDIDATES
    assert candidates[1].stop_loss_multiplier < 1.0
    assert candidates[1].take_profit_multiplier < 1.0
    assert candidates[1].cooldown_multiplier < 1.0
    assert any(candidate.name == "path_scalp_90s_forward" for candidate in candidates)
    assert any(candidate.name == "path_scalp_90s_downside" for candidate in candidates)
    assert any(candidate.name == "focal_positive_information_event_barrier" for candidate in candidates)
    assert any(candidate.name == "focal_downside_information_event_barrier" for candidate in candidates)
    assert any(candidate.name == "day_trade_frequency_probe_forward" for candidate in candidates)
    assert any(candidate.name == "day_trade_frequency_probe_downside" for candidate in candidates)
    assert any(candidate.name == "cost_aware_5m_forward" for candidate in candidates)
    assert any(candidate.name == "cost_aware_5m_downside" for candidate in candidates)
    assert any(candidate.name == "cost_aware_15m_forward" for candidate in candidates)
    assert any(candidate.name == "cost_aware_15m_downside" for candidate in candidates)
    assert any(candidate.name == "cost_aware_30m_forward" for candidate in candidates)
    assert any(candidate.name == "cost_aware_30m_downside" for candidate in candidates)
    assert any(candidate.name == "cost_aware_60m_forward" for candidate in candidates)
    assert any(candidate.name == "cost_aware_60m_downside" for candidate in candidates)
    assert any(candidate.name == "cost_aware_2h_forward" for candidate in candidates)
    assert any(candidate.name == "cost_aware_2h_downside" for candidate in candidates)
    assert any(candidate.name == "cost_aware_4h_forward" for candidate in candidates)
    assert any(candidate.name == "cost_aware_4h_downside" for candidate in candidates)
    assert any(candidate.focal_gamma > 0.0 for candidate in candidates)
    assert any(candidate.name == "session_volatility_triple_barrier" for candidate in candidates)
    assert any(candidate.name == "session_downside_volatility_triple_barrier" for candidate in candidates)
    assert any(candidate.name == "order_flow_information_event_barrier" for candidate in candidates)
    assert any(candidate.name == "downside_order_flow_information_event_barrier" for candidate in candidates)
    assert any(candidate.name == "intraday_breakout_forward" for candidate in candidates)
    assert any(candidate.name == "intraday_activity_triple_barrier" for candidate in candidates)
    assert any(candidate.name == "intraday_downside_triple_barrier" for candidate in candidates)
    thresholds = [candidate.signal_threshold for candidate in candidates]
    assert min(thresholds) == pytest.approx(0.56)
    assert max(thresholds) >= 0.66
    assert any(
        candidate.name != "default" and candidate.signal_threshold == pytest.approx(0.56)
        for candidate in candidates
    )
    assert any(candidate.feature_cfg.label_lookahead >= 900 for candidate in candidates)
    assert any(candidate.feature_cfg.label_mode == "event_volatility_triple_barrier" for candidate in candidates)
    assert any(candidate.feature_cfg.label_mode == "downside_event_volatility_triple_barrier" for candidate in candidates)
    assert any(candidate.feature_cfg.label_mode == "volatility_triple_barrier" for candidate in candidates)
    assert any(candidate.feature_cfg.label_mode == "downside_volatility_triple_barrier" for candidate in candidates)
    assert any(candidate.feature_cfg.label_mode == "triple_barrier" for candidate in candidates)
    assert any(candidate.feature_cfg.label_mode == "downside_triple_barrier" for candidate in candidates)
    names = [candidate.name for candidate in oe._round_model_candidates(objective, strategy, feature_cfg, 19)]
    assert "high_conviction_60m_forward" in names
    assert "high_conviction_90m_forward" in names
    assert "high_conviction_120m_forward" in names


def test_failed_candidate_ranking_prefers_informative_trade_evidence_over_no_entry_placeholder() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    safe_candidate, losing_candidate = oe._round_model_candidates(objective, strategy, feature_cfg, 2)

    def rejected_model(name: str, diagnostic_pnl: float) -> TrainedModel:
        model = TrainedModel(
            weights=[1.0],
            bias=0.0,
            feature_dim=1,
            epochs=1,
            feature_means=[0.0],
            feature_stds=[1.0],
            model_family=name,
        )
        model.round_selection_gate_passed = False
        model.threshold_diagnostic_best_pnl = diagnostic_pnl
        model.threshold_diagnostic_best_trades = 1
        return model

    def result(
        candidate: oe.RoundModelCandidate,
        model: TrainedModel,
        *,
        realized_pnl: float,
        closed_trades: int,
        score: float,
    ) -> oe.RoundModelCandidateResult:
        return oe.RoundModelCandidateResult(
            candidate=candidate,
            score=score,
            model=model,
            report=SimpleNamespace(row_count=10, positive_rate=0.5),
            selection_result=BacktestResult(
                starting_cash=1000.0,
                ending_cash=1000.0 + realized_pnl,
                realized_pnl=realized_pnl,
                win_rate=0.0,
                trades=closed_trades,
                max_drawdown=abs(realized_pnl) / 1000.0,
                closed_trades=closed_trades,
                gross_exposure=100.0 if closed_trades else 0.0,
                total_fees=0.04 if closed_trades else 0.0,
                stopped_by_drawdown=False,
                max_exposure=100.0 if closed_trades else 0.0,
                trades_per_day_cap_hit=0,
                buy_hold_pnl=-1.0,
                edge_vs_buy_hold=realized_pnl + 1.0,
                profit_factor=0.0,
                expectancy=realized_pnl / closed_trades if closed_trades else 0.0,
            ),
            selection_reject_reason="realized_pnl<=0.0",
            training_rows=[],
            selection_rows=[],
            rows=[],
            validation_rows=[],
        )

    no_loss = result(
        safe_candidate,
        rejected_model("safe", diagnostic_pnl=-1.0),
        realized_pnl=0.0,
        closed_trades=0,
        score=0.0,
    )
    losing = result(
        losing_candidate,
        rejected_model("losing", diagnostic_pnl=-0.1),
        realized_pnl=-0.5,
        closed_trades=1,
        score=0.1,
    )

    assert oe._round_candidate_rank_key(losing) > oe._round_candidate_rank_key(no_loss)


def test_failed_candidate_ranking_prefers_scored_evidence_over_placeholder_no_entry() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    placeholder_candidate, scored_candidate = oe._round_model_candidates(objective, strategy, feature_cfg, 2)

    def model(*, evaluated_thresholds: int, diagnostic_trades: int) -> TrainedModel:
        trained = TrainedModel(
            weights=[1.0],
            bias=0.0,
            feature_dim=1,
            epochs=1,
            feature_means=[0.0],
            feature_stds=[1.0],
        )
        trained.round_selection_gate_passed = False
        trained.threshold_diagnostic_best_pnl = 0.0
        trained.threshold_diagnostic_best_trades = diagnostic_trades
        trained.threshold_evaluated_thresholds = evaluated_thresholds
        return trained

    def result(
        candidate: oe.RoundModelCandidate,
        candidate_model: TrainedModel,
        *,
        realized_pnl: float,
        closed_trades: int,
    ) -> oe.RoundModelCandidateResult:
        return oe.RoundModelCandidateResult(
            candidate=candidate,
            score=realized_pnl,
            model=candidate_model,
            report=SimpleNamespace(row_count=1000, positive_rate=0.05),
            selection_result=BacktestResult(
                starting_cash=1000.0,
                ending_cash=1000.0 + realized_pnl,
                realized_pnl=realized_pnl,
                win_rate=0.0,
                trades=closed_trades,
                max_drawdown=0.01 if closed_trades else 0.0,
                closed_trades=closed_trades,
                gross_exposure=100.0 if closed_trades else 0.0,
                total_fees=0.1 if closed_trades else 0.0,
                stopped_by_drawdown=False,
                max_exposure=100.0 if closed_trades else 0.0,
                trades_per_day_cap_hit=0,
                buy_hold_pnl=-1.0,
                edge_vs_buy_hold=realized_pnl + 1.0,
                profit_factor=0.0,
                expectancy=realized_pnl / closed_trades if closed_trades else 0.0,
            ),
            selection_reject_reason="realized_pnl<=0.0",
            training_rows=[],
            selection_rows=[],
            rows=[],
            validation_rows=[],
        )

    placeholder = result(
        placeholder_candidate,
        model(evaluated_thresholds=0, diagnostic_trades=0),
        realized_pnl=0.0,
        closed_trades=0,
    )
    scored = result(
        scored_candidate,
        model(evaluated_thresholds=120, diagnostic_trades=0),
        realized_pnl=-0.1,
        closed_trades=1,
    )

    assert oe._round_candidate_rank_key(scored) > oe._round_candidate_rank_key(placeholder)


def test_failed_candidate_ranking_rejects_untrainable_label_balance() -> None:
    objective = get_objective("conservative")
    strategy = oe.strategy_with_objective_defaults(StrategyConfig(), objective)
    feature_cfg = oe.default_config_for(objective.name, strategy.enabled_features)
    sparse_candidate, viable_candidate = oe._round_model_candidates(objective, strategy, feature_cfg, 2)

    def model() -> TrainedModel:
        trained = TrainedModel(
            weights=[1.0],
            bias=0.0,
            feature_dim=1,
            epochs=1,
            feature_means=[0.0],
            feature_stds=[1.0],
        )
        trained.round_selection_gate_passed = False
        trained.threshold_diagnostic_best_pnl = -0.5
        trained.threshold_diagnostic_best_trades = 1
        return trained

    def result(
        candidate: oe.RoundModelCandidate,
        *,
        row_count: int,
        positive_rate: float,
        realized_pnl: float,
    ) -> oe.RoundModelCandidateResult:
        return oe.RoundModelCandidateResult(
            candidate=candidate,
            score=realized_pnl,
            model=model(),
            report=SimpleNamespace(row_count=row_count, positive_rate=positive_rate),
            selection_result=BacktestResult(
                starting_cash=1000.0,
                ending_cash=1000.0 + realized_pnl,
                realized_pnl=realized_pnl,
                win_rate=0.0,
                trades=1,
                max_drawdown=0.01,
                closed_trades=1,
                gross_exposure=100.0,
                total_fees=0.1,
                stopped_by_drawdown=False,
                max_exposure=100.0,
                trades_per_day_cap_hit=0,
                buy_hold_pnl=-1.0,
                edge_vs_buy_hold=realized_pnl + 1.0,
                profit_factor=0.0,
                expectancy=realized_pnl,
            ),
            selection_reject_reason="realized_pnl<=0.0",
            training_rows=[],
            selection_rows=[],
            rows=[],
            validation_rows=[],
        )

    sparse = result(sparse_candidate, row_count=1000, positive_rate=0.0, realized_pnl=-0.1)
    viable = result(viable_candidate, row_count=1000, positive_rate=0.05, realized_pnl=-0.2)

    assert oe._round_candidate_rank_key(viable) > oe._round_candidate_rank_key(sparse)


def test_train_round_model_selects_best_scored_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(timestamp=index * 60_000, close=100.0 + index, features=(1.0,), label=index % 2)
        for index in range(100)
    ]
    calls = {"train": 0}
    monkeypatch.setattr(oe, "make_advanced_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "make_advanced_inference_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "label_advanced_rows", lambda _candles, _cfg, _feature_rows, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "_candidate_edge_preflight", _passing_edge_preflight)

    def fake_train_advanced(train_rows, _feature_cfg, **_kwargs):
        calls["train"] += 1
        model = TrainedModel(
            weights=[1.0],
            bias=0.0,
            feature_dim=1,
            epochs=1,
            feature_means=[0.0],
            feature_stds=[1.0],
            model_family=f"candidate_{calls['train']}",
        )
        return model, SimpleNamespace(row_count=len(train_rows), positive_rate=0.5)

    monkeypatch.setattr(oe, "train_advanced", fake_train_advanced)
    monkeypatch.setattr(
        oe,
        "calibrate_probability_temperature",
        lambda calibration_rows, _model, **_kwargs: SimpleNamespace(status="fail", rows=len(calibration_rows)),
    )
    monkeypatch.setattr(
        oe,
        "calibrate_threshold_for_backtest",
        lambda *_args, **_kwargs: SimpleNamespace(
            accepted=False,
            threshold=0.66,
            score=-1.0,
            realized_pnl=-1.0,
            closed_trades=0,
            scoring_backend_kind="directml",
            scoring_backend_device="privateuseone:0",
            scoring_backend_reason="",
        ),
    )

    def fake_run_backtest(_rows, candidate_model, *_args, **_kwargs):
        realized = 25.0 if str(candidate_model.model_family).startswith("candidate_2") else 5.0
        return BacktestResult(
            starting_cash=1000.0,
            ending_cash=1000.0 + realized,
            realized_pnl=realized,
            win_rate=0.75,
            trades=8,
            max_drawdown=0.01,
            closed_trades=8,
            gross_exposure=100.0,
            total_fees=1.0,
            stopped_by_drawdown=False,
            max_exposure=100.0,
            trades_per_day_cap_hit=0,
            buy_hold_pnl=0.0,
            edge_vs_buy_hold=realized,
            gross_profit=realized + 1.0,
            gross_loss=1.0,
            profit_factor=2.0,
            expectancy=realized / 8.0,
            max_consecutive_losses=1,
        )

    monkeypatch.setattr(oe, "run_backtest", fake_run_backtest)

    selected_model, report, _all_rows, holdout_rows = oe.train_round_model(
        [_candle(index) for index in range(100)],
        StrategyConfig(),
        get_objective("conservative"),
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="auto",
        batch_size=1024,
        model_candidate_count=2,
        model_candidate_names=("default", "short_horizon_forward"),
    )

    assert calls["train"] == 2
    assert selected_model.model_family.startswith("candidate_2")
    assert selected_model.model_candidate_count == 2
    assert selected_model.model_selected_candidate == "short_horizon_forward"
    assert selected_model.model_selection_score > 0.0
    assert "model_selected_candidate" in selected_model.__dataclass_fields__
    assert len(selected_model.round_candidate_diagnostics) == 2
    assert selected_model.round_candidate_diagnostics[0]["name"] == "default"
    assert selected_model.round_candidate_diagnostics[0]["selected"] is False
    assert selected_model.round_candidate_diagnostics[1]["name"] == "short_horizon_forward"
    assert selected_model.round_candidate_diagnostics[1]["focal_gamma"] == pytest.approx(0.0)
    assert selected_model.round_candidate_diagnostics[1]["selected"] is True
    assert selected_model.round_candidate_diagnostics[1]["threshold_diagnostic_best_trades"] == 0
    assert report.row_count >= 20
    assert len(holdout_rows) >= 20


def test_train_round_model_tie_breaks_failed_candidates_by_diagnostic_pnl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        ModelRow(timestamp=index * 60_000, close=100.0 + index, features=(1.0,), label=index % 2)
        for index in range(100)
    ]
    calls = {"train": 0}
    monkeypatch.setattr(oe, "make_advanced_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "make_advanced_inference_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "label_advanced_rows", lambda _candles, _cfg, _feature_rows, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "_candidate_edge_preflight", _passing_edge_preflight)

    def fake_train_advanced(train_rows, _feature_cfg, **_kwargs):
        calls["train"] += 1
        model = TrainedModel(
            weights=[1.0],
            bias=0.0,
            feature_dim=1,
            epochs=1,
            feature_means=[0.0],
            feature_stds=[1.0],
            model_family=f"candidate_{calls['train']}",
        )
        return model, SimpleNamespace(row_count=len(train_rows), positive_rate=0.5)

    monkeypatch.setattr(oe, "train_advanced", fake_train_advanced)
    monkeypatch.setattr(
        oe,
        "calibrate_probability_temperature",
        lambda calibration_rows, _model, **_kwargs: SimpleNamespace(status="fail", rows=len(calibration_rows)),
    )

    def fake_threshold(_rows, model, *_args, **_kwargs):
        diagnostic_pnl = -2.0 if str(model.model_family).startswith("candidate_2") else -10.0
        return SimpleNamespace(
            accepted=False,
            threshold=0.56,
            score=0.0,
            realized_pnl=diagnostic_pnl,
            closed_trades=1,
            best_threshold=0.56,
            best_score=0.0,
            best_realized_pnl=diagnostic_pnl,
            best_closed_trades=1,
            scoring_backend_kind="directml",
            scoring_backend_device="privateuseone:0",
            scoring_backend_reason="",
        )

    monkeypatch.setattr(oe, "calibrate_threshold_for_backtest", fake_threshold)

    def flat_rejected_backtest(_rows, _candidate_model, *_args, **_kwargs):
        return BacktestResult(
            starting_cash=1000.0,
            ending_cash=1000.0,
            realized_pnl=0.0,
            win_rate=0.0,
            trades=1,
            max_drawdown=0.01,
            closed_trades=1,
            gross_exposure=100.0,
            total_fees=1.0,
            stopped_by_drawdown=False,
            max_exposure=100.0,
            trades_per_day_cap_hit=0,
            buy_hold_pnl=0.0,
            edge_vs_buy_hold=0.0,
            profit_factor=0.0,
            expectancy=0.0,
            max_consecutive_losses=1,
        )

    monkeypatch.setattr(oe, "run_backtest", flat_rejected_backtest)

    selected_model, _report, _all_rows, _holdout_rows = oe.train_round_model(
        [_candle(index) for index in range(100)],
        StrategyConfig(),
        get_objective("conservative"),
        market_type="futures",
        starting_cash=1000.0,
        compute_backend="auto",
        batch_size=1024,
        model_candidate_count=2,
        model_candidate_names=("default", "short_horizon_forward"),
    )

    assert selected_model.model_selected_candidate == "short_horizon_forward"
    assert selected_model.round_selection_gate_passed is False
    assert selected_model.threshold_diagnostic_best_pnl == pytest.approx(-2.0)
    assert selected_model.round_candidate_diagnostics[0]["selected"] is False
    assert selected_model.round_candidate_diagnostics[1]["selected"] is True
    assert selected_model.round_candidate_diagnostics[1]["selection_closed_trades"] == 1
    assert selected_model.round_candidate_diagnostics[1]["selection_reject_reason"]


def test_train_round_model_require_gpu_rejects_training_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [ModelRow(timestamp=index * 60_000, close=100.0, features=(1.0,), label=index % 2) for index in range(100)]
    model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        training_backend_requested="directml",
        training_backend_kind="cpu",
        training_backend_device="cpu",
        training_backend_reason="DirectML training failed in test",
    )
    monkeypatch.setattr(oe, "make_advanced_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "make_advanced_inference_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "label_advanced_rows", lambda _candles, _cfg, _feature_rows, **_kwargs: list(rows))
    monkeypatch.setattr(
        oe,
        "train_advanced",
        lambda *_args, **_kwargs: (model, SimpleNamespace(row_count=60, positive_rate=1.0)),
    )

    with pytest.raises(RuntimeError, match="gpu_required_but_training_fell_back_to_cpu"):
        oe.train_round_model(
            [_candle(index) for index in range(100)],
            StrategyConfig(),
            get_objective("conservative"),
            market_type="futures",
            starting_cash=1000.0,
            compute_backend="directml",
            batch_size=1024,
            require_gpu=True,
        )


def test_train_round_model_require_gpu_rejects_feature_generation_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, object] = {}

    def fail_feature_generation(_candles, _cfg, **kwargs):
        observed["require_accelerated"] = kwargs.get("require_accelerated")
        raise FeatureAccelerationError("feature_acceleration_required_but_directml_feature_generation_failed")

    monkeypatch.setattr(oe, "make_advanced_rows", fail_feature_generation)
    monkeypatch.setattr(oe, "make_advanced_inference_rows", fail_feature_generation)

    with pytest.raises(FeatureAccelerationError, match="feature_generation_failed"):
        oe.train_round_model(
            [_candle(index) for index in range(100)],
            StrategyConfig(),
            get_objective("conservative"),
            market_type="futures",
            starting_cash=1000.0,
            compute_backend="directml",
            batch_size=1024,
            require_gpu=True,
        )

    assert observed["require_accelerated"] is True


def test_train_round_model_require_gpu_rejects_threshold_scoring_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [ModelRow(timestamp=index * 60_000, close=100.0, features=(1.0,), label=index % 2) for index in range(100)]
    model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        training_backend_requested="directml",
        training_backend_kind="directml",
        training_backend_device="privateuseone:0",
    )
    monkeypatch.setattr(oe, "make_advanced_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "make_advanced_inference_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "label_advanced_rows", lambda _candles, _cfg, _feature_rows, **_kwargs: list(rows))
    monkeypatch.setattr(
        oe,
        "train_advanced",
        lambda *_args, **_kwargs: (model, SimpleNamespace(row_count=60, positive_rate=1.0)),
    )
    monkeypatch.setattr(
        oe,
        "calibrate_probability_temperature",
        lambda calibration_rows, _model, **_kwargs: SimpleNamespace(status="fail", rows=len(calibration_rows)),
    )
    monkeypatch.setattr(
        oe,
        "calibrate_threshold_for_backtest",
        lambda *_args, **_kwargs: SimpleNamespace(
            accepted=False,
            threshold=0.66,
            score=-1.0,
            realized_pnl=-1.0,
            closed_trades=0,
            scoring_backend_kind="cpu",
            scoring_backend_device="cpu",
            scoring_backend_reason="DirectML scoring failed in test",
        ),
    )

    with pytest.raises(RuntimeError, match="gpu_required_but_threshold_scoring_fell_back_to_cpu"):
        oe.train_round_model(
            [_candle(index) for index in range(100)],
            StrategyConfig(),
            get_objective("conservative"),
            market_type="futures",
            starting_cash=1000.0,
            compute_backend="directml",
            batch_size=1024,
            require_gpu=True,
        )


def test_train_round_model_require_gpu_rejects_probability_calibration_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [ModelRow(timestamp=index * 60_000, close=100.0, features=(1.0,), label=index % 2) for index in range(100)]
    model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        training_backend_requested="directml",
        training_backend_kind="directml",
        training_backend_device="privateuseone:0",
    )
    monkeypatch.setattr(oe, "make_advanced_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "make_advanced_inference_rows", lambda _candles, _cfg, **_kwargs: list(rows))
    monkeypatch.setattr(oe, "label_advanced_rows", lambda _candles, _cfg, _feature_rows, **_kwargs: list(rows))
    monkeypatch.setattr(
        oe,
        "train_advanced",
        lambda *_args, **_kwargs: (model, SimpleNamespace(row_count=60, positive_rate=0.5)),
    )
    monkeypatch.setattr(
        oe,
        "calibrate_probability_temperature",
        lambda calibration_rows, _model, **_kwargs: SimpleNamespace(
            status="ok",
            rows=len(calibration_rows),
            temperature=1.0,
            log_loss_before=0.7,
            log_loss_after=0.7,
            brier_before=0.25,
            brier_after=0.25,
            expected_calibration_error_before=0.1,
            expected_calibration_error_after=0.1,
            calibration_backend_kind="cpu",
            calibration_backend_reason="DirectML calibration failed in test",
        ),
    )

    with pytest.raises(RuntimeError, match="gpu_required_but_probability_calibration_fell_back_to_cpu"):
        oe.train_round_model(
            [_candle(index) for index in range(100)],
            StrategyConfig(),
            get_objective("conservative"),
            market_type="futures",
            starting_cash=1000.0,
            compute_backend="directml",
            batch_size=1024,
            require_gpu=True,
        )


def test_build_round_evidence_require_gpu_rejects_holdout_scoring_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [ModelRow(timestamp=index * 60_000, close=100.0 + index, features=(1.0,), label=1) for index in range(30)]
    model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        training_backend_requested="directml",
        training_backend_kind="directml",
        training_backend_device="privateuseone:0",
    )
    monkeypatch.setattr(
        oe,
        "resolve_backend",
        lambda _requested: SimpleNamespace(
            requested="directml",
            kind="directml",
            device="privateuseone:0",
            vendor="DirectML",
            reason="",
        ),
    )
    monkeypatch.setattr(oe, "fetch_full_history", lambda *_args, **_kwargs: [_candle(index) for index in range(30)])

    def fake_train_round_model(*_args, **kwargs):
        assert kwargs["require_gpu"] is True
        return model, SimpleNamespace(row_count=20), list(rows), list(rows[-10:])

    monkeypatch.setattr(oe, "train_round_model", fake_train_round_model)
    monkeypatch.setattr(
        oe,
        "run_backtest",
        lambda *_args, **_kwargs: BacktestResult(
            starting_cash=1000.0,
            ending_cash=1001.0,
            realized_pnl=1.0,
            win_rate=1.0,
            trades=1,
            max_drawdown=0.0,
            closed_trades=1,
            gross_exposure=100.0,
            total_fees=0.0,
            stopped_by_drawdown=False,
            max_exposure=100.0,
            trades_per_day_cap_hit=0,
            buy_hold_pnl=0.0,
            edge_vs_buy_hold=1.0,
            scoring_backend_requested="directml",
            scoring_backend_kind="cpu",
            scoring_backend_device="cpu",
            scoring_backend_reason="DirectML scoring failed in test",
        ),
    )

    report = oe.build_round_evidence(
        round_id="round-test-require-gpu-holdout",
        client=_SelectionClient(),
        strategy=StrategyConfig(),
        quote_asset="USDT",
        symbols=["BTCUSDT"],
        interval="1m",
        market_type="futures",
        objective_name="conservative",
        data_root=tmp_path / "data" / "optimization",
        docs_root=tmp_path / "docs" / "optimization",
        db_path=tmp_path / "market.sqlite",
        require_gpu=True,
    )

    assert report["metrics"][0]["accepted"] is False
    assert "gpu_required_but_holdout_scoring_fell_back_to_cpu" in str(report["metrics"][0]["reason"])


def test_round_trains_on_candles_and_tape_from_its_health_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "market.sqlite"
    first = 1_767_225_600_000
    scope = dict(symbol="BTCUSDT", market_type="spot", interval="1s")
    receipt_url = (
        "https://data.binance.vision/data/spot/daily/klines/"
        "BTCUSDT/1s/BTCUSDT-1s-2026-01-01.zip"
    )
    digest = "a" * 64
    original = Candle(first, 100, 101, 99, 100, 1, first + 999)
    replacement = replace(original, close=100.5)
    original_trade = AggTrade("BTCUSDT", "spot", 1, 100, 1, 1, 1, first + 500, False)
    replacement_trade = replace(original_trade, price=100.5)
    next_trade = AggTrade("BTCUSDT", "spot", 2, 101, 1, 2, 2, first + 1500, False)
    with MarketDataStore(db_path) as store:
        assert store.begin_archive_file(
            url=receipt_url,
            period="2026-01-01",
            attempt_id="fixture",
            **scope,
        )
        origin = store.register_native_archive_origin(
            receipt_url, "fixture", digest, digest
        )
        assert origin is not None
        store.upsert_candles(**scope, candles=[original], archive_origin_id=origin)
        store.upsert_agg_trades("BTCUSDT", "spot", [original_trade, next_trade])
        assert store.complete_archive_file(
            url=receipt_url,
            status="complete",
            rows_inserted=1,
            rows_validated=1,
            bytes_downloaded=123,
            sha256=digest,
            checksum_sha256=digest,
            checksum_status="verified",
            attempt_id="fixture",
            native_origin_id=origin,
        )

    original_status = oe._write_round_status

    def replace_before_candle_read(paths, **status: object) -> None:
        original_status(paths, **status)
        if status["phase"] == "load_candles_started":
            with MarketDataStore(db_path) as writer:
                writer.upsert_candles(**scope, candles=[replacement])
                writer.upsert_agg_trades("BTCUSDT", "spot", [replacement_trade])

    received: list[Candle] = []
    received_tape: list[oe.AggTradeBucket] = []

    def capture_training(
        candles: list[Candle],
        *_args: object,
        agg_trade_buckets: list[oe.AggTradeBucket],
        **_kwargs: object,
    ) -> None:
        received.extend(candles)
        received_tape.extend(agg_trade_buckets)
        raise RuntimeError("fixture stops before fitting")

    monkeypatch.setattr(oe, "_write_round_status", replace_before_candle_read)
    monkeypatch.setattr(oe, "train_round_model", capture_training)
    report = oe.build_round_evidence(
        round_id="round-test-history-snapshot",
        client=_SelectionClient(),
        strategy=StrategyConfig(),
        symbols=["BTCUSDT"],
        interval="1s",
        compute_backend="cpu",
        data_root=tmp_path / "data",
        docs_root=tmp_path / "docs",
        db_path=db_path,
        require_prefilled_data=True,
        require_verified_checksum=True,
        min_data_rows=1,
        data_start_ms=first,
        data_end_ms=first,
    )

    (admission,) = report["data_health"]
    assert (
        admission["status"] == "ok" and admission["verified_native_archive_rows"] == 1
    )
    assert received == [original]
    assert [bucket.first_price for bucket in received_tape] == [original_trade.price]
    assert received_tape[0].last_time_ms == first + 500
    (current_tape,) = oe.fetch_aggregate_trade_buckets_for_window(
        db_path=db_path,
        symbol="BTCUSDT",
        market_type="spot",
        start_ms=first,
        end_ms=first + 999,
    )
    assert current_tape.first_price == replacement_trade.price
    later = oe.market_data_health_for_symbol(
        **scope,
        db_path=db_path,
        require_verified_checksum=True,
        min_rows=1,
    )
    assert later["status"] == "block" and later["verified_native_archive_rows"] == 0


def test_round_loads_trade_tape_after_an_allowed_backfill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "market.sqlite"
    first = 1_767_225_600_000
    candle = Candle(first, 100, 101, 99, 100, 1, first + 999)
    trade = AggTrade("BTCUSDT", "spot", 1, 100, 1, 1, 1, first + 500, False)
    replacement = replace(trade, price=100.5)

    def backfill(*_args: object, **_kwargs: object) -> SimpleNamespace:
        with MarketDataStore(db_path) as writer:
            writer.upsert_candles("BTCUSDT", "spot", "1s", [candle])
            writer.upsert_agg_trades("BTCUSDT", "spot", [trade])
        return SimpleNamespace(status="ok")

    original_status = oe._write_round_status

    def replace_before_bucket_read(paths, **status: object) -> None:
        original_status(paths, **status)
        if status["phase"] == "load_agg_trades_started":
            with MarketDataStore(db_path) as writer:
                writer.upsert_agg_trades("BTCUSDT", "spot", [replacement])

    received: list[oe.AggTradeBucket] = []

    def capture_training(
        candles: list[Candle],
        *_args: object,
        agg_trade_buckets: list[oe.AggTradeBucket],
        **_kwargs: object,
    ) -> None:
        assert candles == [candle]
        received.extend(agg_trade_buckets)
        raise RuntimeError("fixture stops before fitting")

    monkeypatch.setattr(oe, "sync_market_data", backfill)
    monkeypatch.setattr(oe, "_write_round_status", replace_before_bucket_read)
    monkeypatch.setattr(oe, "train_round_model", capture_training)
    oe.build_round_evidence(
        round_id="round-test-backfilled-tape",
        client=_SelectionClient(),
        strategy=StrategyConfig(),
        symbols=["BTCUSDT"],
        interval="1s",
        compute_backend="cpu",
        data_root=tmp_path / "data",
        docs_root=tmp_path / "docs",
        db_path=db_path,
    )
    (bucket,) = received
    assert bucket.open_time == first
    assert bucket.buy_notional == 100
    (current,) = oe.fetch_aggregate_trade_buckets_for_window(
        db_path=db_path,
        symbol="BTCUSDT",
        market_type="spot",
    )
    assert current.first_price == replacement.price


def test_build_round_evidence_records_data_health_block_before_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_training(*_args, **_kwargs):
        raise AssertionError("training should not start when data-health blocks")

    monkeypatch.setattr(oe, "train_round_model", fail_training)
    report = oe.build_round_evidence(
        round_id="round-test-health-gate",
        client=_SelectionClient(),
        strategy=StrategyConfig(),
        quote_asset="USDT",
        symbols=["BTCUSDT"],
        interval="1s",
        market_type="spot",
        objective_name="conservative",
        data_root=tmp_path / "data" / "optimization",
        docs_root=tmp_path / "docs" / "optimization",
        db_path=tmp_path / "market.sqlite",
        require_prefilled_data=True,
        min_data_rows=10,
        require_verified_checksum=True,
    )

    assert report["symbol_count_requested"] == 1
    assert report["symbol_count_completed"] == 1
    assert report["require_prefilled_data"] is True
    assert report["require_verified_checksum"] is True
    assert report["data_health"][0]["status"] == "block"
    assert "rows_below_min:0/10" in report["data_health"][0]["reasons"]
    assert "no_verified_archive_checksum" in report["data_health"][0]["reasons"]
    assert report["metrics"][0]["accepted"] is False
    assert "data_health_failed" in str(report["metrics"][0]["reason"])
    assert report["metrics"][0]["training_rows"] == 0
    assert report["metrics"][0]["model_training_backend_kind"] == "error"
    assert report["metrics"][0]["probability_calibration_backend_kind"] == "error"
    assert report["metrics"][0]["threshold_source"] is None
    assert report["evidence_verdict"] == "fail"
    assert report["critical_analysis"]["verdict"] == "fail"
    assert "no_closed_trades" in report["critical_analysis"]["failures"]
    assert report["progress"]["critical_verdict"] == "fail"
    assert report["progress"]["total_closed_trades"] == 0

    report_path = tmp_path / "docs" / "optimization" / "round-test-health-gate" / "data" / "report.json"
    data_health_path = tmp_path / "docs" / "optimization" / "round-test-health-gate" / "data" / "data-health.json"
    metrics_path = tmp_path / "docs" / "optimization" / "round-test-health-gate" / "data" / "backtest-metrics.csv"
    assert report_path.exists()
    assert data_health_path.exists()
    assert metrics_path.exists()
    assert str(data_health_path).replace("\\", "/") in report["tracked_artifacts"]
    assert json.loads(data_health_path.read_text(encoding="utf-8")) == report["data_health"]
    integrity = {entry["path"]: entry for entry in report["artifact_integrity"]}
    metrics_key = str(metrics_path).replace("\\", "/")
    data_health_key = str(data_health_path).replace("\\", "/")
    assert metrics_key in integrity
    assert data_health_key in integrity
    assert integrity[metrics_key]["row_count"] == 1
    assert "symbol" in integrity[metrics_key]["columns"]
    assert integrity[metrics_key]["sha256"] == oe._artifact_integrity(metrics_key)["sha256"]
    assert integrity[data_health_key]["bytes"] == data_health_path.stat().st_size
    persisted_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert persisted_report["artifact_integrity"] == report["artifact_integrity"]


def test_promotion_grade_round_forces_major_scope_and_blocks_unverified_data_before_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_training(*_args, **_kwargs):
        raise AssertionError("training should not start without promotion-grade data")

    monkeypatch.setattr(oe, "train_round_model", fail_training)

    report = oe.build_round_evidence(
        round_id="round-test-promotion-grade",
        client=_MajorSelectionClient(),
        strategy=StrategyConfig(),
        quote_asset="USDT",
        interval="5m",
        market_type="futures",
        objective_name="conservative",
        data_root=tmp_path / "data" / "optimization",
        docs_root=tmp_path / "docs" / "optimization",
        db_path=tmp_path / "market.sqlite",
        promotion_grade=True,
        min_promotion_data_years=0.0,
    )

    assert report["promotion_grade"] is True
    assert report["interval"] == "1s"
    assert report["market_type"] == "futures"
    assert report["require_prefilled_data"] is True
    assert report["require_verified_checksum"] is True
    assert report["min_coverage_ratio"] == pytest.approx(0.995)
    assert report["max_gap_count"] == 0
    assert report["symbol_count_requested"] == 3
    assert report["explicit_symbols"] == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    assert [item["symbol"] for item in report["data_health"]] == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    assert all(item["status"] == "block" for item in report["data_health"])
    assert all(metric["training_rows"] == 0 for metric in report["metrics"])
    contract = report["promotion_grade_contract"]
    assert contract["status"] == "block"
    assert contract["required_symbols"] == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    assert "critical_analysis_not_pass" in contract["reasons"]
    assert "data_health_failed:BTCUSDT" in contract["reasons"]
    assert "data_health_missing_verified_checksum:SOLUSDT" in contract["reasons"]


def test_promotion_grade_rejects_incomplete_or_extra_symbol_scope(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="promotion_grade_requires_exact_btc_eth_sol_scope"):
        oe.build_round_evidence(
            round_id="round-test-promotion-scope",
            client=_MajorSelectionClient(),
            strategy=StrategyConfig(),
            quote_asset="USDT",
            symbols=["BTCUSDT", "ETHUSDT"],
            interval="1s",
            market_type="futures",
            objective_name="conservative",
            data_root=tmp_path / "data" / "optimization",
            docs_root=tmp_path / "docs" / "optimization",
            db_path=tmp_path / "market.sqlite",
            promotion_grade=True,
        )


def test_build_round_evidence_blocks_rejected_selection_but_records_diagnostic_trades(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [ModelRow(timestamp=index * 60_000, close=100.0 + index, features=(1.0,), label=1) for index in range(40)]
    model = TrainedModel(
        weights=[1.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
    )
    model.round_selection_gate_passed = False
    model.round_selection_reject_reason = "closed_trades<5; profit_factor<1.1"
    model.threshold_source = "round_selection_rejected_no_entry_diagnostic_recorded"
    model.quality_warnings = [
        "round_selection_gate_failed_diagnostic_holdout_only",
        "round_selection_failed_no_entry_enforced",
    ]
    model.round_candidate_diagnostics = [
        {
            "name": "default",
            "selected": False,
            "score": -1.0,
            "signal_threshold": 0.66,
            "stop_loss_pct": 0.01,
            "take_profit_pct": 0.022,
            "cooldown_minutes": 15,
            "min_position_hold_bars": 0,
            "flat_signal_exit_grace_bars": 0,
            "label_threshold": 0.001,
            "label_lookahead": 8,
            "label_mode": "forward_return",
            "probability_inverted": False,
            "round_selection_gate_passed": False,
            "round_selection_reject_reason": "closed_trades<5",
            "threshold_source": "diagnostic",
            "decision_threshold": 0.66,
            "threshold_diagnostic_best_trades": 0,
        },
        {
            "name": "intraday_micro_triple_barrier",
            "selected": True,
            "score": 0.25,
            "signal_threshold": 0.58,
            "stop_loss_pct": 0.0025,
            "take_profit_pct": 0.00352,
            "cooldown_minutes": 2,
            "min_position_hold_bars": 2,
            "flat_signal_exit_grace_bars": 2,
            "label_threshold": 0.00055,
            "label_lookahead": 3,
            "label_mode": "triple_barrier",
            "probability_inverted": False,
            "round_selection_gate_passed": False,
            "round_selection_reject_reason": "profit_factor<1.1",
            "threshold_source": "diagnostic",
            "decision_threshold": 0.58,
            "threshold_diagnostic_best_trades": 8,
        },
    ]

    monkeypatch.setattr(oe, "fetch_full_history", lambda *_args, **_kwargs: [_candle(index) for index in range(80)])
    monkeypatch.setattr(
        oe,
        "train_round_model",
        lambda *_args, **_kwargs: (model, SimpleNamespace(row_count=32, positive_rate=0.5), rows, rows),
    )
    monkeypatch.setattr(
        oe,
        "run_backtest",
        lambda *_args, **_kwargs: BacktestResult(
            starting_cash=1000.0,
            ending_cash=1025.0,
            realized_pnl=25.0,
            win_rate=0.75,
            trades=8,
            max_drawdown=0.02,
            closed_trades=8,
            gross_exposure=100.0,
            total_fees=1.0,
            stopped_by_drawdown=False,
            max_exposure=100.0,
            trades_per_day_cap_hit=0,
            buy_hold_pnl=2.0,
            edge_vs_buy_hold=23.0,
            profit_factor=1.5,
            expectancy=3.125,
            max_consecutive_losses=1,
            scoring_backend_kind="directml",
            scoring_backend_device="privateuseone:0",
        ),
    )

    report = oe.build_round_evidence(
        round_id="round-test-selection-diagnostic",
        client=_SelectionClient(),
        strategy=StrategyConfig(),
        quote_asset="USDT",
        symbols=["BTCUSDT"],
        interval="1m",
        market_type="futures",
        objective_name="conservative",
        data_root=tmp_path / "data" / "optimization",
        docs_root=tmp_path / "docs" / "optimization",
        db_path=tmp_path / "market.sqlite",
    )

    metric = report["metrics"][0]
    assert metric["closed_trades"] == 8
    assert metric["roi_pct"] == pytest.approx(2.5)
    assert metric["accepted"] is False
    assert "selection_gate_failed" in str(metric["reason"])
    assert metric["round_selection_gate_passed"] is False
    assert metric["round_selection_reject_reason"] == "closed_trades<5; profit_factor<1.1"
    assert metric["threshold_source"] == "round_selection_rejected_no_entry_diagnostic_recorded"
    assert metric["candidate_diagnostics_path"].endswith("candidate-diagnostics.csv")
    assert report["candidate_diagnostics_csv_path"].endswith("candidate-diagnostics.csv")
    assert report["candidate_diagnostics_json_path"].endswith("candidate-diagnostics.json")
    assert report["candidate_diagnostics"][1]["name"] == "intraday_micro_triple_barrier"
    assert report["candidate_diagnostics"][1]["selected"] is True
    assert report["candidate_diagnostics"][1]["threshold_diagnostic_best_trades"] == 8
    assert report["candidate_diagnostics"][1]["min_position_hold_bars"] == 2
    assert report["candidate_diagnostics"][1]["flat_signal_exit_grace_bars"] == 2
    assert report["candidate_diagnostics_csv_path"] in report["tracked_artifacts"]
    assert report["candidate_diagnostics_json_path"] in report["tracked_artifacts"]
    diagnostics_csv = tmp_path / "docs" / "optimization" / "round-test-selection-diagnostic" / "data" / "candidate-diagnostics.csv"
    diagnostics_json = tmp_path / "docs" / "optimization" / "round-test-selection-diagnostic" / "data" / "candidate-diagnostics.json"
    assert diagnostics_csv.exists()
    assert diagnostics_json.exists()
    assert report["critical_analysis"]["total_closed_trades"] == 8
    assert "no_closed_trades" not in report["critical_analysis"]["failures"]
    assert "no_accepted_symbols" in report["critical_analysis"]["failures"]


def test_build_round_evidence_blocks_explicit_low_liquidity_symbol_before_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_training(*_args, **_kwargs):
        raise AssertionError("training should not start for rejected explicit symbols")

    monkeypatch.setattr(oe, "train_round_model", fail_training)
    report = oe.build_round_evidence(
        round_id="round-test-symbol-gate",
        client=_LowLiquidityClient(),
        strategy=StrategyConfig(),
        quote_asset="USDT",
        symbols=["BTCUSDT"],
        interval="1s",
        market_type="spot",
        objective_name="conservative",
        data_root=tmp_path / "data" / "optimization",
        docs_root=tmp_path / "docs" / "optimization",
        db_path=tmp_path / "market.sqlite",
    )

    assert report["metrics"][0]["accepted"] is False
    assert "symbol_selection_failed" in str(report["metrics"][0]["reason"])
    assert "quote_volume_below_default_live_gate" in str(report["metrics"][0]["reason"])
    assert report["data_health"] == []


def test_build_round_evidence_records_objective_strategy_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_training(*_args, **_kwargs):
        raise AssertionError("training should not start when data-health blocks")

    monkeypatch.setattr(oe, "train_round_model", fail_training)
    report = oe.build_round_evidence(
        round_id="round-test-regular-leverage",
        client=_SelectionClient(),
        strategy=StrategyConfig(leverage=1.0),
        quote_asset="USDT",
        symbols=["BTCUSDT"],
        interval="1s",
        market_type="spot",
        objective_name="regular",
        data_root=tmp_path / "data" / "optimization",
        docs_root=tmp_path / "docs" / "optimization",
        db_path=tmp_path / "market.sqlite",
        require_prefilled_data=True,
        min_data_rows=10,
        use_objective_strategy_defaults=True,
    )

    assert report["use_objective_strategy_defaults"] is True
    assert report["strategy"]["risk_level"] == "regular"
    assert report["strategy"]["leverage"] == pytest.approx(DEFAULT_REGULAR_LEVERAGE)
    assert report["effective_leverage"] == pytest.approx(1.0)
    assert report["leverage_applies"] is False
    assert report["metrics"][0]["risk_level"] == "regular"
    assert report["metrics"][0]["leverage"] == pytest.approx(DEFAULT_REGULAR_LEVERAGE)
    assert report["metrics"][0]["effective_leverage"] == pytest.approx(1.0)
    assert report["metrics"][0]["leverage_applies"] is False


def test_build_round_evidence_records_futures_effective_leverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_training(*_args, **_kwargs):
        raise AssertionError("training should not start when data-health blocks")

    monkeypatch.setattr(oe, "train_round_model", fail_training)
    report = oe.build_round_evidence(
        round_id="round-test-futures-leverage",
        client=_SelectionClient(),
        strategy=StrategyConfig(leverage=12.0),
        quote_asset="USDT",
        symbols=["BTCUSDT"],
        interval="1m",
        market_type="futures",
        objective_name="conservative",
        data_root=tmp_path / "data" / "optimization",
        docs_root=tmp_path / "docs" / "optimization",
        db_path=tmp_path / "market.sqlite",
        require_prefilled_data=True,
        min_data_rows=10,
    )

    assert report["market_type"] == "futures"
    assert report["configured_leverage"] == pytest.approx(12.0)
    assert report["effective_leverage"] == pytest.approx(12.0)
    assert report["leverage_applies"] is True
    assert report["metrics"][0]["leverage"] == pytest.approx(12.0)
    assert report["metrics"][0]["effective_leverage"] == pytest.approx(12.0)
    assert report["metrics"][0]["leverage_applies"] is True


def test_build_round_evidence_can_require_non_cpu_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        oe,
        "resolve_backend",
        lambda _requested: SimpleNamespace(
            requested="directml",
            kind="cpu",
            device="cpu",
            vendor="Python stdlib",
            reason="DirectML unavailable in test",
        ),
    )

    with pytest.raises(ValueError, match="gpu_required_but_unavailable"):
        oe.build_round_evidence(
            round_id="round-test-require-gpu",
            client=_SelectionClient(),
            strategy=StrategyConfig(),
            quote_asset="USDT",
            symbols=["BTCUSDT"],
            interval="1m",
            market_type="futures",
            objective_name="conservative",
            data_root=tmp_path / "data" / "optimization",
            docs_root=tmp_path / "docs" / "optimization",
            db_path=tmp_path / "market.sqlite",
            require_gpu=True,
        )


def test_build_round_evidence_rejects_unsupported_market_interval(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="futures 1s optimization requires prefilled"):
        oe.build_round_evidence(
            round_id="round-test-bad-interval",
            client=_SelectionClient(),
            strategy=StrategyConfig(),
            quote_asset="USDT",
            symbols=["BTCUSDT"],
            interval="1s",
            market_type="futures",
            objective_name="conservative",
            data_root=tmp_path / "data" / "optimization",
            docs_root=tmp_path / "docs" / "optimization",
            db_path=tmp_path / "market.sqlite",
            require_prefilled_data=False,
        )
