from __future__ import annotations

from dataclasses import replace

import pytest

from simple_ai_trading import meta_label as meta_label_module
from simple_ai_trading.backtest import BacktestResult
from simple_ai_trading.features import ModelRow
from simple_ai_trading.liquidity_session import (
    LiquiditySessionAdjustment,
    apply_liquidity_session_meta,
)
from simple_ai_trading.meta_label import (
    apply_meta_label_policy,
    build_meta_label_report,
    extract_meta_label_samples,
    validate_enabled_meta_label_policy,
)
from simple_ai_trading.model import TrainedModel
from simple_ai_trading.types import StrategyConfig


def _model() -> TrainedModel:
    return TrainedModel(
        weights=[8.0],
        bias=0.0,
        feature_dim=1,
        epochs=1,
        feature_means=[0.0],
        feature_stds=[1.0],
        decision_threshold=0.60,
    )


def _policy_split_evidence() -> dict[str, object]:
    return {
        "split_schema_version": "meta-label-chronological-split-v1",
        "source_sample_count": 132,
        "source_samples_sha256": "d" * 64,
        "calibration_sample_count": 60,
        "purged_sample_count": 0,
        "policy_validation_sample_count": 72,
        "calibration_end_closed_at": 3_570_000,
        "validation_start_opened_at": 3_600_000,
        "validation_end_closed_at": 7_890_000,
        "calibration_samples_sha256": "a" * 64,
        "purged_samples_sha256": "b" * 64,
        "validation_samples_sha256": "c" * 64,
        "calibration_take_sample_count": 40,
        "calibration_take_precision": 0.75,
        "calibration_take_mean_return": 0.002,
        "calibration_take_net_pnl": 20.0,
    }


def _rows() -> list[ModelRow]:
    return [
        ModelRow(
            timestamp=index * 60_000,
            close=100.0 + index,
            features=((0.8 if index < 42 or 54 <= index < 84 else 0.1),),
            label=1,
        )
        for index in range(90)
    ]


def _result() -> BacktestResult:
    def positive(index: int) -> bool:
        return index < 34 or 54 <= index < 78

    def high_signal(index: int) -> bool:
        return index < 42 or 54 <= index < 84

    trade_log = tuple(
        {
            "opened_at": index * 60_000,
            "closed_at": index * 60_000 + 30_000,
            "side": 1,
            "net_pnl": (
                4.0 if positive(index) else (-1.0 if high_signal(index) else -2.0)
            ),
            "return_pct": (
                0.004 if positive(index) else (-0.001 if high_signal(index) else -0.002)
            ),
        }
        for index in range(90)
    )
    return BacktestResult(
        starting_cash=1000.0,
        ending_cash=1182.0,
        realized_pnl=182.0,
        win_rate=58.0 / 90.0,
        trades=90,
        max_drawdown=0.02,
        closed_trades=90,
        gross_exposure=9000.0,
        total_fees=1.0,
        stopped_by_drawdown=False,
        max_exposure=100.0,
        trades_per_day_cap_hit=0,
        trade_log=trade_log,
    )


def test_extract_meta_label_samples_uses_open_timestamp_scores() -> None:
    samples = extract_meta_label_samples(
        _rows(),
        _model(),
        StrategyConfig(confidence_beta=1.0),
        _result(),
        market_type="spot",
    )

    assert len(samples) == 90
    assert samples[0].profitable is True
    assert samples[0].signal_strength > samples[-1].signal_strength
    assert samples[-1].net_pnl == pytest.approx(-2.0)


def test_return_bootstrap_is_invariant_to_quote_capital_scale() -> None:
    def samples(scale: float):
        return tuple(
            meta_label_module.MetaLabelSample(
                opened_at=index * 60_000,
                closed_at=index * 60_000 + 30_000,
                side=1,
                probability=0.8,
                adjusted_probability=0.8,
                signal_strength=0.2,
                net_pnl=scale * (2.0 if index < 24 else -1.0),
                return_pct=0.002 if index < 24 else -0.001,
                profitable=index < 24,
            )
            for index in range(30)
        )

    base = meta_label_module._bucket_bootstrap(
        samples(1.0),
        objective="regular",
        action="take",
    )
    scaled = meta_label_module._bucket_bootstrap(
        samples(100.0),
        objective="regular",
        action="take",
    )

    assert scaled == base


def test_chronological_split_purges_positions_overlapping_validation() -> None:
    validation_start = 31 * 60_000
    samples = tuple(
        meta_label_module.MetaLabelSample(
            opened_at=index * 60_000,
            closed_at=(validation_start if index == 30 else index * 60_000 + 30_000),
            side=1,
            probability=0.8,
            adjusted_probability=0.8,
            signal_strength=0.2,
            net_pnl=1.0,
            return_pct=0.001,
            profitable=True,
        )
        for index in range(61)
    )

    split = meta_label_module._chronological_split(
        samples,
        minimum_samples=30,
    )

    assert split is not None
    assert len(split.calibration) == 30
    assert len(split.purged) == 1
    assert len(split.validation) == 30
    assert split.purged[0].opened_at == 30 * 60_000
    assert split.validation_start_opened_at == validation_start
    assert max(sample.closed_at for sample in split.calibration) < validation_start


def test_calibration_only_edge_is_rejected_on_later_validation() -> None:
    rows = [
        ModelRow(
            timestamp=index * 60_000,
            close=100.0,
            features=(0.8,),
            label=1,
        )
        for index in range(90)
    ]
    trade_log = tuple(
        {
            "opened_at": index * 60_000,
            "closed_at": index * 60_000 + 30_000,
            "side": 1,
            "net_pnl": (2.0 if index < 54 else (1.0 if index < 78 else -4.0)),
            "return_pct": (0.002 if index < 54 else (0.001 if index < 78 else -0.004)),
        }
        for index in range(90)
    )
    result = BacktestResult(
        starting_cash=1000.0,
        ending_cash=1084.0,
        realized_pnl=84.0,
        win_rate=78.0 / 90.0,
        trades=90,
        max_drawdown=0.05,
        closed_trades=90,
        gross_exposure=9000.0,
        total_fees=0.0,
        stopped_by_drawdown=False,
        max_exposure=100.0,
        trades_per_day_cap_hit=0,
        trade_log=trade_log,
    )

    report = build_meta_label_report(
        rows,
        _model(),
        StrategyConfig(confidence_beta=1.0),
        result,
        objective_name="regular",
        market_type="spot",
    )

    assert report.policy["calibration_take_net_pnl"] > 0.0
    assert report.take_precision >= report.target_precision
    assert report.take_mean_return < 0.0
    assert report.take_net_pnl < 0.0
    assert report.status == "observe_only"
    assert report.reason == "take_validation_expectancy_not_positive"
    assert report.policy["enabled"] is False


def test_build_meta_label_report_rejects_negative_expectancy_downsize_band() -> None:
    report = build_meta_label_report(
        _rows(),
        _model(),
        StrategyConfig(confidence_beta=1.0),
        _result(),
        objective_name="regular",
        market_type="spot",
    )

    assert report.status == "trained"
    assert report.policy["enabled"] is True
    assert report.take_threshold is not None
    assert report.downsize_threshold is not None
    assert report.take_precision >= report.target_precision
    assert report.take_net_pnl > 0.0
    assert report.policy["downsize_evidence_accepted"] is False
    assert report.downsize_threshold == report.take_threshold
    assert report.downsize_count == 0
    assert report.skip_count >= 1
    assert report.policy["evidence_schema_version"] == "meta-label-after-cost-v3"
    assert report.policy["calibration_sample_count"] == 54
    assert report.policy["policy_validation_sample_count"] == 36
    assert report.policy["purged_sample_count"] == 0
    assert report.policy["take_bootstrap_samples"] == 2_000
    assert report.policy["take_bootstrap_confidence"] == pytest.approx(0.95)
    assert report.policy["take_bootstrap_mean_return_lower"] > 0.0


def test_build_meta_label_report_handles_insufficient_samples() -> None:
    sparse = BacktestResult(
        starting_cash=1000.0,
        ending_cash=1001.0,
        realized_pnl=1.0,
        win_rate=1.0,
        trades=1,
        max_drawdown=0.0,
        closed_trades=1,
        gross_exposure=100.0,
        total_fees=0.1,
        stopped_by_drawdown=False,
        max_exposure=100.0,
        trades_per_day_cap_hit=0,
        trade_log=(
            {
                "opened_at": 0,
                "closed_at": 30_000,
                "side": 1,
                "net_pnl": 1.0,
                "return_pct": 0.001,
            },
        ),
    )

    report = build_meta_label_report(
        _rows(),
        _model(),
        StrategyConfig(confidence_beta=1.0),
        sparse,
        objective_name="regular",
        market_type="spot",
    )

    assert report.status == "insufficient"
    assert report.policy["enabled"] is False
    assert report.policy["mode"] == "observe_only"


def test_positive_mean_without_positive_block_bootstrap_stays_observe_only() -> None:
    rows = [
        ModelRow(
            timestamp=index * 60_000,
            close=100.0,
            features=(0.8,),
            label=1,
        )
        for index in range(60)
    ]
    trade_log = tuple(
        {
            "opened_at": index * 60_000,
            "closed_at": index * 60_000 + 30_000,
            "side": 1,
            "net_pnl": 10.0 if index < 50 else -19.0,
            "return_pct": 0.01 if index < 50 else -0.019,
        }
        for index in range(60)
    )
    result = BacktestResult(
        starting_cash=1000.0,
        ending_cash=1310.0,
        realized_pnl=310.0,
        win_rate=5.0 / 6.0,
        trades=60,
        max_drawdown=0.19,
        closed_trades=60,
        gross_exposure=6000.0,
        total_fees=0.0,
        stopped_by_drawdown=False,
        max_exposure=100.0,
        trades_per_day_cap_hit=0,
        trade_log=trade_log,
    )

    report = build_meta_label_report(
        rows,
        _model(),
        StrategyConfig(confidence_beta=1.0),
        result,
        objective_name="regular",
        market_type="spot",
    )

    assert report.take_mean_return > 0.0
    assert report.take_net_pnl > 0.0
    assert report.policy["take_bootstrap_mean_return_lower"] <= 0.0
    assert report.status == "observe_only"
    assert report.reason == "take_bootstrap_lower_not_positive"
    assert report.policy["enabled"] is False
    blocked = apply_meta_label_policy(
        report.policy,
        adjusted_probability=0.99,
        threshold=0.60,
        side=1,
        market_type="spot",
    )
    assert blocked.action == "skip"
    assert blocked.reason == "meta_label_observe_only"


def test_apply_meta_label_policy_classifies_take_downsize_skip_and_invalid() -> None:
    policy = {
        "enabled": True,
        "evidence_schema_version": "meta-label-after-cost-v3",
        **_policy_split_evidence(),
        "mode": "take_downsize_skip",
        "take_threshold": 0.20,
        "downsize_threshold": 0.10,
        "downsize_fraction": 0.35,
        "minimum_action_samples": 30,
        "target_precision": 0.60,
        "take_sample_count": 36,
        "take_precision": 0.75,
        "take_mean_return": 0.002,
        "take_net_pnl": 16.0,
        "take_bootstrap_samples": 2_000,
        "take_bootstrap_confidence": 0.95,
        "take_bootstrap_block_length": 6,
        "take_bootstrap_mean_return_lower": 0.0005,
        "downsize_sample_count": 32,
        "downsize_precision": 0.50,
        "downsize_mean_return": 0.001,
        "downsize_net_pnl": 4.0,
        "downsize_bootstrap_samples": 2_000,
        "downsize_bootstrap_confidence": 0.95,
        "downsize_bootstrap_block_length": 6,
        "downsize_bootstrap_mean_return_lower": 0.0002,
    }

    take = apply_meta_label_policy(
        policy,
        adjusted_probability=0.82,
        threshold=0.60,
        side=1,
        market_type="spot",
    )
    assert take.action == "take"
    assert take.size_multiplier == pytest.approx(1.0)
    assert take.validation_minimum_sample_count == 30
    assert take.validation_minimum_precision == pytest.approx(0.60)
    assert take.validation_sample_count == 36
    assert take.expected_after_cost_pnl == pytest.approx(16.0)
    assert take.validation_bootstrap_samples == 2_000
    assert take.validation_bootstrap_lower_after_cost_return == pytest.approx(0.0005)

    downsize = apply_meta_label_policy(
        policy,
        adjusted_probability=0.72,
        threshold=0.60,
        side=1,
        market_type="spot",
    )
    assert downsize.action == "downsize"
    assert downsize.size_multiplier == pytest.approx(0.35)
    assert downsize.validation_minimum_precision == 0.0
    assert downsize.validation_sample_count == 32
    assert downsize.expected_after_cost_return == pytest.approx(0.001)
    assert downsize.validation_bootstrap_block_length == 6

    skip = apply_meta_label_policy(
        policy,
        adjusted_probability=0.65,
        threshold=0.60,
        side=1,
        market_type="spot",
    )
    assert skip.action == "skip"
    assert skip.size_multiplier == 0.0

    disabled = apply_meta_label_policy(
        {"enabled": False},
        adjusted_probability=0.40,
        threshold=0.60,
        side=-1,
        market_type="futures",
    )
    assert disabled.enabled is False
    assert disabled.action == "take"

    invalid = apply_meta_label_policy(
        {
            **policy,
            "take_threshold": 0.1,
            "downsize_threshold": 0.2,
        },
        adjusted_probability=0.99,
        threshold=0.60,
        side=1,
        market_type="spot",
    )
    assert invalid.enabled is True
    assert invalid.action == "skip"
    assert invalid.reason == "invalid_meta_label_thresholds"

    legacy = apply_meta_label_policy(
        {
            **policy,
            "evidence_schema_version": "meta-label-after-cost-v2",
        },
        adjusted_probability=0.99,
        threshold=0.60,
        side=1,
        market_type="spot",
    )
    assert legacy.action == "skip"
    assert legacy.reason == "invalid_meta_label_evidence_schema"

    invalid_evidence = apply_meta_label_policy(
        {
            **policy,
            "take_bootstrap_mean_return_lower": 0.0,
        },
        adjusted_probability=0.99,
        threshold=0.60,
        side=1,
        market_type="spot",
    )
    assert invalid_evidence.action == "skip"
    assert invalid_evidence.reason == "invalid_meta_label_take_evidence"

    impossible_partition = apply_meta_label_policy(
        {
            **policy,
            "source_sample_count": 120,
            "policy_validation_sample_count": 60,
        },
        adjusted_probability=0.99,
        threshold=0.60,
        side=1,
        market_type="spot",
    )
    assert impossible_partition.action == "skip"
    assert impossible_partition.reason == "invalid_meta_label_action_partition"


def test_liquidity_overlay_preserves_after_cost_bucket_evidence() -> None:
    base = apply_meta_label_policy(
        {
            "enabled": True,
            "evidence_schema_version": "meta-label-after-cost-v3",
            **_policy_split_evidence(),
            "mode": "take_downsize_skip",
            "take_threshold": 0.20,
            "downsize_threshold": 0.20,
            "downsize_fraction": 0.5,
            "minimum_action_samples": 30,
            "target_precision": 0.65,
            "take_sample_count": 36,
            "take_precision": 0.75,
            "take_mean_return": 0.002,
            "take_net_pnl": 24.0,
            "take_bootstrap_samples": 2_000,
            "take_bootstrap_confidence": 0.95,
            "take_bootstrap_block_length": 6,
            "take_bootstrap_mean_return_lower": 0.0005,
        },
        adjusted_probability=0.85,
        threshold=0.60,
        side=1,
        market_type="spot",
    )

    adjusted = apply_liquidity_session_meta(
        base,
        LiquiditySessionAdjustment(0.70, 0.5, True, False),
    )

    assert adjusted.action == "downsize"
    assert adjusted.size_multiplier == pytest.approx(0.5)
    assert adjusted.validation_minimum_sample_count == 30
    assert adjusted.validation_minimum_precision == pytest.approx(0.65)
    assert adjusted.validation_sample_count == 36
    assert adjusted.expected_after_cost_return == pytest.approx(0.002)
    assert adjusted.expected_after_cost_pnl == pytest.approx(24.0)
    assert adjusted.validation_bootstrap_samples == 2_000
    assert adjusted.validation_bootstrap_lower_after_cost_return == pytest.approx(
        0.0005
    )


def _admitted_policy_fixture():
    return {
        "enabled": True,
        "evidence_schema_version": "meta-label-after-cost-v3",
        **_policy_split_evidence(),
        "mode": "take_downsize_skip",
        "take_threshold": 0.20,
        "downsize_threshold": 0.10,
        "downsize_fraction": 0.35,
        "minimum_action_samples": 30,
        "target_precision": 0.60,
        "take_sample_count": 36,
        "take_precision": 0.75,
        "take_mean_return": 0.002,
        "take_net_pnl": 16.0,
        "take_bootstrap_samples": 2000,
        "take_bootstrap_confidence": 0.95,
        "take_bootstrap_block_length": 6,
        "take_bootstrap_mean_return_lower": 0.0005,
        "downsize_sample_count": 32,
        "downsize_precision": 0.60,
        "downsize_mean_return": 0.001,
        "downsize_net_pnl": 10.0,
        "downsize_bootstrap_samples": 2000,
        "downsize_bootstrap_confidence": 0.95,
        "downsize_bootstrap_block_length": 6,
        "downsize_bootstrap_mean_return_lower": 0.0002,
    }


def _apply_observation(policy, **changes):
    options = dict(
        adjusted_probability=0.82, threshold=0.60, side=1, market_type="spot"
    )
    options.update(changes)
    return apply_meta_label_policy(policy, **options)


@pytest.mark.parametrize(
    "field,reason",
    [
        ("target_precision", "invalid_meta_label_split_evidence"),
        ("calibration_take_precision", "invalid_meta_label_split_evidence"),
        ("calibration_take_mean_return", "invalid_meta_label_split_evidence"),
        ("calibration_take_net_pnl", "invalid_meta_label_split_evidence"),
        ("take_threshold", "invalid_meta_label_thresholds"),
        ("downsize_threshold", "invalid_meta_label_thresholds"),
        ("downsize_fraction", "invalid_meta_label_downsize_fraction"),
        ("take_precision", "invalid_meta_label_take_evidence"),
        ("take_mean_return", "invalid_meta_label_take_evidence"),
        ("take_net_pnl", "invalid_meta_label_take_evidence"),
        ("take_bootstrap_mean_return_lower", "invalid_meta_label_take_evidence"),
        ("downsize_precision", "invalid_meta_label_downsize_evidence"),
        ("downsize_mean_return", "invalid_meta_label_downsize_evidence"),
        ("downsize_net_pnl", "invalid_meta_label_downsize_evidence"),
        (
            "downsize_bootstrap_mean_return_lower",
            "invalid_meta_label_downsize_evidence",
        ),
    ],
)
def test_meta_label_policy_never_admits_boolean_numeric_evidence(field, reason):
    policy = _admitted_policy_fixture()
    policy[field] = True
    assert validate_enabled_meta_label_policy(policy) == (False, reason)
    decision = _apply_observation(policy)
    assert decision.action == "skip" and decision.reason == reason
    assert decision.size_multiplier == 0.0


def test_meta_label_policy_retains_exact_large_counts_and_split_clocks():
    policy = _admitted_policy_fixture()
    count = 9_007_199_254_740_993
    policy.update(
        source_sample_count=count + 60,
        policy_validation_sample_count=count,
        take_sample_count=count,
        downsize_threshold=policy["take_threshold"],
        calibration_end_closed_at=9_007_199_254_740_992,
        validation_start_opened_at=9_007_199_254_740_993,
        validation_end_closed_at=9_007_199_254_740_994,
    )
    assert validate_enabled_meta_label_policy(policy) == (
        True,
        "meta_label_policy_valid",
    )
    decision = _apply_observation(policy)
    assert decision.action == "take"
    assert decision.validation_sample_count == count
    policy["source_sample_count"] = 1 << 63
    assert validate_enabled_meta_label_policy(policy)[0] is False


def test_meta_label_policy_uses_admitted_count_not_original_numeric_text():
    policy = _admitted_policy_fixture()
    policy["policy_validation_sample_count"] = "72.0"
    policy["source_sample_count"] = "132.0"
    policy["take_sample_count"] = "36.0"
    assert validate_enabled_meta_label_policy(policy) == (
        True,
        "meta_label_policy_valid",
    )
    decision = _apply_observation(policy)
    assert decision.action == "take"
    assert decision.validation_sample_count == 36


def test_meta_label_policy_requires_actual_digest_text():
    class PretendDigest:
        def __str__(self):
            return "a" * 64

    policy = _admitted_policy_fixture()
    policy["source_samples_sha256"] = PretendDigest()
    assert validate_enabled_meta_label_policy(policy) == (
        False,
        "invalid_meta_label_split_evidence",
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"side": True},
        {"side": 2},
        {"side": 0.5},
        {"side": float("nan")},
        {"market_type": "unknown"},
        {"market_type": None},
        {"adjusted_probability": True},
        {"adjusted_probability": 1.1},
        {"adjusted_probability": float("nan")},
        {"threshold": False},
        {"threshold": -0.1},
        {"threshold": float("inf")},
    ],
)
def test_invalid_meta_label_signal_cannot_take_even_without_enabled_policy(fields):
    decision = _apply_observation(None, **fields)
    assert decision.action == "skip"
    assert decision.reason == "invalid_meta_label_signal_observation"
    assert decision.size_multiplier == 0.0


@pytest.mark.parametrize("flag", [1, "true", None])
def test_explicit_malformed_meta_label_enabled_flag_is_not_a_disabled_policy(flag):
    assert (
        _apply_observation({"enabled": flag}).reason
        == "invalid_meta_label_enabled_flag"
    )


def test_meta_label_admits_each_executable_action_once(monkeypatch):
    from simple_ai_trading import meta_label

    original = meta_label._policy_action_evidence
    calls = []

    def track(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(meta_label, "_policy_action_evidence", track)
    decision = _apply_observation(_admitted_policy_fixture())
    assert decision.action == "take"
    assert calls == ["take", "downsize"]
    assert decision.validation_sample_count == 36


def test_meta_label_valid_signal_text_and_explicit_disabled_policy_compatibility():
    decision = _apply_observation(
        {"enabled": False},
        side="-1",
        market_type="FUTURES",
        adjusted_probability="0.25",
        threshold="0.60",
    )
    assert decision.action == "take"
    assert decision.enabled is False
    assert decision.signal_strength == pytest.approx(0.15)
    assert _apply_observation(None, side=0).action == "no_signal"


@pytest.mark.parametrize("policy", [None, {"enabled": False}])
def test_meta_label_validator_distinguishes_unenabled_policy(policy):
    assert validate_enabled_meta_label_policy(policy) == (
        False,
        "meta_label_policy_not_enabled",
    )


def test_meta_label_validator_rejects_unsupported_enabled_mode():
    policy = {**_admitted_policy_fixture(), "mode": "unknown"}
    assert validate_enabled_meta_label_policy(policy) == (
        False,
        "invalid_meta_label_mode",
    )
    assert _apply_observation(policy).reason == "invalid_meta_label_mode"


def test_meta_label_validator_rejects_take_count_exceeding_validation_population():
    policy = {**_admitted_policy_fixture(), "take_sample_count": 73}
    assert validate_enabled_meta_label_policy(policy) == (
        False,
        "invalid_meta_label_action_partition",
    )
    assert _apply_observation(policy).reason == "invalid_meta_label_action_partition"


def _one_sample():
    row = _rows()[1]
    outcome = _result()
    return [row], replace(outcome, closed_trades=1, trade_log=(outcome.trade_log[1],))


def _extract_fixture(rows, result, *, market="spot", model=None):
    return extract_meta_label_samples(
        rows,
        model if model is not None else _model(),
        StrategyConfig(confidence_beta=1.0),
        result,
        market_type=market,
    )


@pytest.mark.parametrize("field", ["opened_at", "closed_at"])
@pytest.mark.parametrize(
    "value", [True, 60_000.0, 60_000.5, "60000", -1, 1 << 63, None]
)
def test_meta_sample_rejects_non_native_trade_clocks(field, value):
    rows, result = _one_sample()
    trade = {**result.trade_log[0], field: value}
    with pytest.raises(ValueError, match="nonnegative int64"):
        _extract_fixture(rows, replace(result, trade_log=(trade,)))


@pytest.mark.parametrize("value", [True, 60_000.0, "60000", -1, 1 << 63])
def test_meta_sample_rejects_non_native_row_clocks(value):
    rows, result = _one_sample()
    with pytest.raises(ValueError, match="row timestamp"):
        _extract_fixture([replace(rows[0], timestamp=value)], result)


@pytest.mark.parametrize("side", [True, 1.0, 1.5, "1", 0, 2, -1])
def test_meta_sample_does_not_coerce_spot_trade_side(side):
    rows, result = _one_sample()
    trade = {**result.trade_log[0], "side": side}
    with pytest.raises(ValueError, match="invalid market side"):
        _extract_fixture(rows, replace(result, trade_log=(trade,)))


@pytest.mark.parametrize("field", ["net_pnl", "return_pct"])
@pytest.mark.parametrize("value", [True, None, float("nan"), float("inf"), "invalid"])
def test_meta_sample_rejects_unavailable_after_cost_economics(field, value):
    rows, result = _one_sample()
    trade = {**result.trade_log[0], field: value}
    with pytest.raises(ValueError, match="after-cost economics"):
        _extract_fixture(rows, replace(result, trade_log=(trade,)))


@pytest.mark.parametrize("value", [True, None, float("nan"), float("inf"), -0.1, 1.1])
def test_meta_sample_rejects_unavailable_primary_signal(monkeypatch, value):
    rows, result = _one_sample()
    monkeypatch.setattr(TrainedModel, "predict_proba", lambda *_: value)
    with pytest.raises(ValueError, match="primary probability"):
        _extract_fixture(rows, result)


@pytest.mark.parametrize("count,log", [(2, ()), (True, ({},)), (1, None), (1, (None,))])
def test_meta_sample_rejects_incomplete_retained_outcomes(count, log):
    rows, result = _one_sample()
    with pytest.raises(ValueError, match="retained outcomes|trade record"):
        _extract_fixture(rows, replace(result, closed_trades=count, trade_log=log))


def test_meta_sample_rejects_ambiguous_or_missing_matching_rows():
    rows, result = _one_sample()
    with pytest.raises(ValueError, match="duplicate"):
        _extract_fixture(rows * 2, result)
    with pytest.raises(ValueError, match="matched ordered"):
        _extract_fixture([], result)
    trade = {**result.trade_log[0], "closed_at": rows[0].timestamp - 1}
    with pytest.raises(ValueError, match="matched ordered"):
        _extract_fixture(rows, replace(result, trade_log=(trade,)))


@pytest.mark.parametrize("market", ["unknown", "", None])
def test_meta_sample_rejects_unknown_market(market):
    rows, result = _one_sample()
    with pytest.raises(ValueError, match="recognized market"):
        _extract_fixture(rows, result, market=market)


def test_meta_sample_preserves_large_integer_clocks_and_futures_short():
    rows, result = _one_sample()
    timestamp = (1 << 53) + 1
    rows = [replace(rows[0], timestamp=timestamp)]
    trade = {
        **result.trade_log[0],
        "opened_at": timestamp,
        "closed_at": timestamp + 2,
        "side": -1,
    }
    samples = _extract_fixture(
        rows, replace(result, trade_log=(trade,)), market="FUTURES"
    )
    assert len(samples) == 1
    sample = samples[0]
    assert sample.opened_at == timestamp
    assert sample.closed_at == timestamp + 2
    assert sample.side == -1
    assert sample.net_pnl == trade["net_pnl"]
    assert sample.return_pct == trade["return_pct"]


def test_meta_sample_returns_empty_for_an_exact_empty_population():
    rows, result = _one_sample()
    assert _extract_fixture(rows, replace(result, closed_trades=0, trade_log=())) == []


def test_meta_report_cannot_qualify_a_population_with_a_missing_loss():
    outcome = _result()
    trade_log = list(outcome.trade_log)
    trade_log[-1] = {**trade_log[-1], "net_pnl": None}
    with pytest.raises(ValueError, match="after-cost economics"):
        build_meta_label_report(
            _rows(),
            _model(),
            StrategyConfig(confidence_beta=1.0),
            replace(outcome, trade_log=tuple(trade_log)),
            objective_name="regular",
            market_type="spot",
        )
