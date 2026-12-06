from __future__ import annotations

import hashlib

import numpy as np
import pytest

from simple_ai_trading.depth_stress_evaluation import (
    DEPTH_STRESS_EVALUATION_SCHEMA_VERSION,
    evaluate_depth_stress_symbol,
    finalize_depth_stress_gate,
)
from simple_ai_trading.depth_stress_screen import (
    DEPTH_STRESS_HORIZONS_SECONDS,
    DepthStressPanel,
    build_depth_stress_examples,
)


def _monthly_panel() -> tuple[DepthStressPanel, np.ndarray]:
    timestamp_parts: list[np.ndarray] = []
    descriptor_parts: list[np.ndarray] = []
    for month_offset in range(8):
        month = np.datetime64("2025-01", "M") + np.timedelta64(month_offset, "M")
        month_start = int(month.astype("datetime64[ms]").astype(np.int64))
        for day_offset in range(12):
            rows = 120
            start = month_start + day_offset * 86_400_000 + 3_600_000
            timestamps = start + np.arange(rows, dtype=np.int64) * 30_000
            sequence = np.arange(rows) + day_offset * rows
            phase = (sequence // 10 + month_offset) % 6
            wave = np.sin(sequence / 7.0) * 0.05
            descriptors = np.column_stack(
                (
                    np.where(np.isin(phase, [3, 4, 5]), 10.0, 1.0) + wave,
                    np.where(np.isin(phase, [1, 4, 5]), 11.0, 2.0) - wave,
                    np.where(np.isin(phase, [2, 3, 5]), 12.0, 3.0) + wave,
                )
            )
            timestamp_parts.append(timestamps)
            descriptor_parts.append(descriptors)
    panel = DepthStressPanel(
        symbol="BTCUSDT",
        timestamp_ms=np.concatenate(timestamp_parts),
        descriptors=np.concatenate(descriptor_parts),
        source_fingerprint=hashlib.sha256(b"monthly-panel-source").hexdigest(),
    )
    return panel, np.unique(panel.month_ordinals)


def test_rolling_evaluation_uses_untouched_month_and_both_baselines() -> None:
    panel, months = _monthly_panel()
    examples = {
        horizon: build_depth_stress_examples(panel, horizon_seconds=horizon)
        for horizon in DEPTH_STRESS_HORIZONS_SECONDS
    }
    report = evaluate_depth_stress_symbol(
        panel,
        examples,
        eligible_month_ordinals=months,
        compute_backend="cpu",
        maximum_iterations=32,
        permutation_draws=100,
        seed=17,
    )

    assert report["schema_version"] == DEPTH_STRESS_EVALUATION_SCHEMA_VERSION
    assert report["symbol"] == "BTCUSDT"
    assert report["eligible_months"] == 8
    assert len(report["folds"]) == 1
    assert report["folds"][0]["training_months"] == 6
    assert report["folds"][0]["tuning_month"] == "2025-07"
    assert report["folds"][0]["test_month"] == "2025-08"
    assert len(report["horizons"]) == 2
    assert len(report["comparisons"]) == 8
    assert {value["baseline"] for value in report["comparisons"]} == {
        "marginal",
        "pre_state_transition",
    }
    assert all(
        horizon["model"]["trading_authority"] is False
        and horizon["model"]["model_string_published"] is False
        for horizon in report["folds"][0]["horizons"]
    )


def _gate_report(*, symbol: str, improvement: float, p_value: float) -> dict[str, object]:
    comparisons = []
    for horizon in DEPTH_STRESS_HORIZONS_SECONDS:
        for baseline in ("marginal", "pre_state_transition"):
            for metric in ("negative_log_likelihood", "multiclass_brier"):
                comparisons.append(
                    {
                        "symbol": symbol,
                        "horizon_seconds": horizon,
                        "baseline": baseline,
                        "metric": metric,
                        "rows": 120,
                        "blocks": 12,
                        "baseline_mean_loss": 1.0,
                        "challenger_mean_loss": 1.0 - improvement,
                        "mean_loss_difference": (1.0 - improvement) - 1.0,
                        "relative_improvement": 1.0 - (1.0 - improvement),
                        "one_sided_p_value": p_value,
                        "permutation_draws": 999,
                        "seed": 17,
                    }
                )
    return {
        "schema_version": DEPTH_STRESS_EVALUATION_SCHEMA_VERSION,
        "symbol": symbol,
        "comparisons": comparisons,
        "profitability_claim": False,
        "trading_authority": False,
    }


def test_gate_requires_every_fdr_adjusted_comparison() -> None:
    passing_reports = [
        _gate_report(symbol=symbol, improvement=0.01, p_value=0.001)
        for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    ]
    passing = finalize_depth_stress_gate(
        passing_reports
    )
    failing_reports = [
        _gate_report(symbol=symbol, improvement=0.01, p_value=0.001)
        for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    ]
    failed_comparison = failing_reports[1]["comparisons"][0]
    failed_comparison["baseline_mean_loss"] = failed_comparison["challenger_mean_loss"]
    failed_comparison["relative_improvement"] = 0.0
    failed_comparison["mean_loss_difference"] = 0.0
    failing = finalize_depth_stress_gate(failing_reports)

    assert passing["passed"] is True
    assert passing["decision"] == "authorize_separately_frozen_paired_economic_replay"
    assert all(value["q_value"] <= 0.05 for value in passing["comparisons"])
    assert failing["passed"] is False
    assert failing["decision"] == "reject_coarse_depth_stress_layer"
    assert failing["profitability_claim"] is False
    assert failing["trading_authority"] is False


def test_gate_rejects_authority_or_incomplete_comparison_family() -> None:
    reports = [
        _gate_report(symbol=symbol, improvement=0.01, p_value=0.001)
        for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    ]
    reports[2]["trading_authority"] = True
    with pytest.raises(ValueError, match="contract"):
        finalize_depth_stress_gate(reports)

    reports[2]["trading_authority"] = False
    reports[2]["comparisons"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        finalize_depth_stress_gate(reports)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"compute_backend": True}, "backend"),
        ({"compute_backend": "unsupported"}, "backend"),
        ({"maximum_iterations": 32.0}, "maximum_iterations"),
        ({"seed": -1}, "resampling controls"),
        ({"permutation_draws": "100"}, "resampling controls"),
        ({"progress": False}, "progress"),
    ],
)
def test_depth_evaluation_controls_are_admitted_before_source_access(change, message):
    with pytest.raises(ValueError, match=message):
        evaluate_depth_stress_symbol(None, None, eligible_month_ordinals=None, **change)


@pytest.mark.parametrize(
    "change",
    ["coercive_months", "non_native_horizon", "invalid_examples", "invalid_panel"],
)
def test_depth_evaluation_requires_registered_native_population(change):
    panel, months = _monthly_panel()
    examples = {
        horizon: build_depth_stress_examples(panel, horizon_seconds=horizon)
        for horizon in DEPTH_STRESS_HORIZONS_SECONDS
    }
    if change == "coercive_months":
        months = months.astype(float)
    elif change == "non_native_horizon":
        examples = {float(key): value for key, value in examples.items()}
    elif change == "invalid_examples":
        examples[60] = None
    else:
        panel = None
    with pytest.raises(ValueError, match="rolling evaluation contract"):
        evaluate_depth_stress_symbol(panel, examples, eligible_month_ordinals=months)


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "cross_symbol",
        "native_horizon",
        "metric",
        "missing",
        "coercive_p",
        "coercive_relative",
        "out_of_range",
        "nonfinite",
    ],
)
def test_depth_gate_rejects_incomplete_or_coercive_comparison_identity(change):
    reports = [
        _gate_report(symbol=symbol, improvement=0.01, p_value=0.001)
        for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    ]
    family = reports[0]["comparisons"]
    if change == "duplicate":
        family[0] = dict(family[1])
    elif change == "cross_symbol":
        family[0]["symbol"] = "ETHUSDT"
    elif change == "native_horizon":
        family[0]["horizon_seconds"] = 60.0
    elif change == "metric":
        family[0]["metric"] = "unknown"
    elif change == "missing":
        family[0].pop("baseline")
    elif change == "coercive_p":
        family[0]["one_sided_p_value"] = "0.001"
    elif change == "coercive_relative":
        family[0]["relative_improvement"] = "0.01"
    elif change == "out_of_range":
        family[0]["relative_improvement"] = 1.1
    else:
        family[0]["relative_improvement"] = float("nan")
    with pytest.raises(ValueError, match="comparison"):
        finalize_depth_stress_gate(reports)


@pytest.mark.parametrize(
    "controls",
    [
        {"maximum_q_value": True},
        {"maximum_q_value": 1.1},
        {"minimum_relative_improvement": -0.1},
        {"minimum_relative_improvement": "0.005"},
    ],
)
def test_depth_gate_rejects_invalid_native_thresholds_before_reports(controls):
    with pytest.raises(ValueError, match="thresholds"):
        finalize_depth_stress_gate([], **controls)


@pytest.mark.parametrize(
    "change",
    [
        {"rows": 30.0},
        {"blocks": 9},
        {"permutation_draws": 99},
        {"seed": True},
        {"seed": 18},
        {"permutation_draws": 1999},
        {"baseline_mean_loss": 0.0},
        {"challenger_mean_loss": -1.0},
        {"mean_loss_difference": 0.0},
        {"relative_improvement": 0.5},
        {"one_sided_p_value": 0.0011},
        {"rows": 121},
        {
            "baseline_mean_loss": 2.0,
            "challenger_mean_loss": 1.0,
            "mean_loss_difference": -1.0,
            "relative_improvement": 0.5,
        },
    ],
)
def test_depth_gate_rejects_inconsistent_retained_comparison_statistics(change):
    reports = [
        _gate_report(symbol=symbol, improvement=0.01, p_value=0.001)
        for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    ]
    # Change the second baseline of the same horizon/metric.
    reports[0]["comparisons"][2].update(change)
    with pytest.raises(ValueError, match="comparison"):
        finalize_depth_stress_gate(reports)


def test_depth_evaluation_rejects_rehashed_inconsistent_source_indexes(monkeypatch):
    from dataclasses import replace
    from simple_ai_trading import depth_stress_screen as screen
    from simple_ai_trading import depth_stress_evaluation as evaluation

    panel, months = _monthly_panel()
    examples = {
        horizon: build_depth_stress_examples(panel, horizon_seconds=horizon)
        for horizon in DEPTH_STRESS_HORIZONS_SECONDS
    }
    original = examples[60]
    pre = original.pre_index.copy()
    pre[0] -= 1
    identity = screen._examples_sha256(
        symbol=original.symbol,
        horizon_seconds=original.horizon_seconds,
        maximum_snapshot_age_seconds=original.maximum_snapshot_age_seconds,
        maximum_gap_seconds=original.maximum_gap_seconds,
        panel_sha256=original.panel_sha256,
        anchor_time_ms=original.anchor_time_ms,
        pre_index=pre,
        post_index=original.post_index,
        month_ordinal=original.month_ordinal,
        utc_day=original.utc_day,
        base_features=original.base_features,
    )
    examples[60] = replace(original, pre_index=pre, examples_sha256=identity)

    def unexpected(*args, **kwargs):
        pytest.fail("inconsistent example source reached threshold fitting")

    monkeypatch.setattr(evaluation, "fit_depth_stress_thresholds", unexpected)
    with pytest.raises(ValueError, match="example source clocks"):
        evaluate_depth_stress_symbol(panel, examples, eligible_month_ordinals=months)

def test_depth_evaluation_rejects_rehashed_inconsistent_causal_features(monkeypatch):
    from dataclasses import replace
    from simple_ai_trading import depth_stress_screen as screen
    from simple_ai_trading import depth_stress_evaluation as evaluation

    panel, months = _monthly_panel()
    examples = {
        horizon: build_depth_stress_examples(panel, horizon_seconds=horizon)
        for horizon in DEPTH_STRESS_HORIZONS_SECONDS
    }
    original = examples[60]
    features = original.base_features.copy()
    features[0, 0] += 1.0
    identity = screen._examples_sha256(
        symbol=original.symbol,
        horizon_seconds=original.horizon_seconds,
        maximum_snapshot_age_seconds=original.maximum_snapshot_age_seconds,
        maximum_gap_seconds=original.maximum_gap_seconds,
        panel_sha256=original.panel_sha256,
        anchor_time_ms=original.anchor_time_ms,
        pre_index=original.pre_index,
        post_index=original.post_index,
        month_ordinal=original.month_ordinal,
        utc_day=original.utc_day,
        base_features=features,
    )
    examples[60] = replace(original, base_features=features, examples_sha256=identity)

    def unexpected(*args, **kwargs):
        pytest.fail("inconsistent features reached threshold fitting")

    monkeypatch.setattr(evaluation, "fit_depth_stress_thresholds", unexpected)
    with pytest.raises(ValueError, match="causal features"):
        evaluate_depth_stress_symbol(panel, examples, eligible_month_ordinals=months)


def test_depth_source_clock_verification_rejects_exact_indexes_across_gap():
    from dataclasses import replace
    from simple_ai_trading import depth_stress_screen as screen

    panel, _ = _monthly_panel()
    original = build_depth_stress_examples(panel, horizon_seconds=60)
    # The exact next source snapshot is on the next generated UTC day.
    anchor = np.asarray([panel.timestamp_ms[118]], dtype=np.int64)
    pre = np.asarray([118], dtype=np.int64)
    post = np.asarray([120], dtype=np.int64)
    months = original.month_ordinal[:1]
    days = anchor // 86_400_000
    features = original.base_features[:1]
    identity = screen._examples_sha256(
        symbol=original.symbol,
        horizon_seconds=60,
        maximum_snapshot_age_seconds=original.maximum_snapshot_age_seconds,
        maximum_gap_seconds=original.maximum_gap_seconds,
        panel_sha256=original.panel_sha256,
        anchor_time_ms=anchor,
        pre_index=pre,
        post_index=post,
        month_ordinal=months,
        utc_day=days,
        base_features=features,
    )
    examples = replace(
        original,
        anchor_time_ms=anchor,
        pre_index=pre,
        post_index=post,
        month_ordinal=months,
        utc_day=days,
        base_features=features,
        examples_sha256=identity,
    )
    with pytest.raises(ValueError, match="example source clocks"):
        screen._verify_example_panel_clocks(panel, examples, panel.month_ordinals)


def test_depth_example_feature_builder_rejects_float32_overflow():
    from dataclasses import replace

    panel, _ = _monthly_panel()
    panel = replace(panel, descriptors=np.full(panel.descriptors.shape, 1e100))
    with pytest.raises(ValueError, match="derived features are non-finite"):
        build_depth_stress_examples(panel, horizon_seconds=60)


def test_depth_gate_requires_registered_report_population_and_symbol_order():
    with pytest.raises(ValueError, match="symbol reports"):
        finalize_depth_stress_gate(None)
    with pytest.raises(ValueError, match="three-symbol panel"):
        finalize_depth_stress_gate([])
    reports = [
        _gate_report(symbol=symbol, improvement=0.01, p_value=0.001)
        for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    ]
    with pytest.raises(ValueError, match="symbol report identity"):
        finalize_depth_stress_gate([reports[1], reports[0], reports[2]])


def test_depth_month_row_index_uses_ordered_native_span_without_population_mask(
    monkeypatch,
):
    from simple_ai_trading import depth_stress_evaluation as evaluation

    values = np.repeat(np.arange(600, 620, dtype=np.int64), np.arange(20) + 1)
    spans = [
        np.arange(603, 610),
        np.asarray([600]),
        np.asarray([619]),
        np.asarray([629]),
    ]
    expected = [np.flatnonzero(np.isin(values, span)) for span in spans]

    def unexpected(*args, **kwargs):
        pytest.fail("ordered month span used a full-population mask")

    monkeypatch.setattr(np, "isin", unexpected)
    for span, rows in zip(spans, expected, strict=True):
        np.testing.assert_array_equal(evaluation._month_rows(values, span), rows)


def test_depth_rolling_fit_uses_one_contiguous_training_and_tuning_feature_population(
    monkeypatch,
):
    from simple_ai_trading.depth_stress_screen import DepthStressExamples

    panel, months = _monthly_panel()
    examples = {
        horizon: build_depth_stress_examples(panel, horizon_seconds=horizon)
        for horizon in DEPTH_STRESS_HORIZONS_SECONDS
    }
    original = DepthStressExamples.feature_matrix
    calls = []

    def recording(self, states, *, rows=None):
        calls.append((self.horizon_seconds, rows.copy()))
        return original(self, states, rows=rows)

    monkeypatch.setattr(DepthStressExamples, "feature_matrix", recording)
    report = evaluate_depth_stress_symbol(
        panel,
        examples,
        eligible_month_ordinals=months,
        compute_backend="cpu",
        maximum_iterations=32,
        permutation_draws=100,
        seed=17,
    )
    assert len(calls) == 4
    for index, horizon in enumerate(DEPTH_STRESS_HORIZONS_SECONDS):
        group = report["folds"][0]["horizons"][index]
        fitting_horizon, fitting = calls[index * 2]
        test_horizon, held = calls[index * 2 + 1]
        assert fitting_horizon == test_horizon == horizon
        assert len(fitting) == group["training_examples"] + group["tuning_examples"]
        assert len(held) == group["test_examples"]
        assert fitting[-1] < held[0]


def test_depth_evaluation_rejects_rehashed_omitted_causal_example():
    from dataclasses import replace
    from simple_ai_trading import depth_stress_screen as screen

    panel, months = _monthly_panel()
    examples = {
        horizon: build_depth_stress_examples(panel, horizon_seconds=horizon)
        for horizon in DEPTH_STRESS_HORIZONS_SECONDS
    }
    original = examples[60]
    arrays = {
        name: getattr(original, name)[1:]
        for name in (
            "anchor_time_ms",
            "pre_index",
            "post_index",
            "month_ordinal",
            "utc_day",
            "base_features",
        )
    }
    identity = screen._examples_sha256(
        symbol=original.symbol,
        horizon_seconds=60,
        maximum_snapshot_age_seconds=original.maximum_snapshot_age_seconds,
        maximum_gap_seconds=original.maximum_gap_seconds,
        panel_sha256=original.panel_sha256,
        **arrays,
    )
    examples[60] = replace(original, examples_sha256=identity, **arrays)
    with pytest.raises(ValueError, match="example source clocks"):
        evaluate_depth_stress_symbol(
            panel, examples, eligible_month_ordinals=months, compute_backend="cpu"
        )


@pytest.mark.parametrize(
    "spacing, message",
    [(100_000, "no eligible anchors"), (5_000, "no complete causal")],
)
def test_depth_causal_population_requires_eligible_complete_source_segments(
    spacing, message
):
    from dataclasses import replace
    from simple_ai_trading import depth_stress_screen as screen

    panel, _ = _monthly_panel()
    original = build_depth_stress_examples(panel, horizon_seconds=60)
    short = replace(
        panel,
        timestamp_ms=panel.timestamp_ms[0] + np.arange(30, dtype=np.int64) * spacing,
        descriptors=panel.descriptors[:30],
    )
    with pytest.raises(ValueError, match=message):
        build_depth_stress_examples(short, horizon_seconds=60)
    with pytest.raises(ValueError, match="example source clocks"):
        screen._verify_example_panel_clocks(short, original, short.month_ordinals)
