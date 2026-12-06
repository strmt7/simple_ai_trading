from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from simple_ai_trading.price_discovery_evaluation import (
    binary_predictive_metrics,
    continuous_predictive_metrics,
    day_block_bootstrap_lower,
    day_metric_values,
    evaluate_price_discovery_primary,
)
from simple_ai_trading.price_discovery_model import (
    PRICE_DISCOVERY_MODEL_RUN_SCHEMA,
    PRICE_DISCOVERY_HEADS,
    PRIMARY_FEATURE_LAYERS,
    PriceDiscoveryFoldPrediction,
    PriceDiscoveryPredictionRun,
    _prediction_sha256,
    _run_sha256,
)
from simple_ai_trading.price_discovery_spec import (
    HORIZONS_SECONDS,
    layer_feature_names,
)
from simple_ai_trading.spot_perpetual_flow import FLOW_SYMBOLS


ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = ROOT / "docs/model-research/action-value/round-072-price-discovery-implementation.json"


def _certificate() -> dict[str, object]:
    implementation = json.loads(IMPLEMENTATION.read_text(encoding="utf-8"))
    return {
        "schema_version": "spot-perpetual-corpus-certificate-v1",
        "research_round": 72,
        "inventory_sha256": implementation["inventory_sha256"],
        "status": "complete",
        "day_count": 69,
        "source_count": 414,
        "symbol_count": 3,
        "flow_rows": 17_884_800,
        "compressed_bytes": 5_964_131_852,
        "uncompressed_bytes": 10_000_000_000,
        "first_period": "2020-10-19",
        "last_period": "2026-06-22",
        "manifest_fingerprint": "b" * 64,
        "source_fingerprint": "c" * 64,
    }


def _readonly(value: np.ndarray, dtype) -> np.ndarray:
    output = np.asarray(value, dtype=dtype)
    output.setflags(write=False)
    return output


def _block(
    *,
    symbol: str,
    horizon: int,
    layer: str,
    head: str,
    fold: int,
    paired_improves: bool,
) -> PriceDiscoveryFoldPrediction:
    rows_per_day = 20
    day_values = np.asarray([20_000 + fold * 2, 20_001 + fold * 2], dtype=np.int64)
    days = np.repeat(day_values, rows_per_day)
    row_within_day = np.tile(np.arange(rows_per_day, dtype=np.int64), 2)
    anchors = days * 86_400_000 + 29_000 + row_within_day * 30_000
    binary_target = np.tile(np.asarray([0.0, 1.0]), len(anchors) // 2)
    continuous_target = np.tile(
        np.asarray([-2.0, -1.0, 1.0, 2.0]), len(anchors) // 4
    )
    if head == "binary_direction":
        target = binary_target
        perpetual_prediction = np.where(target == 1.0, 0.65, 0.35)
        paired_prediction = np.where(target == 1.0, 0.90, 0.10)
    else:
        target = continuous_target
        perpetual_prediction = target * 0.70
        paired_prediction = target * 0.95
    prediction = (
        paired_prediction
        if layer == "spot_perpetual" and paired_improves
        else perpetual_prediction
    )
    identity = f"{symbol}:{horizon}:{layer}:{head}:{fold}:{paired_improves}"
    provisional = PriceDiscoveryFoldPrediction(
        symbol=symbol,
        horizon_seconds=horizon,
        feature_layer=layer,
        head=head,
        fold=fold,
        feature_count=len(layer_feature_names(layer)),
        training_rows=1_000,
        tuning_rows=200,
        test_rows=len(target),
        stress_test_rows=len(target),
        training_positive_rows=500,
        training_negative_rows=500,
        training_prevalence=0.5,
        training_mean_target_bps=0.0,
        best_iteration=10,
        calibration_value=1.0,
        calibration_retained=False,
        tuning_loss_before_calibration=0.5,
        tuning_loss_after_calibration=0.5,
        model_bytes=100,
        model_sha256=hashlib.sha256(identity.encode("ascii")).hexdigest(),
        reload_max_absolute_prediction_difference=0.0,
        backend_requested="cpu",
        backend_kind="cpu",
        backend_device="cpu",
        lightgbm_version="4.6.0",
        anchor_second_ms=_readonly(anchors, np.int64),
        utc_day=_readonly(days, np.int32),
        primary_target=_readonly(target, np.float64),
        primary_prediction=_readonly(prediction, np.float64),
        stress_anchor_second_ms=_readonly(anchors, np.int64),
        stress_utc_day=_readonly(days, np.int32),
        stress_target=_readonly(target, np.float64),
        stress_prediction=_readonly(prediction, np.float64),
        prediction_sha256="",
    )
    result = replace(
        provisional, prediction_sha256=_prediction_sha256(provisional)
    )
    result.validate()
    return result


def _run(*, paired_improves: bool) -> PriceDiscoveryPredictionRun:
    implementation_sha256 = json.loads(IMPLEMENTATION.read_text(encoding="utf-8"))[
        "implementation_sha256"
    ]
    blocks = tuple(
        _block(
            symbol=symbol,
            horizon=horizon,
            layer=layer,
            head=head,
            fold=fold,
            paired_improves=paired_improves,
        )
        for symbol in FLOW_SYMBOLS
        for horizon in HORIZONS_SECONDS
        for layer in PRIMARY_FEATURE_LAYERS
        for head in PRICE_DISCOVERY_HEADS
        for fold in range(1, 7)
    )
    provisional = PriceDiscoveryPredictionRun(
        schema_version=PRICE_DISCOVERY_MODEL_RUN_SCHEMA,
        implementation_sha256=implementation_sha256,
        dataset_bundle_sha256="a" * 64,
        feature_layers=PRIMARY_FEATURE_LAYERS,
        backend_requested="cpu",
        backend_kind="cpu",
        backend_device="cpu",
        lightgbm_version="4.6.0",
        blocks=blocks,
        run_sha256="",
    )
    result = replace(provisional, run_sha256=_run_sha256(provisional))
    result.validate()
    return result


def test_round72_metric_definitions_handle_ties_and_day_bootstrap() -> None:
    target = np.asarray([0.0, 1.0, 1.0, 0.0])
    probability = np.asarray([0.1, 0.8, 0.8, 0.1])
    binary = binary_predictive_metrics(target, probability)

    assert binary["accuracy"] == 1.0
    assert binary["balanced_accuracy"] == 1.0
    assert binary["MCC"] == 1.0
    assert binary["ROC_AUC"] == 1.0
    assert binary["precision_recall_AUC"] == 1.0

    continuous = continuous_predictive_metrics(
        np.asarray([-2.0, -1.0, 1.0, 2.0]),
        np.asarray([-1.8, -0.9, 0.9, 1.8]),
    )
    assert continuous["Spearman"] == pytest.approx(1.0)
    assert continuous["sign_accuracy"] == 1.0

    bootstrap = day_block_bootstrap_lower(
        np.linspace(0.51, 0.70, 20), draws=1_000, seed=7
    )
    assert bootstrap["finite_days"] == 20
    assert bootstrap["lower_95"] is not None
    assert 0.51 < float(bootstrap["lower_95"]) < 0.70


def test_round72_full_primary_gate_passes_only_real_feature_increment() -> None:
    passing = evaluate_price_discovery_primary(
        _run(paired_improves=True),
        implementation_path=IMPLEMENTATION,
        corpus_certificate=_certificate(),
    )

    assert passing["primary_gate_passed"] is True
    assert passing["feature_increment_gate_passed"] is True
    assert passing["decision"] == "open_frozen_terminal_holdout"
    assert len(passing["feature_comparisons"]) == 36
    assert all(value["passed"] for value in passing["feature_comparisons"])
    assert all(value["passed"] for value in passing["symbol_horizon_components"])
    assert passing["scope"]["terminal_holdout_read"] is False
    assert passing["profitability_claim"] is False

    rejected = evaluate_price_discovery_primary(
        _run(paired_improves=False),
        implementation_path=IMPLEMENTATION,
        corpus_certificate=_certificate(),
    )

    assert rejected["primary_gate_passed"] is False
    assert rejected["feature_increment_gate_passed"] is False
    assert rejected["decision"] == "reject_round_072_price_discovery"
    assert not any(value["passed"] for value in rejected["feature_comparisons"])


@pytest.mark.parametrize(
    "days",
    [
        np.array([1.0, 1.0, 2.0, 2.0]),
        np.array(["1", "1", "2", "2"]),
        np.array([True, True, False, False]),
        np.array([-1, -1, 0, 0]),
        np.ma.array([1, 1, 2, 2], mask=[True, False, False, False]),
        np.array([1, 2]),
        np.array([2**63, 2**63, 2**63, 2**63], dtype=np.uint64),
    ],
)
def test_price_discovery_day_metrics_require_exact_native_day_identifiers(days):
    target = np.array([0.0, 1.0, 0.0, 1.0])
    prediction = np.array([0.1, 0.9, 0.2, 0.8])
    with pytest.raises(ValueError, match="UTC-day metric inputs"):
        day_metric_values(target, prediction, days, metric="balanced_accuracy")


def test_price_discovery_day_metrics_preserve_order_and_omit_undefined_rank_days():
    from simple_ai_trading import price_discovery_evaluation as evaluation

    days = np.array([3, 1, 3, 2, 1, 2, 3, 1, 2], dtype=np.int32)
    target = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    prediction = np.array([0.3, 0.6, 0.9, 0.7, 0.2, 0.4, 0.1, 0.8, 0.9])
    for metric in ("balanced_accuracy", "MCC", "Spearman"):
        expected = []
        for day in np.unique(days):
            selected = days == day
            if metric == "balanced_accuracy":
                value = evaluation._balanced_accuracy(
                    target[selected], prediction[selected] >= 0.5
                )
            elif metric == "MCC":
                value = evaluation._matthews(
                    target[selected], prediction[selected] >= 0.5, undefined_nan=True
                )
            else:
                value = evaluation.spearman_rank_correlation(
                    target[selected], prediction[selected]
                )
            if np.isfinite(value):
                expected.append(value)
        order = np.argsort(days, kind="stable")
        np.testing.assert_array_equal(
            day_metric_values(target, prediction, days, metric=metric),
            np.asarray(expected),
        )
        np.testing.assert_array_equal(
            day_metric_values(
                target[order], prediction[order], days[order], metric=metric
            ),
            np.asarray(expected),
        )
    singleton = day_metric_values(
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 2.0, 3.0]),
        np.array([1, 2, 2]),
        metric="Spearman",
    )
    np.testing.assert_allclose(singleton, [1.0])


def test_price_discovery_day_metric_admission_precedes_grouping():
    days = np.array([1, 1, 2, 2], dtype=np.int64)
    target = np.array([0.0, 1.0, 0.0, 1.0])
    prediction = np.array([0.1, 0.9, 0.2, 0.8])
    with pytest.raises(ValueError, match="metric is unknown"):
        day_metric_values(target, prediction, days, metric=[])
    with pytest.raises(ValueError, match="UTC-day metric inputs"):
        day_metric_values(target, np.array([1.1, 0.8, 0.2, 0.8]), days, metric="MCC")
    with pytest.raises(ValueError, match="UTC-day metric inputs"):
        day_metric_values(target.astype(str), prediction, days, metric="Spearman")


@pytest.mark.parametrize(
    "values,kwargs",
    [
        (np.arange(12, dtype=np.float64), {"draws": 100.5}),
        (np.arange(12, dtype=np.float64), {"draws": "100"}),
        (np.arange(12, dtype=np.float64), {"seed": -1}),
        (np.arange(12, dtype=np.float64), {"seed": True}),
        (np.arange(4, dtype=np.float64), {"seed": -1}),
        (np.arange(12).astype(str), {"draws": 100}),
        (np.ma.array(np.arange(12), mask=[True] + [False] * 11), {"draws": 100}),
    ],
)
def test_price_discovery_day_bootstrap_controls_are_native(values, kwargs):
    with pytest.raises(ValueError, match="day bootstrap inputs"):
        day_block_bootstrap_lower(values, **kwargs)


def _native_prediction_block():
    return _block(
        symbol="BTCUSDT",
        horizon=30,
        layer="spot_perpetual",
        head="binary_direction",
        fold=1,
        paired_improves=True,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"fold": True},
        {"horizon_seconds": 30.0},
        {"training_rows": 1000.0},
        {"training_positive_rows": True},
        {"best_iteration": 10.0},
        {"model_bytes": 2**63},
        {"training_prevalence": "0.5"},
        {"training_mean_target_bps": False},
        {"calibration_retained": 0},
        {"backend_device": 1},
        {"model_sha256": "A" * 64},
        {"profitability_claim": 0},
        {"execution_or_fill_claim": None},
        {"trading_authority": ""},
    ],
)
def test_price_discovery_prediction_requires_native_metadata_before_identity(change):
    invalid = replace(_native_prediction_block(), **change)
    invalid = replace(invalid, prediction_sha256=_prediction_sha256(invalid))
    with pytest.raises(ValueError, match="native metadata"):
        invalid.validate()


@pytest.mark.parametrize(
    "change",
    [
        {"training_prevalence": 0.4},
        {"tuning_loss_before_calibration": -1.0, "tuning_loss_after_calibration": -1.0},
        {"calibration_value": 0.9},
        {"tuning_loss_after_calibration": 0.4},
        {"calibration_retained": True},
    ],
)
def test_price_discovery_prediction_requires_exact_calibration_and_population(change):
    invalid = replace(_native_prediction_block(), **change)
    invalid = replace(invalid, prediction_sha256=_prediction_sha256(invalid))
    with pytest.raises(ValueError, match="prediction is invalid"):
        invalid.validate()


def test_price_discovery_prediction_requires_native_immutable_clocks_and_vectors():
    block = _native_prediction_block()
    shifted = _readonly(block.anchor_second_ms + 1, np.int64)
    masked = np.ma.array(block.primary_target, mask=False)
    masked.setflags(write=False)
    for invalid in (
        replace(block, anchor_second_ms=shifted),
        replace(block, primary_target=masked),
        replace(block, primary_prediction=block.primary_prediction.copy()),
    ):
        invalid = replace(invalid, prediction_sha256=_prediction_sha256(invalid))
        with pytest.raises(ValueError, match="prediction is invalid"):
            invalid.validate()


@pytest.mark.parametrize(
    "change",
    [
        {"profitability_claim": 0},
        {"trading_authority": None},
        {"execution_or_fill_claim": ""},
        {"feature_layers": ["perpetual_only", "spot_perpetual"]},
        {"feature_layers": ("perpetual_only", "perpetual_only")},
        {"feature_layers": ("perpetual_only", "cross_asset")},
        {"backend_requested": True},
        {"blocks": []},
    ],
)
def test_price_discovery_run_requires_native_ordered_metadata(change):
    run = _run(paired_improves=True)
    invalid = replace(run, **change)
    invalid = replace(invalid, run_sha256=_run_sha256(invalid))
    with pytest.raises(ValueError, match="native metadata"):
        invalid.validate()


def test_price_discovery_model_run_builds_all_registered_blocks_with_fake_backend(
    monkeypatch,
):
    from simple_ai_trading import price_discovery_model as model
    from simple_ai_trading.price_discovery_dataset import _bundle_sha256
    from test_price_discovery_model import _synthetic_price_discovery_bundle

    bundle = _synthetic_price_discovery_bundle()
    implementation, _ = model.load_price_discovery_folds(IMPLEMENTATION)
    bundle = replace(
        bundle, implementation_sha256=implementation["implementation_sha256"]
    )
    bundle = replace(bundle, bundle_sha256=_bundle_sha256(bundle))
    calls = []

    def fit(dataset, fold, **options):
        calls.append((dataset.symbol, fold.fold))
        block = _block(
            symbol=dataset.symbol,
            horizon=options["horizon_seconds"],
            layer=options["feature_layer"],
            head=options["head"],
            fold=fold.fold,
            paired_improves=True,
        )
        block = replace(block, lightgbm_version=str(model.lgb.__version__))
        return replace(block, prediction_sha256=_prediction_sha256(block))

    monkeypatch.setattr(
        model,
        "lightgbm_backend_parameters",
        lambda *a, **k: ({"device_type": "cpu"}, "cpu", "cpu"),
    )
    monkeypatch.setattr(model, "_fit_fold_prediction", fit)
    result = model.run_price_discovery_models(
        bundle,
        implementation_path=IMPLEMENTATION,
        compute_backend=" CPU ",
        feature_layers=("perpetual_only",),
    )
    assert len(result.blocks) == len(calls) == 108
    assert result.backend_requested == "cpu"
    assert result.trading_authority is False


def test_price_discovery_layer_reports_score_each_admitted_population_once(monkeypatch):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    calls = {"binary": 0, "continuous": 0}
    original_binary = evaluation._binary_loss_rows_admitted
    original_continuous = evaluation._continuous_loss_rows_admitted

    def binary(*args):
        calls["binary"] += 1
        return original_binary(*args)

    def continuous(*args):
        calls["continuous"] += 1
        return original_continuous(*args)

    monkeypatch.setattr(evaluation, "_binary_loss_rows_admitted", binary)
    monkeypatch.setattr(evaluation, "_continuous_loss_rows_admitted", continuous)
    for head in ("binary_direction", "continuous_return_bps"):
        blocks = tuple(
            _block(
                symbol="BTCUSDT",
                horizon=30,
                layer="spot_perpetual",
                head=head,
                fold=fold,
                paired_improves=True,
            )
            for fold in range(1, 7)
        )
        if head == "binary_direction":
            report, arrays = evaluation._binary_layer_report(
                blocks, bootstrap_draws=100, balanced_seed=31, mcc_seed=32
            )
        else:
            report, arrays = evaluation._continuous_layer_report(
                blocks, bootstrap_draws=100, spearman_seed=33
            )
        assert report["rows"] == 240
        assert len(report["folds"]) == 6
        assert arrays["target"].shape == (240,)
    assert calls == {"binary": 4, "continuous": 3}


def test_price_discovery_binary_day_pair_preserves_independent_undefined_populations(
    monkeypatch,
):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    truth = np.array([0, 1, 0, 0, 1, 1, 0, 1], dtype=np.float64)
    probability = np.array([0.3, 0.8, 0.2, 0.3, 0.8, 0.9, 0.9, 0.9])
    days = np.array([2, 2, 1, 1, 3, 3, 4, 4], dtype=np.int64)
    expected = tuple(
        evaluation.day_metric_values(truth, probability, days, metric=metric)
        for metric in ("balanced_accuracy", "MCC")
    )
    calls = 0
    original = evaluation._confusion_counts

    def count(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(evaluation, "_confusion_counts", count)
    got = evaluation._binary_day_metrics_admitted(truth, probability, days)
    assert calls == 4
    for actual, reference in zip(got, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)
    assert len(got[0]) == 2
    assert len(got[1]) == 1
    with pytest.raises(ValueError, match="UTC-day metric inputs"):
        evaluation._binary_day_metrics_admitted(truth, probability, days[:1])


def test_price_discovery_average_precision_matches_exact_sequential_tie_groups(
    monkeypatch,
):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    rng = np.random.default_rng(729)
    truth = rng.integers(0, 2, size=2000).astype(np.float64)
    unique = rng.random(truth.size)
    tied = np.round(unique, 2)

    def reference(score):
        order = np.argsort(-score, kind="stable")
        positive = int(np.count_nonzero(truth))
        total_true = total_rows = 0
        prior_recall = area = 0.0
        for value in sorted(set(score), reverse=True):
            chosen = order[score[order] == value]
            total_true += int(np.count_nonzero(truth[chosen]))
            total_rows += len(chosen)
            recall = total_true / positive
            area += (recall - prior_recall) * (total_true / total_rows)
            prior_recall = recall
        return area

    expected = [reference(score) for score in (unique, tied)]
    calls = 0
    count = np.count_nonzero

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return count(*args, **kwargs)

    monkeypatch.setattr(np, "count_nonzero", counted)
    actual = [evaluation._average_precision(truth, score) for score in (unique, tied)]
    assert actual == expected
    assert calls == 2
    assert np.isnan(evaluation._average_precision(np.zeros(3), np.ones(3)))


@pytest.mark.parametrize(
    "change",
    [
        {"research_round": 72.0},
        {"day_count": "69"},
        {"source_count": 414.0},
        {"symbol_count": True},
        {"flow_rows": 17884800.0},
        {"compressed_bytes": 5964131852.0},
        {"uncompressed_bytes": 1},
        {"uncompressed_bytes": 2**63},
        {"first_period": "2020-10-20"},
        {"last_period": "2026-06-02"},
        {"manifest_fingerprint": "B" * 64},
        {"source_fingerprint": True},
        {"extra": object()},
    ],
)
def test_price_discovery_corpus_certificate_requires_native_source_identity(change):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    certificate = _certificate()
    with pytest.raises(ValueError, match="certificate"):
        evaluation._validated_corpus_certificate(
            certificate | change, inventory_sha256=certificate["inventory_sha256"]
        )


def test_price_discovery_evaluation_admits_request_before_run_hash(monkeypatch):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    run = _run(paired_improves=True)
    monkeypatch.setattr(
        PriceDiscoveryPredictionRun,
        "validate",
        lambda *a: pytest.fail("invalid controls reached run fingerprint"),
    )
    with pytest.raises(ValueError, match="registered prediction run"):
        evaluation.evaluate_price_discovery_primary(
            None, implementation_path=IMPLEMENTATION, corpus_certificate=_certificate()
        )
    with pytest.raises(ValueError, match="progress"):
        evaluation.evaluate_price_discovery_primary(
            run,
            implementation_path=IMPLEMENTATION,
            corpus_certificate=_certificate(),
            progress=True,
        )
    with pytest.raises(ValueError, match="corpus certificate"):
        evaluation.evaluate_price_discovery_primary(
            run,
            implementation_path=IMPLEMENTATION,
            corpus_certificate=_certificate() | {"day_count": 69.0},
        )


@pytest.mark.parametrize(
    "field, value",
    [
        ("permutation_draws", "10000"),
        ("bootstrap_draws", 10000.0),
        ("fdr_family_cardinality", 36.0),
    ],
)
def test_price_discovery_evaluation_rejects_non_native_resampling_contract(
    field, value, monkeypatch
):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    run = _run(paired_improves=True)
    implementation = json.loads(IMPLEMENTATION.read_text(encoding="utf-8"))
    implementation["evaluation_contract"][field] = value
    monkeypatch.setattr(
        evaluation, "load_round72_implementation", lambda *a: implementation
    )
    monkeypatch.setattr(
        PriceDiscoveryPredictionRun,
        "validate",
        lambda *a: pytest.fail("invalid resampling reached run hash"),
    )
    with pytest.raises(ValueError, match="resampling counts|FDR family"):
        evaluation.evaluate_price_discovery_primary(
            run, implementation_path=IMPLEMENTATION, corpus_certificate=_certificate()
        )


@pytest.fixture(scope="module")
def _synthetic_evaluation_report():
    return evaluate_price_discovery_primary(
        _run(paired_improves=True),
        implementation_path=IMPLEMENTATION,
        corpus_certificate=_certificate(),
    )


@pytest.mark.parametrize(
    "case",
    [
        "scope",
        "family",
        "adjusted",
        "relative",
        "model_order",
        "model_rows",
        "layer_rows",
        "component_reason",
        "decision",
        "coercive_metric",
        "missing_metric",
        "feature_gate",
        "source_identity",
        "backend",
        "accuracy",
        "bootstrap_bound",
        "missing_certificate",
        "certificate_fingerprint",
        "model_count",
        "model_calibration",
        "population_length",
    ],
)
def test_price_discovery_report_rejects_rehashed_internal_contract_drift(
    case,
    _synthetic_evaluation_report,
):
    from copy import deepcopy
    from simple_ai_trading import price_discovery_evaluation as evaluation
    from simple_ai_trading.json_contract import canonical_json_sha256

    report = deepcopy(_synthetic_evaluation_report)
    comparisons = report["feature_comparisons"]
    layer = next(
        item
        for item in report["layer_reports"]
        if item["feature_layer"] == "spot_perpetual"
        and item["head"] == "binary_direction"
    )
    if case == "scope":
        report["scope"]["terminal_holdout_read"] = 0
    elif case == "family":
        comparisons[0]["family_index"] = 0.0
    elif case == "adjusted":
        comparisons[0]["q_value"] *= 2
    elif case == "relative":
        comparisons[0]["relative_improvement"] += 0.1
    elif case == "model_order":
        report["models"][0]["fold"] = 2
    elif case == "model_rows":
        report["models"][0]["test_rows"] += 1
    elif case == "layer_rows":
        report["layer_reports"][0]["rows"] += 1
    elif case == "component_reason":
        report["symbol_horizon_components"][0]["reasons"] = ["invented diagnostic"]
    elif case == "decision":
        report["decision"] = "reject_round_072_price_discovery"
    elif case == "coercive_metric":
        layer["metrics"]["accuracy"] = "1.0"
    elif case == "missing_metric":
        layer["metrics"].pop("accuracy")
    elif case == "feature_gate":
        report["feature_increment_gate_passed"] = 1
    elif case == "source_identity":
        report["implementation_sha256"] = "A" * 64
    elif case == "backend":
        report["backend"]["kind"] = "unknown"
    elif case == "accuracy":
        layer["metrics"]["accuracy"] = 2.0
    elif case == "missing_certificate":
        report["corpus_certificate"] = None
    elif case == "certificate_fingerprint":
        report["corpus_certificate_sha256"] = "f" * 64
    elif case == "model_count":
        report["models"][0]["training_rows"] = False
    elif case == "model_calibration":
        report["models"][0]["calibration_value"] = 4.5
    elif case == "population_length":
        report["models"].pop()
    else:
        layer["day_bootstrap"]["MCC"]["lower_95"] = 2.0
    report.pop("report_sha256")
    report["report_sha256"] = canonical_json_sha256(report)
    with pytest.raises(ValueError):
        evaluation.validate_price_discovery_evaluation(report)


def test_price_discovery_report_requires_native_object_and_exact_fingerprint(
    _synthetic_evaluation_report,
):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    with pytest.raises(ValueError, match="must be an object"):
        evaluation.validate_price_discovery_evaluation(None)
    with pytest.raises(ValueError, match="fingerprint is invalid"):
        evaluation.validate_price_discovery_evaluation(
            _synthetic_evaluation_report | {"report_sha256": True}
        )
    with pytest.raises(ValueError, match="fingerprint or schema"):
        evaluation.validate_price_discovery_evaluation(
            _synthetic_evaluation_report | {"report_sha256": "f" * 64}
        )
    with pytest.raises(ValueError, match="report fields are invalid"):
        evaluation.validate_price_discovery_evaluation(
            _synthetic_evaluation_report | {"extra": object()}
        )


def test_price_discovery_bootstrap_rejects_nonfinite_derived_means_and_endpoint(
    monkeypatch,
):
    with pytest.raises(ValueError, match="bootstrap mean is non-finite"):
        day_block_bootstrap_lower(np.full(2, 1e308), draws=100)
    values = np.tile([1e308, -1e308], 5)
    with pytest.raises(ValueError, match="bootstrap means are non-finite"):
        day_block_bootstrap_lower(values, draws=100, seed=1)
    monkeypatch.setattr(np, "quantile", lambda *a, **k: np.inf)
    with pytest.raises(ValueError, match="bootstrap endpoint is non-finite"):
        day_block_bootstrap_lower(np.arange(10, dtype=np.float64), draws=100)


@pytest.mark.parametrize(
    "field", ["anchor_second_ms", "stress_anchor_second_ms", "stress_target"]
)
def test_price_discovery_paired_population_rejects_valid_rehashed_fold_drift(
    field, monkeypatch
):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    run = _run(paired_improves=True)
    index = next(
        i
        for i, block in enumerate(run.blocks)
        if block.feature_layer == "spot_perpetual"
    )
    block = run.blocks[index]
    value = getattr(block, field)
    altered = 1.0 - value if field == "stress_target" else value + 30_000
    altered.setflags(write=False)
    changed = replace(block, **{field: altered})
    changed = replace(changed, prediction_sha256=_prediction_sha256(changed))
    changed.validate()
    run = replace(run, blocks=(*run.blocks[:index], changed, *run.blocks[index + 1 :]))
    run = replace(run, run_sha256=_run_sha256(run))
    run.validate()

    def forbidden(*args, **kwargs):
        pytest.fail("unaligned population reached metric evaluation")

    monkeypatch.setattr(evaluation, "_binary_layer_report", forbidden)
    with pytest.raises(ValueError, match="paired feature-layer rows differ"):
        evaluate_price_discovery_primary(
            run, implementation_path=IMPLEMENTATION, corpus_certificate=_certificate()
        )


@pytest.mark.parametrize(
    "field",
    [
        "model_run_sha256",
        "dataset_bundle_sha256",
        "implementation_sha256",
        "prediction_sha256",
        "device",
    ],
)
def test_price_discovery_report_binds_ordered_model_run_identity(
    field, _synthetic_evaluation_report
):
    from copy import deepcopy
    from simple_ai_trading import price_discovery_evaluation as evaluation
    from simple_ai_trading.json_contract import canonical_json_sha256

    report = deepcopy(_synthetic_evaluation_report)
    if field == "device":
        report["backend"][field] = "different-device"
    elif field == "prediction_sha256":
        report["models"][0][field] = "f" * 64
    else:
        report[field] = "f" * 64
    report.pop("report_sha256")
    report["report_sha256"] = canonical_json_sha256(report)
    with pytest.raises(ValueError, match="model run fingerprint differs"):
        evaluation.validate_price_discovery_evaluation(report)


@pytest.mark.parametrize("invalid_certificate", [True, False])
def test_price_discovery_corpus_certificate_requires_native_mapping_and_inventory(
    invalid_certificate,
):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    certificate = _certificate()
    with pytest.raises(ValueError, match="corpus certificate or inventory"):
        evaluation._validated_corpus_certificate(
            None if invalid_certificate else certificate,
            inventory_sha256=(
                certificate["inventory_sha256"] if invalid_certificate else 7
            ),
        )


def test_price_discovery_component_reasons_cover_each_failed_gate(
    _synthetic_evaluation_report,
):
    from copy import deepcopy
    from simple_ai_trading import price_discovery_evaluation as evaluation

    layers = _synthetic_evaluation_report["layer_reports"]
    binary, continuous = (
        deepcopy(
            next(
                row
                for row in layers
                if row["feature_layer"] == "spot_perpetual" and row["head"] == head
            )
        )
        for head in ("binary_direction", "continuous_return_bps")
    )
    for metric in ("log_loss", "brier_score"):
        binary["prevalence_comparison"][metric]["relative_improvement"] = 0.0
        binary["prevalence_comparison"][metric]["positive_folds"] = 0
        binary["stress_comparison"][metric]["skill"] = 0.0
    binary["metrics"]["accuracy"] = 0.5
    binary["day_bootstrap"]["balanced_accuracy"]["lower_95"] = None
    binary["day_bootstrap"]["MCC"]["lower_95"] = 0.0
    continuous["controls"]["mean_squared_error"]["skill_vs_zero"] = 0.0
    continuous["day_bootstrap"]["Spearman"]["lower_95"] = None
    expected = [
        reason
        for metric in ("log_loss", "brier_score")
        for reason in (
            f"binary_{metric}_relative_improvement_below_0_002",
            f"binary_{metric}_positive_folds_below_4",
            f"stress_{metric}_skill_not_positive",
        )
    ] + [
        "binary_accuracy_not_above_majority",
        "balanced_accuracy_day_bootstrap_lower_not_above_0_5",
        "MCC_day_bootstrap_lower_not_above_0",
        "continuous_MSE_skill_vs_zero_below_0_001",
        "Spearman_day_bootstrap_lower_not_above_0",
    ]
    assert evaluation._component_reasons(binary, continuous) == expected


def test_price_evaluation_releases_completed_component_loss_populations(monkeypatch):
    import weakref
    from simple_ai_trading import price_discovery_evaluation as evaluation

    original = evaluation._binary_layer_report
    first = None
    completed = 0

    def recording(*args, **kwargs):
        nonlocal first, completed
        if completed == 2:
            assert first() is None, "completed component losses retained"
        report, arrays = original(*args, **kwargs)
        if completed == 0:
            first = weakref.ref(arrays["log_loss"])
        completed += 1
        return report, arrays

    monkeypatch.setattr(evaluation, "_binary_layer_report", recording)
    report = evaluate_price_discovery_primary(
        _run(paired_improves=True),
        implementation_path=IMPLEMENTATION,
        corpus_certificate=_certificate(),
    )
    assert completed == 18
    assert report["primary_gate_passed"] is True


def test_price_feature_comparison_retains_degenerate_zero_loss_baseline():
    from simple_ai_trading import price_discovery_evaluation as evaluation

    days = np.arange(30, dtype=np.int32)
    result = evaluation._feature_comparison(
        {"mean_squared_error": np.zeros(30), "utc_day": days},
        {"mean_squared_error": np.ones(30), "utc_day": days},
        key=("BTCUSDT", 30, "continuous_return_bps", "mean_squared_error"),
        index=2,
        permutation_draws=100,
    )
    assert result["degenerate_baseline"] is True
    assert result["relative_improvement"] is None
    assert result["one_sided_p_value"] == 1.0
    assert result["blocks"] == 30


@pytest.mark.parametrize(
    "change",
    [
        "majority",
        "coercive_prevalence",
        "mcc_range",
        "auc_missing",
        "calibration_error",
        "stress_delay",
        "pooled_model",
        "baseline_relative",
        "fold_improved",
        "fold_relative",
        "fold_mean",
        "positive_folds",
        "stress_skill",
        "missing_fold_metric",
    ],
)
def test_price_binary_report_rejects_inconsistent_layer_evidence(
    change, _synthetic_evaluation_report
):
    from copy import deepcopy
    from simple_ai_trading import price_discovery_evaluation as evaluation
    from simple_ai_trading.json_contract import canonical_json_sha256

    report = deepcopy(_synthetic_evaluation_report)
    layer = report["layer_reports"][0]
    metrics = layer["metrics"]
    comparison = layer["prevalence_comparison"]["log_loss"]
    fold = layer["folds"][0]["losses"]["log_loss"]
    stress = layer["stress_comparison"]["log_loss"]
    if change == "majority":
        metrics["majority_accuracy"] = 0.75
    elif change == "coercive_prevalence":
        metrics["positive_prevalence"] = "0.5"
    elif change == "mcc_range":
        metrics["MCC"] = 1.1
    elif change == "auc_missing":
        metrics["ROC_AUC"] = None
    elif change == "calibration_error":
        metrics["expected_calibration_error"] = -0.1
    elif change == "stress_delay":
        layer["stress_delay_seconds"] = 6
    elif change == "pooled_model":
        comparison["model"] += 0.1
    elif change == "baseline_relative":
        comparison["relative_improvement"] += 0.1
    elif change == "fold_improved":
        fold["improved"] = not fold["improved"]
    elif change == "fold_relative":
        fold["relative_improvement"] += 0.1
    elif change == "fold_mean":
        fold["model"] *= 0.9
        fold["relative_improvement"] = (
            fold["training_prevalence_baseline"] - fold["model"]
        ) / fold["training_prevalence_baseline"]
    elif change == "positive_folds":
        comparison["positive_folds"] = 0
    elif change == "stress_skill":
        stress["skill"] += 0.1
    else:
        fold.pop("model")
    report.pop("report_sha256")
    report["report_sha256"] = canonical_json_sha256(report)
    with pytest.raises(ValueError):
        evaluation.validate_price_discovery_evaluation(report)


def test_price_fold_mean_comparison_rejects_nonfinite_weighted_reduction():
    from simple_ai_trading import price_discovery_evaluation as evaluation

    assert evaluation._fold_mean_matches(1.0, [(1, 1e308), (1, 1e308)], rows=1) is False


@pytest.mark.parametrize(
    "change",
    [
        "rank",
        "sign_accuracy",
        "mean_target",
        "pooled_mse",
        "control_model",
        "zero_skill",
        "training_skill",
        "negative_baseline",
        "zero_baseline_skill",
        "fold_loss",
        "missing_control",
    ],
)
def test_price_continuous_report_rejects_inconsistent_layer_evidence(
    change, _synthetic_evaluation_report
):
    from copy import deepcopy
    from simple_ai_trading import price_discovery_evaluation as evaluation
    from simple_ai_trading.json_contract import canonical_json_sha256

    report = deepcopy(_synthetic_evaluation_report)
    layer = next(
        value
        for value in report["layer_reports"]
        if value["head"] == "continuous_return_bps"
    )
    metrics = layer["metrics"]
    control = layer["controls"]["mean_squared_error"]
    if change == "rank":
        metrics["Spearman"] = 1.1
    elif change == "sign_accuracy":
        metrics["sign_accuracy"] = True
    elif change == "mean_target":
        metrics["mean_target_bps"] = "0.0"
    elif change == "pooled_mse":
        metrics["mean_squared_error"] = -0.1
    elif change == "control_model":
        control["model"] += 0.1
    elif change == "zero_skill":
        control["skill_vs_zero"] += 0.1
    elif change == "training_skill":
        control["skill_vs_fold_training_mean"] += 0.1
    elif change == "negative_baseline":
        control["zero_return"] = -1.0
    elif change == "zero_baseline_skill":
        control["zero_return"] = 0.0
        control["skill_vs_zero"] = 0.0
    elif change == "fold_loss":
        layer["folds"][0]["losses"]["mean_squared_error"] += 0.1
    else:
        control.pop("fold_training_mean")
    report.pop("report_sha256")
    report["report_sha256"] = canonical_json_sha256(report)
    with pytest.raises(ValueError):
        evaluation.validate_price_discovery_evaluation(report)


def test_price_continuous_report_allows_undefined_skill_for_zero_baseline():
    from simple_ai_trading import price_discovery_evaluation as evaluation

    losses = {"mean_squared_error": 0.0, "mean_absolute_error": 0.0}
    controls = {
        name: {
            "model": 0.0,
            "zero_return": 0.0,
            "skill_vs_zero": None,
            "fold_training_mean": 0.0,
            "skill_vs_fold_training_mean": None,
        }
        for name in losses
    }
    metrics = {
        **losses,
        "Spearman": None,
        "sign_accuracy": 1.0,
        "mean_target_bps": 0.0,
        "mean_prediction_bps": 0.0,
    }
    folds = [{"rows": 10, "losses": losses} for _ in range(6)]
    evaluation._validate_continuous_layer_metrics(
        {"metrics": metrics, "controls": controls}, folds, 60
    )


@pytest.mark.parametrize(
    "change",
    [
        "missing_metric",
        "non_mapping",
        "draws",
        "seed",
        "days",
        "mean",
        "lower",
        "zero_days",
        "missing_mean",
    ],
)
def test_price_report_rejects_inconsistent_day_bootstrap_evidence(
    change, _synthetic_evaluation_report
):
    from copy import deepcopy
    from simple_ai_trading import price_discovery_evaluation as evaluation
    from simple_ai_trading.json_contract import canonical_json_sha256

    report = deepcopy(_synthetic_evaluation_report)
    layer = report["layer_reports"][0]
    bootstrap = layer["day_bootstrap"]
    evidence = bootstrap["MCC"]
    if change == "missing_metric":
        bootstrap.pop("MCC")
    elif change == "non_mapping":
        bootstrap["MCC"] = None
    elif change == "draws":
        evidence["draws"] = 10000.0
    elif change == "seed":
        evidence["seed"] += 1
    elif change == "days":
        evidence["finite_days"] = layer["utc_days"] + 1
    elif change == "mean":
        evidence["day_mean"] = None
    elif change == "lower":
        evidence["lower_95"] = None
    elif change == "zero_days":
        evidence["finite_days"] = 0
    else:
        evidence.pop("day_mean")
    report.pop("report_sha256")
    report["report_sha256"] = canonical_json_sha256(report)
    with pytest.raises(ValueError):
        evaluation.validate_price_discovery_evaluation(report)


def test_price_report_checks_discrete_permutation_draw_grid(
    _synthetic_evaluation_report,
):
    from copy import deepcopy
    from simple_ai_trading import price_discovery_evaluation as evaluation
    from simple_ai_trading.json_contract import canonical_json_sha256

    report = deepcopy(_synthetic_evaluation_report)
    comparisons = report["feature_comparisons"]
    comparisons[0]["one_sided_p_value"] = 0.00010001
    q_values = evaluation.benjamini_hochberg_q_values(
        [value["one_sided_p_value"] for value in comparisons]
    )
    for value, q in zip(comparisons, q_values, strict=True):
        value["q_value"] = float(q)
        value["passed"] = bool(value["relative_improvement"] >= 0.001 and q <= 0.05)
    report.pop("report_sha256")
    report["report_sha256"] = canonical_json_sha256(report)
    with pytest.raises(ValueError, match="comparison evidence"):
        evaluation.validate_price_discovery_evaluation(report)


def test_price_layer_reports_expand_frozen_baseline_without_fold_row_copies(
    monkeypatch,
):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    groups = {
        head: tuple(
            _block(
                symbol="BTCUSDT",
                horizon=30,
                layer="spot_perpetual",
                head=head,
                fold=fold,
                paired_improves=True,
            )
            for fold in range(1, 7)
        )
        for head in PRICE_DISCOVERY_HEADS
    }

    def unexpected(*args, **kwargs):
        pytest.fail("baseline expansion allocated separate full fold vectors")

    monkeypatch.setattr(np, "full", unexpected)
    binary, _ = evaluation._binary_layer_report(
        groups["binary_direction"], bootstrap_draws=100, balanced_seed=31, mcc_seed=32
    )
    continuous, _ = evaluation._continuous_layer_report(
        groups["continuous_return_bps"], bootstrap_draws=100, spearman_seed=33
    )
    assert binary["rows"] == continuous["rows"] == 240
    assert binary["stress_rows"] == 240


def test_price_day_bootstrap_bounds_sample_entries_and_preserves_exact_draw_stream(
    monkeypatch,
):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    values = np.linspace(-0.2, 0.8, 5_003)
    draws = 1_003
    seed = 17
    generator = np.random.default_rng(seed)
    samples = generator.integers(0, len(values), size=(draws, len(values)))
    expected = float(
        np.quantile(np.mean(values[samples], axis=1), 0.025, method="linear")
    )
    del samples
    original = np.random.default_rng
    sizes = []

    class Recording:
        def __init__(self, seed):
            self.generator = original(seed)

        def integers(self, low, high, *, size):
            sizes.append(size)
            return self.generator.integers(low, high, size=size)

    monkeypatch.setattr(evaluation.np.random, "default_rng", Recording)
    result = day_block_bootstrap_lower(values, draws=draws, seed=seed)
    assert result["lower_95"] == expected
    assert sum(size[0] for size in sizes) == draws
    assert all(size[0] * size[1] <= 1_048_576 for size in sizes)


@pytest.mark.parametrize("tied", [False, True])
def test_price_binary_rank_metrics_share_exact_stable_score_order(monkeypatch, tied):
    from simple_ai_trading import price_discovery_evaluation as evaluation

    rng = np.random.default_rng(502)
    truth = rng.integers(0, 2, 2_000).astype(np.float64)
    scores = rng.random(2_000)
    if tied:
        scores = np.round(scores, 2)
    expected_roc = evaluation._roc_auc(truth, scores)
    expected_ap = evaluation._average_precision(truth, scores)
    original = np.argsort
    calls = []

    def recording(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "argsort", recording)
    result = evaluation.binary_predictive_metrics(truth, scores)
    assert result["ROC_AUC"] == expected_roc
    assert result["precision_recall_AUC"] == expected_ap
    assert calls == [1]


def test_price_binary_rank_metrics_preserve_undefined_class_populations():
    scores = np.asarray([0.2, 0.8, 0.8])
    negative = binary_predictive_metrics(np.zeros(3), scores)
    positive = binary_predictive_metrics(np.ones(3), scores)
    assert negative["ROC_AUC"] is positive["ROC_AUC"] is None
    assert negative["precision_recall_AUC"] is None
    assert positive["precision_recall_AUC"] == 1.0


def test_price_fold_baseline_fills_one_exact_allocated_vector(monkeypatch):
    from types import SimpleNamespace
    from simple_ai_trading import price_discovery_evaluation as evaluation

    blocks = tuple(
        SimpleNamespace(training_mean_target_bps=value, test_rows=count)
        for value, count in [(-0.0, 2), (1.25, 3), (-2.0, 1)]
    )
    expected = np.repeat([-0.0, 1.25, -2.0], [2, 3, 1])

    def unexpected(*args, **kwargs):
        pytest.fail("baseline population used per-element repeat")

    monkeypatch.setattr(np, "repeat", unexpected)
    actual = evaluation._fold_baseline_vector(
        blocks, value_name="training_mean_target_bps", count_name="test_rows"
    )
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def test_round72_corpus_certificate_validation_has_one_source_contract():
    from simple_ai_trading import price_discovery_evaluation as evaluation
    from simple_ai_trading import spot_perpetual_corpus as corpus

    assert (
        evaluation._validated_corpus_certificate
        is corpus.validate_frozen_round72_certificate
    )
    certificate = _certificate()
    admitted, identity = corpus.validate_frozen_round72_certificate(
        certificate, inventory_sha256=certificate["inventory_sha256"]
    )
    assert admitted == certificate and admitted is not certificate
    assert (
        identity
        == hashlib.sha256(
            json.dumps(
                certificate, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
    )


def test_round72_certificate_matches_frozen_source_period():
    from simple_ai_trading import price_discovery_evaluation as evaluation
    from simple_ai_trading.spot_perpetual_corpus import load_frozen_round72_contract

    contract = load_frozen_round72_contract(
        ROOT
        / "docs/model-research/action-value/round-072-spot-perpetual-price-discovery-design.json",
        ROOT
        / "docs/model-research/action-value/round-072-spot-perpetual-inventory.json",
    )
    certificate = _certificate()
    assert certificate["first_period"] == contract.days[0].period
    assert certificate["last_period"] == contract.days[-1].period == "2026-06-22"
    admitted, _ = evaluation._validated_corpus_certificate(
        certificate, inventory_sha256=contract.inventory_sha256
    )
    assert admitted == certificate
