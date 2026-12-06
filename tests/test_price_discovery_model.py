from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
import json
from pathlib import Path

import numpy as np
import pytest

from simple_ai_trading.lightgbm_backend import lightgbm_backend_parameters
from simple_ai_trading.price_discovery_dataset import PriceDiscoverySymbolDataset
from simple_ai_trading.price_discovery_model import (
    ROUND72_SEED,
    _fit_fold_prediction,
    binary_log_loss,
    build_price_discovery_roles,
    fit_binary_temperature,
    fit_continuous_slope,
    load_price_discovery_folds,
)
from simple_ai_trading.price_discovery_spec import (
    HORIZONS_SECONDS,
    layer_feature_names,
)


ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = ROOT / "docs/model-research/action-value/round-072-price-discovery-implementation.json"


def _month_ordinal(year: int, month: int) -> int:
    return year * 12 + month - 1


def _synthetic_dataset(rows_per_month: int = 64) -> PriceDiscoverySymbolDataset:
    from simple_ai_trading.price_discovery_dataset import _dataset_sha256

    rng = np.random.default_rng(20260722)
    anchors: list[np.ndarray] = []
    months: list[np.ndarray] = []
    year, month = 2020, 10
    for _ in range(66):
        start = int(datetime(year, month, 2, 0, 30, 29, tzinfo=UTC).timestamp() * 1_000)
        anchors.append(start + np.arange(rows_per_month, dtype=np.int64) * 30_000)
        months.append(
            np.full(rows_per_month, _month_ordinal(year, month), dtype=np.int32)
        )
        month += 1
        if month == 13:
            year += 1
            month = 1
    anchor = np.concatenate(anchors)
    month_values = np.concatenate(months)
    rows = len(anchor)
    names = layer_feature_names("cross_asset")
    features = rng.normal(size=(rows, len(names))).astype(np.float32)
    signal = rng.normal(size=rows)
    features[:, 0] = signal.astype(np.float32)
    primary = np.column_stack(
        [
            (0.8 + index * 0.2) * signal + rng.normal(scale=0.35, size=rows)
            for index in range(len(HORIZONS_SECONDS))
        ]
    ).astype(np.float64)
    stress = (primary + rng.normal(scale=0.20, size=primary.shape)).astype(np.float64)
    valid = np.ones(primary.shape, dtype=bool)
    provisional = PriceDiscoverySymbolDataset(
        symbol="BTCUSDT",
        feature_names=names,
        anchor_second_ms=anchor,
        available_time_ms=anchor + 1_000,
        month_ordinal=month_values,
        utc_day=(anchor // 86_400_000).astype(np.int32),
        features=features,
        primary_target_bps=primary,
        primary_valid=valid,
        stress_target_bps=stress,
        stress_valid=valid.copy(),
        source_day_count=66,
        candidate_anchors=rows,
        age_eligible_anchors=rows,
        finite_feature_anchors=rows,
        dataset_sha256="",
    )
    dataset = replace(provisional, dataset_sha256=_dataset_sha256(provisional))
    dataset.validate()
    return dataset


def test_round72_folds_and_purged_roles_match_the_frozen_calendar() -> None:
    implementation, folds = load_price_discovery_folds(IMPLEMENTATION)
    dataset = _synthetic_dataset()
    roles = build_price_discovery_roles(dataset, folds[0], horizon_seconds=300)

    assert implementation["implementation_sha256"] == (
        "d8679606e75ec7fa2bf00032b34489218085f7c7f5159419e192f3ee351dfad9"
    )
    assert len(folds) == 6
    assert folds[0].training_end_month == _month_ordinal(2022, 9)
    assert folds[-1].test_end_month == _month_ordinal(2026, 3)
    assert len(roles.training) == 24 * 64
    assert len(roles.tuning) == 6 * 64
    assert len(roles.test) == 6 * 64
    assert roles.training[-1] < roles.tuning[0] < roles.test[0]


def test_round72_calibrators_are_bounded_and_only_retain_improvement() -> None:
    labels = np.asarray([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    overconfident = np.asarray([0.01, 0.02, 0.80, 0.20, 0.98, 0.99])
    temperature, retained, before, after = fit_binary_temperature(
        overconfident, labels
    )
    assert retained is True
    assert 1.0 < temperature <= 4.0
    assert after < before
    assert binary_log_loss(labels, overconfident) == pytest.approx(before)

    unchanged = np.full(labels.shape, 0.5)
    assert fit_binary_temperature(unchanged, labels) == pytest.approx(
        (1.0, False, np.log(2.0), np.log(2.0))
    )

    raw = np.asarray([-4.0, -2.0, 2.0, 4.0])
    slope, slope_retained, raw_mse, calibrated_mse = fit_continuous_slope(
        raw, raw * 0.1
    )
    assert slope_retained is True
    assert slope == pytest.approx(0.1)
    assert calibrated_mse < raw_mse


def test_round72_real_lightgbm_fold_serializes_and_reloads_identically() -> None:
    dataset = _synthetic_dataset()
    _implementation, folds = load_price_discovery_folds(IMPLEMENTATION)
    parameters = json.loads(IMPLEMENTATION.read_text(encoding="utf-8"))[
        "model_contract"
    ]["parameters"]
    backend, kind, device = lightgbm_backend_parameters(
        "cpu", ROUND72_SEED, reproducible=True
    )

    for head in ("binary_direction", "continuous_return_bps"):
        prediction = _fit_fold_prediction(
            dataset,
            folds[0],
            horizon_seconds=30,
            feature_layer="perpetual_only",
            head=head,
            backend_requested="cpu",
            backend_parameters=backend,
            backend_kind=kind,
            backend_device=device,
            model_parameters=parameters,
        )

        prediction.validate()
        assert prediction.test_rows == 6 * 64
        assert prediction.stress_test_rows == 6 * 64
        assert prediction.model_bytes > 0
        assert prediction.reload_max_absolute_prediction_difference <= 1e-12
        assert prediction.profitability_claim is False
        assert prediction.trading_authority is False


@pytest.mark.parametrize(
    "target,probability",
    [
        (np.array(["1", "0"]), np.array([0.8, 0.2])),
        (np.array([2, 0]), np.array([0.8, 0.2])),
        (np.ma.array([1, 0], mask=[True, False]), np.array([0.8, 0.2])),
        (np.array([1, 0]), np.array(["0.8", "0.2"])),
        (np.array([1, 0]), np.array([True, False])),
        (np.array([1, 0]), np.array([np.inf, 0.2])),
        (np.array([1, 0]), np.array([np.nan, 0.2])),
        (np.array([1, 0]), np.array([1.1, 0.2])),
        (np.array([1, 0]), np.array([-0.1, 0.2])),
        (np.array([1, 0]), np.array([[0.8], [0.2]])),
        (np.array([1, 0]), np.array([0.8])),
        (np.array([]), np.array([])),
    ],
)
def test_price_discovery_binary_forecasts_require_native_aligned_population(
    target, probability
):
    from simple_ai_trading.price_discovery_evaluation import (
        binary_loss_rows,
        binary_predictive_metrics,
    )

    for fn in (binary_log_loss, binary_loss_rows, binary_predictive_metrics):
        with pytest.raises(ValueError, match="binary.*inputs"):
            fn(target, probability)
    with pytest.raises(ValueError, match="binary log-loss inputs"):
        fit_binary_temperature(probability, target)


def test_price_discovery_binary_forecast_admission_is_shared_and_once(monkeypatch):
    from simple_ai_trading import price_discovery_evaluation as evaluation
    from simple_ai_trading import price_discovery_model as model

    labels = np.array([True, False, True, False, True, False])
    probabilities = np.array([1.0, 0.0, 0.8, 0.4, 0.65, 0.55])
    original = model._admit_binary_forecasts
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    expected = fit_binary_temperature(probabilities, labels.astype(np.float64))
    monkeypatch.setattr(model, "_admit_binary_forecasts", counted)
    assert fit_binary_temperature(probabilities, labels) == expected
    assert calls == [1]
    calls.clear()
    monkeypatch.setattr(evaluation, "_admit_binary_forecasts", counted)
    metrics = evaluation.binary_predictive_metrics(labels, probabilities)
    assert calls == [1]
    assert metrics["log_loss"] == binary_log_loss(
        labels.astype(np.float64), probabilities
    )


@pytest.mark.parametrize(
    "target,prediction",
    [
        (np.array(["1", "0"]), np.array([0.8, 0.2])),
        (np.array([True, False]), np.array([0.8, 0.2])),
        (np.ma.array([1, 0], mask=[True, False]), np.array([0.8, 0.2])),
        (np.array([1, 0]), np.array(["0.8", "0.2"])),
        (np.array([1, 0]), np.array([True, False])),
        (np.array([1, 0]), np.array([np.inf, 0.2])),
        (np.array([1, 0]), np.array([np.nan, 0.2])),
        (np.array([1, 0]), np.array([2**60 + 1, 0], dtype=np.int64)),
        (np.array([1, 0]), np.array([[0.8], [0.2]])),
        (np.array([1, 0]), np.array([0.8])),
        (np.array([]), np.array([])),
    ],
)
def test_price_discovery_continuous_forecasts_require_native_aligned_population(
    target, prediction
):
    from simple_ai_trading.price_discovery_evaluation import (
        continuous_loss_rows,
        continuous_predictive_metrics,
        spearman_rank_correlation,
    )

    for fn in (
        continuous_loss_rows,
        continuous_predictive_metrics,
        spearman_rank_correlation,
    ):
        with pytest.raises(ValueError, match="inputs"):
            fn(target, prediction)
    with pytest.raises(ValueError, match="continuous calibration inputs"):
        fit_continuous_slope(prediction, target)


def test_price_discovery_continuous_losses_and_calibration_reject_nonfinite_arithmetic():
    from simple_ai_trading.price_discovery_evaluation import (
        continuous_loss_rows,
        continuous_predictive_metrics,
    )

    huge = np.array([1e308, -1e308])
    zero = np.zeros(2)
    for fn in (continuous_loss_rows, continuous_predictive_metrics):
        with pytest.raises(ValueError, match="arithmetic is non-finite"):
            fn(huge, zero)
    with pytest.raises(ValueError, match="arithmetic is non-finite"):
        fit_continuous_slope(huge, huge)
    with pytest.raises(ValueError, match="metrics are non-finite"):
        continuous_predictive_metrics(
            np.array([1e308, 1e308]), np.array([1e308, 1e308])
        )


def test_price_discovery_continuous_metric_admission_is_shared_and_once(monkeypatch):
    from simple_ai_trading import price_discovery_evaluation as evaluation
    from simple_ai_trading import price_discovery_model as model

    target = np.array([1.0, 1.0, -1.0, 2.0])
    prediction = np.array([0.5, 0.5, -0.2, 1.0])
    original = model._admit_continuous_forecasts
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluation, "_admit_continuous_forecasts", counted)
    metrics = evaluation.continuous_predictive_metrics(target, prediction)
    assert calls == [1]
    assert metrics["Spearman"] == evaluation.spearman_rank_correlation(
        target, prediction
    )
    assert (
        len(
            evaluation.continuous_loss_rows(target[:1], prediction[:1])[
                "mean_squared_error"
            ]
        )
        == 1
    )
    with pytest.raises(ValueError, match="Spearman inputs"):
        evaluation.continuous_predictive_metrics(target[:1], prediction[:1])
    assert np.isnan(evaluation.spearman_rank_correlation(np.ones(3), np.arange(3)))


@pytest.mark.parametrize(
    "field, mutate",
    [
        ("anchor_second_ms", lambda x: x.astype(np.float64)),
        ("available_time_ms", lambda x: x.astype(np.float64)),
        ("month_ordinal", lambda x: x.astype(np.int64)),
        ("utc_day", lambda x: x.astype(np.int64)),
        ("features", lambda x: np.ma.array(x, mask=False)),
        ("primary_target_bps", lambda x: x.astype(np.float32)),
        ("primary_valid", lambda x: x.astype(np.uint8)),
        ("stress_valid", lambda x: np.ma.array(x, mask=False)),
        ("source_day_count", lambda x: True),
        ("candidate_anchors", lambda x: float(x)),
    ],
)
def test_price_discovery_dataset_native_metadata_precedes_fingerprint(field, mutate):
    from simple_ai_trading.price_discovery_dataset import _dataset_sha256

    original = _synthetic_dataset(rows_per_month=2)
    invalid = replace(original, **{field: mutate(getattr(original, field))})
    invalid = replace(invalid, dataset_sha256=_dataset_sha256(invalid))
    with pytest.raises(ValueError, match="native metadata"):
        invalid.validate()


@pytest.mark.parametrize(
    "case, message",
    [
        ("shape", "shape or population"),
        ("anchor", "clock contract"),
        ("availability", "clock contract"),
        ("day", "clock contract"),
        ("month", "development calendar"),
        ("day_count", "development calendar"),
        ("terminal", "development calendar"),
        ("empty_labels", "dataset is invalid"),
    ],
)
def test_price_discovery_dataset_rejects_rehashed_inconsistent_population(
    case, message
):
    from simple_ai_trading.price_discovery_dataset import _dataset_sha256

    original = _synthetic_dataset(rows_per_month=2)
    if case == "shape":
        invalid = replace(original, features=original.features[:1])
    elif case == "anchor":
        invalid = replace(
            original,
            anchor_second_ms=original.anchor_second_ms + 1,
            available_time_ms=original.available_time_ms + 1,
        )
    elif case == "availability":
        invalid = replace(original, available_time_ms=original.available_time_ms + 1)
    elif case == "day":
        invalid = replace(original, utc_day=original.utc_day + 1)
    elif case == "month":
        invalid = replace(original, month_ordinal=original.month_ordinal + 1)
    elif case == "day_count":
        invalid = replace(original, source_day_count=1)
    elif case == "terminal":
        start = int(datetime(2026, 4, 2, 0, 30, 29, tzinfo=UTC).timestamp() * 1000)
        anchors = start + np.arange(original.rows, dtype=np.int64) * 30_000
        invalid = replace(
            original,
            anchor_second_ms=anchors,
            available_time_ms=anchors + 1000,
            utc_day=(anchors // 86_400_000).astype(np.int32),
            month_ordinal=np.full(original.rows, 2026 * 12 + 3, dtype=np.int32),
        )
    else:
        primary = original.primary_target_bps.copy()
        stress = original.stress_target_bps.copy()
        pv = original.primary_valid.copy()
        sv = original.stress_valid.copy()
        primary[0] = stress[0] = np.nan
        pv[0] = sv[0] = False
        invalid = replace(
            original,
            primary_target_bps=primary,
            stress_target_bps=stress,
            primary_valid=pv,
            stress_valid=sv,
        )
    invalid = replace(invalid, dataset_sha256=_dataset_sha256(invalid))
    with pytest.raises(ValueError, match=message):
        invalid.validate()


def _synthetic_price_discovery_bundle():
    from simple_ai_trading.price_discovery_dataset import (
        PRICE_DISCOVERY_DATASET_SCHEMA,
        PriceDiscoveryDatasetBundle,
        _dataset_sha256,
        _bundle_sha256,
    )
    from simple_ai_trading.price_discovery_spec import validate_layer_prefixes
    from simple_ai_trading.spot_perpetual_flow import FLOW_SYMBOLS

    original = _synthetic_dataset(rows_per_month=2)
    datasets = tuple(replace(original, symbol=symbol) for symbol in FLOW_SYMBOLS)
    datasets = tuple(replace(x, dataset_sha256=_dataset_sha256(x)) for x in datasets)
    result = PriceDiscoveryDatasetBundle(
        schema_version=PRICE_DISCOVERY_DATASET_SCHEMA,
        implementation_sha256="a" * 64,
        inventory_sha256="b" * 64,
        feature_names=original.feature_names,
        layer_widths=validate_layer_prefixes(original.feature_names),
        development_months=("2020-10", "2026-03"),
        terminal_holdout_months_excluded=("2026-04", "2026-05", "2026-06"),
        symbols=datasets,
        total_feature_bytes=sum(x.features.nbytes for x in datasets),
        bundle_sha256="",
    )
    return replace(result, bundle_sha256=_bundle_sha256(result))


@pytest.mark.parametrize(
    "change",
    [
        {"profitability_claim": 0},
        {"execution_or_fill_claim": ""},
        {"trading_authority": None},
        {"implementation_sha256": "A" * 64},
        {"inventory_sha256": True},
        {"symbols": []},
        {"layer_widths": [100, 200, 336]},
    ],
)
def test_price_discovery_bundle_rejects_coercive_native_contract(change):
    from simple_ai_trading.price_discovery_dataset import _bundle_sha256

    original = _synthetic_price_discovery_bundle()
    original.validate()
    invalid = replace(original, **change)
    if "symbols" not in change:
        invalid = replace(invalid, bundle_sha256=_bundle_sha256(invalid))
    with pytest.raises(ValueError, match="bundle contract"):
        invalid.validate()


def test_price_discovery_bundle_distinguishes_memory_and_identity_mismatch():
    from simple_ai_trading.price_discovery_dataset import _bundle_sha256

    original = _synthetic_price_discovery_bundle()
    invalid = replace(original, total_feature_bytes=original.total_feature_bytes + 1)
    invalid = replace(invalid, bundle_sha256=_bundle_sha256(invalid))
    with pytest.raises(ValueError, match="feature memory"):
        invalid.validate()
    with pytest.raises(ValueError, match="fingerprint differs"):
        replace(original, bundle_sha256="f" * 64).validate()


@pytest.mark.parametrize(
    "field, value",
    [
        ("fold", True),
        ("fold", 1.0),
        ("training_start_month", 2020.5),
        ("tuning_start_month", "24273"),
        ("test_end_month", 10),
    ],
)
def test_price_discovery_fold_requires_native_registered_calendar(field, value):
    _, folds = load_price_discovery_folds(IMPLEMENTATION)
    with pytest.raises(ValueError, match="rolling fold"):
        replace(folds[0], **{field: value}).validate()


@pytest.mark.parametrize("value", [True, 30.0, "30", 31])
def test_price_discovery_roles_validate_horizon_before_dataset(value, monkeypatch):
    _, folds = load_price_discovery_folds(IMPLEMENTATION)
    monkeypatch.setattr(
        PriceDiscoverySymbolDataset,
        "validate",
        lambda *a: pytest.fail("invalid request reached dataset fingerprint"),
    )
    with pytest.raises(ValueError, match="horizon"):
        build_price_discovery_roles(None, folds[0], horizon_seconds=value)


def test_price_discovery_roles_reject_invalid_record_types():
    _, folds = load_price_discovery_folds(IMPLEMENTATION)
    with pytest.raises(ValueError, match="registered PriceDiscoveryFold"):
        build_price_discovery_roles(None, {}, horizon_seconds=30)
    with pytest.raises(ValueError, match="registered symbol dataset"):
        build_price_discovery_roles(None, folds[0], horizon_seconds=30)


def test_price_discovery_role_indexes_are_native_immutable_and_stress_separated():
    from simple_ai_trading.price_discovery_model import PriceDiscoveryRoleIndices

    def readonly(values):
        result = np.array(values, dtype=np.int64)
        result.setflags(write=False)
        return result

    roles = PriceDiscoveryRoleIndices(
        readonly([0]), readonly([1]), readonly([2]), readonly([3])
    )
    roles.validate(4)
    for invalid in (
        replace(roles, training=[0]),
        replace(roles, training=np.array([0], dtype=np.int64)),
        replace(roles, training=np.ma.array([0], dtype=np.int64, mask=False)),
        replace(roles, stress_test=readonly([1])),
        replace(roles, test=readonly([4])),
    ):
        with pytest.raises(ValueError):
            invalid.validate(4)
    with pytest.raises(ValueError, match="role indexes"):
        roles.validate(4.0)


@pytest.mark.parametrize(
    "field, value",
    [
        ("fold", True),
        ("training_month_count", 24.0),
        ("training_months", ["2020-10", "2022-9"]),
    ],
)
def test_price_discovery_fold_loader_rejects_coercive_implementation_fields(
    field, value, monkeypatch
):
    from simple_ai_trading import price_discovery_model as model

    implementation, _ = load_price_discovery_folds(IMPLEMENTATION)
    implementation["split_contract"]["folds"][0][field] = value
    monkeypatch.setattr(model, "load_round72_implementation", lambda *a: implementation)
    with pytest.raises(ValueError):
        load_price_discovery_folds(IMPLEMENTATION)


@pytest.mark.parametrize(
    "change",
    [
        {"feature_layers": "perpetual_only"},
        {"feature_layers": [True]},
        {"feature_layers": ("cross_asset", "spot_perpetual")},
        {"feature_layers": ("spot_perpetual", "perpetual_only")},
        {"compute_backend": True},
        {"compute_backend": "unregistered"},
        {"progress": True},
    ],
)
def test_price_discovery_run_admits_controls_before_dataset_hash_or_file(
    change, monkeypatch
):
    from simple_ai_trading import price_discovery_model as model
    from simple_ai_trading.price_discovery_dataset import PriceDiscoveryDatasetBundle

    bundle = _synthetic_price_discovery_bundle()
    monkeypatch.setattr(
        PriceDiscoveryDatasetBundle,
        "validate",
        lambda *a: pytest.fail("invalid request reached bundle hash"),
    )
    monkeypatch.setattr(
        model,
        "load_price_discovery_folds",
        lambda *a: pytest.fail("invalid request reached implementation read"),
    )
    with pytest.raises(ValueError):
        model.run_price_discovery_models(bundle, implementation_path="unused", **change)


@pytest.mark.parametrize(
    "change",
    [
        {"feature_layer": True},
        {"feature_layer": "unknown"},
        {"head": "unknown"},
        {"backend_requested": False},
        {"backend_kind": "unknown"},
        {"backend_device": ""},
        {"backend_parameters": {"device_type": "cuda"}},
        {
            "backend_kind": "opencl",
            "backend_parameters": {"device_type": "gpu", "gpu_use_dp": False},
        },
        {"model_parameters": None},
        {"model_parameters": {"learning_rate": object()}},
    ],
)
def test_price_discovery_fit_admits_frozen_parameters_before_role_work(
    change, monkeypatch
):
    from simple_ai_trading import price_discovery_model as model

    implementation, folds = load_price_discovery_folds(IMPLEMENTATION)
    options = {
        "horizon_seconds": 30,
        "feature_layer": "perpetual_only",
        "head": "binary_direction",
        "backend_requested": "cpu",
        "backend_parameters": {"device_type": "cpu"},
        "backend_kind": "cpu",
        "backend_device": "cpu",
        "model_parameters": implementation["model_contract"]["parameters"],
    }
    monkeypatch.setattr(
        model,
        "build_price_discovery_roles",
        lambda *a, **k: pytest.fail("invalid model reached role work"),
    )
    with pytest.raises(ValueError):
        _fit_fold_prediction(None, folds[0], **(options | change))


def test_price_discovery_fit_rejects_retyped_or_modified_frozen_parameter():
    from simple_ai_trading import price_discovery_model as model

    implementation, _ = load_price_discovery_folds(IMPLEMENTATION)
    parameters = implementation["model_contract"]["parameters"]
    assert model._admit_frozen_model_parameters(parameters) == parameters
    for change in ({"num_leaves": 15.0}, {"learning_rate": "0.03"}, {"seed": 1}):
        with pytest.raises(ValueError, match="differ from the freeze"):
            model._admit_frozen_model_parameters(parameters | change)


def test_price_discovery_run_requires_exact_bundle_and_implementation_identity(
    monkeypatch,
):
    from simple_ai_trading import price_discovery_model as model
    from simple_ai_trading.price_discovery_dataset import PriceDiscoveryDatasetBundle

    with pytest.raises(ValueError, match="registered dataset bundle"):
        model.run_price_discovery_models(None, implementation_path=IMPLEMENTATION)
    bundle = _synthetic_price_discovery_bundle()
    monkeypatch.setattr(
        PriceDiscoveryDatasetBundle,
        "validate",
        lambda *a: pytest.fail("mismatched implementation reached bundle hash"),
    )
    with pytest.raises(ValueError, match="identities differ"):
        model.run_price_discovery_models(bundle, implementation_path=IMPLEMENTATION)


def test_price_prediction_array_digest_reuses_exact_raw_sized_stream(monkeypatch):
    import hashlib
    from simple_ai_trading import price_discovery_model as model
    from simple_ai_trading.array_contract import _write_sized_little_endian_array

    bits = np.asarray(
        [
            0x7FF8000000000001,
            0x8000000000000000,
            0x3FF0000000000000,
            0x7FF8000000000020,
        ],
        dtype=np.uint64,
    )
    native = bits.view(np.float64)
    arrays = (
        native,
        native[::-2],
        native.astype(">f8"),
        np.asarray(-0.0),
        np.asarray([], dtype=np.int64),
    )
    calls = []

    def recording(digest, value, *, normalize_nan):
        calls.append(normalize_nan)
        return _write_sized_little_endian_array(
            digest, value, normalize_nan=normalize_nan
        )

    monkeypatch.setattr(
        model, "_write_sized_little_endian_array", recording, raising=False
    )
    for array in arrays:
        target = array.dtype.newbyteorder("<")
        canonical = np.ascontiguousarray(array.astype(target, copy=False))
        expected = hashlib.sha256(
            target.str.encode("ascii")
            + int(canonical.size).to_bytes(8, "little")
            + canonical.tobytes()
        )
        actual = hashlib.sha256()
        model._array_digest(actual, array)
        assert actual.hexdigest() == expected.hexdigest()
    assert calls == [False] * len(arrays)
