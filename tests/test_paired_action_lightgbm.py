from __future__ import annotations

import json
from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest

from simple_ai_trading.cross_asset_cost_data import MINUTE_MS, SYMBOLS
from simple_ai_trading.json_contract import canonical_json_sha256
from simple_ai_trading.paired_action_lightgbm import (
    ACTION_NAMES,
    CENTERED_SIGNED_FEATURES,
    SEMIVOLATILITY_FEATURES,
    SIGNED_FEATURES,
    OuterFold,
    PairedActionPanel,
    PairedActionModel,
    PAIRED_ACTION_MODEL_SCHEMA_VERSION,
    _validate_model,
    PairedActionSpec,
    _row_mask,
    action_conditioned_feature_names,
    apply_paired_action_calibration,
    apply_isotonic_calibration,
    apply_quantile_calibration,
    build_monthly_outer_folds,
    build_paired_action_panel,
    embargoed_interval_mask,
    fit_paired_action_calibration,
    load_paired_action_calibration,
    load_paired_action_model,
    paired_action_decisions,
    predict_paired_action_model,
    save_paired_action_calibration,
    save_paired_action_model,
    train_paired_action_model,
)


HOUR_MS = 60 * MINUTE_MS
GATE_FEATURES = (
    "target_same_minute_of_week_liquidity_ratio",
    "target_quote_volume_vs_1440m_mean",
    "target_realized_volatility_60m_bps",
    "target_realized_volatility_1440m_bps",
    "invariant_signal",
)


def _source_feature_names() -> tuple[str, ...]:
    names = [*SIGNED_FEATURES, *CENTERED_SIGNED_FEATURES]
    names.extend(name for pair in SEMIVOLATILITY_FEATURES.values() for name in pair)
    names.extend(GATE_FEATURES)
    return tuple(dict.fromkeys(names))


def _source_panel(timestamps: int = 1_100) -> PairedActionPanel:
    rng = np.random.default_rng(56)
    names = _source_feature_names()
    positions = {name: index for index, name in enumerate(names)}
    values = rng.normal(size=(timestamps, len(SYMBOLS), len(names))).astype(np.float32)
    values[..., positions["target_close_location"]] = 0.75
    values[..., positions["target_same_minute_of_week_liquidity_ratio"]] = 1.0
    values[..., positions["target_quote_volume_vs_1440m_mean"]] = 1.0
    values[..., positions["target_realized_volatility_60m_bps"]] = 5.0
    values[..., positions["target_realized_volatility_1440m_bps"]] = 6.0
    for horizon, (downside, upside) in SEMIVOLATILITY_FEATURES.items():
        values[..., positions[downside]] = 4.0 + horizon / 1_000.0
        values[..., positions[upside]] = 7.0 + horizon / 1_000.0
    timestamps_ms = np.arange(timestamps, dtype=np.int64) * 2 * HOUR_MS
    stop = np.full((timestamps, len(SYMBOLS)), 100.0, dtype=np.float32)
    signal = values[..., positions["target_return_60m_bps"]].astype(np.float64)
    noise = rng.normal(scale=0.5, size=signal.shape)
    long_target = 15.0 * signal + noise
    short_target = -15.0 * signal + noise
    exits = np.broadcast_to(
        timestamps_ms[:, None] + 61 * MINUTE_MS,
        stop.shape,
    ).copy()
    return build_paired_action_panel(
        features=values,
        feature_names=names,
        timestamps_ms=timestamps_ms,
        stop_bps=stop,
        long_target_bps=long_target,
        short_target_bps=short_target,
        long_exit_time_ms=exits,
        short_exit_time_ms=exits,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_leaves", 31.5),
        ("bagging_freq", True),
        ("max_depth", np.int64(6)),
        ("min_data_in_leaf", "256"),
        ("lambda_l1", False),
        ("lambda_l2", "1.0"),
        ("lambda_l2", 10**400),
        ("feature_fraction", np.float64(0.85)),
        ("factor_lower_quantile", float("nan")),
    ],
)
def test_paired_action_spec_rejects_non_native_fields(field, value) -> None:
    with pytest.raises(ValueError, match="model specification is invalid"):
        replace(PairedActionSpec(), **{field: value}).validate()


@pytest.mark.parametrize("seed", [True, 5601.5, "5601"])
def test_paired_action_training_rejects_coerced_seed(seed) -> None:
    panel = _source_panel(20)
    with pytest.raises(ValueError, match="seed"):
        train_paired_action_model(
            treatment_id="synthetic",
            view_id="raw_stress_payoff",
            objective_id="conditional_mean",
            seed=seed,
            panel=panel,
            outer_folds=(None, None),
            final_refit_mask=np.ones(panel.timestamps, dtype=bool),
            prediction_probe_mask=np.ones(panel.timestamps, dtype=bool),
            factor_values=None,
            factor_feature_names=(),
            source_dataset_sha256="a" * 64,
            payoff_dataset_sha256="b" * 64,
            design_sha256="c" * 64,
            spec=PairedActionSpec(),
            compute_backend="cpu",
        )


@pytest.mark.parametrize(
    ("field", "transform"),
    [
        ("timestamps_ms", lambda x: x.astype(np.float64) + 0.5),
        ("timestamps_ms", lambda x: x.astype(np.uint64) + 2**63),
        ("timestamps_ms", lambda x: x.astype(str)),
        ("long_exit_time_ms", lambda x: x.astype(np.float64) + 0.5),
        ("short_exit_time_ms", lambda x: x.astype(np.uint64) + 2**63),
        ("short_exit_time_ms", lambda x: np.ma.array(x, mask=True)),
        ("features", lambda x: x.astype(str)),
        ("features", lambda x: np.ma.array(x, mask=True)),
        ("long_target_bps", lambda x: x.astype(bool)),
        ("stop_bps", lambda x: x.astype(np.float64) * 1e100),
        ("feature_names", lambda x: (*x[:-1], 123)),
    ],
)
def test_paired_action_panel_rejects_non_native_inputs(field, transform) -> None:
    panel = _source_panel(20)
    kwargs = {
        "features": panel.features[:, :, 0, :-1],
        "feature_names": panel.source_feature_names,
        "timestamps_ms": panel.timestamps_ms,
        "stop_bps": panel.stop_bps[:, :, 0],
        "long_target_bps": panel.target_bps[:, :, 0],
        "short_target_bps": panel.target_bps[:, :, 1],
        "long_exit_time_ms": panel.exit_time_ms[:, :, 0],
        "short_exit_time_ms": panel.exit_time_ms[:, :, 1],
    }
    kwargs[field] = transform(kwargs[field])
    with pytest.raises(ValueError, match="paired-action"):
        build_paired_action_panel(**kwargs)


@pytest.mark.parametrize(
    "mask",
    [np.array([0, 1]), np.array(["", "x"]), np.ma.array([False, True], mask=True)],
)
def test_paired_action_row_mask_rejects_coercion(mask) -> None:
    with pytest.raises(ValueError, match="timestamp mask"):
        _row_mask(mask, 2)


def test_paired_action_transform_is_exact_and_symmetric() -> None:
    panel = _source_panel(20)
    source_names = panel.source_feature_names
    output_names = action_conditioned_feature_names(source_names)
    source_positions = {name: index for index, name in enumerate(source_names)}
    output_positions = {name: index for index, name in enumerate(output_names)}

    raw_return = "target_return_60m_bps"
    aligned_return = f"action_aligned_{raw_return}"
    original = panel.features[..., output_positions[aligned_return]]
    np.testing.assert_allclose(original[..., 0], -original[..., 1])
    np.testing.assert_allclose(
        panel.features[..., output_positions["action_aligned_target_close_location"]],
        np.broadcast_to(np.asarray((0.25, -0.25)), panel.target_bps.shape),
    )
    favorable = panel.features[
        ..., output_positions["action_favorable_semivolatility_60m_bps"]
    ]
    adverse = panel.features[
        ..., output_positions["action_adverse_semivolatility_60m_bps"]
    ]
    assert np.all(favorable[..., 0] > adverse[..., 0])
    assert np.all(favorable[..., 1] < adverse[..., 1])
    invariant_position = output_positions["invariant_signal"]
    np.testing.assert_array_equal(
        panel.features[..., 0, invariant_position],
        panel.features[..., 1, invariant_position],
    )
    np.testing.assert_allclose(
        panel.features[..., -1],
        np.broadcast_to(np.asarray((1.0, -1.0)), panel.target_bps.shape),
    )
    assert len(output_names) == len(source_names) + 1
    assert source_positions[raw_return] != source_positions["target_close_location"]


def test_monthly_folds_and_interval_masks_embargo_label_paths() -> None:
    start = np.datetime64("2022-01-01T00:00")
    end = np.datetime64("2024-07-01T00:00")
    timestamps_ms = (
        np.arange(start, end, np.timedelta64(1, "h")).astype("datetime64[ms]").astype(np.int64)
    )
    shape = (timestamps_ms.size, len(SYMBOLS), len(ACTION_NAMES))
    panel = PairedActionPanel(
        timestamps_ms=timestamps_ms,
        source_feature_names=("source",),
        feature_names=("action_sign",),
        features=np.ones((*shape, 1), dtype=np.float32),
        stop_bps=np.full(shape, 100.0, dtype=np.float32),
        target_bps=np.zeros(shape, dtype=np.float32),
        exit_time_ms=np.broadcast_to(
            timestamps_ms[:, None, None] + 61 * MINUTE_MS, shape
        ).copy(),
    )
    folds = build_monthly_outer_folds(panel)
    assert len(folds) == 12
    assert folds[0].fold_id == "2023-07"
    assert folds[-1].fold_id == "2024-06"
    assert np.count_nonzero(folds[-1].training_mask) > np.count_nonzero(
        folds[0].training_mask
    )
    calibration_validation = embargoed_interval_mask(
        panel,
        start="2024-01-01",
        end="2024-07-01",
    )
    final_timestamp = np.max(panel.timestamps_ms[calibration_validation])
    assert final_timestamp == int(np.datetime64("2024-06-30T22:00", "ms").astype(np.int64))


def _fold(
    panel: PairedActionPanel,
    fold_id: str,
    train: slice,
    early: slice,
    outer: slice,
) -> OuterFold:
    masks = []
    for selected in (train, early, outer):
        mask = np.zeros(panel.timestamps, dtype=bool)
        mask[selected] = True
        masks.append(mask)
    return OuterFold(
        fold_id=fold_id,
        training_mask=masks[0],
        early_stopping_mask=masks[1],
        outer_mask=masks[2],
        training_start_ms=int(panel.timestamps_ms[train.start or 0]),
        early_stopping_start_ms=int(panel.timestamps_ms[early.start or 0]),
        outer_start_ms=int(panel.timestamps_ms[outer.start or 0]),
        outer_end_ms=int(panel.timestamps_ms[(outer.stop or panel.timestamps) - 1] + 2 * HOUR_MS),
    )


def _synthetic_model_metadata() -> PairedActionModel:
    model = PairedActionModel(
        schema_version=PAIRED_ACTION_MODEL_SCHEMA_VERSION,
        model_family="shared_paired_action_distributional_lightgbm",
        treatment_id="synthetic",
        view_id="raw_stress_payoff",
        objective_id="conditional_mean",
        seed=5601,
        base_feature_names=("base",),
        factor_feature_names=("factor",),
        feature_names=("base", "factor"),
        source_dataset_sha256="a" * 64,
        payoff_dataset_sha256="b" * 64,
        design_sha256="c" * 64,
        spec=PairedActionSpec(),
        backend_requested="cpu",
        backend_kind="cpu",
        backend_device="cpu",
        lightgbm_version="synthetic",
        outer_fold_diagnostics=({"fold_id": "synthetic"},),
        final_iterations=10,
        final_refit_rows=100,
        final_factor_lower_bounds=(0.0,),
        final_factor_upper_bounds=(1.0,),
        final_target_mean=0.0,
        model_string="synthetic metadata only",
        reload_max_abs_prediction_error_bps=0.0,
        model_sha256="",
    )
    return _with_model_digest(model)


def _with_model_digest(model):
    payload = model.asdict()
    payload.pop("model_sha256")
    return replace(model, model_sha256=canonical_json_sha256(payload))


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", True),
        ("seed", 2**31),
        ("final_iterations", 10.0),
        ("final_refit_rows", True),
        ("final_factor_lower_bounds", (2.0,)),
        ("final_factor_upper_bounds", (False,)),
        ("final_target_mean", False),
        ("reload_max_abs_prediction_error_bps", False),
        ("trading_authority", 0),
        ("execution_claim", 0),
        ("profitability_claim", 0),
        ("leverage_applied", 0),
        ("backend_device", ""),
    ],
)
def test_paired_model_metadata_rejects_non_native_fields(field, value) -> None:
    model = _synthetic_model_metadata()
    _validate_model(model, reload=False)
    invalid = _with_model_digest(replace(model, **{field: value}))
    with pytest.raises(ValueError, match="paired-action model contract"):
        _validate_model(invalid, reload=False)


def test_paired_model_metadata_rejects_invalid_digest_and_spec() -> None:
    model = _synthetic_model_metadata()
    with pytest.raises(ValueError, match="model contract"):
        _validate_model(replace(model, model_sha256="0" * 64), reload=False)
    with pytest.raises(ValueError, match="model contract"):
        _validate_model(replace(model, spec=None), reload=False)


@pytest.mark.parametrize(
    "change",
    [
        {"spec": {}},
        {"spec": None},
        {"feature_names": "base"},
        {"final_factor_lower_bounds": 0},
        {"unknown": None},
    ],
)
def test_paired_model_loader_rejects_malformed_payloads(change, tmp_path) -> None:
    model = _synthetic_model_metadata()
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(model.asdict() | change), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact fields drifted"):
        load_paired_action_model(path)


def test_paired_model_loader_normalizes_invalid_json(tmp_path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact fields drifted"):
        load_paired_action_model(path)


def test_paired_action_model_rolls_refits_and_reloads(tmp_path: Path) -> None:
    panel = _source_panel()
    folds = (
        _fold(panel, "fold-1", slice(0, 400), slice(400, 550), slice(550, 700)),
        _fold(panel, "fold-2", slice(0, 550), slice(550, 700), slice(700, 850)),
    )
    final = np.zeros(panel.timestamps, dtype=bool)
    final[:900] = True
    probe = np.zeros(panel.timestamps, dtype=bool)
    probe[900:] = True
    signal_index = panel.feature_names.index(
        "action_aligned_target_return_60m_bps"
    )
    factor_values = np.square(panel.features[..., signal_index : signal_index + 1])
    result = train_paired_action_model(
        treatment_id="ai_program_augmented",
        view_id="raw_stress_payoff",
        objective_id="conditional_mean",
        seed=5601,
        panel=panel,
        outer_folds=folds,
        final_refit_mask=final,
        prediction_probe_mask=probe,
        factor_values=factor_values,
        factor_feature_names=("ai_test_aligned_signal_square",),
        source_dataset_sha256="a" * 64,
        payoff_dataset_sha256="b" * 64,
        design_sha256="c" * 64,
        spec=PairedActionSpec(
            min_data_in_leaf=32,
            feature_fraction=1.0,
            bagging_fraction=1.0,
            maximum_boosting_rounds=25,
            early_stopping_rounds=5,
        ),
        compute_backend="cpu",
    )
    assert np.count_nonzero(result.oof_mask) == 300 * len(SYMBOLS) * 2
    path = tmp_path / "paired-model.json"
    save_paired_action_model(path, result.model)
    loaded = load_paired_action_model(path)
    direct = predict_paired_action_model(result.model, panel, factor_values)
    restored = predict_paired_action_model(loaded, panel, factor_values)
    np.testing.assert_allclose(direct, restored, rtol=0.0, atol=1e-12)


def _calibration_source() -> dict:
    truth = _source_panel(120).target_bps.astype(np.float64)
    point = np.broadcast_to(truth, (2, 3, *truth.shape)).copy()
    return {
        "treatment_id": "synthetic",
        "point_predictions_bps": point,
        "q20_predictions_bps": point - 1.0,
        "truth_bps": truth,
        "timestamp_mask": np.arange(120) < 100,
        "timestamps_ms": np.arange(120, dtype=np.int64) * HOUR_MS,
    }


@pytest.mark.parametrize(
    ("field", "transform"),
    [
        ("timestamp_mask", lambda x: x.astype(np.int8)),
        ("timestamps_ms", lambda x: x.astype(np.float64) + 0.5),
        ("truth_bps", lambda x: x.astype(bool)),
        ("point_predictions_bps", lambda x: x.astype(str)),
        ("q20_predictions_bps", lambda x: np.ma.array(x, mask=True)),
        (
            "point_predictions_bps",
            lambda x: np.where(np.indices(x.shape)[1] == 0, np.inf, x),
        ),
        ("truth_bps", lambda x: np.full_like(x, np.inf)),
        ("timestamp_mask", lambda x: np.arange(x.size) < 99),
        ("point_predictions_bps", lambda x: x[:, :, :-1]),
        ("treatment_id", lambda x: ""),
        ("treatment_id", lambda x: 123),
    ],
)
def test_paired_calibration_rejects_invalid_native_fit_inputs(field, transform) -> None:
    kwargs = _calibration_source()
    kwargs[field] = transform(kwargs[field])
    with pytest.raises(ValueError, match="paired-action calibration"):
        fit_paired_action_calibration(**kwargs)


def test_paired_calibration_preserves_unselected_missing_predictions() -> None:
    kwargs = _calibration_source()
    expected = fit_paired_action_calibration(**kwargs)
    kwargs["point_predictions_bps"][:, :, 100:] = np.nan
    kwargs["q20_predictions_bps"][:, :, 100:] = np.nan
    kwargs["truth_bps"][100:] = np.nan
    assert fit_paired_action_calibration(**kwargs) == expected


@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_paired_calibration_rejects_invalid_peer_before_median(value) -> None:
    kwargs = _calibration_source()
    calibration = fit_paired_action_calibration(**kwargs)
    kwargs["point_predictions_bps"][0, 0, 0, 0, 0] = value
    with pytest.raises(ValueError, match="paired-action calibration"):
        apply_paired_action_calibration(
            calibration, kwargs["point_predictions_bps"], kwargs["q20_predictions_bps"]
        )


def _with_calibration_digest(value):
    payload = value.asdict()
    payload.pop("calibration_sha256")
    return replace(value, calibration_sha256=canonical_json_sha256(payload))


@pytest.mark.parametrize(
    "field,value",
    [
        ("training_rows", 600.0),
        ("upper_score_bounds", (2.0, 1.0)),
        ("calibrated_values_bps", (2.0, 1.0)),
        ("upper_score_bounds", (False, True)),
    ],
)
def test_paired_isotonic_contract_rejects_invalid_native_blocks(field, value) -> None:
    point = fit_paired_action_calibration(**_calibration_source()).point[0]
    point = replace(
        point, upper_score_bounds=(1.0, 2.0), calibrated_values_bps=(1.0, 2.0)
    )
    invalid = _with_calibration_digest(replace(point, **{field: value}))
    with pytest.raises(ValueError, match="isotonic calibration identity"):
        apply_isotonic_calibration(invalid, np.array([1.5]))


@pytest.mark.parametrize(
    "field,value",
    [
        ("training_rows", 600.0),
        ("additive_offset_bps", False),
        ("empirical_training_coverage", True),
    ],
)
def test_paired_quantile_contract_rejects_invalid_native_fields(field, value) -> None:
    quantile = fit_paired_action_calibration(**_calibration_source()).lower_tail[0]
    invalid = _with_calibration_digest(replace(quantile, **{field: value}))
    with pytest.raises(ValueError, match="quantile calibration identity"):
        apply_quantile_calibration(invalid, np.array([1.5]))


@pytest.mark.parametrize(
    "field,value",
    [
        ("trading_authority", 0),
        ("profitability_claim", 0),
        ("fit_start_ms", 0.0),
        ("fit_end_ms", 2**63),
    ],
)
def test_paired_calibration_requires_exact_local_evidence_fields(
    field, value, tmp_path
) -> None:
    calibration = fit_paired_action_calibration(**_calibration_source())
    invalid = _with_calibration_digest(replace(calibration, **{field: value}))
    with pytest.raises(ValueError, match="calibration contract"):
        save_paired_action_calibration(tmp_path / "invalid.json", invalid)


@pytest.mark.parametrize(
    "change",
    [
        {"unknown": None},
        {"view_ids": "invalid"},
        {"point": [None]},
        {"lower_tail": [None]},
        {"point": [{"upper_score_bounds": []}]},
    ],
)
def test_paired_calibration_loader_rejects_malformed_payloads(change, tmp_path) -> None:
    calibration = fit_paired_action_calibration(**_calibration_source())
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(calibration.asdict() | change), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact fields drifted"):
        load_paired_action_calibration(path)


def test_paired_calibration_rejects_changed_outer_digest(tmp_path) -> None:
    calibration = fit_paired_action_calibration(**_calibration_source())
    invalid = replace(calibration, calibration_sha256="0" * 64)
    with pytest.raises(ValueError, match="calibration contract"):
        save_paired_action_calibration(tmp_path / "invalid.json", invalid)


def test_paired_calibration_loader_normalizes_invalid_json_and_missing_path(
    tmp_path,
) -> None:
    path = tmp_path / "invalid.json"
    with pytest.raises(ValueError, match="missing or oversized"):
        load_paired_action_calibration(path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact fields drifted"):
        load_paired_action_calibration(path)


def test_calibration_reloads_and_decisions_apply_all_gates(tmp_path: Path) -> None:
    rng = np.random.default_rng(5600)
    timestamps = 200
    truth = np.empty((timestamps, len(SYMBOLS), 2), dtype=np.float64)
    truth[..., 0] = 6.0 + rng.normal(scale=0.5, size=truth.shape[:2])
    truth[..., 1] = -6.0 + rng.normal(scale=0.5, size=truth.shape[:2])
    point = np.empty((2, 3, *truth.shape), dtype=np.float64)
    q20 = np.empty_like(point)
    for view in range(2):
        for seed in range(3):
            point[view, seed] = truth + rng.normal(scale=0.4, size=truth.shape)
            q20[view, seed] = truth - 1.0 + rng.normal(scale=0.2, size=truth.shape)
    timestamps_ms = np.arange(timestamps, dtype=np.int64) * HOUR_MS
    fit_mask = np.zeros(timestamps, dtype=bool)
    fit_mask[:120] = True
    calibration = fit_paired_action_calibration(
        treatment_id="baseline_72",
        point_predictions_bps=point,
        q20_predictions_bps=q20,
        truth_bps=truth,
        timestamp_mask=fit_mask,
        timestamps_ms=timestamps_ms,
    )
    path = tmp_path / "calibration.json"
    save_paired_action_calibration(path, calibration)
    loaded = load_paired_action_calibration(path)
    calibrated_point, calibrated_q20 = apply_paired_action_calibration(
        loaded, point, q20
    )
    assert calibrated_point.shape == (2, *truth.shape)
    assert calibrated_q20.shape == calibrated_point.shape

    source_names = GATE_FEATURES[:4]
    source = np.ones((timestamps, len(SYMBOLS), len(source_names)), dtype=np.float64)
    positions = {name: index for index, name in enumerate(source_names)}
    source[..., positions["target_realized_volatility_60m_bps"]] = 5.0
    source[..., positions["target_realized_volatility_1440m_bps"]] = 6.0
    source[0, 0, positions["target_same_minute_of_week_liquidity_ratio"]] = 0.1
    decisions = paired_action_decisions(
        point_predictions_bps=point,
        q20_predictions_bps=q20,
        calibration=loaded,
        source_features=source,
        source_feature_names=source_names,
        stop_bps=np.full(truth.shape[:2], 100.0),
    )
    assert decisions.actions[0, 0] == 0
    assert np.all(decisions.actions[1:] == 1)
    assert np.all((decisions.size_multiplier >= 0.0) & (decisions.size_multiplier <= 1.0))


def test_round56_predictive_diagnostics_use_held_forward_arrays() -> None:
    from tools.run_round56_paired_action import _predictive_diagnostics

    rng = np.random.default_rng(5610)
    timestamps = 200
    truth = np.empty((timestamps, len(SYMBOLS), 2), dtype=np.float64)
    truth[..., 0] = 8.0 + rng.normal(scale=0.5, size=truth.shape[:2])
    truth[..., 1] = -8.0 + rng.normal(scale=0.5, size=truth.shape[:2])
    point = np.empty((2, 3, *truth.shape), dtype=np.float64)
    q20 = np.empty_like(point)
    for view in range(2):
        for seed in range(3):
            point[view, seed] = truth + rng.normal(scale=0.5, size=truth.shape)
            q20[view, seed] = truth - 1.0 + rng.normal(scale=0.2, size=truth.shape)
    fit = np.zeros(timestamps, dtype=bool)
    fit[:120] = True
    timestamps_ms = np.arange(timestamps, dtype=np.int64) * HOUR_MS
    calibration = fit_paired_action_calibration(
        treatment_id="baseline_72",
        point_predictions_bps=point,
        q20_predictions_bps=q20,
        truth_bps=truth,
        timestamp_mask=fit,
        timestamps_ms=timestamps_ms,
    )
    validation = ~fit
    baseline_point = np.zeros_like(point[:, :, validation])
    baseline_q20 = np.zeros_like(q20[:, :, validation])
    design = {
        "predictive_gates": {
            "minimum_pooled_point_mse_skill_vs_causal_constant": -100.0,
            "minimum_each_action_point_mse_skill_vs_causal_constant": -100.0,
            "minimum_pooled_q20_pinball_skill_vs_causal_constant": -100.0,
            "minimum_each_action_q20_pinball_skill_vs_causal_constant": -100.0,
            "minimum_pooled_spearman": 0.0,
            "minimum_months_with_positive_spearman": 1,
            "minimum_top_score_quintile_realized_mean_bps": 0.0,
            "minimum_pooled_q20_coverage": 0.0,
            "maximum_pooled_q20_coverage": 1.0,
            "minimum_each_action_q20_coverage": 0.0,
            "maximum_each_action_q20_coverage": 1.0,
            "maximum_reload_prediction_error_bps": 1e-6,
        }
    }
    diagnostics, gate = _predictive_diagnostics(
        design,
        calibration=calibration,
        point_predictions=point[:, :, validation],
        q20_predictions=q20[:, :, validation],
        point_baselines=baseline_point,
        q20_baselines=baseline_q20,
        truth_bps=truth[validation],
        timestamps_ms=timestamps_ms[validation],
        maximum_reload_error_bps=0.0,
    )
    assert diagnostics["finite"] is True
    assert diagnostics["point"]["pooled_spearman"] > 0.0
    assert gate["checks"]["finite_predictions"] is True
