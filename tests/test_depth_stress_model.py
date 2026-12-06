from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from simple_ai_trading.depth_stress_model import (
    DEPTH_STRESS_DESCRIPTOR_NAMES,
    DEPTH_STRESS_MODEL_SCHEMA_VERSION,
    assign_depth_stress_states,
    depth_stress_loss_rows,
    depth_stress_metrics,
    fit_depth_stress_thresholds,
    fit_depth_transition_probabilities,
    orient_depth_stress_descriptors,
    predict_depth_stress_challenger,
    predict_depth_transition_probabilities,
    train_depth_stress_challenger,
)


def _descriptors(rows: int = 120) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, rows, dtype=np.float64)
    return np.column_stack((axis, axis**2, np.sqrt(axis)))


def test_depth_descriptors_are_oriented_toward_stress() -> None:
    descriptors = orient_depth_stress_descriptors(
        bid_near_depth=[80.0, 20.0],
        ask_near_depth=[80.0, 5.0],
        bid_near_notional=[80.0, 20.0],
        ask_near_notional=[80.0, 5.0],
        bid_far_notional=[800.0, 500.0],
        ask_far_notional=[800.0, 100.0],
    )

    assert descriptors.shape == (2, 3)
    assert tuple(DEPTH_STRESS_DESCRIPTOR_NAMES) == (
        "near_depth_thinness",
        "near_depth_absolute_imbalance",
        "far_to_near_depth_concentration",
    )
    assert descriptors[1, 0] > descriptors[0, 0]
    assert descriptors[1, 1] > descriptors[0, 1]
    assert descriptors[1, 2] > descriptors[0, 2]


@pytest.mark.parametrize(
    "changes",
    [
        {"bid_near_depth": [float("nan")]},
        {"ask_near_depth": [-1.0]},
        {
            "bid_near_notional": [10.0],
            "ask_near_notional": [10.0],
            "bid_far_notional": [5.0],
            "ask_far_notional": [5.0],
        },
    ],
)
def test_depth_descriptors_reject_invalid_provider_values(changes) -> None:
    values = {
        "bid_near_depth": [10.0],
        "ask_near_depth": [10.0],
        "bid_near_notional": [10.0],
        "ask_near_notional": [10.0],
        "bid_far_notional": [100.0],
        "ask_far_notional": [100.0],
    }
    values.update(changes)

    with pytest.raises(ValueError, match="depth-stress"):
        orient_depth_stress_descriptors(**values)


def test_threshold_fit_cannot_see_rows_outside_explicit_fit() -> None:
    first = _descriptors()
    second = first.copy()
    second[60:] += 1_000_000.0

    threshold_a = fit_depth_stress_thresholds(first, np.arange(60))
    threshold_b = fit_depth_stress_thresholds(second, np.arange(60))

    assert threshold_a.upper_tercile == threshold_b.upper_tercile
    assert threshold_a.fit_fingerprint == threshold_b.fit_fingerprint
    assert threshold_a.fitted_rows == 60


def test_state_encoder_counts_severe_descriptors_and_fails_closed() -> None:
    thresholds = fit_depth_stress_thresholds(_descriptors(), np.arange(90))
    cut = np.asarray(thresholds.upper_tercile)
    rows = np.vstack(
        (
            cut - 1.0,
            cut + np.asarray([1.0, -1.0, -1.0]),
            cut + np.asarray([1.0, 1.0, -1.0]),
            np.asarray([np.nan, 0.0, 0.0]),
        )
    )

    assert assign_depth_stress_states(rows, thresholds).tolist() == [0, 1, 2, 2]
    with pytest.raises(ValueError, match="non-finite"):
        assign_depth_stress_states(rows, thresholds, fail_closed=False)


def test_conditional_transition_baseline_and_proper_scores() -> None:
    pre = np.asarray([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int8)
    post = np.asarray([0, 0, 1, 1, 2, 2, 2, 1], dtype=np.int8)
    transition = fit_depth_transition_probabilities(pre, post, alpha=1.0)
    probabilities = predict_depth_transition_probabilities(transition, pre)
    metrics = depth_stress_metrics(post, probabilities)
    losses = depth_stress_loss_rows(post, probabilities)

    assert transition.shape == (3, 3)
    assert np.allclose(np.sum(transition, axis=1), 1.0)
    assert transition[0, 0] > transition[0, 2]
    assert transition[2, 2] > transition[2, 0]
    assert metrics.rows == len(post)
    assert metrics.negative_log_likelihood > 0.0
    assert 0.0 <= metrics.multiclass_brier <= 2.0
    assert 0.0 <= metrics.stressed_brier <= 1.0
    assert metrics.negative_log_likelihood == pytest.approx(
        np.mean(losses["negative_log_likelihood"])
    )
    assert metrics.multiclass_brier == pytest.approx(np.mean(losses["multiclass_brier"]))
    assert metrics.stressed_brier == pytest.approx(np.mean(losses["stressed_brier"]))


def test_marginal_baseline_has_identical_probability_rows() -> None:
    pre = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int8)
    post = np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int8)
    marginal = fit_depth_transition_probabilities(
        pre,
        post,
        condition_on_pre_state=False,
    )

    assert np.allclose(marginal[0], marginal[1])
    assert np.allclose(marginal[1], marginal[2])


def _model_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = 390
    rng = np.random.default_rng(20260717)
    labels = (np.arange(rows) % 3).astype(np.int8)
    features = np.column_stack(
        (
            labels + rng.normal(0.0, 0.08, rows),
            np.sin(np.arange(rows) / 13.0),
            rng.normal(0.0, 1.0, rows),
        )
    ).astype(np.float32)
    return features, labels, np.arange(270), np.arange(270, 360)


def test_shallow_challenger_reloads_with_no_trading_authority() -> None:
    features, labels, train, tuning = _model_fixture()
    artifact = train_depth_stress_challenger(
        features,
        labels,
        train_rows=train,
        tuning_rows=tuning,
        feature_names=("state_proxy", "cycle", "noise"),
        compute_backend="cpu",
        maximum_iterations=64,
    )
    probabilities = predict_depth_stress_challenger(artifact, features[360:])

    assert artifact.schema_version == DEPTH_STRESS_MODEL_SCHEMA_VERSION
    assert artifact.model_family == "lightgbm_shallow_multiclass"
    assert artifact.backend_kind == "cpu"
    assert artifact.trading_authority is False
    assert artifact.profitability_claim is False
    assert len(artifact.model_sha256) == 64
    assert probabilities.shape == (30, 3)
    assert np.allclose(np.sum(probabilities, axis=1), 1.0)
    assert np.mean(np.argmax(probabilities, axis=1) == labels[360:]) > 0.90


def test_challenger_allows_sparse_tuning_but_requires_all_training_states() -> None:
    features, labels, train, tuning = _model_fixture()
    sparse_tuning_labels = labels.copy()
    sparse_tuning_labels[tuning] = sparse_tuning_labels[tuning] % 2

    artifact = train_depth_stress_challenger(
        features,
        sparse_tuning_labels,
        train_rows=train,
        tuning_rows=tuning,
        feature_names=("state_proxy", "cycle", "noise"),
        compute_backend="cpu",
        maximum_iterations=32,
    )
    probabilities = predict_depth_stress_challenger(artifact, features[360:])

    assert artifact.tuning_rows == len(tuning)
    assert probabilities.shape == (30, 3)
    training_without_stress = sparse_tuning_labels.copy()
    training_without_stress[train] = training_without_stress[train] % 2
    with pytest.raises(ValueError, match="training requires all states"):
        train_depth_stress_challenger(
            features,
            training_without_stress,
            train_rows=train,
            tuning_rows=tuning,
            feature_names=("state_proxy", "cycle", "noise"),
            compute_backend="cpu",
            maximum_iterations=32,
        )


def test_challenger_rejects_overlap_and_prediction_contract_drift() -> None:
    features, labels, train, tuning = _model_fixture()
    with pytest.raises(ValueError, match="overlap"):
        train_depth_stress_challenger(
            features,
            labels,
            train_rows=train,
            tuning_rows=np.arange(250, 340),
            feature_names=("state_proxy", "cycle", "noise"),
            compute_backend="cpu",
            maximum_iterations=32,
        )
    artifact = train_depth_stress_challenger(
        features,
        labels,
        train_rows=train,
        tuning_rows=tuning,
        feature_names=("state_proxy", "cycle", "noise"),
        compute_backend="cpu",
        maximum_iterations=32,
    )
    with pytest.raises(ValueError, match="artifact contract"):
        replace(artifact, trading_authority=True)
    tampered = replace(artifact)
    object.__setattr__(tampered, "model_string", f"{artifact.model_string}\n")
    with pytest.raises(ValueError, match="artifact digest"):
        predict_depth_stress_challenger(tampered, features[:3])
    invalid = features[:3].copy()
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError, match="prediction matrix"):
        predict_depth_stress_challenger(artifact, invalid)


@pytest.mark.parametrize(
    "states",
    [
        [True, 1],
        [0.5, 1],
        ["0", "1"],
        b"01",
        np.array([256, 1], dtype=np.int64),
        np.array([2**64 - 1, 1], dtype=np.uint64),
        np.array([True, False]),
        np.ma.array([0, 1], mask=[True, False]),
    ],
)
def test_depth_state_codes_are_admitted_before_integer_narrowing(states):
    with pytest.raises(ValueError, match="pre states"):
        predict_depth_transition_probabilities(np.eye(3), states)


@pytest.mark.parametrize(
    "rows",
    [
        [True] + list(range(1, 31)),
        np.arange(31, dtype=np.float64) + 0.5,
        [str(index) for index in range(31)],
        np.ma.array(np.arange(31), mask=[True] + [False] * 30),
        np.array([2**63], dtype=np.uint64),
    ],
)
def test_depth_threshold_rows_require_native_integer_indexes(rows):
    with pytest.raises(ValueError, match="threshold-fit row indexes"):
        fit_depth_stress_thresholds(_descriptors(), rows)


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([["0.5", "0.2", "0.3"]]),
        np.array([[0.5 + 1j, 0.2, 0.3]]),
        np.array([[True, False, False]]),
        np.ma.array([[0.5, 0.2, 0.3]], mask=[[True, False, False]]),
        np.array([[1.0 + 1e-10, 0.0, 0.0]]),
    ],
)
def test_depth_probabilities_require_native_normalized_real_arrays(probabilities):
    with pytest.raises(ValueError, match="probabilities are invalid"):
        depth_stress_loss_rows([0], probabilities)


@pytest.mark.parametrize(
    "change",
    [
        {"alpha": True},
        {"alpha": "1"},
        {"alpha": 10**400},
        {"condition_on_pre_state": 1},
    ],
)
def test_depth_transition_requires_native_smoothing_and_policy(change):
    with pytest.raises(ValueError, match="transition inputs"):
        fit_depth_transition_probabilities([0, 1], [1, 2], **change)


def test_depth_native_sequences_keep_sorted_fit_and_state_identity():
    rows = list(range(30, -1, -1))
    assert fit_depth_stress_thresholds(_descriptors(), rows) == (
        fit_depth_stress_thresholds(_descriptors(), np.arange(31, dtype=np.uint64))
    )
    np.testing.assert_array_equal(
        predict_depth_transition_probabilities(np.eye(3), [0, 2, 1]),
        predict_depth_transition_probabilities(
            np.eye(3), np.array([0, 2, 1], dtype=np.uint8)
        ),
    )


def test_depth_stress_threshold_evidence_requires_native_fields():
    threshold = fit_depth_stress_thresholds(_descriptors(), np.arange(31))
    for change in (
        {"descriptor_names": list(threshold.descriptor_names)},
        {"upper_tercile": list(threshold.upper_tercile)},
        {"upper_tercile": (True, 0.0, 1.0)},
        {"upper_tercile": (10**400, 0.0, 1.0)},
        {"fitted_rows": 31.0},
        {"fit_fingerprint": "A" * 64},
    ):
        with pytest.raises(ValueError, match="depth-stress"):
            replace(threshold, **change)


def test_depth_stress_training_native_admission_precedes_backend(monkeypatch):
    from simple_ai_trading import depth_stress_model as module

    features, labels, train, tuning = _model_fixture()
    options = dict(
        features=features,
        post_states=labels,
        train_rows=train,
        tuning_rows=tuning,
        feature_names=("state_proxy", "cycle", "noise"),
        compute_backend="cpu",
        maximum_iterations=32,
    )

    def unexpected_backend(*args, **kwargs):
        pytest.fail("Invalid training input reached backend resolution")

    monkeypatch.setattr(module, "lightgbm_backend_parameters", unexpected_backend)
    for change, match in (
        ({"features": features.astype(str)}, "model matrix"),
        ({"features": np.ma.array(features, mask=True)}, "model matrix"),
        ({"features": np.full(features.shape, 1e100)}, "model matrix"),
        ({"feature_names": "abc"}, "feature names"),
        ({"feature_names": (1, "cycle", "noise")}, "model matrix"),
        ({"feature_names": (" state_proxy", "cycle", "noise")}, "model matrix"),
        ({"maximum_iterations": 32.5}, "maximum_iterations"),
        ({"maximum_iterations": "32"}, "maximum_iterations"),
        ({"seed": True}, "seed"),
        ({"seed": 1.5}, "seed"),
        ({"seed": 2**31}, "seed"),
    ):
        with pytest.raises(ValueError, match=match):
            train_depth_stress_challenger(**(options | change))


def test_depth_stress_artifact_and_prediction_native_admission(monkeypatch):
    from simple_ai_trading import depth_stress_model as module

    features, labels, train, tuning = _model_fixture()
    artifact = train_depth_stress_challenger(
        features,
        labels,
        train_rows=train,
        tuning_rows=tuning,
        feature_names=("state_proxy", "cycle", "noise"),
        compute_backend="cpu",
        maximum_iterations=32,
    )
    for change in (
        {"backend_kind": []},
        {"backend_device": 1},
        {"lightgbm_version": ""},
        {"model_string": None},
        {"seed": True},
        {"seed": 2**31},
        {"training_rows": 270.0},
        {"tuning_rows": 90.0},
        {"best_iteration": True},
        {"model_sha256": "A" * 64},
    ):
        with pytest.raises(ValueError, match="artifact contract"):
            replace(artifact, **change)

    def unexpected_booster(**kwargs):
        pytest.fail("Invalid prediction input reached native model reconstruction")

    monkeypatch.setattr(module.lgb, "Booster", unexpected_booster)
    for values in (
        features[:3].astype(str),
        np.ma.array(features[:3], mask=True),
        np.full((3, 3), 1e100),
    ):
        with pytest.raises(ValueError, match="prediction matrix"):
            predict_depth_stress_challenger(artifact, values)


@pytest.mark.parametrize(
    "value",
    [
        ["10"],
        [True],
        np.asarray([10], dtype=object),
        np.ma.array([10.0], mask=[True]),
        [2**60 + 1],
    ],
)
def test_depth_descriptor_source_rejects_coercive_or_lossy_population(value):
    with pytest.raises(ValueError, match="source arrays"):
        orient_depth_stress_descriptors(
            bid_near_depth=value,
            ask_near_depth=[10.0],
            bid_near_notional=[10.0],
            ask_near_notional=[10.0],
            bid_far_notional=[100.0],
            ask_far_notional=[100.0],
        )


def test_depth_descriptor_source_rejects_nonfinite_cumulative_depth():
    with pytest.raises(ValueError, match="cumulative source sums"):
        orient_depth_stress_descriptors(
            bid_near_depth=[1e308],
            ask_near_depth=[1e308],
            bid_near_notional=[10.0],
            ask_near_notional=[10.0],
            bid_far_notional=[100.0],
            ask_far_notional=[100.0],
        )


@pytest.mark.parametrize(
    "matrix",
    [
        np.full((30, 3), "1.0"),
        np.ones((30, 3), dtype=bool),
        np.ma.array(np.ones((30, 3)), mask=True),
        np.full((30, 3), 2**60 + 1, dtype=np.int64),
        np.ones((30, 2), dtype=np.float64),
    ],
)
def test_depth_thresholds_and_encoder_require_native_exact_descriptors(matrix):
    thresholds = fit_depth_stress_thresholds(_descriptors(), np.arange(90))
    with pytest.raises(ValueError, match="descriptor matrix"):
        fit_depth_stress_thresholds(matrix, np.arange(30))
    with pytest.raises(ValueError, match="descriptor matrix"):
        assign_depth_stress_states(matrix, thresholds)


def test_depth_encoder_requires_registered_thresholds_and_retains_nonfinite_policy():
    with pytest.raises(ValueError, match="thresholds must be registered"):
        assign_depth_stress_states(_descriptors(), None)
    thresholds = fit_depth_stress_thresholds(_descriptors(), np.arange(90))
    matrix = np.asarray([[0.0, 0.0, 0.0], [np.inf, 0.0, 0.0]], dtype=np.longdouble)
    assert assign_depth_stress_states(matrix, thresholds).tolist() == [0, 2]
    with pytest.raises(ValueError, match="non-finite"):
        assign_depth_stress_states(matrix, thresholds, fail_closed=False)


def test_depth_metrics_admit_multiclass_probabilities_only_once(monkeypatch):
    from simple_ai_trading import depth_stress_model as model

    original = model._probability_matrix
    calls = []

    def admitted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "_probability_matrix", admitted)
    probabilities = np.asarray([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    result = model.depth_stress_metrics([0, 1], probabilities)
    assert result.accuracy == 1.0
    assert calls == [1]


def test_depth_threshold_fit_streams_exact_retained_shape_and_payload(monkeypatch):
    import hashlib
    from simple_ai_trading import depth_stress_model as model
    from simple_ai_trading.array_contract import _write_little_endian_values

    descriptors = _descriptors(120)
    rows = np.arange(90)
    selected = np.ascontiguousarray(descriptors[rows], dtype="<f8")
    expected = hashlib.sha256(b"depth-stress-threshold-fit-v1\x00")
    expected.update(np.asarray(selected.shape, dtype="<i8").tobytes())
    expected.update(selected.tobytes())
    expected.update(
        np.quantile(selected, 2.0 / 3.0, axis=0, method="linear")
        .astype("<f8")
        .tobytes()
    )
    sizes = []

    def recording(digest, array, target, *, normalize_nan):
        sizes.append(array.shape)
        return _write_little_endian_values(
            digest, array, target, normalize_nan=normalize_nan
        )

    monkeypatch.setattr(model, "_write_little_endian_values", recording, raising=False)
    result = model.fit_depth_stress_thresholds(descriptors, rows)
    assert result.fit_fingerprint == expected.hexdigest()
    assert sizes == [(90, 3), (3,)]


def test_depth_threshold_fit_rejects_nonfinite_derived_quantile(monkeypatch):
    from simple_ai_trading import depth_stress_model as model

    monkeypatch.setattr(np, "quantile", lambda *args, **kwargs: np.full(3, np.inf))
    with pytest.raises(ValueError, match="derived thresholds are non-finite"):
        model.fit_depth_stress_thresholds(_descriptors(), np.arange(90))


def test_depth_probability_rows_reject_inexact_extended_float_population():
    if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
        pytest.skip("extended precision is not available on this platform")
    probabilities = np.asarray([[0.5, 0.25, 0.25]], dtype=np.longdouble)
    probabilities[0, 0] = np.nextafter(probabilities[0, 0], np.longdouble(1))
    with pytest.raises(ValueError, match="probabilities are invalid"):
        depth_stress_loss_rows([0], probabilities)


def test_depth_transition_rejects_nonfinite_derived_totals():
    with pytest.raises(ValueError, match="transition totals are non-finite"):
        fit_depth_transition_probabilities([0], [0], alpha=1e308)


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("alpha", [1.0, 2.0, 0.1, 2**53])
def test_depth_transition_native_counter_matches_exact_sequential_reference(
    alpha, conditional
):
    rng = np.random.default_rng(73)
    pre, post = rng.integers(0, 3, size=(2, 401), dtype=np.int8)
    rows = np.arange(1, 400, 2)
    expected = np.full((3, 3), float(alpha))
    if conditional:
        np.add.at(expected, (pre[rows], post[rows]), 1.0)
    else:
        marginal = np.full(3, float(alpha))
        np.add.at(marginal, post[rows], 1.0)
        expected[:] = marginal
    expected /= expected.sum(axis=1, keepdims=True)
    actual = fit_depth_transition_probabilities(
        pre, post, rows=rows, alpha=alpha, condition_on_pre_state=conditional
    )
    np.testing.assert_array_equal(actual, expected)


def test_depth_transition_default_uses_one_native_count_population(monkeypatch):
    original = np.bincount
    calls = []

    def recording(values, **kwargs):
        calls.append(len(values))
        return original(values, **kwargs)

    monkeypatch.setattr(np, "bincount", recording)
    pre = np.arange(120, dtype=np.int8) % 3
    for conditional in (False, True):
        fit_depth_transition_probabilities(pre, pre, condition_on_pre_state=conditional)
    assert calls == [120, 120]


def test_depth_row_indexes_reuse_already_chronological_native_population(monkeypatch):
    from simple_ai_trading import depth_stress_model as model

    rows = np.arange(90, dtype=np.int64)
    original_sort = np.sort
    assert np.array_equal(
        model._row_indexes(rows[::-1], rows=90, label="fit"),
        rows,
    )
    with pytest.raises(ValueError, match="fit row indexes"):
        model._row_indexes([1, 0, 1], rows=90, label="fit")

    def unexpected(*args, **kwargs):
        pytest.fail("already chronological rows were sorted again")

    monkeypatch.setattr(np, "sort", unexpected)
    assert model._row_indexes(rows, rows=90, label="fit") is rows
    monkeypatch.setattr(np, "sort", original_sort)


def test_depth_probability_rows_reject_mismatched_matrix_shape():
    with pytest.raises(ValueError, match="probabilities are invalid"):
        depth_stress_loss_rows([0, 1], np.asarray([[0.5, 0.25, 0.25]]))


@pytest.mark.parametrize("rows", [[0], [0, 90]])
def test_depth_row_indexes_require_minimum_and_source_range(rows):
    from simple_ai_trading import depth_stress_model as model

    with pytest.raises(ValueError, match="fit row indexes"):
        model._row_indexes(rows, rows=90, label="fit", minimum=2)
