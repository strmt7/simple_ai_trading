from __future__ import annotations

import numpy as np
import pytest

from simple_ai_trading.probability_calibration import (
    apply_platt_scaling,
    fit_platt_scaling,
)


def test_weighted_platt_scaling_preserves_weighted_class_influence() -> None:
    probabilities = np.full(8, 0.5)
    labels = np.asarray([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    weights = np.asarray([5.0, 5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0])

    unweighted = fit_platt_scaling(probabilities, labels)
    weighted = fit_platt_scaling(probabilities, labels, weights)

    assert apply_platt_scaling(np.asarray([0.5]), weighted)[0] > apply_platt_scaling(
        np.asarray([0.5]), unweighted
    )[0]


def test_weighted_platt_scaling_rejects_nonpositive_weights() -> None:
    with pytest.raises(ValueError, match="arrays are inconsistent"):
        fit_platt_scaling(
            np.asarray([0.2, 0.3, 0.7, 0.8]),
            np.asarray([0.0, 0.0, 1.0, 1.0]),
            np.asarray([1.0, 0.0, 1.0, 1.0]),
        )


@pytest.mark.parametrize(
    "value",
    [
        [0.2, 0.3, 0.7, 0.8],
        np.array([True, False, True, False]),
        np.array(["0.2", "0.3", "0.7", "0.8"]),
        np.array([0.2, 0.3, 0.7, 0.8], dtype=object),
        np.array([-0.1, 0.3, 0.7, 0.8]),
        np.array([0.2, 0.3, 0.7, 1.1]),
        np.array([np.inf, 0.3, 0.7, 0.8]),
        np.array([np.nan, 0.3, 0.7, 0.8]),
        np.ma.array([0.2, 0.3, 0.7, 0.8], mask=[True, False, False, False]),
        np.array(0.5),
    ],
)
def test_platt_calibration_rejects_inadmissible_probability_evidence(value):
    labels = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError, match="arrays are inconsistent"):
        apply_platt_scaling(value, (1.0, 0.0))
    with pytest.raises(ValueError, match="arrays are inconsistent"):
        fit_platt_scaling(value, labels)


@pytest.mark.parametrize(
    "value",
    [
        (True, 0.0),
        (1.0, False),
        ("1", 0.0),
        (1.0, np.inf),
        (10**400, 0.0),
        (1.0,),
        (1.0, 0.0, 1.0),
        [1.0, 0.0],
    ],
)
def test_platt_scaling_requires_actual_bounded_parameter_tuple(value):
    with pytest.raises(ValueError, match="parameters are invalid"):
        apply_platt_scaling(np.array([0.5]), value)


@pytest.mark.parametrize(
    "value",
    [
        [0, 0, 1, 1],
        np.array(["0", "0", "1", "1"]),
        np.array([0, 0, 1, 1], dtype=object),
        np.ma.array([0, 0, 1, 1], mask=[True, False, False, False]),
        np.array([0, 2, 1, 1]),
    ],
)
def test_platt_fit_requires_actual_aligned_binary_labels(value):
    with pytest.raises(ValueError, match="arrays are inconsistent"):
        fit_platt_scaling(np.array([0.2, 0.3, 0.7, 0.8]), value)


@pytest.mark.parametrize(
    "value",
    [
        [1.0, 1.0, 1.0, 1.0],
        np.ones(4, dtype=bool),
        np.ones(4, dtype=object),
        np.ma.array(np.ones(4), mask=[True, False, False, False]),
        np.array([1.0, 1.0, np.inf, 1.0]),
    ],
)
def test_platt_fit_rejects_nonreal_or_hidden_weight_evidence(value):
    with pytest.raises(ValueError, match="arrays are inconsistent"):
        fit_platt_scaling(np.array([0.2, 0.3, 0.7, 0.8]), np.array([0, 0, 1, 1]), value)


def test_platt_calibration_preserves_endpoint_clipping_shape_and_binary_labels():
    probabilities = np.array([0.0, 0.3, 0.7, 1.0])
    labels = np.array([False, False, True, True])
    expected = fit_platt_scaling(probabilities, labels.astype(int))
    assert fit_platt_scaling(np.ma.array(probabilities, mask=False), labels) == expected
    actual = apply_platt_scaling(probabilities.reshape(2, 2), expected)
    np.testing.assert_array_equal(
        actual.ravel(), apply_platt_scaling(probabilities, expected)
    )
    assert np.all((actual > 0) & (actual < 1))


@pytest.mark.parametrize("scale", [1e308, 1e-320, np.nextafter(0.0, 1.0)])
def test_platt_weight_normalization_preserves_uniform_extreme_finite_weights(scale):
    probability = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    labels = np.array([0, 1, 0, 0, 1, 0, 1, 1])
    baseline = fit_platt_scaling(probability, labels, np.ones(8))
    weights = np.full(8, scale)
    with np.errstate(all="raise"):
        assert fit_platt_scaling(probability, labels, weights) == baseline
    np.testing.assert_array_equal(weights, np.full(8, scale))


def test_platt_weight_normalization_preserves_ordinary_operation_order():
    from simple_ai_trading.probability_calibration import _normalize_calibration_weights

    weights = np.array([0.2, 0.5, 1.0, 3.0, 4.0, 2.0])
    expected = weights.copy()
    expected *= len(weights) / np.sum(weights)
    np.testing.assert_array_equal(
        _normalize_calibration_weights(weights.copy()), expected
    )


def test_platt_weight_normalization_rejects_unrepresentable_relative_support():
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="weights cannot be represented"):
            fit_platt_scaling(
                np.array([0.2, 0.3, 0.7, 0.8]),
                np.array([0, 0, 1, 1]),
                np.array([1e-320, 1e308, 1e308, 1e308]),
            )


def test_microstructure_model_reuses_exact_unweighted_calibration_contract():
    from simple_ai_trading.microstructure_model import (
        _apply_platt_scaling,
        _fit_platt_scaling,
    )

    probabilities = np.array([0.0, 0.1, 0.3, 0.45, 0.6, 0.8, 0.9, 1.0])
    labels = np.array([0, 1, 0, 0, 1, 0, 1, 1])
    expected = fit_platt_scaling(probabilities, labels)
    assert _fit_platt_scaling(probabilities, labels) == expected
    np.testing.assert_array_equal(
        _apply_platt_scaling(probabilities, expected),
        apply_platt_scaling(probabilities, expected),
    )
    with pytest.raises(ValueError, match="arrays are inconsistent"):
        _fit_platt_scaling(np.array([-0.1, 0.3, 0.7, 0.8]), np.array([0, 0, 1, 1]))
    assert _fit_platt_scaling is fit_platt_scaling
    assert _apply_platt_scaling is apply_platt_scaling


def test_platt_unweighted_path_matches_explicit_unit_weight_fit():
    rng = np.random.default_rng(21)
    for rows in (4, 8, 101, 1000):
        probabilities = rng.uniform(0, 1, rows)
        labels = np.arange(rows) % 2
        assert fit_platt_scaling(probabilities, labels) == fit_platt_scaling(
            probabilities, labels, np.ones(rows)
        )
