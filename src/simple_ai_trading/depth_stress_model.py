"""Causal depth-stress transition models for research-only risk evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import math
from typing import Sequence

import lightgbm as lgb
from lightgbm.basic import LightGBMError
import numpy as np

from .json_contract import canonical_json_text
from .array_contract import (
    _exact_float64_population,
    _exact_float64_vector,
    _finite_native_float64_number,
    _native_nonnegative_integer_population as _integer_sequence,
    _real_numeric_array,
    _require_finite_values,
    _write_little_endian_values,
)
from .json_contract import _is_native_sha256 as _is_lowercase_sha256
from .lightgbm_backend import (
    SUPPORTED_LIGHTGBM_BACKEND_KINDS,
    SUPPORTED_COMPUTE_BACKENDS,
    _MAXIMUM_LIGHTGBM_INT,
    _MINIMUM_LIGHTGBM_INT,
    lightgbm_backend_parameters,
)


DEPTH_STRESS_MODEL_SCHEMA_VERSION = "depth-stress-transition-v1"
DEPTH_STRESS_STATE_NAMES = ("calm", "mixed", "stressed")
DEPTH_STRESS_DESCRIPTOR_NAMES = (
    "near_depth_thinness",
    "near_depth_absolute_imbalance",
    "far_to_near_depth_concentration",
)
_STATE_COUNT = len(DEPTH_STRESS_STATE_NAMES)
_PROBABILITY_FLOOR = 1.0e-12


def _canonical_json(payload: object) -> str:
    """Serialize canonical JSON evidence.

    Args:
        payload: Finite JSON-serializable evidence.

    Returns:
        Compact canonical ASCII JSON text.
    """
    return canonical_json_text(payload)


def _row_indexes(
    values: Sequence[int] | np.ndarray,
    *,
    rows: int,
    label: str,
    minimum: int = 1,
) -> np.ndarray:
    """Admit exact row indexes and preserve the canonical chronological order.

    Args:
        values: Native nonnegative integer index population.
        rows: Available source row count.
        label: Caller-provided row-role name for validation diagnostics.
        minimum: Minimum admitted population size.

    Returns:
        Unique ordered int64 source row indexes.

    Raises:
        ValueError: Counts, range or uniqueness differs.
    """
    error = f"{label} row indexes are invalid"
    indexes = np.asarray(_integer_sequence(values, error), dtype=np.int64)
    if len(indexes) < minimum or np.any(indexes >= rows):
        raise ValueError(error)
    if not np.all(indexes[1:] > indexes[:-1]):
        indexes = np.sort(indexes)
        if np.any(indexes[1:] == indexes[:-1]):
            raise ValueError(error)
    return indexes


def _state_array(values: Sequence[int] | np.ndarray, *, label: str) -> np.ndarray:
    states = _integer_sequence(
        values, f"{label} states are invalid", maximum=_STATE_COUNT - 1
    )
    return states.astype(np.int8, copy=False)


def _probability_matrix(values: np.ndarray, *, rows: int) -> np.ndarray:
    label = "depth-stress probabilities are invalid"
    admitted = _real_numeric_array(values, 2, label)
    if admitted.shape != (rows, _STATE_COUNT):
        raise ValueError(label)
    probabilities = _exact_float64_vector(admitted.reshape(-1), label).reshape(
        admitted.shape
    )
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError(label)
    totals = np.sum(probabilities, axis=1)
    if not np.allclose(totals, 1.0, rtol=0.0, atol=1.0e-8):
        raise ValueError("depth-stress probability rows must sum to one")
    return probabilities


@dataclass(frozen=True)
class DepthStressThresholds:
    """Training-only upper-tercile thresholds for oriented book descriptors."""

    descriptor_names: tuple[str, ...]
    upper_tercile: tuple[float, ...]
    fitted_rows: int
    fit_fingerprint: str

    def __post_init__(self) -> None:
        if (
            type(self.descriptor_names) is not tuple
            or self.descriptor_names != DEPTH_STRESS_DESCRIPTOR_NAMES
        ):
            raise ValueError("depth-stress descriptor contract is unsupported")
        if (
            type(self.upper_tercile) is not tuple
            or len(self.upper_tercile) != len(self.descriptor_names)
            or not all(
                _finite_native_float64_number(value) for value in self.upper_tercile
            )
            or type(self.fitted_rows) is not int
            or self.fitted_rows < 30
            or not _is_lowercase_sha256(self.fit_fingerprint)
        ):
            raise ValueError("depth-stress threshold evidence is invalid")

    def asdict(self) -> dict[str, object]:
        """Serialize fitted threshold parameters and exact fit-population identity.

        Returns:
            JSON-compatible descriptor names, upper-tercile thresholds, fitted
            row count and lowercase fingerprint.
        """

        payload = asdict(self)
        payload["descriptor_names"] = list(self.descriptor_names)
        payload["upper_tercile"] = list(self.upper_tercile)
        return payload


@dataclass(frozen=True)
class DepthStressMetrics:
    rows: int
    negative_log_likelihood: float
    multiclass_brier: float
    stressed_brier: float
    accuracy: float
    stressed_prevalence: float
    mean_predicted_stress_probability: float


@dataclass(frozen=True)
class DepthStressModelArtifact:
    schema_version: str
    model_family: str
    trading_authority: bool
    profitability_claim: bool
    feature_names: tuple[str, ...]
    backend_kind: str
    backend_device: str
    lightgbm_version: str
    seed: int
    training_rows: int
    tuning_rows: int
    best_iteration: int
    model_sha256: str
    model_string: str

    def __post_init__(self) -> None:
        self.validate()

    def _digest_contract(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "model_family": self.model_family,
            "trading_authority": self.trading_authority,
            "profitability_claim": self.profitability_claim,
            "feature_names": list(self.feature_names),
            "backend_kind": self.backend_kind,
            "backend_device": self.backend_device,
            "lightgbm_version": self.lightgbm_version,
            "seed": self.seed,
            "training_rows": self.training_rows,
            "tuning_rows": self.tuning_rows,
            "best_iteration": self.best_iteration,
        }

    def validate(self) -> None:
        """Verify the non-authoritative model contract and serialized-model digest.

        Raises:
            ValueError: The registered schema, feature identity, training
                metadata, authority flags, or model digest differ.
        """

        names = self.feature_names
        if (
            type(self.schema_version) is not str
            or self.schema_version != DEPTH_STRESS_MODEL_SCHEMA_VERSION
            or type(self.model_family) is not str
            or self.model_family != "lightgbm_shallow_multiclass"
            or self.trading_authority is not False
            or self.profitability_claim is not False
            or type(names) is not tuple
            or not names
            or any(
                type(name) is not str or not name or name.strip() != name
                for name in names
            )
            or len(set(names)) != len(names)
            or type(self.backend_kind) is not str
            or self.backend_kind not in SUPPORTED_LIGHTGBM_BACKEND_KINDS
            or any(
                type(value) is not str or not value.strip()
                for value in (
                    self.backend_device,
                    self.lightgbm_version,
                    self.model_string,
                )
            )
            or type(self.seed) is not int
            or not _MINIMUM_LIGHTGBM_INT <= self.seed <= _MAXIMUM_LIGHTGBM_INT - 3
            or type(self.training_rows) is not int
            or self.training_rows < 90
            or type(self.tuning_rows) is not int
            or self.tuning_rows < 30
            or type(self.best_iteration) is not int
            or not 1 <= self.best_iteration <= 2_048
            or not _is_lowercase_sha256(self.model_sha256)
        ):
            raise ValueError("depth-stress artifact contract is invalid")
        expected = _serialized_model_sha256(self._digest_contract(), self.model_string)
        if not hmac.compare_digest(self.model_sha256, expected):
            raise ValueError("depth-stress artifact digest does not match its model")

    def asdict(self) -> dict[str, object]:
        """Serialize retained classifier metadata and native model text.

        Returns:
            JSON-compatible research artifact with ordered feature names.
        """

        payload = asdict(self)
        payload["feature_names"] = list(self.feature_names)
        return payload


def _serialized_model_sha256(contract: dict[str, object], model_string: str) -> str:
    digest = hashlib.sha256(_canonical_json(contract).encode("ascii"))
    digest.update(b"\x00")
    digest.update(model_string.encode("utf-8"))
    return digest.hexdigest()


def orient_depth_stress_descriptors(
    *,
    bid_near_depth: Sequence[float] | np.ndarray,
    ask_near_depth: Sequence[float] | np.ndarray,
    bid_near_notional: Sequence[float] | np.ndarray,
    ask_near_notional: Sequence[float] | np.ndarray,
    bid_far_notional: Sequence[float] | np.ndarray,
    ask_far_notional: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Return scale-stable descriptors where larger values mean greater stress.

    Binance bookDepth bands contain cumulative notional, not an order-by-order
    L2 book; these descriptors represent coarse depth stress.

    Args:
        bid_near_depth: Bid-side near-band quantities.
        ask_near_depth: Ask-side near-band quantities.
        bid_near_notional: Bid-side cumulative near-band quote notional.
        ask_near_notional: Ask-side cumulative near-band quote notional.
        bid_far_notional: Bid-side cumulative far-band quote notional.
        ask_far_notional: Ask-side cumulative far-band quote notional.

    Returns:
        Float64 matrix with one row per aligned observation, in the fixed
        thinness, absolute imbalance and concentration descriptor order.

    Raises:
        ValueError: Arrays, cumulative bands or computed descriptors are invalid.
    """

    label = "depth-stress source arrays are invalid"
    arrays = tuple(
        _exact_float64_population(values, label)
        for values in (
            bid_near_depth,
            ask_near_depth,
            bid_near_notional,
            ask_near_notional,
            bid_far_notional,
            ask_far_notional,
        )
    )
    if (
        len({len(values) for values in arrays}) != 1
        or not len(arrays[0])
        or any(np.any(values < 0.0) for values in arrays)
    ):
        raise ValueError(label)
    bid_depth, ask_depth, bid_near, ask_near, bid_far, ask_far = arrays
    with np.errstate(over="ignore", invalid="ignore"):
        near_depth = bid_depth + ask_depth
        near_notional = bid_near + ask_near
        far_notional = bid_far + ask_far
    if not all(
        np.all(np.isfinite(value))
        for value in (near_depth, near_notional, far_notional)
    ):
        raise ValueError("depth-stress cumulative source sums are non-finite")
    if (
        np.any(near_depth <= 0.0)
        or np.any(near_notional <= 0.0)
        or np.any(far_notional < near_notional)
    ):
        raise ValueError("depth-stress cumulative notional bands are inconsistent")
    thinness = -np.log1p(near_notional)
    absolute_imbalance = np.abs((bid_depth - ask_depth) / near_depth)
    concentration = np.log1p(far_notional) - np.log1p(near_notional)
    descriptors = np.column_stack((thinness, absolute_imbalance, concentration))
    if not np.all(np.isfinite(descriptors)):
        raise ValueError("depth-stress descriptors are non-finite")
    return descriptors


def _descriptor_matrix(
    descriptors: np.ndarray, *, allow_nonfinite: bool = False
) -> np.ndarray:
    """Admit exact native descriptors before fitting or classification.

    Args:
        descriptors: Actual unmasked row-by-descriptor numerical matrix.
        allow_nonfinite: Preserve nonfinite rows for explicit fail-closed classification.

    Returns:
        Exact Float64 descriptor matrix in registered column order.

    Raises:
        ValueError: Shape, native dtype, finite policy or numeric identity differs.
    """
    label = "depth-stress descriptor matrix is invalid"
    native = _real_numeric_array(descriptors, 2, label)
    if native.shape[1] != len(DEPTH_STRESS_DESCRIPTOR_NAMES):
        raise ValueError(label)
    if allow_nonfinite:
        # Explicit nonfinite floating rows remain available for the existing
        # fail-closed state policy; finite values cannot silently narrow.
        if native.dtype.kind == "f" and native.itemsize <= 8:
            return np.asarray(native, dtype=np.float64)
        if native.dtype.kind == "f":
            finite = np.isfinite(native)
            _exact_float64_vector(native[finite], label)
            with np.errstate(over="ignore", invalid="ignore"):
                return np.asarray(native, dtype=np.float64)
    return _exact_float64_vector(native.reshape(-1), label).reshape(native.shape)


def fit_depth_stress_thresholds(
    descriptors: np.ndarray,
    fit_rows: Sequence[int] | np.ndarray,
) -> DepthStressThresholds:
    """Fit the state encoder on explicitly supplied historical rows only.

    Args:
        descriptors: Finite row-by-descriptor matrix in registered order.
        fit_rows: Unique historical row indexes (at least 30).

    Returns:
        Upper-tercile thresholds with fitted-row count and exact fit fingerprint.

    Raises:
        ValueError: Descriptor matrix or fitting population is invalid.
    """

    matrix = _descriptor_matrix(descriptors)
    indexes = _row_indexes(
        fit_rows,
        rows=len(matrix),
        label="threshold-fit",
        minimum=30,
    )
    selected = np.ascontiguousarray(matrix[indexes], dtype="<f8")
    with np.errstate(over="ignore", invalid="ignore"):
        thresholds = np.quantile(selected, 2.0 / 3.0, axis=0, method="linear")
    _require_finite_values(thresholds, "depth-stress derived thresholds are non-finite")
    digest = hashlib.sha256()
    digest.update(b"depth-stress-threshold-fit-v1\x00")
    digest.update(np.asarray(selected.shape, dtype="<i8").tobytes())
    target = np.dtype("<f8")
    _write_little_endian_values(digest, selected, target, normalize_nan=False)
    _write_little_endian_values(digest, thresholds, target, normalize_nan=False)
    return DepthStressThresholds(
        descriptor_names=DEPTH_STRESS_DESCRIPTOR_NAMES,
        upper_tercile=tuple(float(value) for value in thresholds),
        fitted_rows=len(indexes),
        fit_fingerprint=digest.hexdigest(),
    )


def assign_depth_stress_states(
    descriptors: np.ndarray,
    thresholds: DepthStressThresholds,
    *,
    fail_closed: bool = True,
) -> np.ndarray:
    """Map zero, one, or at least two severe descriptors to three states.

    Args:
        descriptors: Row-by-descriptor matrix in threshold order.
        thresholds: Previously fitted historical thresholds.
        fail_closed: Map nonfinite rows to stressed state when true; otherwise
            reject them.

    Returns:
        Int8 vector of calm (0), mixed (1), or stressed (2) state codes.

    Raises:
        ValueError: Descriptor shape or finite-row policy is invalid.
    """

    if type(fail_closed) is not bool:
        raise ValueError("fail_closed must be a boolean")
    if not isinstance(thresholds, DepthStressThresholds):
        raise ValueError("depth-stress thresholds must be registered")
    matrix = _descriptor_matrix(descriptors, allow_nonfinite=True)
    finite = np.all(np.isfinite(matrix), axis=1)
    if not fail_closed and not np.all(finite):
        raise ValueError("depth-stress descriptors contain non-finite values")
    output = np.full(len(matrix), 2, dtype=np.int8)
    if np.any(finite):
        severe_count = np.sum(
            matrix[finite] >= np.asarray(thresholds.upper_tercile, dtype=np.float64),
            axis=1,
        )
        output[finite] = np.minimum(severe_count, 2).astype(np.int8)
    return output


def fit_depth_transition_probabilities(
    pre_states: Sequence[int] | np.ndarray,
    post_states: Sequence[int] | np.ndarray,
    *,
    rows: Sequence[int] | np.ndarray | None = None,
    alpha: float = 1.0,
    condition_on_pre_state: bool = True,
) -> np.ndarray:
    """Fit a Dirichlet-smoothed marginal or conditional transition baseline.

    Args:
        pre_states: Aligned pre-observation state codes 0 through 2.
        post_states: Aligned outcome state codes 0 through 2.
        rows: Optional exact fitting row indexes; otherwise use all rows.
        alpha: Positive Dirichlet pseudocount per state.
        condition_on_pre_state: Fit separate conditional transition rows rather
            than repeating the common outcome marginal.

    Returns:
        Float64 3-by-3 probability matrix indexed by pre- and post-state.

    Raises:
        ValueError: States, row indexes, smoothing or probabilities are invalid.
    """

    pre = _state_array(pre_states, label="pre")
    post = _state_array(post_states, label="post")
    if (
        pre.shape != post.shape
        or not _finite_native_float64_number(alpha)
        or alpha <= 0.0
        or type(condition_on_pre_state) is not bool
    ):
        raise ValueError("depth-stress transition inputs are invalid")
    if rows is not None:
        indexes = _row_indexes(rows, rows=len(pre), label="transition-fit")
        pre, post = pre[indexes], post[indexes]
    smoothing = float(alpha)
    counts = np.full((_STATE_COUNT, _STATE_COUNT), smoothing, dtype=np.float64)
    # For exactly representable integer increments, one integer count
    # gives the same float64 result as the prior ordered unit additions.
    # Retain those unit additions for fractional or very large smoothing.
    exact_counts = smoothing.is_integer() and int(smoothing) + len(post) <= 2**53
    if condition_on_pre_state:
        if exact_counts:
            cells = pre * _STATE_COUNT + post
            counts += np.bincount(cells, minlength=_STATE_COUNT**2).reshape(
                counts.shape
            )
        else:
            np.add.at(counts, (pre, post), 1.0)
    else:
        marginal = np.full(_STATE_COUNT, smoothing, dtype=np.float64)
        if exact_counts:
            marginal += np.bincount(post, minlength=_STATE_COUNT)
        else:
            np.add.at(marginal, post, 1.0)
        counts[:] = marginal
    with np.errstate(over="ignore", invalid="ignore"):
        totals = np.sum(counts, axis=1, keepdims=True)
    _require_finite_values(totals, "depth-stress transition totals are non-finite")
    probabilities = counts / totals
    return _probability_matrix(probabilities, rows=_STATE_COUNT)


def predict_depth_transition_probabilities(
    transition_probabilities: np.ndarray,
    pre_states: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Select fitted transition probabilities for observed pre-state codes.

    Args:
        transition_probabilities: Normalized 3-by-3 conditional probability matrix.
        pre_states: Observed pre-state codes 0 through 2.

    Returns:
        Float64 probability matrix with one observation per row and three
        outcome-state columns.

    Raises:
        ValueError: State codes or probability matrix are invalid.
    """

    pre = _state_array(pre_states, label="pre")
    matrix = _probability_matrix(transition_probabilities, rows=_STATE_COUNT)
    return np.asarray(matrix[pre], dtype=np.float64)


def depth_stress_metrics(
    post_states: Sequence[int] | np.ndarray,
    probabilities: np.ndarray,
) -> DepthStressMetrics:
    """Summarize proper scores and stressed-state classification diagnostics.

    Args:
        post_states: Observed outcome-state codes 0 through 2.
        probabilities: Aligned normalized three-class probability matrix.

    Returns:
        Dimensionless mean losses, accuracy, stressed prevalence, mean
        stressed-state probability and row count.

    Raises:
        ValueError: Outcome states, probability rows or computed metrics are invalid.
    """

    metrics, _ = _depth_stress_metrics_and_losses(post_states, probabilities)
    return metrics


def _depth_stress_metrics_and_losses(
    post_states: Sequence[int] | np.ndarray, probabilities: np.ndarray
) -> tuple[DepthStressMetrics, dict[str, np.ndarray]]:
    """Compute exact multiclass metrics and paired losses from one admission.

    Args:
        post_states: Observed state codes 0 through 2.
        probabilities: Aligned normalized three-class probabilities.

    Returns:
        Pooled metrics and the exact per-row loss vectors used to compute them.

    Raises:
        ValueError: State or probability population or aggregate is invalid.
    """
    post = _state_array(post_states, label="post")
    predicted = _probability_matrix(probabilities, rows=len(post))
    losses = _depth_stress_loss_rows_admitted(post, predicted)
    stress_actual = (post == 2).astype(np.float64)
    stress_probability = predicted[:, 2]
    metrics = DepthStressMetrics(
        rows=len(post),
        negative_log_likelihood=float(np.mean(losses["negative_log_likelihood"])),
        multiclass_brier=float(np.mean(losses["multiclass_brier"])),
        stressed_brier=float(np.mean(losses["stressed_brier"])),
        accuracy=float(np.mean(np.argmax(predicted, axis=1) == post)),
        stressed_prevalence=float(np.mean(stress_actual)),
        mean_predicted_stress_probability=float(np.mean(stress_probability)),
    )
    if not all(math.isfinite(value) for value in asdict(metrics).values()):
        raise ValueError("depth-stress metrics are non-finite")
    return metrics, losses


def depth_stress_loss_rows(
    post_states: Sequence[int] | np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return paired proper-score losses without reducing away time blocks.

    Args:
        post_states: Observed outcome-state codes 0 through 2.
        probabilities: Aligned normalized three-class probability matrix.

    Returns:
        Dictionary of per-row negative log likelihood, multiclass Brier
        and stressed-state Brier losses.

    Raises:
        ValueError: Outcome states or probability rows are invalid.
    """

    post = _state_array(post_states, label="post")
    predicted = _probability_matrix(probabilities, rows=len(post))
    return _depth_stress_loss_rows_admitted(post, predicted)


def _depth_stress_loss_rows_admitted(
    post: np.ndarray, predicted: np.ndarray
) -> dict[str, np.ndarray]:
    """Calculate per-row losses on one admitted multiclass population.

    Args:
        post: Admitted observed state codes.
        predicted: Aligned normalized three-class probabilities.

    Returns:
        Exact per-row negative log likelihood and Brier losses.
    """
    selected = np.clip(predicted[np.arange(len(post)), post], _PROBABILITY_FLOOR, 1.0)
    one_hot = np.eye(_STATE_COUNT, dtype=np.float64)[post]
    stress_actual = (post == 2).astype(np.float64)
    return {
        "negative_log_likelihood": -np.log(selected),
        "multiclass_brier": np.sum((predicted - one_hot) ** 2, axis=1),
        "stressed_brier": (predicted[:, 2] - stress_actual) ** 2,
    }


def _admit_depth_stress_fit_controls(
    compute_backend: str, maximum_iterations: int, seed: int
) -> None:
    """Validate native classifier controls without resolving a compute backend.

    Args:
        compute_backend: Nonempty registered native backend request.
        maximum_iterations: Exact boosting-round limit from 32 through 2048.
        seed: Signed 32-bit base seed with space for three derived seeds.

    Raises:
        ValueError: A backend, iteration or seed control is invalid.
    """
    if (
        type(compute_backend) is not str
        or compute_backend.strip().lower() not in SUPPORTED_COMPUTE_BACKENDS
    ):
        raise ValueError("depth-stress compute backend is invalid")
    if type(maximum_iterations) is not int or not 32 <= maximum_iterations <= 2_048:
        raise ValueError("maximum_iterations must be a native integer in [32, 2048]")
    if (
        type(seed) is not int
        or not _MINIMUM_LIGHTGBM_INT <= seed <= _MAXIMUM_LIGHTGBM_INT - 3
    ):
        raise ValueError(
            "depth-stress seed must be a native signed 32-bit seed with derived seed space"
        )


def train_depth_stress_challenger(
    features: np.ndarray,
    post_states: Sequence[int] | np.ndarray,
    *,
    train_rows: Sequence[int] | np.ndarray,
    tuning_rows: Sequence[int] | np.ndarray,
    feature_names: Sequence[str],
    compute_backend: str = "auto",
    seed: int = 20260717,
    maximum_iterations: int = 256,
) -> DepthStressModelArtifact:
    """Fit a bounded shallow classifier with no execution authority.

    Args:
        features: Finite row-by-feature training matrix.
        post_states: Aligned observed post-state codes.
        train_rows: Unique training row indexes (at least 90; all states).
        tuning_rows: Disjoint tuning row indexes (at least 30).
        feature_names: Ordered, unique names matching the feature columns.
        compute_backend: Requested LightGBM backend.
        seed: Base training seed.
        maximum_iterations: Boosting-round limit from 32 through 2048.

    Returns:
        Research-only serialized multiclass classifier with verified digest,
        measured backend identity and early-stopping evidence.

    Raises:
        ValueError: Training population, feature contract or reloaded model is invalid.
    """

    _admit_depth_stress_fit_controls(compute_backend, maximum_iterations, seed)
    admitted = _real_numeric_array(features, 2, "depth-stress model matrix is invalid")
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = np.asarray(admitted, dtype=np.float32)
    labels = _state_array(post_states, label="post")
    if not isinstance(feature_names, Sequence) or isinstance(
        feature_names, (str, bytes, bytearray)
    ):
        raise ValueError("depth-stress model feature names are invalid")
    names = tuple(feature_names)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != len(labels)
        or matrix.shape[1] != len(names)
        or not names
        or any(
            type(name) is not str or not name or name.strip() != name for name in names
        )
        or len(set(names)) != len(names)
        or not np.all(np.isfinite(matrix))
    ):
        raise ValueError("depth-stress model matrix is invalid")
    train = _row_indexes(train_rows, rows=len(matrix), label="training", minimum=90)
    tuning = _row_indexes(tuning_rows, rows=len(matrix), label="tuning", minimum=30)
    if np.intersect1d(train, tuning).size:
        raise ValueError("depth-stress training and tuning rows overlap")
    if len(np.unique(labels[train])) != _STATE_COUNT:
        raise ValueError("depth-stress training requires all states")
    iterations = maximum_iterations
    backend, backend_kind, backend_device = lightgbm_backend_parameters(
        compute_backend,
        seed,
        reproducible=True,
    )
    parameters = {
        **backend,
        "objective": "multiclass",
        "metric": "multi_logloss",
        "num_class": _STATE_COUNT,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": max(24, min(256, len(train) // 100)),
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l1": 0.01,
        "lambda_l2": 0.10,
        "max_bin": 127,
    }
    model = lgb.train(
        parameters,
        lgb.Dataset(matrix[train], label=labels[train], free_raw_data=False),
        num_boost_round=iterations,
        valid_sets=[lgb.Dataset(matrix[tuning], label=labels[tuning], reference=None)],
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
    )
    best_iteration = int(model.best_iteration or iterations)
    model_string = model.model_to_string(num_iteration=best_iteration)
    try:
        reloaded = lgb.Booster(model_str=model_string)
    except LightGBMError as exc:
        raise ValueError("serialized depth-stress model could not be reloaded") from exc
    probabilities = np.asarray(
        reloaded.predict(matrix[tuning], num_iteration=best_iteration),
        dtype=np.float64,
    )
    _probability_matrix(probabilities, rows=len(tuning))
    contract = {
        "schema_version": DEPTH_STRESS_MODEL_SCHEMA_VERSION,
        "model_family": "lightgbm_shallow_multiclass",
        "trading_authority": False,
        "profitability_claim": False,
        "feature_names": list(names),
        "backend_kind": backend_kind,
        "backend_device": backend_device,
        "lightgbm_version": str(lgb.__version__),
        "seed": seed,
        "training_rows": len(train),
        "tuning_rows": len(tuning),
        "best_iteration": best_iteration,
    }
    return DepthStressModelArtifact(
        schema_version=DEPTH_STRESS_MODEL_SCHEMA_VERSION,
        model_family="lightgbm_shallow_multiclass",
        trading_authority=False,
        profitability_claim=False,
        feature_names=names,
        backend_kind=backend_kind,
        backend_device=backend_device,
        lightgbm_version=str(lgb.__version__),
        seed=seed,
        training_rows=len(train),
        tuning_rows=len(tuning),
        best_iteration=best_iteration,
        model_sha256=_serialized_model_sha256(contract, model_string),
        model_string=model_string,
    )


def predict_depth_stress_challenger(
    artifact: DepthStressModelArtifact,
    features: np.ndarray,
) -> np.ndarray:
    """Reconstruct the validated classifier and score a fixed feature population.

    Args:
        artifact: Digest-bound research-only depth stress classifier.
        features: Finite row-by-feature matrix in artifact feature order.

    Returns:
        Normalized float64 row-by-three outcome probability matrix.

    Raises:
        ValueError: Artifact, feature matrix or resulting probabilities are invalid.
    """

    artifact.validate()
    admitted = _real_numeric_array(
        features, 2, "depth-stress prediction matrix is invalid"
    )
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = np.asarray(admitted, dtype=np.float32)
    if (
        matrix.ndim != 2
        or matrix.shape[1] != len(artifact.feature_names)
        or not np.all(np.isfinite(matrix))
    ):
        raise ValueError("depth-stress prediction matrix is invalid")
    try:
        model = lgb.Booster(model_str=artifact.model_string)
    except LightGBMError as exc:
        raise ValueError("depth-stress model could not be loaded") from exc
    probabilities = np.asarray(
        model.predict(matrix, num_iteration=artifact.best_iteration),
        dtype=np.float64,
    )
    return _probability_matrix(probabilities, rows=len(matrix))


__all__ = [
    "DEPTH_STRESS_DESCRIPTOR_NAMES",
    "DEPTH_STRESS_MODEL_SCHEMA_VERSION",
    "DEPTH_STRESS_STATE_NAMES",
    "DepthStressMetrics",
    "DepthStressModelArtifact",
    "DepthStressThresholds",
    "assign_depth_stress_states",
    "depth_stress_loss_rows",
    "depth_stress_metrics",
    "fit_depth_stress_thresholds",
    "fit_depth_transition_probabilities",
    "orient_depth_stress_descriptors",
    "predict_depth_stress_challenger",
    "predict_depth_transition_probabilities",
    "train_depth_stress_challenger",
]
