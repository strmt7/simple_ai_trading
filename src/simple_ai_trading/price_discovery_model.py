"""Frozen walk-forward LightGBM models for the Round 72 viability screen."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize_scalar

from .array_contract import (
    _exact_float64_vector,
    _finite_native_float64_number,
    _write_sized_little_endian_array,
)
from .json_contract import _is_native_sha256 as _is_sha256
from .json_contract import canonical_json_sha256 as _canonical_sha256
from .json_contract import canonical_json_text as _canonical_json
from .compute import SUPPORTED_COMPUTE_BACKENDS
from .lightgbm_backend import (
    SUPPORTED_LIGHTGBM_BACKEND_KINDS,
    lightgbm_backend_parameters,
)
from .price_discovery_dataset import (
    PriceDiscoveryDatasetBundle,
    PriceDiscoverySymbolDataset,
    _month_ordinal,
)
from .price_discovery_spec import (
    ANCHOR_SECOND_OFFSET,
    ANCHOR_SPACING_SECONDS,
    FEATURE_LAYERS,
    HORIZONS_SECONDS,
    PRIMARY_ENTRY_DELAY_SECONDS,
    PRIMARY_LOSS_METRICS,
    ROUND72_IMPLEMENTATION_SCHEMA,
    _registered_model_parameters,
    _ROUND72_SEED as ROUND72_SEED,
    layer_feature_names,
    load_round72_implementation,
)
from .spot_perpetual_flow import FLOW_SYMBOLS


PRICE_DISCOVERY_MODEL_RUN_SCHEMA = "round-072-price-discovery-model-run-v1"
PRICE_DISCOVERY_HEADS = tuple(PRIMARY_LOSS_METRICS)
PRIMARY_FEATURE_LAYERS = ("perpetual_only", "spot_perpetual")
_PROBABILITY_EPSILON = 1e-6
_ProgressCallback = Callable[[str, Mapping[str, object]], None]


def _array_digest(digest, value: np.ndarray) -> None:
    """Write the retained raw prediction array identity in bounded chunks.

    Args:
        digest: Existing SHA-256 writer.
        value: Numerical prediction array with its original storage bits.
    """
    _write_sized_little_endian_array(digest, value, normalize_nan=False)


def _readonly(value: np.ndarray, dtype) -> np.ndarray:
    output = np.ascontiguousarray(value, dtype=dtype)
    output.setflags(write=False)
    return output


@dataclass(frozen=True)
class PriceDiscoveryFold:
    fold: int
    training_start_month: int
    training_end_month: int
    tuning_start_month: int
    tuning_end_month: int
    test_start_month: int
    test_end_month: int

    def validate(self) -> None:
        """Verify the registered expanding training and six-month evaluation fold.

        Raises:
            ValueError: The fold number, calendar chronology or role widths differ
                from the frozen six-fold contract.
        """

        fields = (
            self.fold,
            self.training_start_month,
            self.training_end_month,
            self.tuning_start_month,
            self.tuning_end_month,
            self.test_start_month,
            self.test_end_month,
        )
        if (
            any(type(value) is not int for value in fields)
            or not 1 <= self.fold <= 6
            or self.training_start_month != _month_ordinal("2020-10")
            or self.training_end_month + 1 != self.tuning_start_month
            or self.tuning_end_month + 1 != self.test_start_month
            or self.training_end_month < self.training_start_month
            or self.training_end_month - self.training_start_month + 1
            != 24 + (self.fold - 1) * 6
            or self.tuning_end_month - self.tuning_start_month != 5
            or self.test_end_month - self.test_start_month != 5
        ):
            raise ValueError("Round 72 rolling fold is invalid")


@dataclass(frozen=True)
class PriceDiscoveryRoleIndices:
    training: np.ndarray
    tuning: np.ndarray
    test: np.ndarray
    stress_test: np.ndarray

    def validate(self, rows: int) -> None:
        """Verify aligned, increasing indexes for the four retained role populations.

        Args:
            rows: Number of rows in the source symbol dataset.

        Raises:
            ValueError: A role is empty, mutable, coercive, out of bounds, unordered,
                or the chronological training, tuning, primary or stress test roles overlap.
        """

        arrays = (self.training, self.tuning, self.test, self.stress_test)
        if (
            type(rows) is not int
            or rows <= 0
            or any(
                not isinstance(value, np.ndarray)
                or isinstance(value, np.ma.MaskedArray)
                or value.ndim != 1
                or value.dtype != np.int64
                or value.flags.writeable
                or len(value) == 0
                or value[0] < 0
                or value[-1] >= rows
                or np.any(np.diff(value) <= 0)
                for value in arrays
            )
        ):
            raise ValueError("Round 72 role indexes are invalid")
        if (
            self.training[-1] >= self.tuning[0]
            or self.tuning[-1] >= self.test[0]
            or self.tuning[-1] >= self.stress_test[0]
        ):
            raise ValueError("Round 72 chronological roles overlap")


@dataclass(frozen=True)
class PriceDiscoveryFoldPrediction:
    symbol: str
    horizon_seconds: int
    feature_layer: str
    head: str
    fold: int
    feature_count: int
    training_rows: int
    tuning_rows: int
    test_rows: int
    stress_test_rows: int
    training_positive_rows: int
    training_negative_rows: int
    training_prevalence: float
    training_mean_target_bps: float
    best_iteration: int
    calibration_value: float
    calibration_retained: bool
    tuning_loss_before_calibration: float
    tuning_loss_after_calibration: float
    model_bytes: int
    model_sha256: str
    reload_max_absolute_prediction_difference: float
    backend_requested: str
    backend_kind: str
    backend_device: str
    lightgbm_version: str
    anchor_second_ms: np.ndarray
    utc_day: np.ndarray
    primary_target: np.ndarray
    primary_prediction: np.ndarray
    stress_anchor_second_ms: np.ndarray
    stress_utc_day: np.ndarray
    stress_target: np.ndarray
    stress_prediction: np.ndarray
    prediction_sha256: str
    profitability_claim: bool = False
    execution_or_fill_claim: bool = False
    trading_authority: bool = False

    def validate(self) -> None:
        """Verify a retained out-of-sample prediction block and exact identity.

        Raises:
            ValueError: The model, backend, calibration, ordered population, aligned
                immutable prediction vectors, authority flags or fingerprint differ.
        """

        counts = (
            self.horizon_seconds,
            self.fold,
            self.feature_count,
            self.training_rows,
            self.tuning_rows,
            self.test_rows,
            self.stress_test_rows,
            self.training_positive_rows,
            self.training_negative_rows,
            self.best_iteration,
            self.model_bytes,
        )
        metrics = (
            self.training_prevalence,
            self.training_mean_target_bps,
            self.calibration_value,
            self.tuning_loss_before_calibration,
            self.tuning_loss_after_calibration,
            self.reload_max_absolute_prediction_difference,
        )
        names = (
            self.symbol,
            self.feature_layer,
            self.head,
            self.backend_requested,
            self.backend_kind,
            self.backend_device,
            self.lightgbm_version,
        )
        if (
            any(type(value) is not int or not 0 < value < 2**63 for value in counts)
            or not all(_finite_native_float64_number(value) for value in metrics)
            or any(type(value) is not str or not value.strip() for value in names)
            or self.feature_layer not in FEATURE_LAYERS
            or type(self.calibration_retained) is not bool
            or not _is_sha256(self.model_sha256)
            or not _is_sha256(self.prediction_sha256)
            or self.profitability_claim is not False
            or self.execution_or_fill_claim is not False
            or self.trading_authority is not False
        ):
            raise ValueError("Round 72 fold prediction native metadata differs")
        primary_shape = (self.test_rows,)
        stress_shape = (self.stress_test_rows,)
        arrays = (
            (self.anchor_second_ms, primary_shape, np.int64),
            (self.utc_day, primary_shape, np.int32),
            (self.primary_target, primary_shape, np.float64),
            (self.primary_prediction, primary_shape, np.float64),
            (self.stress_anchor_second_ms, stress_shape, np.int64),
            (self.stress_utc_day, stress_shape, np.int32),
            (self.stress_target, stress_shape, np.float64),
            (self.stress_prediction, stress_shape, np.float64),
        )
        expected_width = len(layer_feature_names(self.feature_layer))
        if (
            self.symbol not in FLOW_SYMBOLS
            or self.horizon_seconds not in HORIZONS_SECONDS
            or self.head not in PRICE_DISCOVERY_HEADS
            or not 1 <= self.fold <= 6
            or self.feature_count != expected_width
            or self.training_positive_rows + self.training_negative_rows
            != self.training_rows
            or not 0.0 < self.training_prevalence < 1.0
            or self.training_prevalence
            != self.training_positive_rows / self.training_rows
            or not (
                0.25 <= self.calibration_value <= 4.0
                if self.head == "binary_direction"
                else 0.0 <= self.calibration_value <= 4.0
            )
            or min(
                self.tuning_loss_before_calibration, self.tuning_loss_after_calibration
            )
            < 0.0
            or (
                self.tuning_loss_before_calibration - self.tuning_loss_after_calibration
                <= 1e-12
                if self.calibration_retained
                else self.calibration_value != 1.0
                or self.tuning_loss_before_calibration
                != self.tuning_loss_after_calibration
            )
            or not 0.0 <= self.reload_max_absolute_prediction_difference <= 1e-12
            or self.backend_kind not in SUPPORTED_LIGHTGBM_BACKEND_KINDS
            or any(
                not isinstance(value, np.ndarray)
                or isinstance(value, np.ma.MaskedArray)
                or value.shape != shape
                or value.dtype != dtype
                or value.flags.writeable
                or not np.all(np.isfinite(value))
                for value, shape, dtype in arrays
            )
            or any(
                np.any(clock < 0)
                or np.any(clock > 253_402_300_798_999)
                or np.any(np.diff(clock) <= 0)
                or np.any(
                    clock % (ANCHOR_SPACING_SECONDS * 1_000)
                    != ANCHOR_SECOND_OFFSET * 1_000
                )
                for clock in (self.anchor_second_ms, self.stress_anchor_second_ms)
            )
            or not np.array_equal(self.utc_day, self.anchor_second_ms // 86_400_000)
            or not np.array_equal(
                self.stress_utc_day,
                self.stress_anchor_second_ms // 86_400_000,
            )
            or self.prediction_sha256 != _prediction_sha256(self)
        ):
            raise ValueError("Round 72 fold prediction is invalid")
        if self.head == "binary_direction" and (
            np.any((self.primary_target != 0.0) & (self.primary_target != 1.0))
            or np.any((self.stress_target != 0.0) & (self.stress_target != 1.0))
            or np.any(
                (self.primary_prediction < _PROBABILITY_EPSILON)
                | (self.primary_prediction > 1.0 - _PROBABILITY_EPSILON)
            )
            or np.any(
                (self.stress_prediction < _PROBABILITY_EPSILON)
                | (self.stress_prediction > 1.0 - _PROBABILITY_EPSILON)
            )
        ):
            raise ValueError("Round 72 binary prediction values are invalid")


@dataclass(frozen=True)
class PriceDiscoveryPredictionRun:
    schema_version: str
    implementation_sha256: str
    dataset_bundle_sha256: str
    feature_layers: tuple[str, ...]
    backend_requested: str
    backend_kind: str
    backend_device: str
    lightgbm_version: str
    blocks: tuple[PriceDiscoveryFoldPrediction, ...]
    run_sha256: str
    profitability_claim: bool = False
    execution_or_fill_claim: bool = False
    trading_authority: bool = False

    def validate(self) -> None:
        """Verify complete ordered fold predictions and the research run fingerprint.

        Raises:
            ValueError: Run schema, layers, population, backend, authority, block
                evidence or canonical run identity differs.
        """

        backend_names = (
            self.backend_requested,
            self.backend_kind,
            self.backend_device,
            self.lightgbm_version,
        )
        if (
            type(self.schema_version) is not str
            or self.schema_version != PRICE_DISCOVERY_MODEL_RUN_SCHEMA
            or not _is_sha256(self.implementation_sha256)
            or not _is_sha256(self.dataset_bundle_sha256)
            or not _is_sha256(self.run_sha256)
            or type(self.feature_layers) is not tuple
            or not self.feature_layers
            or any(
                type(layer) is not str or layer not in FEATURE_LAYERS
                for layer in self.feature_layers
            )
            or len(set(self.feature_layers)) != len(self.feature_layers)
            or tuple(sorted(self.feature_layers, key=FEATURE_LAYERS.index))
            != self.feature_layers
            or (
                "cross_asset" in self.feature_layers
                and self.feature_layers != ("cross_asset",)
            )
            or any(
                type(value) is not str or not value.strip() for value in backend_names
            )
            or self.backend_kind not in SUPPORTED_LIGHTGBM_BACKEND_KINDS
            or type(self.blocks) is not tuple
            or any(
                not isinstance(block, PriceDiscoveryFoldPrediction)
                for block in self.blocks
            )
            or self.profitability_claim is not False
            or self.execution_or_fill_claim is not False
            or self.trading_authority is not False
        ):
            raise ValueError("Round 72 model run native metadata differs")
        expected = tuple(
            (symbol, horizon, layer, head, fold)
            for symbol in FLOW_SYMBOLS
            for horizon in HORIZONS_SECONDS
            for layer in self.feature_layers
            for head in PRICE_DISCOVERY_HEADS
            for fold in range(1, 7)
        )
        observed = tuple(
            (
                block.symbol,
                block.horizon_seconds,
                block.feature_layer,
                block.head,
                block.fold,
            )
            for block in self.blocks
        )
        if observed != expected or any(
            block.backend_requested != self.backend_requested
            or block.backend_kind != self.backend_kind
            or block.backend_device != self.backend_device
            or block.lightgbm_version != self.lightgbm_version
            for block in self.blocks
        ):
            raise ValueError("Round 72 model run contract is invalid")
        for block in self.blocks:
            block.validate()
        if self.run_sha256 != _run_sha256(self):
            raise ValueError("Round 72 model run fingerprint differs")


def _prediction_sha256(value: PriceDiscoveryFoldPrediction) -> str:
    digest = hashlib.sha256()
    metadata = {
        key: item
        for key, item in value.__dict__.items()
        if not isinstance(item, np.ndarray) and key != "prediction_sha256"
    }
    digest.update(_canonical_json(metadata).encode("ascii"))
    for array in (
        value.anchor_second_ms,
        value.utc_day,
        value.primary_target,
        value.primary_prediction,
        value.stress_anchor_second_ms,
        value.stress_utc_day,
        value.stress_target,
        value.stress_prediction,
    ):
        _array_digest(digest, array)
    return digest.hexdigest()


def _run_fingerprint(
    *,
    schema_version: str,
    implementation_sha256: str,
    dataset_bundle_sha256: str,
    feature_layers: tuple[str, ...],
    backend_requested: str,
    backend_kind: str,
    backend_device: str,
    lightgbm_version: str,
    block_sha256: list[str],
    claims: dict[str, bool],
) -> str:
    """Serialize the registered model-run identity from retained evidence.

    Args:
        schema_version: Registered prediction run schema.
        implementation_sha256: Frozen implementation identity.
        dataset_bundle_sha256: Bound dataset bundle identity.
        feature_layers: Exact ordered feature layer tuple.
        backend_requested: Requested model backend.
        backend_kind: Resolved registered backend kind.
        backend_device: Actual selected backend device.
        lightgbm_version: Retained model library version.
        block_sha256: Ordered prediction block identities.
        claims: Retained non-authoritative run declarations.

    Returns:
        Canonical prediction-run SHA-256 fingerprint.
    """
    return _canonical_sha256(
        {
            "schema_version": schema_version,
            "implementation_sha256": implementation_sha256,
            "dataset_bundle_sha256": dataset_bundle_sha256,
            "feature_layers": list(feature_layers),
            "backend_requested": backend_requested,
            "backend_kind": backend_kind,
            "backend_device": backend_device,
            "lightgbm_version": lightgbm_version,
            "block_sha256": block_sha256,
            "claims": claims,
        }
    )


def _run_sha256(value: PriceDiscoveryPredictionRun) -> str:
    return _run_fingerprint(
        schema_version=value.schema_version,
        implementation_sha256=value.implementation_sha256,
        dataset_bundle_sha256=value.dataset_bundle_sha256,
        feature_layers=value.feature_layers,
        backend_requested=value.backend_requested,
        backend_kind=value.backend_kind,
        backend_device=value.backend_device,
        lightgbm_version=value.lightgbm_version,
        block_sha256=[block.prediction_sha256 for block in value.blocks],
        claims={
            "profitability": value.profitability_claim,
            "execution_or_fill": value.execution_or_fill_claim,
            "trading_authority": value.trading_authority,
        },
    )


def load_price_discovery_folds(
    implementation_path: str | Path,
) -> tuple[dict[str, object], tuple[PriceDiscoveryFold, ...]]:
    """Load the exact registered implementation and its six chronological folds.

    Args:
        implementation_path: Location of the frozen Round 72 implementation JSON.

    Returns:
        Validated implementation mapping and ordered immutable fold definitions.

    Raises:
        ValueError: Implementation or fold fields differ from the frozen contract.
        OSError: The implementation file cannot be read.
    """

    implementation = load_round72_implementation(implementation_path)
    if implementation.get("schema_version") != ROUND72_IMPLEMENTATION_SCHEMA:
        raise ValueError("Round 72 implementation schema differs")
    split = implementation.get("split_contract")
    if not isinstance(split, dict) or not isinstance(split.get("folds"), list):
        raise ValueError("Round 72 split contract is missing")
    folds: list[PriceDiscoveryFold] = []
    for expected_fold, raw in enumerate(split["folds"], start=1):
        if not isinstance(raw, dict):
            raise ValueError("Round 72 fold entry is invalid")
        try:
            training = raw["training_months"]
            tuning = raw["tuning_months"]
            test = raw["test_months"]
            if any(
                not isinstance(value, list) or len(value) != 2
                for value in (training, tuning, test)
            ):
                raise ValueError("Round 72 fold range is invalid")
            fold = PriceDiscoveryFold(
                fold=raw["fold"],
                training_start_month=_month_ordinal(training[0]),
                training_end_month=_month_ordinal(training[1]),
                tuning_start_month=_month_ordinal(tuning[0]),
                tuning_end_month=_month_ordinal(tuning[1]),
                test_start_month=_month_ordinal(test[0]),
                test_end_month=_month_ordinal(test[1]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Round 72 fold fields are invalid") from exc
        fold.validate()
        if fold.fold != expected_fold:
            raise ValueError("Round 72 fold order differs")
        training_count = raw.get("training_month_count")
        if (
            type(training_count) is not int
            or training_count != 24 + (fold.fold - 1) * 6
        ):
            raise ValueError("Round 72 training-month count differs")
        folds.append(fold)
    if len(folds) != 6 or folds[-1].test_end_month != _month_ordinal("2026-03"):
        raise ValueError("Round 72 fold set differs")
    return implementation, tuple(folds)


def build_price_discovery_roles(
    dataset: PriceDiscoverySymbolDataset,
    fold: PriceDiscoveryFold,
    *,
    horizon_seconds: int,
) -> PriceDiscoveryRoleIndices:
    """Construct exact chronological roles and purge labels at role boundaries.

    Args:
        dataset: Validated source-bound symbol dataset.
        fold: Registered expanding training and separate tuning/test months.
        horizon_seconds: Frozen gross-return prediction horizon in seconds.

    Returns:
        Ordered read-only int64 training, tuning, primary test and stress test
        indexes into the same dataset.

    Raises:
        ValueError: Data, fold, horizon, role population or label purge is invalid.
    """

    if type(horizon_seconds) is not int or horizon_seconds not in HORIZONS_SECONDS:
        raise ValueError("Round 72 horizon is not a frozen native integer")
    if not isinstance(fold, PriceDiscoveryFold):
        raise ValueError("Round 72 fold must be a registered PriceDiscoveryFold")
    fold.validate()
    if not isinstance(dataset, PriceDiscoverySymbolDataset):
        raise ValueError("Round 72 roles require a registered symbol dataset")
    dataset.validate()
    horizon_index = HORIZONS_SECONDS.index(horizon_seconds)
    months = dataset.month_ordinal
    training_month = (months >= fold.training_start_month) & (
        months <= fold.training_end_month
    )
    tuning_month = (months >= fold.tuning_start_month) & (
        months <= fold.tuning_end_month
    )
    test_month = (months >= fold.test_start_month) & (months <= fold.test_end_month)
    if not np.any(training_month) or not np.any(tuning_month) or not np.any(test_month):
        raise ValueError("Round 72 fold has an empty calendar role")
    label_available = (
        dataset.anchor_second_ms
        + (PRIMARY_ENTRY_DELAY_SECONDS + horizon_seconds + 1) * 1_000
    )
    first_tuning_available = int(np.min(dataset.available_time_ms[tuning_month]))
    first_test_available = int(np.min(dataset.available_time_ms[test_month]))
    valid = dataset.primary_valid[:, horizon_index]
    stress_valid = dataset.stress_valid[:, horizon_index]
    roles = PriceDiscoveryRoleIndices(
        training=_readonly(
            np.flatnonzero(
                training_month & valid & (label_available < first_tuning_available)
            ),
            np.int64,
        ),
        tuning=_readonly(
            np.flatnonzero(
                tuning_month & valid & (label_available < first_test_available)
            ),
            np.int64,
        ),
        test=_readonly(np.flatnonzero(test_month & valid), np.int64),
        stress_test=_readonly(np.flatnonzero(test_month & stress_valid), np.int64),
    )
    roles.validate(dataset.rows)
    if (
        np.any(label_available[roles.training] >= first_tuning_available)
        or np.any(label_available[roles.tuning] >= first_test_available)
        or not np.all(
            np.isfinite(dataset.primary_target_bps[roles.training, horizon_index])
        )
        or not np.all(
            np.isfinite(dataset.primary_target_bps[roles.tuning, horizon_index])
        )
        or not np.all(
            np.isfinite(dataset.primary_target_bps[roles.test, horizon_index])
        )
        or not np.all(
            np.isfinite(dataset.stress_target_bps[roles.stress_test, horizon_index])
        )
    ):
        raise ValueError("Round 72 role target or purge contract differs")
    return roles


def _admit_binary_forecasts(
    target: np.ndarray, probability: np.ndarray, *, label: str
) -> tuple[np.ndarray, np.ndarray]:
    """Admit exact aligned finite binary outcomes and positive probabilities.

    Args:
        target: Native real binary outcome vector or unmasked boolean vector.
        probability: Native probability estimates within [0, 1].
        label: Caller-supplied validation error message.

    Returns:
        Aligned nonempty float64 outcome and probability vectors.

    Raises:
        ValueError: The vectors, binary outcomes or probabilities are invalid.
    """
    if (
        isinstance(target, np.ndarray)
        and target.ndim == 1
        and target.dtype.kind == "b"
        and not np.ma.is_masked(target)
    ):
        truth = np.asarray(target, dtype=np.float64)
    else:
        truth = _exact_float64_vector(target, label)
    prediction = _exact_float64_vector(probability, label)
    if (
        not truth.size
        or truth.shape != prediction.shape
        or np.any((truth != 0.0) & (truth != 1.0))
        or np.any((prediction < 0.0) | (prediction > 1.0))
    ):
        raise ValueError(label)
    return truth, prediction


def _binary_log_loss_admitted(truth: np.ndarray, probability: np.ndarray) -> float:
    """Compute the unchanged clipped log loss on already admitted vectors.

    Args:
        truth: Aligned finite binary outcomes.
        probability: Aligned admitted positive-class probabilities.

    Returns:
        Dimensionless mean negative log likelihood.
    """
    prediction = np.clip(probability, _PROBABILITY_EPSILON, 1.0 - _PROBABILITY_EPSILON)
    return float(
        -np.mean(truth * np.log(prediction) + (1.0 - truth) * np.log1p(-prediction))
    )


def binary_log_loss(target: np.ndarray, probability: np.ndarray) -> float:
    """Compute mean binary cross-entropy with the registered probability clipping.

    Args:
        target: Nonempty aligned native real or boolean binary outcome vector.
        probability: Aligned native positive-class estimates in [0, 1]; exact
            endpoints are clipped to the registered epsilon interval.

    Returns:
        Dimensionless mean negative log likelihood.

    Raises:
        ValueError: Outcome or probability vectors are invalid.
    """
    truth, prediction = _admit_binary_forecasts(
        target, probability, label="binary log-loss inputs are invalid"
    )
    return _binary_log_loss_admitted(truth, prediction)


def _temperature_scale(probability: np.ndarray, temperature: float) -> np.ndarray:
    clipped = np.clip(
        np.asarray(probability, dtype=np.float64),
        _PROBABILITY_EPSILON,
        1.0 - _PROBABILITY_EPSILON,
    )
    logits = np.log(clipped) - np.log1p(-clipped)
    scaled = logits / float(temperature)
    output = np.empty_like(scaled)
    positive = scaled >= 0.0
    output[positive] = 1.0 / (1.0 + np.exp(-scaled[positive]))
    exponential = np.exp(scaled[~positive])
    output[~positive] = exponential / (1.0 + exponential)
    return np.clip(output, _PROBABILITY_EPSILON, 1.0 - _PROBABILITY_EPSILON)


def fit_binary_temperature(
    probability: np.ndarray,
    target: np.ndarray,
) -> tuple[float, bool, float, float]:
    """Fit the frozen bounded temperature and retain only a real tuning gain.

    Args:
        probability: Positive-class probabilities on the tuning population.
        target: Aligned binary outcomes on the same population.

    Returns:
        Temperature in [0.25, 4], whether calibration is retained, and mean
        log losses before and after calibration. Identity calibration is returned
        if the tuning loss does not improve sufficiently.

    Raises:
        ValueError: Calibration vectors are invalid.
    """

    truth, raw = _admit_binary_forecasts(
        target, probability, label="binary log-loss inputs are invalid"
    )
    before = _binary_log_loss_admitted(truth, raw)
    result = minimize_scalar(
        lambda value: _binary_log_loss_admitted(
            truth, _temperature_scale(raw, float(value))
        ),
        bounds=(0.25, 4.0),
        method="bounded",
        options={"xatol": 1e-6},
    )
    candidate = float(result.x)
    candidate_loss = float(result.fun)
    if (
        result.success
        and math.isfinite(candidate_loss)
        and before - candidate_loss > 1e-12
    ):
        return candidate, True, before, candidate_loss
    return 1.0, False, before, before


def _admit_continuous_forecasts(
    target: np.ndarray, prediction: np.ndarray, *, label: str
) -> tuple[np.ndarray, np.ndarray]:
    """Admit exact aligned finite real continuous forecast vectors.

    Args:
        target: Native observed gross-return vector in basis points.
        prediction: Native aligned forecast vector in basis points.
        label: Caller-supplied validation error message.

    Returns:
        Aligned nonempty float64 observation and forecast vectors.

    Raises:
        ValueError: A vector is empty, nonfinite, misaligned or inexact.
    """
    truth = _exact_float64_vector(target, label)
    forecast = _exact_float64_vector(prediction, label)
    if not truth.size or truth.shape != forecast.shape:
        raise ValueError(label)
    return truth, forecast


def fit_continuous_slope(
    prediction: np.ndarray,
    target: np.ndarray,
) -> tuple[float, bool, float, float]:
    """Fit the frozen nonnegative slope-through-origin calibration.

    Args:
        prediction: Finite tuning gross-return forecasts in basis points.
        target: Aligned finite observed returns in basis points.

    Returns:
        Slope in [0, 4], whether calibration is retained, and mean squared
        error before and after calibration in squared basis points.

    Raises:
        ValueError: Calibration vectors or derived arithmetic are invalid.
    """

    truth, raw = _admit_continuous_forecasts(
        target, prediction, label="continuous calibration inputs are invalid"
    )
    with np.errstate(over="ignore", invalid="ignore"):
        before = float(np.mean(np.square(truth - raw)))
        denominator = float(np.dot(raw, raw))
        numerator = float(np.dot(raw, truth)) if denominator > 0.0 else 0.0
    if not all(math.isfinite(value) for value in (before, denominator, numerator)):
        raise ValueError("continuous calibration arithmetic is non-finite")
    candidate = (
        float(np.clip(numerator / denominator, 0.0, 4.0)) if denominator > 0.0 else 1.0
    )
    with np.errstate(over="ignore", invalid="ignore"):
        after = float(np.mean(np.square(truth - candidate * raw)))
    if math.isfinite(after) and before - after > 1e-12:
        return candidate, True, before, after
    return 1.0, False, before, before


def _target_values(
    dataset: PriceDiscoverySymbolDataset,
    indexes: np.ndarray,
    horizon_index: int,
    *,
    stress: bool,
    head: str,
) -> np.ndarray:
    source = dataset.stress_target_bps if stress else dataset.primary_target_bps
    values = np.asarray(source[indexes, horizon_index], dtype=np.float64)
    if head == "binary_direction":
        values = (values > 0.0).astype(np.float64)
    return values


def _admit_frozen_model_parameters(value: Mapping[str, object]) -> dict[str, object]:
    """Admit the exact native model parameter identity before backend use.

    Args:
        value: Frozen implementation parameter mapping.

    Returns:
        Independent native mapping identical to the registered parameters.

    Raises:
        ValueError: The value differs from the immutable model parameter freeze.
    """
    expected = _registered_model_parameters()
    if not isinstance(value, Mapping):
        raise ValueError("Round 72 model parameters are missing")
    try:
        matches = _canonical_json(dict(value)) == _canonical_json(expected)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Round 72 model parameters are invalid") from exc
    if not matches:
        raise ValueError("Round 72 model parameters differ from the freeze")
    return expected


def _admit_price_model_backend(value: str) -> str:
    """Admit and normalize a registered compute request without probing it.

    Args:
        value: Requested LightGBM compute backend.

    Returns:
        Registered normalized backend identifier.

    Raises:
        ValueError: The requested backend is not a supported native string.
    """
    if (
        type(value) is not str
        or value.strip().lower() not in SUPPORTED_COMPUTE_BACKENDS
    ):
        raise ValueError("Round 72 compute backend is unsupported")
    return value.strip().lower()


def _fit_fold_prediction(
    dataset: PriceDiscoverySymbolDataset,
    fold: PriceDiscoveryFold,
    *,
    horizon_seconds: int,
    feature_layer: str,
    head: str,
    backend_requested: str,
    backend_parameters: Mapping[str, object],
    backend_kind: str,
    backend_device: str,
    model_parameters: Mapping[str, object],
) -> PriceDiscoveryFoldPrediction:
    if type(feature_layer) is not str or feature_layer not in FEATURE_LAYERS:
        raise ValueError("Round 72 feature layer is not registered")
    if type(head) is not str or head not in PRICE_DISCOVERY_HEADS:
        raise ValueError("Round 72 model head is not registered")
    backend_requested = _admit_price_model_backend(backend_requested)
    if (
        type(backend_kind) is not str
        or backend_kind not in SUPPORTED_LIGHTGBM_BACKEND_KINDS
        or type(backend_device) is not str
        or not backend_device.strip()
        or not isinstance(backend_parameters, Mapping)
        or backend_parameters.get("device_type")
        != ("gpu" if backend_kind == "opencl" else backend_kind)
        or (
            backend_kind == "opencl"
            and backend_parameters.get("gpu_use_dp") is not True
        )
    ):
        raise ValueError("Round 72 model backend evidence differs")
    model_parameters = _admit_frozen_model_parameters(model_parameters)
    roles = build_price_discovery_roles(dataset, fold, horizon_seconds=horizon_seconds)
    horizon_index = HORIZONS_SECONDS.index(horizon_seconds)
    feature_names = layer_feature_names(feature_layer)
    width = len(feature_names)
    train_target_bps = _target_values(
        dataset,
        roles.training,
        horizon_index,
        stress=False,
        head="continuous_return_bps",
    )
    positive_mask = train_target_bps > 0.0
    positive_rows = int(np.count_nonzero(positive_mask))
    training_prevalence = positive_rows / len(train_target_bps)
    training_mean = float(np.mean(train_target_bps))
    train_target = (
        positive_mask.astype(np.float64)
        if head == "binary_direction"
        else train_target_bps
    )
    tune_target = _target_values(
        dataset, roles.tuning, horizon_index, stress=False, head=head
    )
    test_target = _target_values(
        dataset, roles.test, horizon_index, stress=False, head=head
    )
    stress_target = _target_values(
        dataset, roles.stress_test, horizon_index, stress=True, head=head
    )
    negative_rows = len(train_target_bps) - positive_rows
    if (
        min(positive_rows, negative_rows) <= 0
        or not _PROBABILITY_EPSILON < training_prevalence < 1.0 - _PROBABILITY_EPSILON
        or (head == "binary_direction" and len(np.unique(tune_target)) != 2)
        or (head == "continuous_return_bps" and np.std(train_target) <= 0.0)
    ):
        raise ValueError("Round 72 model role support is insufficient")

    parameters: dict[str, object] = {
        **backend_parameters,
        "boosting_type": model_parameters["boosting"],
        "learning_rate": model_parameters["learning_rate"],
        "num_leaves": model_parameters["num_leaves"],
        "max_depth": model_parameters["max_depth"],
        "min_data_in_leaf": model_parameters["min_data_in_leaf"],
        "feature_fraction": model_parameters["feature_fraction"],
        "bagging_fraction": model_parameters["bagging_fraction"],
        "bagging_freq": model_parameters["bagging_freq"],
        "lambda_l1": float(model_parameters["lambda_l1"]),
        "lambda_l2": float(model_parameters["lambda_l2"]),
        "max_bin": model_parameters["max_bin"],
        "histogram_pool_size": 512,
        "objective": "binary" if head == "binary_direction" else "huber",
        "metric": "binary_logloss" if head == "binary_direction" else "l2",
    }
    if head == "continuous_return_bps":
        parameters["alpha"] = model_parameters["huber_alpha"]
    train_features = np.asarray(
        dataset.features[roles.training, :width], dtype=np.float32
    )
    tune_features = np.asarray(dataset.features[roles.tuning, :width], dtype=np.float32)
    train_set = lgb.Dataset(
        train_features,
        label=train_target,
        feature_name=list(feature_names),
        free_raw_data=True,
    )
    tune_set = lgb.Dataset(
        tune_features,
        label=tune_target,
        reference=train_set,
        feature_name=list(feature_names),
        free_raw_data=True,
    )
    booster = lgb.train(
        parameters,
        train_set,
        num_boost_round=model_parameters["maximum_boosting_iterations"],
        valid_sets=[tune_set],
        valid_names=["tuning"],
        callbacks=[
            lgb.early_stopping(
                model_parameters["early_stopping_rounds"], verbose=False
            ),
            lgb.log_evaluation(0),
        ],
    )
    best_iteration = int(booster.best_iteration or booster.current_iteration())
    if not 1 <= best_iteration <= model_parameters["maximum_boosting_iterations"]:
        raise RuntimeError("Round 72 LightGBM best iteration is invalid")
    tune_raw = np.asarray(
        booster.predict(tune_features, num_iteration=best_iteration), dtype=np.float64
    )
    if head == "binary_direction":
        calibration, retained, before, after = fit_binary_temperature(
            tune_raw, tune_target
        )
    else:
        calibration, retained, before, after = fit_continuous_slope(
            tune_raw, tune_target
        )

    primary_features = np.asarray(
        dataset.features[roles.test, :width], dtype=np.float32
    )
    stress_features = np.asarray(
        dataset.features[roles.stress_test, :width], dtype=np.float32
    )
    primary_raw = np.asarray(
        booster.predict(primary_features, num_iteration=best_iteration),
        dtype=np.float64,
    )
    stress_raw = np.asarray(
        booster.predict(stress_features, num_iteration=best_iteration),
        dtype=np.float64,
    )
    model_string = booster.model_to_string(num_iteration=best_iteration)
    model_bytes = len(model_string.encode("utf-8"))
    reloaded = lgb.Booster(model_str=model_string)
    reload_tuning = np.asarray(reloaded.predict(tune_features), dtype=np.float64)
    reload_primary = np.asarray(reloaded.predict(primary_features), dtype=np.float64)
    reload_stress = np.asarray(reloaded.predict(stress_features), dtype=np.float64)
    reload_difference = float(
        max(
            np.max(np.abs(tune_raw - reload_tuning), initial=0.0),
            np.max(np.abs(primary_raw - reload_primary), initial=0.0),
            np.max(np.abs(stress_raw - reload_stress), initial=0.0),
        )
    )
    if reload_difference > 1e-12:
        raise RuntimeError("Round 72 serialized model prediction identity failed")
    if head == "binary_direction":
        primary_prediction = _temperature_scale(primary_raw, calibration)
        stress_prediction = _temperature_scale(stress_raw, calibration)
    else:
        primary_prediction = calibration * primary_raw
        stress_prediction = calibration * stress_raw
    provisional = PriceDiscoveryFoldPrediction(
        symbol=dataset.symbol,
        horizon_seconds=horizon_seconds,
        feature_layer=feature_layer,
        head=head,
        fold=fold.fold,
        feature_count=width,
        training_rows=len(roles.training),
        tuning_rows=len(roles.tuning),
        test_rows=len(roles.test),
        stress_test_rows=len(roles.stress_test),
        training_positive_rows=positive_rows,
        training_negative_rows=negative_rows,
        training_prevalence=training_prevalence,
        training_mean_target_bps=training_mean,
        best_iteration=best_iteration,
        calibration_value=float(calibration),
        calibration_retained=retained,
        tuning_loss_before_calibration=before,
        tuning_loss_after_calibration=after,
        model_bytes=model_bytes,
        model_sha256=hashlib.sha256(model_string.encode("utf-8")).hexdigest(),
        reload_max_absolute_prediction_difference=reload_difference,
        backend_requested=backend_requested,
        backend_kind=backend_kind,
        backend_device=backend_device,
        lightgbm_version=str(lgb.__version__),
        anchor_second_ms=_readonly(dataset.anchor_second_ms[roles.test], np.int64),
        utc_day=_readonly(dataset.utc_day[roles.test], np.int32),
        primary_target=_readonly(test_target, np.float64),
        primary_prediction=_readonly(primary_prediction, np.float64),
        stress_anchor_second_ms=_readonly(
            dataset.anchor_second_ms[roles.stress_test], np.int64
        ),
        stress_utc_day=_readonly(dataset.utc_day[roles.stress_test], np.int32),
        stress_target=_readonly(stress_target, np.float64),
        stress_prediction=_readonly(stress_prediction, np.float64),
        prediction_sha256="",
    )
    block = replace(
        provisional,
        prediction_sha256=_prediction_sha256(provisional),
    )
    block.validate()
    return block


def run_price_discovery_models(
    bundle: PriceDiscoveryDatasetBundle,
    *,
    implementation_path: str | Path,
    compute_backend: str = "auto",
    feature_layers: Sequence[str] = PRIMARY_FEATURE_LAYERS,
    progress: _ProgressCallback | None = None,
) -> PriceDiscoveryPredictionRun:
    """Fit the frozen models sequentially and retain only out-of-sample predictions.

    Args:
        bundle: Validated development dataset bundle excluding the terminal holdout.
        implementation_path: Registered implementation contract JSON file.
        compute_backend: Requested LightGBM backend.
        feature_layers: Ordered registered layers; the cross-asset layer is separate.
        progress: Optional phase-name and structured progress callback.

    Returns:
        Hash-bound research-only prediction run with ordered symbol, horizon,
        layer, head and fold blocks, backend identity and calibration evidence.

    Raises:
        ValueError: Dataset, implementation, model or prediction contract differs.
        RuntimeError: The selected OpenCL backend lacks required FP64 accumulation.
    """

    if not isinstance(bundle, PriceDiscoveryDatasetBundle):
        raise ValueError("Round 72 requires a registered dataset bundle")
    if (
        not isinstance(feature_layers, Sequence)
        or isinstance(feature_layers, (str, bytes))
        or any(type(layer) is not str for layer in feature_layers)
    ):
        raise ValueError("Round 72 requested feature-layer sequence is invalid")
    layers = tuple(feature_layers)
    if (
        not layers
        or len(layers) != len(set(layers))
        or any(layer not in FEATURE_LAYERS for layer in layers)
        or tuple(sorted(layers, key=FEATURE_LAYERS.index)) != layers
        or ("cross_asset" in layers and layers != ("cross_asset",))
    ):
        raise ValueError("Round 72 requested feature-layer run is invalid")
    requested_backend = _admit_price_model_backend(compute_backend)
    if progress is not None and not callable(progress):
        raise ValueError("Round 72 progress must be callable")
    implementation, folds = load_price_discovery_folds(implementation_path)
    if implementation["implementation_sha256"] != bundle.implementation_sha256:
        raise ValueError("Round 72 dataset and implementation identities differ")
    model_contract = implementation.get("model_contract")
    if not isinstance(model_contract, dict) or not isinstance(
        model_contract.get("parameters"), dict
    ):
        raise ValueError("Round 72 model contract is missing")
    parameters = _admit_frozen_model_parameters(model_contract["parameters"])
    bundle.validate()
    backend, backend_kind, backend_device = lightgbm_backend_parameters(
        requested_backend,
        ROUND72_SEED,
        reproducible=True,
    )
    if backend_kind == "opencl" and backend.get("gpu_use_dp") is not True:
        raise RuntimeError("Round 72 OpenCL training requires FP64 accumulation")
    blocks: list[PriceDiscoveryFoldPrediction] = []
    total = (
        len(FLOW_SYMBOLS)
        * len(HORIZONS_SECONDS)
        * len(layers)
        * len(PRICE_DISCOVERY_HEADS)
        * len(folds)
    )
    completed = 0
    datasets = {dataset.symbol: dataset for dataset in bundle.symbols}
    for symbol in FLOW_SYMBOLS:
        dataset = datasets[symbol]
        for horizon in HORIZONS_SECONDS:
            for layer in layers:
                for head in PRICE_DISCOVERY_HEADS:
                    for fold in folds:
                        identity = {
                            "symbol": symbol,
                            "horizon_seconds": horizon,
                            "feature_layer": layer,
                            "head": head,
                            "fold": fold.fold,
                            "completed_models": completed,
                            "total_models": total,
                        }
                        if progress:
                            progress("price_discovery_model_started", identity)
                        block = _fit_fold_prediction(
                            dataset,
                            fold,
                            horizon_seconds=horizon,
                            feature_layer=layer,
                            head=head,
                            backend_requested=requested_backend,
                            backend_parameters=backend,
                            backend_kind=backend_kind,
                            backend_device=backend_device,
                            model_parameters=parameters,
                        )
                        blocks.append(block)
                        completed += 1
                        if progress:
                            progress(
                                "price_discovery_model_completed",
                                {
                                    **identity,
                                    "completed_models": completed,
                                    "best_iteration": block.best_iteration,
                                    "model_sha256": block.model_sha256,
                                    "test_rows": block.test_rows,
                                    "stress_test_rows": block.stress_test_rows,
                                },
                            )
    provisional = PriceDiscoveryPredictionRun(
        schema_version=PRICE_DISCOVERY_MODEL_RUN_SCHEMA,
        implementation_sha256=bundle.implementation_sha256,
        dataset_bundle_sha256=bundle.bundle_sha256,
        feature_layers=layers,
        backend_requested=requested_backend,
        backend_kind=backend_kind,
        backend_device=backend_device,
        lightgbm_version=str(lgb.__version__),
        blocks=tuple(blocks),
        run_sha256="",
    )
    result = replace(provisional, run_sha256=_run_sha256(provisional))
    result.validate()
    return result


__all__ = [
    "PRICE_DISCOVERY_HEADS",
    "PRICE_DISCOVERY_MODEL_RUN_SCHEMA",
    "PRIMARY_FEATURE_LAYERS",
    "ROUND72_SEED",
    "PriceDiscoveryFold",
    "PriceDiscoveryFoldPrediction",
    "PriceDiscoveryPredictionRun",
    "PriceDiscoveryRoleIndices",
    "binary_log_loss",
    "build_price_discovery_roles",
    "fit_binary_temperature",
    "fit_continuous_slope",
    "load_price_discovery_folds",
    "run_price_discovery_models",
]
