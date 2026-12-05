"""Shared standard and advanced saved-model feature compatibility."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

from .advanced_model import (
    AdvancedFeatureConfig,
    advanced_config_from_signature,
    advanced_feature_signature,
    default_config_for,
    make_advanced_rows,
)
from .features import ModelRow, feature_signature, make_rows
from .market_data import Candle
from .model import ModelFeatureMismatchError, TrainedModel, load_model
from .objective import available_objectives
from .types import StrategyConfig


def strategy_feature_signature(
    strategy: StrategyConfig,
    *,
    signature_builder: Callable[..., str] = feature_signature,
) -> str:
    """Resolve the standard feature signature selected by a strategy.

    Args:
        strategy: Ordered feature selection, windows and label contract.
        signature_builder: Standard saved-signature adapter.

    Returns:
        Canonical signature expected by the runtime model loader.
    """
    return signature_builder(
        strategy.feature_windows[0],
        strategy.feature_windows[1],
        strategy.label_threshold,
        feature_version=strategy.feature_version,
        enabled_features=strategy.enabled_features,
    )


@lru_cache(maxsize=32)
def _default_advanced_contracts(
    enabled_features: tuple[str, ...],
) -> tuple[tuple[str, AdvancedFeatureConfig, str], ...]:
    """Compile the immutable default signatures for one ordered feature set.

    Args:
        enabled_features: Exact ordered base feature names.

    Returns:
        Objective name, frozen configuration and canonical signature tuples.
    """
    contracts = []
    for objective_name in available_objectives():
        config = default_config_for(objective_name, enabled_features)
        contracts.append((objective_name, config, advanced_feature_signature(config)))
    return tuple(contracts)


@lru_cache(maxsize=128)
def _resolve_advanced_signature(
    signature: str, enabled_features: tuple[str, ...]
) -> tuple[str, AdvancedFeatureConfig] | None:
    """Resolve one exact saved signature against immutable feature contracts.

    Args:
        signature: Original saved artifact signature.
        enabled_features: Exact ordered base feature names.

    Returns:
        Matching objective and frozen configuration, or None for an unknown
        signature. The bounded cache retains no model, candle or account state.
    """
    for objective_name, config, expected in _default_advanced_contracts(
        enabled_features
    ):
        if signature == expected:
            return objective_name, config
    config = advanced_config_from_signature(signature, enabled_features)
    return ("custom", config) if config is not None else None


def advanced_objective_for_model(
    model: TrainedModel, strategy: StrategyConfig
) -> tuple[str, AdvancedFeatureConfig] | None:
    """Resolve an advanced artifact's exact standard or custom feature contract.

    Args:
        model: Saved model carrying its original feature signature.
        strategy: Strategy carrying the ordered enabled feature selection.

    Returns:
        Matching objective name and configuration, or None for an unknown
        signature or one not belonging to the advanced model family.
    """
    model_signature = getattr(model, "feature_signature", None)
    if not model_signature:
        return None
    return _resolve_advanced_signature(
        str(model_signature), tuple(strategy.enabled_features)
    )


def load_standard_model(
    path: Path,
    strategy: StrategyConfig,
    *,
    model_loader: Callable[..., TrainedModel] = load_model,
    signature_loader: Callable[[StrategyConfig], str] = strategy_feature_signature,
) -> TrainedModel:
    """Load a saved standard model using the selected strategy signature.

    Args:
        path: Local model artifact.
        strategy: Expected feature contract.
        model_loader: Local artifact loading adapter.
        signature_loader: Adapter for the selected strategy signature.

    Returns:
        The model verified against version and signature.

    Raises:
        ModelLoadError: The artifact is unreadable or incompatible.
    """
    return model_loader(
        path,
        expected_feature_version=strategy.feature_version,
        expected_feature_signature=signature_loader(strategy),
        expected_feature_dim=None,
    )


def load_readiness_model(
    path: Path,
    strategy: StrategyConfig,
    *,
    standard_loader: Callable[..., TrainedModel] = load_standard_model,
    model_loader: Callable[..., TrainedModel] = load_model,
    advanced_resolver: Callable[
        ..., tuple[str, AdvancedFeatureConfig] | None
    ] = advanced_objective_for_model,
) -> tuple[TrainedModel, str]:
    """Load a standard or advanced artifact for local diagnostics.

    Args:
        path: Local model artifact.
        strategy: Expected feature version and selection.
        standard_loader: Standard model contract adapter.
        model_loader: Artifact adapter for advanced-signature fallback.
        advanced_resolver: Exact advanced feature contract resolver.

    Returns:
        Verified model and its runtime or advanced objective classification.

    Raises:
        ModelLoadError: Neither supported feature contract accepts the artifact.
    """
    try:
        return standard_loader(path, strategy), "runtime"
    except ModelFeatureMismatchError as runtime_error:
        model = model_loader(
            path,
            expected_feature_version=strategy.feature_version,
            expected_feature_dim=None,
        )
        advanced = advanced_resolver(model, strategy)
        if advanced is None:
            raise runtime_error
        objective_name, _ = advanced
        return model, f"advanced:{objective_name}"


def build_standard_rows(
    candles: Sequence[Candle],
    strategy: StrategyConfig,
    *,
    compute_backend: str | None = None,
    row_builder: Callable[..., list[ModelRow]] = make_rows,
) -> list[ModelRow]:
    """Build labeled rows for the standard saved-model contract.

    Args:
        candles: Retained source candles in UTC millisecond intervals.
        strategy: Feature windows, selection and return threshold.
        compute_backend: Optional requested feature backend.
        row_builder: Standard feature construction adapter.

    Returns:
        Chronological labeled rows or an empty list for insufficient history.
    """
    return row_builder(
        candles,
        strategy.feature_windows[0],
        strategy.feature_windows[1],
        lookahead=1,
        label_threshold=strategy.label_threshold,
        enabled_features=strategy.enabled_features,
        compute_backend=compute_backend,
    )


def readiness_model_rows(
    candles: Sequence[Candle],
    strategy: StrategyConfig,
    model: TrainedModel,
    *,
    compute_backend: str | None = None,
    standard_builder: Callable[..., list[ModelRow]] = build_standard_rows,
    advanced_builder: Callable[..., list[ModelRow]] = make_advanced_rows,
    advanced_resolver: Callable[
        ..., tuple[str, AdvancedFeatureConfig] | None
    ] = advanced_objective_for_model,
) -> list[ModelRow]:
    """Build rows using the saved model's own recognized feature contract.

    Args:
        candles: Retained candle population.
        strategy: Effective strategy and enabled features.
        model: Verified saved model carrying its feature signature.
        compute_backend: Optional requested feature backend.
        standard_builder: Standard feature row adapter.
        advanced_builder: Advanced feature row adapter.
        advanced_resolver: Exact advanced feature contract resolver.

    Returns:
        Chronological compatible labeled rows, possibly empty.
    """
    advanced = advanced_resolver(model, strategy)
    if advanced is not None:
        _, feature_cfg = advanced
        return advanced_builder(candles, feature_cfg, compute_backend=compute_backend)
    return standard_builder(candles, strategy, compute_backend=compute_backend)
