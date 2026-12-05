from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pytest

from simple_ai_trading import model_compatibility as compatibility
from simple_ai_trading.advanced_model import (
    advanced_feature_signature,
)
from simple_ai_trading.types import StrategyConfig


def test_advanced_signature_cache_reuses_immutable_exact_contracts(monkeypatch) -> None:
    compatibility._default_advanced_contracts.cache_clear()
    compatibility._resolve_advanced_signature.cache_clear()
    original_default = compatibility.default_config_for
    original_parse = compatibility.advanced_config_from_signature
    default_calls = []
    parse_calls = []

    def count_default(name, features):
        default_calls.append((name, features))
        return original_default(name, features)

    def count_parse(signature, features):
        parse_calls.append((signature, features))
        return original_parse(signature, features)

    monkeypatch.setattr(compatibility, "default_config_for", count_default)
    monkeypatch.setattr(compatibility, "advanced_config_from_signature", count_parse)
    strategy = StrategyConfig()
    config = original_default("regular", strategy.enabled_features)
    default_model = SimpleNamespace(
        feature_signature=advanced_feature_signature(config)
    )
    try:
        first = compatibility.advanced_objective_for_model(default_model, strategy)
        assert first is not None and first[1] == config
        calls = len(default_calls)
        assert calls > 0
        assert (
            compatibility.advanced_objective_for_model(default_model, strategy) is first
        )
        assert len(default_calls) == calls
        with pytest.raises(FrozenInstanceError):
            first[1].short_window = 1

        custom = replace(config, label_lookahead=config.label_lookahead + 1)
        custom_model = SimpleNamespace(
            feature_signature=advanced_feature_signature(custom)
        )
        first_custom = compatibility.advanced_objective_for_model(
            custom_model, strategy
        )
        expected_custom = original_parse(
            custom_model.feature_signature, strategy.enabled_features
        )
        assert first_custom == ("custom", expected_custom)
        assert first_custom is not None
        assert (
            advanced_feature_signature(first_custom[1])
            == custom_model.feature_signature
        )
        assert (
            compatibility.advanced_objective_for_model(custom_model, strategy)
            is first_custom
        )
        assert len(default_calls) == calls
        assert len(parse_calls) == 1

        changed = StrategyConfig(enabled_features=("rsi", "momentum_1"))
        expected_changed = original_parse(
            default_model.feature_signature, changed.enabled_features
        )
        resolved_changed = compatibility.advanced_objective_for_model(
            default_model, changed
        )
        assert resolved_changed == ("custom", expected_changed)
        assert len(default_calls) > calls
        assert (
            compatibility.advanced_objective_for_model(
                SimpleNamespace(feature_signature=""), strategy
            )
            is None
        )
    finally:
        compatibility._default_advanced_contracts.cache_clear()
        compatibility._resolve_advanced_signature.cache_clear()


def test_advanced_signature_cache_is_bounded() -> None:
    compatibility._default_advanced_contracts.cache_clear()
    compatibility._resolve_advanced_signature.cache_clear()
    strategy = StrategyConfig()
    try:
        for index in range(140):
            model = SimpleNamespace(feature_signature=f"unrecognized:{index}")
            assert compatibility.advanced_objective_for_model(model, strategy) is None
        assert compatibility._resolve_advanced_signature.cache_info().currsize == 128
        assert compatibility._default_advanced_contracts.cache_info().currsize == 1
    finally:
        compatibility._default_advanced_contracts.cache_clear()
        compatibility._resolve_advanced_signature.cache_clear()
