"""Exact canonical model evidence identities across optional CPU model modules."""

from importlib import import_module

import pytest

from simple_ai_trading.json_contract import canonical_json_sha256, canonical_json_text


@pytest.mark.parametrize(
    "module",
    (
        "depth_stress_model",
        "tape_depth_cache",
        "tape_depth_comparison",
        "price_discovery_model",
        "price_discovery_evaluation",
        "price_discovery_dataset",
        "price_discovery_spec",
        "microstructure_architecture",
        "microstructure_action_architecture",
        "make_take_predictive_evaluation",
    ),
)
def test_model_json_identity_preserves_canonical_payload_and_digest(module):
    target = import_module(f"simple_ai_trading.{module}")
    value = {
        "unicode": "εvidence",
        "rows": [1, 2**60 + 1, True, None, -0.0],
        "nested": {"b": 2, "a": 1},
    }
    assert target._canonical_json(value) == canonical_json_text(value)
    if hasattr(target, "_canonical_sha256"):
        assert target._canonical_sha256(value) == canonical_json_sha256(value)
        with pytest.raises(ValueError):
            target._canonical_sha256({"value": float("nan")})
    with pytest.raises(ValueError):
        target._canonical_json({"value": float("inf")})
