from __future__ import annotations

import hashlib
import json
from pathlib import Path

from simple_ai_trading.price_discovery_spec import (
    FEATURE_LAYERS,
    HORIZONS_SECONDS,
    PRIMARY_LOSS_METRICS,
    ROUND72_IMPLEMENTATION_V1_SHA256,
    ROUND72_IMPLEMENTATION_V2_SHA256,
    build_round72_implementation_spec,
    layer_feature_names,
    validate_layer_prefixes,
)


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = ROOT / "docs/model-research/action-value/round-072-price-discovery-implementation.json"


def _sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()


def test_round72_implementation_artifact_is_exactly_reproducible() -> None:
    artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    canonical = dict(artifact)
    observed_hash = canonical.pop("implementation_sha256")

    assert observed_hash == _sha256(canonical)
    assert artifact == build_round72_implementation_spec(
        design_sha256=artifact["design_sha256"],
        inventory_sha256=artifact["inventory_sha256"],
        inventory_file_sha256=artifact["inventory_file_sha256"],
        frozen_at_utc=artifact["frozen_at_utc"],
    )


def test_round72_feature_layers_are_exact_unique_nested_prefixes() -> None:
    names = layer_feature_names("cross_asset")
    widths = validate_layer_prefixes(names)

    assert FEATURE_LAYERS == ("perpetual_only", "spot_perpetual", "cross_asset")
    assert widths == (123, 287, 336)
    assert len(names) == len(set(names)) == 336
    for layer, width in zip(FEATURE_LAYERS, widths, strict=True):
        assert names[:width] == layer_feature_names(layer)


def test_round72_freeze_excludes_holdout_profit_and_leverage_authority() -> None:
    artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    split = artifact["split_contract"]

    assert HORIZONS_SECONDS == (30, 60, 300)
    assert split["folds"][-1]["test_months"][-1] == "2026-03"
    assert split["terminal_holdout_months_never_read"] == [
        "2026-04",
        "2026-05",
        "2026-06",
    ]
    assert artifact["profitability_claim"] is False
    assert artifact["execution_or_fill_claim"] is False
    assert artifact["trading_authority"] is False
    assert artifact["leverage_authority"] is False
    assert artifact["freeze_evidence"]["post_result_changes_permitted"] is False


def test_round72_pre_result_amendment_removes_evaluation_and_session_ambiguity() -> None:
    artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    evaluation = artifact["evaluation_contract"]

    assert artifact["amendment"] == {
        "predecessor_implementation_sha256": ROUND72_IMPLEMENTATION_V2_SHA256,
        "original_implementation_sha256": ROUND72_IMPLEMENTATION_V1_SHA256,
        "reason": "final pre-result clarification of metric definitions, tied scores, undefined day metrics, and exact gate inequalities",
        "round72_price_or_return_result_available_before_amendment": False,
        "round72_model_result_available_before_amendment": False,
        "data_feature_target_split_or_model_parameter_changed": False,
    }
    assert evaluation["primary_loss_metrics"] == {
        head: list(metrics) for head, metrics in PRIMARY_LOSS_METRICS.items()
    }
    assert evaluation["fdr_family_cardinality"] == 36
    assert evaluation["minimum_finite_days_per_bootstrap_metric"] == 10
    assert evaluation["metric_definitions"]["MCC"].startswith(
        "standard confusion-matrix"
    )
    assert "continuous" in artifact["anchor_contract"]["market_session_semantics"]
    assert "never a formal market close" in artifact["anchor_contract"][
        "market_session_semantics"
    ]
    assert "ETF" in artifact["anchor_contract"]["listed_product_session_semantics"]


def test_round72_implementation_rejects_ambiguous_and_coercive_local_json(tmp_path):
    import pytest
    from simple_ai_trading.price_discovery_spec import load_round72_implementation

    original = ARTIFACT_PATH.read_bytes()
    payload = json.loads(original)
    path = tmp_path / "implementation.json"
    for change in (
        {"trading_authority": 0},
        {"round": 72.0},
        {"leverage_authority": 0},
    ):
        path.write_text(json.dumps(payload | change), encoding="utf-8")
        with pytest.raises(ValueError, match="differs from its generator"):
            load_round72_implementation(path)
    path.write_bytes(b'{"round":72,' + original.lstrip()[1:])
    with pytest.raises(ValueError, match="duplicate"):
        load_round72_implementation(path)
    assert ARTIFACT_PATH.read_bytes() == original


def test_round72_implementation_admits_native_freeze_fields_and_cached_layers():
    import pytest
    from simple_ai_trading.price_discovery_spec import market_feature_names

    payload = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    options = {
        key: payload[key]
        for key in (
            "design_sha256",
            "inventory_sha256",
            "inventory_file_sha256",
            "frozen_at_utc",
        )
    }
    for change in (
        {"design_sha256": options["design_sha256"].upper()},
        {"inventory_sha256": True},
        {"inventory_file_sha256": " " + options["inventory_file_sha256"]},
        {"frozen_at_utc": True},
        {"frozen_at_utc": "2026-01-01"},
        {"frozen_at_utc": "0001-01-01T00:00:00+01:00"},
    ):
        with pytest.raises(ValueError):
            build_round72_implementation_spec(**(options | change))
    assert layer_feature_names("cross_asset") is layer_feature_names(" CROSS_ASSET ")
    with pytest.raises(ValueError, match="native string"):
        layer_feature_names(True)
    with pytest.raises(ValueError, match="native string"):
        market_feature_names(True)
    names = list(layer_feature_names("cross_asset"))
    names[0] = 1
    with pytest.raises(ValueError, match="native strings"):
        validate_layer_prefixes(names)
