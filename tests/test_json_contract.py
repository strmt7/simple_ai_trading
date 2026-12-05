"""Exact persisted JSON decoding without silent duplicate or nonfinite values."""

import ast
import hashlib
from importlib import import_module
from importlib.util import find_spec
import json
from pathlib import Path

import pytest

from simple_ai_trading.json_contract import decode_strict_json


@pytest.mark.parametrize(
    "document",
    [
        '{"x": 1, "x": 2}',
        '{"nested": [{"x": 1, "x": 1}]}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        '{"x": 1e999}',
        '{"nested": [-1e999]}',
        '{"x":',
    ],
)
def test_strict_json_rejects_ambiguous_or_invalid_numbers(document):
    with pytest.raises(ValueError):
        decode_strict_json(document)


def test_strict_json_preserves_exact_counts_and_order():
    decoded = decode_strict_json(
        '{"big":9007199254740993,"zero":0.0,"nest":[true,null,{"z":"value","a":1}]}'
    )
    assert list(decoded) == ["big", "zero", "nest"]
    assert decoded["big"] == 9007199254740993
    assert type(decoded["big"]) is int
    assert decoded["zero"] == 0.0
    assert list(decoded["nest"][2]) == ["z", "a"]


@pytest.mark.parametrize(
    "document,expected",
    [("null", None), ("true", True), ("[1,2]", [1, 2]), ('"s"', "s")],
)
def test_strict_json_preserves_generic_values(document, expected):
    assert decode_strict_json(document) == expected


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        [1, 2.0, -0.0, "é", "漢"],
        {"z": 9007199254740993, "a": {"b": 1e-20}},
        {"quoted": '\n"\\'},
    ],
)
def test_shared_canonical_json_text_and_digest_match_native_reference(value):
    from simple_ai_trading import json_contract

    expected = json.dumps(
        value, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False
    )
    assert json_contract.canonical_json_text(value) == expected
    assert (
        json_contract.canonical_json_sha256(value)
        == hashlib.sha256(expected.encode("ascii")).hexdigest()
    )


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), {"nested": [-float("inf")]}]
)
def test_shared_canonical_json_rejects_nonfinite_values(value):
    from simple_ai_trading import json_contract

    with pytest.raises(ValueError):
        json_contract.canonical_json_sha256(value)


@pytest.mark.parametrize(
    "module",
    ["derivatives_hurdle_data", "barrier_payoff_data", "stop_time_payoff_data"],
)
def test_source_data_modules_reuse_the_canonical_hash(module):
    from simple_ai_trading import json_contract

    target = import_module(f"simple_ai_trading.{module}")
    assert target._canonical_sha256 is json_contract.canonical_json_sha256


@pytest.mark.parametrize(
    "module", ["minute_logistic_mixture_tcn_model", "action_hurdle_tcn_model"]
)
def test_optional_temporal_models_use_the_same_canonical_hash(module):
    spec = find_spec(f"simple_ai_trading.{module}")
    assert spec and spec.origin
    tree = ast.parse(Path(spec.origin).read_bytes())
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "json_contract"
        and any(
            alias.name == "canonical_json_sha256"
            and alias.asname == "_canonical_sha256"
            for alias in node.names
        )
        for node in tree.body
    )


@pytest.mark.parametrize(
    "module",
    (
        "runtime_control",
        "paper_execution",
        "polymarket",
        "polymarket_paper",
        "polymarket_live",
        "polymarket_live_manifest",
        "polymarket_live_activation",
        "polymarket_live_qualification",
    ),
)
def test_operator_modules_share_the_canonical_json_contract(module):
    from simple_ai_trading import json_contract

    target = import_module(f"simple_ai_trading.{module}")
    assert target._canonical_sha256 is json_contract.canonical_json_sha256
    if module != "runtime_control":
        assert target._canonical_json is json_contract.canonical_json_text
    value = {"account_id": "synthetic", "amount": "1.00", "events": [True, None, -0.0]}
    assert target._canonical_sha256(value) == json_contract.canonical_json_sha256(value)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("a" * 64, True),
        ("0123456789abcdef" * 4, True),
        ("A" * 64, False),
        ("a" * 63, False),
        ("a" * 64 + "\n", False),
        ("g" * 64, False),
        (b"a" * 64, False),
        (None, False),
        (10**63, False),
        (type("DigestSubclass", (str,), {})("a" * 64), False),
    ],
)
def test_native_sha256_admission_has_no_coercion(value, expected):
    from simple_ai_trading.json_contract import _is_native_sha256

    assert _is_native_sha256(value) is expected


def test_native_sha256_contract_reuses_one_predicate():
    import ast
    from importlib.util import find_spec
    from pathlib import Path
    from simple_ai_trading.json_contract import _is_native_sha256
    from simple_ai_trading.funding_cash import _valid_sha256

    assert _valid_sha256 is _is_native_sha256
    for module, alias in (
        ("depth_stress_model", "_is_lowercase_sha256"),
        ("tape_depth_cache", "_is_sha256"),
        ("paired_action_lightgbm", "_is_sha256"),
        ("tape_depth_model", "_is_native_sha256"),
    ):
        spec = find_spec(f"simple_ai_trading.{module}")
        assert spec is not None and spec.origin is not None
        tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
        assert any(
            isinstance(node, ast.ImportFrom)
            and node.module == "json_contract"
            and any(
                binding.name == "_is_native_sha256"
                and (binding.asname or binding.name) == alias
                for binding in node.names
            )
            for node in tree.body
        ), module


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
def test_model_evidence_modules_share_canonical_json(module):
    spec = find_spec(f"simple_ai_trading.{module}")
    assert spec is not None and spec.origin is not None
    tree = ast.parse(Path(spec.origin).read_bytes())
    for local, shared in (
        ("_canonical_json", "canonical_json_text"),
        ("_canonical_sha256", "canonical_json_sha256"),
    ):
        imports = [
            alias
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "json_contract"
            for alias in node.names
            if alias.name == shared
        ]
        functions = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == local
        ]
        if local == "_canonical_sha256" and not functions and not imports:
            continue
        assert imports, (module, local)
        if functions:
            assert len(functions) == 1
            node = functions[0]
            body = node.body[1:] if ast.get_docstring(node) is not None else node.body
            assert len(body) == 1 and isinstance(body[0], ast.Return)
            assert isinstance(body[0].value, ast.Call)
            assert isinstance(body[0].value.func, ast.Name)
            assert body[0].value.func.id == shared
        else:
            assert any(alias.asname == local for alias in imports)
