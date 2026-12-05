"""Exact persisted JSON decoding without silent duplicate or nonfinite values."""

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
