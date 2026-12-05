from __future__ import annotations

import pytest

from simple_ai_trading.assets import (
    DEFAULT_SYMBOLS,
    normalize_symbol,
    normalize_symbols,
    equal_weight_allocations,
    is_supported_major_symbol,
    major_symbols_for_quote,
    symbol_base_for_supported_quote,
)


def test_major_symbol_helpers_accept_only_btc_eth_sol_usdc_usdt() -> None:
    assert DEFAULT_SYMBOLS == ("BTCUSDC", "ETHUSDC", "SOLUSDC")
    assert major_symbols_for_quote("USDT") == ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    assert symbol_base_for_supported_quote("eth/usdt") == "ETH"
    assert is_supported_major_symbol("BTCUSDC")
    assert is_supported_major_symbol("SOL-USDT")
    assert not is_supported_major_symbol("ALTUSDT")
    assert not is_supported_major_symbol("MEMEUSDT")
    assert not is_supported_major_symbol("ETHWUSDT")
    assert not is_supported_major_symbol("BTCBUSD")
    assert not is_supported_major_symbol("1000ALTUSDT")


@pytest.mark.parametrize(
    "invalid",
    [
        True,
        123,
        b"BTCUSDC",
        None,
        "BTC//USDC",
        "-BTCUSDC",
        "BTCUSDC/",
        "BTC-/USDC",
        "ſOLUSDC",
        "ßUSDC",
        "BTC USDC",
    ],
)
def test_symbol_normalization_does_not_fabricate_an_identity(invalid):
    assert normalize_symbol(invalid, default="") == ""
    assert normalize_symbol(invalid, default="ETHUSDT") == "ETHUSDT"


def test_symbol_normalization_never_stringifies_untyped_objects():
    class PretendSymbol:
        def __str__(self):
            pytest.fail("normalization coerced an untyped symbol")

    assert normalize_symbol(PretendSymbol(), default="") == ""


def test_ascii_symbol_pair_notation_retains_existing_normalization():
    assert normalize_symbol(" btc/usdc ") == "BTCUSDC"
    assert normalize_symbol("eth-usdt") == "ETHUSDT"
    assert normalize_symbol("1000altusdt") == "1000ALTUSDT"
    assert symbol_base_for_supported_quote("SOL/USDT", "USDT") == "SOL"


def test_ordered_symbol_collections_and_sets_are_deterministic():
    assert normalize_symbols("eth/usdt,BTC-USDC,ETHUSDT,solusdc") == (
        "ETHUSDT",
        "BTCUSDC",
        "SOLUSDC",
    )
    assert normalize_symbols(iter(["SOLUSDC", "BTCUSDC", "SOLUSDC"])) == (
        "SOLUSDC",
        "BTCUSDC",
    )
    assert normalize_symbols({"SOLUSDC", "BTCUSDC", "ETHUSDC"}) == DEFAULT_SYMBOLS
    assert normalize_symbols(frozenset({"solusdt", "btcusdt"})) == (
        "BTCUSDT",
        "SOLUSDT",
    )


@pytest.mark.parametrize(
    "value", [{"SOLUSDT": 1}, b"BTCUSDT", bytearray(b"BTCUSDT"), 123]
)
def test_noncollection_symbol_input_uses_only_the_selected_fallback(value):
    assert normalize_symbols(value, default=["ETHUSDT"]) == ("ETHUSDT",)


def test_invalid_fallback_members_do_not_invent_a_different_quote():
    assert normalize_symbols([], default=[None, "", False, "ETHUSDT", "///"]) == (
        "ETHUSDT",
    )
    assert normalize_symbols([], default=[None, False]) == ()
    assert normalize_symbols([], default="SOLUSDT,ETHUSDT") == ("SOLUSDT", "ETHUSDT")


def test_equal_weight_allocation_preserves_requested_selection_and_order():
    allocations = equal_weight_allocations("SOLUSDT,BTCUSDT,SOLUSDT")
    assert [item.asdict() for item in allocations] == [
        {"symbol": "SOLUSDT", "weight": 0.5},
        {"symbol": "BTCUSDT", "weight": 0.5},
    ]
    assert [
        item.symbol for item in equal_weight_allocations(iter(["ETHUSDC", "BTCUSDC"]))
    ] == ["ETHUSDC", "BTCUSDC"]
