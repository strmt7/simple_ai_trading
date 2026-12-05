from __future__ import annotations

import pytest

from simple_ai_trading.market_universe import assess_symbol_liquidity, rank_high_liquidity_universe, select_tradeable_universe
from simple_ai_trading.types import StrategyConfig


class _Client:
    market_type = "spot"

    def __init__(self) -> None:
        self.info = {
            "symbols": [
                {"symbol": "ETHUSDC", "status": "TRADING"},
                {"symbol": "LOWUSDC", "status": "TRADING"},
                {"symbol": "BADUPUSDC", "status": "TRADING"},
            ]
        }

    def get_exchange_info(self):
        return self.info

    def get_ticker_24h(self, symbol: str):
        if symbol == "ETHUSDC":
            return {"quoteVolume": "200000000", "count": "300000"}
        return {"quoteVolume": "1000", "count": "20"}

    def get_book_ticker(self, symbol: str):
        if symbol == "ETHUSDC":
            return {"bidPrice": "3000.00", "askPrice": "3000.30"}
        return {"bidPrice": "1.00", "askPrice": "1.10"}


class _AutoRankClient:
    market_type = "spot"

    def get_exchange_info(self):
        return {
            "symbols": [
                {"symbol": "BTCUSDC", "status": "TRADING"},
                {"symbol": "ETHUSDC", "status": "TRADING"},
                {"symbol": "SOLUSDC", "status": "TRADING"},
                {"symbol": "FDUSDUSDC", "status": "TRADING"},
                {"symbol": "ALTUSDC", "status": "TRADING"},
                {"symbol": "MICROUSDC", "status": "TRADING"},
                {"symbol": "BADUPUSDC", "status": "TRADING"},
            ]
        }

    def get_all_tickers_24h(self):
        return [
            {"symbol": "BTCUSDC", "quoteVolume": "22000000", "count": "20000"},
            {"symbol": "ETHUSDC", "quoteVolume": "16000000", "count": "22000"},
            {"symbol": "SOLUSDC", "quoteVolume": "14000000", "count": "7000"},
            {"symbol": "FDUSDUSDC", "quoteVolume": "30000000", "count": "30000", "lastPrice": "1.0001", "highPrice": "1.0008", "lowPrice": "0.9994"},
            {"symbol": "ALTUSDC", "quoteVolume": "2000000", "count": "2500"},
            {"symbol": "MICROUSDC", "quoteVolume": "90000", "count": "300"},
            {"symbol": "BADUPUSDC", "quoteVolume": "40000000", "count": "90000"},
        ]

    def get_all_book_tickers(self):
        return [
            {"symbol": "BTCUSDC", "bidPrice": "100.00", "askPrice": "100.01"},
            {"symbol": "ETHUSDC", "bidPrice": "90.00", "askPrice": "90.01"},
            {"symbol": "SOLUSDC", "bidPrice": "80.00", "askPrice": "80.02"},
            {"symbol": "FDUSDUSDC", "bidPrice": "1.0000", "askPrice": "1.0001"},
            {"symbol": "ALTUSDC", "bidPrice": "70.00", "askPrice": "70.02"},
            {"symbol": "MICROUSDC", "bidPrice": "1.00", "askPrice": "1.10"},
            {"symbol": "BADUPUSDC", "bidPrice": "50.00", "askPrice": "50.01"},
        ]


def test_liquidity_gate_accepts_measured_liquid_symbol() -> None:
    strategy = StrategyConfig()
    result = assess_symbol_liquidity(_Client(), "ETHUSDC", strategy)

    assert result.eligible is True
    assert result.liquidity_score >= strategy.min_liquidity_score
    profile = result.execution_profile(latency_ms=750, liquidity_haircut=0.5)
    assert profile.symbol == "ETHUSDC"
    assert profile.spread_bps > 0


@pytest.mark.parametrize(
    ("bid_price", "ask_price", "eligible"),
    [("3000.00", "2999.90", False), ("3000.00", "3000.00", True), (True, True, False)],
)
def test_liquidity_gate_checks_book_order(
    monkeypatch: pytest.MonkeyPatch,
    bid_price: object,
    ask_price: object,
    eligible: bool,
) -> None:
    client = _Client()
    monkeypatch.setattr(
        client,
        "get_book_ticker",
        lambda _symbol: {"bidPrice": bid_price, "askPrice": ask_price},
    )

    result = assess_symbol_liquidity(client, "ETHUSDC", StrategyConfig())

    assert result.eligible is eligible
    expected_spread = 0.0 if eligible else float("inf")
    assert result.spread_bps == expected_spread
    assert ("spread_above_threshold" in result.reasons) is (not eligible)


def test_auto_rank_excludes_a_crossed_top_symbol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AutoRankClient()
    books = client.get_all_book_tickers()
    assert books[0]["symbol"] == "BTCUSDC"
    books[0]["askPrice"] = "99.99"
    monkeypatch.setattr(client, "get_all_book_tickers", lambda: books)

    selection = rank_high_liquidity_universe(
        client,
        StrategyConfig(min_diversified_assets=2),
        max_symbols=5,
        max_scan=10,
    )

    assert selection.allowed
    assert selection.symbols == ("ETHUSDC", "SOLUSDC")
    crossed = next(item for item in selection.rejected if item.symbol == "BTCUSDC")
    assert "spread_above_threshold" in crossed.reasons


def test_liquidity_gate_rejects_illiquid_and_structurally_dangerous_symbols() -> None:
    strategy = StrategyConfig()
    low = assess_symbol_liquidity(_Client(), "LOWUSDC", strategy)
    dangerous = assess_symbol_liquidity(_Client(), "BADUPUSDC", strategy)

    assert low.eligible is False
    assert "unsupported_non_major_asset" in low.reasons
    assert "quote_volume_below_threshold" in low.reasons
    assert dangerous.eligible is False
    assert "unsupported_non_major_asset" in dangerous.reasons
    assert "leveraged_or_inverse_token_pattern" in dangerous.reasons


def test_universe_selection_requires_diversification() -> None:
    strategy = StrategyConfig(min_diversified_assets=2)
    selection = select_tradeable_universe(_Client(), ["ETHUSDC", "LOWUSDC"], strategy)

    assert selection.allowed is False
    assert selection.symbols == ("ETHUSDC",)
    assert len(selection.rejected) == 1


def test_auto_rank_uses_relative_liquidity_without_admitting_illiquid_pairs() -> None:
    strategy = StrategyConfig(min_diversified_assets=3)
    selection = rank_high_liquidity_universe(_AutoRankClient(), strategy, max_symbols=5, max_scan=10)

    assert selection.allowed is True
    assert selection.symbols == ("BTCUSDC", "ETHUSDC", "SOLUSDC")
    rejected = {item.symbol: item for item in selection.rejected}
    assert "unsupported_non_major_asset" in rejected["ALTUSDC"].reasons
    assert "stable_or_pegged_pair_pattern" in rejected["FDUSDUSDC"].reasons
    assert "quote_volume_below_threshold" in rejected["ALTUSDC"].reasons
    assert "quote_volume_below_threshold" in rejected["MICROUSDC"].reasons
    assert "leveraged_or_inverse_token_pattern" in rejected["BADUPUSDC"].reasons


@pytest.mark.parametrize(
    ("field", "bad", "reason"),
    [
        ("quoteVolume", True, "invalid_quote_volume"),
        ("quoteVolume", "nan", "invalid_quote_volume"),
        ("quoteVolume", "-1", "invalid_quote_volume"),
        ("count", True, "invalid_trade_count"),
        ("count", "2.5", "invalid_trade_count"),
        ("count", "-1", "invalid_trade_count"),
        ("count", str(1 << 63), "invalid_trade_count"),
        ("count", None, "invalid_trade_count"),
    ],
)
def test_invalid_liquidity_amounts_cannot_pass_zero_thresholds(
    monkeypatch, field, bad, reason
) -> None:
    import json

    strategy = StrategyConfig(
        min_quote_volume_usdc=0, min_trade_count_24h=0, min_liquidity_score=0
    )
    client = _Client()
    ticker = {"quoteVolume": "200000000", "count": "300000"} | {field: bad}
    monkeypatch.setattr(client, "get_ticker_24h", lambda _symbol: ticker)
    result = assess_symbol_liquidity(client, "ETHUSDC", strategy)
    assert not result.eligible
    assert reason in result.reasons
    payload = result.asdict()
    assert payload["quote_volume" if field == "quoteVolume" else "trade_count"] is None
    json.dumps(payload, allow_nan=False)

    auto = _AutoRankClient()
    tickers = auto.get_all_tickers_24h()
    tickers[0][field] = bad
    monkeypatch.setattr(auto, "get_all_tickers_24h", lambda: tickers)
    ranked = rank_high_liquidity_universe(auto, strategy, max_symbols=3, max_scan=10)
    assert "BTCUSDC" not in ranked.symbols
    rejected = next(item for item in ranked.rejected if item.symbol == "BTCUSDC")
    assert reason in rejected.reasons


def test_liquidity_preserves_exact_trade_counts_above_float_precision(
    monkeypatch,
) -> None:
    client = _Client()
    value = 9_007_199_254_740_993
    monkeypatch.setattr(
        client,
        "get_ticker_24h",
        lambda _symbol: {"quoteVolume": "100000000", "count": str(value)},
    )
    result = assess_symbol_liquidity(client, "ETHUSDC", StrategyConfig())
    assert result.trade_count == value
    assert result.asdict()["trade_count"] == value


def test_liquidity_preserves_observed_ticker_when_book_is_unavailable(
    monkeypatch,
) -> None:
    import json

    from simple_ai_trading.api import BinanceAPIError

    client = _Client()

    def missing(_symbol):
        raise BinanceAPIError("book unavailable")

    monkeypatch.setattr(client, "get_book_ticker", missing)
    result = assess_symbol_liquidity(client, "ETHUSDC", StrategyConfig())
    assert not result.eligible
    assert result.quote_volume == 200_000_000
    assert result.trade_count == 300_000
    assert result.asdict()["spread_bps"] is None
    assert any("market_data_unavailable" in reason for reason in result.reasons)
    json.dumps(result.asdict(), allow_nan=False)


def test_explicit_empty_listing_is_reused_for_all_requested_symbols(
    monkeypatch,
) -> None:
    client = _Client()
    calls = []

    def empty():
        calls.append("listing")
        return {"symbols": []}

    monkeypatch.setattr(client, "get_exchange_info", empty)
    selection = select_tradeable_universe(
        client, ["ETHUSDC", "BTCUSDC"], StrategyConfig()
    )
    assert calls == ["listing"]
    assert not selection.allowed
    assert all("missing_exchange_info" in item.reasons for item in selection.rejected)


@pytest.mark.parametrize("symbols", [[], ["!"], ["ETHUSDC", "!"]])
def test_universe_selection_rejects_invalid_scope_without_provider_reads(
    monkeypatch, symbols
) -> None:
    client = _Client()

    def unexpected():
        raise AssertionError("invalid scope requested provider data")

    monkeypatch.setattr(client, "get_exchange_info", unexpected)
    with pytest.raises(ValueError, match="valid requested symbols"):
        select_tradeable_universe(client, symbols, StrategyConfig())
    with pytest.raises(ValueError, match="quote must be"):
        select_tradeable_universe(
            client, ["ETHUSDC"], StrategyConfig(), quote_asset="EUR"
        )


@pytest.mark.parametrize(
    ("max_symbols", "max_scan"), [(0, 10), (True, 10), (3, 2), (3, 0)]
)
def test_rank_rejects_invalid_scan_before_provider_reads(
    monkeypatch, max_symbols, max_scan
) -> None:
    client = _AutoRankClient()

    def unexpected():
        raise AssertionError("invalid scan requested provider data")

    monkeypatch.setattr(client, "get_exchange_info", unexpected)
    with pytest.raises(ValueError, match="scan must cover"):
        rank_high_liquidity_universe(
            client, StrategyConfig(), max_symbols=max_symbols, max_scan=max_scan
        )


def test_universe_serializes_unavailable_metrics_and_legacy_integer_adapter() -> None:
    import json

    from simple_ai_trading.market_universe import MarketEligibility, _safe_int

    value = 9_007_199_254_740_993
    assert _safe_int(str(value)) == value
    assert _safe_int("2.5", default=-1) == -1
    result = MarketEligibility(
        "ETHUSDC", False, "TRADING", float("inf"), 0, float("inf"), float("nan"), ()
    )
    payload = result.asdict()
    assert payload["quote_volume"] is None
    assert payload["spread_bps"] is None
    assert payload["liquidity_score"] is None
    json.dumps(payload, allow_nan=False)
