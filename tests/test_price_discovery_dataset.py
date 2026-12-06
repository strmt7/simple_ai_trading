from __future__ import annotations

import numpy as np
import pytest

from simple_ai_trading.price_discovery_dataset import build_price_discovery_day
from simple_ai_trading.price_discovery_spec import (
    FEATURE_BURN_IN_SECONDS,
    HORIZONS_SECONDS,
    layer_feature_names,
)
from simple_ai_trading.spot_perpetual_flow import FLOW_SYMBOLS, SECONDS_PER_DAY


PERIOD = "2024-01-02"


def _flow(price: np.ndarray, *, signed_share: float = 0.2):
    quote = price.copy()
    buy_share = (1.0 + signed_share) / 2.0
    sell_share = 1.0 - buy_share
    return {
        "open": price.copy(),
        "high": price * 1.0001,
        "low": price * 0.9999,
        "close": price.copy(),
        "base_volume": np.ones(SECONDS_PER_DAY, dtype=np.float64),
        "quote_volume": quote,
        "aggressive_buy_quote": quote * buy_share,
        "aggressive_sell_quote": quote * sell_share,
        "aggregate_count": np.ones(SECONDS_PER_DAY, dtype=np.uint32),
        "constituent_trade_count": np.ones(SECONDS_PER_DAY, dtype=np.uint32),
        "maximum_aggregate_quote": quote.copy(),
        "squared_aggregate_quote_sum": quote * quote,
        "last_trade_age_seconds": np.zeros(SECONDS_PER_DAY, dtype=np.uint32),
    }


def _streams():
    seconds = np.arange(SECONDS_PER_DAY, dtype=np.float64)
    output = {}
    for symbol_index, symbol in enumerate(FLOW_SYMBOLS, start=1):
        perpetual_rate = symbol_index * 1e-6
        perpetual = (100.0 + symbol_index) * np.exp(perpetual_rate * seconds)
        spot = perpetual / 1.001
        output[("futures", symbol)] = _flow(perpetual)
        output[("spot", symbol)] = _flow(spot)
    return output


def test_round72_day_features_match_known_causal_formulas() -> None:
    built = build_price_discovery_day(period=PERIOD, flow_by_stream=_streams())
    names = layer_feature_names("cross_asset")
    positions = {name: index for index, name in enumerate(names)}
    btc = built["BTCUSDT"]
    features = np.asarray(btc["features"])
    anchors = np.asarray(btc["anchor_second_ms"])
    primary = np.asarray(btc["primary_target_bps"])

    assert features.shape == (int(btc["candidate_anchors"]), 336)
    assert np.all(anchors % 30_000 == 29_000)
    assert (anchors[0] % 86_400_000) // 1_000 >= FEATURE_BURN_IN_SECONDS
    assert np.all(np.asarray(btc["primary_valid"]))
    assert np.all(np.asarray(btc["stress_valid"]))
    assert features[0, positions["perpetual_log_return_bps_30s"]] == pytest.approx(
        0.3, abs=1e-5
    )
    assert features[
        0, positions["perpetual_path_variation_bps_30s"]
    ] == pytest.approx(0.3, abs=1e-5)
    assert features[
        0, positions["perpetual_realized_volatility_bps_30s"]
    ] == pytest.approx(0.01 * np.sqrt(30), abs=1e-5)
    assert features[
        0, positions["perpetual_signed_quote_flow_30s"]
    ] == pytest.approx(0.2, abs=1e-6)
    assert features[
        0, positions["perpetual_zero_flow_fraction_30s"]
    ] == pytest.approx(0.0)
    assert features[
        0, positions["basis_change_bps_300s"]
    ] == pytest.approx(0.0, abs=1e-5)
    assert features[
        0, positions["cross_asset_perpetual_return_mean_bps_30s"]
    ] == pytest.approx(0.6, abs=1e-5)
    assert features[
        0, positions["cross_asset_leader_perpetual_return_bps_30s"]
    ] == pytest.approx(0.75, abs=1e-5)
    assert primary[0] == pytest.approx(
        np.asarray(HORIZONS_SECONDS, dtype=np.float64) * 0.01,
        abs=1e-8,
    )


def test_round72_age_and_exact_trade_target_gates_are_independent() -> None:
    streams = _streams()
    baseline = build_price_discovery_day(period=PERIOD, flow_by_stream=streams)
    first_anchor_index = int(
        (np.asarray(baseline["BTCUSDT"]["anchor_second_ms"])[0] % 86_400_000)
        // 1_000
    )
    streams[("spot", "BTCUSDT")]["last_trade_age_seconds"][first_anchor_index] = 3
    streams[("futures", "ETHUSDT")]["aggregate_count"][
        first_anchor_index + 2
    ] = 0
    streams[("futures", "ETHUSDT")]["base_volume"][first_anchor_index + 2] = 0.0
    streams[("futures", "ETHUSDT")]["quote_volume"][first_anchor_index + 2] = 0.0
    streams[("futures", "ETHUSDT")]["aggressive_buy_quote"][
        first_anchor_index + 2
    ] = 0.0
    streams[("futures", "ETHUSDT")]["aggressive_sell_quote"][
        first_anchor_index + 2
    ] = 0.0
    streams[("futures", "ETHUSDT")]["maximum_aggregate_quote"][
        first_anchor_index + 2
    ] = 0.0
    streams[("futures", "ETHUSDT")]["squared_aggregate_quote_sum"][
        first_anchor_index + 2
    ] = 0.0

    built = build_price_discovery_day(period=PERIOD, flow_by_stream=streams)

    assert int(built["BTCUSDT"]["age_eligible_anchors"]) == int(
        baseline["BTCUSDT"]["age_eligible_anchors"]
    ) - 1
    assert np.asarray(built["BTCUSDT"]["features"]).shape[0] == np.asarray(
        baseline["BTCUSDT"]["features"]
    ).shape[0] - 1
    assert not np.any(np.asarray(built["ETHUSDT"]["primary_valid"])[0])
    assert np.any(np.asarray(built["ETHUSDT"]["stress_valid"])[0])


@pytest.mark.parametrize(
    "period", [True, "2024-01-02T03:00:00", "20240102", "2024-1-2", "2024-02-30"]
)
def test_price_discovery_day_requires_native_canonical_period(period, monkeypatch):
    from simple_ai_trading import price_discovery_dataset as dataset

    streams = {key: {} for key in _streams()}
    monkeypatch.setattr(
        dataset,
        "_market_features",
        lambda *a: pytest.fail("invalid period reached feature build"),
    )
    with pytest.raises(ValueError, match="period"):
        build_price_discovery_day(period=period, flow_by_stream=streams)


@pytest.mark.parametrize(
    "kind",
    [
        "list",
        "float_count",
        "masked",
        "wrong_size",
        "wrong_dtype",
        "missing_field",
        "non_mapping",
    ],
)
def test_price_discovery_day_admits_every_stream_before_feature_build(
    kind, monkeypatch
):
    from simple_ai_trading import price_discovery_dataset as dataset

    stream = _flow(np.ones(SECONDS_PER_DAY, dtype=np.float64))
    streams = {
        (market, symbol): dict(stream)
        for market in ("spot", "futures")
        for symbol in FLOW_SYMBOLS
    }
    last = streams[("futures", FLOW_SYMBOLS[-1])]
    if kind == "list":
        last["close"] = last["close"].tolist()
    elif kind == "float_count":
        last["aggregate_count"] = last["aggregate_count"].astype(np.float64)
    elif kind == "masked":
        last["close"] = np.ma.array(last["close"], mask=False)
    elif kind == "wrong_size":
        last["close"] = last["close"][:-1]
    elif kind == "wrong_dtype":
        last["close"] = last["close"].astype(np.float32)
    elif kind == "missing_field":
        last.pop("close")
    else:
        streams[("futures", FLOW_SYMBOLS[-1])] = []
    monkeypatch.setattr(
        dataset,
        "_market_features",
        lambda *a: pytest.fail("incomplete request reached feature build"),
    )
    with pytest.raises(ValueError, match="flow fields|native full-day"):
        build_price_discovery_day(period=PERIOD, flow_by_stream=streams)


def _synthetic_flow_corpus_columns():
    from simple_ai_trading import price_discovery_dataset as dataset
    from datetime import UTC, datetime

    start = int(datetime.fromisoformat(PERIOD).replace(tzinfo=UTC).timestamp() * 1000)
    rows = len(FLOW_SYMBOLS) * SECONDS_PER_DAY
    columns = {
        "symbol": np.repeat(np.array(FLOW_SYMBOLS, dtype=object), SECONDS_PER_DAY),
        "second_ms": np.tile(
            start + np.arange(SECONDS_PER_DAY, dtype=np.int64) * 1000, len(FLOW_SYMBOLS)
        ),
    }
    numeric = np.full(rows, 100.0, dtype=np.float64)
    counts = np.ones(rows, dtype=np.uint32)
    for prefix in ("spot", "perpetual"):
        for field in dataset._FLOW_FIELDS:
            columns[f"{prefix}_{field}"] = (
                counts if dataset._flow_field_dtype(field) == np.uint32 else numeric
            )
    return columns


def _read_synthetic_flow_corpus(columns):
    from simple_ai_trading import price_discovery_dataset as dataset

    class Day:
        period = PERIOD

        def contract_sha256(self, inventory):
            assert inventory == "a" * 64
            return "b" * 64

    class Store:
        def connect(self):
            return self

        def execute(self, query, params):
            assert "ORDER BY symbol, second_ms" in query
            assert params == ["b" * 64]
            return self

        def fetchnumpy(self):
            return columns

        def verify_loaded_day_fingerprints(
            self, day, *, inventory_sha256, seconds_by_symbol, flow_by_stream
        ):
            assert day.period == PERIOD
            assert inventory_sha256 == "a" * 64
            assert set(seconds_by_symbol) == set(FLOW_SYMBOLS)
            assert len(flow_by_stream) == 6

    return dataset._load_flow_day(Store(), Day(), inventory_sha256="a" * 64)


def test_price_discovery_corpus_reuses_ordered_native_slices_and_nullable_prices():
    columns = _synthetic_flow_corpus_columns()
    prices = np.ma.array(columns["spot_open"], mask=False)
    prices.mask[0] = True
    columns["spot_open"] = prices
    result = _read_synthetic_flow_corpus(columns)
    assert np.isnan(result[("spot", "BTCUSDT")]["open"][0])
    assert np.shares_memory(
        result[("futures", "ETHUSDT")]["quote_volume"],
        columns["perpetual_quote_volume"],
    )
    assert result[("spot", "BTCUSDT")]["aggregate_count"].dtype == np.uint32
    assert np.all(result[("spot", "SOLUSDT")]["open"] == 100)


@pytest.mark.parametrize(
    "change, message",
    [
        ("missing_column", "row count or columns"),
        ("short_column", "row count or columns"),
        ("symbol_type", "native strings"),
        ("symbol_order", "ordered corpus"),
        ("shifted_day", "exact contiguous UTC day"),
        ("clock_dtype", "native dtype"),
        ("count_dtype", "native dtype"),
        ("missing_count", "missing values"),
        ("missing_volume", "missing values"),
    ],
)
def test_price_discovery_corpus_rejects_inexact_native_source_columns(change, message):
    columns = _synthetic_flow_corpus_columns()
    if change == "missing_column":
        columns.pop("spot_open")
    elif change == "short_column":
        columns["spot_open"] = columns["spot_open"][:-1]
    elif change == "symbol_type":
        columns["symbol"][0] = True
    elif change == "symbol_order":
        columns["symbol"] = columns["symbol"][::-1]
    elif change == "shifted_day":
        columns["second_ms"] += 86_400_000
    elif change == "clock_dtype":
        columns["second_ms"] = columns["second_ms"].astype(np.float64)
    elif change == "count_dtype":
        columns["spot_aggregate_count"] = columns["spot_aggregate_count"].astype(
            np.float64
        )
    else:
        key = (
            "spot_aggregate_count" if change == "missing_count" else "spot_quote_volume"
        )
        values = np.ma.array(columns[key], mask=False)
        values.mask[0] = True
        columns[key] = values
    with pytest.raises(ValueError, match=message):
        _read_synthetic_flow_corpus(columns)


def _synthetic_development_contract():
    from types import SimpleNamespace

    days = tuple(
        SimpleNamespace(
            month=f"{value // 12:04d}-{value % 12 + 1:02d}",
            period=f"{value // 12:04d}-{value % 12 + 1:02d}-02",
        )
        for value in range(2020 * 12 + 9, 2026 * 12 + 6)
    )
    return SimpleNamespace(inventory_sha256="a" * 64, days=days)


def _synthetic_panel_day(period, rows=2):
    from datetime import UTC, datetime

    names = layer_feature_names("cross_asset")
    first = (
        int(datetime.fromisoformat(period).replace(tzinfo=UTC).timestamp() * 1000)
        + 1_829_000
    )
    anchors = first + np.arange(rows, dtype=np.int64) * 30_000
    shape = (rows, len(HORIZONS_SECONDS))
    return {
        symbol: {
            "anchor_second_ms": anchors.copy(),
            "available_time_ms": anchors + 1000,
            "features": np.zeros((rows, len(names)), dtype=np.float32),
            "primary_target_bps": np.ones(shape, dtype=np.float64),
            "primary_valid": np.ones(shape, dtype=bool),
            "stress_target_bps": np.ones(shape, dtype=np.float64),
            "stress_valid": np.ones(shape, dtype=bool),
            "candidate_anchors": rows,
            "age_eligible_anchors": rows,
            "finite_feature_anchors": rows,
        }
        for symbol in FLOW_SYMBOLS
    }


def test_price_discovery_panel_validates_each_completed_symbol_once(monkeypatch):
    from simple_ai_trading import price_discovery_dataset as dataset

    contract = _synthetic_development_contract()
    seen = []
    validations = []
    original = dataset.PriceDiscoverySymbolDataset.validate

    def validate(self):
        validations.append(self.symbol)
        return original(self)

    def load(_store, day, **options):
        seen.append(day.month)
        assert options["inventory_sha256"] == "a" * 64
        return {}

    monkeypatch.setattr(
        dataset, "_load_implementation", lambda *a: {"implementation_sha256": "b" * 64}
    )
    monkeypatch.setattr(dataset, "_load_flow_day", load)
    monkeypatch.setattr(
        dataset,
        "build_price_discovery_day",
        lambda *, period, **kw: _synthetic_panel_day(period),
    )
    monkeypatch.setattr(dataset.PriceDiscoverySymbolDataset, "validate", validate)
    bundle = dataset.build_price_discovery_datasets(
        None, contract, implementation_path="unused"
    )
    assert validations == list(FLOW_SYMBOLS)
    assert seen == [day.month for day in contract.days[:66]]
    assert all(value.rows == 132 for value in bundle.symbols)
    assert bundle.bundle_sha256 == dataset._bundle_sha256(bundle)


@pytest.mark.parametrize(
    "kind", ["duplicate", "period_mismatch", "invalid_month", "inventory", "progress"]
)
def test_price_discovery_panel_admits_complete_calendar_before_source(
    kind, monkeypatch
):
    from simple_ai_trading import price_discovery_dataset as dataset
    from types import SimpleNamespace

    contract = _synthetic_development_contract()
    options = {"implementation_path": "unused"}
    if kind == "duplicate":
        days = list(contract.days)
        days[2] = days[1]
        contract.days = tuple(days)
    elif kind == "period_mismatch":
        days = list(contract.days)
        days[2] = SimpleNamespace(month=days[2].month, period=days[1].period)
        contract.days = tuple(days)
    elif kind == "invalid_month":
        days = list(contract.days)
        days[2] = SimpleNamespace(month=202001, period=days[2].period)
        contract.days = tuple(days)
    elif kind == "inventory":
        contract.inventory_sha256 = True
    else:
        options["progress"] = True
    monkeypatch.setattr(
        dataset,
        "_load_implementation",
        lambda *a: pytest.fail("invalid calendar reached file read"),
    )
    with pytest.raises(ValueError):
        dataset.build_price_discovery_datasets(None, contract, **options)


def test_price_discovery_panel_checks_implementation_and_feature_budget_before_assembly(
    monkeypatch,
):
    from simple_ai_trading import price_discovery_dataset as dataset

    contract = _synthetic_development_contract()
    monkeypatch.setattr(
        dataset, "_load_implementation", lambda *a: {"implementation_sha256": True}
    )
    with pytest.raises(ValueError, match="implementation identity"):
        dataset.build_price_discovery_datasets(
            None, contract, implementation_path="unused"
        )
    monkeypatch.setattr(
        dataset, "_load_implementation", lambda *a: {"implementation_sha256": "b" * 64}
    )
    monkeypatch.setattr(dataset, "_MAX_FEATURE_BYTES", 1)
    monkeypatch.setattr(dataset, "_load_flow_day", lambda *a, **k: {})
    monkeypatch.setattr(
        dataset,
        "build_price_discovery_day",
        lambda *, period, **kw: _synthetic_panel_day(period),
    )
    with pytest.raises(ValueError, match="feature memory budget"):
        dataset.build_price_discovery_datasets(
            None, contract, implementation_path="unused"
        )


@pytest.mark.parametrize("value", [True, 2020.5, "24249", 0, 120000])
def test_price_discovery_month_label_requires_native_calendar_ordinal(value):
    from simple_ai_trading.price_discovery_dataset import month_label

    with pytest.raises(ValueError, match="native calendar integer"):
        month_label(value)


def test_price_discovery_month_ordinal_and_label_are_exact_inverses():
    from simple_ai_trading.price_discovery_dataset import _month_ordinal, month_label

    for month in ("0001-01", "2020-10", "2026-03", "9999-12"):
        assert month_label(_month_ordinal(month)) == month
    with pytest.raises(ValueError):
        _month_ordinal("2026-3")
    with pytest.raises(ValueError, match="native YYYY-MM"):
        _month_ordinal("２０２６-03")


def test_price_discovery_corpus_loads_registered_numeric_field_dtypes():
    columns = _synthetic_flow_corpus_columns()
    result = _read_synthetic_flow_corpus(columns)
    for stream in result.values():
        assert stream["open"].dtype == np.float64
        assert stream["aggregate_count"].dtype == np.uint32
        assert stream["last_trade_age_seconds"].shape == (SECONDS_PER_DAY,)
