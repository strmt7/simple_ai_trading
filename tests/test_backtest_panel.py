"""Comprehensive unit tests for the backtest panel module."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import pytest

from simple_ai_trading.advanced_model import (
    advanced_feature_dimension,
    advanced_feature_signature,
    default_config_for,
    make_advanced_rows,
)
from simple_ai_trading.api import Candle
from simple_ai_trading.backtest import BacktestResult
from simple_ai_trading.backtest_panel import (
    BacktestRequest,
    PanelListing,
    _load_panel_model,
    _zero_model,
    build_report_filename,
    describe_supported_intervals,
    estimated_candle_count,
    filter_candles,
    list_reports,
    load_candles_from_json,
    parse_date_ms,
    run_panel,
)
from simple_ai_trading.features import ModelRow, feature_signature
from simple_ai_trading.model import ModelLoadError, TrainedModel, serialize_model
from simple_ai_trading.types import StrategyConfig


# ----- BacktestRequest.validated_interval ----------------------------------


def test_validated_interval_spot_ok() -> None:
    req = BacktestRequest(interval="5m", market_type="spot")
    assert req.validated_interval() == "5m"


def test_validated_interval_futures_ok() -> None:
    req = BacktestRequest(interval="15m", market_type="futures")
    assert req.validated_interval() == "15m"


def test_validated_interval_spot_rejects_bad() -> None:
    req = BacktestRequest(interval="7m", market_type="spot")
    with pytest.raises(ValueError):
        req.validated_interval()


def test_validated_interval_futures_rejects_spot_only() -> None:
    # "1s" is spot only, futures should reject it
    req = BacktestRequest(interval="1s", market_type="futures")
    with pytest.raises(ValueError):
        req.validated_interval()


# ----- parse_date_ms --------------------------------------------------------


def test_parse_date_ms_none_returns_none() -> None:
    assert parse_date_ms(None) is None


def test_parse_date_ms_empty_returns_none() -> None:
    assert parse_date_ms("") is None


def test_parse_date_ms_ymd_start_of_day() -> None:
    ms = parse_date_ms("2026-01-01")
    # 2026-01-01T00:00:00Z
    assert ms == 1767225600000


def test_parse_date_ms_ymd_end_of_day() -> None:
    ms = parse_date_ms("2026-01-01", end_of_day=True)
    # 2026-01-01T23:59:59.999Z
    assert ms == 1767311999999


def test_parse_date_ms_iso_with_seconds() -> None:
    ms = parse_date_ms("2026-01-02T03:04:05")
    assert isinstance(ms, int)
    assert ms > 0


def test_parse_date_ms_iso_without_seconds() -> None:
    ms = parse_date_ms("2026-01-02T03:04")
    assert isinstance(ms, int)


def test_parse_date_ms_keeps_iso_offset_and_milliseconds() -> None:
    assert parse_date_ms("2026-01-01T02:00:00.123+02:00") == 1767225600123
    assert parse_date_ms("2026-01-01T00:00:00.123Z", end_of_day=True) == 1767225600123
    assert parse_date_ms("1767225600123") == 1767225600123
    assert parse_date_ms("   ") is None


def test_parse_date_ms_invalid_raises() -> None:
    with pytest.raises(ValueError):
        parse_date_ms("not a date")


# ----- filter_candles -------------------------------------------------------


def _make_candles(close_times: list[int]) -> list[Candle]:
    return [
        Candle(
            open_time=t - 1000,
            open=100.0,
            high=105.0,
            low=95.0,
            close=100.0,
            volume=1.0,
            close_time=t,
        )
        for t in close_times
    ]


def test_filter_candles_no_bounds_returns_all() -> None:
    candles = _make_candles([1, 2, 3])
    assert filter_candles(candles, start_ms=None, end_ms=None) == candles


def test_filter_candles_with_bounds_filters() -> None:
    candles = _make_candles([10, 20, 30, 40])
    filtered = filter_candles(candles, start_ms=15, end_ms=35)
    assert [c.close_time for c in filtered] == [20, 30]


# ----- build_report_filename -----------------------------------------------


def test_build_report_filename_with_tag() -> None:
    req = BacktestRequest(interval="5m", market_type="spot", tag="MyTag!")
    name = build_report_filename(req, ts_ms=0)
    assert name.startswith("backtest_MyTag_spot_5m_")
    assert name.endswith(".json")


def test_build_report_filename_falls_back_to_objective() -> None:
    req = BacktestRequest(interval="5m", market_type="spot", tag="", objective="default")
    name = build_report_filename(req, ts_ms=0)
    assert "default" in name


def test_build_report_filename_falls_back_to_untagged() -> None:
    req = BacktestRequest(interval="5m", market_type="spot", tag="", objective=None)
    name = build_report_filename(req, ts_ms=0)
    assert "untagged" in name


def test_build_report_filename_sanitizes_weird_chars() -> None:
    req = BacktestRequest(interval="5m", market_type="spot", tag="!!!@@@$$$")
    name = build_report_filename(req, ts_ms=0)
    # the sanitized tag is empty after stripping, so it falls back to untagged
    assert "untagged" in name


def test_build_report_filename_truncates_long_tags() -> None:
    req = BacktestRequest(
        interval="5m", market_type="spot",
        tag="abcdefghij" * 10,  # 100 chars, must truncate to 40
    )
    name = build_report_filename(req, ts_ms=1_600_000_000_000)
    # tag portion bounded to <= 40 chars
    tag_part = name.split("_")[1]
    assert len(tag_part) <= 40


# ----- load_candles_from_json ----------------------------------------------


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_load_candles_from_json_happy(tmp_path: Path, encoding: str) -> None:
    path = tmp_path / "candles.json"
    payload = [
        {
            "open_time": 1, "close_time": 60,
            "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 10.0,
        },
        {
            "open_time": 61, "close_time": 120,
            "open": 1.5, "high": 2.5, "low": 1.0, "close": 2.0, "volume": 20.0,
        },
    ]
    path.write_text(json.dumps(payload), encoding=encoding)
    candles = load_candles_from_json(str(path))
    assert len(candles) == 2
    assert candles[0].close == 1.5


def test_load_candles_from_json_not_a_list_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_candles_from_json(str(path))


def test_candle_readers_report_decoder_recursion(tmp_path, monkeypatch, capsys):
    from simple_ai_trading import cli

    path = tmp_path / "history.json"
    body = "[" * 20_000 + "null" + "]" * 20_000
    path.write_text(body, encoding="utf-8")

    def nesting_limit(document, *, object_pairs_hook):
        assert document == body
        assert callable(object_pairs_hook)
        raise RecursionError("synthetic candle JSON decoder recursion limit")

    monkeypatch.setattr(
        "simple_ai_trading.market_data.json",
        SimpleNamespace(loads=nesting_limit),
    )

    with pytest.raises(ValueError, match="Candle JSON nesting exceeds decoder limit"):
        load_candles_from_json(str(path))

    assert (
        cli._load_rows_for_command(str(path), label="Backtest data load failed") is None
    )
    assert (
        "Backtest data load failed: Candle JSON nesting exceeds decoder limit"
        in capsys.readouterr().err
    )
    assert path.read_text(encoding="utf-8") == body


def test_json_candle_readers_preserve_valid_native_fields(
    tmp_path: Path,
) -> None:
    from simple_ai_trading import cli

    candle = {
        "open_time": 60_000,
        "close_time": 119_999,
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "volume": 1.0,
        "quote_volume": 100.5,
        "trade_count": "9007199254740993",
        "taker_buy_base_volume": 0.25,
        "taker_buy_quote_volume": 25.0,
    }
    path = tmp_path / "native-candles.json"
    path.write_text(
        json.dumps(
            [
                candle,
                {**candle, "open_time": 0.5},
                {**candle, "volume": True},
                {**candle, "quote_volume": "NaN"},
                {**candle, "close_time": 59_999},
                {**candle, "close": 110.0},
                {**candle, "volume": -1.0},
                {**candle, "quote_volume": -1.0},
                {**candle, "taker_buy_base_volume": -1.0},
                {**candle, "taker_buy_quote_volume": -1.0},
            ]
        ),
        encoding="utf-8",
    )

    panel_candles = load_candles_from_json(str(path))
    cli_candles = cli._rows_from_json(str(path))

    assert panel_candles == cli_candles
    assert len(panel_candles) == 1
    result = panel_candles[0]
    assert result.open_time == 60_000
    assert result.quote_volume == 100.5
    assert result.trade_count == 9_007_199_254_740_993
    assert (result.taker_buy_base_volume, result.taker_buy_quote_volume) == (0.25, 25.0)


@pytest.mark.parametrize(
    ("field", "earlier_value"),
    [("open_time", "-1"), ("close", "0"), ("trade_count", "-1")],
)
def test_json_candle_readers_skip_duplicate_fields(
    tmp_path: Path, field: str, earlier_value: str
) -> None:
    from simple_ai_trading import cli

    first, ambiguous, last = _synthetic_candles(n=3)
    repeated = f'{{"{field}": {earlier_value}, {json.dumps(asdict(ambiguous))[1:]}'
    unaffected = (
        json.dumps(asdict(last))[:-1] + ', "metadata": {"source": 1, "source": 2}}'
    )
    path = tmp_path / "duplicate-fields.json"
    path.write_text(
        f"[{json.dumps(asdict(first))}, {repeated}, {unaffected}]", encoding="utf-8"
    )

    assert load_candles_from_json(str(path)) == [first, last]
    assert cli._rows_from_json(str(path)) == [first, last]


@pytest.mark.parametrize(
    "updates",
    [
        {"open_time": -1},
        {"open_time": -2, "close_time": -1},
        {"trade_count": -1},
    ],
)
def test_json_candle_readers_skip_negative_integer_fields(
    tmp_path: Path, updates: dict[str, int]
) -> None:
    from simple_ai_trading import cli

    first, invalid, last = _synthetic_candles(n=3)
    path = tmp_path / "negative-fields.json"
    path.write_text(
        json.dumps([asdict(first), {**asdict(invalid), **updates}, asdict(last)]),
        encoding="utf-8",
    )

    assert load_candles_from_json(str(path)) == [first, last]
    assert cli._rows_from_json(str(path)) == [first, last]


def test_json_candle_readers_preserve_their_volume_defaults(tmp_path: Path) -> None:
    from simple_ai_trading import cli

    candle = {
        "open_time": 60_000,
        "close_time": 119_999,
        "open": 100,
        "high": 101,
        "low": 99,
        "close": 100,
    }
    path = tmp_path / "legacy-candles.json"
    path.write_text(json.dumps([candle]), encoding="utf-8")

    assert load_candles_from_json(str(path))[0].volume == 0.0
    assert cli._rows_from_json(str(path)) == []


def test_load_candles_from_json_skips_malformed(tmp_path: Path) -> None:
    path = tmp_path / "mixed.json"
    payload = [
        "not a dict",
        {"open_time": 1, "close_time": 60, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5},
        # volume defaults; missing high key => skipped
        {"open_time": 2, "close_time": 61, "open": 1.0, "low": 0.5, "close": 1.2},
        # bad float value
        {"open_time": "x", "close_time": 62, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.3},
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")
    candles = load_candles_from_json(str(path))
    assert len(candles) == 1
    assert candles[0].close == 1.5


# ----- _zero_model ----------------------------------------------------------


def test_zero_model_shape() -> None:
    model = _zero_model(4)
    assert model.feature_dim == 4
    assert model.weights == [0.0] * 4
    assert model.bias == 0.0
    assert model.feature_means == [0.0] * 4
    assert model.feature_stds == [1.0] * 4


# ----- _load_panel_model ---------------------------------------------------


def test_load_panel_model_no_path() -> None:
    model, resolved = _load_panel_model(None, loader=lambda p: None)
    assert model is None
    assert resolved is None


def test_load_panel_model_loader_success() -> None:
    expected = _zero_model(2)

    def loader(path: Path) -> TrainedModel:
        return expected

    model, resolved = _load_panel_model("some/path.json", loader=loader)
    assert model is expected
    assert resolved == "some/path.json"


def test_load_panel_model_file_not_found() -> None:
    def loader(path: Path) -> TrainedModel:
        raise FileNotFoundError(path)

    model, resolved = _load_panel_model("missing.json", loader=loader)
    assert model is None
    assert resolved == "missing.json"


def test_load_panel_model_unusable_artifact() -> None:
    def loader(path: Path) -> TrainedModel:
        raise ModelLoadError("bad model")

    model, resolved = _load_panel_model("bad.json", loader=loader)
    assert model is None
    assert resolved == "bad.json"


# ----- run_panel end-to-end ------------------------------------------------


def _synthetic_candles(n: int = 250, base: float = 100.0) -> list[Candle]:
    # Gentle upward walk so make_rows has enough data.
    candles: list[Candle] = []
    price = base
    for i in range(n):
        open_ = price
        close = price * (1.0 + 0.0005 * math.sin(i / 7.0) + 0.0001)
        high = max(open_, close) * 1.001
        low = min(open_, close) * 0.999
        candles.append(Candle(
            open_time=i * 60_000,
            open=open_,
            high=high,
            low=low,
            close=close,
            volume=1.0,
            close_time=i * 60_000 + 60_000,
        ))
        price = close
    return candles


@pytest.mark.parametrize("matching", [False, True])
def test_run_panel_checks_same_size_standard_model_signature(
    tmp_path: Path, matching: bool
) -> None:
    strategy = StrategyConfig()
    short_window, long_window = strategy.feature_windows
    names = strategy.enabled_features
    model = _zero_model(len(names))
    model.feature_signature = feature_signature(
        short_window if matching else short_window + 1,
        long_window,
        strategy.label_threshold,
        feature_version=strategy.feature_version,
        enabled_features=names,
    )
    path = tmp_path / "standard.json"
    serialize_model(model, path)
    request = BacktestRequest(
        interval="1m", model_path=str(path), compute_backend="cpu"
    )
    candles = _synthetic_candles()
    reports = tmp_path / "reports"

    if matching:
        report = run_panel(
            request, strategy, candles_loader=lambda _: candles, report_dir=reports
        )
        assert report.model_loaded
        assert report.rows_used > 0
    else:
        with pytest.raises(ValueError, match="standard model feature signature"):
            run_panel(
                request, strategy, candles_loader=lambda _: candles, report_dir=reports
            )
        assert not reports.exists()


@pytest.mark.parametrize("trade_tape", [False, True])
def test_run_panel_uses_saved_advanced_candidate_config(
    tmp_path: Path, trade_tape: bool
) -> None:
    strategy = StrategyConfig()
    default = default_config_for("conservative", strategy.enabled_features)
    candidate = replace(
        default,
        label_lookahead=19,
        trade_tape_windows=(3,) if trade_tape else (),
    )
    candles = _synthetic_candles(n=300)
    model = _zero_model(advanced_feature_dimension(candidate))
    model.feature_signature = advanced_feature_signature(candidate)
    path = tmp_path / "advanced.json"
    serialize_model(model, path)
    request = BacktestRequest(
        interval="1m", model_path=str(path), compute_backend="cpu", objective="default"
    )
    reports = tmp_path / "reports"

    if trade_tape:
        with pytest.raises(ValueError, match="requires aggregate trade inputs"):
            run_panel(
                request, strategy, candles_loader=lambda _: candles, report_dir=reports
            )
        assert not reports.exists()
    else:
        expected = make_advanced_rows(candles, candidate, compute_backend="cpu")
        original = make_advanced_rows(candles, default, compute_backend="cpu")
        assert 0 < len(expected) < len(original)
        report = run_panel(
            request, strategy, candles_loader=lambda _: candles, report_dir=reports
        )
        assert report.model_loaded
        assert report.rows_used == len(expected)


def test_run_panel_rejects_an_unrecognized_advanced_signature(tmp_path: Path) -> None:
    strategy = StrategyConfig()
    config = default_config_for("conservative", strategy.enabled_features)
    model = _zero_model(advanced_feature_dimension(config))
    model.feature_signature = "advanced_version=unknown"
    path = tmp_path / "unknown.json"
    serialize_model(model, path)
    request = BacktestRequest(
        interval="1m", model_path=str(path), compute_backend="cpu", objective="default"
    )
    reports = tmp_path / "reports"
    with pytest.raises(ValueError, match="advanced model feature signature"):
        run_panel(
            request,
            strategy,
            candles_loader=lambda _: _synthetic_candles(),
            report_dir=reports,
        )
    assert not reports.exists()


@pytest.mark.parametrize(
    "damage", ["negative_volume", "duplicate_close", "negative_count"]
)
def test_panel_coverage_excludes_invalid_json_candles(
    tmp_path: Path, damage: str
) -> None:
    candles = _synthetic_candles(n=120)
    rows = [json.dumps(asdict(candle)) for candle in candles]
    invalid = candles[75]
    if damage == "negative_volume":
        rows[75] = json.dumps(asdict(replace(invalid, quote_volume=-1.0)))
    elif damage == "duplicate_close":
        rows[75] = '{"close": 0, ' + rows[75][1:]
    else:
        rows[75] = json.dumps(asdict(replace(invalid, trade_count=-1)))
    data = tmp_path / "candles.json"
    data.write_text("[" + ",".join(rows) + "]", encoding="utf-8")
    request = BacktestRequest(interval="1m", data_path=str(data), compute_backend="cpu")

    report = run_panel(request, StrategyConfig(), report_dir=tmp_path / "reports")

    assert report.candles_used == 119
    assert report.data_coverage.candles_available == 119
    assert report.data_coverage.gap_count == 1
    assert report.data_coverage.integrity_status == "fail"


def test_panel_coverage_counts_unique_candles_closed_at_start(tmp_path: Path) -> None:
    candles = _synthetic_candles(n=120)
    last = candles[-1]
    forming = replace(
        last, open_time=last.close_time, close_time=last.close_time + 60_000
    )
    obsolete = replace(candles[75], quote_volume=200.0)
    request = BacktestRequest(interval="1m", compute_backend="cpu")
    strategy = StrategyConfig()

    def clock() -> float:
        return last.close_time / 1000

    clean = run_panel(
        request,
        strategy,
        candles_loader=lambda _: candles,
        report_dir=tmp_path / "clean",
        clock=clock,
    )
    mixed = run_panel(
        request,
        strategy,
        candles_loader=lambda _: [forming, obsolete, *reversed(candles)],
        report_dir=tmp_path / "mixed",
        clock=clock,
    )

    assert mixed.candles_used == clean.candles_used == 120
    assert mixed.data_coverage == clean.data_coverage
    assert mixed.rows_used == clean.rows_used
    assert mixed.result == clean.result
    assert mixed.data_coverage.used_end_ms == last.close_time


@pytest.mark.parametrize(
    "contents", [b"{", b"\xff", None], ids=["syntax", "encoding", "depth"]
)
def test_run_panel_uses_neutral_baseline_for_corrupt_model_file(
    tmp_path: Path, contents: bytes | None, monkeypatch
) -> None:
    path = tmp_path / "corrupt-model.json"
    if contents is None:
        contents = b"{}"

        def reject_nesting(document, *, object_pairs_hook):
            assert callable(object_pairs_hook)
            assert document == "{}"
            raise RecursionError("synthetic model JSON decoder recursion limit")

        monkeypatch.setattr(
            "simple_ai_trading.model.json",
            SimpleNamespace(loads=reject_nesting),
        )
    path.write_bytes(contents)
    request = BacktestRequest(
        interval="1m", model_path=str(path), compute_backend="cpu"
    )
    report = run_panel(
        request,
        StrategyConfig(),
        candles_loader=lambda _: _synthetic_candles(),
        report_dir=tmp_path / "reports",
    )

    assert not report.model_loaded
    assert report.model_path_resolved == path.as_posix()
    assert report.rows_used > 0
    assert (tmp_path / "reports" / report.filename).is_file()
    assert path.read_bytes() == contents


def test_run_panel_uses_neutral_baseline_when_model_path_is_a_directory(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "selected-model.json"
    model_dir.mkdir()
    retained = model_dir / "retained.txt"
    retained.write_text("operator data", encoding="utf-8")
    reports = tmp_path / "reports"
    report = run_panel(
        BacktestRequest(
            interval="1m", model_path=str(model_dir), compute_backend="cpu"
        ),
        StrategyConfig(),
        candles_loader=lambda _: _synthetic_candles(),
        report_dir=reports,
    )

    assert report.model_loaded is False
    assert report.model_path_resolved == model_dir.as_posix()
    assert report.rows_used > 0
    assert (reports / report.filename).is_file()
    assert retained.read_text(encoding="utf-8") == "operator data"


def test_run_panel_rejects_nonfinite_computed_model_scores(tmp_path: Path) -> None:
    strategy = StrategyConfig()
    model = _zero_model(len(strategy.enabled_features))
    model.weights[:2] = [2.0, -2.0]
    model.feature_means = [-1e308] * model.feature_dim
    path = tmp_path / "finite_coefficients.json"
    serialize_model(model, path)
    request = BacktestRequest(
        interval="1m", model_path=str(path), compute_backend="cpu"
    )
    reports = tmp_path / "reports"

    with pytest.raises(ValueError, match="model linear score must be finite"):
        run_panel(
            request,
            strategy,
            candles_loader=lambda _: _synthetic_candles(),
            report_dir=reports,
        )
    assert not reports.exists()


def test_run_panel_end_to_end_without_objective(tmp_path: Path) -> None:
    req = BacktestRequest(
        interval="5m",
        market_type="spot",
        start_ms=None,
        end_ms=None,
        model_path=None,
        data_path="ignored",
        starting_cash=1000.0,
        objective=None,
        tag="runpanel",
    )
    strat = StrategyConfig()
    candles = _synthetic_candles(n=300)

    def candles_loader(path: str) -> Sequence[Candle]:
        return candles

    def clock():
        return 1_700_000_000.0

    report = run_panel(
        req,
        strat,
        candles_loader=candles_loader,
        model_loader=lambda p: None,
        report_dir=tmp_path / "reports",
        clock=clock,
    )
    assert report.filename.startswith("backtest_runpanel_spot_5m_")
    report_file = (tmp_path / "reports") / report.filename
    assert report_file.exists()
    data = json.loads(report_file.read_text(encoding="utf-8"))
    assert data["tag"] == "runpanel"
    assert data["objective"]["name"] is None
    assert data["objective"]["score"] is None
    assert data["data_coverage"]["interval"] == "5m"
    assert data["data_coverage"]["candles_available"] == 300
    assert data["data_coverage"]["full_available_history_used"] is True
    assert "used_duration_years" in data["data_coverage"]


def test_panel_includes_last_millisecond_of_selected_day(tmp_path: Path) -> None:
    end_of_day = 1767311999999
    report = run_panel(
        BacktestRequest(
            interval="1s",
            start_ms=parse_date_ms("2026-01-01"),
            end_ms=parse_date_ms("2026-01-01", end_of_day=True),
        ),
        StrategyConfig(),
        candles_loader=lambda _path: _make_candles([end_of_day, end_of_day + 1_000]),
        clock=lambda: 1_767_312_000.0,
        report_dir=tmp_path,
    )
    assert report.candles_used == 1
    assert report.data_coverage.used_end_ms == end_of_day


def test_panel_rejects_reversed_window_before_reading_input(tmp_path: Path) -> None:
    def candles_loader(_path: str) -> Sequence[Candle]:
        pytest.fail("the panel read candles for an invalid window")

    output = tmp_path / "reports"
    with pytest.raises(ValueError, match="start.*end"):
        run_panel(
            BacktestRequest(interval="1m", start_ms=20, end_ms=10),
            StrategyConfig(),
            candles_loader=candles_loader,
            report_dir=output,
        )
    assert not output.exists()


@pytest.mark.parametrize(
    "cash",
    [float("nan"), float("inf"), float("-inf"), 10**400],
    ids=["nan", "positive-infinity", "negative-infinity", "outside-float-range"],
)
def test_panel_rejects_nonfinite_starting_cash_before_reading_input(
    tmp_path: Path,
    cash: float,
) -> None:
    def candles_loader(_path: str) -> Sequence[Candle]:
        pytest.fail("the panel read candles for an invalid starting balance")

    output = tmp_path / "reports"
    with pytest.raises(ValueError, match="starting cash.*finite"):
        run_panel(
            BacktestRequest(interval="1m", starting_cash=cash),
            StrategyConfig(),
            candles_loader=candles_loader,
            report_dir=output,
        )
    assert not output.exists()


def test_panel_refuses_to_publish_a_nonfinite_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from simple_ai_trading import backtest_panel

    real_run_backtest = backtest_panel.run_backtest

    def nonfinite_metrics(*args, **kwargs):
        return replace(real_run_backtest(*args, **kwargs), realized_pnl=float("inf"))

    monkeypatch.setattr(backtest_panel, "run_backtest", nonfinite_metrics)
    output = tmp_path / "reports"
    with pytest.raises(ValueError, match="JSON compliant"):
        run_panel(
            BacktestRequest(interval="1m", starting_cash=0.0),
            StrategyConfig(),
            candles_loader=lambda _path: [],
            clock=lambda: 1_700_000_000.0,
            report_dir=output,
        )
    assert not output.exists()


def test_panel_keeps_both_reports_at_the_same_instant(tmp_path: Path) -> None:
    def run(notes: str) -> Path:
        report = run_panel(
            BacktestRequest(interval="1m", tag="repeat", notes=notes),
            StrategyConfig(),
            candles_loader=lambda _path: [],
            clock=lambda: 1_700_000_000.125,
            report_dir=tmp_path,
        )
        return tmp_path / report.filename

    first = run("first invocation")
    original = first.read_bytes()
    second = run("second invocation")
    assert first != second
    assert first.read_bytes() == original
    assert json.loads(second.read_bytes())["request"]["notes"] == "second invocation"
    assert {item.path for item in list_reports(tmp_path)} == {first, second}


def test_panel_discards_temporary_report_when_publication_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_replace(_temporary: Path, _destination: Path) -> None:
        raise OSError("report could not be published")

    monkeypatch.setattr(
        "simple_ai_trading.storage._replace_with_transient_lock_retries",
        fail_replace,
    )
    with pytest.raises(OSError, match="report could not be published"):
        run_panel(
            BacktestRequest(interval="1m"),
            StrategyConfig(),
            candles_loader=lambda _path: [],
            clock=lambda: 1_700_000_000.0,
            report_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_run_panel_end_to_end_with_objective(tmp_path: Path) -> None:
    req = BacktestRequest(
        interval="5m",
        market_type="spot",
        start_ms=None,
        end_ms=None,
        model_path=None,
        data_path="ignored",
        starting_cash=1000.0,
        objective="default",
        tag="withobj",
    )
    strat = StrategyConfig()

    def candles_loader(path: str) -> Sequence[Candle]:
        return _synthetic_candles(n=300)

    report = run_panel(
        req,
        strat,
        candles_loader=candles_loader,
        model_loader=lambda p: None,
        report_dir=tmp_path / "reports",
        clock=lambda: 1_700_000_000.0,
    )
    report_path = (tmp_path / "reports") / report.filename
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["objective"]["name"] == "default"
    # score is a float, accepted is bool
    assert isinstance(data["objective"]["score"], (int, float))
    assert isinstance(data["objective"]["accepted"], bool)


def test_run_panel_applies_loaded_model_strategy_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    req = BacktestRequest(
        interval="5m",
        market_type="spot",
        model_path="model.json",
        data_path="ignored",
        starting_cash=1000.0,
        objective=None,
        tag="overlay",
    )
    model = _zero_model(13)
    model.strategy_overrides = {
        "risk_per_trade": 0.005,
        "signal_threshold": 0.64,
        "take_profit_pct": 0.04,
        "max_trades_per_day": 0.9,
    }
    captured: dict[str, float] = {}

    def fake_run_backtest(rows, loaded_model, strategy, **kwargs):
        captured["risk"] = strategy.risk_per_trade
        captured["threshold"] = strategy.signal_threshold
        captured["take"] = strategy.take_profit_pct
        captured["trade_cap"] = strategy.max_trades_per_day
        return BacktestResult(
            starting_cash=1000.0,
            ending_cash=1001.0,
            realized_pnl=1.0,
            win_rate=1.0,
            trades=1,
            max_drawdown=0.0,
            closed_trades=1,
            gross_exposure=10.0,
            total_fees=0.1,
            stopped_by_drawdown=False,
            max_exposure=10.0,
            trades_per_day_cap_hit=0,
        )

    monkeypatch.setattr("simple_ai_trading.backtest_panel.run_backtest", fake_run_backtest)

    run_panel(
        req,
        StrategyConfig(
            risk_per_trade=0.02,
            signal_threshold=0.58,
            take_profit_pct=0.03,
            max_trades_per_day=4,
        ),
        candles_loader=lambda _path: _synthetic_candles(n=300),
        model_loader=lambda _path: model,
        report_dir=tmp_path / "reports",
        clock=lambda: 1_700_000_000.0,
    )

    assert captured == {"risk": 0.005, "threshold": 0.64, "take": 0.04, "trade_cap": 4}


def test_run_panel_uses_execution_db_and_records_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from simple_ai_trading.market_store import MarketDataStore

    db_file = tmp_path / "market.sqlite"
    with MarketDataStore(db_file) as store:
        store.insert_top_of_book_snapshot(
            "binance",
            "BTCUSDC",
            "spot",
            {"bidPrice": "100.00", "bidQty": "100", "askPrice": "100.04", "askQty": "100"},
            ts_ms=1_700_000_000_000,
            ingested_at_ms=1_700_000_000_010,
        )
    req = BacktestRequest(
        interval="5m",
        market_type="spot",
        symbol="BTCUSDC",
        model_path="model.json",
        data_path="ignored",
        execution_db=str(db_file),
        starting_cash=1000.0,
        tag="profile",
    )
    captured: dict[str, object] = {}

    def fake_run_backtest(rows, loaded_model, strategy, **kwargs):
        captured["profile"] = kwargs.get("symbol_profile")
        return BacktestResult(
            starting_cash=1000.0,
            ending_cash=1001.0,
            realized_pnl=1.0,
            win_rate=1.0,
            trades=1,
            max_drawdown=0.0,
            closed_trades=1,
            gross_exposure=10.0,
            total_fees=0.1,
            stopped_by_drawdown=False,
            max_exposure=10.0,
            trades_per_day_cap_hit=0,
        )

    monkeypatch.setattr("simple_ai_trading.backtest_panel.run_backtest", fake_run_backtest)

    report = run_panel(
        req,
        StrategyConfig(max_spread_bps=5.0),
        candles_loader=lambda _path: _synthetic_candles(n=300),
        model_loader=lambda _path: _zero_model(13),
        report_dir=tmp_path / "reports",
        clock=lambda: 1_700_000_000.5,
    )

    assert getattr(captured["profile"], "symbol") == "BTCUSDC"
    data = json.loads(((tmp_path / "reports") / report.filename).read_text(encoding="utf-8"))
    assert data["execution_profile"]["source"] == "top_of_book:binance"
    assert data["execution_profile"]["profile"]["symbol"] == "BTCUSDC"


def test_run_panel_rejects_mismatched_model_dimension(tmp_path: Path) -> None:
    req = BacktestRequest(
        interval="5m",
        market_type="spot",
        model_path="standard-model.json",
        data_path="ignored",
        objective="default",
        tag="mismatch",
    )
    mismatched_model = TrainedModel(
        weights=[0.0] * 13,
        bias=0.0,
        feature_dim=13,
        epochs=1,
        feature_means=[0.0] * 13,
        feature_stds=[1.0] * 13,
    )

    with pytest.raises(ValueError, match="train-suite model_<objective>"):
        run_panel(
            req,
            StrategyConfig(),
            candles_loader=lambda _path: _synthetic_candles(n=300),
            model_loader=lambda _path: mismatched_model,
            report_dir=tmp_path / "reports",
        )


def test_run_panel_passes_compute_backend_to_standard_rows(tmp_path: Path, monkeypatch) -> None:
    req = BacktestRequest(
        interval="5m",
        market_type="spot",
        data_path="ignored",
        compute_backend="directml",
        tag="gpu-standard",
    )
    captured: dict[str, object] = {}
    row = ModelRow(timestamp=1, close=100.0, features=(0.1,), label=1)

    def fake_make_rows(_candles, *_args, **kwargs):
        captured["backend"] = kwargs.get("compute_backend")
        return [row]

    monkeypatch.setattr("simple_ai_trading.backtest_panel.make_rows", fake_make_rows)

    report = run_panel(
        req,
        StrategyConfig(),
        candles_loader=lambda _path: _synthetic_candles(n=100),
        model_loader=lambda _path: _zero_model(1),
        report_dir=tmp_path / "reports",
        clock=lambda: 1_700_000_000.5,
    )

    assert captured["backend"] == "directml"
    assert report.rows_used == 1


def test_run_panel_passes_compute_backend_to_objective_rows(tmp_path: Path, monkeypatch) -> None:
    req = BacktestRequest(
        interval="5m",
        market_type="spot",
        data_path="ignored",
        objective="default",
        compute_backend="directml",
        tag="gpu-objective",
    )
    captured: dict[str, object] = {}
    row = ModelRow(timestamp=1, close=100.0, features=(0.1,), label=1)

    def fake_make_advanced_rows(_candles, _cfg, **kwargs):
        captured["backend"] = kwargs.get("compute_backend")
        return [row]

    monkeypatch.setattr("simple_ai_trading.backtest_panel.make_advanced_rows", fake_make_advanced_rows)

    report = run_panel(
        req,
        StrategyConfig(),
        candles_loader=lambda _path: _synthetic_candles(n=100),
        model_loader=lambda _path: _zero_model(1),
        report_dir=tmp_path / "reports",
        clock=lambda: 1_700_000_000.5,
    )

    assert captured["backend"] == "directml"
    assert report.rows_used == 1


# ----- list_reports --------------------------------------------------------


def test_list_reports_empty_dir(tmp_path: Path) -> None:
    assert list_reports(tmp_path / "does-not-exist") == []
    # existing but empty dir
    empty = tmp_path / "empty"
    empty.mkdir()
    assert list_reports(empty) == []


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_list_reports_valid_and_malformed(tmp_path: Path, encoding: str) -> None:
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    valid = {
        "request": {"tag": "foo", "interval": "5m", "market_type": "spot"},
        "finished_at_ms": 1_700_000_000_000,
    }
    (report_dir / "backtest_foo_spot_5m_20260101.json").write_text(
        json.dumps(valid),
        encoding=encoding,
    )
    (report_dir / "backtest_bad.json").write_text("not json", encoding="utf-8")
    listings = list_reports(report_dir)
    assert len(listings) == 1
    assert isinstance(listings[0], PanelListing)
    assert listings[0].tag == "foo"
    # asdict coverage
    d = listings[0].asdict()
    assert d["tag"] == "foo"
    assert d["market"] == "spot"


# ----- describe_supported_intervals ----------------------------------------


def test_describe_supported_intervals_spot() -> None:
    text = describe_supported_intervals("spot")
    assert "5m" in text
    assert "1s" in text


def test_describe_supported_intervals_futures() -> None:
    text = describe_supported_intervals("futures")
    assert "5m" in text
    assert "1s" not in text


# ----- estimated_candle_count ----------------------------------------------


def test_estimated_candle_count_open_bounds_returns_zero() -> None:
    req = BacktestRequest(interval="5m", start_ms=None, end_ms=1_000)
    assert estimated_candle_count(req) == 0
    req2 = BacktestRequest(interval="5m", start_ms=1_000, end_ms=None)
    assert estimated_candle_count(req2) == 0


def test_estimated_candle_count_zero_minute_window() -> None:
    req = BacktestRequest(interval="5m", start_ms=1_000, end_ms=1_000)
    assert estimated_candle_count(req) == 0


def test_estimated_candle_count_realistic_window() -> None:
    # 1 hour window at 5m should produce 12 candles
    req = BacktestRequest(interval="5m", start_ms=0, end_ms=3600 * 1000)
    assert estimated_candle_count(req) == 12


def test_estimated_candle_count_uses_one_second_windows() -> None:
    request = BacktestRequest(
        interval="1s", market_type="spot", start_ms=12_000, end_ms=17_750
    )
    assert estimated_candle_count(request) == 5


@pytest.mark.parametrize(
    ("epoch_ms", "expected"),
    [
        (-62135596799999, "0001-01-01T00:00:00.001000+00:00"),
        (-1, "1969-12-31T23:59:59.999000+00:00"),
        (1.25, "1970-01-01T00:00:00.001250+00:00"),
        (1796424000001, "2026-12-04T22:40:00.001000+00:00"),
        (253402300799999, "9999-12-31T23:59:59.999000+00:00"),
    ],
)
def test_report_catalog_formats_retained_epoch_milliseconds_exactly(
    tmp_path: Path, epoch_ms: int | float, expected: str
) -> None:
    path = tmp_path / "backtest_clock.json"
    path.write_text(json.dumps({"finished_at_ms": epoch_ms}), encoding="utf-8")

    assert [listing.created_at for listing in list_reports(tmp_path)] == [expected]


@pytest.mark.parametrize("field", ["tag", "interval", "market_type"])
def test_report_catalog_skips_container_metadata(tmp_path: Path, field: str) -> None:
    valid = tmp_path / "backtest_01.json"
    malformed = tmp_path / "backtest_02.json"
    valid.write_text(json.dumps({"request": {"tag": "retained"}}), encoding="utf-8")
    original = json.dumps({"request": {field: {"value": "invalid"}}})
    malformed.write_text(original, encoding="utf-8")

    assert [listing.path for listing in list_reports(tmp_path)] == [valid]
    assert malformed.read_text(encoding="utf-8") == original


def test_report_catalog_keeps_valid_reports_when_metadata_is_malformed(tmp_path):
    from simple_ai_trading import backtest_catalog
    from simple_ai_trading.intervals import (
        describe_supported_intervals as interval_text,
    )

    assert list_reports is backtest_catalog.list_reports
    assert PanelListing is backtest_catalog.PanelListing
    assert describe_supported_intervals is interval_text
    reports = {
        "01": {},
        "02": {
            "request": {"tag": "retained", "interval": "5m", "market_type": "spot"},
            "finished_at_ms": 1000,
        },
        "03": [],
        "04": {"request": []},
        "05": {"finished_at_ms": 10**80},
        "06": {"finished_at_ms": "invalid"},
    }
    for name, report in reports.items():
        (tmp_path / f"backtest_{name}.json").write_text(
            json.dumps(report), encoding="utf-8"
        )
    (tmp_path / "backtest_07.json").write_bytes(b"\xff")
    result = list_reports(tmp_path)
    assert [entry.path.name for entry in result] == [
        "backtest_02.json",
        "backtest_01.json",
    ]
    assert result[0].asdict() == {
        "path": str(tmp_path / "backtest_02.json"),
        "tag": "retained",
        "interval": "5m",
        "market": "spot",
        "created_at": "1970-01-01T00:00:01+00:00",
    }
