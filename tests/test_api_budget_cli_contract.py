"""Local rate-budget reporting qualifies scope, clocks and request bounds."""

import argparse
import json

import pytest

from simple_ai_trading import api_budget_cli, cli
from simple_ai_trading.api_budget import build_api_budget_report
from simple_ai_trading.market_store import MarketDataStore
from simple_ai_trading.types import RuntimeConfig, config_paths


@pytest.mark.parametrize("value", [True, -1, 1.5, float("inf"), float("nan"), 1 << 63])
def test_budget_freshness_rejects_invalid_maximum_age(value):
    assert not api_budget_cli.api_budget_snapshot_is_fresh(
        {"generated_at_ms": 1_000}, now_ms=1_000, max_age_ms=value
    )


def test_budget_freshness_preserves_zero_age_and_exact_boundary():
    sample = {"generated_at_ms": 9_007_199_254_740_993}
    clock = sample["generated_at_ms"]
    assert api_budget_cli.api_budget_snapshot_is_fresh(
        sample, now_ms=clock, max_age_ms=0
    )
    assert not api_budget_cli.api_budget_snapshot_is_fresh(
        sample, now_ms=clock + 1, max_age_ms=0
    )
    assert api_budget_cli.api_budget_snapshot_is_fresh(
        sample, now_ms=clock + 1, max_age_ms=1
    )


@pytest.mark.parametrize("value", [-1, -1.0, True, 1.5])
def test_budget_construction_rejects_invalid_generation_clock(value):
    with pytest.raises(ValueError):
        build_api_budget_report(market_type="spot", generated_at_ms=value)


@pytest.mark.parametrize(
    "options",
    [
        {"max_age_seconds": True},
        {"max_age_seconds": -1},
        {"max_age_seconds": 90.5},
        {"max_age_seconds": float("inf")},
        {"max_age_seconds": 1 << 63},
        {"db": None},
        {"db": ""},
        {"cached_only": "false"},
        {"refresh": 1},
        {"json": 1},
        {"compact": None},
    ],
)
def test_invalid_budget_request_never_loads_profile_or_samples(
    monkeypatch, capsys, options
):
    def unexpected(*_args, **_kwargs):
        pytest.fail("invalid request reached configuration or sampling")

    monkeypatch.setattr(api_budget_cli, "read_api_budget_cache", unexpected)
    monkeypatch.setattr(api_budget_cli, "_refresh_report", unexpected)
    assert (
        api_budget_cli.command_api_budget(
            argparse.Namespace(**options), runtime_loader=unexpected
        )
        == 2
    )
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "reporter", [api_budget_cli.command_api_budget, cli.command_api_budget]
)
@pytest.mark.parametrize(
    "invalid", [b'{"market_type":"spot","market_type":"futures"}', b'{"x":NaN}', b"[]"]
)
def test_budget_rejects_ambiguous_runtime_before_cache_or_refresh(
    tmp_path, monkeypatch, capsys, reporter, invalid
):
    monkeypatch.setenv("HOME", str(tmp_path))
    profile = config_paths()["runtime"]
    profile.parent.mkdir(parents=True)
    profile.write_bytes(invalid)
    database = tmp_path / "market.sqlite"

    def unexpected(*_args, **_kwargs):
        pytest.fail("ambiguous configuration reached sampling")

    monkeypatch.setattr(api_budget_cli, "read_api_budget_cache", unexpected)
    monkeypatch.setattr(api_budget_cli, "_refresh_report", unexpected)
    assert (
        reporter(argparse.Namespace(db=database, market="spot", cached_only=True)) == 2
    )
    assert capsys.readouterr().err == "Local configuration is unavailable.\n"
    assert profile.read_bytes() == invalid
    assert not database.exists()


@pytest.mark.parametrize("market", ["futures", "", None, ["spot"]])
def test_cached_budget_does_not_admit_a_conflicting_explicit_market(
    tmp_path, monkeypatch, capsys, market
):
    database = tmp_path / "market.sqlite"
    original = {"generated_at_ms": 1, "market_type": market, "lines": []}
    with MarketDataStore(database) as store:
        store.insert_api_rate_limit_snapshot("binance", "spot", original, ts_ms=1)
    before = database.read_bytes()

    def unexpected(*_args, **_kwargs):
        pytest.fail("cached-only command attempted provider refresh")

    monkeypatch.setattr(api_budget_cli, "_refresh_report", unexpected)
    assert (
        api_budget_cli.command_api_budget(
            argparse.Namespace(db=database, market="spot", cached_only=True, json=True),
            runtime_loader=lambda: RuntimeConfig(market_type="spot"),
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == {}
    assert database.read_bytes() == before


@pytest.mark.parametrize("include_market", [True, False])
def test_cached_budget_retains_compatible_legacy_scope(tmp_path, include_market):
    database = tmp_path / "market.sqlite"
    payload = {"generated_at_ms": 1}
    if include_market:
        payload["market_type"] = "spot"
    with MarketDataStore(database) as store:
        store.insert_api_rate_limit_snapshot("binance", "spot", payload, ts_ms=1)
    assert api_budget_cli.read_api_budget_cache(database, "spot") == payload


def test_budget_json_rejects_unusable_injected_report(monkeypatch, capsys):
    monkeypatch.setattr(
        api_budget_cli,
        "read_api_budget_cache",
        lambda *_args: {"generated_at_ms": 1, "remaining": float("nan")},
    )
    assert (
        api_budget_cli.command_api_budget(
            argparse.Namespace(cached_only=True, json=True),
            runtime_loader=RuntimeConfig,
        )
        == 2
    )
    output = capsys.readouterr()
    assert output.out == ""
    assert "sample is unavailable" in output.err


@pytest.mark.parametrize("requested,expected", [(0, 90), (1, 60), (90, 90), (200, 120)])
def test_budget_preserves_supported_automatic_refresh_age(
    monkeypatch, capsys, requested, expected
):
    sample = {"generated_at_ms": 1, "market_type": "spot"}
    monkeypatch.setattr(api_budget_cli, "read_api_budget_cache", lambda *_args: sample)

    def fresh(payload, *, max_age_ms):
        assert payload is sample
        assert max_age_ms == expected * 1000
        return True

    monkeypatch.setattr(api_budget_cli, "api_budget_snapshot_is_fresh", fresh)
    assert (
        api_budget_cli.command_api_budget(
            argparse.Namespace(max_age_seconds=requested, json=True),
            runtime_loader=RuntimeConfig,
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == sample
