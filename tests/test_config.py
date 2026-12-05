from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

import simple_ai_trading

from simple_ai_trading.config import (
    _read_config_json,
    load_runtime,
    load_strategy,
    prompt_runtime,
    save_runtime,
    save_strategy,
)
from simple_ai_trading.config import (
    config_paths,
)
from simple_ai_trading.types import RuntimeConfig, StrategyConfig


def test_configuration_import_works_without_feature_construction() -> None:
    package_root = Path(simple_ai_trading.__file__).parent.parent
    probe = """
import importlib.abc
import sys

sys.path.insert(0, sys.argv[1])

class NoFeatureBuilder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "simple_ai_trading.features":
            raise ImportError("the feature construction implementation is unavailable")

sys.meta_path.insert(0, NoFeatureBuilder())
from simple_ai_trading.config import RuntimeConfig, StrategyConfig

assert RuntimeConfig().symbol == "BTCUSDC"
assert StrategyConfig(enabled_features=("rsi", "momentum_1")).enabled_features == ("rsi", "momentum_1")
assert "simple_ai_trading.features" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(package_root)],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_save_and_load_runtime(tmp_path: Path, monkeypatch) -> None:
    # isolate config path by patching home
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = RuntimeConfig(api_key="a", api_secret="b", symbol="BTCUSDC", interval="15m", dry_run=True)
    save_runtime(cfg)
    loaded = load_runtime()
    assert loaded.api_key == "a"
    assert loaded.api_secret == "b"


def test_prompt_runtime_updates(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    inputs = iter(["spot", "BTCUSDC", "15m", "n", "y", "n", "n"])
    def fake_input(prompt: str) -> str:
        return next(inputs)

    responses = iter(["api_key", "api_secret"])
    out = prompt_runtime(RuntimeConfig(), key_getter=fake_input, secret_getter=lambda _: next(responses))
    assert out.symbol == "BTCUSDC"
    assert out.interval == "15m"
    assert not out.testnet
    assert out.demo is True
    assert out.api_key == "api_key"
    assert out.api_secret == "api_secret"
    assert not out.dry_run


def test_prompt_runtime_rejects_invalid_market_and_accepts_supported_symbol(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    current = RuntimeConfig(symbol="BTCUSDC", market_type="futures")

    inputs = iter(["margin", "ETHUSDC", "1h", "y", "n", "y", "y"])

    def fake_input(_prompt: str) -> str:
        return next(inputs)

    responses = iter(["", ""])
    out = prompt_runtime(current, key_getter=fake_input, secret_getter=lambda _: next(responses))
    assert out.market_type == "futures"
    assert out.symbol == "ETHUSDC"
    assert out.interval == "1h"
    assert out.testnet is True
    assert out.demo is False
    assert out.dry_run is True
    assert out.validate_account is True


def test_prompt_runtime_preserves_existing_credentials_on_blank_or_whitespace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    current = RuntimeConfig(
        api_key="persisted-key",
        api_secret="persisted-secret",
        max_rate_calls_per_minute=321,
        recv_window_ms=8000,
        compute_backend="auto",
        managed_usdc=42.0,
        managed_btc=0.5,
        demo=True,
    )

    inputs = iter(["", "", "", "", "", "", ""])

    def fake_input(_prompt: str) -> str:
        return next(inputs)

    responses = iter(["   ", "\t"])
    out = prompt_runtime(current, key_getter=fake_input, secret_getter=lambda _: next(responses))
    assert out.api_key == "persisted-key"
    assert out.api_secret == "persisted-secret"
    assert out.max_rate_calls_per_minute == 321
    assert out.recv_window_ms == 8000
    assert out.compute_backend == "auto"
    assert out.managed_usdc == 42.0
    assert out.managed_btc == 0.5
    assert out.demo is True


def test_load_runtime_ignores_invalid_json_payload(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    runtime_path = config_paths()["runtime"]
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_path.write_text("{bad json", encoding="utf-8")

    loaded = load_runtime()
    assert loaded == RuntimeConfig()


def test_load_runtime_accepts_utf8_bom_json_written_by_windows_tools(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_file = config_paths()["runtime"]
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_bytes(b'\xef\xbb\xbf{"api_key":"persisted","api_secret":"persisted-secret"}')

    loaded = load_runtime()

    assert loaded.api_key == "persisted"
    assert loaded.api_secret == "persisted-secret"


def test_load_runtime_supports_payload_overrides(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    loaded = load_runtime({"api_key": "x", "api_secret": "y", "max_rate_calls_per_minute": 5})
    assert loaded.api_key == "x"
    assert loaded.api_secret == "y"
    assert loaded.max_rate_calls_per_minute == 5


def test_load_runtime_merges_saved_quote_and_override_universe(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_file = config_paths()["runtime"]
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    saved = json.dumps(
        {
            "quote_asset": " usdt ",
            "symbol": "BTCUSDT",
            "symbols": ["BTCUSDT"],
            "interval": "5m",
        }
    )
    cfg_file.write_text(saved, encoding="utf-8")
    overrides = {"symbol": "eth/usdt", "symbols": ["SOL-USDT", "solusdt", "BTCUSDC"]}

    loaded = load_runtime(overrides, strict=True)

    assert loaded.quote_asset == "USDT"
    assert loaded.symbol == "ETHUSDT"
    assert loaded.symbols == ("ETHUSDT", "SOLUSDT")
    assert loaded.interval == "5m"
    assert cfg_file.read_text(encoding="utf-8") == saved
    assert overrides == {
        "symbol": "eth/usdt",
        "symbols": ["SOL-USDT", "solusdt", "BTCUSDC"],
    }


@pytest.mark.parametrize(
    ("saved_market", "expected"),
    [
        ("  Spot ", "spot"),
        (" FUTURES\t", "futures"),
        ("  ", "spot"),
        ("legacy", "legacy"),
    ],
)
def test_load_runtime_normalizes_saved_market_whitespace(
    tmp_path: Path, monkeypatch, saved_market: str, expected: str
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    profile = config_paths()["runtime"]
    profile.parent.mkdir(parents=True, exist_ok=True)
    original = json.dumps({"market_type": saved_market})
    profile.write_text(original, encoding="utf-8")

    runtime = load_runtime(strict=True)

    assert runtime.market_type == expected
    assert profile.read_text(encoding="utf-8") == original


def test_runtime_public_dict_redacts_credentials() -> None:
    payload = RuntimeConfig(api_key="x", api_secret="y").public_dict()
    assert payload["api_key"] == "<redacted>"
    assert payload["api_secret"] == "<redacted>"


def test_load_runtime_accepts_normalized_trading_symbol(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    loaded = load_runtime({"symbol": "ETHUSDC"})
    assert loaded.symbol == "ETHUSDC"


def test_runtime_rejects_non_major_symbols_and_restores_major_diversification() -> None:
    runtime = RuntimeConfig(symbol="ALTUSDC", symbols=("ALTUSDC", "MEMEUSDC"), quote_asset="USDC")

    assert runtime.symbol == "BTCUSDC"
    assert runtime.symbols == ("BTCUSDC", "ETHUSDC", "SOLUSDC")


def test_load_runtime_filters_stale_non_major_symbol_payloads(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    loaded = load_runtime({"symbol": "MEMEUSDT", "symbols": ["MEMEUSDT", "ETHUSDT", "SOLUSDT"], "quote_asset": "USDT"})

    assert loaded.symbol == "BTCUSDT"
    assert loaded.symbols == ("BTCUSDT", "ETHUSDT", "SOLUSDT")


def test_load_runtime_ignores_method_name_payload_keys(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_file = config_paths()["runtime"]
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(
        json.dumps({"api_key": "persisted", "asdict": "not-a-field", "public_dict": "not-a-field"}),
        encoding="utf-8",
    )
    loaded = load_runtime()
    assert loaded.api_key == "persisted"


def test_load_strategy_coerces_feature_windows(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_file = config_paths()["strategy"]
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text('{"feature_windows": [6, 18], "risk_per_trade": 0.001, "enabled_features": ["momentum_1", "rsi"]}', encoding="utf-8")
    loaded = load_strategy()
    assert loaded.feature_windows == (6, 18)
    assert loaded.enabled_features == ("momentum_1", "rsi")


def test_load_strategy_coerces_invalid_feature_windows(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_file = config_paths()["strategy"]
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text('{"feature_windows": [12], "risk_per_trade": 0.002}', encoding="utf-8")
    loaded = load_strategy()
    assert loaded.feature_windows == (10, 40)
    assert loaded.risk_per_trade == 0.002


def test_load_strategy_feature_windows_conversion_fails_and_falls_back(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_file = config_paths()["strategy"]
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text('{"feature_windows": ["bad", "worse"], "risk_per_trade": 0.004}', encoding="utf-8")
    loaded = load_strategy()
    assert loaded.feature_windows == (10, 40)
    assert loaded.risk_per_trade == 0.004


def test_load_strategy_rejects_fractional_and_boolean_integer_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    path = config_paths()["strategy"]
    path.parent.mkdir(parents=True)
    original = (
        '{"feature_windows": [6.5, 18], "max_trades_per_day": 0.75, '
        '"max_consecutive_losses": true, "cooldown_minutes": 2.5}'
    )
    path.write_text(original, encoding="utf-8")

    strategy = load_strategy()

    assert strategy.feature_windows == (10, 40)
    assert strategy.max_trades_per_day == 6
    assert strategy.max_consecutive_losses == 2
    assert strategy.cooldown_minutes == 20
    assert path.read_text(encoding="utf-8") == original


def test_load_strategy_keeps_exact_legacy_integer_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    path = config_paths()["strategy"]
    path.parent.mkdir(parents=True)
    path.write_text(
        '{"feature_windows": [6.0, "18"], "max_trades_per_day": 0.0, '
        '"max_consecutive_losses": "3", "cooldown_minutes": 15.0}',
        encoding="utf-8",
    )

    strategy = load_strategy()

    assert strategy.feature_windows == (6, 18)
    assert strategy.max_trades_per_day == 0
    assert strategy.max_consecutive_losses == 3
    assert strategy.cooldown_minutes == 15


def test_runtime_integer_settings_reject_fractional_and_boolean_values() -> None:
    runtime = RuntimeConfig(max_rate_calls_per_minute=1.5, recv_window_ms=True)

    assert runtime.max_rate_calls_per_minute == 1100
    assert runtime.recv_window_ms == 5000
    explicit = RuntimeConfig(max_rate_calls_per_minute=1500.0, recv_window_ms="4500")
    assert explicit.max_rate_calls_per_minute == 1500
    assert explicit.recv_window_ms == 4500


def test_load_strategy_does_not_interpret_boolean_amounts_as_money_or_rates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    path = config_paths()["strategy"]
    path.parent.mkdir(parents=True)
    original = (
        '{"risk_per_trade": true, "max_position_pct": true, "max_drawdown_limit": true, '
        '"taker_fee_bps": false, "slippage_bps": false, "external_signals_enabled": true}'
    )
    path.write_text(original, encoding="utf-8")

    strategy = load_strategy()
    defaults = StrategyConfig()

    assert strategy.risk_per_trade == defaults.risk_per_trade
    assert strategy.max_position_pct == defaults.max_position_pct
    assert strategy.max_drawdown_limit == defaults.max_drawdown_limit
    assert strategy.taker_fee_bps == defaults.taker_fee_bps
    assert strategy.slippage_bps == defaults.slippage_bps
    assert strategy.external_signals_enabled
    assert path.read_text(encoding="utf-8") == original


def test_runtime_managed_cash_requires_a_numeric_amount() -> None:
    runtime = RuntimeConfig(managed_usdc=True, managed_btc=True)
    assert (runtime.managed_usdc, runtime.managed_btc) == (0.0, 0.0)
    explicit = RuntimeConfig(managed_usdc="1.25", managed_btc=0.1)
    assert (explicit.managed_usdc, explicit.managed_btc) == (1.25, 0.1)


def test_load_strategy_recovers_from_an_overflowing_feature_window(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    path = config_paths()["strategy"]
    path.parent.mkdir(parents=True)
    original = b'{"feature_windows": [1e309, 64], "risk_per_trade": 0.004}'
    path.write_bytes(original)

    strategy = load_strategy()

    assert strategy.feature_windows == (10, 40)
    assert strategy.risk_per_trade == 0.004
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "original",
    [b"\xff", b'{"unknown":' + b"[" * 5_000 + b"0" + b"]" * 5_000 + b"}"],
    ids=["invalid-utf8", "excessive-nesting"],
)
def test_unreadable_profile_documents_keep_existing_fallback_and_bytes(
    tmp_path: Path, monkeypatch, original: bytes
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    paths = config_paths()
    paths["base"].mkdir(parents=True)
    for name in ("runtime", "strategy"):
        paths[name].write_bytes(original)

    assert load_runtime() == RuntimeConfig()
    assert load_strategy() == StrategyConfig()
    for name in ("runtime", "strategy"):
        assert paths[name].read_bytes() == original


def test_load_strategy_invalid_enabled_features_falls_back_to_default(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_file = config_paths()["strategy"]
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text('{"enabled_features": ["not-real"]}', encoding="utf-8")
    loaded = load_strategy()
    assert "momentum_1" in loaded.enabled_features


def test_load_strategy_ignores_method_name_payload_keys(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_file = config_paths()["strategy"]
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(
        json.dumps({"risk_per_trade": 0.003, "asdict": "not-a-field"}),
        encoding="utf-8",
    )
    loaded = load_strategy()
    assert loaded.risk_per_trade == 0.003


def test_load_strategy_ignores_retired_fixed_crypto_session_fields(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_file = config_paths()["strategy"]
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(
        json.dumps(
            {
                "risk_per_trade": 0.002,
                "preferred_utc_session_start_hour": 13,
                "preferred_utc_session_end_hour": 21,
                "off_session_signal_threshold_add": 0.10,
                "off_session_size_multiplier": 0.10,
            }
        ),
        encoding="utf-8",
    )

    loaded = load_strategy()

    assert loaded.risk_per_trade == 0.002
    assert not hasattr(loaded, "preferred_utc_session_start_hour")
    assert not hasattr(loaded, "preferred_utc_session_end_hour")
    assert not hasattr(loaded, "off_session_signal_threshold_add")
    assert not hasattr(loaded, "off_session_size_multiplier")


def test_read_config_json_rejects_non_dict_payload(tmp_path: Path) -> None:
    path = tmp_path / "payload.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    assert _read_config_json(path) == {}
    assert _read_config_json(tmp_path / "missing.json") == {}


def test_save_strategy_and_read_back(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    save_strategy(load_strategy())
    loaded = load_strategy()
    assert loaded == load_strategy()


def test_runtime_and_strategy_configs_coerce_nonfinite_and_string_values(tmp_path: Path, monkeypatch) -> None:
    runtime = RuntimeConfig(
        symbol="ETHUSDC",
        interval="",
        market_type="margin",
        testnet="false",
        demo="yes",
        dry_run="off",
        validate_account="no",
        max_rate_calls_per_minute="bad",
        recv_window_ms=999_999,
        managed_usdc=object(),
        managed_btc=-1.0,
    )

    assert runtime.symbol == "ETHUSDC"
    assert runtime.interval == "15m"
    assert runtime.market_type == "margin"
    assert runtime.testnet is False
    assert runtime.demo is True
    assert runtime.dry_run is False
    assert runtime.validate_account is False
    assert runtime.max_rate_calls_per_minute == 1100
    assert runtime.recv_window_ms == 60000
    assert runtime.managed_usdc == 0.0
    assert runtime.managed_btc == 0.0

    fallback_bool_runtime = RuntimeConfig(testnet=object())
    assert fallback_bool_runtime.testnet is True
    unknown_token_runtime = RuntimeConfig(testnet="maybe")
    assert unknown_token_runtime.testnet is True

    strategy = StrategyConfig(
        leverage=float("nan"),
        risk_per_trade=float("nan"),
        max_position_pct=float("inf"),
        feature_windows=("bad", "worse", "extra"),
        signal_threshold=float("-inf"),
        max_prediction_entropy=float("nan"),
        stop_loss_pct=-0.50,
        take_profit_pct=-0.25,
        max_drawdown_limit=-1.0,
        taker_fee_bps=-5.0,
        slippage_bps=-3.0,
        label_threshold=-0.10,
        max_open_positions="bad",
        cooldown_minutes=-5,
        min_position_hold_bars=-10,
        flat_signal_exit_grace_bars=-2,
        max_position_hold_bars=-3,
        confidence_beta=float("nan"),
        external_signals_enabled="yes",
        external_signal_timeout_seconds=float("inf"),
        external_signal_news_provider_limit=-5,
        external_signal_provider_parallelism=999,
        external_signal_provider_jitter_seconds=float("inf"),
        external_news_ai_enabled="yes",
        external_news_ai_model="",
        external_news_ai_timeout_seconds=float("nan"),
        telemetry_enabled="no",
        telemetry_db_path="",
        source_grading_interval_seconds=1,
        source_grade_max_age_hours=float("inf"),
    )
    assert strategy.leverage == 1.0
    assert strategy.risk_per_trade == 0.003
    assert strategy.max_position_pct == 0.08
    assert strategy.feature_windows == (10, 40)
    assert strategy.signal_threshold == 0.66
    assert strategy.max_prediction_entropy == 0.88
    assert strategy.stop_loss_pct == 0.010
    assert strategy.take_profit_pct == 0.018
    assert strategy.max_drawdown_limit == 0.10
    assert strategy.taker_fee_bps == 10.0
    assert strategy.slippage_bps == 5.0
    assert strategy.label_threshold == 0.001
    assert strategy.max_open_positions == 3
    assert strategy.cooldown_minutes == 0
    assert strategy.min_position_hold_bars == 0
    assert strategy.flat_signal_exit_grace_bars == 0
    assert strategy.max_position_hold_bars == 0
    assert strategy.confidence_beta == 0.90
    assert strategy.external_signals_enabled is True
    assert strategy.external_signal_timeout_seconds == 3.0
    assert strategy.external_signal_news_provider_limit == 0
    assert strategy.external_signal_provider_parallelism == 64
    assert strategy.external_signal_provider_jitter_seconds == 0.25
    assert strategy.external_news_ai_enabled is True
    assert strategy.external_news_ai_model == "gemma4:e4b"
    assert strategy.external_news_ai_timeout_seconds == 3.0
    assert strategy.telemetry_enabled is False
    assert strategy.telemetry_db_path == "data/trading_telemetry.sqlite"
    assert strategy.source_grading_interval_seconds == 60
    assert strategy.source_grade_max_age_hours == 168.0

    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_file = config_paths()["strategy"]
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps({"risk_per_trade": math.nan, "signal_threshold": math.inf}), encoding="utf-8")
    loaded = load_strategy()
    assert loaded.risk_per_trade == 0.003
    assert loaded.signal_threshold == 0.66


@pytest.mark.parametrize("content", ["[]", "{", "null"])
def test_strict_strategy_read_preserves_invalid_saved_object(
    tmp_path: Path, monkeypatch, content: str
) -> None:
    from simple_ai_trading.config import OperatorConfigurationError

    monkeypatch.setenv("HOME", str(tmp_path))
    assert load_strategy(strict=True) == StrategyConfig()
    path = config_paths()["strategy"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    assert load_strategy() == StrategyConfig()
    with pytest.raises(
        OperatorConfigurationError, match="Local configuration is unavailable"
    ):
        load_strategy(strict=True)
    assert path.read_text(encoding="utf-8") == content


@pytest.mark.parametrize(
    "name,loader", [("runtime", load_runtime), ("strategy", load_strategy)]
)
@pytest.mark.parametrize(
    "content",
    [
        '{"symbol":"BTCUSDC","symbol":"ETHUSDC"}',
        '{"nested":{"a":1,"a":2}}',
        '{"unknown":NaN}',
        '{"unknown":Infinity}',
        '{"unknown":-Infinity}',
        '{"unknown":1e999}',
    ],
)
def test_strict_profile_rejects_ambiguous_or_nonfinite_json(
    tmp_path, monkeypatch, name, loader, content
):
    from simple_ai_trading.config import OperatorConfigurationError

    monkeypatch.setenv("HOME", str(tmp_path))
    path = config_paths()[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    # The legacy compatibility reader keeps its original permissive behavior.
    assert loader() is not None
    with pytest.raises(
        OperatorConfigurationError, match="Local configuration is unavailable"
    ):
        loader(strict=True)
    assert path.read_text(encoding="utf-8") == content


@pytest.mark.parametrize(
    "name,config,saver,field",
    [
        ("runtime", RuntimeConfig(), save_runtime, "managed_usdc"),
        ("strategy", StrategyConfig(), save_strategy, "risk_per_trade"),
    ],
)
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_mutated_nonfinite_profile_cannot_replace_original(
    tmp_path, monkeypatch, name, config, saver, field, value
):
    monkeypatch.setenv("HOME", str(tmp_path))
    import copy

    config = copy.deepcopy(config)
    saver(config)
    path = config_paths()[name]
    original = path.read_bytes()
    setattr(config, field, value)
    with pytest.raises(ValueError):
        saver(config)
    assert path.read_bytes() == original
    assert not list(path.parent.glob(f".{path.name}.*.tmp"))


def test_runtime_prompt_replaces_only_explicitly_prompted_fields():
    from dataclasses import fields

    current = RuntimeConfig(
        symbol="BTCUSDC",
        symbols=("BTCUSDC", "SOLUSDC"),
        max_rate_calls_per_minute=723,
        recv_window_ms=4321,
        ai_provider="fixture",
        ai_model="fixture-model",
        managed_usdc=123.45,
        managed_btc=0.002,
    )
    before = current.asdict()
    answers = iter(["futures", "ETHUSDC", "1h", "n", "y", "n", "n"])
    secrets = iter(["fixture-key", "fixture-secret"])
    result = prompt_runtime(
        current,
        key_getter=lambda _: next(answers),
        secret_getter=lambda _: next(secrets),
    )
    prompted = {
        "symbol",
        "symbols",
        "interval",
        "market_type",
        "testnet",
        "demo",
        "api_key",
        "api_secret",
        "dry_run",
        "validate_account",
    }
    assert result is not current
    assert current.asdict() == before
    assert result.symbol == "ETHUSDC"
    assert result.market_type == "futures"
    assert result.demo is True
    assert result.api_key == "fixture-key"
    assert all(
        getattr(result, field.name) == getattr(current, field.name)
        for field in fields(RuntimeConfig)
        if field.name not in prompted
    )
