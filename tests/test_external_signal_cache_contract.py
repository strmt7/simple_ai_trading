"""Synthetic retained signal cache admission and current policy evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from simple_ai_trading import external_signals as signals

NOW = 1_760_000_000_000


def _component(provider: str = "fixture", **changes):
    return {
        "provider": provider,
        "status": "ok",
        "score": -0.4,
        "weight": 1.0,
        "known_at_ms": NOW - 1000,
        "horizon": "medium",
        **changes,
    }


def _report(**changes):
    return {
        "status": "ok",
        "score_adjustment": 0.18,
        "raw_score": 0.8,
        "risk_multiplier": 1.0,
        "known_at_ms": NOW - 1000,
        "provider_count": 1,
        "fresh_count": 1,
        "stale_count": 0,
        "warnings": [],
        "components": [_component()],
        **changes,
    }


def _save(path: Path, payload: dict) -> bytes:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path.read_bytes()


@pytest.mark.parametrize(
    "change",
    [
        {"known_at_ms": True},
        {"known_at_ms": NOW - 0.5},
        {"provider_count": -1},
        {"fresh_count": 1.5},
        {"stale_count": False},
        {"score_adjustment": 0.21},
        {"risk_multiplier": 1.2},
        {"status": "unexpected"},
        {"status": ""},
        {"warnings": "invalid"},
        {"warnings": [1]},
        {"reaction_required": "false"},
        {"news_ai_latency_ms": 1.5},
        {"components": [_component(), "bad"]},
        {"components": [_component(provider="")]},
        {"components": [_component(provider=1)]},
        {"components": [_component(status="unknown")]},
        {"components": [_component(status="")]},
        {"components": [_component(horizon="")]},
        {"components": [_component(), _component()]},
        {"components": [_component(horizon="unknown")]},
        {"components": [_component(score=True)]},
        {"components": [_component(score=1.1)]},
        {"components": [_component(weight=-1.0)]},
        {"components": [_component(urgency=1.1)]},
        {"components": [_component(known_at_ms=NOW - 1.5)]},
        {"components": [_component(source_grade=1.5)]},
        {"components": [_component(source_grade=11)]},
        {"components": [_component(source_grade_weight_multiplier=0)]},
        {"components": [_component(weight=1e308, source_grade_weight_multiplier=0.25)]},
        {"components": [_component(weight=1e308), _component("other", weight=1e308)]},
    ],
)
def test_invalid_cache_receipt_is_unavailable_without_rewrite(tmp_path, change):
    path = tmp_path / "signals.json"
    original = _save(path, _report(**change))
    assert signals.load_external_signal_cache(path, now_ms=NOW, ttl_seconds=60) is None
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "document",
    [b'{"components":[],"components":[]}', b'{"x":NaN}', b'{"x":1e999}', b"\xff"],
)
def test_invalid_cache_json_is_unavailable(tmp_path, document):
    path = tmp_path / "signals.json"
    path.write_bytes(document)
    assert signals.load_external_signal_cache(path, now_ms=NOW, ttl_seconds=60) is None
    assert path.read_bytes() == document


@pytest.mark.parametrize(
    "kwargs",
    [
        {"now_ms": True},
        {"now_ms": -1},
        {"ttl_seconds": True},
        {"ttl_seconds": -1},
        {"short_reaction_refresh_seconds": 1.5},
    ],
)
def test_invalid_cache_clock_arguments_do_not_open_path(tmp_path, kwargs):
    source = Mock(spec=Path)
    assert (
        signals.load_external_signal_cache(
            source, **{"now_ms": NOW, "ttl_seconds": 60, **kwargs}
        )
        is None
    )
    source.read_text.assert_not_called()


def test_cache_preserves_exact_native_integer_clocks(tmp_path):
    path = tmp_path / "signals.json"
    clock = 9_007_199_254_740_993
    _save(path, _report(known_at_ms=clock, components=[_component(known_at_ms=clock)]))
    cached = signals.load_external_signal_cache(path, now_ms=clock + 1, ttl_seconds=60)
    assert cached is not None
    assert cached.known_at_ms == clock
    assert cached.components[0].known_at_ms == clock


def test_partial_cache_recomputes_current_policy_without_telemetry_or_provider(
    tmp_path,
):
    path = tmp_path / "signals.json"
    original = _save(
        path,
        _report(
            provider_count=2,
            fresh_count=1,
            stale_count=1,
            warnings=[
                "retained independent warning",
                "1 stale external signal component(s) ignored",
                "minimum external signal provider count not met; positive boost disabled",
            ],
            components=[
                _component(
                    "stale",
                    score=1,
                    weight=10,
                    horizon="short",
                    known_at_ms=NOW - 8 * 86400 * 1000,
                ),
                _component("fresh"),
            ],
        ),
    )
    fetch = Mock(side_effect=AssertionError("do not access provider"))
    cached = signals.collect_external_signals(
        cache_path=path,
        now_ms=NOW,
        max_adjustment=0.2,
        min_providers=1,
        fetch_json=fetch,
        fetch_text=fetch,
    )
    assert cached.status == "cached"
    assert cached.provider_count == 2
    assert cached.fresh_count == 1
    assert cached.stale_count == 1
    assert cached.raw_score == pytest.approx(-0.4)
    assert cached.score_adjustment == pytest.approx(-0.024)
    assert cached.risk_multiplier == pytest.approx(0.86)
    assert cached.known_at_ms == NOW - 1000
    assert cached.warnings == [
        "retained independent warning",
        "1 stale external signal component(s) ignored",
    ]
    assert all(component.cached for component in cached.components)
    assert path.read_bytes() == original
    fetch.assert_not_called()


def test_cached_future_vs_original_report_cannot_be_readmitted(tmp_path):
    path = tmp_path / "signals.json"
    report_clock = NOW - 2 * signals._MAX_FUTURE_TIMESTAMP_SKEW_MS
    _save(
        path,
        _report(
            known_at_ms=report_clock,
            components=[
                _component("fresh", known_at_ms=report_clock),
                _component(
                    "future",
                    known_at_ms=report_clock
                    + signals._MAX_FUTURE_TIMESTAMP_SKEW_MS
                    + 1,
                    score=1,
                    weight=10,
                ),
            ],
        ),
    )
    fetch = Mock(side_effect=AssertionError("do not access provider"))
    cached = signals.collect_external_signals(
        cache_path=path,
        now_ms=NOW,
        ttl_seconds=3600,
        fetch_json=fetch,
        fetch_text=fetch,
    )
    assert cached.fresh_count == 1
    assert cached.stale_count == 1
    assert cached.raw_score == pytest.approx(-0.4)
    fetch.assert_not_called()


def test_cached_unavailable_collection_remains_failure_without_retry(tmp_path):
    path = tmp_path / "signals.json"
    original = _save(
        path,
        _report(
            status="fail",
            fresh_count=0,
            components=[
                _component(status="error", score=0, weight=0, error="fixture"),
            ],
        ),
    )
    fetch = Mock(side_effect=AssertionError("do not access provider"))
    cached = signals.collect_external_signals(
        cache_path=path, now_ms=NOW, fetch_json=fetch, fetch_text=fetch
    )
    assert cached.status == "fail"
    assert cached.fresh_count == 0
    assert cached.score_adjustment == 0
    assert cached.warnings.count("fixture: fixture") == 1
    assert path.read_bytes() == original
    fetch.assert_not_called()


def test_cached_component_expires_against_current_clock_not_original_report(tmp_path):
    path = tmp_path / "signals.json"
    original_clock = NOW - 1000
    cutoff = signals._CACHE_COMPONENT_MAX_AGE_MS_BY_HORIZON["short"]
    _save(
        path,
        _report(
            known_at_ms=original_clock,
            components=[
                _component(
                    "expired",
                    horizon="short",
                    known_at_ms=original_clock - cutoff,
                    score=1,
                    weight=10,
                ),
                _component("fresh", known_at_ms=original_clock),
            ],
        ),
    )
    fetch = Mock(side_effect=AssertionError("do not access provider"))
    cached = signals.collect_external_signals(
        cache_path=path, now_ms=NOW, ttl_seconds=60, fetch_json=fetch, fetch_text=fetch
    )
    assert cached.fresh_count == 1
    assert cached.stale_count == 1
    assert cached.raw_score == pytest.approx(-0.4)
    fetch.assert_not_called()


@pytest.mark.parametrize("clock", [True, 1.5, -1, float("nan")])
def test_invalid_collection_clock_precedes_cache_and_provider(tmp_path, clock):
    fetch = Mock(side_effect=AssertionError("do not access provider"))
    path = tmp_path / "not-created.json"
    with pytest.raises(ValueError):
        signals.collect_external_signals(
            cache_path=path,
            now_ms=clock,
            fetch_json=fetch,
            fetch_text=fetch,
            post_json=fetch,
            news_provider_limit=0,
            compute_backend="cpu",
        )
    assert not path.exists()
    fetch.assert_not_called()
