from __future__ import annotations

import pytest

from simple_ai_trading.api_budget import (
    api_budget_startup_block_reason,
    build_api_budget_report,
    render_api_budget,
    summarize_api_budget,
)


def test_api_budget_preserves_exact_large_counter_values() -> None:
    consumed = 9_007_199_254_740_993
    limit = consumed + 2
    report = build_api_budget_report(
        market_type="spot",
        exchange_info={
            "rateLimits": [
                {
                    "rateLimitType": "REQUEST_WEIGHT",
                    "interval": "MINUTE",
                    "intervalNum": 1,
                    "limit": str(limit),
                },
            ]
        },
        request_info={"rate_limit_headers": {"X-MBX-USED-WEIGHT-1M": str(consumed)}},
    )
    (line,) = report.lines
    assert line.used == consumed
    assert line.limit == limit
    assert line.remaining == 2


def test_api_budget_marks_fractional_or_unknown_counters_unavailable() -> None:
    report = build_api_budget_report(
        market_type="spot",
        exchange_info={
            "rateLimits": [
                {
                    "rateLimitType": "REQUEST_WEIGHT",
                    "interval": "MINUTE",
                    "intervalNum": 1,
                    "limit": "1200.5",
                },
            ]
        },
        request_info={"rate_limit_headers": {"X-MBX-USED-WEIGHT-1M": "12.5"}},
    )
    (line,) = report.lines
    assert line.used is None and line.limit is None
    assert line.remaining is None
    assert line.status == "unknown"


def test_api_budget_ignores_a_zero_length_budget_window() -> None:
    report = build_api_budget_report(
        market_type="spot",
        exchange_info={
            "rateLimits": [
                {
                    "rateLimitType": "REQUEST_WEIGHT",
                    "interval": "MINUTE",
                    "intervalNum": 0,
                    "limit": 1_200,
                },
            ]
        },
        request_info={"rate_limit_headers": {"X-MBX-USED-WEIGHT-0M": "12"}},
    )
    assert report.lines == ()


def test_api_budget_rejects_a_fractional_generation_clock() -> None:
    with pytest.raises(ValueError, match="budget generation time"):
        build_api_budget_report(market_type="spot", generated_at_ms=1_000.5)


def test_api_budget_renders_unavailable_cached_fields_without_inventing_counts() -> (
    None
):
    report = {
        "status": "unknown",
        "summary": "stale retained summary",
        "retry_after_seconds": "unavailable",
        "lines": [
            {
                "rate_limit_type": "REQUEST_WEIGHT",
                "interval_label": "1M",
                "remaining": "10",
                "limit": "100",
                "remaining_pct": "unavailable",
                "used": "unavailable",
            },
            {
                "rate_limit_type": "ORDERS",
                "interval_label": "1M",
                "remaining": "unavailable",
                "limit": "10.5",
                "used": "unavailable",
            },
        ],
    }
    assert "remaining=10/100 used=unknown" in summarize_api_budget(report)
    rendered = render_api_budget(report)
    assert "remaining=10/100 used=unknown" in rendered
    assert "used=unknown limit=unknown" in rendered
    assert rendered.splitlines()[-1] == summarize_api_budget(report)


def test_api_budget_compares_close_counter_ratios_exactly() -> None:
    limit = 2**63 - 1
    report = {
        "status": "ok",
        "lines": [
            {
                "limit": limit,
                "used": used,
                "remaining": limit - used,
                "interval_label": f"{used}M",
            }
            for used in (1, 2)
        ],
    }
    assert "used=2 window=2M" in summarize_api_budget(report)


def test_api_budget_startup_threshold_keeps_exact_boundary() -> None:
    limit = 500_000_000_000_000_000
    threshold_use = 400_000_000_000_000_000

    def gate(used: int) -> str | None:
        return api_budget_startup_block_reason(
            {"lines": [{"limit": limit, "used": used}]},
            max_used_ratio=0.8,
        )

    assert gate(threshold_use - 1) is None
    assert "80%" in str(gate(threshold_use))


def test_api_budget_combines_exchange_limits_and_headers() -> None:
    report = build_api_budget_report(
        market_type="spot",
        exchange_info={
            "rateLimits": [
                {
                    "rateLimitType": "REQUEST_WEIGHT",
                    "interval": "MINUTE",
                    "intervalNum": 1,
                    "limit": 1200,
                },
                {
                    "rateLimitType": "ORDERS",
                    "interval": "SECOND",
                    "intervalNum": 10,
                    "limit": 50,
                },
            ]
        },
        request_info={
            "rate_limit_headers": {
                "X-MBX-USED-WEIGHT-1M": "240",
                "X-MBX-ORDER-COUNT-10S": "2",
            }
        },
        generated_at_ms=123,
    )

    payload = report.asdict()

    assert report.status == "ok"
    assert payload["generated_at_ms"] == 123
    assert payload["lines"][0]["interval_ms"] == 10_000
    assert any(line["remaining"] == 960 for line in payload["lines"])
    assert "remaining=960/1200" in summarize_api_budget(report)
    assert "REQUEST_WEIGHT 1M" in render_api_budget(report)


def test_api_budget_startup_guard_blocks_at_eighty_percent_and_retry_after() -> None:
    report = build_api_budget_report(
        market_type="spot",
        exchange_info={
            "rateLimits": [
                {
                    "rateLimitType": "REQUEST_WEIGHT",
                    "interval": "MINUTE",
                    "intervalNum": 1,
                    "limit": 1200,
                }
            ]
        },
        request_info={"rate_limit_headers": {"X-MBX-USED-WEIGHT-1M": "960"}},
    )

    reason = api_budget_startup_block_reason(report, max_used_ratio=0.80)

    assert reason is not None
    assert "960/1200" in reason
    assert "80%" in reason

    retry_report = build_api_budget_report(
        market_type="spot",
        request_info={"retry_after_seconds": 2.5},
    )
    assert "retry-after 2.5s" in str(api_budget_startup_block_reason(retry_report))
    assert "retry_after_seconds=2.5" in render_api_budget(retry_report)


def test_api_budget_allows_unknown_limits_but_reports_unknown() -> None:
    report = build_api_budget_report(
        market_type="spot",
        request_info={"rate_limit_headers": {"X-MBX-USED-WEIGHT-1M": "47"}},
    )

    assert report.status == "unknown"
    assert api_budget_startup_block_reason(report) is None
    assert "used weight unknown" in summarize_api_budget(report)


def test_exhausted_window_remains_the_compact_summary_bottleneck() -> None:
    report = build_api_budget_report(
        market_type="spot",
        exchange_info={
            "rateLimits": [
                {
                    "rateLimitType": "REQUEST_WEIGHT",
                    "interval": "MINUTE",
                    "intervalNum": 1,
                    "limit": 1200,
                },
                {
                    "rateLimitType": "ORDERS",
                    "interval": "SECOND",
                    "intervalNum": 10,
                    "limit": 50,
                },
            ]
        },
        request_info={
            "rate_limit_headers": {
                "X-MBX-USED-WEIGHT-1M": "1200",
                "X-MBX-ORDER-COUNT-10S": "25",
            }
        },
    )
    assert report.status == "critical"
    assert "critical REQUEST_WEIGHT remaining=0/1200" in summarize_api_budget(report)
    assert "REQUEST_WEIGHT remaining=0/1200" in report.asdict()["summary"]
    assert api_budget_startup_block_reason(report) is not None
