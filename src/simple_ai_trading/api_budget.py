"""Binance API budget parsing and rendering helpers."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction

from .market_data import parse_market_integer


_HEADER_PATTERN = re.compile(
    r"^x-mbx-(?P<kind>used-weight|order-count)-(?P<num>\d+)(?P<letter>[smhd])$",
    re.IGNORECASE,
)
_INTERVAL_LETTERS = {
    "SECOND": "S",
    "MINUTE": "M",
    "HOUR": "H",
    "DAY": "D",
}
_TYPE_BY_HEADER_KIND = {
    "used-weight": "REQUEST_WEIGHT",
    "order-count": "ORDERS",
}


@dataclass(frozen=True)
class ApiBudgetLine:
    rate_limit_type: str
    interval_num: int
    interval_letter: str
    used: int | None
    limit: int | None
    remaining: int | None
    remaining_pct: float | None
    header: str | None
    status: str

    @property
    def interval_label(self) -> str:
        """Return the exchange window label, such as 1M."""
        return f"{self.interval_num}{self.interval_letter}"

    @property
    def interval_ms(self) -> int:
        """Return the window duration in milliseconds, or zero if unknown."""
        multiplier = {"S": 1000, "M": 60_000, "H": 3_600_000, "D": 86_400_000}.get(
            self.interval_letter, 0
        )
        return max(0, self.interval_num * multiplier)

    def asdict(self) -> dict[str, object]:
        """Serialize the measured or unavailable counter.

        Returns:
            The counter fields and its formatted interval label and duration.
        """
        payload = asdict(self)
        payload["interval_label"] = self.interval_label
        payload["interval_ms"] = self.interval_ms
        return payload


@dataclass(frozen=True)
class ApiBudgetReport:
    status: str
    generated_at_ms: int
    market_type: str
    lines: tuple[ApiBudgetLine, ...]
    retry_after_seconds: float | None = None
    source: str = "binance_response_headers"

    def asdict(self) -> dict[str, object]:
        """Serialize the retained budget and derive its compact summary.

        Returns:
            The measured windows, epoch millisecond clock and summary text.
        """
        lines = [line.asdict() for line in self.lines]
        return {
            "status": self.status,
            "generated_at_ms": self.generated_at_ms,
            "market_type": self.market_type,
            "lines": lines,
            "retry_after_seconds": self.retry_after_seconds,
            "source": self.source,
            "summary": _summarize_budget_lines(
                self.status, self.retry_after_seconds, lines
            ),
        }


def _now_ms() -> int:
    return int(time.time() * 1000)


def _safe_int(value: object) -> int | None:
    """Read an exact nonnegative exchange counter when available."""
    try:
        parsed = parse_market_integer(value, field="API budget counter")
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _safe_float(value: object) -> float | None:
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) and parsed >= 0 else None


def _limits_by_key(
    exchange_info: Mapping[str, object] | None,
) -> dict[tuple[str, int, str], int]:
    if not exchange_info:
        return {}
    rate_limits = exchange_info.get("rateLimits")
    if not isinstance(rate_limits, list):
        return {}
    limits: dict[tuple[str, int, str], int] = {}
    for item in rate_limits:
        if not isinstance(item, Mapping):
            continue
        rate_type = str(item.get("rateLimitType") or "").upper()
        interval = str(item.get("interval") or "").upper()
        interval_letter = _INTERVAL_LETTERS.get(interval)
        interval_num = _safe_int(item.get("intervalNum"))
        limit = _safe_int(item.get("limit"))
        if (
            not rate_type
            or interval_letter is None
            or not interval_num
            or limit is None
        ):
            continue
        limits[(rate_type, interval_num, interval_letter)] = limit
    return limits


def _headers_from_request_info(
    request_info: Mapping[str, object] | None,
) -> Mapping[str, object]:
    if not request_info:
        return {}
    headers = request_info.get("rate_limit_headers")
    return headers if isinstance(headers, Mapping) else {}


def build_api_budget_report(
    *,
    market_type: str,
    exchange_info: Mapping[str, object] | None = None,
    request_info: Mapping[str, object] | None = None,
    generated_at_ms: int | None = None,
) -> ApiBudgetReport:
    """Combine Binance exchange limits with the last observed usage headers.

    Args:
        market_type: Market type associated with both observations.
        exchange_info: Exchange response containing declared rate limits.
        request_info: Metadata from the response that supplied usage counters.
        generated_at_ms: Optional exact UTC millisecond observation clock.

    Returns:
        The budget status and available counters for each positive window.

    Raises:
        ValueError: The supplied generation clock is not a nonnegative exact integer.
    """

    clock = (
        None
        if generated_at_ms is None
        else parse_market_integer(generated_at_ms, field="budget generation time")
    )
    if clock is not None and clock < 0:
        raise ValueError("budget generation time must be nonnegative")
    limits = _limits_by_key(exchange_info)
    lines_by_key: dict[tuple[str, int, str], ApiBudgetLine] = {}
    headers = _headers_from_request_info(request_info)
    for header, value in headers.items():
        match = _HEADER_PATTERN.match(str(header))
        if match is None:
            continue
        header_kind = match.group("kind").lower()
        rate_type = _TYPE_BY_HEADER_KIND[header_kind]
        interval_num = _safe_int(match.group("num"))
        if not interval_num:
            continue
        interval_letter = match.group("letter").upper()
        used = _safe_int(value)
        limit = limits.get((rate_type, interval_num, interval_letter))
        remaining = None if used is None or limit is None else max(0, limit - used)
        remaining_pct = None if remaining is None or not limit else remaining / limit
        status = "unknown"
        if remaining_pct is not None:
            status = (
                "critical"
                if remaining_pct < 0.05
                else ("warn" if remaining_pct < 0.15 else "ok")
            )
        lines_by_key[(rate_type, interval_num, interval_letter)] = ApiBudgetLine(
            rate_limit_type=rate_type,
            interval_num=interval_num,
            interval_letter=interval_letter,
            used=used,
            limit=limit,
            remaining=remaining,
            remaining_pct=remaining_pct,
            header=str(header),
            status=status,
        )

    for key, limit in limits.items():
        if key in lines_by_key:
            continue
        rate_type, interval_num, interval_letter = key
        lines_by_key[key] = ApiBudgetLine(
            rate_limit_type=rate_type,
            interval_num=interval_num,
            interval_letter=interval_letter,
            used=None,
            limit=limit,
            remaining=None,
            remaining_pct=None,
            header=None,
            status="unknown",
        )

    lines = tuple(
        sorted(
            lines_by_key.values(),
            key=lambda line: (
                line.rate_limit_type,
                line.interval_letter,
                line.interval_num,
            ),
        )
    )
    retry_after = (
        _safe_float(request_info.get("retry_after_seconds")) if request_info else None
    )
    statuses = {line.status for line in lines}
    if retry_after is not None:
        status = "blocked"
    elif "critical" in statuses:
        status = "critical"
    elif "warn" in statuses:
        status = "warn"
    elif lines and statuses == {"ok"}:
        status = "ok"
    else:
        status = "unknown"
    return ApiBudgetReport(
        status=status,
        generated_at_ms=_now_ms() if clock is None else clock,
        market_type=str(market_type or "spot"),
        lines=lines,
        retry_after_seconds=retry_after,
    )


def summarize_api_budget(report: ApiBudgetReport | Mapping[str, object] | None) -> str:
    """Render the tightest measured budget or the available status.

    Args:
        report: The typed budget, retained mapping, or absence of a sample.

    Returns:
        One status line with the tightest known counter window.
    """
    if report is None:
        return "API budget: no sample"
    if isinstance(report, ApiBudgetReport):
        status = report.status
        retry_after = report.retry_after_seconds
        return _summarize_budget_lines(
            status, retry_after, (line.asdict() for line in report.lines)
        )
    status = str(report.get("status") or "unknown")
    retry_after = _safe_float(report.get("retry_after_seconds"))
    raw_lines = report.get("lines")
    lines = (
        (dict(item) for item in raw_lines if isinstance(item, Mapping))
        if isinstance(raw_lines, list)
        else ()
    )
    return _summarize_budget_lines(status, retry_after, lines)


def _summarize_budget_lines(
    status: str,
    retry_after: float | None,
    lines: Iterable[Mapping[str, object]],
) -> str:
    """Format a retry delay or the tightest measured counter.

    Args:
        status: Observed budget status.
        retry_after: Requested retry delay in seconds when present.
        lines: Serialized counters in their original order.

    Returns:
        The compact budget line for operator output.
    """
    if retry_after is not None:
        return f"API budget: blocked retry_after={retry_after:.1f}s"
    measured = []
    for line in lines:
        remaining = _safe_int(line.get("remaining"))
        limit = _safe_int(line.get("limit"))
        if remaining is not None and limit:
            measured.append((Fraction(remaining, limit), remaining, limit, line))
    if not measured:
        return f"API budget: {status} used weight unknown"
    _, remaining, limit, tightest = min(
        measured, key=lambda measurement: measurement[0]
    )
    used = _safe_int(tightest.get("used"))
    label = str(
        tightest.get("interval_label")
        or f"{tightest.get('interval_num', '')}{tightest.get('interval_letter', '')}"
    )
    rate_type = str(tightest.get("rate_limit_type") or "REQUEST_WEIGHT")
    return (
        f"API budget: {status} {rate_type} remaining={remaining}/{limit} "
        f"used={used if used is not None else 'unknown'} window={label}"
    )


def api_budget_startup_block_reason(
    report: ApiBudgetReport | Mapping[str, object] | None,
    *,
    max_used_ratio: float = 0.80,
) -> str | None:
    """Evaluate live startup against measured exchange budget use.

    Args:
        report: The typed budget, retained mapping, or absence of a sample.
        max_used_ratio: Used fraction at which startup is blocked, clamped to
            zero through one.

    Returns:
        The first measured reason to block startup, or None when no observed
        window reaches the threshold.
    """

    if report is None:
        return None
    payload = report.asdict() if isinstance(report, ApiBudgetReport) else dict(report)
    retry_after = _safe_float(payload.get("retry_after_seconds"))
    if retry_after is not None:
        return f"Binance API budget guard blocked startup: exchange requested retry-after {retry_after:.1f}s"
    raw_lines = payload.get("lines")
    lines = (
        [dict(item) for item in raw_lines if isinstance(item, Mapping)]
        if isinstance(raw_lines, list)
        else []
    )
    threshold = max(0.0, min(1.0, float(max_used_ratio)))
    threshold_fraction = Fraction(str(threshold))
    for line in lines:
        used = _safe_int(line.get("used"))
        limit = _safe_int(line.get("limit"))
        if used is None or limit is None or limit <= 0:
            continue
        if Fraction(used, limit) >= threshold_fraction:
            used_ratio = used / limit
            label = str(
                line.get("interval_label")
                or f"{line.get('interval_num', '')}{line.get('interval_letter', '')}"
            )
            rate_type = str(line.get("rate_limit_type") or "REQUEST_WEIGHT")
            return (
                "Binance API budget guard blocked startup: "
                f"{rate_type} {label} usage {used}/{limit} ({used_ratio:.1%}) is at or above "
                f"the {threshold:.0%} live-start threshold"
            )
    return None


def render_api_budget(report: ApiBudgetReport | Mapping[str, object] | None) -> str:
    """Render all available exchange budget windows and their status.

    Args:
        report: The typed budget, retained mapping, or absence of a sample.

    Returns:
        A multiline operator report with unknown counters labeled explicitly.
    """
    if report is None:
        return (
            "API budget\nstatus=unknown\nwarning: no cached Binance rate-limit sample"
        )
    payload = report.asdict() if isinstance(report, ApiBudgetReport) else dict(report)
    lines = [
        "API budget",
        f"status={payload.get('status') or 'unknown'} market={payload.get('market_type') or 'unknown'}",
    ]
    retry_after = _safe_float(payload.get("retry_after_seconds"))
    if retry_after is not None:
        lines.append(f"retry_after_seconds={retry_after:.1f}")
    for item in (
        payload.get("lines", []) if isinstance(payload.get("lines"), list) else []
    ):
        if not isinstance(item, Mapping):
            continue
        remaining = _safe_int(item.get("remaining"))
        limit = _safe_int(item.get("limit"))
        used = _safe_int(item.get("used"))
        label = (
            item.get("interval_label")
            or f"{item.get('interval_num', '')}{item.get('interval_letter', '')}"
        )
        if remaining is None or limit is None:
            lines.append(
                f"{item.get('rate_limit_type')} {label}: used={used if used is not None else 'unknown'} limit={limit if limit is not None else 'unknown'}"
            )
        else:
            lines.append(
                f"{item.get('rate_limit_type')} {label}: remaining={remaining}/{limit} "
                f"used={used if used is not None else 'unknown'} status={item.get('status')}"
            )
    summary = (
        payload["summary"]
        if isinstance(report, ApiBudgetReport)
        else summarize_api_budget(payload)
    )
    lines.append(str(summary))
    return "\n".join(lines)


__all__ = [
    "ApiBudgetLine",
    "ApiBudgetReport",
    "api_budget_startup_block_reason",
    "build_api_budget_report",
    "render_api_budget",
    "summarize_api_budget",
]
