"""Evaluate the candle and archive evidence consumed before optimization."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .binance_archive_metadata import (
    archive_period_bounds_ms,
    archive_url_matches_scope,
)
from .market_data import parse_market_amount
from .market_store import ArchiveFileRecord, CandleCoverageQuality

_MS_PER_DAY = 86_400_000


def archives_overlapping_window(
    archives: Sequence[ArchiveFileRecord],
    *,
    start_ms: int | None,
    end_ms: int | None,
) -> list[ArchiveFileRecord]:
    """Select receipts whose dated archives overlap the candle-open window.

    Args:
        archives: Receipts for the selected market series.
        start_ms: Optional inclusive earliest open in epoch milliseconds.
        end_ms: Optional inclusive latest open in epoch milliseconds.

    Returns:
        Matching receipts in input order. An unbounded window includes every
        receipt for the series.
    """
    if start_ms is None and end_ms is None:
        return list(archives)
    lower = -(1 << 63) if start_ms is None else int(start_ms)
    upper = (1 << 63) - 1 if end_ms is None else int(end_ms)
    overlapping = []
    for record in archives:
        bounds = archive_period_bounds_ms(record.period)
        if bounds is not None and bounds[0] <= upper and lower <= bounds[1]:
            overlapping.append(record)
    return overlapping


def normalize_coverage_threshold(value: object) -> float:
    """Convert a numeric coverage floor to the supported fraction range.

    Args:
        value: Requested minimum coverage as a fraction of expected slots.

    Returns:
        A finite floor between zero and one, inclusive.

    Raises:
        ValueError: The supplied value does not represent a finite number.
    """
    try:
        threshold = parse_market_amount(value)
    except ValueError as exc:
        raise ValueError("minimum coverage ratio must be finite") from exc
    return max(0.0, min(1.0, threshold))


@dataclass(frozen=True)
class MarketHistoryHealth:
    """Admission diagnostics for one retained candle-and-archive snapshot."""

    span_days: float
    span_years: float
    archive_status_counts: dict[str, int]
    checksum_status_counts: dict[str, int]
    completed_verified_archive_count: int
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    verified_native_archive_rows: int = 0

    @property
    def status(self) -> str:
        """Expose the admission verdict.

        Returns:
            Block for any unmet requirement, otherwise ok.
        """
        return "block" if self.reasons else "ok"


def assess_market_history(
    quality: CandleCoverageQuality,
    archives: Sequence[ArchiveFileRecord],
    *,
    min_rows: int,
    min_coverage_ratio: float,
    max_gap_count: int,
    require_verified_checksum: bool,
    min_span_years: float = 0.0,
) -> MarketHistoryHealth:
    """Apply the shared market-data health policy to one retained snapshot.

    Args:
        quality: Candle count, span and slot statistics for the requested window.
        archives: Archive receipts that overlap the requested window.
        min_rows: Requested minimum records. An empty selection always blocks.
        min_coverage_ratio: Minimum fraction of expected candle slots present.
        max_gap_count: Maximum permitted number of missing slots.
        require_verified_checksum: Require a completed verified archive that supplied candles.
        min_span_years: Minimum duration spanned by the retained opens.

    Returns:
        The status, observed spans, archive counts and policy diagnostics.
    """
    archive_counts = dict(Counter(item.status or "unknown" for item in archives))
    checksum_counts = dict(
        Counter(item.checksum_status or "unknown" for item in archives)
    )
    completed_verified = 0
    verified_native_archive_rows = 0
    native_scope_has_no_rows = False
    mismatches = checksum_counts.get("mismatch", 0)
    scope_mismatches = 0
    for item in archives:
        if item.status != "complete" or item.checksum_status != "verified":
            continue
        if not item.has_verified_checksum:
            mismatches += 1
        elif not archive_url_matches_scope(
            item.url,
            symbol=item.symbol,
            interval=item.interval,
            market_type=item.market_type,
            period=item.period,
        ):
            scope_mismatches += 1
        elif item.has_candle_evidence:
            completed_verified += 1
            verified_native_archive_rows += item.native_origin_rows or 0
        elif item.native_origin_rows == 0:
            native_scope_has_no_rows = True
    first = quality.coverage.first_open_time
    last = quality.coverage.last_open_time
    span_ms = max(0, last - first) if first is not None and last is not None else 0
    span_days = span_ms / _MS_PER_DAY
    span_years = span_days / 365.25

    rows_ok = quality.coverage.count >= max(1, min_rows)
    gaps_ok = quality.gap_count <= max_gap_count
    ratio_ok = quality.coverage_ratio >= min_coverage_ratio
    checksum_ok = not require_verified_checksum or completed_verified > 0
    reasons: list[str] = []
    warnings: list[str] = []
    if not rows_ok:
        reasons.append(
            f"rows_below_min:{quality.coverage.count}/{min_rows}"
            if min_rows > 0
            else "no_candles_in_window"
        )
    if span_years < min_span_years:
        reasons.append(f"span_years_below_min:{span_years:.6f}/{min_span_years:.6f}")
    if not gaps_ok:
        reasons.append(f"gap_count_above_max:{quality.gap_count}/{max_gap_count}")
    if not ratio_ok:
        reasons.append(
            f"coverage_ratio_below_min:{quality.coverage_ratio:.6f}/{min_coverage_ratio:.6f}"
        )
    if mismatches:
        reasons.append(f"checksum_mismatches:{mismatches}")
    if scope_mismatches:
        diagnostics = reasons if require_verified_checksum else warnings
        diagnostics.append(f"archive_scope_mismatches:{scope_mismatches}")
    if not checksum_ok:
        reasons.append("no_verified_archive_checksum")
        if native_scope_has_no_rows:
            reasons.append("no_current_native_archive_rows")

    errors = archive_counts.get("error", 0)
    if errors:
        if reasons:
            reasons.append(f"archive_errors:{errors}")
        else:
            warnings.append(f"superseded_archive_errors:{errors}")
    return MarketHistoryHealth(
        span_days,
        span_years,
        archive_counts,
        checksum_counts,
        completed_verified,
        tuple(reasons),
        tuple(warnings),
        verified_native_archive_rows=verified_native_archive_rows,
    )
