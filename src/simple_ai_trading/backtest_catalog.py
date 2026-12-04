"""Read-only discovery for existing backtest reports."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

DEFAULT_BACKTEST_REPORT_DIR = Path("data/backtests")
_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass
class PanelListing:
    """A pointer to a historical report on disk."""

    path: Path
    tag: str
    interval: str
    market: str
    created_at: str

    def asdict(self) -> dict[str, str]:
        """Serialize the local report listing for operator output.

        Returns:
            The file path, tag, interval, market and ISO UTC creation time.
        """
        return {
            "path": str(self.path),
            "tag": self.tag,
            "interval": self.interval,
            "market": self.market,
            "created_at": self.created_at,
        }


def list_reports(report_dir: Path = DEFAULT_BACKTEST_REPORT_DIR) -> list[PanelListing]:
    """List readable backtest reports from the selected local directory.

    Args:
        report_dir: Directory containing UTF-8 reports with an optional byte order mark.

    Returns:
        Report metadata in reverse filename order. A missing directory is empty.
        Timestamps use UTC and retain integer milliseconds exactly.
        An unreadable or malformed report leaves other reports available.
    """
    if not report_dir.exists():
        return []
    listings: list[PanelListing] = []
    for path in sorted(report_dir.glob("backtest_*.json"), reverse=True):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(payload, dict):
                continue
            request = payload.get("request", {})
            finished_at_ms = payload.get("finished_at_ms", 0)
            if not isinstance(request, dict) or type(finished_at_ms) not in (
                int,
                float,
            ):
                continue
            created_at = _UTC_EPOCH + timedelta(milliseconds=finished_at_ms)
        except (OSError, ValueError, OverflowError, RecursionError):
            continue
        tag = request.get("tag")
        interval = request.get("interval")
        market = request.get("market_type")
        if any(isinstance(value, (dict, list)) for value in (tag, interval, market)):
            continue
        listings.append(
            PanelListing(
                path=path,
                tag=str(tag or ""),
                interval=str(interval or ""),
                market=str(market or ""),
                created_at=created_at.isoformat(),
            )
        )
    return listings
