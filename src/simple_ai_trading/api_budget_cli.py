"""Independent CLI dispatch for API budget observations."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import json
from pathlib import Path
import sqlite3
import sys
import time

from .api_budget import ApiBudgetReport, render_api_budget, summarize_api_budget
from .binance_api_contract import BinanceAPIError
from .config import load_runtime
from .market_data import parse_market_integer
from .market_store import MarketDataStore
from .types import RuntimeConfig


def read_api_budget_cache(
    db_path: str | Path, market_type: str
) -> dict[str, object] | None:
    """Read the latest retained budget sample for a market when usable.

    Args:
        db_path: Existing SQLite market-data path.
        market_type: Market type associated with the sample.

    Returns:
        The retained response, or None when the database or sample is unavailable
        or the payload's explicit market conflicts with the selected market.
    """
    try:
        path = Path(db_path)
        if not path.is_file():
            return None
        with MarketDataStore(path, read_only=True) as store:
            payload = store.latest_api_rate_limit_snapshot("binance", market_type)
        if payload is not None and (
            "market_type" not in payload or payload["market_type"] == market_type
        ):
            return payload
        return None
    except (OSError, sqlite3.Error):
        return None


def api_budget_snapshot_age_ms(
    payload: Mapping[str, object], *, now_ms: int | None = None
) -> int | None:
    """Measure the age of a budget snapshot in exact milliseconds.

    Args:
        payload: Retained budget response with a generated-at clock.
        now_ms: Optional explicit observation clock.

    Returns:
        The nonnegative age, or None when the clocks are invalid.
    """
    try:
        generated_at = parse_market_integer(
            payload.get("generated_at_ms"), field="API budget snapshot time"
        )
        current = (
            int(time.time() * 1000)
            if now_ms is None
            else parse_market_integer(now_ms, field="API budget observation time")
        )
    except ValueError:
        return None
    return current - generated_at if 0 <= generated_at <= current else None


def api_budget_snapshot_is_fresh(
    payload: Mapping[str, object],
    *,
    now_ms: int | None = None,
    max_age_ms: int = 90_000,
) -> bool:
    """Check whether a retained budget snapshot is still fresh.

    Args:
        payload: Retained budget response with a generated-at clock.
        now_ms: Optional explicit observation clock.
        max_age_ms: Exact nonnegative maximum sample age in milliseconds.

    Returns:
        Whether the sample has a valid clock within the specified age.
    """
    try:
        max_age = parse_market_integer(max_age_ms, field="API budget maximum age")
    except ValueError:
        return False
    if max_age < 0:
        return False
    age = api_budget_snapshot_age_ms(payload, now_ms=now_ms)
    return age is not None and age <= max_age


def _refresh_report(
    runtime: RuntimeConfig, market_type: str, db_path: Path
) -> ApiBudgetReport:
    from .api import owned_market_client
    from .cli import _build_client, _refresh_api_budget_report, _runtime_with_market

    selected_runtime = _runtime_with_market(runtime, market_type)
    with owned_market_client(_build_client(selected_runtime)) as client:
        return _refresh_api_budget_report(selected_runtime, client, db_path=db_path)


def command_api_budget(
    args: argparse.Namespace,
    *,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
) -> int:
    """Report a retained API budget sample or refresh its public counters.

    Args:
        args: Parsed market, cache policy, freshness and output options.
        runtime_loader: Optional reader for the selected runtime; defaults to strict saved loading.

    Returns:
        Zero on a completed report, or two for an unsupported market,
        invalid options, unavailable configuration or a failed refresh.
    """
    try:
        flags = {
            flag: getattr(args, flag, False)
            for flag in ("cached_only", "refresh", "json", "compact")
        }
        for flag, value in flags.items():
            if type(value) is not bool:
                raise ValueError(f"{flag} must be a boolean")
        cached_only, force_refresh = flags["cached_only"], flags["refresh"]
        if cached_only and force_refresh:
            raise ValueError("--cached-only and --refresh cannot be combined.")
        requested_age = getattr(args, "max_age_seconds", None)
        max_age_seconds = (
            90
            if requested_age is None
            else parse_market_integer(requested_age, field="API budget maximum age")
        )
        if max_age_seconds < 0:
            raise ValueError("API budget maximum age must be nonnegative")
        max_age_seconds = max(60, min(120, max_age_seconds or 90))
        selected_path = getattr(args, "db", "data/market_data.sqlite")
        db_path = Path(selected_path)
        if not str(selected_path).strip():
            raise ValueError("API budget database path must be nonempty")
    except (TypeError, ValueError, OverflowError) as exc:
        print(f"API budget: {exc}", file=sys.stderr)
        return 2
    try:
        runtime = (
            load_runtime(strict=True) if runtime_loader is None else runtime_loader()
        )
    except ValueError:
        print("Local configuration is unavailable.", file=sys.stderr)
        return 2
    selected_market = getattr(args, "market", None)
    market_type = runtime.market_type if selected_market is None else selected_market
    if market_type not in ("spot", "futures"):
        print("API budget: market must be spot or futures.", file=sys.stderr)
        return 2
    report: ApiBudgetReport | Mapping[str, object] | None
    cached = None if force_refresh else read_api_budget_cache(db_path, market_type)
    should_refresh = force_refresh or (
        not cached_only
        and (
            cached is None
            or not api_budget_snapshot_is_fresh(
                cached, max_age_ms=max_age_seconds * 1000
            )
        )
    )
    if should_refresh:
        try:
            report = _refresh_report(runtime, market_type, db_path)
        except (BinanceAPIError, OSError, ValueError) as exc:
            if cached is None:
                print(f"API budget refresh failed: {exc}", file=sys.stderr)
                return 2
            print(
                f"API budget refresh failed; using cached sample: {exc}",
                file=sys.stderr,
            )
            report = cached
    else:
        report = cached

    if flags["json"]:
        try:
            payload = (
                report.asdict()
                if hasattr(report, "asdict")
                else (dict(report) if isinstance(report, Mapping) else {})
            )
            document = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError, OverflowError, RecursionError):
            print("API budget sample is unavailable.", file=sys.stderr)
            return 2
        print(document)
        return 0
    if flags["compact"]:
        print(summarize_api_budget(report))
        return 0
    print(render_api_budget(report))
    return 0
