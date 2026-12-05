"""Installed account reconciliation command with local profile validation."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
import json
from pathlib import Path
import sys

from .api import BinanceClient, build_runtime_client, owned_market_client
from .autonomous_operator_cli import autonomous_profile_store
from .binance_api_contract import (
    BinanceAPIError,
    credential_required_message,
    has_api_credentials,
)
from .config import load_runtime
from .positions import PositionsStore
from .types import RuntimeConfig


@contextmanager
def _account_connection(runtime: RuntimeConfig) -> Iterator[BinanceClient]:
    """Own the account observation client for the selected configuration.

    Args:
        runtime: Configured market and synthetic or operator account settings.

    Yields:
        Active account client, whose session closes when observation ends.
    """
    with owned_market_client(build_runtime_client(runtime)) as client:
        yield client


def command_reconcile(
    args: argparse.Namespace,
    *,
    profile_loader: Callable[
        [str | Path | None], PositionsStore
    ] = autonomous_profile_store,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    connection_factory: Callable[
        [RuntimeConfig], AbstractContextManager[BinanceClient]
    ] = _account_connection,
) -> int:
    """Compare the selected local positions with the configured account.

    Args:
        args: Parsed profile, base-quantity tolerance, report path and JSON option.
        profile_loader: Resolves the selected local position store.
        runtime_loader: Optional loader for the configured account and market settings.
        connection_factory: Supplies an owned account client context.

    Returns:
        Zero after publishing a qualifying exposure comparison, or two for
        a mismatch, unavailable account evidence or a report write failure.
    """
    from .reconciliation import (
        normalize_reconciliation_tolerance,
        reconcile_account_positions,
        reconciliation_report_path,
    )
    from .storage import write_json_atomic

    try:
        store = profile_loader(getattr(args, "data_dir", None))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        tolerance = normalize_reconciliation_tolerance(
            getattr(args, "quantity_tolerance", 1e-8)
        )
        output = reconciliation_report_path(store, getattr(args, "output", None))
    except (OSError, ValueError) as exc:
        print(f"reconcile failed: {exc}", file=sys.stderr)
        return 2
    try:
        runtime = (runtime_loader or load_runtime)()
        if not has_api_credentials(runtime):
            print(credential_required_message("Reconciliation"), file=sys.stderr)
            return 2
        with connection_factory(runtime) as client:
            account = client.get_account()
        report = reconcile_account_positions(
            account,
            runtime,
            store,
            quantity_tolerance=tolerance,
        )
    except (BinanceAPIError, OSError, ValueError) as exc:
        print(f"reconcile failed: {exc}", file=sys.stderr)
        return 2
    payload = report.asdict()
    try:
        write_json_atomic(output, payload, indent=2, sort_keys=True, allow_nan=False)
    except (OSError, ValueError) as exc:
        print(f"reconcile failed to publish report: {exc}", file=sys.stderr)
        return 2
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        status = "ok" if report.ok else "mismatch"
        print(
            f"reconcile: {status} market={report.market_type} "
            f"local_live={report.local_live_open_count} paper={report.local_paper_open_count} "
            f"exchange={report.exchange_exposure_count}"
        )
        for mismatch in report.mismatches:
            print(
                f"  {mismatch.reason}: {mismatch.symbol} {mismatch.side} "
                f"local={mismatch.local_qty:.8f} exchange={mismatch.exchange_qty:.8f} "
                f"diff={mismatch.difference:+.8f}"
            )
        for warning in report.warnings:
            print(f"  warning: {warning}")
        print(f"  report -> {output}")
    return 0 if report.ok else 2
