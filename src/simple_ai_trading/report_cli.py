"""Standalone local dashboard and readiness report."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import sys

from .binance_api_contract import credential_required_message, has_api_credentials
from .config import load_runtime, load_strategy
from .dashboard import (
    DASHBOARD_ARTIFACT_LIMIT,
    DashboardSnapshot,
    load_artifact_preview,
    recent_artifacts,
    render_dashboard,
)
from .readiness_cli import build_readiness_report
from .types import RuntimeConfig, StrategyConfig


@dataclass(frozen=True)
class OperatorReport:
    """Rendered dashboard with account availability kept separate from the text."""

    text: str
    account_failed: bool


def build_dashboard_snapshot(
    runtime: RuntimeConfig,
    strategy: StrategyConfig,
    *,
    with_account: bool,
    artifact_loader: Callable[..., list[Path]] = recent_artifacts,
    preview_loader: Callable[[Path], str] = load_artifact_preview,
    account_loader: Callable[[RuntimeConfig], list[str]] | None = None,
) -> DashboardSnapshot:
    """Read the displayed dashboard from one selected configuration.

    Args:
        runtime: Selected runtime profile.
        strategy: Selected strategy profile.
        with_account: Explicitly request account observations.
        artifact_loader: Local artifact discovery adapter.
        preview_loader: Bounded local report preview adapter.
        account_loader: Optional explicit account observation adapter.

    Returns:
        Dashboard snapshot containing only the displayed artifact previews and
        the selected account section.
    """
    if with_account:
        if account_loader is None:
            from .cli import _account_overview_lines

            account_loader = _account_overview_lines
        try:
            account_lines = account_loader(runtime)
        except (OSError, ValueError, RuntimeError) as exc:
            account_lines = [f"Account balances failed: {exc}"]
    else:
        account_lines = ["Run Account balances after Connect to fetch balances."]
    return DashboardSnapshot(
        runtime=runtime.public_dict(),
        strategy=strategy.asdict(),
        artifacts=[
            preview_loader(path)
            for path in artifact_loader(limit=DASHBOARD_ARTIFACT_LIMIT)[
                :DASHBOARD_ARTIFACT_LIMIT
            ]
        ],
        account_lines=account_lines,
        notes=[
            "Operate the system from the interactive console actions and modal forms.",
            "Use authenticated execution only on testnet and only after checking runtime state.",
        ],
    )


def _readiness_for_profile(
    runtime: RuntimeConfig,
    strategy: StrategyConfig,
    *,
    input_path: str,
    model_path: str,
    online: bool,
) -> tuple[bool, list[str]]:
    """Bind readiness to the dashboard's already observed profile.

    Args:
        runtime: Runtime settings used by the dashboard.
        strategy: Strategy settings used by the dashboard.
        input_path: Selected local candles.
        model_path: Selected local artifact.
        online: Explicitly request connection diagnostics.

    Returns:
        Readiness status and ordered diagnostic lines.
    """
    return build_readiness_report(
        input_path=input_path,
        model_path=model_path,
        online=online,
        runtime_loader=lambda: runtime,
        strategy_loader=lambda: strategy,
    )


def build_operator_report(
    runtime: RuntimeConfig,
    strategy: StrategyConfig,
    *,
    with_account: bool,
    doctor: bool,
    online: bool,
    input_path: str,
    model_path: str,
    width: int = 90,
    snapshot_builder: Callable[..., DashboardSnapshot] = build_dashboard_snapshot,
    readiness_builder: Callable[..., tuple[bool, list[str]]] = _readiness_for_profile,
) -> OperatorReport:
    """Render one profile's dashboard and optional readiness findings.

    Args:
        runtime: Selected runtime settings shared by both sections.
        strategy: Selected strategy settings shared by both sections.
        with_account: Include account observations only when requested.
        doctor: Include local readiness findings.
        online: Explicitly request online readiness within the doctor section.
        input_path: Local candle JSON for the readiness section.
        model_path: Local artifact for the readiness section.
        width: Target terminal width in columns.
        snapshot_builder: Dashboard observation adapter.
        readiness_builder: Readiness observation adapter.

    Returns:
        Rendered report and whether the requested account read failed.
    """
    snapshot = snapshot_builder(runtime, strategy, with_account=with_account)
    sections = [render_dashboard(snapshot, width=width)]
    if doctor:
        ok, lines = readiness_builder(
            runtime,
            strategy,
            input_path=input_path,
            model_path=model_path,
            online=online,
        )
        sections.append(
            "\n".join([f"Readiness report ({'ok' if ok else 'fix'})", *lines])
        )
    account_failed = with_account and (
        not snapshot.account_lines
        or any(
            line.startswith("Account balances failed:")
            for line in snapshot.account_lines
        )
    )
    return OperatorReport("\n\n".join(sections), account_failed)


def command_report(
    args: argparse.Namespace,
    *,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    strategy_loader: Callable[[], StrategyConfig] | None = None,
    snapshot_builder: Callable[..., DashboardSnapshot] = build_dashboard_snapshot,
    readiness_builder: Callable[..., tuple[bool, list[str]]] = _readiness_for_profile,
) -> int:
    """Render the selected local profile without starting numerical handlers.

    Args:
        args: Parsed account, doctor, online, input and model options.
        runtime_loader: Optional selected saved-runtime adapter.
        strategy_loader: Optional selected saved-strategy adapter.
        snapshot_builder: Optional dashboard observation adapter.
        readiness_builder: Optional readiness observation adapter.

    Returns:
        Zero for a rendered report, or two for an unavailable configuration,
        missing required account credentials or failed account read.
    """
    try:
        runtime = (
            load_runtime(strict=True) if runtime_loader is None else runtime_loader()
        )
        strategy = (
            load_strategy(strict=True) if strategy_loader is None else strategy_loader()
        )
    except (OSError, TypeError, ValueError):
        print("Local configuration is unavailable.", file=sys.stderr)
        return 2
    with_account = bool(args.account)
    if with_account and not has_api_credentials(runtime):
        print(
            credential_required_message("Full report account section"), file=sys.stderr
        )
        return 2
    try:
        report = build_operator_report(
            runtime,
            strategy,
            with_account=with_account,
            doctor=bool(args.doctor),
            online=bool(args.online),
            input_path=args.input,
            model_path=args.model,
            snapshot_builder=snapshot_builder,
            readiness_builder=readiness_builder,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Local report unavailable: {exc}", file=sys.stderr)
        return 2
    print(report.text)
    return 2 if report.account_failed else 0
