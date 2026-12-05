"""Dashboard rendering helpers for the operator console."""

from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import Any


DASHBOARD_ARTIFACT_LIMIT = 3
MAX_ARTIFACT_PREVIEW_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class DashboardSnapshot:
    runtime: dict[str, Any]
    strategy: dict[str, Any]
    artifacts: list[str]
    account_lines: list[str]
    notes: list[str]


def _section(title: str, lines: list[str], *, width: int) -> str:
    inner = max(28, width - 2)
    output = [title]
    for line in lines or [""]:
        wrapped = textwrap.wrap(
            str(line), width=inner, break_long_words=False, break_on_hyphens=False
        ) or [""]
        output.extend(f"  {item}" for item in wrapped)
    return "\n".join(output)


def _runtime_lines(runtime: dict[str, Any]) -> list[str]:
    demo, testnet = runtime.get("demo"), runtime.get("testnet")
    if any(
        value is not None and not isinstance(value, bool) for value in (demo, testnet)
    ):
        environment = "unknown"
    elif demo is True and testnet is True:
        environment = "conflicting"
    elif demo is True:
        environment = "demo"
    elif testnet is True:
        environment = "testnet"
    elif demo is False and testnet is False:
        environment = "mainnet"
    else:
        environment = "unknown"
    return [
        f"{runtime.get('symbol', '-')}  interval={runtime.get('interval', '-')}  market={runtime.get('market_type', '-')}",
        f"environment={environment}  testnet={runtime.get('testnet', '-')}  demo={runtime.get('demo', '-')}",
        f"paper_default={runtime.get('dry_run', '-')}",
        f"validate_account={runtime.get('validate_account', '-')}",
        f"credentials: api_key={'loaded' if runtime.get('api_key') else 'missing'} api_secret={'loaded' if runtime.get('api_secret') else 'missing'}",
        f"max_rate_calls_per_minute={runtime.get('max_rate_calls_per_minute', '-')}",
    ]


def _strategy_lines(strategy: dict[str, Any]) -> list[str]:
    feature_windows = strategy.get("feature_windows", ["-", "-"])
    return [
        f"threshold={strategy.get('signal_threshold', '-')} label_threshold={strategy.get('label_threshold', '-')}",
        f"risk={strategy.get('risk_per_trade', '-')} max_position={strategy.get('max_position_pct', '-')}",
        f"stop={strategy.get('stop_loss_pct', '-')} take={strategy.get('take_profit_pct', '-')}",
        f"cooldown={strategy.get('cooldown_minutes', '-')} max_trades_per_day={strategy.get('max_trades_per_day', '-')}",
        f"lookback={strategy.get('model_lookback', '-')} epochs={strategy.get('training_epochs', '-')} feature_windows={feature_windows}",
    ]


def _artifact_lines(artifacts: list[str]) -> list[str]:
    return (artifacts[:DASHBOARD_ARTIFACT_LIMIT] if artifacts else []) or [
        "No recent artifacts found under data/."
    ]


def _account_lines(lines: list[str]) -> list[str]:
    return lines or ["No account data loaded."]


def render_dashboard(snapshot: DashboardSnapshot, *, width: int = 72) -> str:
    """Format one operator dashboard snapshot for the terminal.

    Args:
        snapshot: Runtime, strategy, account and artifact summaries.
        width: Target terminal width in text columns.

    Returns:
        The wrapped session, model, account and recent-artifact sections.
    """
    sections = [
        _section(
            "Session",
            [*_runtime_lines(snapshot.runtime), *snapshot.notes[:1]],
            width=width,
        ),
        _section("Model", _strategy_lines(snapshot.strategy), width=width),
        _section("Account", _account_lines(snapshot.account_lines), width=width),
        _section("Recent artifacts", _artifact_lines(snapshot.artifacts), width=width),
    ]
    return "\n\n".join(sections)


def recent_artifacts(*, base_dir: Path = Path("data"), limit: int = 8) -> list[Path]:
    """List recently modified JSON artifacts from one metadata observation each.

    Args:
        base_dir: Directory containing the local reports.
        limit: Maximum number of paths to return.

    Returns:
        Regular JSON files in newest-first modification order, with stable
        filename ordering for equal modification times. Unreadable entries
        are skipped and nonpositive limits return an empty list.
    """
    if limit <= 0:
        return []
    artifacts: list[tuple[int, Path]] = []
    for path in base_dir.glob("*.json"):
        try:
            metadata = path.stat()
        except OSError:
            continue
        if S_ISREG(metadata.st_mode):
            artifacts.append((metadata.st_mtime_ns, path))
    artifacts.sort(
        key=lambda entry: (-entry[0], entry[1].name.casefold(), entry[1].name)
    )
    return [path for _, path in artifacts[:limit]]


def load_artifact_preview(path: Path) -> str:
    """Read the local report fields shown in an artifact list.

    Args:
        path: Local UTF-8 JSON report, optionally beginning with a byte order mark.

    Returns:
        A formatted report summary, an unreadable or invalid-shape marker,
        or an explicit omitted-preview marker for a file beyond the display budget.
    """
    try:
        with path.open("rb") as stream:
            document = stream.read(MAX_ARTIFACT_PREVIEW_BYTES + 1)
        if len(document) > MAX_ARTIFACT_PREVIEW_BYTES:
            return f"{path.name} [preview exceeds {MAX_ARTIFACT_PREVIEW_BYTES} bytes]"
        payload = json.loads(document.decode("utf-8-sig"))
    except (OSError, RecursionError, TypeError, ValueError):
        return f"{path.name} [unreadable]"
    if not isinstance(payload, dict):
        return f"{path.name} [non-object]"
    command = payload.get("command", "json")
    timestamp = payload.get("timestamp", "-")
    runtime = payload.get("runtime", {})
    if not isinstance(runtime, dict):
        return f"{path.name} [invalid runtime]"
    symbol = payload.get("symbol") or runtime.get("symbol", "-")
    market = payload.get("market") or runtime.get("market_type", "-")
    if any(
        isinstance(value, (dict, list))
        for value in (command, timestamp, symbol, market)
    ):
        return f"{path.name} [invalid metadata]"
    return (
        f"{path.name} command={command} symbol={symbol} market={market} ts={timestamp}"
    )
