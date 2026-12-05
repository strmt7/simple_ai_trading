"""Installed CLI entry point with independently registered command extensions."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from importlib import import_module
import os
from pathlib import Path
import sys
from types import ModuleType

from .binance_capital_policy_cli import register_binance_capital_policy_command
from .polymarket_live_cli_arguments import register_polymarket_live_command
from .round74_segmented_development_cli import (
    register_round74_segmented_development_command,
)
from .round74_segmented_terminal_cli import (
    register_round74_segmented_terminal_commands,
)

_NATIVE_PROFILE_ENV = "SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR"
_AUTONOMOUS_PROFILE_COMMANDS = frozenset(
    {
        "autonomous",
        "capital-policy",
        "close",
        "coordinator",
        "live",
        "positions",
        "reconcile",
        "recover-close",
        "recover-open",
        "recover-paper-close",
        "shell",
        "spot-roundtrip",
        "status",
    }
)
_LEGACY_HANDLER_MODULES = {
    "command_api_budget": "api_budget_cli",
    "command_archive_sync": "archive_sync_cli",
    "command_autonomous": "autonomous_operator_cli",
    "command_compute": "compute_cli",
    "command_configure": "connection_cli",
    "command_connect": "connection_cli",
    "command_prepare": "prepare_cli",
    "command_data_health": "market_health_cli",
    "command_data_sync": "data_workflows",
    "command_tick_archive_sync": "tick_archive_cli",
    "command_tick_corpus_audit": "tick_archive_cli",
    "command_fetch": "data_workflows",
    "command_objectives": "objective",
    "command_model_blueprint": "model_blueprint",
    "command_menu": "terminal_menu",
    "command_coordinator": "coordinator",
    "command_close": "autonomous_operator_cli",
    "command_positions": "autonomous_operator_cli",
    "command_reconcile": "reconciliation_cli",
    "command_audit": "audit_cli",
    "command_doctor": "readiness_cli",
    "command_report": "report_cli",
    "command_universe": "market_universe_cli",
    "command_source_grades": "source_grades_cli",
    "command_strategy": "strategy_cli",
    "command_signals": "signals_cli",
    "command_signals_benchmark": "signals_cli",
    "command_microstructure_capture": "microstructure_capture_cli",
    "command_risk": "risk_workflows",
    "command_status": "operator_status_cli",
    "command_shell": "shell",
    "command_recover_open": "binance_open_recovery_cli",
    "command_recover_close": "binance_close_application_cli",
    "command_recover_paper_close": "autonomous_operator_cli",
    "command_spot_roundtrip": "binance_spot_roundtrip_cli",
}


def _load_cli() -> ModuleType:
    return import_module(".cli", __package__)


def __getattr__(name: str):
    if name == "cli":
        return _load_cli()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _extend_parser(
    parser: argparse.ArgumentParser,
    register_round21: Callable[[argparse._SubParsersAction], None],
) -> argparse.ArgumentParser:
    """Add the installed command families in their established order."""

    subparsers = next(
        (
            action
            for action in parser._actions  # noqa: SLF001
            if isinstance(action, argparse._SubParsersAction)  # noqa: SLF001
        ),
        None,
    )
    if subparsers is None:
        raise RuntimeError("CLI parser has no command registry")
    register_polymarket_live_command(subparsers)
    register_binance_capital_policy_command(subparsers)
    register_round21(subparsers)
    register_round74_segmented_development_command(subparsers)
    register_round74_segmented_terminal_commands(subparsers)
    return parser


def _deferred_handler(module: str, name: str) -> Callable[[argparse.Namespace], object]:
    def run(args: argparse.Namespace):
        return getattr(import_module(f".{module}", __package__), name)(args)

    return run


def _build_parser() -> argparse.ArgumentParser:
    from .cli_parser import build_legacy_parser
    from .polymarket_round21_cli_arguments import register_round21_parsers

    def register_round21(subparsers: argparse._SubParsersAction) -> None:
        register_round21_parsers(
            lambda name: _deferred_handler("polymarket_round21_cli", name),
            subparsers,
        )

    def legacy_handler(name: str) -> Callable[[argparse.Namespace], object]:
        return _deferred_handler(_LEGACY_HANDLER_MODULES.get(name, "cli"), name)

    return _extend_parser(build_legacy_parser(legacy_handler), register_round21)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _build_parser().parse_args(argv)


def main(
    argv: list[str] | None = None, *, autonomous_data_dir: Path | None = None
) -> int:
    """Dispatch the installed CLI command under its selected operating profile.

    Args:
        argv: Command arguments, or None to read the process arguments.
        autonomous_data_dir: Existing absolute profile selected by an interactive
            shell. The native launcher can bind the original profile itself.

    Returns:
        The selected command's exit status.

    Raises:
        SystemExit: Argument parsing handles invalid syntax or a help request.
    """
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        from .terminal_menu import command_menu

        return command_menu(argparse.Namespace())
    profile = os.environ.get(_NATIVE_PROFILE_ENV)
    profile_owner = "native"
    if profile is None and autonomous_data_dir is not None:
        profile = os.fspath(autonomous_data_dir)
        profile_owner = "shell"
    selected = None
    field = "positions_root" if argv[0] == "coordinator" else "data_dir"
    if profile is not None and argv[0] in _AUTONOMOUS_PROFILE_COMMANDS:
        if not Path(profile).is_absolute():
            print(
                f"{profile_owner.title()} autonomous profile must be absolute.",
                file=sys.stderr,
            )
            return 2
        selected = Path(os.path.abspath(profile))
        if (
            autonomous_data_dir is not None
            and Path(os.path.abspath(autonomous_data_dir)) != selected
        ):
            print(
                "Shell data directory differs from the native profile.", file=sys.stderr
            )
            return 2
        option = "--" + field.replace("_", "-")
        argv = [argv[0], option, str(selected), *argv[1:]]
    args = _parse_args(argv)
    if selected is not None:
        if Path(os.path.abspath(getattr(args, field))) != selected:
            print(
                f"Command data directory differs from the {profile_owner} profile.",
                file=sys.stderr,
            )
            return 2
        setattr(args, field, selected)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover - exercised by process smoke
    raise SystemExit(main())
