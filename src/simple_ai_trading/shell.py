"""Plain operator shell with command completion and the installed CLI dispatcher.

Local status, candle interval help and report discovery use the selected
profile and persisted files. Training and venue clients load only for commands
that require them. Reader, writer and dispatcher hooks support offline tests.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib
import os
import re
import shlex
import sys
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable, Iterator

from .autonomous_control import (
    DEFAULT_AUTONOMOUS_DIR,
    AutonomousControl,
)
from .backtest_catalog import list_reports
from .intervals import describe_supported_intervals
from .position_transactions import (
    POSITION_RECOVERY_PENDING_MESSAGE,
    PositionRecoveryPending,
)
from .positions import (
    PositionsStore,
    render_positions_table,
    render_operator_stats,
)
from .style import (
    Palette,
    bad,
    bold,
    color,
    frame,
    muted,
    ok,
    supports_color,
    supports_unicode,
    warn,
)

CliRunner = Callable[[list[str]], int]


def _split_command_line(line: str) -> list[str]:
    """Split an input line using its host command-line quoting rules.

    Args:
        line: A nonempty terminal input line.

    Returns:
        The decoded command and its arguments in their original order.

    Raises:
        ValueError: A quoted argument is unbalanced or native parsing failed.
    """
    if os.name != "nt":
        return shlex.split(line)
    # Windows toggles quoting after an even run of backslashes before a quote.
    unescaped_quotes = sum(
        len(backslashes) % 2 == 0 for backslashes in re.findall(r'(\\*)"', line)
    )
    if unescaped_quotes % 2:
        raise ValueError("No closing quotation")
    try:
        import ctypes

        argc = ctypes.c_int()
        command_line_to_argv = ctypes.windll.shell32.CommandLineToArgvW
        command_line_to_argv.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
        command_line_to_argv.restype = ctypes.POINTER(ctypes.c_wchar_p)
        local_free = ctypes.windll.kernel32.LocalFree
        local_free.argtypes = [ctypes.c_void_p]
        local_free.restype = ctypes.c_void_p
        argv = command_line_to_argv(line, ctypes.byref(argc))
        if not argv:
            raise ValueError("unable to parse Windows command line")
        try:
            return [argv[index] for index in range(argc.value)]
        finally:
            local_free(argv)
    except (AttributeError, ImportError):
        return shlex.split(line, posix=False)


@dataclass(frozen=True)
class SlashCommand:
    """A single slash-prefixed operator command registered with the shell."""

    name: str
    summary: str
    run: Callable[["Shell", list[str]], int]


@dataclass
class ShellState:
    """Mutable per-session state for the shell."""

    cwd: Path = field(default_factory=lambda: Path("."))
    history: list[str] = field(default_factory=list)
    last_exit: int = 0
    color_enabled: bool = False
    unicode_enabled: bool = True


def _default_cli_runner(argv: list[str], *, data_dir: Path | None = None) -> int:
    from .entrypoint import main

    return main(argv) if data_dir is None else main(argv, autonomous_data_dir=data_dir)


class Shell:
    """Interactive shell session."""

    def __init__(
        self,
        *,
        commands: dict[str, SlashCommand] | None = None,
        reader: Callable[[str], str] = input,
        writer: Callable[[str], None] = print,
        clock: Callable[[], float] = time.time,
        palette: Palette | None = None,
        color_enabled: bool | None = None,
        cli_runner: CliRunner | None = None,
        control_factory: Callable[[], AutonomousControl] | None = None,
        positions_factory: Callable[[], PositionsStore] | None = None,
        data_dir: Path | None = None,
    ) -> None:
        """Set up an interactive session and bind local profile dependencies.

        Args:
            commands: Custom command registry, or None for the built-in commands.
            reader: Callable that receives the prompt and returns an input line.
            writer: Callable that receives formatted output.
            clock: Wall-clock source in Unix seconds.
            palette: Terminal color palette, or None for the default.
            color_enabled: Override automatic color detection when supplied.
            cli_runner: Dispatcher for argument lists and their exit statuses.
            control_factory: Legacy control marker provider for custom commands.
            positions_factory: Optional provider for the local position store.
            data_dir: Selected profile passed to local and dispatched commands.
        """
        self.reader = reader
        self.writer = writer
        self.clock = clock
        self.palette = palette or Palette()
        self.state = ShellState()
        self.state.color_enabled = supports_color() if color_enabled is None else bool(color_enabled)
        self.state.unicode_enabled = supports_unicode()
        self.data_dir = (
            Path(os.path.abspath(data_dir)) if data_dir is not None else None
        )
        profile = self.data_dir if self.data_dir is not None else DEFAULT_AUTONOMOUS_DIR
        self.cli_runner = (
            partial(_default_cli_runner, data_dir=self.data_dir)
            if cli_runner is None
            else cli_runner
        )
        self.control_factory = (
            partial(AutonomousControl, path=profile / "state.json")
            if control_factory is None
            else control_factory
        )
        self.positions_factory = (
            partial(PositionsStore, root=profile)
            if positions_factory is None
            else positions_factory
        )
        self._completion_cache: list[str] = []
        if commands is None:
            self.commands: dict[str, SlashCommand] = {}
            for cmd in _default_commands():
                self.commands[cmd.name] = cmd
        else:
            self.commands = dict(commands)

    # ---- output helpers ----------------------------------------------------

    def print(self, text: str) -> None:
        """Send a message through the configured output writer.

        Args:
            text: Message to display.
        """
        self.writer(str(text))

    def println(self, text: str) -> None:
        """Send one line or a complete block through the output writer.

        Args:
            text: Message to display, with any embedded line breaks.
        """
        self.print(text)

    def banner(self) -> str:
        """Format the startup banner with the session terminal capabilities.

        Returns:
            Complete banner text, including the first-use command hints.
        """
        enabled = self.state.color_enabled
        marker = "▸" if self.state.unicode_enabled else ">"
        line1 = bold(
            color("  simple-ai ", self.palette.heading, enabled=enabled)
            + color(f"{marker} binance testnet", self.palette.accent, enabled=enabled),
            enabled=enabled,
        )
        line2 = muted("  type /help for commands, /quit to exit",
                      enabled=enabled, palette=self.palette)
        return f"{line1}\n{line2}"

    def prompt_text(self) -> str:
        """Format the prompt for the active terminal capabilities.

        Returns:
            Text passed to the input reader before each command.
        """
        marker = "❯" if self.state.unicode_enabled else ">"
        return bold(
            color(f"simple-ai {marker} ", self.palette.primary, enabled=self.state.color_enabled),
            enabled=self.state.color_enabled,
        )

    # ---- registration ------------------------------------------------------

    def register(self, command: SlashCommand) -> None:
        """Register a slash command, replacing any command of the same name.

        Args:
            command: Name, summary and callback for the session command.
        """
        self.commands[command.name] = command

    # ---- completion --------------------------------------------------------

    def complete(self, text: str, state: int) -> str | None:
        """Return the requested entry from prefix completion candidates.

        Args:
            text: Command prefix, optionally starting with a slash.
            state: Zero refreshes the sorted matches, then indexes select entries.

        Returns:
            The matching command with its original prefix style, or None when
            the requested index is outside the current matches.
        """
        if state == 0:
            stripped = text.lstrip("/")
            slash_prefix = "/" if text.startswith("/") else ""
            matches = [
                f"{slash_prefix}{name}"
                for name in sorted(self.commands)
                if name.startswith(stripped)
            ]
            self._completion_cache = matches
        if state < 0 or state >= len(self._completion_cache):
            return None
        return self._completion_cache[state]

    # ---- dispatch ----------------------------------------------------------

    def dispatch(self, raw: str) -> int:
        """Parse and run one command without entering the input loop.

        Args:
            raw: Input line in the host platform's argument syntax.

        Returns:
            Command exit status, or 2 for an invalid command or arguments.

        Raises:
            SystemExit: A registered command requested shell shutdown.
        """
        line = raw.strip()
        if not line:
            return 0
        try:
            tokens = _split_command_line(line)
        except ValueError as err:
            self.println(bad(f"parse error: {err}",
                             enabled=self.state.color_enabled, palette=self.palette))
            return 2
        # ``line`` is non-empty after the earlier guard, so shlex.split yields ≥1 token.
        head = tokens[0]
        rest = tokens[1:]
        if head in {"?", "help", "/help"}:
            head = "/help"
        slash = head.startswith("/")
        name = head.lstrip("/")
        if name in self.commands and (slash or head in self.commands):
            try:
                return int(self.commands[name].run(self, rest))
            except SystemExit:
                raise
            except Exception as err:  # noqa: BLE001 - surfaced for the operator
                self.println(bad(f"error: {err}",
                                 enabled=self.state.color_enabled, palette=self.palette))
                return 1
        if slash:
            self.println(warn(f"Unknown command {head!r} — try /help",
                              enabled=self.state.color_enabled, palette=self.palette))
            return 2
        return self._run_cli(tokens)

    def _run_cli(self, arguments: list[str]) -> int:
        """Keep parser help and errors within the current shell session."""
        try:
            return int(self.cli_runner(arguments))
        except SystemExit as exit_err:
            code = exit_err.code
            if code is None or isinstance(code, int):
                return int(code or 0)
            self.println(str(code))
            return 1
        except Exception as err:  # noqa: BLE001
            self.println(bad(f"error: {err}",
                             enabled=self.state.color_enabled, palette=self.palette))
            return 1

    # ---- main loop ---------------------------------------------------------

    def _prompt_line(self) -> str | None:
        """Read one line from the user.  Returns None on EOF, empty string on ^C."""

        try:
            return self.reader(self.prompt_text())
        except EOFError:
            self.println("")
            return None
        except KeyboardInterrupt:
            self.println(muted("^C", enabled=self.state.color_enabled, palette=self.palette))
            return ""

    def run(self) -> int:
        """Read and dispatch commands until EOF or a shutdown request.

        Returns:
            The last command status at EOF, or the requested shutdown status.
        """
        self.println(self.banner())
        while True:
            line = self._prompt_line()
            if line is None:
                return int(self.state.last_exit)
            if line.strip():
                self.state.history.append(line)
            else:
                continue
            try:
                self.state.last_exit = self.dispatch(line)
            except SystemExit as exit_err:
                return int(exit_err.code or 0)


# ==========================================================================
# Built-in commands
# ==========================================================================


def _cmd_help(shell: Shell, _args: list[str]) -> int:
    enabled = shell.state.color_enabled
    lines = [bold(f"{'command':<14} summary", enabled=enabled)]
    for name in sorted(shell.commands):
        cmd = shell.commands[name]
        lines.append(f"/{name:<13} {cmd.summary}")
    shell.println("\n".join(lines))
    return 0


def _cmd_quit(shell: Shell, _args: list[str]) -> int:
    raise SystemExit(shell.state.last_exit)


def _cmd_clear(shell: Shell, _args: list[str]) -> int:
    if shell.state.color_enabled:
        shell.println("\x1b[2J\x1b[H")
    else:
        shell.println("\n" * 2)
    return 0


def _cmd_status(shell: Shell, _args: list[str]) -> int:
    enabled = shell.state.color_enabled
    details = [
        f"cwd         : {shell.state.cwd}",
        f"color       : {'on' if enabled else 'off'}",
        f"last_exit   : {shell.state.last_exit}",
        f"history     : {len(shell.state.history)} entries",
        f"commands    : {len(shell.commands)} registered",
    ]
    lines = frame(
        "shell",
        details,
        width=60,
        enabled=enabled,
        palette=shell.palette,
        unicode_enabled=shell.state.unicode_enabled,
    )
    shell.println("\n".join(lines))
    if shell.data_dir is not None:
        shell.println(f"Autonomous data directory {shell.data_dir}")
    return 0


def _cmd_history(shell: Shell, _args: list[str]) -> int:
    if not shell.state.history:
        shell.println(muted("(history is empty)",
                            enabled=shell.state.color_enabled, palette=shell.palette))
        return 0
    for idx, line in enumerate(shell.state.history, start=1):
        shell.println(f"{idx:>4}  {line}")
    return 0


def _cmd_palette(shell: Shell, _args: list[str]) -> int:
    enabled = shell.state.color_enabled
    swatches = [
        color("primary", shell.palette.primary, enabled=enabled),
        color("accent", shell.palette.accent, enabled=enabled),
        ok("ok", enabled=enabled, palette=shell.palette),
        warn("warn", enabled=enabled, palette=shell.palette),
        bad("bad", enabled=enabled, palette=shell.palette),
        muted("muted", enabled=enabled, palette=shell.palette),
    ]
    shell.println(" ".join(swatches))
    return 0


def _cmd_intervals(shell: Shell, args: list[str]) -> int:
    market = args[0].lower() if args else "spot"
    if market not in {"spot", "futures"}:
        shell.println(bad(f"unknown market {market!r}; use spot or futures",
                          enabled=shell.state.color_enabled, palette=shell.palette))
        return 2
    shell.println(f"{market}: {describe_supported_intervals(market)}")
    return 0


def _cmd_objectives(shell: Shell, _args: list[str]) -> int:
    from .objective import describe_objectives

    enabled = shell.state.color_enabled
    lines = [bold(f"{'name':<14} {'label':<14} summary", enabled=enabled)]
    for entry in describe_objectives():
        lines.append(f"{entry['name']:<14} {entry['label']:<14} {entry['summary']}")
    shell.println("\n".join(lines))
    return 0


def _cmd_positions(shell: Shell, _args: list[str]) -> int:
    store = shell.positions_factory()
    try:
        opens = store.load_open(strict=True, recover_prepared=False)
    except PositionRecoveryPending:
        shell.println(POSITION_RECOVERY_PENDING_MESSAGE)
        return 2
    except (ValueError, OSError):
        shell.println(
            "Position report unavailable. The local ledger could not be read."
        )
        return 2
    if not opens:
        shell.println(
            muted(
                "(no open positions)",
                enabled=shell.state.color_enabled,
                palette=shell.palette,
            )
        )
        return 0
    rows = render_positions_table(opens, mark_price=None)
    shell.println("\n".join(rows))
    return 0


def _cmd_stats(shell: Shell, _args: list[str]) -> int:
    store = shell.positions_factory()
    try:
        snapshot = store.load_reporting_snapshot()
    except PositionRecoveryPending:
        shell.println(POSITION_RECOVERY_PENDING_MESSAGE)
        return 2
    except (ValueError, OSError):
        shell.println(
            "Position report unavailable. The local ledger could not be read."
        )
        return 2
    shell.println("\n".join(render_operator_stats(snapshot)))
    return 0


def _cmd_close(shell: Shell, args: list[str]) -> int:
    if not args:
        shell.println(
            bad(
                "usage: /close <id|all>",
                enabled=shell.state.color_enabled,
                palette=shell.palette,
            )
        )
        return 2
    store = shell.positions_factory()
    try:
        opens = store.load_open(strict=True, recover_prepared=False)
    except PositionRecoveryPending:
        shell.println(POSITION_RECOVERY_PENDING_MESSAGE)
        return 2
    except (ValueError, OSError):
        shell.println("Position check unavailable. The local ledger could not be read.")
        return 2
    target = args[0]
    if target.lower() == "all":
        if not opens:
            shell.println(
                muted(
                    "(no open positions)",
                    enabled=shell.state.color_enabled,
                    palette=shell.palette,
                )
            )
            return 0
        shell.println(
            bad(
                "refusing local-ledger erasure; use /auto stop or CLI autonomous "
                "stop to request Stop and inspect the resulting reconciliation status",
                enabled=shell.state.color_enabled,
                palette=shell.palette,
            )
        )
        return 2
    if all(position.id != target for position in opens):
        shell.println(
            warn(
                f"no open position with id {target!r}",
                enabled=shell.state.color_enabled,
                palette=shell.palette,
            )
        )
        return 1
    shell.println(
        bad(
            f"refusing local-ledger erasure for position {target}; use /auto stop "
            "or CLI autonomous stop",
            enabled=shell.state.color_enabled,
            palette=shell.palette,
        )
    )
    return 2


def _cmd_auto(shell: Shell, args: list[str]) -> int:
    if not args:
        shell.println(
            bad(
                "usage: /auto {pause|resume|stop|status} [args]",
                enabled=shell.state.color_enabled,
                palette=shell.palette,
            )
        )
        return 2
    action = args[0].lower()
    rest = args[1:]
    if action in {"pause", "resume", "stop", "status"}:
        return shell._run_cli(["autonomous", action, *rest])
    if action == "start":
        shell.println(
            "Use autonomous start --help to choose a mode and start a worker."
        )
        return 2
    shell.println(bad(f"unknown /auto action {action!r}",
                      enabled=shell.state.color_enabled, palette=shell.palette))
    return 2


def _cmd_backtests(shell: Shell, _args: list[str]) -> int:
    listings = list_reports()
    if not listings:
        shell.println(muted("(no reports under data/backtests)",
                            enabled=shell.state.color_enabled, palette=shell.palette))
        return 0
    enabled = shell.state.color_enabled
    lines = [bold(f"{'created_at':<28} {'market':<8} {'interval':<8} {'tag':<20} path",
                  enabled=enabled)]
    for item in listings:
        lines.append(
            f"{item.created_at:<28} {item.market:<8} {item.interval:<8} "
            f"{item.tag:<20} {item.path}"
        )
    shell.println("\n".join(lines))
    return 0


def _default_commands() -> list[SlashCommand]:
    return [
        SlashCommand("help", "list registered commands", _cmd_help),
        SlashCommand("quit", "exit the shell", _cmd_quit),
        SlashCommand("exit", "exit the shell", _cmd_quit),
        SlashCommand("clear", "clear the screen", _cmd_clear),
        SlashCommand("status", "show shell state", _cmd_status),
        SlashCommand("history", "show input history", _cmd_history),
        SlashCommand("palette", "preview color palette", _cmd_palette),
        SlashCommand("intervals", "list Binance-supported intervals", _cmd_intervals),
        SlashCommand("objectives", "list registered training objectives", _cmd_objectives),
        SlashCommand("positions", "list open autonomous positions", _cmd_positions),
        SlashCommand("stats", "summarize realized + unrealized P&L", _cmd_stats),
        SlashCommand("close", "guard against unsafe ledger-only closure", _cmd_close),
        SlashCommand("auto", "control the autonomous loop", _cmd_auto),
        SlashCommand("backtests", "list saved backtest reports", _cmd_backtests),
    ]


@contextmanager
def _readline_completion(shell: Shell) -> Iterator[None]:
    """Use the shell completer for this interactive session only."""
    completer = getattr(shell, "complete", None)
    if not callable(completer) or sys.stdin is None or not sys.stdin.isatty():
        yield
        return
    try:
        readline = importlib.import_module("readline")
        previous = readline.get_completer()
        if previous is None:
            readline.parse_and_bind("tab: complete")
        readline.set_completer(completer)
    except (ImportError, AttributeError, OSError):
        yield
        return
    try:
        yield
    finally:
        readline.set_completer(previous)


def run_shell(argv: list[str] | None = None, *, data_dir: Path | None = None) -> int:
    """Run the plain shell with the selected autonomous profile.

    Args:
        argv: Reserved command arguments.
        data_dir: Existing profile shared by diagnostics and dispatched controls.

    Returns:
        Exit status of the last shell action.
    """
    del argv
    shell = Shell() if data_dir is None else Shell(data_dir=data_dir)
    with _readline_completion(shell):
        return int(shell.run())


def command_shell(args: argparse.Namespace) -> int:
    """Start the plain shell with the installed command dispatcher.

    Args:
        args: Parsed arguments with an optional original autonomous data directory.

    Returns:
        The final shell exit status.
    """
    data_dir = getattr(args, "data_dir", None)
    if data_dir is None:
        return run_shell([])

    from .autonomous_operator_cli import autonomous_profile_store

    try:
        root = autonomous_profile_store(data_dir).root
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return run_shell([], data_dir=root)


def main() -> int:
    """Run the standalone shell against the default data directory.

    Returns:
        The final shell exit status.
    """
    return run_shell(sys.argv[1:])


__all__ = [
    "Shell",
    "ShellState",
    "SlashCommand",
    "main",
    "run_shell",
]
