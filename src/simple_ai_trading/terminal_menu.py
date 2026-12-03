"""Terminal capability admission for the interactive operator console."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import sys
from typing import TextIO

from .style import supports_ansi_terminal


def check_menu_terminal(*, ansi_probe: Callable[[TextIO], bool]) -> bool:
    """Verify terminal and ANSI support before loading menu handlers.

    Args:
        ansi_probe: Capability check for the current output stream.

    Returns:
        True for an interactive ANSI terminal. Otherwise prints the required
        terminal or fallback to stderr and returns False.
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("Interactive console requires a real terminal (TTY).", file=sys.stderr)
        return False
    if not ansi_probe(sys.stdout):
        print(
            "Interactive console needs ANSI/virtual-terminal support. "
            "Use Windows Terminal, or run `simple-ai-trading shell` for the plain fallback.",
            file=sys.stderr,
        )
        return False
    return True


def command_menu(_: argparse.Namespace) -> int:
    """Launch the menu from the installed entry point after terminal checks.

    Args:
        _: Standard argparse namespace. The menu takes no command options.

    Returns:
        Console exit status or two if the selected terminal cannot run it.
    """
    if not check_menu_terminal(ansi_probe=supports_ansi_terminal):
        return 2

    from .cli import _launch_interactive_menu

    return _launch_interactive_menu()
