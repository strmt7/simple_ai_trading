"""ANSI styling helpers for the interactive shell and rich CLI output.

The module is stdlib-only and degrades gracefully when stdout is not a TTY
(continuous integration, `tee`, piped output). A single environment variable,
``NO_COLOR``, forces plain text rendering in line with the NO_COLOR convention.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from typing import Iterable
import unicodedata

RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
ITALIC = "\x1b[3m"
UNDERLINE = "\x1b[4m"

_COLORS: dict[str, str] = {
    "black": "\x1b[30m",
    "red": "\x1b[31m",
    "green": "\x1b[32m",
    "yellow": "\x1b[33m",
    "blue": "\x1b[34m",
    "magenta": "\x1b[35m",
    "cyan": "\x1b[36m",
    "white": "\x1b[37m",
    "bright_black": "\x1b[90m",
    "bright_red": "\x1b[91m",
    "bright_green": "\x1b[92m",
    "bright_yellow": "\x1b[93m",
    "bright_blue": "\x1b[94m",
    "bright_magenta": "\x1b[95m",
    "bright_cyan": "\x1b[96m",
    "bright_white": "\x1b[97m",
}


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004


def _enable_windows_virtual_terminal(stream) -> bool:
    """Enable ANSI escape handling for classic Windows consoles when possible."""

    fileno = getattr(stream, "fileno", None)
    if fileno is None:
        return False
    try:
        fd = int(fileno())
    except (OSError, TypeError, ValueError, OverflowError):
        return False
    try:
        import ctypes
        import msvcrt
    except ImportError:
        return False
    try:
        handle = msvcrt.get_osfhandle(fd)
    except (OSError, ValueError, OverflowError):
        return False
    mode = ctypes.c_ulong()
    kernel32 = ctypes.windll.kernel32
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    updated = mode.value | _ENABLE_VIRTUAL_TERMINAL_PROCESSING
    if updated == mode.value:
        return True
    return bool(kernel32.SetConsoleMode(handle, updated))


def supports_unicode(stream=None, sample: str = "▸❯┌─┐│└┘├┤") -> bool:
    """Check whether the stream can encode the shell's display glyphs.

    Args:
        stream: Output stream, or standard output when omitted.
        sample: Glyphs required by the selected display.

    Returns:
        True when the encoding supports the sample or no encoding is exposed.
    """

    target = stream if stream is not None else sys.stdout
    encoding = getattr(target, "encoding", None)
    if not encoding:
        return True
    try:
        sample.encode(str(encoding))
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def supports_ansi_terminal(stream=None) -> bool:
    """Check whether a stream supports the ANSI/VT terminal UI.

    Args:
        stream: Candidate terminal stream, or standard output when omitted.

    Returns:
        True when the stream is an eligible terminal and VT mode is available.
    """

    target = stream if stream is not None else sys.stdout
    isatty = getattr(target, "isatty", None)
    if isatty is None:
        return False
    try:
        if not bool(isatty()):
            return False
    except (ValueError, OSError, TypeError):
        return False
    if os.name == "nt":
        return _enable_windows_virtual_terminal(target)
    if os.environ.get("TERM", "").strip().lower() == "dumb":
        return False
    return True


def supports_color(stream=None) -> bool:
    """Check whether ANSI color styling is enabled for the stream.

    Args:
        stream: Candidate output stream, or standard output when omitted.

    Returns:
        False for any nonempty NO_COLOR setting; otherwise FORCE_COLOR takes
        precedence over automatic terminal support.
    """
    if os.environ.get("NO_COLOR", ""):
        return False
    if os.environ.get("FORCE_COLOR", "").strip():
        return True
    return supports_ansi_terminal(stream)


@dataclass(frozen=True)
class Palette:
    """Colors used throughout the shell."""

    primary: str = "cyan"
    accent: str = "bright_cyan"
    ok: str = "green"
    warn: str = "yellow"
    bad: str = "red"
    muted: str = "bright_black"
    heading: str = "bright_white"


def color(text: str, name: str, *, enabled: bool = True) -> str:
    """Wrap ``text`` with the ANSI color named ``name``.

    Unknown color names are returned without styling.  When ``enabled`` is
    False the original text is returned untouched, which keeps logs safe for
    non-TTY consumers.

    Args:
        text: Content to style.
        name: Palette color name.
        enabled: Whether styling is permitted.

    Returns:
        Styled content, or the original string when disabled or unknown.
    """

    if not enabled:
        return text
    code = _COLORS.get(name)
    if code is None:
        return text
    return f"{code}{text}{RESET}"


def bold(text: str, *, enabled: bool = True) -> str:
    """Apply ANSI bold styling.

    Args:
        text: Content to style.
        enabled: Whether styling is permitted.

    Returns:
        Styled content or the unchanged input.
    """
    if not enabled:
        return text
    return f"{BOLD}{text}{RESET}"


def dim(text: str, *, enabled: bool = True) -> str:
    """Apply ANSI dim styling.

    Args:
        text: Content to style.
        enabled: Whether styling is permitted.

    Returns:
        Styled content or the unchanged input.
    """
    if not enabled:
        return text
    return f"{DIM}{text}{RESET}"


def strip_ansi(text: str) -> str:
    """Remove ANSI Select Graphic Rendition (SGR) styling.

    Args:
        text: Content that may contain color or text attribute sequences.

    Returns:
        Content without the matching SGR sequences.
    """
    return _ANSI_RE.sub("", text)


def _cell_width(char: str) -> int:
    if unicodedata.category(char) in {"Mn", "Me", "Cf"}:
        return 0
    return 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1


def visible_len(text: str) -> int:
    """Estimate terminal cell width after removing SGR styling.

    Wide and fullwidth code points occupy two cells, combining marks and
    format characters zero, and other characters one. This estimate does
    not attempt terminal-specific emoji or grapheme shaping.

    Args:
        text: Content with optional SGR styling.

    Returns:
        Estimated terminal cells occupied by the content.
    """
    plain = strip_ansi(text)
    return len(plain) if plain.isascii() else sum(map(_cell_width, plain))


def hrule(width: int, char: str = "─") -> str:
    """Render a horizontal rule within the estimated cell width.

    Args:
        width: Requested cells; nonpositive values produce an empty string.
        char: First character used for the rule; empty or zero-width uses
            the default line glyph.

    Returns:
        Repeated glyph with padding if a wide character leaves one cell.
    """
    if width <= 0:
        return ""
    single = char[0] if char else "─"
    cells = _cell_width(single)
    if cells == 0:
        single, cells = "─", 1
    repetitions, remainder = divmod(width, cells)
    return single * repetitions + " " * remainder


def pad_visible(text: str, width: int) -> str:
    """Right-pad a string without truncating or altering its content.

    Args:
        text: Content with optional SGR styling.
        width: Minimum estimated terminal cell width.

    Returns:
        Original content followed by necessary spaces.
    """
    return text + " " * max(0, width - visible_len(text))


def _cell_prefix(text: str, budget: int) -> tuple[str, int]:
    if text.isascii():
        prefix = text[:budget]
        return prefix, len(prefix)
    used = 0
    for index, char in enumerate(text):
        cells = _cell_width(char)
        if used + cells > budget:
            return text[:index], used
        used += cells
    return text, used


def _fit_row(text: str, width: int, enabled: bool) -> str:
    """Fit a row without splitting SGR sequences or styling plain output."""
    if not enabled:
        prefix, used = _cell_prefix(strip_ansi(text), width)
        return prefix + " " * (width - used)
    if "\x1b[" not in text:
        prefix, used = _cell_prefix(text, width)
        return prefix + " " * (width - used)

    parts: list[str] = []
    start = used = 0
    styled = False
    for match in _ANSI_RE.finditer(text):
        chunk = text[start : match.start()]
        prefix, cells = _cell_prefix(chunk, width - used)
        parts.append(prefix)
        used += cells
        if len(prefix) != len(chunk):
            break
        code = match.group()
        parts.append(code)
        styled = code not in {RESET, "\x1b[m"}
        start = match.end()
    else:
        prefix, cells = _cell_prefix(text[start:], width - used)
        parts.append(prefix)
        used += cells
    if styled:
        parts.append(RESET)
    parts.append(" " * (width - used))
    return "".join(parts)


def frame(
    title: str,
    lines: Iterable[str],
    *,
    width: int = 72,
    enabled: bool = True,
    palette: Palette | None = None,
    unicode_enabled: bool = True,
) -> list[str]:
    """Render a single-line-border box with fitted header and content.

    Args:
        title: Header content.
        lines: Iterable of body rows.
        width: Total cell estimate including two border cells, minimum ten.
        enabled: Whether SGR styling is permitted in the result.
        palette: Optional heading colors.
        unicode_enabled: Use box-drawing characters instead of ASCII borders.

    Returns:
        Header, border and content rows in display order.
    """
    palette = palette or Palette()
    width = max(10, int(width))
    inner = width - 2
    padded_header = _fit_row(f" {title} ", inner, enabled)
    styled_header = bold(
        color(padded_header, palette.heading, enabled=enabled), enabled=enabled
    )
    border = (
        ("┌", "─", "┐", "│", "├", "┤", "└", "┘")
        if unicode_enabled
        else ("+", "-", "+", "|", "+", "+", "+", "+")
    )
    horizontal = border[1] * inner
    rows = [
        border[0] + horizontal + border[2],
        f"{border[3]}{styled_header}{border[3]}",
        border[4] + horizontal + border[5],
    ]
    rows.extend(
        f"{border[3]}{_fit_row(str(raw), inner, enabled)}{border[3]}" for raw in lines
    )
    rows.append(border[6] + horizontal + border[7])
    return rows


def ok(text: str, *, enabled: bool = True, palette: Palette | None = None) -> str:
    """Apply the palette's success color.

    Args:
        text: Content to style.
        enabled: Whether styling is permitted.
        palette: Optional replacement color palette.

    Returns:
        Styled content or the unchanged input.
    """
    palette = palette or Palette()
    return color(text, palette.ok, enabled=enabled)


def warn(text: str, *, enabled: bool = True, palette: Palette | None = None) -> str:
    """Apply the palette's warning color.

    Args:
        text: Content to style.
        enabled: Whether styling is permitted.
        palette: Optional replacement color palette.

    Returns:
        Styled content or the unchanged input.
    """
    palette = palette or Palette()
    return color(text, palette.warn, enabled=enabled)


def bad(text: str, *, enabled: bool = True, palette: Palette | None = None) -> str:
    """Apply the palette's error color.

    Args:
        text: Content to style.
        enabled: Whether styling is permitted.
        palette: Optional replacement color palette.

    Returns:
        Styled content or the unchanged input.
    """
    palette = palette or Palette()
    return color(text, palette.bad, enabled=enabled)


def muted(text: str, *, enabled: bool = True, palette: Palette | None = None) -> str:
    """Apply the palette's secondary color.

    Args:
        text: Content to style.
        enabled: Whether styling is permitted.
        palette: Optional replacement color palette.

    Returns:
        Styled content or the unchanged input.
    """
    palette = palette or Palette()
    return color(text, palette.muted, enabled=enabled)
