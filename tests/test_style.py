from __future__ import annotations

import types


from simple_ai_trading import style


class _FakeStream:
    def __init__(self, tty: bool = True, raise_exc: Exception | None = None):
        self._tty = tty
        self._raise = raise_exc

    def isatty(self) -> bool:
        if self._raise is not None:
            raise self._raise
        return self._tty


class _StreamNoIsatty:
    pass


class _EncodingStream:
    def __init__(self, encoding: str | None):
        self.encoding = encoding


def test_supports_color_no_color_env(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("TERM", raising=False)
    monkeypatch.setattr(style.os, "name", "posix")
    assert style.supports_color(_FakeStream(tty=True)) is False
    assert style.supports_ansi_terminal(_FakeStream(tty=True)) is True


def test_supports_color_force_color_env(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert style.supports_color(_FakeStream(tty=False)) is True


def test_supports_color_tty_true(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("TERM", raising=False)
    monkeypatch.setattr(style.os, "name", "posix")
    assert style.supports_color(_FakeStream(tty=True)) is True


def test_supports_ansi_rejects_posix_dumb_terminal(monkeypatch):
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setattr(style.os, "name", "posix")
    assert style.supports_ansi_terminal(_FakeStream(tty=True)) is False


def test_supports_color_tty_false(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert style.supports_color(_FakeStream(tty=False)) is False


def test_supports_color_isatty_value_error(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert style.supports_color(_FakeStream(raise_exc=ValueError("closed"))) is False


def test_supports_color_isatty_os_error(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert style.supports_color(_FakeStream(raise_exc=OSError("bad fd"))) is False


def test_supports_color_stream_without_isatty(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert style.supports_color(_StreamNoIsatty()) is False


def test_supports_color_default_uses_sys_stdout(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    # Default stream path. Behavior depends on the environment; just make sure
    # it returns a bool and does not crash.
    result = style.supports_color()
    assert isinstance(result, bool)


def test_supports_unicode_stream_encodings():
    assert style.supports_unicode(_EncodingStream(None)) is True
    assert style.supports_unicode(_EncodingStream("utf-8")) is True
    assert style.supports_unicode(_EncodingStream("cp1252")) is False
    assert style.supports_unicode(_EncodingStream("not-a-codec")) is False


def test_supports_color_windows_virtual_terminal(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setattr(style.os, "name", "nt")
    monkeypatch.setattr(style, "_enable_windows_virtual_terminal", lambda _stream: True)
    assert style.supports_color(_FakeStream(tty=True)) is True
    monkeypatch.setattr(
        style, "_enable_windows_virtual_terminal", lambda _stream: False
    )
    assert style.supports_color(_FakeStream(tty=True)) is False


def test_enable_windows_virtual_terminal_edges(monkeypatch):
    assert style._enable_windows_virtual_terminal(_StreamNoIsatty()) is False

    class BadFileno:
        def fileno(self):
            raise OSError("closed")

    assert style._enable_windows_virtual_terminal(BadFileno()) is False

    class GoodStream:
        def fileno(self):
            return 1

    real_import = __import__

    def blocked_import(name, *args, **kwargs):
        if name == "msvcrt":
            raise ImportError("missing msvcrt")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", blocked_import)
    assert style._enable_windows_virtual_terminal(GoodStream()) is False
    monkeypatch.undo()

    monkeypatch.setattr("builtins.__import__", real_import)

    class CULong:
        def __init__(self, value=0):
            self.value = value

    class Kernel32:
        def __init__(
            self, *, get_ok: bool = True, set_ok: bool = True, initial_mode: int = 0
        ):
            self.get_ok = get_ok
            self.set_ok = set_ok
            self.initial_mode = initial_mode
            self.updated = None

        def GetConsoleMode(self, _handle, mode):
            if not self.get_ok:
                return 0
            mode.value = self.initial_mode
            return 1

        def SetConsoleMode(self, _handle, mode):
            self.updated = mode
            return 1 if self.set_ok else 0

    def install_fake_modules(kernel32):
        monkeypatch.setitem(
            style.sys.modules,
            "ctypes",
            types.SimpleNamespace(
                c_ulong=CULong,
                byref=lambda value: value,
                windll=types.SimpleNamespace(kernel32=kernel32),
            ),
        )
        monkeypatch.setitem(
            style.sys.modules,
            "msvcrt",
            types.SimpleNamespace(get_osfhandle=lambda fd: fd + 100),
        )

    kernel32 = Kernel32(get_ok=False)
    install_fake_modules(kernel32)
    assert style._enable_windows_virtual_terminal(GoodStream()) is False

    kernel32 = Kernel32(get_ok=True, set_ok=False, initial_mode=0)
    install_fake_modules(kernel32)
    assert style._enable_windows_virtual_terminal(GoodStream()) is False
    assert kernel32.updated == style._ENABLE_VIRTUAL_TERMINAL_PROCESSING

    kernel32 = Kernel32(get_ok=True, set_ok=True, initial_mode=0)
    install_fake_modules(kernel32)
    assert style._enable_windows_virtual_terminal(GoodStream()) is True
    assert kernel32.updated == style._ENABLE_VIRTUAL_TERMINAL_PROCESSING

    kernel32 = Kernel32(
        get_ok=True,
        initial_mode=style._ENABLE_VIRTUAL_TERMINAL_PROCESSING,
    )
    install_fake_modules(kernel32)
    assert style._enable_windows_virtual_terminal(GoodStream()) is True
    assert kernel32.updated is None


def test_color_disabled_returns_text():
    assert style.color("hi", "red", enabled=False) == "hi"


def test_color_unknown_name_returns_text():
    assert style.color("hi", "not-a-color", enabled=True) == "hi"


def test_color_known_name_wraps_escape():
    out = style.color("hi", "red", enabled=True)
    assert out.startswith("\x1b[31m")
    assert out.endswith(style.RESET)
    assert "hi" in out


def test_bold_enabled_and_disabled():
    assert style.bold("x", enabled=False) == "x"
    out = style.bold("x", enabled=True)
    assert out.startswith(style.BOLD)
    assert out.endswith(style.RESET)


def test_dim_enabled_and_disabled():
    assert style.dim("x", enabled=False) == "x"
    out = style.dim("x", enabled=True)
    assert out.startswith(style.DIM)
    assert out.endswith(style.RESET)


def test_strip_ansi_with_and_without_escapes():
    assert style.strip_ansi("plain") == "plain"
    assert style.strip_ansi("\x1b[31mhi\x1b[0m") == "hi"


def test_visible_len_counts_only_printable():
    assert style.visible_len("hello") == 5
    assert style.visible_len("\x1b[31mhi\x1b[0m") == 2


def test_hrule_zero_width_empty():
    assert style.hrule(0) == ""
    assert style.hrule(-3) == ""


def test_hrule_positive_width_default_char():
    assert style.hrule(5) == "─" * 5


def test_hrule_empty_char_fallback():
    assert style.hrule(4, char="") == "─" * 4


def test_hrule_custom_char_uses_first_character():
    assert style.hrule(3, char="=*") == "==="


def test_pad_visible_padding_short_text():
    padded = style.pad_visible("hi", 5)
    assert padded == "hi   "


def test_pad_visible_text_longer_than_width_returns_as_is():
    text = "hello"
    # width less than the visible length: text returned unchanged
    assert style.pad_visible(text, 3) == text


def test_frame_disabled_palette_and_empty_lines():
    rows = style.frame("Title", [], width=20, enabled=False)
    assert rows[0].startswith("┌")
    assert rows[0].endswith("┐")
    assert rows[-1].startswith("└")
    assert rows[-1].endswith("┘")
    # header row
    assert "Title" in style.strip_ansi(rows[1])
    # divider row exists
    assert rows[2].startswith("├")
    # only top, header, divider, bottom = 4 rows (no content)
    assert len(rows) == 4


def test_frame_ascii_border_fallback():
    rows = style.frame(
        "Title", ["body"], width=20, enabled=False, unicode_enabled=False
    )
    assert rows[0] == "+" + "-" * 18 + "+"
    assert rows[1].startswith("|")
    assert rows[2] == "+" + "-" * 18 + "+"
    assert rows[-1] == "+" + "-" * 18 + "+"


def test_frame_narrow_width_truncates_long_text_with_ansi():
    # inject a chunk with embedded ANSI to exercise the split/truncate branch.
    long_text = "\x1b[31m" + "A" * 100 + "\x1b[0m"
    rows = style.frame("Hdr", [long_text], width=12, enabled=True)
    # every rendered row's visible length must be <= width
    for row in rows:
        assert style.visible_len(row) <= 12


def test_frame_truncation_loops_through_multiple_chunks_without_break():
    # Multiple small text chunks separated by ANSI: the first chunk does NOT
    # trigger the ``running >= inner`` break, so the loop body iterates back
    # to the top of the for -- exercising the 174->163 branch.
    long_text = "\x1b[31m" + "A" + "\x1b[0m" + "B" * 200
    rows = style.frame("hdr", [long_text], width=12, enabled=True)
    for row in rows:
        assert style.visible_len(row) <= 12


def test_frame_plain_rows_do_not_emit_sgr_even_when_truncated():
    rows = style.frame(
        style.color("title 123456789", "red"),
        [style.color("body " * 20, "green"), "plain " * 20],
        width=12,
        enabled=False,
    )
    assert all("\x1b" not in row for row in rows)
    assert all(style.visible_len(row) == 12 for row in rows)
    assert rows[1] == "│ title 123│"
    assert rows[3] == "│body body │"


def test_frame_enabled_but_unstyled_truncation_needs_no_reset():
    rows = style.frame("h", ["X" * 100], width=10)
    assert rows[3] == "│XXXXXXXX│"


def test_frame_truncates_styled_title_and_body_without_partial_sgr():
    title = "\x1b[31m" + "A" * 100
    body = "\x1b[32mA\x1b[0m" + "\x1b[34m" + "B" * 100
    rows = style.frame(title, [body], width=10)
    assert style.strip_ansi(rows[1]) == "│ AAAAAAA│"
    assert style.strip_ansi(rows[3]) == "│ABBBBBBB│"
    assert rows[3].endswith(style.RESET + "│")
    assert all(style.visible_len(row) == 10 for row in rows)


def test_frame_resets_unclosed_style_before_padding_and_border():
    rows = style.frame("h", ["\x1b[31mred"], width=10)
    assert rows[3] == "│\x1b[31mred" + style.RESET + "     │"


def test_frame_keeps_wide_and_combining_text_within_estimated_cells():
    rows = style.frame("測試標題", ["AB界界界界", "e\u0301" * 10], width=10)
    assert style.strip_ansi(rows[1]) == "│ 測試標 │"
    assert rows[3] == "│AB界界界│"
    assert rows[4] == "│" + "e\u0301" * 8 + "│"
    assert all(style.visible_len(row) == 10 for row in rows)


def test_frame_pads_when_a_wide_character_cannot_fit():
    rows = style.frame("t", ["abcdefg界", "界e\u0301"], width=10, enabled=False)
    assert rows[3] == "│abcdefg │"
    assert rows[4] == "│界e\u0301     │"


def test_visible_width_estimates_wide_combining_and_format_characters():
    assert style.visible_len("Γειά") == 4
    assert style.visible_len("界a\u0301") == 3
    assert style.visible_len("A\u200dB") == 2
    assert style.visible_len(style.color("界", "red")) == 2
    assert style.pad_visible("界", 3) == "界 "
    assert style.hrule(5, "界") == "界界 "
    assert style.hrule(3, "\u0301") == "───"


def test_no_color_any_nonempty_value_has_priority(monkeypatch):
    monkeypatch.setenv("NO_COLOR", " ")
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert not style.supports_color(_FakeStream())


def test_terminal_probe_invalid_isatty_and_windows_handle(monkeypatch):
    monkeypatch.setattr(style.os, "name", "posix")
    assert not style.supports_ansi_terminal(types.SimpleNamespace(isatty=1))

    class Stream:
        def fileno(self):
            return 1

    def invalid_handle(_fd):
        raise OSError("invalid descriptor")

    monkeypatch.setitem(
        style.sys.modules,
        "msvcrt",
        types.SimpleNamespace(get_osfhandle=invalid_handle),
    )
    assert not style._enable_windows_virtual_terminal(Stream())


def test_frame_custom_palette_enabled_contains_color_escape():
    palette = style.Palette(heading="red")
    rows = style.frame("Hi", ["body"], width=20, enabled=True, palette=palette)
    # the heading row should carry an ANSI escape when enabled is True
    assert "\x1b[" in rows[1]


def test_frame_title_longer_than_inner_is_truncated():
    # width 10 -> inner 8 -> header_text " verylong " has visible_len 10 > 8
    rows = style.frame("verylongtitle", [], width=10, enabled=False)
    # header row width still matches inner
    header = rows[1]
    # strip border chars and styling
    visible = style.strip_ansi(header)
    assert visible.startswith("│") and visible.endswith("│")
    inner = visible[1:-1]
    assert len(inner) == 10 - 2


def test_frame_short_line_no_truncation_padding_path():
    rows = style.frame("t", ["short"], width=20, enabled=False)
    # the content row width should match width
    content = rows[3]
    assert style.visible_len(content) == 20


def test_ok_warn_bad_muted_helpers_disabled():
    assert style.ok("ok", enabled=False) == "ok"
    assert style.warn("warn", enabled=False) == "warn"
    assert style.bad("bad", enabled=False) == "bad"
    assert style.muted("m", enabled=False) == "m"


def test_ok_warn_bad_muted_helpers_enabled_with_default_palette():
    assert style.ok("ok", enabled=True).startswith("\x1b[")
    assert style.warn("warn", enabled=True).startswith("\x1b[")
    assert style.bad("bad", enabled=True).startswith("\x1b[")
    assert style.muted("m", enabled=True).startswith("\x1b[")


def test_ok_with_custom_palette():
    palette = style.Palette(ok="blue")
    assert "\x1b[34m" in style.ok("ok", enabled=True, palette=palette)
