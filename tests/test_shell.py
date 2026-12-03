"""Branch-coverage tests for the interactive shell module."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from simple_ai_trading import shell as shell_mod
from simple_ai_trading.autonomous import (
    STATE_STOPPING,
    AutonomousControl,
)
from simple_ai_trading.positions import (
    OpenPosition,
    PositionsStore,
)
from simple_ai_trading.style import Palette


class _Recorder:
    """Captures every line the shell writes for later assertions."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, text: str) -> None:  # acts as ``writer``
        for piece in str(text).splitlines() or [""]:
            self.lines.append(piece)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _make_shell(
    tmp_path: Path,
    *,
    reader=None,
    cli_runner=None,
    color_enabled: bool = False,
) -> tuple[shell_mod.Shell, _Recorder, Path, Path]:
    control_path = tmp_path / "control.json"
    positions_root = tmp_path / "positions"
    positions_root.mkdir(exist_ok=True)
    recorder = _Recorder()

    def _reader(prompt: str) -> str:
        raise EOFError  # never exercised unless the test overrides

    shell = shell_mod.Shell(
        reader=reader or _reader,
        writer=recorder,
        palette=Palette(),
        color_enabled=color_enabled,
        cli_runner=cli_runner or (lambda argv: 0),
        control_factory=lambda: AutonomousControl(path=control_path),
        positions_factory=lambda: PositionsStore(root=positions_root),
    )
    return shell, recorder, control_path, positions_root


def test_banner_and_prompt_unstyled(tmp_path):
    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path)
    banner = shell.banner()
    assert "simple-ai" in banner
    assert "\x1b[" not in banner  # color disabled
    assert "❯" in shell.prompt_text()


def test_banner_prompt_and_status_ascii_fallback(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    shell.state.unicode_enabled = False
    assert "> binance testnet" in shell.banner()
    assert shell.prompt_text() == "simple-ai > "
    assert shell.dispatch("/status") == 0
    assert any(line.startswith("+") for line in recorder.lines)
    assert not any("â”Œ" in line or "â”‚" in line for line in recorder.lines)


def test_banner_styled(tmp_path):
    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path, color_enabled=True)
    banner = shell.banner()
    assert "\x1b[" in banner  # some ANSI escape
    prompt = shell.prompt_text()
    assert "\x1b[" in prompt


def test_empty_dispatch_no_output(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    assert shell.dispatch("") == 0
    assert shell.dispatch("   ") == 0
    assert recorder.lines == []


def test_help_via_slash_and_bare_and_qmark(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    assert shell.dispatch("/help") == 0
    assert shell.dispatch("help") == 0
    assert shell.dispatch("?") == 0
    assert any("command" in line for line in recorder.lines)
    assert any("/help" in line for line in recorder.lines)


def test_unknown_slash_command(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    assert shell.dispatch("/nope") == 2
    assert any("Unknown command" in line for line in recorder.lines)


def test_command_raises_exception(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)

    def boom(_shell, _args):
        raise RuntimeError("kaboom")

    shell.register(shell_mod.SlashCommand("boom", "explodes", boom))
    assert shell.dispatch("/boom") == 1
    assert any("error: kaboom" in line for line in recorder.lines)


def test_fallthrough_cli_runner(tmp_path):
    calls: list[list[str]] = []

    def runner(argv):
        calls.append(argv)
        return 7

    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path, cli_runner=runner)
    assert shell.dispatch("fetch --foo bar") == 7
    assert calls == [["fetch", "--foo", "bar"]]


def test_fallthrough_cli_systemexit(tmp_path):
    def runner(argv):
        raise SystemExit(5)

    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path, cli_runner=runner)
    assert shell.dispatch("fetch") == 5


def test_fallthrough_cli_systemexit_none(tmp_path):
    def runner(argv):
        raise SystemExit(None)

    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path, cli_runner=runner)
    assert shell.dispatch("fetch") == 0


def test_fallthrough_cli_raises(tmp_path):
    def runner(argv):
        raise RuntimeError("cli boom")

    shell, recorder, _ctrl, _pos = _make_shell(tmp_path, cli_runner=runner)
    assert shell.dispatch("fetch") == 1
    assert any("cli boom" in line for line in recorder.lines)


def test_parse_error_returns_two(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    # an unterminated quote forces shlex to raise ValueError
    assert shell.dispatch('/help "unterminated') == 2
    assert any("parse error" in line for line in recorder.lines)


def test_quit_raises_systemexit(tmp_path):
    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path)
    shell.state.last_exit = 42
    with pytest.raises(SystemExit) as exc:
        shell.dispatch("/quit")
    assert exc.value.code == 42
    with pytest.raises(SystemExit):
        shell.dispatch("/exit")


def test_clear_on_tty_and_off(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path, color_enabled=True)
    assert shell.dispatch("/clear") == 0
    assert any("\x1b[2J" in line for line in recorder.lines)

    shell_off, recorder_off, _c, _p = _make_shell(tmp_path, color_enabled=False)
    assert shell_off.dispatch("/clear") == 0
    assert recorder_off.lines  # just newlines


def test_status_frame_output(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    assert shell.dispatch("/status") == 0
    assert any("shell" in line for line in recorder.lines)
    assert any("cwd" in line for line in recorder.lines)


def test_history_empty_and_populated(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    assert shell.dispatch("/history") == 0
    assert any("empty" in line for line in recorder.lines)

    recorder.lines.clear()
    shell.state.history.extend(["first", "second"])
    assert shell.dispatch("/history") == 0
    assert any("first" in line for line in recorder.lines)
    assert any("second" in line for line in recorder.lines)


def test_palette_output(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    assert shell.dispatch("/palette") == 0
    assert any("primary" in line for line in recorder.lines)


def test_intervals_markets_and_unknown(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    assert shell.dispatch("/intervals") == 0
    assert any("1m" in line for line in recorder.lines)
    recorder.lines.clear()
    assert shell.dispatch("/intervals futures") == 0
    assert any("1M" in line for line in recorder.lines)
    recorder.lines.clear()
    assert shell.dispatch("/intervals nope") == 2
    assert any("unknown market" in line for line in recorder.lines)


def test_objectives_listing(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    assert shell.dispatch("/objectives") == 0
    assert any("conservative" in line for line in recorder.lines)
    assert any("regular" in line for line in recorder.lines)
    assert any("aggressive" in line for line in recorder.lines)


def test_positions_empty_and_populated(tmp_path):
    shell, recorder, _ctrl, positions_root = _make_shell(tmp_path)
    assert shell.dispatch("/positions") == 0
    assert any("no open positions" in line for line in recorder.lines)

    store = PositionsStore(root=positions_root)
    store.record_open(OpenPosition(
        id="abc123", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=0.5, entry_price=100.0, leverage=1.0, opened_at_ms=1, notional=50.0,
    ))
    recorder.lines.clear()
    assert shell.dispatch("/positions") == 0
    assert any("abc123" in line for line in recorder.lines)


def test_stats_renders_even_when_empty(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    assert shell.dispatch("/stats") == 0
    assert any("Realized P&L" in line for line in recorder.lines)


@pytest.mark.parametrize(
    ("command", "filename"),
    [
        ("/positions", "open_positions.json"),
        ("/stats", "ledger.json"),
        ("/close all", "open_positions.json"),
    ],
)
def test_position_reports_surface_an_unreadable_projection(tmp_path, command, filename):
    shell, recorder, _ctrl, positions_root = _make_shell(tmp_path)
    projection = positions_root / filename
    damaged = b'["incomplete ledger row"]'
    projection.write_bytes(damaged)
    assert shell.dispatch(command) == 2
    assert any("The local ledger could not be read" in line for line in recorder.lines)
    assert all("no open positions" not in line for line in recorder.lines)
    assert projection.read_bytes() == damaged


def test_stats_preserves_feedback_when_the_closed_ledger_is_missing(tmp_path):
    shell, recorder, _ctrl, positions_root = _make_shell(tmp_path)
    store = PositionsStore(positions_root)
    original = b'{"closed_trades":'
    store.learning_feedback_path.write_bytes(original)

    assert shell.dispatch("/stats") == 2

    assert any("The local ledger could not be read" in line for line in recorder.lines)
    assert store.learning_feedback_path.read_bytes() == original
    assert not store.ledger_path.exists()


def test_close_usage_and_hit_and_miss_and_all(tmp_path):
    shell, recorder, _ctrl, positions_root = _make_shell(tmp_path)
    assert shell.dispatch("/close") == 2
    assert any("usage" in line for line in recorder.lines)
    assert shell.dispatch("/close all") == 0
    assert any("no open positions" in line for line in recorder.lines)

    store = PositionsStore(root=positions_root)
    store.record_open(OpenPosition(
        id="pos1", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=1.0, entry_price=10.0, leverage=1.0, opened_at_ms=1, notional=10.0,
    ))
    recorder.lines.clear()
    assert shell.dispatch("/close pos1") == 2
    assert any("refusing local-ledger erasure" in line for line in recorder.lines)
    assert store.find_open("pos1") is not None

    recorder.lines.clear()
    assert shell.dispatch("/close ghost") == 1
    assert any("no open position" in line for line in recorder.lines)

    store.record_open(OpenPosition(
        id="pos2", symbol="BTCUSDC", market_type="spot", side="SHORT",
        qty=1.0, entry_price=20.0, leverage=1.0, opened_at_ms=2, notional=20.0,
    ))
    recorder.lines.clear()
    assert shell.dispatch("/close all") == 2
    assert any("refusing local-ledger erasure" in line for line in recorder.lines)
    assert store.find_open("pos1") is not None
    assert store.find_open("pos2") is not None


def test_close_refuses_live_local_ledger_erasure(tmp_path):
    shell, recorder, _ctrl, positions_root = _make_shell(tmp_path)
    store = PositionsStore(root=positions_root)
    store.record_open(OpenPosition(
        id="live1", symbol="BTCUSDC", market_type="spot", side="LONG",
        qty=1.0, entry_price=10.0, leverage=1.0, opened_at_ms=1, notional=10.0,
        dry_run=False, open_client_order_id="sait-o-live1",
    ))

    assert shell.dispatch("/close live1") == 2
    assert any("refusing local-ledger erasure" in line for line in recorder.lines)
    assert store.find_open("live1") is not None

    recorder.lines.clear()
    assert shell.dispatch("/close all") == 2
    assert any("refusing local-ledger erasure" in line for line in recorder.lines)
    assert store.find_open("live1") is not None


def test_auto_all_actions(tmp_path):
    calls = []

    def cli_runner(argv):
        calls.append(argv)
        return 0

    shell, recorder, control_path, _pos = _make_shell(tmp_path, cli_runner=cli_runner)
    assert shell.dispatch("/auto") == 2

    recorder.lines.clear()
    assert shell.dispatch("/auto start") == 2
    assert any("autonomous start --help" in line for line in recorder.lines)
    assert not control_path.exists()

    for action in ("pause", "resume", "stop", "status"):
        assert shell.dispatch(f"/auto {action}") == 0
    assert calls == [
        ["autonomous", action] for action in ("pause", "resume", "stop", "status")
    ]
    assert not control_path.exists()

    recorder.lines.clear()
    assert shell.dispatch("/auto whatever") == 2
    assert any("unknown /auto action" in line for line in recorder.lines)


def test_backtests_empty_and_populated(tmp_path, monkeypatch):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    monkeypatch.setattr(shell_mod, "list_reports", lambda: [])
    assert shell.dispatch("/backtests") == 0
    assert any("no reports" in line for line in recorder.lines)

    # stub list_reports to return a fake listing
    class _Listing:
        def __init__(self):
            self.path = "x.json"
            self.tag = "t"
            self.interval = "1m"
            self.market = "spot"
            self.created_at = "2026-04-01T00:00:00+00:00"

    monkeypatch.setattr(shell_mod, "list_reports", lambda: [_Listing()])
    recorder.lines.clear()
    assert shell.dispatch("/backtests") == 0
    assert any("x.json" in line for line in recorder.lines)


def test_complete_matches_and_past_end(tmp_path):
    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path)
    first = shell.complete("/h", 0)
    assert first is not None
    assert first.startswith("/h")
    assert shell.complete("/h", 999) is None
    # bare prefix without slash also completes
    assert shell.complete("p", 0) is not None
    # no match
    shell._completion_cache = []  # reset from prior call
    assert shell.complete("nopematch", 0) is None
    # negative state
    assert shell.complete("/h", -1) is None


def test_bare_completed_shell_command_dispatches_builtin(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    assert shell.complete("statu", 0) == "status"
    assert shell.dispatch("status") == 0
    assert any("shell" in line for line in recorder.lines)


def test_windows_unquoted_paths_are_preserved(tmp_path, monkeypatch):
    calls: list[list[str]] = []

    def runner(argv):
        calls.append(argv)
        return 0

    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path, cli_runner=runner)
    monkeypatch.setattr(shell_mod.os, "name", "nt", raising=False)
    assert shell.dispatch(r"backtest --input C:\trader\data\history.json") == 0
    assert calls == [["backtest", "--input", r"C:\trader\data\history.json"]]


def test_split_command_line_platform_branches(monkeypatch):
    monkeypatch.setattr(shell_mod.os, "name", "posix", raising=False)
    assert shell_mod._split_command_line("status --json") == ["status", "--json"]

    import ctypes

    monkeypatch.setattr(shell_mod.os, "name", "nt", raising=False)
    with pytest.raises(ValueError, match="No closing quotation"):
        shell_mod._split_command_line(r'backtest --input "C:\data\history.json')

    monkeypatch.delattr(ctypes, "windll", raising=False)
    assert shell_mod._split_command_line(r"backtest --input C:\data\history.json") == [
        "backtest",
        "--input",
        r"C:\data\history.json",
    ]

    freed: list[object] = []

    def command_line_to_argv_success(_line, argc_ref):
        argc_ref._obj.value = 3
        return ["backtest", "--input", r"C:\quoted path\history.json"]

    def local_free_success(argv):
        freed.append(argv)
        return None

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(
            shell32=SimpleNamespace(CommandLineToArgvW=command_line_to_argv_success),
            kernel32=SimpleNamespace(LocalFree=local_free_success),
        ),
        raising=False,
    )
    assert shell_mod._split_command_line(r'backtest --input "C:\quoted path\history.json"') == [
        "backtest",
        "--input",
        r"C:\quoted path\history.json",
    ]
    assert freed == [["backtest", "--input", r"C:\quoted path\history.json"]]

    def command_line_to_argv(_line, _argc):
        return None

    def local_free(_argv):
        return None

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(
            shell32=SimpleNamespace(CommandLineToArgvW=command_line_to_argv),
            kernel32=SimpleNamespace(LocalFree=local_free),
        ),
        raising=False,
    )
    with pytest.raises(ValueError, match="unable to parse"):
        shell_mod._split_command_line("status")


def test_run_eof_returns_last_exit(tmp_path):
    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path)
    shell.state.last_exit = 3
    assert shell.run() == 3


def test_run_dispatch_and_quit(tmp_path):
    inputs = iter(["/help", "/quit"])

    def reader(_prompt):
        return next(inputs)

    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path, reader=reader)
    assert shell.run() == 0


def test_run_keyboard_interrupt_continues(tmp_path):
    state = {"count": 0}

    def reader(_prompt):
        state["count"] += 1
        if state["count"] == 1:
            raise KeyboardInterrupt
        raise EOFError

    shell, recorder, _ctrl, _pos = _make_shell(tmp_path, reader=reader)
    shell.state.last_exit = 9
    assert shell.run() == 9
    assert any("^C" in line for line in recorder.lines)


def test_custom_commands_override(tmp_path):
    cmd = shell_mod.SlashCommand("ping", "returns pong", lambda s, a: (s.println("pong") or 0))
    shell = shell_mod.Shell(
        commands={"ping": cmd},
        reader=lambda _p: (_ for _ in ()).throw(EOFError),
        writer=_Recorder(),
    )
    assert list(shell.commands) == ["ping"]


def test_println_uses_writer(tmp_path):
    shell, recorder, _ctrl, _pos = _make_shell(tmp_path)
    shell.println("hi")
    shell.print("bye")
    assert "hi" in recorder.lines
    assert "bye" in recorder.lines


def test_readline_completion_registers_tab_binding_for_the_session(
    tmp_path, monkeypatch
):
    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path)
    changes: list[object] = []

    class Readline:
        def get_completer(self):
            return None

        def set_completer(self, completer):
            changes.append(completer)

        def parse_and_bind(self, binding):
            changes.append(binding)

    monkeypatch.setattr(shell_mod.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(shell_mod.importlib, "import_module", lambda _name: Readline())
    with shell_mod._readline_completion(shell):
        assert changes == ["tab: complete", shell.complete]
    assert changes == ["tab: complete", shell.complete, None]


def test_readline_completion_skips_missing_or_incomplete_readline(
    tmp_path, monkeypatch
):
    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path)

    def missing(_name):
        raise ImportError("missing")

    monkeypatch.setattr(shell_mod.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(shell_mod.importlib, "import_module", missing)
    with shell_mod._readline_completion(shell):
        assert shell.dispatch("/help") == 0

    monkeypatch.setattr(shell_mod.importlib, "import_module", lambda _name: object())
    with shell_mod._readline_completion(shell):
        assert shell.dispatch("/help") == 0


def test_readline_completion_skips_a_noninteractive_session(tmp_path, monkeypatch):
    shell, _recorder, _ctrl, _pos = _make_shell(tmp_path)

    def unexpected(_name):
        pytest.fail("Noninteractive sessions do not need terminal completion")

    monkeypatch.setattr(shell_mod.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(shell_mod.importlib, "import_module", unexpected)
    with shell_mod._readline_completion(shell):
        assert shell.dispatch("/help") == 0


def test_run_shell_entrypoint_constructs_shell(monkeypatch):
    invoked: dict[str, object] = {}

    class _FakeShell:
        def __init__(self, *_args, **_kwargs):
            invoked["built"] = True

        def run(self):
            invoked["ran"] = True
            return 0

    monkeypatch.setattr(shell_mod, "Shell", _FakeShell)
    assert shell_mod.run_shell([]) == 0
    assert invoked == {"built": True, "ran": True}


def test_main_delegates_to_run_shell(monkeypatch):
    monkeypatch.setattr(shell_mod, "run_shell", lambda argv: 11)
    monkeypatch.setattr(shell_mod.sys, "argv", ["prog", "--foo"])
    assert shell_mod.main() == 11


def test_default_cli_runner_calls_installed_entrypoint(monkeypatch):
    captured: dict[str, object] = {}

    def fake_main(argv):
        captured["argv"] = argv
        return 42

    monkeypatch.setattr("simple_ai_trading.entrypoint.main", fake_main)
    assert shell_mod._default_cli_runner(["status"]) == 42
    assert captured["argv"] == ["status"]


def test_shell_stop_latches_the_selected_enrolled_runtime(
    tmp_path, capsys, enrolled_binance_runtime, monkeypatch
):
    from simple_ai_trading.binance_execution_scope import (
        BINANCE_FUTURES_TESTNET,
        BinanceExecutionScope,
    )

    monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", raising=False)
    store = PositionsStore(tmp_path / "owned profile 100%")
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(store, scope, start=True)
    before = authority.control.snapshot()
    shell = shell_mod.Shell(
        positions_factory=lambda: store,
        control_factory=lambda: AutonomousControl(store.root / "state.json"),
    )

    assert shell.dispatch(f'/auto stop --data-dir "{store.root}"') == 0
    stopped = authority.control.snapshot()
    assert stopped.state == "stop_requested"
    assert stopped.stop_epoch == before.stop_epoch + 1
    assert stopped.lease_id == before.lease_id
    assert shell.dispatch(f'/auto stop --data-dir "{store.root}"') == 0
    assert authority.control.snapshot() == stopped
    assert "Binance Stop latched" in capsys.readouterr().out
    assert not store.open_path.exists()


def test_plain_shell_shares_original_profile_and_fences_conflicting_controls(
    tmp_path, capsys, enrolled_binance_runtime, monkeypatch
):
    from simple_ai_trading.binance_execution_scope import (
        BINANCE_FUTURES_TESTNET,
        BinanceExecutionScope,
    )

    monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", raising=False)
    store = PositionsStore(tmp_path / "owned profile 100%")
    other = PositionsStore(tmp_path / "other profile")
    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(store, scope, start=True)
    outside = enrolled_binance_runtime(other, scope, start=True)
    outside_before = outside.control.snapshot()
    recorded = _Recorder()
    shell = shell_mod.Shell(data_dir=store.root, writer=recorded)

    assert shell.dispatch("/status") == 0
    assert f"Autonomous data directory {store.root}" in recorded.text
    assert shell.positions_factory().root == store.root
    assert shell.control_factory().path == store.root / "state.json"
    monkeypatch.setenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", str(other.root))
    assert shell.dispatch("/auto stop") == 2
    assert "differs from the native profile" in capsys.readouterr().err
    monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR")
    assert shell.dispatch(f'/auto stop --data-dir "{other.root}"') == 2
    assert "differs from" in capsys.readouterr().err
    assert authority.control.snapshot().state == "running"
    assert outside.control.snapshot() == outside_before

    assert shell.dispatch("/auto pause") == 0
    assert authority.control.snapshot().paused
    assert shell.dispatch("/auto resume") == 0
    assert not authority.control.snapshot().paused
    assert shell.dispatch("/auto stop") == 0
    assert authority.control.snapshot().state == "stop_requested"
    assert outside.control.snapshot() == outside_before
    assert not (other.root / "state.json").exists()


def test_installed_shell_uses_explicit_and_native_profile_selection(
    tmp_path, monkeypatch, capsys
):
    from simple_ai_trading.entrypoint import main

    original = tmp_path / "original profile 100%"
    other = tmp_path / "other profile"
    AutonomousControl(original / "state.json").write("STOPPED")
    calls = []

    def run_shell(arguments, *, data_dir):
        calls.append((arguments, data_dir))
        return 0

    monkeypatch.setattr(shell_mod, "run_shell", run_shell)
    monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", raising=False)
    assert main(["shell", "--data-dir", str(other)]) == 2
    assert "No autonomous state" in capsys.readouterr().err
    assert not other.exists()
    assert main(["shell", "--data-dir", str(original)]) == 0
    monkeypatch.setenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", str(original))
    assert main(["shell"]) == 0
    assert main(["shell", "--data-dir", str(other)]) == 2
    assert "differs from" in capsys.readouterr().err
    assert calls == [([], original), ([], original)]


def test_plain_shell_control_parser_errors_leave_the_session_open(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", raising=False)
    actions = iter(["/auto stop --unknown-control-flag", "/status", "/quit"])
    recorded = _Recorder()
    shell = shell_mod.Shell(reader=lambda _: next(actions), writer=recorded)

    assert shell.run() == 0
    assert "unrecognized arguments" in capsys.readouterr().err
    assert "last_exit   : 2" in recorded.text
    assert not PositionsStore().root.exists()


def test_default_shell_reports_durable_status_without_a_local_marker(
    tmp_path, monkeypatch, capsys, enrolled_binance_runtime
):
    from simple_ai_trading.binance_execution_scope import (
        BINANCE_FUTURES_TESTNET,
        BinanceExecutionScope,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", raising=False)
    shell = shell_mod.Shell(writer=_Recorder())
    store = PositionsStore()
    assert shell.dispatch("/auto status") == 0
    assert "state=UNAVAILABLE" in capsys.readouterr().out
    assert not store.root.exists()

    scope = BinanceExecutionScope(BINANCE_FUTURES_TESTNET, "futures", "a" * 64)
    authority = enrolled_binance_runtime(store, scope, start=True)
    running = authority.control.snapshot()
    assert shell.dispatch("/auto status") == 0
    status = capsys.readouterr().out
    assert "state=UNAVAILABLE" in status
    assert "Binance runtime state=running" in status
    assert str(store.root.absolute()) in status
    assert authority.control.snapshot() == running
    assert not (store.root / "state.json").exists()

    authority.control.ledger_path.unlink()
    assert shell.dispatch("/auto status") == 2
    assert "Binance runtime status unavailable" in capsys.readouterr().err
    assert not authority.control.ledger_path.exists()
    assert not (store.root / "state.json").exists()


def test_shell_start_preserves_pending_paper_stop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = PositionsStore()
    marker = AutonomousControl(store.root / "state.json")
    marker.write(STATE_STOPPING, note="awaiting reconciliation", execution="paper")
    before = marker.path.read_bytes()
    recorded = _Recorder()
    shell = shell_mod.Shell(data_dir=store.root, writer=recorded)

    assert shell.dispatch("/auto start --objective conservative") == 2
    assert "autonomous start --help" in recorded.text
    assert marker.path.read_bytes() == before


def test_readline_releases_shell_completion_after_failed_session(monkeypatch):
    import gc
    import weakref

    def previous_completer(_text, _index):
        return None

    class Readline:
        completer = staticmethod(previous_completer)

        def get_completer(self):
            return self.completer

        def set_completer(self, action):
            self.completer = action

        def parse_and_bind(self, _binding):
            pytest.fail("An existing completion setup should keep its binding")

    readline = Readline()
    sessions = []

    def fail_session(self):
        sessions.append(weakref.ref(self))
        assert readline.get_completer() == self.complete
        raise RuntimeError("synthetic terminal failure")

    monkeypatch.setattr(shell_mod.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(shell_mod.importlib, "import_module", lambda _name: readline)
    monkeypatch.setattr(shell_mod.Shell, "run", fail_session)
    with pytest.raises(RuntimeError, match="synthetic terminal failure"):
        shell_mod.run_shell()
    gc.collect()
    assert readline.get_completer() is previous_completer
    assert len(sessions) == 1 and sessions[0]() is None


def test_windows_shell_admits_a_quoted_path_with_an_escaped_trailing_slash(monkeypatch):
    import ctypes

    monkeypatch.setattr(shell_mod.os, "name", "nt")
    args = ["/auto", "stop", "--data-dir", "profiles\\paper data\\"]
    freed = []

    def parse(values, argc):
        assert values == r'/auto stop --data-dir "profiles\paper data\\"'
        argc._obj.value = len(args)
        return args

    def free(buffer):
        freed.append(buffer)

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(
            shell32=SimpleNamespace(CommandLineToArgvW=parse),
            kernel32=SimpleNamespace(LocalFree=free),
        ),
        raising=False,
    )
    assert (
        shell_mod._split_command_line(r'/auto stop --data-dir "profiles\paper data\\"')
        == args
    )
    assert freed == [args]
    with pytest.raises(ValueError, match="No closing quotation"):
        shell_mod._split_command_line(r'/auto stop --data-dir "profiles\paper data\"')


@pytest.mark.skipif(
    shell_mod.os.name != "nt", reason="requires the Win32 argument parser"
)
def test_native_windows_shell_decodes_a_quoted_path_with_trailing_backslashes():
    assert shell_mod._split_command_line(
        r'/auto stop --data-dir "profiles\paper data\\"'
    ) == [
        "/auto",
        "stop",
        "--data-dir",
        "profiles\\paper data\\",
    ]
