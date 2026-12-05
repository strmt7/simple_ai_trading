from __future__ import annotations

import argparse
import builtins
import json
import sqlite3
from contextlib import closing
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from simple_ai_trading import cli
from simple_ai_trading.api import Candle
from simple_ai_trading.config import save_runtime, save_strategy
from simple_ai_trading.external_signals import ExternalSignalComponent, ExternalSignalReport
from simple_ai_trading.features import ModelRow
from simple_ai_trading.market_store import MarketDataStore
from simple_ai_trading.data_downloader import MarketDataSyncResult
from simple_ai_trading.types import RuntimeConfig, StrategyConfig


NOW_MS = 1_700_000_000_000


@pytest.fixture(autouse=True)
def _isolate_repo_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _candle(index: int, close: float = 100.0) -> Candle:
    open_time = index * 60_000
    return Candle(open_time, close, close + 1, close - 1, close, 1.0, open_time + 59_000)


def _sync_args(**overrides):
    defaults = {
        "db": "data/market_data.sqlite",
        "symbol": None,
        "interval": None,
        "market": None,
        "rows": 5,
        "full_history": False,
        "batch_size": 5,
        "include_futures_metrics": True,
        "loop": False,
        "iterations": 1,
        "sleep": 0,
        "background": False,
        "pid_file": "data/sync.pid",
        "log_file": "data/sync.log",
        "json": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _report(status: str = "ok", *, adjustment: float = 0.0, fresh: int = 2, risk: float = 1.0) -> ExternalSignalReport:
    return ExternalSignalReport(
        status=status,
        score_adjustment=adjustment,
        raw_score=adjustment,
        risk_multiplier=risk,
        provider_count=2,
        fresh_count=fresh,
        stale_count=0,
        known_at_ms=123,
        cache_path="cache.json",
        warnings=[],
        components=[
            ExternalSignalComponent("x", "ok", adjustment, 1.0, adjustment, "detail", 123),
            ExternalSignalComponent("y", "ok", 0.0, 1.0, 0.0, "detail", 123),
        ],
    )


def test_command_data_sync_foreground_json_loop_and_failure(tmp_path, monkeypatch, capsys) -> None:
    save_runtime(RuntimeConfig(market_type="spot"))
    builds: list[str] = []

    def fake_build(runtime):
        builds.append(runtime.market_type)
        return object()

    calls: list[object] = []

    def fake_sync(client, config, *, futures_client=None):
        calls.append((client, config, futures_client))
        return MarketDataSyncResult("ok", str(tmp_path / "m.sqlite"), "BTCUSDC", "15m", "spot", 1, 2, 60_000, 2, [], {})

    monkeypatch.setattr(cli, "_build_client", fake_build)
    monkeypatch.setattr(cli, "sync_market_data", fake_sync)
    assert cli.command_data_sync(_sync_args(db=str(tmp_path / "m.sqlite"), loop=True, iterations=2, json=True)) == 0
    out = capsys.readouterr().out
    assert out.count('"status": "ok"') == 2
    assert builds == ["spot", "futures"]
    assert len(calls) == 2

    def fail_sync(*_args, **_kwargs):
        raise ValueError("bad interval")

    monkeypatch.setattr(cli, "sync_market_data", fail_sync)
    assert cli.command_data_sync(_sync_args(db=str(tmp_path / "m.sqlite"))) == 2
    assert "Market data sync failed" in capsys.readouterr().err

    monkeypatch.setattr(
        cli,
        "sync_market_data",
        lambda *_args, **_kwargs: MarketDataSyncResult(
            "fail", str(tmp_path / "m.sqlite"), "BTCUSDC", "15m", "futures", 0, 0, None, 0, ["empty"], {}
        ),
    )
    assert cli.command_data_sync(_sync_args(db=str(tmp_path / "m.sqlite"), market="futures", include_futures_metrics=True)) == 2
    assert "warning: empty" in capsys.readouterr().out


def test_data_sync_rejects_nonfinite_json_and_closes_its_session(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from simple_ai_trading import data_workflows

    events = []
    client = SimpleNamespace(
        session=SimpleNamespace(close=lambda: events.append("close"))
    )

    def sync(*_args, **_kwargs):
        events.append("sync")
        return MarketDataSyncResult(
            "ok",
            str(tmp_path / "m.sqlite"),
            "BTCUSDC",
            "15m",
            "spot",
            1,
            1,
            0,
            0,
            [],
            {},
            coverage_ratio=float("inf"),
        )

    assert (
        data_workflows.command_data_sync(
            _sync_args(json=True, include_futures_metrics=False),
            load_runtime_fn=lambda: RuntimeConfig(market_type="spot"),
            build_client_fn=lambda _runtime: client,
            sync_market_data_fn=sync,
        )
        == 2
    )
    result = capsys.readouterr()
    assert result.out == ""
    assert "Market data sync failed" in result.err
    assert events == ["sync", "close"]


@pytest.mark.parametrize(
    "failure",
    [None, "second-client", "sqlite", "interrupted"],
)
def test_foreground_data_sync_releases_owned_market_sessions(
    tmp_path,
    monkeypatch,
    capsys,
    failure,
) -> None:
    save_runtime(RuntimeConfig(market_type="spot"))
    opened: list[str] = []
    closed: list[str] = []
    requests: list[tuple[object, object]] = []

    def build(runtime):
        market = runtime.market_type
        if market == "futures" and failure == "second-client":
            raise OSError("futures transport unavailable")
        opened.append(market)
        return SimpleNamespace(
            session=SimpleNamespace(close=lambda: closed.append(market)),
        )

    def sync(client, config, *, futures_client=None):
        assert closed == []
        requests.append((client, futures_client))
        if failure == "sqlite":
            raise sqlite3.OperationalError("market database locked")
        if failure == "interrupted":
            raise KeyboardInterrupt
        return MarketDataSyncResult(
            "ok",
            str(config.db_path),
            "BTCUSDC",
            "15m",
            "spot",
            1,
            1,
            60_000,
            1,
            [],
            {},
        )

    monkeypatch.setattr(cli, "_build_client", build)
    monkeypatch.setattr(cli, "sync_market_data", sync)
    args = _sync_args(db=str(tmp_path / "market.sqlite"), loop=True, iterations=2)
    if failure == "interrupted":
        with pytest.raises(KeyboardInterrupt):
            cli.command_data_sync(args)
    else:
        assert cli.command_data_sync(args) == (0 if failure is None else 2)
    assert closed == opened[::-1]
    if failure is None:
        assert opened == ["spot", "futures"]
        assert len(requests) == 2 and requests[0] == requests[1]
    elif failure == "second-client":
        assert opened == ["spot"]
        assert "futures transport unavailable" in capsys.readouterr().err
    elif failure == "sqlite":
        assert "market database locked" in capsys.readouterr().err


def test_fetch_rejects_invalid_interval_before_opening_a_session(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    def build(_runtime):
        pytest.fail("the fetch command built a transport for an invalid interval")

    monkeypatch.setattr(cli, "_build_client", build)
    args = argparse.Namespace(
        symbol="BTCUSDC",
        interval="7m",
        output=str(tmp_path / "broken.json"),
        limit=1,
    )
    assert cli.command_fetch(args) == 2
    assert "not supported" in capsys.readouterr().err
    assert not (tmp_path / "broken.json").exists()


def test_fetch_closes_its_session_before_reporting_a_write_failure(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from simple_ai_trading import data_workflows

    closed: list[bool] = []
    client = SimpleNamespace(
        ensure_symbol=lambda _symbol: None,
        get_klines=lambda *_args, **_kwargs: [_candle(0)],
        session=SimpleNamespace(close=lambda: closed.append(True)),
    )
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)

    def fail_write(_path, _payload, **_kwargs):
        assert closed == [True]
        raise OSError("output folder unavailable")

    monkeypatch.setattr(data_workflows, "write_json_atomic", fail_write)
    args = argparse.Namespace(
        symbol="BTCUSDC",
        interval="1m",
        output=str(tmp_path / "candles.json"),
        limit=1,
    )
    assert cli.command_fetch(args) == 2
    assert "output folder unavailable" in capsys.readouterr().err
    assert not (tmp_path / "candles.json").exists()


def test_command_data_sync_rejects_non_major_symbols_before_client_build(tmp_path, monkeypatch, capsys) -> None:
    save_runtime(RuntimeConfig(market_type="spot"))
    monkeypatch.setattr(
        cli,
        "_build_client",
        lambda _runtime: (_ for _ in ()).throw(AssertionError("unsupported symbol should not build a client")),
    )

    assert cli.command_data_sync(_sync_args(db=str(tmp_path / "m.sqlite"), symbol="ALTUSDC")) == 2
    assert "only BTC, ETH, and SOL" in capsys.readouterr().err


def test_command_data_sync_background_builds_detached_process(tmp_path, monkeypatch, capsys) -> None:
    captured: dict[str, object] = {}

    class _Process:
        pid = 4321

    def fake_popen(command, *, stdout, stderr, start_new_session):
        captured["command"] = command
        captured["stderr"] = stderr
        captured["start_new_session"] = start_new_session
        stdout.write(b"")
        return _Process()

    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)
    args = _sync_args(
        db=str(tmp_path / "m.sqlite"),
        symbol="BTCUSDC",
        interval="1m",
        market="spot",
        include_futures_metrics=False,
        background=True,
        pid_file=str(tmp_path / "sync.pid"),
        log_file=str(tmp_path / "sync.log"),
        iterations=0,
    )
    assert cli.command_data_sync(args) == 0
    assert (tmp_path / "sync.pid").read_text(encoding="utf-8") == "4321\n"
    command = captured["command"]
    assert "--no-include-futures-metrics" in command
    assert "--interval" in command
    assert "--full-history" not in command
    assert "started market data downloader" in capsys.readouterr().out

    args = _sync_args(
        db=str(tmp_path / "m2.sqlite"),
        background=True,
        pid_file=str(tmp_path / "sync2.pid"),
        log_file=str(tmp_path / "sync2.log"),
        include_futures_metrics=True,
    )
    assert cli.command_data_sync(args) == 0
    assert "--symbol" not in captured["command"]
    assert "--no-include-futures-metrics" not in captured["command"]

    args = _sync_args(
        db=str(tmp_path / "m3.sqlite"),
        background=True,
        pid_file=str(tmp_path / "sync3.pid"),
        log_file=str(tmp_path / "sync3.log"),
        full_history=True,
    )
    assert cli.command_data_sync(args) == 0
    assert "--full-history" in captured["command"]


@pytest.mark.parametrize("cleanup", ["terminate", "kill", "unavailable"])
def test_background_sync_reaps_child_when_pid_cannot_be_published(
    tmp_path, monkeypatch, capsys, cleanup: str
) -> None:
    pid_file = tmp_path / "sync.pid"
    pid_file.mkdir()
    events = []

    class Process:
        pid = 4321

        def terminate(self) -> None:
            events.append("terminate")
            if cleanup == "unavailable":
                raise OSError("test child could not be signaled")

        def wait(self, *, timeout: float) -> int:
            assert 0 < timeout <= 5.0
            events.append("wait")
            if cleanup == "kill" and "kill" not in events:
                raise subprocess.TimeoutExpired("data-sync", timeout)
            return -1

        def kill(self) -> None:
            events.append("kill")

    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_args, **_kwargs: Process())
    assert (
        cli.command_data_sync(
            _sync_args(
                background=True,
                pid_file=str(pid_file),
                log_file=str(tmp_path / "sync.log"),
            )
        )
        == 2
    )

    assert pid_file.is_dir()
    assert list(tmp_path.glob(".sync.pid.*.tmp")) == []
    output = capsys.readouterr()
    assert output.out == ""
    assert "Market data sync failed" in output.err
    expected_events = {
        "terminate": ["terminate", "wait"],
        "kill": ["terminate", "wait", "kill", "wait"],
        "unavailable": ["terminate"],
    }
    assert events == expected_events[cleanup]
    assert ("could not confirm exit of downloader pid=4321" in output.err) == (
        cleanup == "unavailable"
    )


def test_background_sync_rejects_one_file_for_pid_and_log(
    tmp_path, monkeypatch, capsys
) -> None:
    shared = tmp_path / "sync.log"
    shared.write_text("retained log\n", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    launched = []

    class Process:
        pid = 4321

    def fake_popen(command, **_kwargs):
        launched.append(command)
        return Process()

    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)

    assert (
        cli.command_data_sync(
            _sync_args(
                background=True,
                pid_file=str(shared),
                log_file=str(nested / ".." / shared.name),
            )
        )
        == 2
    )
    assert not launched
    assert shared.read_text(encoding="utf-8") == "retained log\n"
    assert "PID and log paths must be different" in capsys.readouterr().err


def test_background_sync_reports_launch_failure_without_replacing_pid(
    tmp_path, monkeypatch, capsys
) -> None:
    pid_file = tmp_path / "sync.pid"
    pid_file.write_text("1234\n", encoding="utf-8")

    def failed_popen(*_args, **_kwargs):
        raise OSError("test interpreter unavailable")

    monkeypatch.setattr(cli.subprocess, "Popen", failed_popen)
    assert (
        cli.command_data_sync(
            _sync_args(
                background=True,
                pid_file=str(pid_file),
                log_file=str(tmp_path / "sync.log"),
            )
        )
        == 2
    )
    assert pid_file.read_text(encoding="utf-8") == "1234\n"
    assert "test interpreter unavailable" in capsys.readouterr().err


def test_command_data_sync_background_rejects_non_major_symbols(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("unsupported background sync should not spawn")),
    )

    assert cli.command_data_sync(_sync_args(symbol="ALTUSDC", background=True, pid_file=str(tmp_path / "sync.pid"))) == 2
    assert "only BTC, ETH, and SOL" in capsys.readouterr().err
    assert not (tmp_path / "sync.pid").exists()


@pytest.mark.parametrize("output", ["pid_file", "log_file"])
@pytest.mark.parametrize("suffix", ["-journal", "-wal", "-shm"])
def test_background_data_sync_keeps_sqlite_sidecar_paths_available(
    tmp_path, monkeypatch, capsys, output: str, suffix: str
) -> None:
    # SQLite can create the companion file after the downloader opens the database.
    database = tmp_path / "candles.sqlite"
    sidecar = database.with_name(f"{database.name}{suffix}")
    paths = {"pid_file": tmp_path / "sync.pid", "log_file": tmp_path / "sync.log"}
    paths[output] = sidecar
    launched = []

    class Process:
        pid = 4321

    def fake_popen(command, **_kwargs):
        launched.append(command)
        return Process()

    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)
    args = _sync_args(
        background=True,
        db=str(database),
        **{key: str(value) for key, value in paths.items()},
    )
    result = cli.command_data_sync(args)

    assert result == 2
    assert launched == []
    assert list(tmp_path.iterdir()) == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "SQLite sidecar" in captured.err


@pytest.mark.parametrize("output", ["pid_file", "log_file"])
@pytest.mark.parametrize("alias_type", ["direct", "relative", "symlink", "hardlink"])
def test_background_data_sync_keeps_the_database_separate_from_output_files(
    tmp_path, monkeypatch, capsys, output: str, alias_type: str
) -> None:
    database = tmp_path / "candles.sqlite"
    with MarketDataStore(database) as store:
        store.upsert_candles("BTCUSDC", "spot", "1m", [_candle(0)])
    previous_bytes = database.read_bytes()

    alias = tmp_path / "alias.sqlite"
    if alias_type == "direct":
        alias = database
    elif alias_type == "relative":
        nested = tmp_path / "nested"
        nested.mkdir()
        alias = nested / ".." / database.name
    else:
        try:
            if alias_type == "symlink":
                alias.symlink_to(database)
            else:
                alias.hardlink_to(database)
        except OSError as exc:
            pytest.skip(f"{alias_type} unavailable: {exc}")

    class Process:
        pid = 4321

    launch_calls = []

    def fake_popen(command, *, stdout, **_kwargs):
        launch_calls.append(command)
        stdout.write(b"synthetic worker output")
        return Process()

    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)
    paths = {"pid_file": tmp_path / "sync.pid", "log_file": tmp_path / "sync.log"}
    paths[output] = alias
    args = _sync_args(
        background=True,
        db=str(database),
        **{key: str(value) for key, value in paths.items()},
    )
    result = cli.command_data_sync(args)

    assert result == 2
    assert launch_calls == []
    assert database.read_bytes() == alias.read_bytes() == previous_bytes
    assert all(not path.exists() for key, path in paths.items() if key != output)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "database must be different" in captured.err


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    ("market", "interval", "error"),
    [
        ("futures", "1s", "Interval '1s' is not supported on futures"),
        (None, "1m", "market must be spot or futures"),
    ],
)
def test_data_sync_rejects_unsupported_series_before_starting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    background: bool,
    market: str | None,
    interval: str,
    error: str,
) -> None:
    monkeypatch.setattr(
        cli, "load_runtime", lambda: RuntimeConfig(market_type="retained-unknown")
    )

    def unexpected_start(*args, **kwargs):
        pytest.fail("an unsupported sync should not build a client or start a child")

    monkeypatch.setattr(cli, "_build_client", unexpected_start)
    monkeypatch.setattr(cli.subprocess, "Popen", unexpected_start)
    paths = [
        tmp_path / filename for filename in ("sync.pid", "sync.log", "market.sqlite")
    ]
    args = _sync_args(
        market=market,
        interval=interval,
        background=background,
        pid_file=str(paths[0]),
        log_file=str(paths[1]),
        db=str(paths[2]),
    )

    assert cli.command_data_sync(args) == 2
    assert error in capsys.readouterr().err
    assert not any(path.exists() for path in paths)


def test_data_sync_compatibility_wrappers_delegate_to_structured_module(tmp_path, monkeypatch) -> None:
    runtime = RuntimeConfig(market_type="spot", interval="15m")
    futures_runtime = cli._runtime_with_market(runtime, "futures")
    config = cli._data_sync_config_from_args(
        _sync_args(db=str(tmp_path / "m.sqlite"), interval="1m", full_history=True),
        runtime,
    )
    captured: dict[str, object] = {}

    class _Process:
        pid = 9876

    def fake_popen(command, *, stdout, stderr, start_new_session):
        captured["command"] = command
        stdout.write(b"")
        return _Process()

    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)

    assert futures_runtime.market_type == "futures"
    assert config.interval == "1m"
    assert config.db_path == str(tmp_path / "m.sqlite")
    assert config.full_history is True
    assert cli._start_background_data_sync(
        _sync_args(
            db=str(tmp_path / "m.sqlite"),
            background=True,
            pid_file=str(tmp_path / "sync.pid"),
            log_file=str(tmp_path / "sync.log"),
        )
    ) == 0
    assert "data-sync" in captured["command"]


def test_training_data_loader_uses_db_and_download_prompt(tmp_path, monkeypatch) -> None:
    save_runtime(RuntimeConfig(market_type="spot", interval="15m"))
    db = tmp_path / "m.sqlite"
    with MarketDataStore(db) as store:
        store.upsert_candles("BTCUSDC", "spot", "15m", [_candle(i) for i in range(130)])

    args = argparse.Namespace(
        source="db",
        input=str(tmp_path / "missing.json"),
        db=str(db),
        interval="15m",
        market="spot",
        min_rows=120,
        download_missing=False,
    )
    candles, source = cli._load_training_candles(args, RuntimeConfig(market_type="spot", interval="15m"))
    assert source == "db"
    assert candles is not None and len(candles) == 130

    empty_db = tmp_path / "empty.sqlite"
    args.db = str(empty_db)
    assert cli._load_training_candles(args, RuntimeConfig(market_type="spot", interval="15m")) == (None, "missing")

    class _Tty:
        def isatty(self) -> bool:
            return True

    def fake_sync(sync_args):
        with MarketDataStore(sync_args.db) as store:
            store.upsert_candles("BTCUSDC", "spot", "15m", [_candle(i) for i in range(125)])
        return 0

    monkeypatch.setattr(cli.sys, "stdin", _Tty())
    monkeypatch.setattr(builtins, "input", lambda _prompt: "yes")
    monkeypatch.setattr(cli, "command_data_sync", fake_sync)
    args.db = str(tmp_path / "downloaded.sqlite")
    candles, source = cli._load_training_candles(args, RuntimeConfig(market_type="spot", interval="15m"))
    assert source == "db_downloaded"
    assert candles is not None and len(candles) == 125

    def no_write_sync(_sync_args):
        return 0

    args.download_missing = True
    args.db = str(tmp_path / "still-empty.sqlite")
    monkeypatch.setattr(cli, "command_data_sync", no_write_sync)
    assert cli._load_training_candles(args, RuntimeConfig(market_type="spot", interval="15m")) == (None, "missing")


def test_training_leaves_a_missing_database_absent_when_download_is_declined(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    db = tmp_path / "uncreated" / "market.sqlite"
    consent_requests: list[int] = []

    def decline(**details) -> bool:
        consent_requests.append(details["available"])
        assert not db.parent.exists()
        return False

    monkeypatch.setattr(cli, "_confirm_download_missing_training_data", decline)
    args = argparse.Namespace(source="db", db=str(db), min_rows=1, interval="1m")
    assert cli._load_training_candles(args, RuntimeConfig(interval="1m")) == (
        None,
        "missing",
    )
    assert consent_requests == [0]
    assert not db.parent.exists()
    assert "0/1 rows" in capsys.readouterr().err


@pytest.mark.parametrize("with_candle_table", [False, True])
def test_training_reads_a_legacy_database_without_migrating_it(
    tmp_path,
    with_candle_table,
) -> None:
    db = tmp_path / "legacy.sqlite"
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("CREATE TABLE unrelated(example INTEGER)")
        if with_candle_table:
            connection.execute(
                """
                CREATE TABLE candles (
                    symbol TEXT, market_type TEXT, interval TEXT, open_time INTEGER,
                    open REAL, high REAL, low REAL, close REAL, volume REAL,
                    close_time INTEGER, source TEXT, ingested_at_ms INTEGER,
                    PRIMARY KEY (symbol, market_type, interval, open_time)
                )
                """
            )
            connection.execute(
                """
                INSERT INTO candles VALUES (
                    'BTCUSDC', 'spot', '1m', 0, 100, 101, 99, 100, 1, 59000, 'legacy', 60001
                )
                """
            )
    original = db.read_bytes()
    args = argparse.Namespace(source="db", db=str(db), min_rows=1, interval="1m")
    expected = ([_candle(0)], "db") if with_candle_table else (None, "missing")
    assert cli._load_training_candles(args, RuntimeConfig(interval="1m")) == expected
    assert db.read_bytes() == original
    assert list(tmp_path.iterdir()) == [db]


def test_training_command_reports_unreadable_market_data(tmp_path, capsys) -> None:
    db = tmp_path / "damaged.sqlite"
    original = b"invalid SQLite data"
    db.write_bytes(original)
    assert cli.main(["train", "--source", "db", "--db", str(db)]) == 2
    assert "Training database read failed" in capsys.readouterr().err
    assert db.read_bytes() == original


def test_training_auto_uses_the_database_when_the_file_is_absent(
    tmp_path, capsys
) -> None:
    db = tmp_path / "training.sqlite"
    local_file = tmp_path / "training.json"
    stored = _candle(0)
    with MarketDataStore(db) as store:
        store.upsert_candles("BTCUSDC", "spot", "1m", [stored])
    args = argparse.Namespace(
        source="auto",
        input=str(local_file),
        db=str(db),
        interval="1m",
        min_rows=1,
        download_missing=False,
    )
    runtime = RuntimeConfig(market_type="spot", interval="1m")

    assert cli._load_training_candles(args, runtime) == ([stored], "db")
    local_file.write_text("{", encoding="utf-8")
    assert cli._load_training_candles(args, runtime) == (None, "missing")
    assert "Training data load failed" in capsys.readouterr().err


@pytest.mark.parametrize("selection", [[], ["--symbols", "BTCUSDC,ETHUSDC"]])
def test_market_health_keeps_other_series_when_one_clock_is_invalid(
    tmp_path,
    capsys,
    selection,
) -> None:
    db = tmp_path / "market.sqlite"
    with MarketDataStore(db) as store:
        for symbol in ("BTCUSDC", "ETHUSDC"):
            store.upsert_candles(symbol, "spot", "1m", [_candle(0)])
        with store.connect() as connection:
            connection.execute(
                "UPDATE candles SET open_time=0.5 WHERE symbol='BTCUSDC'"
            )
    original = db.read_bytes()
    options = [
        "data-health",
        "--db",
        str(db),
        "--market",
        "spot",
        "--interval",
        "1m",
        "--min-rows",
        "1",
        *selection,
    ]
    assert cli.main([*options, "--json"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "block"
    assert payload["symbol_count"] == 2
    blocked, healthy = payload["items"]
    assert blocked["symbol"] == "BTCUSDC"
    assert blocked["status"] == "block"
    assert blocked["rows"] is None
    assert blocked["reasons"] == ["database_read_failed"]
    assert "candle open time" in blocked["warnings"][0]
    assert healthy["symbol"] == "ETHUSDC"
    assert healthy["status"] == "ok" and healthy["rows"] == 1

    assert cli.main(options) == 2
    captured = capsys.readouterr()
    assert "BTCUSDC block" in captured.out
    assert "ETHUSDC ok rows=1" in captured.out
    assert "BTCUSDC candle open time" in captured.err
    assert db.read_bytes() == original


def test_market_health_rejects_a_fractional_open_inside_an_exact_window(
    tmp_path,
    capsys,
) -> None:
    db = tmp_path / "market.sqlite"
    with MarketDataStore(db) as store:
        store.upsert_candles(
            "BTCUSDC", "spot", "1m", [_candle(index) for index in range(3)]
        )
        with store.connect() as connection:
            connection.execute(
                "UPDATE candles SET open_time=60000.5 WHERE open_time=60000"
            )

    assert (
        cli.main(
            [
                "data-health",
                "--db",
                str(db),
                "--symbol",
                "BTCUSDC",
                "--market",
                "spot",
                "--interval",
                "1m",
                "--min-rows",
                "3",
                "--json",
            ]
        )
        == 2
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "block"
    assert payload["reasons"] == ["database_read_failed"]


def test_training_db_loader_warns_about_coverage_gaps(tmp_path, capsys) -> None:
    db = tmp_path / "gappy.sqlite"
    with MarketDataStore(db) as store:
        store.upsert_candles("BTCUSDC", "spot", "1m", [_candle(0), _candle(2)])

    candles = cli._load_training_candles_from_db(
        db,
        RuntimeConfig(market_type="spot", interval="1m"),
        interval="1m",
        market_type="spot",
        min_rows=2,
    )

    assert candles is not None and len(candles) == 2
    assert "missing intervals" in capsys.readouterr().err


def test_training_db_loader_measures_the_returned_rows(
    tmp_path, monkeypatch, capsys
) -> None:
    db = tmp_path / "concurrent.sqlite"
    initial = [_candle(0), _candle(2)]
    with MarketDataStore(db) as store:
        store.upsert_candles("BTCUSDC", "spot", "1m", initial)

    original_fetch = MarketDataStore.fetch_candles

    def fetch_then_fill_gap(store, *args, **kwargs):
        selected = original_fetch(store, *args, **kwargs)
        with MarketDataStore(db) as writer:
            writer.upsert_candles("BTCUSDC", "spot", "1m", [_candle(1)])
        return selected

    monkeypatch.setattr(MarketDataStore, "fetch_candles", fetch_then_fill_gap)
    runtime = RuntimeConfig(symbol="BTCUSDC", market_type="spot", interval="1m")
    options = {"interval": "1m", "market_type": "spot", "min_rows": 2}

    assert cli._load_training_candles_from_db(db, runtime, **options) == initial
    assert "1 missing intervals (66.7% coverage)" in capsys.readouterr().err
    assert cli._load_training_candles_from_db(db, runtime, **options) == [
        _candle(0),
        _candle(1),
        _candle(2),
    ]
    assert capsys.readouterr().err == ""


def test_command_signals_and_external_score_helpers(tmp_path, monkeypatch, capsys) -> None:
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig())
    strategy_args = argparse.Namespace(
        profile="custom",
        leverage=None,
        risk=None,
        max_position=None,
        stop=None,
        take=None,
        cooldown=None,
        max_open=None,
        max_trades_per_day=None,
        signal_threshold=None,
        max_drawdown=None,
        taker_fee_bps=None,
        slippage_bps=None,
        label_threshold=None,
        model_lookback=None,
        training_epochs=None,
        confidence_beta=None,
        feature_window_short=None,
        feature_window_long=None,
        set_features=None,
        enable_feature=None,
        disable_feature=None,
        external_signals=True,
        external_signal_max_adjustment=0.5,
        external_signal_min_providers=9,
        external_signal_ttl=-1,
        external_signal_timeout=99.0,
        external_news_ai=True,
        external_news_ai_model="gemma4:e4b",
        external_news_ai_url="http://ollama.test:11434",
        external_news_ai_timeout=4.0,
        external_news_provider_limit=99,
        external_provider_parallelism=99,
        external_provider_jitter=0.7,
        external_poll_jitter=1.5,
        telemetry_db=str(tmp_path / "telemetry.sqlite"),
        no_telemetry=True,
        source_grading=False,
        source_grading_interval=30,
        source_grading_window_hours=48,
    )
    assert cli.command_strategy(strategy_args) == 0
    saved = cli.load_strategy()
    assert saved.external_signals_enabled is True
    assert saved.external_signal_max_adjustment == 0.2
    assert saved.external_signal_min_providers == 9
    assert saved.external_signal_ttl_seconds == 0
    assert saved.external_signal_timeout_seconds == 30.0
    assert saved.external_news_ai_enabled is True
    assert saved.external_news_ai_url == "http://ollama.test:11434"
    assert saved.external_news_ai_timeout_seconds == 4.0
    assert saved.external_signal_news_provider_limit == 99
    assert saved.external_signal_provider_parallelism == 64
    assert saved.external_signal_provider_jitter_seconds == 0.7
    assert saved.external_signal_poll_jitter_seconds == 1.5
    assert saved.telemetry_enabled is False
    assert saved.source_grading_enabled is False
    assert saved.source_grading_interval_seconds == 60
    assert saved.source_grading_window_hours == 48
    report = _report("ok", adjustment=-0.03, fresh=2, risk=0.5)
    monkeypatch.setattr(cli, "collect_external_signals", lambda **_kwargs: report)
    args = argparse.Namespace(
        model=str(tmp_path / "model.json"),
        cache=None,
        ttl=10,
        timeout=1.0,
        max_adjustment=0.1,
        min_providers=2,
        refresh=True,
        json=False,
    )
    assert cli.command_signals(args) == 0
    assert "External signal report" in capsys.readouterr().out
    args.json = True
    assert cli.command_signals(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"

    monkeypatch.setattr(cli, "collect_external_signals", lambda **_kwargs: _report("fail"))
    assert cli.command_signals(args) == 2
    monkeypatch.setattr(cli, "collect_external_signals", lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("offline")))
    assert cli.command_signals(args) == 2
    assert "External signal collection failed" in capsys.readouterr().err
    assert cli._external_signal_cache_path(Path("data/model.json")) == Path("data/signals/external_signals.json")
    adjusted, effective, applied = cli._apply_external_signal_to_score(0.6, StrategyConfig(), report)
    assert adjusted == 0.57
    assert applied == -0.03
    assert effective.risk_per_trade == 0.0015


def test_source_grades_and_signal_benchmark_commands(tmp_path, monkeypatch, capsys) -> None:
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig(telemetry_db_path=str(tmp_path / "telemetry.sqlite")))

    class _GradeRun:
        status = "ok"
        graded_sources = 1
        ai_status = "ok"
        model = "gemma4:e4b"
        ai_latency_ms = 12
        warnings: list[str] = []
        grades: list[object] = []

        def asdict(self):
            return {"status": self.status, "graded_sources": self.graded_sources, "grades": []}

    grade_kwargs: list[dict[str, object]] = []

    def fake_grade_sources(**kwargs):
        grade_kwargs.append(kwargs)
        return _GradeRun()

    monkeypatch.setattr(cli, "grade_sources", fake_grade_sources)
    monkeypatch.setattr(cli, "render_source_grade_run", lambda run: f"graded={run.graded_sources}")
    assert cli.command_source_grades(
        argparse.Namespace(
            db=None,
            window_hours=None,
            ollama=None,
            ollama_model=None,
            ollama_url=None,
            ollama_timeout=None,
            json=False,
        )
    ) == 0
    assert "graded=1" in capsys.readouterr().out
    assert grade_kwargs[-1]["ollama_enabled"] is True

    args = argparse.Namespace(
        provider_limit=[30],
        parallelism=[4],
        iterations=2,
        timeout=1.0,
        provider_jitter=0.0,
        ollama_news=False,
        ollama_model=None,
        ollama_url=None,
        ollama_timeout=None,
        cache=str(tmp_path / "signals.json"),
        no_telemetry=True,
        json=True,
    )
    monkeypatch.setattr(
        cli, "collect_external_signals", lambda **_kwargs: _report("ok", fresh=2)
    )
    assert cli.command_signals_benchmark(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["trials"][0]["provider_limit"] == 30
    assert payload["trials"][0]["parallelism"] == 4
    assert payload["trials"][0]["avg_providers"] == 2
    assert payload["trials"][0]["observed_iterations"] == 2

    args.json = False
    monkeypatch.setattr(cli, "collect_external_signals", lambda **_kwargs: _report("fail", fresh=0))
    assert cli.command_signals_benchmark(args) == 2
    assert "Signal benchmark" in capsys.readouterr().out

    def fail_collect(**_kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(cli, "collect_external_signals", fail_collect)
    assert cli.command_signals_benchmark(args) == 2
    assert "benchmark trial failed" in capsys.readouterr().err

    monkeypatch.setattr(cli, "grade_sources", lambda **_kwargs: _GradeRun())
    grade_json = argparse.Namespace(
        db=None,
        window_hours=None,
        ollama=True,
        ollama_model=None,
        ollama_url=None,
        ollama_timeout=None,
        json=True,
    )
    assert cli.command_source_grades(grade_json) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"
    monkeypatch.setattr(cli, "grade_sources", lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("bad db")))
    assert cli.command_source_grades(grade_json) == 2
    assert "Source grading failed" in capsys.readouterr().err


def test_command_signals_loop_and_errors(tmp_path, monkeypatch, capsys) -> None:
    save_runtime(RuntimeConfig())
    save_strategy(StrategyConfig(telemetry_enabled=False))
    calls = {"count": 0, "sleep": []}

    def fake_collect(**_kwargs):
        calls["count"] += 1
        return _report("ok", fresh=3)

    monkeypatch.setattr(cli, "collect_external_signals", fake_collect)
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: calls["sleep"].append(seconds))
    monkeypatch.setattr(cli._JITTER_RANDOM, "uniform", lambda _low, high: high)
    args = argparse.Namespace(
        model=str(tmp_path / "model.json"),
        cache=None,
        ttl=10,
        timeout=1.0,
        max_adjustment=0.1,
        min_providers=2,
        refresh=True,
        json=False,
        compute_backend=None,
        short_reaction_refresh=5,
        news_provider_limit=30,
        news_items_per_provider=2,
        provider_parallelism=4,
        provider_jitter=0.0,
        ollama_news=None,
        ollama_model=None,
        ollama_url=None,
        ollama_timeout=None,
        telemetry_db=None,
        no_telemetry=False,
        loop=True,
        iterations=2,
        sleep=1.0,
        jitter=0.5,
    )
    assert cli.command_signals(args) == 0
    assert calls["count"] == 2
    assert calls["sleep"] == [1.5]
    assert "External signal report" in capsys.readouterr().out

    monkeypatch.setattr(cli, "collect_external_signals", lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("offline")))
    args.loop = False
    assert cli.command_signals(args) == 2
    assert "External signal collection failed" in capsys.readouterr().err


def test_record_model_telemetry_disabled_and_success(tmp_path) -> None:
    row = ModelRow(timestamp=NOW_MS, label=1.0, features=(1.0, 2.0), close=100.0)
    runtime = RuntimeConfig()
    model = type("M", (), {"feature_signature": "sig", "training_backend_kind": "directml"})()
    cli._record_model_telemetry(
        StrategyConfig(telemetry_enabled=False),
        step=1,
        row=row,
        raw_score=0.6,
        adjusted_score=0.7,
        threshold=0.5,
        model=model,
        runtime=runtime,
    )
    db = tmp_path / "telemetry.sqlite"
    cfg = StrategyConfig(telemetry_db_path=str(db))
    cli._record_model_telemetry(
        cfg,
        step=1,
        row=row,
        raw_score=0.6,
        adjusted_score=0.7,
        threshold=0.5,
        model=model,
        runtime=runtime,
    )
    from simple_ai_trading.telemetry_store import TradingTelemetryStore

    with TradingTelemetryStore(db) as store:
        assert store.recent_observations(since_ms=NOW_MS - 1, kind="model_decision")[0].source == "internal_model"


class _LiveClient:
    def __init__(self) -> None:
        self.orders: list[dict[str, object]] = []

    def get_symbol_constraints(self, _symbol):
        return None

    def get_klines(self, *_args, **_kwargs):
        return [_candle(i, 100.0 + i) for i in range(80)]

    def place_order(self, symbol, side, size, *, dry_run, leverage):
        self.orders.append({"symbol": symbol, "side": side, "size": size, "dry_run": dry_run, "leverage": leverage})
        return {"ok": True, "side": side, "size": size}


class _ScoreModel:
    def __init__(self, score: float) -> None:
        self.score = score
        self.feature_signature = "sig"

    def predict_proba(self, _features) -> float:
        return self.score


def test_live_external_signals_gate_positive_boost_and_continue_on_error(tmp_path, monkeypatch, capsys) -> None:
    save_runtime(RuntimeConfig(market_type="spot", dry_run=True, managed_usdc=1000.0))
    save_strategy(StrategyConfig(external_signals_enabled=True, external_signal_min_providers=2, confidence_beta=1.0))
    model_path = tmp_path / "model.json"
    model_path.write_text("{}", encoding="utf-8")
    client = _LiveClient()
    monkeypatch.setattr(cli, "_build_client", lambda _runtime: client)
    monkeypatch.setattr(cli, "_load_runtime_model", lambda _path, _cfg: _ScoreModel(0.57))
    monkeypatch.setattr(cli, "collect_external_signals", lambda **_kwargs: _report("warn", adjustment=0.05, fresh=1))
    args = argparse.Namespace(
        steps=1,
        sleep=0,
        paper=True,
        live=False,
        model=str(model_path),
        leverage=None,
        retrain_interval=0,
        retrain_window=1,
        retrain_min_rows=1,
        external_signals=None,
    )
    assert cli.command_live(args) == 0
    assert client.orders == []
    assert "external signals" in capsys.readouterr().out

    monkeypatch.setattr(cli, "_load_runtime_model", lambda _path, _cfg: _ScoreModel(0.8))

    def fail_signals(**_kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(cli, "collect_external_signals", fail_signals)
    args.external_signals = True
    assert cli.command_live(args) == 0
    assert client.orders and client.orders[-1]["side"] == "BUY"
    assert "external signals unavailable" in capsys.readouterr().err
