from __future__ import annotations

from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from simple_ai_trading import entrypoint
from tools import verify_runtime_entrypoint as verifier


def _repository() -> Path:
    return Path(entrypoint.__file__).resolve().parents[2]


def test_runtime_entrypoint_matches_source_parser_and_launcher() -> None:
    report = verifier.verify_runtime_entrypoint(_repository())

    assert report["verified"] is True
    assert report["declared_entrypoint"] == "simple_ai_trading.entrypoint:main"
    assert report["installed_entrypoint"] == "simple_ai_trading.entrypoint:main"
    assert report["required_command"] == "polymarket-live"
    assert Path(str(report["launcher"])).is_file()


def test_native_command_contract_check_preserves_missing_and_stale_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tools import generate_windows_contract

    monkeypatch.setattr(generate_windows_contract, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    header = tmp_path / "native" / "windows" / "generated" / "command_contract.hpp"
    assert generate_windows_contract.main(["--check"]) == 1
    assert not header.parent.exists()
    assert "Native command contract is stale" in capsys.readouterr().err

    header.parent.mkdir(parents=True)
    header.write_bytes(b"stale header\n")
    assert generate_windows_contract.main(["--check"]) == 1
    assert header.read_bytes() == b"stale header\n"
    assert generate_windows_contract.main([]) == 0
    generated = header.read_bytes()
    assert generate_windows_contract.main(["--check"]) == 0
    assert header.read_bytes() == generated


def test_runtime_parser_discovery_skips_numerical_handlers() -> None:
    code = """
from simple_ai_trading import entrypoint
parser = entrypoint._build_parser()
choices = next(
    action.choices
    for action in parser._actions
    if isinstance(action, __import__("argparse")._SubParsersAction)
)
assert "binance-round74-develop" in choices
assert "binance-round74-sealed-evaluate" in choices
assert "polymarket-live" in choices
"""

    result = _run_without_numerical_handlers(code)

    assert result.returncode == 0, result.stderr


def test_runtime_parser_discovers_venue_routes_without_execution_handlers() -> None:
    code = """
for name in (
    "simple_ai_trading.binance_capital_policy",
    "simple_ai_trading.binance_runtime_control",
    "simple_ai_trading.polymarket_live",
    "simple_ai_trading.polymarket_live_activation",
    "simple_ai_trading.positions",
):
    sys.modules[name] = None

from simple_ai_trading import entrypoint

parser = entrypoint._build_parser()
policy = parser.parse_args(["capital-policy", "--data-dir", "retained"])
assert policy.action == "inspect"
assert str(policy.data_dir) == "retained"
live = parser.parse_args(["polymarket-live"])
assert live.action == "status"
assert live.activation_output == "data/polymarket/live-activation.json"
"""
    result = _run_without_numerical_handlers(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("market", "symbol", "diagnostic"),
    [
        ("futures", "BTCUSDC", "Interval '1s' is not supported on futures"),
        ("unknown", "BTCUSDC", "market_type must be 'spot' or 'futures'"),
        ("spot", "ALTUSDC", "unsupported symbol ALTUSDC"),
    ],
)
def test_fetch_validates_series_without_numerical_handlers(
    tmp_path: Path, market: str, symbol: str, diagnostic: str
) -> None:
    output = tmp_path / "existing.json"
    output.write_bytes(b"previous candles")
    result = _run_without_numerical_handlers(
        """
import os
from simple_ai_trading.config import save_runtime
from simple_ai_trading.types import RuntimeConfig
from simple_ai_trading import data_workflows
from simple_ai_trading.entrypoint import main
os.environ['HOME'] = sys.argv[2]
save_runtime(RuntimeConfig(market_type=sys.argv[3]))
def unexpected_client(_runtime):
    raise AssertionError("invalid series built a client")
data_workflows.build_runtime_client = unexpected_client
raise SystemExit(main(sys.argv[4:]))
""",
        (
            str(tmp_path),
            market,
            "fetch",
            "--symbol",
            symbol,
            "--interval",
            "1s",
            "--output",
            str(output),
        ),
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert diagnostic in result.stderr
    assert output.read_bytes() == b"previous candles"


@pytest.mark.parametrize("fail_fetch", [False, True])
def test_fetch_route_owns_candle_client_without_numerical_handlers(
    tmp_path: Path, fail_fetch: bool
) -> None:
    output = tmp_path / "existing.json"
    output.write_bytes(b"previous candles")
    result = _run_without_numerical_handlers(
        """
import os
from types import SimpleNamespace
from simple_ai_trading import data_workflows
from simple_ai_trading.entrypoint import main
from simple_ai_trading.market_data import Candle
os.environ['HOME'] = sys.argv[2]
events = []
def fetch(symbol, interval, *, limit, end_time):
    assert (symbol, interval, limit, end_time) == ("BTCUSDC", "1m", 1, None)
    events.append("fetch")
    if sys.argv[3] == "fail":
        raise OSError("synthetic candle failure")
    return [Candle(0, 100, 101, 99, 100, 1, 59999)]
def client(runtime):
    assert runtime.market_type == "spot"
    return SimpleNamespace(
        ensure_symbol=lambda symbol: events.append(symbol),
        get_klines=fetch,
        session=SimpleNamespace(close=lambda: events.append("close")),
    )
data_workflows.build_runtime_client = client
status = main(sys.argv[4:])
assert events == ["BTCUSDC", "fetch", "close"], events
raise SystemExit(status)
""",
        (
            str(tmp_path),
            "fail" if fail_fetch else "ok",
            "fetch",
            "--symbol",
            "BTCUSDC",
            "--interval",
            "1m",
            "--limit",
            "1",
            "--output",
            str(output),
        ),
    )
    assert result.returncode == (2 if fail_fetch else 0), result.stderr
    if fail_fetch:
        assert result.stdout == ""
        assert "synthetic candle failure" in result.stderr
        assert output.read_bytes() == b"previous candles"
    else:
        assert result.stderr == ""
        assert "saved 1 candles" in result.stdout
        (candle,) = json.loads(output.read_text(encoding="utf-8"))
        assert candle["open_time"] == 0
        assert candle["close_time"] == 59999
        assert candle["close"] == 100


@pytest.mark.parametrize("market", ["spot", "unknown"])
def test_fetch_default_factory_and_profile_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    market: str,
) -> None:
    from simple_ai_trading import data_workflows
    from simple_ai_trading.config import save_runtime
    from simple_ai_trading.market_data import Candle
    from simple_ai_trading.types import RuntimeConfig

    monkeypatch.setenv("HOME", str(tmp_path))
    save_runtime(RuntimeConfig(market_type=market))
    events: list[str] = []

    def factory(runtime):
        assert runtime.market_type == "spot"
        events.append("build")
        return SimpleNamespace(
            ensure_symbol=lambda symbol: events.append(symbol),
            get_klines=lambda *_args, **_kwargs: [
                Candle(0, 100, 101, 99, 100, 1, 59_999)
            ],
            session=SimpleNamespace(close=lambda: events.append("close")),
        )

    monkeypatch.setattr(data_workflows, "build_runtime_client", factory)
    output = tmp_path / "candles.json"
    status = entrypoint.main(
        ["fetch", "--interval", "1m", "--limit", "1", "--output", str(output)]
    )
    result = capsys.readouterr()
    if market == "unknown":
        assert status == 2
        assert "market_type must be 'spot' or 'futures'" in result.err
        assert not output.exists()
        assert events == []
    else:
        assert status == 0
        assert len(json.loads(output.read_text(encoding="utf-8"))) == 1
        assert events == ["build", "BTCUSDC", "close"]


def test_fetch_reports_configuration_failure_without_building_a_client(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse
    from simple_ai_trading.data_workflows import command_fetch

    def invalid_configuration():
        raise ValueError("synthetic configuration failure")

    def unexpected_client(_runtime):
        raise AssertionError("failed profile built a client")

    output = tmp_path / "existing.json"
    output.write_bytes(b"previous candles")
    assert (
        command_fetch(
            argparse.Namespace(symbol=None, interval=None, limit=1, output=str(output)),
            load_runtime_fn=invalid_configuration,
            build_client_fn=unexpected_client,
        )
        == 2
    )
    assert "Error: synthetic configuration failure" in capsys.readouterr().err
    assert output.read_bytes() == b"previous candles"


def test_data_sync_validates_series_without_numerical_handlers(tmp_path: Path) -> None:
    database = tmp_path / "market.sqlite"
    result = _run_without_numerical_handlers(
        "import os\n"
        "os.environ['HOME'] = sys.argv[2]\n"
        "from simple_ai_trading.entrypoint import main\n"
        "raise SystemExit(main(sys.argv[3:]))\n",
        (
            str(tmp_path),
            "data-sync",
            "--market",
            "futures",
            "--interval",
            "1s",
            "--db",
            str(database),
        ),
    )

    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert "Interval '1s' is not supported on futures" in result.stderr
    assert not database.exists()


def test_reconcile_validates_the_profile_without_numerical_handlers(
    tmp_path: Path,
) -> None:
    profile = tmp_path / "missing execution profile"
    output = tmp_path / "reconciliation.json"
    result = _run_without_numerical_handlers(
        "from simple_ai_trading.entrypoint import main\n"
        "import os\n"
        "os.environ.pop('SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR', None)\n"
        "raise SystemExit(main(sys.argv[2:]))\n",
        ("reconcile", "--data-dir", str(profile), "--output", str(output), "--json"),
    )

    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert "No autonomous state in the selected profile" in result.stderr
    assert str(profile) in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("fail_observation", [False, True])
def test_installed_reconcile_publishes_and_closes_its_account_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fail_observation: bool,
) -> None:
    from types import SimpleNamespace

    from simple_ai_trading import reconciliation_cli
    from simple_ai_trading.config import save_runtime
    from simple_ai_trading.types import RuntimeConfig

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", raising=False)
    runtime = RuntimeConfig(
        market_type="spot", testnet=True, api_key="fixture", api_secret="fixture"
    )
    save_runtime(runtime)
    events: list[str] = []

    def account():
        events.append("read")
        if fail_observation:
            raise OSError("synthetic account failure")
        return {"balances": []}

    def client(settings: RuntimeConfig):
        assert settings.market_type == "spot"
        return SimpleNamespace(
            session=SimpleNamespace(close=lambda: events.append("close")),
            get_account=account,
        )

    monkeypatch.setattr(reconciliation_cli, "build_runtime_client", client)
    path = tmp_path / "reconciliation.json"

    assert entrypoint.main(["reconcile", "--json", "--output", str(path)]) == (
        2 if fail_observation else 0
    )
    captured = capsys.readouterr()
    if fail_observation:
        assert "reconcile failed: synthetic account failure" in captured.err
        assert captured.out == ""
        assert not path.exists()
    else:
        assert captured.err == ""
        payload = json.loads(captured.out)
        assert payload["ok"] is True
        assert payload == json.loads(path.read_text(encoding="utf-8"))
    assert events == ["read", "close"]


def test_data_health_runs_without_the_numerical_command_handlers(
    tmp_path: Path,
) -> None:
    from simple_ai_trading.api import Candle
    from simple_ai_trading.market_store import MarketDataStore

    db_path = tmp_path / "market.sqlite"
    first_open = 1_767_225_600_000
    with MarketDataStore(db_path) as store:
        store.upsert_candles(
            "BTCUSDC",
            "spot",
            "1s",
            [Candle(first_open, 100, 101, 99, 100, 1, first_open + 999)],
        )
    result = _run_without_numerical_handlers(
        "from simple_ai_trading.entrypoint import main\n"
        "raise SystemExit(main(sys.argv[2:]))\n",
        (
            "data-health",
            "--db",
            str(db_path),
            "--symbol",
            "BTCUSDC",
            "--market",
            "spot",
            "--interval",
            "1s",
            "--json",
        ),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    (item,) = payload["items"]
    assert item["rows"] == 1
    assert item["first_utc"] == "2026-01-01T00:00:00Z"
    assert item["verified_native_archive_rows"] == 0


def test_data_health_reads_retained_candles_without_transport_imports(
    tmp_path: Path,
) -> None:
    from simple_ai_trading.market_data import Candle
    from simple_ai_trading.market_store import MarketDataStore

    path = tmp_path / "market.sqlite"
    with MarketDataStore(path) as store:
        store.upsert_candles(
            "BTCUSDC", "spot", "1m", [Candle(0, 100, 101, 99, 100, 1, 59_999)]
        )
    original = path.read_bytes()
    result = _run_without_numerical_handlers(
        """
import os
os.environ["HOME"] = sys.argv[2]
sys.modules["requests"] = None
sys.modules["simple_ai_trading.api"] = None
from simple_ai_trading.entrypoint import main
raise SystemExit(main(sys.argv[3:]))
""",
        (
            str(tmp_path),
            "data-health",
            "--db",
            str(path),
            "--symbol",
            "BTCUSDC",
            "--market",
            "spot",
            "--interval",
            "1m",
            "--json",
        ),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "ok"
    assert path.read_bytes() == original


def test_tick_corpus_audit_reads_existing_warehouse_without_numerical_handlers(
    tmp_path: Path,
) -> None:
    from simple_ai_trading.microstructure_warehouse import MicrostructureWarehouse

    path = tmp_path / "warehouse.duckdb"
    with MicrostructureWarehouse(path, memory_limit="1GB", threads=1):
        pass
    original = path.read_bytes()
    result = _run_without_numerical_handlers(
        "from simple_ai_trading.entrypoint import main\nraise SystemExit(main(sys.argv[2:]))\n",
        (
            "tick-corpus-audit",
            "--warehouse",
            str(path),
            "--symbols",
            "BTCUSDT",
            "--data-types",
            "trades",
            "--memory-limit",
            "1GB",
            "--threads",
            "1",
            "--json",
        ),
    )
    assert result.returncode == 2, result.stderr
    assert json.loads(result.stdout)["status"] == "fail"
    assert path.read_bytes() == original


def test_tick_corpus_audit_rejects_alias_without_numerical_handlers(
    tmp_path: Path,
) -> None:
    path = tmp_path / "warehouse.duckdb"
    path.write_bytes(b"retained")
    result = _run_without_numerical_handlers(
        """
import os
os.environ["HOME"]=sys.argv[2]
sys.modules["duckdb"]=None
sys.modules["simple_ai_trading.microstructure_warehouse"]=None
from simple_ai_trading.entrypoint import main
raise SystemExit(main(sys.argv[3:]))
""",
        (
            str(tmp_path),
            "tick-corpus-audit",
            "--warehouse",
            str(path),
            "--output",
            str(path),
            "--json",
        ),
    )
    assert result.returncode == 2, result.stderr
    assert "output must not overwrite the warehouse" in result.stderr
    assert path.read_bytes() == b"retained"


@pytest.mark.parametrize("date_value", ["invalid", "2026-01-01"])
def test_tick_archive_installed_date_and_plan_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    date_value: str,
) -> None:
    from simple_ai_trading import tick_archive_cli

    path = tmp_path / "warehouse.duckdb"
    output = tmp_path / "plan.json"
    item = SimpleNamespace(
        period="2026-01-01",
        size_bytes=10,
        last_modified="fixture",
        etag="a",
        checksum_size_bytes=1,
        checksum_last_modified="fixture",
        checksum_etag="b",
        url="https://data.binance.vision/x/fixture.zip",
    )

    def listing(**kwargs):
        assert date_value != "invalid" and kwargs["remember_items"] is False
        return [item]

    monkeypatch.setattr(tick_archive_cli, "list_archive_items", listing)
    status = entrypoint.main(
        [
            "tick-archive-sync",
            "--symbols",
            "BTCUSDT",
            "--data-types",
            "trades",
            "--start-date",
            date_value,
            "--end-date",
            "2026-01-01",
            "--warehouse",
            str(path),
            "--plan-output",
            str(output),
            "--plan-only",
            "--json",
        ]
    )
    result = capsys.readouterr()
    if date_value == "invalid":
        assert status == 2 and "start-date must be YYYY-MM-DD" in result.err
        assert not output.exists()
    else:
        assert status == 0
        assert json.loads(result.out) == json.loads(output.read_text(encoding="utf-8"))
    assert not path.exists()


def test_tick_archive_invalid_options_skip_numerical_and_warehouse_imports(
    tmp_path: Path,
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
os.environ["HOME"] = sys.argv[2]
sys.modules["duckdb"] = None
sys.modules["requests"] = None
sys.modules["simple_ai_trading.microstructure_warehouse"] = None
from simple_ai_trading.entrypoint import main
raise SystemExit(main(sys.argv[3:]))
""",
        (
            str(tmp_path),
            "tick-archive-sync",
            "--symbols",
            "BTCUSDT",
            "--data-types",
            "trades",
            "--full-history",
            "--plan-only",
            "--timeout",
            "nan",
            "--warehouse",
            str(tmp_path / "warehouse.duckdb"),
        ),
    )
    assert result.returncode == 2, result.stderr
    assert "--timeout must be finite and positive" in result.stderr
    assert not (tmp_path / "warehouse.duckdb").exists()


def test_archive_sync_installed_ranker_uses_owned_public_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from simple_ai_trading import api, archive_sync_cli, optimization_evidence

    events = []

    def make_client(*args, **kwargs):
        assert args == ("", "")
        assert kwargs["testnet"] is False and kwargs["market_type"] == "spot"
        events.append("build")
        return SimpleNamespace(
            session=SimpleNamespace(close=lambda: events.append("close"))
        )

    def rank(_client, _strategy, **kwargs):
        assert kwargs["quote_asset"] == "USDC"
        events.append("rank")
        return [SimpleNamespace(symbol="BTCUSDC")]

    def list_urls(**_kwargs):
        assert events == ["build", "rank", "close"]
        events.append("list")
        return [
            SimpleNamespace(
                url="https://data.binance.vision/x/BTCUSDC-1m-2026-01.zip",
                size_bytes=123,
            )
        ]

    monkeypatch.setattr(api, "BinanceClient", make_client)
    monkeypatch.setattr(optimization_evidence, "select_top_liquidity_symbols", rank)
    monkeypatch.setattr(archive_sync_cli, "list_archive_items", list_urls)
    status = entrypoint.main(
        [
            "archive-sync",
            "--top-symbols",
            "1",
            "--quote-asset",
            "USDC",
            "--interval",
            "1m",
            "--market",
            "spot",
            "--db",
            str(tmp_path / "market.sqlite"),
            "--plan-only",
            "--json",
        ]
    )
    assert status == 0
    assert json.loads(capsys.readouterr().out)["symbols"] == ["BTCUSDC"]
    assert events == ["build", "rank", "close", "list"]


def test_archive_sync_plan_runs_without_numerical_or_market_transport_imports(
    tmp_path: Path,
) -> None:
    path = tmp_path / "market.sqlite"
    result = _run_without_numerical_handlers(
        """
import os
from types import SimpleNamespace
os.environ["HOME"] = sys.argv[2]
sys.modules["requests"] = None
sys.modules["simple_ai_trading.api"] = None
sys.modules["simple_ai_trading.optimization_evidence"] = None
from simple_ai_trading import archive_sync_cli
from simple_ai_trading.entrypoint import main
url = "https://data.binance.vision/x/BTCUSDC-1m-2026-01.zip"
def list_items(**kwargs):
    assert kwargs["remember_items"] is False
    return [SimpleNamespace(url=url, size_bytes=123)]
archive_sync_cli.list_archive_items = list_items
def unexpected(*_args, **_kwargs):
    raise AssertionError("plan opened the ingestion path")
archive_sync_cli.ingest_archive_urls = unexpected
raise SystemExit(main(sys.argv[3:]))
""",
        (
            str(tmp_path),
            "archive-sync",
            "--symbol",
            "BTCUSDC",
            "--interval",
            "1m",
            "--market",
            "spot",
            "--db",
            str(path),
            "--plan-only",
            "--json",
        ),
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["planned_files"] == 1
    assert report["planned_bytes"] == 123
    assert report["files"] == 0
    assert not path.exists()


def test_data_health_reads_archive_metadata_without_ingestion_module(
    tmp_path: Path,
) -> None:
    from simple_ai_trading.market_data import Candle
    from simple_ai_trading.market_store import MarketDataStore

    path = tmp_path / "market.sqlite"
    opened = 1_767_225_600_000
    with MarketDataStore(path) as store:
        store.upsert_candles(
            "BTCUSDC",
            "spot",
            "1s",
            [Candle(opened, 100, 101, 99, 100, 1, opened + 999)],
        )
    result = _run_without_numerical_handlers(
        """
import os
os.environ["HOME"] = sys.argv[2]
sys.modules["simple_ai_trading.binance_archive"] = None
sys.modules["requests"] = None
sys.modules["simple_ai_trading.api"] = None
sys.modules["defusedxml"] = None
from simple_ai_trading.entrypoint import main
raise SystemExit(main(sys.argv[3:]))
""",
        (
            str(tmp_path),
            "data-health",
            "--db",
            str(path),
            "--symbol",
            "BTCUSDC",
            "--market",
            "spot",
            "--interval",
            "1s",
            "--json",
        ),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "ok"


@pytest.mark.parametrize("legacy", [False, True])
def test_data_health_reports_configuration_failure_without_opening_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    legacy: bool,
) -> None:
    from simple_ai_trading import market_health_cli

    def invalid_runtime():
        raise ValueError("synthetic profile failure")

    def unexpected_store(*_args, **_kwargs):
        raise AssertionError("invalid profile opened a database")

    monkeypatch.setattr(market_health_cli, "MarketDataStore", unexpected_store)
    arguments = ["data-health", "--db", str(tmp_path / "missing.sqlite"), "--json"]
    if legacy:
        from simple_ai_trading import cli

        monkeypatch.setattr(cli, "load_runtime", invalid_runtime)
        status = cli.command_data_health(cli._parse_args(arguments))
    else:
        monkeypatch.setattr(market_health_cli, "load_runtime", invalid_runtime)
        status = entrypoint.main(arguments)

    assert status == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "data-health failed: synthetic profile failure" in result.err
    assert not (tmp_path / "missing.sqlite").exists()


def test_data_health_text_explains_blocked_rows_and_superseded_archives(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from simple_ai_trading.api import Candle
    from simple_ai_trading.market_store import MarketDataStore

    db_path = tmp_path / "market.sqlite"
    first_open = 1_767_225_600_000
    with MarketDataStore(db_path) as store:
        store.upsert_candles(
            "BTCUSDC",
            "spot",
            "1s",
            [Candle(first_open, 100, 101, 99, 100, 1, first_open + 999)],
        )
        for state in ("complete", "error"):
            url = f"https://example.test/{state}.zip"
            assert store.begin_archive_file(
                url=url,
                symbol="BTCUSDC",
                market_type="spot",
                interval="1s",
                period="2026-01-01",
            )
            assert store.complete_archive_file(
                url=url,
                status=state,
                rows_inserted=1,
                bytes_downloaded=123,
                sha256="a" * 64,
                checksum_sha256="a" * 64,
                checksum_status="verified",
            )
    arguments = [
        "data-health",
        "--db",
        str(db_path),
        "--symbols",
        "BTCUSDC,ETHUSDC",
        "--market",
        "spot",
        "--interval",
        "1s",
        "--min-rows",
        "1",
        "--require-verified-checksum",
    ]
    assert entrypoint.main(arguments) == 2
    output = capsys.readouterr()
    assert "data-health: status=block symbols=2" in output.out
    assert "BTCUSDC ok rows=1" in output.out
    assert "ETHUSDC block rows=0" in output.out
    assert "warning: BTCUSDC superseded_archive_errors:1" in output.err
    assert "warning: ETHUSDC rows_below_min:0/1" in output.err


@pytest.mark.parametrize(
    ("opened", "expected"),
    [
        (1_767_225_600_123, "2026-01-01T00:00:00.123000Z"),
        (253_402_300_799_997, "9999-12-31T23:59:59.997000Z"),
        (2**63 - 1, ""),
    ],
)
def test_data_health_preserves_utc_precision_and_tolerates_unrenderable_clocks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    opened: int,
    expected: str,
) -> None:
    from simple_ai_trading.market_data import Candle
    from simple_ai_trading.market_store import MarketDataStore

    db_path = tmp_path / "market.sqlite"
    with MarketDataStore(db_path) as store:
        store.upsert_candles(
            "BTCUSDC", "spot", "1s", [Candle(opened, 100, 101, 99, 100, 1, opened)]
        )
    result = entrypoint.main(
        [
            "data-health",
            "--db",
            str(db_path),
            "--symbol",
            "BTCUSDC",
            "--market",
            "spot",
            "--interval",
            "1s",
            "--json",
        ]
    )
    assert result == 0
    (item,) = json.loads(capsys.readouterr().out)["items"]
    assert item["first_open_time"] == item["last_open_time"] == opened
    assert item["first_utc"] == item["last_utc"] == expected


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (None, "database_unavailable"),
        (b"unreadable sqlite data", "database_read_failed"),
    ],
)
def test_data_health_reports_an_unavailable_database_without_writing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    damage: bytes | None,
    reason: str,
) -> None:
    directory = tmp_path / "market data %"
    db_path = directory / "market.sqlite"
    if damage is not None:
        directory.mkdir()
        db_path.write_bytes(damage)
    args = [
        "data-health",
        "--db",
        str(db_path),
        "--symbol",
        "BTCUSDC",
        "--market",
        "spot",
        "--interval",
        "1m",
        "--json",
    ]
    assert entrypoint.main(args) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "block"
    assert result["reasons"] == [reason]
    assert result["items"] == []
    if damage is None:
        assert not directory.exists()
    else:
        assert db_path.read_bytes() == damage


def test_data_health_text_reports_a_missing_database(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "market.sqlite"
    assert entrypoint.main(["data-health", "--db", str(db_path)]) == 2
    result = capsys.readouterr()
    assert "data-health: status=block symbols=0" in result.out
    assert "warning: database_unavailable" in result.err
    assert not db_path.exists()


def test_cached_api_budget_runs_without_numerical_handlers(tmp_path: Path) -> None:
    from simple_ai_trading.market_store import MarketDataStore

    db_path = tmp_path / "market.sqlite"
    sample = {"status": "ok", "generated_at_ms": 1, "market_type": "spot", "lines": []}
    with MarketDataStore(db_path) as store:
        store.insert_api_rate_limit_snapshot("binance", "spot", sample, ts_ms=1)
    result = _run_without_numerical_handlers(
        "from simple_ai_trading.entrypoint import main\n"
        "raise SystemExit(main(sys.argv[2:]))\n",
        (
            "api-budget",
            "--db",
            str(db_path),
            "--market",
            "spot",
            "--cached-only",
            "--json",
        ),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == sample


def test_cached_api_budget_formats_an_unknown_sample(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "market.sqlite"
    args = ["api-budget", "--db", str(db_path), "--market", "spot", "--cached-only"]
    assert entrypoint.main(args) == 0
    result = capsys.readouterr()
    assert "status=unknown" in result.out
    assert "warning: no cached Binance rate-limit sample" in result.out
    assert result.err == ""
    assert not db_path.exists()


@pytest.mark.parametrize(
    ("has_receipt", "with_checksum"),
    [(False, False), (True, False), (True, True)],
    ids=["candles-only", "original-receipt", "verified-receipt"],
)
def test_data_health_preserves_a_legacy_market_database(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    has_receipt: bool,
    with_checksum: bool,
) -> None:
    import sqlite3
    from contextlib import closing

    db_path = tmp_path / "market data %.sqlite"
    url = "https://data.binance.vision/data/spot/daily/klines/BTCUSDC/1s/BTCUSDC-1s-2026-01-01.zip"
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.executescript(
            """
            CREATE TABLE candles (
                symbol TEXT, market_type TEXT, interval TEXT, open_time INTEGER
            );
            INSERT INTO candles VALUES ('BTCUSDC', 'spot', '1s', 1767225600000);
            """
        )
        if has_receipt:
            connection.execute(
                """
                CREATE TABLE archive_files (
                    url TEXT PRIMARY KEY, symbol TEXT, market_type TEXT, interval TEXT, period TEXT,
                    status TEXT, rows_inserted INTEGER, bytes_downloaded INTEGER, sha256 TEXT,
                    error TEXT, started_at_ms INTEGER, completed_at_ms INTEGER
                )
                """
            )
            connection.execute(
                "INSERT INTO archive_files VALUES (?, 'BTCUSDC', 'spot', '1s', '2026-01-01', "
                "'complete', 1, 123, ?, '', 10, 11)",
                (url, "a" * 64),
            )
        if with_checksum:
            connection.execute(
                "ALTER TABLE archive_files ADD COLUMN checksum_sha256 TEXT"
            )
            connection.execute(
                "ALTER TABLE archive_files ADD COLUMN checksum_status TEXT"
            )
            connection.execute(
                "UPDATE archive_files SET checksum_sha256=sha256, checksum_status='verified'"
            )
    original = db_path.read_bytes()
    options = [
        "data-health",
        "--db",
        str(db_path),
        "--symbol",
        "BTCUSDC",
        "--market",
        "spot",
        "--interval",
        "1s",
        "--json",
    ]
    if with_checksum:
        options.append("--require-verified-checksum")
    assert entrypoint.main(options) == 0
    payload = json.loads(capsys.readouterr().out)
    (item,) = payload["items"]
    assert item["rows"] == 1
    assert item["completed_verified_archive_count"] == int(with_checksum)
    assert item["verified_native_archive_rows"] == 0
    assert db_path.read_bytes() == original
    assert tuple(tmp_path.iterdir()) == (db_path,)


def test_cached_api_budget_preserves_a_legacy_database_without_a_cache_table(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sqlite3
    from contextlib import closing

    db_path = tmp_path / "market.sqlite"
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute("CREATE TABLE legacy_marker (clock_ms INTEGER)")
    original = db_path.read_bytes()
    args = [
        "api-budget",
        "--db",
        str(db_path),
        "--market",
        "spot",
        "--cached-only",
        "--json",
    ]
    assert entrypoint.main(args) == 0
    assert json.loads(capsys.readouterr().out) == {}
    assert db_path.read_bytes() == original
    assert tuple(tmp_path.iterdir()) == (db_path,)


def test_data_health_reads_committed_legacy_candles_during_a_wal_write(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sqlite3
    from contextlib import closing

    db_path = tmp_path / "market.sqlite"
    first = 1_767_225_600_000
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE candles (symbol TEXT, market_type TEXT, interval TEXT, open_time INTEGER)"
        )
        conn.execute(
            "INSERT INTO candles VALUES ('BTCUSDC', 'spot', '1s', ?)", (first,)
        )
        conn.commit()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("UPDATE candles SET open_time = ?", (first + 1000,))
            assert (
                entrypoint.main(
                    [
                        "data-health",
                        "--db",
                        str(db_path),
                        "--symbol",
                        "BTCUSDC",
                        "--market",
                        "spot",
                        "--interval",
                        "1s",
                        "--json",
                    ]
                )
                == 0
            )
            (item,) = json.loads(capsys.readouterr().out)["items"]
            assert item["first_open_time"] == first
            assert conn.in_transaction
        finally:
            conn.rollback()


def test_data_health_uses_the_same_window_for_candles_and_archive_receipts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from simple_ai_trading.api import Candle
    from simple_ai_trading.market_store import MarketDataStore

    db_path = tmp_path / "market.sqlite"
    first = 1_767_225_600_000
    second = first + 86_400_000
    series = dict(symbol="BTCUSDC", market_type="spot", interval="1s")
    candles = [
        Candle(opened, 100, 101, 99, 100, 1, opened + 999) for opened in (first, second)
    ]
    with MarketDataStore(db_path) as store:
        store.upsert_candles(**series, candles=candles)
        for date, state, checksum in (
            ("2026-01-01", "complete", "verified"),
            ("2026-01-02", "error", "mismatch"),
        ):
            url = f"https://example.test/kline-{date}.zip"
            assert store.begin_archive_file(url=url, period=date, **series)
            assert store.complete_archive_file(
                url=url,
                status=state,
                rows_inserted=1,
                bytes_downloaded=123,
                sha256="a" * 64,
                checksum_sha256="a" * 64,
                checksum_status=checksum,
            )
    arguments = [
        "data-health",
        "--db",
        str(db_path),
        "--symbol",
        "BTCUSDC",
        "--market",
        "spot",
        "--interval",
        "1s",
        "--min-rows",
        "1",
        "--require-verified-checksum",
        "--json",
    ]
    assert (
        entrypoint.main([*arguments, "--start-ms", str(first), "--end-ms", str(first)])
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    (verified,) = report["items"]
    assert report["requested_start_ms"] == report["requested_end_ms"] == first
    assert verified["rows"] == verified["expected_rows"] == 1
    assert verified["completed_verified_archive_count"] == 1
    assert verified["checksum_status_counts"] == {"verified": 1}

    assert (
        entrypoint.main(
            [*arguments, "--start-ms", str(second), "--end-ms", str(second)]
        )
        == 2
    )
    (blocked,) = json.loads(capsys.readouterr().out)["items"]
    assert blocked["rows"] == 1
    assert blocked["checksum_status_counts"] == {"mismatch": 1}
    assert "no_verified_archive_checksum" in blocked["reasons"]

    text_arguments = [argument for argument in arguments if argument != "--json"]
    assert entrypoint.main([*text_arguments, "--end-ms", str(first)]) == 0
    output = capsys.readouterr()
    assert f"requested candle opens start_ms=None end_ms={first}" in output.out
    assert "BTCUSDC ok rows=1" in output.out


def test_data_health_rejects_stored_candles_at_a_nonnative_product_interval(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from simple_ai_trading.market_data import Candle
    from simple_ai_trading.market_store import MarketDataStore

    db_path = tmp_path / "market.sqlite"
    opened = 1_767_225_600_000
    candle = Candle(opened, 100, 101, 99, 100, 1, opened + 999)
    with MarketDataStore(db_path) as store:
        for market in ("spot", "futures"):
            store.upsert_candles("BTCUSDC", market, "1s", [candle])
    original = db_path.read_bytes()
    args = [
        "data-health",
        "--db",
        str(db_path),
        "--symbol",
        "BTCUSDC",
        "--interval",
        "1s",
        "--json",
    ]

    assert entrypoint.main([*args, "--market", "spot"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"
    assert entrypoint.main([*args, "--market", "futures"]) == 2
    rejected = capsys.readouterr()
    assert "Interval '1s' is not supported on futures" in rejected.err
    assert rejected.out == ""
    assert db_path.read_bytes() == original


def test_data_health_rejects_an_unrecognized_saved_product(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from simple_ai_trading import market_health_cli
    from simple_ai_trading.types import RuntimeConfig

    path = tmp_path / "unopened.sqlite"
    monkeypatch.setattr(
        market_health_cli,
        "load_runtime",
        lambda: RuntimeConfig(market_type="retained-unknown"),
    )

    assert entrypoint.main(["data-health", "--db", str(path)]) == 2
    rejected = capsys.readouterr()
    assert "market must be spot or futures" in rejected.err
    assert rejected.out == ""
    assert not path.exists()


@pytest.mark.parametrize("option", ["--cached-only", "--refresh"])
def test_api_budget_rejects_an_unrecognized_saved_market_before_sampling(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    option: str,
) -> None:
    from simple_ai_trading import api_budget_cli, config

    profile = tmp_path / "runtime.json"
    profile.write_text('{"market_type": "retained-unknown"}', encoding="utf-8")
    original = profile.read_bytes()
    monkeypatch.setattr(config, "config_paths", lambda: {"runtime": profile})

    def unexpected_sample(*args, **kwargs):
        pytest.fail("an unsupported market reached budget sampling")

    monkeypatch.setattr(api_budget_cli, "read_api_budget_cache", unexpected_sample)
    monkeypatch.setattr(api_budget_cli, "_refresh_report", unexpected_sample)

    assert entrypoint.main(["api-budget", "--json", option]) == 2
    result = capsys.readouterr()
    assert result.err == "API budget: market must be spot or futures.\n"
    assert result.out == ""
    assert profile.read_bytes() == original


def test_data_health_rejects_reversed_window_before_opening_the_store(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "market.sqlite"
    result = entrypoint.main(
        ["data-health", "--db", str(db_path), "--start-ms", "2", "--end-ms", "1"]
    )
    assert result == 2
    assert "start-ms must be earlier than or equal to end-ms" in capsys.readouterr().err
    assert not db_path.exists()


@pytest.mark.parametrize(
    ("bound", "value"), [("--start-ms", -(2**63)), ("--end-ms", 2**63 - 1)]
)
def test_data_health_validates_monthly_window_before_opening_the_store(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bound: str,
    value: int,
) -> None:
    db_path = tmp_path / "market.sqlite"
    result = entrypoint.main(
        ["data-health", "--db", str(db_path), "--interval", "1M", bound, str(value)]
    )
    assert result == 2
    output = capsys.readouterr()
    assert (
        "monthly UTC timestamps must fall in Gregorian years 1 through 9999"
        in output.err
    )
    assert output.out == ""
    assert not db_path.exists()


def test_data_health_counts_only_monthly_slots_inside_the_window(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from simple_ai_trading.market_data import Candle
    from simple_ai_trading.market_store import MarketDataStore

    january_open = 1_767_225_600_000
    february_open = 1_769_904_000_000
    march_open = 1_772_323_200_000
    db_path = tmp_path / "market.sqlite"
    with MarketDataStore(db_path) as store:
        store.upsert_candles(
            "BTCUSDC",
            "spot",
            "1M",
            [
                Candle(january_open, 100, 101, 99, 100, 1, february_open - 1),
                Candle(
                    march_open, 100, 101, 99, 100, 1, march_open + 31 * 86_400_000 - 1
                ),
            ],
        )
    result = entrypoint.main(
        [
            "data-health",
            "--db",
            str(db_path),
            "--market",
            "spot",
            "--interval",
            "1M",
            "--symbol",
            "BTCUSDC",
            "--start-ms",
            str(january_open + 1),
            "--end-ms",
            str(march_open),
            "--json",
        ]
    )
    assert result == 2
    (item,) = json.loads(capsys.readouterr().out)["items"]
    assert item["first_open_time"] == item["last_open_time"] == march_open
    assert item["rows"] == item["gap_count"] == 1
    assert item["expected_rows"] == 2


def _run_without_numerical_handlers(
    code: str, arguments: tuple[str, ...] = ()
) -> subprocess.CompletedProcess[str]:
    package_root = Path(entrypoint.__file__).resolve().parents[1]
    bootstrap = """
import sys

sys.path.insert(0, sys.argv[1])
for name in (
    "numpy", "numba", "scipy", "torch", "py_clob_client_v2",
    "polymarket_client", "simple_ai_trading.cli",
    "simple_ai_trading.polymarket_round21_cli",
):
    sys.modules[name] = None
"""
    return subprocess.run(
        [sys.executable, "-I", "-c", bootstrap + code, str(package_root), *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (("--help",), "polymarket-live"),
        (("train", "--help"), "--epochs"),
        (("polymarket-live", "--help"), "--json"),
        (("polymarket-round21-fit-core", "-h"), "--compute-backend"),
    ],
)
def test_cli_help_skips_numerical_handlers(
    arguments: tuple[str, ...], expected: str
) -> None:
    result = _run_without_numerical_handlers(
        "from simple_ai_trading.entrypoint import main\n"
        "raise SystemExit(main(sys.argv[2:]))\n",
        arguments,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("usage:")
    assert expected in result.stdout


@pytest.mark.parametrize("arguments", [(), ("menu",)])
@pytest.mark.parametrize("terminal", ["noninteractive", "without_ansi"])
def test_menu_checks_terminal_before_loading_execution_or_tui(arguments, terminal):
    result = _run_without_numerical_handlers(
        """
for name in ("requests", "textual", "simple_ai_trading.api", "simple_ai_trading.tui"):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
if sys.argv[2] == "without_ansi":
    from simple_ai_trading import style
    sys.stdin.isatty = sys.stdout.isatty = lambda: True
    style.supports_ansi_terminal = lambda _stream: False
raise SystemExit(main(sys.argv[3:]))
""",
        (terminal, *arguments),
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    if terminal == "noninteractive":
        assert result.stderr == "Interactive console requires a real terminal (TTY).\n"
    else:
        assert result.stderr == (
            "Interactive console needs ANSI/virtual-terminal support. "
            "Use Windows Terminal, or run `simple-ai-trading shell` for the plain fallback.\n"
        )


def test_plain_shell_routes_local_commands_without_training_or_venue_clients(tmp_path):
    report_dir = tmp_path / "data" / "backtests"
    report_dir.mkdir(parents=True)
    (report_dir / "backtest_02.json").write_text(
        '{"request":{"tag":"local-report"},"finished_at_ms":1000}', encoding="utf-8"
    )
    (report_dir / "backtest_03.json").write_text("[]", encoding="utf-8")
    result = _run_without_numerical_handlers(
        r"""
from io import StringIO
import os
from pathlib import Path

for name in (
    "requests", "textual", "simple_ai_trading.api", "simple_ai_trading.tui",
    "simple_ai_trading.autonomous", "simple_ai_trading.backtest_panel",
    "simple_ai_trading.backtest", "simple_ai_trading.financial_sanity",
):
    sys.modules[name] = None
profile = Path(sys.argv[2])
os.chdir(profile)
os.environ.pop("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", None)
sys.stdin = StringIO(
    '/intervals futures\n/backtests\n/objectives\nobjectives\n'
    'recover-close --list-pending --data-dir "missing profile 100%" --json\n'
    '/quit\n'
)
from simple_ai_trading.entrypoint import main
raise SystemExit(main(["shell"]))
""",
        (str(tmp_path),),
    )
    assert result.returncode == 2, result.stderr
    assert "futures: 1m, 3m, 5m" in result.stdout
    assert "local-report" in result.stdout
    assert result.stdout.count("Prioritize capital preservation") == 2
    assert "backtest_03.json" not in result.stdout
    unavailable = json.loads(result.stderr)
    assert unavailable["action"] == "list_pending"
    assert unavailable["account_queried"] is False
    assert not (tmp_path / "missing profile 100%").exists()


@pytest.mark.parametrize(
    ("command", "action", "result_code"),
    [
        ("polymarket-live", "status", 0),
        ("capital-policy", "inspect", 2),
    ],
)
def test_local_registered_commands_skip_unavailable_numerical_handlers(
    tmp_path, command, action, result_code
):
    profile = tmp_path / "unconfigured profile 100%"
    selection = (
        ("--ledger", str(profile / "orders.json"))
        if command == "polymarket-live"
        else ("--data-dir", str(profile))
    )
    result = _run_without_numerical_handlers(
        "from simple_ai_trading.entrypoint import main\n"
        "raise SystemExit(main(sys.argv[2:]))\n",
        (command, "--action", action, *selection, "--json"),
    )
    assert result.returncode == result_code, result.stderr
    body = json.loads(result.stdout or result.stderr)
    assert body["action"] == action
    assert not body.get("order_submitted", False)
    assert not profile.exists()


@pytest.mark.parametrize("as_json", [False, True])
def test_coordinator_remains_readable_without_numerical_handlers(
    tmp_path, as_json
) -> None:
    profile = tmp_path / "existing profile 100%"
    profile.mkdir()
    ledger = profile / "ledger.json"
    damaged = b'["incomplete close"]'
    ledger.write_bytes(damaged)
    model = tmp_path / "model.json"
    model.write_text("{}", encoding="utf-8")
    code = """
from types import SimpleNamespace
from simple_ai_trading import coordinator, entrypoint
from simple_ai_trading.types import RuntimeConfig, StrategyConfig
coordinator.load_runtime = lambda: RuntimeConfig(dry_run=True, ai_enabled=False)
coordinator.load_strategy = StrategyConfig
coordinator.detect_ai_capabilities = lambda _: SimpleNamespace(
    ok=False, messages=(), warnings=(), model="synthetic", gpu_vendor="",
    model_parameters_b=0,
)
raise SystemExit(entrypoint.main(sys.argv[2:]))
"""
    arguments = ("coordinator", "--positions-root", str(profile), "--model", str(model))
    if as_json:
        arguments += ("--json",)
    result = _run_without_numerical_handlers(code, arguments)

    assert result.returncode == 0, result.stderr
    if as_json:
        body = json.loads(result.stdout)
        assert body["heartbeats"]["learning"]["status"] == "unavailable"
        assert body["heartbeats"]["risk"]["ok"]
    else:
        assert "[unavailable] learning:" in result.stdout
        assert "[ok] risk:" in result.stdout
    assert ledger.read_bytes() == damaged
    assert not (profile / "learning_feedback.json").exists()


def test_native_command_metadata_skips_numerical_handlers() -> None:
    result = _run_without_numerical_handlers(
        "from simple_ai_trading.command_contract import command_names\n"
        "assert 'polymarket-live' in command_names()\n"
        "assert 'polymarket-round21-fit-core' in command_names()\n"
    )
    assert result.returncode == 0, result.stderr


def test_deferred_parser_resolves_handlers_at_execution(monkeypatch) -> None:
    from simple_ai_trading import objective

    args = entrypoint._parse_args(["objectives"])

    def objective_handler(selected):
        assert selected is args
        return 7

    monkeypatch.setattr(objective, "command_objectives", objective_handler)
    assert args.func(args) == 7


def test_configuration_status_is_local_and_redacts_credentials(
    tmp_path, monkeypatch, capsys
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
os.environ["HOME"] = sys.argv[2]
sys.modules["simple_ai_trading.autonomous_operator_cli"] = None
from simple_ai_trading import entrypoint
from simple_ai_trading.config import save_runtime
from simple_ai_trading.types import RuntimeConfig
save_runtime(RuntimeConfig(api_key="synthetic-key", api_secret="synthetic-secret"))
raise SystemExit(entrypoint.main(["status"]))
""",
        (str(tmp_path),),
    )

    assert result.returncode == 0, result.stderr
    body = json.loads(result.stdout)
    assert body["runtime"]["api_key"] == "<redacted>"
    assert body["runtime"]["api_secret"] == "<redacted>"
    assert "synthetic-" not in result.stdout
    assert "risk_level" in body["strategy"]

    monkeypatch.setenv("HOME", str(tmp_path))
    assert entrypoint.main(["status"]) == 0
    assert capsys.readouterr().out == result.stdout


@pytest.mark.parametrize(
    "arguments",
    [("--paper",), ("--paper", "--model", "absent-model.json")],
)
def test_risk_policy_without_model_evidence_skips_accelerator_and_model_modules(
    tmp_path, arguments
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
from pathlib import Path
os.environ["HOME"] = sys.argv[2]
os.chdir(Path(sys.argv[2]))
sys.modules["simple_ai_trading.model"] = None
sys.modules["simple_ai_trading.model_readiness"] = None
from simple_ai_trading import entrypoint, risk_workflows
from simple_ai_trading.config import save_runtime
from simple_ai_trading.types import RuntimeConfig
save_runtime(RuntimeConfig(compute_backend="auto"))
def unexpected_probe(_backend):
    raise AssertionError("configuration-only risk must not probe accelerators")
risk_workflows.resolve_backend = unexpected_probe
raise SystemExit(entrypoint.main(["risk", "--json", *sys.argv[3:]]))
""",
        (str(tmp_path), *arguments),
    )

    assert result.returncode == 0, result.stderr
    body = json.loads(result.stdout)
    assert body["effective_dry_run"] is True
    assert body["allowed"] is True
    assert body["checks"]


@pytest.mark.parametrize(
    "arguments",
    [("status",), ("status", "--compact"), ("risk", "--paper", "--json"), ("compute",)],
)
def test_invalid_saved_configuration_has_a_bounded_diagnostic(
    tmp_path, arguments, monkeypatch, capsys
):
    profile = tmp_path / ".config" / "simple_ai_trading"
    profile.mkdir(parents=True)
    path = profile / "runtime.json"
    original = b'{"compute_backend":"synthetic-invalid-token"}'
    path.write_bytes(original)

    result = _run_without_numerical_handlers(
        """
import os
os.environ["HOME"] = sys.argv[2]
os.environ.pop("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", None)
from pathlib import Path
os.chdir(Path(sys.argv[2]))
from simple_ai_trading.entrypoint import main
raise SystemExit(main(sys.argv[3:]))
""",
        (str(tmp_path), *arguments),
    )

    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert result.stderr == "Local configuration is unavailable.\n"
    assert path.read_bytes() == original

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR", raising=False)
    assert entrypoint.main(list(arguments)) == 2
    captured = capsys.readouterr()
    assert captured.out == result.stdout
    assert captured.err == result.stderr


@pytest.mark.parametrize("save_backend", [False, True])
def test_cpu_compute_setting_skips_numerical_handlers(
    tmp_path, save_backend, monkeypatch, capsys
):
    profile = tmp_path / ".config" / "simple_ai_trading"
    profile.mkdir(parents=True)
    path = profile / "runtime.json"
    original = b'{"compute_backend":"cpu","ai_enabled":true}'
    path.write_bytes(original)

    result = _run_without_numerical_handlers(
        """
import os
os.environ["HOME"] = sys.argv[2]
from simple_ai_trading.entrypoint import main
raise SystemExit(main(sys.argv[3:]))
""",
        (str(tmp_path), "compute", *(("--backend", "cpu") if save_backend else ())),
    )

    assert result.returncode == 0, result.stderr
    assert "requested=cpu compute=cpu device=cpu" in result.stdout
    if save_backend:
        config = json.loads(path.read_bytes())
        assert config["compute_backend"] == "cpu"
        assert config["ai_enabled"] is False
    else:
        assert path.read_bytes() == original

    path.write_bytes(original)
    monkeypatch.setenv("HOME", str(tmp_path))
    arguments = ["compute", "--backend", "cpu"] if save_backend else ["compute"]
    assert entrypoint.main(arguments) == 0
    captured = capsys.readouterr()
    assert captured.out == result.stdout
    assert captured.err == result.stderr


@pytest.mark.parametrize(
    "original",
    [b'{"api_key":"retained-value",', b'["legacy-invalid-runtime"]', b"\xff"],
    ids=["incomplete-json", "nonobject-json", "invalid-utf8"],
)
def test_compute_setting_preserves_an_unreadable_runtime_profile(
    tmp_path, capsys, original
):
    from simple_ai_trading.types import config_paths

    path = config_paths()["runtime"]
    path.parent.mkdir(parents=True)
    path.write_bytes(original)

    assert entrypoint.main(["compute", "--backend", "cpu"]) == 2

    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "Local configuration is unavailable.\n"
    assert path.read_bytes() == original


def test_compute_setting_creates_a_fresh_runtime_profile(capsys):
    from simple_ai_trading.types import config_paths

    path = config_paths()["runtime"]
    assert not path.exists()

    assert entrypoint.main(["compute", "--backend", "cpu"]) == 0

    output = capsys.readouterr()
    assert "requested=cpu compute=cpu device=cpu" in output.out
    assert "AI features disabled" in output.err
    saved = json.loads(path.read_bytes())
    assert saved["compute_backend"] == "cpu"
    assert saved["ai_enabled"] is False


def test_compute_setting_reports_only_completed_writes(capsys):
    from simple_ai_trading.compute_cli import command_compute
    from simple_ai_trading.types import RuntimeConfig

    def reject_save(_runtime):
        raise PermissionError("synthetic profile write denied")

    result = command_compute(
        SimpleNamespace(backend="cpu"),
        load_runtime_fn=lambda: RuntimeConfig(compute_backend="cpu", ai_enabled=True),
        save_runtime_fn=reject_save,
    )

    assert result == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "Compute backend could not be saved.\n"


def test_compute_setting_refuses_an_unavailable_accelerator(capsys):
    from simple_ai_trading.compute import BackendInfo
    from simple_ai_trading.compute_cli import command_compute
    from simple_ai_trading.types import RuntimeConfig

    def unexpected_save(_runtime):
        pytest.fail("unavailable resource must not be saved")

    result = command_compute(
        SimpleNamespace(backend="cuda"),
        load_runtime_fn=lambda: RuntimeConfig(compute_backend="cpu"),
        save_runtime_fn=unexpected_save,
        resolve_backend_fn=lambda requested: BackendInfo(
            requested, "cpu", "cpu", "test", "synthetic accelerator unavailable"
        ),
    )
    assert result == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "synthetic accelerator unavailable" in output.err


def test_runtime_entrypoint_rejects_stale_installed_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale = SimpleNamespace(
        entry_points=(
            SimpleNamespace(
                group="console_scripts",
                name="simple-ai-trading",
                value="simple_ai_trading.cli:main",
            ),
        )
    )
    monkeypatch.setattr(metadata, "distribution", lambda _name: stale)

    with pytest.raises(RuntimeError, match="installed console entry point mismatch"):
        verifier.verify_runtime_entrypoint(_repository())


def test_runtime_entrypoint_rejects_different_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[project]\n"
        'name = "simple-ai-trading"\n'
        "[project.scripts]\n"
        'simple-ai-trading = "simple_ai_trading.entrypoint:main"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        verifier,
        "_installed_entrypoints",
        lambda: ("simple_ai_trading.entrypoint:main",),
    )

    with pytest.raises(RuntimeError, match="resolves a different checkout"):
        verifier.verify_runtime_entrypoint(tmp_path)


def test_runtime_entrypoint_rejects_missing_required_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verifier, "_registered_commands", lambda _parser: ())

    with pytest.raises(RuntimeError, match="does not register required command"):
        verifier.verify_runtime_entrypoint(_repository())


@pytest.mark.parametrize(
    ("return_code", "stdout", "expected"),
    (
        (5, "", "launcher help failed"),
        (0, "usage: simple-ai-trading", "launcher help omits required command"),
        (
            0,
            "usage: simple-ai-trading polymarket-live",
            "launcher help differs from the source command contract",
        ),
    ),
)
def test_runtime_entrypoint_rejects_broken_launcher(
    return_code: int,
    stdout: str,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verifier, "_launcher_path", lambda: Path(__file__))
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=return_code,
            stdout=stdout,
        ),
    )

    with pytest.raises(RuntimeError, match=expected):
        verifier.verify_runtime_entrypoint(_repository())


def test_runtime_entrypoint_accepts_launcher_help_with_formatting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLUMNS", "60")
    source_help = entrypoint._build_parser().format_help()
    colorized = "\x1b[32m" + "\n".join(source_help.split()) + "\x1b[0m\n"
    monkeypatch.setattr(verifier, "_launcher_path", lambda: Path(__file__))

    def run(*_args, env, **_kwargs):
        assert env["COLUMNS"] == "60"
        return SimpleNamespace(returncode=0, stdout=colorized)

    monkeypatch.setattr(subprocess, "run", run)
    assert verifier.verify_runtime_entrypoint(_repository())["verified"] is True


def test_runtime_entrypoint_main_reports_launcher_timeout(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _timeout(_repository: Path) -> dict[str, object]:
        raise subprocess.TimeoutExpired("simple-ai-trading", 20)

    monkeypatch.setattr(verifier, "verify_runtime_entrypoint", _timeout)

    assert verifier.main(["--repository", str(_repository())]) == 1
    assert "runtime entry-point verification failed" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "action"),
    [
        ("recover-open", "inspect"),
        ("recover-close", "inspect"),
        ("recover-close", "list_pending"),
    ],
)
def test_owned_recovery_reads_do_not_load_strategy_handlers_or_http_clients(
    tmp_path, enrolled_binance_runtime, command, action
):
    from test_binance_close_application import CLIENT_ID, stage as stage_close
    from test_binance_open_application import _stage as stage_open

    profile = tmp_path / "original profile 100%"
    if command == "recover-open":
        store, position, _, _ = stage_open(
            profile, enrolled_binance_runtime, filled=True
        )
        selected_id = position.open_client_order_id
        options = ()
    else:
        store, _, _ = stage_close(profile, enrolled_binance_runtime)
        selected_id = CLIENT_ID
        options = (
            ("--list-pending",)
            if action == "list_pending"
            else ("--client-order-id", selected_id)
        )
    journal = store.opening_intents.path
    before = journal.read_bytes()
    result = _run_without_numerical_handlers(
        """
for name in (
    "simple_ai_trading.api", "simple_ai_trading.owned_http_process",
    "requests", "httpx",
):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
raise SystemExit(main(sys.argv[2:]))
""",
        (command, "--data-dir", str(profile), "--json", *options),
    )
    assert result.returncode == 0, result.stderr
    body = json.loads(result.stdout)
    assert body["action"] == action
    assert body["account_queried"] is False
    assert body["order_submitted"] is False
    assert body["rearmed"] is False
    if action == "list_pending":
        assert body["pending_client_order_ids"] == [selected_id]
    else:
        assert body["client_order_id"] == selected_id
        assert body["retained_evidence"] is True
        assert len(body["recovery_sha256"]) == 64
    assert journal.read_bytes() == before


@pytest.mark.parametrize("as_json", [False, True])
def test_model_blueprint_does_not_load_numerical_handlers(as_json: bool) -> None:
    from simple_ai_trading.model_blueprint import dumps_blueprint, render_blueprint

    arguments = ("model-blueprint", "--risk-level", "regular", "--implemented-only")
    render = render_blueprint
    if as_json:
        arguments += ("--json",)
        render = dumps_blueprint
    result = _run_without_numerical_handlers(
        "from simple_ai_trading.entrypoint import main\n"
        "raise SystemExit(main(sys.argv[2:]))\n",
        arguments,
    )

    assert result.returncode == 0, result.stderr
    expected = render(risk_level="regular", include_research=False)
    assert result.stdout == expected + "\n"
    assert result.stderr == ""


def test_positions_report_does_not_load_strategy_handlers(tmp_path):
    from simple_ai_trading.positions import OpenPosition, PositionsStore

    profile = tmp_path / "original profile 100%"
    store = PositionsStore(profile)
    store.record_open(
        OpenPosition(
            id="paper-report",
            symbol="ETHUSDC",
            market_type="spot",
            side="LONG",
            qty=1,
            entry_price=100,
            leverage=1,
            opened_at_ms=1,
            notional=100,
        )
    )
    before = store.open_path.read_bytes()
    result = _run_without_numerical_handlers(
        "from simple_ai_trading.entrypoint import main\n"
        "raise SystemExit(main(sys.argv[2:]))\n",
        ("positions", "--data-dir", str(profile), "--stats", "--learning"),
    )
    assert result.returncode == 0, result.stderr
    assert "paper-report" in result.stdout
    assert "Open positions : 1" in result.stdout
    assert store.open_path.read_bytes() == before


def test_local_close_guard_does_not_load_strategy_handlers(tmp_path):
    from simple_ai_trading.positions import OpenPosition, PositionsStore

    profile = tmp_path / "original profile 100%"
    store = PositionsStore(profile)
    store.record_open(
        OpenPosition(
            id="paper-target",
            symbol="ETHUSDC",
            market_type="spot",
            side="LONG",
            qty=1,
            entry_price=100,
            leverage=1,
            opened_at_ms=1,
            notional=100,
        )
    )
    before = store.open_path.read_bytes()
    result = _run_without_numerical_handlers(
        "from simple_ai_trading.entrypoint import main\n"
        "raise SystemExit(main(sys.argv[2:]))\n",
        ("close", "paper-target", "--data-dir", str(profile)),
    )
    assert result.returncode == 2, result.stderr
    assert "refusing local-ledger erasure for position paper-target" in result.stderr
    assert store.open_path.read_bytes() == before


@pytest.mark.parametrize("action", ["status", "inspect-storage"])
def test_paired_spot_local_commands_do_not_load_strategy_handlers(
    tmp_path, enrolled_binance_runtime, action
):
    from simple_ai_trading.binance_spot_roundtrip_intents import SpotRoundtripJournal
    from simple_ai_trading.positions import PositionsStore
    from test_spot_roundtrip_intents import SCOPE, request

    profile = tmp_path / "original profile 100%"
    store = PositionsStore(profile)
    control = enrolled_binance_runtime(store, SCOPE, start=False).control
    intent = request()
    SpotRoundtripJournal(store.opening_intents).prepare(
        intent, scope=SCOPE, create=False
    )
    before = store.opening_intents.path.read_bytes()
    runtime = control.snapshot()
    result = _run_without_numerical_handlers(
        "from simple_ai_trading.entrypoint import main\n"
        "raise SystemExit(main(sys.argv[2:]))\n",
        ("spot-roundtrip", "--action", action, "--data-dir", str(profile)),
    )
    assert result.returncode == 0, result.stderr
    body = json.loads(result.stdout)
    assert body["new_exposure_authorized"] is False
    assert body["grants_runtime_authority"] is False
    if action == "status":
        assert body["operation_id"] == intent.operation_id
        assert body["phase"] == "FIRST_UNKNOWN"
        assert body["execution_scope_sha256"] == SCOPE.digest()
    else:
        assert body["journal_exists"] is True
        assert len(body["journal_snapshot_sha256"]) == 64
    assert store.opening_intents.path.read_bytes() == before
    assert control.snapshot() == runtime


def test_paired_spot_deferred_execute_uses_configured_admission(
    tmp_path, monkeypatch, capsys
):
    from simple_ai_trading import config
    from simple_ai_trading.types import RuntimeConfig

    calls = []

    def load():
        calls.append("configuration")
        return RuntimeConfig()

    monkeypatch.setattr(config, "load_runtime", load)
    profile = tmp_path / "uncreated profile 100%"
    assert entrypoint.main(["spot-roundtrip", "--data-dir", str(profile)]) == 2
    outcome = json.loads(capsys.readouterr().err)
    assert outcome["action"] == "execute"
    assert "Pass --yes" in outcome["error"]
    assert calls == ["configuration"]
    assert not profile.exists()


def test_paper_recovery_reports_without_importing_the_binance_http_client(tmp_path):
    result = _run_without_numerical_handlers(
        """
from contextlib import closing
from pathlib import Path
import duckdb
sys.modules["simple_ai_trading.api"] = None

from simple_ai_trading import entrypoint
from simple_ai_trading.paper_execution import PaperOrderJournal

profile = Path(sys.argv[2])
with closing(duckdb.connect(str(profile / "paper_execution.duckdb"))) as connection:
    PaperOrderJournal(connection)
raise SystemExit(entrypoint.main([
    "positions", "--data-dir", str(profile), "--paper-recovery", "futures",
]))
""",
        (str(tmp_path),),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "consistent"


def test_local_runtime_and_native_contract_discover_polymarket_without_http_clients(
    tmp_path,
):
    from simple_ai_trading.command_contract import command_contract_digest

    result = _run_without_numerical_handlers(
        """
from contextlib import closing
from pathlib import Path
import duckdb
for name in (
    "simple_ai_trading.api", "simple_ai_trading.polymarket_live_cli",
    "simple_ai_trading.polymarket_live_v2", "requests", "httpx",
):
    sys.modules[name] = None

from simple_ai_trading import entrypoint
from simple_ai_trading.command_contract import command_contract_digest
from simple_ai_trading.paper_execution import PaperOrderJournal

assert command_contract_digest() == sys.argv[3]
profile = Path(sys.argv[2])
with closing(duckdb.connect(str(profile / "paper_execution.duckdb"))) as connection:
    PaperOrderJournal(connection)
raise SystemExit(entrypoint.main([
    "positions", "--data-dir", str(profile), "--paper-recovery", "futures",
]))
""",
        (str(tmp_path), command_contract_digest()),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "consistent"


def test_polymarket_local_status_does_not_import_authenticated_runtime(tmp_path):
    result = _run_without_numerical_handlers(
        """
from pathlib import Path
for name in (
    "simple_ai_trading.api", "simple_ai_trading.polymarket_live_cli",
    "simple_ai_trading.polymarket_live_v2", "requests", "httpx",
):
    sys.modules[name] = None

from simple_ai_trading import entrypoint

ledger = Path(sys.argv[2]) / "missing.sqlite3"
raise SystemExit(entrypoint.main([
    "polymarket-live", "--action", "status", "--ledger", str(ledger), "--json",
]))
""",
        (str(tmp_path),),
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["ledger_exists"] is False
    assert report["runtime_state"] == "unconfigured"
    assert not (tmp_path / "missing.sqlite3").exists()


def test_polymarket_local_enrollment_and_inspection_share_the_original_profile(
    tmp_path,
):
    result = _run_without_numerical_handlers(
        """
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
for name in (
    "simple_ai_trading.api", "simple_ai_trading.polymarket_live_cli",
    "simple_ai_trading.polymarket_live_v2", "requests", "httpx",
):
    sys.modules[name] = None

from simple_ai_trading import entrypoint

ledger = Path(sys.argv[2]) / "profile with spaces" / "ownership.sqlite3"

def local(action):
    output = StringIO()
    with redirect_stdout(output):
        assert entrypoint.main([
            "polymarket-live", "--action", action, "--ledger", str(ledger), "--json",
        ]) == 0
    result = json.loads(output.getvalue())
    assert result["action"] == action
    return result["runtime_control"]

assert local("enroll-control")["state"] in {"stopped", "stop_requested"}
inspected = local("inspect-control")
assert inspected["enrollment_exists"]
assert inspected["control_record_sha256"]
assert inspected["new_exposure_authorized"] is False
""",
        (str(tmp_path),),
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("damaged_profile", ["none", "runtime", "strategy"])
def test_audit_invalid_local_input_without_numerical_handlers(
    tmp_path: Path, damaged_profile: str
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
from pathlib import Path
from simple_ai_trading.entrypoint import main
from simple_ai_trading.types import config_paths
os.environ["HOME"] = sys.argv[2]
if sys.argv[3] != "none":
    path = config_paths()[sys.argv[3]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[]", encoding="utf-8")
raise SystemExit(main(["audit", "--input", str(Path(sys.argv[2]) / "missing.json")]))
""",
        (str(tmp_path), str(damaged_profile)),
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    expected = (
        "Local configuration is unavailable."
        if damaged_profile != "none"
        else "Audit data load failed"
    )
    assert expected in result.stderr


def test_audit_reads_actual_local_input_without_general_cli(tmp_path: Path) -> None:
    package_root = Path(entrypoint.__file__).resolve().parents[1]
    candle_path = tmp_path / "candles.json"
    candle_path.write_text(
        json.dumps(
            [
                {
                    "open_time": index * 60_000,
                    "close_time": (index + 1) * 60_000 - 1,
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.0,
                    "volume": 1.0,
                }
                for index in range(180)
            ]
        ),
        encoding="utf-8",
    )
    code = """
import os
import sys
sys.path.insert(0, sys.argv[1])
os.environ["HOME"] = sys.argv[2]
sys.modules["simple_ai_trading.cli"] = None
from simple_ai_trading.config import save_runtime
from simple_ai_trading.types import RuntimeConfig
from simple_ai_trading.entrypoint import main
import requests
def no_request(*args, **kwargs):
    raise AssertionError("a local readiness audit must not use a venue")
requests.Session.request = no_request
save_runtime(RuntimeConfig(interval="1m"))
raise SystemExit(main(sys.argv[3:]))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            code,
            str(package_root),
            str(tmp_path),
            "audit",
            "--input",
            str(candle_path),
            "--model",
            str(tmp_path / "missing.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 2, result.stderr
    assert result.stderr == ""
    assert "[ok] configured interval: 1m" in result.stdout
    assert "[fix] model artifact: missing" in result.stdout


def test_capture_invalid_window_without_numerical_or_transport_handlers(
    tmp_path: Path,
) -> None:
    output = tmp_path / "capture"
    result = _run_without_numerical_handlers(
        """
for name in ("simple_ai_trading.microstructure_data", "requests", "websockets"):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
raise SystemExit(main(sys.argv[2:]))
""",
        (
            "microstructure-capture",
            "--symbols",
            "BTCUSDT",
            "--timeout",
            "nan",
            "--output-root",
            str(output),
            "--no-convert",
        ),
    )
    assert result.returncode == 2, result.stderr
    assert "timeout_seconds must be finite and positive" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("profile", ["none", "runtime", "strategy"])
def test_doctor_missing_files_without_numerical_handlers(
    tmp_path: Path, profile: str
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
from pathlib import Path
from simple_ai_trading.entrypoint import main
from simple_ai_trading.types import config_paths
os.environ["HOME"] = sys.argv[2]
if sys.argv[3] != "none":
    p = config_paths()[sys.argv[3]]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("[]", encoding="utf-8")
raise SystemExit(main(["doctor", "--input", str(Path(sys.argv[2]) / "missing.json"), "--model", str(Path(sys.argv[2]) / "missing-model.json")]))
""",
        (str(tmp_path), profile),
    )
    assert result.returncode == 2, result.stderr
    assert result.stderr == ""
    if profile == "none":
        assert "[fix] training data: missing" in result.stdout
        assert "[fix] model artifact: missing" in result.stdout
    else:
        assert "[fix] local configuration: unavailable" in result.stdout


@pytest.mark.parametrize("count", [50, 180])
def test_doctor_actual_standard_model_without_general_cli(
    tmp_path: Path, count: int
) -> None:
    from simple_ai_trading.features import feature_signature, make_rows
    from simple_ai_trading.market_data import Candle
    from simple_ai_trading.model import TrainedModel, serialize_model
    from simple_ai_trading.types import StrategyConfig

    package_root = Path(entrypoint.__file__).resolve().parents[1]
    candles = [
        Candle(
            i * 60_000,
            100 + i * 0.01,
            101 + i * 0.01,
            99 + i * 0.01,
            100 + i * 0.01,
            1,
            (i + 1) * 60_000 - 1,
        )
        for i in range(180)
    ]
    from dataclasses import asdict

    strategy = StrategyConfig()
    rows = make_rows(
        candles,
        *strategy.feature_windows,
        label_threshold=strategy.label_threshold,
        enabled_features=strategy.enabled_features,
    )
    dim = len(rows[0].features)
    artifact = tmp_path / "model.json"
    serialize_model(
        TrainedModel(
            weights=[0.0] * dim,
            bias=0.0,
            feature_dim=dim,
            epochs=1,
            feature_means=list(rows[0].features),
            feature_stds=[1000.0] * dim,
            feature_signature=feature_signature(
                *strategy.feature_windows,
                strategy.label_threshold,
                feature_version=strategy.feature_version,
                enabled_features=strategy.enabled_features,
            ),
        ),
        artifact,
    )
    data = tmp_path / "candles.json"
    data.write_text(
        json.dumps([asdict(candle) for candle in candles[:count]]), encoding="utf-8"
    )
    code = """
import os
import sys
sys.path.insert(0, sys.argv[1])
os.environ["HOME"] = sys.argv[2]
sys.modules["simple_ai_trading.cli"] = None
from simple_ai_trading.config import save_runtime
from simple_ai_trading.types import RuntimeConfig
from simple_ai_trading.entrypoint import main
import requests
def no_request(*args, **kwargs):
    raise AssertionError("local doctor must not use a venue")
requests.Session.request = no_request
save_runtime(RuntimeConfig(interval="1m"))
raise SystemExit(main(sys.argv[3:]))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            code,
            str(package_root),
            str(tmp_path),
            "doctor",
            "--input",
            str(data),
            "--model",
            str(artifact),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == (0 if count == 180 else 2), result.stderr
    assert result.stderr == ""
    assert "[ok] model artifact:" in result.stdout
    if count == 180:
        assert "[ok] feature drift:" in result.stdout
    else:
        assert (
            "[fix] feature drift: no model-compatible feature rows available"
            in result.stdout
        )


@pytest.mark.parametrize("doctor", [False, True])
def test_report_reads_local_dashboard_without_numerical_or_transport_handlers(
    tmp_path: Path, doctor: bool
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
from pathlib import Path
for name in ("requests", "websockets", "simple_ai_trading.api"):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
os.environ["HOME"] = sys.argv[2]
os.chdir(sys.argv[2])
root = Path("data")
root.mkdir()
(root / "fixture.json").write_text('{"command":"backtest","symbol":"BTCUSDC"}', encoding="utf-8")
raise SystemExit(main(sys.argv[3:]))
""",
        (str(tmp_path), "report", "--doctor" if doctor else "--no-doctor"),
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert "fixture.json command=backtest symbol=BTCUSDC" in result.stdout
    assert ("Readiness report (fix)" in result.stdout) is doctor


def test_report_rejects_damaged_profile_without_numerical_handlers(
    tmp_path: Path,
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
from simple_ai_trading.types import config_paths
from simple_ai_trading.entrypoint import main
os.environ["HOME"] = sys.argv[2]
path = config_paths()["runtime"]
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text("[]", encoding="utf-8")
raise SystemExit(main(["report", "--no-doctor"]))
""",
        (str(tmp_path),),
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert "Local configuration is unavailable" in result.stderr


@pytest.mark.parametrize("symbols", ["!", "ETHUSDC,!"])
def test_universe_rejects_invalid_identity_without_transport_or_numerical_handlers(
    tmp_path: Path, symbols: str
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
for name in ("simple_ai_trading.api", "requests", "simple_ai_trading.market_universe"):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
os.environ["HOME"] = sys.argv[2]
raise SystemExit(main(sys.argv[3:]))
""",
        (str(tmp_path), "universe", "--symbols", symbols, "--json"),
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert "valid requested symbols" in result.stderr


def test_source_grades_rejects_invalid_window_without_numerical_or_provider_handlers(
    tmp_path: Path,
) -> None:
    db = tmp_path / "grades.sqlite"
    result = _run_without_numerical_handlers(
        """
import os
for name in ("requests", "simple_ai_trading.external_signals", "simple_ai_trading.source_grading"):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
os.environ["HOME"] = sys.argv[2]
raise SystemExit(main(sys.argv[3:]))
""",
        (
            str(tmp_path),
            "source-grades",
            "--db",
            str(db),
            "--window-hours",
            "0",
            "--no-ollama",
        ),
    )
    assert result.returncode == 2, result.stderr
    assert "source grading window must be finite and positive" in result.stderr
    assert not db.exists()


def test_source_grades_runs_heuristic_without_numerical_or_provider_handlers(
    tmp_path: Path,
) -> None:
    import time

    from simple_ai_trading.telemetry_store import TradingTelemetryStore

    db = tmp_path / "grades.sqlite"
    with TradingTelemetryStore(db) as store:
        store.record_observation(
            kind="external_signal_component",
            source="fixture",
            payload={},
            observed_at_ms=int(time.time() * 1000),
            horizon="medium",
            score=0.2,
            confidence=0.5,
        )
    result = _run_without_numerical_handlers(
        """
import os
for name in ("requests", "simple_ai_trading.external_signals"):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
os.environ["HOME"] = sys.argv[2]
raise SystemExit(main(sys.argv[3:]))
""",
        (
            str(tmp_path),
            "source-grades",
            "--db",
            str(db),
            "--window-hours",
            "1",
            "--no-ollama",
            "--json",
        ),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ai_status"] == "disabled"
    assert payload["graded_sources"] == 1
    with TradingTelemetryStore(db) as store:
        assert store.recent_grades()[0].asdict() == payload["grades"][0]


def test_strategy_local_update_without_numerical_or_transport_handlers(
    tmp_path: Path,
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
for name in ("requests", "simple_ai_trading.api", "simple_ai_trading.external_signals"):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
os.environ["HOME"] = sys.argv[2]
raise SystemExit(main(["strategy", "--risk", "0.003", "--set-features", "rsi"]))
""",
        (str(tmp_path),),
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert '"risk_per_trade": 0.003' in result.stdout
    assert '"rsi"' in result.stdout


def test_signals_invalid_options_without_numerical_or_transport_handlers(
    tmp_path: Path,
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
for name in ("requests", "simple_ai_trading.external_signals", "simple_ai_trading.api"):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
os.environ["HOME"] = sys.argv[2]
raise SystemExit(main(["signals", "--loop", "--iterations", "-1"]))
""",
        (str(tmp_path),),
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert "--iterations must be a nonnegative integer" in result.stderr


@pytest.mark.parametrize("command", ["report", "strategy", "signals", "source-grades"])
def test_local_commands_reject_ambiguous_selected_profile_without_provider_handlers(
    tmp_path: Path, command: str
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
from pathlib import Path
for name in ("requests", "simple_ai_trading.external_signals", "simple_ai_trading.api"):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
from simple_ai_trading.types import config_paths
os.environ["HOME"] = sys.argv[2]
os.chdir(sys.argv[2])
path = config_paths()["strategy"]
path.parent.mkdir(parents=True, exist_ok=True)
document = '{"risk_per_trade":0.003,"risk_per_trade":0.009}'
path.write_text(document, encoding="utf-8")
status = main([sys.argv[3]])
assert path.read_text(encoding="utf-8") == document
assert not Path("data").exists()
raise SystemExit(status)
""",
        (str(tmp_path), command),
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert "Local configuration is unavailable" in result.stderr


def test_signal_benchmark_rejects_excess_trials_without_provider_handlers(
    tmp_path: Path,
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
from pathlib import Path
for name in ("requests", "simple_ai_trading.external_signals", "simple_ai_trading.api"):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
os.environ["HOME"] = sys.argv[2]
os.chdir(sys.argv[2])
status = main(["signals-benchmark", "--iterations", "1000"])
assert not Path("data").exists()
raise SystemExit(status)
""",
        (str(tmp_path),),
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert "exceeds 256 trials" in result.stderr


@pytest.mark.parametrize("command", ["connect", "configure"])
def test_local_connection_commands_without_numerical_or_transport_handlers(
    tmp_path: Path, command: str
) -> None:
    result = _run_without_numerical_handlers(
        """
import builtins
import getpass
import os
for name in ("requests", "simple_ai_trading.api", "simple_ai_trading.external_signals"):
    sys.modules[name] = None
builtins.input = lambda prompt: ""
getpass.getpass = lambda prompt: ""
os.environ["HOME"] = sys.argv[2]
from simple_ai_trading.entrypoint import main
raise SystemExit(main([sys.argv[3]]))
""",
        (str(tmp_path), command),
    )
    assert result.returncode == (0 if command == "configure" else 2), result.stderr
    if command == "configure":
        assert "Runtime config saved to" in result.stdout
        assert result.stderr == ""
    else:
        assert "Connect requires Binance API key" in result.stderr


def test_prepare_rejects_nonfinite_input_without_loading_stage_handlers(
    tmp_path: Path,
) -> None:
    result = _run_without_numerical_handlers(
        """
import os
from pathlib import Path
for name in ("requests", "simple_ai_trading.api", "simple_ai_trading.data_workflows"):
    sys.modules[name] = None
from simple_ai_trading.entrypoint import main
os.environ["HOME"] = sys.argv[2]
os.chdir(sys.argv[2])
status = main(["prepare", "--learning-rate", "nan"])
assert not Path("data").exists()
raise SystemExit(status)
""",
        (str(tmp_path),),
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert "Prepare settings invalid" in result.stderr
