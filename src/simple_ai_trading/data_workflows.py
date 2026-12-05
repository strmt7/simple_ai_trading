"""CLI-facing data download and training-data loading workflows."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess  # nosec B404
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import fields
from pathlib import Path
from typing import Protocol

from .api import BinanceAPIError, BinanceClient
from .assets import is_supported_major_symbol, normalize_symbol
from .data_downloader import (
    MarketDataSyncConfig,
    MarketDataSyncResult,
    render_sync_result,
    sync_market_data,
)
from .intervals import max_limit, validate_interval
from .market_data import Candle, collect_closed_candles
from .market_store import MarketDataStore
from .storage import write_bytes_atomic, write_json_atomic
from .types import RuntimeConfig


class BackgroundProcess(Protocol):
    """Direct child process owned by a background data-sync launch."""

    pid: int

    def terminate(self) -> None:
        """Ask the child to exit."""

    def kill(self) -> None:
        """Force the child to exit after a termination timeout."""

    def wait(self, *, timeout: float) -> int:
        """Wait for the child exit within a time budget.

        Args:
            timeout: Maximum wait in seconds.

        Returns:
            The child's exit code.

        Raises:
            subprocess.TimeoutExpired: The child did not exit within the budget.
        """


def runtime_with_market(runtime: RuntimeConfig, market_type: str) -> RuntimeConfig:
    """Create a market-specific copy of the active runtime configuration.

    Args:
        runtime: Profile providing the existing runtime settings.
        market_type: Market selected for the new client.

    Returns:
        A new configuration with the requested market type.
    """
    return RuntimeConfig(**{**runtime.asdict(), "market_type": market_type})


def data_sync_config_from_args(args: argparse.Namespace, runtime: RuntimeConfig) -> MarketDataSyncConfig:
    """Resolve a data-sync request using the profile defaults.

    Args:
        args: Parsed market, interval, database and history options.
        runtime: Profile supplying defaults for the market, symbol and interval.

    Returns:
        The requested series and its row and batch budgets.

    Raises:
        ValueError: The market, symbol, interval or row budget is invalid.
    """
    market_type = getattr(args, "market", None) or runtime.market_type
    if market_type not in ("spot", "futures"):
        raise ValueError("market must be spot or futures")
    symbol = normalize_symbol(getattr(args, "symbol", None) or runtime.symbol)
    if not is_supported_major_symbol(symbol):
        raise ValueError(f"unsupported symbol {symbol}; only BTC, ETH, and SOL quoted in USDC/USDT are supported")
    return MarketDataSyncConfig(
        symbol=symbol,
        interval=validate_interval(
            getattr(args, "interval", None) or runtime.interval, market_type
        ),
        market_type=market_type,
        db_path=getattr(args, "db", "data/market_data.sqlite"),
        rows=max(0, int(getattr(args, "rows", 500))),
        batch_size=max(1, int(getattr(args, "batch_size", 1000))),
        include_futures_metrics=bool(getattr(args, "include_futures_metrics", True)),
        full_history=bool(getattr(args, "full_history", False)),
    )


def _background_paths_match(first: Path, second: Path) -> bool:
    if Path(os.path.realpath(first)) == Path(os.path.realpath(second)):
        return True
    try:
        return first.samefile(second)
    except FileNotFoundError:
        return False


def start_background_data_sync(
    args: argparse.Namespace,
    *,
    python_executable: str = sys.executable,
    popen: Callable[..., BackgroundProcess] = subprocess.Popen,
) -> int:
    """Launch a detached data-sync child and publish its PID atomically.

    The log and PID paths must be distinct from each other, the database
    and its SQLite companion files.
    If writing the PID fails after launch, stop and reap the owned child.
    If cleanup also fails, print the child's PID for operator follow-up.

    Args:
        args: Parsed data-sync arguments, including PID and log paths.
        python_executable: Interpreter used to launch the installed CLI.
        popen: Starts the owned child with the log attached.

    Returns:
        Zero after launch and PID publication, or two on failure.
    """
    requested_symbol = getattr(args, "symbol", None)
    if requested_symbol and not is_supported_major_symbol(normalize_symbol(requested_symbol)):
        print(
            f"Market data sync failed: unsupported symbol {normalize_symbol(requested_symbol)}; "
            "only BTC, ETH, and SOL quoted in USDC/USDT are supported",
            file=sys.stderr,
        )
        return 2
    database_arg = str(getattr(args, "db", "data/market_data.sqlite"))
    database = Path(database_arg)
    pid_file = Path(getattr(args, "pid_file", "data/market_data_sync.pid"))
    log_file = Path(getattr(args, "log_file", "data/market_data_sync.log"))
    try:
        if _background_paths_match(pid_file, log_file):
            raise ValueError("PID and log paths must be different")
        if _background_paths_match(pid_file, database) or _background_paths_match(
            log_file, database
        ):
            raise ValueError(
                "PID and log paths and the database must be different files"
            )
        database_paths = {database, Path(os.path.realpath(database))}
        sidecars = (
            path.with_name(f"{path.name}{suffix}")
            for path in database_paths
            for suffix in ("-journal", "-wal", "-shm")
        )
        if any(
            _background_paths_match(sidecar, output)
            for sidecar in sidecars
            for output in (pid_file, log_file)
        ):
            raise ValueError("PID and log paths must not refer to a SQLite sidecar")
    except (OSError, ValueError) as exc:
        print(f"Market data sync failed: {exc}", file=sys.stderr)
        return 2
    command = [
        python_executable,
        "-m",
        "simple_ai_trading",
        "data-sync",
        "--db",
        database_arg,
        "--rows",
        str(max(0, int(getattr(args, "rows", 500)))),
        "--batch-size",
        str(max(1, int(getattr(args, "batch_size", 1000)))),
        "--loop",
        "--iterations",
        str(max(0, int(getattr(args, "iterations", 0)))),
        "--sleep",
        str(max(1, int(getattr(args, "sleep", 300)))),
    ]
    for option, value in (
        ("--symbol", getattr(args, "symbol", None)),
        ("--interval", getattr(args, "interval", None)),
        ("--market", getattr(args, "market", None)),
    ):
        if value:
            command.extend([option, str(value)])
    if not bool(getattr(args, "include_futures_metrics", True)):
        command.append("--no-include-futures-metrics")
    if bool(getattr(args, "full_history", False)):
        command.append("--full-history")
    process: BackgroundProcess | None = None
    try:
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("ab") as log_handle:
            process = popen(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        write_bytes_atomic(pid_file, f"{process.pid}\n".encode("ascii"))
    except OSError as exc:
        print(f"Market data sync failed: {exc}", file=sys.stderr)
        if process is not None:
            _reap_unpublished_data_sync(process)
        return 2
    print(f"started market data downloader pid={process.pid}")
    print(f"pid_file={pid_file}")
    print(f"log_file={log_file}")
    return 0


def _reap_unpublished_data_sync(process: BackgroundProcess) -> None:
    """Stop the owned child after background launch could not publish its PID.

    Args:
        process: Child created by the current launch attempt.
    """
    try:
        process.terminate()
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2.0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(
            f"Market data sync could not confirm exit of downloader pid={process.pid}: {exc}",
            file=sys.stderr,
        )


@contextmanager
def _owned_market_client(client: BinanceClient) -> Iterator[BinanceClient]:
    """Keep the supplied market client alive and close its session on exit.

    Args:
        client: Client created for this command by the configured factory.

    Yields:
        The active client. Adapters without a session need no teardown.
    """
    session = getattr(client, "session", None)
    with closing(session) if session is not None else nullcontext():
        yield client


def command_data_sync(
    args: argparse.Namespace,
    *,
    load_runtime_fn: Callable[[], RuntimeConfig],
    build_client_fn: Callable[[RuntimeConfig], BinanceClient],
    sync_market_data_fn: Callable[..., MarketDataSyncResult] = sync_market_data,
    render_sync_result_fn: Callable[[MarketDataSyncResult], str] = render_sync_result,
    sleep_fn: Callable[[float], None] = time.sleep,
    python_executable: str = sys.executable,
    popen: Callable[..., BackgroundProcess] = subprocess.Popen,
) -> int:
    """Run a foreground data sync or launch its detached CLI child.

    Args:
        args: Parsed series, output, loop and background options.
        load_runtime_fn: Supplies the current profile configuration.
        build_client_fn: Creates a public market-data client for the profile.
        sync_market_data_fn: Fetches and stores data for one iteration.
        render_sync_result_fn: Formats one human-readable sync result.
        sleep_fn: Waits the configured seconds between loop iterations.
        python_executable: Interpreter used for a background CLI child.
        popen: Starts the owned child when background mode is selected.

    Returns:
        Zero after a successful sync or background launch, or two on a
        configuration, sync or launch failure.
    """
    try:
        runtime = load_runtime_fn()
        config = data_sync_config_from_args(args, runtime)
        if getattr(args, "background", False):
            return start_background_data_sync(
                args, python_executable=python_executable, popen=popen
            )
        loop = bool(getattr(args, "loop", False))
        iterations = max(0, int(getattr(args, "iterations", 1)))
        completed = 0
        exit_code = 0
        with ExitStack() as sessions:
            client = sessions.enter_context(
                _owned_market_client(
                    build_client_fn(runtime_with_market(runtime, config.market_type))
                )
            )
            futures_client = None
            if config.include_futures_metrics and config.market_type != "futures":
                futures_client = sessions.enter_context(
                    _owned_market_client(
                        build_client_fn(runtime_with_market(runtime, "futures"))
                    )
                )
            while (
                True
            ):  # pragma: no branch - loop exits through the iteration guard below
                result = sync_market_data_fn(
                    client, config, futures_client=futures_client
                )
                if getattr(args, "json", False):
                    print(json.dumps(result.asdict(), indent=2, sort_keys=True))
                else:
                    print(render_sync_result_fn(result))
                if result.status == "fail":
                    exit_code = 2
                completed += 1
                if not loop or (iterations > 0 and completed >= iterations):
                    break
                sleep_fn(max(0, int(getattr(args, "sleep", 300))))
        return exit_code
    except (BinanceAPIError, OSError, sqlite3.Error, ValueError) as exc:
        print(f"Market data sync failed: {exc}", file=sys.stderr)
        return 2


def command_fetch(
    args: argparse.Namespace,
    *,
    load_runtime_fn: Callable[[], RuntimeConfig],
    build_client_fn: Callable[[RuntimeConfig], BinanceClient],
) -> int:
    """Fetch closed market candles and export their native fields as JSON.

    Args:
        args: CLI symbol, interval, output path, and requested row limits.
        load_runtime_fn: Supplies the default market and symbol.
        build_client_fn: Creates the public market-data client.

    Returns:
        Zero after writing the available rows, or two on a validation,
        market-data or file error.
    """
    runtime = load_runtime_fn()
    symbol = normalize_symbol(args.symbol or runtime.symbol)
    if not is_supported_major_symbol(symbol):
        print(f"Error: unsupported symbol {symbol}; only BTC, ETH, and SOL quoted in USDC/USDT are supported", file=sys.stderr)
        return 2
    output = Path(args.output)
    try:
        interval = validate_interval(
            args.interval or runtime.interval, runtime.market_type
        )
        limit = max(1, int(args.limit))
        batch_size = max(
            1,
            min(max_limit(runtime.market_type), int(getattr(args, "batch_size", 1000))),
        )
        with _owned_market_client(build_client_fn(runtime)) as client:
            ensure_symbol = getattr(client, "ensure_symbol", None)
            if callable(ensure_symbol):
                ensure_symbol(symbol)
            else:
                client.ensure_btcusdc()
            candles = collect_closed_candles(
                lambda page_limit, end_time: client.get_klines(
                    symbol, interval, limit=page_limit, end_time=end_time
                ),
                batch_size=batch_size,
                limit=limit,
            )
        candle_fields = tuple(field.name for field in fields(Candle))
        payload = [
            {field: getattr(candle, field) for field in candle_fields}
            for candle in candles
        ]
        write_json_atomic(output, payload, indent=2)
    except (BinanceAPIError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"saved {len(payload)} candles to {output}")
    return 0


def load_training_candles_from_db(
    db_path: str | Path,
    runtime: RuntimeConfig,
    *,
    interval: str,
    market_type: str,
    min_rows: int,
) -> list[Candle] | None:
    """Load training candles and report gaps in the selected rows.

    Args:
        db_path: Path to the market-data database.
        runtime: Runtime configuration providing the market symbol.
        interval: Binance candle interval.
        market_type: Market type associated with the candles.
        min_rows: Minimum number of candles needed by the caller.

    Returns:
        Chronological candles when the minimum is met, or None when the
        database is absent or the supply is insufficient.

    Raises:
        sqlite3.Error: Existing market storage cannot be read.
        ValueError: The stored series or selected interval is invalid.
    """
    path = Path(db_path)
    if not path.exists():
        return None
    with MarketDataStore(path, read_only=True) as store:
        candles, quality = store.fetch_candles_with_coverage(
            runtime.symbol, market_type, interval
        )
    if len(candles) >= min_rows and quality.gap_count:
        print(
            f"warning: {runtime.symbol} {market_type} {interval} database coverage has "
            f"{quality.gap_count} missing intervals ({quality.coverage_ratio:.1%} coverage)",
            file=sys.stderr,
        )
    return candles if len(candles) >= min_rows else None


def confirm_download_missing_training_data(
    *,
    symbol: str,
    market_type: str,
    interval: str,
    available: int,
    required: int,
    stdin=sys.stdin,
    input_fn: Callable[[str], str] = input,
) -> bool:
    """Ask the terminal operator whether to download missing training data.

    Args:
        symbol: Binance market symbol.
        market_type: Binance spot or futures market family.
        interval: Binance candle interval.
        available: Number of stored candles.
        required: Minimum number of candles needed by training.
        stdin: Input stream supplying the terminal availability check.
        input_fn: Reads an answer after displaying the prompt.

    Returns:
        True when an interactive operator answers yes.
    """
    if not stdin.isatty():
        return False
    answer = input_fn(
        f"Only {available}/{required} {symbol} {market_type} {interval} rows are available. "
        "Download missing data now? [y/N] "
    )
    return answer.strip().lower() in {"y", "yes"}


def download_training_candles(
    args: argparse.Namespace,
    runtime: RuntimeConfig,
    *,
    interval: str,
    market_type: str,
    command_fn: Callable[[argparse.Namespace], int],
) -> bool:
    """Request a public data sync for the training series.

    Args:
        args: Training options with the local database and minimum row count.
        runtime: Profile identifying the market symbol.
        interval: Binance candle interval.
        market_type: Binance spot or futures market family.
        command_fn: Runs the data-sync command and returns its exit code.

    Returns:
        True when the sync exits successfully. The caller verifies the row count.
    """
    min_rows = int(getattr(args, "min_rows", 120))
    sync_args = argparse.Namespace(
        db=getattr(args, "db", "data/market_data.sqlite"),
        symbol=runtime.symbol,
        interval=interval,
        market=market_type,
        rows=min_rows + 50,
        batch_size=1000,
        include_futures_metrics=True,
        full_history=False,
        loop=False,
        iterations=1,
        sleep=0,
        background=False,
        json=False,
    )
    return command_fn(sync_args) == 0


def load_training_candles(
    args: argparse.Namespace,
    runtime: RuntimeConfig,
    *,
    load_rows_fn: Callable[..., list[Candle] | None],
    db_loader_fn: Callable[..., list[Candle] | None],
    confirm_fn: Callable[..., bool],
    download_fn: Callable[..., bool],
) -> tuple[list[Candle] | None, str]:
    """Load candles from the selected input and identify their source.

    Args:
        args: Training options for the input file, database and row floor.
        runtime: Profile supplying the default series.
        load_rows_fn: Decodes the selected local JSON input.
        db_loader_fn: Reads the training series from the market database.
        confirm_fn: Requests operator consent to download missing rows.
        download_fn: Tries to fill a missing series in the selected database.

    Returns:
        Candle records and a source of file, db or db_downloaded, or None
        with a source of missing when the selected input is unavailable.

    Raises:
        OSError: The configured input or database path cannot be opened.
        sqlite3.Error: Existing market storage cannot be read.
    """
    source = str(getattr(args, "source", "file") or "file")
    input_path = Path(getattr(args, "input", "data/historical_market.json"))
    interval = getattr(args, "interval", None) or runtime.interval
    market_type = getattr(args, "market", None) or runtime.market_type
    min_rows = max(1, int(getattr(args, "min_rows", 120)))
    if source == "file" or (source == "auto" and input_path.exists()):
        candles = load_rows_fn(str(input_path), label="Training data load failed")
        return candles, "file" if candles is not None else "missing"

    db_path = getattr(args, "db", "data/market_data.sqlite")
    candles = db_loader_fn(
        db_path,
        runtime,
        interval=interval,
        market_type=market_type,
        min_rows=min_rows,
    )
    if candles is not None:
        print(f"loaded {len(candles)} candles from market database for {runtime.symbol} {market_type} {interval}")
        return candles, "db"

    available = 0
    if Path(db_path).exists():
        with MarketDataStore(db_path, read_only=True) as store:
            available = store.coverage(runtime.symbol, market_type, interval).count
    should_download = bool(getattr(args, "download_missing", False)) or confirm_fn(
        symbol=runtime.symbol,
        market_type=market_type,
        interval=interval,
        available=available,
        required=min_rows,
    )
    if should_download and download_fn(args, runtime, interval=interval, market_type=market_type):
        candles = db_loader_fn(
            db_path,
            runtime,
            interval=interval,
            market_type=market_type,
            min_rows=min_rows,
        )
        if candles is not None:
            return candles, "db_downloaded"
    print(
        f"Training data unavailable for {runtime.symbol} {market_type} {interval}: "
        f"{available}/{min_rows} rows in {db_path}. "
        "Run data-sync or use --download-missing.",
        file=sys.stderr,
    )
    return None, "missing"
