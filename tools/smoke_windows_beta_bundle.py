"""Build and exercise an extracted beta candidate with an isolated runtime."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
from shutil import rmtree
from subprocess import CompletedProcess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import BadZipFile, ZipFile

from tools.build_windows_beta_bundle import build_bundle
from tools.cocoindex_agent_search import (
    resolve_required_executable,
    run_captured_process,
)
from tools.release_metadata import (
    ReleaseMetadata,
    pep440_to_beta_semver,
    python_distributions,
    resolve_metadata,
)


_BASE_REQUIREMENTS_EXPORT = (
    "export",
    "--project",
    ".",
    "--offline",
    "--locked",
    "--no-default-groups",
    "--no-emit-project",
    "--no-header",
    "--format",
    "requirements-txt",
)

# GitHub's Windows temp path may use an 8.3 alias while the installed launcher
# resolves the long path. Verify that both names identify the bundled file.
_LAUNCHER_DISCOVERY_PROBE = (
    "from pathlib import Path; "
    "from simple_ai_trading.windows_app import find_native_executable; "
    "found = find_native_executable(); "
    "expected = Path.cwd() / 'bin' / 'SimpleAITrading.exe'; "
    "raise SystemExit(3 if found is None else 0 if found.samefile(expected) else 4)"
)
_OWNED_WORKER_PROBE = (
    "import subprocess; "
    "from simple_ai_trading.owned_worker import owned_worker_command; "
    "command = owned_worker_command('simple_ai_trading.entrypoint', '--help'); "
    "raise SystemExit(subprocess.run(command, timeout=30, check=False).returncode)"
)
_SQLITE_ENGINE_PROBE = """
from contextlib import closing
import json
import sqlite3

with closing(sqlite3.connect(":memory:")) as connection:
    source_id = connection.execute("SELECT sqlite_source_id()").fetchone()[0]
print(json.dumps({"version": sqlite3.sqlite_version_info, "source_id": source_id}))
"""
_HELD_READER_STOP_PROBE = """
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys

from simple_ai_trading.binance_runtime_control import BinanceRuntimeControl

profile = Path(sys.argv[1])
control = BinanceRuntimeControl.for_positions_root(profile)
control.provision_storage()
assert control.complete_stale_stop(exposure_closed=True)
lease = control.acquire()
selection = f"SELECT state, stop_epoch FROM {control.namespace.table_name} WHERE singleton=1"
with closing(sqlite3.connect(control.ledger_path)) as reader:
    assert reader.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    reader.execute("BEGIN")
    before = reader.execute(selection).fetchone()
    assert before[0] == "running"
    subprocess.run(
        [
            sys.executable, "-I", "-c",
            "from pathlib import Path; import sys; "
            "from simple_ai_trading.binance_runtime_control import BinanceRuntimeControl; "
            "BinanceRuntimeControl.for_positions_root(Path(sys.argv[1])).request_stop()",
            str(profile),
        ],
        timeout=15,
        check=True,
    )
    assert reader.execute(selection).fetchone() == before
    reader.commit()
    assert reader.execute("PRAGMA quick_check").fetchone() == ("ok",)
after = control.snapshot()
assert after.state == "stop_requested"
assert after.lease_id == lease and after.stop_epoch == before[1] + 1
"""
_BINANCE_RECOVERY_HTTP_PROBE = """
from importlib.util import find_spec
from simple_ai_trading.binance_recovery_reads import _http_process

assert find_spec("py_clob_client_v2") is None
assert find_spec("polymarket") is None
worker = _http_process(
    base_url="http://127.0.0.1:1",
    timeout_seconds=5,
    maximum_response_bytes=4096,
    read_only=True,
    allowed_endpoints=("http://127.0.0.1:1/order",),
)
try:
    worker.start()
    child = worker._process
    assert child is not None and child.poll() is None
finally:
    worker.close()
assert child.poll() is not None
"""
_SEED_PAPER_PROFILES = """
from pathlib import Path
import sys

from simple_ai_trading.autonomous import AutonomousControl, STATE_PAUSED, STATE_RUNNING

for path, state in zip(sys.argv[1:], (STATE_PAUSED, STATE_RUNNING, STATE_RUNNING), strict=True):
    control = AutonomousControl(Path(path) / "state.json")
    control.write(state, execution="paper")
"""
_SEED_PENDING_OPENING = """
from pathlib import Path
import sys

from simple_ai_trading.autonomous import AutonomousControl, STATE_RUNNING
from simple_ai_trading.binance_execution_scope import BINANCE_SPOT_TESTNET, BinanceExecutionScope
from simple_ai_trading.binance_execution_storage import BinanceExecutionStorage
from simple_ai_trading.binance_runtime_control import BinanceRuntimeControl
from simple_ai_trading.positions import OpenPosition, PositionsStore

store = PositionsStore(Path(sys.argv[1]))
controller = BinanceRuntimeControl.for_positions_root(store.root)
controller.provision_storage()
scope = BinanceExecutionScope(BINANCE_SPOT_TESTNET, "spot", "c" * 64)
BinanceExecutionStorage(store.opening_intents, controller).provision(scope=scope)
assert controller.complete_stale_stop(exposure_closed=True)
controller.acquire()
controller.set_paused(True, reason="synthetic profile upgrade")
position = OpenPosition(
    id="upgrade-pending-spot-buy", symbol="BTCUSDT", market_type="spot", side="LONG",
    qty=0.001, entry_price=50000, leverage=1, opened_at_ms=1, notional=50,
    dry_run=False, open_client_order_id="sait-o-upgrade-pending",
)
store.opening_intents.prepare(position, scope=scope, create=False)
AutonomousControl(store.root / "state.json").write(STATE_RUNNING, execution="live")
"""


def _checked(
    arguments: list[str],
    *,
    cwd: Path,
    label: str,
    timeout: int,
    environment: dict[str, str] | None = None,
    expected_exit: int = 0,
) -> CompletedProcess[str]:
    """Run a smoke subprocess and verify its exit status.

    Args:
        arguments: Executable and individual arguments.
        cwd: Directory selected for the subprocess.
        label: Operation name used in failure messages.
        timeout: Maximum run time in seconds.
        environment: Explicit subprocess environment, or None to inherit it.
        expected_exit: Exit status required for this step.

    Returns:
        The completed process, including its captured output.

    Raises:
        RuntimeError: The subprocess reports a different exit status.
    """
    result = run_captured_process(
        arguments,
        cwd=cwd,
        env=environment,
        input_text="",
        timeout=timeout,
        inherit_environment=environment is None,
    )
    if result.returncode != expected_exit:
        raise RuntimeError(
            f"{label} exited with code {result.returncode} (expected {expected_exit})"
        )
    return result


def _extract(archive: Path, destination: Path, package_base: str) -> Path:
    """Extract an archive after checking the layout of its Windows paths.

    Args:
        archive: Portable ZIP selected for the candidate.
        destination: Scratch directory for the extracted package.
        package_base: Expected single top-level directory name.

    Returns:
        Path under the destination where the package is extracted.

    Raises:
        ValueError: A member is outside the root or has an invalid or ambiguous path.
    """
    with ZipFile(archive) as bundle:
        path_kinds: dict[tuple[str, ...], bool] = {}
        for member in bundle.infolist():
            path = PurePosixPath(member.filename)
            if (
                not path.parts
                or path.parts[0] != package_base
                or ".." in path.parts
                or "\\" in member.filename
                or ":" in member.filename
            ):
                raise ValueError("portable archive member is outside its package root")
            if (
                len(path.parts) == 1
                and not member.is_dir()
                or any(part.endswith((" ", ".")) for part in path.parts)
                or any(ord(char) < 32 or char in '<>"|?*' for char in member.filename)
            ):
                raise ValueError("portable archive has an invalid Windows member name")
            key = tuple(part.casefold() for part in path.parts)
            if key in path_kinds:
                raise ValueError("portable archive has ambiguous member names")
            path_kinds[key] = member.is_dir()
        for key in path_kinds:
            if any(path_kinds.get(key[:size]) is False for size in range(1, len(key))):
                raise ValueError("portable archive has a file used as a parent")
        bundle.extractall(destination)
    return destination / package_base


def _smoke_environment(scratch: Path) -> dict[str, str]:
    # Keep OS loader prerequisites and give the probe a private Windows profile.
    # The parent environment, package import path and account settings stay out.
    allowed = {"SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT"}
    environment = {
        key.upper(): value
        for key, value in os.environ.items()
        if key.upper() in allowed
    }
    if os.name == "nt":
        windows_root = environment.get("SYSTEMROOT") or environment.get("WINDIR")
        if not windows_root:
            raise RuntimeError("Windows candidate smoke requires the system directory")
        environment["SYSTEMROOT"] = windows_root
        environment["PATH"] = str(Path(windows_root) / "System32")
        settings = scratch / ".config/simple_ai_trading/runtime.json"
        settings.parent.mkdir(parents=True)
        settings.write_text(
            '{"ai_enabled": false, "compute_backend": "cpu"}\n', encoding="utf-8"
        )
    environment.update(
        {
            "TMP": str(scratch),
            "TEMP": str(scratch),
            "USERPROFILE": str(scratch),
            "PYTHONNOUSERSITE": "1",
        }
    )
    return environment


def _native_smoke_output(scratch: Path, command: str) -> tuple[str, str]:
    log = scratch / "SimpleAITradingGuiSmoke.log"
    if not log.is_file() or log.stat().st_size > 1_000_000:
        raise RuntimeError("packaged native smoke did not retain its receipt")
    receipt = log.read_text(encoding="utf-8", errors="replace")
    header, _, command_output = receipt.rpartition(f"\n> simple-ai-trading {command}\n")
    output, _, exit_status = command_output.rstrip().rpartition("\n")
    if exit_status != "(exit 0)":
        raise RuntimeError(f"packaged native smoke could not complete {command}")
    return header, output


def _check_native_receipt(
    scratch: Path, *, expected_backend: str | None = None
) -> None:
    _, output = _native_smoke_output(scratch, "compute")
    backends = [
        field.removeprefix("compute=")
        for field in output.split()
        if field.startswith("compute=")
    ]
    if (
        len(backends) != 1
        or not backends[0]
        or (expected_backend is not None and backends[0] != expected_backend)
    ):
        raise RuntimeError("packaged native app could not run its backend")


def _smoke_native_status_shutdown(
    native: Path, scratch: Path, environment: dict[str, str]
) -> None:
    synthetic = scratch / "synthetic status backend" / "simple_ai_trading"
    synthetic.mkdir(parents=True)
    (synthetic / "__init__.py").touch()
    fixture = Path(__file__).with_name("native_status_smoke_backend.py")
    (synthetic / "entrypoint.py").write_bytes(fixture.read_bytes())
    profile = scratch / "original profile 100%"
    profile.mkdir()
    for reason, timeout in (("close", 12), ("deadline", 30)):
        case = scratch / reason
        case.mkdir()
        _checked(
            [str(native), "--data-dir", str(profile)],
            cwd=case,
            label=f"native status {reason}",
            timeout=timeout,
            environment={
                **environment,
                "TMP": str(case),
                "TEMP": str(case),
                "PYTHONPATH": str(synthetic.parent),
                "SIMPLE_AI_TRADING_PYTHON": sys._base_executable,
                "SIMPLE_AI_TRADING_GUI_SMOKE": "1",
                "SAT_STATUS_SMOKE_RECEIPT": str(case / "status-pids.json"),
                "SAT_STATUS_SMOKE_CASE": reason,
                "SAT_STATUS_SMOKE_PROFILE": str(profile),
            },
        )
        _check_native_receipt(case, expected_backend="synthetic-status-probe")
        print(f"Native status {reason} smoke passed.")


def _smoke_native(bundle: Path, scratch: Path, environment: dict[str, str]) -> None:
    shell = resolve_required_executable("cmd.exe")
    for launcher in ("run-shell.cmd", "run-gui.cmd"):
        _checked(
            [shell, "/d", "/c", launcher, "--help"],
            cwd=bundle,
            label=launcher,
            timeout=30,
            environment=environment,
        )
    native = bundle / "bin/SimpleAITrading.exe"
    _checked(
        [str(native)],
        cwd=scratch,
        label="hidden packaged native app",
        timeout=60,
        environment={**environment, "SIMPLE_AI_TRADING_GUI_SMOKE": "1"},
    )
    _check_native_receipt(scratch)
    _smoke_native_status_shutdown(native, scratch, environment)


def _smoke_scoped_native_status(
    bundle: Path,
    scratch: Path,
    profile: Path,
    *,
    expected_state: str,
    environment: dict[str, str],
    pending_opening: bool = False,
) -> None:
    log = scratch / "SimpleAITradingGuiSmoke.log"
    log.unlink(missing_ok=True)
    _checked(
        [
            resolve_required_executable("cmd.exe"),
            "/d",
            "/c",
            "run-gui.cmd",
            "--data-dir",
            str(profile),
        ],
        cwd=bundle,
        label="installed scoped native status",
        timeout=60,
        environment={**environment, "SIMPLE_AI_TRADING_GUI_SMOKE": "profile-status"},
    )
    header, output = _native_smoke_output(scratch, "status --compact")
    fields = output.split()
    states = [word for word in fields if word.startswith("bot_state=")]
    if f"Autonomous data directory {profile}" not in header.splitlines() or states != [
        f"bot_state={expected_state}"
    ]:
        raise RuntimeError("packaged native status did not read the selected profile")
    if pending_opening and any(
        fields.count(expected) != 1
        for expected in (
            "execution=live",
            "obligations=pending_open",
            "pending_openings=1",
            "ai=disabled",
            "compute=cpu",
        )
    ):
        raise RuntimeError(
            "packaged native status lost the enrolled opening obligation"
        )


def _install_candidate(
    bundle: Path, *, uv: str, interpreter: str, package_version: str
) -> Path:
    """Install the candidate from its bundled dependency lock and wheel.

    Args:
        bundle: Extracted candidate directory containing the lock and artifacts.
        uv: Executable used to verify the lock and manage the installation.
        interpreter: Python version request or absolute interpreter path.
        package_version: Expected package version in beta SemVer.

    Returns:
        Path to the verified interpreter inside the candidate environment.

    Raises:
        RuntimeError: The lock projection, installed dependencies or package
            version fail verification.
    """
    dist = bundle / "python-dist"
    wheel, _ = python_distributions(dist, package_version=package_version)
    requirements = dist / "base-requirements.txt"
    locked = _checked(
        [uv, *_BASE_REQUIREMENTS_EXPORT],
        cwd=bundle,
        label="bundled base dependency lock export",
        timeout=60,
    )
    if (
        not requirements.is_file()
        or requirements.read_text(encoding="utf-8") != locked.stdout
    ):
        raise RuntimeError("bundled base requirements differ from the dependency lock")
    venv = bundle / ".venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    _checked(
        [uv, "venv", "--python", interpreter, str(venv)],
        cwd=bundle,
        label="candidate virtual environment",
        timeout=60,
    )
    _checked(
        [
            uv,
            "pip",
            "sync",
            "--require-hashes",
            "--python",
            str(python),
            str(requirements),
        ],
        cwd=bundle,
        label="hash-locked candidate dependencies",
        timeout=180,
    )
    _checked(
        [uv, "pip", "install", "--no-deps", "--python", str(python), str(wheel)],
        cwd=bundle,
        label="candidate wheel installation",
        timeout=60,
    )
    _checked(
        [uv, "pip", "check", "--python", str(python)],
        cwd=bundle,
        label="installed candidate dependency check",
        timeout=30,
    )
    result = _checked(
        [
            str(python),
            "-I",
            "-c",
            "from importlib.metadata import version; print(version('simple-ai-trading'))",
        ],
        cwd=bundle,
        label="installed package version",
        timeout=30,
    )
    if pep440_to_beta_semver(result.stdout) != package_version:
        raise RuntimeError(
            "installed wheel version differs from the source package version"
        )
    return python


def _qualified_sqlite_engine(output: str) -> tuple[str, str]:
    try:
        report = json.loads(output)
    except ValueError as exc:
        raise RuntimeError("installed SQLite probe returned invalid JSON") from exc
    if not isinstance(report, dict) or set(report) != {"version", "source_id"}:
        raise RuntimeError("installed SQLite probe returned an invalid identity")
    version, source_id = report["version"], report["source_id"]
    if not (
        isinstance(version, list)
        and len(version) == 3
        and all(type(value) is int and value >= 0 for value in version)
        and isinstance(source_id, str)
        and 0 < len(source_id) <= 256
        and source_id == source_id.strip()
        and source_id.isprintable()
    ):
        raise RuntimeError("installed SQLite probe returned an invalid identity")
    version_text = ".".join(map(str, version))
    numbers = tuple(version)
    # SQLite's WAL documentation identifies these stable fixes and backports.
    # The withdrawn 3.52 series preceded the WAL-reset fix.
    if not (
        (numbers[:2] == (3, 44) and numbers[2] >= 6)
        or (numbers[:2] == (3, 50) and numbers[2] >= 7)
        or (3, 51, 3) <= numbers < (3, 52, 0)
        or numbers >= (3, 53, 0)
    ):
        raise RuntimeError(
            f"installed SQLite {version_text} lacks the qualified WAL fix"
        )
    return version_text, source_id


def _smoke_sqlite_engine(
    python: Path, bundle: Path, environment: dict[str, str]
) -> None:
    probe = _checked(
        [str(python), "-I", "-c", _SQLITE_ENGINE_PROBE],
        cwd=bundle,
        label="installed SQLite engine",
        timeout=30,
        environment=environment,
    )
    version, source_id = _qualified_sqlite_engine(probe.stdout)
    print(f"Installed SQLite {version} source {source_id}")


def _smoke_shared_profile(
    original: Path,
    original_python: Path,
    replacement: Path,
    replacement_python: Path,
    scratch: Path,
    environment: dict[str, str],
    *,
    enrolled: bool = False,
) -> None:
    profile = (scratch / "shared autonomous profile").resolve()
    defaults = [bundle / "data/autonomous" for bundle in (original, replacement)]
    _checked(
        [
            str(original_python),
            "-I",
            "-c",
            _SEED_PAPER_PROFILES,
            str(profile),
            *map(str, defaults),
        ],
        cwd=scratch,
        label="synthetic installed paper profiles",
        timeout=45,
        environment=environment,
    )
    retained: dict[Path, bytes] = {}
    controller_path = profile / "binance_runtime_control.sqlite3"
    controller_before = None
    if enrolled:
        _checked(
            [str(original_python), "-I", "-c", _SEED_PENDING_OPENING, str(profile)],
            cwd=scratch,
            label="synthetic enrolled opening",
            timeout=45,
            environment=environment,
        )
        controller_before = controller_path.read_bytes()
        retained = {
            profile / name: (profile / name).read_bytes()
            for name in (
                "binance_open_intents.sqlite3",
                "binance_open_intents.sqlite3.binance_execution.enrollment.json",
                "binance_runtime_control.sqlite3.binance_runtime_control.enrollment.json",
            )
        }
    profile_state = profile / "state.json"
    foreign_states = [default / "state.json" for default in defaults]
    original_bytes = profile_state.read_bytes()
    foreign_bytes = [state.read_bytes() for state in foreign_states]

    def observe(bundle: Path, state: str) -> None:
        _smoke_scoped_native_status(
            bundle,
            scratch,
            profile,
            expected_state=state,
            environment=environment,
            pending_opening=enrolled,
        )

    observe(original, "paused")
    if enrolled:
        invalid_archive = scratch / "incomplete update.zip"
        rejected_installation = scratch / "rejected replacement"
        invalid_archive.write_bytes(b"incomplete candidate fixture")
        try:
            _extract(invalid_archive, rejected_installation, replacement.name)
        except BadZipFile:
            if rejected_installation.exists():
                raise RuntimeError("rejected archive left an installation directory")
        else:
            raise RuntimeError("incomplete candidate archive was accepted")
        observe(original, "paused")
    observe(replacement, "paused")
    if profile_state.read_bytes() != original_bytes or (
        controller_before is not None
        and controller_path.read_bytes() != controller_before
    ):
        raise RuntimeError("packaged native status changed the shared profile")
    stop = _checked(
        [
            str(replacement_python),
            "-I",
            "-m",
            "simple_ai_trading",
            "autonomous",
            "stop",
            "--data-dir",
            str(profile),
        ],
        cwd=scratch,
        label="installed scoped Stop",
        timeout=45,
        environment=environment,
        expected_exit=2 if enrolled else 0,
    )
    if controller_before is not None and (
        controller_path.read_bytes() == controller_before
        or "unresolved_opening_intents=1" not in stop.stderr
        or "Binance Stop latched at epoch " not in stop.stderr
    ):
        raise RuntimeError(
            "replacement CLI did not latch Stop with the original opening pending"
        )
    observe(original, "stopping")
    if [state.read_bytes() for state in foreign_states] != foreign_bytes:
        raise RuntimeError("installed profile workflow changed a default profile")
    if enrolled:
        retired = original.resolve()
        if not retired.is_relative_to(scratch.resolve()) or any(
            path.is_relative_to(retired)
            for path in (scratch.resolve(), profile, replacement.resolve())
        ):
            raise RuntimeError("retired installation must be private to this smoke run")
        _retry_candidate_cleanup(lambda: rmtree(retired))
        observe(replacement, "stopping")
        if foreign_states[1].read_bytes() != foreign_bytes[1]:
            raise RuntimeError(
                "retiring the old install changed the replacement default"
            )
    if any(path.read_bytes() != body for path, body in retained.items()):
        raise RuntimeError(
            "installed profile workflow changed the original execution evidence"
        )
    if enrolled:
        print("Windows cross-build enrolled profile and pending opening smoke passed.")
        print("Windows incomplete update and retired installation smoke passed.")
    print("Installed native profile continuity smoke passed.")


def _smoke_installed_cli(
    python: Path, bundle: Path, environment: dict[str, str]
) -> None:
    """Compare help from the installed module and its sibling console script."""
    launcher = python.with_name(
        "simple-ai-trading.exe" if os.name == "nt" else "simple-ai-trading"
    )
    if not launcher.is_file():
        raise RuntimeError("candidate is missing its installed console launcher")

    command = ["polymarket-live", "--help"]
    module = _checked(
        [str(python), "-I", "-m", "simple_ai_trading", *command],
        cwd=bundle,
        label="installed CLI",
        timeout=45,
        environment=environment,
    )
    console = _checked(
        [str(launcher), *command],
        cwd=bundle,
        label="installed console launcher",
        timeout=45,
        environment=environment,
    )
    usage = "usage: simple-ai-trading polymarket-live"
    if not module.stdout.startswith(usage) or console.stdout != module.stdout:
        raise RuntimeError(
            "installed module and console launcher did not produce matching CLI help"
        )


def _retry_candidate_cleanup(cleanup: Callable[[], None]) -> None:
    """Retry removal of a smoke-owned installation after a Windows file lock.

    Args:
        cleanup: Zero-argument removal operation for the owned directory.

    Raises:
        OSError: Removal failed with a different error or after the retry budget.
    """
    # Access denied, sharing violation and lock violation can occur while a
    # just-exited process or the host releases a mapped extension.
    for delay in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
        try:
            cleanup()
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            sleep(delay)
        else:
            return
    cleanup()


@contextmanager
def _candidate_workspace() -> Iterator[Path]:
    """Own the portable smoke scratch directory through installation and cleanup.

    Yields:
        The temporary directory for the installations and synthetic profiles.
    """
    workspace = TemporaryDirectory(prefix="sat candidate 100% ")
    try:
        yield Path(workspace.name)
    finally:
        _retry_candidate_cleanup(workspace.cleanup)


def smoke_bundle(
    archive: Path,
    metadata: ReleaseMetadata,
    *,
    uv: str,
    python_request: str | None = None,
    baseline: tuple[Path, ReleaseMetadata] | None = None,
) -> None:
    """Qualify the installed candidate in a temporary directory.

    Args:
        archive: Portable ZIP for the candidate being exercised.
        metadata: Identity used to select its package root and wheel version.
        uv: Executable used to verify and install the locked base profile.
        python_request: Python version or executable for the install. None
            uses the active interpreter.
        baseline: Optional archive and metadata for a separate Windows
            upgrade baseline. None uses a second install of the same candidate.

    Returns:
        None after the installed probes, applicable Windows checks and
        scratch cleanup complete.

    Raises:
        OSError: An installation filesystem operation or final removal failed.
    """
    interpreter = sys.executable if python_request is None else python_request
    with _candidate_workspace() as scratch:
        bundle = _extract(archive, scratch, metadata.package_base)
        environment = _smoke_environment(scratch)
        python = _install_candidate(
            bundle,
            uv=uv,
            interpreter=interpreter,
            package_version=metadata.package_version,
        )
        _smoke_installed_cli(python, bundle, environment)
        _checked(
            [str(python), "-I", "-c", _LAUNCHER_DISCOVERY_PROBE],
            cwd=bundle,
            label="installed native launcher discovery",
            timeout=45,
            environment=environment,
        )
        _checked(
            [str(python), "-I", "-c", _OWNED_WORKER_PROBE],
            cwd=bundle,
            label="installed owned worker bootstrap",
            timeout=45,
            environment=environment,
        )
        _checked(
            [str(python), "-I", "-c", _BINANCE_RECOVERY_HTTP_PROBE],
            cwd=bundle,
            label="installed Binance recovery HTTP worker",
            timeout=45,
            environment=environment,
        )
        _smoke_sqlite_engine(python, bundle, environment)
        _checked(
            [
                str(python),
                "-I",
                "-c",
                _HELD_READER_STOP_PROBE,
                str(scratch / "held reader profile"),
            ],
            cwd=scratch,
            label="installed Stop with a held SQLite reader",
            timeout=45,
            environment=environment,
        )
        print("Installed held-reader Stop smoke passed.")
        if os.name == "nt":
            _smoke_native(bundle, scratch, environment)
            other_archive, other_metadata = (
                (archive, metadata) if baseline is None else baseline
            )
            other = _extract(
                other_archive,
                scratch / "second installation",
                other_metadata.package_base,
            )
            other_python = _install_candidate(
                other,
                uv=uv,
                interpreter=interpreter,
                package_version=other_metadata.package_version,
            )
            _smoke_sqlite_engine(other_python, other, environment)
            if baseline is None:
                _smoke_shared_profile(
                    bundle, python, other, other_python, scratch, environment
                )
            else:
                _smoke_shared_profile(
                    other,
                    other_python,
                    bundle,
                    python,
                    scratch,
                    environment,
                    enrolled=True,
                )


def _build_candidate(
    root: Path, candidate: Path, metadata: ReleaseMetadata, *, uv: str
) -> Path:
    """Build both Python archives and export the locked base profile.

    Args:
        root: Checkout with the project manifest, lock and native executable.
        candidate: Directory reserved for new artifacts. Existing reports are allowed.
        metadata: Package identity and artifact name for this candidate.
        uv: Executable used for the offline base requirements export.

    Returns:
        Path to the portable bundle containing the verified artifacts.

    Raises:
        FileExistsError: The portable archive or distribution directory already exists.
    """
    if os.path.lexists(candidate / f"{metadata.package_base}-portable.zip"):
        raise FileExistsError(
            "candidate archive exists. Choose a new --candidate directory."
        )
    dist = candidate / "python-dist"
    try:
        dist.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            "candidate distribution output exists. Choose a new --candidate directory."
        ) from exc
    try:
        _checked(
            [
                sys.executable,
                "-m",
                "build",
                "--installer",
                "uv",
                "--outdir",
                str(dist),
            ],
            cwd=root,
            label="candidate Python distributions",
            timeout=240,
        )
        _checked(
            [
                uv,
                *_BASE_REQUIREMENTS_EXPORT,
                "--output-file",
                str(dist / "base-requirements.txt"),
            ],
            cwd=root,
            label="locked package requirements export",
            timeout=60,
        )
        return build_bundle(root, candidate, metadata)
    except BaseException:
        rmtree(dist)
        raise


def main(argv: list[str] | None = None) -> None:
    """Build and smoke a candidate from the selected local checkout.

    Args:
        argv: Explicit command arguments, or None to read the process arguments.

    Returns:
        None after the local candidate and optional baseline pass validation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=Path("out"))
    parser.add_argument("--requested-version", default="")
    parser.add_argument(
        "--python",
        help=(
            "Python version or absolute executable path for the candidate install "
            "(defaults to the current interpreter)."
        ),
    )
    parser.add_argument(
        "--baseline-source",
        type=Path,
        help="Separately built Windows source directory for the profile upgrade smoke.",
    )
    args = parser.parse_args(argv)
    root = Path.cwd()
    candidate = args.candidate.resolve()
    metadata = resolve_metadata(
        requested_version=args.requested_version, repo_root=root, existing_tags=set()
    )
    uv = resolve_required_executable("uv")
    baseline = None
    if args.baseline_source is not None:
        baseline_root = args.baseline_source.resolve()
        if os.name != "nt" or baseline_root == root:
            parser.error("--baseline-source requires a separate Windows build")
        baseline_metadata = resolve_metadata(
            requested_version="", repo_root=baseline_root, existing_tags=set()
        )
        baseline_archive = _build_candidate(
            baseline_root, candidate / "profile-baseline", baseline_metadata, uv=uv
        )
        baseline = (baseline_archive, baseline_metadata)
    archive = _build_candidate(root, candidate, metadata, uv=uv)
    smoke_bundle(
        archive, metadata, uv=uv, python_request=args.python, baseline=baseline
    )
    print(f"Installed beta candidate smoke passed on {os.name}")


if __name__ == "__main__":
    main()
