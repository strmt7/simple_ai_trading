"""Build and exercise an extracted beta candidate with an isolated runtime."""

from __future__ import annotations

import argparse
import os
from pathlib import Path, PurePosixPath
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from tools.build_windows_beta_bundle import build_bundle
from tools.cocoindex_agent_search import (
    resolve_required_executable,
    run_captured_process,
)
from tools.release_metadata import (
    ReleaseMetadata,
    python_distributions,
    resolve_metadata,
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


def _checked(
    arguments: list[str],
    *,
    cwd: Path,
    label: str,
    timeout: int,
    environment: dict[str, str] | None = None,
) -> None:
    result = run_captured_process(
        arguments,
        cwd=cwd,
        env=environment,
        input_text="",
        timeout=timeout,
        inherit_environment=environment is None,
    )
    if result.returncode:
        raise RuntimeError(f"{label} failed with exit code {result.returncode}")


def _extract(archive: Path, destination: Path, package_base: str) -> Path:
    with ZipFile(archive) as bundle:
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
    states = [word for word in output.split() if word.startswith("bot_state=")]
    if f"Autonomous data directory {profile}" not in header.splitlines() or states != [
        f"bot_state={expected_state}"
    ]:
        raise RuntimeError("packaged native status did not read the selected profile")


def _install_candidate(bundle: Path, *, uv: str, interpreter: str) -> Path:
    dist = bundle / "python-dist"
    wheel, _ = python_distributions(dist)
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
            str(dist / "base-requirements.txt"),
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
    return python


def _smoke_shared_profile(
    original: Path,
    original_python: Path,
    replacement: Path,
    replacement_python: Path,
    scratch: Path,
    environment: dict[str, str],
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
    profile_state = profile / "state.json"
    foreign_states = [default / "state.json" for default in defaults]
    original_bytes = profile_state.read_bytes()
    foreign_bytes = [state.read_bytes() for state in foreign_states]
    for bundle in (original, replacement):
        _smoke_scoped_native_status(
            bundle, scratch, profile, expected_state="paused", environment=environment
        )
    if profile_state.read_bytes() != original_bytes:
        raise RuntimeError("packaged native status changed the shared paper profile")
    _checked(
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
        label="installed scoped paper Stop",
        timeout=45,
        environment=environment,
    )
    _smoke_scoped_native_status(
        original, scratch, profile, expected_state="stopping", environment=environment
    )
    if [state.read_bytes() for state in foreign_states] != foreign_bytes:
        raise RuntimeError("installed profile workflow changed a default profile")
    print("Installed native profile continuity smoke passed.")


def smoke_bundle(
    archive: Path,
    metadata: ReleaseMetadata,
    *,
    uv: str,
    python_request: str | None = None,
) -> None:
    interpreter = sys.executable if python_request is None else python_request
    with TemporaryDirectory(prefix="sat candidate 100% ") as directory:
        scratch = Path(directory)
        bundle = _extract(archive, scratch, metadata.package_base)
        environment = _smoke_environment(scratch)
        python = _install_candidate(bundle, uv=uv, interpreter=interpreter)
        _checked(
            [str(python), "-I", "-m", "simple_ai_trading", "polymarket-live", "--help"],
            cwd=bundle,
            label="installed CLI",
            timeout=45,
            environment=environment,
        )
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
        if os.name == "nt":
            _smoke_native(bundle, scratch, environment)
            replacement = _extract(
                archive, scratch / "replacement installation", metadata.package_base
            )
            replacement_python = _install_candidate(
                replacement, uv=uv, interpreter=interpreter
            )
            _smoke_shared_profile(
                bundle, python, replacement, replacement_python, scratch, environment
            )


def main(argv: list[str] | None = None) -> None:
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
    args = parser.parse_args(argv)
    root = Path.cwd()
    candidate = args.candidate.resolve()
    metadata = resolve_metadata(
        requested_version=args.requested_version, repo_root=root, existing_tags=set()
    )
    uv = resolve_required_executable("uv")
    dist = candidate / "python-dist"
    _checked(
        [
            sys.executable,
            "-m",
            "build",
            "--installer",
            "uv",
            "--sdist",
            "--wheel",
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
            "export",
            "--locked",
            "--no-default-groups",
            "--no-emit-project",
            "--format",
            "requirements-txt",
            "--output-file",
            str(dist / "base-requirements.txt"),
        ],
        cwd=root,
        label="locked package requirements export",
        timeout=60,
    )
    archive = build_bundle(root, candidate, metadata)
    smoke_bundle(archive, metadata, uv=uv, python_request=args.python)
    print(f"Installed beta candidate smoke passed on {os.name}")


if __name__ == "__main__":
    main()
