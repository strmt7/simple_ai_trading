"""Launcher for the native Windows app backed by the CLI command contract."""

from __future__ import annotations

from pathlib import Path
import os
import subprocess  # nosec B404
import sys

from .command_contract import command_names


WINDOWS_APP_COMMANDS = tuple(command_names())


def _repo_root() -> Path:
    source_root = Path(__file__).resolve().parents[2]
    if _has_source_checkout(source_root) or sys.prefix == sys.base_prefix:
        return source_root
    # The portable bundle installs the wheel in a virtual environment beside bin.
    bundle_root = Path(sys.prefix).resolve().parent
    if (bundle_root / "pyproject.toml").is_file() and (
        bundle_root / "bin" / "SimpleAITrading.exe"
    ).is_file():
        return bundle_root
    return source_root


def _has_source_checkout(root: Path) -> bool:
    return (root / "src" / "simple_ai_trading" / "__init__.py").is_file()


def native_executable_candidates() -> tuple[Path, ...]:
    root = _repo_root()
    return (
        root / "build" / "windows" / "Release" / "SimpleAITrading.exe",
        root / "build" / "windows" / "SimpleAITrading.exe",
        root / "native" / "windows" / "build" / "SimpleAITrading.exe",
        root / "bin" / "SimpleAITrading.exe",
    )


def find_native_executable() -> Path | None:
    for path in native_executable_candidates():
        if path.exists():
            return path
    return None


def main() -> int:
    if any(arg in {"-h", "--help"} for arg in sys.argv[1:]):
        print(
            "usage: simple-ai-trading-windows [--help]\n\n"
            "Launch the native Windows operator app. Build it first with "
            "`tools\\build_native_windows.ps1` if no executable is present."
        )
        return 0
    exe = find_native_executable()
    if exe is None:
        candidates = "\n".join(str(path) for path in native_executable_candidates())
        print(
            "Native Windows app executable was not found. Build it with "
            "`tools\\build_native_windows.ps1`, then run this launcher again.\n"
            f"Checked:\n{candidates}",
            file=sys.stderr,
        )
        return 2
    root = _repo_root()
    env = os.environ.copy()
    env.setdefault("SIMPLE_AI_TRADING_PYTHON", sys.executable)
    env.setdefault("SIMPLE_AI_TRADING_REPO_ROOT", str(root))
    if _has_source_checkout(root):
        src_path = str(root / "src")
        pythonpath_parts = [
            part for part in env.get("PYTHONPATH", "").split(os.pathsep) if part
        ]
        if src_path not in pythonpath_parts:
            env["PYTHONPATH"] = os.pathsep.join([src_path, *pythonpath_parts])
    return subprocess.call([str(exe)], env=env)  # nosec B603 - repo-local executable, validated above


if __name__ == "__main__":
    raise SystemExit(main())
