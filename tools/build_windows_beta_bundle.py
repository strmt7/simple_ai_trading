"""Assemble the explicit set of files shipped in a portable Windows candidate."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tools.release_metadata import (
    ReleaseMetadata,
    python_distributions,
    resolve_metadata,
    verify_sdist_sources,
    verify_wheel_sources,
)


SUPPORT_FILES = (
    "LICENSE",
    "LIVE_TESTNET_RUNBOOK.md",
    "README.md",
    "SECURITY.md",
    "pyproject.toml",
    "uv.lock",
    "run-gui.cmd",
    "run-shell.cmd",
    "docs/BINANCE_CAPITAL_POLICY.md",
    "docs/DIRECTML_GPU.md",
    "docs/RUNTIME_CONTROL_STORAGE.md",
    "docs/SPOT_ROUNDTRIP.md",
)


def build_bundle(root: Path, candidate: Path, metadata: ReleaseMetadata) -> Path:
    dist = candidate / "python-dist"
    wheel, sdist = python_distributions(dist, package_version=metadata.package_version)
    files = {path: root / path for path in SUPPORT_FILES}
    files.update(
        {
            "bin/SimpleAITrading.exe": root / "build/windows/SimpleAITrading.exe",
            "command_contract.hpp": root
            / "native/windows/generated/command_contract.hpp",
            "python-dist/base-requirements.txt": dist / "base-requirements.txt",
            f"python-dist/{wheel.name}": wheel,
            f"python-dist/{sdist.name}": sdist,
        }
    )
    for relative, source in files.items():
        if not source.is_file() or source.stat().st_size == 0:
            raise ValueError(f"required bundle file is missing or empty: {relative}")
    verify_wheel_sources(root, wheel)
    verify_sdist_sources(root, sdist)
    notes = rf"""Simple AI Trading {metadata.release_version} Windows beta candidate

From this directory, use uv 0.13.7 to install the locked base profile in PowerShell.

uv venv --python 3.13 .venv
uv pip sync --require-hashes --python .venv\Scripts\python.exe python-dist\base-requirements.txt
uv pip install --no-deps --python .venv\Scripts\python.exe python-dist\{wheel.name}
.\run-gui.cmd

Use .\run-shell.cmd to open the terminal interface. The first install downloads
Python and packages if they are missing from the uv cache.
The default execution state is relative to the extracted directory.
Use .\run-gui.cmd --data-dir "absolute autonomous directory" to select an
existing profile shared with another installed version.
Before replacing an installation, Stop and reconcile its existing session.
Keep the original directory and its data through recovery and migration.
Status in a new directory describes that directory's state.
The source repository contains the complete documentation.
Binance execution is limited to paper, testnet or Demo Trading.
"""
    bundle = candidate / f"{metadata.package_base}-portable.zip"
    with bundle.open("xb") as output:
        try:
            with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
                for relative, source in files.items():
                    archive.write(source, f"{metadata.package_base}/{relative}")
                archive.writestr(f"{metadata.package_base}/BETA-NOTES.txt", notes)
        except BaseException:
            output.close()
            bundle.unlink(missing_ok=True)
            raise
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=Path("out"))
    parser.add_argument("--requested-version", default="")
    args = parser.parse_args()
    root = Path.cwd()
    metadata = resolve_metadata(
        requested_version=args.requested_version, repo_root=root, existing_tags=set()
    )
    print(build_bundle(root, args.candidate, metadata))


if __name__ == "__main__":
    main()
