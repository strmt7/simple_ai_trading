"""Assemble the explicit set of files shipped in a portable Windows candidate."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools.release_metadata import (
    ReleaseMetadata,
    python_distributions,
    resolve_metadata,
    verify_python_distribution_sources,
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


def _bundle_member(name: str) -> ZipInfo:
    """Use ZIP's earliest timestamp and stable regular-file attributes."""
    member = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    member.compress_type = ZIP_DEFLATED
    member.create_system = 3  # Store the declared Unix mode on every build host.
    member.external_attr = 0o100644 << 16
    return member


def build_bundle(root: Path, candidate: Path, metadata: ReleaseMetadata) -> Path:
    """Assemble the portable ZIP after verifying its Python distributions.

    Args:
        root: Source checkout with the native build and portable support files.
        candidate: Build output containing the two distributions and lock export.
        metadata: Package identity and artifact name for this candidate.

    Returns:
        Path to the completed portable ZIP.

    Raises:
        ValueError: A required file or verified distribution is inconsistent.
        FileExistsError: The destination already contains the portable archive.
    """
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
    verify_python_distribution_sources(root, wheel, sdist)
    notes = rf"""Simple AI Trading {metadata.release_version} Windows beta candidate

From this directory, use uv 0.13.7 to install the locked base profile in PowerShell.

uv venv --managed-python --python 3.13.17 .venv
uv pip sync --require-hashes --python .venv\Scripts\python.exe python-dist\base-requirements.txt
uv pip install --no-deps --python .venv\Scripts\python.exe python-dist\{wheel.name}
uv pip check --python .venv\Scripts\python.exe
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
            with ZipFile(output, "w") as archive:
                for relative, source in files.items():
                    member = _bundle_member(f"{metadata.package_base}/{relative}")
                    with source.open("rb") as incoming:
                        member.file_size = os.fstat(incoming.fileno()).st_size
                        with archive.open(member, "w") as outgoing:
                            copyfileobj(incoming, outgoing)
                archive.writestr(
                    _bundle_member(f"{metadata.package_base}/BETA-NOTES.txt"), notes
                )
        except BaseException:
            output.close()
            bundle.unlink(missing_ok=True)
            raise
    return bundle


def main() -> None:
    """Assemble a candidate from the current checkout and command arguments.

    Returns:
        None after printing the completed archive path.
    """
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
