"""Fetch the original source objects required by historical research tests."""

from __future__ import annotations

from hashlib import sha1, sha256
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
from tempfile import TemporaryDirectory


REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_REPOSITORY = "https://github.com/strmt7/simple_ai_trading.git"
# Pre-attribution-rewrite tip containing the historical source revisions.
HISTORICAL_TEST_TIP = "0d91f82533937ee986164bf98e66d16bf809e45f"
# Original research inputs before retiring the tracked runtime directory.
_RETAINED_DATA_SOURCE = "fbc536cfc5b7da8b20be7a6eaa21a3abd50cd07c"
_RETAINED_DATA_TREE = "b5701fb7f24b9d2e68c018e7f4891e1ab32ed062"
_GIT_OBJECTS = ("git", "--no-replace-objects", "--no-lazy-fetch")
_REVIEWED_FUNDING_DIRECTORY = Path("docs/review/2026-09-04/spot-funding-sources")
_ORIGINAL_FUNDING_DIRECTORY = Path(
    "data/binance-broad-crypto-funding-carry-preflight-v1/raw"
)
# These are the original response digests in the frozen BTC/ETH/SOL prefilter.
_ORIGINAL_FUNDING_INPUTS = {
    "07-funding-btcusdt.raw": "6b4219597b85ee51a7b0601ba1399b2775a4ca1356fe3db48c459376fad9b9a8",
    "08-funding-ethusdt.raw": "73901ed47ae67f544b586133083ed8aefde10dcf52bd2a8574f4e05c0863d6cc",
    "09-funding-solusdt.raw": "fd94adb008bca4e083a8097fa3c675134ccb06fb2936546ee86d6b7fbe62d297",
}


def restore_reviewed_funding_inputs(root: Path) -> None:
    """Materialize exact reviewed bytes in the existing ignored test paths."""
    root = root.resolve()
    target = root / _ORIGINAL_FUNDING_DIRECTORY
    if target.resolve() != target:
        raise ValueError(
            "funding test input path must be the original checkout location"
        )
    verified: dict[Path, bytes] = {}
    for name, expected in _ORIGINAL_FUNDING_INPUTS.items():
        payload = (root / _REVIEWED_FUNDING_DIRECTORY / name).read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"reviewed funding input hash differs for {name}")
        destination = target / name
        exists = destination.exists()
        if destination.is_symlink() or (exists and destination.read_bytes() != payload):
            raise ValueError(f"existing funding test input conflicts for {name}")
        if not exists:
            verified[destination] = payload
    if not verified:
        return
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".restore-", dir=target) as scratch:
        for destination, payload in verified.items():
            staged = Path(scratch) / destination.name
            staged.write_bytes(payload)
            try:
                os.link(staged, destination)
            except FileExistsError:
                if destination.is_symlink() or destination.read_bytes() != payload:
                    raise ValueError(
                        f"existing funding test input conflicts for {destination.name}"
                    ) from None


def _ensure_original_commit(root: Path, revision: str) -> None:
    inspect = [*_GIT_OBJECTS, "cat-file", "-e", f"{revision}^{{commit}}"]
    available = subprocess.run(
        inspect,
        cwd=root,
        stderr=subprocess.DEVNULL,
        check=False,
        timeout=10,
    )
    if available.returncode:
        # Fetch the exact object without changing branches, tags or FETCH_HEAD.
        subprocess.run(
            [
                "git",
                "fetch",
                "--no-tags",
                "--no-write-fetch-head",
                "--no-recurse-submodules",
                PUBLIC_REPOSITORY,
                revision,
            ],
            cwd=root,
            check=True,
            timeout=300,
        )
        subprocess.run(inspect, cwd=root, check=True, timeout=10)


def _original_data_path(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if (
        relative.parts[:1] != ("data",)
        or ".." in relative.parts
        or relative.as_posix() != name
    ):
        raise ValueError(f"unexpected retained input path {name}")
    path = root.joinpath(*relative.parts)
    if path.resolve() != path or path.is_symlink():
        raise ValueError(f"retained input location is redirected: {name}")
    return path


def _matches_blob(path: Path, oid: str, size: int) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as payload:
        for chunk in iter(lambda: payload.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == oid


def restore_original_research_inputs(root: Path) -> None:
    """Restore missing frozen research inputs at their original locations.

    Args:
        root: Expected checkout holding the retained Git objects.

    Returns:
        None after every original input is present with its verified bytes.

    Raises:
        ValueError: The retained tree, archive or local input differs from
            the frozen source contract.
    """
    root = root.resolve()
    tree = (
        subprocess.check_output(
            [*_GIT_OBJECTS, "rev-parse", "--verify", f"{_RETAINED_DATA_SOURCE}:data"],
            cwd=root,
            timeout=10,
        )
        .decode("ascii")
        .strip()
    )
    if tree != _RETAINED_DATA_TREE:
        raise ValueError("retained data tree differs from the original")
    entries = (
        subprocess.check_output(
            [
                *_GIT_OBJECTS,
                "ls-tree",
                "-r",
                "-z",
                "-l",
                "--full-tree",
                _RETAINED_DATA_SOURCE,
                "--",
                "data",
            ],
            cwd=root,
            timeout=10,
        )
        .decode("utf-8")
        .split("\0")[:-1]
    )
    pending: dict[str, tuple[str, int]] = {}
    for entry in entries:
        metadata, name = entry.split("\t", 1)
        mode, kind, oid, width = metadata.split()
        if (mode, kind) != ("100644", "blob"):
            raise ValueError(f"retained input is not a regular Git blob: {name}")
        target = _original_data_path(root, name)
        size = int(width)
        if target.exists():
            if not _matches_blob(target, oid, size):
                raise ValueError(f"existing retained input conflicts: {name}")
        else:
            pending[name] = (oid, size)
    if not pending:
        return

    data = root / "data"
    data.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".restore-research-", dir=data) as temporary:
        stage = Path(temporary)
        packed = stage / "historical-data.tar"
        archive_command = [
            *_GIT_OBJECTS,
            "--literal-pathspecs",
            "archive",
            "--format=tar",
            f"--output={packed}",
            _RETAINED_DATA_SOURCE,
            "--",
        ]
        archive_paths = ("data",) if len(pending) == len(entries) else tuple(pending)
        if os.name == "nt":
            # CreateProcessW reserves one UTF-16 code unit for the terminator.
            command_line = subprocess.list2cmdline([*archive_command, *archive_paths])
            if len(command_line.encode("utf-16-le")) // 2 >= 32_767:
                archive_paths = ("data",)
        subprocess.run(
            [*archive_command, *archive_paths], cwd=root, check=True, timeout=60
        )
        verified: dict[str, Path] = {}
        with tarfile.open(packed, "r:") as archive:
            for item in archive:
                if item.name not in pending:
                    continue
                if not item.isfile() or item.name in verified:
                    raise ValueError(f"unexpected archived input: {item.name}")
                oid, size = pending[item.name]
                staged = stage / str(len(verified))
                with archive.extractfile(item) as payload, staged.open("xb") as output:
                    while chunk := payload.read(1024 * 1024):
                        output.write(chunk)
                if not _matches_blob(staged, oid, size):
                    raise ValueError(
                        f"archived input differs from its Git blob: {item.name}"
                    )
                verified[item.name] = staged
        if verified.keys() != pending.keys():
            raise ValueError("retained input archive omitted original Git paths")
        for name, staged in verified.items():
            target = _original_data_path(root, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(staged, target)
            except FileExistsError:
                if target.is_symlink() or not _matches_blob(target, *pending[name]):
                    raise ValueError(
                        f"existing retained input conflicts: {name}"
                    ) from None


def main() -> None:
    _ensure_original_commit(REPO_ROOT, HISTORICAL_TEST_TIP)
    _ensure_original_commit(REPO_ROOT, _RETAINED_DATA_SOURCE)
    restore_reviewed_funding_inputs(REPO_ROOT)
    restore_original_research_inputs(REPO_ROOT)


if __name__ == "__main__":
    main()
