"""Fetch the original source objects required by historical research tests."""

from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_REPOSITORY = "https://github.com/strmt7/simple_ai_trading.git"
# Pre-attribution-rewrite tip containing the historical source revisions.
HISTORICAL_TEST_TIP = "0d91f82533937ee986164bf98e66d16bf809e45f"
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


def main() -> None:
    inspect = [
        "git",
        "--no-replace-objects",
        "--no-lazy-fetch",
        "cat-file",
        "-e",
        f"{HISTORICAL_TEST_TIP}^{{commit}}",
    ]
    available = subprocess.run(
        inspect,
        cwd=REPO_ROOT,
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
                HISTORICAL_TEST_TIP,
            ],
            cwd=REPO_ROOT,
            check=True,
            timeout=300,
        )
        subprocess.run(inspect, cwd=REPO_ROOT, check=True, timeout=10)
    restore_reviewed_funding_inputs(REPO_ROOT)


if __name__ == "__main__":
    main()
