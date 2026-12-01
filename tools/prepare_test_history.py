"""Fetch the original source objects required by historical research tests."""

from __future__ import annotations

from pathlib import Path
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_REPOSITORY = "https://github.com/strmt7/simple_ai_trading.git"
# Pre-attribution-rewrite tip containing the historical source revisions.
HISTORICAL_TEST_TIP = "0d91f82533937ee986164bf98e66d16bf809e45f"


def main() -> None:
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
    subprocess.run(
        [
            "git",
            "--no-replace-objects",
            "--no-lazy-fetch",
            "cat-file",
            "-e",
            f"{HISTORICAL_TEST_TIP}^{{commit}}",
        ],
        cwd=REPO_ROOT,
        check=True,
        timeout=10,
    )


if __name__ == "__main__":
    main()
