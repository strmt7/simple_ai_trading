"""Publish an explicitly requested Windows beta from a verified CI candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from tools.release_metadata import ReleaseMetadata, resolve_metadata


def candidate_assets(candidate: Path, metadata: ReleaseMetadata) -> list[Path]:
    actual = json.loads(
        (candidate / "release-metadata.json").read_text(encoding="utf-8")
    )
    if actual != metadata.environment():
        raise ValueError("candidate metadata differs from the requested beta")
    python_dist = candidate / "python-dist"
    wheel = list(python_dist.glob("*.whl"))
    sdist = list(python_dist.glob("*.tar.gz"))
    if len(wheel) != 1 or len(sdist) != 1:
        raise ValueError("candidate must contain one wheel and one source distribution")
    assets = []
    for artifact in [
        candidate / f"{metadata.package_base}-portable.zip",
        *wheel,
        *sdist,
    ]:
        checksum = artifact.with_name(f"{artifact.name}.sha256")
        with artifact.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = f"{digest}  {artifact.name}"
        if (
            artifact.stat().st_size == 0
            or checksum.read_text(encoding="utf-8-sig").strip() != expected
        ):
            raise ValueError(
                f"candidate checksum or size is invalid for {artifact.name}"
            )
        assets.extend((artifact, checksum))
    return assets


def _gh(*arguments: str) -> str:
    return subprocess.run(
        ["gh", *arguments], check=True, stdout=subprocess.PIPE, text=True, timeout=600
    ).stdout


def _existing(repository: str, tag: str) -> tuple[str | None, bool]:
    releases = _gh(
        "api",
        "--paginate",
        f"repos/{repository}/releases?per_page=100",
        "--jq",
        f".[] | select(.tag_name == {json.dumps(tag)}) | .id",
    ).split()
    if len(releases) > 1 or (releases and not releases[0].isdigit()):
        raise ValueError(f"existing releases for {tag} are ambiguous")
    tag_ref = f"refs/tags/{tag}"
    found_tag = _gh(
        "api",
        f"repos/{repository}/git/matching-refs/tags/{tag}",
        "--jq",
        f".[] | select(.ref == {json.dumps(tag_ref)}) | .ref",
    ).strip()
    return releases[0] if releases else None, found_tag == tag_ref


def _verify_release(
    repository: str, tag: str, assets: list[Path], *, draft: bool
) -> None:
    release = json.loads(
        _gh(
            "release",
            "view",
            tag,
            "--repo",
            repository,
            "--json",
            "tagName,isDraft,isPrerelease,assets",
        )
    )
    if (
        release["tagName"] != tag
        or release["isDraft"] is not draft
        or release["isPrerelease"] is not True
        or sorted(asset["name"] for asset in release["assets"])
        != sorted(path.name for path in assets)
    ):
        raise ValueError(f"GitHub reported unexpected state or assets for {tag}")


def publish_candidate(
    *,
    repository: str,
    target: str,
    candidate: Path,
    requested_version: str,
    replace_existing: bool,
    replacement_acknowledgement: str,
) -> None:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository, re.ASCII) or not re.fullmatch(
        r"[a-f0-9]{40}", target
    ):
        raise ValueError("publication requires a GitHub repository and exact commit")
    if replace_existing:
        version = requested_version.strip()
        if not version or replacement_acknowledgement != f"replace {version}":
            raise ValueError(
                "replacement requires an explicit version and exact acknowledgement"
            )
    elif replacement_acknowledgement.strip():
        raise ValueError("replacement acknowledgement requires replace_existing=true")

    metadata = resolve_metadata(
        requested_version=requested_version, repo_root=Path.cwd(), existing_tags=set()
    )
    assets = candidate_assets(candidate, metadata)
    tag = metadata.release_tag
    release_id, tag_exists = _existing(repository, tag)
    if release_id or tag_exists:
        if not replace_existing:
            raise ValueError(f"release or tag {tag} already exists")
        if release_id:
            _gh("api", "-X", "DELETE", f"repos/{repository}/releases/{release_id}")
        if tag_exists:
            _gh("api", "-X", "DELETE", f"repos/{repository}/git/refs/tags/{tag}")
        if _existing(repository, tag) != (None, False):
            raise ValueError(f"GitHub release or tag {tag} remained after deletion")

    _gh(
        "release",
        "create",
        tag,
        *(str(path) for path in assets),
        "--repo",
        repository,
        "--target",
        target,
        "--title",
        f"Simple AI Trading {tag}",
        "--draft",
        "--prerelease",
        "--notes",
        "Windows beta candidate built and tested by GitHub Actions. "
        "Binance execution is limited to paper, testnet or Demo Trading.",
    )
    _verify_release(repository, tag, assets, draft=True)
    _gh("release", "edit", tag, "--repo", repository, "--draft=false", "--prerelease")
    _verify_release(repository, tag, assets, draft=False)
    print(f"Published {repository} {tag} at {target}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--requested-version", default="")
    parser.add_argument(
        "--replace-existing", choices=("true", "false"), default="false"
    )
    parser.add_argument("--replacement-acknowledgement", default="")
    args = parser.parse_args(argv)
    try:
        publish_candidate(
            repository=args.repository,
            target=args.target,
            candidate=args.candidate,
            requested_version=args.requested_version,
            replace_existing=args.replace_existing == "true",
            replacement_acknowledgement=args.replacement_acknowledgement,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as failure:
        print(f"Beta publication failed: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
