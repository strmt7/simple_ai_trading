from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from tools import publish_windows_beta
from tools.release_metadata import resolve_metadata, validate_beta_version


REPO = Path(__file__).resolve().parents[1]


def test_release_metadata_converts_pep440_beta_to_semver(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "simple-ai-trading"\nversion = "0.1.0b1"\n',
        encoding="utf-8",
    )

    metadata = resolve_metadata(
        requested_version="", repo_root=tmp_path, existing_tags=set()
    )

    assert metadata.release_version == "0.1.0-beta.1"
    assert metadata.release_tag == "v0.1.0-beta.1"
    assert metadata.package_base == "SimpleAITrading-0.1.0-beta.1-win64-beta"


def test_release_metadata_rejects_non_beta_versions() -> None:
    try:
        validate_beta_version("0.1.0")
    except ValueError as exc:
        assert "only publishes beta" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("stable release unexpectedly accepted")


def test_release_metadata_rejects_existing_tag_without_override(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "simple-ai-trading"\nversion = "0.1.0b1"\n',
        encoding="utf-8",
    )

    try:
        resolve_metadata(
            requested_version="",
            repo_root=tmp_path,
            existing_tags={"v0.1.0-beta.1"},
        )
    except ValueError as exc:
        assert "already exists" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("existing release tag unexpectedly accepted")


def test_beta_validation_is_read_only_and_publication_is_explicit() -> None:
    workflow = (REPO / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    assert "workflow_dispatch:" in workflow
    assert (
        "default: false"
        in workflow.split("publish_release:", 1)[1].split("type:", 1)[0]
    )
    validation, publication = workflow.split("\n  publish-windows-beta:", 1)
    assert "Hosted Windows beta release validation" in validation
    assert "contents: read" in validation
    assert "contents: write" not in validation
    assert "GH_TOKEN" not in validation
    assert "gh release" not in validation and "gh api" not in validation
    assert "needs: hosted-windows-beta" in publication
    assert "if: ${{ inputs.publish_release }}" in publication
    assert "contents: write" in publication
    assert "tools.publish_windows_beta" in publication
    assert (
        "simple-ai-trading-beta-release-candidate" in publication
        and "simple-ai-trading-beta-release-candidate" in validation
    )
    assert "tools\\build_native_windows.ps1" in validation
    assert "tools\\smoke_native_windows_ui.ps1" in validation
    assert "tools\\validate_native_windows_layout.ps1" in validation
    assert "uv run --no-sync coverage report" in validation
    assert "$PSNativeCommandUseErrorActionPreference = $true" in validation
    assert "coverage report --fail-under" not in validation
    assert "SimpleAITrading.exe" in validation


@pytest.fixture
def candidate(tmp_path):
    metadata = resolve_metadata(
        requested_version="0.1.0-beta.1", repo_root=REPO, existing_tags=set()
    )
    (tmp_path / "release-metadata.json").write_text(
        json.dumps(metadata.environment()), encoding="utf-8"
    )
    dist = tmp_path / "python-dist"
    dist.mkdir()
    files = [
        tmp_path / f"{metadata.package_base}-portable.zip",
        dist / "simple_ai_trading-0.1.0b1-py3-none-any.whl",
        dist / "simple_ai_trading-0.1.0b1.tar.gz",
    ]
    for path in files:
        body = path.name.encode("ascii")
        path.write_bytes(body)
        path.with_name(f"{path.name}.sha256").write_text(
            f"{hashlib.sha256(body).hexdigest()}  {path.name}\n", encoding="utf-8"
        )
    return tmp_path, metadata, files


def _publish(candidate, **overrides):
    root, metadata, _ = candidate
    arguments = dict(
        repository="example/test-repo",
        target="a" * 40,
        candidate=root,
        requested_version=metadata.release_version,
        replace_existing=False,
        replacement_acknowledgement="",
    )
    publish_windows_beta.publish_candidate(**(arguments | overrides))


@pytest.mark.parametrize("damage", ["metadata", "missing_wheel", "checksum", "empty"])
def test_candidate_failure_precedes_repository_access(monkeypatch, candidate, damage):
    root, _, files = candidate
    if damage == "metadata":
        (root / "release-metadata.json").write_text("{}", encoding="utf-8")
    elif damage == "missing_wheel":
        files[1].unlink()
    else:
        files[0].write_bytes(b"" if damage == "empty" else b"changed")
    monkeypatch.setattr(
        publish_windows_beta, "_gh", lambda *a: pytest.fail("no GitHub access")
    )
    with pytest.raises(ValueError, match="candidate"):
        _publish(candidate)


@pytest.mark.parametrize(
    "overrides",
    [
        {"target": "main"},
        {"replace_existing": True},
        {"replace_existing": True, "requested_version": ""},
        {"replacement_acknowledgement": "replace 0.1.0-beta.1"},
    ],
)
def test_invalid_publication_input_precedes_repository_access(
    monkeypatch, candidate, overrides
):
    monkeypatch.setattr(
        publish_windows_beta, "_gh", lambda *a: pytest.fail("no GitHub access")
    )
    with pytest.raises(ValueError, match="publication|replacement"):
        _publish(candidate, **overrides)


@pytest.mark.parametrize("existing", [False, True])
def test_publish_verifies_draft_assets_before_editing(monkeypatch, candidate, existing):
    _, metadata, files = candidate
    calls = []
    listings = [
        "123\n" if existing else "",
        f"refs/tags/{metadata.release_tag}\n" if existing else "",
    ]
    if existing:
        listings.extend(["", ""])
    drafts = iter((True, False))

    def gh(*args):
        if args[:3] == ("api", "-X", "DELETE"):
            calls.append(args[3])
        elif args[0] == "api":
            return listings.pop(0)
        else:
            calls.append(args[1])
            if args[1] == "view":
                return json.dumps(
                    {
                        "tagName": metadata.release_tag,
                        "isDraft": next(drafts),
                        "isPrerelease": True,
                        "assets": [
                            {"name": name}
                            for path in files
                            for name in (path.name, f"{path.name}.sha256")
                        ],
                    }
                )
            if args[1] == "create":
                assert args[args.index("--target") + 1] == "a" * 40
                assert "--draft" in args and "--prerelease" in args
        return ""

    monkeypatch.setattr(publish_windows_beta, "_gh", gh)
    _publish(
        candidate,
        replace_existing=existing,
        replacement_acknowledgement=f"replace {metadata.release_version}"
        if existing
        else "",
    )
    deletes = (
        [
            "repos/example/test-repo/releases/123",
            f"repos/example/test-repo/git/refs/tags/{metadata.release_tag}",
        ]
        if existing
        else []
    )
    assert calls == [*deletes, "create", "view", "edit", "view"]
    assert listings == []


def test_bad_draft_receipt_does_not_publish(monkeypatch, candidate):
    calls = []

    def gh(*args):
        if args[0] == "api":
            return ""
        calls.append(args[1])
        return json.dumps(
            {
                "tagName": candidate[1].release_tag,
                "isDraft": True,
                "isPrerelease": True,
                "assets": [],
            }
        )

    monkeypatch.setattr(publish_windows_beta, "_gh", gh)
    with pytest.raises(ValueError, match="unexpected state or assets"):
        _publish(candidate)
    assert calls == ["create", "view"]


@pytest.mark.parametrize("failure", ["query", "ambiguous", "existing", "retained"])
def test_existing_release_checks_prevent_creation(monkeypatch, candidate, failure):
    calls = []

    def gh(*args):
        calls.append(args[:3])
        if failure == "query":
            raise subprocess.CalledProcessError(1, args)
        if (
            args[:3] == ("api", "-X", "DELETE")
            or args[0] == "api"
            and args[1] != "--paginate"
        ):
            return ""
        return "123\n456\n" if failure == "ambiguous" else "123\n"

    monkeypatch.setattr(publish_windows_beta, "_gh", gh)
    metadata = candidate[1]
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        _publish(
            candidate,
            replace_existing=failure == "retained",
            replacement_acknowledgement=f"replace {metadata.release_version}"
            if failure == "retained"
            else "",
        )
    assert all(call[0] == "api" for call in calls)
