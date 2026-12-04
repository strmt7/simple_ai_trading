from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from simple_ai_trading import windows_app
from tools import publish_windows_beta, smoke_windows_beta_bundle
from tools.build_windows_beta_bundle import SUPPORT_FILES, build_bundle
from tools.release_metadata import (
    read_project_version,
    resolve_metadata,
    validate_beta_version,
)


REPO = Path(__file__).resolve().parents[1]
PACKAGE_TOML = '[project]\nname = "simple-ai-trading"\nversion = "0.1.0b1"\n'
WHEEL_METADATA = "simple_ai_trading-0.1.0b1.dist-info/METADATA"
CORE_METADATA = (
    b"Metadata-Version: 2.4\nName: simple-ai-trading\nVersion: 0.1.0b1\n"
    b"Requires-Python: >=3.11\nRequires-Dist: example>=1\nProvides-Extra: reporting\n"
)


def test_package_module_uses_the_installed_command_registry(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["simple-ai-trading", "polymarket-live", "--help"])
    with pytest.raises(SystemExit) as done:
        runpy.run_module("simple_ai_trading", run_name="__main__")
    assert done.value.code == 0
    assert "usage: simple-ai-trading polymarket-live" in capsys.readouterr().out


def test_release_metadata_converts_pep440_beta_to_semver(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "simple-ai-trading"\nversion = "0.1.0b1"\n',
        encoding="utf-8",
    )

    metadata = resolve_metadata(
        requested_version="", repo_root=tmp_path, existing_tags=set()
    )

    assert metadata.release_version == "0.1.0-beta.1"
    assert metadata.package_version == "0.1.0-beta.1"
    assert metadata.release_tag == "v0.1.0-beta.1"
    assert metadata.package_base == "SimpleAITrading-0.1.0-beta.1-win64-beta"


def test_release_metadata_rejects_a_non_table_project_manifest(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        'project = "unavailable"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="checkout project manifest"):
        read_project_version(tmp_path)


def test_release_metadata_rejects_non_beta_versions() -> None:
    try:
        validate_beta_version("0.1.0")
    except ValueError as exc:
        assert "only publishes beta" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("stable release unexpectedly accepted")


@pytest.mark.parametrize(
    "label", ["0.1.0-beta.2", "0.1.0-beta.2026win", "0.1.0-beta.02-win"]
)
def test_custom_release_label_retains_the_built_package_version(tmp_path, label):
    (tmp_path / "pyproject.toml").write_text(PACKAGE_TOML, encoding="utf-8")
    metadata = resolve_metadata(
        requested_version=label, repo_root=tmp_path, existing_tags=set()
    )
    assert metadata.release_tag == f"v{label}"
    assert metadata.package_base == f"SimpleAITrading-{label}-win64-beta"
    assert metadata.package_version == "0.1.0-beta.1"
    assert metadata.environment()["PACKAGE_VERSION"] == "0.1.0-beta.1"


@pytest.mark.parametrize("label", ["0.1.0-beta.02", "0.1.0-beta."])
def test_release_metadata_rejects_invalid_prerelease_identifiers(label):
    with pytest.raises(ValueError, match="must be SemVer"):
        validate_beta_version(label)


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
    assert "uv run --no-sync python -m tools.smoke_windows_beta_bundle" in validation


def test_beta_validation_retains_test_evidence_after_failure() -> None:
    workflow = (REPO / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    validation = workflow.split("\n  publish-windows-beta:", 1)[0]
    steps = dict(step.split("\n", 1) for step in validation.split("      - name: ")[1:])
    tests = steps["Run Python tests with coverage"]
    assert "id: python-tests" in tests
    assert "--junitxml=.pytest-tmp/beta-results.xml" in tests
    assert "continue-on-error" not in tests

    summary = steps["Summarize test outcomes"]
    coverage = steps["Export coverage report"]
    for report in (summary, coverage):
        assert "!cancelled()" in report
        assert "steps.python-tests.outcome == 'success'" in report
        assert "steps.python-tests.outcome == 'failure'" in report
    assert "tools/summarize_pytest_results.py .pytest-tmp/beta-results.xml" in summary
    assert "--output out/test-summary.json" in summary
    assert "coverage xml --fail-under=0 -o out/coverage.xml" in coverage
    for gate in ("Enforce Python coverage gate", "Upload release candidate artifacts"):
        assert "if:" not in steps[gate]
        assert "continue-on-error" not in steps[gate]
    assert "out/test-summary.json" in steps["Upload release candidate artifacts"]

    failed = steps["Upload failed validation evidence"]
    assert "failure() && !cancelled()" in failed
    assert "steps.test-summary.outcome == 'success'" in failed
    assert "steps.coverage-xml.outcome == 'success'" in failed
    assert "name: simple-ai-trading-beta-validation-evidence" in failed
    assert failed.split("path: |\n", 1)[1].split() == [
        "out/test-summary.json",
        "out/coverage.xml",
    ]


@pytest.mark.parametrize("name", ["ci.yml", "release.yml"])
def test_windows_candidate_workflows_select_the_qualified_managed_python(name):
    workflow = (REPO / ".github" / "workflows" / name).read_text(encoding="utf-8")
    setup = workflow.index("Provision the managed Windows candidate interpreter")
    smoke = workflow.index("python -m tools.smoke_windows_beta_bundle", setup)
    intervening = workflow[setup:smoke]
    assert "uv python install --managed-python --no-bin 3.13.17" in intervening
    assert "uv python find --managed-python 3.13.17" in intervening
    assert '"SAT_CANDIDATE_PYTHON=$candidatePython" >> $env:GITHUB_ENV' in intervening
    assert '--python "$env:SAT_CANDIDATE_PYTHON"' in workflow[smoke:].splitlines()[0]


@pytest.fixture
def candidate(tmp_path):
    (tmp_path / "pyproject.toml").write_text(PACKAGE_TOML, encoding="utf-8")
    metadata = resolve_metadata(
        requested_version="0.1.0-beta.1", repo_root=tmp_path, existing_tags=set()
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


def write_source_archive(path, members, *, root_name=None):
    root = root_name or path.name.removesuffix(".tar.gz")
    with tarfile.open(path, "w:gz") as archive:
        for name, body in [("", None), *members]:
            member = tarfile.TarInfo(f"{root}/{name}".rstrip("/"))
            if body is None:
                member.type = tarfile.DIRTYPE
                archive.addfile(member)
            else:
                member.size = len(body)
                archive.addfile(member, io.BytesIO(body))


@pytest.fixture
def bundle_inputs(candidate, tmp_path):
    output, metadata, _ = candidate
    root = tmp_path / "checkout"
    content = (
        *SUPPORT_FILES,
        "build/windows/SimpleAITrading.exe",
        "native/windows/generated/command_contract.hpp",
        "docs/review/unshipped-evidence.txt",
        "src/simple_ai_trading/local-only.py",
    )
    for relative in content:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
    (root / "pyproject.toml").write_text(PACKAGE_TOML, encoding="utf-8")
    (output / "python-dist/base-requirements.txt").write_text(
        "requests==1 --hash=sha256:example\n", encoding="utf-8"
    )
    (wheel,) = (output / "python-dist").glob("*.whl")
    with ZipFile(wheel, "w") as archive:
        archive.writestr(WHEEL_METADATA, CORE_METADATA)
        archive.write(
            root / "src/simple_ai_trading/local-only.py",
            "simple_ai_trading/local-only.py",
        )
    (sdist,) = (output / "python-dist").glob("*.tar.gz")
    write_source_archive(
        sdist,
        [
            ("PKG-INFO", CORE_METADATA),
            ("pyproject.toml", (root / "pyproject.toml").read_bytes()),
            (
                "src/simple_ai_trading/local-only.py",
                (root / "src/simple_ai_trading/local-only.py").read_bytes(),
            ),
            ("tests/test_unshipped.py", b""),
        ],
    )
    for artifact in (wheel, sdist):
        artifact.with_name(f"{artifact.name}.sha256").write_text(
            f"{hashlib.sha256(artifact.read_bytes()).hexdigest()}  {artifact.name}\n",
            encoding="utf-8",
        )
    # The publication fixture supplies a placeholder at the final ZIP path.
    (output / f"{metadata.package_base}-portable.zip").unlink()
    return root, output, metadata


def test_portable_bundle_ships_only_expected_support_and_installed_launchers(
    bundle_inputs,
):
    root, output, metadata = bundle_inputs
    bundle = build_bundle(root, output, metadata)
    prefix = f"{metadata.package_base}/"
    with ZipFile(bundle) as archive:
        names = {path.removeprefix(prefix) for path in archive.namelist()}
        assert names == {
            *SUPPORT_FILES,
            "BETA-NOTES.txt",
            "bin/SimpleAITrading.exe",
            "command_contract.hpp",
            "python-dist/base-requirements.txt",
            "python-dist/simple_ai_trading-0.1.0b1-py3-none-any.whl",
            "python-dist/simple_ai_trading-0.1.0b1.tar.gz",
        }
        assert (
            archive.read(prefix + "bin/SimpleAITrading.exe")
            == b"build/windows/SimpleAITrading.exe"
        )
        notes = archive.read(prefix + "BETA-NOTES.txt")
        assert b"uv venv --managed-python --python 3.13.17 .venv" in notes
        assert b"uv pip sync --require-hashes" in notes
        assert b"uv pip check --python .venv\\Scripts\\python.exe" in notes
        assert b"execution state is relative to the extracted directory" in notes
        assert b'run-gui.cmd --data-dir "absolute autonomous directory"' in notes
        assert b"Stop and reconcile its existing session" in notes
    with pytest.raises(FileExistsError):
        build_bundle(root, output, metadata)
    assert r"%APP_DIR%bin\SimpleAITrading.exe" in (REPO / "run-gui.cmd").read_text(
        encoding="utf-8"
    )


def test_portable_bundle_repeats_identical_bytes_across_checkout_timestamps(
    bundle_inputs,
):
    root, output, metadata = bundle_inputs
    readme = root / "README.md"
    os.utime(readme, (1_500_000_000, 1_500_000_000))
    first = build_bundle(root, output, metadata)
    archive_bytes = first.read_bytes()
    first.unlink()

    os.utime(readme, (1_600_000_000, 1_600_000_000))
    second = build_bundle(root, output, metadata)

    assert second.read_bytes() == archive_bytes


def test_portable_bundle_accepts_support_files_with_epoch_mtime(bundle_inputs):
    root, output, metadata = bundle_inputs
    os.utime(root / "README.md", (0, 0))

    bundle = build_bundle(root, output, metadata)

    with ZipFile(bundle) as archive:
        assert (
            archive.read(f"{metadata.package_base}/README.md")
            == (root / "README.md").read_bytes()
        )


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("stale", "source set differs"),
        ("missing", "source set differs"),
        ("changed", "source content differs"),
    ],
)
def test_portable_bundle_rejects_wheel_sources_that_differ_from_checkout(
    bundle_inputs, damage, message
):
    root, output, metadata = bundle_inputs
    name = "simple_ai_trading/local-only.py"
    original = (root / "src" / name).read_bytes()
    (wheel,) = (output / "python-dist").glob("*.whl")
    with ZipFile(wheel, "w") as archive:
        archive.writestr(WHEEL_METADATA, CORE_METADATA)
        if damage != "missing":
            archive.writestr(
                name, b"x" * len(original) if damage == "changed" else original
            )
        if damage == "stale":
            archive.writestr("simple_ai_trading/deleted.py", b"obsolete\n")

    with pytest.raises(ValueError, match=message):
        build_bundle(root, output, metadata)
    assert list(output.glob("*.zip")) == []


@pytest.mark.parametrize(
    "damage",
    [
        "extra",
        "missing",
        "content",
        "metadata",
        "missing_metadata",
        "duplicate",
        "root",
        "directory",
        "unreadable",
    ],
)
def test_portable_bundle_rejects_mismatched_source_archive_before_output(
    bundle_inputs, damage
):
    root, output, metadata = bundle_inputs
    (sdist,) = (output / "python-dist").glob("*.tar.gz")
    name = "src/simple_ai_trading/local-only.py"
    original = (root / name).read_bytes()
    members = [("PKG-INFO", CORE_METADATA)]
    if damage != "missing_metadata":
        manifest = (
            b"older manifest"
            if damage == "metadata"
            else (root / "pyproject.toml").read_bytes()
        )
        members.append(("pyproject.toml", manifest))
    if damage != "missing":
        body = b"x" * len(original) if damage == "content" else original
        members.append((name, None if damage == "directory" else body))
    if damage == "extra":
        members.append(("src/simple_ai_trading/retired.py", b"old"))
    if damage == "duplicate":
        members.append((name, original))
    if damage == "unreadable":
        sdist.write_bytes(b"unfinished source archive")
    else:
        write_source_archive(
            sdist, members, root_name="other-0.1.0b1" if damage == "root" else None
        )

    with pytest.raises(ValueError, match="source distribution"):
        build_bundle(root, output, metadata)
    assert list(output.glob("*.zip")) == []


@pytest.mark.parametrize(
    ("container", "damage", "message"),
    [
        ("wheel", "missing", "wheel must contain its unique core METADATA file"),
        ("wheel", "duplicate", "wheel must contain its unique core METADATA file"),
        ("wheel", "wrong_version", "name or version differs"),
        ("source", "missing", "source distribution is missing PKG-INFO"),
        ("source", "directory", "must contain a unique PKG-INFO file"),
        ("source", "duplicate", "must contain a unique PKG-INFO file"),
        ("source", "malformed", "malformed core metadata"),
        ("source", "missing_version", "invalid core metadata version"),
        ("source", "old_version", "core metadata version 2.2 or newer"),
        ("source", "foreign", "name or version differs"),
        ("source", "ambiguous_python", "invalid Requires-Python field"),
        ("source", "dynamic_name", "required identity field dynamic"),
        (
            "source",
            "different_python",
            "differs from source distribution: Requires-Python",
        ),
        (
            "source",
            "different_dependency",
            "differs from source distribution: Requires-Dist",
        ),
        (
            "source",
            "different_extra",
            "differs from source distribution: Provides-Extra",
        ),
        ("source", "dynamic_dependency", None),
        (
            "source",
            "dynamic_26_modified",
            "changes dynamic source values: Requires-Dist",
        ),
        ("source", "dynamic_26_allowed", None),
    ],
)
def test_portable_bundle_qualifies_core_metadata(
    bundle_inputs, container, damage, message
):
    root, output, metadata = bundle_inputs
    dist = output / "python-dist"
    (wheel,) = dist.glob("*.whl")
    (sdist,) = dist.glob("*.tar.gz")
    source_name = "src/simple_ai_trading/local-only.py"
    module = (root / source_name).read_bytes()
    if container == "wheel":
        with ZipFile(wheel, "w") as archive:
            archive.writestr(source_name.removeprefix("src/"), module)
            if damage != "missing":
                body = (
                    CORE_METADATA.replace(b"0.1.0b1", b"0.1.0b2")
                    if damage == "wrong_version"
                    else CORE_METADATA
                )
                archive.writestr(WHEEL_METADATA, body)
            if damage == "duplicate":
                archive.writestr("other-0.1.0b1.dist-info/METADATA", CORE_METADATA)
    else:
        body = {
            "directory": None,
            "malformed": b"invalid header\nName: simple-ai-trading\n",
            "missing_version": CORE_METADATA.split(b"\n", 1)[1],
            "old_version": CORE_METADATA.replace(b"2.4", b"2.1"),
            "foreign": CORE_METADATA.replace(b"simple-ai-trading", b"other-project"),
            "ambiguous_python": CORE_METADATA + b"Requires-Python: >=3.12\n",
            "dynamic_name": CORE_METADATA + b"Dynamic: Name\n",
            "different_python": CORE_METADATA.replace(b">=3.11", b">=3.12"),
            "different_dependency": CORE_METADATA.replace(b"example>=1", b"example>=2"),
            "different_extra": CORE_METADATA.replace(b"reporting", b"tracing"),
            "dynamic_dependency": CORE_METADATA.replace(b"example>=1", b"example>=2")
            + b"Dynamic: Requires-Dist\n",
            "dynamic_26_modified": CORE_METADATA.replace(b"2.4", b"2.6").replace(
                b"example>=1", b"example>=2"
            )
            + b"Dynamic: Requires-Dist\n",
            "dynamic_26_allowed": CORE_METADATA.replace(b"2.4", b"2.6").replace(
                b"Requires-Dist: example>=1\n", b"Dynamic: Requires-Dist\n"
            ),
        }.get(damage, CORE_METADATA)
        members = [
            ("pyproject.toml", (root / "pyproject.toml").read_bytes()),
            (source_name, module),
        ]
        if damage != "missing":
            members.append(("PKG-INFO", body))
        if damage == "duplicate":
            members.append(("PKG-INFO", CORE_METADATA))
        write_source_archive(sdist, members)
    if message is None:
        assert build_bundle(root, output, metadata).is_file()
    else:
        with pytest.raises(ValueError, match=message):
            build_bundle(root, output, metadata)
        assert list(output.glob("*.zip")) == []


@pytest.mark.parametrize(
    ("declared", "wheel_requirement", "source_requirement", "message"),
    [
        ('">= 3.11, <3.15"', "<3.15,>=3.11", ">=3.11,< 3.15", None),
        ('">=3.11,<3.15"', ">=3.12", ">=3.12", "wheel Requires-Python differs"),
        ('">=3.11,<3.15"', None, None, "wheel Requires-Python differs"),
        (
            '">=3.11,<3.15"',
            "<3.15,>=3.11",
            ">=3.12",
            "source distribution Requires-Python differs",
        ),
        (
            '">=3.11,<3.15"',
            "<3.15,>=3.11",
            None,
            "source distribution Requires-Python differs",
        ),
        ("11", ">=3.11", ">=3.11", "invalid requires-python declaration"),
    ],
)
def test_portable_bundle_binds_static_python_compatibility(
    bundle_inputs, declared, wheel_requirement, source_requirement, message
):
    root, output, metadata = bundle_inputs
    manifest = PACKAGE_TOML + f"requires-python = {declared}\n"
    (root / "pyproject.toml").write_text(manifest, encoding="utf-8")
    (wheel,) = (output / "python-dist").glob("*.whl")
    (sdist,) = (output / "python-dist").glob("*.tar.gz")
    module = "simple_ai_trading/local-only.py"
    module_bytes = (root / "src" / module).read_bytes()

    base = CORE_METADATA.replace(b"Requires-Python: >=3.11\n", b"")

    def build_metadata(requirement: str | None) -> bytes:
        if requirement is None:
            return base
        return base + f"Requires-Python: {requirement}\n".encode()

    with ZipFile(wheel, "w") as archive:
        archive.writestr(module, module_bytes)
        archive.writestr(WHEEL_METADATA, build_metadata(wheel_requirement))
    write_source_archive(
        sdist,
        [
            ("PKG-INFO", build_metadata(source_requirement)),
            ("pyproject.toml", manifest.encode()),
            (f"src/{module}", module_bytes),
        ],
    )
    if message is None:
        assert build_bundle(root, output, metadata).is_file()
    else:
        with pytest.raises(ValueError, match=message):
            build_bundle(root, output, metadata)
        assert not list(output.glob("*.zip"))


@pytest.mark.parametrize(
    ("variant", "message"),
    [
        ("expected", None),
        ("missing", "wheel must contain its unique entry_points.txt file"),
        ("stale", "wheel launcher targets differ from the checked-out project"),
        ("case", "wheel launcher targets differ from the checked-out project"),
        ("duplicate", "wheel has malformed entry point metadata"),
    ],
)
def test_portable_bundle_qualifies_wheel_launcher_metadata(
    bundle_inputs, variant, message
):
    root, output, metadata = bundle_inputs
    project = root / "pyproject.toml"
    project.write_text(
        PACKAGE_TOML
        + '\n[project.scripts]\nsimple-ai-trading = "simple_ai_trading.entrypoint:main"\n',
        encoding="utf-8",
    )
    module_name = "simple_ai_trading/local-only.py"
    module = (root / "src" / module_name).read_bytes()
    dist = output / "python-dist"
    (wheel,) = dist.glob("*.whl")
    (sdist,) = dist.glob("*.tar.gz")
    write_source_archive(
        sdist,
        [
            ("PKG-INFO", CORE_METADATA),
            ("pyproject.toml", project.read_bytes()),
            (f"src/{module_name}", module),
        ],
    )
    launcher = "simple-ai-trading = simple_ai_trading.entrypoint:main\n"
    entrypoints = {
        "expected": launcher,
        "stale": launcher.replace("entrypoint", "cli"),
        "case": launcher.replace("simple-ai-trading", "Simple-AI-Trading"),
        "duplicate": launcher + launcher,
    }
    with ZipFile(wheel, "w") as archive:
        archive.writestr(WHEEL_METADATA, CORE_METADATA)
        archive.writestr(module_name, module)
        if variant != "missing":
            archive.writestr(
                WHEEL_METADATA.replace("METADATA", "entry_points.txt"),
                "[console_scripts]\n" + entrypoints[variant],
            )

    if message is None:
        assert build_bundle(root, output, metadata).is_file()
    else:
        with pytest.raises(ValueError, match=message):
            build_bundle(root, output, metadata)
        assert list(output.glob("*.zip")) == []


def test_portable_bundle_requires_the_original_package_checkout(bundle_inputs):
    root, output, metadata = bundle_inputs
    (root / "src/simple_ai_trading/local-only.py").unlink()
    with pytest.raises(ValueError, match="checkout contains no application"):
        build_bundle(root, output, metadata)
    assert list(output.glob("*.zip")) == []


@pytest.mark.parametrize("pattern", ["*.whl", "*.tar.gz"])
def test_packaging_rejects_artifacts_from_another_source_version(
    bundle_inputs, pattern
):
    root, output, metadata = bundle_inputs
    (original,) = (output / "python-dist").glob(pattern)
    original.rename(original.with_name(original.name.replace("0.1.0b1", "0.1.0b2")))

    with pytest.raises(ValueError, match="source package version"):
        build_bundle(root, output, metadata)
    with pytest.raises(ValueError, match="source package version"):
        publish_windows_beta.candidate_assets(output, metadata)
    assert list(output.glob("*.zip")) == []


@pytest.mark.parametrize("missing", ["bin", "requirements", "write_failure"])
def test_portable_bundle_failure_leaves_no_candidate_archive(
    bundle_inputs, monkeypatch, missing
):
    root, output, metadata = bundle_inputs
    if missing == "bin":
        (root / "build/windows/SimpleAITrading.exe").unlink()
    elif missing == "requirements":
        (output / "python-dist/base-requirements.txt").write_bytes(b"")
    else:
        open_entry = ZipFile.open

        def fail_write(archive, member, mode="r", *args, **kwargs):
            if mode == "w" and member.filename.endswith("/README.md"):
                raise OSError("archive write failed")
            return open_entry(archive, member, mode, *args, **kwargs)

        monkeypatch.setattr(ZipFile, "open", fail_write)
    with pytest.raises((ValueError, OSError)):
        build_bundle(root, output, metadata)
    assert list(output.glob("*.zip")) == []


@pytest.mark.parametrize("platform", ["posix", "nt"])
@pytest.mark.parametrize(
    ("selector", "expected_python"),
    [
        ({}, smoke_windows_beta_bundle.sys.executable),
        ({"python_request": "3.13"}, "3.13"),
        (
            {"python_request": str(REPO / "custom Python/python.exe")},
            str(REPO / "custom Python/python.exe"),
        ),
    ],
)
def test_smoke_installs_hash_locked_dependencies_in_extracted_candidate(
    bundle_inputs, monkeypatch, selector, expected_python, platform
):
    root, output, metadata = bundle_inputs
    archive = build_bundle(root, output, metadata)
    invocations = []

    def checked(arguments, **settings):
        invocations.append((arguments, settings))
        if settings["label"] == "bundled base dependency lock export":
            return subprocess.CompletedProcess(
                arguments,
                0,
                stdout="requests==1 --hash=sha256:example\n",
            )
        if settings["label"] == "candidate wheel installation":
            scripts = (
                settings["cwd"] / ".venv" / ("Scripts" if platform == "nt" else "bin")
            )
            scripts.mkdir(parents=True)
            name = "simple-ai-trading.exe" if platform == "nt" else "simple-ai-trading"
            (scripts / name).touch()
        if settings["label"] in {"installed CLI", "installed console launcher"}:
            return subprocess.CompletedProcess(
                arguments, 0, stdout="usage: simple-ai-trading polymarket-live\n"
            )
        if settings["label"] == "installed Stop with a held SQLite reader":
            assert Path(arguments[-1]).parent == settings["cwd"]
            assert arguments[-2] == smoke_windows_beta_bundle._HELD_READER_STOP_PROBE
            return subprocess.CompletedProcess(arguments, 0, stdout="")
        assert settings["cwd"].name == metadata.package_base
        assert (settings["cwd"] / "bin/SimpleAITrading.exe").is_file()
        if settings["label"] == "installed SQLite engine":
            return subprocess.CompletedProcess(
                arguments,
                0,
                stdout='{"version":[3,53,1],"source_id":"synthetic SQLite"}',
            )
        return subprocess.CompletedProcess(arguments, 0, stdout="0.1.0b1\n")

    monkeypatch.setattr(smoke_windows_beta_bundle, "_checked", checked)
    native = Mock()
    shared = Mock()
    monkeypatch.setattr(smoke_windows_beta_bundle, "_smoke_native", native)
    monkeypatch.setattr(smoke_windows_beta_bundle, "_smoke_shared_profile", shared)
    monkeypatch.setenv("PYTHONPATH", "unrelated-checkout")
    monkeypatch.setenv("SYSTEMROOT", str(output / "Windows"))
    monkeypatch.setattr(
        smoke_windows_beta_bundle,
        "os",
        SimpleNamespace(name=platform, environ=os.environ),
    )
    if platform == "nt":
        attempts = []
        delays = []

        class TemporarilyLockedWorkspace(smoke_windows_beta_bundle.TemporaryDirectory):
            def cleanup(self):
                attempts.append(self.name)
                if len(attempts) == 1:
                    locked = PermissionError("synthetic locked candidate extension")
                    locked.winerror = 5
                    raise locked
                super().cleanup()

        monkeypatch.setattr(
            smoke_windows_beta_bundle, "TemporaryDirectory", TemporarilyLockedWorkspace
        )
        monkeypatch.setattr(
            smoke_windows_beta_bundle, "sleep", delays.append, raising=False
        )
    smoke_windows_beta_bundle.smoke_bundle(archive, metadata, uv="uv", **selector)

    if platform == "nt":
        assert len(attempts) == 2
        assert attempts[0] == attempts[1]
        assert delays == [0.05]

    lock_export, venv, sync, install, check, *invocations = invocations
    assert lock_export[0] == [
        "uv",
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
    ]
    assert [arguments[:4] for arguments, _ in (venv, sync, install, check)] == [
        ["uv", "venv", "--python", expected_python],
        ["uv", "pip", "sync", "--require-hashes"],
        ["uv", "pip", "install", "--no-deps"],
        ["uv", "pip", "check", "--python"],
    ]
    assert check[0][-1] == sync[0][-2] == install[0][-2]
    assert invocations[0][1]["label"] == "installed package version"
    assert "importlib.metadata" in invocations[0][0][-1]
    assert invocations[1][0][-5:] == [
        "-I",
        "-m",
        "simple_ai_trading",
        "polymarket-live",
        "--help",
    ]
    assert invocations[2][1]["label"] == "installed console launcher"
    launcher, command, help_flag = invocations[2][0]
    assert Path(launcher).parent == Path(invocations[1][0][0]).parent
    assert (command, help_flag) == ("polymarket-live", "--help")
    assert "find_native_executable()" in invocations[3][0][-1]
    assert invocations[4][1]["label"] == "installed owned worker bootstrap"
    assert "owned_worker_command" in invocations[4][0][-1]
    assert invocations[5][1]["label"] == "installed Binance recovery HTTP worker"
    assert (
        invocations[5][0][-1] == smoke_windows_beta_bundle._BINANCE_RECOVERY_HTTP_PROBE
    )
    assert invocations[6][1]["label"] == "installed SQLite engine"
    assert invocations[6][0][-1] == smoke_windows_beta_bundle._SQLITE_ENGINE_PROBE
    assert invocations[7][1]["label"] == "installed Stop with a held SQLite reader"
    assert "PYTHONPATH" not in invocations[1][1]["environment"]
    if platform == "nt":
        native.assert_called_once()
        shared.assert_called_once()
        assert [settings["label"] for _, settings in invocations[8:]] == [
            "bundled base dependency lock export",
            "candidate virtual environment",
            "hash-locked candidate dependencies",
            "candidate wheel installation",
            "installed candidate dependency check",
            "installed package version",
            "installed SQLite engine",
        ]
    else:
        native.assert_not_called()
        shared.assert_not_called()
        assert len(invocations) == 8
    assert all(
        not settings["cwd"].exists() for _, settings in (lock_export, *invocations)
    )


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        ("missing", "missing its installed console launcher"),
        ("different", "did not produce matching CLI help"),
        ("empty", "did not produce matching CLI help"),
    ],
)
def test_smoke_rejects_missing_or_inconsistent_installed_console(
    tmp_path, monkeypatch, scenario, message
):
    python = tmp_path / ("python.exe" if os.name == "nt" else "python")
    launcher = tmp_path / (
        "simple-ai-trading.exe" if os.name == "nt" else "simple-ai-trading"
    )
    if scenario != "missing":
        launcher.touch()
    expected_help = "usage: simple-ai-trading polymarket-live\n"

    def checked(arguments, **settings):
        output = "" if scenario == "empty" else expected_help
        if scenario == "different" and arguments[0] == str(launcher):
            output = "usage: unrelated console\n"
        return subprocess.CompletedProcess(arguments, 0, stdout=output)

    mock = Mock(side_effect=checked)
    monkeypatch.setattr(smoke_windows_beta_bundle, "_checked", mock)
    with pytest.raises(RuntimeError, match=message):
        smoke_windows_beta_bundle._smoke_installed_cli(python, tmp_path, {})
    if scenario == "missing":
        mock.assert_not_called()


@pytest.mark.parametrize("version", [(3, 44, 6), (3, 50, 7), (3, 51, 3), (3, 53, 1)])
def test_candidate_accepts_sqlite_engines_with_the_qualified_wal_fix(version):
    report = json.dumps({"version": version, "source_id": "synthetic SQLite"})
    assert smoke_windows_beta_bundle._qualified_sqlite_engine(report) == (
        ".".join(map(str, version)),
        "synthetic SQLite",
    )


@pytest.mark.parametrize(
    "version", [(3, 44, 5), (3, 46, 1), (3, 50, 6), (3, 51, 2), (3, 52, 0)]
)
def test_candidate_rejects_sqlite_engines_without_the_qualified_wal_fix(version):
    report = json.dumps({"version": version, "source_id": "synthetic SQLite"})
    with pytest.raises(RuntimeError, match="lacks the qualified WAL fix"):
        smoke_windows_beta_bundle._qualified_sqlite_engine(report)


@pytest.mark.parametrize(
    "report",
    [
        "invalid JSON",
        "[3,53,1]",
        '{"version":[3,53,true],"source_id":"synthetic"}',
        '{"version":[3,53,1],"source_id":""}',
    ],
)
def test_candidate_rejects_invalid_sqlite_reports(report):
    with pytest.raises(RuntimeError, match="installed SQLite probe returned"):
        smoke_windows_beta_bundle._qualified_sqlite_engine(report)


@pytest.mark.parametrize(
    ("problem", "message", "last_command"),
    [
        ("missing requirements", "requirements differ", "export"),
        ("different requirements", "requirements differ", "export"),
        ("stale lock", "dependency lock export exited", "export"),
        ("incomplete installation", "dependency check exited", "pip check"),
        ("different version", "installed wheel version differs", "version probe"),
    ],
)
def test_candidate_rejects_unqualified_installation(
    bundle_inputs, monkeypatch, problem, message, last_command
):
    _, bundle, metadata = bundle_inputs
    requirements = bundle / "python-dist/base-requirements.txt"
    if problem == "missing requirements":
        requirements.unlink()
    elif problem == "different requirements":
        requirements.write_text("requests==2 --hash=sha256:other\n", encoding="utf-8")

    commands = []

    def run(arguments, **settings):
        assert settings["cwd"] == bundle
        if arguments[1] == "export":
            commands.append("export")
            return subprocess.CompletedProcess(
                arguments,
                int(problem == "stale lock"),
                stdout="requests==1 --hash=sha256:example\n",
            )
        if arguments[1:3] == ["pip", "check"]:
            commands.append("pip check")
            return subprocess.CompletedProcess(
                arguments, int(problem == "incomplete installation")
            )
        if arguments[1] == "-I":
            commands.append("version probe")
            return subprocess.CompletedProcess(arguments, 0, stdout="0.1.0b2\n")
        return subprocess.CompletedProcess(arguments, 0)

    monkeypatch.setattr(smoke_windows_beta_bundle, "run_captured_process", run)
    with pytest.raises(RuntimeError, match=message):
        smoke_windows_beta_bundle._install_candidate(
            bundle,
            uv="uv",
            interpreter=sys.executable,
            package_version=metadata.package_version,
        )
    assert commands[-1] == last_command


def test_candidate_cli_selects_install_python_with_existing_build_interpreter(
    bundle_inputs, monkeypatch
):
    root, output, metadata = bundle_inputs
    output = output / "new candidate"
    checked = Mock()
    smoke = Mock()
    monkeypatch.chdir(root)
    monkeypatch.setattr(smoke_windows_beta_bundle, "_checked", checked)
    monkeypatch.setattr(smoke_windows_beta_bundle, "smoke_bundle", smoke)
    bundle = output / f"{metadata.package_base}-portable.zip"
    monkeypatch.setattr(
        smoke_windows_beta_bundle, "build_bundle", Mock(return_value=bundle)
    )
    monkeypatch.setattr(
        smoke_windows_beta_bundle, "resolve_required_executable", lambda name: name
    )

    smoke_windows_beta_bundle.main(
        [
            "--candidate",
            str(output),
            "--requested-version",
            metadata.release_version,
            "--python",
            "3.13",
        ]
    )

    build_args = checked.call_args_list[0].args[0]
    assert build_args[:3] == [
        smoke_windows_beta_bundle.sys.executable,
        "-m",
        "build",
    ]
    assert "--sdist" not in build_args and "--wheel" not in build_args
    smoke.assert_called_once_with(
        bundle,
        metadata,
        uv="uv",
        python_request="3.13",
        baseline=None,
    )


@pytest.mark.parametrize("existing", ["archive", "distribution"])
def test_candidate_build_preserves_existing_artifacts(
    bundle_inputs, monkeypatch, existing
):
    root, fixtures, metadata = bundle_inputs
    candidate = fixtures / "prior candidate"
    marker = candidate / (
        f"{metadata.package_base}-portable.zip"
        if existing == "archive"
        else "python-dist/base-requirements.txt"
    )
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"prior candidate artifact")
    checked = Mock()
    monkeypatch.setattr(smoke_windows_beta_bundle, "_checked", checked)

    with pytest.raises(FileExistsError, match="--candidate"):
        smoke_windows_beta_bundle._build_candidate(root, candidate, metadata, uv="uv")

    checked.assert_not_called()
    assert marker.read_bytes() == b"prior candidate artifact"


@pytest.mark.parametrize("phase", ["build", "export", "archive"])
def test_candidate_build_can_retry_an_interrupted_assembly(
    bundle_inputs, monkeypatch, phase
):
    root, fixtures, metadata = bundle_inputs
    candidate = fixtures / "retry candidate"
    candidate.mkdir()
    report = candidate / "test-summary.json"
    report.write_bytes(b"prior test report")
    dist = candidate / "python-dist"
    source = fixtures / "python-dist"
    interrupt = True

    def checked(arguments, **settings):
        assert settings["cwd"] == root
        if settings["label"] == "candidate Python distributions":
            assert Path(arguments[-1]) == dist
            dist.mkdir(exist_ok=True)
            for artifact in source.iterdir():
                if artifact.suffix != ".txt":
                    (dist / artifact.name).write_bytes(artifact.read_bytes())
                    if interrupt and phase == "build":
                        raise RuntimeError("interrupted Python build")
        else:
            requirements = Path(arguments[-1])
            assert requirements == dist / "base-requirements.txt"
            if interrupt and phase == "export":
                requirements.write_bytes(b"partial export")
                raise RuntimeError("interrupted requirements export")
            requirements.write_bytes((source / requirements.name).read_bytes())

    open_entry = ZipFile.open

    def open_archive(archive, member, mode="r", *args, **kwargs):
        if interrupt and phase == "archive" and mode == "w":
            raise RuntimeError("interrupted archive assembly")
        return open_entry(archive, member, mode, *args, **kwargs)

    monkeypatch.setattr(smoke_windows_beta_bundle, "_checked", checked)
    monkeypatch.setattr(ZipFile, "open", open_archive)
    with pytest.raises(RuntimeError, match="interrupted"):
        smoke_windows_beta_bundle._build_candidate(root, candidate, metadata, uv="uv")
    assert list(candidate.iterdir()) == [report]

    interrupt = False
    archive = smoke_windows_beta_bundle._build_candidate(
        root, candidate, metadata, uv="uv"
    )
    assert archive.is_file()
    assert report.read_bytes() == b"prior test report"
    assert sorted(path.name for path in dist.iterdir()) == sorted(
        path.name for path in source.iterdir()
    )


def test_candidate_builds_the_baseline_in_a_separate_output_directory(
    bundle_inputs, tmp_path, monkeypatch
):
    root, output, metadata = bundle_inputs
    baseline = tmp_path / "baseline source"
    baseline.mkdir()
    (baseline / "pyproject.toml").write_text(
        '[project]\nname = "simple-ai-trading"\nversion = "0.1.0b1"\n', encoding="utf-8"
    )
    build = Mock(
        side_effect=lambda root, candidate, metadata, **_: candidate / "candidate.zip"
    )
    smoke = Mock()
    monkeypatch.chdir(root)
    monkeypatch.setattr(smoke_windows_beta_bundle, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(smoke_windows_beta_bundle, "_build_candidate", build)
    monkeypatch.setattr(smoke_windows_beta_bundle, "smoke_bundle", smoke)
    monkeypatch.setattr(
        smoke_windows_beta_bundle, "resolve_required_executable", lambda name: name
    )

    smoke_windows_beta_bundle.main(
        [
            "--candidate",
            str(output),
            "--requested-version",
            metadata.release_version,
            "--baseline-source",
            str(baseline),
        ]
    )

    assert [call.args[:2] for call in build.call_args_list] == [
        (baseline, output / "profile-baseline"),
        (root, output),
    ]
    baseline_archive, baseline_metadata = smoke.call_args.kwargs["baseline"]
    assert baseline_archive == output / "profile-baseline/candidate.zip"
    assert baseline_metadata.release_version == "0.1.0-beta.1"
    assert smoke.call_args.args == (output / "candidate.zip", metadata)


def test_smoke_rejects_bundle_members_outside_expected_root(tmp_path):
    archive = tmp_path / "candidate.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("wrong-root/README.md", "synthetic package fixture")
    with pytest.raises(ValueError, match="outside its package root"):
        smoke_windows_beta_bundle._extract(archive, tmp_path / "unpack", "candidate")


@pytest.mark.parametrize(
    ("names", "diagnostic"),
    [
        (("notes.txt", "Notes.txt"), "ambiguous member names"),
        (("notes.txt.",), "invalid Windows member name"),
        (("notes?.txt",), "invalid Windows member name"),
        (("docs", "docs/index.txt"), "file used as a parent"),
    ],
)
def test_smoke_refuses_ambiguous_windows_archive_members(tmp_path, names, diagnostic):
    archive = tmp_path / "candidate.zip"
    with ZipFile(archive, "w") as bundle:
        for name in names:
            bundle.writestr(f"candidate/{name}", "synthetic file")
    destination = tmp_path / "unpack"

    with pytest.raises(ValueError, match=diagnostic):
        smoke_windows_beta_bundle._extract(archive, destination, "candidate")

    assert not destination.exists()
    assert not (tmp_path / "unpack").exists()


@pytest.mark.parametrize(
    ("command_output", "success"),
    [
        (None, False),
        ("requested=auto compute=cpu device=cpu\n\n(exit 2)\n", False),
        ("\n(exit 0)\n", False),
        ("compute=\n\n(exit 0)\n", False),
        ("compute=cpu compute=directml\n\n(exit 0)\n", False),
        ("requested=auto compute=cpu device=cpu\n\n(exit 0)\n", True),
    ],
)
def test_native_smoke_binds_backend_success_to_owned_launch(
    tmp_path, monkeypatch, command_output, success
):
    bundle = tmp_path / "candidate"
    invocations = []

    def checked(arguments, **settings):
        invocations.append((arguments, settings))
        if str(bundle / "bin/SimpleAITrading.exe") == arguments[0]:
            case = settings["environment"].get("SAT_STATUS_SMOKE_CASE")
            output = (
                "compute=synthetic-status-probe\n\n(exit 0)\n"
                if case
                else command_output
            )
            if output is not None:
                receipt = (
                    "Ready.\n"
                    "Runtime: repo=candidate compute=outside (exit 0); python=private\n"
                    "\n> simple-ai-trading compute\n" + output
                )
                (settings["cwd"] / "SimpleAITradingGuiSmoke.log").write_bytes(
                    receipt.replace("\n", "\r\n").encode("utf-8")
                )

    monkeypatch.setattr(smoke_windows_beta_bundle, "_checked", checked)
    monkeypatch.setattr(
        smoke_windows_beta_bundle, "resolve_required_executable", lambda name: name
    )
    if success:
        smoke_windows_beta_bundle._smoke_native(bundle, tmp_path, {})
    else:
        with pytest.raises(RuntimeError, match="packaged native"):
            smoke_windows_beta_bundle._smoke_native(bundle, tmp_path, {})

    assert [args[3] for args, _ in invocations[:2]] == ["run-shell.cmd", "run-gui.cmd"]
    assert invocations[2][1]["cwd"] == tmp_path
    assert invocations[2][1]["environment"] == {"SIMPLE_AI_TRADING_GUI_SMOKE": "1"}
    cases = [settings["environment"] for _, settings in invocations[3:]]
    if success:
        assert [case["SAT_STATUS_SMOKE_CASE"] for case in cases] == [
            "close",
            "deadline",
        ]
        for case in cases:
            assert Path(case["SAT_STATUS_SMOKE_RECEIPT"]).parent == Path(case["TEMP"])
            assert (
                Path(case["PYTHONPATH"]) / "simple_ai_trading/entrypoint.py"
            ).is_file()
    else:
        assert cases == []


@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_candidate_workspace_retries_transient_windows_cleanup(
    tmp_path, monkeypatch, winerror
):
    original_temp = smoke_windows_beta_bundle.TemporaryDirectory
    attempts = []
    delays = []

    def new_workspace(**options):
        workspace = original_temp(dir=tmp_path, **options)
        cleanup = workspace.cleanup

        def cleanup_with_lock():
            attempts.append(workspace.name)
            if len(attempts) == 1:
                locked = PermissionError("synthetic mapped extension")
                locked.winerror = winerror
                raise locked
            cleanup()

        monkeypatch.setattr(workspace, "cleanup", cleanup_with_lock)
        return workspace

    monkeypatch.setattr(smoke_windows_beta_bundle, "TemporaryDirectory", new_workspace)
    monkeypatch.setattr(
        smoke_windows_beta_bundle, "sleep", delays.append, raising=False
    )

    with smoke_windows_beta_bundle._candidate_workspace() as workspace:
        (workspace / "module.pyd").write_bytes(b"synthetic extension")

    assert attempts == [str(workspace)] * 2
    assert delays == [0.05]
    assert not workspace.exists()


@pytest.mark.parametrize(
    ("winerror", "expected_delays"),
    [
        (None, []),
        (2, []),
        (5, [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]),
    ],
)
def test_candidate_cleanup_raises_after_bounded_attempts(
    monkeypatch, winerror, expected_delays
):
    attempts = []
    delays = []
    failure = PermissionError("synthetic unavailable file")
    if winerror is not None:
        failure.winerror = winerror

    def cleanup():
        attempts.append(failure)
        raise failure

    monkeypatch.setattr(
        smoke_windows_beta_bundle, "sleep", delays.append, raising=False
    )

    with pytest.raises(PermissionError) as exc:
        smoke_windows_beta_bundle._retry_candidate_cleanup(cleanup)

    assert exc.value is failure
    assert delays == expected_delays
    assert len(attempts) == len(expected_delays) + 1


def test_native_status_smoke_requires_exact_backend_marker(tmp_path):
    (tmp_path / "SimpleAITradingGuiSmoke.log").write_text(
        "Ready.\n\n> simple-ai-trading compute\n"
        "compute=synthetic-status-probe-other\n\n(exit 0)\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="packaged native"):
        smoke_windows_beta_bundle._check_native_receipt(
            tmp_path, expected_backend="synthetic-status-probe"
        )


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("paper", None),
        ("wrong_profile", "did not read the selected profile"),
        ("enrolled", None),
        ("missing_opening", "lost the enrolled opening"),
        ("lost_stop", "did not latch Stop"),
        ("uncommitted_stop", "did not latch Stop"),
        ("changed_receipt", "changed the original execution"),
    ],
)
def test_installed_shared_profile_smoke_binds_both_native_launches_and_stop(
    tmp_path, monkeypatch, case, error
):
    original = tmp_path / "first install"
    replacement = tmp_path / "replacement install"
    original_python = original / ".venv/Scripts/python.exe"
    replacement_python = replacement / ".venv/Scripts/python.exe"
    profile = (tmp_path / "shared autonomous profile").resolve()
    environment = {"TMP": str(tmp_path)}
    steps = []
    enrolled = case not in {"paper", "wrong_profile"}
    controller_path = profile / "binance_runtime_control.sqlite3"
    journals = [
        profile / "binance_open_intents.sqlite3",
        profile / "binance_open_intents.sqlite3.binance_execution.enrollment.json",
        profile
        / "binance_runtime_control.sqlite3.binance_runtime_control.enrollment.json",
    ]

    def checked(args, *, cwd, label, timeout, environment, expected_exit=0):
        steps.append((label, cwd))
        if label == "synthetic installed paper profiles":
            assert args[:3] == [str(original_python), "-I", "-c"]
            for path, state in zip(
                args[4:], ("paused", "running", "running"), strict=True
            ):
                record = Path(path) / "state.json"
                record.parent.mkdir(parents=True)
                record.write_text(state, encoding="utf-8")
        elif label == "synthetic enrolled opening":
            assert args == [
                str(original_python),
                "-I",
                "-c",
                smoke_windows_beta_bundle._SEED_PENDING_OPENING,
                str(profile),
            ]
            for record in journals:
                record.write_bytes(b"synthetic retained purchase")
            controller_path.write_bytes(b"paused")
        elif label == "installed scoped Stop":
            assert cwd == tmp_path
            assert args == [
                str(replacement_python),
                "-I",
                "-m",
                "simple_ai_trading",
                "autonomous",
                "stop",
                "--data-dir",
                str(profile),
            ]
            (profile / "state.json").write_text("stopping", encoding="utf-8")
            if enrolled and case != "uncommitted_stop":
                controller_path.write_bytes(b"stop requested")
            if case == "changed_receipt":
                journals[0].write_bytes(b"altered fixture")
            assert expected_exit == (2 if enrolled else 0)
            stderr = (
                "unresolved_opening_intents=1\nBinance Stop latched at epoch 2."
                if enrolled and case != "lost_stop"
                else ""
            )
            return subprocess.CompletedProcess(args, expected_exit, stderr=stderr)
        else:
            assert label == "installed scoped native status"
            assert args == [
                "cmd.exe",
                "/d",
                "/c",
                "run-gui.cmd",
                "--data-dir",
                str(profile),
            ]
            assert environment["SIMPLE_AI_TRADING_GUI_SMOKE"] == "profile-status"
            selected = cwd / "data/autonomous" if case == "wrong_profile" else profile
            state = (selected / "state.json").read_text(encoding="utf-8")
            result = f"environment=testnet bot_state={state}"
            if enrolled and case != "missing_opening":
                result += " execution=live obligations=pending_open pending_openings=1 ai=disabled compute=cpu"
            (tmp_path / "SimpleAITradingGuiSmoke.log").write_text(
                f"Autonomous data directory {selected}\n"
                f"\n> simple-ai-trading status --compact\n"
                f"{result}\n\n(exit 0)\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(smoke_windows_beta_bundle, "_checked", checked)
    monkeypatch.setattr(
        smoke_windows_beta_bundle, "resolve_required_executable", lambda name: name
    )
    inputs = (
        original,
        original_python,
        replacement,
        replacement_python,
        tmp_path,
        environment,
    )
    if error:
        with pytest.raises(RuntimeError, match=error):
            smoke_windows_beta_bundle._smoke_shared_profile(*inputs, enrolled=enrolled)
    else:
        smoke_windows_beta_bundle._smoke_shared_profile(*inputs, enrolled=enrolled)
        expected = [("synthetic installed paper profiles", tmp_path)]
        if enrolled:
            expected.append(("synthetic enrolled opening", tmp_path))
            expected.append(("installed scoped native status", original))
        expected.extend(
            [
                ("installed scoped native status", original),
                ("installed scoped native status", replacement),
                ("installed scoped Stop", tmp_path),
                ("installed scoped native status", original),
            ]
        )
        if enrolled:
            expected.append(("installed scoped native status", replacement))
            assert not original.exists()
            assert not (tmp_path / "rejected replacement").exists()
        assert steps == expected


def test_installed_windows_launcher_uses_adjacent_bundle(tmp_path, monkeypatch):
    bundle = tmp_path / "portable app"
    executable = bundle / "bin/SimpleAITrading.exe"
    executable.parent.mkdir(parents=True)
    executable.touch()
    manifest = bundle / "pyproject.toml"
    manifest.touch()
    root = bundle / ".venv"
    monkeypatch.setattr(windows_app.sys, "prefix", str(root))
    monkeypatch.setattr(
        windows_app,
        "__file__",
        str(root / "Lib/site-packages/simple_ai_trading/windows_app.py"),
    )
    monkeypatch.setattr(windows_app.sys, "argv", ["simple-ai-trading-windows"])
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("SIMPLE_AI_TRADING_PYTHON", raising=False)
    monkeypatch.delenv("SIMPLE_AI_TRADING_REPO_ROOT", raising=False)
    launched = []

    def launch(arguments, *, env):
        launched.append((arguments, env["SIMPLE_AI_TRADING_REPO_ROOT"]))
        assert env["SIMPLE_AI_TRADING_PYTHON"] == windows_app.sys.executable
        assert "PYTHONPATH" not in env
        return 0

    monkeypatch.setattr(windows_app.subprocess, "call", launch)
    assert windows_app.main() == 0
    assert launched == [([str(executable)], str(bundle))]
    manifest.unlink()
    assert windows_app.find_native_executable() is None
    manifest.touch()
    monkeypatch.setattr(windows_app.sys, "base_prefix", str(root))
    assert windows_app.find_native_executable() is None


def test_source_windows_launcher_keeps_checkout_pythonpath(tmp_path, monkeypatch):
    source = tmp_path / "src/simple_ai_trading"
    source.mkdir(parents=True)
    (source / "__init__.py").touch()
    executable = tmp_path / "build/windows/SimpleAITrading.exe"
    executable.parent.mkdir(parents=True)
    executable.touch()
    monkeypatch.setattr(windows_app, "__file__", str(source / "windows_app.py"))
    monkeypatch.setattr(windows_app.sys, "argv", ["simple-ai-trading-windows"])
    monkeypatch.delenv("PYTHONPATH", raising=False)
    launched = []

    def launch(arguments, *, env):
        launched.append((arguments, env["PYTHONPATH"]))
        return 0

    monkeypatch.setattr(windows_app.subprocess, "call", launch)
    assert windows_app.main() == 0
    assert launched == [([str(executable)], str(tmp_path / "src"))]


def _publish(candidate, monkeypatch, **overrides):
    root, metadata, _ = candidate
    monkeypatch.chdir(root)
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
        _publish(candidate, monkeypatch)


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
        _publish(candidate, monkeypatch, **overrides)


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
        monkeypatch,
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
        _publish(candidate, monkeypatch)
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
            monkeypatch,
            replace_existing=failure == "retained",
            replacement_acknowledgement=f"replace {metadata.release_version}"
            if failure == "retained"
            else "",
        )
    assert all(call[0] == "api" for call in calls)


@pytest.mark.parametrize(
    ("damage", "error"),
    [
        ("none", ""),
        ("crlf", ""),
        ("inline", ""),
        ("file_table", ""),
        ("wheel_body", "wheel README differs from the checkout"),
        ("wheel_utf8", "wheel README is not UTF-8"),
        ("wheel_type", "wheel README content type differs"),
        ("source_body", "source distribution README differs from the checkout"),
        ("source_file", "source distribution content differs: README.md"),
        ("source_missing", "source distribution is missing README.md"),
        (
            "source_repeat",
            "source distribution has an unexpected or repeated file: README.md",
        ),
    ],
)
def test_portable_bundle_binds_the_project_readme(bundle_inputs, damage, error):
    root, output, metadata = bundle_inputs
    readme = "# Portable release\n\nExact receipts · offline recovery\n".encode()
    declaration = 'readme = "README.md"\n'
    content_type = b"text/markdown"
    if damage == "inline":
        serialized = json.dumps(readme.decode().rstrip("\n"), ensure_ascii=False)
        declaration = (
            f'readme = {{text = {serialized}, content-type = "text/markdown"}}\n'
        )
    elif damage == "file_table":
        content_type = b"text/markdown; charset=UTF-8"
        declaration = 'readme = {file = "README.md", content-type = "text/markdown; charset=UTF-8"}\n'
    (root / "pyproject.toml").write_text(PACKAGE_TOML + declaration, encoding="utf-8")
    raw_readme = readme.replace(b"\n", b"\r\n") if damage == "crlf" else readme
    if damage != "inline":
        (root / "README.md").write_bytes(raw_readme)
    (wheel,) = (output / "python-dist").glob("*.whl")
    (sdist,) = (output / "python-dist").glob("*.tar.gz")
    module_path = "src/simple_ai_trading/local-only.py"
    module = (root / module_path).read_bytes()
    description = CORE_METADATA + b"Description-Content-Type: " + content_type + b"\n\n"
    wheel_description = (
        description.replace(b"text/markdown", b"text/plain")
        if damage == "wheel_type"
        else description
    )
    wheel_body = {"wheel_body": b"Stale\n", "wheel_utf8": b"\xff"}.get(damage, readme)
    wheel_payload = wheel_description + wheel_body
    if damage == "crlf":
        wheel_payload = wheel_payload.replace(b"\n", b"\r\n")
    with ZipFile(wheel, "w") as archive:
        archive.writestr(module_path.removeprefix("src/"), module)
        archive.writestr(WHEEL_METADATA, wheel_payload)
    members = [
        ("pyproject.toml", (root / "pyproject.toml").read_bytes()),
        (module_path, module),
        ("PKG-INFO", description + (b"Stale\n" if damage == "source_body" else readme)),
    ]
    if damage not in {"source_missing", "inline"}:
        members.append(
            ("README.md", b"Stale\n" if damage == "source_file" else raw_readme)
        )
    if damage == "source_repeat":
        members.append(("README.md", raw_readme))
    write_source_archive(sdist, members)

    if error:
        with pytest.raises(ValueError, match=error):
            build_bundle(root, output, metadata)
        assert list(output.glob("*.zip")) == []
    else:
        assert build_bundle(root, output, metadata).is_file()
