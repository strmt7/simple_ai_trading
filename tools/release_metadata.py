#!/usr/bin/env python3
"""Resolve Simple AI Trading beta release metadata for GitHub Actions."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tarfile
import tomllib
from collections.abc import Sequence
from configparser import ConfigParser, Error as ConfigParserError
from dataclasses import dataclass
from email import policy
from email.message import Message
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

SEMVER_PATTERN = re.compile(
    r"^(0|[1-9][0-9]*)\."
    r"(0|[1-9][0-9]*)\."
    r"(0|[1-9][0-9]*)"
    r"(?:-((?:0|[1-9][0-9]*|[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9][0-9]*|[A-Za-z-][0-9A-Za-z-]*))*))?$"
)
PEP440_BETA_PATTERN = re.compile(r"^([0-9]+)\.([0-9]+)\.([0-9]+)b([0-9]+)$")
CORE_METADATA_VERSIONS = {"1.0", "1.1", "1.2", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6"}


@dataclass(frozen=True)
class ReleaseMetadata:
    release_version: str
    release_tag: str
    package_version: str
    package_base: str

    def environment(self) -> dict[str, str]:
        return {
            "RELEASE_VERSION": self.release_version,
            "RELEASE_TAG": self.release_tag,
            "PACKAGE_VERSION": self.package_version,
            "PACKAGE_BASE": self.package_base,
        }


def pep440_to_beta_semver(value: str) -> str:
    match = PEP440_BETA_PATTERN.fullmatch(value.strip())
    if match is None:
        return value.strip()
    return f"{match.group(1)}.{match.group(2)}.{match.group(3)}-beta.{match.group(4)}"


def validate_beta_version(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("release version must not be empty")
    if stripped.lower() == "latest" or stripped.lower().startswith("v"):
        raise ValueError("release version must not be latest and must not use a v prefix")
    normalized = pep440_to_beta_semver(stripped)
    match = SEMVER_PATTERN.fullmatch(normalized)
    if match is None:
        raise ValueError("release version must be SemVer, for example 0.1.0-beta.1")
    prerelease = match.group(4)
    if prerelease is None or not prerelease.lower().startswith("beta"):
        raise ValueError("this workflow only publishes beta prereleases such as 0.1.0-beta.1")
    return normalized


def read_project_version(repo_root: Path) -> str:
    pyproject = repo_root / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version")
    if not isinstance(version, str):
        raise ValueError("could not resolve project.version from pyproject.toml")
    return validate_beta_version(version)


def read_existing_tags(path: Path | None) -> set[str]:
    if path is None:
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def resolve_metadata(
    *,
    requested_version: str,
    repo_root: Path,
    existing_tags: set[str],
    allow_existing: bool = False,
) -> ReleaseMetadata:
    package_version = read_project_version(repo_root)
    release_version = (
        validate_beta_version(requested_version)
        if requested_version.strip()
        else package_version
    )
    release_tag = f"v{release_version}"
    if not allow_existing and release_tag in existing_tags:
        raise ValueError(
            f"release tag {release_tag} already exists; use replace_existing=true with an explicit release_version"
        )
    package_base = f"SimpleAITrading-{release_version}-win64-beta"
    return ReleaseMetadata(
        release_version=release_version,
        release_tag=release_tag,
        package_version=package_version,
        package_base=package_base,
    )


def python_distributions(directory: Path, *, package_version: str) -> tuple[Path, Path]:
    wheels = list(directory.glob("*.whl"))
    sdists = list(directory.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError("candidate must contain one wheel and one source distribution")
    wheel, sdist = wheels[0], sdists[0]
    wheel_fields = wheel.stem.split("-")
    source_name, _, source_version = sdist.name.removesuffix(".tar.gz").partition("-")
    if (
        len(wheel_fields) not in {5, 6}
        or wheel_fields[0] != "simple_ai_trading"
        or source_name != "simple_ai_trading"
        or pep440_to_beta_semver(wheel_fields[1]) != package_version
        or pep440_to_beta_semver(source_version) != package_version
    ):
        raise ValueError(
            "candidate distributions differ from the source package version"
        )
    return wheel, sdist


def _checkout_modules(repo_root: Path) -> dict[str, Path]:
    source = repo_root / "src"
    modules = {
        path.relative_to(source).as_posix(): path
        for path in (source / "simple_ai_trading").rglob("*.py")
        if path.is_file()
    }
    if not modules:
        raise ValueError("checkout contains no application Python sources")
    return modules


def _read_core_metadata(
    payload: bytes, artifact: str, expected_version: str
) -> Message:
    metadata = BytesParser(policy=policy.default).parsebytes(payload, headersonly=True)
    if metadata.defects:
        raise ValueError(f"{artifact} has malformed core metadata")
    (metadata_version, name, version) = (
        metadata.get_all(field, []) for field in ("Metadata-Version", "Name", "Version")
    )
    if len(metadata_version) != 1 or metadata_version[0] not in CORE_METADATA_VERSIONS:
        raise ValueError(f"{artifact} has an invalid core metadata version")
    if (
        len(name) != 1
        or re.sub(r"[-_.]+", "-", name[0]).lower() != "simple-ai-trading"
        or version != [expected_version]
    ):
        raise ValueError(
            f"{artifact} core metadata name or version differs from its filename"
        )
    requires_python = metadata.get_all("Requires-Python", [])
    if len(requires_python) > 1 or requires_python == [""]:
        raise ValueError(f"{artifact} has an invalid Requires-Python field")
    return metadata


def _verify_wheel_launchers(repo_root: Path, archive: ZipFile, info_root: str) -> None:
    project = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    expected = {
        "console_scripts": project.get("scripts", {}),
        "gui_scripts": project.get("gui-scripts", {}),
    }
    entrypoint_files = [
        member
        for member in archive.infolist()
        if member.filename.endswith(".dist-info/entry_points.txt")
    ]
    if not entrypoint_files and not any(expected.values()):
        return
    if (
        len(entrypoint_files) != 1
        or entrypoint_files[0].filename != f"{info_root}/entry_points.txt"
    ):
        raise ValueError("wheel must contain its unique entry_points.txt file")

    reader = ConfigParser(interpolation=None, delimiters=("=",))
    reader.optionxform = str
    try:
        reader.read_string(archive.read(entrypoint_files[0]).decode("utf-8"))
    except (UnicodeError, ConfigParserError) as exc:
        raise ValueError("wheel has malformed entry point metadata") from exc
    if reader.defaults():
        raise ValueError("wheel has malformed entry point metadata")
    observed = {
        group: dict(reader[group]) if group in reader else {} for group in expected
    }
    if observed != expected:
        raise ValueError("wheel launcher targets differ from the checked-out project")


def verify_wheel_sources(repo_root: Path, wheel: Path) -> Message:
    """Bind the packaged Python modules to the candidate source tree."""
    expected = _checkout_modules(repo_root)
    with ZipFile(wheel) as archive:
        modules = [
            member
            for member in archive.infolist()
            if member.filename.startswith("simple_ai_trading/")
            and member.filename.endswith(".py")
        ]
        members = {member.filename: member for member in modules}
        if members.keys() != expected.keys() or len(members) != len(modules):
            raise ValueError("wheel Python source set differs from the checkout")
        for name, path in expected.items():
            member = members[name]
            if (
                member.file_size != path.stat().st_size
                or archive.read(member) != path.read_bytes()
            ):
                raise ValueError(f"wheel Python source content differs: {name}")
        name, version, *_ = wheel.stem.split("-")
        info_root = f"{name}-{version}.dist-info"
        metadata_paths = [
            member
            for member in archive.infolist()
            if member.filename.endswith(".dist-info/METADATA")
        ]
        if (
            len(metadata_paths) != 1
            or metadata_paths[0].filename != f"{info_root}/METADATA"
        ):
            raise ValueError("wheel must contain its unique core METADATA file")
        metadata = _read_core_metadata(
            archive.read(metadata_paths[0]), "wheel", version
        )
        _verify_wheel_launchers(repo_root, archive, info_root)
        return metadata


def verify_sdist_sources(repo_root: Path, sdist: Path) -> Message:
    """Check the build manifest, core metadata and modules in the source archive."""
    remaining = {
        f"src/{name}": path for name, path in _checkout_modules(repo_root).items()
    }
    remaining["pyproject.toml"] = repo_root / "pyproject.toml"
    root_name = sdist.name.removesuffix(".tar.gz")
    metadata = None
    try:
        with tarfile.open(sdist, "r|gz") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if path.parts[:1] != (root_name,) or ".." in path.parts:
                    raise ValueError("source distribution has an unexpected root")
                name = path.relative_to(root_name).as_posix()
                if name == "PKG-INFO":
                    if metadata is not None or not member.isfile():
                        raise ValueError(
                            "source distribution must contain a unique PKG-INFO file"
                        )
                    with archive.extractfile(member) as reader:
                        metadata = _read_core_metadata(
                            reader.read(),
                            "source distribution",
                            root_name.split("-", 1)[1],
                        )
                    continue
                if name != "pyproject.toml" and not (
                    name.startswith("src/simple_ai_trading/") and name.endswith(".py")
                ):
                    continue
                source = remaining.pop(name, None)
                if source is None or not member.isfile():
                    raise ValueError(
                        f"source distribution has an unexpected or repeated file: {name}"
                    )
                if member.size == source.stat().st_size:
                    with archive.extractfile(member) as reader:
                        if reader.read() == source.read_bytes():
                            continue
                raise ValueError(f"source distribution content differs: {name}")
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise ValueError("unreadable source distribution") from exc
    if remaining:
        raise ValueError(f"source distribution is missing {min(remaining)}")
    if metadata is None:
        raise ValueError("source distribution is missing PKG-INFO")
    if tuple(map(int, metadata["Metadata-Version"].split("."))) < (2, 2):
        raise ValueError(
            "source distribution requires core metadata version 2.2 or newer"
        )
    return metadata


def verify_python_distribution_sources(
    repo_root: Path, wheel: Path, sdist: Path
) -> None:
    """Check both artifacts and bind the wheel to static dependency metadata."""
    wheel_metadata = verify_wheel_sources(repo_root, wheel)
    source_metadata = verify_sdist_sources(repo_root, sdist)
    dynamic = {field.lower() for field in source_metadata.get_all("Dynamic", [])}
    if dynamic & {"metadata-version", "name", "version"}:
        raise ValueError(
            "source distribution declares a required identity field dynamic"
        )
    for field in ("Requires-Python", "Requires-Dist", "Provides-Extra"):
        source_values = source_metadata.get_all(field, [])
        wheel_values = wheel_metadata.get_all(field, [])
        if field.lower() in dynamic:
            if (
                source_metadata["Metadata-Version"] == "2.6"
                and field != "Requires-Python"
            ):
                if wheel_values[: len(source_values)] != source_values:
                    raise ValueError(
                        f"wheel core metadata changes dynamic source values: {field}"
                    )
        elif sorted(wheel_values) != sorted(source_values):
            raise ValueError(
                f"wheel core metadata differs from source distribution: {field}"
            )


def write_github_env(path: Path, values: dict[str, str]) -> None:
    with path.open("a", encoding="utf-8") as env_file:
        for key, value in values.items():
            env_file.write(f"{key}={value}\n")


def write_github_output(path: Path, values: dict[str, str]) -> None:
    with path.open("a", encoding="utf-8") as output_file:
        for key, value in values.items():
            output_file.write(f"{key}={value}\n")


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve Simple AI Trading beta release metadata.")
    parser.add_argument("--requested-version", default="")
    parser.add_argument("--existing-tags-file", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--json-output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        metadata = resolve_metadata(
            requested_version=args.requested_version,
            repo_root=args.repo_root,
            existing_tags=read_existing_tags(args.existing_tags_file),
            allow_existing=args.allow_existing,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    values = metadata.environment()
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if "GITHUB_ENV" in os.environ:
        write_github_env(Path(os.environ["GITHUB_ENV"]), values)
    if "GITHUB_OUTPUT" in os.environ:
        write_github_output(Path(os.environ["GITHUB_OUTPUT"]), {key.lower(): value for key, value in values.items()})

    print(f"Release version: {metadata.release_version}")
    print(f"Release tag: {metadata.release_tag}")
    print(f"Package base: {metadata.package_base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
