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

_PRERELEASE_IDENTIFIER = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
SEMVER_PATTERN = re.compile(
    r"^(0|[1-9][0-9]*)\."
    r"(0|[1-9][0-9]*)\."
    r"(0|[1-9][0-9]*)"
    rf"(?:-({_PRERELEASE_IDENTIFIER}(?:\.{_PRERELEASE_IDENTIFIER})*))?$"
)
PEP440_BETA_PATTERN = re.compile(r"^([0-9]+)\.([0-9]+)\.([0-9]+)b([0-9]+)$")
CORE_METADATA_VERSIONS = {"1.0", "1.1", "1.2", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6"}


@dataclass(frozen=True)
class ReleaseMetadata:
    """Keep package identity and the requested beta artifact label together."""

    release_version: str
    release_tag: str
    package_version: str
    package_base: str

    def environment(self) -> dict[str, str]:
        """Return the release identifiers used by the workflow and its receipt."""
        return {
            "RELEASE_VERSION": self.release_version,
            "RELEASE_TAG": self.release_tag,
            "PACKAGE_VERSION": self.package_version,
            "PACKAGE_BASE": self.package_base,
        }


def pep440_to_beta_semver(value: str) -> str:
    """Convert a numeric PEP 440 beta label to its SemVer spelling.

    Args:
        value: Candidate package or release label.

    Returns:
        The converted beta label, or the trimmed input for other spellings.
    """
    match = PEP440_BETA_PATTERN.fullmatch(value.strip())
    if match is None:
        return value.strip()
    return f"{match.group(1)}.{match.group(2)}.{match.group(3)}-beta.{match.group(4)}"


def validate_beta_version(value: str) -> str:
    """Normalize a release label to a beta SemVer without its tag prefix.

    Args:
        value: A SemVer beta label or its numeric PEP 440 spelling.

    Returns:
        Beta SemVer for the artifact name and GitHub tag.

    Raises:
        ValueError: The label is empty, malformed or outside the beta scope.
    """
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
    """Read the declared package version and convert it to beta SemVer.

    Args:
        repo_root: Checkout containing the build manifest.

    Returns:
        Beta SemVer declared by the source package.

    Raises:
        ValueError: The manifest or its package version is invalid.
    """
    version = _checked_project(repo_root).get("version")
    if not isinstance(version, str):
        raise ValueError("could not resolve project.version from pyproject.toml")
    return validate_beta_version(version)


def read_existing_tags(path: Path | None) -> set[str]:
    """Read the tag inventory supplied to release metadata resolution.

    Args:
        path: UTF-8 file with one tag per line. None selects an empty inventory.

    Returns:
        The unique nonempty tag names with surrounding whitespace stripped.
    """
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
    """Resolve the package identity and requested artifact label.

    Args:
        requested_version: Beta label override. Blank selects the package version.
        repo_root: Checkout containing the build manifest.
        existing_tags: Git tags to check for a conflicting release label.
        allow_existing: Whether the caller permits reusing a matching tag.

    Returns:
        Validated package version, release version, tag and portable base name.

    Raises:
        ValueError: The package identity, requested label or existing tag
            conflicts with the release contract.
    """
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
    """Locate the single wheel and source archive for the requested package.

    Args:
        directory: Directory containing the built distributions.
        package_version: Expected package version in beta SemVer.

    Returns:
        The wheel path followed by the source archive path.

    Raises:
        ValueError: The directory lacks a unique matching artifact pair.
    """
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


@dataclass(frozen=True)
class _ProjectReadme:
    source_name: str | None
    content_type: str
    description: str


def _checked_project(repo_root: Path) -> dict[str, object]:
    try:
        project = tomllib.loads(
            (repo_root / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError("checkout project manifest is unavailable or invalid") from exc
    if not isinstance(project, dict):
        raise ValueError("checkout project manifest is unavailable or invalid")
    return project


def _python_specifiers(requirement: str | None) -> set[str] | None:
    """Keep absent metadata distinct and normalize spacing between clauses."""
    if requirement is None:
        return None
    return {
        re.sub(r"^([<>=!~]+)\s+", r"\1", clause.strip())
        for clause in requirement.split(",")
        if clause.strip()
    }


def _verify_python_requirement(
    project: dict[str, object], metadata: Message, artifact: str
) -> None:
    """Check the metadata's Python compatibility against the static manifest."""
    declared = project.get("requires-python")
    if declared is None:
        return
    if not isinstance(declared, str) or not declared.strip():
        raise ValueError("checkout has an invalid requires-python declaration")
    if _python_specifiers(metadata.get("Requires-Python")) != _python_specifiers(
        declared
    ):
        raise ValueError(f"{artifact} Requires-Python differs from the checkout")


def _project_readme(
    repo_root: Path, project: dict[str, object]
) -> _ProjectReadme | None:
    """Resolve the static readme declared in the local build manifest."""
    declaration = project.get("readme")
    if declaration is None:
        return None
    if isinstance(declaration, str):
        file_name, literal = declaration, None
        content_type = {
            ".md": "text/markdown",
            ".rst": "text/x-rst",
        }.get(Path(declaration).suffix.lower())
    elif isinstance(declaration, dict):
        file_name, literal = declaration.get("file"), declaration.get("text")
        content_type = declaration.get("content-type")
    else:
        raise ValueError("checkout has an invalid project readme declaration")
    if (
        not isinstance(content_type, str)
        or not content_type.strip()
        or (file_name is None) == (literal is None)
    ):
        raise ValueError("checkout has an invalid project readme declaration")

    source_name = None
    if file_name is not None:
        if not isinstance(file_name, str) or not file_name:
            raise ValueError("checkout has an invalid project readme file")
        relative = Path(file_name)
        source = repo_root / relative
        try:
            inside = source.resolve().is_relative_to(repo_root.resolve())
        except (OSError, RuntimeError) as exc:
            raise ValueError("checkout readme path is unavailable") from exc
        if relative.is_absolute() or ".." in relative.parts or not inside:
            raise ValueError("checkout readme must be inside the source tree")
        source_name = relative.as_posix()
        try:
            literal = source.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ValueError("checkout readme is unavailable or invalid UTF-8") from exc

    if not isinstance(literal, str):
        raise ValueError("checkout has invalid project readme text")
    description = literal.replace("\r\n", "\n").replace("\r", "\n")
    # Setuptools writes a final newline for a nonempty package description.
    if description and not description.endswith("\n"):
        description += "\n"
    return _ProjectReadme(source_name, content_type, description)


def _verify_readme_metadata(
    payload: bytes, metadata: Message, expected: _ProjectReadme | None, artifact: str
) -> None:
    """Bind packaged UTF-8 description bytes and media type to the manifest."""
    if expected is None:
        return
    if metadata.get_all("Description-Content-Type", []) != [expected.content_type]:
        raise ValueError(f"{artifact} README content type differs from the checkout")
    boundary = re.search(rb"\r?\n\r?\n", payload)
    body = payload[boundary.end() :] if boundary is not None else b""
    try:
        description = body.decode("utf-8").replace("\r\n", "\n")
    except UnicodeError as exc:
        raise ValueError(f"{artifact} README is not UTF-8") from exc
    if description != expected.description or metadata.get_all("Description", []):
        raise ValueError(f"{artifact} README differs from the checkout")


def _verify_wheel_launchers(
    project: dict[str, object], archive: ZipFile, info_root: str
) -> None:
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
    """Bind wheel source and metadata to the candidate checkout.

    Args:
        repo_root: Checkout containing the project manifest and Python source.
        wheel: Built wheel for that checkout.

    Returns:
        Verified core metadata after checking launcher targets and README.

    Raises:
        ValueError: The artifact differs from the supported project inputs.
    """
    project = _checked_project(repo_root)
    readme = _project_readme(repo_root, project)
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
        payload = archive.read(metadata_paths[0])
        metadata = _read_core_metadata(payload, "wheel", version)
        _verify_python_requirement(project, metadata, "wheel")
        _verify_readme_metadata(payload, metadata, readme, "wheel")
        _verify_wheel_launchers(project, archive, info_root)
        return metadata


def verify_sdist_sources(repo_root: Path, sdist: Path) -> Message:
    """Bind the source archive's build inputs to the candidate checkout.

    Args:
        repo_root: Checkout containing the manifest, README and Python sources.
        sdist: Compressed source archive for that checkout.

    Returns:
        Verified core metadata, including the static project description.

    Raises:
        ValueError: The archive is unreadable, inconsistent or missing inputs.
    """
    manifest = repo_root / "pyproject.toml"
    project = _checked_project(repo_root)
    readme = _project_readme(repo_root, project)
    remaining = {
        f"src/{name}": path for name, path in _checkout_modules(repo_root).items()
    }
    static_files = {"pyproject.toml"}
    remaining["pyproject.toml"] = manifest
    if readme is not None and readme.source_name is not None:
        static_files.add(readme.source_name)
        remaining[readme.source_name] = repo_root / readme.source_name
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
                        payload = reader.read()
                    metadata = _read_core_metadata(
                        payload, "source distribution", root_name.split("-", 1)[1]
                    )
                    _verify_python_requirement(project, metadata, "source distribution")
                    _verify_readme_metadata(
                        payload, metadata, readme, "source distribution"
                    )
                    continue
                if name not in static_files and not (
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
    """Verify built distributions against their shared checkout.

    Args:
        repo_root: Checkout used to build the wheel and source archive.
        wheel: Built wheel containing the application and launchers.
        sdist: Built source archive containing the project source.

    Returns:
        None after source, static metadata and dependencies agree.

    Raises:
        ValueError: An artifact is inconsistent with the checkout or the
            declared dependency metadata.
    """
    wheel_metadata = verify_wheel_sources(repo_root, wheel)
    source_metadata = verify_sdist_sources(repo_root, sdist)
    dynamic = {field.lower() for field in source_metadata.get_all("Dynamic", [])}
    if dynamic & {"metadata-version", "name", "version"}:
        raise ValueError(
            "source distribution declares a required identity field dynamic"
        )
    if "requires-python" not in dynamic and _python_specifiers(
        wheel_metadata.get("Requires-Python")
    ) != _python_specifiers(source_metadata.get("Requires-Python")):
        raise ValueError(
            "wheel core metadata differs from source distribution: Requires-Python"
        )
    for field in ("Requires-Dist", "Provides-Extra"):
        source_values = source_metadata.get_all(field, [])
        wheel_values = wheel_metadata.get_all(field, [])
        if field.lower() in dynamic:
            if source_metadata["Metadata-Version"] == "2.6":
                if wheel_values[: len(source_values)] != source_values:
                    raise ValueError(
                        f"wheel core metadata changes dynamic source values: {field}"
                    )
        elif sorted(wheel_values) != sorted(source_values):
            raise ValueError(
                f"wheel core metadata differs from source distribution: {field}"
            )


def write_github_env(path: Path, values: dict[str, str]) -> None:
    """Append release metadata to an Actions environment file.

    Args:
        path: Environment file supplied by the workflow.
        values: Single-line names and values ready for the workflow file.

    Returns:
        None after writing the supplied environment entries.
    """
    with path.open("a", encoding="utf-8") as env_file:
        for key, value in values.items():
            env_file.write(f"{key}={value}\n")


def write_github_output(path: Path, values: dict[str, str]) -> None:
    """Append release metadata to an Actions step output file.

    Args:
        path: Step output file supplied by the workflow.
        values: Single-line output names and values.

    Returns:
        None after writing the supplied step outputs.
    """
    with path.open("a", encoding="utf-8") as output_file:
        for key, value in values.items():
            output_file.write(f"{key}={value}\n")


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """Parse metadata options without resolving the package version.

    Args:
        argv: Command arguments without the executable name.

    Returns:
        Parsed options for the checkout, label, tag inventory and outputs.
    """
    parser = argparse.ArgumentParser(description="Resolve Simple AI Trading beta release metadata.")
    parser.add_argument("--requested-version", default="")
    parser.add_argument("--existing-tags-file", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--json-output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Resolve and report the candidate's metadata.

    Args:
        argv: Explicit command arguments, or None to read the process arguments.

    Returns:
        Zero after reporting the metadata or one for an invalid release contract.
    """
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
