"""Small dependency invariants; no venue, account or captured data access."""

from pathlib import Path
import re
import tomllib

from simple_ai_trading.polymarket_live_settlement import (
    POLYMARKET_UNIFIED_SDK_VERSION,
)


ROOT = Path(__file__).resolve().parents[1]


def test_tornado_optional_security_pin_matches_lock() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = project["project"]["optional-dependencies"]["microstructure"]
    version, marker = next(
        item.removeprefix("tornado==")
        for item in requirements
        if item.startswith("tornado==")
    ).split("; ", 1)
    assert tuple(int(part) for part in version.split(".")) >= (6, 6, 1)
    assert marker == "python_version < '3.14'"
    assert f"hftbacktest==2.4.4; {marker}" in requirements
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert [
        item["version"] for item in lock["package"] if item["name"] == "tornado"
    ] == [version]


def test_urllib3_security_floor_and_lock_exclude_deflate_loop_versions() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "urllib3>=2.8.0,<3" in project["project"]["dependencies"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = [
        item["version"] for item in lock["package"] if item["name"] == "urllib3"
    ]
    assert len(versions) == 1
    version = tuple(int(part) for part in versions[0].split("."))
    assert (2, 8, 0) <= version < (3, 0, 0)


def test_settlement_dependency_matches_the_audited_adapter() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = project["project"]["optional-dependencies"]["polymarket-live"]
    assert f"polymarket-client=={POLYMARKET_UNIFIED_SDK_VERSION}" in requirements


def test_image_and_tls_security_floors_cover_every_installation_route() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "certifi>=2026.10.19" in project["project"]["dependencies"]
    extras = project["project"]["optional-dependencies"]
    assert "pillow>=13.0.0,<14" in extras["reporting"]
    assert "pillow>=13.0.0,<14; python_version < '3.14'" in extras["microstructure"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    for name, minimum, maximum in (
        ("certifi", (2026, 10, 19), None),
        ("pillow", (13, 0, 0), (14, 0, 0)),
    ):
        versions = [item["version"] for item in lock["package"] if item["name"] == name]
        assert len(versions) == 1
        version = tuple(int(part) for part in versions[0].split("."))
        assert version >= minimum
        assert maximum is None or version < maximum


def test_ruff_dependency_matches_workflow_and_explicit_rule_contract() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirement = next(
        item
        for item in project["dependency-groups"]["test"]
        if item.startswith("ruff==")
    )
    version = requirement.split("==", 1)[1]
    workflow = (ROOT / ".github/workflows/ruff.yml").read_text(encoding="utf-8")
    assert f"version: {version}\n" in workflow
    assert project["tool"]["ruff"]["lint"]["select"] == ["E4", "E7", "E9", "F"]
    assert project["tool"]["ruff"]["force-exclude"] is True
    assert "docs/model-research/**/raw/**" in project["tool"]["ruff"]["extend-exclude"]
    assert "data/**/raw/**" in project["tool"]["ruff"]["extend-exclude"]


def test_super_linter_excludes_both_raw_roots_not_authored_research() -> None:
    workflow = (ROOT / ".github/workflows/super-linter.yml").read_text(encoding="utf-8")
    line = next(
        line for line in workflow.splitlines() if "FILTER_REGEX_EXCLUDE:" in line
    )
    pattern = line.split(":", 1)[1].strip()
    for path in (
        "data/example/raw/source.md",
        "docs/model-research/polymarket/raw/example/source.md",
        "/runner/project/data/example/raw/source.md",
        "docs/review/2026-09-04/paradex-fee-source/fees.md",
        "docs/review/2026-09-04/paradex-fee-source/profiles.md",
    ):
        assert re.search(pattern, path)
    for path in (
        "docs/review/2026-09-04/model-evidence-reassessment.md",
        "docs/review/2026-09-04/paradex-fee-source/review.md",
        "docs/model-research/polymarket/review.md",
        "src/simple_ai_trading/model_lab.py",
    ):
        assert not re.search(pattern, path)
