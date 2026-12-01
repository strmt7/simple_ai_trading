from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from tools.check_portable_paths import (
    contains_workstation_path,
    inspect_diff,
    inspect_names,
)


def test_host_path_is_reported_without_exposing_the_value():
    drive = Path.cwd().drive or "V:"
    private = drive + chr(92) + "fixture" + chr(92) + "private-record.json"
    assert contains_workstation_path(repr(private))
    diff = "+++ b/config.py\n@@ -0,0 +1 @@\n+value = " + repr(private)
    errors = inspect_diff(diff)
    assert errors == [
        ("config.py", 1, "workstation path candidate; matching value withheld")
    ]
    assert private not in str(errors)


def test_relative_paths_urls_and_reserved_test_hosts_are_not_workstation_bindings():
    for line in [
        'Path("data") / "historical-research"',
        "https://example.invalid/docs",
        r"\\fixture.invalid\share\file",
        repr(r".venv\Scripts\python.exe"),
    ]:
        assert not contains_workstation_path(line)


def test_removing_old_path_and_private_binary_additions_are_distinct(tmp_path):
    private = str(tmp_path / "old-record.json")
    assert (
        inspect_diff(
            "+++ b/config.py\n@@ -1 +1 @@\n-" + private + "\n+root = configured_root"
        )
        == []
    )
    assert inspect_diff(
        "+++ b/data/storage-migrations/private.zip\nBinary files differ"
    ) == [
        ("<private-migration-content>", 0, "private migration data cannot be tracked")
    ]


def test_staged_audit_preserves_git_hunk_line_boundaries(tmp_path):
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "color.ui", "always"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "diff.noprefix", "true"], cwd=tmp_path, check=True)
    candidate = "V:" + chr(92) + "fixture" + chr(92) + "private-record.json"
    (tmp_path / "notes.txt").write_bytes(
        f"++ release annotation {candidate}\nreview text\u2028{candidate}\n".encode()
    )
    subprocess.run(["git", "add", "--", "notes.txt"], cwd=tmp_path, check=True)
    script = Path(__file__).resolve().parents[1] / "tools/check_portable_paths.py"
    result = subprocess.run(
        [sys.executable, str(script), "--staged"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "notes.txt:1: workstation path candidate" in result.stdout
    assert "notes.txt:2: workstation path candidate" in result.stdout
    assert candidate not in result.stdout + result.stderr


def test_git_diff_maps_separate_files_and_reserved_portable_paths():
    candidate = "V:" + chr(92) + "fixture"
    patch = "\n".join(
        (
            "diff --git a/first.md b/first.md",
            "+++ b/first.md",
            "@@ -1 +3 @@",
            "+++ b/" + candidate,
            "diff --git a/second.md b/second.md",
            "+++ b/second.md",
            "@@ -1 +8 @@",
            "+" + candidate,
        )
    )
    assert [(path, number) for path, number, _ in inspect_diff(patch)] == [
        ("first.md", 3),
        ("second.md", 8),
    ]
    assert len(inspect_names(["Data/Historical-Research/source.zip"])) == 1
    assert len(inspect_names(["DATA/STORAGE-MIGRATIONS"])) == 1
    assert inspect_names(["data/storage-migrations-guide.md"]) == []


def test_unc_source_literals_are_detected_before_and_after_string_escaping():
    host = "private-" + "machine"
    private = chr(92) * 2 + host + chr(92) + "share" + chr(92) + "evidence.bin"
    assert contains_workstation_path(private)
    assert contains_workstation_path(repr(private))


def test_real_staged_binary_cannot_bypass_the_private_content_gate(tmp_path):
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    private = tmp_path / "data/storage-migrations/private.zip"
    private.parent.mkdir(parents=True)
    private.write_bytes(bytes(range(256)))
    subprocess.run(
        ["git", "add", "--", "data/storage-migrations/private.zip"],
        cwd=tmp_path,
        check=True,
    )
    script = Path(__file__).resolve().parents[1] / "tools/check_portable_paths.py"
    result = subprocess.run(
        [sys.executable, str(script), "--staged"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "private migration data cannot be tracked" in result.stdout
    assert "private.zip" not in result.stdout


def test_active_runtime_has_no_workstation_path_constants():
    root = Path(__file__).resolve().parents[1]
    candidates = [
        *(root / "src").rglob("*.py"),
        *(root / "tools").glob("*.py"),
        *(root / "tools").glob("*.ps1"),
        *(root / "native/windows/src").glob("*.cpp"),
        *(root / "native/windows/src").glob("*.hpp"),
    ]
    violations = [
        (p.relative_to(root).as_posix(), n)
        for p in candidates
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if contains_workstation_path(line)
    ]
    assert not violations, "Workstation-path candidates (values withheld): " + repr(
        violations
    )
