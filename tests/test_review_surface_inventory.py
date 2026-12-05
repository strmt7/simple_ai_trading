import json
from pathlib import Path
import sys

import pytest

from tools import inventory_review_surface as inventory


def test_parser_does_not_execute_source() -> None:
    result = inventory.inspect_python(
        b"raise RuntimeError('must not run')\n", "safe.py"
    )
    assert result["mechanical_status"] == "ast_parsed_not_semantically_reviewed"
    assert result["lines"] == 1
    assert result["functions"] == 0


@pytest.mark.parametrize("source", [b"def broken(:\n", b"# coding: unknown-encoding\n"])
def test_parser_reports_invalid_input_without_source_text(source: bytes) -> None:
    result = inventory.inspect_python(source, "bad.py")
    assert result["mechanical_status"] == "parse_error"
    assert set(result) == {"mechanical_status", "error_type"}


def test_inventory_keeps_raw_data_metadata_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "src" / "ok.py"
    source.parent.mkdir()
    source.write_text("def f():\n    return 1\n", encoding="utf-8")
    # These deliberately nonexistent paths prove contents are not opened.
    paths = [
        "src/ok.py",
        "src/missing.py",
        "data/protected/partial.py",
        "tools/raw/partial.py",
        "docs/plan.md",
    ]
    records = b"".join(f"100644 {'a' * 40} 0\t{p}\0".encode() for p in paths)
    monkeypatch.setattr(inventory, "ROOT", tmp_path)
    monkeypatch.setattr(
        inventory,
        "git",
        lambda *args: records if args[0] == "ls-files" else b"test-head",
    )
    rows, summary = inventory.build_inventory()
    assert summary["tracked_path_count"] == 5
    assert summary["python_functions"] == 1
    assert summary["semantic_review_complete"] is False
    assert rows[0]["working_sha256"]
    assert rows[1]["mechanical_status"] == "missing_worktree_file"
    assert all(
        row["mechanical_status"] == "metadata_only_not_reviewed" for row in rows[2:]
    )
    assert not any("working_sha256" in row for row in rows[2:])


def test_unmerged_index_rejects_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inventory, "git", lambda *args: b"100644 abc 1\tsrc/a.py\0")
    with pytest.raises(ValueError, match="unmerged"):
        inventory.build_inventory()


def test_public_docstring_counts_exclude_private_code_and_implicit_arguments() -> None:
    result = inventory.inspect_python(
        b'''def bare(value: int) -> int:
    def nested(argument: int) -> int:
        return argument
    return nested(value)

async def stream(*items) -> list[int]:
    """Yield the supplied items.

    Args:
        items: Supplied values.

    Yields:
        One supplied value at a time.
    """
    yield 1

class Public:
    def read(self) -> None:
        """Read the current value."""

    def query(self, *, limit: int) -> int:
        """Look up the current value."""
        return limit

    def _hidden(self, value) -> int:
        return value

class _Internal:
    def method(self, value) -> int:
        return value
''',
        "public.py",
        include_function_contracts=True,
    )

    assert result["public_functions"] == 4
    assert result["missing_docstrings"] == 1
    assert result["missing_args_sections"] == 2
    assert result["missing_result_sections"] == 2


def test_opt_in_inventory_reports_public_application_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_path = tmp_path / "src" / "simple_ai_trading" / "app.py"
    tool_path = tmp_path / "tools" / "tool.py"
    tracked = [app_path, tool_path]
    for path in tracked:
        path.parent.mkdir(parents=True)
        path.write_text("def f(value) -> int:\n    return value\n", encoding="utf-8")
    records = b"".join(
        f"100644 {'a' * 40} 0\t{path.relative_to(tmp_path).as_posix()}\0".encode()
        for path in tracked
    )
    monkeypatch.setattr(inventory, "ROOT", tmp_path)
    monkeypatch.setattr(
        inventory,
        "git",
        lambda *args: records if args[0] == "ls-files" else b"test-head",
    )
    rows, summary = inventory.build_inventory()
    assert "public_function_contracts" not in summary
    assert all("public_functions" not in row for row in rows)

    output = tmp_path / "docs" / "review" / "function-contracts"
    monkeypatch.setattr(
        sys, "argv", ["inventory", "--output-dir", str(output), "--function-contracts"]
    )
    inventory.main()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    public = summary["public_function_contracts"]
    assert public["modules"] == 1
    assert public["counts"] == {
        "public_functions": 1,
        "missing_docstrings": 1,
        "missing_args_sections": 1,
        "missing_result_sections": 1,
    }
    columns = (output / "inventory.tsv").read_text(encoding="utf-8").splitlines()[0]
    assert columns.split("\t")[-4:] == list(public["counts"])


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_inventory_can_retry_when_summary_creation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup_fails: bool
) -> None:
    output = tmp_path / "docs" / "review" / "retry"
    summary = output / "summary.json"
    manifest = output / "inventory.tsv"
    monkeypatch.setattr(inventory, "ROOT", tmp_path)
    monkeypatch.setattr(inventory, "build_inventory", lambda **_: ([], {"count": 0}))
    monkeypatch.setattr(sys, "argv", ["inventory", "--output-dir", str(output)])
    real_open = Path.open

    def open_with_broken_summary(path: Path, *args, **kwargs):
        if path == summary:
            assert manifest.is_file()
            raise OSError("simulated output failure")
        return real_open(path, *args, **kwargs)

    real_unlink = Path.unlink

    def unlink_with_broken_manifest(path: Path, *args, **kwargs) -> None:
        if path == manifest:
            raise OSError("simulated cleanup failure")
        real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as attempt:
        attempt.setattr(Path, "open", open_with_broken_summary)
        if cleanup_fails:
            attempt.setattr(Path, "unlink", unlink_with_broken_manifest)
        with pytest.raises(OSError, match="simulated output failure") as failure:
            inventory.main()

    if cleanup_fails:
        assert "simulated cleanup failure" in failure.value.__notes__[0]
        assert manifest.is_file()
        manifest.unlink()
    assert not manifest.exists()
    assert not summary.exists()
    inventory.main()
    report = json.loads(summary.read_text(encoding="utf-8"))
    assert report["count"] == 0
    assert manifest.read_text(encoding="utf-8").startswith("path\tindex_blob\t")
