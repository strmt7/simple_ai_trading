from pathlib import Path
import subprocess

import pytest
from tools import prepare_test_history as history


def _git(root: Path, *arguments: str, payload: bytes | None = None) -> str:
    return (
        subprocess.check_output(
            ["git", *arguments], cwd=root, input=payload, timeout=10
        )
        .decode("ascii")
        .strip()
    )


def _blob(root: Path, payload: bytes) -> str:
    return _git(root, "hash-object", "-w", "--stdin", payload=payload)


@pytest.fixture
def original_source(tmp_path, monkeypatch):
    root = tmp_path / "checkout 100%"
    root.mkdir()
    _git(root, "init", "--quiet", "--initial-branch=main")
    samples = {"a.txt": b"original\r\nline\0", "z-empty.raw": b""}
    data = _git(
        root,
        "mktree",
        payload="".join(
            f"100644 blob {_blob(root, data)}\t{name}\n"
            for name, data in samples.items()
        ).encode(),
    )
    attributes = _blob(root, b"data/z-empty.raw export-ignore\n")
    tree = _git(root, "mktree", payload=f"040000 tree {data}\tdata\n".encode())
    excluded = _git(
        root,
        "mktree",
        payload=(
            f"100644 blob {attributes}\t.gitattributes\n040000 tree {data}\tdata\n"
        ).encode(),
    )
    monkeypatch.setattr(history, "_RETAINED_DATA_SOURCE", tree)
    monkeypatch.setattr(history, "_RETAINED_DATA_TREE", data)
    return root, samples, excluded


def test_original_input_replay_preserves_source_bytes_and_reuses_files(original_source):
    root, samples, _ = original_source
    history.restore_original_research_inputs(root)
    paths = {root / "data" / name: value for name, value in samples.items()}
    identities = {path: path.stat().st_mtime_ns for path in paths}
    assert {path: path.read_bytes() for path in paths} == paths

    history.restore_original_research_inputs(root)

    assert {path: path.stat().st_mtime_ns for path in paths} == identities
    assert not list((root / "data").glob(".restore-research-*"))


def test_existing_original_input_conflict_prevents_partial_restore(original_source):
    root, _, _ = original_source
    target = root / "data"
    target.mkdir()
    conflict = target / "z-empty.raw"
    conflict.write_bytes(b"operator data")

    with pytest.raises(ValueError, match="existing retained input conflicts"):
        history.restore_original_research_inputs(root)

    assert list(target.iterdir()) == [conflict]
    assert conflict.read_bytes() == b"operator data"


def test_omitted_archive_entry_prevents_publishing_any_inputs(
    original_source, monkeypatch
):
    root, _, excluded = original_source
    monkeypatch.setattr(history, "_RETAINED_DATA_SOURCE", excluded)

    with pytest.raises(ValueError, match="archive omitted original Git paths"):
        history.restore_original_research_inputs(root)

    assert not list((root / "data").iterdir())


def test_original_inputs_require_the_frozen_tree(original_source, monkeypatch):
    root, _, _ = original_source
    monkeypatch.setattr(history, "_RETAINED_DATA_TREE", "f" * 40)

    with pytest.raises(ValueError, match="retained data tree differs"):
        history.restore_original_research_inputs(root)

    assert not (root / "data").exists()
