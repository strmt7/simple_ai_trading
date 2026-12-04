from __future__ import annotations

import os
from pathlib import Path
import stat

import pytest

from simple_ai_trading import storage


@pytest.fixture(params=["json", "bytes"])
def write_candidate(request):
    def write(path, mode=0o600):
        if request.param == "json":
            storage.write_json_atomic(path, {"cash": 10}, indent=None, mode=mode)
        else:
            storage.write_bytes_atomic(path, b'{"cash": 10}\n', mode=mode)

    return write


def test_atomic_writer_finishes_permission_changes_before_publication(
    tmp_path, monkeypatch, write_candidate
) -> None:
    target = tmp_path / "profile 100%.json"
    original = b'{"cash": 5}\n'
    replacement = b'{"cash": 10}\n'
    target.write_bytes(original)
    real_chmod = os.chmod
    changes = []

    def chmod_before_publication(path, mode):
        if path == target:
            raise PermissionError("published file cannot be reopened for attributes")
        assert Path(path).parent == target.parent
        assert target.read_bytes() == original
        assert Path(path).read_bytes() == replacement
        changes.append(mode)
        real_chmod(path, mode)

    with monkeypatch.context() as patch:
        patch.setattr(storage.os, "chmod", chmod_before_publication)
        write_candidate(target)

    assert changes == [0o600]
    assert target.read_bytes() == replacement
    if os.name != "nt":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_writer_leaves_original_when_permissions_cannot_be_set(
    tmp_path, monkeypatch, write_candidate
) -> None:
    target = tmp_path / "profile 100%.json"
    original = b'{"cash": 5}\n'
    target.write_bytes(original)

    def deny_chmod(_path, _mode):
        raise PermissionError("temporary file attributes cannot be changed")

    with monkeypatch.context() as patch:
        patch.setattr(storage.os, "chmod", deny_chmod)
        with pytest.raises(PermissionError, match="temporary file attributes"):
            write_candidate(target)

    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_writer_preserves_read_only_mode_through_replacement(
    tmp_path, write_candidate
) -> None:
    target = tmp_path / "existing.json"
    target.write_bytes(b"old")
    write_candidate(target, mode=0o400)
    try:
        assert target.read_bytes() == b'{"cash": 10}\n'
        assert not target.stat().st_mode & stat.S_IWRITE
    finally:
        target.chmod(0o600)


def test_strict_json_write_preserves_the_previous_document_on_nonfinite_input(
    tmp_path: Path,
) -> None:
    target = tmp_path / "profile.json"
    original = b'{"value": 10}\n'
    target.write_bytes(original)

    with pytest.raises(ValueError, match="Out of range float"):
        storage.write_json_atomic(target, {"value": float("inf")}, allow_nan=False)

    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]
