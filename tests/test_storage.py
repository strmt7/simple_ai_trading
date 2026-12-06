from __future__ import annotations

import errno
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


def test_atomic_writer_closes_descriptor_when_stream_creation_fails(
    tmp_path, monkeypatch, write_candidate
) -> None:
    target = tmp_path / "profile.json"
    target.write_bytes(b"original")
    descriptors: list[int] = []

    def fail_open(descriptor, *_args, **_kwargs):
        descriptors.append(descriptor)
        raise OSError("temporary stream unavailable")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(storage.os, "fdopen", fail_open)
            with pytest.raises(OSError, match="temporary stream unavailable"):
                write_candidate(target)
        assert len(descriptors) == 1
        with pytest.raises(OSError) as error:
            os.fstat(descriptors[0])
        assert error.value.errno == errno.EBADF
        assert target.read_bytes() == b"original"
        assert list(tmp_path.iterdir()) == [target]
    finally:
        for descriptor in descriptors:
            try:
                os.close(descriptor)
            except OSError as error:
                if error.errno != errno.EBADF:
                    raise


def test_atomic_writer_reports_cleanup_failure_with_the_original_error(
    tmp_path, monkeypatch, write_candidate
) -> None:
    target = tmp_path / "profile.json"
    target.write_bytes(b"original")
    original_error = OSError("temporary attribute update failed")
    retained_temporary_paths: list[Path] = []

    def fail_chmod(_path, _mode):
        raise original_error

    def fail_unlink(path, *, missing_ok=False):
        retained_temporary_paths.append(path)
        raise OSError("temporary cleanup failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage.os, "chmod", fail_chmod)
        patch.setattr(Path, "unlink", fail_unlink)
        with pytest.raises(OSError) as raised:
            write_candidate(target)
    assert raised.value is original_error
    assert len(retained_temporary_paths) == 1
    temporary_file = retained_temporary_paths[0]
    assert (
        f"Could not remove temporary file {temporary_file}" in raised.value.__notes__[0]
    )
    assert "temporary cleanup failed" in raised.value.__notes__[0]
    assert target.read_bytes() == b"original"
    temporary_file.unlink()


def test_atomic_writer_keeps_the_original_error_if_staging_file_is_already_absent(
    tmp_path, monkeypatch, write_candidate
) -> None:
    target = tmp_path / "profile.json"
    target.write_bytes(b"original")
    original_error = OSError("temporary file was removed")

    def remove_staging_file(path, _mode):
        Path(path).unlink()
        raise original_error

    with monkeypatch.context() as patch:
        patch.setattr(storage.os, "chmod", remove_staging_file)
        with pytest.raises(OSError) as raised:
            write_candidate(target)
    assert raised.value is original_error
    assert not getattr(raised.value, "__notes__", ())
    assert target.read_bytes() == b"original"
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


@pytest.fixture(params=["json", "bytes"])
def write_new_candidate(request):
    def write(path, *, policy=False):
        if request.param == "json":
            storage.write_json_atomic(
                path, {"cash": 10}, indent=None, replace_existing=policy
            )
        else:
            storage.write_bytes_atomic(path, b'{"cash": 10}\n', replace_existing=policy)

    return write


def test_atomic_new_publication_preserves_existing_and_competing_destination(
    tmp_path, monkeypatch, write_new_candidate
):
    target = tmp_path / "new.json"
    write_new_candidate(target)
    assert target.read_bytes() == b'{"cash": 10}\n'
    original = target.read_bytes()
    with pytest.raises(FileExistsError):
        write_new_candidate(target)
    assert target.read_bytes() == original
    target.unlink()
    link = os.link

    def competing(source, destination):
        Path(destination).write_bytes(b"competing synthetic evidence")
        return link(source, destination)

    monkeypatch.setattr(storage.os, "link", competing)
    with pytest.raises(FileExistsError):
        write_new_candidate(target)
    assert target.read_bytes() == b"competing synthetic evidence"
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_new_publication_fails_closed_when_link_unavailable(
    tmp_path, monkeypatch, write_new_candidate
):
    target = tmp_path / "new.json"

    def unavailable(*args):
        raise OSError("hard link unavailable")

    monkeypatch.setattr(storage.os, "link", unavailable)
    with pytest.raises(OSError, match="hard link unavailable"):
        write_new_candidate(target)
    assert not list(tmp_path.iterdir())


def test_atomic_new_publication_rejects_coercive_policy_before_directory(
    tmp_path, write_new_candidate
):
    target = tmp_path / "not-created" / "new.json"
    with pytest.raises(ValueError, match="native boolean"):
        write_new_candidate(target, policy=1)
    assert not target.parent.exists()


def test_atomic_new_publication_reports_successful_link_when_alias_cleanup_fails(
    tmp_path, monkeypatch, write_new_candidate
):
    target = tmp_path / "new.json"
    unlink = Path.unlink

    def unavailable(path, **kwargs):
        if path != target:
            raise OSError("alias cleanup denied")
        return unlink(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", unavailable)
        with pytest.raises(OSError, match="alias cleanup denied") as error:
            write_new_candidate(target)
    assert any("Destination was published" in note for note in error.value.__notes__)
    assert target.read_bytes() == b'{"cash": 10}\n'
    for path in tmp_path.iterdir():
        if path != target:
            path.unlink()


def test_atomic_new_publication_syncs_completed_bytes_before_link(
    tmp_path, monkeypatch, write_new_candidate
):
    target = tmp_path / "new.json"
    fsync, link = os.fsync, os.link
    events = []

    def synced(descriptor):
        events.append("sync")
        return fsync(descriptor)

    def published(source, destination):
        assert events == ["sync"]
        assert Path(source).read_bytes() == b'{"cash": 10}\n'
        events.append("link")
        return link(source, destination)

    monkeypatch.setattr(storage.os, "fsync", synced)
    monkeypatch.setattr(storage.os, "link", published)
    write_new_candidate(target)
    assert events == ["sync", "link"]


def test_duckdb_companion_paths_protect_resolved_and_requested_storage_roles(tmp_path):
    from simple_ai_trading.storage import (
        duckdb_companion_paths,
        path_overlaps_duckdb_storage,
    )

    warehouse = tmp_path / "warehouse.duckdb"
    warehouse.write_bytes(b"generated warehouse evidence")
    expected = tuple(
        warehouse.with_name(warehouse.name + suffix)
        for suffix in (".wal", ".writer.lock", ".writer.lock.recovery", ".tmp")
    )
    assert duckdb_companion_paths(warehouse) == expected
    for candidate in (warehouse, *expected, expected[-1] / "spill.json"):
        assert path_overlaps_duckdb_storage(candidate, warehouse)
    assert not path_overlaps_duckdb_storage(tmp_path / "independent.json", warehouse)
    alias = tmp_path / "warehouse-alias.duckdb"
    try:
        alias.hardlink_to(warehouse)
    except OSError as exc:
        pytest.skip(f"hard links unavailable: {exc}")
    assert path_overlaps_duckdb_storage(alias, warehouse)
    link = tmp_path / "warehouse-link.duckdb"
    try:
        link.symlink_to(warehouse)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    assert len(duckdb_companion_paths(link)) == 8
    for candidate in (
        warehouse.with_name(warehouse.name + ".writer.lock.recovery"),
        link.with_name(link.name + ".writer.lock.recovery"),
        warehouse.with_name(warehouse.name + ".tmp") / "spill.json",
    ):
        assert path_overlaps_duckdb_storage(candidate, link)
