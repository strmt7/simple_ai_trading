"""Small filesystem persistence helpers."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_REPLACE_RETRY_DELAYS_SECONDS = (0.025, 0.05, 0.10, 0.20, 0.40, 0.80)


def paths_refer_to_same_file(first: Path, second: Path) -> bool:
    """Compare normalized paths and existing filesystem identities.

    Args:
        first: First filesystem path.
        second: Second filesystem path.

    Returns:
        True when the paths resolve to the same name or existing file.

    Raises:
        OSError: An identity check fails for a reason other than absence.
    """
    if Path(os.path.realpath(first)) == Path(os.path.realpath(second)):
        return True
    try:
        return first.samefile(second)
    except FileNotFoundError:
        return False


def sqlite_companion_paths(database: Path) -> tuple[Path, ...]:
    """Return SQLite's companion filenames for the requested and resolved paths.

    Args:
        database: SQLite database path, whether or not it has been created.

    Returns:
        The rollback journal, WAL and shared-memory paths.
    """
    return tuple(
        path.parent / f"{path.name}{suffix}"
        for path in dict.fromkeys((database, Path(os.path.realpath(database))))
        for suffix in ("-journal", "-wal", "-shm")
    )


def duckdb_companion_paths(database: Path) -> tuple[Path, ...]:
    """Identify all owned DuckDB storage and writer-recovery companions.

    Args:
        database: Requested persistent DuckDB database path.

    Returns:
        Unique WAL, writer lock, recovery guard and temporary directory names
        for both the requested path and its resolved file identity.
    """
    return tuple(
        dict.fromkeys(
            path.with_name(path.name + suffix)
            for path in (database, Path(os.path.realpath(database)))
            for suffix in (".wal", ".writer.lock", ".writer.lock.recovery", ".tmp")
        )
    )


def path_overlaps_duckdb_storage(path: Path, database: Path) -> bool:
    """Detect aliases to the warehouse, companions or spill-directory contents.

    Args:
        path: Requested external input or report destination.
        database: Persistent DuckDB file whose owned names must be protected.

    Returns:
        True for a normalized or existing file alias, or a temporary descendant.

    Raises:
        OSError: An existing file identity cannot be safely determined.
    """
    companions = duckdb_companion_paths(database)
    if any(paths_refer_to_same_file(path, owned) for owned in (database, *companions)):
        return True
    resolved = path.resolve()
    return any(
        resolved.is_relative_to(owned.resolve())
        for owned in companions
        if owned.name.endswith(".tmp")
    )


def _replace_with_transient_lock_retries(tmp_path: Path, target: Path) -> None:
    for attempt in range(len(_REPLACE_RETRY_DELAYS_SECONDS) + 1):
        try:
            os.replace(tmp_path, target)
            return
        except PermissionError:
            if attempt >= len(_REPLACE_RETRY_DELAYS_SECONDS):
                raise
            time.sleep(_REPLACE_RETRY_DELAYS_SECONDS[attempt])


@contextmanager
def _atomic_file_descriptor(
    path: str | Path, mode: int | None, *, replace_existing: bool = True
) -> Iterator[int]:
    """Hold the temporary descriptor until safe same-directory publication.

    Args:
        path: Requested final destination.
        mode: Optional completed-file permissions.
        replace_existing: Allow atomic replacement of an existing destination.

    Yields:
        Owned temporary file descriptor.

    Raises:
        ValueError: Replacement policy is not a native bool.
        OSError: Temporary file, final publication or cleanup fails.
    """
    if type(replace_existing) is not bool:
        raise ValueError("replace_existing must be a native boolean")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            yield descriptor
        finally:
            os.close(descriptor)
        if mode is not None:
            os.chmod(tmp_path, mode)
        if replace_existing:
            _replace_with_transient_lock_retries(tmp_path, target)
        else:
            # Same-directory hard-link publication creates the final name
            # atomically without replacing a competing or retained file.
            os.link(tmp_path, target)
            try:
                tmp_path.unlink()
            except OSError as error:
                error.add_note(
                    "Destination was published before temporary alias cleanup failed."
                )
                raise
    except BaseException as error:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as cleanup_error:
            error.add_note(
                f"Could not remove temporary file {tmp_path}: {cleanup_error}"
            )
        raise


def write_json_atomic(
    path: str | Path,
    payload: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
    mode: int | None = None,
    allow_nan: bool = True,
    replace_existing: bool = True,
) -> None:
    """Write JSON through a same-directory temporary file, then replace.

    Args:
        path: Destination of the serialized document.
        payload: JSON-compatible content.
        indent: Indentation width, or None for a compact document.
        sort_keys: Write object keys in sorted order.
        mode: Optional permissions for the completed file.
        allow_nan: Permit Python's nonstandard NaN and infinity encodings.
        replace_existing: Replace an existing file; false atomically publishes only
            to an unused name and requires filesystem hard-link support.

    Raises:
        OSError: The temporary write or publication fails.
        TypeError: The payload contains an unsupported JSON value.
        ValueError: Replacement policy is not a native bool, or the payload is
            circular or contains a nonfinite number in strict mode.
    """

    with _atomic_file_descriptor(
        path, mode, replace_existing=replace_existing
    ) as descriptor:
        with os.fdopen(
            descriptor, "w", encoding="utf-8", newline="\n", closefd=False
        ) as handle:
            json.dump(
                payload, handle, indent=indent, sort_keys=sort_keys, allow_nan=allow_nan
            )
            handle.write("\n")
            if not replace_existing:
                handle.flush()
                os.fsync(handle.fileno())


def write_bytes_atomic(
    path: str | Path,
    payload: bytes,
    *,
    mode: int | None = None,
    replace_existing: bool = True,
) -> None:
    """Write and flush bytes before atomically replacing the destination.

    Args:
        path: Destination of the byte payload.
        payload: Bytes to write to a same-directory temporary file.
        mode: Optional permissions for the completed file.
        replace_existing: Replace an existing file; false atomically publishes only
            to an unused name and requires filesystem hard-link support.

    Raises:
        OSError: The temporary write, sync or replacement fails.
        TypeError: The payload is not bytes.
        ValueError: Replacement policy is not a native bool.
    """
    if not isinstance(payload, bytes):
        raise TypeError("atomic byte payload must be bytes")
    with _atomic_file_descriptor(
        path, mode, replace_existing=replace_existing
    ) as descriptor:
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
