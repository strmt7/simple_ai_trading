"""Small filesystem persistence helpers."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

_REPLACE_RETRY_DELAYS_SECONDS = (0.025, 0.05, 0.10, 0.20, 0.40, 0.80)


def _replace_with_transient_lock_retries(tmp_path: Path, target: Path) -> None:
    for attempt in range(len(_REPLACE_RETRY_DELAYS_SECONDS) + 1):
        try:
            os.replace(tmp_path, target)
            return
        except PermissionError:
            if attempt >= len(_REPLACE_RETRY_DELAYS_SECONDS):
                raise
            time.sleep(_REPLACE_RETRY_DELAYS_SECONDS[attempt])


def write_json_atomic(
    path: str | Path,
    payload: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
    mode: int | None = None,
    allow_nan: bool = True,
) -> None:
    """Write JSON through a same-directory temporary file, then replace.

    Args:
        path: Destination of the serialized document.
        payload: JSON-compatible content.
        indent: Indentation width, or None for a compact document.
        sort_keys: Write object keys in sorted order.
        mode: Optional permissions for the completed file.
        allow_nan: Permit Python's nonstandard NaN and infinity encodings.

    Raises:
        OSError: The temporary write or publication fails.
        TypeError: The payload contains an unsupported JSON value.
        ValueError: The payload is circular or contains a nonfinite number in strict mode.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(
                payload, handle, indent=indent, sort_keys=sort_keys, allow_nan=allow_nan
            )
            handle.write("\n")
        if mode is not None:
            os.chmod(tmp_path, mode)
        _replace_with_transient_lock_retries(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def write_bytes_atomic(
    path: str | Path,
    payload: bytes,
    *,
    mode: int | None = None,
) -> None:
    """Write bytes through one flushed same-directory temporary file."""

    if not isinstance(payload, bytes):
        raise TypeError("atomic byte payload must be bytes")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        _replace_with_transient_lock_retries(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
