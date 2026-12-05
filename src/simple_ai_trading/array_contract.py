"""Shared exact byte-stream identities for retained numerical arrays."""

from __future__ import annotations

import hashlib

import numpy as np


_MAX_STREAM_CHUNK_BYTES = 8 * 1024 * 1024


def stream_array_sha256(
    values: np.ndarray,
    *,
    label: str,
    label_separator: bytes = b"",
    chunk_bytes: int = _MAX_STREAM_CHUNK_BYTES,
) -> str:
    """Hash the frozen array header and C-order numerical bytes in bounded chunks.

    Args:
        values: Actual unmasked nonscalar numerical array, preserving dtype,
            shape, byte order and original element bit patterns.
        label: ASCII domain label for the retained stream.
        label_separator: Empty or NUL separator from the caller's frozen schema.
        chunk_bytes: Positive maximum nominal chunk size, at most eight MiB.
            An individual element is never split by a noncontiguous iterator.

    Returns:
        Lowercase SHA-256 digest of the label, separator, dtype, int64 shape
        and the exact C-order array bytes.

    Raises:
        ValueError: Array, label, separator or chunk size is invalid.
    """
    if (
        not isinstance(values, np.ndarray)
        or values.ndim == 0
        or values.dtype.kind not in "biufc"
        or np.ma.is_masked(values)
        or type(label) is not str
        or not label.isascii()
        or type(label_separator) is not bytes
        or label_separator not in (b"", b"\0")
        or type(chunk_bytes) is not int
        or not 0 < chunk_bytes <= _MAX_STREAM_CHUNK_BYTES
    ):
        raise ValueError("Array stream identity inputs are invalid")
    array = np.asarray(values)
    digest = hashlib.sha256(label.encode("ascii"))
    digest.update(label_separator)
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    if array.size == 0:
        return digest.hexdigest()
    if array.flags.c_contiguous:
        view = memoryview(array).cast("B")
        for offset in range(0, view.nbytes, chunk_bytes):
            digest.update(view[offset : offset + chunk_bytes])
    else:
        for chunk in np.nditer(
            array,
            flags=["buffered", "external_loop", "zerosize_ok"],
            order="C",
            buffersize=max(1, chunk_bytes // array.itemsize),
        ):
            contiguous = np.ascontiguousarray(chunk)
            digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def _ordered_millisecond_clock(value: np.ndarray, label: str) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != 1
        or value.dtype.kind not in "iu"
        or np.ma.is_masked(value)
        or value.size == 0
        or np.any(value < 0)
        or np.any(value > np.iinfo(np.int64).max)
        or np.any(value[1:] <= value[:-1])
    ):
        raise ValueError(f"{label} decision clock is invalid")
    return np.asarray(value, dtype=np.int64)


def _symbol_major_millisecond_grid(
    clocks: np.ndarray,
    symbols: np.ndarray,
    *,
    rows: int,
    symbol_count: int,
    label: str,
) -> np.ndarray:
    if rows == 0 or rows % symbol_count:
        raise ValueError(f"{label} rows do not divide by symbol count")
    timestamps = rows // symbol_count
    if any(
        not isinstance(value, np.ndarray)
        or value.shape != (rows,)
        or value.dtype.kind not in "iu"
        or np.ma.is_masked(value)
        for value in (clocks, symbols)
    ):
        raise ValueError(f"{label} clock or symbol evidence is invalid")
    time_blocks = np.asarray(clocks).reshape(symbol_count, timestamps)
    symbol_blocks = np.asarray(symbols).reshape(symbol_count, timestamps)
    if not np.all(time_blocks == time_blocks[:1]):
        raise ValueError(f"{label} timestamps differ across symbols")
    timestamps_ms = _ordered_millisecond_clock(time_blocks[0], label)
    expected_symbols = np.arange(symbol_count, dtype=np.int64).reshape(-1, 1)
    if not np.array_equal(
        symbol_blocks, np.broadcast_to(expected_symbols, symbol_blocks.shape)
    ):
        raise ValueError(f"{label} symbol blocks are invalid")
    return timestamps_ms
