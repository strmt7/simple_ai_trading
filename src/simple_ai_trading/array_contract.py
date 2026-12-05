"""Shared exact byte-stream identities for retained numerical arrays."""

from __future__ import annotations

import hashlib
from typing import Protocol, Sequence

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
        type(label) is not str
        or not label.isascii()
        or type(label_separator) is not bytes
        or label_separator not in (b"", b"\0")
        or type(chunk_bytes) is not int
        or not 0 < chunk_bytes <= _MAX_STREAM_CHUNK_BYTES
    ):
        raise ValueError("Array stream identity inputs are invalid")
    array = _admitted_stream_array(values)
    digest = hashlib.sha256(label.encode("ascii"))
    digest.update(label_separator)
    _write_array_stream(digest, array, chunk_bytes)
    return digest.hexdigest()


class _DigestWriter(Protocol):
    def update(self, value: bytes | memoryview) -> None: ...


def _admitted_stream_array(values: np.ndarray) -> np.ndarray:
    if (
        not isinstance(values, np.ndarray)
        or values.ndim == 0
        or values.dtype.kind not in "biufc"
        or np.ma.is_masked(values)
    ):
        raise ValueError("Array stream identity inputs are invalid")
    return np.asarray(values)


def _write_array_stream(
    digest: _DigestWriter, array: np.ndarray, chunk_bytes: int
) -> None:
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    if array.size == 0:
        return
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


def _array_collection_sha256(*arrays: np.ndarray, names: Sequence[str]) -> str:
    """Preserve the original ordered NUL-terminated names and array headers."""
    if (
        not isinstance(names, Sequence)
        or isinstance(names, (str, bytes))
        or any(type(name) is not str or not name.isascii() for name in names)
    ):
        raise ValueError("Array collection names are invalid")
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("ascii"))
        digest.update(b"\0")
    for values in arrays:
        _write_array_stream(
            digest, _admitted_stream_array(values), _MAX_STREAM_CHUNK_BYTES
        )
    return digest.hexdigest()


def _millisecond_vector(value: np.ndarray, label: str) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != 1
        or value.dtype.kind not in "iu"
        or np.ma.is_masked(value)
        or np.any(value < 0)
        or np.any(value > np.iinfo(np.int64).max)
    ):
        raise ValueError(label)
    return np.asarray(value, dtype=np.int64)


def _ordered_millisecond_clock(value: np.ndarray, label: str) -> np.ndarray:
    message = f"{label} decision clock is invalid"
    clock = _millisecond_vector(value, message)
    if clock.size == 0 or np.any(clock[1:] <= clock[:-1]):
        raise ValueError(message)
    return clock


def _wide_integer_mask(value: np.ndarray) -> np.ndarray:
    wide = value > 2**53
    if value.dtype.kind == "i":
        wide |= value < -(2**53)
    return wide


def _exact_float64_vector(value: np.ndarray, label: str) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != 1
        or value.dtype.kind not in "fiu"
        or np.ma.is_masked(value)
    ):
        raise ValueError(label)
    original = np.asarray(value)
    with np.errstate(over="ignore", invalid="ignore"):
        converted = np.asarray(original, dtype=np.float64)
    _require_finite_values(converted, label)
    extended_float = (
        original.dtype.kind == "f" and original.itemsize > converted.itemsize
    )
    wide_integer = original.dtype.kind in "iu" and original.itemsize > 6
    if extended_float or wide_integer:
        # Compare bounded aligned chunks instead of allocating a full round trip
        # or a vector of every exceptional integer index.
        integer_upper = (
            float(2 ** (original.itemsize * 8 - (original.dtype.kind == "i")))
            if wide_integer
            else None
        )
        for source, stored in np.nditer(
            (original, converted),
            flags=["external_loop", "buffered", "zerosize_ok"],
            order="C",
            buffersize=65_536,
        ):
            # An integer maximum can round to the exclusive upper bound.
            # Reject it before converting back to the integer storage dtype.
            if integer_upper is not None and np.any(stored >= integer_upper):
                raise ValueError(label)
            if not np.array_equal(stored.astype(source.dtype), source):
                raise ValueError(label)
    return converted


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


def _time_major_millisecond_grid(
    clocks: np.ndarray,
    symbols: np.ndarray,
    *,
    rows: int,
    symbol_count: int,
    step_ms: int,
    label: str,
) -> np.ndarray:
    """Admit a complete chronological symbol grid at its exact integer cadence."""
    times = _millisecond_vector(clocks, label)
    symbol_ids = _millisecond_vector(symbols, label)
    if (
        rows <= 0
        or rows % symbol_count
        or times.shape != (rows,)
        or symbol_ids.shape != (rows,)
    ):
        raise ValueError(label)
    time_grid = times.reshape(-1, symbol_count)
    symbol_grid = symbol_ids.reshape(-1, symbol_count)
    if (
        not np.all(time_grid == time_grid[:, :1])
        or not np.all(symbol_grid == np.arange(symbol_count))
        or np.any(np.diff(time_grid[:, 0]) != step_ms)
    ):
        raise ValueError(label)
    return time_grid[:, 0]


def _boolean_row_mask(mask: np.ndarray, rows: int, label: str) -> np.ndarray:
    if (
        not isinstance(mask, np.ndarray)
        or mask.shape != (rows,)
        or mask.dtype.kind != "b"
        or np.ma.is_masked(mask)
        or not np.any(mask)
    ):
        raise ValueError(label)
    return np.asarray(mask)


def _real_numeric_array(value: np.ndarray, ndim: int, label: str) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != ndim
        or value.dtype.kind not in "fiu"
        or np.ma.is_masked(value)
    ):
        raise ValueError(label)
    return np.asarray(value)


def _require_finite_values(value: np.ndarray, label: str) -> None:
    # Use bounded boolean temporaries even for a complete numerical grid.
    for chunk in np.nditer(
        value, flags=["external_loop", "buffered", "zerosize_ok"], buffersize=65_536
    ):
        if not np.isfinite(chunk).all():
            raise ValueError(label)
