"""Shared exact byte-stream identities for retained numerical arrays."""

from __future__ import annotations

import hashlib
import sys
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
    def update(self, value: bytes | memoryview) -> None:
        """Append bytes to the caller's digest state.

        Args:
            value: Exact bytes or byte-oriented memory view to append.
        """
        ...


def _admitted_stream_array(values: np.ndarray) -> np.ndarray:
    """Admit actual numerical arrays for exact byte streaming.

    Args:
        values: Nonscalar numerical array with no masked elements.

    Returns:
        Plain ndarray view with original dtype, shape and bit patterns.

    Raises:
        ValueError: The array does not meet the stream contract.
    """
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
    """Append the original array header and bounded C-order payload.

    Args:
        digest: Digest writer receiving the ordered bytes.
        array: Previously admitted numerical ndarray.
        chunk_bytes: Positive nominal maximum temporary payload size.
    """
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


def _write_canonical_little_endian_array(
    digest: _DigestWriter,
    values: np.ndarray,
    *,
    label: str,
    dtype: str,
    normalize_nan: bool = False,
) -> None:
    """Append the retained named little-endian array stream in bounded chunks.

    Args:
        digest: Digest writer receiving the unchanged named shape and data bytes.
        values: Numerical array in its original order and storage dtype.
        label: ASCII field name from the caller's frozen stream schema.
        dtype: Canonical little-endian int64, float64 or float32 dtype string.
        normalize_nan: Replace floating NaN bit patterns with canonical NaN.
    """
    array = np.atleast_1d(np.asarray(values))
    target = np.dtype(dtype)
    digest.update(label.encode("ascii") + b"\x00")
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    _write_little_endian_values(digest, array, target, normalize_nan=normalize_nan)


def _write_little_endian_values(
    digest: _DigestWriter, array: np.ndarray, target: np.dtype, *, normalize_nan: bool
) -> None:
    """Append canonical little-endian numerical payload bytes in bounded chunks.

    Args:
        digest: Digest writer receiving the unchanged C-order payload bytes.
        array: Admitted numerical array retaining its original shape and dtype.
        target: Canonical little-endian storage dtype.
        normalize_nan: Replace floating NaN bit patterns with canonical NaN.
    """
    if not array.size:
        return
    chunk_elements = max(1, 1_048_576 // target.itemsize)
    if array.dtype == target and array.flags.c_contiguous:
        flat = array.reshape(-1)
        chunks = (
            flat[offset : offset + chunk_elements]
            for offset in range(0, flat.size, chunk_elements)
        )
    else:
        chunks = np.nditer(
            array,
            flags=["buffered", "external_loop", "zerosize_ok"],
            order="C",
            op_dtypes=[target],
            casting="unsafe",
            buffersize=chunk_elements,
        )
    for values_chunk in chunks:
        canonical = np.ascontiguousarray(values_chunk, dtype=target)
        if normalize_nan and target.kind == "f":
            missing = np.isnan(canonical)
            if missing.any():
                canonical = canonical.copy()
                canonical[missing] = np.nan
        digest.update(memoryview(canonical).cast("B"))


def _write_sized_little_endian_array(
    digest: _DigestWriter, value: np.ndarray, *, normalize_nan: bool = True
) -> None:
    """Append the frozen dtype-and-size header and canonical numerical payload.

    Args:
        digest: Digest writer receiving the original little-endian stream.
        value: Actual numerical array in its original dtype and C-order layout.
        normalize_nan: Normalize floating NaN bit patterns, as registered by the caller.
    """
    array = np.atleast_1d(np.asarray(value))
    target = array.dtype.newbyteorder("<")
    digest.update(target.str.encode("ascii"))
    digest.update(int(array.size).to_bytes(8, "little", signed=False))
    _write_little_endian_values(digest, array, target, normalize_nan=normalize_nan)


def _array_collection_sha256(*arrays: np.ndarray, names: Sequence[str]) -> str:
    """Preserve the original ordered NUL-terminated names and array headers.

    Args:
        *arrays: Ordered actual numerical arrays to hash without narrowing.
        names: Ordered native ASCII names from the retained identity schema.

    Returns:
        Lowercase SHA-256 digest of exact names, headers and array payloads.

    Raises:
        ValueError: A name or numerical array is invalid.
    """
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


def _nonnegative_integer_vector(
    value: np.ndarray, label: str, *, maximum: int = np.iinfo(np.int64).max
) -> np.ndarray:
    """Admit actual nonnegative native integer values without lossy conversion.

    Args:
        value: Unmasked one-dimensional integer array, possibly empty.
        label: Caller-supplied validation error message.
        maximum: Inclusive upper bound for the native integer values.

    Returns:
        Plain ndarray with exactly the original integer dtype and values.

    Raises:
        ValueError: Rank, dtype, mask or signed-int64 storage bound is invalid.
    """
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != 1
        or value.dtype.kind not in "iu"
        or np.ma.is_masked(value)
        or np.any(value < 0)
        or np.any(value > maximum)
    ):
        raise ValueError(label)
    return np.asarray(value)


def _millisecond_vector(value: np.ndarray, label: str) -> np.ndarray:
    """Admit actual nonnegative native integer millisecond values.

    Args:
        value: Unmasked one-dimensional integer array, possibly empty.
        label: Caller-supplied validation error message.

    Returns:
        Int64 millisecond values with no lossy conversion.

    Raises:
        ValueError: Rank, dtype, mask or signed-int64 storage bound is invalid.
    """
    return np.asarray(_nonnegative_integer_vector(value, label), dtype=np.int64)


def _ordered_millisecond_clock(value: np.ndarray, label: str) -> np.ndarray:
    """Admit an exact nonempty strictly increasing clock.

    Args:
        value: Actual integer millisecond vector.
        label: Caller domain label for the decision-clock error.

    Returns:
        Ordered int64 millisecond clock.

    Raises:
        ValueError: The clock is empty, invalid or not strictly increasing.
    """
    message = f"{label} decision clock is invalid"
    clock = _millisecond_vector(value, message)
    if clock.size == 0 or np.any(clock[1:] <= clock[:-1]):
        raise ValueError(message)
    return clock


def _wide_integer_mask(value: np.ndarray) -> np.ndarray:
    """Locate integers outside the universally exact float64 range.

    Args:
        value: Actual native integer array.

    Returns:
        Boolean array identifying values beyond the signed or unsigned 2**53
        boundary.
    """
    wide = value > 2**53
    if value.dtype.kind == "i":
        wide |= value < -(2**53)
    return wide


def _finite_native_float64_number(value: object) -> bool:
    """Identify native finite scalars representable within float64 bounds.

    Args:
        value: Supplied scalar without coercion.

    Returns:
        Whether the value is a native Python integer or float within finite
        binary64 bounds, excluding booleans and external numeric scalars.
    """
    return (
        type(value) in (int, float)
        and -sys.float_info.max <= value <= sys.float_info.max
    )


def _exact_float64_vector(value: np.ndarray, label: str) -> np.ndarray:
    """Admit an exact finite native real vector as float64.

    Args:
        value: Actual unmasked one-dimensional real numerical array.
        label: Caller-supplied validation error message.

    Returns:
        Float64 vector retaining every supplied numeric value exactly.

    Raises:
        ValueError: The vector is invalid, nonfinite or cannot be represented
            exactly.
    """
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


def _exact_float64_population(
    value: Sequence[float] | np.ndarray, label: str
) -> np.ndarray:
    """Admit a native numeric array or exact native real scalar sequence.

    Args:
        value: One-dimensional native numerical array or real scalar sequence.
        label: Caller-supplied validation error message.

    Returns:
        Float64 vector without nonfinite or lossy numeric conversion.

    Raises:
        ValueError: The population is coercive, nonfinite or inexact.
    """
    if isinstance(value, np.ndarray):
        return _exact_float64_vector(value, label)
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
        or any(
            not _finite_native_float64_number(item) or float(item) != item
            for item in value
        )
    ):
        raise ValueError(label)
    return np.asarray(value, dtype=np.float64)


def _native_nonnegative_integer_population(
    values: Sequence[int] | np.ndarray,
    label: str,
    *,
    maximum: int = np.iinfo(np.int64).max,
) -> np.ndarray:
    """Admit a native nonnegative integer array or sequence without narrowing.

    Args:
        values: One-dimensional native integer array or integer scalar sequence.
        label: Caller-supplied validation error message.
        maximum: Inclusive upper bound for admitted native values.

    Returns:
        Exact native vector, preserving an existing array dtype; sequences use int64.

    Raises:
        ValueError: The population is coercive or outside the native storage range.
    """
    if isinstance(values, np.ndarray):
        return _nonnegative_integer_vector(values, label, maximum=maximum)
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes, bytearray))
        or any(type(item) is not int or not 0 <= item <= maximum for item in values)
    ):
        raise ValueError(label)
    return np.asarray(values, dtype=np.int64)


def _symbol_major_millisecond_grid(
    clocks: np.ndarray,
    symbols: np.ndarray,
    *,
    rows: int,
    symbol_count: int,
    label: str,
) -> np.ndarray:
    """Admit complete symbol-major clock and symbol evidence.

    Args:
        clocks: Actual integer millisecond vector with one block per symbol.
        symbols: Aligned native integer symbol identifiers.
        rows: Expected total number of symbol rows.
        symbol_count: Positive registered symbol count.
        label: Caller domain label for source-grid errors.

    Returns:
        Shared strictly increasing int64 clock for all symbol blocks.

    Raises:
        ValueError: The row count, clock or registered symbol blocks are
            invalid.
    """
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
    """Admit a complete chronological symbol grid at its exact integer cadence.

    Args:
        clocks: Actual integer millisecond vector grouped by decision time.
        symbols: Aligned native integer symbol identifiers.
        rows: Expected total number of symbol rows.
        symbol_count: Positive registered symbol count.
        step_ms: Required integer millisecond interval between decision times.
        label: Caller-supplied validation error message.

    Returns:
        Ordered int64 decision times shared by each complete symbol group.

    Raises:
        ValueError: The actual row, symbol or exact cadence evidence is invalid.
    """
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
    """Admit a nonempty selected-row mask without truth-value coercion.

    Args:
        mask: Actual unmasked one-dimensional boolean array.
        rows: Expected number of aligned rows.
        label: Caller-supplied validation error message.

    Returns:
        Plain boolean ndarray retaining the selected rows.

    Raises:
        ValueError: The mask is invalid, misaligned or selects no rows.
    """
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
    """Admit an actual unmasked real numerical array at the required rank.

    Args:
        value: Supplied numerical ndarray.
        ndim: Required number of array dimensions.
        label: Caller-supplied validation error message.

    Returns:
        Plain ndarray preserving original real numeric dtype and values.

    Raises:
        ValueError: The array, rank, dtype or mask is invalid.
    """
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
    """Check admitted numerical values with bounded boolean temporaries.

    Args:
        value: Previously admitted numerical ndarray.
        label: Caller-supplied validation error message.

    Raises:
        ValueError: A numerical value is nonfinite.
    """
    for chunk in np.nditer(
        value, flags=["external_loop", "buffered", "zerosize_ok"], buffersize=65_536
    ):
        if not np.isfinite(chunk).all():
            raise ValueError(label)


def _stable_average_ranks(values: np.ndarray, *, one_based: bool = False) -> np.ndarray:
    """Return exact stable average ranks for tied values in a native vector.

    Args:
        values: One-dimensional numerical array in the caller's retained
            comparison dtype. Equal values, including signed zeros, share
            their average rank; unequal values retain distinct ranks.
        one_based: Select the existing one-based convention rather than
            zero-based positions.

    Returns:
        Float64 ranks in original input order.
    """
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    if not values.size:
        return ranks
    boundaries = sorted_values[1:] != sorted_values[:-1]
    offset = int(one_based)
    if np.all(boundaries):
        ranks[order] = np.arange(offset, values.size + offset, dtype=np.float64)
        return ranks
    starts = np.concatenate(([0], np.flatnonzero(boundaries) + 1))
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = values.size
    group_ranks = (starts + ends - 1) / 2.0
    if one_based:
        group_ranks += 1.0
    ranks[order] = np.repeat(group_ranks, ends - starts)
    return ranks
