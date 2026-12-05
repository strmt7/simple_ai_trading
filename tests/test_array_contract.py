"""Preserve retained numerical array identities across bounded streaming."""

import hashlib

import numpy as np
import pytest


def _native_reference(values, label, separator):
    digest = hashlib.sha256(label.encode("ascii") + separator)
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


@pytest.mark.parametrize("separator", [b"", b"\0"])
@pytest.mark.parametrize("chunk_bytes", [1, 31, 65_536])
def test_stream_digest_preserves_exact_layout_and_bit_patterns(separator, chunk_bytes):
    from simple_ai_trading import array_contract

    base = np.arange(120, dtype=np.float64).reshape(5, 4, 6)
    values = (
        base,
        base.transpose(1, 0, 2),
        base[::-1, :, ::2],
        np.asfortranarray(base),
        base.astype(">f8"),
        base.astype(">f8").transpose(1, 0, 2),
        np.array([-0.0, 0.0, np.inf, np.nan], dtype=np.float32),
        np.arange(12, dtype=np.int16)[::-1],
        np.array([True, False]),
        np.empty((0, 3), dtype=np.float32),
    )
    for item in values:
        assert array_contract.stream_array_sha256(
            item, label="retained", label_separator=separator, chunk_bytes=chunk_bytes
        ) == _native_reference(item, "retained", separator)


def test_stream_digest_rejects_unqualified_array_and_schema():
    from simple_ai_trading import array_contract

    values = np.arange(3)
    for bad in (
        values.tolist(),
        np.array(1),
        np.array([object()]),
        np.ma.array(values, mask=[False, True, False]),
    ):
        with pytest.raises(ValueError, match="stream identity"):
            array_contract.stream_array_sha256(bad, label="retained")
    for kwargs in (
        {"label": "é"},
        {"label_separator": b"other"},
        {"chunk_bytes": 0},
        {"chunk_bytes": True},
        {"chunk_bytes": 9 * 1024 * 1024},
    ):
        with pytest.raises(ValueError, match="stream identity"):
            array_contract.stream_array_sha256(
                values, **({"label": "retained"} | kwargs)
            )


def test_payoff_modules_share_the_unseparated_stream_digest():
    from simple_ai_trading import array_contract
    from simple_ai_trading import barrier_payoff_data, stop_time_payoff_data

    assert (
        barrier_payoff_data._stream_array_sha256 is array_contract.stream_array_sha256
    )
    assert (
        stop_time_payoff_data._stream_array_sha256 is array_contract.stream_array_sha256
    )


def test_ordered_millisecond_clock_rejects_empty_duplicate_and_reversed() -> None:
    from simple_ai_trading.array_contract import _ordered_millisecond_clock

    for invalid in (
        np.array([], dtype=np.int64),
        np.array([1, 1], dtype=np.int64),
        np.array([2, 1], dtype=np.int64),
    ):
        with pytest.raises(ValueError, match="decision clock"):
            _ordered_millisecond_clock(invalid, "source")
    expected = np.array([2**63 - 2, 2**63 - 1], dtype=np.int64)
    np.testing.assert_array_equal(
        _ordered_millisecond_clock(expected.astype(np.uint64), "source"),
        expected,
    )


def test_multiple_array_identity_preserves_frozen_headers_and_order() -> None:
    from simple_ai_trading.array_contract import _array_collection_sha256
    from simple_ai_trading.stateful_turnover_model import _array_identity

    arrays = (
        np.arange(24, dtype=np.float64).reshape(4, 6).T,
        np.arange(8, dtype=">i2")[::-1],
        np.array([True, False]),
        np.empty((0, 3), dtype=np.float32),
    )
    names = ("feature_a", "feature_b")
    expected = hashlib.sha256()
    for name in names:
        expected.update(name.encode("ascii") + b"\0")
    for values in arrays:
        expected.update(str(values.dtype).encode("ascii"))
        expected.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        expected.update(values.tobytes(order="C"))
    assert _array_collection_sha256(*arrays, names=names) == expected.hexdigest()
    assert _array_identity is _array_collection_sha256
    for bad in ("single", {1, 2}, [1], ["é"]):
        with pytest.raises(ValueError, match="collection names"):
            _array_collection_sha256(*arrays, names=bad)
