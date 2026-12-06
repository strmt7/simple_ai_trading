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


def test_time_major_millisecond_grid_requires_exact_order_and_symbols():
    from simple_ai_trading.array_contract import _time_major_millisecond_grid

    clocks = np.array([100, 100, 105, 105, 110, 110], dtype=np.uint64)
    symbols = np.array([0, 1] * 3, dtype=np.int8)
    kwargs = dict(rows=6, symbol_count=2, step_ms=5, label="invalid grid")
    result = _time_major_millisecond_grid(clocks, symbols, **kwargs)
    np.testing.assert_array_equal(result, [100, 105, 110])
    assert result.dtype == np.int64
    for clock, symbol, changes in (
        (clocks, symbols, {"rows": 0}),
        (clocks, symbols, {"rows": 5}),
        (clocks[:-1], symbols, {}),
        (clocks, symbols[:-1], {}),
        (clocks.astype(float), symbols, {}),
        (clocks, np.ma.array(symbols, mask=True), {}),
        (np.array([100, 101, 105, 105, 110, 110]), symbols, {}),
        (clocks, symbols[::-1], {}),
        (clocks + np.array([0, 0, 1, 1, 1, 1], dtype=np.uint64), symbols, {}),
    ):
        with pytest.raises(ValueError, match="invalid grid"):
            _time_major_millisecond_grid(clock, symbol, **{**kwargs, **changes})


def test_boolean_row_mask_admits_only_actual_nonempty_aligned_roles():
    from simple_ai_trading.array_contract import _boolean_row_mask

    mask = np.array([True, False, True])
    np.testing.assert_array_equal(_boolean_row_mask(mask, 3, "invalid role"), mask)
    for invalid in (
        mask.tolist(),
        mask.astype(int),
        mask[:-1],
        np.zeros_like(mask),
        np.ma.array(mask, mask=True),
    ):
        with pytest.raises(ValueError, match="invalid role"):
            _boolean_row_mask(invalid, 3, "invalid role")


def test_exact_float64_cast_preserves_chunked_native_extremes():
    from simple_ai_trading.array_contract import _exact_float64_vector

    signed = np.resize(
        np.array([-(2**63), -(2**60), 0, 2**53, 2**60, 2**63 - 1024], dtype=np.int64),
        150_000,
    )
    unsigned = np.resize(
        np.array([0, 2**53, 2**60, 2**64 - 2048], dtype=np.uint64),
        150_000,
    )
    for values in (
        signed,
        signed[::-1],
        signed.astype(">i8")[::2],
        unsigned,
        unsigned[::-1],
        unsigned.astype(">u8")[::2],
    ):
        observed = _exact_float64_vector(values, "invalid cast")
        assert observed.dtype == np.float64
        np.testing.assert_array_equal(observed, values.astype(np.float64))
    for values, invalid in (
        (signed, 2**60 + 1),
        (signed, 2**63 - 1),
        (signed, -(2**63) + 1),
        (unsigned, 2**64 - 1),
    ):
        changed = values.copy()
        changed[65_536] = invalid
        with pytest.raises(ValueError, match="invalid cast"):
            _exact_float64_vector(changed, "invalid cast")
    np.testing.assert_array_equal(
        _exact_float64_vector(np.array([], dtype=np.int64), "invalid cast"),
        np.array([], dtype=np.float64),
    )
    if np.dtype(np.longdouble).itemsize > np.dtype(np.float64).itemsize:
        extended = np.resize(np.array([1, 2, 3], dtype=np.longdouble), 150_000)
        np.testing.assert_array_equal(
            _exact_float64_vector(extended, "invalid cast"), extended.astype(np.float64)
        )
        extended[65_536] = np.nextafter(np.longdouble(1), np.longdouble(2))
        with pytest.raises(ValueError, match="invalid cast"):
            _exact_float64_vector(extended, "invalid cast")


@pytest.mark.parametrize(
    "module", ("array_contract", "_payoff_spec_contract", "json_contract")
)
def test_shared_boundary_contract_documents_private_and_public_arguments(module):
    import ast
    from importlib.util import find_spec
    from pathlib import Path
    import re

    spec = find_spec(f"simple_ai_trading.{module}")
    assert spec and spec.origin
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    assert functions
    for function in functions:
        doc = ast.get_docstring(function)
        assert doc, function.name
        args = [
            arg.arg
            for arg in (
                *function.args.posonlyargs,
                *function.args.args,
                *function.args.kwonlyargs,
            )
            if arg.arg not in ("self", "cls")
        ]
        if function.args.vararg:
            args.append(function.args.vararg.arg)
        if function.args.kwarg:
            args.append(function.args.kwarg.arg)
        if args:
            assert "Args:" in doc.splitlines(), function.name
            for arg in args:
                assert re.search(rf"^\s+\*{{0,2}}{re.escape(arg)}:", doc, re.M), (
                    function.name,
                    arg,
                )
        if function.returns is not None and not (
            isinstance(function.returns, ast.Constant)
            and function.returns.value is None
        ):
            assert "Returns:" in doc.splitlines(), function.name


@pytest.mark.parametrize("normalize_nan", [False, True])
def test_canonical_little_endian_stream_matches_retained_header_and_bytes(
    normalize_nan,
):
    from simple_ai_trading.array_contract import _write_canonical_little_endian_array

    unusual_nan = np.array([0x7FF8000000000042], dtype=np.uint64).view(np.float64)[0]
    base = np.arange(400_010, dtype=np.float64).reshape(5, -1)
    base[1, 2] = unusual_nan
    values = (
        (base, "<f8"),
        (base.T[::-1, ::2], "<f4"),
        (base.astype(">f8"), "<f8"),
        (base[:, ::2], "<f8"),
        (np.arange(25, dtype=">i8")[::-1], "<i8"),
        (np.empty((0, 3), dtype=np.float32), "<f4"),
        (np.array([-0.0, 0.0, unusual_nan]), "<f8"),
    )
    for array, dtype in values:
        expected = np.ascontiguousarray(np.asarray(array, dtype=dtype))
        if normalize_nan and expected.dtype.kind == "f" and np.isnan(expected).any():
            expected = expected.copy()
            expected[np.isnan(expected)] = np.nan
        reference = hashlib.sha256(b"field\x00")
        reference.update(np.asarray(expected.shape, dtype="<i8").tobytes())
        reference.update(expected.tobytes(order="C"))
        digest = hashlib.sha256()
        _write_canonical_little_endian_array(
            digest, array, label="field", dtype=dtype, normalize_nan=normalize_nan
        )
        assert digest.hexdigest() == reference.hexdigest()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, True),
        (-1, True),
        (1.5, True),
        (True, False),
        (np.float64(1.0), False),
        (np.int64(1), False),
        (float("nan"), False),
        (float("inf"), False),
        (10**400, False),
        (float(np.finfo(np.float64).max), True),
        ("1", False),
    ],
)
def test_native_float64_scalar_admission_is_exact(value, expected):
    from simple_ai_trading.array_contract import _finite_native_float64_number

    assert _finite_native_float64_number(value) is expected


def test_shared_native_float64_scalar_contract_has_one_implementation():
    import ast
    from importlib.util import find_spec
    from pathlib import Path
    from simple_ai_trading.array_contract import _finite_native_float64_number
    from simple_ai_trading._payoff_spec_contract import _finite_native_number

    assert _finite_native_number is _finite_native_float64_number
    for module in (
        "_payoff_spec_contract",
        "impact_absorption_event_pretraining",
        "impact_absorption_event_training",
        "paired_action_lightgbm",
        "cross_asset_cost_model",
        "tape_depth_model",
    ):
        spec = find_spec(f"simple_ai_trading.{module}")
        assert spec is not None and spec.origin is not None
        tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
        assert any(
            isinstance(node, ast.ImportFrom)
            and node.module == "array_contract"
            and any(
                alias.name == "_finite_native_float64_number" for alias in node.names
            )
            for node in tree.body
        ), module
        assert not any(
            isinstance(node, ast.Attribute) and node.attr == "float_info"
            for node in ast.walk(tree)
        ), module


@pytest.mark.parametrize("one_based", [False, True])
@pytest.mark.parametrize(
    "values",
    [
        np.asarray([], dtype=np.float64),
        np.asarray([8], dtype=np.int64),
        np.asarray([3, 2, 0, -1, 8], dtype=np.float64),
        np.asarray([0.0, -0.0, 1.0, -1.0, 1.0, -1.0]),
        np.asarray([np.nan, np.inf, np.nan, -np.inf, 0.0, np.inf]),
        np.asarray([2**60, 2**60 + 1, 2**60 - 1], dtype=np.int64),
        np.asarray([9, 1, 3, 1, 9, 3, 5, 3])[::2],
        np.ones(50, dtype=np.float32),
    ],
)
def test_shared_average_ranks_preserve_exact_reference(values, one_based):
    from simple_ai_trading.array_contract import _stable_average_ranks

    order = np.argsort(values, kind="stable")
    expected = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        expected[order[start:end]] = 0.5 * (start + end - 1) + int(one_based)
        start = end
    np.testing.assert_array_equal(
        _stable_average_ranks(values, one_based=one_based), expected
    )


def test_sized_little_endian_stream_matches_frozen_flow_and_dataset_identity():
    from simple_ai_trading.array_contract import _write_sized_little_endian_array
    import ast
    from importlib.util import find_spec
    from pathlib import Path

    unusual_nan = np.array([0x7FF8000000000042], dtype=np.uint64).view(np.float64)[0]
    base = np.arange(400_010, dtype=np.float64).reshape(5, -1)
    base[1, 2] = unusual_nan
    base[4, -1] = -0.0
    values = (
        base,
        base.T[::-1, ::2],
        base.astype(">f8"),
        np.arange(25, dtype=">i8")[::-1],
        np.empty((0, 3), dtype=np.float32),
        np.array([True, False]),
        np.array(3, dtype=np.uint32),
        np.array([-0.0, unusual_nan, 0.0], dtype=np.float32),
    )
    for array in values:
        dtype = array.dtype.newbyteorder("<")
        expected = np.ascontiguousarray(array.astype(dtype, copy=False))
        if dtype.kind == "f" and np.isnan(expected).any():
            expected = expected.copy()
            expected[np.isnan(expected)] = np.nan
        reference = hashlib.sha256(dtype.str.encode("ascii"))
        reference.update(int(expected.size).to_bytes(8, "little", signed=False))
        reference.update(expected.tobytes(order="C"))
        digest = hashlib.sha256()
        _write_sized_little_endian_array(digest, array)
        assert digest.hexdigest() == reference.hexdigest()
    for module in ("price_discovery_dataset", "spot_perpetual_flow"):
        spec = find_spec(f"simple_ai_trading.{module}")
        assert spec is not None and spec.origin is not None
        tree = ast.parse(Path(spec.origin).read_bytes())
        assert any(
            isinstance(node, ast.ImportFrom)
            and node.module == "array_contract"
            and any(
                alias.name == "_write_sized_little_endian_array"
                and alias.asname == "_array_digest"
                for alias in node.names
            )
            for node in tree.body
        ), module


def test_native_resampling_populations_preserve_lossless_scalar_sequences_and_arrays():
    from simple_ai_trading.array_contract import (
        _exact_float64_population,
        _native_nonnegative_integer_population,
    )
    from importlib.util import find_spec
    from pathlib import Path
    import ast

    np.testing.assert_array_equal(
        _exact_float64_population([1, 2.5], "invalid"), np.array([1.0, 2.5])
    )
    native = np.array([0, 1, 2], dtype=np.uint16)
    assert (
        _native_nonnegative_integer_population(native, "invalid", maximum=2) is native
    )
    assert (
        _native_nonnegative_integer_population([0, 1, 2], "invalid").dtype == np.int64
    )
    for value in ([True], ["1"], [2**60 + 1], [10**400], [[1]], np.array([True])):
        with pytest.raises(ValueError, match="invalid"):
            _exact_float64_population(value, "invalid")
    for value in ([True], [1.0], [3], [2**63], np.array([-1], dtype=np.int64)):
        with pytest.raises(ValueError, match="invalid"):
            _native_nonnegative_integer_population(value, "invalid", maximum=2)
    spec = find_spec("simple_ai_trading.depth_stress_model")
    assert spec is not None and spec.origin is not None
    tree = ast.parse(Path(spec.origin).read_bytes())
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "array_contract"
        and any(
            alias.name == "_native_nonnegative_integer_population"
            and alias.asname == "_integer_sequence"
            for alias in node.names
        )
        for node in tree.body
    )
