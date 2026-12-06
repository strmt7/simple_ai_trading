from __future__ import annotations

from dataclasses import replace
import hashlib

import numpy as np
import pytest

from simple_ai_trading.depth_stress_screen import (
    DEPTH_STRESS_FEATURE_NAMES,
    DepthStressPanel,
    benjamini_hochberg_q_values,
    build_depth_stress_examples,
    paired_blocked_permutation_test,
    utc_month_label,
)


def _panel(*, with_gap: bool = False) -> DepthStressPanel:
    start = int(np.datetime64("2026-01-02T00:00:00", "ms").astype(np.int64))
    first = start + np.arange(80, dtype=np.int64) * 30_000
    if with_gap:
        second = first[-1] + 180_000 + np.arange(80, dtype=np.int64) * 30_000
        timestamps = np.concatenate((first, second))
    else:
        timestamps = start + np.arange(160, dtype=np.int64) * 30_000
    axis = np.arange(len(timestamps), dtype=np.float64)
    descriptors = np.column_stack((axis, axis**2 / 100.0, np.sin(axis / 10.0)))
    return DepthStressPanel(
        symbol="btcusdt",
        timestamp_ms=timestamps,
        descriptors=descriptors,
        source_fingerprint=hashlib.sha256(b"verified-source").hexdigest(),
    )


def test_panel_and_examples_are_hash_bound_and_read_only() -> None:
    panel = _panel()
    examples = build_depth_stress_examples(panel, horizon_seconds=60)
    features = examples.feature_matrix(np.zeros(len(examples.anchor_time_ms), dtype=np.int8))

    assert panel.symbol == "BTCUSDT"
    assert len(panel.panel_sha256) == 64
    assert len(examples.examples_sha256) == 64
    assert features.shape == (len(examples.anchor_time_ms), len(DEPTH_STRESS_FEATURE_NAMES))
    assert np.all(np.diff(examples.anchor_time_ms) == 60_000)
    assert np.all(examples.post_index > examples.pre_index)
    assert examples.base_features.flags.writeable is False
    with pytest.raises(ValueError):
        examples.base_features[0, 0] = 0.0
    with pytest.raises(ValueError, match="digest"):
        replace(examples, examples_sha256="0" * 64)


def test_examples_do_not_cross_detected_data_gap() -> None:
    panel = _panel(with_gap=True)
    examples = build_depth_stress_examples(panel, horizon_seconds=300)
    timestamps = panel.timestamp_ms

    assert np.all(timestamps[examples.post_index] - timestamps[examples.pre_index] <= 390_000)
    gap_start = np.flatnonzero(np.diff(timestamps) > 90_000)[0]
    assert not np.any(
        (examples.pre_index <= gap_start) & (examples.post_index > gap_start)
    )


def test_example_features_use_only_causal_snapshots() -> None:
    panel = _panel()
    examples = build_depth_stress_examples(panel, horizon_seconds=60)
    row = 0
    pre = int(examples.pre_index[row])
    expected_immediate_change = panel.descriptors[pre] - panel.descriptors[pre - 1]

    assert np.allclose(examples.base_features[row, :3], panel.descriptors[pre])
    assert np.allclose(examples.base_features[row, 3:6], expected_immediate_change)
    assert examples.anchor_time_ms[row] <= panel.timestamp_ms[examples.post_index[row]]


def test_paired_blocked_test_detects_consistent_loss_improvement() -> None:
    blocks = np.repeat(np.arange(24), 5)
    baseline = np.full(len(blocks), 0.60)
    challenger = baseline - 0.10
    result = paired_blocked_permutation_test(
        baseline,
        challenger,
        blocks,
        draws=2_000,
        seed=7,
    )

    assert result.rows == 120
    assert result.blocks == 24
    assert result.relative_improvement == pytest.approx(1.0 / 6.0)
    assert result.one_sided_p_value < 0.01


def test_paired_blocked_test_does_not_reward_worse_challenger() -> None:
    blocks = np.repeat(np.arange(20), 3)
    baseline = np.full(len(blocks), 0.50)
    challenger = baseline + 0.05
    result = paired_blocked_permutation_test(
        baseline,
        challenger,
        blocks,
        draws=1_000,
        seed=9,
    )

    assert result.relative_improvement < 0.0
    assert result.one_sided_p_value > 0.90


def test_benjamini_hochberg_correction_and_month_labels() -> None:
    q_values = benjamini_hochberg_q_values([0.01, 0.04, 0.03, 0.20])

    assert q_values == pytest.approx([0.04, 0.0533333333333, 0.0533333333333, 0.20])
    january_2026 = int(np.datetime64("2026-01", "M").astype(np.int64))
    assert utc_month_label(january_2026) == "2026-01"


@pytest.mark.parametrize(
    "change",
    [
        {"draws": 100.0},
        {"draws": True},
        {"seed": -1},
        {"seed": 1.0},
        {"block_ids": np.repeat(np.arange(10), 3).astype(np.float64)},
        {"block_ids": np.repeat(np.arange(-1, 9), 3)},
        {"block_ids": [True] * 30},
        {"block_ids": [2**63] * 30},
        {"baseline_loss": ["0.5"] * 30},
        {"baseline_loss": [True] * 30},
        {"baseline_loss": [2**60 + 1] * 30},
        {"challenger_loss": np.ma.array(np.ones(30), mask=[True] + [False] * 29)},
    ],
)
def test_paired_resampling_requires_native_loss_and_block_populations(change):
    options = dict(
        baseline_loss=np.full(30, 0.5),
        challenger_loss=np.full(30, 0.4),
        block_ids=np.repeat(np.arange(10), 3),
        draws=100,
        seed=1,
    )
    with pytest.raises(ValueError, match="loss evidence"):
        paired_blocked_permutation_test(**(options | change))


def test_paired_resampling_retains_exact_native_sequence_identity():
    blocks = np.repeat(np.arange(10), 3)
    baseline = np.full(30, 0.5)
    challenger = np.full(30, 0.4)
    expected = paired_blocked_permutation_test(
        baseline, challenger, blocks, draws=100, seed=1
    )
    actual = paired_blocked_permutation_test(
        baseline.tolist(), challenger.tolist(), blocks.tolist(), draws=100, seed=1
    )
    assert actual == expected
    np.testing.assert_array_equal(
        benjamini_hochberg_q_values([0.1, 0.2, 1]),
        benjamini_hochberg_q_values(np.array([0.1, 0.2, 1.0])),
    )


@pytest.mark.parametrize(
    "values",
    [
        ["0.1", 0.2],
        [True, False],
        [2**60 + 1],
        np.array([True, False]),
        np.ma.array([0.1, 0.2], mask=[True, False]),
        [],
        [1.1],
    ],
)
def test_bh_requires_native_exact_probability_population(values):
    with pytest.raises(ValueError, match="p-values"):
        benjamini_hochberg_q_values(values)


def test_paired_resampling_rejects_nonfinite_means_and_relative_arithmetic():
    blocks = np.repeat(np.arange(10), 3)
    with pytest.raises(ValueError, match="means are non-finite"):
        paired_blocked_permutation_test(
            np.full(30, 1e308), np.ones(30), blocks, draws=100
        )
    with pytest.raises(ValueError, match="relative improvement is non-finite"):
        paired_blocked_permutation_test(
            np.full(30, 1e-308), np.full(30, 1e306), blocks, draws=100
        )
    with pytest.raises(ValueError, match="baseline mean loss"):
        paired_blocked_permutation_test(np.zeros(30), np.ones(30), blocks, draws=100)


def test_paired_resampling_rejects_nonfinite_permuted_values():
    blocks = np.repeat(np.arange(10), 3)
    baseline = np.zeros(30)
    challenger = np.zeros(30)
    baseline[0] = 1.7e308
    challenger[3] = 1.7e308
    with pytest.raises(ValueError, match="permutation values are non-finite"):
        paired_blocked_permutation_test(baseline, challenger, blocks, draws=100, seed=1)


def test_paired_resampling_rejects_invalid_derived_block_evidence(monkeypatch):
    blocks = np.repeat(np.arange(10), 3)
    baseline = np.full(30, 0.5)
    challenger = np.full(30, 0.4)
    original = np.bincount
    monkeypatch.setattr(np, "bincount", lambda *a, **k: np.full(10, np.inf))
    with pytest.raises(ValueError, match="loss sums are non-finite"):
        paired_blocked_permutation_test(baseline, challenger, blocks, draws=100)
    monkeypatch.setattr(np, "bincount", original)
    monkeypatch.setattr(np, "sum", lambda *a, **k: np.inf)
    with pytest.raises(ValueError, match="observed loss difference is non-finite"):
        paired_blocked_permutation_test(baseline, challenger, blocks, draws=100)


@pytest.mark.parametrize(
    "field, mutate",
    [
        ("symbol", lambda x: True),
        ("timestamp_ms", lambda x: x.astype(np.float64)),
        ("timestamp_ms", lambda x: np.ma.array(x, mask=np.arange(x.size) == 0)),
        ("timestamp_ms", lambda x: np.full(x.size, 253402300800000, dtype=np.int64)),
        ("descriptors", lambda x: x.astype(str)),
        ("descriptors", lambda x: np.full(x.shape, 2**60 + 1, dtype=np.int64)),
        ("descriptors", lambda x: np.ma.array(x, mask=np.ones(x.shape, dtype=bool))),
        ("source_fingerprint", lambda x: x.upper()),
        ("source_fingerprint", lambda x: True),
    ],
)
def test_depth_stress_panel_requires_native_clocks_descriptors_and_digest(
    field, mutate
):
    panel = _panel()
    with pytest.raises(ValueError, match="panel contract"):
        replace(panel, **{field: mutate(getattr(panel, field))})


@pytest.mark.parametrize(
    "change",
    [
        {"horizon_seconds": 60.0},
        {"horizon_seconds": "60"},
        {"maximum_snapshot_age_seconds": True},
        {"maximum_gap_seconds": 90.0},
    ],
)
def test_depth_stress_examples_reject_coercive_native_timing(change):
    options = {"horizon_seconds": 60}
    with pytest.raises(ValueError, match="timing contract"):
        build_depth_stress_examples(_panel(), **(options | change))


def test_depth_stress_examples_require_registered_panel():
    with pytest.raises(ValueError, match="registered panel"):
        build_depth_stress_examples(None, horizon_seconds=60)


@pytest.mark.parametrize(
    "field, mutate",
    [
        ("horizon_seconds", lambda x: float(x)),
        ("symbol", lambda x: x.lower()),
        ("anchor_time_ms", lambda x: x.astype(float)),
        ("anchor_time_ms", lambda x: x + 1),
        ("pre_index", lambda x: x.astype(float)),
        ("post_index", lambda x: x.astype(float)),
        ("month_ordinal", lambda x: x + 1),
        ("utc_day", lambda x: x + 1),
        ("base_features", lambda x: x.astype(np.float64)),
        ("panel_sha256", lambda x: x.upper()),
    ],
)
def test_depth_stress_examples_admit_native_metadata_before_digest(field, mutate):
    examples = build_depth_stress_examples(_panel(), horizon_seconds=60)
    with pytest.raises(ValueError, match="timing contract|examples contract"):
        replace(examples, **{field: mutate(getattr(examples, field))})


@pytest.mark.parametrize("value", [256, 0.1, True, "1", -1])
def test_depth_stress_feature_state_admission_precedes_int8_narrowing(value):
    examples = build_depth_stress_examples(_panel(), horizon_seconds=60)
    states = [0] * len(examples.anchor_time_ms)
    states[0] = value
    with pytest.raises(ValueError, match="pre-state"):
        examples.feature_matrix(states)


@pytest.mark.parametrize("rows", [[0.5], [True], [2**63], [], [-1]])
def test_depth_stress_feature_row_admission_preserves_native_indexes(rows):
    examples = build_depth_stress_examples(_panel(), horizon_seconds=60)
    states = np.zeros(len(examples.anchor_time_ms), dtype=np.int8)
    with pytest.raises(ValueError, match="row indexes"):
        examples.feature_matrix(states, rows=rows)


def test_depth_stress_feature_rows_reuse_complete_population_and_order():
    examples = build_depth_stress_examples(_panel(), horizon_seconds=60)
    states = np.arange(len(examples.anchor_time_ms), dtype=np.int32) % 3
    full = examples.feature_matrix(states)
    np.testing.assert_array_equal(
        examples.feature_matrix(states, rows=[2, 0, 2]), full[[2, 0, 2]]
    )
    with pytest.raises(ValueError, match="row indexes"):
        examples.feature_matrix(states, rows=[len(states)])


@pytest.mark.parametrize("value", [True, 0.5, "0", -23629, 96360])
def test_depth_stress_month_label_requires_native_calendar_ordinal(value):
    with pytest.raises(ValueError, match="native calendar integer"):
        utc_month_label(value)


def test_depth_stress_array_identity_reuses_exact_named_stream(monkeypatch):
    from simple_ai_trading import depth_stress_screen as screen
    from simple_ai_trading.json_contract import canonical_json_text

    payload = {"symbol": "BTCUSDT", "unicode": "é", "zero": -0.0}
    assert screen._canonical_json(payload) == canonical_json_text(payload).encode(
        "ascii"
    )
    actual = screen._write_canonical_little_endian_array
    calls = []

    def stream(digest, values, **options):
        calls.append(options)
        return actual(digest, values, **options)

    monkeypatch.setattr(screen, "_write_canonical_little_endian_array", stream)
    source = np.arange(400_000, dtype="<f8").reshape(4000, 100)
    for value in (source, source[:, ::2], source.astype(">f8")):
        expected = hashlib.sha256(b"field\0")
        expected.update(np.asarray(value.shape, dtype="<i8").tobytes())
        expected.update(value.tobytes(order="C"))
        digest = hashlib.sha256()
        screen._array_digest(digest, "field", value)
        assert digest.hexdigest() == expected.hexdigest()
    assert len(calls) == 3


def test_depth_stress_panel_and_feature_states_reject_population_mismatch():
    panel = _panel()
    with pytest.raises(ValueError, match="panel contract"):
        replace(panel, descriptors=panel.descriptors[:-1])
    examples = build_depth_stress_examples(panel, horizon_seconds=60)
    with pytest.raises(ValueError, match="pre-state"):
        examples.feature_matrix(
            np.zeros(len(examples.anchor_time_ms) - 1, dtype=np.int8)
        )
