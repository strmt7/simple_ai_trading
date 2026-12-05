"""Standard saved feature signatures admit exact identity without numeric handlers."""

import subprocess
import sys
from pathlib import Path

import pytest

from simple_ai_trading import feature_contract, features


@pytest.mark.parametrize(
    "fields",
    [
        {"short_window": True},
        {"long_window": 40.5},
        {"short_window": 0},
        {"short_window": -1},
        {"short_window": 41},
        {"long_window": 1 << 63},
        {"label_threshold": True},
        {"label_threshold": -0.01},
        {"label_threshold": float("nan")},
        {"label_threshold": float("inf")},
        {"feature_version": ""},
        {"feature_version": None},
        {"feature_version": "v1|feature_count=99"},
        {"feature_version": "v1=alternate"},
        {"feature_version": "v1\n"},
    ],
)
def test_standard_signature_rejects_ambiguous_or_invalid_fields(fields):
    options = dict(short_window=10, long_window=40, label_threshold=0.001)
    options.update(fields)
    with pytest.raises(ValueError):
        features.feature_signature(**options)


@pytest.mark.parametrize(
    "selection",
    [
        "rsi",
        b"rsi",
        {"rsi", "momentum_1"},
        {"rsi": True},
        [True],
        [None],
        [2],
        [],
    ],
)
def test_feature_selection_requires_an_ordered_sequence_of_actual_names(selection):
    with pytest.raises(ValueError):
        feature_contract.normalize_enabled_features(selection)


def test_feature_selection_does_not_coerce_nonstring_objects():
    class PretendName:
        def __str__(self):
            return "rsi"

    with pytest.raises(ValueError, match="strings"):
        feature_contract.normalize_enabled_features([PretendName()])


def test_signature_preserves_exact_window_and_ordered_legacy_contract():
    assert features.feature_signature is feature_contract.feature_signature
    expected = (
        "feature_version=v1|feature_count=2|feature_names=rsi,momentum_1"
        "|short_window=10|long_window=40|label_threshold=0.001"
    )
    assert (
        feature_contract.feature_signature(
            "10.0", 40, "0.001", enabled_features=["rsi", "momentum_1", "rsi"]
        )
        == expected
    )
    assert (
        feature_contract.normalize_enabled_features() is feature_contract.FEATURE_NAMES
    )
    assert (
        feature_contract.feature_signature(
            1, 1, 0.0, feature_version="custom-v1.2", enabled_features=["rsi"]
        )
        == "feature_version=custom-v1.2|feature_count=1|feature_names=rsi|short_window=1|long_window=1|label_threshold=0"
    )
    assert "short_window=9007199254740993" in feature_contract.feature_signature(
        9007199254740993, 9007199254740993, 0.0
    )


def test_feature_contract_signature_is_independent_of_feature_and_compute_modules(
    tmp_path,
):
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import simple_ai_trading
sys.modules.pop('simple_ai_trading.feature_contract', None)
for name in ('simple_ai_trading.features','simple_ai_trading.compute','numpy','torch'):
    sys.modules[name] = None
from simple_ai_trading.feature_contract import feature_signature
print(feature_signature(10,40,0.001,enabled_features=['rsi']))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            str(Path(feature_contract.__file__).resolve().parents[1]),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert result.stdout.strip() == (
        "feature_version=v1|feature_count=1|feature_names=rsi"
        "|short_window=10|long_window=40|label_threshold=0.001"
    )
    assert result.stderr == ""
