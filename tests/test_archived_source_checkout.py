"""Verify that test archives materialize exact, declared Git files."""

import pytest


REVISION = "96673d99fb272501037b90dc0c7455cff4b85848"


def test_archived_checkout_materializes_the_exact_file(archived_source_checkout):
    path = "tools/prepare_test_history.py"
    archive = archived_source_checkout(REVISION, (path,))
    assert (archive / path).is_file()
    assert {item.name for item in (archive / "tools").iterdir()} == {
        "prepare_test_history.py"
    }


def test_archived_checkout_does_not_expand_a_path_pattern(archived_source_checkout):
    with pytest.raises(ValueError, match="exact regular Git files"):
        archived_source_checkout(REVISION, ("tools/prepare_test_histor?.py",))


def test_generic_research_control_path_excludes_raw_data(archived_source_checkout):
    with pytest.raises(ValueError, match="declared source and research controls"):
        archived_source_checkout(
            REVISION, ("docs/model-research/binance/raw/undeclared.json",)
        )
