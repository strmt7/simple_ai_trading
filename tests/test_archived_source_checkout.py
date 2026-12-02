"""Verify that test archives materialize exact, declared Git files."""

from pathlib import Path
from subprocess import CompletedProcess

import pytest

from tools import prepare_test_history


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


@pytest.mark.parametrize("missing", [(), ("history",), ("data",), ("history", "data")])
def test_test_history_fetches_only_when_exact_object_is_unavailable(
    monkeypatch, missing
):
    originals = {
        "history": prepare_test_history.HISTORICAL_TEST_TIP,
        "data": prepare_test_history._RETAINED_DATA_SOURCE,
    }
    missing_objects = {originals[name] for name in missing}
    commands = []
    restored = []

    def run(args, **kwargs):
        commands.append(args)
        assert kwargs["cwd"] == prepare_test_history.REPO_ROOT
        if args[1] == "fetch":
            missing_objects.remove(args[-1])
            return CompletedProcess(args, 0)
        revision = args[-1].removesuffix("^{commit}")
        return CompletedProcess(args, int(revision in missing_objects))

    monkeypatch.setattr(prepare_test_history.subprocess, "run", run)
    monkeypatch.setattr(
        prepare_test_history,
        "restore_reviewed_funding_inputs",
        lambda root: restored.append(("funding", root)),
    )
    monkeypatch.setattr(
        prepare_test_history,
        "restore_original_research_inputs",
        lambda root: restored.append(("data", root)),
    )
    prepare_test_history.main()

    expected = []
    for name, revision in originals.items():
        inspect = [
            "git",
            "--no-replace-objects",
            "--no-lazy-fetch",
            "cat-file",
            "-e",
            f"{revision}^{{commit}}",
        ]
        expected.append(inspect)
        if name in missing:
            expected.extend(([
                "git",
                "fetch",
                "--no-tags",
                "--no-write-fetch-head",
                "--no-recurse-submodules",
                prepare_test_history.PUBLIC_REPOSITORY,
                revision,
            ], inspect))
    assert commands == expected
    assert restored == [
        ("funding", prepare_test_history.REPO_ROOT),
        ("data", prepare_test_history.REPO_ROOT),
    ]


@pytest.mark.parametrize("conflict", [None, "sidecar", "destination", "concurrent"])
def test_reviewed_funding_inputs_restore_without_overwriting(
    tmp_path, monkeypatch, conflict
):
    root = Path(__file__).resolve().parents[1]
    reviewed = prepare_test_history._REVIEWED_FUNDING_DIRECTORY
    original = prepare_test_history._ORIGINAL_FUNDING_DIRECTORY
    names = tuple(prepare_test_history._ORIGINAL_FUNDING_INPUTS)
    (tmp_path / reviewed).mkdir(parents=True)
    for name in names:
        (tmp_path / reviewed / name).write_bytes((root / reviewed / name).read_bytes())
    sentinel = names[-1]
    if conflict == "sidecar":
        (tmp_path / reviewed / sentinel).write_bytes(b"changed sidecar")
        with pytest.raises(ValueError, match="reviewed funding input hash differs"):
            prepare_test_history.restore_reviewed_funding_inputs(tmp_path)
    elif conflict == "destination":
        (tmp_path / original).mkdir(parents=True)
        (tmp_path / original / sentinel).write_bytes(b"original local bytes")
        with pytest.raises(ValueError, match="existing funding test input conflicts"):
            prepare_test_history.restore_reviewed_funding_inputs(tmp_path)
        assert (tmp_path / original / sentinel).read_bytes() == b"original local bytes"
    else:
        if conflict == "concurrent":

            def another_writer(staged, destination):
                destination.write_bytes(staged.read_bytes())
                raise FileExistsError

            monkeypatch.setattr(prepare_test_history.os, "link", another_writer)
        prepare_test_history.restore_reviewed_funding_inputs(tmp_path)
        prepare_test_history.restore_reviewed_funding_inputs(tmp_path)
        for name in names:
            assert (tmp_path / original / name).read_bytes() == (
                root / reviewed / name
            ).read_bytes()
        return
    assert not (tmp_path / original / names[0]).exists()
