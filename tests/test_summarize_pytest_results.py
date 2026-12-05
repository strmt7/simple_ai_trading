import json
import os
from pathlib import Path
import sys

import pytest

from tools.summarize_pytest_results import main, summarize


def test_summary_counts_outcomes_and_excludes_private_test_payloads(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    report = tmp_path / "junit.xml"
    report.write_text(
        """<testsuites><testsuite tests="5">
        <testcase classname="tests.test_sample" name="synthetic-input-1"/>
        <testcase classname="tests.test_sample" name="synthetic-input-2">
          <failure message="private fixture details">private traceback</failure>
          <system-out>private captured output</system-out>
        </testcase>
        <testcase classname="tests.test_sample" name="synthetic-input-3">
          <error message="setup failed"/>
        </testcase>
        <testcase classname="invalid/test-classname" name="synthetic-input-4">
          <error message="collection failed"/>
        </testcase>
        <testcase classname="tests.test_sample" name="synthetic-input-5">
          <skipped message="private path"/>
        </testcase>
        </testsuite></testsuites>""",
        encoding="utf-8",
    )

    summary = summarize(report)
    assert summary["counts"] == {"passed": 1, "failed": 1, "errors": 2, "skipped": 1}
    assert summary["failures_by_module"] == {"tests.test_sample": 2, "unclassified": 1}
    assert len(summary["failed_cases_sha256"]) == 64

    output = tmp_path / "summary.json"
    monkeypatch.setattr(
        sys, "argv", ["summarize", str(report), "--output", str(output)]
    )
    main()
    console = capsys.readouterr().out
    artifact = output.read_text(encoding="utf-8")
    assert len(console.splitlines()) == 1
    assert len(console) < len(artifact)
    assert json.loads(console) == json.loads(artifact) == summarize(report)
    assert "private" not in artifact and "synthetic-input" not in artifact


def test_failure_digest_ignores_order_and_tracks_exact_parameter_cases(
    tmp_path: Path,
) -> None:
    report = tmp_path / "junit.xml"

    def summary(*cases):
        body = "".join(
            f'<testcase classname="tests.test_sample" name="{name}"><{outcome}/></testcase>'
            for name, outcome in cases
        )
        report.write_text(f"<testsuite>{body}</testsuite>", encoding="utf-8")
        return summarize(report)

    first = ("test_sample[alpha]", "failure")
    second = ("test_sample[beta]", "failure")
    original = summary(first, second)
    assert summary(second, first) == original
    for changed in (
        summary(first, ("test_sample[gamma]", "failure")),
        summary(first, ("test_sample[beta]", "error")),
    ):
        assert changed["failed_cases_sha256"] != original["failed_cases_sha256"]


@pytest.mark.parametrize("alias", ["direct", "hardlink"])
def test_summary_rejects_output_that_aliases_the_junit_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    alias: str,
) -> None:
    report = tmp_path / "junit.xml"
    content = (
        b'<testsuite><testcase classname="tests.sample" name="test_ok"/></testsuite>'
    )
    report.write_bytes(content)
    output = report
    if alias == "hardlink":
        output = tmp_path / "summary.json"
        try:
            output.hardlink_to(report)
        except OSError as exc:
            pytest.skip(f"hard links unavailable: {exc}")

    monkeypatch.setattr(
        sys, "argv", ["summarize", str(report), "--output", str(output)]
    )
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--output must differ from the JUnit report" in captured.err
    assert output.read_bytes() == report.read_bytes() == content


def test_summary_preserves_a_prior_output_when_replacement_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = tmp_path / "junit.xml"
    raw = b'<testsuite><testcase classname="tests.sample" name="test_ok"/></testsuite>'
    report.write_bytes(raw)
    output = tmp_path / "summary.json"
    previous = b'{"previous":true}\n'
    output.write_bytes(previous)

    def fail_replace(temporary, target):
        assert Path(temporary).parent == tmp_path
        assert Path(target) == output
        assert Path(temporary).is_file()
        raise OSError("summary replacement unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", ["summarize", str(report), "--output", str(output)])
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="summary replacement unavailable"):
            main()

    assert capsys.readouterr().out == ""
    assert output.read_bytes() == previous
    assert report.read_bytes() == raw
    assert set(tmp_path.iterdir()) == {report, output}


def test_summary_preserves_a_replacement_error_when_cleanup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = tmp_path / "junit.xml"
    report.write_text("<testsuite/>", encoding="utf-8")
    output = tmp_path / "summary.json"
    output.write_bytes(b"previous summary")
    original_error = OSError("staged summary replacement unavailable")
    temporary_paths: list[Path] = []

    def fail_replace(temporary, _target):
        temporary_paths.append(Path(temporary))
        raise original_error

    def fail_unlink(_path, *, missing_ok=False):
        raise OSError("staged summary cleanup unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", ["summarize", str(report), "--output", str(output)])
        patch.setattr(os, "replace", fail_replace)
        patch.setattr(Path, "unlink", fail_unlink)
        with pytest.raises(OSError) as raised:
            main()

    assert raised.value is original_error
    assert "staged summary cleanup unavailable" in original_error.__notes__[0]
    assert output.read_bytes() == b"previous summary"
    assert report.read_text(encoding="utf-8") == "<testsuite/>"
    assert len(temporary_paths) == 1
    temporary_paths[0].unlink()
