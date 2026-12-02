import json
from pathlib import Path
import sys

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
