from pathlib import Path

from tools.summarize_pytest_results import summarize


def test_summary_counts_outcomes_and_excludes_private_test_payloads(
    tmp_path: Path,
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

    assert summarize(report) == {
        "counts": {"passed": 1, "failed": 1, "errors": 2, "skipped": 1},
        "failures_by_module": {"tests.test_sample": 2, "unclassified": 1},
    }
