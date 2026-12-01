# Verify the extracted Windows candidate compute command

Two synthetic receipts showed that an unrelated status or path could satisfy
the old substring check. The validator now reads the output of the last
native compute command and requires its own successful exit and one reported
backend. The shutdown probes check for their exact synthetic backend.

The candidate verifier accepts an explicit Python version or executable.
Hosted CI supplies a separately installed Python 3.13 to the extracted
candidate environment and keeps its existing Python 3.11 source environment.
The pinned setup action supplies the interpreter path while leaving shell
path configuration alone. A local `uv` probe created a Python 3.13.5 venv
offline at a path containing spaces and a percent sign.

The predecessor passed 238 hosted terminal tests and all 336 selected
recovery and lifetime tests on Windows, along with its installed candidate
smoke. [Hosted predecessor job](https://github.com/strmt7/simple_ai_trading/actions/runs/46726310961/job/142925147627)

The focused validation suite passed 61 tests on each of Python 3.11 and 3.13.
[Verification record](evidence.json)
