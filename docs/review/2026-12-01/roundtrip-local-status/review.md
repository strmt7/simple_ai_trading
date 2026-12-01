# Find the active Spot roundtrip in local status

The status action previously reported a general admission reason and omitted
the operation ID needed to continue recovery after an interruption. Two CLI
tests reproduced the missing active and selected completed records.

The operator can now inspect the active operation or select a completed
operation by its exact ID. A single read-only SQLite snapshot binds that record
to the original execution scope and supplies the admission reason. The response
includes the durable phase, next action and available asset movements. Missing
selections and unavailable observations have separate results. Invalid scope
or a damaged journal fails closed.

Status and storage inspection run locally. A test validates selection while a
position replacement remains prepared, including the same journal and
projection bytes after inspection. The combined suite passed 728 tests, with
four Windows-only skips and coverage of 276 of 277 changed Python lines.
The exact Spot status and compact status suites passed 53 tests on locked
Python 3.11. [Verification record](evidence.json)
