# Read-only terminal holdout evidence

Model readiness previously used the terminal ledger's writer connection to
inspect an accepted reservation. A missing reservation blocked readiness and
created a directory and database at the supplied path. An inspection of a V1
ledger added the current source-window table and trigger before computing the
result. The regression tests reproduced both changes through the readiness and
ledger APIs.

The reader opens the resolved file with SQLite `mode=ro`. The exact path may
include spaces, a percent sign and `#`. It validates rollback-journal mode,
database integrity, schema and ledger identity, then reads the receipt within
one read transaction. A V1 receipt can be read directly from the original
reservation table. A V2 ledger must still carry its recorded source windows.
Readiness reports a missing or mismatched receipt as unavailable. The reserve
and finalize operations continue to own schema creation and write transactions.
[SQLite URI modes](https://sqlite.org/uri.html)

## Acceptance procedure

1. Inspect accepted scored-only and raw-window reservations using model
   readiness with authoritative terminal evidence required. Verify the receipt
   agrees with the model, ledger identity and recorded source interval.
2. Repeat against a missing path. Require a blocked report and no new parent
   directory. Repeat against a ledger with a missing or different identity.
   Compare its file bytes before and after the check.
3. Inspect a V1 ledger with its original schema and compare its exact bytes.
   Reserve a new raw window through the writer, then verify the original
   receipt and the explicit V2 overlap policy.
4. Hold a rollback-journal writer with an uncommitted change and inspect an
   existing receipt from another connection. Require the committed receipt
   and a still-open writer transaction. Check an existing WAL-mode database
   separately and require rejection without changing its journal mode.

Scope uses generated ledger and model fixtures. Financial performance and
physical Windows behavior require their respective qualification steps.
[Release acceptance](../../../RELEASE_IMPLEMENTATION_GUIDE.md#5-qualify-evidence-and-models)

## Verification

The Python 3.13 source scope passed 231 tests across training, readiness,
governance and model review. Python 3.11 under the repository lock and Python
3.14 using the installed candidate each passed 54 readiness and ledger tests.
Diff coverage covered all 38 executable lines it identified. The wheel and
source distribution matched across all 612 application modules. The installed
check imported the exact staged ledger and readiness modules.

The connection and schema checks live at lines 214–276 of the ledger. Row
selection and receipt serialization live at lines 405–465. Lookup and evidence
comparison live at lines 683–767. The model readiness check passes the selected
database through to `evidence_matches` and reports whether a record was found
and verified. [Ledger](../../../../src/simple_ai_trading/terminal_holdout_ledger.py) · [Model readiness](../../../../src/simple_ai_trading/model_readiness.py)

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `adb283cb48d3024d5d25e0f6d9c2f81812cbde256384055747b66780f3aa35fe` |
| Source distribution SHA-256 | `292f61e60434bcac799eb85d9e55807825cd0cb05fdfe7589d7c5341f1d6d2e5` |
| SQLite source receipt SHA-256 | `669140aad5714d260485c2f77da6653c8d20ff45be2bca9e4e1836634aeb729c` |
| Terminal ledger blob | `e90122cb120da2d052affc4bc1ab19ebfe256da5` |
| Model readiness blob | `e34b3bcb55d9b4a2b94e44aa52d91c87855df2d9` |
| Ledger regression tests blob | `ccf0ccd0d17a7c50d6bea85fd354516da38c644e` |
| Model readiness tests blob | `f2d0ef2bf756f4e784f2c1e60f11b49dbce67ae9` |
