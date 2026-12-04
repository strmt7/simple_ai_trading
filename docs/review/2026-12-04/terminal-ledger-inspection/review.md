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

In the reviewed ledger blob, connection and schema checks span lines 214–276.
Row selection and receipt serialization span lines 405–465. Lookup and evidence
comparison span lines 683–767. The model readiness check passes the selected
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

## Exact scored timestamps and counts

The earlier reservation writer accepted fractional timestamps, numeric strings
and boolean row counts. It converted them to integers before recording the
window. Readiness and financial sanity also accepted a fractional result bound
when the result digest matched the receipt and the bound matched after
truncation. AI review could send a report with a fractional count of scored rows to
the provider after compaction converted the count to an integer.

The writer and receipt verifier now use one exact-integer reader. The readiness
and financial reports apply it before comparing the scored window and single
evaluation count. The AI review preserves integer values in the compact
report and treats invalid fields as unavailable before provider admission.
Inputs must fit SQLite's signed 64-bit range. Larger values previously caused
SQLite to reject the insert after creating the ledger file.
Python's JSON decoder distinguishes integer, real, boolean and string values.
[Python JSON decoder](https://docs.python.org/3.14/library/json.html#json.JSONDecoder) · [Retained source receipt](../../2026-12-02/runtime-architecture/research.md#independent-local-control-and-malformed-state)

Regression fixtures cover invalid values with freshly matching result digests,
rejection before the ledger file is created, and rejection before an AI
provider call. A valid timestamp above `2**53` retains its exact identity in
the financial check. The writer and verifier round-trip the inclusive upper
bound `2**63 - 1` exactly. The accepted review fixture produced identical prompt
bytes before and after the change.

Python 3.13 passed 246 source tests, and the locked Python 3.11 and installed
Python 3.14 suites each passed 154 tests. Coverage exercised all 31 executable
lines identified in the diff. The two Python archives matched across all 612
application modules, and the installed tests loaded the four staged modules.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `12a271128b361c18d0b39d56220d1a0313dd6bdedf00f03612935e992fe9f447` |
| Source distribution SHA-256 | `4e2778ef0bef2796097c9c94df78af2ee410d4a2ad1c7d4c646d580ac900e750` |
| Accepted review prompt SHA-256 | `6e35a79e71cea206a5e02913443df85da853a8ad46ac0c8aa8f9c3d56c219981` |
| Terminal ledger blob | `c921313bbce2012e25d17dd50b4f355d15dd980e` |
| Model readiness blob | `4259890fd220f0c62cd2331da7204df6aee80e5b` |
| Financial sanity blob | `c7b9d0feb2dd58a3c0d881a9a36638406e8d9524` |
| AI review blob | `99cd8d18579b59c95f47f3c66779dab4165d4cb2` |

## Explicit terminal liquidation evidence

Model readiness previously defaulted an omitted liquidation count to zero
and truncated fractional counts. Both readiness and financial sanity could
also accept a textual zero or a boolean false as a count. The AI review
could send a report with a textual zero to the provider after the finance
check and compaction accepted it.

The shared terminal-result check requires `stopped_by_liquidation` to be
boolean false and `liquidation_events` to be integer zero. Model readiness,
financial sanity and the AI review gate use the same check. The latter
preserves the reported boolean and integer types when it compacts a terminal
result. A gate failure prevents provider requests. The existing backtest
producer writes the required fields for accepted results.
[Training suite](../../../../src/simple_ai_trading/training_suite.py) · [Terminal ledger](../../../../src/simple_ai_trading/terminal_holdout_ledger.py)

Before the fix, regression tests reproduced eight incorrect outcomes across
the three acceptance paths. Python 3.13 passed 256 source tests after the fix.
The locked Python 3.11 and installed Python 3.14 suites each passed 164 tests.
The coverage gate exercised all seven executable lines identified in the diff.
All 612 application modules matched between the archives. The accepted review
fixture produced the same prompt SHA-256 shown above.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `dbbab0069c7e8c0cbb282823520e4b840fef61cc218b2a999688c8c5420cc917` |
| Source distribution SHA-256 | `9b8ce9977d6e3ab1f61c7a368d9d27e0879849345c9261c9f9f85fcec71b13f3` |
| Terminal ledger blob | `1a950ef8276021aea7be4a4b6f827fb3bbe0548d` |
| Model readiness blob | `d127f534771b93a71acaaf3459b03ecdbee5bb2f` |
| Financial sanity blob | `1341f7e44c8b7419c27744e52cd169a00ad05291` |
| AI review blob | `155dd27e4afaf5dd74b639ad2449d7a95be2812b` |

## Finite terminal score and realized PnL

Model readiness previously accepted the JSON string `"inf"` as a positive
terminal score or realized PnL when the receipt digest matched. The financial
check and the local AI precheck could also accept a boolean score or textual
profit. Their conversions turned those values into positive numbers.

The three checks now read score and realized PnL through a shared finite
number validator. It admits numeric JSON values within the finite float range.
Readiness and the AI review require a positive score and realized PnL, as the
financial check already did. The compact review keeps valid numeric values
and records invalid ones as unavailable. The accepted review fixture retains
the same prompt bytes.

Seven regression checks failed before this change. Python 3.13 passed 266
source tests after it. The locked Python 3.11 and installed Python 3.14 suites
each passed 174 tests. Diff coverage exercised all 18 identified executable
lines. The wheel and source archive matched across 612 application modules.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `ce520f77fb857c1fca4a87d0e97aec151fb8c45a98d3287836a247c0bafe799b` |
| Source distribution SHA-256 | `00ef0f3557982211db410dafe06434138e8140f6168bf43941fde91d9ad5d247` |
| Terminal ledger blob | `0708c59890f7e934a9e65932ae2ae0f707596962` |
| Model readiness blob | `df45b16e6ff7b2c0fe6d50c587b386cc08522767` |
| Financial sanity blob | `cf2bd2c208af749723981718ae4532314a249df9` |
| AI review blob | `876597d3a12a252722a622804f14934c52b70fbf` |
