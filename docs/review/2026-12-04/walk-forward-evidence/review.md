# Purged walk-forward promotion evidence

The readiness gate previously converted fractional fold counts to integers,
accepted text `"inf"` as a positive score or realized PnL, and substituted a
drawdown of one for an absent value. Model Lab used a different summary check.
Financial review allowed numeric strings and booleans in some fields. An
accepted-looking report with a textual fold count could reach AI provider
preflight.

Model Lab, readiness, financial checks and the AI summary now read one typed
walk-forward report. An accepted summary reports a positive integer fold
count, all folds accepted, finite positive worst-fold score and realized PnL,
and finite drawdown between zero and one. The financial report retains its
field-specific blocking paths. AI review uses the source financial report to
block invalid evidence before contacting the provider. The numeric readers
also serve terminal holdout validation through its existing public functions.
[Model evidence](../../../../src/simple_ai_trading/model_evidence.py) · [Purged walk-forward producer](../../../../src/simple_ai_trading/training_suite.py)

## Acceptance procedure

1. Exercise a complete accepted summary, including a real zero drawdown.
   Compare the AI prompt with the prior valid report.
2. Substitute fractional counts, text numbers, boolean scores, infinite
   metrics and a missing drawdown. Verify promotion is blocked and the
   financial report names the invalid field. Confirm AI provider preflight
   never starts for the malformed input.
3. Repeat the existing insufficient-fold fixture. It stays ineligible for
   promotion. Preserve separate qualification of the source chronology,
   individual fold results and economic utility on admitted data.
   [Release acceptance](../../../RELEASE_IMPLEMENTATION_GUIDE.md#5-qualify-evidence-and-models)

## Verification

Eleven regression cases failed on the prior revision. The revised Python 3.13
source scope passed 292 tests. The locked Python 3.11 and installed Python 3.14
scopes each passed 212. Coverage exercised all 56 executable lines identified
in the diff. All 613 packaged application modules matched between the wheel
and source archive. The six staged modules imported from the installed wheel.
The accepted review fixture produced identical prompt bytes across revisions.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `241f25539b31077b4e8121a172faee6db613e98ca705a4eb54c1de08c257b268` |
| Source distribution SHA-256 | `21c53beb2a72f34ba86507f81cc72ebb98e4e7b1734b2aaf6d48fafbe3401d1c` |
| Accepted review prompt SHA-256 | `6e35a79e71cea206a5e02913443df85da853a8ad46ac0c8aa8f9c3d56c219981` |
| Shared evidence blob | `ee982e1f1a09d56f7c7647854e09a9a93d4a893a` |
| Terminal ledger blob | `30a513e0d560021223943fb46fcce2b74a48ae64` |
| Model readiness blob | `ca24fbeaf34f5da2baf6223e958fc5286058a689` |
| Model Lab blob | `c9918b5bf7dfff165ca75d642e70d3f87f0ab275` |
| Financial sanity blob | `fd87514f83546167573bd1e9f8b5951418adc5ec` |
| AI review blob | `02a1bf9ac9de9e38f6c31bdcf9a1b62d750ff795` |

## Retained fold reconciliation

An accepted summary could previously pass with a retained fold that failed,
repeated another fold's index, or violated the recorded purge gap. Model Lab,
readiness and the financial report now check details when the report carries a
fold list. The AI precheck blocks on any such financial report error before
provider capability checks. The compact AI prompt still uses the summary.

The validator checks list length, consecutive indexes, accepted status and
the lowest retained score. Recorded training and test windows must reconcile
their row counts and leave the declared gap between the training end and test
start. Test starts must advance across folds. Successive test windows may
overlap when training uses a smaller step. The gap is measured in rows, and
causal labeling still depends on the input timestamps.
[Chronological split reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) · [Retained source](../../2026-12-02/runtime-architecture/research.md)

When individual outcomes are supplied, each fold must report positive finite
realized PnL, valid drawdown and no recorded stop. The reported worst PnL and
drawdown must match those outcomes. The original July 3 producer emitted
drawdown and cash metrics before liquidation fields were introduced. The
validator can read that version and checks liquidation fields whenever they
are supplied. Summary-only reports and lists containing just indexes, scores
and accepted flags continue through their applicable checks.
[First walk-forward producer](https://github.com/strmt7/simple_ai_trading/commit/dbda8c68b) · [Liquidation fields](https://github.com/strmt7/simple_ai_trading/commit/68efe2008)

Eleven regression checks reproduced incorrect acceptance on the previous
revision. The revised Python 3.13 scope passed 309 tests. Locked Python 3.11
and installed Python 3.14 each passed 229. Coverage exercised all 73
executable lines identified in the diff, and the archives matched across
613 application modules. Adding consistent fold details to the accepted
review fixture produced the same compact prompt bytes.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `86a0ed900e5e16a7fdb444eac1d5180568dc45a808a375df68d70debc736993b` |
| Source distribution SHA-256 | `56d4fc40ab556083772763e375aa92a7cdbee55ec17235eb7bcb87c7170d1c1e` |
| Shared evidence blob | `f1fd11fcb3ce47e4e0059d21486efb4dabeb0805` |
| Financial sanity blob | `00231752ad27246a6a51a5e4541aef9d714f5bf3` |
| Terminal ledger blob | `01174e75db14d6a24cf92ffdbe3635eeae7f1efb` |
| Chronological split source receipt SHA-256 | `8770f1d63ffab638259b2268f1f449b3947f7f66de06ebf56a5a18e47c100c84` |

## Training gate verdicts

The training gate previously counted a profitable fold as accepted before
qualifying its objective score and before recording the full fold result.
An invalid score or a report-construction error could therefore leave a
passing gate. Training selects the first candidate whose gate passes.

The gate now requires a finite, positive score in addition to the backtest
checks. It builds each fold record before updating the summary metrics and
derives the accepted count from the retained verdicts. A candidate with a
failed fold leaves the search free to test the next ranked candidate. A
short dataset still records that the walk-forward check was skipped, and
promotion continues to require completed folds.
[Training gate](../../../../src/simple_ai_trading/training_suite.py) · [Promotion requirements](review.md#purged-walk-forward-promotion-evidence)

Five regression cases reproduced incorrect gate passes for zero, negative,
infinite and NaN scores and for failure to record a fold. The positive case
passes the same shared evidence check used at model admission. The selected
Python 3.13, locked Python 3.11 and installed Python 3.14 scopes passed 315
tests each. Coverage exercised all nine executable lines identified in the
diff. The two Python archives matched across 613 application modules, and
the installed tests imported the exact staged training code.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `8996c352ae4b116fed01e3e8cb8f6e14925625f951b92ef7419f232308eb52c5` |
| Source distribution SHA-256 | `1ffbe84150eda444d6492136347acf12969bb8797881b3c09fff837d92288074` |
| Training suite blob | `65197074a2360d83e16657eb2ae972dc443262e6` |
| Training regression tests blob | `c8ffedd677f33b2beece86fee6a8e783957bdf8d` |
