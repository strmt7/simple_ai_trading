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
