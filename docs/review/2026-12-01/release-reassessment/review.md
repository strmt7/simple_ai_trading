# Reassess the release path from installation to recovery

This review started with commit `c5ddf5924` and followed the software a new
operator would use, from installation and state selection through model
evaluation, order authority and recovery. Each finding changes a release
acceptance condition in the active plan.

## Establish one scope from installation through Stop

Two versioned program directories can share per-user preferences while their
default data directories remain separate. The normal CLI launched from a
second directory returned `STOPPED` in a local fixture while the original
session remained `RUNNING` byte-for-byte. The packaged instructions identify the
scope and direct operators to the installation that owns the session.
[Bundle layout](https://github.com/strmt7/simple_ai_trading/blob/c5ddf5924c0f0d01375dd0445fa8c07ff81e8f1b/tools/build_windows_beta_bundle.py#L49-L62)

The next cross-version acceptance test needs two extracted candidates and
one explicitly selected durable profile. Start, status, Pause, Stop and
recovery must identify that same profile through normal CLI and native entry
points, including a CLI launched from a third directory. Exercise an ongoing
paper session, a pending intent, a missing profile, a failed upgrade and
removal of retired program files. Preserve the original storage identities
until a verified migration can account for them.

## Keep protective authority independent of the model

The offline Stop reproduction held a Binance decision in flight, invoked the
normal operator command and observed a synthetic opening after the command
acknowledged Stop. The order gateway still saw its enrolled controller as
running. Make durable Stop acknowledgement and decision admission refer to
the same controller. During the next independent supervision proof, freeze
the strategy process and verify sustained Stop, retained UNKNOWN evidence and
available owned reduction with the original lease. Repeat the test against
the actual native entry point and the exact installed profile.
[Original command and gateway](https://github.com/strmt7/simple_ai_trading/blob/c5ddf5924c0f0d01375dd0445fa8c07ff81e8f1b/src/simple_ai_trading/cli.py#L18394)

## Fix the decision boundary before measuring models

An offline 500-candle fixture exposed five overlapping minutes between one
candidate's validation rows and another candidate's terminal role. Freeze the
source-clock terminal interval before generating candidate labels. Require
all calibration and selection labels to finish before it. Report the full
reserved interval and the actual scored rows, and keep the one-shot scoring
receipt tied to the selected policy.
[Original training workflow](https://github.com/strmt7/simple_ai_trading/blob/c5ddf5924c0f0d01375dd0445fa8c07ff81e8f1b/src/simple_ai_trading/training_suite.py#L2329)

Advance an eligible financial question at its first unanswered condition.
Choose the feasible comparator, matched capital and cash horizon before
spending on new data or fitting. Use a source-complete optimistic rejection
when the inputs support one. Retain the financing, settlement and executable
cost gates before any promotion. Review protected inputs through their exact
existing admission contracts.
[Financial decision protocol](../../../DEVELOPMENT_PLAN.md#financial-decision-protocol)

## Keep software qualification visible

The hosted Windows job validated the extracted Python 3.13.17 candidate and
passed 253 terminal and 471 recovery and resource cases. The previous Linux
job cleared 49 serializer regressions and retained ten original-input test
failures and one historical provenance audit failure. POSIX launcher checks
now depend on installation success and run even when the research test step
fails. Keep the original data and coverage gates in the CI verdict.
[Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/46736992432/job/142963443446) · [Earlier Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/46726310961/job/142925146905)

The two mandatory handoff files went from 16,309 to 8,713 UTF-8 bytes. Exact
prior details remain linked at the earlier commit. CI writes full coverage
reports to artifacts and emits only the overall and changed-line gate results.
The removed console table was 593 lines in a focused run. The pytest summary
uses compact JSON in the log and preserves the same values in its artifact.

The existing plan owns the interface, dependency, packaging, security and
commercial work. Start extractions at the proved boundaries between profile
selection, operator commands, durable execution and model evaluation. Use
an installed CPU profile for the first end-to-end software proof, then qualify
optional accelerators and strategy economics on their own evidence. The full
source review, fault qualification and release decision remain open.

[Verification record](evidence.json)
