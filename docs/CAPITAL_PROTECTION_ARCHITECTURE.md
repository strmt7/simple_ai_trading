# Capital protection and final release verification

The [enrolled loss policy](review/2026-11-11/capital-policy/review.md) now binds
signed Binance autonomous capital evaluation to explicit scope, quote/reference
and limit revisions. Activation/recovery preserve Stop and prior cash history;
owned automatic exits remain separate from entry-policy permission. This is a
loss-policy boundary, not full policy/gateway or account qualification.

The [settled-cash peak repair](review/2026-11-11/cash-peak-risk/review.md) corrects
Binance admission after gains followed by retracement, including reconstruction
from retained history after restart. Its risk-capital-normalized metric is not a
complete marked/account NAV high-water or a persisted policy contract. The
[operator workflow](review/2026-11-11/recovery-workflow/review.md) now connects pending
inspection, explicit bounded collection and separate retained Spot application.
Full durable policy, independent supervision and broader recovery remain open;
dated component statements below retain their original scope.

The [Spot terminal application](review/2026-11-11/terminal-application/review.md)
reconciles receipt-backed cumulative closes through the paired journal while Stop
remains latched. It also repairs unowned empty-lease release for both venues and
post-cancellation close-ID reuse. This is a programmatic boundary, not completed
CLI/native recovery, current-account qualification, rearm or independent supervision.

The [signed residual repair](review/2026-11-11/signed-residual/review.md) prevents
epsilon-based removal of positive remaining futures and legacy signed Spot lots.
Exact supplied quantity projections survive partial-close accounting and restart;
oversells and unrepresentable remainders reject before mutation. UNKNOWN remains
unresolved. Terminal inventory application, native cash/fee qualification,
instrument dust policy, explicit rearm and independent supervision remain open.
This current boundary does not revise the dated evidence retained below.

The [runtime storage enrollment checkpoint](review/2026-11-10/runtime-storage-enrollment/review.md)
now rejects normal access to missing/replaced controller storage and identities.
Explicit setup/adoption and committed prepared-state recovery preserve Stop;
new namespaces start paused with Stop requested. Owned closing keeps its separate
enrolled lock. Verified migration/replacement, complete in-place rollback
resistance, account qualification, universal native-writer integration and
independent process/credential fencing remain open. The source-bound combined
and diagnostic lanes overlap; they do not establish whole-product or physical
reboot acceptance. No persistent service or background launcher was installed.

The [local fee-asset grants](review/2026-11-10/roundtrip-fee-grants/review.md)
add explicit third-asset units to the roundtrip journal. Both legs share those
units; mixed discount/received-asset fees preserve the net receipt cap. All 435
final affected checks pass. Excess observed debits stay UNKNOWN, but may already
have occurred at the exchange: grants do not enforce native fee caps or qualify
wallet ownership, availability or FX. The command remains unwired; native
admission, partial recovery/rearm and independent storage/supervision remain open.

The [local shared runtime control](review/2026-11-10/shared-runtime-control/review.md)
extracts the Polymarket lease, pause, Stop and dispatch interlock into one neutral
core. Its Polymarket adapter preserves existing storage and public interfaces;
Binance has an independent namespace, with no cross-venue execution dependency.
Real contained-process locking checks Stop ordering and later dispatch rejection.
Binance integration, independent storage identity and session supervision remain
open. A controller or cooperative guard alone cannot fence unguarded native calls
or preempt a frozen process. The existing state-file control is not upgraded by
creating this adapter, and the roundtrip still has its two direct writes.

The [local roundtrip journal](review/2026-11-10/spot-roundtrip-journal/review.md)
adds shared UNKNOWN admission, exact request units, source-bound observed cash,
cross-writer client-ID consumption and noncreating recovery. Its 407 final
affected checks include actual exit at four unfinished stages. It is not yet
connected to the command's two native writes. Fee/capability/availability and
dispatch authority, partial resolution, independent storage identity and the
session supervisor remain requirements; no universal capital-protection claim
follows from this local stage.

The [Binance enrollment repair](review/2026-11-10/binance-scope-enrollment/review.md)
prevents fresh credentials from inheriting unscoped live/unclassified history.
Scope, exact paired bytes, version 3 and UNKNOWN enroll atomically. Changed or
missing enrolled data blocks new exposure; bound version-2 recovery and owned
closing remain available pending verified migration. Three original-source
regressions fail; affected passing lanes and their overlaps are documented.
Whole-database loss, account identity/rotation and controlled migration remain
open. This corrects the earlier first-enrollment coverage gap without rewriting
the historical reports or claiming universal execution fencing.

The [owned Binance CLI repair](review/2026-11-10/binance-owned-cli/review.md)
routes signed entry, normal close and emergency close through the same durable
owned execution as autonomous mode. UNKNOWN and scope precede dispatch; native
receipt/quantity checks and real partial residuals are preserved. 217 distinct
focused cases are supported across documented lanes. The roundtrip diagnostic,
alternate transports, universal fencing, legacy migration/rearm and independent
process supervision remain incomplete.

The [owned SDK transport](review/2026-11-10/sdk-transport/review.md) now applies
per-venue native request timeouts, an observed response deadline and bounded
bodies without SDK-global mutation, write retry or redirects. Incomplete errors
remain unresolved; construction/shutdown release owned clients. 187 focused
checks pass, including real SDK serialization and an owned loopback response.
This does not preempt frozen native calls or implement independent supervision.

The [runtime control storage repair](review/2026-11-10/runtime-control-storage/review.md)
rejects a missing record in an existing namespace instead of recreating stopped
state and erasing its Stop epoch. Fresh bootstrap is atomic; cancelled bootstrap
and legacy migration roll back and close their connections. Seven old-source
regressions fail; 61 combined runtime checks pass. Whole namespace/database loss,
storage enrollment and controlled recovery still need independent protection.

The November 9 [runtime interlock cleanup repair](review/2026-11-09/interlock-cleanup/review.md)
closes acquired file handles after setup/unlock errors and releases the local
mutex after tested acquisition cancellation. Three regressions fail against the
previous implementation; 29 focused runtime/cleanup checks pass, including real
file-lock reacquisition from another thread. This repairs a resource-lifetime
boundary that could obstruct later Stop/control calls. It does not create an
independent trading supervisor, bound a hanging native order call, or qualify
crash/reboot recovery. The remaining process and policy requirements below stand.

The October 8 [foundation-worker containment repair](review/2026-10-08/owned-worker-containment.md)
replaces termination by a worker-reported PID with owned Windows Job handles.
The original child starts suspended, is assigned before resume and cannot
request job breakaway; descendants inherit containment. Ready PIDs are checked
read-only against the job. Last-handle close, including abrupt controller death,
reaps the owned tree. Unsupported enrollment and startup failure reject/clean up.
57 affected checks pass, including five actual Windows process scenarios.
This is only the foundation-model worker boundary. It does not isolate order
credentials, make blocking IPC bounded, persist model quarantine or supervise
the trading gateway independently. Non-Windows descendant containment remains
unqualified; it no longer signals arbitrary worker-reported PIDs either.

The October 7 [native entry-cost-aware mark](review/2026-10-07/spot-cash-mark.md)
adds actual entry fees to automatic/lifecycle exits and loss/drawdown limits.
575 affected checks pass. A native open lot requires exact mark context and
same-quote ledger cash; unknown third-asset fees block admission, not explicit
owned reduction. This is not general portfolio/FX valuation, future exit-cost
proof, native UI reporting, recovery/rearm or independent supervision. Older
checkpoints below describe their original boundaries, not current completion.

Daily loss, session loss and peak drawdown compare the accumulated cash
fractions with the configured limits before presentation rounding.
Cash exactly at a positive limit triggers the existing reduction path.
[Cash limit verification](review/2026-12-02/paired-spot-cash/review.md#compare-cash-loss-before-reporting-rounding)

Verified native Spot marks preserve their receipt cash fractions through the
loss gates. Settled cash needs a valid instrument with the policy quote asset.
A damaged ledger symbol or an unrepresentable mark blocks cash qualification.
[Native cash valuation](review/2026-12-02/paired-spot-cash/review.md#qualify-native-marks-and-settlement-quote-assets)

The October 7 [native Spot cash repair](review/2026-10-07/spot-native-cash.md)
binds new realized quote PnL to validated retained entry/close cash and native
commissions, with rational partial allocations. It fixes a demonstrated false
break-even and verifies projections on restart. 730 distinct staged checks pass.
Missing fees, unvalued third-asset fees and SELL base fees cannot clear UNKNOWN.
This is not native unrealized PnL, quote-aware portfolio/risk aggregation,
account balance qualification, terminal recovery application/rearm, direct CLI
native accounting or independent process supervision. Legacy results are intact.

The September 8 [autonomous Spot gross/net repair](review/2026-09-08/autonomous-spot-native-inventory.md)
separates new net received inventory from the original gross order obligation,
preserves legacy request bytes and retains native partial-close remainders
exactly. 744 distinct staged checks pass. No old lot is automatically migrated;
missing native evidence remains UNKNOWN. This does not complete native PnL,
terminal recovery application, account qualification/rearm or supervision.

The September 8 [spot resale ownership repair](review/2026-09-08/binance-spot-resale-ownership.md)
binds the buy-then-sell command's resale to native net received quantity and
rejects normalization/wire overshoot. It prevents a demonstrated use of
pre-existing base inventory to cover a BUY commission. 104 distinct checks
pass. Autonomous gross/net migration, native PnL, sell-then-buy cash budgeting
and durable/account-scoped CLI recovery remain required; this is one boundary.

Status: implementation roadmap, not a claim of complete protection or live
readiness. Requested September 5, 2026. No live-money authority exists.
Safeguards are core requirements during development, not an afterthought once
edge research ends. They reduce operational risk; they cannot guarantee capital
against gaps, illiquidity, exchange failure, custody loss, or every outage.

## Contractual payoff and forced-close conditions

The [primary option-terms review](review/2026-11-10/pdf-source/review.md) identifies
long liquidation after other short losses, ADL against profitable opposing
positions, fee changes and possible alternative-asset settlement. An all-state
arithmetic payout is conditional on retaining the exact rights through exercise;
fully paid premium or account segregation alone does not prove that condition.
The source's common call/put settlement reference also remains unresolved.

Future model admission and durable risk policy must bind authoritative reference
rules, effective terms, fee units and settlement asset. Changed or ambiguous terms
must suspend new exposure and quarantine affected model claims until reviewed.
Involuntary close/ADL, unexpected asset credits and fee debt require retained
native events and position/cash reconciliation before rearm. Preserve owned
reduction and operator Stop. These are outstanding requirements, not implemented
event handling, venue eligibility or a capital guarantee. Do not encode one
document's fee numbers, campaign terms or workstation settings as runtime defaults.

## What the current code actually establishes

The September 8 [order-response binding repair](review/2026-09-08/binance-order-response-binding.md)
binds original MARKET semantics and exact query selectors at the shared Binance
client. Autonomous open/close and direct-CLI query fallback retain those semantics;
conflicting responses cannot substitute a different order before accounting.
660 distinct staged checks include accepted and rejected Spot/Futures recovery.
This does not complete direct-CLI durable/account-scope integration, native-fee
application, account qualification, explicit rearm or independent supervision.

The September 8 [acknowledgement consistency repair](review/2026-09-08/binance-acknowledgement-consistency.md)
prevents contradictory first-response totals from becoming accepted inventory
or false flatness. Autonomous and direct CLI response/query projections share
exact quantity/cash consistency checks. The reproduced false-full-close case
now preserves its lot and UNKNOWN. 495 affected checks pass. This does not
replace modeled fees with native accounting, complete direct CLI durable-intent
and submitted-identity coverage, apply recovery movements or authorize rearm.

The September 8 [terminal closing observation stage](review/2026-09-08/binance-terminal-closing-evidence.md)
retains exact scoped pending-close terminal fills and native fees without
clearing UNKNOWN or applying inventory. Explicit closing semantics preserve
opening validation and distinguish venue futures realized PnL from local lot
accounting. Both collectors share product-specific retained-field selection.
414 distinct affected staged checks include competing observations, corruption,
partial cumulative fills and actual child exit. Incremental native inventory
application, account/margin qualification, explicit rearm and CLI/Windows
recovery integration remain mandatory; observation alone cannot close them.

The September 8 [durable closing repair](review/2026-09-08/binance-durable-closing.md)
adds scoped pre-transmission UNKNOWN obligations to both active Binance close
paths in the existing execution journal. Partial/uncertain closes cannot trigger
a second order for the same lot or new exposure after restart. Other verified
owned close admission remains available. Full close recording now compares its
source lot before removal; release requires a unique persisted full trade.
422 affected offline checks include actual process exit and competing callers.
This is not terminal partial-close recovery, comprehensive raw acknowledgement
validation, native-fee accounting, explicit rearm or independent supervision.
The current float/modeled-fee adapter is retained, not promoted to native cash
truth; generic out-of-band ledger appends are not an exactly-once venue gateway.

The September 8 [paired transaction repair](review/2026-09-08/position-paired-transactions.md)
uses the existing intent DB for serialized, checksummed, recoverable publication
of both active JSON ledgers. It rejects enrolled-file drift/deletion and stale
partial-lot replacement; statistics read one pair. This is not direct-file
atomic visibility, exactly-once venue/close processing, native inventory
application, explicit rearm, complete rollback detection or power-loss proof.
384 distinct staged checks include an actual interrupted child and concurrent
writers. No actual user ledger was migrated or changed.

The December 1 [first-writer repair](review/2026-12-01/position-first-writer/review.md)
publishes a committed initial SQLite schema in one filesystem operation. It
preserves an existing journal and keeps subsequent position changes under the
same SQLite writer lock.

The September 8 [native opening observation stage](review/2026-09-08/binance-native-opening-inventory.md)
retains exact execution-derived asset and derivative movements in the existing
scoped intent database. It does not qualify account balances, apply active
positions, clear UNKNOWN, rearm or integrate CLI/Windows recovery controls.
That application must preserve native fees and transactions across the complete
open/close lifecycle; the older floating-point adapter is not silently upgraded.

The September 8 [mutation-integrity repair](review/2026-09-08/position-mutation-integrity.md)
prevents corrupt or filtered retained position rows from being overwritten as
empty state. Both ledgers are admitted before close recording starts. That
checkpoint alone did not serialize or recover the two replacements; the later
paired transaction repair above adds those participating-access guarantees.
Native-fee inventory recovery and the remaining boundaries are still mandatory.

Reviewed relevant implementations at base commit
`e8e540e0c3237ddd65c89d886a067af59cc5b791`:

| Component | Verified capability | Remaining boundary |
| --- | --- | --- |
| `polymarket_runtime_control.py` | SQLite WAL/FULL durability, integrity checks, lease ownership, ordered submission/Stop interlocks, persistent Pause/Stop | Not an independent OS process supervisor; heartbeat is not proof of useful strategy progress |
| `polymarket_autonomous_runtime.py` | Separate asynchronous safety/model services, decision timeout, gated coordinator, owned-exposure shutdown | Async tasks share a process; a blocked event loop/native call can affect multiple loops |
| `execution_lifecycle.py` | Distinguishes opening from closing; ownership, ledger, reconciliation and endpoint gates | Not proof that every venue write is isolated behind one independent gateway |
| `risk_controls.py` | Deterministic drawdown and consecutive-loss entry rejection | Not a complete cross-process, reboot-tested capital budget or model-decay controller |

The September 5 heartbeat repair prevents a worker from refreshing an expired
or materially future-dated heartbeat into a valid lease. It atomically latches
Stop, retains ownership and old heartbeat, and uses the submission interlock.
This closes a specific recovery defect. It does not implement all rows below.
Neither a controller reopen test nor a normal process exit proves power-loss or
OS-reboot recovery. Historical results remain unchanged.

## Target process and authority boundaries

The subsequent [durable opening checkpoint](review/2026-09-05/binance-durable-opening.md)
now commits UNKNOWN before autonomous Binance submission. Its exact identity,
partial-fill, interruption and entry-only lifecycle checks are implemented;
remaining recovery and caller coverage below are still required. The earlier
after-success-only description refers to the prior write-boundary checkpoint.

The [Binance write-boundary repair](review/2026-09-05/binance-write-boundary.md)
preserves valid client IDs exactly, rejects ambiguous IDs and prevents blind
transport write retries and redirects. Its offline recovery test proves a
POST-to-exact-ID-GET sequence, not durable crash recovery. The autonomous loop
still needs intent persistence before submission and explicit UNKNOWN recovery;
the current after-success position recording is insufficient for that guarantee.

```text
Operator UI / CLI --- same authenticated control contract
                         |
                 session supervisor process
                   |                 |
           strategy worker jobs   deterministic execution/risk gateway
           research / GPU jobs       |             |
           no order credentials   durable ledger   venue adapters
                                   and policy       |
                                               owned orders/fills
```

Run the user-mode supervisor only for an explicitly started application session.
Its policy and recovery state persist independently of process lifetime. This
design does not install a machine service, recurring task, startup hook or
auto-restarting helper. A small independent supervisor must observe progress
even if the model process hangs. Training and
strategy workers belong to explicitly owned, terminatable process groups. On
Windows, evaluate Job Objects with kill-on-last-handle-close, no breakaway, and
assignment before allowing worker code to run. Detect unsupported containment;
never silently run an uncontained order-capable worker. Only our child processes
may be controlled; unrelated PC work remains untouched. GPU workers get bounded
resource budgets; saturating hardware is subordinate to safety responsiveness.

The execution gateway, owned-state reconciler and emergency control path must
remain outside the strategy job being terminated. Strategy proposals carry
generation, policy/model identity, sequence and expiry; an old worker cannot
submit after replacement. Credentials belong only to the execution boundary,
with OS access restrictions, not worker IPC, logs, settings or the repository.
Job membership alone is not a credential-security sandbox.

Gate each new exposure on deterministic limits and current reconciled state.
Use one authoritative writer or provably fenced single-writer generation;
bounded queues, deadlines, admission rate limits and backpressure must prevent
order storms. Keep a separately bounded cancel/reduce path available when an
entry model is quarantined. Never let model output override a safety gate.

## Durable policy and state contract

Keep versioned, strictly validated policy separate from transactional mutable
state. Reuse existing ledgers and interlocks through adapters; do not introduce
an unrelated second source of truth. Policy changes require validation, audit
and explicit activation. Unknown fields, missing budgets, bad schema, corrupt
state, missing storage or identity mismatch must leave new exposure disabled.
Do not guess the user's eventual capital allocation or loss tolerance.

Policy must cover account/venue/asset scope, total and per-strategy risk budgets,
gross/net exposure, concentration, leverage, margin/liquidation headroom,
order size/notional/rate, price collars, daily loss and drawdown, loss streaks,
rejection/duplicate limits, market-data freshness, clock tolerance, heartbeat
and useful-progress deadlines, IPC/disk/memory budgets, cancellation/exit policy,
model-health evidence, and explicit restart/rearm authorization. Live defaults
remain disabled. Currency and percentage units must be unambiguous.

Persist at least policy/schema hashes, model version, generation/fencing token,
Stop reason and epoch, owned order/lot and intent IDs, unresolved requests,
balances and reconciled fills, session/day loss state, high-water mark,
reservations and pending exposure, and model quarantine state. Include realized
and valid conservatively marked unrealized losses without double counting;
unknown marks block fresh risk, not manufacture zero loss. Define UTC day
rollover and external cash flows explicitly; reboot cannot reset loss budgets.

Record intent durably before transmission. A timeout after venue acceptance is
UNKNOWN, not rejection: reconcile the exact client/order identity before any
retry. Restarts enter RECOVERY/PAUSED, check storage and owned venue state, and
require explicit rearming; do not blindly replay orders, replace missing state
with an empty ledger, reset a kill latch, or infer flatness from no local process.
Use transactions and durability checks; a hash alone is not protection against
an authorized attacker rewriting both data and hash. Validate backup/restore
and rollback detection without ever resetting actual owned-state obligations.

## Self-diagnosis and model degradation

Liveness must include independently observed completed-work progress, source
sequence/freshness, reconciliation progress and bounded execution latency, not
only an always-running heartbeat thread. Use monotonic deadlines within a boot;
persist boot/generation identity rather than compare monotonic clocks across
reboots. Repeated errors, stale feeds, invalid prices, unknown acknowledgements,
clock discontinuities, storage failure or loss limits latch new-risk shutdown.

Model monitoring is separate from deterministic hard loss stops. Prospectively
define calibration, after-cost decision value, fill/slippage deterioration,
feature/label drift, missing-data and out-of-distribution checks with sample
coverage, delayed-label handling, dependence and repeated-testing controls.
An unfavorable short streak alone does not statistically prove model failure;
it can still trigger a pre-agreed capital limit. Missing evidence is not health.

Quarantine blocks entries while owned-risk management continues. Retraining is
a separate candidate workflow, never automatic permission to resume. Compare
against the existing model and a feasible non-ML baseline on untouched forward
periods after all costs; include abstention, tail loss and capital usage, not
only classification accuracy. Promote only with affirmative evidence and
recorded authorization. Preserve previous models and results for reproduction.

## Delivery sequence and completion evidence

1. Repair demonstrated recovery defects and retain small regression proofs.
   Current: expired-heartbeat resurrection repaired; broader recovery unproved.
2. Inventory every order-capable caller and its actual authority/ownership path;
   define shared policy and gateway interfaces without duplicating ledgers.
3. Implement persistent policy/recovery and independent process containment,
   progress supervision, generation fencing and task-owned termination. Exercise
   actual supported OS behavior locally in isolated tests; no machine reboot,
   service installation or unrelated-process mutation during ordinary R&D.
4. Integrate both venue adapters and CLI/native controls. Verify UNKNOWN states,
   partial fills, owned-only cancellation, scope isolation and restart recovery
   in offline simulation and separately bounded non-live campaigns.
5. Integrate model-health quarantine and causal retraining/selection. Expand
   datasets only when coverage/labels answer a defined question; use the verified
   faster compatible GPU backend for substantial fits, preserving precision and
   CPU parity. Profile real bottlenecks, not repeated synthetic speed grids.
6. After the main revamp is implemented and integrated, perform the user's
   mandatory final whole-codebase, line-by-line review using the requested
   latest model available to the session; record the actual model identity
   rather than claiming a model switch that did not occur. Review, refactor and
   upgrade all code where justified by correctness, architecture, performance,
   maintainability or dependency evidence. No line may remain unchecked. Review
   historical implementations without rewriting frozen results or consumed
   sources. A forced cosmetic rewrite of every line is not this requirement.
7. After those changes, freeze a release candidate and perform the extensive
   final bug hunt below. Both final phases are mandatory and neither is satisfied
   by earlier focused tests or an inventory. Later changes invalidate the
   affected review coverage and require renewed verification before release.

## Mandatory final bug-hunting campaign

Apply the [shared codebase consistency standard](../CONTRIBUTING.md#codebase-consistency-standard)
throughout the final review/refactor. Lead with semantic understanding and
architectural judgment: trace intent, financial invariants, ownership and
failure propagation before deciding what to change. Review comments, naming,
types, logging, errors and interface language as part of each file. Automated
checks corroborate this work; mechanical uniformity and passing tests do not
substitute for it. Record justified differences rather than force unlike
contracts into a common abstraction.

The user's final-pass instruction is explicit: be exhaustive and cut no corners.
Maintain a hash-bound file and line-range coverage ledger for the complete release tree:
code, configuration, build/dependency files, vendored material, scripts, skills,
plans, documentation and interfaces. Distinguish semantic review, generated
verification, historical evidence audit and unreviewed files. Preserve historical
results; corrections are separate, source-bound adjudications. A syntax scan or
passing CI run cannot mark a file semantically reviewed.

Perform independent passes for financial accounting/payoff/fee correctness;
causal data and model validation; all write/ownership and authorization paths;
security and dependencies; concurrency/resource handling; crash/restart and
storage recovery; API/schema changes; and CLI/native rendering/action parity.
Trace end-to-end failure paths and cross-component interactions, not just
isolated functions. Use the applicable repository/security skills when those
phases actually begin; no claim of a completed security scan is made here.

Inject worker/event-loop/native/GPU hangs, worker and supervisor termination,
split-brain/stale generations, interrupted writes, disk-full/corrupt/rolled-back
state, simulated reboot/clock jumps, duplicated/reordered/lost messages, stale
market data, acceptance-before-timeout, partial/rejected cancellations, partial
fills and venue outages. Verify that unknown exposure stays unknown, no foreign
state is altered, no duplicate risk is opened, and restart cannot clear latches.
Actual reboot/power-loss and off-host recovery tests need an isolated environment
and controlled operation; simulations alone must not be reported as equivalent.

Every finding needs severity, exact source/version, reproduction, affected
paths, root cause, fix and regression evidence, or an explicit unresolved
disposition. Re-review fixes for new defects. Re-freeze changed components and
repeat impacted passes; perform the full integration/release verification at
the final candidate, not after every small edit. Any unresolved release-blocking
finding prevents real-money readiness. Zero known defects is not proof of zero
possible defects. Do not declare the whole revamp complete with an uncovered
file or an unsupported safety claim hidden behind aggregate test counts.

## External guidance and limitations

Primary sources accessed September 5, 2026; retained web-tool extractions and
selection receipts are under `review/2026-09-05/supervisor-source-*.json`.
They are rendered tool evidence, not original HTTP bodies. No source below
establishes this platform's compliance, venue eligibility or current profitability.

- [FINRA Notice 15-09](https://www.finra.org/rules-guidance/notices/15-09),
  March 26, 2015: supports change controls, quick disablement, limited pilots,
  independent testing, monitoring and reconciliation. It addresses securities
  firms and explicitly does not promise prevention of every failure. The
  architecture above is our engineering interpretation, not a legal opinion.
- [Microsoft Job Objects](https://learn.microsoft.com/lb-lu/windows/win32/procthread/job-objects),
  page updated July 14, 2025: supports process grouping and termination when the
  last handle closes with the kill-on-close flag. Handle inheritance, assignment
  failure and breakaway behavior require explicit implementation/tests.
- [CME Kill Switch](https://www.cmegroup.com/tools-information/webhelp/globex-credit-controls/Content/Kill-Switch.html),
  publication date not displayed: documents cancellation/blocking scope and
  exceptions, including closed-market periods and mass quotes. It proves no
  equivalent Binance or Polymarket feature. Source-bind each product's native
  protection and exact acknowledgement semantics before relying on it.

Terminating a local process does not cancel exchange orders. A local supervisor
cannot act while the entire PC is off. Eventual deployment therefore also needs
product-qualified venue-native protections and an independently hosted monitor
with carefully scoped authority. Network outages, gaps and venue failure can
still prevent closing or exceed a target loss bound; never describe these
controls as guaranteed capital preservation.
