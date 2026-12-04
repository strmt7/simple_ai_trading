# Runtime control storage and recovery

Runtime control binds one configured database and its submission and closing
locks to an independent enrollment file. Opening requires a ready enrollment,
matching file identities and the same store UUID committed in SQLite. An absent,
replaced or malformed resource blocks opening. Keep the enrollment and its local
file identities in the owned installation directory and out of Git.

The default enrollment filename uses the database filename and controller
namespace. When you select an independent path with `--runtime-enrollment`,
use the same path for each action. Choose a separate ordinary file on a
filesystem with stable file identities. The database, its SQLite sidecars and
both lock files are reserved for their own roles.

## First setup and legacy adoption

`polymarket-live` can inspect, enroll and recover the selected control store
using local storage only. Keep the original `--ledger` and optional
`--runtime-enrollment` path together. [Polymarket operator commands](POLYMARKET_LIVE_EXECUTION.md#operator-surface)

1. Stop the prior application through its normal controls before adopting a
   store. Retain the original ledger, enrollment if present and unresolved
   obligations. Reconcile owned exposure independently of the PID and digest.
2. Use `--action inspect-control --json` to read an existing ledger through a
   read-only connection. It returns `control_record_sha256`, the enrollment
   state and store ID when available, and `new_exposure_authorized: false`.
   A missing or corrupt ledger is an inspection error. Use this action to
   obtain the original digest without running legacy schema migration.
3. Use `--action enroll-control` to create a deliberately new namespace.
   To adopt an existing control row, pass the inspected digest through
   `--expected-control-record-sha256`. Adoption preserves the row's authority
   and Stop history. The normal verified snapshot can migrate a supported
   legacy pause schema. A ready enrollment already binds the original store.
4. A new namespace starts paused in `stop_requested` at Stop epoch 1.
   Reconcile owned exposure and complete Stop before acquiring a run lease.
   Opening requires current account, model, and lifecycle admission.

Binance uses `BinanceRuntimeControl.provision_storage`, `inspect_storage` and
`recover_storage_enrollment` in its own namespace. Follow the dedicated Spot
operator flow where it applies. [Spot storage setup](SPOT_ROUNDTRIP.md#execution-storage-setup)

## Interrupted enrollment

Enrollment writes a prepared marker, commits the store UUID and control
namespace in SQLite, then replaces the marker with its ready state. Opening
stays blocked while the marker is prepared.

1. Keep the prepared marker and original files. Use `inspect-control` to obtain
   the prepared `enrollment_store_id` and the stored `control_record_sha256`.
2. Use `--action recover-control-enrollment` with
   `--expected-control-store-id` and `--expected-control-record-sha256`.
   Recovery verifies both original interlocks, the database's committed UUID
   and the exact durable row before finalizing the marker. It preserves current
   Stop, ownership and other obligations.
3. If an exit occurred before the database commit, or the files or digest now
   differ, leave opening blocked. Preserve the prepared record and restore the
   original enrolled files where possible. Verified relocation still requires
   a dedicated migration procedure.

## Ordinary owned Binance orders

The shared `submit_durable_open` gateway, used by ordinary CLI and autonomous
owned-position entry, requires an already enrolled controller, a current running
lease and an independently enrolled execution journal. It never acquires a
lease, clears Stop or provisions missing storage. Its default controller is
`binance_runtime_control.sqlite3` beside the position store; the caller supplies
the existing lease through `SIMPLE_AI_TRADING_BINANCE_RUNTIME_LEASE`. Keep that
value private and never put it in logs, commands committed to Git, or evidence.

Programmatic callers can instead pass a `RuntimeLeaseInterlock` with their
configured `BinanceRuntimeControl`, plus `execution_enrollment_path` when using a
custom execution marker. Set up or adopt that exact journal with
`BinanceExecutionStorage` while the controller is ownerless, paused and Stop is
latched. The [Spot storage actions](SPOT_ROUNDTRIP.md#execution-storage-setup)
provide the Spot operator flow; they do not provision a futures account. A
supervisor must reconcile real obligations before completing Stop and must own
lease heartbeat and teardown. The gateway borrows that authority; it does not
create an independent supervisor or infer flat exposure from local metadata.

Opening admission holds the existing runtime submission guard through UNKNOWN
precommit, dispatch, acknowledgement validation and durable inventory completion.
It captures the lease's Pause epoch before checking execution storage. A Pause
and Resume before reservation require a fresh call. The SDK gate checks the
same epoch immediately before transmission.
It rechecks controller and journal authority before dispatch and never recreates
a missing execution journal. Interrupted or ambiguous execution retains the
existing reconciliation barrier. Signed uses of the legacy nondurable position
helpers are rejected; paper uses keep their existing behavior.

When inference returns or raises, the loop checks for Stop before processing
the decision or scheduling a retry. An observed Stop goes directly to the
original owned reduction and bypasses the running heartbeat for that decision.
With the CPU backend selected for a signed session, the normal strategy computes
candle features and scores the model in an owned process. It only uses candles
that closed by the start of the fetch. The parent checks Stop during both
requests and can reach owned reduction while the child is blocked, then reap it.
On standard direct Spot and USD-M connections, the worker also reads candle
and fallback-price data within the selected product, origin, symbol and
interval. The parent retains the Binance client's pacing and retry handling.
After Stop interrupts a decision, the provisional close can use the last
known mark or the owned entry basis. The terminal fill determines the recorded
exit price. Configured transports and optional external inputs still need
independent acceptance. [USD-M observation verification](review/2026-12-02/binance-owned-usdm-observations/evidence.json)

Noncreating access continues through native position accounting and close
completion, including after a valid acknowledgement. Loss during or after
dispatch must not bootstrap an empty replacement journal. Ordinary Spot opening
and closing writers check the acknowledgement's order and trade IDs against
recorded legs of the same symbol in the ledger transaction. A conflict preserves
the position pair and leaves the intent pending for reconciliation. The generic
position and journal APIs retain creation for setup and paper callers. If
accounting already committed before completion fails, its receipt can remain
in the JSON pair. Preserve available
original obligations and reconcile the actual venue state; failure is not proof
that an order was absent. Never re-enroll simply to make the next order proceed.

`submit_durable_close` uses the separate enrolled closing lock around the entire
owned close attempt. Persisted Stop, loss of the opening marker, or loss of the
controller database does not itself disable this reduction path. Lost closing
serialization still rejects the attempt; closing still needs the original owned
inventory, scope and exact acknowledgement. These are local synthetic-path
verification results, not authority to trade or proof of venue execution.

After an ambiguous ordinary Spot submission, a usable exact status response
without inline fills now receives one bound order-trade-page collection. The
same helper serves paired Spot recovery. Scope, order/side, cumulative cash and
quantity, and native commissions must reconcile; incomplete or advancing pages
retain uncertainty. The order is never resubmitted. This is in-flight receipt
recovery, not automatic application/rearm of historical terminal observations.
See the [source-bound repair](review/2026-11-10/spot-response-receipts/review.md).

Signed close accounting [preserves positive residuals](review/2026-11-11/signed-residual/review.md)
without a full-close epsilon, including futures and legacy Spot. An oversell or
remainder that cannot be represented exactly rejects before paired-store mutation.
This preserves the original UNKNOWN obligation; it does not apply retained terminal
observations or establish that a residual meets native filters or available cash.

### Select the original session directory

`autonomous` accepts `--data-dir` on Start, status, Pause, Resume and Stop.
Select the same absolute directory when operating from a second installation
or working directory. The selected directory holds the legacy control,
heartbeat, log, position pair, paper journal and enrolled Binance authority.
Start still selects its model through `--model`.

```text
simple-ai-trading autonomous status --data-dir "<original-autonomous-directory>"
simple-ai-trading autonomous stop --data-dir "<original-autonomous-directory>"
```

Status reports the selected directory and any enrolled Binance controller it
can verify, even when the legacy state is missing. An unobserved explicit
profile returns an error without creating state. Stop uses the original
enrolled authority and leaves unresolved work visible. These operator commands
can run while model imports are unavailable. A malformed legacy state reports
an unavailable local status while the enrolled controller remains readable
and can latch Stop. The installed CLI resolves the default `data/autonomous`
relative to its working directory. When an enrolled controller is present,
status reports its state even when the default directory was selected.

Paper Stop saves the local request before reading the position pair.
When the Binance controller has latched Stop, the command includes the
durable epoch even if the local state file could not be saved. If the
local state file is the only Stop authority, a failed write returns
an unavailable response. A pending local Stop blocks Pause, Resume and
new worker startup. Upgraded local writers serialize their state checks and
replacements with the same profile interlock beside `state.json`. Keep that
interlock with the selected profile. If a command reports that it could not
write the marker, read its result and check status before retrying. An enrolled
native Stop remains independently authoritative. The local marker has a 64 KiB
encoded size limit. Status reports malformed or oversized marker data as
unavailable. Pause, Resume and startup preserve an unreadable original marker.
Stop can still record a protective request in that profile.

Local Pause and Resume compare the original marker before publishing
their result. Stop completion compares the exact marker written when
Stop began. Each new write gets a unique revision, including in a
mode-less profile. A command that reports changed control preserves
the newer marker. Use status to inspect its current state and any
separately reported durable Binance result.
[Competing local controls](review/2026-12-02/runtime-architecture/review.md#preserve-competing-legacy-autonomous-control)

Worker startup carries the marker observed at the command entry point
through preparation and reconciliation. The transition to `RUNNING`
requires that marker under the write interlock. A Stop that starts and
completes during startup still blocks that attempt.
[Worker startup verification](review/2026-12-02/runtime-architecture/review.md#preserve-stop-during-autonomous-worker-startup)

During shutdown, the worker compares its last observed marker before
publishing a terminal state. If another action replaced it or the
file became unavailable, the CLI reports the control result and leaves
the current marker as found.
[Worker shutdown verification](review/2026-12-02/runtime-architecture/review.md#preserve-operator-control-during-worker-shutdown)

The Binance autonomous paper worker records a new control revision at each
state change. It checks that revision after inference and again under the local
interlock after the book read, before creating a paper order intent. A Pause
followed by Resume requires a new proposal even if both changes occur in the
same millisecond. Loss of the paper marker ends the worker with
`local-control-unavailable`. The worker preserves the missing or unqualified
marker for inspection. Owned reductions and the signed execution controller
retain their existing authorities.
[Paper admission and marker verification](review/2026-12-02/runtime-architecture/review.md#binance-paper-admission-and-bounded-local-markers)
[Local Stop ordering](review/2026-12-02/runtime-architecture/review.md#local-stop-ordering-and-position-inspection) · [Stop authority and marker verification](review/2026-12-02/runtime-architecture/review.md#shared-model-deadlines-and-verified-stop-reporting)

An ownerless paper Stop also verifies the original journal before reporting
`STOPPED`. Pending journal intents, positive inventory and unavailable journal
evidence keep the profile in `STOPPING` even when the open position list is
empty. The operator can inspect the original journal after the writer exits.
[Paper journal and terminal Stop evidence](review/2026-12-02/runtime-architecture/review.md#paper-journal-integrity-and-terminal-stop)

On Windows, the native app can bind an existing directory at launch.

```text
run-gui.cmd --data-dir "<absolute-original-autonomous-directory>"
```

The activity log shows that directory. Native Start, status, Pause, Resume,
Stop, positions and reconciliation use it. The installed entry point also
passes it to exact order recovery, the capital policy command and Spot
roundtrip. The direct loop uses the same position store, and the coordinator
receives the same position root. A conflicting command argument returns an
error before the operation. Reconciliation writes its default report inside
the selected profile. Explicit report paths remain available.

#### Use the same profile in the plain shell

```text
simple-ai-trading shell --data-dir "<absolute-original-autonomous-directory>"
```

Confirm the selected directory with `/status`. The `/positions` and `/stats`
commands read the selected position pair. `/auto status`, `/auto pause`,
`/auto resume` and `/auto stop` use the installed autonomous commands and
show their result. A conflicting command directory is rejected before any
operation. Check the durable Stop epoch and reconcile outstanding work after
the request. Use `autonomous start --help` for the worker's supported
execution modes and options. [Terminal startup](../README.md#local-diagnostics-and-profile-selection)

### Inspect a retained paper close

After the original paper writer exits, read the selected profile with
`simple-ai-trading positions --data-dir "<original-autonomous-directory>" --paper-recovery spot`.
Choose `futures` for a futures paper profile. The command opens the existing
paper database read-only and compares its retained inventory with the original
position pair. It reports `consistent`, `retained_close_evidence` or `unavailable`.
Scoped reconciliation checks for closing intents or settlements from a different
venue that refer to the selected inventory. A mismatch keeps that inventory
unavailable for further action. An unavailable report exits with status 2.
A pending paired replacement is
reported as `position_recovery_pending` and inspection leaves it untouched.

A retained close includes the opening and closing intent IDs, the committed
event SHA-256, its filled quantity and execution timestamp, and the SHA-256
of the open and closed projection bytes. Retain the report together with the
original profile. Inspection does not make book requests or apply a fill.
[Paper recovery implementation](RELEASE_IMPLEMENTATION_GUIDE.md#paper-close-projection-recovery)

### Apply a reviewed paper close

Start with the exact report from the original profile. Keep the paper profile
stopped and use the reviewed child intent and both SHA-256 digests.

```text
simple-ai-trading recover-paper-close --apply --data-dir "<original-profile>" --market spot --close-intent-id "<reviewed-close>" --expected-position-pair-sha256 "<reviewed-position-pair>" --expected-event-sha256 "<reviewed-event>"
```

The command returns `applied` when it saves the reviewed fill or
`already_applied` after verifying the existing ledger entry. New
receipts bind its position identity, quantities, prices, fees and PnL.
For an older receipt, recovery checks the retained fill, opening price
and recorded cash arithmetic.
Before a new projection, recovery checks the local entry price and
remaining entry fees against the opening fill. The same check runs before
a regular paper close reads its next book. A mismatch retains the
original records for reconciliation.
[Opening basis verification](review/2026-12-02/runtime-architecture/review.md#qualify-the-retained-binance-paper-opening-basis)

An unavailable response exits with status 2. A different event, changed
position pair, unresolved signed obligation or missing paper Stop
retains the original close for reconciliation. The original paper journal
is held read-only throughout application.

Before publishing the pair, recovery compares the paper Stop marker with
the one it observed at the start of the review. It holds the same local
interlock as other marker writers through publication. Resume followed
by another Stop, or a refreshed Stop marker, requires a fresh review.
Derived learning feedback is refreshed after the interlock is released.
[Paper Stop verification](review/2026-12-02/runtime-architecture/review.md#hold-the-paper-stop-marker-through-close-recovery)

After an interrupted paired replacement, the read-only report identifies
`position_recovery_pending`. Issue Stop against the same profile to let
the paired writer replay the committed replacement. Then repeat the exact
application request to verify its receipt. A partial close can leave the
profile in `STOPPING` while open inventory remains.
[Position transaction contract](../src/simple_ai_trading/position_transactions.py)

## Retained closing application

The [terminal application checkpoint](review/2026-11-11/terminal-application/review.md)
adds a programmatic API for existing receipt-backed Spot closes. It does not
construct a client, request credentials or query an account. Independently
authorized read-only collection must already have retained the exact terminal
order and complete native fills in the original scoped journal.

`closing_recovery_sha256(store, scope=scope, client_id=client_id)` inspects that
record without mutating ledgers. Supply its digest as `expected_recovery_sha256`
to `apply_closing_recovery`, together with the same store, scope, client ID,
Binance control and any explicit `execution_enrollment_path`. The Spot-specific
`apply_spot_closing_recovery` entry point also accepts receipt-backed Spot closes.
Select the original stored scope.

Application requires ready original execution enrollment and ownerless, paused,
Stop-latched control. End the owned session normally before recovery. If its
owner or lease remains unresolved, preserve that state; do not declare exposure
flat, erase ownership, delete guards or provision another namespace to pass this
gate. Latching Stop on an already ownerless controller is local control, not an
account-flatness or rearm declaration.

The applier replaces a matching partial ledger projection with its verified
cumulative terminal projection and atomically records its application and resolved
intent through the existing paired redo. Zero execution leaves the owned lot
unchanged. Prior fill IDs and native cash/fee evidence must reconcile. Unsupported
fees, products, missing lineage, changed inventory and unrepresentable residuals
reject. Before applying a Spot close, the writer checks order and trade IDs
against recorded entry and close legs for the same Spot symbol. Only the matching
partial close can contribute prior fills. A conflict leaves the intent UNKNOWN.
The close projection checks the original position ID, symbol, market and side
before calculating a residual. A close with a native order identity must
also match the position's execution mode.
Both ordinary dispatch and owned-close serialization remain held during
application. No Stop completion, lease acquisition, account mutation or new order
occurs. Later owned closes use unconsumed journal identities, including after a
zero-fill cancellation.

For one-way USD-M reduce-only orders, application requires exact zero-fill
terminal evidence, the original owned lot, and an empty ledger projection for
the selected close. The application stores a receipt and resolves that intent
in the same SQLite transaction. Its response reports
`close_intent_resolved=true` and `inventory_applied=false`. A filled USD-M order
remains UNKNOWN pending asset-qualified cash and owned-lot accounting.

After a successful commit, the application returns the recorded receipt.
The learning refresh reserves the published position generation while it
updates the derived report. A prepared replacement remains pending and the
refresh reports a warning. Once ordinary recovery publishes the replacement,
an exact repeat can refresh the report with the same application receipt.
Verify current balances or flatness separately before rearm. Guided native
forms, broader product application and explicit rearm remain unfinished.

### Recover a pending opening

Use the existing owned execution directory to inspect its original opening
request and any retained terminal receipt. Installed inspection runs without
the strategy or model modules.

```text
simple-ai-trading recover-open --data-dir "<existing-owned-directory>" --json
```

The result includes the original execution scope digest, client ID and request
digest. When evidence exists, it includes the retained receipt digest and
terminal observation. The Windows Expert Commands list offers `recover-open`
in Risk under Owned opening recovery. [Verification](review/2026-12-01/local-opening-inspection/review.md)

An explicitly authorized account read can collect terminal evidence for that
opening while control is ownerless, paused and Stop-latched.

```text
simple-ai-trading recover-open --data-dir "<existing-owned-directory>" --action collect --expected-scope-sha256 "<inspected-scope>" --expected-request-sha256 "<inspected-request>" --json
```

The opening collection uses one exact order read and at most one matching trade
page. It checks the original request before loading private configuration and
again before dispatch. Cached evidence is available locally. Collection retains
UNKNOWN and the existing Stop state for later reconciliation.
[Opening collection verification](review/2026-12-01/stopped-opening-collection/review.md)

If local storage becomes unavailable after a read, the command preserves the
observed order and trade read states and reports `collection_outcome: unknown`.
When retention is unconfirmed, `retained_evidence` is null. Inspect the same
original journal to verify any committed receipt and obtain its digest.
[Failure verification](review/2026-12-02/runtime-architecture/review.md#bounded-shadow-audit-and-recovery-errors)

Apply exact terminal evidence under the same ownerless Stop and original
execution enrollment. Use the client ID, scope digest and recovery digest
returned by inspection.

```text
simple-ai-trading recover-open --data-dir "<existing-owned-directory>" --action apply --client-order-id "<owned-opening-id>" --expected-scope-sha256 "<inspected-scope>" --expected-recovery-sha256 "<inspected-receipt>" --json
```

Application records the receipt and resolves the intent in one writer
transaction under the latched Stop. The response includes
`opening_intent_resolved=true`. A zero-fill result reports
`inventory_applied=false` and preserves any existing inventory. The first
zero-fill application can initialize an empty projection when there is no
prior live opening history.

A terminal Spot BUY with positive execution and complete native fees in base
or quote reports `inventory_applied=true`, the exchange order ID and net
owned quantity. `FILLED` must match the requested quantity. `CANCELED`,
`EXPIRED`, and `EXPIRED_IN_MATCH` require a strictly smaller positive fill,
the original quantity, exact quote cash and every trade ID. Only the executed
inventory becomes an owned lot. The terminal remainder is resolved in the
journal. An active `PARTIALLY_FILLED` order stays pending.

The lot keeps its original client ID and risk template, gross fill, native
fees and exact quote cash. If the same lot was already published before the
original acknowledgement failed, its complete trade IDs and cash must match,
and its bytes are preserved. The same check as the ordinary Spot opening writer
rejects an exchange order or fill ID already recorded on another entry or exit
leg of that symbol. Filled USD-M openings, unrepresentable net
amounts, conflicting local lots and unvalued third-asset fees require
separate reconciliation.

After an uncertain application, inspect the same `--client-order-id` to see
whether its receipt committed. An `application_outcome` of `unknown`
leaves the post-attempt intent and application fields null. Inspection leaves
the position files untouched. Repeating application with the same digests
completes pending publication and returns the original application result
after a later close.
[Zero-fill verification](review/2026-12-01/zero-fill-opening-application/review.md) · [Terminal Spot verification](review/2026-12-01/terminal-spot-opening-application/evidence.json)
[Stop and inventory verification](review/2026-12-01/legacy-stop-obligations/review.md)

Collection reports the original client ID and receipt when an intervening
local application resolves the opening before the final inspection. The
collection response can therefore observe a committed application while
its own `application_outcome` remains `not_requested`.

### Local operator command

The native Overview's Reconciliation row and `status --compact` distinguish
pending journal obligations from the number of open position records. One
read-only snapshot reports `pending_openings`, `pending_closes` and
`pending_roundtrips`. Concurrent obligations in different categories appear as
Multiple pending in the native Overview. Missing or unreadable journals report
unavailable counts. The row describes the configured local journal. Account and
exposure reconciliation require their own evidence.
Compact status leaves a prepared position replacement pending. Execution storage
adoption also leaves that replacement to normal position recovery and requires
the resulting applied snapshot. [Verification](review/2026-12-01/read-only-position-status/review.md)

Compact status reads existing durable Binance control in the default
profile as well as an explicitly selected profile. A latched live Stop
appears as stopping or stopped according to its reconciliation state.
For paper execution, an ownerless retained live Stop leaves the running
paper status visible.
[Default profile status verification](review/2026-12-02/runtime-architecture/review.md#read-durable-stop-in-the-default-status-profile)

With no durable runtime state, an empty default profile reports stopped
and a damaged marker reports unknown. For an active session, compact
status accepts a timestamped AI heartbeat at or after the retained
control marker and the live worker start, through the current time.
Invalid clocks leave AI assist gated. A legacy heartbeat without a
timestamp retains its recorded status.
[Heartbeat verification](review/2026-12-02/runtime-architecture/review.md#qualify-the-compact-status-heartbeat)

Local configuration status and CPU compute can run from the locked base
installation. If the profile has a known setting it cannot validate, the
operator commands report that configuration is unavailable and preserve
the saved profile. An explicit compute change takes effect after a
successful write. An unreadable existing runtime file prevents compute
selection from saving. Keep that file for recovery.
[Diagnostics and file publication](review/2026-12-02/runtime-architecture/review.md#base-operator-diagnostics-and-configuration-writes)

`positions --stats` takes the position table and totals from one fenced
generation of the selected profile. The CLI and shell show realized amounts
in their recorded USDC or USDT units. Records with an unqualified quote
contribute counts while their monetary totals remain unavailable. Unreadable
position projections produce an unavailable response in reports and local
close checks. When the journal has a committed pair awaiting publication,
`positions`, `positions --stats`, `positions --learning`, the shell reports
and local `close` checks return `Position recovery is pending` and retain the
original transaction and projections. Follow the selected profile's recovery
procedure before interpreting its inventory. The installed reporting and local
close routes run independently of strategy startup. [Installed report comparison](review/2026-12-02/runtime-architecture/review.md#qualified-quote-units-and-unreadable-position-reports)

Programmatic reports use `load_reporting_snapshot` or
`load_snapshot_with_learning` to preserve a pending position replacement.
`load_snapshot` and `load_ledger` can finish a committed replacement.
`snapshot_from_transaction` decodes the caller's already selected pair.
[Position storage contracts](../src/simple_ai_trading/positions.py)

When the closed ledger is missing and retained learning feedback indicates a
previous ledger or cannot establish an empty history, `positions --stats`
and shell `/stats` report that the ledger is unavailable. The open-position
list remains available when its own ledger is readable. Keep the retained
feedback and recover the original closed ledger before rebuilding statistics
or learning feedback.
[Retained local evidence](review/2026-12-02/runtime-architecture/review.md#retained-profile-evidence-and-close-quantities)

An ordinary recorded close can complete when its derived learning file
cannot be written. Use the retained position pair and resolved intent to
verify the close. `positions --learning` can rebuild derived feedback from the
verified closed ledger. It reserves the inspected journal generation during
that update and leaves any pending position replacement untouched.
[Recorded close and feedback behavior](review/2026-12-02/runtime-architecture/review.md#bounded-local-recovery-and-model-provider-exchanges)

Position storage validates the numeric type and finite range of required
cash values before publishing a change. A Boolean cash entry makes the
selected monetary projection unavailable. If individually valid amounts
exceed the representable range in aggregate, the report preserves the
quote asset and row counts while marking the monetary totals unavailable.
[Typed cash verification](review/2026-12-02/runtime-architecture/review.md#typed-cash-values-in-the-position-ledger)

`positions --learning` uses that same position generation. The derived
feedback records a digest of the closed ledger and the recognized quote
asset when the reviewed trades share one. Reusing an existing sidecar
requires all report values to agree with the selected closed ledger.
An explicit archived report must also have unique JSON fields and a valid
win rate. The coordinator displays an
unavailable learning heartbeat alongside its other checks. Its text and
JSON forms run independently of the strategy handlers. Model Lab reads the
verified closed ledger when it selects the default profile. Selecting an
archived sidecar explicitly reads that report for review.
[Closed ledger verification](review/2026-12-02/runtime-architecture/review.md#closed-ledger-evidence-for-operator-and-model-review)

The [operator workflow](review/2026-11-11/recovery-workflow/review.md) inspects an
unresolved original request and any retained evidence without credentials or
account data. The installed inspection and listing commands run without the
strategy or model modules. Terminal evidence need not exist yet:

```text
simple-ai-trading recover-close --data-dir "<existing-owned-directory>" --client-order-id "<exact-owned-close-id>" --json
```

Use `--list-pending` in place of `--client-order-id` to find unresolved close
IDs in the existing journal. Listing reads one local snapshot. Each page
contains up to 64 IDs in client-ID order. Pass any returned
`next_after_client_order_id` as `--after-client-order-id` to request the next
page. A continuation seeks directly past that ID using the existing journal
index. Inspect a selected ID to validate its request and obtain the digests
needed for collection or application.
[Pagination verification](review/2026-12-02/runtime-architecture/review.md#indexed-continuation-for-pending-closes)

Inspection is the default and does not publish pending redo. Its
`execution_scope_sha256` identifies the original stored endpoint/product/key scope;
`request_sha256` identifies the original request; `recovery_sha256` identifies
retained terminal evidence, or is null when absent. It also distinguishes
local intent state from a committed application receipt. Neither is current-account
or flat-exposure proof, and application admission is explicitly unchecked.
The selected intent and its receipt are read in one journal snapshot.
[Exact lookup verification](review/2026-12-02/runtime-architecture/review.md#exact-close-lookup-from-one-journal-snapshot)
When retained fills are available, `terminal_observation` reports the status,
executed quantity, quote amount and commissions in their own assets. USD-M
observations show the venue-reported realized PnL and the margin asset when
every fill reported the same asset. When every commission also uses that
asset, `futures_order_net` gives the exact reported PnL after order commission.
Read `asset`, `amount` and `scope` together. The field is absent for zero fills,
incomplete asset evidence or cross-asset fees. Funding, attributable account
cash and owned lot application require separate evidence.
[USD-M evidence and cash requirements](review/2026-12-01/usdm-terminal-cash-evidence/review.md)

For a filled USD-M close, JSON may also include `futures_opening_receipt`
within `terminal_observation`. It reports the matched original opening IDs,
digests, recorded side, native filled and quote quantities, and the reported
margin asset when available. If the original receipt is missing or fails the
match, the close observation remains available and omits the opening field. This
evidence identifies the original opening. Cumulative lot accounting, income
attribution and application admission are separate checks.
[Original USD-M opening verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#match-the-original-opening-receipt)

A matched opening also yields `futures_opening_allocation`. It divides the
close's executed quantity by the original filled quantity and uses that
proportion to allocate the opening's gross quote quantity and each signed
commission. Fractions use string `numerator` and `denominator` fields.
Keep each commission in its original asset. Reconcile cumulative lot
consumption and independent income before using these amounts for application.
[Exact allocation verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#allocate-original-opening-amounts)

When the original receipt and local terminal order chain agree,
`futures_lot_history` reports prior executed quantity and what would
remain after the selected terminal close. The report includes remaining
quantity, opening quote amount and opening commission by asset as
exact fractions. Each preceding order must be recorded in the same lot
with its terminal receipt. A zero-fill order contributes zero quantity.
`history_sha256` identifies the enrolled scope, opening receipt and
chronological close receipts used for the report.
An order proven to start after the selected order ended does not affect
the selected residual. Inspection checks at most 64 other intents for
the lot. It omits this field when history is incomplete or conflicting
and still reports the selected receipt. Verify ledger application and
account cash separately.
[Retained lot history verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#reconcile-the-local-terminal-lot-history)

When both retained receipts report the recognized quote asset as margin,
the allocation also includes `realized_pnl_comparison`. It compares the
gross amount implied by the matched orders with the venue-reported gross
amount using exact fractions. Both amounts precede commission and funding.
[Gross USD-M comparison](review/2026-12-01/usdm-terminal-cash-evidence/review.md#compare-reported-gross-pnl)

When the gross comparison agrees, `futures_cash_before_funding` reports
the gross realized PnL less the closing commissions and the allocated
opening commissions. Its `amounts_by_asset` preserves signed exact
fractions. A fee paid in another asset stays in that asset, and a rebate
adds to the amount. The report omits this field when the gross comparison
is unavailable or disagrees. Reconcile funding, cumulative lot
consumption and independent cash evidence before applying a filled close.
[USD-M cash component verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#compare-cash-components-before-funding)

To compare a local income export with one retained filled USD-M close,
include `--income-evidence` in the inspection command.

```text
simple-ai-trading recover-close --data-dir "<existing-owned-directory>" --client-order-id "<exact-owned-close-id>" --income-evidence "<local-income-evidence.json>" --json
```

For closing income, use a UTF-8 JSON object with `schema_version` set to `1`,
`execution_scope_sha256` and `recovery_sha256` copied from the same
close inspection, and the original rows in an `income` list. Each row
supplies `symbol`, `incomeType`, `asset`, the signed decimal
`income` string, `tranId`, and millisecond `time`. Include `tradeId`
when the source provides it. The file limit is 2 MiB and 4,000 rows.

`income_reconciliation` compares closing commissions and realized PnL
by native trade ID. It reports the input digest, exact amounts by asset
and type, missing nonzero entries, and unattributed entries such as funding
or a row without a trade ID. Duplicate identities or conflicting amounts
block the comparison. A matched result describes consistency with the
supplied file. Independent cash provenance, cumulative lot allocation
and application admission remain separate checks.
[Local income verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#compare-supplied-closing-income)

To compare the original opening commissions as well, use `schema_version`
`2` and include `opening_recovery_sha256` from the matched
`futures_opening_receipt`. Include both orders' income rows in the same
list. The `opening_commissions` section reports matched amounts by
asset and missing nonzero opening fees separately from closing income.
It covers the full original opening. For a partial close, the proportional
allocation remains available in `futures_opening_allocation`.
Version 2 also reports `unattributed_groups` with the reason, income type,
asset, row count and exact signed total for each group. Reasons identify
an absent symbol, a different symbol, an absent trade ID or an unmatched
trade and income-type pair. Use this report to locate gaps in the supplied
evidence. The groups remain outside the matched amounts.
[Paired income verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#compare-original-opening-commissions)

To check income for earlier reductions under the same opening, use
`schema_version` `3`, keep the version 2 fields and add `history_sha256`
from `terminal_observation.futures_lot_history`. Include the opening
commission and exact trade-linked income for all reductions through
the selected close. A zero-fill attempt contributes no income rows.
The report adds `prior_closing_income` with the history digest, exact
amounts by asset and type, and matched and missing counts. The existing
closing totals still describe the selected close. Missing or changed
history blocks the comparison. Independent cash provenance
and funding attribution remain release checks.
[Lot income verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#compare-income-across-retained-reductions)

For same-symbol `FUNDING_FEE` rows, version 3 adds `funding_timing`.
Each entry identifies the one-based row in the supplied `income` list
and compares its reported time with retained opening and closing fills.
It gives the local quantity after the first opening fill and between
execution boundaries, including a partial opening and zero after a full
reduction. Timestamps before the first fill, at a fill or opening-terminal
boundary, and after the selected terminal close have a null quantity.
Use the timing alongside account funding evidence. These rows remain
unattributed.
[Funding timing verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#place-reported-funding-times-against-retained-fills)

To validate the supplied export interval, use `schema_version` `4` with
the version 3 bindings and an `income_window` object containing
`start_time_ms` and `end_time_ms`. Use the original export's inclusive
integer millisecond bounds. The interval must start at or before the
opening order's creation and end at or after the selected closing
order's terminal update. The initial local inspection provides those two
endpoints in `terminal_observation.futures_lot_history.required_income_window`
and in the plain-text output when the chain qualifies. Every supplied
income row must fall inside the declared interval. The result records the checked bounds in
`supplied_income_window`. The plain-text inspection prints the same start
and end values in milliseconds. Verify the original export's provenance
and coverage before relying on its cash evidence.
[Income window verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#bind-the-supplied-income-window)

Application checks the selected evidence digest and the retained close's
cash prerequisites in its writer transaction before it can finish publishing
a previously committed ledger pair. A stale digest, a Spot close without
its native opening cash receipt, or a filled USD-M close awaiting qualified
cash and lot accounting leaves the interrupted projections untouched.
An already recorded opening or close also needs its matching application
receipt before a recovery retry can publish the pair.
[Crash recovery verification](review/2026-12-01/close-application-digest-fence/review.md)

Collection is a separate authenticated read: select `--action collect` and pass
the inspected values as `--expected-scope-sha256` and `--expected-request-sha256`.
Optional `--read-timeout-seconds` selects a 1–60 second shared read deadline
(default 20). Existing control/execution enrollment and ownerless Stop are
required before current private configuration is loaded. Its actual endpoint,
product and API-key scope must match the original request. No key/secret argument,
prompt, order submission, account-wide query, automatic application or rearm exists.
This command must be run only with separate authority for that account read.

Already retained evidence is validated locally without credential loading or a
reader child. This rule applies to opening and closing collection. If a cached
receipt becomes unavailable after inspection, the attempt ends locally.
Before reporting collection success, both commands verify that a fresh local
snapshot still contains the terminal evidence returned by the collector for
the original request. If another receipt replaces it or a receipt that appeared
during collection subsequently disappears, the outcome is `unknown`. This
also covers a retained opening receipt that disappears during the guarded
local lookup, before any venue read.
The response preserves `retained_evidence_at_inspection` and sets
`retained_evidence`, `recovery_sha256` and `terminal_observation` to null
until another inspection verifies the receipt.

`collection_outcome` distinguishes cached and newly retained evidence.
A fresh collection rejected before a cached lookup or venue read starts
reports `not_started`. An interrupted lookup, attempted venue read or
collector completion that the command cannot verify reports `unknown`.
Inspect the local journal before another explicit read after an unknown outcome.
`order_read_state` and `trades_read_state` distinguish not started, attempted
and response received. `account_queried` is false before a read attempt,
null when only an attempt is known, and true after a response. Verify receipt
retention and application separately using the same original client order ID.
[Cached collection verification](review/2026-12-02/runtime-architecture/review.md#cached-collections-after-receipt-loss) · [Receipt readback verification](review/2026-12-02/runtime-architecture/review.md#collection-receipt-readback)

To apply, use the same directory/client selection with `--action apply` and pass
those exact values through `--expected-scope-sha256` and
`--expected-recovery-sha256`. Optional `--runtime-control`, `--runtime-enrollment`
and `--execution-enrollment` select existing configured resources. There is no
prompt, implicit setup, account call or rearm. Error exit 2 after application
entry can mean a committed operation. When `application_outcome` is `unknown`,
`local_intent_state` and `application_recorded` are null. Inspect the same
client order ID and retry only the local application.
[Interruption verification](review/2026-12-02/runtime-architecture/review.md#opening-and-closing-operator-results-after-interruption)

The generated native expert dropdown registers `recover-close` under Risk's
Owned close recovery group. Its required selection and apply hashes use Extra
Flags. Missing arguments fail parsing; the default does not apply anything.
The expert command includes explicit collection; guided native forms remain open.

### Bounded programmatic collection

The [stopped collection boundary](review/2026-11-11/close-collection/review.md)
provides a separate authenticated read API. Inspect the original unresolved
request with `closing_collection_sha256(store, scope=scope, client_id=client_id)`.
Pass its exact digest to `collect_stopped_closing_recovery` through
`expected_request_sha256`, together with that original scope, store, client ID,
matching Binance controller and explicitly supplied HMAC credentials. An optional
`execution_enrollment_path` selects the existing enrollment. It never retrieves
credentials from logs/history or grants account authority merely because a local
request exists. Do not place keys or secrets in command arguments.

The existing execution enrollment must be ready, and control must be ownerless,
paused and Stop-latched. One scoped order read and at most one matching trade
page share a bounded response deadline in a hidden owned worker. Exact terminal
fills and native cash must reconcile before retention. Cached evidence causes no
account refresh. Missing prerequisites or ambiguous responses preserve the
unresolved obligation. No order, application, Stop completion or rearm follows.
The recovery worker uses the HTTP runtime included in the base installation.
The API also accepts a lazy `credential_provider` instead of explicit credential
strings. It calls that provider only after local admission and when new evidence
is required. Optional fresh
`RecoveryReadProgress` records conservative read states independently of retention.
The inspected request digest is checked again by the collector before any order
read. Storage is reverified after private configuration loading and after
collection. The current CLI and generated native expert command use this API.

## Scope and remaining work

Owned closing retains its separate enrolled lock and can serialize even when
the control database or opening record is unavailable. A configured custom
enrollment is reused through the coordinator's actual runtime interlock. Missing
or replaced close serialization is rejected rather than split into a new lock
domain. The guard supplies neither missing owned-position data nor authority to
cancel foreign orders. Unenrolled legacy storage needs explicit adoption.

The guard detects enrolled file/namespace loss and ordinary replacement. It does
not detect all in-place valid rollback, authenticate against an actor able to
rewrite every local authority file, preempt a frozen native process, or prove
reboot/power-loss acceptance. Independent process/generation fencing, credential
isolation, verified data migration and complete caller coverage remain required.
See the [source-bound review](review/2026-11-10/runtime-storage-enrollment/review.md).
