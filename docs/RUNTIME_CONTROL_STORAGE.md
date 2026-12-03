# Runtime control storage and recovery

Normal runtime-control access never creates a database, control namespace or
interlock. It requires a ready enrollment file, matching resource identities and
the same committed store UUID. Lost, replaced or malformed storage blocks
opening instead of becoming fresh stopped state. The independent enrollment
contains no credentials or paths; its local filesystem identities are private
installation state and must not be committed or embedded in application defaults.

The default enrollment filename is derived from the selected database and
controller namespace. Configure `--runtime-enrollment` consistently when keeping
the policy file in a separate owned directory. SQLite's database, WAL, SHM,
journal and dispatch-lock paths cannot be used as the enrollment file. Software
paths remain configurable; a filesystem without stable ordinary-file identities
is rejected rather than silently weakening the guard.

## First setup and legacy adoption

The local `polymarket-live` actions `inspect-control`, `enroll-control` and
`recover-control-enrollment` do not construct an authenticated venue or request
credentials. They create no trading authority. Use the normal configured
`--ledger`, and the same optional `--runtime-enrollment`, for every related action.

1. Stop the prior application through its normal control flow before adopting
   storage. Preserve the original ledger, policy and unresolved obligations.
   A control checksum alone does not establish that accounts or positions are
   reconciled, and a stale PID is not authority to kill another process.
2. Use `--action inspect-control --json` to inspect an existing local namespace.
   It reports the exact validated `control_record_sha256`, enrollment state and
   store ID, with `new_exposure_authorized` false. Missing or corrupt data is an
   error, not evidence of flatness. Inspection does not create or adopt storage.
3. For a deliberately new namespace, use `--action enroll-control` without an
   expected record digest. Existing control rows reject that shortcut. For a
   legacy namespace, supply its exact inspected value through
   `--expected-control-record-sha256`. Adoption preserves the record, including
   Stop history and any current lease; supported legacy pause migration retains
   its original hash checks. An already enrolled namespace cannot be rebound.
4. A newly provisioned namespace begins `stop_requested`, paused, at Stop epoch
   1. Provisioning and enrollment recovery do not clear it. Rearm requires the
   separately authorized owned-exposure reconciliation/Stop completion flow and
   all existing account, model and lifecycle admission. Do not derive a flat
   declaration from a new file, empty control record or matching hash.

Binance uses the same core through `BinanceRuntimeControl.provision_storage`,
`inspect_storage` and `recover_storage_enrollment`. Its independent namespace
does not inherit Polymarket authority. Native Binance roundtrip integration is
still outstanding; this API is not proof that every Binance writer is fenced.

## Interrupted enrollment

Enrollment writes a prepared marker, commits its UUID and control namespace in
one SQLite transaction, then publishes the ready marker atomically. These are
not one cross-file atomic transaction: incomplete setup deliberately stays
blocked. Never delete a prepared marker or automatically restart provisioning.

If inspection confirms a committed prepared store, retain its
`enrollment_store_id` and `control_record_sha256`. Use
`--action recover-control-enrollment` with both
`--expected-control-store-id` and `--expected-control-record-sha256`. Recovery
requires the same enrolled resources, committed UUID and exact current record.
It only finishes enrollment; it preserves Stop, current ownership and all other
application obligations. The operator may inspect and recover this metadata
locally without account access.

An exit before database commit leaves no qualified store to finalize. Missing
resources, an uncommitted UUID or a changed record reject recovery. Restore the
original enrolled resources where possible and keep opening blocked. Verified
relocation/replacement migration remains an explicit unfinished requirement;
editing file identities, removing guards or manufacturing a fresh namespace is
not a supported migration procedure.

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
and can latch Stop. Commands without an explicit selection use the
installation-relative `data/autonomous` default.

Paper Stop saves the local request before reading the position pair.
When the Binance controller has latched Stop, the command includes the
durable epoch even if the local state file could not be saved. If the
local state file is the only Stop authority, a failed write returns
an unavailable response.
[Stop authority and marker verification](review/2026-12-02/runtime-architecture/review.md#shared-model-deadlines-and-verified-stop-reporting)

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

### Inspect a retained paper close

After the original paper writer exits, read the selected profile with
`simple-ai-trading positions --data-dir "<original-autonomous-directory>" --paper-recovery spot`.
Choose `futures` for a futures paper profile. The command opens the existing
paper database read-only and compares its retained inventory with the original
position pair. It reports `consistent`, `retained_close_evidence` or `unavailable`.
An unavailable report exits with status 2. A pending paired replacement is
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
`already_applied` when the same receipt already matches the ledger.
An unavailable response exits with status 2. A different event, changed
position pair, unresolved signed obligation or missing paper Stop
retains the original close for reconciliation. The original paper journal
is held read-only throughout application.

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

A post-commit feedback error does not mean the application was rolled back.
Inspect the retained receipt and retry the same application; never resubmit its
order. Repeated application is local and idempotent. Its result describes this
particular application, not current account balances or global flatness. Guided
native forms, broader product application and explicit rearm remain unfinished.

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
whether its receipt committed. The inspection leaves the position files
untouched. Repeating application with the same digests completes pending
publication and returns the original application result after a later close.
[Zero-fill verification](review/2026-12-01/zero-fill-opening-application/review.md) · [Terminal Spot verification](review/2026-12-01/terminal-spot-opening-application/evidence.json)
[Stop and inventory verification](review/2026-12-01/legacy-stop-obligations/review.md)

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
close checks. The installed reporting and local close routes run independently
of strategy startup. [Installed report comparison](review/2026-12-02/runtime-architecture/review.md#qualified-quote-units-and-unreadable-position-reports)

When the closed ledger is missing and retained learning feedback indicates a
previous ledger or cannot establish an empty history, `positions --stats`
and shell `/stats` report that the ledger is unavailable. The open-position
list remains available when its own ledger is readable. Keep the retained
feedback and recover the original closed ledger before rebuilding statistics
or learning feedback.
[Retained local evidence](review/2026-12-02/runtime-architecture/review.md#retained-profile-evidence-and-close-quantities)

An ordinary recorded close can complete when its derived learning file
cannot be written. Use the retained position pair and resolved intent to
verify the close. A later learning read can rebuild the file from the
original closed ledger.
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
page. Inspect a selected ID to validate its request and obtain the digests
needed for collection or application.

Inspection is the default and does not publish pending redo. Its
`execution_scope_sha256` identifies the original stored endpoint/product/key scope;
`request_sha256` identifies the original request; `recovery_sha256` identifies
retained terminal evidence, or is null when absent. It also distinguishes
local intent state from a committed application receipt. Neither is current-account
or flat-exposure proof, and application admission is explicitly unchecked.
When retained fills are available, `terminal_observation` reports the status,
executed quantity, quote amount and commissions in their own assets. USD-M
observations also show the venue-reported realized PnL and the margin asset when
every fill reported the same asset. [USD-M evidence and cash requirements](review/2026-12-01/usdm-terminal-cash-evidence/review.md)

Application validates the selected evidence digest in its writer transaction
before it can finish publishing a previously committed ledger pair. A stale
digest preserves the interrupted projections. [Crash recovery verification](review/2026-12-01/close-application-digest-fence/review.md)

Collection is a separate authenticated read: select `--action collect` and pass
the inspected values as `--expected-scope-sha256` and `--expected-request-sha256`.
Optional `--read-timeout-seconds` selects a 1–60 second shared read deadline
(default 20). Existing control/execution enrollment and ownerless Stop are
required before current private configuration is loaded. Its actual endpoint,
product and API-key scope must match the original request. No key/secret argument,
prompt, order submission, account-wide query, automatic application or rearm exists.
This command must be run only with separate authority for that account read.

Already retained evidence is validated locally without credential loading or a
reader child. `collection_outcome` distinguishes cached and newly retained
evidence; error state `unknown` requires local inspection before another explicit
read. `order_read_state` and `trades_read_state` distinguish not started, attempted
and response received. `account_queried` is false before a read attempt, null when
only an attempt is known, and true after a response. None of these fields proves
that evidence was retained or inventory applied. A post-retention error can leave
`retained_evidence` null; it must never be reported as evidence absence. Inspect
again rather than resubmitting the original order.

To apply, use the same directory/client selection with `--action apply` and pass
those exact values through `--expected-scope-sha256` and
`--expected-recovery-sha256`. Optional `--runtime-control`, `--runtime-enrollment`
and `--execution-enrollment` select existing configured resources. There is no
prompt, implicit setup, account call or rearm. Error exit 2 after application
entry can mean a committed operation; inspect/retry this application rather than
submitting its order again.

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
