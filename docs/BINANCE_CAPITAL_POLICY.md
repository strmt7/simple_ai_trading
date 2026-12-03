# Enrolled Binance loss policy

Signed Binance autonomous evaluation and ordinary owned opening through the
durable gateway require an explicitly activated loss policy. Paper mode grants no native account authority and keeps its existing
configuration behavior. Activation is necessary for this admission scope; it is
not account qualification, final native-write permission or rearm.

Policy history, head and storage identity use the existing execution journal.
A small independent enrollment record binds them to its file identity and the
existing controller interlocks. No second risk database, service or scheduler is
created. Normal reads never provision missing state or clear cash/UNKNOWN history.

## Inspect and activate offline

Use the installed CLI or its generated expert entry under Risk → Owned close
recovery. No credentials or venue client are loaded. Runtime and execution storage
must already be enrolled:

```text
simple-ai-trading capital-policy --data-dir "<existing-owned-directory>" --json
```

Inspection returns the execution scope digest/store ID, current policy/head,
revision and enrollment state. Revision zero with a null policy grants no entry
permission. Create a private JSON document with exactly these fields:

| Field | Meaning |
| --- | --- |
| `schema_version` | `binance-capital-policy-v1` |
| `execution_scope_sha256` | Exact inspected original scope digest |
| `execution_store_id` | Exact inspected execution identity |
| `quote_asset` | Exact uppercase quote unit of the supported symbol |
| `reference_cash_quote` | Explicit positive decimal string in quote units |
| `maximum_daily_loss_fraction` | Positive decimal string ≤ 1; effective daily loss limit |
| `maximum_lifetime_loss_fraction` | Positive decimal string ≤ 1; cumulative `max_session_loss_pct` limit |
| `maximum_settled_peak_drawdown_fraction` | Positive decimal string ≤ 1; effective `max_drawdown_limit` |
| `maximum_consecutive_losses` | Exact integer 1–100; effective loss-streak limit |

Choose capital and limits explicitly; the command does not infer balances or
loss tolerance. Fractions divide by approved risk capital. Drawdown uses the
[retained settled-cash definition](review/2026-11-11/cash-peak-risk/review.md),
not complete marked/account NAV. Duplicate/unknown fields and invalid types
reject. Decimal values are canonicalized. Documents are limited to 8,192 bytes;
history is limited to 4,096 revisions, after which a qualified migration is needed.

With ownerless, paused, Stop-latched control:

```text
simple-ai-trading capital-policy --data-dir "<existing-owned-directory>" --action activate --policy "<private-policy.json>" --expected-head-sha256 "<inspected-head>" --json
```

Scope, store ID and head must still match. First activation uses prepared/ready
enrollment around a SQLite transaction. Updates append a hash-linked revision
and replace the head atomically. Repeating the same policy against the current
head is a no-op; stale heads reject. Reference/unit changes require a future
qualified external-cash-flow migration. Explicit limit revisions never delete
cash history or reset its peak. Activation never clears Stop, abandons ownership,
starts a session, places an order or authorizes rearm.

Signed autonomous evaluations must match scope, quote unit, reference and all
effective loss settings. The capital decision records the matching policy hash.
Optional `--runtime-control`, `--runtime-enrollment`, `--execution-enrollment`
and `--policy-enrollment` select existing resources for offline administration.
The current autonomous integration uses its existing data-directory-derived
runtime/storage paths; alternate session-resource wiring remains separate work.

## Interrupted activation

An error after activation entry reports an unknown outcome. Inspect before
another action: a committed policy may exist. Inspection can expose a prepared
enrollment's `policy_store_id` and `enrollment_record_sha256`. Normal admission
rejects prepared state. Finish only an exact committed preparation:

```text
simple-ai-trading capital-policy --data-dir "<existing-owned-directory>" --action recover --expected-store-id "<prepared-policy-id>" --expected-record-sha256 "<prepared-record-digest>" --json
```

Recovery verifies the original storage, committed chain and exact record. An
uncommitted preparation cannot be promoted. Preserve failed/ambiguous originals;
no command deletes a marker, recreates lost history or fabricates zero losses.

Entry-policy denial does not veto qualified owned automatic exits. Known cash-loss
breaches still reach their existing risk-close path. Ownership, quantity, native
receipts, reconciliation and Stop remain controlling for every close.

Autonomous entry also requires explicit boolean model/AI approval and qualified
decision values: finite real confidence and size fractions in `[0, 1]`, positive
finite price, and positive finite reference cash, quantity and notional.
Booleans and strings do not stand in for numbers. An invalid model price ends
the iteration without fabricating a replacement price; remaining owned exposure
keeps the terminal state STOPPING. Invalid entry confidence does not block a
qualified price-based owned exit. The [boundary review](review/2026-11-11/opening-numerics/review.md)
records this numerical repair. The dispatch integration below is a separate scope.

## Ordinary owned opening admission

The [dispatch review](review/2026-11-11/opening-policy-transaction/review.md) binds
the autonomous and CLI ordinary opening path to current enrolled limits. The
gateway evaluates a strictly decoded open/closed snapshot and the active policy
inside the same SQLite writer transaction before inserting UNKNOWN. Its private
position copy and original request retain the accepted policy-head digest. Empty
new fields remain omitted from legacy version-2 request bytes.

The gateway checks the original UNKNOWN request, policy revision, loss state,
storage and runtime authority again before transport. The SDK repeats admission
after throttling and before signing/sending the order and any futures leverage
write. A later failure preserves UNKNOWN for reconciliation; it never authorizes
replay or automatic clearing. A leverage write may already have completed before
a subsequent order denial; no automatic rollback is attempted.

These evaluations use the supplied entry mark and retained local cash history.
They do not establish independently fresh native NAV, available account funds or
margin. Qualified owned closes and exact recovery reads carry no opening-policy
callback; their separate ownership, quantity and reconciliation guards still apply.

Ordinary Binance openings, the first Spot roundtrip leg and a second-leg BUY
bind the active policy through the SDK send boundary. The receipt-owned second
SELL uses its closing guard. [Roundtrip policy verification](review/2026-12-01/roundtrip-policy-admission/review.md)

## Completed paired Spot cash

Signed evaluation and opening admission replay completed pairs from the same
execution-journal snapshot as the ordinary position ledger. A pair contributes
its exact net quote movement when both identified, dated orders have filled
and every other allocated asset has returned to its starting quantity. Fees
are debited in their actual assets. The final native order event determines
the UTC settlement day. Daily loss, lifetime loss, settled-peak drawdown
and the loss streak include each qualified pair once. Equally timed settlements
share a single cash peak. Where ordering across journals is ambiguous, the
loss-streak limit uses the largest possible trailing streak for that timestamp.

A residual base or fee-asset movement, missing native terminal time, missing
fill ID, or conflicting recorded native identity leaves paired cash unqualified.
The operator can inspect the original operation and its exact asset movements.
New risk requires qualified history and valid ownership of any observed pending
legs. The second SELL checks its original receipt against the completed pairs and
ordinary Spot ledger at the SDK boundary. Cash chronology and ownership are
checked independently so uniquely owned reductions can proceed with undated
historical cash. Synchronous replay accepts up to 4,096 completed
pairs and 16 MiB of canonical records. Larger histories require a qualified
checkpoint of their original receipts. Ordinary Spot acknowledgements and
terminal applications also compare their observed native IDs with existing
paired receipts before mutating positions. A conflict preserves the ordinary
obligation and the original pair. [Installed replay and limitations](review/2026-12-02/paired-spot-cash/review.md#settled-quote-cash-in-opening-policy)

While a pair is pending, each observed commission in the policy quote asset
reduces current daily cash, lifetime cash and the settled-peak comparison.
The reserve uses cumulative native fills from both legs and persists through
restart. It does not increment the settled loss streak. Completion replaces
the reserve with the pair's exact matched movement. An outstanding fee in
another asset requires attributable valuation before new risk. The owned
second SELL retains its closing authority. [Active fee verification](review/2026-12-02/paired-spot-cash/review.md#active-commissions-before-a-second-acquisition)

## Scope limits

Universal direct-writer fencing, Polymarket policy, complete
intent/source/model/gateway-generation binding, account UID,
complete native marked/day baselines, external flows, reservations, price/margin
limits, model/generation identity, quarantine, rearm and independent supervision
remain unfinished. Physical reboot, full backup/restore, alternate resource
wiring and complete native operations still need acceptance. Ordinary resource
loss/replacement and partial chain damage reject; local identities/hashes do not
defeat coordinated rollback/rewrite of all authority material.

The [review](review/2026-11-11/capital-policy/review.md) records actual evidence.
No financial edge, capital guarantee or live-money authority follows.
