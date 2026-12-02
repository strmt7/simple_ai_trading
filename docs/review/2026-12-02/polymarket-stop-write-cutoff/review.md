# Polymarket Stop write cutoff

Stop carries one monotonic cutoff into cancellation discovery and the exact
`DELETE /orders` path. The coordinator checks the cutoff before signing. The
owned transport checks it again after capacity acquisition, immediately before
the first request frame. A cancellation proven unsent restores the current
live or partial state. An accepted response is applied even if it arrives
after the cutoff. Ambiguous transmission preserves `cancel_unknown` and its
original order ID for exact reconciliation.
[Venue cancellation contract](https://docs.polymarket.com/api-reference/trade/cancel-multiple-orders)

Each owned reduction shares the cutoff across reconciliation, quote, funding,
preparation and the existing submission admission callback. A proven denial
before transmission releases the reservation through the existing rejected
intent state. The reduction batch returns every completed submission before
moving to the next lot. A late acknowledgement retains the first receipt and
leaves the remaining inventory visible. The Stop service reports pending when
it still needs a timely flatness observation.

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `polymarket_live.py` | 4361–4404, 4522–4634, 4756–4909 | `30b30eea55e7c22a0a89ed368dd48ec0f7df2122` | The current ownership checks precede dispatch. Known denials restore or release only the affected reservation. Prior reduction receipts survive expiry before the next lot. |
| `polymarket_live_stop.py` | 39–123 | `253a18ec779ed1081f4c418dd4be511e721bb91f` | The same deadline scopes cancellation, reconciliation and reduction. The payload retains completed writes and current inventory. |
| `polymarket_order_dispatch.py` | 12–61 | `534099326d85285be6a03d2736eee9bf5f2f2893` | The admission records whether transmission may have started. Scoped cancellation and submission match their own methods. |
| `polymarket_sdk_transport.py` | 20–26, 100–127 | `efbc7ca5c1e72b0a82ebcefc46f3483512db61c2` | Guard selection binds the exact pinned SDK path and method. The already owned transport checks admission at dispatch. |
| `polymarket_stop_budget.py` | 1–61 | `81ce92c1cb6be802309c3754ecf26946f098d7b8` | The deadline is available during each Stop phase. A started write retains the regular transport response budget. |

562 focused tests passed on Python 3.13, covering all 72 changed executable
application lines. The expanded Windows regression selection passed all 289
tests locally on locked Python 3.11. The synthetic cases covered expiry after
reservation, expiry after signing, late acknowledgements, unproved denials,
and ambiguous transport. The two-lot reduction cases covered delayed
discovery and quote, admission denial, and a late first receipt.

The offline-installed wheel exercised the actual owned HTTP child against a
loopback server. An expired request produced no server call. The same worker
accepted one timely request containing the exact synthetic order ID. The
wheel SHA-256 was
`b85b8ce43c43cbe612cac73a55ad2d9603c1eaff96ccab0f0e53b967b313ef26`.
The focused JUnit SHA-256 was
`d157c05c7755d8b20c710b8fba802344f16aa4a22f1c333231def278b01b803e`.

## Owned transport capacity and startup

A pinned SDK loopback held the authenticated read slot during a cancellation.
The original write remained queued past a 250 ms Stop cutoff and failed to
return within one second. Its JUnit SHA-256 was
`6cf3d1dca6bfaa3f2629a1454bb2ff34f49507ce79d7c2e0b0da63dd45c26255`.
The revised path caps capacity acquisition and
the worker readiness handshake with the same cutoff. It recomputes the
remaining time after frame serialization. The admission callback can then
certify expiry before any order frame. An admitted write keeps the original
HTTP response deadline and its reliable acknowledgement.

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `owned_http_process.py` | 214–279 | `e4e9c59289e70b76724f0115b4503ea7949bc546` | Capacity and readiness use the earlier deadline. An unused warm worker survives rejection before a request is bound. |
| `polymarket_sdk_transport.py` | 45–70, 104–133 | `64b898e33674243ed848b6e0d6307e18d11e358a` | The scoped SDK write inherits the earlier cutoff only when its exact method and path have an admission callback. |
| `polymarket_stop_budget.py` | 30–38 | `cf0537e0001682544534b71b39a5f6a074e230b8` | The transport reads the absolute deadline from the existing Stop scope. |

The real loopback observed zero cancellation calls while the read owned the
slot. Once the slot cleared, exactly one admitted cancellation arrived and
its acknowledgement remained usable after the Stop cutoff. Another test held
the child before its readiness handshake and verified it was reaped without
a request. The serialization case exhausted the budget before acquiring
capacity. The affected suite passed 495 cases with one Windows-only skip
on both locked Python 3.11 and Python 3.13. It covered all 12 changed
executable lines on Python 3.13. The Python 3.13 JUnit SHA-256
was `5e8af89c0d49460d28780f675a809ff2535cc0193538721904048f9095397cd4`.
The source-verified Python 3.14 wheel passed 111 cases with 16 optional
skips, including the cold-worker case and the late acknowledgement. The
wheel SHA-256 was
`a9c0c74374b8b927cbf9de23645f4e3513cf351dfc8956a914b8e66444e2177d`.

Hosted Windows passed the occupied-slot and late-acknowledgement case. The
cold-worker fixture returned an earlier transport failure. Its synthetic
child now consumes the original bootstrap and holds the reconstructed
socket open before delaying readiness. The test verifies the bootstrap
marker, the unsent deadline outcome and the reaped process. The revised SDK
suite passed all 51 tests locally. Its JUnit SHA-256 was
`82e1c3368d2cab39d2f95d5c06e9f17220bd95037e45708b5ef154d8fe10e686`.
[Hosted Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/46916103647/job/143584392457)

Continue with configured transport contention, replacement supervision and
the intended account profile. Preserve verified outcomes and the original
obligations through restart and requalify the exact installed implementation.
[Supervisor Stop review](../polymarket-stop-supervisor/review.md) · [Implementation guide](../../../RELEASE_IMPLEMENTATION_GUIDE.md#3-complete-independent-execution-safety)

## Stop with a missing order view after process exit

Two installed Python 3.14 processes shared one synthetic enrolled SQLite
3.53.1 profile. The original process left a live order and exited without
releasing its lease. The replacement latched Stop, retained the original
lease and was refused a new opening. Both venue order views omitted the
order. On `72966dc`, Stop ended at cancellation with the order in
`cancel_unknown`. A separate reconciliation of the same synthetic venue
read the exact confirmed fill and recovered the full owned quantity. The
reproduction receipt SHA-256 was
`e4e7d892120e5cb4c04e5258b1fc455b7e5d61064955949fe0c867bc131fb7ea`.

When Stop finds missing order views and has no proven cancellation targets,
it now checks fills for those exact local order identities and markets. The
same Stop deadline bounds collection and evidence admission. The ledger
validates identity and applies its existing fill accounting. This recovery
requires confirmed fills for the full signed quantity before moving an
unknown order to `filled`. Partial or provisional evidence retains the open
obligation. The handler rejects an unrequested order and checks for an
intervening ledger transition. An expired fill read yields pending Stop.

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `polymarket_live.py` | 40–61, 3970–3989, 4782–4920 | `006e7a67a2f481f1128f64650c34e76265968194` | One scoped fill selector serves reconciliation and the Stop fallback. The fallback runs after the cancellation view, preserves the original deadline and applies only full confirmed evidence. |
| `polymarket_live_stop.py` | 67–116, 149–192 | `253a18ec779ed1081f4c418dd4be511e721bb91f` | The original enrolled close guard and in-budget flatness checks continue through owned reduction and final reconciliation. |
| `tests/test_polymarket_live.py` | 1778–1896 | `269e7962698cd23191212a22ab9b1462f58c6d50` | Six cases cover full fill, concurrent evidence application, partial fill, provisional fill, late response and unrequested identity. |

The final installed rehearsal used a fresh synthetic profile. The owner
exited without running lease cleanup. A second process recovered the fill,
submitted one synthetic close, verified flatness and retained the original
Stop epoch and lease. The fixture observed zero cancellation writes. The
CLI applies its existing stale-lease completion after owned flatness. The
receipt SHA-256 was
`4fc0f95696db41bed4d3b60b97576d744d8a886963a9d509bd67a118311afe29`.

A second installed rehearsal ran the ordinary `polymarket-live` Stop
command against the synthetic venue. The first process's heartbeat was
older than the accepted age. The replacement recovered the exact fill,
closed the owned lot and completed the same durable SQLite record as
`stopped`. The epoch advanced once and the stale lease cleared after
flatness. The receipt SHA-256 was
`2d83d0c56c729daa0f1dad5505da3c05983ec7e4e0bef0ca2908ccbfc8a7035c`.

The exact Python 3.13 scope passed 610 tests with 33 of 33 changed
executable lines covered. JUnit SHA-256 was
`97cc17eabd341911130b6f3e135ebcc1e3ef229e8add8f004a92805776c75239`.
The installed Python 3.14.10 scope passed 122 tests with 16 optional skips
using SQLite 3.53.1. All 599 wheel modules matched the execution source.
The offline wheel SHA-256 was
`4f21be505c52698ff852ad085e4e958abd29e6720f8b636c93448c7c0ea59a20`.
The installed JUnit SHA-256 was
`405aa6f6b5ca50be1357b87282b22c7bdf0f67a6ce8851f38eb194de94c95483`.

The forced-exit regression now waits for the task's completion notification
to observe retirement. A completed provider task can return through `shield`
while its already registered retirement callback is still queued. The test
still requires the owned exit before the provider finishes, zero accepted
decisions and retirement of the provider slot.

## Terminal evidence for partial resting orders

On `178c7d4`, a synthetic GTD order signed for `1` had confirmed fills of
`0.4`. Both order views omitted it. Reconciliation recorded `filled` and
reported that new exposure could open with only the partial fill accounted
for. The reproduction receipt SHA-256 was
`8dda4f1fe7418f5b399855e2d145375ee94338071363f2cc2d6d1b400b0e6d13`.

A missing GTD order now remains pending until confirmed fills account for
the full signed quantity or exact terminal order evidence binds its final
matched amount. A retained terminal status and quantity can qualify later
matching fills during reconciliation or Stop. The original signed identity,
record hashes and quantities remain the basis for every transition.

An older partial GTD row marked `filled` with the trade status `CONFIRMED`
is treated as unresolved before a venue read. Its durable opening
reservation, accounting, outstanding order handling and Stop use the same
predicate. The first valid reconciliation can resolve it against the exact
order. A concurrent authenticated update still wins the existing state
comparison. These paths preserve the original order and fill receipts.

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `polymarket_live.py` | 917–929, 1950–1964, 2503–2544, 3989–4085, 4810–4949 | `2ec63617d6e0952c96344681caa719094add8be4` | The shared unresolved predicate covers an older apparent terminal row through reservation, exact lookup and Stop. The missing-order path retains prior terminal proof and requires complete signed GTD quantity in the trade-only case. |
| `polymarket_live_runtime.py` | 279–340 | `6149423b0caa00f25fb138b895028f99aa07ad5a` | Authenticated order events use the same unresolved predicate before applying exact, monotonic matched evidence. |
| `tests/test_polymarket_live.py` | 1957–2128 | `c451e884689dab2c19aeac8477f30d8473550849` | Fixtures cover full fill, fresh and legacy partial records, retained terminal quantity and a concurrent cancellation reservation update. |

The focused Linux source run passed 616 tests and covered all 46 changed
executable lines. Its JUnit SHA-256 was
`59bf1b0c0d707526261087fc3f7e6878c90942d1d668c82066571e0a3f8628da`.
Locked Python 3.11.18 passed 306 focused tests. Its JUnit SHA-256 was
`854a177dde8220a69a69604e4f699da3614f589a155830cb68ab14d73b051a5e`.
The locally installed Python 3.14.10 wheel passed 126 checks with 16 optional
skips. All 599 application modules matched the source. Its offline wheel
SHA-256 was `7ce9d0f14ef3cc7f57d48050b8cea258f6d4d31773e842f7d8e09be26ebe8c48`.
Installed JUnit SHA-256 was
`4cddc0ef26c63205ecf574a55d5cf6ed3ab96ea75e53eea935a302c6777abd0d`.

Two installed wheel processes shared the same synthetic SQLite 3.53.1
ledger. The previous wheel created the ambiguous row. The candidate kept
the original revision and fenced opening on its first read. Reconciliation
kept the original order ID pending until the exact cancelled status bound
the terminal `0.4`. The opening gate recovered with zero venue writes. The
upgrade receipt SHA-256 was
`6a727820b57039a3991410966ed34460d2f2a883adb1b5e855f574b160edbf51`.
