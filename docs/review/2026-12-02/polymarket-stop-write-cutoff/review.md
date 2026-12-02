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
