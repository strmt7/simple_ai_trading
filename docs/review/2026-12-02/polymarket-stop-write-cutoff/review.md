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

Qualify the outer autonomous supervisor's completion signal after a late
flatness observation. Then exercise the independently installed control and
supervision paths and the intended account profile. Requalify the exact
installed implementation before using a new live grant.
[Implementation guide](../../../RELEASE_IMPLEMENTATION_GUIDE.md#3-complete-independent-execution-safety)
