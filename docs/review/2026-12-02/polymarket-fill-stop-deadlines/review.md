# Polymarket fill replay and Stop deadlines

The pinned CLOB SDK exposes a single-page trade method and a separate method
that follows the complete cursor chain. The authenticated venue adapter now
requests explicit pages for the owned market. The configured read deadline is
shared by market metadata and every fill page. The production owned HTTP
worker and the injected HTTP transport use the same deadline calculation.
[Pinned client](https://github.com/Polymarket/py-clob-client-v2/blob/1796826db2546e14f63e30626c8ce09d8d68cf29/py_clob_client_v2/client.py)

Admission requires a terminal cursor and explicit trade data. The adapter
checks raw `data` before the SDK can normalize an absent field to an empty
list. It rejects a repeated cursor and a population still incomplete after
21 pages for a market. The bound matches the number of pages admitted by
the existing position reader. The fill result accepts identical repeated
owned rows and rejects conflicting values or market identity. The caller
receives a complete result only after the admitted pages have been checked.
[Venue adapter](../../../../src/simple_ai_trading/polymarket_live_v2.py)

Polymarket Stop now checks the existing deadline before beginning each new
cancel, reconciliation or reduction phase. It keeps the latest completed
reconciliation in its result and requires an in-budget flatness observation
before reporting completion. The reported quantity and inventory use one
local snapshot. A late cancellation or reconciliation leaves Stop pending;
an already-started operation keeps its ordinary durable outcome path.
[Stop service](../../../../src/simple_ai_trading/polymarket_live_stop.py)

The native SDK fixture recorded decreasing read budgets of 1, 0.75 and 0.5
seconds across market metadata and two trade pages. It also checked that a
terminal response with absent trade data is rejected, and an unrelated
subsequent read receives its ordinary timeout. Synthetic callbacks exercise a
late cancel, a late reconciliation and an expired polling wait. They also
prove a successful flat Stop uses one reconciliation.

| Verification | Result |
| --- | --- |
| Focused Linux Python 3.13 | 459 passed, zero skips or errors. |
| Locked Linux Python 3.11 with the native SDK | 459 passed, zero skips or errors. |
| Changed application coverage | 95 of 95 lines. Two supplemental cases cover invalid deadlines and missing optional SDK cleanup. |
| Final main-checkout integration subset | 485 passed, including Binance worker and Polymarket Stop cases. |
| Full Linux rehearsal with USD-M and archived inputs | 11,351 passed, 91 skipped, eight exact original-input failures and zero errors. The provenance audit passed. |
| Installed Linux wheel with the Polymarket extra | The pinned SDK reused one read budget, deduplicated two identical owned fill rows, and kept the expired Stop pending. |
| Windows workflow and portable path checks | 73 passed locally. The added hosted lane still needs its first execution. |
| Native SDK distributions | `polymarket-client==0.18.0`, `py-clob-client-v2==1.2.1` from the hash-locked extra. |

The broad rehearsal used a separate checkout with the combined controller
sources and the workspace test interpreter. The focused run exercised the
final application and worker source in the main checkout. The hosted Windows
lane provisions the pinned Polymarket extra and runs the new regressions.

| Verification artifact | SHA-256 |
| --- | --- |
| Application patch | `b446f0f8bef3a0fcb419cb4333c908dab96c52a1a62267736e9103d71429164d` |
| Full rehearsal source patch | `e42a15ebfb8db577588a1d4c33c575f634c34ca68768ee2fcccd8bdbef36df5b` |
| Full rehearsal JUnit | `c48adbfbeed9dc2bd6152b2c5882eec1097bf7b7221cc8586f4524968b668410` |
| Final integration JUnit | `a78b0dee2f66b0e2226530064cd1881c9d6f00e40bd76ea1337370cab5053c78` |
| Locked Python 3.11 JUnit | `f431e0b12fd0907c2df905601a2456076263af3ff513ee3954afbef35e3148fa` |
| Changed-line coverage | `9b9f9b06cb446e423d7dfa4cc9083d2b672de03a97fc808575f3b93086a2b2ae` |
| Installed wheel | `e5dc78977c74d6d3dfea28b988c6d69e0e872ec9cad75751f97ee802b90f05ed` |
| Installed-wheel receipt | `2af816c8692f8011af808dbbb369a302c4b13c8602bd37965e04dd000dfd319f` |

Scope remains the bounded fill-read phase and the Stop service's phase
admission. Qualify authenticated open-order pagination, deadlines within
nested cancellation and reduction, asynchronous reconciliation, and Windows
and supported-account acceptance independently.
