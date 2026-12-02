# Paired Spot receipt and cash review

## Recovery across cumulative observations

At commit `960193854`, a BUY or a SELL could record two anonymous fills for
0.25 BTC each. A subsequent response could replace one of them with a 0.75
BTC fill and advance the leg to terminal. Both responses balanced in aggregate.
The same parent also accepted a second leg using the first leg's exchange
order ID or trade ID, a rejected or new order with executed quantity, and an
acknowledgement containing a foreign cumulative cash field. Eight offline
regressions reproduced these cases.

The paired journal now compares counts of exact fill terms as well as native
trade IDs. An observation can identify earlier anonymous fills and add new
ones. It must preserve every earlier quantity, price, fee asset and commission,
including multiple occurrences with identical terms. Decimal formatting and
row order can change. Incoming Spot evidence rejects foreign cash units before
selection and checks that NEW and REJECTED observations have zero execution.
Both observation of a second leg and final completion check that its native
order and identified trades are distinct from the first leg. Rejection
preserves the pending operation and its prior revision.

The reviewed application blob is `83825432732c8a5d5f68a1bb542247210eccc628`
for `binance_spot_roundtrip_intents.py`. Review covered receipt selection and
normalization, signed asset movements, both reservation and observation
transitions, local inspection and completion. The affected Linux CPU selection
passed 489 cases with two platform skips and covered all 26 changed executable
lines. Locked CPython 3.11.18 passed 198 journal, execution and operator cases
with one platform skip. All native responses in this verification were
constructed offline.

On `4dcafca7e`, hosted Linux passed 11,389 cases with 98 skips and the
same eight original-input failures. All 26 changed executable lines were
covered. Windows passed 833 operator/recovery and 312 Polymarket cases.
The installed Python 3.14 job passed 126 cases with 16 optional skips. [Hosted CI](https://github.com/strmt7/simple_ai_trading/actions/runs/46934700357)

The publisher's Spot FULL example supplies quantity, price, commission, fee
asset and trade ID per fill. Account trades associate the fill with a symbol,
order, side and time. The commission guide distinguishes the received base or
quote asset from a separately paid discount asset. These define distinct
units for replay. A prior wallet balance or an estimated exchange rate cannot
replace a native fill or qualify a residual asset. [Spot REST reference](https://github.com/binance/binance-spot-api-docs/blob/0c86c5173627c9ef3ee50d352605608d1a5c7453/rest-api.md#account-trade-list-user_data) · [Spot status definitions](https://github.com/binance/binance-spot-api-docs/blob/0c86c5173627c9ef3ee50d352605608d1a5c7453/enums.md#order-status-status) · [Commission FAQ](https://github.com/binance/binance-spot-api-docs/blob/0c86c5173627c9ef3ee50d352605608d1a5c7453/faqs/commission_faq.md)

## Settled quote cash in opening policy

On `4dcafca7e`, two completed BTC/USDC pairs each lost exactly 0.1999 USDC.
The operator accepted a third pair under a two-loss policy. This occurred
both after a lost first-leg acknowledgement and after a lost second-leg
acknowledgement. The ordinary open and closed position files were empty.

The paired journal retains native order times in record format 4. A FULL
response supplies the transaction time. An exact order query supplies the
update time. A recovery cannot replace an observed time with an earlier one.
The current revision and independent order identities fence each observation.
Historical formats remain readable in their original journal.

The policy replays original completed pairs in the same transaction as the
ordinary ledgers. Both native legs must have identified fills and chronological
terminal times. All nonquote asset changes must sum to zero. Then the signed
quote movement after fees is settled cash against the original allocation.
Order and trade IDs are checked within their symbol against prior paired
receipts and recorded ordinary native legs. The existing journal remains
the source of the result. Repeated reads and recovery create no additional
trade or balance projection. Unqualified evidence blocks new exposure.

The corrected operator and ordinary gateway rejected the next opening before
a native write. Replaying the same day showed 0.3998 USDC of daily and
lifetime loss on a 1,000 USDC reference. On the following UTC day, daily
loss was zero while the lifetime loss and the two-loss streak remained.
The CPU domain selection passed 822 cases with two platform skips and covered
all 179 changed executable lines. Locked CPython 3.11.18 and installed
CPython 3.14.10 each passed 327 cases with one platform skip.

In the installed SQLite 3.53.1 rehearsal, an older wheel completed a pair
and admitted the next opening after discarding its timestamps. The candidate
opened that same store, retained its original revision and showed a net
movement of −12 USDC. It declined to assign that loss to a date. In another
profile, the candidate owner exited with the second order pending at revision
3. A replacement supplied the dated terminal receipt and completed revision 5.
The installed status command showed −12 USDC. The policy reported a 1.20%
daily loss and kept Stop latched. Readback preserved both databases byte for
byte and both ordinary position snapshots remained empty. The rehearsal
receipt SHA-256 is `d66c0a00db8c5082caa9efb080fe869592e4913139658583ad2e0d4210e6db53`.
The installed wheel built from the source distribution contained all 600
application modules and matched every source byte. Its SHA-256 is
`bdd7508719868802220a86ba3a2fc2c512fb9db30691f404575bda387841736a`.

The full local suite passed 11,441 cases, skipped 91 and reported the same
eight historical-input failures with zero errors. Two line wraps followed
that run. The complete syntax trees of both affected files matched before
and after formatting. The focused and installed results above use the final
source. Full local JUnit SHA-256
`a83b959c5acc707e42b9ea2113f1b052d8c539e3d69a762b71320c8dfe86df9e`.

| Source | Reviewed lines | Git blob |
| --- | ---: | --- |
| `binance_spot_roundtrip_intents.py` | 198–260, 320–528, 849–966 | `4127e54d1eb0aa7d386d091fc9bb5d616bf4bcd7` |
| `binance_spot_roundtrip_cash.py` | 1–102 | `c4e501f14834e49ecba48f2e074f391508188f64` |
| `binance_spot_roundtrip_cli.py` | 191–254 | `c1ab40396c3b5b8b8301361d251faf1ca38fcbd4` |
| `binance_capital_policy.py` | 428–541 | `b0b498611a330850828f0f9ded60354e9172d454` |
| `binance_capital_state.py` | 1–241 | `68da947ca5eacbeba4f5f3a7abf965d50f962216` |
| `capital_drawdown.py` | 1–88 | `f71ec9bfa999adcf6eeeece41127ebb2367f8620` |
| `autonomous.py` | 722–815 | `d8cf5a55edca8bbec96b9dad69402650307cd3ea` |

First-leg expenses during an active pair, nonzero residual inventory and
original-source reconciliation of undated completed records remain separate
implementation steps. Large histories need an independently validated cash
checkpoint before they can exceed the synchronous replay budget. The tests
used constructed orders and provide no account or profitability qualification.
