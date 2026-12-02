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

The publisher's Spot FULL example supplies quantity, price, commission, fee
asset and trade ID per fill. Account trades associate the fill with a symbol,
order, side and time. The commission guide distinguishes the received base or
quote asset from a separately paid discount asset. These define distinct
units for replay. A prior wallet balance or an estimated exchange rate cannot
replace a native fill or qualify a residual asset. [Spot REST reference](https://github.com/binance/binance-spot-api-docs/blob/0c86c5173627c9ef3ee50d352605608d1a5c7453/rest-api.md#account-trade-list-user_data) · [Spot status definitions](https://github.com/binance/binance-spot-api-docs/blob/0c86c5173627c9ef3ee50d352605608d1a5c7453/enums.md#order-status-status) · [Commission FAQ](https://github.com/binance/binance-spot-api-docs/blob/0c86c5173627c9ef3ee50d352605608d1a5c7453/faqs/commission_faq.md)
