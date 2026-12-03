# Retain USD-M margin evidence for filled-close recovery

Binance's USD-M account trade response documents separate fields for quote
quantity, margin asset, commission asset and realized PnL. The order-scoped
request binds `symbol` and `orderId`. [Account Trade List](https://developers.binance.com/docs/derivatives/usds-margined-futures/trade/rest-api/Account-Trade-List)

Opening and closing recovery now retain a supplied margin asset with its trade.
The order-level asset is available when every fill reports the same valid value.
Malformed or conflicting values reject before retention. Older receipts lacking
the field keep their exact canonical bytes and digests. The operator can inspect
terminal quantities, commissions by asset and venue-reported USD-M amounts in
`terminal_observation`. These are receipt fields, and application admission
remains a separate check.

The exchange instrument schema distinguishes the contract type, quote asset and
margin asset. Filled application still needs the applicable instrument identity,
exact original opening receipts and a binding from the venue's position to the
owned lot before assigning realized PnL and entry costs. [Exchange Information](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Exchange-Information)

Income is a separate account record with an asset, type and transaction ID. Its
optional trade ID is absent for some events. The request accepts symbol, type and
time filters. A future cash reconciliation step must attribute commission and
funding movements to the owned lot without assuming an exact-order income query
or counting fees twice. Qualification requires the original account and cash
evidence. The current collector keeps its order and trade-page scope.
[Get Income History](https://developers.binance.com/docs/derivatives/usds-margined-futures/account/rest-api/Get-Income-History)

The offline cases cover cached reuse, exact legacy digest compatibility,
incomplete asset coverage, conflicting assets and the real CLI interpreter
using synthetic receipts. Filled USD-M application still preserves UNKNOWN.
[Verification record](evidence.json)

## December 3 documentation check

The current Binance catalog documents that `orderId` is scoped by
`symbol` in the account trade list. Its response reports the margin asset
and realized PnL separately from the commission asset. The income history
lists the transaction ID and an optional trade ID. Receipt attribution needs
the enrolled account and the original trade identities, plus an independent
binding for income without a trade ID.
[Account trade list](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/trade#account-trade-list) · [Income history](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/account#get-income-history)

The current position endpoint reports the signed position quantity, entry
price and break-even price for a symbol with a position or open order. Use
the captured position as account-level corroboration. The retained original
opening fills establish the bot lot's basis and native order identity.
[Position information V3](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/trade#position-information-v3) · [Implementation checkpoints](../../../RELEASE_IMPLEMENTATION_GUIDE.md#usd-m-implementation-checkpoints)

## Match the original opening receipt

For a retained terminal USD-M close with positive fills, the operator
inspection can now report the original opening receipt from the same journal
snapshot. The recorded request must identify the same lot, symbol, market and
side. The native opening order must be fully filled, match the stored
exchange order ID and precede the reduction. The opening and closing
orders must have distinct order and trade IDs, compatible reported margin
assets and enough original filled quantity for the requested reduction.

The output preserves the opening request and evidence digests, exact
executed quantity and quote amount. An absent or inconsistent opening receipt
leaves the close evidence inspectable and the opening field absent. The
operator can still inspect the original request without refreshing
credentials, querying the venue or changing the journal.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The synthetic checks include both one-way directions and retained receipt
loss, mismatched lot identity or asset, reused native IDs, an unfinished
opening, overlapping native times and an oversized reduction. Valid
opening and closing receipts keep their persisted identities. Income
reconciliation and consumed-lot basis remain prerequisites for filled
application.

The recovery suite passed 580 tests on Python 3.13 with two Windows-only
process-counter skips. The focused scope passed 382 tests on locked
Python 3.11 and 382 on the installed Python 3.14 wheel, with one skip each.
All 39 changed executable lines
were covered. The offline distributions matched the staged application
source and metadata.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_open_recovery.py` | `faffbcad0572ec80663ba300a9d97778ae59d841` |
| `binance_close_application.py` | `0443a6eaaf3909f29185c2fd040846e4ba62c9e1` |
| `binance_close_application_cli.py` | `b0e912fffe6e3c72cb100f6b90e3ef02f2bfdeef` |
| Offline wheel | `d54c8ae68eb9302e7267411d91c378fd2a59059a0b40059a0c132870debd105f` |
| Offline source archive | `3130bc98bafe136876a909e8038010f337935ff58ba7444ce1834486feec1385` |

## Allocate original opening amounts

Matched USD-M receipts now expose a versioned proportional allocation
for the selected reduction. Its proportion is the exact executed close
quantity divided by the original filled opening quantity. Applying that
fraction yields the original opening quote allocation and the signed
commission allocation in each reported asset. The reduced numerator and
denominator are encoded as strings to preserve repeating ratios.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The partial example allocated two-thirds of 151 quote units as `302/3`.
It kept a USDT commission and a BNB rebate separate. The CLI fixtures
exercised full and partial reductions using the retained original fills.
Cumulative consumption, reconciled income and application admission remain
separate checks.

The recovery suite passed 582 tests on Python 3.13 with two Windows-only
process-counter skips. The focused scope passed 384 tests each on locked
Python 3.11 and the installed Python 3.14 wheel, with one such skip each.
All 11 changed executable lines were covered. The offline artifacts matched
the staged application source and package metadata.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_close_application_cli.py` | `582484c2e997e5265c36e2dc262e384af0b0c257` |
| `binance_open_recovery.py` | `f02cf1e6bb8302910e5affa4f904e4389fd065b7` |
| Offline wheel | `d389819396aee8145fb60117b6a39addffc87d0e36982c4a05ade739c5942484` |
| Offline source archive | `5e630348779e126cbf224fbf7b1bcdc62877d9b6705e4f8b7c2892c4720b65b6` |
