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
