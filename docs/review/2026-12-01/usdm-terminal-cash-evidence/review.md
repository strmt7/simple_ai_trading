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

## Compare reported gross PnL

The USD-M recovery report compares realized gross PnL when the original
opening and close report the symbol's recognized quote asset as margin.
The check subtracts the allocated opening quote from the closing quote for
a long and reverses the subtraction for a short. This follows Binance's
linear USD-M entry and exit price formula using the exact quote totals of
the retained fills.
[Binance futures PnL formula](https://www.binance.com/en/support/faq/how-to-calculate-profit-and-loss-for-futures-contracts-3a55a23768cb416fb404f06ffedde4b2)

The comparison preserves the two exact fractions and reports whether
they agree. Missing margin data or an unrecognized quote asset keeps the
original allocation available. The test fixtures include both directions,
a partial close, and a reported `9.99` against an implied `10`. Allocation
also works when an opening summary supplied by a caller lacks a direction.
Application still requires cumulative lot and income reconciliation.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The recovery suite passed 585 tests on Python 3.13 with two Windows-only
skips. The focused scope passed 387 tests each on locked Python 3.11 and
the installed Python 3.14 wheel, with one Windows-only skip each. All 12
changed executable lines were covered. The offline artifacts matched the
staged application source and package metadata.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_close_application_cli.py` | `a227698670ff75585d43500b2659d43522a343ef` |
| `binance_open_recovery.py` | `830bd9e667b97e2818b3cb1520863a6f491192a1` |
| Offline wheel | `024da3f018cfbe985c3a88d5924d848aa319d1c3b6caa199b9872c9006f2cea3` |
| Offline source archive | `1af97e15c4bcb066851ff5167ef3eda401fbbe32b1a48f446f2b48d9b69a4686` |

## Compare supplied closing income

The closing receipt already retains the order's native fills with each
trade's reported realized PnL. The application now reconstructs the
per-trade amounts from those verified rows. The optional
`--income-evidence` file binds a supplied income list to the exact
execution scope and recovery digests. Inspection compares each scoped
closing commission with the opposite sign of the native trade commission
and compares realized PnL in the reported margin asset.

Each comparison requires the original symbol and trade ID. A swapped
per-trade PnL is rejected even when the two reported totals agree.
Transaction IDs are checked within each income type. A repeated trade
amount, inconsistent sign or different asset blocks the report. Missing
nonzero amounts and unmatched rows remain explicit. Fees paid or rebated
in a different asset retain that asset in the matched totals.

The comparison reports the exact digest of the supplied file. It leaves
funding and income without an attributable trade ID for separate review.
Receipt comparison is read-only. Positive USD-M application still needs
independent cash provenance and consumed-lot accounting.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The two-fill compatibility fixture retained SHA-256
`96e70f24a7937d077e39849de31ce963b19083cd08e39aae7844a452a4038aeb`
before and after the change. The recovery suite passed 613 tests on
Python 3.13 with two Windows-only skips. The focused scope passed 415
tests on locked Python 3.11 and 415 on the installed Python 3.14 wheel,
with one Windows-only skip each. All 105 changed executable lines were
covered. The new option appeared in identical installed console and
module help and in the regenerated Windows command metadata.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_futures_income.py` | `a3b7d70a22f76d998184681d6930990a50dacab5` |
| `binance_close_application_cli.py` | `3553f74c6bc44d27dcbd9f9de0c8f93f7e1045eb` |
| `binance_close_recovery.py` | `5701163a563b8e98719ab22791b9e6998672a3b1` |
| Offline wheel | `c1614d4e2020e7207ed10990fe65337976c3a57b2f4cd201c171ae06caf67f56` |
| Offline source archive | `226923f94a5134555b3d6e0077931cccd249660b97d920e0b832722c038f2bc8` |

## Compare original opening commissions

Version 2 of the local income file also binds the original opening
receipt digest. It compares opening commissions against their retained
trade IDs and assets. The report keeps the full original opening fees
separate from the selected closing amounts, including when both are in
the same asset. The selected close's proportional opening allocation is
shown separately.

A missing opening commission makes the comparison incomplete. A
conflicting amount or a transaction reused across the two legs blocks
the report. Version 1 continues to compare selected closing income.
Funding and independently attributable cash remain required for
application.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The paired receipt tests cover a missing or mismatched opening digest,
missing and conflicting fees, reuse of a transaction across legs, and
separate totals when the opening and closing fees share an asset. The
two-fill closing receipt reproduced its prior canonical digest.

The recovery suite passed 621 tests on Python 3.13 with two Windows-only
process-counter skips. The focused scope passed 423 tests each on locked
Python 3.11 and on the installed Python 3.14 wheel, with one skip each.
All 30 changed executable lines were covered. Shipped Python sources
matched the checkout in both offline distributions, and generating the
Windows command metadata produced identical bytes.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_close_application_cli.py` | `d40eaf7db0eadeb533c26f09108d89fb8ce63ebe` |
| `binance_futures_income.py` | `e4a771daff9c9b8760acee549e843a5ae90fc5d2` |
| `binance_open_recovery.py` | `f6be4d43faedc6a3621398b9c99d82991b163204` |
| Offline wheel | `75ffcacb1e384fd014aa4bb5c367ecf0389b46ac324678671f9bb9e9a25b4509` |
| Offline source archive | `53755e2a54beed890f9ee0eaeef87626b2cab42b6d2a11ae29e3d218a31f852a` |

## Compare cash components before funding

The receipt calculation lives in a shared observation module. Its new
`futures_cash_before_funding` field requires compatible margin assets and
an exact gross PnL match. It subtracts signed closing commissions and
the selected proportion of original opening commissions in each asset.
It preserves each amount as a fraction, keeps rebates positive and
omits the field when the gross comparison is unavailable or disagrees.

An original synthetic long with gross PnL of `0.01 USDT` yields
`-0.10 USDT` after the closing fee and `-0.000002 BTC` in opening
fees. A two-thirds reduction keeps the opening rebate and repeating
USDT fraction exact. Funding, independent income attribution and
cumulative lot application remain open.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The recovery suite passed 622 tests on Python 3.13 with two Windows-only
process-counter skips. The focused scope passed 424 tests each on locked
Python 3.11 and on the installed Python 3.14 wheel, with one skip each.
All 47 changed executable lines were covered. All 2,215 tracked Python
files compiled. The staged build inputs preserved the previous source
distribution file list and added the observation module. Both distributions
matched the staged Python sources. The original two-fill receipt digest
and the generated Windows command metadata reproduced their earlier bytes.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_close_application_cli.py` | `767557e9949b02c6691582437a541b48e4a26dc2` |
| `binance_close_observation.py` | `f5e022abfc03cf6f7252f70f8c98973e48665b88` |
| Offline wheel | `60583285c4c18591dd1bbac411da589c030baf4998f6684665807fa6d0183ff1` |
| Offline source archive | `017f2cb4cd2cabfe777560d153655e1e42cb4e742d9415aab30e46d3afd1a022` |

## Reconcile the local terminal lot history

Inspection checks the original opening and same-lot terminal receipts in
one journal snapshot. Each earlier retained order must precede the next,
request the quantity remaining after the previous execution, and keep
distinct native order and trade IDs. An earlier zero-fill attempt preserves
the residual quantity. A later order affects no amount for the selected
close when its verified order began after that close ended.
The versioned history digest binds the exact opening and ordered close
receipts to their enrolled scope. Adding a trailing zero to a prior
receipt's commission preserves the projected amounts and changes the
history digest.

In a synthetic chain, an original `0.003` lot has an earlier
`0.002` fill followed by a zero-fill attempt and a selected close with
`0.0005` executed. The report leaves `0.0005` and one-sixth of the
opening quote and commission. For `150` quote units and a `0.01 BTC`
opening fee, the residual is `25` quote units and exactly `1/600 BTC`.
Gaps, overlapping order times, a mismatched request quantity, conflicting
margin assets or reused native identities omit the history field. The
selected terminal receipt remains available. This verifies local terminal
evidence. Applied inventory, funding and independent account cash remain
release checks.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The recovery suite passed 634 tests on Python 3.13 with two Windows-only
process-counter skips. The focused scope passed 436 tests each on locked
Python 3.11 and on the installed Python 3.14 wheel, with one skip each.
Tests covered 58 of 59 changed executable lines. The uncovered branch
omits lot history when a caller supplies an opening summary without a
completion timestamp. The legacy two-fill close digest and generated
Windows command metadata reproduced their prior bytes. The wheel and
source distribution matched the staged application sources.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_close_application.py` | `3875d97b78842dc291e70bb1a03c40400be1942e` |
| `binance_close_application_cli.py` | `001e9cdc714212be9fd05d20bafd490d9af4bf79` |
| `binance_close_observation.py` | `2f0546d2dc018c0baa03e6650765ce9acf560c6f` |
| `binance_open_recovery.py` | `318c9d4d1b00c4c89b1b2d7bf8e300c240b2885a` |
| Offline wheel | `7d0ec548d646610c29e56b1c3a2474abcae50bc331063fe7691b6a17f21c41fb` |
| Offline source archive | `efd4311d75d94f34e3b22123811e358bfa8664b23c962fa7045d0234ef07b987` |

## Explain unmatched local income

Version 2 of the local income comparison now groups unattributed rows by
reason, income type and asset. Each group shows its row count and exact
signed amount. The report keeps these rows outside the matched opening
and closing amounts and preserves the incomplete status. Identifiers of
individual transactions stay in the supplied file.

The synthetic fixture keeps a `-0.15 USDT` funding amount from two
offsetting rows separate from `-0.07 BNB` funding in one row. It also
separates a different symbol, a wallet row without a symbol and an
income type unrelated to the retained trade. Version 1 retains its prior
result fields.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The recovery suite passed 635 tests on Python 3.13 with two Windows-only
process-counter skips. The close collection and income scope passed 92
tests each on locked Python 3.11 and on the installed Python 3.14 wheel.
All 21 changed executable lines were covered. All 2,215 tracked Python
files compiled. Both offline distributions matched the staged application
sources, and the legacy receipt digest and generated Windows command
metadata reproduced their previous bytes.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_futures_income.py` | `ea1ea095aac97c9a93bf530cfb920a222a71be83` |
| Offline wheel | `50bf3b0a167eb75ca7f2f5a23cc3c5f277cee4b940cbed82a505e8a907e08103` |
| Offline source archive | `13556ece732ab1b01ec2f8ea1e1d874d8aa8b0774ab027db72483e41aa1d0402` |

## Compare income across retained reductions

Version 3 of the supplied income file binds the enrolled scope,
opening, selected close and verified history digests. The prior
closing income group checks each earlier trade's commission and realized
PnL against the same retained journal snapshot as the selected close.
A zero-fill attempt participates in the history digest and contributes
no expected income. Funding remains in the unattributed groups.

The synthetic case keeps `10 USDT` of earlier realized PnL separate
from `2.5 USDT` for the selected close. It also reports the original
BTC opening fee separately. Missing income leaves the comparison
incomplete. The comparison rejects conflicting amounts, a repeated
transaction, missing margin evidence for an earlier fill or an unmatched
history digest. Version 2 remains scoped to the original opening and
selected close.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The recovery suite passed 645 tests on Python 3.13 with two Windows-only
process-counter skips. The focused scope passed 447 tests each on locked
Python 3.11 and the installed Python 3.14 wheel, with one skip each.
Tests covered all 39 changed executable lines, including a first close
with no earlier trades. The offline distributions matched the staged
application sources. The legacy two-fill digest and generated Windows
command metadata reproduced their prior bytes.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_close_application.py` | `47677cfb5aa948823afa10b8488d0cdb7f618a09` |
| `binance_close_application_cli.py` | `b192597acc4a5f877d7e7cc60d9d70a1ee44773b` |
| `binance_futures_income.py` | `33efbce1cec830f27f4fe04fcf1377abdb0b1417` |
| Offline wheel | `3b78d17a519e8cb3efc56070f03fe80afd95c78c8f133cabed551d36c630d899` |
| Offline source archive | `4688514c125c0572ef5f2177c4d4f9de5b7ac0eb73eb57ba4098aee14c54c3ac` |

## Place reported funding times against retained fills

The initial version 3 comparison placed same-symbol funding rows on the
verified local reduction timeline. Each entry referred to its row in the
supplied file. It reported the exact quantity between reduction fills,
starting at the original opening's terminal update. Zero-fill attempts
left the local quantity unchanged.

The synthetic chain reports `0.003` before the first partial reduction,
`0.001` after that reduction and a zero-fill attempt, and `0.0005` after
the selected partial fill. A full selected fill leaves `0`. All funding
rows remain in the unattributed totals. Crossed-margin funding updates can
identify a symbol and wallet change without sending a position. The local
timeline needs independent account and lot evidence before any cash
allocation.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command) · [Binance account updates](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/user-data-streams#event-balance-and-position-update)

The recovery suite passed 655 tests on Python 3.13 with two Windows-only
process-counter skips. The focused close and income scope passed 216 tests
each on locked Python 3.11 and the installed Python 3.14 wheel. Coverage
reached all 35 changed executable lines. The installed candidate also
verified that two fills at the same millisecond both contribute to the
following quantity and leave their shared boundary unresolved. The wheel
and source distribution matched the staged application sources. The legacy
terminal receipt digest and generated Windows command metadata kept their
prior bytes.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_futures_income.py` | `4ab97f023ff96de4a647f7dc76e1e4f72ca6ad8f` |
| Offline wheel | `b7eb7e88e838b863c4bcba9bd28adf9f9b7cc9815c24543a57b2819b76e0a2cf` |
| Offline source archive | `27544f06fa4ad0345a3702d2017be453f85554e7d75f08e5bc4cf47e7de0266a` |

### Include retained opening fills

The version 3 comparison uses the opening fill quantities and timestamps
already verified with the opening receipt. A timestamp after a known opening
fill and before the terminal opening update can report
`within_opening_execution` and the exact local filled quantity. A timestamp
at a fill time or the terminal opening update remains an execution boundary.
A timestamp before the first fill lacks a local quantity.

The synthetic two-fill opening reports `0.001` between the two fills and
`0.003` after the second fill before its terminal update. Funding exactly
at either fill has a null quantity. The existing `0.001` after the subsequent
partial reduction still reconciles. The report keeps all funding rows
unattributed and leaves the journal and inventory intact.

The two-fill case reproduced the missing opening quantity on the parent
revision. Python 3.13 source, locked Python 3.11 and installed Python
3.14 each passed 487 tests and skipped two Windows process-counter
checks. All 11 changed executable lines were covered. Wheel and source
distribution contents matched across 614 application modules.

| Reviewed record | Git blob or SHA-256 |
| --- | --- |
| `binance_futures_income.py` | `25001edacfee2e3dfb667fa0f063d36732fb8572` |
| `binance_open_recovery.py` | `7b0feea35577963461c9a0a2701a112e52a82ff5` |
| Offline wheel | `11b420a9e9386d118db8f1b312afd9222fce443f9d52e4dee4226210fc9b1b82` |
| Offline source archive | `d84f139aac60bd4117f6ecf63e45d0ae262531368ffa2467693b7984cf16d040` |

### Bind the supplied income window

Version 4 extends the opening, close and history digest bindings with
an inclusive supplied income window. Its start must cover the original
order creation and its end must cover the selected close's terminal update.
Every row is checked against the interval before cash matching. The
result gives operators the exact bounds under `supplied_income_window`.

The comparison rejects an omitted window, invalid timestamps, reversed
bounds, an incomplete span, a changed history digest, or a row outside
the supplied interval. Rows exactly at either endpoint remain eligible
for inspection. The income file and journal stay available for further
verification. Release acceptance still requires the source export and
independently verified account coverage.
[Operator income procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

Eight version 4 cases reproduced the missing interval support on the
parent revision. The broader interval checks passed 496 tests with two
Windows-only process-counter skips in each Python environment. The
final operator scope, including the plain-text output, passed 348 tests
on Python 3.13 source, locked Python 3.11 and installed Python 3.14.
All 23 changed executable lines were covered. Wheel and source archive
contents matched across 614 application modules.

| Reviewed record | Git blob or SHA-256 |
| --- | --- |
| `binance_futures_income.py` | `198c28eac4bdd950a45ac3b4d8464db29d9a994f` |
| `binance_open_recovery.py` | `9b5be4520c26e27c9953059f31e8f7b4babd68bb` |
| `binance_close_application_cli.py` | `83869c9e9e20a9b5d1be7cdbbda6f61dee4b962b` |
| Offline wheel | `57ce133ddc44e99c748cb38acf069e815e77a12be7a46b5038dcdae4ae906d41` |
| Offline source archive | `21bdad6fd93072193e4529116391344746b27d14082e667d68f02bc434ecd6f3` |

### Report the required income window

The initial inspection now shows the earliest and latest required
timestamps for an export. JSON places them under
`terminal_observation.futures_lot_history.required_income_window`. The
plain-text command prints both millisecond values. Version 4 compares the
supplied interval against the same required window computed from the
verified opening and selected close. A later order leaves the selected
window unchanged. An incomplete retained chain leaves the window unavailable.

The regression tests reproduced the missing bounds for a complete chain
and for a chain containing a later order. Python 3.13 source, locked
Python 3.11 and installed Python 3.14 each passed all 348 focused tests.
The tests covered all 11 changed executable lines. The built archives
matched across 614 application modules.

| Reviewed record | Git blob or SHA-256 |
| --- | --- |
| `binance_close_application.py` | `8efcf686defefcd0111ed357a38b20ac0ba0a7f0` |
| `binance_close_application_cli.py` | `d3d75a67225df2ac6c3a320b3d70c409dd847a4d` |
| `binance_close_observation.py` | `bf01e7820139d16def8d5ad2630cab8d311536ab` |
| `binance_futures_income.py` | `699674df3d673737778016f5c7b713c9a0f1a4c5` |
| Offline wheel | `f97a7b564e00289bd9fe45f58ab2b6bdb4b6288908a55ab6500971f65110b73c` |
| Offline source archive | `0f8ee27c715e2881e3eb139a0f412551e317b3ec3296c40729e11d2ba677f343` |
