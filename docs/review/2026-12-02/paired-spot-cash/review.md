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

Nonzero residual inventory and original-source reconciliation of undated
completed records remain separate
implementation steps. Large histories need an independently validated cash
checkpoint before they can exceed the synchronous replay budget. The tests
used constructed orders and provide no account or profitability qualification.

## Active commissions before a second acquisition

The installed `ebbd0a4ef` wheel recovered a synthetic sale of 10 BTC for
1,000 USDC. The venue receipt charged 10 USDC. The signed guard reported
zero daily loss and the operator submitted a second BUY despite a 1% daily
limit on a 1,000 USDC reference. The fixture retained free BTC and USDC, so
the outcome did not depend on zero-balance formatting.

The journal now exposes paid commissions from the latest validated cumulative
observation of each leg. Opening admission and the signed guard read those
fees with the positions and completed cash in the same transaction. An active
quote fee lowers marked cash until the settled movement replaces it. A known
fee in another unit blocks a new acquisition pending attributable valuation.
An unresolved operation retains ownership of its existing closing path.

Three command regressions cover a direct acknowledgement, a lost response and
a partial fill that grew from a 5 USDC fee to 10 USDC. At 5 USDC the guard
reported 0.5% daily loss. At 10 USDC the second acquisition stopped before
reservation, with one native write and no settled losses. A matched
sell-then-buy at two different prices separately verified the one-unit fee
reserve clears exactly once when the original base is restored.

The source selection passed 831 cases with two platform skips and covered all
49 changed executable lines. Locked Python 3.11.18 and installed Python
3.14.10 each passed 287 cases with one platform skip. The wheel built from
the source distribution matched all 600 Python modules. Its SHA-256 is
`ad44743f1ce18151d5285b7d51f22a47f4bdf7a9eb827df28148d6f9c2158462`.
A replacement process opened the same SQLite 3.53.1 profile, reported the
10 USDC commission through the installed status command and rejected new
risk at 1.00% with the original journal and profile files intact. The
replacement receipt SHA-256 is
`ae7ea5b1529a52f96bb22b450abf0c9556b2d53503667047ff18599852a3cbbc`.

The hosted Windows lifecycle fixture on `ebbd0a4ef` omitted timestamps and
reused two native order IDs across 24 independent operations. Its second
opening hit the new historical cash check. A portable regression reproduced
the same failure. The synthetic venue now gives each order and trade its own
stable ID and returns its original native event time on recovery. The
unchanged Windows resource limits still exercise all 24 interrupted pairs.
The portable run completed 48 submissions and 48 recovery reads with zero
net quote movement. [Original Windows result](https://github.com/strmt7/simple_ai_trading/actions/runs/46939661142/job/143670482519)

Hosted Windows passed the 24-cycle resource check on `5f05782de`, with
840 terminal and recovery cases and 312 Polymarket cases passing. The
installed Python 3.14 job passed 126 cases with 16 optional skips.
[Windows run](https://github.com/strmt7/simple_ai_trading/actions/runs/46944957095/job/143690424144) · [Installed run](https://github.com/strmt7/simple_ai_trading/actions/runs/46944957095/job/143690424827)

| Reviewed path | Original boundary examined | Candidate Git blob |
| --- | --- | --- |
| `binance_spot_roundtrip_intents.py` | Commission extraction, fill validation and signed movements | `309b493fe7280dad1a6f6450f9e4c40bb6d48a87` |
| `binance_spot_roundtrip_cash.py` | Complete module including original scope and unit comparison | `c8658a9ecb993efc74e4cc23b8ab742be310b78e` |
| `binance_spot_roundtrip_cli.py` | Original record validation and local status projection | `d4595eb8ba878d430bb8543696f194209f02011d` |
| `binance_capital_policy.py` | Transactional policy admission through decision | `764cfe7284011fe33ffe5be126cfacd2657c8f03` |
| `binance_capital_state.py` | Complete supplied-snapshot evaluation | `3ebda257ad56a0c8660156e85abca0cdbb2ef1d4` |
| `autonomous.py` | Signed loss guard and owned management | `6901f33ebefabb482ee14439b3fc0c897c76fa5e` |

## Native order and trade ownership across pairs

The installed predecessor `5f05782de` completed a second synthetic pair
when its first acknowledgement repeated a native order or trade ID from
the previous pair. Both directions accepted both kinds of conflicting
evidence and attempted four native submissions in total. The candidate kept
the second pair at `FIRST_UNKNOWN` and stopped after three submissions in
all four cases.

The journal checks observed identities by symbol against ordinary Spot lots
and completed pairs in the same position transaction. Its signed cash
projection applies the same checks to older pending records. The final SDK
callback repeats ownership verification before a receipt-owned second SELL.
A test inserted a competing ordinary ledger claim after local reservation.
The callback refused the sale while retaining `SECOND_UNKNOWN` and Stop.
The command tests cover both directions, both legs and both types of repeated
ID. In all eight cases an exact read recovered the uniquely owned receipt
and completion needed no repeat submission.

An installed wheel built from the older Git tree wrote three original
SQLite journals. The installed candidate refused policy evaluation and
either second-leg reservation or local completion where applicable. It
preserved all three journals byte for byte.

| Original recorded phase | Original and reopened database SHA-256 |
| --- | --- |
| First leg terminal | `5e399eca11976481ed4b69311d57d2841bbce5f9c420d75a6726a8194552f8b9` |
| Second leg terminal | `2f9552aee6c30c663c33376514da8707a76794a9c4d238a9813974bbe76a3472` |
| Complete | `43e815547a477bbc4fb8f67be6671237ac372a56d1b2320e910883f8dc99c57f` |

Python 3.13 passed 842 focused cases with two skips and covered all 61
changed executable lines. Locked Python 3.11.18 and installed Python
3.14.10 with SQLite 3.53.1 each passed 307 cases with one skip. The
wheel built from the matching source archive had SHA-256
`2cda50c3ea783dd85e671ac0202f7c8864acd2bcff679aab70e1ca9b125a86b6`.

The synthetic lifecycle completed 24 interrupted pairs with 48 native
submissions, 48 recovery reads and zero net quote movement. A separate
4,096-pair rehearsal read 5,017,592 canonical bytes, refused a duplicate in
the last record and measured 0.669 s for the ownership check and 1.112 s
for settled-cash replay on the test host. Larger histories need a bounded
ownership lookup independent of cash replay. The ordinary Spot writer
still needs equivalent verification for a claim that arrives after a paired
receipt is persisted.

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `binance_spot_cash.py` | Native order and trade IDs on ordinary Spot lots | `0636377ad8c705cefba10701bebf43ff720451d0` |
| `binance_spot_roundtrip_intents.py` | Receipt validation, transactional ownership and preservation | `f848484bb6520ad0618f5fc0370ea64b69ab1aca` |
| `binance_spot_roundtrip_execution.py` | Final SDK dispatch of a receipt-owned sale | `136b024fb53dd1be9a8aab6648a2aa6972fb15a8` |
| `binance_spot_roundtrip_cash.py` | Shared occupied IDs across pending and completed receipts | `c15ded7aeef2cc28bdd780e6918b7be66fa8b68b` |

## Ordinary Spot writers and paired receipts

The installed predecessor wrote a new ordinary Spot lot when a synthetic
acknowledgement reused a completed pair's native order ID. It also wrote the
lot when the order ID was distinct and a trade ID was reused. Both operations
entered `RECORDED`. In the installed replacement, each acknowledgement
left the ordinary obligation at `UNKNOWN`, with one synthetic submission
and zero new lots. A distinct acknowledgement still recorded its lot. A
separate test accepted equal IDs on a different symbol.

The two ordinary acknowledgement paths and both terminal application paths
check observed IDs against completed pairs and the active paired operation
inside the position transaction. The exact zero-fill application checks the
order ID. The close path also checks trade IDs supplied by an exact recovery
read when the original ordinary lot has no cash receipt. Conflicting
terminal evidence preserved the original journal bytes, inventory and Stop.
Tests cover acknowledged and recovered closes, including the case where
the order ID is unique and the earlier pair owns the trade ID.

The previous installed wheel failed seven new command and application
regressions. The final source passed 1,041 focused tests with three skips
and covered all 27 changed executable lines. Locked Python 3.11.18 and
installed Python 3.14.10 with SQLite 3.53.1 each passed 387 cases with one
skip. The final wheel and source archive passed complete module, build
manifest and core package checks. The wheel SHA-256 was
`a8f6e3f3bca1046e7e896177e22cab9ccefccd87bb242e683f29951b19ac8c2c`.

Hosted Windows at `a1516c53c` passed 854 terminal and recovery cases,
312 Polymarket cases and the native package smoke. Hosted installed
Python 3.14 passed 126 cases with 16 optional skips.
[Hosted verification](https://github.com/strmt7/simple_ai_trading/actions/runs/47069001779)

A close with incomplete historical entry evidence keeps its current
accounting representation. Extend the durable identity projection to carry
independently verified fills from those older lots, and qualify a bounded
lookup against the original records before increasing history limits. The
current checks cannot reconstruct IDs omitted from older completed records.

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `positions.py` | Atomic ordinary acknowledgement and inventory writes | `a50e9e3497d82d8ecb11fa40dc4b5d2a7a8e147a` |
| `binance_spot_cash.py` | Symbol-local opening and closing trade identities | `950c1d724588dcd953442c4436c0051c2d8eab93` |
| `binance_spot_roundtrip_intents.py` | Shared snapshot of pending and completed native IDs | `b71f7aee140df3410e5551bb3145e15763cafd83` |
| `binance_open_recovery.py` | Exact zero-fill and filled Spot application | `f34fb688ef40ceb00d61c5bf3586861428f9cd45` |
| `binance_close_application.py` | Terminal application before inventory replacement | `b373d587a8ca8d311cfc80059ca74c8550b1278d` |
| `binance_owned_execution.py` | Native close acknowledgement and recovered trade page | `1722bc5432cdeded87873eb2c1fab2ce3b331b33` |

## Count loss streaks by recorded close time

The capital evaluator now uses the chronological loss count for ordinary
and paired closes. A gain reconciled after newer losses still belongs at
its original close time. When a loss shares a timestamp with a gain, the
guard chooses the longest trailing streak consistent with the recorded
timestamps. The resulting loss-streak lockout blocks new entries.

1. Retain two losses, then append a gain with an earlier recorded close
   time. Restart and confirm a two-loss policy still blocks the next entry.
2. Repeat with the gain and first loss sharing a timestamp. Confirm the
   guarded decision still uses a two-loss streak.
3. Give the gain a strictly later close time. Verify it clears the streak.

The persisted ledger reproduced incorrect admission in the first two
cases. An offline preview checked all six record orders for each gain
time and retained all 243 existing decisions for uniquely ordered controls.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 161 tests. The persisted-ledger tests and opening-policy scope
covered the changed decision line. The built wheel matched 615 application
modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `775684627ee31b706ce510fa0c8a15b34ead9df9cae190fe7e4e75021cb837d3` |
| Source distribution SHA-256 | `02438cc4696efca61c1da81d01a9a25683fbd8a5d63639f245864259c26c1bdc` |
| Capital evaluator blob | `3e9f02ab4f191f81ea40020cdebe0febabf2dfc2` |
| Cash chronology blob | `78db3ee654d45b36e2cae726acddd4fb8a6a44f4` |
| Record-order preview receipt | `e962da34d8ec1984f5bb3b7e907bb05f75e727491703ff4a783583eaaa5b88ee` |

## Preserve owned reductions during a loss lockout

A loss-streak decision blocks opening and keeps the existing position
eligible for routine reduction. The loop retains that entry decision for
the current iteration even when a profitable reduction clears the streak.
A fresh evaluation uses the newly recorded close time and realized cash.

1. Retain two earlier realized losses in the ledger and one open paper
   position. Provide a qualifying take-profit observation and an eligible
   opening signal in the same iteration.
2. Verify the paper broker closes the existing position and records its
   realized cash. Inspect the ledger and confirm the same iteration opens
   no new position.
3. Evaluate the opening gate again after the recorded close. Verify
   the new cash history is available to the policy.

The parent stopped with the owned position still open and awaiting
reconciliation. The candidate exercised ordinary paper close, cash
projection and opening admission through the autonomous loop.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 326 tests. All five changed executable lines were covered. The
built wheel matched 615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `38202c038e3afa81d61605d5b56af9893b06bbe9d9fa682c04a81a11a14054f8` |
| Source distribution SHA-256 | `2e8b227f60134b7397e0bb0fd873a3aba38e92bf4b6de2f886dbc357d12757f3` |
| Autonomous loop blob | `bad01850bfb02c87d1fb611fe643d255e6bf84e1` |
| Capital evaluator blob | `68c1e619a8e9978938e4e78fb87d7529bb172057` |

## Compare cash loss before reporting rounding

The shared capital evaluator compares the cash fractions from its
settled and marked valuation with each configured limit. Reporting values retain
their existing numeric representation. Cash at or above an enabled
daily, session or drawdown limit triggers the original reduction decision.

1. Supply an exact paired settlement in USDC with a 1,000 USDC
   reference. Set one limit at 1% at a time.
2. Check losses just below, exactly at and just above 10 USDC. All
   three cases display the same percentage. A decision to reduce is
   eligible at and above the threshold.
3. Exercise enrolled policy, exact paired fees and offline paired CLI
   admission through the same evaluator.

The baseline reduced for the below-limit case at all three thresholds.
Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 141 cases with zero failures, errors or skips. All 15 changed
executable lines had coverage. The wheel matched all 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Capital state Git blob | `1b8293f6a82a310506ad6ce60ededd9b519899f7` |
| Baseline JUnit SHA-256 | `be34f451245b2ce46ec69aec0d3306bab8ba5717ba899609679410c3f162824f` |
| Source JUnit SHA-256 | `62e1c9f85509ee8d4787ae3f5d9af6f53f4f870e7ccc4313ad1ff126b81e9e5f` |
| Wheel SHA-256 | `9761f093f6f56ad7f65157cb16ed8fb201dfed4e0c84a8a91dd43be65d347a4e` |
| Sdist SHA-256 | `2a1e3eeaf1a53bd71746663da113c4e90aa7f69ba001c5c1db36015263c72927` |

## Qualify native marks and settlement quote assets

The capital evaluator adds native Spot marks using the receipt's cash
fractions. Legacy marks keep their established price and quantity
calculation. Settled rows qualify their instrument and policy quote
asset before their amounts enter the cash total.

1. Mark a verified native lot carrying an entry fee just below, at or
   above the daily loss limit. Verify the decision follows the measured
   fee, including when all displayed percentages are identical.
2. Mark two units at a finite price whose full inventory value exceeds
   the runtime's numeric range. Confirm the cash valuation reports
   unavailable and leaves the original lot available for reconciliation.
3. Pair a verified loss with apparent profits labeled with a bare quote
   or a malformed symbol. Verify quote qualification blocks admission.
   Check the same-quote and legacy mark fixtures.
4. Replay 4,096 constructed closes through both revisions. The same
   cash decision and reported metrics require three ledger traversals
   after the change, compared with eight before it.

The pinned Python reference explains the different values obtained from
decimal text and a binary float when constructing a fraction. The
focused source Python 3.13, locked Python 3.11 and installed Python
3.14 scopes each passed 231 cases. All 19 changed executable lines
had coverage. The wheel matched all 617 source modules.
[Python fraction construction](https://docs.python.org/3.14/library/fractions.html#fractions.Fraction)

| Verification artifact | Digest |
| --- | --- |
| Capital state Git blob | `9b8ae99f67da56df3117418a3016c07d5232d0ec` |
| Baseline native mark JUnit SHA-256 | `5478a49adaa24f3522e977d1c8596e3146a207994b203bba3d5d311b8fef4141` |
| Baseline mark range JUnit SHA-256 | `95389797a1f8e14972926ef8daf477221a6c6af2b5467c5b8d6d6637eef0b264` |
| Baseline quote scope JUnit SHA-256 | `3a7b7dab268b918c785ee1a5786a72842788e06fbc49c71d8b744548dbabfaa3` |
| Ledger traversal receipt SHA-256 | `9564a9dccc0634973e2511f3b2e3ecac8648b69a05c81ab1df78ae22fbab3c1f` |
| Python fraction source SHA-256 | `5fb441065196dacfac3c785b49f9e5937c54169918e26785d6ce03998504b747` |
| Source JUnit SHA-256 | `4700f9161fc35579d7edbe1ef35931f03e96472eeea3ba567aa1666f0cafb64e` |
| Wheel SHA-256 | `4200f0ad9b348a26b943a7e2663e0ee7b5c363f7f567d946a6270258e3bb1bae` |
| Sdist SHA-256 | `e6996a6a2e874a535cc385fca90425555556f670582c5ec76f1a91ed433d52a5` |

## Qualify the numeric range of native Spot marks

Native Spot cash uses the position ledger's finite number check for
marks. The receipt quantities, paid commissions and admitted mark
remain exact during cash valuation. An out-of-range mark reports a
native cash validation error.

1. Value an original Spot receipt using a normal market mark. Compare
   the resulting value and return fraction with exact quote cash.
2. Supply a positive integer outside the supported numeric range.
   Verify the receipt valuation rejects it through the documented
   native cash error path.

The parent raised an overflow during numeric conversion. Source Python
3.13, locked Python 3.11 and installed Python 3.14 each passed 290
cases with zero failures, errors or skips. All 3 changed
executable lines had coverage. The wheel matched 617 source
modules.

| Verification artifact | Digest |
| --- | --- |
| Native Spot cash Git blob | `4318951ed21e6910b18804d62122190644696d99` |
| Baseline JUnit SHA-256 | `ab6feaae3baf1078f10f67009f886a48cfdbf161192ac84998f28aeed6aa5662` |
| Source JUnit SHA-256 | `63560b444f90a0c9c6e15b3ddbcf1821fd1ddc3fcc9067d34ddc82cc16b646c1` |
| Wheel SHA-256 | `689c8adcd8c77bb31f1544c4183f52c7cf25ffd3b982cad2ee5db7d73b124fb6` |
| Source distribution SHA-256 | `9a742b3d1313524fd18de3944a5b6202c95b10ac3b8fdf8bbbbdcd13ea51a2eb` |
