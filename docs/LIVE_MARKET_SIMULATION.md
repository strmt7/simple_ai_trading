# Live-Market Simulation Notes

Simple AI Trading backtests are intentionally pessimistic. A strategy that only works in a frictionless candle replay is not acceptable for autonomous day trading.

## Research Baseline

For forward maker research, full-fill support and execution accounting are
distinct. An incomplete full-fill label may contain partial exposure; equal
quote notionals at unequal prices leave unmatched base quantities. Reconcile
net delivered quantities, cash, residual inventory, cancellation races and
terminal costs before using a support label as PnL. The
[September 4 audit](review/2026-09-04/maker-execution-semantics.md) preserves
historical implementations and explains the required quantity-aware successor.

`PaperOrderJournal.inventory_cash(opening_intent_id)` reconstructs recorded BUY
inventory cash for `binance-spot` and `polymarket` from a consistent journal
snapshot. It preserves partial quantities and recorded quote fees, allocates
entry costs chronologically by FIFO, and includes parent-bound sales/settlement.
`requires_inventory_protection` becomes true on the first partial fill; this is
a diagnostic, not an automatic stop-order controller. Existing owned-close
execution can reduce that inventory while the opening remainder still blocks
new exposure. See [the partial-cash review](review/2026-10-07/paper-partial-cash.md).
The call must be outside an existing transaction. It rejects ambiguous equal-time
economic events, unsupported shorts/futures, broken ownership and impossible cash.
Rational reconstruction is exact for recorded quantities/averages/quote fees,
not for upstream rounded per-fill cash. Quote currency, native fee assets/source
origin, missing late fills, liquidation costs and training integration are not
qualified; `native_cash_qualified` and `profitability_claim` remain false.

Primary references used for the current design:

- Binance Spot testnet and market data docs: https://github.com/binance/binance-spot-api-docs/tree/master/testnet and https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md#market-data-endpoints
- Binance USD-M futures kline docs: https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data
- Binance rate-limit guidance for backing off on `429`/`418` and tracking request weight: https://github.com/binance/binance-spot-api-docs/blob/master/web-socket-api.md#rate-limits
- Binance WebSocket stream constraints: https://github.com/binance/binance-spot-api-docs/blob/master/web-socket-streams.md
- Binance USD-M routed WebSocket contract: https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Connect
- Binance USD-M public depth/BBO streams: https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/ws-streams/public
- Binance USD-M market aggregate-trade stream: https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/ws-streams/market
- Binance USD-M futures leverage endpoints: https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/account and https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/trade
- Binance account commission endpoints: https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/account and https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md#query-commission-rates-user_data
- Cont, Kukanov, and Stoikov on order-flow imbalance and price impact: https://arxiv.org/abs/1011.6402
- Almgren and Chriss on participation-aware execution impact: https://doi.org/10.3905/jpm.2001.319476
- NautilusTrader backtesting concepts: https://nautilustrader.io/docs/latest/concepts/backtesting/
- QuantConnect slippage modeling concepts: https://www.quantconnect.com/docs/v2/writing-algorithms/reality-modeling/slippage/key-concepts

## Implemented Controls and Evidence

Execution cost is symbol-specific where market data exists.

Fixed-base closes size modeled exit impact from held base quantity times the
exit reference price. They do not reuse entry notional after prices change.
Backtests and payoff labels share this rule, reject invalid/overflowing quote
values and tag newly generated payoff experts with
`causal-adv-square-root-fixed-base-v3`. The
[source-bound repair](review/2026-11-11/model-utility/review.md) preserves earlier
artifacts; they require new qualification rather than a metadata retag. This
fix does not turn impact proxies or assumed liquidity into native fill evidence.

Autonomous decisions now veto incompatible `signed_payoff_` expert cost tags
before inference and again after feature work or a paper fallback fit. A veto
uses a fresh price-only decision and blocks entry while retaining the existing
owned-close loop. The heartbeat reports the reason. Historical artifacts remain
readable and unchanged. This [entry boundary](review/2026-11-11/model-entry/review.md)
does not qualify a matching tag, other model families or every execution caller.

- `ticker/24hr` supplies quote volume and trade count.
- `ticker/bookTicker` supplies bid/ask spread.
- Authenticated startup queries the account- and symbol-specific commission
  endpoint. A promoted model is rejected when its recorded taker-fee
  assumption is below the current account rate. Offline futures research uses
  a 4 bps taker floor and offline spot research uses a 10 bps floor unless a
  higher stress rate is configured. These are unverified fallback assumptions,
  not claims about a particular account.
- `data-sync` now persists a typed top-of-book history with bid/ask price,
  bid/ask quantity, mid price, spread bps, and top-level notional depth in
  SQLite, while still retaining the raw exchange payload for audit.
- `archive-sync` ingests official Binance public archive ZIPs directly into
  the same SQLite store. This is the preferred path for 1-second spot history
  because Binance REST klines support `1s` but paging years of second-bars
  through 1,000-row REST pages is unnecessarily expensive. USD-M futures `1s`
  evidence uses official Binance `aggTrades` archives aggregated into
  one-second candles because USD-M futures kline archives do not publish `1s`.
  No-trade seconds are carry-forward candles with zero volume and zero trade
  count; they preserve time continuity without inventing traded liquidity.
  Operators can pass `--symbols` for an explicit batch or `--top-symbols N`
  with `--quote-asset` to auto-rank liquid symbols from current exchange
  metadata before archive ingestion. This keeps the BTC/ETH/SOL research path
  automatic without relying on stale liquidity assumptions. Large second-level
  backfills should use `--start-period`, `--end-period`, and `--plan-only`
  first; the plan reports listed, filtered, selected, first, and last archive
  periods, known official ZIP bytes and the count of selected files with
  unknown sizes before any download starts. Non-plan downloads with a
  positive `--max-planned-gb` (`50` by default) require a known positive
  size for each selected ZIP and must fit the cap. Narrow the period
  window, obtain complete listing metadata, raise the cap, or explicitly
  choose zero only when deliberately disabling the byte limit.
- Archive downloads compute SHA-256 locally and, by default, verify Binance's
  `.CHECKSUM` sidecar when it is available. A checksum mismatch fails before
  any candle rows are written. `--require-checksum` makes missing sidecars a
  hard failure for promotion-grade data builds; without it, unavailable
  sidecars are recorded as `checksum_status=unavailable` for audit.
- `microstructure-capture` uses the current routed USD-M stream contract rather
  than mixing incompatible products on one socket. Depth and best-book updates
  arrive on `/public`; aggregate trade flow arrives independently on `/market`.
  The recorder timestamps both at receipt, merges them through a bounded queue
  and 20 ms reorder window, requires depth, BBO, and trade evidence per symbol,
  and fails on queue overflow, a stuck receiver, sequence gaps, crossed books,
  invalid messages, or a missing REST-snapshot bridge. Aggregate messages retain
  their real quantity while exact native `f`/`l` IDs recover the underlying fill count used
  by the historical raw-trade feature contract. HftBacktest normalization uses
  a deterministic adapter copy; the immutable raw capture remains unchanged.
  The current stream schema distinguishes USD-M from COIN-M with `st`.
  Capture and replay reject an explicit value other than the native integer
  one; old messages without this field still require independent route and
  symbol qualification. A mismatched physical route or combined stream
  records an invalid event; the original selected-symbol bytes remain
  available, but the synchronized derivative is withheld.
  Captures are capped at 23 hours because Binance disconnects every WebSocket at
  24 hours; multi-day evidence must use separately hashed capture segments.
- `impact-capture` is the stricter prospective Round 73 path for BTCUSDT,
  ETHUSDT, and SOLUSDT. It stores exact public USD-M WebSocket and REST bytes,
  typed events, synchronized top-20 books, receipt clocks, rate-limit evidence,
  and a frame hash chain in `data/microstructure.duckdb`. Transport recovery
  terminalizes the affected attempt, applies bounded backoff, and starts a new
  run from fresh snapshots; disconnected fragments are never pooled into a
  qualification. Probe mode defaults to 30 seconds. Qualification mode defaults
  to one uninterrupted hour and exits nonzero unless every frozen feed and
  integrity gate passes. `impact-audit` replays the stored frames and verifies
  raw, typed, and frame hashes with bounded 64-frame table reads rather than a
  query per message or an unbounded full-run event preload. The v2 contract
  applies `st=1` at the stream-specific live
  path: `data.st` for aggregate trade and mark price, and `data.o.st` for
  liquidation snapshots. It also requires the wrapper name to match the exact
  symbol stream. A malformed or unknown WebSocket receipt is persisted first as
  hash-chained `rejectedWire` evidence and then invalidates the run; it cannot
  disappear between socket receipt and failure reporting. Contract v1 remains
  immutable and auditable for historical runs. Neither command authenticates,
  places orders, or supplies model, P&L, or profitability evidence.
  Contract-v2 qualification run `5d89804a8f404d9b80b3a3ce2d796561`
  completed one uninterrupted hour and passed a separate full replay audit;
  that qualifies this capture for Round 73 feature-pipeline diagnostics only.
  The v2 indexed layout is not approved for long-duration capture. Compact v3
  preserved exact-wire and typed-event replay but its first live probe failed
  closed during terminal latency reporting and cannot be reused. Compact v4
  restores provider event time, retains backward audit for v1-v3, and enforces
  an absolute DuckDB-plus-WAL cap with a 512 MiB stopping reserve. Its 30-second
  and three-minute public-feed probes passed fresh-process audit. Those probes
  authorized one v4 one-hour qualification attempt. Run
  `ec6d54470ef04b0baddc73fd0e27fd5b` passed the in-process and fresh-process
  replay gates, authorizing bounded feature-pipeline diagnostics only. Its
  checkpoint profile transferred about 56,293.5 MiB of process writes for
  629.5 MiB of physical growth. This is not a physical SSD-wear measurement,
  but it blocks v4 multi-day capture until a bounded WAL/checkpoint policy is
  frozen and measured on the same real feed.
- `data-health` is the pre-training database gate. It emits machine-readable
  row counts, UTC spans, expected rows, coverage ratio, gap count,
  archive-status counts, and checksum-status counts, and it exits nonzero when
  configured minimum rows, maximum gaps, coverage ratio, archive errors,
  checksum mismatches, or required verified checksums are not satisfied.
  Bounded windows count missing bars at the requested start and end timestamps,
  not only gaps between stored candles.
- Promotion-grade `tools/optimization_round.py` runs can use the same checks
  with `--require-prefilled-data`, `--min-data-rows`,
  `--min-coverage-ratio`, `--max-gap-count`, and
  `--require-verified-checksum`. In that mode optimization records
  `data-health.json` and blocks model training/backtesting for a symbol before
  any network backfill can hide missing or unverified archive data.
- `data-sync --full-history` pages backward through exchange klines with the
  venue maximum request size until no older rows are returned. Recent bounded
  syncs remain available for incremental refreshes, but reports label them as
  recent-limit evidence rather than full available history.
- Sync results record kline request count, rows received, coverage ratio,
  gap count, and Binance used-weight/order-count headers when the exchange
  provides them. This makes API usage cost auditable while keeping paging
  efficient.
- `api-budget` reads that rate-limit state from SQLite and refreshes it at
  most opportunistically. The Windows app bottom bar uses the same command.
  Signed `live --live` startup and authenticated autonomous startup are blocked
  when a current sample shows any known Binance request-weight or order-count
  window is at least 80% consumed, or when the exchange returns a `Retry-After`
  value.
- Authenticated autonomous execution now uses a shared execution-lifecycle
  preflight before signed startup, operator stop, risk-close,
  auto-close-threshold closes, and every live open. The lifecycle gate checks
  local ledger integrity, non-mainnet endpoint status, credentials, risk
  policy, API-budget headroom for opens, signed account reconciliation, bot
  ownership evidence, and open-position capacity. Risk-policy failures block
  new entries but do not block verified bot-owned closes; reconciliation,
  ledger, ownership, and external-exposure failures block both opens and
  closes because they can cause the app to touch a stale or user-owned
  position.
- `backtest`, `backtest-chart`, and `backtest-panel` can use
  `--execution-db data/market_data.sqlite` for top-of-book stress assumptions.
  The read-only lookup selects the latest book captured and ingested by the
  observation time. The report records the source, spread, top-level depth,
  timestamp, liquidity score and any availability or staleness warning.
  Exact clocks, finite nonnegative spread and finite positive depth are
  required before the selected row can supply the execution profile.
  Use the applicable replay dataset to qualify execution at individual
  candle times.
  [Execution profile verification](review/2026-12-04/market-coverage-evidence/review.md#read-execution-profiles-at-the-observation-time) · [Retained book verification](review/2026-12-04/market-coverage-evidence/review.md#qualify-retained-book-clocks-and-execution-amounts)
- `exchangeInfo` proves the symbol exists and is trading.
- Strategy thresholds decide if quote volume, trade count, spread, and liquidity score are acceptable.
- Automatic universe ranking may derive volume and trade-count floors from the
  current quote-asset leaders when static defaults exceed the available market,
  but it keeps hard minimum floors and never relaxes spread, structural
  leveraged-token, or likely pegged-pair filters.
- Binance spot and perpetual day-trading risk is not a fixed UTC window because
  those markets have no formal daily close. Backtests, `live`, and the
  autonomous decision function compare the current bar against trailing
  per-symbol volume and the same UTC weekday/hour/minute bucket from prior
  bars. Exchange maintenance, unusually thin periods, holidays in connected
  traditional markets, and changing participation are measured as liquidity
  evidence rather than encoded as a crypto opening or closing bell.
- Exchange-listed Bitcoin and Ether products have real venue-specific sessions,
  auctions, holidays, and early closes. They are not execution products in the
  current Binance bot. A research model may use them only as external context
  from timestamped data and the actual listing venue's versioned calendar;
  missing observations cannot be synthesized, and their close never closes a
  Binance position.

Backtest fill price uses:

- half-spread cost,
- optional symbol-specific spread and top-of-book depth from SQLite,
- configured slippage,
- latency buffer,
- square-root market impact based on order participation versus a causal
  trailing-24h quote-volume estimate,
- testnet liquidity haircut,
- volatility buffer,
- taker fees.

DB-backed `ModelRow` objects preserve each candle's quote volume and trade
count, plus a causal trailing-24h quote-volume and trade-count estimate. Before
24 hours of history are available, the estimate is annualized only after five
minutes of observations; before that it is unavailable. Impact uses
participation in that trailing activity estimate, with the configured liquidity
haircut reducing executable volume. It does **not** equate a no-print second
with an empty order book. If the causal estimate is unavailable, the simulator
retains the fail-closed candle-volume or maximum-participation fallback.

The activity estimate is still not historical L2 depth. Candle high-low range
and sparse trade count widen exit-side spread/latency uncertainty, while entry
fills deliberately do not use the current bar's full high-low range because
that would leak pre-entry intrabar extremes. The execution model is versioned
as `causal-adv-square-root-v2`; evidence generated under an older impact model
must not be compared as if its assumptions were identical.

When model rows carry candle high/low data, backtests use those intrabar bounds
for stop-loss, take-profit, liquidation, and drawdown checks. If a single bar
touches both stop-loss and take-profit, the simulation records the stop-loss
exit because the OHLC row does not prove the favorable sequence. Futures
liquidation uses the adverse intrabar mark (`low` for long exposure, `high` for
short exposure) before a stop fill is assumed.

Every backtest now keeps path evidence, not only a final P&L scalar:

- a `data_coverage` record with symbol, market type, interval, UTC date span,
  requested/used history scope, candle counts, row count, gap count, coverage
  ratio, full-history flag, and truth basis,
- mark-to-market equity points with drawdown and position side,
- net trade P&L after entry and exit fees,
- trade returns relative to account equity at entry,
- a compact trade log with open/close timestamps, side, notional, fees, and
  return.
- path-quality metrics: gross profit/loss, finite profit factor, expectancy,
  average trade return, trade-return dispersion, and max consecutive losses.
- pre-entry liquidity-session decisions that show whether a trade was
  down-sized because trailing liquidity or a data-probed same-bucket session
  was below history.

Generated backtest results must pass an internal accounting audit before they
are returned to optimization. The audit checks cash identity, trade-count
identity, exposure identity, fee sums, trade-log net P&L, trade-return evidence,
path-quality summaries, liquidation counters, equity-curve chronology,
point-level drawdown, max drawdown, and final flat equity.

Accepted model-lab reports are sanity-checked against the same provenance
contract. A result cannot pass as financially usable when the data coverage
object is missing, the Binance market-data source scope is absent, truth-basis
entries are incomplete, candle/model-row counts are nonpositive, coverage is
below `99.5%`, or gaps remain. That gate prevents backtest math from being
treated as reliable when the underlying market-data record is incomplete or
ambiguous.

`backtest-chart` renders this actual equity path instead of a three-point
display fallback. When equity timestamps are present, the SVG labels the
simulation start/end dates and duration in days/years. Model-lab robustness
gates can use trade-return samples when enough trades exist.

Position sizing is stop-loss-budget based. `risk_per_trade` is interpreted as
the estimated equity budget that may be lost if the configured stop-loss is
hit, including taker fees and the adverse exit-fill buffer from the execution
simulator. Gross notional is then capped by max position size, leverage,
per-asset allocation, exchange constraints, and available cash. Futures
leverage may reduce the required isolated margin, but it cannot raise gross
order exposure above `max_asset_allocation_pct`. This same notional calculation
is used by risk reporting, backtesting, live/testnet order sizing, and the
buy-and-hold edge baseline. Signed live-style startup also checks budget
coherence: the estimated stop-loss equity hit must fit inside the tightest
active daily loss, session loss, or portfolio risk budget before any entry loop
can start. Stop-loss geometry is also validated for signed runs: a configured
stop-loss of `>=100%` is rejected because it cannot map to a positive long-side
protective stop price.

Autonomous live/testnet orders use bot-owned client-order IDs. Live stop/close
paths only submit exchange closes for positions that are still present in the
local ledger, carry this bot ownership proof, and include exchange fill or
acknowledgement evidence. Spot positions require `FILLED` or
`PARTIALLY_FILLED` exchange status before the bot will submit a close, because
spot has no reduce-only protection. Futures positions allow the same filled
statuses and may also close a bot-owned `NEW` or `accepted` order only when an
exchange order ID is present, because the close is sent reduce-only. Pending,
local, canceled, rejected, expired, or hand-edited live ledger entries are
preserved and reported with a concrete rejection reason. Manual or external
exchange exposure is reported by reconciliation and is not touched by the bot.
CLI and shell local-close commands refuse to erase paper or live ledger entries
because that would make journal or exchange exposure stale and untracked. The
autonomous worker reports `STOPPED` only when terminal reconciliation proves no
local, paper-journal, or signed-account exposure remains; otherwise it stays
visibly `STOPPING` for a later close/reconciliation attempt.

Model-lab acceptance adds stress and temporal robustness gates before a symbol
is marked accepted. Each saved objective model is replayed with the selected
symbol's measured spread/liquidity profile and must remain profitable under:

- baseline measured execution assumptions,
- wider spread and slippage,
- latency spike with a liquidity haircut,
- combined liquidity crunch, higher fee, wider spread, and latency stress.

If any required scenario fails the objective gates, `model-lab` writes
`stress_validation.json` for that symbol and rejects the candidate. This is
intentional fail-closed behavior; a single profitable replay is not enough.

After stress validation, the exact serialized final model is also replayed over
separate chronological windows. `temporal_robustness.json` records accepted
window count, latest-window status, worst P&L, worst drawdown, and deterministic
market-regime evidence. Conservative objectives require the highest window pass
rate, regular objectives use the middle policy, and aggressive objectives allow
more dispersion while still requiring multiple profitable windows.

The temporal report also includes a statistical edge gate. It computes an exact
sign-test p-value for positive windows and a deterministic bootstrap lower
confidence bound for mean window return. A symbol is rejected if the final model
looks like a lucky aggregate winner rather than a repeatable window-level edge.
The same report summarizes realized P&L, accepted windows, profit factor, and
expectancy by detected regime so operators can see when an apparent edge is
concentrated in one market state.

Live/readiness feature-drift checks compare the latest rows with the fitted
training distribution before a promoted model is trusted. The report records
maximum absolute z-score, mean absolute z-score, and the fraction of values
outside the warning band. It fails closed for broad mean shifts as well as hard
outlier clusters, so a market-regime move that shifts many inputs moderately is
not treated as safe merely because no one feature tripped the extreme threshold.

The training suite also gates selected candidates with purged chronological
walk-forward folds when enough rows are available. The purge gap is at least the
model label lookahead, so rows whose labels can see into a test fold are not
used as training examples for that fold.

Futures safety:

- Binance can support larger initial leverage values, but this app hard-caps autonomous leverage at `20x`.
- Risk-profile defaults are `5x` conservative, `10x` regular, and `15x` aggressive in futures mode. Spot mode still resolves to `1x` because spot orders cannot use futures leverage.
- Shorting is only available on futures mode.
- Signed futures opens clamp requested leverage against the active symbol's
  Binance notional bracket for the intended gross order notional before local
  margin is reserved and before the market order is submitted. The parser
  accepts Binance's documented object-shaped symbol response and list-shaped
  fallback response, then uses bracket `notionalFloor`, `notionalCap`, and
  `initialLeverage`/`maxLeverage` evidence instead of assuming the symbol-wide
  maximum applies to every order size. The live ledger stores that effective
  position leverage and resumes/reduces the position with the stored value.
- Live startup does not mutate exchange leverage. Reduce-only futures closes
  also skip leverage mutation. The only automatic exchange-side leverage change
  in the live/autonomous path is the notional-aware setup immediately before a
  fresh bot-owned futures open.
- Liquidation buffer is part of strategy config, risk reporting, backtest evidence, and promotion gates.
- Signed non-dry futures preflight blocks when the liquidation buffer is disabled.
  Signed non-dry operation also blocks when the stop-loss percentage is disabled;
  paper mode keeps these as explicit warnings for research only.
- Futures backtests use a conservative isolated-margin liquidation proxy derived from the same maintenance-margin concept used by Binance futures: `margin_balance = isolated_margin + unrealized_pnl`; if that balance is less than or equal to `current_notional * liquidation_buffer_pct`, the isolated margin is treated as lost, the position is cleared, `liquidation_events` is incremented, and no threshold, objective, market-edge, stress, temporal, or optimization report can be accepted.
- Default backtest financial sanity also blocks any liquidation summary flag,
  positive liquidation event count, positive liquidation loss, or liquidation
  exit reason before higher-level model or optimization promotion is considered.
  The simulator's internal accounting audit records liquidation scenarios as
  warning-level failure evidence so tests and reports can inspect the loss path.
- The proxy deliberately fails closed when historical rows gap through a liquidation boundary. It does not assume a favorable stop-loss fill after the maintenance-plus-buffer condition has already been breached.
- Leverage is subordinate to stop-loss-sized position sizing, position caps, daily/session loss budgets, exchange brackets, and reconciliation gates. A higher default does not authorize larger loss-at-stop budgets.
- Leverage is also subordinate to the per-asset allocation cap; a 5x, 10x, 15x,
  or 20x setting must not make one symbol's gross exposure exceed
  `max_asset_allocation_pct`.

Authenticated order reconciliation:

- Paper-mode fills may use simulated fallback quantities because no exchange order exists.
- Live/testnet signed orders must prove execution from exchange fields such as `fills`, `executedQty`, cumulative quote quantity, or an authenticated order-status query.
- A placement ACK that contains `origQty` but no executed quantity is treated as unresolved, not filled.
- The autonomous open/stop helper also rejects `origQty`, requested local quantity, and fallback mark/entry prices as execution proof before writing a live ledger row.
- The signed `spot-roundtrip` test order command uses the same resolver for its first leg and will not place the second leg from an ACK-only response.
- If an order response has an `orderId` or client order id but no fill, the app queries the spot `/api/v3/order` or futures `/fapi/v1/order` status endpoint before updating the local ledger.
- If the fill is still unresolved, the loop records an order error and stops instead of silently assuming exposure changed.
- `simple-ai-trading reconcile` compares signed account exposure with the local autonomous ledger. Paper positions are reported but ignored for exchange mismatch math; non-paper local positions must have bot-owned client-order and exchange fill/acknowledgement proof before they can match spot balances or futures positions for the active symbol set. Futures reconciliation requires a signed account payload with a `positions` list; spot reconciliation requires `balances`. The local `open_positions.json` file must also pass strict integrity checks for JSON shape, known fields, enums, finite quantities/prices/leverage/notional, and nonnegative timestamps before signed reconciliation math runs.
- Reconciliation writes `data/autonomous/reconciliation.json` for the
  default profile. Use `--output` for a destination separate from the
  selected profile's storage. The command checks overlapping paths and
  validates the nonnegative, finite `--quantity-tolerance` in base-asset
  units before requesting the account snapshot.
- Reconciliation returns a nonzero status for exchange-only exposure,
  local-only exposure, unverified live exposure, malformed account or
  ledger data, quantity mismatches and report publication failures.
  An unrepresentable derived futures notional is an account-payload
  error; an unrepresentable sum of local quantities is a ledger-integrity
  error. The report must contain only finite JSON numbers. A failed
  publication preserves the prior report.
- Signed `live --live` startup runs the same reconciliation check before it is allowed
  to resume exposure. A pre-existing exchange position without a matching
  bot-owned ledger position is a startup block, not an implicit adoption. This
  keeps the CLI from closing or modifying positions that were not opened and
  tracked by the bot.
- Signed `live --live` entries stamp exchange orders with `sait-o-*` client
  order ids and immediately write the resolved fill into the local bot ledger.
  Signed live closes stamp `sait-c-*` client order ids, write a closed-trade
  ledger entry, and remove or shrink the open ledger position after the resolved
  fill. If a submit call fails after reaching the exchange, the order wrapper
  queries the deterministic client order id before declaring an order error.

Autonomous network-interruption recovery:

- The `live` CLI loop treats Binance market-data failures as retryable recovery
  state. It records `market_error_retry` events, keeps polling at the configured
  cadence, and if the finite run ends before a clean market read it exits
  nonzero with `market_recovery_pending`.
- The first successful `live` market read after an interruption is an observation
  step, not entry permission. Fresh entries are blocked through the shared entry
  risk control with `recovery_pending=true`, a `recovery_observation` event is
  persisted, and the loop waits through `recovery_cooldown_seconds` when
  configured. Existing open positions still pass through the normal stop,
  take-profit, and emergency drawdown logic on the recovered quote.
- A Binance/network exception does not trigger a new trade, and it does not
  assume the account is flat. The autonomous loop records a heartbeat that says
  `reconcile-before-resume` and keeps retrying at the configured cadence.
- An autonomous run with `--iterations` counts failed market reads toward
  that limit. If connectivity remains unavailable at the limit, the
  command reports `market-recovery-pending` and returns two after its
  terminal checks. Heartbeat cash or price fields outside the supported
  numeric range are written as JSON null.
  [Autonomous outage verification](review/2026-12-02/runtime-architecture/review.md#honor-bounded-autonomous-runs-during-network-outages)
- After connectivity returns, the first successful market read is treated as a
  recovery transition. If the run is authenticated, signed account exposure is
  reconciled against the local autonomous ledger before any entry logic runs.
- If reconciliation finds exchange-only exposure, local-only exposure,
  unverified local live exposure, malformed account payloads, malformed local
  ledger files, or a quantity mismatch, the loop exits fail-closed. It does not
  close exposure that is not represented in a verified bot-owned ledger row.
- If reconciliation is clean, the loop checks hard daily loss, session loss,
  and consecutive-loss budgets. Breached daily/session budgets close locally
  tracked bot positions at the latest mark and stop the loop; loss-streak
  lockout stops new entries.
- A clean recovery still writes a recovery-observation heartbeat and skips that
  iteration before normal entry logic can resume. It waits through
  `recovery_cooldown_seconds` when configured; a zero-second cooldown still
  gets one no-entry observation cycle.

## Testnet vs Mainnet

Testnet fills, liquidity, queue position, and response times can diverge from live markets. The simulation therefore does not treat testnet as a perfect proxy. It applies conservative liquidity haircuts and latency buffers, and it requires per-symbol liquidity evidence before a symbol can join the trading universe.

Live monitoring should use exchange streams for open/trading symbols whenever
possible. REST polling remains useful for bounded preflight and recovery checks,
but second/subsecond live observation must not burn through REST request weight
when Binance WebSocket streams can carry trade/book/kline updates. The local
supervisor must treat stale market data as a new-entry block, not as permission
to reuse the last signal.

Market modes are handled as exposure controls, not as a reason to force trades.
When regime evidence, model confidence, entropy, loss streaks, or post-outage
recovery indicate that the current market is not predictable enough, the
correct action is to wait. That wait can last for many days if the configured
cooldowns and repeated checks keep failing; the UI should show a simple
waiting/blocked state while the detailed evidence remains in reports.

The live and autonomous loops now apply this as an explicit pre-entry risk control.
On every step, they classify the rolling point-in-time model rows, compute a
deterministic `regime_unpredictability_score`, and compare that score with
`StrategyConfig.max_regime_unpredictability`. The live loop also records
`regime_unpredictability_gate` events with regime name, confidence, score,
threshold, notes, and cooldown remaining. Conservative defaults block at a
lower score than regular or aggressive profiles. An active cooldown blocks new
live entries before order sizing, while existing bot-owned positions still
follow their normal stop/take/close logic. Malformed, non-finite, or
out-of-range 0-1 regime scores and thresholds are treated as entry-risk
failures rather than permission to trade.

Signed live startup also checks the final model artifact. `model-lab` must stamp
`execution_validation` into the serialized model after the symbol passes
liquidity selection, stress replay, temporal robustness, and final portfolio
risk. This keeps a generic candle-trained model, or an individually strong
symbol from a rejected portfolio, from being treated as live-ready just because
it deserializes and has a positive selection score.

Data provenance is a safety gate, not an annotation. Model-lab rejects accepted
symbols when coverage evidence is missing, has no model rows, has detected
gaps, or falls below the coverage threshold. It also stamps data coverage into
the model's `execution_validation` block so a promoted model carries the exact
timescale and truth basis used for its promotion.

Known limitations:

- Bounded live L2 captures can be normalized and replayed tick-by-tick, but the
  repository does not yet contain the many independently hashed days required
  for promotion-grade queue-position evidence. The long historical action-value
  dataset therefore remains L1 BBO plus trade tape until that evidence exists.
- Data-probed session liquidity is only as good as the available exchange
  history for that symbol and interval. A newly listed symbol or sparse archive
  cannot prove historical session behavior and should fail promotion-grade data
  coverage gates rather than be treated as known-liquid.
- The default database is SQLite for zero-service local installation. It uses
  compact numeric columns and WAL mode, but standard SQLite is not a compressed
  time-series engine. Very large 1-second or tick archives should eventually be
  migrated to PostgreSQL/TimescaleDB or DuckDB when full built-in compression
  and columnar/time-series storage become operational requirements.
- Free VRAM is not exposed reliably by DirectML; the app verifies GPU backend functionality and reports unknown VRAM as a warning.
- External news/sentiment sources are still broad crypto-oriented; the liquidity gate is the primary automatic asset filter.
- The current stress model uses sparse top-of-book evidence, causal trailing
  activity, and candle-range proxies. It is stricter than flat slippage, but
  it cannot prove historical queue position or full L2 fills.
- Very small datasets are marked as insufficient for purged walk-forward gates;
  they are useful for unit tests and smoke checks, not production acceptance.
- Recent-limit kline pulls are useful for smoke checks, but they are not
  equivalent to full-history evidence and are labeled accordingly.
- Temporal robustness currently uses candle-window regime evidence; full
  order-book regime replay remains a future improvement after L2 depth
  snapshots are stored.
- Statistical edge prefers trade-return samples when enough trades exist and
  falls back to window-level P&L for sparse strategies. It is stricter than no
  statistical screen, but still weaker than a full intrabar order-book
  deflated-Sharpe implementation.

## Operator Rule

Do not interpret a profitable backtest as approval to trade real money. A candidate must pass:

- `compute`
- `ai` if AI is enabled
- accepted AI-vs-ML uplift evidence when AI-assisted signal features are enabled
- `universe`
- `risk`
- `coordinator`
- `reconcile`
- `audit`
- `backtest`
- `backtest-chart`
- `model-lab` stress, temporal robustness, regime evidence, statistical edge,
  and portfolio gates
- paper or testnet run review

The project remains non-mainnet-first.
