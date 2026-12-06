# Data Provenance Policy

Simple AI Trading must not publish invented market data, invented financial
results, or generated performance charts as optimization evidence.

## Rules

September 4 review-session clarification: exact public, unauthenticated source
responses already consumed by a frozen research contract may be preserved as
immutable, hash-verified publication sidecars under `docs/review/2026-09-04/`.
This exception supports offline reconstruction without refetching one-use
sources; it does not permit account/credential data, invented market evidence,
rewriting original results or treating exploratory calculations as performance
proof. Keep operational caches under ignored `data/`; preserve original source
paths in lineage and document the published byte-identical mapping.

- No tracked files under `data/`.
- Preserve exact integer identity when exporting evidence through tool layers.
  Epoch nanoseconds and large update IDs exceed JavaScript's exact `Number`
  range (`2**53 - 1`): forward serialized JSON text without a numeric parse/
  stringify round trip, or use an explicitly agreed lossless representation.
  Never silently change the source schema to hide rounding. Verify exported
  integer fields against retained source values and canonical digests before
  publication. Preserve a faulty derived export privately; correct the export
  from unchanged source bytes rather than rehashing rounded values as valid.
- No committed optimization result JSON/SVG/CSV unless it is generated from
  exchange-sourced candles or signed exchange/account evidence and includes
  machine-readable provenance. The round `report.json` must declare
  `artifact_class: exchange_sourced_backtest_graph_data`,
  `tracked_repo_artifact: true`, list every tracked graph/data artifact, and
  include an `artifact_integrity` manifest with SHA-256 hashes, byte counts, and
  CSV row/column counts for every tracked artifact other than the report itself.
- Per-round optimization result graphs are latest-only on GitHub. Historical
  round CSV/JSON evidence may remain only when it is still valid and manifested,
  but SVG/PNG result charts from older iterations must be removed. Cross-round
  movement belongs in the single generated `docs/optimization/iteration-progress`
  CSV/SVG artifact, which is rebuilt from machine-readable round reports.
- No docs may present test-double output, unit-test candles, or generated
  regression scenarios as financial performance.
- Backtest and model-lab reports must identify symbol, market, interval, UTC
  span, row count, source scope, gap count, coverage ratio, and whether fills
  are simulated or exchange-confirmed.
- Futures `1s` candle evidence must identify the Binance `aggTrades` archive
  source used to aggregate real trades into one-second OHLCV candles; it must
  not be described as USD-M futures kline evidence. No-trade seconds may only
  be represented as carry-forward candles with zero volume and zero trade count.
- Bounded evidence windows must count missing bars at the requested UTC start
  and end boundaries, not only gaps between stored rows.
- Promotion-grade day-trading optimization evidence must be generated with
  `tools/optimization_round.py --promotion-grade`. That contract is limited to
  the exact BTC/ETH/SOL trio for the selected quote asset, `1s` data, prefilled
  SQLite candles, verified archive checksums, zero missing-second gaps, and the
  configured minimum stored history span. The generated `report.json` must
  include `promotion_grade_contract.status: pass`; otherwise any ROI, P&L,
  drawdown, win-rate, profit-factor, or chart output is research-only.
- Real local run artifacts belong under ignored `data/` and must be regenerated
  from source APIs, not committed as authoritative repo data.
- Tests may use deterministic test doubles to exercise edge cases, but those
  values are not market evidence and must stay inside `tests/`.
- Financial model artifacts must pass sanity checks for finite parameters,
  coherent dimensions, bounded probability settings, nonzero accepted rows,
  valid coverage, and bounded risk metrics before they can be presented as
  live-ready or AI-approved.
- Signed live startup and `risk --live --model` additionally require
  `execution_validation.data_coverage` in the selected model artifact. That
  coverage must match the runtime symbol and market, use SQLite-backed `1s`
  candles, use full available history, span at least one year, show at least
  `99.5%` coverage, show zero missing-second gaps, and contain positive
  candle/model-row counts. A runtime interval other than `1s` blocks signed
  startup even if the model otherwise passes promotion checks.
- Candidate liquidity requires an ordered numeric best bid and ask. A crossed
  or unusable pair fails the strict spread gate before selection or fitting.
  [Liquidity verification](review/2026-12-04/market-coverage-evidence/review.md#qualify-best-bid-and-ask-before-selection)

## Saved model coverage evidence

Record candle cadence in integer milliseconds. Use integers for candle,
model-row and gap counts. Record coverage as a finite fraction between zero
and one and duration as finite numeric years. The readiness check applies
the configured minimum coverage and duration, and the maximum gap count.
When present, `integrity_warnings` is an array of text values in saved JSON.
The candle producer supplies a tuple of text values in memory. An omitted or
null warning list is readable for older artifacts. A malformed warning value
or a recognized hard integrity warning blocks readiness.

For a required USD-M L2 replay, record seconds and elapsed days as finite
numbers. Use integer counts for distinct days, normalized events, sequence
gaps, crossed books, invalid events and clock samples. Sequence gaps, crossed
books and invalid events must each be zero. Confirm the capture and artifact
provenance before using the stored report to qualify a live profile.
[Readiness checks](../src/simple_ai_trading/model_readiness.py) · [Verification](review/2026-12-04/market-coverage-evidence/review.md)

Model Lab applies the exact count and numeric fraction types to accepted
outcomes. The source scope must be text and identify an eligible Binance
data source. AI review runs these deterministic financial checks before
provider preflight. [Model Lab verification](review/2026-12-04/market-coverage-evidence/review.md#model-lab-and-ai-review)

## Bounded candle reports

For fixed-cadence intervals, include missing candle steps at each requested
boundary when the window contains an observation. A positive close-to-close
spacing below half the declared interval adds an integrity warning.
[Spacing verification](review/2026-12-04/market-coverage-evidence/review.md#report-candle-spacing-below-the-interval-tolerance)

Backtest panel windows use candle closes. Optimization history is
selected by candle opens and
uses the open timestamp for its bounds. The report names the window clock
and records the observed close span. Repeated closes count once in the
coverage fraction. An empty window reports zero coverage and failed
integrity. [Window verification](review/2026-12-04/market-coverage-evidence/review.md#bounded-candle-windows)

The backtest planning estimate counts complete intervals in the requested
millisecond span, including Spot `1s` candles. Open bounds show an
unconstrained estimate. The planning estimate uses 30 days for `1M`.
[Planning verification](review/2026-12-04/market-coverage-evidence/review.md#estimate-backtest-candles-at-the-native-cadence)

Backtest panel bounds accept `YYYY-MM-DD`, ISO datetimes and integer epoch
milliseconds. A date-only upper bound includes the final millisecond of
that UTC day. Each run publishes a separate report under `data/backtests`.
[Backtest window and report verification](review/2026-12-04/market-coverage-evidence/review.md#qualify-backtest-windows-and-publish-each-report)

Tuning uses the same date, datetime and epoch formats to select candle
opens. Its local data, window and row-count checks run before any optional
futures leverage lookup.
[Tuning window verification](review/2026-12-04/market-coverage-evidence/review.md#qualify-tuning-windows-before-the-leverage-lookup)
Tuning fits one model on the chronological training split. Each grid
candidate replays its own execution settings on the same evaluation rows
with that model. Probabilities, regime scores and threshold-neutral
liquidity adjustments are prepared once for that evaluation window.
[Tuning fit verification](review/2026-12-04/market-coverage-evidence/review.md#reuse-the-fitted-model-across-the-tuning-grid)
[Replay input verification](review/2026-12-04/market-coverage-evidence/review.md#reuse-prepared-inputs-across-tuning-replays)
The command requires every generated grid value to be finite before
any optional futures leverage lookup or model fit.
[Tuning grid verification](review/2026-12-04/market-coverage-evidence/review.md#validate-and-enumerate-the-tuning-grid)
A rolling lookback ends at the latest retained closed candle. Settings
that become identical after execution limits are applied share one
replay. Distinct settings retain the order of their first occurrence.
[Distinct tuning replay verification](review/2026-12-04/market-coverage-evidence/review.md#tune-closed-history-and-distinct-execution-settings)

The CLI and panel backtests publish strict JSON. All replay commands
reject a nonfinite starting balance before reading candles. The equity
chart requires finite plotted values and publishes a complete SVG through
an atomic replacement.
[Finite report verification](review/2026-12-04/market-coverage-evidence/review.md#require-finite-values-in-backtest-reports)
[Replay output verification](review/2026-12-04/market-coverage-evidence/review.md#validate-and-publish-backtest-reports)
The CLI backtest and chart prepare the same model, strategy, closed
candles and replay rows. Each timestamped CLI report uses a distinct
run identifier, including when two reports finish at the same instant.
[CLI replay and report verification](review/2026-12-04/market-coverage-evidence/review.md#share-cli-replay-preparation-and-retain-each-report)

Optimization window bounds accept exact epoch milliseconds and ISO
dates or datetimes. Datetimes without an offset use UTC. A date-only
end bound includes the last millisecond of that UTC day. Reports keep
the exact numeric clock when its calendar representation is unavailable.
[UTC window verification](review/2026-12-02/runtime-architecture/review.md#keep-utc-evidence-windows-exact)

For `1M` reports, count Gregorian UTC months using candle opens as slot
identities. Apply each bound on the selected open or close clock. A local
file that consistently records the next month's open as its close uses
those recorded boundaries. The report retains the original timestamps.
[Monthly verification](review/2026-12-04/market-coverage-evidence/review.md#utc-monthly-candles)

SQLite history health counts each missing slot. The candle report counts
contiguous interruptions. Both use whole fixed-cadence edge steps and
Gregorian UTC month slots. SQLite derives the count, first and last open,
and gap statistics from one streaming read. A commit after the cursor opens
becomes visible to the next read. [SQLite verification](review/2026-12-04/market-coverage-evidence/review.md#sqlite-history-health)

The operator health command and pre-training check read candles and archive
receipts in one SQLite transaction. They qualify coverage and checksum
evidence from that same view. A retained archive error is a superseded
warning only when the current snapshot passes every admission gate.
When the snapshot blocks, the error remains in the blocking reasons.
[Archive snapshot verification](review/2026-12-04/market-coverage-evidence/review.md#read-coverage-and-archive-receipts-together) · [Archive error classification](review/2026-12-04/market-coverage-evidence/review.md#classify-retained-archive-errors-after-admission)

The training loader measures coverage from the candle series it returns.
A concurrent insert appears in the next selection and its coverage.
[Training selection verification](review/2026-12-04/market-coverage-evidence/review.md#measure-the-sqlite-training-selection)

Retained SQLite candle clocks and trade counts require exact nonnegative
integers. Coverage checks each selected candle-open clock before measuring
cadence. Readers preserve exact legacy numeric text and report a read
failure on fractional or negative values.
[SQLite candle decoding](review/2026-12-04/market-coverage-evidence/review.md#read-exact-sqlite-candle-clocks-and-trade-counts)

Market health reports invalid retained values against the affected symbol
and keeps other selected symbols visible. The aggregate status remains
blocked and metrics for the unreadable series are unavailable.
[Symbol health verification](review/2026-12-04/market-coverage-evidence/review.md#keep-market-health-results-for-unaffected-symbols)

Training and Model Lab read existing candle databases without initializing
the writer. Training checks the available rows before an allowed download.
Declining the download leaves the missing path absent. Model Lab records
the selected database's read error with the symbol outcome.
[Read-only training verification](review/2026-12-04/market-coverage-evidence/review.md#read-training-and-model-lab-inputs-without-migrating-storage)

Prefilled optimization admission holds one SQLite snapshot for candle
coverage, archive proof and the candle rows delivered to fitting. A
replacement committed by another writer becomes visible to the next
admission check.
[Optimization snapshot verification](review/2026-12-02/runtime-architecture/review.md#fit-the-candles-qualified-by-optimization-admission)

For one-second rounds, the selected aggregate trade buckets share the
snapshot that supplies the candle rows. An allowed backfill completes
before the subsequent read transaction opens. Retained candle coverage
and trade buckets then come from the same view. The tape query starts
at the first selected candle open and ends at the last selected candle
close, so the final bucket includes trades within its whole candle.
[Prefilled tape verification](review/2026-12-02/runtime-architecture/review.md#keep-prefilled-trade-buckets-in-the-candle-snapshot) · [Backfilled tape verification](review/2026-12-02/runtime-architecture/review.md#keep-backfilled-trade-buckets-in-the-candle-snapshot) · [Tape boundary verification](review/2026-12-02/runtime-architecture/review.md#read-the-final-candles-complete-trade-bucket)

`data-health --min-coverage-ratio 0` sets a zero coverage floor for the
selected audit. The row, gap and checksum settings apply independently.
An empty selection blocks health even when all thresholds allow zero
coverage. With a zero row minimum it reports `no_candles_in_window`.
Promotion-grade validation applies its own required floor.
[Coverage threshold verification](review/2026-12-04/market-coverage-evidence/review.md#honor-explicit-market-coverage-thresholds)
[Empty-window verification](review/2026-12-04/market-coverage-evidence/review.md#require-observed-candles-for-market-health)

Incremental monthly sync resumes at the first UTC instant of the next
calendar month. The 30-day planning value remains available for estimates.
[Monthly sync verification](review/2026-12-04/market-coverage-evidence/review.md#advance-monthly-sync-to-the-next-utc-open)

Incremental sync stores candles whose valid open is at or after its
requested start. The received-row count includes the full response.
[Incremental page verification](review/2026-12-04/market-coverage-evidence/review.md#preserve-prior-candles-and-separate-background-output-paths)

During SQLite backfill, a received candle must fall inside the request's
upper time bound to enter storage or count toward the row target. The
reported received count includes all returned candles.
[Backfill page verification](review/2026-12-04/market-coverage-evidence/review.md#bound-sqlite-backfill-pages-to-their-requests)

`data-sync --background` returns the child PID after publishing it to
`--pid-file`. The child sends output to a separate `--log-file`. Both
paths must also be distinct from the database and its SQLite journal,
WAL and shared-memory paths. The launcher checks path aliases before
creating the log or starting the child. If PID publication fails, the
launcher stops the owned child and reports the error. A cleanup failure
reports the child PID so the operator can verify its exit.
[Background data-sync verification](review/2026-12-04/market-coverage-evidence/review.md#publish-the-background-data-sync-pid-or-reap-the-child) · [Storage path verification](review/2026-12-02/runtime-architecture/review.md#keep-downloader-output-separate-from-sqlite-storage)

Foreground data sync reuses its selected market sessions until the
command exits. A failed secondary client or SQLite operation releases
every opened session. Candle export checks the native interval before
opening its session and closes that session before saving the output.
[Market client lifecycle](review/2026-12-04/market-coverage-evidence/review.md#release-public-market-data-sessions-after-each-command)

A strict health check requires a checksum-verified archive that completed
ingestion and supplied at least one candle. The checksum status breakdown
preserves each recorded ZIP verification result. The completed archive
count identifies receipts that support promotion.
[Archive admission verification](review/2026-12-04/market-coverage-evidence/review.md#require-a-completed-verified-archive)

An eligible receipt includes matching ZIP and sidecar SHA-256 digests.
Health reports a checksum mismatch when a completed receipt claims
verification and its stored digests are invalid or disagree.
[Digest admission verification](review/2026-12-04/market-coverage-evidence/review.md#match-archive-checksums-at-admission)

New archive receipts distinguish validated candle rows from physical
inserts and updates. Rechecking identical bytes can retain checksum
qualification with zero writes. Legacy receipts use their recorded write
count when the validated count is absent.
[Archive replay verification](review/2026-12-04/market-coverage-evidence/review.md#preserve-validated-evidence-on-archive-replay)

A completed native kline import records its verified ZIP identity for
each candle it supplied. A later change to the candle's identity,
values or source clears that link. Health reports the number of current
linked rows inside the selected window as `verified_native_archive_rows`.
Older receipts and aggregate-derived candles use the receipt counts
available to them. Recheck eligible old native ZIPs with
`--force --require-checksum` to establish row-level proof.
[Native candle verification](review/2026-12-04/market-coverage-evidence/review.md#verify-current-native-archive-candles)

A malformed native kline row stops the import and records its CSV
member and line. The error receipt retains the ZIP checksum result and
previously committed chunks. The archive qualifies for strict health
after a complete valid import.
[Native archive row verification](review/2026-12-04/market-coverage-evidence/review.md#reject-malformed-native-kline-records-before-completion)

When `archive-sync` requires a checksum, it reuses a completed receipt
only when the stored archive and checksum digests match. It checks prior
unverified receipts again. Use `--force` to recheck a completed receipt
after a published archive revision. A URL already enrolled in another
series or a conflicting known period keeps its original receipt.
[Archive reuse verification](review/2026-12-04/market-coverage-evidence/review.md#reuse-a-verified-archive-receipt)

The archive start write rechecks the existing series and period. An
enrollment committed during the earlier lookup remains authoritative.
[Concurrent archive scope verification](review/2026-12-04/market-coverage-evidence/review.md#bind-archive-scope-at-the-sqlite-write)

Before downloading a canonical Binance ZIP, the importer checks its
product, symbol, market, candle interval and dated period against the
requested series. Monthly klines use Binance's `1mo` spelling in public
archive paths and `1M` in the local series.
[Canonical archive verification](review/2026-12-04/market-coverage-evidence/review.md#validate-canonical-archive-paths)

Health also checks the scope of completed canonical receipts that were
recorded before first-import validation. A contradictory receipt is
excluded from the verified count. Strict health reports
`archive_scope_mismatches` as a blocker. An optional checksum audit
reports the mismatch as a warning.
[Retained receipt verification](review/2026-12-04/market-coverage-evidence/review.md#recheck-retained-canonical-receipts)

Each import owns its raw and candle batches and completion through a
stored attempt identity. A newer same-scope attempt takes ownership of
subsequent writes and the receipt for that URL.
[Import ownership verification](review/2026-12-04/market-coverage-evidence/review.md#bind-archive-batches-to-the-current-import-attempt)

Binance aggregate trade IDs and candle trade counts retain exact nonnegative
integers within SQLite's signed 64-bit range. Archive timestamps normalize
millisecond and microsecond sources to whole milliseconds. Fractional counts
and nonfinite aggregate trade prices or quantities are rejected during parsing.
[Archive number verification](review/2026-12-04/market-coverage-evidence/review.md#preserve-exact-trade-ids-and-counts)

An unparseable aggregate trade row ends the archive import and is recorded
as an ingestion failure. Carry-forward candles require a valid source
sequence through the idle interval.
[Aggregate trade validation](review/2026-12-04/market-coverage-evidence/review.md#reject-malformed-aggregate-trades-before-gap-filling)

The archive parser rejects unrecognized buyer-maker and best-match flags.
This keeps ambiguous side information out of derived taker volume.
[Aggregate flag verification](review/2026-12-04/market-coverage-evidence/review.md#decode-aggregate-trade-flags-explicitly)

The aggregate-trade store validates each insert batch before writing.
Trade IDs and clocks retain exact integer values, and amounts must
produce a finite positive quote notional. CSV and direct writes use the
same flag and amount readers.
[Aggregate store verification](review/2026-12-04/market-coverage-evidence/review.md#validate-aggregate-trades-before-storage)

Use a single fresh archive listing for a selected download plan.
A listing must finish its pagination before supplying a plan.
Missing or invalid selected ZIP sizes remain explicit unknowns;
a positive operator byte cap blocks ingestion until the selected
sizes are complete. Plan-only remains available for inspection.
[Archive planning evidence](review/2026-12-02/runtime-architecture/review.md#require-complete-archive-size-observations-for-a-bounded-download)

A group of individually finite retained trades can still overflow its
derived candle or bucket totals. An unrepresentable derived candle
fails the archive receipt; a bucket reader rejects the invalid selected
bucket without changing the raw trades.
[Aggregate archive projection](review/2026-12-02/runtime-architecture/review.md#reject-an-unrepresentable-aggregate-archive-candle)
· [Aggregate bucket projection](review/2026-12-02/runtime-architecture/review.md#reject-unrepresentable-aggregate-trade-bucket-totals)

A microstructure capture catalog binds each capture ID to its original
finite manifest and normalized symbol records in one SQLite transaction.
Exact repeated capture IDs are unchanged; different manifests with the
same ID are rejected. A local read verifies the latest selected catalog
projection against its original manifest, returning unavailable when they
disagree without replacing that evidence or substituting an older capture.
[Capture catalog verification](review/2026-12-02/runtime-architecture/review.md#read-market-captures-against-their-original-manifest)

When a Binance file has a known archive period, each candle open and raw
aggregate trade timestamp must fall inside that UTC period. An out-of-period
row stops ingestion and the receipt records any valid chunks already written.
[Archive period verification](review/2026-12-04/market-coverage-evidence/review.md#bind-archive-rows-to-their-utc-period)

A dated Binance filename supplies the receipt period when the caller omits
it. An explicit period must agree with the filename. A required-checksum
retry for a legacy receipt with a blank period verifies the archive again
and records the known period for bounded health checks.
[Archive date verification](review/2026-12-04/market-coverage-evidence/review.md#retain-the-period-from-a-dated-archive)

REST candle clocks, candle trade counts and archive integers use the same
exact reader. Snapshot capture retains the recorded integer time when valid
and uses its local fallback when the preferred exchange clock is malformed.
[Market timestamp verification](review/2026-12-04/market-coverage-evidence/review.md#read-exact-rest-candle-and-snapshot-clocks)

SQLite snapshot writers require exact clocks for raw responses, normalized
books and API rate-limit observations. Normalized books also require
positive finite bid and ask amounts. Boolean wire values fail numeric
validation before derived spread and depth reach the store.
[Snapshot write verification](review/2026-12-04/market-coverage-evidence/review.md#validate-snapshot-clocks-at-storage)

`data-health` opens an existing database in read-only mode and reports
`database_unavailable` for a missing path. An unreadable database returns
`database_read_failed` and the command exits with status two. In both
cases the JSON report has status `block` and an empty series list.
Use `--start-ms`, `--end-ms`, or both to check inclusive UTC
millisecond bounds on candle opens. Archive receipts are selected by
overlap with their documented UTC day or month, and current native ZIP
links are counted only within the requested candle window. Monthly
bounds must fall within Gregorian years 1 through 9999. The market
must support the requested native interval. Spot supports `1s` and
USD-M starts at `1m`.
[Native market health validation](review/2026-12-02/runtime-architecture/review.md#qualify-native-intervals-before-opening-market-health)
[Market database lookup verification](review/2026-12-02/runtime-architecture/review.md#require-an-existing-market-database-for-health)
[Read-only schema verification](review/2026-12-02/runtime-architecture/review.md#read-market-diagnostics-without-schema-upgrades)
[Bounded market health verification](review/2026-12-02/runtime-architecture/review.md#use-one-window-for-market-health-and-archive-receipts)

A report with several symbols uses one read snapshot for symbol
discovery, candle coverage and archive receipts. An explicit list such
as `--symbols BTCUSDC,ETHUSDC` reports each normalized symbol once.
Wait for a new report to observe a writer commit that occurs during
the current read.
[Multi-symbol snapshot verification](review/2026-12-02/runtime-architecture/review.md#read-selected-market-series-from-one-snapshot)

Optimization health also reads the existing schema. If its database is
absent, the health report blocks with `database_unavailable` and counts
missing slots when both bounds are supplied. Database provisioning and
network backfill remain explicit ingestion operations.
[Read-only optimization health verification](review/2026-12-02/runtime-architecture/review.md#inspect-optimization-coverage-without-database-writes)

Prefilled candle and aggregate trade reads use the existing database.
Candle reads keep the optional fields present in a legacy schema and
default omitted fields to zero. A missing aggregate table yields an
empty tape. When backfill is enabled, the optimizer measures coverage
from the same candle rows it returns after synchronization.
[Retained optimization input verification](review/2026-12-02/runtime-architecture/review.md#read-prefilled-optimization-inputs-without-initializing-storage)

Use `api-budget --cached-only` to inspect the retained sample. A missing
cache path stays absent. Use `--refresh` to request fresh public counters.
Choose one cache policy per invocation. Automatic refresh measures
freshness from an exact, nonfuture UTC millisecond clock.
[API budget verification](review/2026-12-02/runtime-architecture/review.md#validate-api-budget-cache-policy)

The base CLI reads a cached API budget through a read-only connection.
It can inspect the sample before the market client loads. The cache
keeps its original bytes when a damaged database is
present and a public refresh succeeds.
[Installed API budget verification](review/2026-12-02/runtime-architecture/review.md#read-api-budget-snapshots-through-the-base-cli)

Saved API budget samples require finite JSON values. A damaged newest
sample is unavailable and remains in the store for diagnosis. A rejected
new sample leaves an unopened database untouched.
[Finite budget verification](review/2026-12-02/runtime-architecture/review.md#require-finite-numbers-in-saved-api-budget-samples)

Each object in a saved budget also needs unique field names. A duplicate
clock or counter leaves the retained sample unavailable for display.
[Duplicate-field verification](review/2026-12-02/runtime-architecture/review.md#reject-duplicate-fields-in-cached-api-budgets)

Usage and limit counters keep their exact nonnegative integers. Each
counter window has a positive interval. Compact output selects the
tightest measured window by its exact remaining fraction. Unavailable
cached values appear as unknown in the text report. The startup guard
blocks at the exact configured threshold and honors a measured
`Retry-After` delay.
[Rate counter verification](review/2026-12-02/runtime-architecture/review.md#preserve-exact-api-rate-counters)

Candle normalization validates integer clocks and trade counts together
with finite prices and nonnegative volume fields. A malformed duplicate
cannot replace a valid earlier candle for the same open time.
[Candle field verification](review/2026-12-04/market-coverage-evidence/review.md#validate-native-candle-fields-before-storage)

The SQLite candle writer validates the entire batch and its exact
ingestion clock before writing. If SQLite rejects a later row, the
writer rolls back the batch and leaves the connection ready to retry.
[Atomic candle write verification](review/2026-12-04/market-coverage-evidence/review.md#validate-and-commit-candle-batches-atomically)

Local candle JSON can carry quote volume, trade count, and taker-buy
base and quote volumes. Backtests, evaluation and training preserve those
fields when present. The shared reader discards records with repeated
field names, invalid clocks, inconsistent prices, negative trade counts
or negative volumes before they contribute to coverage. Omitted
optional native fields default to zero in older files. UTF-8 files may
begin with a byte order mark. The file stays intact when a decoder
cannot read it.
[Local candle verification](review/2026-12-04/market-coverage-evidence/review.md#exclude-inconsistent-local-candles-from-coverage)
[JSON candle field verification](review/2026-12-04/market-coverage-evidence/review.md#qualify-json-candle-fields-before-retaining-the-record)
[Local JSON compatibility](review/2026-12-02/runtime-architecture/review.md#read-local-json-exports-with-a-utf-8-byte-order-mark)

Backtests and the equity chart use the sorted closed series in their
coverage reports. The series keeps the last valid record for each open
time. The panel qualifies closed candles at the run's start and applies
its selected close window to that same series.
[Closed population verification](review/2026-12-04/market-coverage-evidence/review.md#report-the-closed-candle-population-used-for-replay)
Standard feature preparation uses the shared OHLCV validation once.
Labeled rows preserve their forward-return label. Inference rows use
the available closed history through the latest retained candle.
[Feature preparation verification](review/2026-12-04/market-coverage-evidence/review.md#reuse-candle-admission-during-feature-preparation)
Labeled and inference CPU rows attach the same native market fields
and UTC close time through the shared row constructor.
[CPU row verification](review/2026-12-04/market-coverage-evidence/review.md#reuse-native-market-fields-in-cpu-feature-rows)

`fetch --output PATH` writes chronological, closed candle records with
all native fields. Its limit counts retained records. Earlier pages can
fill the limit after a full page includes invalid or still-open candles.
[Candle export verification](review/2026-12-04/market-coverage-evidence/review.md#export-closed-candles-with-native-fields)

Model Lab's recent and full-history fetches share the closed-candle
paging rules. Coverage and training use the same normalized result.
[Model Lab pagination verification](review/2026-12-04/market-coverage-evidence/review.md#prepare-closed-candles-for-recent-model-lab-runs)

The exporter, Model Lab and SQLite backfill derive each backward cursor
from an exact nonnegative candle open within the storage range. A usable
open can advance paging when a candle is still forming or has invalid
amounts. SQLite reports a page with no usable opens in the requested range.
[Candle cursor verification](review/2026-12-04/market-coverage-evidence/review.md#advance-candle-pages-with-valid-open-clocks)

REST kline prices and any supplied native volume fields require finite
numeric values. A malformed present amount raises a field-specific API
error. Omitted legacy fields default to zero.
[REST amount verification](review/2026-12-04/market-coverage-evidence/review.md#require-finite-rest-candle-amounts)

Tick archive planning requires exact positive ZIP and checksum sizes from
fresh listing observations. The local corpus audit reads all selected
symbols in a single read-only snapshot, does not create missing storage,
and keeps generated reports separate from the warehouse and its companions.
[Tick warehouse verification](review/2026-12-02/runtime-architecture/review.md#inspect-the-tick-corpus-through-one-read-only-warehouse-snapshot)

Public capture manifests retain drain, writer and session teardown failures.
An immutable capture can remain on disk even when catalog registration
fails; the command reports its original manifest path. Invalid duration,
timeout or symbol scope stops before storage or provider acquisition.
[Public capture lifecycle](review/2026-12-02/runtime-architecture/review.md#retain-public-capture-failures-and-independently-close-owned-resources)

The readiness commands reject a candle JSON population when any original
row cannot be retained. The permissive general reader remains available
for explicitly filtered inputs. Local doctor requires compatible rows
and finite drift evidence before qualifying a saved model.
[Strict input and doctor verification](review/2026-12-02/runtime-architecture/review.md#reject-silently-dropped-local-candle-rows-in-readiness-commands)

Universe trade counts retain native exact integer precision. Invalid
amounts fail eligibility and unavailable displayed metrics use JSON null,
not an invented zero or infinity. Preserve available ticker evidence
when the separate book observation fails.
[Universe verification](review/2026-12-02/runtime-architecture/review.md#keep-market-universe-observations-exact-and-separately-available)

Telemetry rollups must share one consistent read snapshot across aggregate
and individual outcome observations. Invalid or duplicate outcome objects
do not qualify as realized observations. Publish the complete grade window
atomically, retain its exact counts and decode only the latest selected
receipt per source and horizon. A malformed selected receipt is unavailable,
not permission to substitute an older grade.
[Telemetry verification](review/2026-12-02/runtime-architecture/review.md#commit-source-grades-as-one-qualified-telemetry-window)

Strict local profile and retained grade decoding rejects duplicate
JSON keys, nonstandard numeric constants and overflowing float values.
The legacy compatibility loader still normalizes explicitly selected
legacy inputs; strict operator commands preserve malformed profile bytes.
A cached signal receipt retains the original collection and component
timestamps. Apply current freshness, provider counts and the selected
score policy before returning a current cached decision; do not rewrite
the original receipt or treat an unavailable collection as success.
[Persisted JSON and cache verification](review/2026-12-02/runtime-architecture/review.md#qualify-current-signal-decisions-from-the-original-cache-receipt)

Signal benchmark provider and fresh-count averages use only available,
typed forced-collection receipts. Failed transport attempts retain their
attempt duration and status, but do not substitute the requested provider
limit as an observed provider count. Report the observed and unavailable
iteration counts; emit null when no observation qualified.
[Benchmark verification](review/2026-12-02/runtime-architecture/review.md#keep-signal-benchmark-attempts-separate-from-observed-provider-counts)

Preparation requires distinct historical candle and model output file
identities. Resolve the complete selected plan before any data
acquisition. Connection diagnostics retain the native integer exchange
clock and reject malformed selected account JSON before reporting
success. Configuration publication and later connection validation are
separate outcomes.
[Connection and preparation verification](review/2026-12-02/runtime-architecture/review.md#qualify-local-configuration-and-connection-observations-before-success)

Entry-risk decisions retain exact admitted counts and the same normalized
amounts used by the gate. Unusable numeric evidence is null, not a
fabricated zero or nonstandard NaN. Missing optional regime confidence
remains distinguishable from an observed zero.
[Risk observation verification](review/2026-12-02/runtime-architecture/review.md#compare-the-same-typed-risk-observations-that-the-decision-retains)

Raw telemetry preserves the original payload independently of derived
metrics and exact observation clocks. A source without a valid positive
clock uses the report collection clock; a malformed explicit report clock
is rejected before storage. Retention accepts only exact nonnegative
bounds and commits its complete deletion set or none. This qualification
does not authorize pruning original evidence.
[Raw observation verification](review/2026-12-02/runtime-architecture/review.md#retain-exact-raw-observation-clocks-and-atomic-retention-bounds)

Local configuration status rejects an ambiguous persisted settings document
rather than reporting recovered defaults as an observation. Compact status
uses a bounded strict JSON heartbeat and retains its original bytes.
A clocked heartbeat must fall between the selected worker's control clock
and the observation time; legacy unclocked heartbeats retain their
established compatibility behavior.
[Status verification](review/2026-12-02/runtime-architecture/review.md#qualify-compact-status-and-preserve-plain-terminal-output)

Ranked candidates retain the same gate reasons used for acceptance.
Nonfinite raw scores are unavailable and cannot qualify a candidate.
Preserve finite original scores and stable source order for equal
scores or rejected rows; the internal negative-infinity ordering
sentinel is not a persisted observation.
[Ranking verification](review/2026-12-02/runtime-architecture/review.md#rank-candidates-with-one-retained-gate-evaluation)

API budget snapshots retain the generation clock and selected market.
An explicit conflicting market cannot qualify the selected cache;
legacy payloads without a market remain readable. Invalid freshness
bounds cannot trigger sampling. Preserve the original database and
distinguish an automatic cached fallback from a successful refresh.
[API budget verification](review/2026-12-02/runtime-architecture/review.md#admit-api-budget-scope-and-freshness-before-sampling)

Simulation admits exact native trade counts and finite adverse cost
assumptions. Unavailable volume uses the existing conservative fallback;
do not describe it as an observed zero. An impossible simulated exit
cannot become a cash application. Valid finite execution formulas
and original economic populations remain unchanged.
[Execution observation verification](review/2026-12-02/runtime-architecture/review.md#qualify-exact-execution-observations-before-a-simulated-fill)

Liquidity/session medians use only preceding observations from the
same stream and matching UTC bucket. The rolling replay computation
retains the direct formula, exact clock membership and bounded
lookback. Malformed explicit volume is not an observed zero or an
eligible risk input.
[Rolling liquidity verification](review/2026-12-02/runtime-architecture/review.md#reuse-causal-rolling-liquidity-and-matching-session-windows)

Position-exit decisions distinguish invalid price observations from valid
zero returns and disabled barriers. Retain the ordered unavailable fields
and the exact holding and neutral-signal counts. Independent reverse,
time and neutral-signal gates keep their established priority.
[Position exit verification](review/2026-12-02/runtime-architecture/review.md#distinguish-unavailable-price-observations-from-valid-position-exits)

Standard feature signatures bind an ordered sequence of known feature names,
exact positive windows, a finite nonnegative label threshold and an
unambiguous version token. Reject malformed signature inputs rather than
coercing them into a valid saved model identity.

Candle population bounds require a recognized market and interval, exact
millisecond clocks, positive cadence and ordered observation boundaries.
Do not treat an unknown market as USD-M futures or an invalid clock as
an empty valid candle range.

Asset normalization preserves the actual quote identity and deterministic
universe membership. Invalid explicit fallback symbols cannot be converted
into a different quote or satisfy a selected-market identity.

A persisted enabled meta-label policy binds exact observation counts,
chronological split clocks and finite action evidence. The decision
retains the same admitted evidence used to qualify its action; malformed
explicit enablement or signal observations cannot authorize entry.

A selected USD-M stream observation must not contradict its native
product discriminator. Legacy observations without the discriminator
retain their independent selected symbol and route checks. Capture
keeps original bytes, counts rejected events and cannot qualify a
conflicting product for synchronized replay or live aggregation.

Meta-label training binds every declared closed replay trade to one
exact opening row and a valid closing clock, market side, primary score
and finite after-cost outcome. Incomplete or malformed retained evidence
invalidates the report rather than removing a loss or substituting zero.

Native live quote and trade identity requires exact signed 64-bit
clocks and identifiers, the actual selected symbol and finite positive
amounts. A malformed or regressed exchange clock invalidates pending
observations and causal feature history rather than advancing them.

No-order shadow replay requires exact physical receipt order across
all native stream records, including depth messages it does not score.
The corrected observation uses the declared offset with exact whole-
millisecond floor semantics and does not claim independent clock accuracy.

Prospective public capture binds native symbol and stream identity
to its physical receiving route. The raw receipt retains contradictory
selected-symbol events, while invalid-event counts prevent synchronized
derivatives from being emitted for that symbol.

A streaming feature second requires an exact selected native symbol,
nonnegative UTC-second clock with room for its next decision, exact
quote and trade counts and finite numerical economics. Invalid source
observations cannot advance contiguous causal warmup.

Causal dataset selection requires strictly increasing row positions and
exact nonnegative signed 64-bit decision and exit clocks. Compare
ordered integers without wrapped differences and reject an unrepresentable
latency or holding window before vector arithmetic.

Shadow qualification binds exact capture and measurement clocks,
finite offset and round-trip evidence, ordered native exchange limits
and typed integrity counts before reading artifacts or constructing
virtual outcomes. A malformed threshold cannot qualify population size.

Cache keys, manifests and loaded datasets use one canonical admitted
request, including exact clock bounds, verified source flags and digest
text. The retained dataset must match the requested native symbol and
decision interval. Typed-buffer hashing preserves the existing digest.

An idempotent cache save revalidates the same existing manifest and
ordered rows used by cache loading. Do not return a successful existing
key for an incomplete or contradictory retained population, and never
replace its evidence implicitly.

Terminal holdout reservations and finalizations require the selected
native symbol, actual SHA-256 text, exact representable epoch-day
identities and typed lifecycle outcomes. An invalid reservation or
outcome cannot alter the retained holdout ledger.

Corpus certification admits exact native clock bounds and a canonical
ordered archive-type scope. Derive UTC date identities from integers,
cap an inclusive request at 36,600 days and reject ambiguous archive
period labels before reading source evidence.

Inference admission requires exact native clocks, finite real
features, finite positive quote values and representable participation.
Each raw estimator output is exactly one real finite value; a
probability outside the unit interval cannot be calibrated into an
accepted value.

Numerical artifact evidence admitted for runtime qualification uses
exact nonnegative signed 64-bit identities and finite real values.
Boolean or string coercion does not qualify numerical evidence; caller
flags and optional as-of clocks are admitted before artifact reads.

Both artifact loaders require finite JSON numbers and unique object
members. Runtime qualification, estimator construction and artifact
digest refer to a single retained byte snapshot rather than separate
file reads.

Research policy ensembles and action traces require exact ordered source
positions, aligned finite real values, valid probability and agreement
domains, explicit signed sides, boolean eligibility and exact false
authority flags before evaluation.

Research policy scalar settings and risk controls require finite real
values and exact nonnegative day and count identities. Do not qualify
a threshold, penalty or evidence count through text or boolean coercion.

Adaptive barrier outcomes bind exact ordered source indexes and matching
lifecycle horizon. Invalid rows retain NaN PnL and minus-one clock and
outcome sentinels; valid rows contain finite outcomes, positive ordered
barriers and exact representable lifecycle clocks.

Adaptive barrier specifications admit exact native horizon, protection
delays and path resolution; numerical barrier and adverse cost assumptions
must be finite real values within their original bounds.

The retained 100 ms adaptive barrier path requires nonnegative aligned
exact clocks, finite positive quotes, coherent side extrema and
non-crossed BBO closes. Missing masked values and invalid paths do not
qualify numerical evaluation.

Causal sequence and label uniqueness selection requires exact ordered
integer source row and clock identities before any cast. Selected label
clocks follow their original decision; unselected missing labels retain
the minus-one sentinel. Malformed roles cannot qualify training.

An action-value ensemble binds every member to exact ordered source
rows with aligned real finite arrays, paired normalized router
evidence and finite aggregates. No coercion or overflow qualifies a
derived research population.

Shared causal datasets require actual finite real numerical arrays,
actual boolean liquidity flags, and exact nonnegative entry and exit
quote ages not exceeding their declared native maximum. Numerical
execution assumptions cannot qualify through coercion.

Gross midpoint labels require coherent positive quote pairs; unrepresentable
intermediate ratios use the equivalent difference-of-logs calculation.
CUSUM causal features require exact ordered clocks and finite
nonnegative volatility evidence.

Gross forecasts and derived score diagnostics bind exact ordered
source identities, real finite numerical vectors, actual signed
integer sides and the selected ranking method's units. Requested
diagnostic counts are exact positive integers.

Gross forecast and ranking summaries require finite representable
derived values. Overflow in an intermediate reduction is handled
without changing ordinary valid calculations; an unrepresentable
individual error cannot qualify a forecast summary.

Prequential fold configuration and interval evidence require exact
native integer windows and clocks. Validate the source population and
bound label-availability arithmetic before planning any training
role; the inclusive calendar scope is at most 36,600 days.

Daily walk-forward planning requires exact native UTC day, window and
minimum-support identities with a representable next-day boundary.
The causal event mask is boolean; the same exact lifecycle purge
applies to each admitted contiguous role.

Walk-forward recency weights require aligned, exact and ordered source
row and clock identities. Source weights and optional half-life are finite
real values. Reject decay or normalized float32 underflow rather than
silently removing observations from training.

Walk-forward trace and calibration share exact diagnostic score
admission, including method units, source labels and actual finite
policy values. Repeat inactive-score validation before abstention.

Prequential report generation and training binding require exact
millisecond clocks and explicit timezone offsets. Repeat native type,
future tolerance, training boundary and calendar formatting cases.

Retained prequential configuration, complete coverage and fold
identities require native typed scalar comparisons. Repeat exact
record, missing key and finite real metric admission.

Use the same prequential source-data contract in report creation
and verification. Repeat typed split clocks, exact real economics,
feature identities and no-order flags.

Prequential aggregate gates and non-overlap suppression counts
require exact integer identity and finite real metric evidence.
Repeat typed scalar regressions while preserving the locked tolerances.

Retained prequential fold policies require actual finite real values
within the threshold domains. Repeat malformed policy records and
valid boundary checks before row-wise attachment verification.

Require exact native signal-decay horizon, source clocks and
quote availability evidence. Repeat signed clock bounds, causal
transaction ordering and exact same-day support.

Weighted signal-decay AUC requires actual binary labels, finite
real scores and positive weights. Repeat exact tie and pairwise
reference results, extreme class scales, and absent-class behavior.

Dataset and signal-decay cash labels share exact finite coherent
BBO and actual execution-cost admission. Repeat both side formula
parity and invalid or unrepresentable quote outcomes.

Validate historical zero-latency quote support before comparing
delayed outcomes. Repeat malformed identities, causal ages, exact
requested clock support and explicitly unavailable comparisons.

Signal diagnostics share actual aligned real vectors, explicit
non-finite exclusions and exact boolean masks and requested counts.
Repeat valid narrow widths and malformed populations.

Require native bounded placebo replicate and seed identities,
aligned positive weights and finite real summary inputs.
Repeat malformed and boundary contracts without changing the design.

Placebo AUC uses the shared bounded weighted grouping calculation.
Repeat equivalent normal and extreme class weights, deterministic
permutations and the actual AUC domain.

Share stable L1 participation calculation across dataset and
horizon research paths. Repeat extreme intermediate quantities,
representable final ratios and ordinary exact source parity.

Repeat stable weighted accuracy and route-level finite means.
Reject unrepresentable cost differences and retain explicit null
results for unavailable comparison populations.

Repeat ranked event mean and median with extreme finite values,
non-finite selected labels and empty eligible populations.

**Admit exact action feature matrices.** Action-side feature construction admits actual unmasked finite real matrices with ordered feature identities and representable float32 values. A reusable immutable signed column index and shared mirror helper avoid repeated schema work without changing the feature schema hash. On synthetic 32-row inputs median runtime fell from 0.169 to 0.048 ms; the 10,000-row result was noisier and slightly slower (6.843 to 7.420 ms), with similar peak memory. Both output digests matched.

**Bind exact shared action prediction evidence.** Shared action predictions admit exact endpoint identity, finite real vectors, probabilities in [0,1], ordered quantiles, integer sides and boolean consensus. Recompute side agreement using comparisons rather than potentially overflowing subtraction. Ensemble construction rechecks mutable member arrays. The source qualification includes an actual CPU LightGBM predictor.

**Bind shared action ensemble authority and agreement.** Shared action ensemble and consumer contracts bind member counts, endpoint identity, explicitly false authority flags, typed bounded agreement ratios, nonnegative standard deviations and consensus consistency. Consumer policy revalidates evidence and rejects nonfinite advantage strength. Source-only cases additionally exercise optional model runner dependencies.

**Preserve finite antisymmetric advantage arithmetic.** Shared prediction advantage uses the original half-difference operation on ordinary finite inputs and halves operands only when the intermediate would overflow. This preserves representable extreme values, aligned typed evidence and ordinary output parity. A source-only actual CPU predictor was exercised.

**Share stable finite ensemble reductions.** Centralize finite member mean and standard deviation reductions. Use ordinary column reductions when representable, and scaled arithmetic when overflow or false zero variance would otherwise lose valid evidence. Shared advantage aggregation now retains finite values near both 1e308 and 1e-300 scales.

**Preserve representable action value ensemble moments.** Apply the common finite member mean and standard deviation helpers to generic action-value mean and quantile outputs. Preserve finite representable aggregate results for extreme members while retaining failures for genuinely invalid evidence. The multiline constructor argument changes are directly exercised by aggregate tests, although there are no separately instrumented diff lines.

**Admit typed ordered ensemble members and router mass.** Generic and shared ensemble constructors require actual ordered typed member containers. Router evidence must be real, unmasked, finite and individually within [0,1] before normalization checks. Retain only one side stack at a time.

**Reject hidden masks at exact clock and vector boundaries.** Shared architecture validation rejects hidden masks in exact decision clocks and finite real vectors before conversion drops missing-cell evidence. Unmasked ndarray subclasses remain admissible and produce ordinary contiguous views. Source qualification includes optional model and research dependencies.

**Reject hidden masks in dataset and cash quote evidence.** Centralize hidden-cell detection in the feature contract. Dataset creation and row selection reject hidden masks in row identities, features, clocks, numeric and liquidity evidence; selection requires an actual unmasked integer array. The shared cash quote calculation rejects hidden masked price evidence.

**Reuse common hidden cell contract throughout action architecture.** Gross and action architecture, signed feature construction and shared action prediction reuse the common mask admission helper. Score sides and consensus reject hidden cells before conversion. Unmasked ndarray subclasses retain ordinary array admission. Explicit exclusions remain separate evidence.

**Reject hidden masks throughout signal decay evidence.** Signal-decay diagnostics reject hidden masks in signals, row-selection masks, labels, zero-latency quotes and validity flags, routed and ranked paths and placebo outcome evidence before conversion or conditional selection could discard the invalid-cell marker. Explicit exclusions remain supported.

**Reuse exact chronological UTC day partitions.** Ranked event and placebo calculations validate exact ordered decision clocks through the daily direction contract. Placebo partitions use contiguous UTC day slices rather than repeated full-population equality scans. The explicit reference permutation preserves the same seed, order, exclusions, ties and weighted AUC for multiple UTC days with differing class weights.

**Admit actual aligned signal path eligibility.** Reuse one boolean vector contract for explicit row masks and delayed or zero-latency liquidity and validity evidence. Reject non-boolean values, non-array containers and misaligned shapes before conditional selection. Unmasked array subclasses retain identical diagnostic results.

**Align real signal path evidence before routing.** Share real vector alignment and float64 admission for signal, direction, routed and ranked outcome and placebo inputs. Reject malformed types, shapes and unrepresentable finite extended-range inputs before conditional selection. Retain explicit nonfinite exclusions and convert unsigned midpoint evidence before signed negation so unsigned wrap cannot reverse its interpretation.

**Bind exact direction screen prediction evidence.** Direction-screen predictions require nonempty ordered exact endpoint identities, actual finite real unmasked vectors and integer side evidence. The conditional probability, signed score and selected side must match the two raw probabilities. Authority and claim flags must be explicitly false. Aligned CPU predictions retain the original probability calculation and mirrored orientation.

**Admit exact LightGBM role endpoints and sample weights.** The shared LightGBM role boundary requires actual ordered unmasked integer indexes in range and at least the declared support. Weights are aligned actual real unmasked arrays and remain strictly positive and finite in float32. Omitted weights retain unit values. The same contract serves the outcome, shared-action, selective-action, three-action and direction-screen model entry points.

**Bind selective prediction evidence and shared side agreement.** Factorized selective prediction admission preserves exact source endpoints, finite real vectors, distinct probability identities and ordered quantiles. A single preference validator checks actual integer sides and boolean consensus against shared comparison arithmetic, avoiding intermediate subtraction overflow for representable finite action values. Prediction uses the same side calculation.

**Bind three action prediction probability and side evidence.** Three-action predictions reuse exact endpoint, real-vector and side-agreement admission. Preserve separate side-profit and decision-class probabilities, require positive opportunity mass for a defined conditional direction, and check the probability identities. Prediction uses the same non-overflowing mean comparison and bounded decision-side score.

**Revalidate typed ordered factorized ensemble members.** A common ordered typed sequence helper validates every member again before aggregation. Shared, selective and three-action ensembles reject mutable member evidence that no longer meets its prediction contract, and reject unordered or non-sequence containers and wrong member types. The shared public list/tuple admission remains unchanged.

**Share exact action aggregate and trace evidence admission.** Move generic action aggregate array admission into the action architecture for reuse by model and policy boundaries. Require the typed aggregate, exact ordered endpoints, finite real unmasked vectors, valid ranges and explicitly false authority flags. Barrier traces also reject hidden masks in endpoint, side, strength and eligibility arrays.

**Bind selective aggregate and policy evidence.** The selective aggregate and policy share admission of typed nested action values, exact member counts, authority flags, finite real aligned vectors and probability matrices. Recompute moments and direction-member ratios from member evidence; consensus cannot exceed members with nonzero direction. The consumer rechecks mutable inputs and rejects unrepresentable strengths.

**Bind three action ensemble and adapter evidence.** Three-action ensembles reuse exact nested action-value admission and typed probability matrices, keeping decision classes separate from side profit. The aggregate binds both side masses and limits consensus to members with nonzero decision preference. The selective-policy adapter revalidates the entire mutable source ensemble before creating the separate policy view.

**Reuse exact nested action evidence at the shared policy boundary.** Shared-action aggregate construction and policy consumption use the common exact nested action-value admission before signed advantage checks. The consumer passes the already qualified action arrays to the common policy calculation, avoiding a duplicate validation pass. The shared public APIs retain identical ordinary research score semantics.

**Share exact serializable LightGBM model specifications.** Four hurdle family specifications share the identical frozen model bounds and exact JSON-native numeric admission. Reject coerced counts, nonfinite penalties, boolean numeric impostors and unrepresentable scalar values. Direction-screen settings reuse the scalar admission while preserving their distinct experiment bounds. Ordinary native settings and hashes are unchanged.

**Preserve bounded direction utility weights at finite extremes.** Direction utility vectors use actual aligned finite real evidence and a positive native scale. Ordinary margin weights are unchanged. If subtraction would overflow, scale opposite-sign operands before the bounded ratio so representable clipped results remain valid at extreme magnitudes. Synthetic regressions cover finite ordinary, near-maximum and tiny-scale inputs.

**Use bounded strict local model artifact decoding.** Five LightGBM families share the bounded local JSON reader. Qualify regular file identity and size on the opened descriptor before reading, verify the retained byte count, and use the existing strict JSON decoder for unique fields and finite numeric values. Canonical source artifacts retain exact round trips. Source tests include a retained synthetic model artifact.

**Bind exact native direction model metadata.** Direction-screen model admission binds the complete native field set, exact scalar types, explicit false authority, canonical feature identities and consistent original role and class support. The loader preserves typed metadata rather than coercing it before recomputing its digest. The source fixture verifies valid model round trips and rejected malformed metadata.

**Bind native retained model fields without coercion.** All five LightGBM artifact loaders compare the decoded JSON tree to the reconstructed model recursively, preserving exact scalar types and signed zero, ordered arrays, nested fields and dataclass identity. Valid canonical artifacts round trip unchanged. Four synthetic fitted-family regressions distinguish the prior permissive native-field conversion from the retained exact contract.

**Require exact probability calibration input evidence.** Require actual finite unmasked real probability arrays in the unit interval before clipping, aligned binary labels, strictly positive finite weights and exact bounded native coefficient tuples. Preserve ordinary calibration shape, clipping and operation order.

**Normalize calibration weights safely at finite extremes.** Preserve ordinary weight normalization and fall back to scaling when the direct sum overflows or the direct mean loses relative support. Equal extreme finite positive weights retain the uniform result; unrepresentable relative support is rejected without mutating caller arrays.

**Share the deterministic unweighted Platt calibration solver.** Replace the duplicated private microstructure model calibration functions with the shared implementations. The unweighted path avoids unit-weight allocation and preserves the original operation order. Across 28 synthetic populations the original and new outputs had the exact same digest afc910accdc388d81d1343d006c7546d152c3c2099b4487a074c605dee1735ab. At 10,000 elements, traced peak allocation fell from 962,607 to 882,549 bytes and median runtime from 9.440 to 8.925 ms; at 64 elements allocation fell from 8,730 to 8,061 bytes and median from 2.684 to 1.421 ms. Separate-process timings are directional, not an interleaved benchmark.

**Bind exact model backend request and device identity.** Require a normalized actual backend request, integral seed and representable signed 32-bit derived seeds, and exact agreement between the requested backend and supplied backend evidence. Validate actual supported backend kind and device identity before parameter construction. OpenCL IDs must be exact nonnegative signed 32-bit integers before enumeration or explicit override. GPU discovery is mocked; native CPU tests are included.

**Bind temporal action hurdle calibration evidence.** Require exact native bounded calibration scalars and nonworsening finite log loss, actual aligned original logits and binary labels, and actual binary severity masks with positive finite outcome support. Calibrated probabilities, magnitudes and scores must remain finite. Preserve ordinary input dtype, frozen formulas, and operation order. Source qualification includes synthetic CPU temporal model tests.

**Validate fixed temporal replay events before booking.** Snapshot ordered typed hypothetical event records and verify native integer identity, ownership, source target, finite cost and per-symbol overlap before booking the simulated timeline. Derive the booked time from the qualified source outcome. Empty base scenarios retain the frozen cost identity. Ordinary base and stress outcomes retain their prior algorithm.

**Qualify temporal scalers at the training and prediction boundaries.** Require actual real unmasked temporal arrays, exact dimensions, finite positive fitted scaling vectors, actual aligned nonempty boolean training masks, and finite representable float32 outputs. Preserve ordinary arithmetic and clipping, and keep training fit restricted to training rows. The bounded finite scan of a synthetic 32768-by-3-by-71 float32 feature grid reduced traced peak temporary allocation from 6,988,754 to 67,234 bytes; interleaved median runtime increased from 1.553 to 1.806 ms. This isolates the scan, not end-to-end training.

**Share exact fixed temporal replay source admission.** Extract one typed source admission boundary shared by the fixed action hurdle and minute mixture replays. Preserve each family horizon mapping and research calculation; validate candidates, scenarios, exact ordered event identities and finite source outcomes before timeline booking. Both families check exact booking-grid alignment. All twelve synthetic base and stress result records matched byte for byte with digest efa28e046be2d822a53e1f10c142095bfb3183b4dfdccc752a32b65d9b7add63.

**Share the training-only temporal feature scaler.** The minute mixture and barrier temporal model reuse one exact training-only feature fit formula. Apply the actual aligned nonempty training-mask contract to the barrier family, preserve the frozen quartile arithmetic and reject unrepresentable fitted scaling ranges. The source tests compare the prior ordinary formula exactly.

**Bind exact barrier event and risk-unit target evidence.** Require actual aligned unmasked integer event codes and minute clocks, validate the original values before conversion, and avoid the unnecessary full int64 clock copy. Require finite positive stop distances and aligned real payoff arrays; derived risk targets must remain finite in float32. Preserve the exact ordinary class and risk-unit outputs.

**Qualify bounded multiclass event temperature calibration.** Require actual aligned finite real logits and exact integer labels with the complete frozen class axis. Bind native bounded temperature and nonworsening finite log-loss evidence and qualify the optimizer result. Center before scaling only if the scaled row maximum overflows, retaining the ordinary dtype and operation order. All sixteen ordinary synthetic calibration populations shared digest 9598f071694ce0a5756fcd84fd367cb68917a5b9f5cdd22faeca7971e9f3c806.

**Bind fixed barrier replay to the retained source outcome.** Revalidate the ordered event mapping against the exact source clock, role, candidate, event code, side, holding time, stop, take and base/stress payoff before calculating daily hypothetical returns. Include a validated exit after the last viability date rather than dropping it or failing. Three ordinary synthetic replay populations matched the prior output exactly with digest 9c5c91c08c8c13cc05b951d9b0f6662262ad731b36ef074ebf3f672154b75cc0.

**Share exact canonical JSON for temporal model source evidence.** Five temporal model and payoff data modules reuse one compact, sorted, finite canonical ASCII JSON digest. The shared text and digest preserve native reference bytes, Unicode escaping, exact counts, signed zero and nested order. The maintained documentation contract now covers 292 interfaces in 36 modules.

**Stream retained numerical array identities in bounded chunks.** The barrier, stop-time and minute temporal families share bounded C-order numerical array hashing while retaining their distinct original label separators, dtype, shape and bit patterns. On one synthetic 32768-by-3-by-71 transposed float32 grid, the exact digest was 7ebc54446411c8ddc9427f6ae63761f92bea5057036b307f389b6ece3907b5f1. Traced peak temporary allocation fell from 55,836,971 to 8,390,154 bytes and interleaved median runtime from 40.639 to 21.102 ms. The new array contract adds one public named interface, for 293 across 37 modules.

**Share canonical JSON across operator and paper evidence modules.** Eight runtime control, paper execution and Polymarket evidence modules reuse the common canonical JSON text and digest rather than retaining duplicate encoders. Preserve exact canonical text and digest semantics across the synthetic operator and ledger tests. The first partial scratch overlay lacked the full manifest source set; qualify the complete exact package source overlay before preparing release evidence. All operations in these tests are local synthetic fixtures, not account or venue execution.

**Share exact representable path payoff specifications.** The barrier and stop-time specification validators share exact native numeric admission, positive signed-int16 horizon storage, finite widths and cost bounds, and positive representable float32 stop widths. The barrier additionally qualifies its finite take/stop ratio and representable take width. Ordinary specification data and frozen economic settings are unchanged.

**Share exact path payoff clocks and volatility admission.** Both payoff builders share actual ordered nonnegative integer decision-clock admission, exact lowercase source digest and finite nonnegative aligned real volatility evidence. Reuse the original stop-width arithmetic and preserve canonical int64 clocks; the barrier also requires actual aligned boolean predecessor role masks. Four synthetic legacy and supplied-funding result populations matched exact array bytes and metadata digest 43f0638454cc549c1115cc4a8ce2cdacd74f9bb84141bf3e3f4de7123e060410.

**Bind the minute temporal source grid and exact role evidence.** Share exact millisecond clock admission between the payoff and minute temporal families. Require nonempty symbol-major source rows, actual aligned integer clocks and symbols, unique feature names, actual finite features and targets, exact nonoverlapping boolean roles and a native source certificate digest. Preserve the time-major feature view and ordinary stream identities; the synthetic prior and candidate digest record matched 463ea806dcaf6d1f880643bd3a1ead73689b455786f7878058e9bad41b7fdc79.

**Bind barrier predecessors to the exact temporal source grid.** The minute and barrier consumers share exact symbol-major clock and symbol-block admission. Bind the barrier predecessor grid and source certificate evidence to the temporal grid before deriving outcomes. Synthetic predecessor fixtures now supply the same exact source clock and evidence as the actual typed contract. Four ordinary legacy and supplied-funding result populations again matched digest 43f0638454cc549c1115cc4a8ce2cdacd74f9bb84141bf3e3f4de7123e060410.

**Preserve outward funding cash bounds at native numeric extremes.** Require actual unmasked real bounds and a native boolean direction. Compare original floating values without narrowing, and compare exceptional wide integer bounds exactly before selecting the next outward float32 value. Reject unrepresentable outward bounds and preserve the original arrays. Ten ordinary synthetic numeric populations retain exact lower and upper byte outputs with digest d04f4692c58f5c3acd11937ed3db393d9167d96a0cfb4ec55ed973b3ae36bb54.

**Preserve exact funding label clocks and price vectors.** Shared exact millisecond and float64 vector admission rejects masked, nonnative and lossily representable inputs before constructing label state. Native integer clocks and finite real prices retain their exact supplied values; provenance remains canonical.

**Reuse immutable exact funding payment prefixes.** A lazy per-series, per-side payment and event-count prefix eliminates duplicate reconstruction while keeping returned arrays independent. Replacement series get independent caches. Interleaved synthetic software-only timing comparison of 512 supplied events and 2048 holding rows per side: exact digest bcc89e2bb2c77939459f0df5bd32b76d75de11bc5d763076d2eaa2a0c4a96f19; prior median 10.155 ms and peak 254,840 bytes, warm 0.769 ms and 169,488 bytes, cold including series construction 10.451 ms and 214,438 bytes. Retained prefixes occupy 36,928 bytes per side. The cold measurement includes construction and is not a like-for-like prior cold comparison.

**Require exact native funding event source evidence.** Validate native raw bytes, hashes, registered symbols and exact fractional values; bound clocks by signed int64 and snapshot ordered actual sequences before exact population reconciliation. Reuse strict JSON decoding and preserve the original event cash law.

**Bind stateful cash labels to exact native source grids.** Share bounded finite array admission and require actual ordered clocks, unmasked native symbols and unique feature names, finite real features and exact source-bound identities. Preserve source clock dtype in the feature digest and canonical JSON semantics.

**Require exact stateful inventory replay source evidence.** Validate actual clocks and symbols and exactly float64-representable selected forecast and boundary prices before replay. Preserve the frozen decision and cash laws and use canonical JSON identities. Document one additional named public interface, bringing the maintained contract to 330 interfaces across 45 modules.

**Share bounded identity streaming for numerical array collections.** Retain the original names-NUL, dtype, shape and exact C-order payload identity across the stateful and distributional model families. A synthetic array collection matched digest 13a79ebc1a3cb9d1558cb8d3cde5b070ea0cbd931a34a670db8dcc39a98bccb4; traced peak allocation fell from 55,836,931 to 8,390,252 bytes and interleaved median runtime from 41.346 to 20.804 ms.

**Require exact native stateful position policy inputs.** Admit actual unmasked real forecast grids with exactly representable float64 values and finite native costs, modes and holding parameters. Reject nonpositive underflowed or overflowing transition hurdles before decisions. Twelve ordinary synthetic policy populations preserve exact schedule arrays, reasons and durations with digest 9828312b98015f695bdf5b1fef860d83b0fb654198681e1ecf4965a621e5536d.

**Share exact chronological source grids across stateful models.** Share time-major integer clock, registered symbol and exact cadence admission across inventory and distributional source consumers; validate actual feature and target axes and unique native names. Preserve the original distributional clock dtype in its digest and correct time-major terminology in the legacy hourly source docs. Three synthetic clock-dtype dataset digests and one exact fixed-base replay digest match the predecessor.

**Require finite distributional targets and exact chronological roles.** Admit exact actual return arrays, native positive horizon sequences and finite float32 forward-target storage while retaining the frozen compounding law and NaN incomplete tails. Bound integer target-end arithmetic and require exact chronological role clocks and target axes. Six synthetic compounding and role populations match digest 2958780c998ad59094e58c652d59f3c10bfe7c6267523d1d2f28e7446807836f.

**Validate distributional scalers and fitting role evidence.** Validate actual boolean fitting masks, aligned selected rows, finite statistics and positive scales. Reject nonfinite feature intermediates before clipping and infinite target or forecast storage while preserving incomplete-target NaNs. Seven ordinary synthetic scaler statistics and output arrays match digest 43eac2b8711baf480cb7308bdc30b539fb2154a8013084bbdd2b4f2fd15ba65c.

**Bind distributional fixed ledgers to exact source decisions.** Require contiguous evaluation spans, actual exactly representable selected forecasts and hourly source values, native finite cost and repricing inputs, and every retained trade identity bound to its clock, registered symbol, side, horizon and original base-cost relationship. Reject overlaps and nonfinite conditional trade cash without changing the selection or accounting laws. An ordinary synthetic 291-trade ledger and base/stress outputs match digest 0c259be2ed87034f258ad05852af65754b57791f3d91b86bfa246bedf2d0e9fa.

**Share exact causal residual and quantile loss kernels.** Reuse the base causal residual architecture under the original joint class name and a single quantile-loss value kernel across base, stable and flattened joint models. Enforce tensor-axis and floating dtype contracts before any broadcast without additional device synchronization. Original reductions, checkpoint parameter names, nonzero loss and gradient outputs are preserved. Two synthetic CPU model state, forecast, loss and gradient populations match digest b02564e90d6595a8bc815da67e7d510b65aecb0f16e5a3240efa1f3b4bd8997f. The inherited joint forward contract is documented at its shared implementation, leaving 401 directly named interfaces in 51 modules.

**Share source-bound consensus replay and precompute seed extrema.** Share source decision identity, base-cost value checks, actual replay input admission and conditional trade cash across the base and joint families. Validate native candidate identity and exact selected seed medians while retaining future candidate IDs with explicit bootstrap seeds. Precompute the same seed minima and maxima once. An ordinary synthetic 291-trade ledger and base/stress outputs match digest 8d64cbfb59d26ce6e6547b894f7cc5761341015d2364c78d07d9e721e7421949. On a separate synthetic software-only timing comparison of 1,024 supplied hours and 3,003 retained selections, the exact ledger digest is 3883a0104d048f618342559221cbd3e2c0d5b0922fb7ad38a271ad7355be71ca; interleaved median runtime fell from 68.697 to 14.734 ms, with traced peak allocation increasing from 1,353,043 to 1,832,963 bytes. The memory tradeoff and isolated timing do not qualify model or financial performance.

**Share exact utility target and scaler admission.** Reuse the shared selected-row and scaler parameter admission for additive utility targets and normalization. Require actual finite return inputs and native aligned role masks, reject nonfinite float32 storage and preserve incomplete-target NaNs and their false action labels. Six ordinary synthetic utility target, scaler, normalized and label arrays match digest c1ded090195e5dbd1906a5c114847a43fe4848006c64ce971649b0755ea143e2.

**Admit exact sequential scores and fixed action ledgers.** Share actual nonempty boolean role masks and preserve integer position values before any int8 conversion. Require exact finite Q scores, actual role and chronological source grids, native costs and bootstrap evidence; reject invalid conditional equity. Two ordinary synthetic policies with fixed base and stress replays match digest ddc34764ecb3c11096e4032f7ff67738c4dcda629bc47732585e73dabe3ba37b.

**Validate sequential specifications and exact reward source values.** Require native model geometry, training and optimizer parameters, distinct seeds and finite bootstrap/cost specification. Reuse actual selected role admission, reject lossy reward inputs and nonfinite transition outputs. Nine ordinary synthetic reward arrays, scale and frozen specification match digest 78b8498ab09f7a0119517cf11a4ef504ee56284c8f1d1562448b128330b0cb76.

**Validate sequential Bellman and quantile tensor axes.** Validate actual floating Torch tensor ranks, exact position and quantile axes, aligned devices, nonempty dimensions, finite native discount and cost, and representable normal-positive Huber threshold before arithmetic. No new device transfer or numerical kernel is required. Six ordinary CPU loss, gradient and Bellman tensors match digest fff30faa655cc572610d437b474abce5c75c188cd08bdbdf37fa267ffa42aa62.

**Bind utility ledger forecasts and precompute exact seed evidence.** Require contiguous evaluation, actual source targets and hourly inputs, native candidate identity, exact finite selected seed utilities and probabilities between zero and one. Preserve the frozen accounting assertion, selection law and identity while computing per-seed extrema and medians once. Exact synthetic 3,003-selection ledger digest 37218b00934d78c753f3635e35a32427eb959cfce168ede3493b85f7757f37a7 and mixed 21-selection digest 2ab3f0396e7bdfae5caedc7e7e6842a9eae985398b5be3109adf3deb95776269. On 1,024 supplied synthetic hours, interleaved median software timing fell from 284.951 to 28.178 ms; traced peak temporary allocation increased from 1,457,575 to 2,914,979 bytes. This is an isolated timing/memory tradeoff, not economic evidence.

**Share the monotone five-quantile model head.** Use one ordered softplus-width quantile construction across base, joint, utility and sequential model families without changing registered shapes or quantile levels. Four ordinary synthetic CPU model state, output and gradient populations match exact digest b936f1a7c704c8f514d06603d96be13b15670427ee31dff418060ac26aadc934. The added regression verifies the shared construction and exact gradients.

**Share exact peer consistency and validate EMA updates.** Use one standardized peer consistency calculation across stable and utility families, enforce actual aligned floating tensor metadata and finite native epsilon, and validate every distinct EMA parameter pair before mutation. Preserve the successful update law and reject malformed WaveBound epsilon. Ordinary CPU peer components, gradients, bounded losses and EMA state match digest c05fc55354edd70b4435cec7defcdca8d1d1b9236ec623e7f5915638ff612834.

**Require aligned floating tensors before utility loss arithmetic.** Validate actual nonempty aligned floating utility, logistic, ranking, quantile and action-label tensors and their devices before implicit broadcasting; require the native registered rank weight and offset. Keep the original losses, reductions and gradients without new device synchronization. Ordinary CPU control and ranked objective, component and gradient outputs match digest aa5d0b32ab4fd251a495fb080408d4d1fd6be5afc58551e326b9ab85572ef534.

**Restore exact joint optimizer parameters after failed perturbation.** Reject nonfinite first and second joint optimizer losses before update. Retain pre-perturbation parameter copies until the SAM second pass and clipping succeed; restore exact copies and clear gradients on failure without advancing optimizer state. Preserve the frozen successful subtraction and update law. Ordinary CPU SAM and AdamW loss, state and moment outputs match digest 1405f7507170dd7d1da018cafe8df729999442763953c2ed7d9c4cf354685dd2. The isolated four-feature-per-symbol model needs 415,216 nominal extra snapshot bytes; target GPU memory and runtime remain unqualified.

**Bound exact float64 admission and vectorize wide integer round trips.** Check finite values and exact extended-float or wide-integer round trips in bounded aligned chunks. Explicitly reject a stored float rounded to the exclusive integer upper bound before casting back. The predecessor also passes the new native-extreme parity cases. In interleaved synthetic software timing, one million exactly representable wide int64 values retain digest 8abc8ca33c4fb06d3b561bf811be06ddca7fc8e34a1317ecdb556400a2a1bfc7; median 202.449 to 2.564 ms, traced peak 17,001,064 to 8,592,674 bytes. Four million ordinary int64 values retain digest e4367c30a41011cad33cd8cd0b6ee89c2ef03b0cd8f20b78c027d55ac371caec; median 14.231 to 14.624 ms and peak 40,000,744 to 32,592,674 bytes. The ordinary-path timing tradeoff and reduced temporary memory are retained explicitly.

**Enforce exact native causal pretraining policy admission.** Reject boolean, coercive, nonfinite or nonrepresentable optimizer and split settings before use. Reconstruct native policy fields without coercion and compare canonical serialized bytes, rather than Python numeric equality; preserve the exact native scalar identity. Reuse the shared canonical JSON digest. The ordinary default and nondefault serialized policy panel retains digest f54852fe1ad5da65bb6838e9dedf2465d1c2f063507af772e024e9d72d5c0490.

**Enforce native supervised training and exact policy reconstruction.** Validate native tuple, seed, count, mode, grouping and optimizer scalar fields without coercion, within the supported unsigned PyTorch seed range. Centralize reconstruction in a documented configuration classmethod and bind complete canonical serialized fields. Ordinary default and target-free benchmark grouping policy panel retains digest fa3480f1f792de5652b69bb83d3fc3ce9cccbb1c00f16f552165842741f7dca7. The maintained public contract check covers 478 interfaces across 56 modules.

**Reject noncanonical persisted event target-loss scale values.** Preserve exact serialized array scalar types and canonical payload identity on scale reload, rather than accepting booleans and integral floats as native counts or numeric values. Normalize malformed nonmapping, digest and overflow errors to contract failures. Ordinary fitted scale artifacts and the synthetic end-to-end pretest reload tests remain valid.

**Enforce native paired action boosting specification and seed admission.** Reject fractional and coercive structural boosting fields, nonnative or nonfinite real settings and coerced LightGBM seeds. Pass the unchanged seed to the shared backend contract before execution, and reuse shared canonical JSON identity for existing model and calibration artifacts. Ordinary synthetic CPU model, OOF and calibration parity retains digest 73b34c0d8a71e068a4a0886dadd7b9e6031b25d4cf773eeb25c643dae53f2cf0.

**Admit paired action clocks source arrays and row masks exactly.** Validate real unmasked source arrays and native integer decision and exit clocks before narrowing, reject nonnative feature names and truthy-coerced fold masks, and use the shared chronology and mask contracts. The ordinary synthetic CPU model, OOF and calibration panel retains digest 73b34c0d8a71e068a4a0886dadd7b9e6031b25d4cf773eeb25c643dae53f2cf0.

**Bound paired action calibration to admitted native rows and finite peers.** Use exact native clocks, boolean fit masks and real numerical tensors, and validate every admitted peer before taking a median. Convert and aggregate only fit-role rows while preserving unselected missing predictions. Ordinary synthetic CPU model, OOF and calibration parity retains digest 73b34c0d8a71e068a4a0886dadd7b9e6031b25d4cf773eeb25c643dae53f2cf0. In six interleaved synthetic software-only samples on 50,000 generated timestamps with 2,000 selected fit timestamps, calibration digest 918575cdb854f3885983240a1753dbacb95f1bbceb3994e41ba3ae75f76a7b94 is unchanged; traced allocation peak falls from 48,620,015 to 2,040,197 bytes and median wall time from 234.523 to 47.665 ms. The timings were measured under concurrent CPU test load and are not isolated host benchmarks.

**Unify paired action calibration admission and local artifact reload.** Unify standalone and paired isotonic and quantile validation, enforcing native fit counts, finite ordered blocks, exact chronological bounds and explicit non-authority fields. Strict JSON decoding and exact artifact field admission reject malformed local evidence before the calibration is usable. The ordinary CPU model, OOF and calibration panel retains digest 73b34c0d8a71e068a4a0886dadd7b9e6031b25d4cf773eeb25c643dae53f2cf0.

**Validate complete native paired action model metadata before loading.** Validate native registered model metadata before any booster reload, including exact seed and count bounds, finite ordered factor bounds, feature names, provenance digests and explicitly false authority fields. Use shared strict JSON decoding and exact nested specification fields. Ordinary synthetic CPU model, OOF and calibration identity retains digest 73b34c0d8a71e068a4a0886dadd7b9e6031b25d4cf773eeb25c643dae53f2cf0.

**Respect allocated CPU threads in LightGBM training.** Bound explicit and automatic-fallback CPU tree training to available process CPUs, a visible Linux cgroup v2 bandwidth limit, the existing 16-thread ceiling and a valid explicit outer OpenMP thread request. Keep accelerator parameters unchanged. On this CPU-only host with five available logical CPUs and a visible four-core quota, four interleaved synthetic software-only fits on 100,000 generated rows and 80 trees retained tree/prediction digest df11810649ac797a7dc8f61b7135a52766f18e02d701f2f50b9cfb13f1bfbfcd, with configured threads 5 to 4 and median fit time 308.646 to 226.708 ms. Explicit OMP_NUM_THREADS=1 on 10,000 synthetic rows and 40 trees retained tree/prediction digest 799a8159ca4089bf66bb1d9bdd09e838dce91307519a997579139196a9ce319a, with threads 5 to 1 and median fit time 24.080 to 46.121 ms; an explicit resource cap trades individual fit latency for allocation adherence. Native model text digests differ as expected because the serialized thread parameter differs. No historical artifact was regenerated and no hardware qualification is inferred.

**Reuse tape depth replay predictions and stream evaluation fingerprints.** Reuse the admitted calibration direction prediction instead of executing it twice; select only the retained row and feature axes, and serialize the replayed signal policy once. Stream contiguous evaluation fingerprint bytes without a full payload copy. The synthetic replay digest f3a159e5a479f9be446516570c9a30ae6d663662518e7c5803494d7d9e007f47 is unchanged. On one million generated rows, exact fingerprint f61c6902cdcfa7ee78f2636defbf7c718092fa87e7212dcd2e3cc2b186e5e4ae retains six interleaved software-only samples: median 42.089 to 41.032 ms, traced peak 8,000,993 to 3,359 bytes. The test verifies one calibration and one evaluation direction inference.

**Vectorize exact cross asset ranks and admit aligned prediction metrics.** Admit aligned native real prediction and observed vectors and exact finite float64 conversion, retaining explicit nonfinite prediction counts. Replace per-row Python ranking with stable zero-based average tie ranks. The ordinary synthetic metric digest cbcb9c8ed72379cf5abe7c5727250e575bdf7f1fbc620e63dbab4cc31b578526 is unchanged. Six interleaved synthetic software-only samples on 500,000 values retain exact unique ranks ba641f4a6cfd2184185ec5431467bc1a324cfab56faa60e405b05e02622aa763 (median 2713.811 to 67.856 ms; peak 12,001,112 to 16,501,255 bytes) and tied ranks 71b0cb4593894ab8b25bf996f0b63a607a9c231182666dea60fd343dd7cb5631 (median 934.457 to 59.544 ms; peak 12,001,096 to 16,533,943 bytes). The temporary-memory tradeoff is explicit.

**Admit cross asset calibration and replay populations exactly.** Validate exact native role masks, aligned real prediction and observed target arrays, native symbol indexes, threshold and bootstrap controls. Cache finite fit-role rows and selected prediction arrays before identical per-symbol dot products. An ordinary synthetic replay retains digest 8b223ba652e13978a23c6f3a0d135fadd1d07be06ddeb91f8c21d7a253c3710e. On 900,000 generated rows, exact amplitude digest 3c541cb4c305e009a308cfc17477e8e4781322ffff2cd982827003f077f47844 retains six interleaved software-only samples: median 18.515 to 8.801 ms, traced peak 7,802,908 to 9,663,100 bytes. Preserve the empty-role result and original bootstrap arithmetic.

**Admit exact native tape depth source and dataset controls.** Reject coercive clock, symbol, depth policy and dataset sizing inputs before local warehouse access. Validate peer context interval before reading target evidence. Calculate source dates from exact UTC day arithmetic and require explicitly verified slice evidence. The normal synthetic warehouse, cache and feature-slice tests remain valid.

**Stream canonical tape depth array evidence in bounded chunks.** Share the fixed little-endian named-array payload writer between tape datasets and evaluation batches, retaining the original shape header, C-order values and canonical NaN bit policy. A dedicated parity test covers contiguous, noncontiguous, mixed-endian, empty and NaN-bearing arrays across chunk boundaries. The predecessor passed the five public parity assertions. On 500,000 generated rows and 20 features, fingerprint 697ba965a643a914445130eb8bef8bbb9a8370b15b830c823c436922f1a7e4f9 is unchanged; six interleaved software-only samples reduce median time 79.023 to 43.681 ms and traced allocation peak 80,002,921 to 1,314,840 bytes. The scoped private contract check now covers 19 functions in two numeric boundary modules.

**Validate native tape depth training profiles and purged clocks.** Reject coercive profile, seed, segment and split controls before model fitting; admit exact ordered decision times and aligned native label-exit clocks, and require explicitly verified source evidence. Ordinary synthetic held-forward replay and split evidence retain digest a64ee66a78ff7b1d9971cfd3178d71aab0151ee6bec8f2a5a9f4cd136579ee9e.

**Admit native tape depth artifact policy and metadata.** Use strict JSON decoding and native scalar admission for persisted tape depth signal policies and their metadata. Reject bool, coercive numeric text, nonfinite/overflowing scalars and malformed structures before model reconstruction; require explicitly false execution authority. An unchanged generated artifact and held-forward replay retain exact digest 0104ca574990925219386f5fd8a208b4ba7c2757f1189d2f6284330d1730c274. Private numeric boundary coverage now includes 20 functions in two shared modules.

**Consolidate native finite binary64 scalar admission.** Consolidate identical native scalar admission across payoff specifications, impact-absorption pretraining and training, paired LightGBM and cross-asset calibration. Retain the payoff private import alias while removing duplicate implementations; use the shared tape-depth boundary helper. Static source and installed-wheel tests require one implementation. Generated CPU paired-model/calibration output retains digest 141d4f95e98347707ba98ce5d916a655744e4d50278fdcd22b3e609db4226965 and the cross-asset replay retains 8b223ba652e13978a23c6f3a0d135fadd1d07be06ddeb91f8c21d7a253c3710e. The maintained private contract inventory covers 19 functions after removing the redundant payoff definition.

**Admit nested tape depth model and evaluation evidence before reconstruction.** Require exact native research artifact training metadata, ensemble keys and iteration counts, strictly purged role clocks, consistent evaluation counts and finite native metrics before saving, loading or reconstructing a tape/depth forecast. Do not coerce native model text. Validate malformed evidence before any model reconstruction. The same generated artifact and held-forward replay retain exact digest 5c504168f5470eed8884057261387157fa5a64f312eb32a852c65071e1ee328a.

**Consolidate stable average ranks across six model evaluators.** Use one vectorized stable average-rank implementation across tape/depth, cross-asset, gross architecture, price discovery, epistemic and make/take evaluations. Preserve each schema's prior comparison dtype and zero- or one-based convention, including signed zero, ties and separate NaN positions. The maintained shared numeric boundary inventory covers 20 public and private functions. All six synthetic evaluation rank arrays retain digest 288de6ca03d9e426ff637cd3fdc28f570d7a2d5e4cce80528efaf45e81e19e1e. Three software-only samples per implementation on 500,000 generated tape rows: unique median 3752.670 to 71.024 ms, traced peak 8,001,000 to 16,501,255 bytes; tied median 1976.178 to 45.691 ms, traced peak 8,001,000 to 16,533,943 bytes. The temporary-memory tradeoff is explicit.

**Admit exact source bound tape depth cache requests before storage.** Share the registered native horizon, latency, cadence and snapshot age controls between feature builds and cache requests. Require exact verified source fingerprints, supported symbol and UTC clock bounds before warehouse access. Validate normalized dataset symbol and aligned native decision and label clocks before cache writes. Preserve ordinary transactional reconstruction and exact generated cache identity. A generated source-bound request retains exact cache key d1d02964e87d4d6bc00f961e80047129d061c689828d452efc02d41ed7ab1db2.

**Admit depth stress states and row indexes before narrowing.** Validate native integer sequences and arrays before casting state codes or row indexes. Reject fractional, masked, boolean and overflowing values; preserve original integer array dtype until its admitted storage conversion. Admit native real normalized probability matrices, finite positive smoothing and explicit conditional policy. Shared numeric boundary inventory now covers 21 public and private functions. The generated threshold, state transitions, proper scores, complete CPU model and prediction evidence retain exact digest 9330f7f9518e6eae8454858ff21456f79924e5838c5c8758993c06d227d0c247.

**Validate native depth stress training and serialized classifier evidence.** Admit exact threshold and model evidence, lowercase digest, feature matrix and names, signed seed and iteration controls before training or reconstruction. Reject coercive fields, masked or invalid model arrays and malformed metadata without reaching native backend operations. Preserve ordinary research-only CPU classifier predictions and serialized-model identity. The generated threshold, state transitions, proper scores, complete CPU model and prediction evidence retain exact digest 9330f7f9518e6eae8454858ff21456f79924e5838c5c8758993c06d227d0c247.

**Share exact native lowercase digest admission across evidence modules.** Consolidate identical lowercase native SHA-256 validation across tape/depth model and cache, depth stress, paired LightGBM and exact funding evidence. Retain private compatibility aliases and use a compiled full-string ASCII predicate. Extend the maintained shared boundary documentation check to strict JSON; it covers 28 public and private functions across three modules, including overlap with the public inventory. Do not change legacy normalization contracts. All 101,004 generated digest-admission outcomes retain exact identity 54b4fb256d19f24f29b643f1fdb6bafbcd19beca0f15f432dc0d92c86865e7de. Three software-only samples per implementation: cache median 242.139 to 100.497 ms, traced peak 110,090 to 110,896 bytes; depth median 234.885 to 101.949 ms, traced peak 110,090 to 110,896 bytes; paired median 242.272 to 106.199 ms, traced peak 110,090 to 110,896 bytes; funding median 150.623 to 100.252 ms, traced peak 110,960 to 110,896 bytes.

**Admit aligned tape depth forecast vectors before calibration and metrics.** Require aligned native finite real forecast and observation vectors before calibration, classification and signal evaluation. Use exact float64 quantile-bound arithmetic for both actions and metrics, fixing inconsistent float32 boundary decisions. Reject mismatched decision-row populations and nonfinite derived metrics. Reuse admitted ordered bounds for the metric action masks rather than sorting and validating them twice. Preserve synthetic ordinary artifact replay. The same generated artifact and held-forward replay retain exact digest 322c68544ecc3b9b9f7526e7aec6984479b77185b032e6d568db57582dba98c9.

**Consolidate canonical JSON evidence across ten model modules.** Replace 14 duplicate canonical JSON text or digest implementations across ten active model, cache and evaluation modules with the common strict repository serialization. Retain historical private names and keyword signatures through explicit aliases or small documented forwarding functions. Check exact canonical payloads, Unicode, wide integers, negative zero and nonfinite rejection in source and enforce the shared implementation statically in the installed base wheel. Do not alter any retained artifact schema or original economic input. Generated canonical text and digest evidence across all ten modules retains exact identity 78ee7001d1fc031fb74dac8cdc4d973d900f8dc12dcdd769d51bc8e5ace313a9.

**Share native price discovery binary forecast admission and proper scores.** Admit aligned finite native binary outcomes and positive-class probabilities in [0,1] before clipping or calibration. Retain legitimate boolean outcome arrays and reject coercive or invalid probability arrays. Validate the fixed tuning population once before scalar temperature optimization, and compute per-row proper scores without a redundant aggregate log loss. Preserve exact generated ordinary calibration and metric outputs. Generated calibration, metrics and loss rows retain exact digest 8732637063b718c0cc84660499ee5ac033f931aa9be9dc395fc6f8aa46b5c56d. Three software-only samples per implementation on 100,000 generated rows: temperature median 66.379 to 67.543 ms, traced peak 4,808,072 to 4,808,192 bytes; metrics median 1032.058 to 1001.782 ms, traced peak 5,102,591 to 5,102,647 bytes. The temperature samples do not establish a runtime speedup; the structural validation reuse and exact results are the qualification.

**Admit native continuous price discovery forecasts and finite derived losses.** Share exact aligned native real forecast admission between calibration, proper scores and rank association. Reject invalid or lossy vectors before arithmetic, preserve the one-row loss contract and constant-rank undefined result, reject nonfinite derived losses or model metrics. Avoid repeated admission in aggregate metrics and retain ordinary generated calibration and score identity. Generated continuous forecast calibration and metric evidence retains exact digest f775139467fa51876c7d6e33935e3d7fd53d99c310a33f8280f82dae2ed51f95. Three software-only samples per implementation on 100,000 generated rows: calibration median 0.736 to 0.815 ms, traced peak 1,601,461 to 1,602,192 bytes; metrics median 21.907 to 23.302 ms, traced peak 5,702,051 to 5,702,563 bytes. The additional finite-arithmetic checks retain a modest measured cost; these samples do not establish a speedup.

**Group exact UTC day metric populations in one ordered traversal.** Admit native integer day identifiers and the correct binary or continuous forecast population before aggregation. Reuse contiguous chronological day slices without full-population masks; stably group unsorted days once and preserve within-day order. Omit undefined single-observation rank days and require native finite bootstrap values, exact draw counts and nonnegative seeds. Generated UTC-day grouped metric evidence retains exact digest 47d44b491787278156494c061b88a6af4d2886fca29a140d8b0cbe6d9ad188c8. Three software-only samples per implementation on 500,000 generated rows: shuffled_balanced median 108.950 to 40.702 ms, traced peak 5,001,367 to 8,503,055 bytes; shuffled_spearman median 265.072 to 154.019 ms, traced peak 5,001,367 to 8,503,055 bytes; sorted_balanced median 60.678 to 7.804 ms, traced peak 5,002,887 to 1,002,624 bytes; sorted_spearman median 195.680 to 120.567 ms, traced peak 5,001,367 to 502,743 bytes. The stable unsorted path trades temporary sort storage for fewer full-population passes; the chronological path avoids that sort.

**Validate native tape depth calendar plans and complete warehouse requests.** Share native target horizon, latency and cadence controls with feature building and caching. Admit exact UTC whole-second source clocks, calendar and fold budgets, supported native symbol sequences and their complete controls before warehouse access. Preserve original ordinary plan and coverage identities; enforce matching helper and public default controls. The ordinary generated symbol plan and coverage evidence retains exact identity f475923b994131cb4db9be4bad2305ca0fc9500a61a8871b1382de91199a9148.

**Admit tape depth run controls and protect prior output evidence before planning.** Share registered model-profile admission between training and rolling planning. Validate native run switches, counts, timing, backend and locked winner fields before warehouse work or directory creation. Check prior local output evidence before planning and again before publication to retain competing evidence. Preserve ordinary generated plan configuration and identity. The ordinary generated plan-only run and persisted file evidence retains exact identity 4978dd5c4bfb865ea37818886073d98f32ee2b30f9260c0bf4554fda2d39d32f.

**Stream exact tape depth prediction tables with compact numeric columns.** Validate native aligned clocks, observations, probabilities and fixed policy before creating output. Reuse constant policy text, retain exact deterministic gzip CSV bytes and use a unique same-directory temporary file. Read exact-width rows into compact typed numeric columns and compare policy fields as they arrive. Preserve the original file on failed local replacement. Generated deterministic compressed prediction table evidence retains exact digest f895436ad92e60d0d2d0d704a04f90c68039e917120e3baa109fc47d128975a4. Three software-only samples per implementation on 100,000 generated rows: read median 3105.611 to 2477.422 ms, traced peak 63,347,394 to 6,885,966 bytes; write median 8089.157 to 3561.790 ms, traced peak 2,271,727 to 2,275,281 bytes.

**Share strict local tape depth report decoding and canonical fingerprints.** Use the common strict JSON parser for plan, resume, screening, study, execution-design and confirmation evidence. Reject duplicate and nonfinite numeric fields without changing retained file identities or size-limit diagnostics. Reuse canonical report digests and strict native lowercase digest validation while retaining original normal evidence schemas. The canonical generated report and original static design evidence retains exact identity cc809a98b7a84bb6715576a468f3849322206a6fdaf2c5b1bb2826d077cc55b8.

**Admit complete tape depth screening studies before output.** Share supported symbol and compute request admission with the rolling evaluator. Validate exact study switches, calendar/count limits and every design candidate's registered native parameters before creating a destination. Do not silently coerce an unsupported design field. Compare resume configuration by canonical JSON identity, enforce native completed/total fold counts, and normalize compute requests consistently. Preserve ordinary offline plan identity. The ordinary generated screening study plan evidence retains exact identity fc40519d6b5586cb11b68455bca1721774110d9b81d116c839d79c4f8a1e061f.

**Validate exact tape depth fold populations before data or model access.** Admit direct fold clock, profile, backend and bounded native row controls before build or prefetched-source access. Verify the complete native fold plan chronology, relative cadence, exact estimated dataset/evaluation counts and per-fold row budget. Validate the prefetched dataset's native control metadata before source verification. Preserve ordinary generated CPU fold artifacts and held-forward predictions with the training timestamp fixed in the synthetic parity harness. The ordinary generated CPU fold artifacts and predictions evidence retains exact identity 1053906e03c791105f7af6ffabe554e89dfc5c1240c7bade7b9420759db68cc5.

**Share exact tape depth build and slice causal source intervals.** Share the exact integer entry-delay ceiling and causal warehouse prior-reference query between planning, feature builds and prefetched slices. Admit UTC coverage and derived interval bounds before querying a prior reference; require exact whole-second native warehouse source clocks and a retained reference within the requested historical bound. Preserve ordinary source and plan fingerprints. The ordinary generated causal source bounds and fold plan evidence retains exact identity ba0272e779db1a9a97646f7b558d0dab08241bbbe89d114b79956b57ec502038.

**Select exact experiment calendar windows with linear candidate indexing.** Use the endpoint difference of a sorted unique date sequence to identify complete contiguous windows without repeated date-range scans. Select each non-overlapping candidate by its original space-filling key and deterministic hash tie-break using one minimum traversal, eliminating repeated linear index searches and full sorting. Handle calendar-end bounds without constructing an out-of-range date and reuse canonical JSON fingerprints. Preserve exact ordinary generated design and window identities. Generated deterministic experiment calendar window evidence retains exact digest 805253c470be232856d1412ad88d947c8f3d4e879c59c23ecb9a55133d475c01. Three software-only samples per implementation on 3,500 generated rows: calendar median 1417.903 to 500.444 ms, traced peak 1,431,099 to 822,192 bytes.

**Require native experiment design fields and domain identity.** Validate native domain names, scales, bounds and scalar choices before sampling. Keep categorical native types distinct rather than relying on Python cross-type numeric equality. Require exact native sampling controls, calendar counts, serialized candidate indexes, domain shapes, trial counts and verified fingerprint fields before accepting experiment evidence. Preserve exact ordinary generated and serialized designs. The ordinary generated native experiment design evidence retains exact identity 9d9772cc3203764cbd051effa49aef1d15fcd272ec322f1f89a94d64e9f08390.

**Admit finite native experiment stage gates and window metrics.** Require registered non-terminal stage and window records, native verification fields, finite metrics, bounded native counts, exact candidate digest and nonnegative cumulative trial burden. Reject nonfinite aggregate or derived metrics before deterministic ranking; retain the deliberate no-loss factor sentinel. Use a set for survivor membership without changing order or ranking identity. The ordinary generated research stage decision evidence retains exact identity d4d1b8a838ffdcb293346c18d8291b8993c089f927a84ade92a185fcc3ba6688.

**Decode native experiment sample coordinates without overflow.** Validate finite native sample coordinates before deterministic clamping. Preserve ordinary linear and logarithmic interpolation while using bounded endpoint weighting for extreme finite float ranges, separate logarithmic endpoint differences for overflowing ratios, and exact integer ratios for otherwise unrepresentable integer grids. Reject domains with no representable floating sample. Preserve ordinary generated design identity. The ordinary generated experiment sampling evidence retains exact identity 9d9772cc3203764cbd051effa49aef1d15fcd272ec322f1f89a94d64e9f08390.

**Preserve prior tape depth study evidence during resume qualification.** Reject occupied local study destinations before a fresh plan or run. On resume, verify every existing candidate report and its exact configuration before publishing a new status. Keep only compact status and file-digest receipts, then recheck the original file identity at reuse. Reject competing evidence without replacing it and preserve ordinary plan and completed-resume behavior. The ordinary generated screening study plan evidence retains exact identity 85bff80591f9b88208c2ebc1a6c6ece21eaf0b00ce37b86fedb402a7a44818df.

**Admit exact native price discovery dataset and calendar evidence.** Verify every native array dtype and shape before numeric comparison or fingerprinting, including boolean label masks, finite feature values, exact UTC clocks, ordered daily/monthly identities, development-only month bounds and native population counts. Require exact native bundle identities and explicit false authority flags. Reject rehashed inconsistent inputs and retain ordinary generated dataset and bundle digests. The ordinary generated source-bound symbol and bundle evidence retains exact identity 01a041a4e0653cadee9e1119327e232ba69264a342aa9427f4da1fe86e953a13.

**Admit complete native price discovery day inputs before feature work.** Require a canonical native UTC-day identifier and all six registered native flow stream populations before calculating any feature matrix. Validate the exact full-day shapes and uint32 or float64 field dtypes, rejecting masked or coercive arrays. Share registered field dtypes with the corpus loader and preserve ordinary generated feature and label bytes. The ordinary generated causal day features and targets evidence retains exact identity b3e2b71fb06c3163eb462498788d25ae1d6fd6c3bc4f92f233e005cf58cb3a5c.

**Read exact ordered price discovery corpus columns without coercion.** Require the entire returned corpus column set, native row shapes and exact symbol order, complete UTC-day clocks and registered field dtypes. Preserve nullable OHLC values as NaN while rejecting missing required counts, clocks or volumes. Reuse ordered native slices rather than repeatedly allocating a boolean-selection copy, preserving ordinary generated source values. The ordinary generated full-day corpus columns evidence retains exact identity ec10c3ba3b0e19cfcb79af3586dcbb29acbbe008f91e7c6f31b284ff77357fd1.

**Stream canonical flow and price discovery array identities in bounded chunks.** Consolidate the frozen little-endian dtype-and-size header and canonical NaN normalization across flow and dataset identities. Reuse the existing bounded little-endian payload traversal with its alternate named-shape header unchanged. Verify C-order, endian, scalar, empty, signed-zero and NaN bit identities; the shared boundary documentation inventory now covers 30 public and private functions. Generated canonical flow and dataset array stream evidence retains exact digest 004fcd070b56dde058b05c708c2a86a09404dcbbfe9b8aed631b52b43b8cd6f1. Three software-only samples per implementation on 4,000,000 generated rows: dataset median 18.961 to 11.505 ms, traced peak 20,000,748 to 1,312,541 bytes; flow median 12.583 to 10.725 ms, traced peak 20,000,732 to 1,312,432 bytes.

**Bound development panel assembly and release consumed feature fragments.** Admit exact native month and period identities and the complete ordered 66-month development calendar before source reads; do not consume holdout partitions. Enforce the registered feature memory budget during accumulation, release daily fragments after each symbol is assembled and validate each completed symbol once through the final bundle. Preserve ordinary generated panel identities. Generated synthetic development-only dataset panel evidence retains exact digest 66fd817ff01a82f9b7f8bb4152860b07258565b7c75ca792c9ed2efdee7bbee9. Three software-only samples per implementation on 19,800 generated rows: bundle median 110.958 to 196.357 ms, traced peak 59,825,496 to 38,534,544 bytes.

**Require exact frozen price discovery implementation evidence and cached layer names.** Admit native digest and UTC freeze fields, strict JSON and the exact canonical serialized identity instead of permissive numeric equality. Reuse immutable registered feature-name tuples after native layer admission; maintain the original static implementation, all names and nested layer widths byte-for-byte. Generated frozen feature layer names and implementation evidence retains exact digest 87cbb0fe1c83688498e91a0cdbd8ac7ad746b5e77196aef5cff17a8b6bd10bf8. Three software-only samples per implementation on 4,000 generated rows: layer_names median 1128.663 to 3.373 ms, traced peak 91,942 to 159 bytes.

**Admit exact native price discovery fold and chronological role indexes.** Share the canonical month parser between dataset and model contracts. Admit native fold fields, frozen horizon, complete source record type and immutable ordered role arrays. Validate both primary and stress separation from tuning; reject coercive or overlapping inputs before expensive dataset scans. Preserve exact ordinary chronological role indexes. The ordinary generated chronological role populations evidence retains exact identity 1f879e2e09a6a51fd0be8decc9dff8921e807d0e53a786dd9110c2111878da39.

**Require native price discovery prediction metadata and exact calibration evidence.** Admit exact native count, metric, backend, digest and authority fields before prediction fingerprints. Verify immutable native vectors, UTC alignment, prevalence consistency and the retained calibration improvement or genuine identity calibration. Admit complete ordered prediction-run populations with unique registered layers before block traversal. Preserve ordinary generated prediction identities. The ordinary generated prediction runs and blocks evidence retains exact identity b6f25782117415d1b46104eef43d65f688e7c9166802e1cb86688f891dff8226.

**Share frozen price discovery model parameters and admit fit controls before backend work.** Use one registered native parameter identity and seed across implementation generation and CPU/accelerator fitting. Admit exact feature layers, heads, backend evidence and model parameters before role hashing or native model work; preflight full run controls before bundle validation or backend resolution. Reuse the admitted training target and positive mask rather than gathering the same population twice. Preserve ordinary generated CPU model and prediction identities. The ordinary generated CPU model and prediction blocks evidence retains exact identity 9dd0bc20324bfcc9fe314e0dd81f527e0ed6dc772bc359fc889d554d68b42f12.

**Reuse admitted price discovery loss populations for pooled and fold reports.** Reuse admitted binary and continuous primary loss vectors across pooled metrics and exact chronological fold slices without changing baseline or stress populations. Generated pooled and fold report evidence retains exact digest 1ea0667893346d1b918d4a2ba2d47caf3f47563fa8bcc9000805356aab551b4e. Three software-only samples per implementation on 8,640 generated rows: report median 451.357 to 377.154 ms, traced peak 1,209,994 to 1,210,270 bytes.

**Share binary UTC-day confusion populations in one traversal.** Derive exact binary confusion counts from one intersection and native population counts. Reuse chronological day segments across balanced accuracy and Matthews reports while preserving separate undefined populations. Generated binary UTC-day metric evidence retains exact digest 7464f4f68e1fab10cf3393900ee71ad41d24d675b2ec3abfdc718ea818a40c5f. Three software-only samples per implementation on 500,000 generated rows: day_pair median 73.915 to 33.698 ms, traced peak 6,506,431 to 6,502,527 bytes.

**Compute tied average precision using exact sequential group accumulation.** Use stable descending tie groups, local reductions and sequential precision accumulation to preserve the original ordered floating-point arithmetic and exact ordinary average precision. Generated exact tied average precision evidence retains exact digest b154acd3fe11a54c6949d7570219e137704eaeb4fde63d550904cca399a14353. Three software-only samples per implementation on 100,000 generated rows: unique median 900.688 to 13.857 ms, traced peak 2,400,909 to 8,001,991 bytes; tied median 236.957 to 6.262 ms, traced peak 3,202,202 to 3,301,947 bytes.

**Admit exact native price discovery corpus and evaluation controls.** Require exact native certificate counts, frozen date and digest identities, and registered evaluation controls before prediction hashing. Reject malformed canonical metadata without reading any original source data. The generated evaluation and corpus admission evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

**Recompute price discovery report consistency and frozen gate identities.** Validate native report metadata, ordered model, layer, component and comparison populations, cross-bound counts, retained calibration evidence, adjusted probabilities and the frozen gate decision. This verifies internal consistency, not independent reconstruction of raw prediction populations. The complete generated evaluation report and gate evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

**Admit native resampling populations and reject nonfinite derived statistics.** Share native nonnegative integer and finite float64 population admission. Verify paired loss, block sums, permutation and bootstrap arithmetic before accepting derived statistics. Preserve ordinary random draws and exact output identities. The generated paired loss, bootstrap and report evidence retains exact identity bd1c7ab29b95a54c43e26f2945c8eb43529385f17cce12415f12657652b4a98f.

**Admit exact native depth stress panel examples and state selections.** Admit exact native source digest, clock, descriptor and example arrays before narrowing, require UTC day and month alignment, and reject coercive states and row indexes. Reuse the full matrix population without unnecessary advanced indexing while retaining exact selected order. The generated depth panel and examples evidence retains exact identity 8240e020ac0946899ba3767763b37d4589f2c47f26165cfaad90a81995dfc993.

**Share bounded depth stress array streams and canonical metadata.** Reuse canonical JSON serialization and bounded named-shape array payload traversal. Preserve retained registered array headers, storage bytes and ordinary generated panel and example identities. Generated named-shape depth stream evidence retains exact digest c8862f8004e3a90bbd2ea12c469763053d4ad5b3c4d869a97fff8fc88320e7bb. Three software-only samples per implementation on 300,000 generated rows: named_stream median 4.222 to 3.229 ms, traced peak 3,602,801 to 1,050,164 bytes.

**Bind paired price discovery feature layers to exact primary and stress fold populations.** Verify exact primary and stress anchor and target populations by chronological fold before report metrics or resampling. Retain separately admitted prediction arrays and ordinary reports. The complete generated paired evaluation reports evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

**Bind persisted price discovery evaluation to its ordered prediction run identity.** Share registered prediction-run fingerprint serialization with report validation. Cross-bind retained ordered prediction block identities, source, backend, implementation and authority declarations to the run fingerprint. This verifies report consistency, not raw prediction contents. The complete generated model run and evaluation reports evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

**Admit exact depth descriptor sources and reject nonfinite aggregate bands.** Require exact finite native real numerical vectors and reject coercive or lossy scalar populations before descriptor orientation. Admit aggregate cumulative depth and notional arithmetic before ratios and logarithms, preserving ordinary generated values. The generated descriptor orientation, CPU model and gate evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

**Admit native depth threshold matrices while preserving explicit nonfinite state policy.** Share exact native descriptor matrix admission for threshold fitting and state assignment. Reject masked, coercive and inexact values before narrowing; preserve deliberate fail-closed classification of nonfinite rows and reject unregistered thresholds. The generated threshold fit and state encoder, CPU model and gate evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

**Admit native rolling depth evaluation and model controls before source work.** Share native backend, iteration and seed admission between rolling evaluation and direct model training. Require exact contiguous native eligible months and registered panel/example records before computing source evidence. Reuse admitted panel clocks and digest within evaluation. The generated rolling monthly CPU evaluation evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

**Require exact ordered depth stress comparison family and native gate controls.** Admit exact thresholds, native symbol identities and complete ordered horizon, baseline and metric populations. Reject duplicate, cross-symbol, coercive or nonfinite comparison evidence before FDR adjustment. The generated exact ordered full comparison family evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

**Recompute retained depth stress comparison arithmetic and population consistency.** Require native row/block counts, resampling controls and exact paired mean, difference, relative improvement and permutation p-value grid. Cross-bind horizon populations and challenger metrics across baselines. This is summary consistency, not raw historical reconstruction. The generated paired statistical gate arithmetic evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

**Reuse admitted multiclass depth loss populations for metrics and comparisons.** Compute paired loss vectors and pooled metrics from one admitted observed and predicted population; reuse the exact losses in rolling report comparisons. Preserve original calibration and score arithmetic and complete generated CPU report evidence. Generated generated multiclass model, metrics and paired losses evidence retains exact digest 216826fff8030f8fa6823ef87316ee5b2a35531f3c8b2a4eafb413c2f549f025. Three software-only samples per implementation on 200,000 generated rows: pooled_metrics_and_losses median 46.483 to 23.361 ms, traced peak 16,067,948 to 16,067,184 bytes.

**Bind depth stress causal example indexes to exact retained source clocks.** Share chronological segment identity calculation. Independently check each retained causal pre/post and lag index, snapshot age and month/gap-bound segment before training. Reuse one local panel fingerprint in example construction. Preserve ordinary generated example and report evidence. The generated source-bound causal clocks and CPU report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

**Verify retained depth stress features against bounded causal source reconstruction.** Share the original causal descriptor and clock feature arithmetic between building and evaluation. Verify retained feature storage bits in bounded chunks and reject nonfinite derived float32 values before fingerprinting. Validate retained rows without claiming complete historical corpus reconstruction. The generated causal features and CPU report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

**Use exact binary-search spans for chronological depth stress monthly folds.** Use ordered source and eligible month bounds to generate exactly the retained training, tuning and test row indexes without repeatedly scanning complete panel masks. Preserve ordinary CPU model, report and comparison evidence. Generated generated chronological month row index and CPU report evidence retains exact digest dd24a8282e99b7a3533a77d5ce6584313dbb36771c730ab9aff96e0b5babe32e. Three software-only samples per implementation on 1,200,000 generated rows: ordered_spans median 20.329 to 3.835 ms, traced peak 31,202,264 to 20,161,928 bytes.

**Stream exact depth stress threshold fit evidence and admit finite derived quantiles.** Reuse bounded little-endian payload writing for the original shape-prefixed threshold fingerprint and admit finite quantiles before digesting. Preserve exact training-only generated threshold and model identities. The generated threshold fitting and CPU report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

**Admit exact native multiclass probabilities and finite transition totals.** Check matrix shape before exact float64 admission, reject lossy extended precision and nonfinite aggregate transition sums before normalization. Preserve original ordinary native probability and generated CPU report identities. The generated native probabilities and CPU report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

**Count common depth stress transition populations with exact native histogram arithmetic.** Avoid complete row indexes when all states are selected. Count default integer-smoothed transitions in one native histogram when integer arithmetic is exact within float64, retaining ordered unit additions for fractional or very large smoothing. Preserve ordinary generated score and report identities. Generated generated native transition counts and CPU report evidence retains exact digest 6a29e1bc2a1af71702c253a5e5fd756ad73c914990af371b9c49fd98ed16556c. Three software-only samples per implementation on 1,000,000 generated rows: marginal median 4.903 to 2.599 ms, traced peak 9,071,272 to 8,000,560 bytes; conditional median 12.538 to 1.567 ms, traced peak 10,137,008 to 9,000,584 bytes.

**Reuse ordered depth stress fit indexes and sort unordered selections once.** Admit native row indexes and retain the original chronological order without another sort or allocation when the population is already strictly increasing. Sort unordered populations once and reject adjacent duplicates. Preserve generated threshold, transition and CPU model identities. Generated generated native row indexes and CPU report evidence retains exact digest 719fb838cb7570a95880b8d3be49af64a2082f8b23707f85862ab98e5d9bc604. Three software-only samples per implementation on 1,000,000 generated rows: ordered median 112.517 to 1.568 ms, traced peak 17,000,744 to 1,001,062 bytes; shuffled median 113.180 to 57.560 ms, traced peak 17,000,728 to 9,001,117 bytes.

**Assemble one chronological depth stress fit feature population per fold.** Assemble the exact adjacent training and tuning month rows in one feature matrix instead of two separately admitted matrices and a third concatenated copy. Retain disjoint local role indexes, release consumed fit and test feature arrays and preserve complete generated CPU model and report identities. The generated chronological fit populations and CPU model report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

**Bind depth stress evaluation to complete source-selected causal example populations.** Share the exact frozen anchor, pre/post and causal reference selection between the builder and verifier. Recompute the complete eligible example population from the already supplied panel, not a separate historical corpus, and reject omitted or extra rows even when retained row digests are internally consistent. Preserve complete ordinary generated model and report evidence. The generated complete causal population and CPU report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

**Bound price discovery evaluation to one component loss population at a time.** Compare each exact symbol/horizon component immediately after its four registered layer and head reports while preserving original report and family order, deterministic seeds and progress identities. Retain only comparison loss/day arrays and release completed components before the next. Generated complete bounded component report evidence retains exact digest 6d9a54226fcb91f6538006b02009892b1b3389b9c8c9cd917a75da808f627d83. Three software-only samples per implementation on 221,184 generated rows: component_report median 588.735 to 478.257 ms, traced peak 8,918,371 to 1,642,579 bytes.

**Recompute native binary layer loss arithmetic and retained fold consistency.** Admit native binary diagnostics and undefined-class identities, exact prevalence majority, baseline and stress skill arithmetic, fold-loss relative improvement and positive fold counts. Compare aggregate loss against retained weighted fold means with explicit floating reduction tolerance. This verifies retained summaries, not underlying prediction vectors. The generated binary layer report and paired gate evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

**Validate continuous price discovery control and fold metric summaries.** Require finite native continuous error, rank and mean diagnostics, exact zero-return and training-mean control skill, explicit undefined values for zero baselines and weighted fold loss consistency. Preserve ordinary generated report and gate identities. The generated continuous layer report and paired gate evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

**Bind price discovery day bootstrap and permutation evidence to registered controls.** Verify exact native day counts, metric ranges, defined/undefined bootstrap populations, original seed and draw identities and the discrete conservative paired permutation p-value grid. Preserve ordinary full generated report identities. The generated resampling report and paired gate evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

**Expand frozen fold baselines without separate full row allocations.** Use one native repeated baseline population from exact registered fitted fold values and their primary or stress counts. Avoid full temporary fold arrays and preserve exact ordinary paired score and report identities. Generated fold baseline expansion and complete report evidence retains exact digest 0e89b2dfedba86afb31ca6249c1085345b5fef4aa30a3c8e7f6c4eeb3e293097. Three software-only samples per implementation on 600,000 generated rows: baseline median 4.568 to 6.509 ms, traced peak 9,600,928 to 9,600,433 bytes.

**Bound day bootstrap sampled entries while preserving sequential random draws.** Bound the nominal sampled-index and gathered-value batch size rather than only the number of draw rows, retaining at least one draw and the original sequential native generator stream. Verify exact generated quantiles, counts and complete report identity. Generated bounded day bootstrap and complete report evidence retains exact digest 10f19c18a4b67565dc0e9a381aa0abb49e6d8849a9fde17e3d1b7d73d37836bf. Three software-only samples per implementation on 5,003 generated rows: bootstrap median 25.335 to 18.249 ms, traced peak 80,372,184 to 16,807,720 bytes.

**Share stable score groups across binary ROC and average precision.** Reuse a single stable ascending score order and tie groups for ROC and average precision. Preserve the original one-based rank calculation, original-row-order rank reduction, descending tied precision terms and sequential cumulative arithmetic. Retain separate undefined class populations. Generated shared ranked binary metrics and complete report evidence retains exact digest 972e20a322184aca817cdc47246a4be07285e2a2bb657502bcc72a4d355608f2. Three software-only samples per implementation on 200,000 generated rows: unique median 64.704 to 43.797 ms, traced peak 19,402,855 to 16,202,631 bytes; tied median 40.487 to 29.675 ms, traced peak 10,205,371 to 8,405,148 bytes.

**Share bounded raw price prediction array identities without changing stored bytes.** Reuse the registered little-endian dtype-and-size header and bounded payload writer for raw prediction identities. Keep canonical NaN normalization for its existing dataset and flow callers, while preserving raw prediction NaN bit patterns in the private stream. Verify exact generated CPU model, prediction and report identities. Generated prediction array stream and CPU artifacts evidence retains exact digest d0f5c7e3c32491371cd337f1f9d8048ca50a75732b918d482640a5b084de7834. Three software-only samples per implementation on 2,000,000 generated rows: prediction_stream median 12.411 to 10.789 ms, traced peak 16,000,848 to 2,098,464 bytes.

**Protect Round 72 original input paths from failed progress publication.** Resolve all input and output roles, including the warehouse companion WAL, and reject aliases by existing filesystem identity as well as normalized name. Recheck distinct paths before writing failure progress. Verify synthetic original and hard-linked input bytes remain unchanged. The generated distinct path and retained runner artifacts evidence retains exact identity 076361aba729a702a586331f2b4fdc5476aafcd96b3739cd3227fe4c30b05301.

**Admit strict bounded Round 72 corpus completion evidence before warehouse access.** Read a bounded local corpus report, use strict duplicate/nonfinite-rejecting JSON and shared canonical SHA-256, validate exact native counts and source identities, and reuse the complete frozen certificate validator before opening the warehouse. The generated strict native corpus admission evidence retains exact identity 5362c08c0a5f3a1c6d222e6daf53e17834c93fd33c332efe7a70bd9a2e5b46b1.

**Admit native Round 72 runner controls and preserve occupied evidence destinations.** Normalize only registered native backend and memory controls, bound native thread and heartbeat values, and refuse occupied final report or metrics names before source loading. Retain prior progress when final evidence already exists. Exercise a fully stubbed local flow without any warehouse or backend execution. The generated native runtime controls and retained artifacts evidence retains exact identity 742e073ae092c225cf857abdc7d57d3c1ab5fb9d3ce712730a8b9815d44160be.

**Support atomic no-clobber publication in shared JSON and byte storage.** Add an explicit native replacement policy while preserving the existing replacement default. Use a same-directory hard link to publish a completed file only to an unused name; fail closed when unsupported or occupied and retain precise cleanup diagnostics when publication has already succeeded. Verify exact ordinary bytes and competing synthetic evidence. The generated ordinary atomic storage and runner artifacts evidence retains exact identity 64532dbedf629aa27474a19fce37b30b536c5e76b1f00c32a7c627c95f40c807.

**Publish Round 72 metrics and final report without replacing retained evidence.** Reuse the shared exact byte writer for ordered UTF-8 metrics CSV and strict JSON no-clobber publication. Publish metrics first and the complete evaluation report as the final evidence marker; never remove retained or competing files on partial publication. Verify exact generated local bytes. The generated exact local metrics and report output evidence retains exact identity b93b747381f73302870d122ef8ba0ed2ae58288b7137472aa6a25c7d9d4c04d9.

**Validate Round 72 progress payload before atomic publication and sequence advancement.** Require native nonempty event names and strict canonical JSON diagnostics before any write. Advance the local sequence only when the atomic document is published; retain the previous valid receipt on invalid details or failed writes. Preserve ordinary progress file and stderr bytes. The generated ordinary progress and final report artifacts evidence retains exact identity be87f14925bb3a0d20e76ca96429713b04550b9df68a291e968c66f602b39cec.

**Fill one exact allocated price discovery fold baseline vector.** Replace per-element repeats with contiguous native scalar slice fills on one allocated baseline vector. Compare generated allocation-only timing separately from the exact byte digest and retain complete ordinary report identity. Generated single allocated fold baseline and complete report evidence retains exact digest 72209bae44737605b5d4bf7144c0cd3d2456f5c29bb4644bc4b1cae1d43b5c1b. Three software-only samples per implementation on 600,000 generated rows: allocation_only median 2.246 to 0.559 ms, traced peak 4,800,944 to 4,800,784 bytes.

**Protect Round 72 corpus ingestion file and warehouse companion identities.** Admit all source, warehouse, cache, final and progress paths with normalized and existing file identities. On terminal failures publish only independently safe evidence names, preserving the warehouse, hard-linked original inputs, companion WAL and cache directory. The generated fully stubbed ingestion and static contract evidence retains exact identity 93d5e9e9672f68927d2b42ce042533665ac2e0bb8906ff80ffff121831cdcce1.

**Preserve occupied Round 72 ingestion evidence and primary terminal failures.** Refuse occupied final output before source access, publish completed and terminal reports with strict atomic no-clobber semantics, and retain previous completion progress. Preserve the originating failure or interruption even when secondary receipt publication fails. The generated fully stubbed ingestion and static contract evidence retains exact identity eff7d4287773ca648ca9074894e41163b7b2a8f78a310af3c41f6aff6643a278.

**Admit exact native Round 72 ingestion backend resource and retry controls.** Validate native memory, thread, retry, heartbeat, timeout and uncompressed-size controls before source loading; reuse normalized values throughout. Exercise retry and final publication only with fully stubbed local source operations. The generated fully stubbed ingestion and static contract evidence retains exact identity 18b2e7de4526ab673ef2b7a025e24c6f25e015db6696ed14d8bf7db48b4a6ec3.

**Centralize frozen Round 72 certificate admission and correct the actual selected endpoint.** Move the shared source certificate validator to the corpus contract and retain the evaluation compatibility alias. Correct the final selected day from June 1 to June 22 using the original static inventory; update synthetic fixtures and compare unchanged numerical report populations separately from the intentional certificate metadata correction. Corrected the selected ending day from 2026-06-01 to 2026-06-22 against the static original inventory. The complete generated report excluding only the intentionally corrected certificate and its two enclosing fingerprints retains exact identity 8b7b3615b9664780c0fa6f02e40a1ca43052a063e0d52912d508ed55aad24ec5. No original economic population was read.

**Bind Round 72 ingestion certification to exact native source and aggregate totals.** Use the shared complete frozen certificate validator before checkpoint or final publication. Cross-bind native certified days, sources, bytes and rows to the selected contract and accumulated ingestion counts. Exercise generated full-count stubs only, without opening a corpus or contacting a venue. The generated fully stubbed ingestion and static contract evidence retains exact identity b5b97cdc77e9ff1f3c50ec83038d8fba0191be50bcf5177ed501bac90f34a5ce.

**Admit exact completed and reused Round 72 source-day result identities.** Require registered native source-day result type, lowercase exact selected-day digest, period, completion or reuse status, stream counts, one-second row count, expected bytes and flow identity before aggregation. Preserve ordinary fully stubbed report evidence. The generated fully stubbed ingestion and static contract evidence retains exact identity 6563287dd53f27f94cea21f124de8a51de551ce2360d9bc0dab74acbd8ecc153.

**Admit native heartbeat controls and retain bounded teardown diagnostics.** Reject coercive intervals and non-string diagnostics before thread creation, respect the platform timeout bound, and preserve primary body exceptions while reporting secondary heartbeat or bounded teardown failures. Test synthetic stalled and failing callbacks without retaining any helper. The generated fully stubbed ingestion and static contract evidence retains exact identity 75c7ec272943a60c22ebfc8a69fd7e91010c3893108b1fa70aa6c92dea2a0cf4.

**Provide one strict atomic local progress writer with ordered sequence admission.** Add a shared stdlib-only serialized progress writer with native schema, round, clock and event contracts. Validate UTC and monotonic elapsed fields and canonical JSON before publication; advance the sequence only after the write and preserve published evidence even if the line sink later fails. The generated fully stubbed ingestion and static contract evidence retains exact identity c21ef001ef026b3edbcdf38c339403e0062c7033a821e27268c36046c96f6852.

**Reuse shared atomic progress publication in the Round 72 screen runner.** Delegate the existing standalone screen progress class to the shared atomic writer, retaining its schema, constructor, clock and output hooks and exact ordinary progress bytes. The generated ordinary screen progress and report artifacts evidence retains exact identity 388b4e8d91b4e45c07dfce88f9720078738008f57a4e3744ad30beb7f4bee65c.

**Reuse shared strict atomic progress and canonical hashes in Round 72 ingestion.** Delegate ingestion progress publication to the common native strict writer and use canonical source JSON hashing. Retain existing schema, local clock and sink hooks; reject malformed diagnostics before replacing the preceding valid progress receipt. The generated fully stubbed ingestion and static contract evidence retains exact identity fa916b367e78baa20bcc3635478753425c56bb115ffe6ea1a964c52578149340.

**Admit native source progress populations and preserve first and completed events.** Validate source-day and phase identities, native bounded counts and throttle interval. Always emit the first and completed events, skip intermediate events only within the admitted interval and advance throttle state only after successful publication. The generated fully stubbed ingestion and static contract evidence retains exact identity d897fc7982d631245a7d3dc97f7246e5bf590aac1ec4f0ed0a66c9254014ad99.

**Decode each frozen Round 72 contract once with bounded strict canonical JSON.** Read each static design or inventory into one bounded byte snapshot, reject duplicate or nonfinite JSON, and bind inventory file identity to those exact parsed bytes. Reuse canonical SHA-256 serialization and preserve the original static contract identity. The generated fully stubbed ingestion and static contract evidence retains exact identity a170977c798f3de420ee98c5f5a11c0e903e58ea52f921bfdcd79b012309d25f.

**Admit native frozen archive metadata sizes and lowercase source digests.** Require exact native text fields and positive integer archive/checksum object sizes before constructing official archive contracts. Reject coercive or oversized sidecars and noncanonical digests while retaining native provider ETag and UTC normalization behavior. The generated fully stubbed ingestion and static contract evidence retains exact identity e00aa40ab7b236521940381b49ccd2f0e4996b0d93ed3f65e8e1a117b9c5e57e.

**Admit native frozen Round 72 calendar and source selection population fields.** Require native round, registered market/symbol lists, original calendar bounds, ASCII selection seed, lowercase selected-day digest, native compressed bytes and exact complete source counts before returning the frozen contract. Reject rehashed coercive static metadata. The generated fully stubbed ingestion and static contract evidence retains exact identity 32a5a72835ff2292bad92fc890e7e119da372bf634ccc9fd9203653b62f820c6.

**Bind Round 72 source admission to original frozen design and inventory identities.** Require the exact original static design and inventory canonical identities after full native structural validation. Bind the shared corpus certificate to the same registered inventory. Reject structurally valid but rehashed alternate metadata without opening historical market data. The generated fully stubbed ingestion and static contract evidence retains exact identity 400199ff9caa3ec40ab3f2c4e689089aac687488eb58822ad82e1b061cede749.

**Admit native generic flow contracts and bounded corpus store controls.** Validate native hashes, sorted unique native symbols, exact chronological day and archive populations, compressed totals and native store resource controls without changing generic BTC-only support. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

**Admit complete corpus day and native ingestion controls before request or mutation.** Reject read-only mutation, nonnative bounds and invalid day identities before source operations; retain caller-owned falsey request sessions, native verified records and exact UTC clocks. All request paths are stubbed. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

**Bind retained corpus certificates to complete source manifest and aggregate identities.** Share the source admission boundary between both certificates, recompute the original ordered combined flow fingerprint, reconcile native source audit totals and verify manifest clocks. Generated local transactions test invalid evidence. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

**Share exact physical flow invariants and grouped source totals across corpus certificates.** Share finite and nonnegative flow, trade counts, OHLC and age constraints; compare partition counts with source audit metadata and use one grouped fact scan rather than two day fact scans. DuckDB 2.0 numeric isfinite semantics are documented by the upstream reference. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

**Reconstruct exact retained stream fingerprints in bounded corpus partitions.** Reconstruct original source audit and physical array digest in one native symbol partition at a time. Require exact fingerprint replay before retained-day reuse and support explicit full corpus fingerprint verification without changing the ordinary certificate schema or opening real economic populations. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

**Require exact retained fact verification before Round 72 completion publication.** The standalone corpus completion runner now explicitly requires the bounded full source-bound physical fingerprint audit before checkpointing and completion publication; the generated orchestration retains the same report and progress identity. No historical inputs were opened. The generated fully stubbed exact completion audit orchestration evidence retains exact identity 4d629efd810881cb3e5abdd5a9a0962d683ee9ecf11a45501a189907b6b59616.

**Admit native source flow clocks arrays audit totals and parser limits.** Require native integer, unsigned-count and floating array dtypes, exact UTC grid, native resource controls, zero untraded flow and reconciled audit counts, source identities and clock bounds. No source archives or market records were read; all tests generate local CSV rows. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

**Vectorize causal flow price carry and validate the complete retained population.** Replace the per-second Python carry loop with a bounded native prefix maximum over observed trade indexes; share exact causal price and age validation, including leading missing positions. NumPy 2.2 ufunc.accumulate is the primary reference. The complete generated 86,400-second flow fingerprint retains exact identity 5ab7f229300f387bdc019487e3c64a00605a556d87b3a88bc35fb835306f3fb8. Three software-only timing samples per implementation: median 99.653 to 18.458 ms; separate traced peak 10,824,081 to 12,985,205 bytes.

**Compute each newly validated causal flow fingerprint once.** Separate the structural and causal population validation from independent digest replay. Newly aggregated data is admitted before calculating its fingerprint once, while externally supplied records retain exact independent replay. The complete generated 86,400-second flow fingerprint retains exact identity 5ab7f229300f387bdc019487e3c64a00605a556d87b3a88bc35fb835306f3fb8. Three software-only timing samples per implementation: median 26.752 to 14.812 ms; separate traced peak 12,985,211 to 12,984,679 bytes.

**Replay exact source fingerprints from already loaded development model inputs.** Share complete retained day source metadata admission and source audit replay. The development reader verifies exactly the native slices it will use, without another fact-table read or a terminal holdout read. Generated local corruption checks verify fail-closed behavior. The generated retained development input arrays and corpus certificates evidence retains exact identity 15ef50477ad48d81f1d1fbd110f3c4e4375707ca01234bc38523e05f81c4c994.

**Reuse exact admitted per-second flow count and notional scalars.** Hoist the fixed uint32 bound and reuse each per-row integer count and squared notional rather than repeated scalar extraction or dtype lookup. Keep sequential arithmetic and complete generated flow identity. The complete generated 86,400-second flow fingerprint retains exact identity 27e8c470d8a51e238ca742c2a6421ca7d068282e57d839eea530c78e3f0a4b7e. Three software-only timing samples per implementation: median 532.743 to 444.822 ms; separate traced peak 11,979,812 to 11,979,812 bytes.

**Read and bind one bounded strict BTC history inventory snapshot.** Use shared strict finite JSON and canonical hashing with exact native lowercase inventory identity; bind the parsed payload and file fingerprint to the same bounded read. Compare generated inventory and original static metadata only. The generated BTC inventory and exact original static source metadata evidence retains exact identity 3ba7992a43a3d59d9ac7c65d6657f9cb3196754639c0b60c9bf8055952d3554a.

**Admit native complete BTC history selection policy and source-day population.** Require exact native frozen schema, range, storage and non-authoritative boundaries; recompute target-blind complete-day selection fingerprints, ordered archive identities and native byte totals. Bound the interval before materializing dates. The generated BTC inventory and exact original static source metadata evidence retains exact identity 3ba7992a43a3d59d9ac7c65d6657f9cb3196754639c0b60c9bf8055952d3554a.

**Admit native provider listing metadata and select BTC history days in one traversal.** Reject nonnative provider records and bytes before inventory construction; normalize native metadata once and select chronological days with a single traversal and explicit duplicate detection. The generated BTC inventory and exact original static source metadata evidence retains exact identity 3ba7992a43a3d59d9ac7c65d6657f9cb3196754639c0b60c9bf8055952d3554a.

**Protect BTC history source paths and publish synchronized status bytes atomically.** Protect inventory, database, cache, status destinations and warehouse WAL/writer lock identities including hardlinks and cache descendants. Bind the canonical original inventory identity and reuse shared synchronized atomic bytes while preserving ordinary status formatting. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

**Admit native BTC history status timestamps counts and latest receipt arithmetic.** Reject coercive or inconsistent status and latest batch populations, exact native dates and timestamps, inventory and flow fingerprints, and compressed-byte arithmetic. Reject retained archives without scanning the remaining cache after the first retained file. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

**Derive resumable BTC history status from one verified retained subset.** Unify completed periods, aggregate status and latest receipts with exact retained manifest and grouped physical certification. Require exact fingerprint verification before status inspection or final publication; initial run selection uses the bounded structural admission. No original warehouse was opened. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

**Admit BTC history runtime and day receipts with native bounded source progress.** Admit native batch and runtime controls before source work, retain first and completed progress events and retry behavior, verify the completed day result and reuse indexed chronology instead of repeated linear scans. Source operations are fully stubbed. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

**Protect the original BTC history inventory and atomically publish only new destinations.** Validate date range and native request timeout before listing. Refuse the canonical frozen inventory destination, symlinks and occupied paths; publish strict finite JSON only to unused names with atomic no-clobber semantics. Generated provider stubs test normal and competing destinations. The generated new inventory publication bytes and listing progress evidence retains exact identity 37e234585007700d160103b1bd5b0d6b9d7d49252c5c642ce12f1a86b2a7d120.

**Keep exact BTC history certification observable with the shared bounded heartbeat.** Reuse the shared bounded synchronous progress heartbeat during potentially long exact source and fact certification without altering completed status evidence or ordinary fast-path events. Test only synthetic status and owned context stubs. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

**Centralize native warehouse resource and read-mode controls.** Reject coercive or out-of-range memory, thread and read-mode controls before opening storage. Share this native boundary with the spot/perpetual corpus store instead of duplicating resource admission. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 1843b43131808def581a95ec6f8076c35d13445b3c63a45aa40cf53f22d5faab.

**Preserve owned warehouse connection lifecycle through failed setup and teardown.** Detach failed connection or schema admission and reset reconciliation state before reopening. Preserve primary diagnostics with explicit close-failure notes; generated connections verify lifecycle behavior. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity a49b8f8486942900016fd8fabbfe4ba92094bf245482e5111c50020b4ac6bd56.

**Admit native bounded archive transfer and preserve unowned cache evidence.** Validate native timeout, size, hash and callback controls before filesystem or source work. Reject invalid retained archive sizes or checksums without moving or deleting prior evidence, and do not claim cleanup ownership before successful verification. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 929c043d999b6218fb47dd5ccd237177d99e1ebb1c114d863b5db041a7c72dc7.

**Bind archive response declared lengths to exact streamed source populations.** Validate native HTTP Content-Length, observed body sizes and exact expected inventory bounds; reject invalid native chunks and reconcile every declared length before publication. All HTTP responses are generated local stubs. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 30a6eb3d495c4e0acc6d605003945179957c7d42da59ccb4b53557c0f2a00446.

**Publish verified archive bytes through owned atomic unused-name storage.** Reuse same-directory atomic no-clobber descriptors for streamed archives. Preserve unrelated partial files and competing destinations, and clean only the owned temporary evidence after interruption or failed verification. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 046e0b8c522c0a65117aeb1d63d0ea90ae3a4380002a4a8c0ec2ed7df043dc52.

**Share bounded checksummed sidecar admission and exact frozen response version.** Stream only the bounded checksum sidecar, reconcile declared and frozen byte identity, admit ASCII filename-bound digest and exact normalized ETag/Last-Modified metadata. Share the decoder across generic and spot/perpetual corpus paths. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 8d56753f9ee084e350d4684b281432cdde0a8101a860459c0412b57ce21d56c8.

**Admit native tick archive ingestion controls and metadata before source work.** Reject read-only mutation and coercive native resource, source, retention and object metadata controls. Preserve falsey caller-owned sessions and callbacks and exact frozen source values. Tests use local generated archives and checksum stubs. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 0d2232e90142978eaffa805bfbb750b9a6d31b3dbdfe23b867b234283d320aa6.

**Bind archive transfer bytes to the retained object-version headers.** Verify the exact registered archive ETag and Last-Modified headers on downloaded source objects, while verified retained cache identity remains source-hash and size bound. Both standalone corpus paths pass their original object metadata. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 931c51853c4aac533b4f8be2cc03a0eceb145afff7fc03ff054e31f697b14f98.

**Preserve native owned writer-lock and serialized stale-recovery identities.** Admit bounded strict native local writer receipts; preserve active, changed or unverified lock evidence. Serialize verified same-host stale recovery and release only an owned local name, keeping primary failures and cleanup diagnostics. Generated local lock states exercise all paths. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity af7f1909eddeb00f4602e2fac1572e3a992c990394c5fc3e8330ecd9e4f5347d.

**Share all requested and resolved DuckDB storage companion roles.** Protect database aliases, WAL, writer lock, stale-recovery guard and spill-directory descendants through one common path boundary. Apply it to both tick operator reports and direct storage checks. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 644247e1e8d7808dbf1040e78ffb4c51e76cb2f8458aaebf8e79d631bb6d45ac.

**Reject certified warehouse merge aliases and document the full merge contract.** Apply common storage identity protection bidirectionally before either warehouse is opened, including hardlinks and companion paths. Document the complete public transactional merge interface. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 59f7de08d51658ba6f5ae85a4a4b69344939145f42f743546c367c2dbd55777f.

**Protect all owned DuckDB companion roles before Round 72 screen output.** Use the common requested and resolved warehouse storage boundary across all screen path roles, including terminal failure progress. Preserve generated owned lock, recovery and spill evidence. The generated ordinary Round 72 screen report and progress evidence retains exact identity 6507164cd0f538cd4b4bf9fd94cdca0ec725d3d18abcef046c7c86a3170d30bc.

**Protect all Round 72 ingestion warehouse companions and cache descendants.** Use the shared warehouse path boundary; disallow overlapping archive cache descendants and preserve safe independent terminal destinations. Source operations and protected file evidence are fully generated. The generated fully stubbed Round 72 ingestion and static contract evidence retains exact identity 61a8a2d05a7e227d93ef5580b92b9bfc67133b3e444ea39b0a66921b22862414.

**Reuse the common owned warehouse storage boundary for BTC ingestion status.** Replace duplicated companion path construction with the shared requested and resolved WAL, lock, recovery and temporary directory boundary. Generated terminal status evidence remains exact. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

**Admit all native tick listing metadata before warehouse work.** Share complete native listing admission across inventory recording and reusable archive selection. Reject coercive sizes, invalid canonical URLs or dates, malformed timestamps, duplicate days and nonnative scope before retained warehouse work. Preserve exact ordinary listing identity. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 13f655a3ff68963c89722d248e3ff797bb5d205fe78d0bee915e03ab7a56ef12.

**Require exact immutable version metadata for read-only tick archive reuse.** Reuse only native exact persisted checksum and ZIP object-version fields, canonical lowercase source hashes and a unique current manifest. Remove implicit legacy metadata promotion and all writes from the reuse path. Preserve the retained database on read-only reuse or failed qualification. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity daffd71060aad7a6585a38f953bfb6ff54f054120c3572a9a4d1404ea0dfc729.

**Batch tick archive manifest admission and scope physical verification precisely.** Select current manifests for the exact requested native period population in one parameterized query; reject ambiguous current rows before physical verification. Perform grouped physical verification once for the exact admitted archive identities, not one query per archive or a whole-stream scan. Preserve listing order and ordinary evidence identity. Exact generated receipts for 21 of 30 retained archives have parity identity b09e518c76ace2278b2e750213b8127b3e05f8aff645ce193af9cf68e2ce0349. Three single-threaded CPU samples per implementation: median 90.712 to 15.286 ms.

**Require complete retained tick inventory and manifest source identities.** Admit retained provider, market, stream, canonical object version, official URL and bounded calendar identities before interpreting retained dates or querying physical facts. Return failed certificates rather than calendar exceptions on malformed persisted inventory. Reject noncanonical source digests and retained manifest versions without changing ordinary certified evidence. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity c53f055ec33f4dd0d7dcf826312447aee459b1aad75fd5b0c0f719f8c99d786a.

**Admit native bounded certificate selectors before retained source access.** Reject coercive symbol and product selection objects and oversized product lists before connecting. Preserve first-occurrence ordering and existing native string deduplication. Document the compatibility contract. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 5e0ae0463ac1700be79752532624b4ae89e02008be9e9435508d585146dbbcfa.

**Admit exact native physical archive scopes and row evidence.** Require explicit native archive identifiers with no whitespace or duplicates before grouped database work. Use one typed list parameter rather than variable-width SQL placeholders. Require complete nonnegative native counters and clocks, positive raw and derived rows and ordered clock bounds before accepting reuse. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 0fbc9890cfabd1494233790d168a20757df24af494846f2673473a2c4942675e.

## Required Evidence For Performance Claims

Any future optimization report that claims ROI, P&L, drawdown, win rate, or
profit factor must include:

- public or signed data source name,
- symbol list,
- market type,
- interval,
- exact UTC start and end,
- candle or fill row count,
- request/source scope,
- coverage ratio and gap count,
- fees, spread, latency, liquidity, and slippage assumptions,
- generated artifact path,
- committed CSV/table source for each graph,
- SHA-256/byte/row-count manifest entry for each committed graph/table artifact,
- command used to regenerate it.

If that evidence is missing, the report must say that no performance claim is
made.
