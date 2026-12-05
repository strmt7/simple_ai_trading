# Release status and implementation guide

This guide expands the [active plan](DEVELOPMENT_PLAN.md) and
[work graph](DEVELOPMENT_WORK_GRAPH.json) for implementation. The
[compact handoff](CONTINUATION.md) routes daily work. Develop as one worker
in this session on `main`. Publish source commits through the authenticated
GitHub connector. The user owns release approval.
[Repository instructions](../AGENTS.md) · [Publication contract](AI_COMMIT_IDENTITY.md)

## Verified checkpoint

| Area | Evidence | Remaining acceptance |
| --- | --- | --- |
| Local Linux | `0d01ea1a` passed 15,720 CPU cases with 80 skips, exactly eight original-input failures and zero errors across 1,030 paths. | Recover the four exact original source objects and the shared snapshot population. [CPU verification](review/2026-12-02/historical-input-restoration/missing-original-inputs.md#cpu-verification-after-exact-prequential-and-signal-decay-admission) |
| Hosted Linux | `913f0e5d` passed 15,614 tests with 99 skips, the same eight original-input failures and zero errors. All 19 changed executable lines had coverage. | Restore the exact historical inputs; do not remove the failed cases. [Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47532815855/job/145713564278) · [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47532815855/artifacts/15939876130) |
| Research data provenance | The original 370 paths restore into ignored local storage from a fixed Git tree. Partial restoration archives the missing files after verifying the existing inputs. | Preserve the immutable source tree and record the next exact original-input recovery. [Restoration](review/2026-12-02/historical-input-restoration/review.md#partial-restoration) |
| Native Windows | `0d01ea1a` passed the hosted native UI and recovery job and locked Python 3.14 wheel smoke. | Qualify the intended package versions on a physical desktop with assistive technology and multiple monitors. [Native settings verification](review/2026-12-02/runtime-architecture/review.md#reconcile-submitted-windows-settings-while-retaining-newer-edits) · [Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47535655799/job/145722343933) · [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47535655799/job/145722344153) |
| Static checks | Ruff, Vulture, Super Linter and CodeQL passed for `0d01ea1a`. On `5f971999`, all 2,257 tracked Python files compiled without errors; 636 application modules have 2,549 direct local edges and no unresolved imports or cycle. | Reconcile final scanner coverage, alert disposition and dependency availability. Continue named public interface documentation by subsystem. [Workflows](https://github.com/strmt7/simple_ai_trading/actions/runs?head_sha=0d01ea1a2f63d87b15f4f27fd613196f90bc8322) |
| Package identity | The bundle and installed smoke compare wheel and sdist application modules, the exact source manifest, the embedded project identity and static dependency metadata. The bundle verifier also checks the declared README file, description text and media type before ZIP assembly. | Exercise the fully assembled intended package on a supported clean Windows host. [Archive verification](review/2026-12-02/release-distribution-identity/source-parity.md#project-readme-parity-in-release-candidates) |
| Portable archive | The bundle accepts source-matched Python artifacts with both declared launcher entries. Identical inputs produced one ZIP digest across three Python versions. The smoke rejects ambiguous Windows paths before extraction. | Repeat with the final native executable and both complete Python distributions on the supported Windows host. [Bundle and launcher verification](review/2026-12-02/runtime-architecture/review.md#portable-candidate-archive-and-embedded-launcher-verification) |
| Installed Linux | A hash-locked base wheel installed offline from a path containing spaces and a percent sign. The Stop and position-inspection scope passed 71 tests on the installed Python 3.14 wheel. A separate shell rehearsal preserved the original profile when presented with a conflicting path. A failed upgrade, successful replacement and uninstall in an earlier rehearsal preserved synthetic operator state byte-for-byte. | Repeat with a supported clean host and the complete versioned native workflow. Include a missing dependency and recovered installation. [Installed Stop and position checks](review/2026-12-02/runtime-architecture/review.md#local-stop-ordering-and-position-inspection) · [Installed shell rehearsal](review/2026-12-02/runtime-architecture/review.md#plain-shell-profile-and-durable-controls) · [Replacement verification](review/2026-12-01/release-reassessment/review.md) |
| Python runtime | The base lock selects a published NumPy wheel on Python 3.14. The hosted and local installed scopes each passed 126 tests with 16 optional skips on `e7ec9d5`. Python 3.12 passed all 19 native HftBacktest normalization cases with the original NumPy pin. | Qualify accelerated features on their intended device profiles. [Runtime compatibility](review/2026-12-02/python-runtime-compatibility/review.md) · [Hosted wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/46929795546/job/143634855656) |
| SQLite runtime | Installed Linux and managed Windows accepted SQLite 3.53.1. An independent process latched Stop while a reader held its original snapshot. The same candidate gate rejected the previous Windows interpreter's SQLite 3.50.4. | Verify the actual runtime on each supported clean host and during replacement. [Installed SQLite evidence](review/2026-12-02/sqlite-candidate-acceptance/evidence.json) · [Managed Windows runtime](review/2026-12-02/managed-windows-candidate/evidence.json) |
| CLI profile | `acf192fa` adds `autonomous --data-dir` for Start, status, Pause, Resume and Stop. The focused suite passed 320 tests with all 30 changed application lines covered. A locked Python 3.11 run passed 25 selected cases. | Reuse the original directory through version replacement and test a separate verified migration when that directory must move. [Source](https://github.com/strmt7/simple_ai_trading/commit/acf192fabaf6cf229246b68a9600487cfcab4a7d) |
| CLI contracts | The installed launcher and native metadata share the same 112 routes. The menu checks the terminal before loading execution handlers. The plain shell can list intervals, objectives and backtest reports with training and venue clients unavailable. | Qualify the declared launcher, terminal capabilities and generated native header during clean deployment and package replacement. [Console and report discovery](review/2026-12-02/runtime-architecture/review.md#local-console-and-report-discovery) · [Local controls](review/2026-12-02/runtime-architecture/review.md#local-operator-commands-without-venue-clients) |
| Position reporting | The installed CLI and shell retain separate recognized quote totals. An unreadable position projection returns unavailable before rendering a table, reporting statistics or evaluating a local close request. | Repeat with the selected migrated profile and check that original quote units and retained positions survive replacement. [Position verification](review/2026-12-02/runtime-architecture/review.md#qualified-quote-units-and-unreadable-position-reports) |
| Typed ledger values | Position storage verifies cash types before publication and accounting. Reports preserve counts and quote units when aggregation is outside the supported numeric range. | Rehearse profile upgrade with a damaged ledger and original evidence retained for reconciliation. [Typed cash verification](review/2026-12-02/runtime-architecture/review.md#typed-cash-values-in-the-position-ledger) |
| Learning evidence | Position reports verify feedback against the selected ledger and preserve the original feedback when its ledger is missing. The coordinator and default Model Lab use closed-trade evidence. | Rehearse profile replacement with missing or edited feedback inputs, pending recovery and two recognized quote units. [Close and feedback verification](review/2026-12-02/runtime-architecture/review.md#retained-profile-evidence-and-close-quantities) |
| Operator diagnostics | Configuration status, CPU compute and paper risk remain available with the general model command handlers unavailable. Invalid saved settings return a bounded diagnostic. The native controls refresh superseded settings samples. A complete current read reconciles successful submissions and preserves newer drafts. | Exercise invalid settings, delayed reads and permission failures on the intended installed profile. [Base diagnostics and configuration writes](review/2026-12-02/runtime-architecture/review.md#base-operator-diagnostics-and-configuration-writes) · [Native settings verification](review/2026-12-02/runtime-architecture/review.md#reconcile-submitted-windows-settings-while-retaining-newer-edits) |
| Operator control | Autonomous status and Stop run independently of the model worker. Compact status distinguishes a damaged default marker from an empty profile, reflects durable Stop and gates timestamped AI heartbeats against the current marker and worker. Finite autonomous runs honor their iteration limit during outages and publish strict JSON heartbeats. Polymarket status uses one verified ledger snapshot with the numerical command handlers unavailable. | Qualify both native dashboard status reads on a physical supported Windows host. [Heartbeat verification](review/2026-12-02/runtime-architecture/review.md#qualify-the-compact-status-heartbeat) · [Outage verification](review/2026-12-02/runtime-architecture/review.md#honor-bounded-autonomous-runs-during-network-outages) · [Ledger status snapshot](review/2026-12-02/runtime-architecture/review.md#polymarket-local-status-ledger-snapshot) |
| Native profile | The Windows candidates from `c5bb5682` and `fbe5c5b2` both read a pending opening on the same enrolled profile. A locked Linux rehearsal of `0.1.0b1` to scratch `0.1.0b2` also preserved it through rejected candidates, Stop and retiring the older install. | Qualify the intended native package versions and dependency acceptance on a supported Windows host. [Operator procedure](RUNTIME_CONTROL_STORAGE.md#select-the-original-session-directory) · [Version and removal rehearsal](review/2026-12-02/release-distribution-identity/evidence.json) |
| Binance control | Stop reaches owned reduction while the direct Spot or USD-M candle reader, feature preparation or scoring worker is blocked. The loop checks the captured Pause epoch through dispatch. | Qualify configured transports, optional external inputs and the remaining native writers and account scopes. [Owned USD-M observations](review/2026-12-02/binance-owned-usdm-observations/evidence.json) |
| Spot cash valuation | Signed evaluation includes matched cash and active quote fees. Receipt-native marks retain their cash precision, and settled rows qualify their instrument and quote before offsetting losses. | Qualify residual inventory, reconcile undated receipts and verify bounded ownership lookup for larger profiles. [Cash valuation](review/2026-12-02/paired-spot-cash/review.md#qualify-native-marks-and-settlement-quote-assets) · [Native mark bounds](review/2026-12-02/paired-spot-cash/review.md#qualify-the-numeric-range-of-native-spot-marks) · [Native identity evidence](review/2026-12-02/paired-spot-cash/review.md#ordinary-spot-writers-and-paired-receipts) |
| Recovery | The exact-order reader bounds order and trade-page reads under one deadline. Zero-fill openings and full or partial terminal Spot BUYs with qualified fees can resolve under ownerless Stop. Opening and close inspection work with both strategy and HTTP clients unavailable. USD-M inspection reports a same-asset order net when the retained evidence qualifies. | Complete filled USD-M application, including lot basis and attributable cash, legacy migration and explicit rearm. [Recovery contract](RUNTIME_CONTROL_STORAGE.md) · [Terminal Spot verification](review/2026-12-01/terminal-spot-opening-application/evidence.json) · [Operator checks](review/2026-12-02/runtime-architecture/review.md#signed-recovery-inspection-and-runtime-control-contracts) |
| USD-M filled-close inspection | Matched receipts support exact residuals across reductions. Local income comparison checks earlier fills separately, groups income gaps and places reported funding times against known local fills. The latest local recovery suite passed 655 tests. [Lot history](review/2026-12-01/usdm-terminal-cash-evidence/review.md#reconcile-the-local-terminal-lot-history) · [Lot income](review/2026-12-01/usdm-terminal-cash-evidence/review.md#compare-income-across-retained-reductions) · [Funding timing](review/2026-12-01/usdm-terminal-cash-evidence/review.md#place-reported-funding-times-against-retained-fills) | Verify applied lot consumption, funding provenance and the stopped writer transaction. [Acceptance cases](#cumulative-lot-and-funding-acceptance) |
| Polymarket | Installed replacement tests recovered a confirmed full fill and preserved a partial resting order until its exact disposition. Autonomous inventory and risk share one verified ledger revision. Settled risk calculations are reused while the verified revision and cash policy hold. Paper status uses one snapshot for reconciliation and position details. | Qualify configured transport contention and restart with the pinned SDK and intended account profile. [Replacement Stop proof](review/2026-12-02/polymarket-stop-write-cutoff/review.md#stop-with-a-missing-order-view-after-process-exit) · [Resting-order upgrade proof](review/2026-12-02/polymarket-stop-write-cutoff/review.md#terminal-evidence-for-partial-resting-orders) · [Portfolio snapshot](review/2026-12-02/runtime-architecture/review.md#read-the-polymarket-portfolio-from-one-verified-revision) · [Settled risk verification](review/2026-12-02/runtime-architecture/review.md#reuse-settled-polymarket-risk-within-a-verified-revision) · [Paper status snapshot](review/2026-12-02/runtime-architecture/review.md#read-polymarket-paper-status-from-one-snapshot) |
| Model evaluation | Candidate selection uses one development prefix. Training reserves the raw terminal candle interval before scoring and rejects overlap even when scored timestamps differ. Model readiness verifies existing V1 and V2 receipts through a read-only ledger transaction. | Qualify causal after-cost utility on independently admitted data. [Candidate separation](review/2026-12-01/common-terminal-holdout/review.md) · [Reservation proof](review/2026-12-01/terminal-source-window/evidence.json) · [Ledger inspection](review/2026-12-04/terminal-ledger-inspection/review.md) |
| Market coverage | Model readiness and Model Lab require exact recorded counts. Candle windows count fixed and monthly slots. Optimization fits candles and one-second trade buckets from a shared read view, including after an allowed backfill. | Qualify the checks against independently admitted archive populations and intended live data. [Coverage verification](review/2026-12-04/market-coverage-evidence/review.md) · [Backfilled tape verification](review/2026-12-02/runtime-architecture/review.md#keep-backfilled-trade-buckets-in-the-candle-snapshot) |
| Local model budgets | Fresh Round 74 review admits complete provider counts within the context and generation limits. Live shadow checks provider counts before requesting residency. Its audit reads bounded records, requires integer telemetry and avoids re-reviewing an already recorded case after restart. | Qualify actual provider counts and template behavior on the intended device. Bind per-case token admission to the next eligible Round 28 successor. [Round 74 budget review](review/2026-12-02/runtime-architecture/review.md#base-runtime-for-fresh-round-74-review-and-token-evidence) · [Shadow audit and replay](review/2026-12-02/runtime-architecture/review.md#bounded-shadow-audit-and-recovery-errors) |
| Owned model review | Round 74 bounds startup and framed exchanges. Provenance, residency and generation require a complete direct loopback response. | Exercise child ownership and cleanup on the intended Windows host. Record actual provider latency and residency separately. [Worker and provider checks](review/2026-12-02/runtime-architecture/review.md#bounded-local-recovery-and-model-provider-exchanges) |
| Development context | The mandatory handoffs route readers to the current plan, release guide and source-bound evidence. The local semantic search reproduced the same results across the supported launcher versions with one pinned provider and bounded daemon ownership. | Use source-bound excerpts for remaining exact-range review and qualify daemon lifecycle on managed Windows. [Compact handoff](CONTINUATION.md) · [Runtime proof](review/2026-12-02/runtime-architecture/review.md#semantic-search-across-python-versions) |

The `b2556ace` Linux baseline had ten original-input failures and one
provenance audit failure. Reviewed BTC, ETH and SOL funding sidecars match
the original receipt hashes. Test preparation now restores those three
files to their original ignored paths. The funding prefilter and staking
tests passed locally and on GitHub. The provenance audit also passed after
retiring the old tracked runtime paths and restoring their exact bytes in an
isolated checkout. Eight original-input cases remain.
[Linux baseline](https://github.com/strmt7/simple_ai_trading/actions/runs/46745166368/job/142992756840) · [Funding evidence](review/2026-12-01/retained-funding-test-inputs/evidence.json) · [Restoration](review/2026-12-02/historical-input-restoration/review.md)

The earlier clean local full-suite JUnit SHA-256 was
`cb5e727697a61abcb09c8b66af5965d480c4ca31aa195c03c14c53e07a824f2f`.
The eight-case failure identity digest stayed
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The hosted Linux suite reported the same digest and uploaded the full
summary and coverage. The restoration plan lists the exact missing source
objects and shared snapshot population.
[Missing original inputs](review/2026-12-02/historical-input-restoration/missing-original-inputs.md) · [Hosted verification](https://github.com/strmt7/simple_ai_trading/actions/runs/46929795546)

The hosted Windows job at `d3f0449d` reached the final
regression step and found a clock-dependent assertion.
The hosted run at `124dfa4a` passed that regression with the
corrected test and completed the native qualification steps.
[Transport clock verification](review/2026-12-02/runtime-architecture/review.md#stabilize-the-hosted-transport-deadline-check)

The later native runs at `7a5e04a5` and `268e62ad` passed the
native build and portable installation steps, then reported
the stale installed reconciliation fixture. The second run
also reported one bounded recovery read error. Both revisions
passed the locked wheel smoke. The `c2dfd65c` native job passed the corrected fixture and the
independent deadline tests; physical desktop qualification remains separate.
[Profile fixture correction](review/2026-12-02/runtime-architecture/review.md#rebind-installed-profile-reconciliation-fixtures)
· [Recovery fixture timing](review/2026-12-02/runtime-architecture/review.md#separate-functional-recovery-from-hosted-child-startup-timing)

The financial registry still records zero qualified stable edges. Exercise
software routes with offline fixtures until native data, account scope,
capital and model acceptance are independently available for the specific
profile. [Financial routing and evidence requirements](DEVELOPMENT_PLAN.md#financial-decision-protocol)

The source review has an exact tracked-path inventory and caller-level
audits of control, reconciliation, capital, packaging and model budgets.
Locked Python 3.11.18 compiled all 2,257 tracked Python files and
1,116,998 lines at `5f971999`. Its top-level application import inventory
found 636 modules and 2,549 dependency edges, with zero unresolved local
targets and zero cycles.
The architecture targets cover independent observable control,
replay and distinct per-venue execution acceptance.
Primary documentation identifies a linked SQLite version and checkpoint
qualification step for the installed runtime control store.
[Architecture review](review/2026-12-02/runtime-architecture/review.md) · [Primary-source research](review/2026-12-02/runtime-architecture/research.md)

The CPU run at `38069467` added three native header failures to
the eight original-input cases. Regeneration repaired all three in the
141-test affected scope, and those three cases passed in the full
`01d99cfa` checkpoint. CI runs the generated-contract check before the
full Python suite.
[Native contract verification](review/2026-12-02/runtime-architecture/review.md#check-native-metadata-before-cpu-verification)

The `5f971999` documentation inventory found 5,076 publicly named module
functions and direct methods of public top-level classes across 629
application modules. Of these, 2,940 had no docstring, 2,579 accepted
arguments without an `Args` section and 3,769 annotated a value result
without `Returns` or `Yields`. The maintained contract check covers 169
interfaces in 24 causal modules. In each remaining review package,
inspect the actual input units, persistence and error behavior before
documenting the interface.
[Function contract standard](../CONTRIBUTING.md#function-contract-example)

All 39 top-level guides passed the Markdown lint check. The local link
audit found 685 existing relative targets and 278 valid heading links.

The restart candidate archive inventory recorded 605 wheel entries and
1,627 source distribution files. Both passed archive path and entry checks.
The wheel retained the license and the source distribution included the
build metadata, license and README. The inventory receipt SHA-256 was
`ebf755ab8ea39e1aa89d85b808dcc8e2e8f675c76b90f207d7a32c7dc82dcf7c`.

The telemetry source-grade checkpoint isolates local heuristic operation
from optional provider transports, validates the input window and commits
all source grades in one transaction. Continue by rehearsing synthetic
concurrent writes, rejected grade windows and readback during package
replacement. Keep provider and chronological/economic acceptance separate.
[Telemetry candidate evidence](review/2026-12-02/runtime-architecture/review.md#telemetry-and-source-grade-candidate-verification)

The standalone strategy route qualifies all explicit numeric arguments
before acquisition of a leverage-bracket adapter. Keep saved-profile
validation, exact input types and atomic update acceptance in the local
operator workflow. On the intended installed host, repeat malformed
settings, rejected feature updates, adapter teardown and publication
failure with a disposable profile before selecting any account.
[Strategy candidate evidence](review/2026-12-02/runtime-architecture/review.md#standalone-strategy-candidate-verification)

The external signal command now admits the entire local request before
provider imports and polling. Verify explicit zero news-provider limits,
negative iteration rejection, strict JSON and bounded timer errors through
fake adapters. Repeat the intended provider observations independently
only after the account and research prerequisites are available.
[Signal candidate verification](review/2026-12-02/runtime-architecture/review.md#standalone-signal-candidate-verification)

The strict persisted JSON and cache checkpoints qualify exact local
profile and receipt decoding, prevent nonfinite configuration writes
and recompute current signal-policy results without replacing original
cache bytes. Rehearse malformed and legacy profiles, source-grade
receipts, partially expired cache populations and unavailable collections
on the intended installed host with fake adapters before any provider
acceptance.
[JSON and cache verification](review/2026-12-02/runtime-architecture/review.md#strict-persisted-json-and-signal-cache-candidate-verification)

The external signal benchmark admits a maximum of 256 forced collection
attempts per invocation and records unavailable provider counts explicitly.
Keep production provider acceptance separate from the offline benchmark
contract. Split larger planned grids into explicitly approved batches,
preserving their exact request options and individual observation receipts.
[Benchmark candidate verification](review/2026-12-02/runtime-architecture/review.md#bounded-signal-benchmark-candidate-verification)

The standalone configure, connect and prepare routes now qualify local
settings and input contracts before transport or numerical stage
construction. Rehearse cancelled configuration, completed save with
unavailable validation, malformed connection clock and account
observations, distinct artifact paths and each preparation-stage
failure using disposable profiles and fake adapters. Keep actual
account selection and numerical qualification separate.
[Connection and preparation evidence](review/2026-12-02/runtime-architecture/review.md#combined-local-connection-and-preparation-candidate-verification)

The entry-risk contract qualifies exact counts and finite observations
before applying existing gate priorities. Repeat invalid direction,
nonfinite evidence, negative limits and unavailable optional regime
confidence through the local risk and paper-replay workflows.
Do not interpret a local allowed result as venue or economic acceptance.
[Typed risk candidate verification](review/2026-12-02/runtime-architecture/review.md#typed-entry-risk-candidate-verification)

The telemetry observation contract admits exact nonnegative clocks and
retention bounds. Repeat malformed-input rejection, source-clock fallback,
schema-open retry and rollback on a late retention failure using disposable
SQLite files. Do not run retention against an original evidence population.
[Raw telemetry candidate verification](review/2026-12-02/runtime-architecture/review.md#raw-telemetry-candidate-verification)

Status requires a readable selected configuration and admits only bounded,
strict heartbeat evidence. Verify the native compact field names, durable
Stop priority and legacy timestamp compatibility. Check plain shell output
and wide or combining characters with both border styles; separately
qualify actual terminal grapheme shaping and native accessibility.
[Local status and terminal evidence](review/2026-12-02/runtime-architecture/review.md#combined-status-and-terminal-candidate-verification)

Objective ranking retains one gate result and finite raw score per
candidate. Repeat ties, hard-gate rejections and nonfinite-score
rejections without reopening the original result population. The
ordering sentinel is an internal value, not a JSON observation.
[Ranking candidate verification](review/2026-12-02/runtime-architecture/review.md#objective-ranking-candidate-verification)

API budget reporting requires valid sampling options and a strictly
readable selected profile. Repeat exact freshness, cached-only scope
mismatch, malformed generation clock and refresh failure with disposable
SQLite stores and fake public clients.
[API budget candidate verification](review/2026-12-02/runtime-architecture/review.md#api-budget-candidate-verification)

Execution simulation admits exact trade counts and immutable finite
adverse assumptions. Repeat malformed costs, underflowed volume, exact
direction and unavailable exit-price checks on disposable CPU replay
fixtures. Preserve valid fee, latency, impact and spread formulas.
[Execution observation verification](review/2026-12-02/runtime-architecture/review.md#execution-observation-candidate-verification)

Liquidity precomputation uses a bounded causal rolling window. Compare
direct and batch results for zero and repeated volumes, different UTC
buckets and lookbacks, and ensure unavailable observations and invalid
sizing multipliers do not qualify an adjustment.
[Rolling liquidity verification](review/2026-12-02/runtime-architecture/review.md#rolling-liquidity-candidate-verification)

Position lifecycle qualification checks exact directions, holding and
neutral counts, independent exit ordering and missing price observations.
Repeat the direct replay, fake signed close and paper workflows without
treating a local exit observation as venue dispatch authority.
[Typed exit verification](review/2026-12-02/runtime-architecture/review.md#typed-position-exit-candidate-verification)

Standard feature signatures preserve ordered known feature names and exact
window, threshold and version evidence. Repeat compatible signature bytes,
ambiguous inputs and the lightweight cold import before accepting saved
model identity.
[Feature identity verification](review/2026-12-02/runtime-architecture/review.md#admit-exact-saved-feature-signatures-in-the-lightweight-contract)

Candle interval admission requires a recognized market, exact clock
bounds and positive cadence. Repeat monthly Gregorian boundaries,
observed ordered endpoints, and empty aligned ranges against the
selected market limits.
[Interval verification](review/2026-12-02/runtime-architecture/review.md#admit-exact-interval-scopes-and-gregorian-clock-boundaries)

Asset identity accepts actual ASCII symbol text and preserves venue
quote identity. Repeat malformed text, fallback resolution, ordered
collections and deterministic unordered universe inputs before sizing.
[Asset identity verification](review/2026-12-02/runtime-architecture/review.md#preserve-normalized-asset-identities-and-deterministic-universe-order)

Meta-label decisions admit typed split, threshold and action evidence
once and retain the chosen branch. Repeat exact counts, chronological
boundaries, malformed signals and valid decision parity without
changing the original training population.
[Meta-label verification](review/2026-12-02/runtime-architecture/review.md#admit-one-typed-meta-label-policy-and-retain-its-selected-branch)

USD-M capture, normalization and live feed aggregation reject an explicit
non-USD-M product discriminator before it changes an observation.
Repeat legacy omission, native integer one, conflicting product values,
exact native trade IDs and invalidated pending quotes. Qualification of
actual migrated streams remains independent.
[Stream product verification](review/2026-12-02/runtime-architecture/review.md#qualify-the-explicit-usd-m-stream-product)

Meta-label sample extraction requires the complete declared closed trade
population, exact matching row clocks, valid market sides and finite
after-cost outcomes and primary probabilities. Repeat incomplete,
duplicated and malformed evidence and compare the exact valid report.
[Sample extraction verification](review/2026-12-02/runtime-architecture/review.md#bind-meta-label-sample-extraction-to-the-complete-retained-outcomes)

Live native observations qualify the selected symbol, exact signed
64-bit clocks and identifiers, and finite positive amounts before
aggregation. Repeat malformed native fields, exact duplicate quote
identity, invalid exchange-clock reset and valid aggregate parity.
[Live native identity verification](review/2026-12-02/runtime-architecture/review.md#admit-exact-native-live-observations-and-reuse-the-qualified-quote)

No-order shadow replay binds exact receipt nanoseconds, scope and
nonregressing clock order, including ignored depth records. Repeat
sub-millisecond rounding, invalid bounds and exact replay parity with
a fixed synthetic clock before independent native capture acceptance.
[Shadow receipt verification](review/2026-12-02/runtime-architecture/review.md#preserve-exact-physical-receipt-clocks-in-shadow-replay)

Public capture requires the selected native symbol and physical receiving
route to agree with the subscribed depth, best-book or aggregate trade
event. Repeat fake full-capture lifecycle cases, and preserve raw
contradictory observations without publishing synchronized derivatives.
[Capture route verification](review/2026-12-02/runtime-architecture/review.md#bind-public-capture-observations-to-their-physical-receiving-route)

Streaming causal features admit exact selected native second clocks,
quote and trade counts and finite positive price evidence. Repeat
invalid symbol and cadence, boundary overflow, warmup reset and exact
107-column parity before accepting a new live feature observation.
[Closed-second verification](review/2026-12-02/runtime-architecture/review.md#qualify-exact-closed-second-evidence-before-causal-feature-warmup)

The initial eight causal microstructure and cache modules have complete named public
argument and value-result documentation. Run the maintained AST contract
test on source and installed packages; continue review by subsystem and
compare non-docstring ASTs for documentation-only changes.
[Public contract verification](review/2026-12-02/runtime-architecture/review.md#complete-the-public-causal-microstructure-function-contracts)

Dataset subset and lifecycle clock admission use direct ordered integer
comparisons and bounded signed arithmetic. Repeat descending unsigned
indexes, narrow integer arrays, malformed shapes and out-of-range
lifecycle clocks. Qualify optional research packages on their intended
profiles in addition to the supported base subset.
[Dataset clock verification](review/2026-12-02/runtime-architecture/review.md#validate-dataset-selection-and-lifecycle-clocks-without-unsigned-wrapping)

Shadow qualification admits finite configured duration, exact population
and timing bounds, original receipt and exchange clocks and typed
integrity counts before touching artifacts. Repeat malformed original
metadata without changing the locked promotion protocol.
[Shadow qualification verification](review/2026-12-02/runtime-architecture/review.md#admit-shadow-qualification-clocks-and-population-limits-before-artifact-access)

Cache requests admit one canonical typed scope and verified source
receipt before warehouse access. Repeat ambiguous request values,
manifest integer bounds, exact key and array-buffer fingerprint parity,
and source-to-wheel documentation contracts.
[Cache request verification](review/2026-12-02/runtime-architecture/review.md#admit-one-canonical-cache-request-and-hash-typed-array-buffers-directly)

An idempotent cache save verifies the retained manifest, rows and
fingerprint before returning its existing key. Repeat the changed row,
malformed manifest and incomplete population cases without replacing
original evidence.
[Cache readback verification](review/2026-12-02/runtime-architecture/review.md#reverify-cached-row-identity-on-an-idempotent-save)

Warehouse and availability public interfaces now describe each named
argument and result. Repeat the maintained contract check on the ten
reviewed modules and compare stripped ASTs before treating a contract
pass as documentation-only.
[Warehouse contract verification](review/2026-12-02/runtime-architecture/review.md#complete-the-warehouse-and-availability-public-contracts)

Terminal holdout reservations admit only the selected native symbol,
exact representable UTC epoch days and actual SHA-256 identities.
Repeat malformed reservations and finalization metadata against a
disposable warehouse, preserving overlap and lifecycle behavior.
[Terminal identity verification](review/2026-12-02/runtime-architecture/review.md#qualify-exact-terminal-holdout-identities-before-storage)

Corpus certification uses ordered native archive types, exact UTC
millisecond clocks and a bounded inclusive calendar. Repeat canonical
date parsing, day boundaries, the maximum supported calendar day,
reversed bounds and a greater-than-36,600-day request.
[Corpus calendar verification](review/2026-12-02/runtime-architecture/review.md#admit-exact-and-bounded-corpus-calendar-evidence)

Model public interfaces now document named arguments, return evidence
and relevant failures. The maintained contract check covers eleven
modules; verify normalized AST parity for documentation-only changes.
[Model contract verification](review/2026-12-02/runtime-architecture/review.md#complete-the-public-model-function-contracts)

Model inference admits exact clocks, finite real features and positive
representable liquidity before evaluating estimators. Repeat invalid
types, overflow, underflow, malformed scalar estimator results and
out-of-range probabilities. Compare valid prediction receipts.
[Numerical inference verification](review/2026-12-02/runtime-architecture/review.md#reject-unrepresentable-numerical-inference-evidence-before-scoring)

Persisted model clocks, counts and numerical economics must be native
typed values. Repeat malformed numeric evidence and invalid loader
flags against disposable artifact files, before loading estimators.
[Native artifact verification](review/2026-12-02/runtime-architecture/review.md#require-native-numerical-model-artifact-evidence)

Research and runtime model loaders accept unambiguous finite JSON;
runtime qualification uses the same read for identity, terminal
evidence, shadow binding and estimator construction. Verify read count,
original bytes and rejection of inconsistent JSON.
[Artifact snapshot verification](review/2026-12-02/runtime-architecture/review.md#qualify-one-exact-model-artifact-snapshot)

The adaptive, shared and selective action policy interfaces now have
complete named public input and result documentation. The maintained
contract check covers 14 modules. Compare the stripped ASTs, repeat
the research-only policy tests and qualify optional safetensors
research tests in the selected environment.
[Action policy contract verification](review/2026-12-02/runtime-architecture/review.md#complete-the-public-adaptive-action-policy-function-contracts)

Research action ensembles and trace scores admit exact chronological
row identities, finite typed arrays and explicit non-authority flags.
Repeat malformed probability bounds, source positions, signed side
types, eligibility masks and adjusted-strength overflow.
[Action array verification](review/2026-12-02/runtime-architecture/review.md#admit-exact-numerical-action-ensemble-and-trace-arrays)

Action policy thresholds, settings and risk gates require actual finite
numeric values and exact nonnegative day and trade-count identities.
Repeat integer widths, ambiguous strings, booleans and overflow.
[Policy scalar verification](review/2026-12-02/runtime-architecture/review.md#require-typed-action-policy-scalar-and-risk-controls)

Threshold selection prepares the common source and scenario arrays once.
Repeat the instrumented validation count, exact sparse source and exit
identity, selected result digest and disposable runtime measurements.
[Prepared trace verification](review/2026-12-02/runtime-architecture/review.md#reuse-prepared-synthetic-barrier-traces-across-threshold-selection)

Adaptive barrier target admission requires ordered native indexes,
aligned typed outcomes, real positive barriers and exact invalid-row
sentinels. Repeat bad shapes, clocks, authority flags and mismatch
with the selected dataset horizon.
[Barrier array verification](review/2026-12-02/runtime-architecture/review.md#validate-exact-adaptive-barrier-target-arrays)

Adaptive barrier specifications use exact native lifecycle integers
and finite real economics; public arguments and results are documented.
The maintained public contract test now covers 15 modules.
[Barrier specification verification](review/2026-12-02/runtime-architecture/review.md#complete-typed-adaptive-barrier-specifications-and-public-contracts)

Adaptive barrier construction walks each contiguous UTC-day group once,
preserves the final source validation and reports cumulative admitted
rows. Repeat sparse day populations, invalid boundary rows and
progress callback evidence.
[Day partition verification](review/2026-12-02/runtime-architecture/review.md#partition-adaptive-barrier-source-days-once)

Adaptive path evaluation requires exact aligned 100 ms bucket clocks,
finite positive BBO fields, consistent extrema and non-crossed closing
quotes. Repeat missing values, incorrect shapes and the final signed
clock day without accepting malformed retained path evidence.
[Path qualification verification](review/2026-12-02/runtime-architecture/review.md#qualify-exact-retained-adaptive-barrier-path-and-clock-evidence)

Gross-return and action-value architecture interfaces now document
every named public argument and result, including training population,
weights, bounded feedback and research-only outputs. Repeat the
maintained contract check on all 17 covered modules and compare
non-docstring ASTs.
[Architecture contracts](review/2026-12-02/runtime-architecture/review.md#complete-public-gross-and-action-value-architecture-contracts)

Causal sequence and label uniqueness admission uses exact ordered clock
and row vectors before any conversion. Verify unsigned and narrow
integer widths, invalid selected labels, unselected missing sentinels,
out-of-range context length and backend admission across neural roles.
[Sequence and label verification](review/2026-12-02/runtime-architecture/review.md#admit-exact-causal-sequence-and-label-clock-identities)

Action-value ensembles validate each retained member's exact ordered
row identity and numerical outputs before alignment. Repeat malformed
members, paired router weights, normalized router dimensions and
aggregate overflow while preserving valid member results.
[Ensemble verification](review/2026-12-02/runtime-architecture/review.md#qualify-exact-action-value-ensemble-member-and-router-evidence)

Shared dataset numerical evidence admits real finite arrays, boolean
liquidity masks and exact nonnegative quote ages within the selected
maximum. Repeat malformed numerical types, over-range values and
valid narrow clock widths across source and installed package.
[Dataset numerical verification](review/2026-12-02/runtime-architecture/review.md#qualify-shared-dataset-numerical-arrays-and-quote-ages)

Gross midpoint returns preserve ordinary calculations and admit
representable positive quotes before using a stable fallback for
extreme ratios. CUSUM uses exact chronological clocks and finite real
inputs. Repeat crossed quotes, negative volatility and low-precision
widening.
[Gross and causal calculation verification](review/2026-12-02/runtime-architecture/review.md#preserve-finite-gross-midpoint-and-causal-event-calculations)

Gross forecast, score and diagnostic paths share exact endpoint and
real finite array admission. Repeat typed labels, probability limits,
signed sides, ranking units and exact requested top counts; retain
valid interval-crossing diagnostics.
[Gross forecast array verification](review/2026-12-02/runtime-architecture/review.md#admit-common-gross-prediction-and-diagnostic-arrays)

Gross ranking uses vectorized stable tie averages. Repeat the exact
rank identities for continuous, tied and empty populations and retain
both cost and temporary allocation measurements.
[Gross ranking verification](review/2026-12-02/runtime-architecture/review.md#vectorize-exact-stable-gross-ranking-and-tie-averages)

Gross diagnostic reductions retain finite representable means,
RMS and correlation for extreme positive or tiny values. Repeat
individually unrepresentable errors, ordinary metrics and scaled
fallbacks.
[Gross numerical summary verification](review/2026-12-02/runtime-architecture/review.md#keep-gross-summary-arithmetic-representable)

Prequential and walk-forward public interfaces now describe each input,
result and relevant failure, including the caller's terminal-reservation
responsibility. Repeat the maintained public contract check across
19 modules and compare non-docstring ASTs.
[Prequential and walk-forward contracts](review/2026-12-02/runtime-architecture/review.md#complete-public-prequential-and-walk-forward-function-contracts)

Prequential configuration and selected fold clocks use native bounded
integer identities. Repeat empty or malformed source populations,
label-availability overflow, the 36,600-day scope bound and exact
limited-fold prefixes before any fit.
[Prequential plan verification](review/2026-12-02/runtime-architecture/review.md#qualify-native-prequential-fold-configuration-and-clock-bounds)

Prequential role planning searches ordered clocks and applies each
purge cutoff only to its selected interval. Repeat exact prior role
and terminal-boundary parity and retain local timing evidence.
[Prequential role slicing](review/2026-12-02/runtime-architecture/review.md#reuse-ordered-prequential-role-interval-slices)

Daily walk-forward planning uses exact native day, window and support
identities, actual boolean event masks and ordered source role slices.
Repeat malformed clocks, boundary overflow and exact sparse-mask
parity before any fitting.
[Walk-forward planning verification](review/2026-12-02/runtime-architecture/review.md#qualify-native-walk-forward-day-planning-and-role-slices)

Walk-forward recency weighting admits exact ordered source identities and
positive finite training weights. Repeat wide integer, extreme finite
normalization and underflow rejection cases before fitting.
[Recency weighting verification](review/2026-12-02/runtime-architecture/review.md#qualify-exact-walk-forward-recency-weighting)

Walk-forward trace and calibration share exact diagnostic score
admission, including method units, source labels and actual finite
policy values. Repeat inactive-score validation before abstention.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#admit-shared-exact-gross-score-and-walk-forward-policy-contracts)

Prepare walk-forward score and source evidence once for calibration.
Repeat exact individual trace, source identity, empty trace and
calibration result parity; preserve local cost measurements.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#reuse-prepared-walk-forward-action-traces-across-calibration-quantiles)

Prequential report generation and training binding require exact
millisecond clocks and explicit timezone offsets. Repeat native type,
future tolerance, training boundary and calendar formatting cases.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#qualify-exact-prequential-report-generation-clocks)

Retained prequential configuration, complete coverage and fold
identities require native typed scalar comparisons. Repeat exact
record, missing key and finite real metric admission.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#qualify-exact-prequential-retained-report-and-fold-identities)

Use the same prequential source-data contract in report creation
and verification. Repeat typed split clocks, exact real economics,
feature identities and no-order flags.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#share-the-exact-prequential-data-contract-across-report-and-attachment)

Prequential aggregate gates and non-overlap suppression counts
require exact integer identity and finite real metric evidence.
Repeat typed scalar regressions while preserving the locked tolerances.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#qualify-retained-prequential-aggregate-gate-and-suppression-evidence)

Retained prequential fold policies require actual finite real values
within the threshold domains. Repeat malformed policy records and
valid boundary checks before row-wise attachment verification.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#qualify-and-reuse-retained-prequential-fold-policy-thresholds)

Signal-decay interfaces document all arguments, returned units,
exclusions and the difference between diagnostic outcomes and
execution. Repeat the maintained contract check and AST parity.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#complete-public-signal-decay-diagnostic-contracts)

Signal-decay ranking and Spearman use the common finite real
stable rank contract. Repeat exact tie, empty, and constant
populations and valid integer widths.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#reuse-shared-exact-stable-ranks-in-signal-decay-diagnostics)

Require exact native signal-decay horizon, source clocks and
quote availability evidence. Repeat signed clock bounds, causal
transaction ordering and exact same-day support.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#qualify-exact-signal-decay-horizon-and-asof-quote-clocks)

Weighted signal-decay AUC requires actual binary labels, finite
real scores and positive weights. Repeat exact tie and pairwise
reference results, extreme class scales, and absent-class behavior.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#preserve-weighted-signal-decay-auc-under-extreme-finite-weights)

Dataset and signal-decay cash labels share exact finite coherent
BBO and actual execution-cost admission. Repeat both side formula
parity and invalid or unrepresentable quote outcomes.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#share-exact-linear-cross-spread-cash-return-admission)

Validate historical zero-latency quote support before comparing
delayed outcomes. Repeat malformed identities, causal ages, exact
requested clock support and explicitly unavailable comparisons.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#qualify-historical-zero-latency-quote-support-and-validity)

Use coherent stable midpoint arithmetic for linear signal-decay
returns. Repeat extreme finite quote and exact ordinary return cases.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#reuse-stable-signal-decay-midpoint-calculation)

Signal diagnostics share actual aligned real vectors, explicit
non-finite exclusions and exact boolean masks and requested counts.
Repeat valid narrow widths and malformed populations.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#share-aligned-signal-vector-and-diagnostic-mask-admission)

Require native bounded placebo replicate and seed identities,
aligned positive weights and finite real summary inputs.
Repeat malformed and boundary contracts without changing the design.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#qualify-bounded-placebo-controls-and-numerical-evidence)

Placebo AUC uses the shared bounded weighted grouping calculation.
Repeat equivalent normal and extreme class weights, deterministic
permutations and the actual AUC domain.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#reuse-stable-weighted-auc-arithmetic-for-placebo-diagnostics)

Use contiguous exact day partitions in direction diagnostics.
Repeat sparse represented days, masked comparison parity, source
clock order and empty support; retain local cost evidence.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#reuse-contiguous-day-partitions-for-signal-direction-metrics)

Use ordered non-overlap boundary searches and separated day slices.
Repeat exact mask parity for dense, sparse and very wide horizons,
and retain source-bound local cost evidence.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#search-exact-chronological-nonoverlap-event-boundaries)

Share stable L1 participation calculation across dataset and
horizon research paths. Repeat extreme intermediate quantities,
representable final ratios and ordinary exact source parity.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#share-stable-linear-liquidity-participation-arithmetic)

Repeat stable weighted accuracy and route-level finite means.
Reject unrepresentable cost differences and retain explicit null
results for unavailable comparison populations.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#keep-routed-signal-and-direction-summary-arithmetic-finite)

Repeat ranked event mean and median with extreme finite values,
non-finite selected labels and empty eligible populations.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#keep-ranked-signal-event-mean-and-median-representable)

Outcome-hurdle and mixture model interfaces document each role,
artifact and output contract. Repeat maintained public function
checks and exact non-docstring AST parity.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#complete-public-lightgbm-and-outcome-mixture-model-contracts)

Shared-action model and canonical feature interfaces document
each input, paired output, identity and failure contract. Repeat
maintained public function checks and exact non-docstring AST parity.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#complete-public-shared-action-model-and-feature-contracts)

**Admit exact action feature matrices.** Action-side feature construction admits actual unmasked finite real matrices with ordered feature identities and representable float32 values. A reusable immutable signed column index and shared mirror helper avoid repeated schema work without changing the feature schema hash. On synthetic 32-row inputs median runtime fell from 0.169 to 0.048 ms; the 10,000-row result was noisier and slightly slower (6.843 to 7.420 ms), with similar peak memory. Both output digests matched.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#admit-exact-action-feature-matrices)

**Bind exact shared action prediction evidence.** Shared action predictions admit exact endpoint identity, finite real vectors, probabilities in [0,1], ordered quantiles, integer sides and boolean consensus. Recompute side agreement using comparisons rather than potentially overflowing subtraction. Ensemble construction rechecks mutable member arrays. The source qualification includes an actual CPU LightGBM predictor.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#bind-exact-shared-action-prediction-evidence)

**Bind shared action ensemble authority and agreement.** Shared action ensemble and consumer contracts bind member counts, endpoint identity, explicitly false authority flags, typed bounded agreement ratios, nonnegative standard deviations and consensus consistency. Consumer policy revalidates evidence and rejects nonfinite advantage strength. Source-only cases additionally exercise optional model runner dependencies.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#bind-shared-action-ensemble-authority-and-agreement)

**Broadcast signed action features without indexed copies.** Use a frozen float32 multiplier vector and in-place broadcast to mirror action features. Ordinary values, signed zero and subnormal outputs match byte for byte. On synthetic 32-row inputs median runtime was 0.032 to 0.026 ms with peak allocation rising from 51,912 to 69,632 bytes. On 10,000 rows median runtime was 3.601 to 2.786 ms and peak allocation fell from 14,983,808 to 12,894,224 bytes. These are local synthetic measurements, not model results.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#broadcast-signed-action-features-without-indexed-copies)

**Preserve finite antisymmetric advantage arithmetic.** Shared prediction advantage uses the original half-difference operation on ordinary finite inputs and halves operands only when the intermediate would overflow. This preserves representable extreme values, aligned typed evidence and ordinary output parity. A source-only actual CPU predictor was exercised.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#preserve-finite-antisymmetric-advantage-arithmetic)

**Share stable finite ensemble reductions.** Centralize finite member mean and standard deviation reductions. Use ordinary column reductions when representable, and scaled arithmetic when overflow or false zero variance would otherwise lose valid evidence. Shared advantage aggregation now retains finite values near both 1e308 and 1e-300 scales.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#share-stable-finite-ensemble-reductions)

**Preserve representable action value ensemble moments.** Apply the common finite member mean and standard deviation helpers to generic action-value mean and quantile outputs. Preserve finite representable aggregate results for extreme members while retaining failures for genuinely invalid evidence. The multiline constructor argument changes are directly exercised by aggregate tests, although there are no separately instrumented diff lines.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#preserve-representable-action-value-ensemble-moments)

**Release per side ensemble stacks after reduction.** Aggregate each side independently, release temporary stacks between fields, and reuse the common aggregate structure. Eight synthetic members and 20,000 rows yielded the same full output digest. Median runtime fell from 5.567 to 2.892 ms and traced peak allocation fell from 12,616,856 to 4,551,219 bytes. This is a local synthetic calculation, not evidence of trading performance.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#release-per-side-ensemble-stacks-after-reduction)

**Admit typed ordered ensemble members and router mass.** Generic and shared ensemble constructors require actual ordered typed member containers. Router evidence must be real, unmasked, finite and individually within [0,1] before normalization checks. Retain only one side stack at a time.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#admit-typed-ordered-ensemble-members-and-router-mass)

**Reject hidden masks at exact clock and vector boundaries.** Shared architecture validation rejects hidden masks in exact decision clocks and finite real vectors before conversion drops missing-cell evidence. Unmasked ndarray subclasses remain admissible and produce ordinary contiguous views. Source qualification includes optional model and research dependencies.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#reject-hidden-masks-at-exact-clock-and-vector-boundaries)

**Reject hidden masks in dataset and cash quote evidence.** Centralize hidden-cell detection in the feature contract. Dataset creation and row selection reject hidden masks in row identities, features, clocks, numeric and liquidity evidence; selection requires an actual unmasked integer array. The shared cash quote calculation rejects hidden masked price evidence.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#reject-hidden-masks-in-dataset-and-cash-quote-evidence)

**Reuse common hidden cell contract throughout action architecture.** Gross and action architecture, signed feature construction and shared action prediction reuse the common mask admission helper. Score sides and consensus reject hidden cells before conversion. Unmasked ndarray subclasses retain ordinary array admission. Explicit exclusions remain separate evidence.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#reuse-common-hidden-cell-contract-throughout-action-architecture)

**Reject hidden masks throughout signal decay evidence.** Signal-decay diagnostics reject hidden masks in signals, row-selection masks, labels, zero-latency quotes and validity flags, routed and ranked paths and placebo outcome evidence before conversion or conditional selection could discard the invalid-cell marker. Explicit exclusions remain supported.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#reject-hidden-masks-throughout-signal-decay-evidence)

**Reuse exact chronological UTC day partitions.** Ranked event and placebo calculations validate exact ordered decision clocks through the daily direction contract. Placebo partitions use contiguous UTC day slices rather than repeated full-population equality scans. The explicit reference permutation preserves the same seed, order, exclusions, ties and weighted AUC for multiple UTC days with differing class weights.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#reuse-exact-chronological-utc-day-partitions)

**Admit actual aligned signal path eligibility.** Reuse one boolean vector contract for explicit row masks and delayed or zero-latency liquidity and validity evidence. Reject non-boolean values, non-array containers and misaligned shapes before conditional selection. Unmasked array subclasses retain identical diagnostic results.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#admit-actual-aligned-signal-path-eligibility)

**Align real signal path evidence before routing.** Share real vector alignment and float64 admission for signal, direction, routed and ranked outcome and placebo inputs. Reject malformed types, shapes and unrepresentable finite extended-range inputs before conditional selection. Retain explicit nonfinite exclusions and convert unsigned midpoint evidence before signed negation so unsigned wrap cannot reverse its interpretation.
[Verification evidence](review/2026-12-02/runtime-architecture/review.md#align-real-signal-path-evidence-before-routing)

## 1. Maintain useful feedback

Keep the combined agent-start and continuation entry points within 16 KiB.
Group candidate navigation by subsystem; detailed acceptance steps, source
links and verification receipts belong here or in source-bound review
artifacts. Run the complete handoff archive test module whenever either
entry point changes, not only Markdown lint and anchor checks.

Use the job-specific GitHub queues to qualify the Linux, Windows and
locked-wheel evidence for a candidate. The first run using these
groups confirmed that Windows and wheel jobs can progress while the
previous Linux run is still active. Continue to record job IDs and exact
source revisions for each completed check.
[Concurrent job evidence](review/2026-12-02/runtime-architecture/review.md#verify-independent-ci-queues-on-successive-main-revisions)
[Hosted validation queues](review/2026-12-02/runtime-architecture/review.md#give-each-hosted-validation-job-its-own-queue)

1. Start from clean `main`. Record the actual commit, lock and applicable
   instructions. Select one work-package ID and the smallest test that can
   prove the change through its normal entry point.
2. Preserve full changeline coverage and the exact historical input checks.
   Keep the independent POSIX step and structured test summary when a
   historical input fails. The `failed_cases_sha256` field compares exact
   JUnit case outcomes, including parameters, in one value. Inspect the JUnit
   details when the comparison differs from the verified failure set.
3. For a retained-input failure, identify the exact source locator, digest,
   original revision and completeness checks from its test and study contract.
   Run `uv run --no-sync python -m tools.prepare_test_history` in the source
   checkout. Preparation uses the local exact historical commit when present.
   It restores reviewed funding bytes after checking their original digests.
   Apply the existing capture prerequisites before any new source access.
   Record the missing condition
   when an original remains unavailable. Check the absent option ticker and
   futures premium snapshots, bStock token list and Polymarket holding-yield
   raw input against the canonical result ledgers. EURI and TUSD share a
   book directory with 60 expected original snapshots and zero available in
   the checked trees. Recover the original population together and verify
   its count, ordering and any receipt hashes before running both tests.
   [Exact missing paths and recovery steps](review/2026-12-02/historical-input-restoration/missing-original-inputs.md)
4. The previous tracked `data/` population contains 370 paths across 148
   study roots. Test preparation reconstructs the exact Git tree at the
   original ignored paths. It validates existing and staged files before
   publishing missing copies. The original archive wording is bound to its
   exact digest, and the provenance audit retains the tracked-path rule.
   Repeat the preparation and audit on hosted CI and a clean clone. Keep the
   original research revisions reachable through repository history.
   [Tree and verification](review/2026-12-02/historical-input-restoration/review.md)
5. Run affected tests, generated-contract parity where relevant, Ruff,
   terminology and the staged portable-path check. For broad acceptance retain
   the exact JUnit counts, changed-line gate and the CI job for the published
   revision. Inspect direct failures in the full artifacts as needed.
   Reconcile the compact summary against the full report and the previous
   exact failure identities.
   [Streaming summary verification](review/2026-12-02/runtime-architecture/review.md#stream-completed-test-cases-into-the-ci-summary)
   For a failed manual Windows beta validation, retrieve the dedicated
   evidence artifact when a report was generated. Compare its failure
   identity digest with the known historical set and inspect the Windows job
   before qualifying the candidate.
   [Windows test evidence](release.md#verify-the-candidate)

[CI workflow](../.github/workflows/ci.yml) · [Provenance test](../tests/test_data_provenance_policy.py) · [Capture boundaries](RESEARCH_CAPTURE_BOUNDARIES.md)

## 2. Finish shared installation and profile selection

1. Launch the native app with the absolute profile and verify the activity log
   identifies it. Keep program assets and model artifact paths explicit.
   Exercise the five legacy autonomous actions, compact status and recovery
   with that same directory from a separate working directory.
   Rehearse profile loading with fractional feature windows and daily
   trade limits and a boolean count. Verify the declared defaults apply,
   exact legacy integers remain readable and the saved files retain their
   original bytes.
   [Profile settings verification](review/2026-12-02/runtime-architecture/review.md#preserve-whole-value-operator-settings)
   Supply boolean values for risk, exposure, drawdown and fee settings.
   Confirm the numeric defaults remain in effect and an ordinary boolean
   feature flag still keeps its selected value.
   [Numeric profile settings verification](review/2026-12-02/runtime-architecture/review.md#preserve-numeric-amounts-and-rates-in-operator-profiles)
   Rehearse an older USDT profile with mixed-format overrides. Verify
   the constructor resolves the same primary asset, ordered universe
   and retained interval as direct profile creation.
   [Merged profile verification](review/2026-12-02/runtime-architecture/review.md#normalize-merged-runtime-profiles-in-one-pass)
   Load saved Spot and futures market names with surrounding whitespace.
   Verify the displayed market follows the normalized name and the
   original settings bytes remain available.
   [Market spelling verification](review/2026-12-02/runtime-architecture/review.md#normalize-saved-market-spelling)
   Verify the registry returns the same BTC, ETH and SOL pairs for
   both supported quotes and retains the mixed-separator lookup rules.
   [Shared symbol registry](review/2026-12-02/runtime-architecture/review.md#share-the-supported-symbol-registry)
   Reconcile a supplied Spot balance with an unsupported saved quote.
   Verify the operator sees a scope mismatch and then reopen the
   report with a recognized quote and the original inputs.
   [Reconciliation scope verification](review/2026-12-02/runtime-architecture/review.md#report-an-unsupported-spot-reconciliation-scope)
2. Route the same scope through Start, status, Pause, Resume and Stop, compact
   reconciliation, positions, capital policy, and exact opening and closing
   recovery. Identify each route and required argument in the generated
   capability contract. Give the user the resolved scope and its observation
   state at the point of action, including unreadable directories or lost
   enrollment.
   Check the installed reconciliation path before loading numerical
   handlers. Use a missing profile and malformed account and local
   quantity totals. Verify the account and integrity diagnostics differ,
   their values remain finite, the owned session closes, and a failed
   report write preserves the previous output.
   [Standalone reconciliation and sync](review/2026-12-02/runtime-architecture/review.md#run-basic-reconciliation-and-sync-without-the-full-cli-module) · [Finite reconciliation](review/2026-12-02/runtime-architecture/review.md#keep-reconciliation-diagnostics-finite)
3. Keep existing enrollment identity when reusing a directory. For an actual
   move, define a separate transaction that verifies the original controller,
   execution marker, journal and position pair before migration. Require a
   retained recovery point. Inject interruption before and after every
   publication boundary and verify that another attempt resumes safely.
4. Run the candidate smoke in paths with spaces and a percent sign. The Windows
   CI job uses pinned source `c5bb5682` for the first native build and builds
   the candidate from current source. For a separate local rehearsal, build the
   prior Windows source with its own dependencies and pass its root using
   `--baseline-source` to `python -m tools.smoke_windows_beta_bundle`. Both
   launchers must report the same paused profile and pending opening. The
   replacement CLI sends Stop from a third directory and returns the pending
   obligation with exit code 2. Confirm the original native launcher reports
   `stopping` and that the two default profiles, original journal and enrollment
   records retain their bytes. Use the intended version pair at release acceptance.
5. Reject an incomplete update archive, then launch A and revalidate the profile.
   Check both bundle distribution names and the installed wheel version against
   the source project. Build the wheel from its source distribution. Verify
   all application modules in both archives and the source archive's build
   manifest against the checkout. Rebuild the supplied archive and compare
   wheel member contents. [Artifact parity rehearsal](review/2026-12-02/release-distribution-identity/source-parity.md)
   Interrupt candidate assembly, then retry in the same directory and verify
   the original test reports. Use a separate output directory for a new build
   after assembly succeeds. [Candidate output retries](review/2026-12-02/release-distribution-identity/source-parity.md#candidate-output-retries)
   After Stop, remove A's
   isolated program directory and confirm B still reads the original pending
   journal and enrollments. Exercise
   unavailable dependencies on a supported clean Windows host. The locked Linux
   rehearsal repaired the same candidate virtual environment from the reviewed cache
   after a clean offline dependency failure. Record the actual installed versions.
   A custom beta label changes the release identifier while the package identity
   follows the source.
6. Keep the native smoke isolated to synthetic profiles. Verify the extracted
   managed Python 3.13.17 environment and the Python 3.11 source checks
   independently. Select the same managed runtime in CI and release validation.
   Regenerate the base dependency export offline from the extracted `uv.lock`.
   Require a match with the shipped requirements before installing, then run
   `uv pip check` against the installed candidate interpreter.
   Launch the installed module and console through the same command registry
   and keep the source checkout outside the installed application path.
7. Record the version and source ID of SQLite in the installed interpreter.
   Qualify both prior and replacement installations with the documented WAL
   fix or a named backport. The held-reader test exercises Stop from another
   process, verifies the existing lease and observes the incremented epoch in
   a fresh snapshot. Validate these behaviors on each supported clean host.
   [Installed SQLite acceptance](review/2026-12-02/sqlite-candidate-acceptance/evidence.json)

[Native command routing](../native/windows/src/main.cpp) · [Generated contract](../native/windows/generated/command_contract.hpp) · [Candidate smoke](../tools/smoke_windows_beta_bundle.py)

## 3. Complete independent execution safety

1. Inventory every opening, owned reduction, cancellation, replacement,
   roundtrip and redemption caller. For each, record scope, intent, policy,
   current controller or lease, existing dispatch guard and terminal evidence.
   Locate alternate SDK and transport routes by source-bound search.
2. Keep the CPU feature and scoring worker credential-free and use the
   synchronous result as the numeric reference. An installed advanced batch
   with 1,500 candles used about 211 KB for the request and 75 KB for the
   result. Prior rows retain timestamp, close and volume for regime and
   liquidity. The latest row retains all values. The controller excludes
   candles whose close time comes after retrieval starts. The parent owns the
   selected profile, current lease, account reads and deterministic admission.
   [Owned feature preparation and score](review/2026-12-02/binance-owned-cpu-features/evidence.json)
3. Use the direct Spot and USD-M candle and fallback-price paths as bounded
   transport references. Each binds the session's product, origin, symbol and
   interval. The parent retains pacing, retries and status metadata. Stop interrupts pacing,
   retries and response waits. After an interrupted decision, reduction can use
   the last mark or the owned entry basis provisionally. The terminal fill
   determines recorded exit price. Qualify configured transports with their
   own source contracts and exercise restart before extending the scope.
   [Owned USD-M observations](review/2026-12-02/binance-owned-usdm-observations/evidence.json)
4. Recheck authority after queueing and immediately before a native send.
   Cover Pause followed by Resume during inference, a revoked epoch after
   admission, competing scope selection, Stop, stale heartbeat and a worker
   restart. Test order acknowledgements lost at the transport boundary.
5. Freeze a contained strategy worker. Verify the operator can observe Stop,
   the gateway rejects late acquisitions and the original owned reduction and
   recovery remain usable. Preserve all unresolved records. Prove parent
   exit, process tree cleanup and bounded memory and connection lifetimes on
   Linux and Windows.
6. Extend the accepted slice to the other writer roles and to Polymarket.
   Reuse the read, write and supervisor cutoff cases. The installed Python
   3.14 suite reaches recovery while synthetic preflight and collateral
   reads are blocked. A pinned SDK loopback shows that its shared request
   slot consumes the original Stop budget. SDK writes use the same deadline
   for capacity and startup. Verify recovery after a saturated slot with
   the configured transport and retain the original deadline and
   verified outcome. Exercise a replacement controller with its retained
   lease and a provider that stalls beyond the decision wait. The installed
   restart reference uses two processes, the original enrolled profile, a
   missing order view and one exact full fill. Compare the configured
   transport with the direct worker before repeating that sequence. Bind
   the original profile, owner, Stop epoch, authenticated read scope and
   terminal evidence in the resulting acceptance receipt.
   Include a partially filled resting order with delayed terminal status.
   Exercise the signed full-quantity and exact terminal-quantity cases,
   retained prior evidence, cancellation races and upgrade from an older
   ledger. Require the opening, accounting and Stop paths to agree about
   the original unresolved order.
   Keep independent reconciliation active while earlier owned writes are
   uncertain. Verify both the completion signal and the original journal.
   [Stop reads](review/2026-12-02/polymarket-stop-read-budget/review.md) · [Stop writes and restart](review/2026-12-02/polymarket-stop-write-cutoff/review.md) · [Configured transport](review/2026-12-02/runtime-architecture/review.md#owned-transport-configuration) · [Supervisor](review/2026-12-02/polymarket-stop-supervisor/review.md) · [Authenticated startup](review/2026-12-02/runtime-architecture/review.md#authenticated-startup-and-stop-review)
   Requalify exact implementation manifests and immutable control evidence
   for each tested profile. Keep live account activation subject to the
   existing scope, credential and user-approval requirements.
7. Complete durable cash and policy state under enrolled storage. Include
   scope, units, fees, marked valuation, cash peak, external flows, day
   boundary, reservations, quarantine and explicit rearm. Test simultaneous
   reduction and entry and prove missing or replaced inputs prevent new risk.
   Rehearse a recovered gain saved after two newer losing closes. Verify the
   opening policy uses original close times and retains the loss lockout
   when one of the losses shares the gain's recorded timestamp.
   [Loss-streak verification](review/2026-12-02/paired-spot-cash/review.md#count-loss-streaks-by-recorded-close-time)
   Trigger a loss lockout with owned inventory eligible for routine
   reduction. Confirm the close can complete and the current iteration
   retains its opening denial after the close updates the ledger.
   [Owned reduction verification](review/2026-12-02/paired-spot-cash/review.md#preserve-owned-reductions-during-a-loss-lockout)

[Capital architecture](CAPITAL_PROTECTION_ARCHITECTURE.md) · [Binance gateway](../src/simple_ai_trading/binance_owned_execution.py) · [Polymarket supervisor](../src/simple_ai_trading/polymarket_autonomous_runtime.py)

## 4. Complete filled and legacy recovery

1. Use terminal Spot application as the reference for the next path. Select
   a supported one-way USD-M opening or reduction whose native receipt has
   complete source and original ownership evidence. Freeze scope, order IDs,
   request, retained receipt and current projection identities before
   modifying local inventory.
2. Define the inventory and cash law from native order and trade evidence.
   For Spot, distinguish gross fill, base commission, signed net quantity and
   exact quote cash. For USD-M, bind margin asset, attributable native income
   and fees, original lot basis, position side and realized cash. Leave the
   intent pending when a required unit or attribution is unavailable.
   Completed Spot pairs with identified, dated fills and restored nonquote
   units now enter the shared cash policy. Preserve native receipts and the
   prior revision through any extension. Active quote commissions now enter
   the signed policy before a second acquisition. Check previously used native
   identities before a follow-up order, qualify residual lot basis and marks, and provide
   explicit original-source recovery for older undated settlements. Exercise
   accounting after a lost response at each stage. [Receipt and cash review](review/2026-12-02/paired-spot-cash/review.md)
3. Extend the existing application transaction with retryable, versioned
   receipts. Check the expected source digest before repairing projections.
   Atomically record the resolved source and matching position pair. Prove
   replay after crash or a lost success response finishes the same changes
   and keeps unrelated balances, lots and policy bytes. A derived feedback
   write failure after commit must still return the application receipt.
4. Exercise zero/partial/full fills, wrong market or account, reused trade
   IDs, incomplete pages, fee mismatches, invalid numbers, intervening roots,
   failure after journal commit and repeat invocation. Ordinary Spot writers
   and filled Spot recovery check for reused order and trade IDs on recorded
   legs of the same symbol. [Opening writer evidence](review/2026-12-02/spot-open-writer/evidence.json)
   Include simulated loss of local state and explicit stopped adoption of an original store.
   Verify that inspection preserves a pending position transaction and that
   any eventual publication uses its complete admitted pair.
5. Feed retained outcomes through CLI and native recovery. Distinguish
   pending local IDs, exact read attempts, cached evidence, verified terminal
   evidence and applied inventory. After an interrupted application, verify
   the exact client order ID and observe the receipt before retrying. Opening
   collection retains the original client ID across an intervening local
   application. Require verified flatness and independent policy checks for
   any later rearm.
   [Operator results after interruption](review/2026-12-02/runtime-architecture/review.md#opening-and-closing-operator-results-after-interruption)
   Replace or remove the retained receipt after collection and before the
   final local read. Require an unknown collection outcome and a null
   current receipt until a fresh inspection verifies the original request.
   [Collection receipt readback](review/2026-12-02/runtime-architecture/review.md#collection-receipt-readback)

[Operator recovery](RUNTIME_CONTROL_STORAGE.md) · [USD-M cash evidence](review/2026-12-01/usdm-terminal-cash-evidence/review.md) · [Crash and digest fence](review/2026-12-01/close-application-digest-fence/review.md)

### USD-M implementation checkpoints

1. Define the first filled recovery case with one owned one-way position.
   Bind the original opening and reduction requests, position side, venue
   origin and both native orders to the enrolled execution scope. Use the
   existing exact-order receipts for terminal quantities and trade IDs.
   Record the account position snapshot time and use the reported position
   amount as corroboration. Bind the opening lot independently through its
   client ID, native order ID and retained fills before attributing any cash.
   The close inspection reports that linkage when the original opening
   receipt is retained and verified in the same journal snapshot.
   [Opening recovery](../src/simple_ai_trading/binance_open_recovery.py) · [Close recovery](../src/simple_ai_trading/binance_close_recovery.py)
   [Original USD-M opening verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#match-the-original-opening-receipt)
2. Freeze the order-level economics for each synthetic fixture. Record
   the original lot and consumed basis, margin denomination, native
   realized cash and net commission. Bind income by original transaction
   identity within the enrolled account and income type. Match income with
   a supplied trade ID to the original symbol and trade ID. Preserve an
   income row with an absent trade ID for separate attribution. Reconcile
   order commission and income commission before counting either as another
   cash movement. Retain realized PnL, commission and funding in their
   reported assets and use exact decimals for allocation and residuals.
   `futures_opening_allocation` reports a versioned proportional allocation
   from the matched original fills. Use its exact fractions to verify
   the proposed quote and opening fee basis for one reduction.
   When the reported margin assets both match the recognized quote asset,
   the allocation compares gross PnL from the matched fills with the
   venue-reported amount. Keep a discrepancy available for lot and cash
   reconciliation.
   `recover-close --income-evidence` compares local supplied closing
   commissions and realized PnL by trade ID. Version 2 adds the original
   opening commission comparison and reports full opening fees separately.
   Its grouped counts and signed totals identify gaps by reason, type and
   asset. Verify independent cash provenance and resolve those rows before
   using income for application.
   Version 3 binds the local history digest and compares income for earlier
   reductions separately from the selected close and the original opening
   fees. A verified zero-fill attempt adds no cash rows.
   [Lot income verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#compare-income-across-retained-reductions)
   Supply the original covered time range as the version 4
   `income_window`. Verify that it spans the opening and all reductions
   through the selected terminal close and that all income rows fall
   inside it. Read the required endpoints from the local inspection
   before selecting the export interval. Retain the original export and
   its transaction IDs as release evidence. Binance documents three months of income history
   and transaction ID uniqueness per user and income type. Use the original
   retained export for older periods.
   [Income window verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#bind-the-supplied-income-window)
   [Binance income history](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/account)
   Binance also documents an authenticated asynchronous transaction export
   with a maximum one-year request span and a seven-day download link.
   For a qualified export, retain the requested interval and original
   downloaded bytes alongside their digest and verify the covered dates.
   [Binance transaction export](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/account#get-download-id-for-futures-transaction-history) · [Download link](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/account#get-futures-transaction-history-download-link-by-id)
   [Local income verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#compare-supplied-closing-income)
   Treat `futures_order_net` as the reported order amount in its margin asset.
   Its same-asset subtraction can verify a receipt fixture. Require separate
   evidence for retained lot basis, funding and account cash before applying it.
   [USD-M source fields and remaining evidence](review/2026-12-01/usdm-terminal-cash-evidence/review.md)
   When compatible gross amounts agree, use `futures_cash_before_funding`
   to check gross realized PnL less both orders' fees, including a proportional
   opening fee for a partial close. Check each reported asset independently.
   [USD-M cash component verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#compare-cash-components-before-funding)
3. Give any filled application evidence its own version and digest. Route
   it through the current stopped application guard and exact receipt
   check. Copy the original filled and zero-fill receipts into a
   compatibility fixture and verify their previous digests before
   testing the new case. Resolve the original intent in the same commit
   that records the applied inventory and cash proof. Repeat a partial
   close with a mismatched lot, symbol and identified execution mode.
   Confirm the rejection preserves unrelated inventory.
   Check source-only eligibility before finishing any prepared position
   replacement. A blocked positive USD-M receipt and a Spot receipt lacking
   native opening cash evidence preserve the interrupted pair.
   A recorded intent also needs its exact committed application receipt
   before recovery can replay a prepared replacement.
   [Application transaction](../src/simple_ai_trading/binance_close_application.py)
   [Close source admission](review/2026-12-01/close-application-digest-fence/review.md#check-close-source-eligibility-before-projection-recovery)
   [Committed receipt validation](review/2026-12-01/close-application-digest-fence/review.md#validate-committed-application-receipts-before-replay)
4. Exercise partial and full reductions, duplicate native IDs, missing
   income attribution, a changed original lot, independent foreign
   state and a stale receipt digest. Add a case with positive gross realized PnL
   and negative cash after reconciled fees and funding. Compare the inventory pair and
   retained result after process loss before publication and after the
   application transaction commits. For incomplete economics, keep the
   unresolved application inspectable while retaining owned reduction
   and Stop controls.
   [Owned recovery authorities](CAPITAL_PROTECTION_ARCHITECTURE.md)
5. Verify the supported installed package against the original enrolled
   directory on the intended host. Bind the pinned transport, configured
   account scope and independent native fee and cash observations. Record
   the observed open inventory, retained obligations and authority epoch
   before any separate rearm decision.
   [Terminal operator procedures](RUNTIME_CONTROL_STORAGE.md)

#### Cumulative lot and funding acceptance

1. Build an inspection fixture from one original USD-M opening and two
   sequential reductions on the same one-way lot. Use the enrolled scope,
   symbol, side, original opening request digest and native opening order
   ID as the lot identity. Bind each reduction to its own request and
   terminal recovery digest. Retain any intervening zero-fill attempts.
   `futures_lot_history` compares these local terminal receipts and
   reports exact residual original amounts when the chain agrees.
   [Retained lot verification](review/2026-12-01/usdm-terminal-cash-evidence/review.md#reconcile-the-local-terminal-lot-history)
2. Reconstruct the quantity before each reduction from the original
   executed quantity less preceding applied terminal fills. Verify that
   the reduction's lot and order quantity agree with the reconstructed
   inventory before assigning any opening basis. Keep the original native
   quantity and quote amount, applied quantity and per-asset commission
   allocations exact. An original quantity of `0.003` reduced by
   `0.002` and then `0.001` consumes exactly two-thirds and one-third of
   each opening amount, leaves zero residual and recognizes each closing
   fee once. Exercise the same conservation rule when the first reduction
   ends canceled after a partial fill or is preceded by a zero-fill order.
3. Treat a recorded legacy acknowledgement without the original terminal
   and applied receipts as an unresolved gap in the allocation chain.
   Test conflicting original lot identity, overlapping native trade IDs
   and a second close that exceeds the remaining quantity. Keep the
   individual terminal observations available for review when the
   cumulative evidence is incomplete.
4. Test funding attribution independently of trade-linked fees and PnL.
   The version 3 income report compares same-symbol funding times with
   retained local fills and reports the local quantity between boundaries.
   Use that evidence alongside the account's owned exposure at settlement.
   Exercise timestamps between opening fills, exactly at a fill, and after
   the last opening fill before its terminal update.
   [Local funding timing](review/2026-12-01/usdm-terminal-cash-evidence/review.md#include-retained-opening-fills)
   Binance documents a balance-only funding update with the symbol for
   crossed margin and an additional affected position for isolated margin.
   Use a covered interval with independent evidence of the economic
   owner and quantity at settlement. An account balance update confirms a
   movement at the account scope. Require a separate lot binding before
   assigning it, including an explicit check for an overlapping
   independently owned position. Treat a gap across a reconnect or
   missing coverage as unresolved. Key each covered funding movement by
   enrolled scope, income type and native transaction ID. Carry an
   assigned movement forward so that a later reduction cannot claim it
   again.
   [Binance USD-M balance and position updates](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/user-data-streams#event-balance-and-position-update)
5. Replay both reductions under ownerless Stop and change the previous
   allocation or the supplied cash file between inspection and the
   writer transaction. Verify the changed input preserves the pending
   intent and position pair. Repeat the accepted case with process loss
   before commit and between commit and projection publication. A retry
   must return the original application receipt without assigning either
   order or its funding twice.
   [Existing close application transaction](../src/simple_ai_trading/binance_close_application.py)

### Paper close projection recovery

1. Retain the broker journal and current position pair when a paper fill
   exists and its position update is unavailable. After the original writer
   exits, run `simple-ai-trading positions --data-dir "$profile" --paper-recovery spot`
   or select `futures` for the futures paper profile. Retain the exact
   position-pair digest, original opening intent, child close intent,
   committed event hash, quantity and occurrence timestamp from the JSON
   report. [Paper recovery report](RUNTIME_CONTROL_STORAGE.md#inspect-a-retained-paper-close)
2. Compare the journal's remaining inventory to the original lot and
   previously recorded close quantities. Require the child intent's
   original venue, symbol, side, quantity and native fee unit before
   reconstructing the aggregate. Keep the report unresolved when more than
   one retained fill could explain the discrepancy.
   Change the local entry price or fee while retaining the same owned
   quantity. Verify ordinary and recovered paper closes both require
   the original journal's entry price and proportional remaining fee.
   [Opening basis verification](review/2026-12-02/runtime-architecture/review.md#qualify-the-retained-binance-paper-opening-basis)
3. Use `recover-paper-close --apply` under paper Stop with the reviewed child
   intent and both SHA-256 digests. The paired writer checks the open and
   closed bytes again before replacing them. Reapplying the same intent and
   evidence verifies the recorded accounting before returning the receipt.
   Refresh the report between distinct lots or after the paper Stop marker
   changes. Recovery holds the observed Stop interlock through paired
   publication and refreshes feedback afterward.
   [Application procedure](RUNTIME_CONTROL_STORAGE.md#apply-a-reviewed-paper-close)
   [Paper receipt verification](review/2026-12-02/runtime-architecture/review.md#verify-paper-close-accounting-on-retry)
   [Paper Stop verification](review/2026-12-02/runtime-architecture/review.md#hold-the-paper-stop-marker-through-close-recovery)
4. Repeat installed-profile acceptance on the supported Windows host. Check
   zero, partial and full paper fills, misplaced or incomplete projections,
   concurrent inventory changes and interruption after durable application.
   Race local Stop against Pause, Resume and worker startup from separate
   installed processes. Verify the retained marker and position pair before
   checking the user-facing result. Interrupt a paper proposal during inference
   and during its book read. Confirm that Pause, Resume, Stop and a lost marker
   produce the expected result and do not leave a new unadmitted intent. Check
   the next proposal after Resume and observe the final owned reductions.
   Include the old and new installed package in a controlled upgrade, with
   the old writer exited before using the profile.
   [Paper admission checks](review/2026-12-02/runtime-architecture/review.md#binance-paper-admission-and-bounded-local-markers)
   Confirm that reapplication preserves one receipt and adds zero new broker
   requests. Reconcile any remaining signed obligations through their
   original execution scope.
   [Paper execution journal](../src/simple_ai_trading/paper_execution.py) · [Position transactions](../src/simple_ai_trading/position_transactions.py)

## 5. Qualify evidence and models

1. Select an eligible financial question by its first unresolved condition.
   Document the feasible comparator, matched cash horizon, capital and the
   smallest outcome that advances or closes the question. Prefer a
   source-complete optimistic rejection when it answers the decision.
2. Admit source identity, timestamp and availability, units, native costs,
   quantity, funding or settlement terms, quality and missingness before
   constructing labels. Preserve existing immutable research receipts and
   original test evidence.
3. Use the same terminal ledger for repeated runs of the same symbol, market
   and objective. V2 reserves the raw candle suffix before evaluation and
   includes its label tail. Earlier feature warmup remains in the development
   prefix. Retain historical V1 receipts and exclude their recorded scored
   timestamps when choosing new terminal periods. Use independently dated
   source evidence if a historical run's wider terminal bounds are needed.
   Check retained model evidence against its original ledger. Repeat with a
   missing database and a held rollback-journal writer. A missing ledger
   blocks readiness without creating a profile. Verify that inspecting a
   legacy ledger preserves its original bytes.
   [Ledger inspection procedure](review/2026-12-04/terminal-ledger-inspection/review.md)
   Verify exact integer scored timestamps and counts through the ledger, model
   readiness, financial sanity and local AI review. Exercise fractional bounds,
   text timestamps, boolean counts and values outside SQLite's signed 64-bit
   integer range. Invalid evidence must block before a reservation is written
   or an AI provider is contacted.
   [Integer evidence verification](review/2026-12-04/terminal-ledger-inspection/review.md#exact-scored-timestamps-and-counts)
   Require the terminal result to record an integer zero liquidation count
   and a boolean false liquidation flag. Exercise missing counts and wrong
   types against readiness, financial checks and AI review.
   [Liquidation evidence verification](review/2026-12-04/terminal-ledger-inspection/review.md#explicit-terminal-liquidation-evidence)
   Require a finite, positive numeric terminal score and realized PnL.
   Generate matching receipt fingerprints for test results containing text,
   a boolean, or a value outside the finite float range. The acceptance
   checks must reject those values before provider requests.
   [Terminal economics verification](review/2026-12-04/terminal-ledger-inspection/review.md#finite-terminal-score-and-realized-pnl)
4. Compare a simple economic baseline and any proposed model using the same
   qualified causal inputs and roles. Use after-cost cash, risk, drawdown,
   capacity, abstention, calibration and tail uncertainty. Freeze outcome-
   sensitive choices before scoring the final role.
   Verify selection-risk evidence through Model Lab, readiness, financial
   checks and AI review. Require a positive integer trial count, finite
   positive scores, and a deflated score bounded by the selected score.
   [Selection-risk evidence](review/2026-12-04/selection-risk-evidence/review.md)
   Reconcile recorded candidate counts with effective trials. For reports
   with a recorded development score, check the selected and deflated scores
   against the recorded trial penalty and terminal cap.
   [Recorded score details](review/2026-12-04/selection-risk-evidence/review.md#recorded-trials-and-terminal-score-caps)
   Verify the saved model's candidate count, label and score through the
   ordinary model loader and readiness check. Required candidate search
   needs an integer count, a text label and a finite numeric score.
   [Candidate search metadata](review/2026-12-04/selection-risk-evidence/review.md#candidate-search-metadata-in-saved-models)
   Load a saved model with an invalid JSON root or feature dimension.
   Verify the loader reports the rejected field and the backtest command
   identifies its neutral fallback. Load the same valid model with exact
   legacy dimension encodings and verify its feature contract.
   [Model artifact header verification](review/2026-12-04/market-coverage-evidence/review.md#validate-the-model-artifact-header)
   Supply invalid UTF-8 bytes and truncated JSON. Verify the panel warns,
   publishes a neutral report and leaves the original artifact intact.
   The CLI backtest, chart and evaluation should return a model error
   without writing a result for the malformed model.
   [Corrupt model verification](review/2026-12-04/market-coverage-evidence/review.md#handle-corrupt-model-files-through-ordinary-replay)
   Try nonfinite weights, bias and feature statistics in standalone models
   and ensembles. Verify the loader reports the rejected field before any
   score is produced. Check that finite legacy values produce the same score.
   [Linear model parameter verification](review/2026-12-04/market-coverage-evidence/review.md#validate-the-saved-linear-model-parameters)
   Load finite parameters that overflow during CPU scoring. Verify
   standalone and ensemble inference raise a score diagnostic, and the
   candle panel leaves its report directory absent.
   [CPU score verification](review/2026-12-04/market-coverage-evidence/review.md#reject-nonfinite-computed-cpu-scores)
   Load nonfinite hybrid weights and run a blend with individually finite
   weights that overflow when added. Check the relevant diagnostic and
   compare ordinary finite proportions with their expected probability.
   [Hybrid weight verification](review/2026-12-04/market-coverage-evidence/review.md#require-finite-hybrid-weights-and-blends)
   Apply an artifact with a fractional daily trade limit to a backtest
   with an existing operator limit. Verify the operator limit remains in
   effect. Repeat with saved risk and fee values outside the float range
   and confirm the configured values reach the simulator.
   [Saved override verification](review/2026-12-04/market-coverage-evidence/review.md#keep-configured-settings-when-saved-numbers-are-invalid)
   Compare standard models with equal dimensions and different feature
   signatures. Verify the panel rejects the mismatched model. Reconstruct
   an advanced candidate with a non-default label horizon and compare its
   row count with the training configuration. Check the diagnostic for
   an advanced model that requires aggregate trades.
   [Panel feature verification](review/2026-12-04/market-coverage-evidence/review.md#bind-backtest-rows-to-saved-model-features)
   For signed startup, exercise candle and L2 replay evidence with integer
   counts and finite timing metrics. Confirm the readiness report blocks
   fractional gaps, coverage above one and malformed warning lists.
   [Saved coverage evidence](DATA_PROVENANCE_POLICY.md#saved-model-coverage-evidence)
   Pass a malformed candle count, coverage fraction and gap count through
   Model Lab's financial check. Verify AI review reports those field paths
   before provider preflight.
   [Model Lab coverage acceptance](review/2026-12-04/market-coverage-evidence/review.md#model-lab-and-ai-review)
   Submit otherwise eligible evidence that exceeds the complete review
   prompt's character limit. Verify the review writes a blocked result,
   binds the original report digest and performs zero provider checks.
   [AI prompt size admission](review/2026-12-04/selection-risk-evidence/review.md#check-review-prompt-size-before-provider-preflight)
   Reproduce a bounded candle window with missing bars at both edges.
   Check its reported gap count, distinct-candle fraction and window clock.
   Include a duplicate close and an empty window.
   [Bounded candle verification](review/2026-12-04/market-coverage-evidence/review.md#bounded-candle-windows)
   Estimate a Spot `1s` backtest window spanning 5.750 seconds. Verify the
   panel shows five complete periods and the USD-M product rejects `1s`.
   [Planning verification](review/2026-12-04/market-coverage-evidence/review.md#estimate-backtest-candles-at-the-native-cadence)
   Select a calendar date with a close in its final millisecond and
   repeat with an offset-equivalent datetime. Verify a reversed window
   reads no candles. Save two runs with the same finish time and confirm
   both remain readable in the local catalog.
   [Backtest window and report verification](review/2026-12-04/market-coverage-evidence/review.md#qualify-backtest-windows-and-publish-each-report)
   Supply nonfinite starting cash and a synthetic nonfinite result.
   Verify input admission and report serialization reject the respective
   case before writing a report.
   [Finite report verification](review/2026-12-04/market-coverage-evidence/review.md#require-finite-values-in-backtest-reports)
   Repeat through the CLI backtest and chart. Verify an invalid starting
   balance prevents data loading, and a nonfinite result prevents either
   output from being published. Inject a chart replacement failure and
   verify the previous SVG remains byte-identical.
   [Replay output verification](review/2026-12-04/market-coverage-evidence/review.md#validate-and-publish-backtest-reports)
   Compare the JSON and chart commands with empty, malformed and
   ordinary inputs. Record their usual exit codes and diagnostics.
   Publish two timestamped CLI reports with a fixed clock and verify
   both remain readable in their original directory.
   [CLI replay and report verification](review/2026-12-04/market-coverage-evidence/review.md#share-cli-replay-preparation-and-retain-each-report)
   Reuse the known evaluation span when scoring threshold candidates.
   Verify unchanged scores and risk-gated activity decisions, including
   when the span comes from result timestamps.
   [Candidate activity verification](review/2026-12-04/market-coverage-evidence/review.md#score-threshold-candidates-using-the-known-evaluation-span)
   Remove one report during the recent-artifacts scan. Confirm the
   operator can still inspect the retained report and a file that
   disappears before preview receives its ordinary unreadable result.
   [Recent report verification](review/2026-12-02/runtime-architecture/review.md#read-recent-report-metadata-in-one-observation)
   Run the README's bounded CPU command and select an unavailable model
   in a second run. Confirm the fallback warning and the report's model
   flag. Verify the candidate archives contain the revised README.
   [Backtest quick-start verification](review/2026-12-04/market-coverage-evidence/review.md#identify-the-neutral-backtest-fallback-in-the-cli)
   Place an invalid candle between valid local JSON rows. Verify both
   candle readers discard it and the panel counts a gap in its otherwise
   continuous series.
   [Local candle integrity verification](review/2026-12-04/market-coverage-evidence/review.md#exclude-inconsistent-local-candles-from-coverage)
   Report a one-minute series with a fifteen-minute interval. Verify the
   spacing warning appears with the measured coverage and gap count.
   Repeat with the correct interval and inspect the same report fields.
   [Spacing verification](review/2026-12-04/market-coverage-evidence/review.md#report-candle-spacing-below-the-interval-tolerance)
   Repeat with a duplicate close field followed by a valid close, and
   with a negative trade count. Verify the panel reports one gap in each
   series and both file loaders keep the valid neighboring records.
   [JSON candle field verification](review/2026-12-04/market-coverage-evidence/review.md#qualify-json-candle-fields-before-retaining-the-record)
   Give the CLI backtest, chart and panel a file with one repeated
   candle open and one still-forming candle. Verify the replay and its
   coverage retain the same closed series. A close exactly at panel
   start remains eligible.
   [Closed population verification](review/2026-12-04/market-coverage-evidence/review.md#report-the-closed-candle-population-used-for-replay)
   Compare labeled feature rows before and after the shared validation
   refactor. Verify a later malformed duplicate leaves the valid row
   intact and a valid correction is retained. Compare the standard and
   compatibility feature calls with the same window and threshold.
   [Feature preparation verification](review/2026-12-04/market-coverage-evidence/review.md#reuse-candle-admission-during-feature-preparation)
   Compare labeled and inference CPU rows across the same candle
   series. Verify their feature order, native activity fields and
   close clocks match the previous implementation.
   [CPU row verification](review/2026-12-04/market-coverage-evidence/review.md#reuse-native-market-fields-in-cpu-feature-rows)
   Tune with an offset datetime and an epoch millisecond bound. Verify
   the inclusive candle-open selection. Submit an invalid local input
   and confirm the command exits before any futures leverage lookup.
   [Tuning window verification](review/2026-12-04/market-coverage-evidence/review.md#qualify-tuning-windows-before-the-leverage-lookup)
   Tune a two-step grid and verify one fit produces all 32 candidate
   replays. Compare each replay and the selected settings with the
   previous CPU command.
   [Tuning fit verification](review/2026-12-04/market-coverage-evidence/review.md#reuse-the-fitted-model-across-the-tuning-grid)
   Count probability evaluations across the same grid and compare the
   replay inputs. Verify each evaluation row is scored once and all
   candidates reuse the window's regime and liquidity data.
   [Replay input verification](review/2026-12-04/market-coverage-evidence/review.md#reuse-prepared-inputs-across-tuning-replays)
   Submit NaN, infinity and finite endpoints whose grid calculation
   overflows. Verify each request exits before a leverage lookup or fit.
   Compare the valid grid's candidate order, replays and selected settings.
   [Tuning grid verification](review/2026-12-04/market-coverage-evidence/review.md#validate-and-enumerate-the-tuning-grid)
   Add a still-forming candle to a rolling lookback and verify
   the window ends at the latest valid close. Request grid ranges
   that meet the same execution limits and verify each distinct
   strategy replays once in first-occurrence order.
   [Distinct tuning replay verification](review/2026-12-04/market-coverage-evidence/review.md#tune-closed-history-and-distinct-execution-settings)
   Add future and late-ingested book rows to an execution database.
   Verify the backtest uses the last available book and a read-only
   diagnostic leaves older schemas unchanged.
   [Execution profile verification](review/2026-12-04/market-coverage-evidence/review.md#read-execution-profiles-at-the-observation-time)
   Replace the retained spread, depth or exact clock with an invalid
   value. Verify the execution profile is unavailable and the report
   names the evidence failure.
   [Retained book verification](review/2026-12-04/market-coverage-evidence/review.md#qualify-retained-book-clocks-and-execution-amounts)
   Reproduce a missing February in a monthly candle series. Check bounded
   windows on the open and close clocks, including a leap year and a local
   file that records each close at the next open.
   [Monthly calendar verification](review/2026-12-04/market-coverage-evidence/review.md#utc-monthly-candles)
   Repeat open-time boundary checks against SQLite before training. Include
   partial fixed-cadence edges and a bounded monthly request with zero
   eligible opens. [SQLite health verification](review/2026-12-04/market-coverage-evidence/review.md#sqlite-history-health)
   Insert a fractional clock between exact window bounds using a
   synthetic legacy writer. Verify coverage exits two and an exact
   legacy text trade count survives decoding.
   [SQLite decoding verification](review/2026-12-04/market-coverage-evidence/review.md#read-exact-sqlite-candle-clocks-and-trade-counts)
   Select a valid and an invalid series on the same connection. Confirm
   explicit selection and automatic discovery preserve the healthy report
   and leave the aggregate blocked.
   [Symbol health verification](review/2026-12-04/market-coverage-evidence/review.md#keep-market-health-results-for-unaffected-symbols)
   Count the sessions across a repeated foreground sync. Fail secondary
   session creation and a SQLite operation, then verify every created
   session closes. Test an unsupported export interval and a failed
   output write.
   [Market client lifecycle](review/2026-12-04/market-coverage-evidence/review.md#release-public-market-data-sessions-after-each-command)
   Commit a gap-filling row from another SQLite connection immediately
   before and immediately after the cursor opens. Verify that every value
   in each health report comes from the same view.
   [Snapshot verification](review/2026-12-04/market-coverage-evidence/review.md#read-coverage-from-one-sqlite-snapshot)
   Complete an archive on a second SQLite connection during the health read.
   Confirm the operator command and optimization bind row counts and checksum
   receipts to the same snapshot. Observe the commit on the next health read.
   [Archive receipt snapshot](review/2026-12-04/market-coverage-evidence/review.md#read-coverage-and-archive-receipts-together)
   Finish ZIP verification and interrupt ingestion. Check that the CLI and
   optimizer both block under a required checksum policy. Complete another
   verified archive with candles and confirm the eligible receipt count.
   [Archive completion verification](review/2026-12-04/market-coverage-evidence/review.md#require-a-completed-verified-archive)
   Verify both health routes accept agreeing ZIP and sidecar SHA-256
   digests and reject inconsistent digests in a completed receipt.
   [Digest admission verification](review/2026-12-04/market-coverage-evidence/review.md#match-archive-checksums-at-admission)
   Recheck byte-identical verified history and confirm zero changed rows
   while strict health retains its eligible count. Verify a legacy receipt
   migrates and an archive with zero validated rows stays ineligible.
   [Archive replay verification](review/2026-12-04/market-coverage-evidence/review.md#preserve-validated-evidence-on-archive-replay)
   Retry a previously unverified archive under `--require-checksum` and
   verify the sidecar before admitting the result. Reuse an existing matched
   receipt, then request the URL with a conflicting series and verify the
   retained receipt is unchanged.
   [Verified reuse checks](review/2026-12-04/market-coverage-evidence/review.md#reuse-a-verified-archive-receipt)
   Enroll the same archive URL on a second SQLite connection during the
   initial lookup. Verify a conflicting symbol or period stops before a
   download and retains the completed receipt.
   [Concurrent archive scope verification](review/2026-12-04/market-coverage-evidence/review.md#bind-archive-scope-at-the-sqlite-write)
   Request a canonical archive with a different series, product or
   invalid date in a fresh store. Confirm no download or enrollment occurs.
   List and ingest a monthly `1mo` ZIP into the `1M` series.
   [Canonical archive verification](review/2026-12-04/market-coverage-evidence/review.md#validate-canonical-archive-paths)
   Replace values from a verified native kline ZIP in one bounded window
   through the normal writer and an older SQL writer. Check that the
   selected window loses its row-level proof and unchanged rows elsewhere
   still qualify. Verify an incomplete attempt cannot qualify a written
   prefix and opening the previous schema preserves its candles.
   [Native candle verification](review/2026-12-04/market-coverage-evidence/review.md#verify-current-native-archive-candles)
   Compare `data-health` and optimization with the same inclusive UTC
   candle-open bounds. Confirm the archive checksum counts follow the
   selected dates and current native ZIP links follow the selected rows.
   [Bounded diagnostic verification](review/2026-12-02/runtime-architecture/review.md#use-one-window-for-market-health-and-archive-receipts)
   Commit a candle for the second selected symbol during a multi-symbol
   health report. Verify both results use the original read view and
   repeated selections produce a single row per symbol.
   [Multi-symbol snapshot verification](review/2026-12-02/runtime-architecture/review.md#read-selected-market-series-from-one-snapshot)
   Check an undecodable raw observation through the installed store
   API and a damaged cached budget through the installed CLI.
   Verify the original SQLite file digest is preserved.
   [Retained snapshot decoding](review/2026-12-02/runtime-architecture/review.md#decode-retained-market-observations-at-one-boundary)
   Verify that offset-equivalent ISO bounds select the same exact
   milliseconds. Exercise fractional seconds near the calendar limit
   and confirm a malformed or reversed window fails before the
   optimization tool creates its startup artifacts.
   [UTC evidence verification](review/2026-12-02/runtime-architecture/review.md#keep-utc-evidence-windows-exact)
   Select absent, legacy and unreadable candle databases from training
   and Model Lab. Check the original file bytes, missing-row count and
   per-symbol diagnostic. Confirm a declined download creates no path.
   [Read-only training verification](review/2026-12-04/market-coverage-evidence/review.md#read-training-and-model-lab-inputs-without-migrating-storage)
   Repeat optimization admission with absent storage and a legacy
   candles-only database. Verify accurate missing slots, the blocked
   unavailable result and identical existing database bytes.
   [Read-only optimization verification](review/2026-12-02/runtime-architecture/review.md#inspect-optimization-coverage-without-database-writes)
   Read legacy candle fields and current raw and bucketed trade data
   through the prefilled loaders. Verify absent storage stays absent.
   Commit a candle immediately after a backfill read and confirm the
   earlier result and its coverage still describe the returned rows.
   [Read-only optimization inputs](review/2026-12-02/runtime-architecture/review.md#read-prefilled-optimization-inputs-without-initializing-storage)
   Replace an archived candle between the health verdict and the
   round's candle read. Verify fitting receives the qualified candle
   and a later check sees the replacement without its old archive link.
   [Optimization admission snapshot](review/2026-12-02/runtime-architecture/review.md#fit-the-candles-qualified-by-optimization-admission)
   Replace an aggregate trade during the same round. Check that
   fitting receives the earlier bucket with the earlier candle.
   Rehearse an allowed backfill with a populated local tape table and verify
   the retained bucket is available after synchronization.
   [Trade tape snapshot verification](review/2026-12-02/runtime-architecture/review.md#keep-prefilled-trade-buckets-in-the-candle-snapshot)
   Audit an older receipt with matching ZIP and sidecar digests and a
   conflicting canonical path. Verify strict health blocks and a checksum
   status audit still displays the stored ZIP verification result.
   [Retained receipt verification](review/2026-12-04/market-coverage-evidence/review.md#recheck-retained-canonical-receipts)
   Replace an import with a same-scope attempt during its download and
   immediately before completion. Compare the retained raw trades,
   candles and receipt against the replacement's recorded bytes.
   [Import ownership verification](review/2026-12-04/market-coverage-evidence/review.md#bind-archive-batches-to-the-current-import-attempt)
   Ingest representative archive rows with a high trade ID, a microsecond
   timestamp and a malformed count. Check exact stored identity and confirm
   fractional counts and nonfinite trade values are rejected.
   [Exact archive numbers](review/2026-12-04/market-coverage-evidence/review.md#preserve-exact-trade-ids-and-counts)
   Place a malformed trade inside a checksum-matched archive. Confirm the
   failed receipt identifies the row and the importer preserves committed
   valid chunks. Verify genuine idle intervals still produce carry-forward
   candles in a valid archive.
   [Aggregate trade validation](review/2026-12-04/market-coverage-evidence/review.md#reject-malformed-aggregate-trades-before-gap-filling)
   Place a malformed candle inside a checksum-matched native kline ZIP.
   Verify that the receipt identifies its member and row, committed
   valid chunks survive, and strict health excludes the failed attempt.
   [Native kline row validation](review/2026-12-04/market-coverage-evidence/review.md#reject-malformed-native-kline-records-before-completion)
   Repeat direct candle storage with invalid fields and with a SQLite
   failure during the second row. Verify that both reject the batch and
   a valid retry on the same connection retains only its intended rows.
   [Atomic candle write verification](review/2026-12-04/market-coverage-evidence/review.md#validate-and-commit-candle-batches-atomically)
   Replace an aggregate trade's maker or best-match flag with unrecognized
   text. Verify the record cannot alter inferred taker volume.
   [Aggregate flag verification](review/2026-12-04/market-coverage-evidence/review.md#decode-aggregate-trade-flags-explicitly)
   Insert a direct aggregate-trade batch containing a fractional identity,
   an overflowing notional or ambiguous side flags. Verify validation
   rejects the whole batch. Replay valid rows and compare the retained
   exact IDs, update counts and taker totals.
   [Aggregate store verification](review/2026-12-04/market-coverage-evidence/review.md#validate-aggregate-trades-before-storage)
   Rehearse incremental sync with a partially populated database and verify
   the latest-open query uses the requested series and its existing index.
   [Incremental lookup verification](review/2026-12-04/market-coverage-evidence/review.md#read-the-latest-open-through-the-series-index)
   Import a checksum-matched ZIP whose candle open or aggregate trade time
   falls outside the stated UTC archive period. Confirm the conflicting row
   never reaches SQLite and the archive receipt records the failed import.
   [Archive period verification](review/2026-12-04/market-coverage-evidence/review.md#bind-archive-rows-to-their-utc-period)
   Retry a legacy verified receipt with an empty period. Confirm a dated
   filename supplies the period, the ZIP is verified again and a bounded
   health check recognizes the resulting receipt.
   [Archive date verification](review/2026-12-04/market-coverage-evidence/review.md#retain-the-period-from-a-dated-archive)
   Pass exact integer clocks and counts through REST klines, archive parsing
   and snapshot storage. Exercise the fallback for a malformed preferred
   snapshot clock. [Market timestamp verification](review/2026-12-04/market-coverage-evidence/review.md#read-exact-rest-candle-and-snapshot-clocks)
   Write raw, normalized and rate-limit snapshots using malformed explicit
   clocks. Check that each write fails before changing the store. Exercise
   boolean book quotes, missing fields and valid extreme finite values.
   [Snapshot write verification](review/2026-12-04/market-coverage-evidence/review.md#validate-snapshot-clocks-at-storage)
   Rehearse a malformed candle beside a valid duplicate. Check that the
   retained series keeps the valid row through normalization and storage.
   [Candle field verification](review/2026-12-04/market-coverage-evidence/review.md#validate-native-candle-fields-before-storage)
   Load legacy and full candle JSON through backtesting, evaluation and
   training. Confirm native fields round-trip with exact counts and malformed
   clocks and amounts are excluded.
   [Local candle verification](review/2026-12-04/market-coverage-evidence/review.md#decode-local-candle-files-consistently)
   Export closed candles across pages containing invalid duplicates and
   open intervals. Reload the JSON and compare full native records. Verify
   each change to the request cursor moves backward.
   [Candle export verification](review/2026-12-04/market-coverage-evidence/review.md#export-closed-candles-with-native-fields)
   Replay full and legacy public kline responses and check decoded prices
   and volumes. Verify present malformed amounts produce
   field-specific errors before storage or feature preparation.
   [REST amount verification](review/2026-12-04/market-coverage-evidence/review.md#require-finite-rest-candle-amounts)
   Insert a missing candle on a second SQLite connection after a training
   selection. Confirm the first load warns about the retained gap and the
   next load returns the filled series with complete coverage.
   [Training selection verification](review/2026-12-04/market-coverage-evidence/review.md#measure-the-sqlite-training-selection)
   Audit an incomplete series with an explicit zero coverage floor and
   its matching gap allowance. Verify both readers reject nonfinite floors
   before opening the database.
   [Coverage threshold verification](review/2026-12-04/market-coverage-evidence/review.md#honor-explicit-market-coverage-thresholds)
   Replay overlapping pages through Model Lab full-history training.
   Verify invalid duplicates leave earlier valid candles available and the
   retained coverage matches the series passed to training.
   [Model Lab pagination verification](review/2026-12-04/market-coverage-evidence/review.md#share-closed-candle-pagination-with-model-lab)
   Repeat with a recent-candle limit and a still-open latest interval.
   Verify the older closed candle fills the limit and the exchange
   request caps match the selected market.
   [Recent Model Lab verification](review/2026-12-04/market-coverage-evidence/review.md#prepare-closed-candles-for-recent-model-lab-runs)
   Rehearse incremental monthly sync across common and leap Februaries
   and across a year boundary. Verify the request starts at the next UTC
   monthly open and the resulting series reports full coverage.
   [Monthly sync verification](review/2026-12-04/market-coverage-evidence/review.md#advance-monthly-sync-to-the-next-utc-open)
   Replay a revised older candle in an incremental response. Verify the
   retained candle remains readable with its original values. Repeat
   with one destination for the PID and log, and check startup fails
   before launching a child.
   [Incremental and background verification](review/2026-12-04/market-coverage-evidence/review.md#preserve-prior-candles-and-separate-background-output-paths)
   Return a partially overlapping SQLite backfill page, then an entirely
   out-of-range page. Check the row budget, retained data and operator
   warning against the requested bounds.
   [Backfill page verification](review/2026-12-04/market-coverage-evidence/review.md#bound-sqlite-backfill-pages-to-their-requests)
   Repeat candle export and SQLite backfill with a negative opening clock.
   Verify the earliest usable opening advances the request. Supply a
   page with unusable clocks only and check the SQLite diagnostic.
   [Candle cursor verification](review/2026-12-04/market-coverage-evidence/review.md#advance-candle-pages-with-valid-open-clocks)
   Fail the PID receipt write after a background data sync launches.
   Verify the child exits, the error is visible and a failed cleanup
   reports the owned child PID. Repeat with the installed Windows CLI.
   [Background data-sync verification](review/2026-12-04/market-coverage-evidence/review.md#publish-the-background-data-sync-pid-or-reap-the-child)
   Check the installed candle fetch without numerical handlers, including
   unknown saved markets and failed client requests. Validate derived
   receipts and reject unrepresentable trade-bucket aggregates without
   rewriting the retained tape. Verify exact derivatives clocks, signed
   reference values, and observed funding cadence through both storage
   and read interfaces.
   [Standalone candle fetch](review/2026-12-02/runtime-architecture/review.md#run-candle-fetch-without-the-numerical-cli) · [Finite sync receipts](review/2026-12-02/runtime-architecture/review.md#keep-derived-market-data-receipts-finite) · [Aggregate bucket validation](review/2026-12-02/runtime-architecture/review.md#reject-unrepresentable-aggregate-trade-bucket-totals) · [Derivatives storage](review/2026-12-02/runtime-architecture/review.md#validate-derivatives-observations-at-storage-and-read-boundaries)
   Publish a capture catalog through two competing writers. Verify
   exact replay is unchanged and a conflicting manifest retains the
   first publication. Damage the latest retained manifest or one of its
   indexed fields, then check both read-only queries report unavailable
   while preserving the original. Exercise an aggregate archive with an
   unrepresentable derived second and verify the committed receipt
   remains an error.
   [Capture catalog publication](review/2026-12-02/runtime-architecture/review.md#publish-an-immutable-market-capture-catalog-atomically) · [Catalog inspection](review/2026-12-02/runtime-architecture/review.md#read-market-captures-against-their-original-manifest) · [Archive aggregate validation](review/2026-12-02/runtime-architecture/review.md#reject-an-unrepresentable-aggregate-archive-candle)
   Exercise the installed archive planner with a fresh listing, missing or
   invalid sizes, repeated pagination and a positive byte cap. Verify the
   plan-only inspection remains available and a bounded download stops
   before ingestion. Test explicit zero cap, path aliases, client teardown,
   storage failure and local health without archive ingestion imports.
   [Archive planner](review/2026-12-02/runtime-architecture/review.md#isolate-and-validate-public-archive-synchronization) · [Size observations](review/2026-12-02/runtime-architecture/review.md#require-complete-archive-size-observations-for-a-bounded-download) · [Metadata isolation](review/2026-12-02/runtime-architecture/review.md#separate-archive-metadata-from-ingestion)
   Rehearse tick archive planning with exact ZIP and checksum sizes,
   invalid caps, output aliases and publication failures. Inspect two
   symbols in one read-only corpus snapshot, then repeat with missing
   storage and a failed certificate. Verify warehouse bytes are unchanged
   and every audit report is separate from the owned database files.
   [Tick planning](review/2026-12-02/runtime-architecture/review.md#isolate-tick-archive-planning-and-qualify-warehouse-outputs) · [Read-only corpus audit](review/2026-12-02/runtime-architecture/review.md#inspect-the-tick-corpus-through-one-read-only-warehouse-snapshot)
   Run the local readiness audit on uniformly missing candles, UTC
   monthly gaps, incompatible intervals, unavailable configuration and a
   non-finite feature difference. Verify one full-history computation
   and an independent tail. Qualify the retained capture path with
   invalid bounds, missing conversion support, failing raw writers,
   a failing transport teardown and a failed catalog write.
   [Local readiness](review/2026-12-02/runtime-architecture/review.md#use-configured-candle-cadence-and-one-full-history-readiness-calculation) · [Capture lifecycle](review/2026-12-02/runtime-architecture/review.md#retain-public-capture-failures-and-independently-close-owned-resources)
   Supply a local file containing valid and malformed candle rows.
   Preserve the original and reject silently reduced readiness inputs.
   Qualify local doctor with absent data, an incompatible saved model,
   insufficient compatible rows, finite drift diagnostics and the
   recognized advanced signature. Reject invalid persisted probability
   metrics without replacing their original files.
   [Strict candle input](review/2026-12-02/runtime-architecture/review.md#reject-silently-dropped-local-candle-rows-in-readiness-commands) · [Local doctor](review/2026-12-02/runtime-architecture/review.md#separate-local-doctor-from-numerical-execution-and-verify-compatible-rows) · [Saved metrics](review/2026-12-02/runtime-architecture/review.md#preserve-native-types-in-saved-probability-evidence)
   Inspect the local report with the numerical handlers unavailable,
   equal artifact modification times and a file above its display budget.
   Reuse one selected profile for dashboard and readiness. Compare
   repeated advanced signature resolution against the exact parser.
   Qualify market universe selection with malformed native trade counts,
   unavailable books, empty listings and failure during client ownership.
   [Local report](review/2026-12-02/runtime-architecture/review.md#render-one-local-operator-profile-with-bounded-artifact-previews) · [Compatibility cache](review/2026-12-02/runtime-architecture/review.md#cache-only-immutable-advanced-feature-compatibility-contracts) · [Universe observations](review/2026-12-02/runtime-architecture/review.md#keep-market-universe-observations-exact-and-separately-available)
   Verify the current search guard records an available, passing two-panel
   diagnostic. Its measured fraction must stay within the recorded limit,
   which caps at 0.50. Confirm any historical skip matches the original
   producer's format before accepting the archived report.
   [Overfit diagnostics](review/2026-12-04/selection-risk-evidence/review.md#overfit-diagnostics)
   Reconcile the observed fraction with the two recorded directions,
   comparable candidate count, winner ranks and reversal verdicts.
   [Retained split evidence](review/2026-12-04/selection-risk-evidence/review.md#retained-split-evidence)
   Verify the purged walk-forward summary through Model Lab promotion,
   readiness, financial checks and AI review. Require exact fold counts,
   finite metrics, positive worst-fold score and realized PnL, and a recorded
   drawdown between zero and one.
   [Walk-forward evidence](review/2026-12-04/walk-forward-evidence/review.md)
   Reconcile any retained fold records with that summary. Verify indexes,
   chronological windows, purge gaps and the worst values derived from the
   supplied results. Rehearse a historical summary-only report and an
   original detailed report before rejecting a contradictory detail set.
   [Fold detail reconciliation](review/2026-12-04/walk-forward-evidence/review.md#retained-fold-reconciliation)
   Exercise the training gate with positive cash and a nonpositive or
   non-finite objective score. Inject a fold report failure after the backtest
   and verify the accepted count matches the retained verdicts.
   [Training gate evidence](review/2026-12-04/walk-forward-evidence/review.md#training-gate-verdicts)
5. Qualify CPU behavior and numerical parity first. On the GPU workstation,
   identify the real backend, precision and driver, then measure useful
   end-to-end throughput and decision latency under the intended load.
   Verify the CPU fallback, warmup, overload, worker termination and
   repeatability independently of any speed claim.
   For an eligible local AI successor, record the provider, artifact and
   runtime digest, prompt version, model template and structured schema.
   Test the admitted combined context, reserved generation and positive
   provider counts through fresh and persisted responses. Preserve exact
   historical prompt and receipt identities. Restart with an original audit,
   resubmit a recorded case, then verify a fresh case continues the same chain.
   Compare the number of provider calls and the retained recorded bytes.
   Verify the review worker in the
   locked base package with its training stack absent. Exercise initial startup,
   queue expiry before send, backpressure, partial replies, reaping and reuse of a
   healthy child. Qualify those checks on the supported Windows host. On the intended
   device, replay the exact-limit and rejected cases against the pinned provider, then compare
   input and output token counts and latency on matched causal cases. Require
   the same authority, abstention semantics and after-cost acceptance before
   adopting prompt compression. [Local model budget checks](review/2026-12-02/runtime-architecture/review.md#local-model-token-budgets)
6. Review shadow or paper operation with the same profile binds and
   source-clock evidence. Run two shadow workers against the same audit
   path and verify one dispatch per exact case and a coherent audit chain
   after process contention. Confirm separate profiles select separate journals.
   [Concurrent shadow audit verification](review/2026-12-02/runtime-architecture/review.md#coordinate-shadow-review-audit-writers)
   Require independent finance approval and runtime
   admission before any movement from research toward native execution.
7. Build the operator replay from a versioned receipt. Bind the available
   observation bytes and clock, model and feature identities, exact policy
   version and control generation, then the owned request, native outcome
   and application receipts. Reproduce one decision through an offline
   installed profile. Verify the replay can explain a rejected, pending and
   resolved outcome while preserving the original operator state and exposing
   missing evidence. Qualify the venues separately.

[Data and model plan](DEVELOPMENT_PLAN.md#model-01--economic-targets-and-valid-evaluation) · [Terminal ledger](../src/simple_ai_trading/terminal_holdout_ledger.py) · [Model readiness](../src/simple_ai_trading/model_readiness.py)

## 6. Finish the operator product and release evidence

1. Extract application code by verified ownership boundaries. Keep CLI parsing
   and the generated contract thin. Move tested business behavior into
   reusable handlers, then qualify normal native and terminal entry points
   and the installed base profile after each extraction.
   Launch the menu with and without ANSI support, and exercise the plain
   shell's installed dispatch while training and HTTP imports are unavailable.
   Include a malformed report beside a valid prior report. Bind the plain
   shell to the original profile, exercise Pause, Resume and Stop against it
   and verify a conflicting directory leaves both stores untouched. Check
   that a bad control command leaves the input loop running. Exercise
   completion in an interactive terminal and verify that leaving the shell
   restores the previous callback. Repeat the installed flow on the physical
   workstation.
   [Plain shell controls](RUNTIME_CONTROL_STORAGE.md#use-the-same-profile-in-the-plain-shell)
   Check the dashboard reads the visible report summaries only and
   continues to display an unreadable label for a failed decode.
   Rehearse cached-only API budget reporting with a damaged newest
   row and verify an explicit refresh skips the old cache. Include a
   nonfinite amount and compare both retained rows after the read.
   [Finite budget snapshots](review/2026-12-02/runtime-architecture/review.md#require-finite-numbers-in-saved-api-budget-samples)
   Compare typed and cached budget summaries with tied ratios and a
   retry delay. Rehearse request validation and fingerprint comparisons
   against the existing synthetic prompt cases.
   [Budget rendering verification](review/2026-12-02/runtime-architecture/review.md#reuse-serialized-api-budget-counters) · [Canonical prompt verification](review/2026-12-02/runtime-architecture/review.md#preserve-canonical-review-prompts-with-one-validation)
   [Dashboard previews](review/2026-12-02/runtime-architecture/review.md#read-only-visible-dashboard-reports) · [Budget observations](review/2026-12-02/runtime-architecture/review.md#preserve-an-unreadable-api-budget-snapshot)
   Reopen a valid marked UTF-8 report in its catalogue and dashboard.
   Replay a marked candle file and confirm the readers preserve its stored
   native fields. Simulate decoder recursion in a candle or model file.
   Verify the ordinary input diagnostic and the panel's neutral fallback.
   Start the installed configuration scope with feature construction blocked.
   Check feature order and the compatibility imports.
   Run `model-blueprint` in text and JSON with the legacy CLI and
   numerical modules unavailable. Compare the filtered metadata,
   error diagnostics and exit status with the compatibility handler.
   [Base model blueprint verification](review/2026-12-02/runtime-architecture/review.md#read-the-model-blueprint-in-the-base-installation)
   Pair a valid report with one containing structured display metadata.
   A malformed field should leave its neighbors readable. Check exact
   UTC report clocks near the supported calendar bounds. Select an
   unreadable optional model and confirm the installed command warns
   and records the neutral baseline.
   [Metadata verification](review/2026-12-02/runtime-architecture/review.md#qualify-displayed-metadata-before-formatting-retained-reports) · [Exact report clocks](review/2026-12-02/runtime-architecture/review.md#preserve-exact-utc-milliseconds-in-the-report-catalogue) · [Optional model rehearsal](review/2026-12-02/runtime-architecture/review.md#keep-the-panel-available-when-an-optional-model-cannot-be-read)
   [Local JSON verification](review/2026-12-02/runtime-architecture/review.md#read-local-json-exports-with-a-utf-8-byte-order-mark) · [Model fallback](review/2026-12-02/runtime-architecture/review.md#preserve-candle-and-model-diagnostics-when-the-decoder-stops) · [Configuration import verification](review/2026-12-02/runtime-architecture/review.md#load-feature-configuration-without-feature-construction)
2. Exercise all operator pages with intended configuration and profile
   bindings. Check clear states for stale or unavailable telemetry, pending
   recovery and logging. Verify tab order, screen reader labels, keyboard
   operation, DPI, resizing and clean shutdown. The native layout audit now
   includes a dry-run process that checks Tab, Shift+Tab and the window
   bounds from a synthetic DPI change. Repeat with physical monitors and
   assistive technology on the intended package.
   For terminal diagnostics, compare the visible activity log with
   CLI output for a success, a nonzero exit, and an exception after
   partial output. Give built-in commands an explicit text sink in
   small groups. Verify output ownership during a modal wait,
   periodic connection refresh and worker shutdown before migrating
   the next group. Also close the console while a synthetic action is
   awaiting a dialog and verify the task and streams are restored.
   [Terminal acceptance](review/2026-12-02/runtime-architecture/review.md#preserve-terminal-snapshot-and-command-diagnostics) · [Output migration research](review/2026-12-02/runtime-architecture/research.md#terminal-callback-arity-and-command-output)
   For detached sync, use separate temporary database, log and PID
   paths for the successful fixture. Try one path alias and each
   SQLite companion name. Confirm failure before a child starts
   and preservation of the original database bytes.
   [Detached output acceptance](review/2026-12-02/runtime-architecture/review.md#keep-downloader-output-separate-from-sqlite-storage)
3. Recheck supported Python and OS combinations, lock integrity, package
   dependencies and scanner coverage. Record quotas or disabled analyzers as
   evidence limits. Address findings with the smallest source-bound change
   and keep the full targeted test and coverage gates.
   [Candidate tool entry points](review/2026-12-02/release-distribution-identity/source-parity.md#candidate-tool-entry-points)
   In the Windows candidate smoke, qualify removal of the retired
   installation and final scratch tree after running the native
   application. Exercise transient and persistent file locks. Require
   the complete native CI job and later regression steps to pass.
   [Candidate cleanup verification](review/2026-12-02/release-distribution-identity/source-parity.md#remove-candidate-installations-after-transient-windows-locks)
4. Inventory Windows and Linux shipped files and nested archives, licenses,
   model assets and debug artifacts. Verify isolated install, offline
   dependency failure, repair, upgrade and removal. Evaluate the commercial
   protection boundary under existing MIT and third-party obligations.
   Exercise Stop and owned recovery during protection or service failure.
5. Perform the final revision-bound source review and exhaustive fault
   qualification after the core revamp. Record ranges and invariants for
   each package. Retain exact tests, native/CLI parity, dependency status,
   hardware scope, economic acceptance and verified remaining blockers.
   Refresh the public docstring inventory for the revision and select
   the next module ranges from its per-path counts. Verify documented
   input units, output fields, persistence and errors against all callers.
   [Per-path function inventory](review/2026-12-02/runtime-architecture/review.md#inventory-public-function-contracts-by-tracked-path)
   Start with the installed command and its selected handler. Follow state
   and external evidence through controller admission, dispatch, recovery and
   operator reporting. For every reviewed range, record the Git blob, line
   bounds, decision or state invariants, strongest available test and any
   remaining failure path. Reopen changed ranges and affected call sites.
   Cover tests and packaging assertions against the same implementation.
   Record provenance checks for retained evidence and artifact inspection
   for binaries in the same scope inventory. [Current source ranges](review/2026-12-02/runtime-architecture/review.md#profile-replay-and-packaging-source-ranges) · [Operator diagnostics ranges](review/2026-12-02/runtime-architecture/review.md#operator-diagnostics-source-ranges) · [Market observation ranges](review/2026-12-02/runtime-architecture/review.md#market-observation-source-ranges) · [Local JSON and configuration ranges](review/2026-12-02/runtime-architecture/review.md#local-json-and-configuration-source-ranges) · [Report metadata and budget ranges](review/2026-12-02/runtime-architecture/review.md#report-metadata-and-budget-source-ranges) · [Budget, prompt and diagnostic ranges](review/2026-12-02/runtime-architecture/review.md#budget-prompt-and-diagnostic-source-ranges) · [Saved JSON and inventory ranges](review/2026-12-02/runtime-architecture/review.md#saved-json-and-source-inventory-ranges) · [Runtime and terminal ranges](review/2026-12-02/runtime-architecture/review.md#runtime-and-terminal-source-ranges) · [Storage and console ranges](review/2026-12-02/runtime-architecture/review.md#storage-and-console-source-ranges) · [Numeric, observation and CI ranges](review/2026-12-02/runtime-architecture/review.md#numeric-observation-and-ci-source-ranges)
6. Present the readiness evidence and supported profiles for the user's
   release decision. Keep candidate validation on its read-only workflow.

[Work priorities and commercial scope](WORK_PRIORITIES.md) · [Manual candidate workflow](../.github/workflows/release.yml) · [Final qualification](DEVELOPMENT_PLAN.md#qual-01--product-and-financial-qualification)

## Work while the GPU is unavailable

Continue profile routing, deterministic controller and writer integration,
transactional recovery, CPU fault and history diagnostics, operator UI,
dependency and candidate checks, and source-bound review. These steps have
offline proofs and clear exit criteria. Schedule accelerator and actual
workstation acceptance only when the intended hardware is available.
Original retained inputs, secure account authority, native economics and the
final release decision each have their own independent prerequisites.

For a clean publication, stage only the proved package. Run the full
pinned `uv run --no-sync ruff check .` as well as the changed-range
format check, `git diff --cached --check`, and
`uv run --no-sync python tools/check_portable_paths.py --staged`. Verify the
connector's parent, tree, author and committer before advancing `main` with
the expected-head lease. Read back the revision, sync the clean local tree,
and verify its hosted checks. Full CI lets a running `main` revision finish
and retains the newest pending revision. Match every reported result to its
exact source SHA. Keep the active plan and small handoff linked
to the detailed evidence.

[Development workflow](AGENT_WORKFLOWS.md) · [Commit identity](AI_COMMIT_IDENTITY.md)

The offline paper path can qualify cash reconstruction and interrupted
replay. Interrupt a simulated order after context insertion and before
commit. Reopen the original database, verify the intent, events and context
are absent, and retry once. Verify all three records are visible together.
Use two broker connections to submit from the same replay decision and
race a market close with official settlement. Verify the database admits
one writer and the journal reconciles. Repeat on an installed replacement
using a database with a retained paper position from the prior package.
Settle an opening after commit and before the opening caller returns.
Verify the caller receives its fill and a fresh status shows the
settlement with zero open inventory.
Drop an opening response after commit and inspect the retained receipt by
position ID and opening intent ID. Repeat after settlement and verify the
original execution event, the current inventory and the settlement against
one snapshot. The inspection must leave the committed journal revision
unchanged.
Drop a close response after commit and inspect the original opening ID.
Check the latest close receipt and complete attempt count against the
journal. Repeat with two unfilled attempts and after a partial close
followed by official settlement.
Repeat an opening with Pause, Stop and Pause followed by Resume between
preparation and publication. Verify the marker remains at the latest
operator revision and the prepared opening leaves no journal rows.
Exercise a custom paper control path that already contains another
execution mode. Repeat with the replacement written during Resume or
Stop and verify that the competing marker remains byte-for-byte intact.
Complete a Stop during Resume review and replace a Stop during reduction.
Verify both newer revisions survive. Repeat during model plan preparation
and cleanup, including a new Resume during a prepared opening.
Repeat the competing Pause, Resume and Stop checks through the legacy
autonomous CLI. Use identical timestamps and notes in a mode-less
profile and a retained paper profile. Verify each operation reports
the local marker separately from any durable controller action.
Complete a Stop between startup dispatch and CLI preparation, during
model preparation, and during worker reconciliation. Each attempt must
preserve the completed marker and skip publishing `RUNNING`. A worker
that already opened its journal must close it on that exit.
Replace or remove the marker while a worker is checking terminal
inventory and closing its resources. Verify the worker exits and reports
the control change while preserving the marker as found.
For settlement, exercise a partial close and official resolution, then
interrupt immediately after settlement commit. Reuse the original run and
event through the public settlement command. Confirm one receipt with the
original digest and zero remaining paper inventory. Keep the same FIFO
valuation when another writer commits during a report and verify the next
report includes that committed close.
[Paper replay procedure](POLYMARKET_LIVE_EXECUTION.md#resolve-retained-paper-inventory)
· [Order publication verification](review/2026-12-02/runtime-architecture/review.md#commit-polymarket-paper-orders-with-their-context)
· [Competing paper writes](review/2026-12-02/runtime-architecture/review.md#reject-competing-polymarket-paper-writes)
· [Opening result verification](review/2026-12-02/runtime-architecture/review.md#return-the-committed-polymarket-paper-opening)
· [Opening receipt inspection](review/2026-12-02/runtime-architecture/review.md#inspect-a-retained-polymarket-paper-opening)
· [Close receipt inspection](review/2026-12-02/runtime-architecture/review.md#inspect-the-latest-polymarket-paper-close-attempt)
· [Operator control at publication](review/2026-12-02/runtime-architecture/review.md#hold-paper-opening-authority-through-publication)
· [Paper marker scope](review/2026-12-02/runtime-architecture/review.md#scope-the-polymarket-paper-marker-to-paper-execution)
· [Competing operator actions](review/2026-12-02/runtime-architecture/review.md#preserve-newer-polymarket-paper-control-revisions)
· [Legacy autonomous controls](review/2026-12-02/runtime-architecture/review.md#preserve-competing-legacy-autonomous-control)
· [Autonomous startup](review/2026-12-02/runtime-architecture/review.md#preserve-stop-during-autonomous-worker-startup)
· [Autonomous shutdown](review/2026-12-02/runtime-architecture/review.md#preserve-operator-control-during-worker-shutdown)

## First workstation qualification

1. Select the intended installed package and retain its artifact, Python,
   dependency and linked SQLite identities. Record the original selected
   profile before any replacement. Use a disposable profile for fault and
   accessibility rehearsals.
2. Record the actual device, driver and supported isolated runtime profile.
   Run `simple-ai-trading compute` to inspect the configured backend. Use
   `--backend auto` when testing and saving automatic selection in the
   isolated candidate profile. Bind each measured job to its model or
   numerical workload, precision and source revision. Verify real device
   execution and memory residency where the role requires it.
   An installed Linux fixture preserved the configuration bytes on the bare
   query and saved `auto` only on the explicit request. Its receipt SHA-256
   was `2c7b68bb37e1a84688800bfb6de6c7404905dee5812e42228b2f1373a977904f`.
3. Use a bounded CPU reference and compare the identical admitted workload
   on the accelerator. Measure end-to-end cold and warm latency, throughput,
   numerical or structured decision parity, and concurrent resource load.
   Use the same chronology, capital and costs for eligible financial
   comparisons. Retain failures, fallback behavior and model unload evidence.
4. Repeat installed Stop and worker teardown during delayed admission, frozen
   computation and replacement of the original owner. Verify gate status
   through the CLI and native UI. On the physical desktop, cover all seven
   pages with keyboard traversal, assistive technology, mixed scaling and
   monitor moves.
5. Link each acceptance receipt to its profile, exact source and artifact.
   Track the historical inputs, native cash evidence and economic acceptance
   independently when assessing the package for the user's release decision.

[Compute portability](DIRECTML_GPU.md) · [Acceleration plan](DEVELOPMENT_PLAN.md#accel-01--useful-gpu-acceleration-and-throughput) · [Local model budget checks](review/2026-12-02/runtime-architecture/review.md#local-model-token-budgets)

### Physical Windows keyboard and display acceptance

1. With the candidate installed, record its ZIP and executable digests,
   Windows version, both monitor scales, and the screen reader name and
   version. Bind the installed executable and CLI to the same disposable
   paper profile. Retain the profile path with the receipt.
2. Run `tools/validate_native_windows_layout.ps1` with `-Exe` pointing
   to the installed `SimpleAITrading.exe` and `-Out` pointing to the
   candidate screenshot. Retain the script output, image and exit code.
   [Layout script](../tools/validate_native_windows_layout.ps1) · [Automated layout evidence](review/2026-12-02/runtime-architecture/review.md#native-input-and-scaling-review)
3. Visit Overview, Trading, Research, Risk, Data, System and Settings.
   Record forward and reverse Tab order, the announced control name
   and state, and whether focus is visible. Activate one available
   action on each page by keyboard in the paper profile. In Settings,
   confirm the screen reader identifies changed and applied values.
4. Move the focused window between both monitors at their configured
   scales. Resize to its minimum supported bounds and repeat navigation.
   Check readable labels, reachable actions, retained focus and the
   Activity Log scroll position. Repeat with delayed or unavailable
   status data. Exit from the keyboard and confirm the owned process
   terminates and the selected profile can be reopened.
5. Record a pass or failure for each page, setup and expected result.
   Include the exact action sequence and the first unexpected control
   state for failures. Rerun affected cases on the next installed
   candidate and link both receipts to their package revisions.
