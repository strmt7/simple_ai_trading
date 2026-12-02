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
| Local Linux | The combined USD-M and Polymarket rehearsal passed 11,351 tests with 91 skips, eight exact original-input failures and zero errors. The final focused run passed 485 tests and all 95 changed Polymarket application lines were covered. | Recover original inputs for eight historical cases. [Polymarket verification](review/2026-12-02/polymarket-fill-stop-deadlines/review.md) · [USD-M wheel](review/2026-12-02/binance-owned-usdm-observations/evidence.json) |
| Hosted Linux | `35c5202` passed 11,347 tests with 98 skips, eight original-input failures, three packaging-contract failures and zero errors. The updated venue isolation fixture, changed-line check, POSIX launchers and artifact upload passed. The packaging tests now cover the new workflow and Python-version markers. | Verify the revised packaging tests in hosted CI and recover the original inputs for the eight historical cases. [Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/46895722754/job/143511450714) |
| Research data provenance | The original 370 paths restore into ignored local storage from a fixed Git tree. The provenance audit passed in the isolated checkout and on hosted Linux with no tracked `data/` entries. | Preserve the immutable source tree and record the next exact original-input recovery. [Restoration](review/2026-12-02/historical-input-restoration/review.md) |
| Native Windows | `0b3f8d4` passed all 833 terminal, recovery and worker tests and 291 Polymarket tests with the locked SDK. The native keyboard and DPI probe, two SQLite 3.53.1 installs, held-reader Stop and older-install retirement passed. Two assertions exposed floating-point and caller-thread scheduling assumptions. The focused tests now verify both contracts directly. | Confirm the corrected assertions on hosted Windows and qualify the intended package versions and physical accessibility profiles. [Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/46901066745/job/143530482736) |
| Static checks | Ruff, Vulture, Super Linter and CodeQL passed for `0e940df`. | Reconcile final scanner coverage, alert disposition and dependency availability. [Workflows](https://github.com/strmt7/simple_ai_trading/actions/runs?head_sha=0e940dfe06a10645e8c1cfc7cf60848f695fdaa0) |
| Installed Linux | A hash-locked base wheel installed offline from a path containing spaces and a percent sign. A failed upgrade, successful wheel replacement and uninstall preserved a synthetic operator state byte-for-byte. | Repeat with a supported clean host and the complete versioned native workflow. Include a missing dependency and recovered installation. [Release validation](review/2026-12-01/release-reassessment/review.md) |
| Python runtime | The base lock selects a published NumPy wheel on Python 3.14. The hosted wheel smoke passed 105 tests with 16 optional skips. Python 3.12 passed all 19 native HftBacktest normalization cases with the original NumPy pin. | Keep the binary-only install and wheel smoke in CI. Qualify accelerated features on their intended device profiles. [Runtime compatibility](review/2026-12-02/python-runtime-compatibility/review.md) |
| SQLite runtime | Installed Linux and managed Windows accepted SQLite 3.53.1. An independent process latched Stop while a reader held its original snapshot. The same candidate gate rejected the previous Windows interpreter's SQLite 3.50.4. | Verify the actual runtime on each supported clean host and during replacement. [Installed SQLite evidence](review/2026-12-02/sqlite-candidate-acceptance/evidence.json) · [Managed Windows runtime](review/2026-12-02/managed-windows-candidate/evidence.json) |
| CLI profile | `acf192fa` adds `autonomous --data-dir` for Start, status, Pause, Resume and Stop. The focused suite passed 320 tests with all 30 changed application lines covered. A locked Python 3.11 run passed 25 selected cases. | Reuse the original directory through version replacement and test a separate verified migration when that directory must move. [Source](https://github.com/strmt7/simple_ai_trading/commit/acf192fabaf6cf229246b68a9600487cfcab4a7d) |
| CLI contracts | The Polymarket registration moved out of the main parser. The parity check matched all 96 parser commands and 111 native specs. All 447 focused tests passed and the locked base wheel reproduced the 13 extracted help paths. | Apply the same parser and native parity proof to another command family before extracting its handlers. [CLI registration review](review/2026-12-02/runtime-architecture/review.md#cli-registration-review) |
| Native profile | The Windows candidates from `c5bb5682` and `fbe5c5b2` both read a pending opening on the same enrolled profile. A locked Linux rehearsal of `0.1.0b1` to scratch `0.1.0b2` also preserved it through rejected candidates, Stop and retiring the older install. | Qualify the intended native package versions and dependency acceptance on a supported Windows host. [Operator procedure](RUNTIME_CONTROL_STORAGE.md#select-the-original-session-directory) · [Version and removal rehearsal](review/2026-12-02/release-distribution-identity/evidence.json) |
| Binance control | Stop reaches owned reduction while the direct Spot or USD-M candle reader, feature preparation or scoring worker is blocked. The loop checks the captured Pause epoch through dispatch. | Qualify configured transports, optional external inputs and the remaining native writers and account scopes. [Owned USD-M observations](review/2026-12-02/binance-owned-usdm-observations/evidence.json) |
| Recovery | The exact-order reader bounds order and trade-page reads under one deadline. Zero-fill openings and full or partial terminal Spot BUYs with qualified fees can resolve under ownerless Stop. Compact status preserves pending obligations. | Complete filled USD-M application, including lot basis and attributable cash, legacy migration and explicit rearm. [Recovery contract](RUNTIME_CONTROL_STORAGE.md) · [Terminal Spot verification](review/2026-12-01/terminal-spot-opening-application/evidence.json) |
| Polymarket | Stop bounds reads and new owned writes, preserves each durable outcome, and stays pending until close verification succeeds. The supervisor can reach recovery during blocked decision, authenticated preflight and collateral reads. Both numerical workers use shared process ownership. | Qualify configured transport contention, restart, the supported account and installed live implementation. [Stop verification](review/2026-12-02/polymarket-stop-supervisor/review.md) · [Startup review](review/2026-12-02/runtime-architecture/review.md#authenticated-startup-and-stop-review) · [Worker lifecycle](review/2026-12-02/runtime-architecture/review.md#numerical-worker-lifecycle-review) |
| Model evaluation | Candidate selection uses one development prefix. Training now reserves the full raw terminal candle interval before scoring and rejects overlap even when scored timestamps differ. V1 receipts remain valid for their original scored bounds. | Qualify causal after-cost utility on independently admitted data. [Candidate separation](review/2026-12-01/common-terminal-holdout/review.md) · [Reservation proof](review/2026-12-01/terminal-source-window/evidence.json) |
| Development context | The two mandatory handoffs total under 9 KiB, about 46% below the beginning of this pass. CI emits compact test counts, a failure-case digest and a coverage total. Full coverage artifacts and the immutable earlier handoff remain available. | Continue retrieving exact work-package and source excerpts as needed. [Efficiency evidence](review/2026-12-01/release-reassessment/review.md) |

The `b2556ace` Linux baseline had ten original-input failures and one
provenance audit failure. Reviewed BTC, ETH and SOL funding sidecars match
the original receipt hashes. Test preparation now restores those three
files to their original ignored paths. The funding prefilter and staking
tests passed locally and on GitHub. The provenance audit also passed after
retiring the old tracked runtime paths and restoring their exact bytes in an
isolated checkout. Eight original-input cases remain.
[Linux baseline](https://github.com/strmt7/simple_ai_trading/actions/runs/46745166368/job/142992756840) · [Funding evidence](review/2026-12-01/retained-funding-test-inputs/evidence.json) · [Restoration](review/2026-12-02/historical-input-restoration/review.md)

The financial registry still records zero qualified stable edges. Exercise
software routes with offline fixtures until native data, account scope,
capital and model acceptance are independently available for the specific
profile. [Financial routing and evidence requirements](DEVELOPMENT_PLAN.md#financial-decision-protocol)

The source review has an exact tracked-path inventory and its first
line-bound runtime audit. Its architecture targets cover independent
observable control, replay and distinct per-venue execution acceptance.
Primary documentation identifies a linked SQLite version and checkpoint
qualification step for the installed runtime control store.
[Architecture review](review/2026-12-02/runtime-architecture/review.md) · [Primary-source research](review/2026-12-02/runtime-architecture/research.md)

## 1. Maintain useful feedback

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

[CI workflow](../.github/workflows/ci.yml) · [Provenance test](../tests/test_data_provenance_policy.py) · [Capture boundaries](RESEARCH_CAPTURE_BOUNDARIES.md)

## 2. Finish shared installation and profile selection

1. Launch the native app with the absolute profile and verify the activity log
   identifies it. Keep program assets and model artifact paths explicit.
   Exercise the five legacy autonomous actions, compact status and recovery
   with that same directory from a separate working directory.
2. Route the same scope through Start, status, Pause, Resume and Stop, compact
   reconciliation, positions, capital policy, and exact opening and closing
   recovery. Identify each route and required argument in the generated
   capability contract. Give the user the resolved scope and its observation
   state at the point of action, including unreadable directories or lost
   enrollment.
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
   the source project. Build the wheel from its source distribution and verify
   each packaged Python module against the checkout. After Stop, remove A's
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
   slot consumes the original Stop budget. Verify recovery after a saturated
   slot with the configured transport and retain the original deadline and
   verified outcome. Exercise a replacement controller with its retained
   lease and a provider that stalls beyond the decision wait.
   Keep independent reconciliation active while earlier owned writes are
   uncertain. Verify both the completion signal and the original journal.
   [Stop reads](review/2026-12-02/polymarket-stop-read-budget/review.md) · [Stop writes](review/2026-12-02/polymarket-stop-write-cutoff/review.md) · [Supervisor](review/2026-12-02/polymarket-stop-supervisor/review.md) · [Authenticated startup](review/2026-12-02/runtime-architecture/review.md#authenticated-startup-and-stop-review)
   Requalify exact implementation manifests and immutable control evidence
   for each tested profile. Keep live account activation subject to the
   existing scope, credential and user-approval requirements.
7. Complete durable cash and policy state under enrolled storage. Include
   scope, units, fees, marked valuation, cash peak, external flows, day
   boundary, reservations, quarantine and explicit rearm. Test simultaneous
   reduction and entry and prove missing or replaced inputs prevent new risk.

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
3. Extend the existing application transaction with retryable, versioned
   receipts. Check the expected source digest before repairing projections.
   Atomically record the resolved source and matching position pair. Prove
   replay after crash or a lost success response finishes the same changes
   and keeps unrelated balances, lots and policy bytes.
4. Exercise zero/partial/full fills, wrong market or account, reused trade
   IDs, incomplete pages, fee mismatches, invalid numbers, intervening roots,
   failure after journal commit and repeat invocation. Ordinary Spot writers
   and filled Spot recovery check for reused order and trade IDs on recorded
   legs of the same symbol. [Opening writer evidence](review/2026-12-02/spot-open-writer/evidence.json)
   Include simulated loss of local state and explicit stopped adoption of an original store.
5. Feed retained outcomes through CLI and native recovery. Distinguish
   pending local IDs, exact read attempts, cached evidence, verified terminal
   evidence and applied inventory. Require verified flatness and independent
   policy checks for any later rearm.

[Operator recovery](RUNTIME_CONTROL_STORAGE.md) · [USD-M cash evidence](review/2026-12-01/usdm-terminal-cash-evidence/review.md) · [Crash and digest fence](review/2026-12-01/close-application-digest-fence/review.md)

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
4. Compare a simple economic baseline and any proposed model using the same
   qualified causal inputs and roles. Use after-cost cash, risk, drawdown,
   capacity, abstention, calibration and tail uncertainty. Freeze outcome-
   sensitive choices before scoring the final role.
5. Qualify CPU behavior and numerical parity first. On the GPU workstation,
   identify the real backend, precision and driver, then measure useful
   end-to-end throughput and decision latency under the intended load.
   Verify the CPU fallback, warmup, overload, worker termination and
   repeatability independently of any speed claim.
6. Review shadow or paper operation with the same profile binds and
   source-clock evidence. Require independent finance approval and runtime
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
2. Exercise all operator pages with intended configuration and profile
   bindings. Check clear states for stale or unavailable telemetry, pending
   recovery and logging. Verify tab order, screen reader labels, keyboard
   operation, DPI, resizing and clean shutdown. The native layout audit now
   includes a dry-run process that checks Tab, Shift+Tab and the window
   bounds from a synthetic DPI change. Repeat with physical monitors and
   assistive technology on the intended package.
3. Recheck supported Python and OS combinations, lock integrity, package
   dependencies and scanner coverage. Record quotas or disabled analyzers as
   evidence limits. Address findings with the smallest source-bound change
   and keep the full targeted test and coverage gates.
4. Inventory Windows and Linux shipped files and nested archives, licenses,
   model assets and debug artifacts. Verify isolated install, offline
   dependency failure, repair, upgrade and removal. Evaluate the commercial
   protection boundary under existing MIT and third-party obligations.
   Exercise Stop and owned recovery during protection or service failure.
5. Perform the final revision-bound source review and exhaustive fault
   qualification after the core revamp. Record ranges and invariants for
   each package. Retain exact tests, native/CLI parity, dependency status,
   hardware scope, economic acceptance and verified remaining blockers.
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

For a clean publication, stage only the proved package. Run
`git diff --cached --check` and
`uv run --no-sync python tools/check_portable_paths.py --staged`. Verify the
connector's parent, tree, author and committer before advancing `main` with
the expected-head lease. Read back the revision, sync the clean local tree,
and verify its hosted checks. Keep the active plan and small handoff linked
to the detailed evidence.

[Development workflow](AGENT_WORKFLOWS.md) · [Commit identity](AI_COMMIT_IDENTITY.md)
