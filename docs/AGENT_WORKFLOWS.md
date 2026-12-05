# Agent Workflows

This repository carries the applicable agent tooling from
[`ZMB-UZH/omero-docker-extended`](https://github.com/ZMB-UZH/omero-docker-extended)
at commit `246110b1045cfd4ca318b4e870b5a38d213399b6`. The files are adapted for a
Windows-first Python trading repository; OMERO, Django, and container-specific
skills are intentionally not copied.

## Tooling

| Tool | Pinned version | Repository entry point |
| --- | --- | --- |
| CocoIndex Code | `0.2.43` | `tools/cocoindex_agent_search.py` |
| CodeQL | `v4.39.3` | `.github/workflows/codeql.yml` |
| uv | `0.13.7` | `pyproject.toml` and `uv.lock` |
| Ruff | `0.17.4` | `pyproject.toml`, `uv.lock` and `.github/workflows/ruff.yml` |
| Vulture | `2.16` | `tools/vulture_check.py` and `.github/workflows/vulture.yml` |
| Super-Linter | `v9.0.0` | `.github/workflows/super-linter.yml` |
| Agent skills | ECC `2.0.0` | `.agents/skills/` |
| Karpathy guidelines | commit `2c606141936f1eeef17fa3043a72095b4765b9c2` | `.agents/skills/karpathy-guidelines/` |
| Crawl4AI | verified provider `0.9.5+flitzzip.portable2` | [Mandatory isolated research integration](CRAWL4AI_RESEARCH.md) |
| Caveman | repository-local internal communication overlay | `.agents/skills/caveman/SKILL.md` |

October 8 user requirement: Crawl4AI is mandatory for web-page source reading.
Use search only to discover/select sources, then retain the crawler result and
inspect its status, actual content and product scope. Existing native API,
stream, archive and one-use financial captures must not be silently replaced
by a browser. See the integration's setup, provenance and failure rules below.

Caveman and CocoIndex Code are mandatory for every AI agent. Caveman applies
lite compression only to internal communication; public prose and exact
evidence remain normal. CocoIndex precedes broad conceptual code navigation,
not precise filenames/symbols or small known scopes. Verify current-root/index
binding and actual search use; disclose unavailable tooling rather than pretend
it ran. The [cross-repository audit](review/2026-10-08/mandatory-agent-tools.md)
distinguishes tracked requirements, shared Codex discovery and runtime evidence.

For scoped Ruff formatting, the local help defines `--range START-END` for line
ranges; `START:END` means a line/column position extending to EOF, not two lines.
Inspect the resulting diff. Ruff 0.16.5 also panicked on the inspected older
API test files with valid range syntax; do not repeatedly retry that failure.
Use UTF-8-sig-aware reading for BOM-bearing Python sources, format in memory,
verify unchanged AST semantics, and apply only the edited function blocks.
Do not turn a formatter problem into unrelated whole-file churn.

## GitHub publication and historical attribution

Create new commits only through the authenticated official GitHub connector;
let it assign contributor attribution and verify the returned metadata. Never
substitute a synthetic identity, override author/committer fields or alter global
Git configuration. The earlier `AI agent <>` requirement is superseded by the
user's November 9 instruction. See `docs/AI_COMMIT_IDENTITY.md` for the current
connector workflow and the separately authorized historical-cleanup boundary.
Historical research source identities and result bytes remain immutable.

A fresh 2026-07-18 upstream check found CocoIndex Code `0.2.37`, Vulture
`2.16`, and Super-Linter `v8.7.0` still current. The pinned Karpathy commit is
still its upstream `HEAD`; OMERO advanced to the exact commit above and its
applicable ECC `2.0.0` skill changes were reviewed and adapted. Ruff and uv were
updated only after reviewing their release notes and pinned action commits.
CodeQL `v4.37.8` is bound to its official `2026-08-21` tag commit.

CI and release jobs use `uv sync --locked`; `uv.lock` is the cross-platform,
hash-bound dependency record. Dependabot may propose monthly `uv` and GitHub
Actions updates, but it cannot merge them. Accelerator and numerical-library
changes still require host compatibility and model-parity evidence.

The Windows `tools/install_environment.py` bootstrap installs missing locked
dependencies, tools and a managed interpreter into owned, configurable storage.
It requires a bootstrap CPython 3.11+ and never repairs a running environment or
installs global packages. Native builds accept explicit Python/CMake/Ninja paths;
otherwise they can provision the isolated tools. A C++ compiler is an explicit
system prerequisite. See the [dependency refresh](review/2026-11-09/dependencies/review.md)
for compatibility bounds, validation coverage and unresolved historical checks.

The main CI workflow also runs `tools/audit_financial_terminology.py`. It rejects
superseded labels in authored documentation, Windows UI text, publication
generators, and tracked evidence filenames while preserving immutable raw model
responses and backward-compatible serialized identifiers.

When changing the shared neutral JSON or runtime-control contracts, also
exercise the explicit venue-independence import boundary before publication:

```powershell
uv run --no-sync python -m pytest -q tests/test_polymarket_live_cli.py::test_polymarket_authority_modules_keep_venue_boundaries_independent
```

CodeQL runs `security-extended` queries against Python and a real manual build
of the native Win32 C++ app. It uploads SARIF on pushes, pull requests, manual
runs, and a weekly schedule; it does not replace dependency or secret scanning.

The imported repo-local skills are `cocoindex-code-search`, `search-first`,
`source-audit`, `ai-regression-testing`, `docs-knowledge-maintainer`, and
`karpathy-guidelines`; `context-budget` is the repository's local context
overlay. Together they enforce testnet safety, reproducible financial evidence,
CLI/Windows parity, secret hygiene, and the single-session rule.

## CocoIndex Contract

The `cocoindex-code-search` skill is mandatory for broad repository
semantic routing. Exact symbols and small result sets still use `rg`; every semantic
candidate must be confirmed with `rg` and direct reads before editing.

```powershell
python tools/cocoindex_agent_search.py mcp-config
python tools/cocoindex_agent_search.py mcp-install
python tools/cocoindex_agent_search.py mcp-smoke
```

The wrapper stores its install, mirror, runtime, and database under
`AGENT_COCOINDEX_HOME`. Its default is an external cache under
`%LOCALAPPDATA%\SimpleAITrading` on Windows or the XDG data root on POSIX. A
cold index is created only by an explicit indexing command; `.cocoindex_code/`
must never be written to the live checkout.

Use `index --allow-dirty-index` only when the worktree snapshot is intentional,
or `search --refresh "<query>"` on a clean tree. After edits, prefer the explicit
`index --reuse-active-cache` mode, adding `--allow-dirty-index` for an intentional
dirty snapshot. It preserves old source bytes under external `snapshots/`, keeps
the existing physical working path/database and lets CocoIndex invalidate changed
files while retaining its embedding memoization. Storage identity is distinct
from the current source fingerprint; neither implies the other is current. A
pending/failed index update, stale manifest or changed mirror rejects search.
MCP search itself never refreshes.
CLI/MCP search defaults to native semantic retrieval plus same-index lexical
rank fusion. The explicit `index` operation builds the owned, bounded lexical
cache alongside the native source index; a missing/stale cache rejects search
instead of triggering a hidden build. Native semantic failure forbids lexical
fallback. Raw native JSON and final source checks remain linked in private
receipts. Use CLI `--semantic-only` or MCP `semantic_only: true` to reproduce
the native route. Fused ranking scores are not semantic confidence, code-absence
proof or financial evidence. Language/path filters remain appropriate for code
questions; no query-specific filename map is used.
CLI/MCP searches reject a source digest different from the explicitly indexed
snapshot. After edits, refresh intentionally; do not fall back to broad `rg`.
Successful searches retain the exact output, query arguments, snapshot digest,
current digest and candidate byte comparisons under the external cache's
`receipts/`. This local audit write is not a trading mutation or financial proof.
Keep secrets out of queries. Still read relevant live source to verify meaning.

The mirror includes Git-visible text-decodable source/configuration files and active instructions.
It excludes `data/`, `artifacts/`, `docs/review/`, `docs/model-research/`,
`docs/archive/`, ignored files and binary formats before content reads. Benchmark
query fixtures are also excluded from indexing so they cannot match themselves.
The public fixture from an older index may be archived during cache migration;
it is never reindexed. Benchmark broad `rg` uses that same safe mirror, not
protected market evidence. The Windows
runtime uses `Scripts/python.exe`; automated CLI commands receive a closed input
pipe so initialization cannot mistake Windows NUL for an interactive console.
MCP installation refuses to overwrite foreign or unbound registrations.
Windows native CLI calls use the pinned interpreter and Click's supported
`windows_expand_args=False` entry point. Without it, Click expands path globs
into filenames, shifts query arguments and introduces non-matching backslashes.
Do not patch vendor code or reinterpret an empty search as absent source.

`mcp-smoke` validates registration and the JSON-RPC handshake without creating
an index. The package benchmark cases and dependency hashes are recorded in
[`reference/cocoindex-code-agent-benchmark-2026-07-11.md`](reference/cocoindex-code-agent-benchmark-2026-07-11.md).

Semantic routing defaults to five results and rejects limits above ten. Refine
queries or add path/language filters before widening. Benchmark artifacts record
both characters and exact UTF-8 output bytes for broad `rg`, semantic routing,
and the focused hybrid path. Bytes are a reproducible context-volume proxy, not
a claim about model-specific token usage.

For the ten-case workflow check, `benchmark --reuse-current-index` verifies the
current source digest and reuses one daemon across all queries. It does not
reindex. Every semantic case retains a raw source-bound search receipt. Keep
benchmark outputs outside the checkout and qualify timing separately from
functional routing under shared-host load.
Optional case `langs` and `path` fields declare retrieval scope prospectively;
keep the original questions and expected paths unchanged and report controls
separately. Sparse results or poor recall require refinement and live verification,
not a claim that installation alone establishes reliable routing.

## Structural Edge Evidence Boundaries

Before starting structural research, read
`docs/model-research/structural-edge-priority-registry-v1.json`. Advance the
highest-ranked hypothesis whose explicit retry trigger is satisfied. If no
trigger is satisfied, do not compensate with more snapshots, broader search, or
a nearby formula; record the blocker and preserve the evidence path instead.

Keep repository searches bounded. Do not run recursive content searches across
`data/`, `**/raw/**`, or the full `docs/model-research/action-value/` tree:
many retained responses are megabyte single-line files, and piping `rg` into a
line limiter does not prevent those files from being read or emitted first.
Start with `rg --files` or a filename filter, search the small registry and
handoff documents directly, and add explicit exclusion globs before searching
any broader R&D tree. Open one identified artifact with a fixed output budget.

For sequential multi-leg execution research, bind the leg order before the
future execution books are observed. Never promote the minimum across possible
leg orderings when that minimum is selected after both later books are known;
it is only an optimistic lower bound. Record the causal source-time ordering
rule, each fixed ordering, and the both-order worst case separately. A candidate
gate must name which causal rule passed and retain interim directional fill,
network, order-response, atomicity, and unwind risk.

Treat public venue metadata as a candidate filter, not account evidence.
Polymarket's public `holdingRewardsEnabled` Gamma field identifies a current
market, while Data API `YIELD` rows and their pUSD transfer receipts establish
realized account-level holding payments. Neither proves the balance's
split-origin lineage, future eligibility, or future payout. Deployment still
requires an owned complete split-to-merge cash-flow cycle and every applicable
transfer, wrapping, withdrawal, opportunity, custody, tax, failure, and
availability cost. Official relayer documentation can establish zero direct
user gas for successfully relayed split and merge operations; it does not erase
those other costs.

A transport-clean market-data connection is not source-continuous evidence by
itself. Record transport continuity, per-token source timestamps, cross-token
timestamp span, full-book initialization, and original-message batching as
separate fields. A stale multi-book subscription snapshot cannot establish an
atomic event-time opportunity merely because all books arrived in one frame.
Size-ladder evaluations of one book state are not independent states or
recurrence; count unique source frames and non-overlapping episodes separately
from event/quantity evaluations, and never promote persistence without a later
causal source update.

A displayed maker quote is not executable edge evidence until an owned fill or
explicitly queue-censored fill bound is joined to the first causally subsequent
executable unwind. Bind conversion access, approvals, fees, latency, adverse
selection, capacity, and every external cost. An output-maker path also carries
inventory risk unless pre-existing inventory and its holding cost are explicit.

Official SDK bindings distinguish account-level holding `YIELD` from generic
`REWARD`. Never use `REWARD` as holding-yield evidence. A blank-condition
`YIELD` row may establish an account-level payment only after its pUSD transfer
receipt reconciles; attribute its economic base by proving that wallet's full
current eligible position set, not by inventing a condition ID. Top-holder
overlap is only a capped diagnostic; zero overlap within returned rows does not
establish absence outside the cap. Public collectors must fail on a full page,
respect the documented activity offset ceiling of 5000, clear response state
after every request, and never reuse a prior page after an error.

Do not reuse the Round 74 USD-M futures commission capture as Binance spot fee
evidence. Spot triangles require signed `GET /api/v3/account/commission`
responses for every exact leg and must include standard, special, tax, buyer or
seller, and discount fields. The existing futures capture uses a different
endpoint and symbol universe. Credential absence is a terminal missing-evidence
state for the current assessment, not permission to substitute a public tier or
invent a discount.

For BFUSD/RWUSD stable-value yield allocation, use the official signed
`rateHistory`, `quota`, and exact USDT/USDC flexible-product-list GETs as a
read-only prequalification stage. A public promotion or documentation example
is not a current account rate or fee. Do not assume one history row represents
one day; prove timestamp cadence before integrating APR. Compare the candidate
with the best exact eligible
same-currency alternative yield, never an assumed zero-yield cash balance, and
subtract entry, redemption, transfer, delay, custody, tax, and opportunity
costs. Do not implement a signed collector while either designated ephemeral
credential variable is absent. Subscription or redemption is a separate funded
stage and requires new explicit authority after the read-only gate passes.

Binance Yield Arena is only a discovery and routing surface. Search retained
artifacts by the exact Arena article code, product, asset, and payoff identity
before another web or signed request. Decompose every offer into its underlying
Simple Earn, staking, holding-promotion, or conditional-conversion family; never
compare the Arena headline as one APR or build an Arena-level collector. The
signed activities endpoint is justified only for an exact product/account
question under explicit GET-only authority, not for browsing for an edge.

For Binance liquid-staking-token conversion parity, do not sample WBETH or
BNSOL books before same-account signed evidence proves the current conversion
ratio, redemption quota, enabled state, commission, delay, and account
eligibility. An executable discount is not direction-neutral while redemption
leaves unhedged ETH or SOL exposure. Any later screen must price an equal-base
hedge, spot and hedge fees, funding, basis movement, margin and liquidation,
transfers, delay, custody, tax, and realized redemption reconciliation. Do not
implement the signed prequalification while either designated ephemeral
credential variable is absent.

For Polymarket taker tiers, rebates may reduce fees on legitimate organic taker
flow but do not create authority to manufacture volume. Never self-match, wash
trade, generate inauthentic volume, assume a rebate is applied to trade notional,
ignore fee rounding or market-specific minimum order and tick sizes, or amortize
a one-time level-up bonus as persistent edge. Current liquidity-reward pool
figures are configured caps, not payout floors; do not rush a study into the
remaining tail of an allocation window after a protected boundary. Require a
new documented allocation with enough preregistered horizon plus authenticated
queue, fill, cancellation, adverse-selection, orphan-PnL, and realized-payout
evidence.

The current Polymarket crypto fee formula is a pUSD amount per shares and price,
not a percentage of trade notional: `fee = shares * 0.07 * p * (1-p)`. Relative
to `shares * p` trade value, the fee fraction is `0.07 * (1-p)`; at `p=0.50`
it is 3.5%, not 1.75%. Apply the tier fraction to the source-bound charged fee,
never directly to notional. Current official terms conflict between immediate
threshold activation and the next daily update, so credit no tier until exact
account evidence confirms it after the completed daily update. Public payout
reconciliation proves the mechanism, not the current user's tier or eligibility.
The fee page's generic `USDC` label is not permission to assume token parity:
bind the live V2 exchange `getCollateral()` result to the official collateral
address and verify that token's identity. The current deployed path resolves to
pUSD; any future address or identity change must fail closed and be re-proved.

For Binance quarterly cash-and-carry, preserve spot buyer and seller commission
components separately; the generic conservative helper intentionally collapses
them and is not exact route evidence. Capture fees before refreshing books.
Credential presence is a preflight outside the one-use attempt: if either
documented environment variable is absent, create no journal, make no request,
and do not search chat, shell history, logs, or repository content for the raw
secret. A signed capture must use GET only, a fresh venue clock before every
signed request, zero retries, disabled redirects, a bounded streamed body, and a
durable secret-free journal that records the bounded body hash before response
validation or parsing. Query and retain only the minimum fields needed for
adjudication; do not collect balances or positions during a fee gate.

Do not classify an equal-base long-current/short-next quarterly futures spread
as locked carry. Its pre-expiry payoff is the initial calendar spread minus the
exit spread; at near expiry it is the initial spread minus the still-live far
contract's basis to spot. Require a genuinely fixed terminal payoff identity or
state an explicit term-structure forecast. If that identity fails, record the
terminal mechanism rejection and do not spend requests on a price backtest.

Do not treat a USD-M versus COIN-M perpetual funding-rate difference as a new
direction-neutral edge merely because both contracts name the same underlying.
Source-bind the inverse payoff, `contractSize`, `marginAsset`, collateral hedge,
funding conversion, leverage, maintenance margin, liquidation, transfer, and
same-account commission semantics before requesting funding history or books.
Neutralizing required coin collateral with a spot-equivalent or linear
perpetual hedge otherwise reintroduces the already-terminal spot/perpetual carry
family. When generated account Markdown says `No authorization required` but an
official transport calls `sign_request`, classify the endpoint as signed and
fail closed; generated security boilerplate is not permission to probe an
account endpoint.

Binance spot maker-rebate work has a separate account-evidence boundary. The
official symbol commission response explicitly excludes both the spot market-
maker rebate rate and the BNB discount effect. Require the same account's
liquidity-program overview, performance, weekly final-rebate result, exact
symbol commission, and spot rebate history; do not substitute a cached public
program table. A rebate rate alone never proves fills, queue priority, adverse
selection, inventory neutrality, capacity, or after-cost profit.

For Binance Prediction Trading, do not trust a generated Markdown
`No authorization required` label without checking the generated transport and
one bounded live preflight. The 2026-08-25 connector Markdown labeled market
list public, while its generated Java transport attached `binanceSignature` and
the live no-key request returned `-2014 API-key format invalid`. That mismatch
is terminal for public research; do not inspect stored credentials or retry with
authentication without explicit authority and a newly frozen contract.
Bounded HTTP preflights must capture the status code and size-limited response
body on the first request, including non-2xx responses. Do not use a success-only
body helper that discards the error payload and forces an identical retry.

## Progress, blocking and resumption

### Objective and meaningful progress

Coordinate the existing full goal through the [active development plan](DEVELOPMENT_PLAN.md)
and [work graph](DEVELOPMENT_WORK_GRAPH.json). Select one useful package and read
its exact current scope; do not reread the whole assessment/plan on every turn.
Record source-bound completion, remaining evidence and the next condition in a
coherent substantive checkpoint. Package success is not whole-goal completion.
The graph supplies no capture, account, delegation, release or persistence authority.

Prioritize sound, repeatable, direction-independent after-cost edges on
Polymarket and Binance. Direction independence does not remove execution,
financing, collateral, liquidity, resolution or venue risks. Neither accepted
mechanism counts, positive gross spreads, synthetic cases, testnet gains nor
passing tests establish a stable profitable strategy. Preserve historical
results; qualify each current claim with its actual evidence and limitations.

At each continuation, classify the previous goal turn honestly:

- **Progress:** completed relevant work, changed authoritative behavior, or
  obtained evidence that changes the next research decision. Explain its
  connection to the objective; an administrative edit is not market evidence.
- **Verified wait:** checked a specific process, session or job handle confirmed
  live now. A lock file, earlier intent or an observation timeout is not proof
  of a live job or its termination. Recheck the same handle before restarting.
- **No progress:** repeated status, an unexecuted plan, unchanged reassurance
  tests, or another known-negative scan without an eligible new question.

Do not reset a no-progress audit by generating cosmetic commits, duplicating
rules/tools, adding hypothetical grids, or retraining unchanged invalid labels.
User-requested rule repairs are legitimate deliverables, but do not resolve
the underlying economic evidence gap or qualify an edge.

### Scope a blocker before stopping

Name the blocked branch, exact missing evidence or authority, controlling
artifact, last verified state and smallest condition that would change it.
Missing mainnet account evidence blocks account qualification, not public
research, eligible retained-data analysis or a concrete relevant implementation
repair. Absence of a guaranteed floor, or a negative snapshot, is not a
family-wide impossibility proof.
No currently qualified edge is not, by itself, a reason to stop investigation.

Before declaring the whole goal blocked, check the highest-ranked eligible
alternatives and unresolved relevant work. Prefer a distinct question with
explicit information gain, a materially changed source, or an exact satisfied
retry trigger. Reuse admissible retained bytes before fetching again. Do not
claim every family is closed merely because one needs credentials or two timed
studies are not due. Conversely, do not manufacture an alternative by choosing
a known losing population again or inventing unmeasured costs or probabilities.

For a genuine impasse with no meaningful authorized next action, count the same
underlying blocker across **three consecutive goal turns**, including automatic
continuations. Different wording does not create a new blocker. Before the
third occurrence, report the limitation and leave the goal active; at the third,
use the product's blocked-status mechanism when available. Do not leave an
unchanged automatic loop active solely to repeat status. Blocked means awaiting
new input or external state, never completed, profitable or abandoned.

### Resume from evidence, not permission inferred from a date

On user resumption, start a fresh blocked audit; do not immediately reuse the
old three-turn count. Verify time, HEAD/worktree and the relevant current
instructions, source bindings and boundaries. An interruption does not prove
a process stopped: reconcile any live task-owned handle before another run.

A scheduled timestamp is only an earliest gate. Verify all remaining clauses:
source change or distinct population, completed settlements, nonoverlap,
required account evidence/authority and any frozen access budget. Freeze
outcome-sensitive choices before access. Never widen a date, population, cost
threshold or retry budget after an unfavorable result. A generic "continue"
does not grant live-money authority or reopen protected/consumed studies.

Use the product's existing wait/automation mechanisms for requested monitoring;
do not claim a future run is scheduled unless verified. Prefer an existing
matching automation over duplicates and keep unchanged checks quiet unless
the user requests updates. Do not create tight polling or long blocking sleeps
to bridge a future research window.

### Account evidence and protected data in plain language

Binance testnet credentials authorize only the separately permitted testnet
workflow. Testnet commissions, balances, liquidity, fills and profits do not
establish mainnet costs, eligibility, execution quality or profitable capacity.
Do not demand mainnet secrets in chat or retrieve credentials from history.
Where sufficient, request a redacted, dated report of the exact products and
BTC/ETH/SOL symbols: maker/taker commissions and discounts, fee asset, account
mode, collateral ratios/limits, margin tiers and relevant conversion/financing
terms. Remove keys, signatures, account identifiers and unrelated activity.
Validate its source, timestamp, applicability and completeness; redaction or
receipt of a report alone is not qualification. Missing fields remain unknown.
Authenticated reads still require explicit read-only authority and approved
secure credential handling. Orders, transfers and other account mutations
require their own authority; a fee report supplies none.

"Protected Polymarket data" means specifically reserved or partially accessed
captures and consumed one-use studies whose boundaries must remain intact. It
does not mean all Polymarket research is prohibited. Identify the exact artifact
and restriction, preserve its bytes/results, and pursue eligible public work
outside that boundary. Do not repair a protected partial, alias a consumed URL,
or replace failed results. A user-authorized session rule change must explicitly
identify its scope without silently rewriting historical contracts or outcomes.

### Efficient execution and truthful handoff

Default to laconic user-facing responses. Do not narrate routine use of any
current or future internal tool or skill; required use and retained receipts
do not imply a tool-by-tool explanation. Mention tools only when requested,
required by higher-priority instructions, or material to a limitation, risk,
cost, permission or result. Preserve required progress updates and safety
disclosures. Prefer useful outcomes and decisions to repeated plans or recaps.

Use focused verification proportional to the change. Do not launch broad CI,
GPU benchmarks or larger training sets to fill a research wait. Expand training
only when valid labels, a defined economic comparison and independent evaluation
justify it. Respect the shared workstation and existing benchmark-only headroom
rules; never interfere with unrelated tasks.

Inspect decisive evidence early. Choose the next useful work unit within the
full goal, state its unresolved question, and check the smallest relevant source
scope. Spend deep reasoning on consequential financial, architectural and safety
decisions; do not rehearse the same argument or generate more alternatives
without inspecting the assumptions. A bounded work unit never narrows the goal
or supplies completion evidence for its unverified remainder.

Reuse a check only with its actual scope and source binding. A passing result
remains evidence until an affected implementation, dependency, configuration,
input, runtime assumption or acceptance requirement changes. Reopen that affected
scope, not every unrelated suite. Before rerunning a stale receipt's checks, look
for a complete passing lane whose exact current code, dependencies and profile
match. Historical capture plans can precede later qualified repairs; preserve
both phases and identify the lane actually reused. If only a fixture changes,
verify the corrected
lane and prove production/other test definitions unchanged before combining
coverage; report the separate lanes and original failure honestly. Fresh market,
credential, process, quota and other external-state claims still need their own
current evidence. Do not repeat negative/consumed research to fill time.

Use existing bounded readers and reviewed command/capture profiles. Keep full
raw evidence privately, return only the decision-relevant excerpt and digest,
and batch independent inspections when their outputs fit the declared budget.
For source parsing, declare encoding and handle an actual UTF-8 BOM explicitly;
preserve original bytes for evidence. Verify paths/options before launching and
prefer a script file to nested shell/interpreter quoting. Standardize repeated
plumbing when the avoided work justifies its maintenance and verification cost;
do not duplicate generic controllers for each date or optimize prompts endlessly.
Never claim a measured token/speed saving from output-byte counts alone.

When disabling environment inheritance, preserve the declared native platform
prerequisites, including `SystemRoot` on Windows. An empty environment can break
Python's Windows networking imports before application code runs. Reuse the
validated explicit launch profile and preflight its real entry point; do not
rediscover the same omission in later controllers or consume source access to
diagnose it. Keep unrelated credentials and proxy settings out of that profile.

Record material decisions in the existing handoff/evidence locations, avoiding
duplicate status-only artifacts or pushes. Report exactly what changed, what
failed, what remains unknown, and the next actionable condition. A whole-repo
review requires content-level coverage, not just inventory/AST parsing. Never
promise zero mistakes or certify completion from a narrow passing check. Mark
the overall goal complete only when its full requested end state is proved.

### Host lifecycle and teardown

- Background means non-interactive work within the authorized session, not
  installation of persistent execution. Do not register Windows scheduled tasks,
  services, startup/logon entries, cron jobs, app/cloud schedules or auto-restart
  mechanisms. A future exception requires a new explicit user request specifying
  the persistent mechanism, duration and teardown; existing generic goals do not.
- Give temporary helpers a bounded lifetime and retain their original owned OS
  handles. On Windows start children suspended, assign the owned no-breakaway
  kill-on-close job before resuming, and use no-window creation for every helper
  and descendant. Hiding an outer wrapper alone is not sufficient. Never use a
  worker-reported PID as authority to terminate a process or touch other tasks.
- Cleanup must execute on normal completion, cancellation, startup failure and
  parent death. On pause or stop, reconcile task-owned work and leave no capture,
  training or restart loop behind. Preserve partial evidence without resuming it.
  On-demand tools must not install unattended jobs to remain available.
- Apply resource ownership throughout development. Before expensive or repeated
  work, set relevant wall-clock, worker/thread, RAM/VRAM, queue, output and disk
  budgets; avoid unbounded buffering or repeated cold installation. Retain the
  original ownership handles and record enough private lifecycle evidence to
  verify termination. A timeout on a waiting parent is insufficient if its child
  tree remains active. Do not add periodic restart or cleanup jobs to conceal
  resource-lifetime defects.
- Use explicit context management and exception-safe teardown for owned process
  trees, threads, HTTP sessions/responses, database connections, files, pipes,
  sockets, mapped arrays and accelerator resources. Bound IPC and output
  retention; join owned threads or terminate the contained child when cooperative
  shutdown cannot complete. Preserve durable UNKNOWN/reconciliation obligations
  if interruption could have crossed a trading boundary.
  Initialization failure is also a lifetime exit: validate fallible scalar
  configuration before allocating resources where possible, and release partially
  configured objects if setup raises or is canceled. Cleanup only after a
  constructor returns misses resources acquired before that return.
- When changing a long-lived worker, cancellation path, streaming loop or large
  repeated allocation, verify resource behavior with a bounded representative
  lifecycle check. Compare owned process/handle counts and relevant memory after
  warmup and completed cycles. Report the scope and observed trend; allocator
  reserves, OS page cache and one high working-set sample do not establish a
  leak. Sustained unexplained growth blocks acceptance of that changed boundary.
  Fix ownership and retention rather than masking them with forced garbage
  collection, repeated restarts or global cache purges.
- Before handing back control, verify that helpers started for the task have
  exited, their owned listeners and queues are closed, and no restart mechanism
  remains. Check authoritative registrations when one was created, changed or
  suspected; do not repeat a host-wide audit after every read-only command.
  Retained raw evidence, private journals and reusable isolated package caches
  may remain as inert files under their existing retention rules. Do not claim
  universal absence of leaks or processes from one narrow check.
- Leave other applications and concurrent tasks intact. Never kill by executable
  name, stale/reported PID or broad command-line match, reset another GPU context,
  flush shared caches, change global power settings, or stop unrelated services.
  If contention materially affects benchmark timing, defer timing only; continue
  independent development and functional checks within the agreed resource budget.
- Check authoritative host state before claiming cleanup: matching scheduled
  tasks/actions (including encoded actions), services, startup/Run entries,
  legacy launchers and live owned processes. An empty Codex automation directory,
  a stale status file or an expired periodic trigger does not establish absence:
  a separate logon trigger can remain enabled. Keep audits scoped and redact
  command lines; do not read or modify unrelated tasks or credentials.
- Remove confirmed project registrations and quarantine legacy executable
  launchers outside startup paths, with inert filenames and recoverable evidence.
  Verify zero matching active registrations and capture processes afterward;
  distinguish host cleanup from proving every historical popup's exact origin.

## Verification Lanes

Use the narrowest relevant checks while iterating, then the complete suite at a
promotion or release boundary:

Record each passing command, relevant tree state, and artifact. Do not rerun an
unchanged gate merely for reassurance; invalidate it only when code,
configuration, fixtures, dependencies, runtime artifacts, or platform inputs
change. Run the complete required matrix once against the final release tree.
An active structural-edge registry amendment invalidates the profitability
audit's cross-binding even when no accepted-edge count or financial number
changes. Synchronize both ledgers and run
`uv run python -m pytest tests/test_accepted_edge_profitability_durability_audit.py -q`
before publishing such an amendment. Checking only the new study's self-hash
or arithmetic does not verify its integration into the current routing state.
Never build an evidence snapshot from a truncated terminal/tool response. Check
the complete output and parse structured data before writing; bind preserved
Git revisions or raw files directly rather than relying on a console excerpt.
For a distinct future sports study, qualify current price-blind deployment and
cardinality before freezing its economic test. Earlier early-deployment cards
do not bound later full cards. Separate actual response/memory limits from the
eligible payoff computation budget; formatting-dependent JSON re-serialization
is not a native byte measurement. A resource failure is not a price rejection
and does not permit raising a consumed ceiling, repricing or sibling fallback.
Resolve focused test paths with `rg --files tests` before invoking pytest; do
not infer filenames from module names. Copy the returned path into the command.
When bundling PowerShell verification gates, join dependent commands with
`&&` or run them separately; `;` continues after a failed gate and a later
successful command can mask the nonzero exit status.

```powershell
uv sync --locked --group test --extra polymarket-live
uv run --no-sync ruff check .
uv run --no-sync ruff format --check path/to/changed.py
uv run --no-sync python tools/update_readme_badges.py --check
uv run --no-sync python tools/audit_data_provenance.py
uv run --no-sync python tools/audit_financial_terminology.py
uv run --no-sync python -m pytest -q
```

The broad test scope needs the pinned Polymarket SDK for promotion and
autonomous fixtures. Run focused base tests in an environment with the
dependencies for that scope.

```powershell
uv run --with vulture==2.16 python tools/vulture_check.py
```

For 100% focused branch coverage of a newly isolated module, use the installed
`coverage` executable directly; `pytest-cov` is not a project dependency and
`--cov` arguments are therefore invalid:

```powershell
uv run --group test coverage erase
uv run --group test coverage run --branch --source=simple_ai_trading.module_name -m pytest -q tests/test_module_name.py
uv run --group test coverage report --show-missing --fail-under=100
```

The badges in `README.md` are generated from `.github/readme_badges.json` and
must not be hand-edited.

## Efficient Public Research and Frozen Sensitive Runs

For same-expiry Binance option/future parity, matching contract timestamps do
not prove a fixed payoff. First bind the option `realStrikePrice` and quarterly
futures `deliveryPrice` using exact historical records. A historical futures
`deliveryTime` at 00:00 is only a calendar-date marker; do not silently add
eight hours. Historical equality may justify one synchronized displayed-depth
screen, but cannot accept an edge. Ticker-only option prices have no displayed
quantity, and non-synchronous option/futures snapshots are never execution
evidence.

For public, unauthenticated, read-only research, optimize for information gain.
Iterative source, market-data, and blockchain requests are permitted when each
request tests a distinct question, follows a documented pagination plan, or
materially refreshes stale evidence. Before a bounded collection, write its
question, scope, stop conditions, and request ceiling. Persist every raw body,
status, timing, request fingerprint, and hash before validation. Respect venue
rate limits and stop identical retries after a deterministic failure. A commit,
push, hosted CI run, or immutable one-attempt contract is not a prerequisite
for exploratory public requests. Do not turn this permission into repetitive
polling, adaptive threshold shopping, or discarded unfavorable observations.

Authenticated, account-specific, funded, order-capable, or state-changing runs
remain frozen-sensitive. Before their first request, reserve the terminal
receipt path and initialize a self-hashed persistent request journal. Before
each request, atomically persist its exact fingerprint. After every completed
response, persist request timing, status, decoded payload, canonical payload
hash, and raw-response hash before parsing, validation, or another request. A
validation, HTTP, rate-limit, serialization, or later economic-evaluation
failure must retain every accumulated response in the rejected terminal receipt
or journal before the exception is propagated. A traceback alone is not
evidence and never permits an unplanned retry under a one-attempt contract.

For a bounded historical endpoint whose retention or archive coverage is not
explicitly source-bound, request windows newest-first. Preserve valid empty
responses and use them to narrow the next distinct research question; do not
silently replace the symbol, time range, or threshold merely to manufacture a
positive result. A frozen sensitive contract may still make an empty response
terminal when its preregistered rules say so.

Prove that a collection's request budget can physically supply its required
horizon. Do not infer effective page size from a requested `limit`; use the
documented maximum or observed response, then fetch only non-overlapping pages
needed for the predeclared horizon. If a live endpoint returns a smaller valid
page, preserve it and update the documented plan before continuing. Pagination
may repair source coverage; it may not change an economic threshold or erase a
failed result.

Format and test an implementation before a frozen sensitive run. Publishing it
before the run is optional unless a separate contract explicitly requires that
control. The terminal receipt must bind the implementation and source hashes
and state whether books, economics, credentials, or orders were reached. Public
exploration may be iterated transparently; sensitive one-use evidence may not be
repaired by resampling outside its contract.

The 2026-08-25 cross-stablecoin funding full-history v3 run violated this rule:
it fetched the bounded source pages, then failed on a missing historical FX bar,
but its generic failure writer discarded the accumulated payloads. The explicit
v4 recovery was the only deliberate regeneration, removed the unnecessary
daily-conversion assumption, and checkpointed all 20 funding responses before
evaluation. It is terminal and grants no precedent for another regeneration.

The 2026-08-25 delta-hedged BNB fee-discount screen exposed the complementary
horizon defect: one request asked for 1,000 funding rows but the valid response
contained 500, only four complete inner months against a six-month gate. Its
separately committed and hosted-verified recovery added exactly one older,
non-overlapping 500-row page. The merged 1,000-row history then failed the
unchanged primary worst-month turnover gate. Both the initial screen and the
recovery are terminal; do not request another page, resample BNB books, replace
the account-specific commission evidence with a public fee example, or loosen
the turnover gate.

Do not treat the presence or absence of returned historical klines as proof of
exchange order state, trading availability, or a delivery cutoff. An expired
Binance USD-M quarterly response on 2026-08-25 returned flat, zero-volume,
zero-trade bars after its normal delivery schedule. A cutoff-dependent study
must bind an authoritative state source or preregister explicitly sourced
trade-count and volume semantics; otherwise it fails closed without salvaging
the surrounding price rows.

After a current AI governance benchmark, use
`tools/build_ai_model_provenance.py` to rescore the exact reports and verify the
Ollama manifest, config, and every referenced blob before atomically writing
`model-provenance.json`. Protected one-shot reports must also carry matching
pre/post-inference digest and metadata hashes plus positive exact-digest GPU
residency; provenance v2 rejects local files that differ from that evidence. Do
not scan or hash model files manually, and do not use this tool with historical
benchmark contracts.

## Transfer Verification

The 2026-07-11 Windows-host transfer check passed the six-skill validator,
CocoIndex contract suite and four-version JSON-RPC handshake, Ruff `0.15.22`,
Vulture `2.16`, yamllint `1.38.0`, markdownlint-cli `0.49.0`, actionlint
`1.7.12`, and Zizmor `1.26.1 --pedantic`. Zizmor reported no findings after
all remote Actions were commit-pinned. The full Super-Linter container remains
the GitHub-hosted integration check represented by its README badge.
