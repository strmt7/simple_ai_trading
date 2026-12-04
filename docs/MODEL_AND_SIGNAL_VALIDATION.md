# Model and Signal Validation

This page records the validation standard for model and signal work. Historical
local performance numbers were removed because they did not carry the current
data-provenance fields required for repo-facing financial evidence.

## Required Local Validation

A validation report may be documented only when it includes:

- command used,
- source API or signed account source,
- symbol list,
- market type,
- interval,
- exact UTC start and end,
- candle/fill row count,
- coverage ratio and gap count,
- execution assumptions,
- compute backend and device,
- model candidate count, selected candidate, and selection score,
- training backend and probability-calibration backend evidence,
- generated artifact path.

For causal L1/tape artifacts, validation additionally requires:

- exact event-time warehouse build ID and manifest fingerprint,
- separate purged early-stop and probability-calibration rows,
- candidate-only selection evidence before one-use terminal reservation,
- positive lower 95% block-bootstrap daily after-cost return on selection and
  terminal segments, including zero-trade calendar days,
- actual L1 notional participation and maximum quote-age contracts,
- path-aware adverse-first stop/take execution at 1-second resolution,
- a terminal-validated status distinct from deployment acceptance,
- a fixed-hyperparameter deployment refit with estimator hashes, calibration
  span, backend, training cutoff, and source identity,
- startup and per-decision model expiry enforcement,
- current-BBO execution gating independent from the closed feature second.

No candidate, validated artifact, stale accepted artifact, or rejected artifact
is live-ready. Profitability is an empirical result, not a status that code may
infer or manufacture.

## Source selection and terminal reservations

`train-suite` reads a local candle JSON file and evaluates the requested
objectives. A run with an explicit supported symbol binds its terminal
holdout to that symbol and market. Omitting the symbol keeps the resulting
models in research scope.

Model Lab ranks eligible symbols using its public market client. Recent
exchange mode collects up to `--limit` closed candles per symbol.
`--full-history` collects available closed history and treats the limit
as the requested page size. `--market-db` supplies training candles from
SQLite while market ranking still uses the selected client. Exchange
full history and database inputs are mutually exclusive.

Check the source role, timestamp bounds, observed gaps and actual candle
count in retained reports before comparing objective scores. Preserve the
original raw terminal reservation and compare later evaluations against
that recorded window.
[Data provenance](DATA_PROVENANCE_POLICY.md) · [Release verification steps](RELEASE_IMPLEMENTATION_GUIDE.md#5-qualify-evidence-and-models)

## Saved model feature contract

The model loader reads a UTF-8 JSON object with a feature version, a
positive integer feature dimension, and feature means, standard deviations
and weights of that length. It accepts legacy integer strings and integral floats as
dimensions. An expected feature version, signature or dimension supplied by
the caller must match the artifact.

Standalone linear models and ensemble members require finite weights, bias,
feature means and standard deviations. Ensemble coefficient vectors must be
JSON arrays. Finite legacy numeric strings keep their scoring values.
CPU scoring also requires a finite linear score before converting it to a
probability. A backtest with a nonfinite score fails before saving a report.
Hybrid models require finite saved mixture weights and a finite weighted
probability blend when the experts contribute a score.
Saved strategy overrides use whole values for position and daily trade
limits, cooldown minutes, and position hold or exit-grace bars. Rate
overrides must fit the simulator's finite numeric range. An invalid
override leaves the corresponding operator setting in effect.

Local profile counts, feature windows and durations also require whole
values. Integral legacy numbers and integer text remain readable. A
fractional or boolean setting uses the declared profile default.
[Profile settings verification](review/2026-12-02/runtime-architecture/review.md#preserve-whole-value-operator-settings)

Local balances, risk rates and fee assumptions require finite numeric
values. A boolean in one of those fields uses its numeric default.
[Numeric profile settings verification](review/2026-12-02/runtime-architecture/review.md#preserve-numeric-amounts-and-rates-in-operator-profiles)

The backtest panel warns when a requested model is missing or its file
cannot be decoded as a usable model. A false `model_loaded` field records
a neutral baseline run. The CLI backtest, equity chart and evaluation
return a model diagnostic for a malformed artifact.
[Backtest workflow](../README.md#run-a-bounded-backtest) · [Corrupt model verification](review/2026-12-04/market-coverage-evidence/review.md#handle-corrupt-model-files-through-ordinary-replay)

For a standard backtest, the saved signature must match the selected
strategy's feature order, windows and label threshold. Select an objective
for an advanced model to recreate the feature configuration stored in the
artifact. The candle panel rejects advanced artifacts that require
aggregate trades. Legacy models without a signature use the panel's feature
defaults and are checked against the generated row dimension.

## AI review admission

After deterministic evidence checks, Model Lab review measures the complete
prompt, including instructions, response schema and selected evidence. A
prompt above the character limit produces a blocked result with the original
report digest before any provider capability, provenance or generation call.
[Review verification](review/2026-12-04/selection-risk-evidence/review.md#check-review-prompt-size-before-provider-preflight)

## Financial Sanity Standard

Model artifacts must pass the built-in financial sanity gate before they can be
treated as live-ready, AI-reviewable, or suitable for optimization evidence.
The gate enforces:

- finite model parameters and matching feature dimensions,
- bounded learning-rate, regularization, class-weight, threshold, and
  probability-temperature settings,
- promoted-model probability calibration evidence with calibrated Brier score
  `<=0.35` and expected calibration error `<=0.20`; missing calibration
  evidence blocks execution-validated artifacts,
- positive accepted row counts and finite objective scores,
- complete data-coverage metadata with no failed integrity status,
- generated backtest accounting identities for cash, fees, trade count,
  exposure, trade P&L, exit reasons, net-P&L win rate, trade-level timestamps,
  prices, returns, and equity-curve drawdown,
- objective acceptance fails closed when the generated backtest has any blocking
  financial-sanity reason; positive P&L, market edge, or drawdown values are not
  promotable when the underlying ledger is incoherent,
- objective path quality, including gross profit/loss, profit factor,
  expectancy, average trade return, return dispersion, loss streaks, and
  single-trade profit concentration,
- accepted stress, temporal robustness, and portfolio-risk reports,
- accepted outcomes require passed selection-risk evidence for each accepted
  objective, including positive deflated score, positive trial count, no
  rejection reasons, and passed/skipped overfit diagnostics,
- accepted outcomes require real purged walk-forward evidence for each accepted
  objective. A skipped report such as `insufficient_rows_for_purged_walk_forward`
  is not promotion evidence; accepted reports must contain positive fold count,
  all folds accepted, positive worst score, positive worst realized P&L, and
  bounded worst drawdown,
- market-edge acceptance fails closed when the underlying generated backtest
  fails financial sanity; positive edge, profit factor, or bootstrap evidence
  cannot override incoherent cash, trade, exposure, or equity-curve math,
- accepted stress validation must include nonzero scenario evidence, finite
  nonnegative worst P&L, and bounded drawdown; accepted temporal robustness must
  include nonzero window evidence, consistent accepted-window counts, bounded
  accepted-window rate and sign-test p-value, finite bootstrap lower mean
  return, and explicit statistical-edge acceptance,
- accepted outcomes require an accepted portfolio-risk report; missing or failed
  portfolio evidence blocks the artifact,
- accepted portfolio symbol evidence with non-empty, unique, internally
  consistent top-level, portfolio, and outcome symbol sets,
- accepted AI uplift evidence must include finite baseline, AI, and delta
  metrics for realized P&L, ROI, drawdown, expectancy, profit factor, trade
  count, win rate, liquidation count, loss streak, and downside return/risk,
  plus model-size evidence that satisfies the uplift policy. The v5 contract
  records the exact source alias for each metric, requires matching aliases
  between treatments, normalizes explicit percentage aliases, and independently
  recomputes every serialized delta as AI minus baseline,
- accepted AI uplift evidence must also include paired holdout statistical
  evidence: sample count, positive paired-delta count/rate, one-sided sign-test
  p-value, and positive mean paired delta. Missing, weak, or nonpositive
  paired evidence blocks the artifact even when aggregate AI P&L is higher.
  Aggregate realized P&L, ROI, and expectancy must each improve strictly while
  maximum drawdown cannot worsen. Counts, rates, and sign-test p-values must be
  internally consistent. The ordered rejection trace is part of the evidence
  contract: refactors may decompose policy, period, statistical, and risk
  checks, but cannot reorder, omit, or relabel a reason without an explicit
  schema decision,
- bounded drawdown, CVaR, deployed weight, plain effective symbol count,
  correlation-adjusted effective symbol count, correlation, and cluster
  exposure metrics.

The complete serialized financial-sanity report is an evidence contract, not
just its final `allowed` flag. Check order, status, label, detail, path, metric,
and limit are fingerprinted for representative accepted and rejected backtest
and model-lab reports. A refactor may decompose implementation paths, but it may
not reorder or relabel those diagnostics without an explicit schema decision
and corresponding consumer migration.

Live/readiness feature-drift evidence is also part of this standard. It compares
current rows with the model's fitted feature means and standard deviations, then
tracks maximum absolute z-score, mean absolute z-score, and the fraction of
feature values past the warning threshold. A broad mean shift is treated as
model-risk evidence even when no single feature is an extreme outlier, because a
calibrated classifier is no longer operating on the distribution it was fitted
to.

Portfolio VaR/CVaR and drawdown use actual cap-constrained equity weights.
When the single-asset allocation cap prevents full deployment, the undeployed
portion remains explicit cash reserve with zero return; it is not normalized
away into the risky sleeve. Effective symbol count is still measured on the
deployed sleeve so diversification quality remains visible.

These checks are intentionally conservative. They follow the practical model
risk themes in the April 17, 2026 interagency revised model-risk guidance:
sound model development and use, validation and monitoring, conceptual
soundness, outcomes analysis, governance, and controls. They also align with
Basel-style market-risk backtesting discipline: compare predicted risk with
subsequent trading outcomes and treat exceptions as model-quality evidence, not
as cosmetic reporting.

References:

- Federal Reserve SR 26-2 revised model-risk guidance:
  <https://www.federalreserve.gov/supervisionreg/srletters/SR2602.pdf>
- OCC Bulletin 2026-13 model-risk guidance summary:
  <https://www.occ.gov/news-issuances/bulletins/2026/bulletin-2026-13.html>
- Basel Committee market-risk backtesting framework:
  <https://www.bis.org/publ/bcbs22.pdf>
- SEC/FINRA market-access risk-control context:
  <https://www.finra.org/rules-guidance/key-topics/market-access>
  and
  <https://www.sec.gov/rules-regulations/staff-guidance/trading-markets-frequently-asked-questions/divisionsmarketregfaq-0>
- scikit-learn probability calibration guide, which notes that Brier loss
  combines calibration and discriminatory power and should not be treated as a
  stand-alone calibration proof:
  <https://scikit-learn.org/stable/modules/calibration.html>
- NIST AI RMF Measure guidance and NIST AI 800-4 deployed-monitoring guidance,
  which treat data drift, model drift, performance degradation, and ongoing
  monitoring controls as lifecycle risks:
  <https://airc.nist.gov/airmf-resources/playbook/measure/>
  and
  <https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.800-4.pdf>
- NIST metrics guidance and the CFA Institute GIPS overview, which support
  explicit, consistent measurement methods and comparable after-cost
  performance evidence:
  <https://www.nist.gov/itl/ai/ai-standards-and-guidelines-group/metrics-and-measures>
  and
  <https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/overview-of-the-global-investment-performance-standards>

## Market Edge Requirement

Profit alone is not accepted as evidence of a useful algorithm. A candidate must
show net market edge: realized P&L must beat the same-notional buy-and-hold
baseline after fees, spread, slippage, latency/liquidity stress, and the current
risk profile's position sizing. Objective acceptance now rejects candidates
whose `edge_vs_buy_hold / starting_cash` is below the profile threshold:

- conservative: `0.20%`,
- regular: `0.30%`,
- aggressive: `0.50%`.

This is intentionally a first-line filter, not the whole proof. Model-lab still
requires temporal robustness, stress validation, portfolio-risk acceptance,
statistical-edge evidence, financial sanity, and full data provenance. The edge
threshold is designed to reject tiny noisy improvements before the more
expensive validation layers run.

The standard follows three research cautions:

- White's Reality Check: selected strategies can look good by chance after data
  reuse, so benchmark outperformance needs explicit testing.
- Bailey and Lopez de Prado's Deflated Sharpe Ratio work: backtest selection,
  non-normal returns, and multiple trials inflate apparent performance.
- Harvey, Liu, and Zhu's multiple-testing research: a newly discovered edge
  needs a higher hurdle than ordinary single-test significance.

The code now emits a `market_edge` evidence report for training, stress, and
temporal validation payloads. Accepted model-lab artifacts are blocked by the
financial-sanity gate if any nested stress scenario or temporal window contains
failed market-edge evidence. The report captures:

- benchmark P&L and strategy P&L,
- net edge as a percentage of starting capital,
- closed-trade and sample counts,
- profit-factor and expectancy evidence when available,
- sign-test p-value over trade/window samples,
- bootstrap lower mean return,
- downside-return risk ratio using downside deviation, so a profitable result
  with one dominating loss cannot pass only because average P&L is positive,
- failed checks as stable machine-readable strings.

This makes "edge over the average market" explicit: a model must show audited
net outperformance over the same-symbol passive market benchmark, then preserve
that edge through adverse execution assumptions and chronological replay before
it can be promoted.

References:

- White, "A Reality Check for Data Snooping":
  <https://www.ssc.wisc.edu/~bhansen/718/White2000.pdf>
- Bailey and Lopez de Prado, "The Deflated Sharpe Ratio":
  <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551>
- Harvey, Liu, and Zhu, "... and the Cross-Section of Expected Returns":
  <https://www.nber.org/system/files/working_papers/w20592/w20592.pdf>

## Current Status

No repo-facing ROI, P&L, win-rate, or drawdown claim is made here. Regenerate
validation from real source data and attach full provenance before publishing
model performance.
