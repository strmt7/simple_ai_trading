# Documentation

## Run or recover a session

| Task | Guide |
| --- | --- |
| Install from source and verify the local runtime | [Getting started](../README.md#install-from-source) |
| Open the terminal console or inspect local reports in the plain shell | [Local diagnostics](../README.md#local-diagnostics-and-profile-selection) |
| Export closed candles, inspect coverage and select training inputs | [Market data for research](../README.md#prepare-market-data-for-research) |
| Run and inspect a bounded CPU backtest | [Backtest workflow](../README.md#run-a-bounded-backtest) |
| Select CPU, GPU or DirectML | [Compute portability](DIRECTML_GPU.md) |
| Configure Binance paper, testnet or Demo Trading | [Binance runbook](../LIVE_TESTNET_RUNBOOK.md) |
| Reopen the original profile, Stop and inspect retained obligations | [Runtime control and storage](RUNTIME_CONTROL_STORAGE.md) |
| Verify paper latency, costs and fill assumptions | [Live-market simulation](LIVE_MARKET_SIMULATION.md) |
| Run a Polymarket paper investigation | [Polymarket paper trading](POLYMARKET_PAPER_TRADING.md) |
| Review the Polymarket execution boundary | [Polymarket execution](POLYMARKET_LIVE_EXECUTION.md) |
| Prepare and verify a release candidate | [Package workflow](release.md) · [Release implementation guide](RELEASE_IMPLEMENTATION_GUIDE.md) |

## Understand the architecture

| Topic | Guide |
| --- | --- |
| Order ownership, Stop, recovery and release acceptance | [Capital protection](CAPITAL_PROTECTION_ARCHITECTURE.md) |
| Data provenance and time cutoffs | [Data provenance policy](DATA_PROVENANCE_POLICY.md) |
| Chronological evaluation, promotion and contamination controls | [Model and signal validation](MODEL_AND_SIGNAL_VALIDATION.md) |
| Model and AI selection | [AI model selection](AI_MODEL_SELECTION.md) |
| External integration boundaries | [Integrations](INTEGRATIONS_PLAN.md) |
| Related open-source architecture | [Repository comparison](SIMILAR_TRADING_REPOS_REVIEW.md) |
| Report a security issue | [Security policy](../SECURITY.md) |

## Research and evidence

- The [Binance status page](model-research/action-value/latest-status/README.md)
  records the current decision and links [completed metrics and charts](model-research/action-value/latest/README.md).
- The [Polymarket status page](model-research/polymarket/latest/README.md)
  records rejected, open and blocked experiments.
- The [local AI comparison](ai/risk-review/latest/comparison.json) records
  the observed model comparison.
- [Microstructure availability](microstructure/availability.json) records
  the public archive boundary used for event-level research.

Research receipts, raw evidence, generated charts and frozen rounds retain
their original source bindings. Current status pages identify which results
are relevant to the maintained application. [Research program](MODEL_RESEARCH_AND_OPTIMIZATION.md)

## Develop and review

- Start with the [contribution standard](../CONTRIBUTING.md) and
  [current continuation](CONTINUATION.md).
- Use the [development plan](DEVELOPMENT_PLAN.md) and
  [work graph](DEVELOPMENT_WORK_GRAPH.json) for implementation and verification.
- Follow the [agent workflows](AGENT_WORKFLOWS.md),
  [main-only policy](MAIN_ONLY_BRANCH_POLICY.md) and
  [publication contract](AI_COMMIT_IDENTITY.md).

Check behavior against the current source, generated command help and
relevant tests before changing an operational claim. Record the revision,
scope and remaining checks in the linked review evidence.
