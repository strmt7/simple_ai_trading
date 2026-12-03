# Binance Non-Mainnet Runbook

Use the Binance paper, testnet or Demo Trading workflow for BTC, ETH and SOL.
Choose the market, runtime and original session profile at the start of the
run. Keep that profile selected through interruption, Stop and recovery.
[Installation](README.md#install-from-source) · [Profile selection](docs/RUNTIME_CONTROL_STORAGE.md#select-the-original-session-directory)

## Preflight

Check the locked runtime and local readiness before launching a session.

```text
uv run --locked simple-ai-trading doctor
uv run --locked simple-ai-trading compute
uv run --locked simple-ai-trading status --compact
uv run --locked simple-ai-trading api-budget --compact
```

For a configured testnet or Demo account, check the tradable universe,
scope, ownership and retained obligations. Verify that known API windows
remain below 80% utilization and the current universe passes liquidity
checks. AI is optional and requires a qualified runtime and model.

```text
uv run --locked simple-ai-trading universe
uv run --locked simple-ai-trading reconcile --data-dir "<original-profile>"
uv run --locked simple-ai-trading risk --paper
```

## Prepare Evidence

Use the evidence commands only with the intended input population and
evaluation scope. Review the report's source cutoff, gaps, spread, fees,
holdout, trade count, drawdown and authority before promoting a model or
changing execution settings.
[Provenance](docs/DATA_PROVENANCE_POLICY.md) · [Model validation](docs/MODEL_AND_SIGNAL_VALIDATION.md)

```text
uv run --locked simple-ai-trading data-health --json
uv run --locked simple-ai-trading model-lab --market futures --quote-asset USDT --interval 1s
uv run --locked simple-ai-trading backtest-chart --output data/backtest-performance.svg
```

## Run Paper Mode

Use the same profile for the session and every later command. Pause closes
entry admission. Stop records a request to reduce tracked owned exposure.
The operator can verify the retained results after the original writer exits.

```text
uv run --locked simple-ai-trading autonomous start --paper --data-dir "<paper-profile>"
uv run --locked simple-ai-trading autonomous status --data-dir "<paper-profile>"
uv run --locked simple-ai-trading autonomous pause --data-dir "<paper-profile>"
uv run --locked simple-ai-trading autonomous stop --data-dir "<paper-profile>"
```

If the profile remains in `STOPPING`, inspect the original paper journal
and position pair. Choose `spot` or `futures` to match the run. The report
can identify a retained fill or an unfinished paired replacement.
[Paper recovery procedure](docs/RUNTIME_CONTROL_STORAGE.md#inspect-a-retained-paper-close)

```text
uv run --locked simple-ai-trading positions --data-dir "<paper-profile>" --paper-recovery futures
```

## Interruptions

1. Block new exposure and retain the original session profile.
2. Restore connectivity and reconcile exact owned IDs, fills, balances and
   positions using the selected venue and profile.
3. Keep ambiguous submissions unresolved until their exact retained evidence
   identifies an outcome.
4. Verify current market data and API usage before a new decision. Apply the
   configured cooldown and follow the relevant recovery procedure.

Exchange-only exposure, local-only exposure, unknown orders, quantity drift,
stale books, damaged ledgers and unresolved fills require reconciliation.
[Execution and outage assumptions](docs/LIVE_MARKET_SIMULATION.md)
