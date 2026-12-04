# Simple AI Trading

<!-- BEGIN GENERATED BADGES -->
[![License](https://img.shields.io/github/license/strmt7/simple_ai_trading)](https://github.com/strmt7/simple_ai_trading/blob/main/LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/strmt7/simple_ai_trading/ci.yml?branch=main&label=CI)](https://github.com/strmt7/simple_ai_trading/actions/workflows/ci.yml)
[![CodeQL](https://img.shields.io/github/actions/workflow/status/strmt7/simple_ai_trading/codeql.yml?branch=main&logo=github&label=CodeQL)](https://github.com/strmt7/simple_ai_trading/actions/workflows/codeql.yml)
[![super-linter](https://img.shields.io/github/actions/workflow/status/strmt7/simple_ai_trading/super-linter.yml?branch=main&label=super-linter)](https://github.com/strmt7/simple_ai_trading/actions/workflows/super-linter.yml)
[![Ruff](https://img.shields.io/github/actions/workflow/status/strmt7/simple_ai_trading/ruff.yml?branch=main&logo=python&label=Ruff)](https://github.com/strmt7/simple_ai_trading/actions/workflows/ruff.yml)
[![Vulture](https://img.shields.io/github/actions/workflow/status/strmt7/simple_ai_trading/vulture.yml?branch=main&logo=python&label=Vulture)](https://github.com/strmt7/simple_ai_trading/actions/workflows/vulture.yml)
[![cocoindex-code](https://img.shields.io/static/v1?label=&message=cocoindex-code&color=555&logo=github&logoColor=white)](https://github.com/cocoindex-io/cocoindex-code)
[![andrej-karpathy-skills](https://img.shields.io/static/v1?label=&message=andrej-karpathy-skills&color=555&logo=github&logoColor=white)](https://github.com/multica-ai/andrej-karpathy-skills)
<!-- END GENERATED BADGES -->

Simple AI Trading is a Windows-first research and operator application for
BTC, ETH, and SOL. Its CLI and native Win32 application share the same Python
backend and generated command contract. The repository is in development.

| Surface | Available workflow |
| --- | --- |
| Binance | Paper simulation, testnet and Demo Trading within the configured account and market scope |
| Polymarket | Independent BTC research and execution boundary, disabled by default |
| Operator controls | Profile-scoped status, owned execution, durable Stop and retained evidence for recovery |
| Models | Causal research, sealed holdouts and recorded acceptance decisions |
| Local AI | An optional risk overlay that can veto or reduce a proposal within deterministic controls |

The current research registry records zero qualified stable edges. Treat
paper results and model scores as research evidence. [Current evidence](docs/README.md#research-and-evidence)

## Install from source

On Windows, start with CPython 3.11 or newer. The installer provisions a
locked package manager, a private Python 3.13 interpreter and dependencies
in application-owned storage. It verifies package hashes and reports the
exact interpreter to use.

```powershell
$installation = python tools/install_environment.py | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Installation failed.' }
$env:SIMPLE_AI_TRADING_PYTHON = $installation.python
& $installation.python -m simple_ai_trading --help
```

Use `--storage <directory>` to choose application-owned storage. Each lock
and feature profile receives a separate environment. A failed installation
can be diagnosed in its original directory. Choose fresh storage to repeat
setup after an unrecoverable installation failure.

For an existing development checkout, install uv 0.13.7 and synchronize
the lock. The installer accepts uv releases from 0.12.1 through 0.13.x.

```text
uv sync --locked --group test
uv run --locked simple-ai-trading --help
```

The base package supports CPython 3.11 through 3.14. HftBacktest conversion
uses the `microstructure` extra on Python 3.11 through 3.13. On Python 3.14,
`microstructure-capture --no-convert` retains raw capture output. GPU and
DirectML are separate feature profiles. [Compute portability](docs/DIRECTML_GPU.md) · [Dependency and package checks](docs/release.md)

## Local diagnostics and profile selection

Run these commands from the environment serving the application.

```text
uv run --locked simple-ai-trading compute
uv run --locked simple-ai-trading status --compact
uv run --locked simple-ai-trading doctor
uv run --locked simple-ai-trading autonomous --help
```

Run `simple-ai-trading menu` from an ANSI terminal for the full-screen console.
Use the plain shell for built-in help, local reports and installed commands.
Inside it, `/intervals futures` lists the native candle intervals, `/backtests`
lists readable local reports and `/quit` exits. The `objectives` command shows
the available strategy objectives.

```text
simple-ai-trading shell
simple-ai-trading objectives
```

Select the same autonomous data directory when checking an existing session
from a different working directory or installation. It contains the state
marker, position pair and execution evidence for that session. Quote the
path when it contains spaces.

```text
simple-ai-trading shell --data-dir "<absolute-original-profile>"
simple-ai-trading autonomous status --data-dir "<original-profile>"
simple-ai-trading positions --data-dir "<original-profile>" --stats
```

In a bound shell, `/status` shows the selected directory. `/auto status`,
`/auto pause`, `/auto resume` and `/auto stop` use the same controls as
`autonomous`. A recorded Stop can still have pending reconciliation.
Use `autonomous start --help` to choose a mode and start a worker.

The paper recovery report compares the original position pair with the
existing paper journal once the writer has exited. Use `spot` or `futures`
to match the session. A pending paired replacement or an unreadable journal
appears as unavailable. [Profile and recovery procedures](docs/RUNTIME_CONTROL_STORAGE.md#select-the-original-session-directory)

```text
simple-ai-trading positions --data-dir "<original-profile>" --paper-recovery spot
```

## Paper and testnet operation

Choose the approved market and account scope, verify data health and
resolve any pending order or position obligations before Start. The
non-mainnet runbook covers configuration, reconciliation and observable
Stop behavior. [Binance runbook](LIVE_TESTNET_RUNBOOK.md) · [Simulation assumptions](docs/LIVE_MARKET_SIMULATION.md)

The conservative, regular and aggressive profiles have futures leverage
defaults of 5x, 10x and 15x. The application caps leverage at 20x and keeps
Spot at 1x. The amount traded is subject to liquidity, drawdown,
ownership, reconciliation and model gates. Profit reinvestment is off by
default and requires an explicit acknowledgement to enable.

A paper Stop can remain in `STOPPING` while the position pair or retained
journal still shows an obligation. Review the selected profile before
interpreting the Stop result. [Runtime and Stop storage](docs/RUNTIME_CONTROL_STORAGE.md)

## Prepare market data for research

`fetch` reads public candles for the configured market and writes closed
records in chronological order. The JSON includes native trade counts,
quote volume and taker-buy volumes.

```text
simple-ai-trading fetch --symbol BTCUSDC --interval 1m --limit 500 --output data/btc-1m.json
```

Inspect an existing SQLite series with `data-health` from the base install.
Add `--require-verified-checksum` to require completed archive evidence.
Use `--start-ms`, `--end-ms`, or both to limit candle opens by inclusive
UTC epoch milliseconds.
The JSON report includes `verified_native_archive_rows` for current candles
still linked to verified native kline ZIPs.

```text
simple-ai-trading data-health --db data/market_data.sqlite --symbol BTCUSDC --market spot --interval 1m
```

`train-suite --input data/btc-1m.json` uses that local JSON. Supply the
matching `--symbol` to enable durable holdout reservations. Model Lab
ranks symbols using public market data. It can train on recent closed
exchange candles, `--full-history` or an existing `--market-db`.
[Data provenance](docs/DATA_PROVENANCE_POLICY.md) · [Evaluation procedure](docs/MODEL_AND_SIGNAL_VALIDATION.md#source-selection-and-terminal-reservations)

## Run a bounded backtest

Use a local candle file and choose dates covered by that file. This
example uses the Spot market and runs on the CPU.

```text
simple-ai-trading backtest-panel --market spot --interval 1m --input data/btc-1m.json --from-date 2026-01-01 --to-date 2026-01-02 --tag btc-check --compute-backend cpu
```

The bounds include candle closes. A date-only end includes the last
millisecond of its UTC day. You can also supply ISO datetimes with
offsets or integer epoch milliseconds.

Omit `--model` for the neutral baseline, or provide a compatible saved
model. The CLI identifies a fallback to the neutral baseline and the
report records `model_loaded` as false. Each run writes
its own JSON file under `data/backtests`. Use `/backtests` in the plain
shell to find local reports.
[Window and report evidence](docs/review/2026-12-04/market-coverage-evidence/review.md#qualify-backtest-windows-and-publish-each-report)

## Native Windows application

Build with installed Visual Studio C++ Build Tools, then launch the
application from the checkout.

```powershell
powershell -ExecutionPolicy Bypass -File tools\build_native_windows.ps1
.\run-gui.cmd
```

The Overview, Trading, Research, Risk, Data, System and Settings pages use
the generated backend command contract. A contract mismatch blocks Start
and advanced workflows while preserving Pause and Stop. Binance and
Polymarket each have a separate Stop control. [Windows build and package](docs/release.md)

## Execution and research controls

```mermaid
flowchart LR
    D["Verified source data"] --> P["Model proposal"]
    P --> A["Optional AI veto or reduction"]
    A --> R["Deterministic admission"]
    O["Owned order and position evidence"] --> R
    V["Current venue reconciliation"] --> R
    R -->|eligible| E["Scoped executor"]
    R -->|blocked| S["Block, wait, or reconcile"]
    E --> O
    S --> O
```

Venue evidence must establish order ownership, fills, fees and inventory.
The execution writer and Stop authority remain independent of model and AI
availability. API usage at or above 80% of a known limit blocks a new
automatic session. Reconnect starts with reconciliation, then observes
fresh market state before admitting more action.
[Capital protection](docs/CAPITAL_PROTECTION_ARCHITECTURE.md) · [Polymarket execution](docs/POLYMARKET_LIVE_EXECUTION.md)

The research pipeline verifies source availability, cost assumptions,
chronological splits and terminal holdouts.
Feature contract `l1-tape-causal-v8` defines the 107-feature order for the
Binance exact-BBO path. The evidence pages link the accepted inputs,
rejected candidates and remaining qualification.
[Binance evidence](docs/model-research/action-value/latest-status/README.md) · [Polymarket evidence](docs/model-research/polymarket/latest/README.md) · [Model validation](docs/MODEL_AND_SIGNAL_VALIDATION.md)

## Develop and verify

The broad local suite includes Polymarket fixtures that check the pinned
SDK package versions. Install the live extra for that test scope. The
fixtures use local evidence and test doubles.

```text
uv sync --locked --group test --extra polymarket-live
uv run --no-sync ruff check .
uv run --no-sync ruff format --check path/to/changed.py
uv run --no-sync python tools/update_readme_badges.py --check
uv run --no-sync python -m tools.prepare_test_history
uv run --no-sync python -m pytest -q
```

Development takes place on `main`. Read the contribution standard and
runtime work plan for code review, documentation, release acceptance and
outstanding environment requirements.
[Contributing](CONTRIBUTING.md) · [Documentation](docs/README.md) · [Implementation guide](docs/RELEASE_IMPLEMENTATION_GUIDE.md)

Use the `cocoindex-code-search` procedure for broad source discovery and
`rg` for exact paths, text and symbols. [Agent workflows](docs/AGENT_WORKFLOWS.md)
