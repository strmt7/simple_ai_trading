# Runtime architecture and source review

The source inventory starts at `4d8a1e4fb3258f9305293388c12c750bc23bdb29`.
It counted 6,095 tracked paths. The selected runtime, native, tooling, test and
CI scopes contain 2,196 UTF-8 paths and 1,056,090 lines. The manifest digest is
`1a469dbef84ae4d0bdc49b68d53512d75c1aeeaa047d51e3a8981bf18769010a`.
Root configuration, other file types, documentation, retained data and binary
artifacts have separate review needs. The inventory establishes scope.

## First reviewed ranges

These are exact working-source Git blobs for the CPU feature candidate. Each
range received a semantic review of its callers, units, lifecycle and failure
routes. Reopen a range when its blob changes and propagate the impact to its
callers and tests. [Feature verification](../binance-owned-cpu-features/evidence.json)

| Source | Lines | Git blob | Review result |
| --- | ---: | --- | --- |
| `owned_worker.py` | 1–53 | `618de8b1a3773ca7111089411aae2ea36e868355` | Fixed interpreter/module launch. The Linux child sets a parent-death signal and checks parent identity around registration. |
| `owned_worker_channel.py` | 1–50 | `f28db72c21bb094e39646edd60eea39449b40847` | Bootstrap and socket-share lengths are checked before use. The complete-read helper distinguishes clean EOF, truncation and deadline expiry. |
| `owned_worker_process.py` | 1–100 | `68457537cbecac61be96a8b04f8005b2db174529` | Windows enrollment precedes resume. Linux closes inherited handles and terminates the owned process group. Cleanup faults surface to the controller. |
| `binance_cpu_scoring.py` | 1–327 | `3e57485f10d5b058a94d05b249680a7434f1d37b` | Requests bind to the accepted model, sequence, frame and deadline. Stop reaches owned reduction before teardown. Abrupt interruption before bootstrap readiness can leave the temporary model file. |
| `binance_cpu_features.py` | 1–130 | `ac48203d16a140aad271a4c6cf6b3c98217130d2` | The observation clock excludes unfinished candles. The latest row retains every feature and activity value. Prior rows retain only the fields read by the regime and liquidity policies. |
| `liquidity_session.py` | 1–163 | `552eb6bdc4dafb24d13e11dab9ead84a232df88e` | Trailing windows exclude the current bar from the comparison sample. The UTC bucket and volume interfaces work with both complete model rows and projected observations. |
| `cli.py` | 17800–18165 | `d89107a7bf0ef86da430da1800730db9a95ab51f` | Startup model admission, market reads, telemetry and policy remain parent-owned. Candle reads, fallback prices and optional external inputs are the next blocking decision paths. |

The installed storage review checked `runtime_control.py` blob
`c99d76f6f152131cd950267ef2ec87cf4f1bb38a` at lines 538–574, 855–868 and
1096–1155. It traced WAL setup, integrity checks, snapshot closure and the
separate writer interlock through Stop and rollback. It also checked the new
identity and held-reader probes at lines 43–89 and 403–450 in
`tools/smoke_windows_beta_bundle.py` blob
`2a55ca69a2245a6f692c5e7f63b5084590ea52f7`. The candidate uses the installed
SQLite engine and tests concurrent reads and Stop on a private profile.
[SQLite candidate acceptance](../sqlite-candidate-acceptance/evidence.json)

## Architecture decisions and acceptance

1. Keep the durable operator lease, Pause epoch, admission and native writer
   in the controller. Put observation and inference that can stall in owned,
   bounded workers. Verify a response after each work phase and recheck
   authority at dispatch. On interruption, preserve original order ownership
   and leave uncertain writes available to exact reconciliation.
2. Make public decision reads interruptible next. Keep existing clients in
   charge of retry policy, rate accounting and response interpretation. The
   worker should carry only the selected public observations. Prove native
   pacing and retry metadata alongside the blocked-reader Stop case.
3. Give operators reproducible evidence for decisions, fills and recovery.
   The proposed product distinction is an operator-controlled profile that
   links a replay to the exact observation, model, admission decision and
   owned order evidence. Verify field lineage, byte-preserving upgrade and
   separate signed, paper and observational scopes before making a product
   claim. Keep the venues independently qualified.
4. Continue by exact file and line ranges across dispatch, accounting,
   reconciliation, model evaluation, native UI and deployment, then cover the
   remaining code, tests, configuration and instructions. Record open defects
   and their regression proof. Keep protection and provenance decisions for
   immutable results. Final review requires complete coverage against the
   actual release candidate.

Use the repository's isolated Crawl4AI procedure for current primary technical
sources. Start with venue API contracts, process lifetime and durable storage.
Then add native installation and accessibility, evaluation methodology and
product comparisons. Bind decisions to retained source receipts, local source
and tests. [Primary-source research](research.md) · [Research procedure](../../../CRAWL4AI_RESEARCH.md) · [Release guide](../../../RELEASE_IMPLEMENTATION_GUIDE.md)
