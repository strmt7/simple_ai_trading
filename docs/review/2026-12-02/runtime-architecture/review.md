# Runtime architecture and source review

The source inventory starts at `4d8a1e4fb3258f9305293388c12c750bc23bdb29`.
It counted 6,095 tracked paths. The selected runtime, native, tooling, test and
CI scopes contain 2,196 UTF-8 paths and 1,056,090 lines. The manifest digest is
`1a469dbef84ae4d0bdc49b68d53512d75c1aeeaa047d51e3a8981bf18769010a`.
Root configuration, other file types, documentation, retained data and binary
artifacts have separate review needs. The inventory establishes scope.

At `72966dc485c2039e6f3da8d5376b51eb39dc54c3` with `src/` tree
`a196cc72fdfc95517deb13a1aa656ef1e6e260bc`, CPython 3.11.18 compiled all
2,198 tracked Python files and 1,057,049 physical lines with zero syntax
failures. The inventory SHA-256 was
`c99df7c9bd49c56ed2cff202318706af4bf65b019246c03f6f962c098d0e1671`.
Semantic review continues by exact source range and contract.

The 599 application modules had 2,339 direct module-level local import
edges. The AST inventory found zero cycles and zero unresolved direct local
imports in that scope. Its source and edge receipt SHA-256 was
`3eebebc7110b82ab6fac6c1f391da35924a744e39657071df84d445fca34278a`.
Guarded and dynamic imports require their own caller and installed tests.

The restart recovery revision `178c7d4e509e6fbb518a3e8e2990bf584da54912`
has `src/` tree `039623b6d705fcccd3818c37597176edaf18b0cf`. The locked
compiler passed 2,198 tracked Python files and 1,057,229 physical lines with
zero syntax failures. The changed application module retained the same
module-level imports. The inventory SHA-256 was
`61bda380bc376b4ed16a2536c1907413e7970faef32f83c7ce7b57cc8a0450aa`.
[Reviewed restart ranges](../polymarket-stop-write-cutoff/review.md#stop-with-a-missing-order-view-after-process-exit)

At `e7ec9d50904ef95491d81c940dd47700d9f131c2`, app tree
`814331e357426708ea5ade59f1b3d34daa09769e`, the locked compiler passed 2,198
tracked Python files and 1,057,394 physical lines with zero syntax failures.
The change retained the direct module-level imports of both
affected application modules. The inventory SHA-256 was
`62afa9c1f49ae1bf32b078cde07a44357f6dcfb718d2822e6b998b5fded165bf`.
[Reviewed terminal evidence ranges](../polymarket-stop-write-cutoff/review.md#terminal-evidence-for-partial-resting-orders)

At `5f05782dea148f291a0b5b2846750641b2868eed`, app tree
`2d033a5550e25ec018883d71cef6ac5fb9ba2fd7`, locked CPython 3.11.18
compiled 2,200 tracked Python files and 1,058,273 physical lines with zero
syntax failures. Git supplied every input blob. The ordered path and content
digest was `b15595e1c09cda84b1842e5ca3a2933a2dec86dbb869d5671a3a6b6a253337c5`.
Semantic review traced the new cash and packaging paths through their
callers and failure behavior. The remaining source ranges still need review.
[Cash and recovery review](../paired-spot-cash/review.md) · [Packaging review](../release-distribution-identity/source-parity.md)

A private copy of the developer index refreshed in temporary storage after
the primary disk reached its space limit. The checked intermediate worktree
digest was `6c61b073645ec94698ffcbd3ef5ed663`. The index reported 2,319
files and 58,731 chunks. A five-result query for earlier Spot order and
trade ownership returned the ordinary cash implementation and its original
close-projection test. Both source ranges were inspected directly. The query
receipt SHA-256 is `9823a7682636df67a25f45d7ddaaee17746823ff2311737aba94334e53b0013d`.
The verified index used a Python 3.11 wrapper with its pinned 3.11 client.
The 3.13 wrapper failed to load the client's compiled message codec.

Both tracked POSIX launchers passed `sh -n`. Both TOML files and all six
GitHub workflow YAML files parsed. The portable syntax inventory SHA-256
was `2ca6a25547882e35a538dc09999f8603db70a8af3720e1082b4f03ecc2145167`.
The hosted Windows job exercises the normal native launcher and candidate
workflow. Physical desktop acceptance remains a deployment check.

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

## Spot observation review

| Source | Lines | Git blob | Review result |
| --- | ---: | --- | --- |
| `api.py` | 52–73, 381–387, 430–626 | `effdc037afda99bd9c31138d449eaa8687278e89` | Decision delegation belongs to the selected client and public endpoints. The existing parser, throttle and retry policy interpret native results. Signed calls keep the native writer path. |
| `binance_cpu_public_reads.py` | 1–148 | `7d6db905f6c46fb993e6adfe1d60d6c534ad0f9a` | Spot origin, symbol, interval and venue limit bind the request. Streaming responses retain bounded bytes and the status and headers read by the parent. |
| `binance_cpu_scoring.py` | 1–460 | `d10de0f4ad427d72724d58bcecc34ab4221add02` | The current worker binds public observation, features and scoring to one model session and framed sequence. Pacing, reply and retry waits observe Stop. Configured transport and USD-M acceptance remain separate. |
| `autonomous.py` | 1051–1118 | `cac8fbef8fdaa1efeb97dacf51d43398b08eb63c` | The owned Stop path can proceed without an optional additional quote after an interrupted decision. It retains reconciliation and uses the terminal fill for recorded closing values. |
| `cli.py` | 17800–18172 | `827b61c308b551a20904013c490bee3eaf99fdb5` | Public candle and price reads through the normal direct Spot decision use the owned worker. The complete latest feature row and durable admission remain part of the controller's decision. |

[Spot observation verification](../binance-owned-spot-observations/evidence.json)

## Native input and scaling review

| Source | Lines | Git blob | Review result |
| --- | ---: | --- | --- |
| `native/windows/src/main.cpp` | 145–250, 398–480, 535–565, 1429–1454 | `ac3e443f9c89fdcc61b0d3c703d65d3ee7f11acd` | Startup and minimum sizing use DPI-qualified frames. A DPI change applies the suggested bounds, rebuilds fonts and refreshes layout. Initial focus reaches navigation, Tab uses standard focus traversal and navigation shows a focus cue. The dry-run probe suppresses status workers and leaves the activity log unchanged. |
| `tools/validate_native_windows_layout.ps1` | 81–102, 206–213 | `2e8a208eb4ae7df1029fc90d6a20c58c97898715` | The layout audit owns a separate bounded probe process. It restores the caller's smoke setting, reaps a timed-out probe and releases its process handle. |

The probe uses a synthetic Win32 DPI message on the actual native window.
Exercise physical multi-monitor moves, desktop scaling, assistive technology
and all seven pages on the intended installed package before accessibility
acceptance. [Native source research](research.md#native-interface-and-comparison)

The focused Linux source and packaging checks passed 132 tests on each of
Python 3.13 and locked Python 3.11. Each run skipped 32 Windows-only cases.
The platform-independent C++ presentation tests also compiled and passed.
The native source and layout-script diff has SHA-256
`aeff4db3c75786302d3dd4278806e7f9e2b731ec52a0ffaaa58623015166b6be`.
The hosted Windows launcher and layout step passed the new Win32 probe.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/46870193706/job/143422025046)

## Historical input and audit review

| Source | Lines | Git blob | Review result |
| --- | ---: | --- | --- |
| `tools/prepare_test_history.py` | 1–223 | `642027e0edacbe5c06cdb2bc41c0858e89c21dec` | The Git fetch names the original revisions. The restore verifies immutable source identities and existing bytes, checks all staged files before linking, and keeps matching files in place. |
| `tools/audit_data_provenance.py` | 1–51, 286–345 | `609d5dc9e53180494ecb33ed298730afdcb07df8` | The audited paths come directly from the index. The runtime rule catches missing tracked files. A frozen archival phrase has an exact content binding. |
| `tests/test_original_research_inputs.py` | 1–96 | `b464eebeb236d2b2866ac3e8e34f3a00c5023671` | Offline Git objects exercise byte fidelity, idempotence, local conflicts, wrong tree identity and omitted archive entries. |

[Historical restoration and audit result](../historical-input-restoration/review.md)

## USD-M observation and recovery review

| Source | Lines | Git blob | Review result |
| --- | ---: | --- | --- |
| `binance_execution_scope.py` | 1–59 | `6b1fd582232cb17d8e82f9337537318349f3adac` | The two products share an explicit testnet and demo origin contract. The scope still binds the signed account key fingerprint. |
| `binance_cpu_public_reads.py` | 1–157 | `4800df54267fe9ff2cf8425fe7af421a7d44165b` | Both products bind the existing candle and ticker routes, exact observed symbol and native interval. The worker applies each product's established limit and retains the preceding response bounds. |
| `binance_cpu_scoring.py` | 90–150, 155–175, 227–263, 342–385, 421–460 | `f7e48aad2fe50de505640bea2e1d8c677e69e02c` | Bootstrap and requests bind the product alongside the accepted model. The same parent transport owns pacing, retry and Stop, with the original session used for unsupported transport settings. |
| `api.py` | 38–46, 303–335, 1017–1040, 1277–1283 | `23655e6be6c48dd708a442508226ee24602adb93` | The worker and ordinary API methods share the exact public endpoints. The existing parser and signed dispatch are independent of that route selection. |
| `cli.py` | 17812–17907 | `47028dc708a19fe19a756e8235af96075c9e2402` | Model admission and candle availability choose the same observation scopes through the normal entry point. Causal feature admission and the parent decision remain intact. |

The next recovery ranges show that terminal order and trade evidence can be
retained for USD-M, while filled application still requires native cash and
lot evidence. Keep that qualification independent from public observations.
[Owned USD-M verification](../binance-owned-usdm-observations/evidence.json) · [Cash evidence](../../2026-12-01/usdm-terminal-cash-evidence/review.md)

## Polymarket fill and Stop review

| Source | Lines | Git blob | Review result |
| --- | ---: | --- | --- |
| `bounded_http.py` | 51–165 | `8721961e57f2a65640712ce586ae2422dcb719ca` | Both transport variants use the earlier of the caller deadline and the transport limit. The injected client's phase budget uses the remaining time. |
| `owned_http_process.py` | 214–289 | `5d133a6d0b4cce8cb17127b4dcbda36d90ea32a3` | The process controller passes the same deadline through dispatch, polling and response admission. Owned process lifecycle remains bound to its controller. |
| `polymarket_sdk_transport.py` | 75–126 | `2ea257e1af844294af5529431ec7c58716ffd844` | The SDK adapter forwards the caller deadline on the existing origin-bound transport. Order admission remains specific to the native POST. |
| `polymarket_live_v2.py` | 235–314, 1291–1424 | `7f676b0fba1d09a5b1cf5bdc34225ee21d7b7167` | Reconciliation imposes one fill-read deadline, validates raw page data before SDK decoding, and accepts only complete cursor populations with consistent owned rows. |
| `polymarket_live_stop.py` | 1–179 | `90dfb7fe6317b4d95c7c8d447b3452f0fcc4b4d0` | A new Stop phase requires time remaining. Completion needs timely flatness and a final consistent inventory read. The response retains existing cancellation and reconciliation results. |

[Polymarket fill and Stop verification](../polymarket-fill-stop-deadlines/review.md)

The next review followed the pinned SDK's aggregated signed open-order reader
and the Stop cutoff through cancellation discovery, exact status and inventory
queries. The adapter checks original pages before SDK aggregation. One Stop
scope bounds the transport to the earliest applicable deadline. The review
records malformed or incomplete populations and late evidence as unresolved.
[Polymarket Stop read review](../polymarket-stop-read-budget/review.md)

The dispatch review traced separate cancellation and reduction outcomes
across the Stop cutoff, original owned identity, durable reservation, and
first transmission. The same owned HTTP child admitted one timely loopback
request and rejected an expired one before its request frame. The parent
continues to retain acknowledgements and uncertain outcomes after the cutoff.
[Polymarket Stop write review](../polymarket-stop-write-cutoff/review.md)

The supervisor review traced final acknowledgement through the underlying
Stop result and durable CLI completion. It reproduced a timeout after local
inventory cleared and verified that recovery retries until reconciliation
acknowledges completion. The decision wait can return on operator Stop
while the owned numerical worker follows its existing shutdown sequence.
[Autonomous Stop verification](../polymarket-stop-supervisor/review.md)

## Binance terminal application review

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `binance_terminal_fills.py` | 119–308 | `69dd774eb7a93a942b9ab70be0534d94fb2ff713` | Exact order/client, product and side bind every trade. A complete page must match cumulative quantity and quote totals. Margin-asset and fee projections retain native units. |
| `binance_execution_scope.py` | 30–59 | `6b1fd582232cb17d8e82f9337537318349f3adac` | The scope binds the credential identity and supported product origin. This identifies the original execution scope locally. |
| `binance_recovery_reads.py` | 82–528 | `b8ce7471b6f084a4cbea4cb6e4c20a04e00d99eb` | The reader binds one scoped order and one matching trade page to the same worker deadline. Enrollment and request digests are rechecked around native reads. Existing cached bytes can be reused locally. |
| `binance_runtime_control.py` | 25–57 | `5fa240bf83d7db28ae255dc759128e4ce6effe39` | Recovery collection and application require the original paused, ownerless Stop and retain both interlocks through the operation. |
| `binance_open_recovery.py` | 142–228, 288–432 | `43b6fdd789bb22be060d2b16c7af3fa014c748b7` | A retained Spot receipt binds native quantities, commissions and ownership. Only a permitted terminal projection or exact zero-fill application can resolve the original opening. |
| `binance_close_application.py` | 266–309, 333–514 | `f120236538e757611dcf13a320857b2f69289497` | The application checks retained evidence against the original lot and current writer. Filled USD-M still needs attributable cash and an original lot basis. |

For the next USD-M slice, carry an instrument identity and original
position-and-cash checkpoint through the enrolled order receipt. The
terminal trade values identify the execution and reported amounts. An
account checkpoint must establish their ownership and currency before the
application transaction can assign them to one lot. Qualify aggregation of
multiple same-symbol lots, fee asset changes, unrelated funding, partial
execution and replay after a lost acknowledgement.
The focused Binance recovery and operator selection passed 166 tests and
skipped two on the local CPU environment.
[USD-M evidence contract](../../2026-12-01/usdm-terminal-cash-evidence/review.md) · [Application steps](../../../RELEASE_IMPLEMENTATION_GUIDE.md#4-complete-filled-and-legacy-recovery)

## Binance dispatch and paired authority

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `binance_owned_execution.py` | 338–397 | `f72b1887469548f245e2c14c9d0844ac24a23950` | Ordinary opening binds enrolled storage and the applicable policy in the fenced reservation. The native send callback rechecks scope, policy and the captured Pause epoch after waiting. |
| `binance_spot_roundtrip_execution.py` | 154–263, 273–330 | `af5860f47eecb6704680d7939d86f7dcdb3abeac` | The paired writer binds the original phase and leg revision before the native call. Acquiring legs use the opening interlock. A receipt-owned second SELL uses the independent close guard and checks its original request and preflight scope. |
| `cli.py` | 4083–4092 | `13b44be0e7e44f26281f325d22d146ba3f553e03` | Status and storage inspection can route without loading runtime account configuration. The selected noninspection command uses the existing runtime and client factory. |

Use the paired journal's existing scoped policy for the next cash and loss
integration. Start with one side-effect-free replay of an exact original
leg. Project its native base and quote movements, fee asset and owned units.
Apply the accepted cash state with the same leg and prior revision, then
exercise an acknowledged partial execution, lost acknowledgement and replay.
Map alternate writers before sharing that admission or application code.
[Paired policy evidence](../../2026-12-01/roundtrip-policy-admission/review.md) · [Operator roundtrip procedure](../../../SPOT_ROUNDTRIP.md)

## CLI registration review

The structural pass parsed 594 application, 555 tooling and 1,022 test Python
files. It found 440 application functions spanning at least 150 source lines.
The inventory SHA-256 is
`f81bf64fdbeb05c87d5acfcb9eb790603c5598466d73e86b1886b0096d275b90`.
The command parser was the largest entry at 3,184 lines. Its 13 contiguous
Polymarket research and paper command definitions have no dependency on the
venue adapter. Their registration now takes the existing callbacks, compute
choices and segmented-gap help as inputs. `_build_parser` spans 2,667 lines
after the extraction. The new module is imported when the parser is built.

| Source | Lines | Git blob | Review result |
| --- | ---: | --- | --- |
| `cli.py` | 462–466, 873–892 | `2d5bae9ce6eaa1090053b65bc2f20828be818d19` | Registration remains in its original command sequence. The call site binds each previous callback and the existing shared configuration. |
| `polymarket_cli_arguments.py` | 1–556 | `41bdb79a8e7760a54820458436d4b2ff072ac4ea` | All 159 registration statements matched the prior syntax tree after substituting the explicit bindings. The review covered groups, choices, defaults, help and callbacks. |

447 focused tests passed with all 165 changed executable lines covered. The
rehearsal compared root help and all 96 registered parser commands, their
callbacks, and 111 Windows command specs on Python 3.11 and 3.13. The Windows
contract digest is
`c35660cdfac78a2c0d3da62ff7a4cb20dcb1a954fadf45d884ddeddf35426f38`.
The generated Windows header matched byte-for-byte. The locked base wheel
installed offline to a path containing spaces and a percent sign. Its 13
`python -m simple_ai_trading … --help` commands matched the original parser.
The wheel SHA-256 is
`c7cce537df4302a2107e3f279c5900c9844c0f7976d70934daed0b7fdc3377fa`.

A later installed Python 3.14 probe loaded 212 application modules plus
NumPy, Numba and SciPy for root help. On that run, entry point imports
took 2,068 ms and parser creation and rendering took 19 ms. The next CLI
refactor should defer numerical handlers until dispatch while retaining the
registered callbacks, exact help text and native command contract. Repeat
the import and dispatch measurement in the same installed profile.
The legacy parser at lines 462–3128 references 96 handler names and 14 other
globals. The dependency inventory SHA-256 was
`1bbf254586df592f60ececbaab9e6b156ad7c27d08e2ef527803e11885a495d8`.
Bind each argument type, default and choice before extracting registration.
Keep direct callback resolution for the legacy parser API and resolve
installed command handlers only when their action runs. Verify the callback
mapping, help output and native command digest before measuring startup.
An isolated prototype replaced direct handler references with an explicit
resolver. It preserved argument metadata, defaults and help for all 96
legacy command paths. Its parity receipt SHA-256 was
`2ca50a57c16c60e7c9d90ff72417ec5bdb22739c03fc6f116b86f7cb35771d2f`.

## Installed numerical dependency review

The installed dependency review followed Python-version markers in project
metadata and the lock through exact wheel installation and CLI dispatch.
It retained the source artifacts for older interpreters and qualified the
Python 3.14 base path with a compatible NumPy wheel. The optional conversion
path retains the HftBacktest profile on Python 3.11 through 3.13, with native
normalization qualified on Python 3.12. The two installed feature fixtures
produced the same serialized data across the NumPy versions.
[Installed CPU runtime review](../python-runtime-compatibility/review.md)

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `.github/workflows/release.yml` | 1–180 | `080eda080b5ba7f8bfd3628cb48913d3db3b84da` | The manual candidate workflow uses read access and packages the validated artifacts. A separate job requires the explicit publication input. |
| `tools/install_environment.py` | 115–262 | `6abfdc80ad2bc62bd4856158a2052c79ca7a4737` | Lock and feature identity determine the private runtime. The installer preserves completed and incomplete installations and checks the entry point before marking a new profile ready. |
| `tools/smoke_windows_beta_bundle.py` | 352–449, 677–712 | `b3ee9a1ffa7eef6ccbe983b429439b08b803f83f` | The candidate builds its wheel from the source distribution, syncs exported requirements with hashes, and checks distribution identity and linked SQLite. |
| `tools/release_metadata.py` | 129–154 | `9ab96e17e0941730ed710caa2c89b6ca963244be` | The wheel's Python module set and bytes must match the checkout before portable bundling. |

## Numerical worker lifecycle review

Polymarket Rounds 16 and 21 use the same owned socket setup and cleanup as
the Binance CPU and owned HTTP workers. The shared path releases resources
after a failed start. Windows enrolls the suspended child before it resumes.
POSIX starts a private process group and verifies the live child's group
before interrupting it. Each Polymarket protocol still admits readiness only
after the candidate digest matches and permits one request in flight. A
persisted Stop interrupts blocked inference, reaps the child and then allows
owned recovery to proceed.

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `polymarket_inference_process.py` | 1–127 | `58e93a92d291566f6dc2afaee4439e898209e340` | The supervisor binds readiness to the numerical candidate and clears its state before reaping the child. |
| `polymarket_round16_worker.py` | 1–101 | `23dc6f28741b4d4727fc3cc0a7c47d17110a418c` | A fixed finite vector and request ID bind the scalar probability response. |
| `polymarket_round21_worker.py` | 1–353 | `e77e36dabe7fddac90c08209d0e726e9d53b0859` | A target-free bounded batch, candidate provenance, eligible indices and backend identity bind the prediction. |

The refactor removed 63 application source lines. The focused suite passed
all 112 tests with PyTorch on CPU and covered all 16 changed executable lines.
The locked Python 3.11 run passed 105 tests and explicitly skipped seven
cases requiring PyTorch. The same lock passed all 293 cases selected for
the Windows Polymarket lane on Linux. The installed Python 3.14 rehearsal
exercised the same Round 16 Stop on the built wheel. The Python 3.13 JUnit
SHA-256 was
`2dd68a17b2886244ec8c4ebd012396c7980819309516d52d48c47fd8f2ce6bd6`.

Hosted Windows confirmed the child exited before recovery. The caller thread
could resume after recovery began, and an exact decimal comparison rejected
normal clock-subtraction rounding in an SDK timeout. The numerical tests
now check child exit before recovery, bounded caller retirement and zero
admitted predictions. The timeout check allows floating-point roundoff.
[Installed CPU runtime review](../python-runtime-compatibility/review.md) · [Hosted Windows evidence](https://github.com/strmt7/simple_ai_trading/actions/runs/46901066745/job/143530482736)

## Authenticated startup and Stop review

Durable control used to start after the authenticated venue preflight and
wallet collateral read. Two tests held those calls open independently. In
both cases a persisted Stop failed to reach owned recovery before the test
released the reader. The original JUnit SHA-256 was
`617ed3342e80b9353d025d6e4163d578fbb4e5e16af5a163400ed016f829978f`.

The supervisor starts durable control before authenticated startup and
observes it alongside the startup task and Stop event. A Stop or lease
watcher failure retires the startup coroutine and can start the existing
owned recovery while a synchronous read remains in flight. Preflight and
collateral results cannot publish wallet capital after Stop. The runtime
guard also leaves the stopped snapshot intact when a late reconciliation
succeeds or fails. Authenticated subscriptions, settlement and the model
start after the startup gate passes.

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `polymarket_autonomous_runtime.py` | 1017–1138 | `1847a348210f2a44ca16b5c9212029f47221e437` | Early durable control, bounded startup waiting on Stop, stale wallet result rejection and normal service admission. |
| `polymarket_live_runtime.py` | 119–161 | `ba2cb82597bbdee2f322a1bdfb1b8625b988f214` | A stopped guard retains its terminal reconciliation status when in-flight results arrive. |

The affected Python 3.11 and 3.13 tests passed 407 cases on each interpreter.
All 60 changed executable lines were covered on Python 3.13. The tests cover
both blocked startup reads, a read returning as Stop is latched, a failed
durable watcher, late reconciliation
and invalid capital evidence. The installed Python 3.14 smoke passed 108
tests with 16 optional skips and exercised both blocked startup reads. Its
wheel SHA-256 was
`56190137349e8d8d7b38039aa68ff78ac1239db919d9d4a79896ebe161788b8e`,
and the JUnit SHA-256 was
`775e3bab6dde00e04b6bb9ddb14984745c1c4cf6779f871f2bf55561303c72da`.

With SDK 1.2.1, a real owned HTTP worker held an authenticated startup read
against a loopback fixture. The shared request slot consumed the remaining
250 ms Stop read budget. The worker sent no expired order discovery request.
A fresh discovery succeeded after the startup read returned. Closing can
begin while the read is pending. The underlying executor call still has to
return before the CLI can fully exit. Qualify capacity for the configured
transport and a restart that preserves the original lease and obligations.
The installed Python 3.14 loopback JUnit SHA-256 was
`fd677eb7d6d47ecd985767bb949affd57ef0129b3d3efb65c187a46fbe7f19b7`.
[Supervisor Stop review](../polymarket-stop-supervisor/review.md)

## Help and native command metadata loading

Legacy and Round 21 registration now live in dedicated modules. Each builder
accepts a resolver for its existing command handlers. Ordinary execution and
the established parser API resolve the original callable. Help and native
metadata use deferred resolution with the same argument definitions. Four
runtime defaults have one shared definition and remain available from their
original modules. The CLI handler modules fell from 18,190 to 15,386 lines and
from 1,331 to 821 lines respectively.

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `cli_parser.py` | 1–2898 | `c6c268a0ac2af2900017324ecdc86da0f496bbf9` | The shared parser retains profile choices, arguments and all legacy handler names. |
| `polymarket_round21_cli_arguments.py` | 1–537 | `58b811fb4837f90cb891d8786f6c0dc7e0798614` | The ten Round 21 registrations resolve their original handlers at the selected boundary. |
| `entrypoint.py` | 39–141 | `ceac10660c1e281f4226bc378058321eb599accd` | The installed CLI builds help with deferred handlers and preserves the existing source parser and native profile binding. |
| `runtime_defaults.py` | 1–6 | `299c406bca88e5bbb637e869315eb93bae5e4d95` | The memory, payload, database and warmup defaults keep their exact previous values. |
| `command_contract.py` | 12, 295–327 | `0e54de94b50c740786cc49a16e597ff7ea43919f` | The native command specs use the same lightweight argument registry. |

The full parser comparison matched all 111 installed command routes and
native specs on both Python 3.11 and 3.14. It compared help, argument fields,
choices, defaults and direct callback identities. The generated Windows
header matched the checked-in bytes. Its SHA-256 was
`b8e7fa249d1b67fa4c9d2925411ab83f4acd4910e8e894a74de6b7dc1b36635c`.
The command contract digest remained
`c35660cdfac78a2c0d3da62ff7a4cb20dcb1a954fadf45d884ddeddf35426f38`.
An AST comparison preserved 255 other function and class definitions across
the two handler modules and all other statements in the four default owners.
Its receipt SHA-256 was
`2b971dd6ada89497fdabcd4a48f9dcd76d204b5c6b89833c75d4931f65866981`.

On the same Python 3.14 environment, five fresh installed launches from a
path containing spaces and a percent sign gave median root help times of
1,729.6 ms and 294.2 ms. The output was byte-identical. A separate source
probe loaded 41 application modules for help, down from 212. Root, training,
Polymarket Live and Round 21 fit help all matched the original output. The
native specs and help tests passed with NumPy, Numba, SciPy, PyTorch and both
numerical handler modules blocked. The installed timing receipt SHA-256 was
`4036ecd50a7b9191496e3878386a8dbc1ab48a95b527e6646acf864c0f32a90b`.

A resource-monitored repeat launched the `d3fa662` and `72966dc` wheels five
times each in alternating order on CPython 3.14.10. Median startup was
1,644.71 ms and 332.72 ms with identical output hashes. The four-core
container had one numerical thread configured for each launch. Passive
baseline activity was 0.001 cores and the maximum observed use was 1.003
cores. The samples recorded zero cgroup CPU throttling. Its receipt
SHA-256 was
`0d7315583751103ffe818db9da1073e50dcfb60aed1c536a1bcaebc862266939`.

The independently built wheel matched all 599 application source files. It
passed 116 installed CPU tests with 16 optional skips and exercised the
ordinary `objectives` command from the alternate working directory. Its
SHA-256 was `e13ef14c7ba228c1585c5ce2169da408059dd2f28c35dbb3f2f584b6abcebacd`.
The final installed JUnit SHA-256 was
`9b240eff680db4ed641b863610138f93f39f4c436076981fd3365e3a60c15`.
The final source suite passed 601 tests and exercised every one of the 1,137
changed executable lines. The JUnit SHA-256 was
`06aacfc679015fa284bee00314f992863dd0bae9b88bed9e7057f121f8d1a86c`.
Reuse this argument and callback comparison when reducing startup work for
read-only status commands.
[Primary-source findings](research.md#module-loading-for-command-metadata)

## Local model token budgets

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `live_ai_assist.py` | 36–50, 795–817, 923–1011 | `0845dfb43d7c7073d6a7eee56cfcfef635c8c11c` | The shadow entry reviewer bounds UTF-8 message contents to 3,584 bytes before dispatch. It requests a 4,096-token context and up to 128 generated tokens. Valid responses require positive input and output counts, the output cap, combined context fit and the approved fully GPU-resident model digest. |
| `polymarket_round28_ai_cases.py` | 323–352 | `18669817d9fa6c9f64d51806769a4e9deef9305a` | The canonical JSON contains the causal feature values, clocks and proposal economics, with the frozen risk-only instructions. The synthetic 278-feature case serialized to 18,672 ASCII bytes. |
| `polymarket_round28_ai_inference.py` | 85–109, 179–244, 250–332, 430–465, 473–564 | `9804b12287ce3c7aef14780974a29b8b0630f2c3` | The frozen inference sends an 8,192-token context and 96-token generation limit. The raw per-case parser requires positive integer counts and natural completion. Its upper limit depends on the provider honoring the request. Eligibility also binds the candidate, qualified residency, clean unload and the matched case population. |
| `polymarket_round28_ai_prompt_envelope.py` | 34–38, 155–206, 209–277 | `aaf6a8cce873ca73dfeb143a6b5c3c0027716033` | The synthetic envelope requires the observed input count plus the reserved 96 output tokens to fit within 8,192. Its receipt binds the host and prompt bytes. The envelope inherits the per-case parser's generated-token validation. |

A CPU-only probe supplied responses through injected providers. Live shadow
review accepted 3,968 input and 128 generated tokens. It rejected 3,969 plus
128, an output count of 129 even within the combined context, and an empty
input count. Round 28 recorded a case with 8,097 input and 96 output as valid
while its synthetic envelope rejected the reserved headroom. It accepted an
injected 8,096 input and 97 output in both checks. A zero input count was
invalid. These counters were supplied by the fixture. The 2,290-byte shadow
case and 18,672-byte Round 28 case describe serialized input size. The single
synthetic case remains ineligible for matched evaluation. The probe receipt
SHA-256 was
`cf1f254b8d77d19db7844f209a79f0a5d6f8c801deb9d26a166f62ebc55f32f6`.
The focused provider, cases, host and envelope suite passed 55 tests on
locked Python 3.11.18 against the reviewed source.
[Ollama source review](research.md#local-provider-token-measurement)

The Round 28 cases, inference and envelope files still match the exact
source SHA-256 values in their implementation amendments. Carry the
per-case budget correction in a separately versioned contract and reader
when this study has an eligible successor. Bind the input, output and
reserved context rules into the new validator and test the exact boundary,
one-token overflows, missing counts, malformed and length-limited replies.
Exercise both fresh response admission and persisted receipt validation.
Then measure provider token counts on the qualified host using the pinned
model, template and runtime identity. Compare identical role populations
and structured decisions before changing prompt text or feature encoding.
[Frozen inference amendment](../../../model-research/polymarket/round-028-ai-risk-veto-implementation-amendment-v1.json) · [Frozen envelope amendment](../../../model-research/polymarket/round-028-ai-sealed-evaluation-implementation-amendment-v2.json) · [Implementation steps](../../../RELEASE_IMPLEMENTATION_GUIDE.md#5-qualify-evidence-and-models)

## Owned transport configuration

`owned_worker_process.py` blob `68457537cbecac61be96a8b04f8005b2db174529`
at lines 18–29 and 48–56 builds the OS and numerical worker environment.
`polymarket_sdk_transport.py` blob `64b898e33674243ed848b6e0d6307e18d11e358a`
at lines 76–102 and 114–132 selects the owned child by default and admits
explicit injected HTTP transports. The local HTTPX client construction is
at `bounded_http.py` lines 79–91. With HTTPX `0.28.1`, a scoped synthetic
`HTTP_PROXY` reached the loopback proxy from an ordinary parent client. The
owned child reached only the separately observed loopback origin. Both
servers saw one GET and the owned child closed. The receipt SHA-256 was
`aedeaf5b4a6e1d1659a8e1ace47079c8a503d4e5f39a4cdf03b19ffe7e1b490e`.

Qualification of a configured connection starts with the installed client
role, operator configuration and transport ownership. Keep the profile's
origin, certificate and proxy selection explicit. Exercise read deadlines,
write admission, original lease and verified acknowledgements under the
chosen transport and through a replacement controller.
[HTTPX source review](research.md#configured-http-connections) · [Restart rehearsal](../polymarket-stop-write-cutoff/review.md#stop-with-a-missing-order-view-after-process-exit)

## Architecture decisions and acceptance

1. Keep the durable operator lease, Pause epoch, admission and native writer
   in the controller. Put observation and inference that can stall in owned,
   bounded workers. Verify a response after each work phase and recheck
   authority at dispatch. On interruption, preserve original order ownership
   and leave uncertain writes available to exact reconciliation.
2. Extend the qualified direct Spot and USD-M paths to configured transports
   after qualifying their source and connection contracts. Keep existing
   clients in charge of retry policy, rate accounting and response
   interpretation. Prove native pacing and retry metadata alongside the
   blocked-reader Stop case.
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

## Semantic search across Python versions

The predecessor failed in the normal Python 3.13 launcher when it imported
the pinned Python 3.11 provider's `msgspec` extension into the launcher.
The provider's executable itself still worked. Configuration, daemon
handshake and graceful exit now use bounded subprocesses in the provider's
own environment. They preserve the launcher import path and environment.
The supervisor distinguishes a daemon that declines a handshake from a
launcher or provider failure. Graceful exit targets the original runtime
and checks its recorded process ID. Fallback waits for or terminates the
original child process. The existing Windows owned job covers its original
process tree.

The Python 3.13 launcher refreshed the copied semantic index in temporary
storage. It indexed 2,319 files and 58,756 chunks at the staged packaging
snapshot. A Python 3.11 baseline and the Python 3.13 and 3.14 candidates
then returned identical bytes for the same three-result semantic query.
All three daemon instances accepted the graceful stop and their processes,
PID files and sockets were gone after the query. Output SHA-256
`88ec8b613491d5ea8418c45c8881c0d7d847912674ae0115604bf72a4adc1afe`.
Python 3.11, 3.13 and installed 3.14 each passed 204 tool and workflow
tests with six platform skips. The focused run covered all 65 changed
executable lines. The cross-interpreter daemon rehearsal used Linux.
[CPython and publisher research](research.md#embedded-package-metadata-and-python-abi)

At `af3cbbe0509dd37ea56f724f33a9e8309077527b`, the 5,752 tracked paths
included 2,200 Python files with 1,058,748 physical lines. Locked CPython
3.11.18 compiled every Python file from its Git blob without a syntax
failure. The ordered path and content digest is
`0a0ac8fa3e5aca1e988d8ea292f59a9c36a7e356ce0026f53920bb652a6cba1c`.
The semantic audit retains exact reviewed ranges and covers part of that
inventory.

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `tools/cocoindex_agent_search.py` | Provider process launch, settings, readiness and original child cleanup | `b0f73d5a2db6ffde283d24edc258137415bed325` |
| `tools/_cocoindex_runtime.py` | Pinned interpreter settings and daemon protocol | `b5c76248977e2bf9b52a25de20f7758f2fe516f9` |
| `tests/test_cocoindex_agent_search.py` | Matched and failed responses, process identity and timeout propagation | `fa4603719efaf1bd45011473fe659708db6e799a` |

## Autonomous status and Stop without the model worker

The installed predecessor loaded the advanced model, NumPy and the
autonomous worker to display local autonomous status. An injected model
import failure stopped that command before it could inspect the profile.
Separately, a JSON array in the state field or an object in the execution
field raised before the operator could request Stop.

The installed autonomous route now uses the deferred parser and delegates
local operator actions to the shared state and controller modules. The start
action still reaches the existing worker with the original options. The
state reader handles malformed values and damaged text. An explicit-profile
status can report `UNAVAILABLE` while still reading the original enrolled
controller. Stop uses that controller even when the local state file is
invalid. A damaged open ledger leaves Stop latched, reports incomplete
reconciliation and preserves the ledger bytes.

Fresh-process tests blocked the numerical and model worker imports and
exercised status and Stop on original enrolled test profiles. They covered
valid state, an invalid state field, an invalid execution field and invalid
UTF-8. Locked Python 3.11.18 and installed 3.14.10 each passed 88 cases
with one platform skip. The two Python 3.13 selections passed 630 cases
with one skip and covered all 182 changed executable lines.

| Installed offline status on Linux | Predecessor | Candidate |
| --- | ---: | ---: |
| Median elapsed time from five alternating launches | 1.455 s | 0.280 s |
| Median peak RSS | 199.4 MiB | 53.2 MiB |
| Entries reported by Python import timing | 1,427 | 404 |

Status and root and autonomous help matched byte for byte, and status
left the original file intact. The generated Windows command contract
header matched the tracked header. The candidate wheel SHA-256 was
`ed38aaa703dfd55546753a24f5edd7e12b91ec6c0d4110c13e588d1efc146f5c`.
The installed comparison used a synthetic paper profile and CPU processes.
The general compact dashboard status still has a separate startup path.
[Primary sources](research.md#independent-local-control-and-malformed-state)

The full Python 3.13 candidate suite passed 11,525 tests with 91 skips,
eight original-input failures and zero errors. The test formatting cleanup
preserved the parsed syntax tree. Full JUnit SHA-256
`ffedff72a932c17a9bb4d1631ae1b38bdf045d3ea7fee55500b90adbb6610579`.

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `autonomous_control.py` | Shared local state and paper journal location | `80a40eef649259d4aa5fd6cf4669ae76605dd8ff` |
| `autonomous_operator_cli.py` | Explicit profile, Pause, Resume, Stop and status | `1337955cc064dd3ce3ded43807467f0ea9516e34` |
| `autonomous.py` | Shared state use and legacy import compatibility | `d08e18b159bb8625b55c806bc205e1d0c5228a43` |
| `cli.py` | Original worker start and operator delegation | `90bc765de290953f95e86c668105575545599943` |
| `entrypoint.py` | Deferred parsing and installed native profile selection | `0f64fc02de3db7b852f13af2191b1aac92594eab` |

Hosted Windows at `f4080b65d` passed 854 terminal and recovery cases,
312 Polymarket cases and the native package smoke, including continuity
of the installed profile. Hosted installed Python 3.14 passed 126 cases
with 16 optional skips. [Hosted validation](https://github.com/strmt7/simple_ai_trading/actions/runs/47072854626)

At the same commit, locked CPython 3.11.18 compiled all 2,203 tracked Python
files with 1,059,348 physical lines and zero syntax failures. The ordered
path and content SHA-256 was
`08ba9b58807d154bd16b25eea5a46cac9be9f1f07353289a1e1f2d66e4f2363c`.
This updates the syntax inventory for the assessed source, while the
semantic review continues by exact range.

## Native dashboard status and deferred command dispatch

The native dashboard reads compact Binance status and Polymarket status
through separate CLI commands. A non-UTF-8 heartbeat made the previous
compact command exit before printing any fields. The old command also
reported `running` from the legacy marker after the enrolled controller
latched Stop without an owner or completed Stop.

Compact status now reads its profile without loading the training handlers.
The same healthy installed report matched byte for byte while the number
of Python import timing entries fell from 1,425 to 408. Its SHA-256 was
`aa2acdf1f2ffb6325822df61e3b0d750eacbbbbf3573546c27711a1c48fc74c9`.
A valid heartbeat still reports its original AI assist state. An invalid
heartbeat preserves the other fields. The durable ownerless Stop reports
`stopping` until reconciliation completes, then reports `stopped`. A paper
worker continues to report its own local state. The installed checks
preserved the original state, heartbeat and enrolled controller.

The installed parser now defers selecting a legacy handler until dispatch.
A fresh-process test with the numerical handlers and optional SDK blocked
completed local Polymarket status and returned the expected blocked result
for inspection of an unconfigured Binance capital policy. Neither command
created a profile. Plain status still reaches the configuration report.
The generated Windows command contract header matched the tracked header.

Python 3.13 passed 502 scoped tests and covered all 96 changed executable
lines. Locked Python 3.11 passed 83 source cases. Installed Python 3.14
passed 76 operator and dispatch cases. Checkout and launcher provenance
tests use a source development environment. The wheel built from the
verified source archive had SHA-256
`73b13d22484f97287169924d78e35ccb5fcf7d9849db7a834a31cf9114bca982`.

The full Python 3.13 candidate suite passed 11,537 tests with 91 skips,
eight failures and zero errors. The eight failing cases still require
original retained input and have the same case digest
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The JUnit SHA-256 was
`2db83ea72ce83583fa1e8daad31e247cf4d777f900e19618845bb86e5566de48`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

## Polymarket local status ledger snapshot

The previous installed status sampled orders and inventory through separate
connections. A synthetic fill committed after the first order read produced
zero orders and one position in the same report. The next report showed one
order and one position.

The candidate verifies the ledger and reads orders, positions, redemptions
and accounting counts inside one WAL read transaction. The first report
stays at zero orders and positions when the fill lands, then the next report
sees both. Each report closes its connection. If the file disappears after
the initial existence check, status returns the local ledger error and
leaves the file absent. The enrolled controller remains a separate store.
[SQLite documentation](research.md#consistent-status-reads-during-a-writer-commit)

An installed rehearsal with 4,099 audit events returned the same healthy
fields. Audit verification ran once per report, processing 4,099 events.
The predecessor ran six verifications and processed 24,594 events. The
ledger's SHA-256 stayed at
`10dd5b11fa4ee7f48effafc15c7834825b43868ab162c00c6e1a4c5825f98f13`.
The candidate streams audit rows through the existing chain verifier.

Python 3.13 passed 489 focused tests and covered all 50 changed executable
lines. The locked Python 3.11 source environment passed 488 cases with the
launcher provenance case excluded because that fixture has no console
launcher. Installed Python 3.14.10 with SQLite 3.53.1 passed 201 CLI and
ledger cases. The source checkout handles the native command registration
case. The verified wheel SHA-256 was
`80191126f1cc53bfd77d381e33fb7755533e38a31a3adec0adc380eea0fadea4`.

The full Python 3.13 candidate suite passed 11,539 tests with 91 skips,
eight failures and zero errors. The eight failing cases retain the same
missing-input case digest
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The JUnit SHA-256 was
`21564d47170056354a41c4ce01babcc62670e8690a8afd1f7a0efc34d785f7b0`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `polymarket_live.py` | Existing database open, WAL snapshot, audit validation, ownership aggregation and accounting predicates | `cbc723c83174769753779992a4616010bfd035da` |
| `polymarket_live_cli.py` | Local status wire schema and runtime control storage | `0aa2dd8669afaf7a11f9ef81b05ffc2bbeefec25` |
| `test_polymarket_live_cli.py` | Concurrent fill, closed read connections and disappeared ledger | `2ae24bdfb5f76ecdb62adbc6bc4b27e02d4570b5` |

## Binance local recovery without strategy imports

The installed predecessor loaded the strategy CLI before inspecting a
retained Binance opening or close. Both commands exited before reading the
original profile when the numerical command modules were unavailable.
The installed entry point now dispatches to the existing recovery
modules. The legacy Python functions delegate to those same renderers.
The action-specific checks still control configured account reads,
retained evidence application and rearm.

The installed Python 3.14 comparison ran opening inspection, close
inspection and pending close listing against two enrolled synthetic
profiles selected through the native profile environment. All six text
and JSON reports matched the predecessor byte for byte. The original
journals kept their SHA-256 digests. Import timing entries fell from
1,382 to 415 for opening inspection and from 1,383 to 416 for both close
views. The candidate loaded neither the strategy CLI nor NumPy in those
processes. Fresh processes with numerical and optional venue modules
blocked still returned the retained recovery digest or exact pending ID.
The generated Windows command contract header matched the tracked header.

Python 3.13 passed 722 focused tests with four skips. A separate cached
collection text check passed through the installed entry-point code path.
Together they covered all 50 changed executable lines. Locked Python
3.11 passed 205 recovery tests with one skip. Its fixture omits the
console launcher, whose provenance case passed in the full source scope.
Installed Python 3.14 passed 68 recovery and dispatch cases.

The wheel and source archive matched the staged application and verified
package metadata. The wheel SHA-256 was
`e7c76173c8ff7b2302b261aea5bb31b826f7fa6560748011d77197eff3aeb8dd`.

The full Python 3.13 candidate suite passed 11,542 tests with 91 skips,
eight failures and zero errors. The eight failing cases retain the same
missing-input case digest
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The JUnit SHA-256 was
`f446979381da52bd6d4fdbac789a571f66179044da601dd749a9c6a806c43e35`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `entrypoint.py` | Native profile selection and deferred recovery callbacks | `ae515f7a5a3aa6d75c35189fa64daeef710b0937` |
| `cli.py` | Compatibility delegates and runtime loader binding | `854c116bca7d044b3eab46758fbb4b16b1e6723b` |
| `binance_open_recovery_cli.py` | Original opening inspection, authenticated collection and rendering | `cf6303f24b1592efe9a074e6b58b2cb1984a25f3` |
| `binance_close_application_cli.py` | Pending close selection, original request, receipt validation and rendering | `8b3fce8a7f41493ed2095fbba590853e654d1480` |

## Polymarket risk evidence from one verified ledger revision

At `deff945c645b8c762a17d58723449d1e4d8da5b8`, locked CPython 3.11.18
compiled 2,204 tracked Python files and 1,059,773 physical lines from the
original Git blobs with zero syntax failures. The ordered manifest SHA-256
was `a02814ddca358a6a8c3fd2abed75329409b613d21edccae1f9dea8f5bb0f766c`.
Semantic review remains tracked by exact code ranges.
[Compiled revision](https://github.com/strmt7/simple_ai_trading/commit/deff945c645b8c762a17d58723449d1e4d8da5b8)

Cold risk reconstruction previously reread the ledger audit history across
separate calls for the tip, order and redemption lists, realized events,
and each condition. The candidate builds the same realized and inventory
accounting inside a WAL read transaction and returns the verified audit tip
with those results. Standalone accounting methods use their own verified
snapshot. A cached result still requires a successful chain verification
and the same tip.

A second connection reserved an order during the risk read. The captured
approval retained its original revision. The coordinator blocked dispatch
when that revision differed from the current ledger. The next risk read
observed the new reservation and blocked entry. A separate warm-cache
case detected a changed historical audit row before returning cached data.
[SQLite transaction rationale](research.md#consistent-status-reads-during-a-writer-commit)

In Python 3.14.10 installed wheels, a synthetic ledger with 4,100 audit
events returned the same capture and approval. Cold reconstruction
processed 4,100 audit events in one verification. The predecessor
processed 28,700 events in seven verifications. Warm reconstruction
verified the chain once in each wheel. The result SHA-256 was
`c68af36e36ebf4975a3d9aeaadc0a29d29ab6b1886d492285dd8c9f68a74b621`.
The original ledger's SHA-256 stayed at
`e1f622140980631b3fb0b932709cc418065d4b690c7b3a7bc7d91b656376e6b0`.

Python 3.13 and locked Python 3.11 each passed 381 focused cases. The
Python 3.13 run covered all 36 changed executable lines. The installed
Python 3.14 suite passed 203 CLI and ledger cases. The checkout-only
native registration case runs in the source suite. The verified wheel
SHA-256 was
`2f8c218b0729e39788ddecfd39a12b162ff3955cfe39e97d57af6abea0018584`.

The full Python 3.13 candidate suite passed 11,544 tests with 91 skips,
eight failures and zero errors. The eight failing cases retain the same
missing-input case digest
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The JUnit SHA-256 was
`60a90d85c8f376c39600a8ef1f76bc170656a0c663a9f7f5f27df73f018063e3`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `polymarket_live.py` | Read transaction ownership, unchanged accounting rules, audit-tip binding and detached evidence | `dd31e5fc8ad6c2bbd97a3f797717d1c9f642003d` |
| `polymarket_live_risk.py` | Verified cache refresh and current approval identity | `1a1987f886ed5740e64d435cb5cb2427d73f5dc7` |
| `test_polymarket_live.py` | Concurrent reservation, stale dispatch rejection and warm verification | `1a1d2d0560051b13baea8ab0c680c050e7604be2` |

## Shared command discovery and local Binance reports

On the installed predecessor, `positions --stats` could list a position
from before a committed close and show closed-trade totals from after it.
With the two reads interleaved by an actual committed synthetic close, the
candidate's first report showed the open row and zero closed trades. The
next report showed zero opens and one closed trade. The table and totals
come from the same fenced position snapshot.

The installed positions, statistics and learning reports matched their
predecessor byte for byte on an unchanged single-quote profile. Four
profile files retained their original hashes. All three invocations loaded
409 import timing entries, down from 1,376. Fresh-process checks returned
the report with numerical and strategy imports blocked.

The same installed comparison exercised paired Spot `status` and
`inspect-storage` against one enrolled journal and its retained
`FIRST_UNKNOWN` operation. Both reports preserved the original journal
and controller. Their output matched the predecessor byte for byte.
Status import timing entries fell from 1,384 to 418. Storage inspection
fell from 1,383 to 416. Account collection and writer actions still use
their existing scope checks and configured client arguments.
[Paired Spot operator workflow](../../../SPOT_ROUNDTRIP.md)

The installed launcher, source verification and native command metadata
now use one entry-point parser builder. Discovery retained all 111
command names with numerical and strategy modules blocked. The generated
header kept SHA-256
`b8e7fa249d1b67fa4c9d2925411ab83f4acd4910e8e894a74de6b7dc1b36635c`.
The original launcher provenance checks still bind the installed console
registration and the actual source checkout. The installed and Windows
smoke scopes now exercise the profile reporting and recovery paths.

The source and metadata verified against wheel SHA-256
`8895b7b2fc65c048072f90c38800887e5420da9c1e66a3abcad5d9c749c16de6`.
Twelve installed tests passed, including original-profile recovery,
positions, paired diagnostics, command discovery, stale risk approval and
the two Polymarket status snapshot cases.
The source suite passed 381 focused cases with one skip. Two supplementary
checks exercised configured execution admission and learning feedback.
Together they covered all 48 changed executable lines.

The full Python 3.13 candidate suite passed 11,549 cases with 91 skips,
eight original-input failures and zero errors. The eight case identities
matched the retained failure digest
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The JUnit manifest SHA-256 was
`1a6f3edb6035575b146d2879406a2df9eb700b5305c95c4104e3c76b92b67219`.
[Original input restoration](../historical-input-restoration/missing-original-inputs.md)

The staged application has 603 Python modules and 2,374 direct module-level
local import edges. Its graph matches the preceding application revision.
The inventory found zero cycles and zero unresolved direct imports.
The ordered edge SHA-256 was
`95c7580da9d91fdd9ac3d51b72fd3bee9a918dbf47e0644b37ec92241c1d603e`.
The installed dispatch cases cover the relevant deferred imports.

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `entrypoint.py` | Shared registry, profile selection and delayed dispatch | `5d9ed1fed3c73e84fddd915dce21e35edc8aeef4` |
| `command_contract.py` | Native options and command order from the shared registry | `86d64876afc9d3c7348352a7faac4dca7d013f36` |
| `autonomous_operator_cli.py` | Position table and statistics from one stored snapshot | `c66cf452162cfb36b8baad30f26091aaef5a5e8f` |
| `binance_spot_roundtrip_cli.py` | Original paired operation, local diagnostics and configured execution | `78015941d8106ed1be3967660f59fbce5d371824` |
| `api.py` | Shared Binance client construction and request-window settings | `f29d403039d8b1dfddeaa3d0a89a7142e8661b88` |

## Qualified quote units and unreadable position reports

The installed predecessor rendered a 20 USDC realized gain and a 20 USDT
realized loss as 0 USDC. The candidate reports each amount in its recorded
quote. The CLI and shell use the same presentation. Positions and closed
trades with unqualified quote assets retain their counts and report that
monetary totals are unavailable. Verified runtime cash and risk admission
retain their existing instrument and quote checks.
[Binance instrument metadata](https://github.com/binance/binance-spot-api-docs/blob/0c86c5173627c9ef3ee50d352605608d1a5c7453/rest-api.md#exchange-information)

The predecessor also turned incomplete position rows into an empty report
and could return a successful empty close check. The candidate validates
the projection before listing it, reporting statistics or checking a
local close target. An unreadable projection returns an unavailable result.
The four reporting cases and four local close cases reproduced the old
failure modes. The candidate preserved the damaged bytes in each fixture.
Local close still refuses ledger erasure for an owned position and uses
the independent operator handler when strategy imports are unavailable.

Python 3.13 passed 194 focused cases. Four supplementary checks exercised
empty close behavior, learning output and configured paired admission.
Together they covered all 85 changed executable lines. The installed
Python 3.14 scope passed 13 tests and reproduced the corrected quote
report in the original profile. The verified wheel SHA-256 was
`74ca70dcccf22034922e668a68593c458050c4f6a75bef085dcf5725e5af6b91`.
The source distribution SHA-256 was
`7150b81bdd756ded18b8724ecdafd23696fa6bc6389066f6f21270053f06d25d`.

The full Python 3.13 suite passed 11,558 cases with 91 skips, eight
original-input failures and zero errors. The eight case identities matched
the retained failure digest
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The JUnit manifest SHA-256 was
`927d93659f26eba0c4b1e70571f3d8238dfb29c1b2ab4249fc1cac3e99187323`.
The final package source matched the test logic. The test declaration's
formatting pass preserved its Python syntax tree.
[Original input restoration](../historical-input-restoration/missing-original-inputs.md)

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `positions.py` | Recorded quote grouping and strict projection readers | `77826d897b7a91f599e9bf0329d405383bce8d20` |
| `autonomous_operator_cli.py` | Truthful reporting and local close refusals | `ec2196b311771e08059d738c5d680ecfb1747539` |
| `shell.py` | Shared totals and unavailable profile states | `3a3de665d97be8674d54d9077f20336965b3b0eb` |
| `entrypoint.py` | Local close dispatch without strategy imports | `43e7c1dcccd4af5a0223def59328c4b188cbe374` |

## Base runtime for fresh Round 74 review and token evidence

The prospective worker and its parent require positive prompt and
generation counts. Fresh proof is admitted up to the requested 256
generation tokens and 4,096 combined context tokens. The worker checks
these values before residency inspection, and the parent checks them
before accepting the result into the current decision. A synthetic
response at the exact limit passed. Missing, zero and excessive counts
returned explicit budget failures.

The review protocol validates risk profiles against the same instructions
used to render its prompts. That removes its dependency on the action
trainer and PyTorch. The protocol accepts the conservative, regular and
aggressive profiles. Historical artifact readers resolve their recorded
source. In the same Python 3.13 environment the cold parent
import fell from 1,341 to 420 import timing entries. The current review
loaded 487 modules, down from 1,426.

Seventy-eight cases passed on Python 3.13 source, locked Python 3.11
source without PyTorch and the Python 3.14 base wheel. All nine changed
executable lines ran. The checks use synthetic provider replies and the
existing result transport. The chosen accelerator, actual provider model
and template, workload throughput and qualified economic value remain
separate acceptance steps.

The verified wheel SHA-256 was
`5e4063f5853cd9a3cfe60a0cfc580560952f3c3245b5efa6192dd1151b9ba479`.
The source distribution SHA-256 was
`1420bbc821e7301a54356676b9459626dfb2b2451fd98f819d0ab9d5220f525d`.
[Ollama model parameters](https://docs.ollama.com/modelfile)

The full Python 3.13 suite passed 11,568 cases with 91 skips, eight
original-input failures and zero errors. The eight case identities matched
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The JUnit manifest SHA-256 was
`4e961031a1f034b93c3bfb1ce9e951aa629550ee33298c76966dfa634c703d68`.
[Original input restoration](../historical-input-restoration/missing-original-inputs.md)

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `impact_absorption_ai_protocol.py` | Prompt profile validation with the base dependencies | `9d72cf98cb9bceb4ffd9c0422b81d99bf063be69` |
| `impact_absorption_ai_worker.py` | Fresh provider count admission before residency | `6203057d2ee82f8455109ff8580ac5917ad2c565` |
| `impact_absorption_ai_runtime.py` | Independent parent count validation | `34e6c282a08c774347b268a9fc4dd03b0e56257f` |

## Closed ledger evidence for operator and model review

Learning feedback qualifies realized cash when its reviewed trades use one
recognized quote. Mixed or unrecognized units report counts and loss
patterns and mark monetary totals unavailable. Positive promotion requires
qualified cash and a Boolean promotion value. The standalone reader exposes
archived artifacts for review.

The installed predecessor kept a one-trade positive sidecar after another
close made the closed ledger negative. The candidate binds the sidecar to
the exact closed-ledger bytes, rebuilds stale derived feedback and preserves
the original ledger. A combined positions, statistics and learning report
takes all three from one fenced generation. An unreadable projection returns
an unavailable report before any table is printed. Independent coordinator
heartbeats stay visible when learning feedback is unavailable. The installed
coordinator reports that state and the independent risk result in both output
formats with numerical and strategy imports blocked.

The default Model Lab path reads the current verified closed ledger in
observation mode. A pending
position replacement or missing source of a nonempty sidecar prevents the
default review. An explicitly selected archived feedback file is read directly. In the retained regression, two later losses
were visible to default model review while the explicitly selected older
artifact still showed its original one winning trade.

An independently committed SQLite WAL close landed after the reader
validated the preceding position pair. The old reader returned the new files
while its journal still described the preceding revision. The candidate
returns the pair already verified in the journal transaction and removes
the second full read. A new read sees the committed close.
[SQLite snapshot isolation](https://sqlite.org/isolation.html)

The source scope passed 225 Python 3.13 tests with one skip. A supplementary
compatibility check exercised both coordinator output formats and the legacy
entry point. All 122 changed executable lines ran. The earlier closed-ledger
scope passed 51 locked Python 3.11 tests. Nineteen Python 3.14 tests ran from
the installed wheel and preserved the
retained ledger and sidecar where the command only observes them.
The wheel SHA-256 was
`6bc738bce550d0cc8ed090d6cfc20db4343fcf2c83933c05aa3267e54b101a65`.
The source distribution SHA-256 was
`c2bf8e140d6fcd7c1b8b81624564f63b9f1587d2846ae9e1fead99bb6d357a0e`.

The full Python 3.13 suite passed 11,580 cases with 91 skips, eight
original-input failures and zero errors. The eight case identities matched
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The JUnit manifest SHA-256 was
`ad4dc83dbce0e7cf45c11945426e3bb84c3353ec660def2cecd354b83f5666c6`.
[Original input restoration](../historical-input-restoration/missing-original-inputs.md)

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `positions.py` | Quote basis, closed-ledger digest and local learning reads | `0559320bdb27e95b072cf664799fec9d5428c2ec` |
| `position_transactions.py` | The verified projection pair from the selected journal revision | `db0f628ede76d5517f95f3ee0d27e629dcbd6388` |
| `autonomous_operator_cli.py` | Coherent position, statistics and learning reports | `01effc0fce5a53c94cb65d8c670e385402476cd0` |
| `coordinator.py` | Independent learning heartbeat and installed dispatch | `ef1868e0e6984ae70d69aa7e42e63d04ab44082f` |
| `model_lab.py` | Current default closed ledger and explicit archived review | `49a19cfd0d9e09237f7169344651707d937277bf` |

## Owned Round 74 review workers and complete exchange deadlines

The predecessor waited on the session lock before starting its timeout, and
its timeout watched only the initial readiness of the reply. A synthetic
request with a 10 ms budget was still waiting at the two-second harness limit
when another operation held the queue.

Local review now uses the app's owned worker process with a framed socket.
The request budget covers queue and startup time and applies to all message
writes and reads. The parent checks the declared length before reading a
reply body. A partial reply, full send buffer, malformed envelope or invalid
reply closes the original socket and reaps its child. A healthy batch reuses
the same process. The default one-shot review closes its owned worker after
one result. Explicit process adapters provide results through the JSON result boundary.

The Python 3.13 scope passed 59 focused cases and all 77 changed executable
lines ran. Separate local process tests exercised a partial reply, oversized
frames, wrong fields and invalid worker bootstrap. Provider decisions and
financial evidence remain synthetic in these cases. Confirm child ownership
and teardown on the supported Windows host, then verify actual provider
latency, ownership and residency on the intended device.
[Python socket deadlines](https://docs.python.org/3.14/library/socket.html)

The locked Python 3.11 source and installed Python 3.14 base scopes each
passed 94 cases. The verified wheel SHA-256 was
`d873ef0b6bee738f14a0c0a8ce3e2328e37067a534b222e18b1f4d7686ffdecf`.
The source distribution SHA-256 was
`658bbcb81616f6dffbc82671dca2654aa806e10433ddaf77d6a56a903acb5d8f`.

The full local Python 3.13 run passed 11,596 tests with 91 skips, eight
original-input failures and zero errors. The eight failing identities matched
the prior release-preparation baseline. The JUnit SHA-256 was
`680b1ab77aa9ac224c7bc1c2ac3833e72aefd6e05894a3531ddee85349554a6b`.
After adding the CI continuity contract, the workflow and release tool suite
passed all 122 tests. The final installed wheel repeated all 94 focused
cases. The locked Python 3.11.18 compiler accepted all 2,204 tracked Python
files in the candidate. The application import inventory found 603 modules,
2,380 direct local imports, zero unresolved local imports and zero cycles.
[Exact missing original inputs](../historical-input-restoration/missing-original-inputs.md)

The previous full CI run on `6a5e6139` lost its Linux test and coverage
results when the next source commit advanced `main`. Its Windows and locked
wheel jobs had already passed. Full CI now keeps running main validation
and supersedes pending revisions. Its pull request setting still cancels
superseded runs. Actionlint and the workflow contract cases verify the
configuration. Compare finished runs against their source SHA before
recording hosted evidence.
[Interrupted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47103193309/job/144241998730) · [Concurrency research](research.md#hosted-validation-continuity)

## Typed cash values in the position ledger

A schema-complete synthetic close with a JSON Boolean realized gain appeared
as a 1 USDC gain in the previous operator report. The current projection
checks validate the stored cash types before accounting and before publishing
new position rows. An invalid incoming cash value or partial remainder leaves
the original position pair available for reconciliation. The closed evidence
reader also rejects Boolean cash fields in a persisted learning report.

The operator report carries the known quote and record counts when an
aggregate exceeds its supported numeric range. The exact replay covered
single-quote floating-point gains, large integer gains and aggregate fees.
It exercised the previous false gain through the normal positions command
and verified that the candidate returns an unavailable result for both
statistics and learning.

The focused Python 3.13 scope passed 443 tests with one skip and exercised
all 64 changed executable lines. The locked Python 3.11 scope passed 160
tests with one skip. The installed Python 3.14 base scope passed 22 cases,
including replay of the damaged ledger through the installed command.

## Close identity and verified learning feedback

The previous close writer checked that the selected position still existed,
then used the fill's ID to replace inventory. In a synthetic partial close
using two lots, a foreign fill removed the second lot and duplicated the
first. Close projection now checks the position ID, symbol, market and side
before calculating a residual. An identified native close also checks the
execution mode. Legacy local projection rows without a close order identity
keep their existing interpretation. Rejected fills leave both positions and
the original journal available for reconciliation.

A sidecar with the selected ledger digest could previously claim a 500 USDC
gain against the same ledger's 10 USDC loss. The reader now reproduces the
sidecar from the selected position snapshot before reuse. An exact report keeps
its lookback and generation time. If the contents differ, the normal reader
rebuilds the derived report. Explicit archived JSON rejects duplicate fields
and invalid win rates during decoding. The default Model Lab and coordinator
continue to use the verified closed-trade evidence.
[Closed projection contract](../../../RUNTIME_CONTROL_STORAGE.md)

The combined Python 3.13 scope passed 529 tests with two skips and ran all
14 changed executable lines in the identity and feedback changes. The
locked Python 3.11 scope passed 164 tests with one skip. The installed base
Python 3.14 scope passed 32 cases, including the typed cash report and the
mismatched close. The wheel SHA-256 was
`86abac5c22b5b283fa7e2591db57f015fb6d5ac570fd45f831120c0d95898baf`.
The source distribution SHA-256 was
`2e3ded27e72106652cfb37584891dd27c520e1910bbba9711d8cacd4f990af1b`.

The full local suite passed 11,619 tests with 91 skips, eight exact
original-input failures and zero errors. The same eight failure identities
were present before the ledger change. The JUnit SHA-256 was
`16358f11e15739d408ecd2345bf00e2ae8872f7f7ec94bfb623caebcdbc0cd5f`.
The compact status case now writes its malformed position fixture directly.
The ordinary writer correctly rejects that record before writing. All
12 compact status cases retained their original status assertions with the
production writer guard in place.
[Exact missing original inputs](../historical-input-restoration/missing-original-inputs.md)

## Installed launcher help parity

The previous verifier accepted a launcher with valid installed metadata
that exited successfully and printed only the required Polymarket command
name. Verification now compares the complete root help against the shared
entry-point parser. It aligns the child terminal width with the parent,
strips color codes and normalizes whitespace. Verification reports distinct registration, checkout, timeout and missing-command failures.

Twenty-nine source tests passed, including the reproduced partial-help
launcher, the colored and reflowed output, and existing local command tests.
The actual console launcher verified from a 60-column terminal.
The pinned CPython implementation reads `COLUMNS` before using its
original standard-output handle to infer width.
[CPython 3.14.10 terminal sizing](https://github.com/python/cpython/blob/v3.14.10/Lib/shutil.py)

## Portable candidate archive and embedded launcher verification

The ZIP assembly previously reflected the local checkout's modification times.
Two assemblies with the same file contents produced different bytes. A file
with a Unix epoch timestamp could prevent assembly. The builder now uses a
fixed ZIP timestamp and regular-file attributes, and streams each input
into its declared entry. The member set, compression and input bytes are
preserved. The existing failure test now interrupts an entry after earlier
members have been written and confirms removal of the incomplete archive.

Using the same verified wheel and source distribution, locked requirements,
support files and a synthetic native executable, Python 3.11.18, 3.13.5 and
3.14.10 produced identical 18-member archives. The three README timestamps
were different. Each archive passed CRC verification. Their SHA-256 was
`66595a0d2a04c8c50cea11c108eadab1f462745dbd35313d03af86897a31038b`.
Rebuild the ZIP with exact native and Python artifacts on a supported Windows
host and compare the files before qualifying the intended distribution.
[Python ZIP entry metadata](https://docs.python.org/3.14/library/zipfile.html#zipfile.ZipInfo)

The smoke validates the Windows target paths before extracting any entries.
Names that alias by case, invalid Windows filename components and a file
used as another member's parent are rejected before the
scratch directory is written. Ordinary output names retain their spelling.
[Windows file naming](https://learn.microsoft.com/en-us/windows/win32/fileio/naming-a-file)

The wheel verifier now matches its embedded console and GUI launcher entries
to the checked-out project. The project already verifies source modules,
core and dependency metadata and the source distribution manifest. Synthetic
wheels with missing, stale, differently cased or duplicate launcher entries
were accepted by the prior builder. The candidate rejects them before ZIP
assembly. The locked release tool suite passed 107 cases on Python 3.11 and
3.13. The verifier also accepted both actual scripts from a source-matched
built wheel.
[PyPA entry points](https://packaging.python.org/en/latest/specifications/entry-points/)

## Scoped startup context

The mandatory root instructions decreased from 42,562 to 37,931 bytes.
The capture-boundary document now carries the historical September
interpretation and exact legacy exceptions. The funding research document
carries the exact funding and partial-fill interpretation. The root
continues to require both documents when their work applies. Reviewers
therefore receive the full scoped rules before changing an applicable
source or contract.
[Capture boundaries](../../../RESEARCH_CAPTURE_BOUNDARIES.md) · [Funding research](../../../model-research/FUNDING_AWARE_NEUTRAL_CONTROL.md)

The integrated release tooling scope passed all 162 cases on Python 3.13
and Python 3.14. The Python 3.14 check used the installed console launcher
and the selected source checkout in the same verification run.

## Base operator diagnostics and configuration writes

Configuration status, paper risk without model evidence and CPU compute
selection use the installed entry point without the general CLI or training
handlers. The status command retains the public credential mask. Risk loads
model-evidence code when a model is present and evaluates strict live
requirements through the resolved accelerator where applicable. Compute
reports the selected backend from local configuration. A request to change
the backend preserves the current settings when the requested accelerator
is unavailable. A failed save reports a failure before any notice that
the saved AI setting changed.

A cold Python 3.13 comparison on the same isolated CPU profile reported
1,713 import timing entries for each previous command. Status and compute
both used 394 entries after the change. Paper risk used 396. The three
commands produced byte-identical ordinary output. Tests also ran the base
paths with the numerical and general CLI modules unavailable.

Local configuration retains its existing defaults for unreadable profile
documents and invalid feature windows. Unsupported saved runtime values
produce a bounded status, compute or risk error with exit status 2. That
error leaves the original bytes intact and excludes the malformed value.

JSON and byte writers set the requested attributes while the replacement
file is still private. The final replacement is the end of publication.
The previous callers could receive a permission error after replacing the
target because they reopened it to apply the same attributes. The tests
exercise an attribute failure before replacement and confirm the original
bytes remain. They also verify the published file retains the mode set
while it was temporary. [Python file replacement](https://docs.python.org/3.14/library/os.html#os.replace) · [Win32 file moves](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-movefileexw)

The focused Python 3.13 scope passed all 129 cases and exercised all 79
changed executable lines. Locked Python 3.11 passed 41 selected cases.
The installed Python 3.14 base wheel passed 43 cases with source and
archive identity verified. The wheel SHA-256 was
`132a2f91b147968403d1a7ac2e16836c6fa9b3523092da30dcff57e7bf32423a`.
The source distribution SHA-256 was
`5de4c2120d46b1bfeb5520e4a7c69ad8b1141a12a19799d0065e38282908b124`.

The full local suite recorded 11,651 passes, 91 skips, eight original-input
failures and zero errors. Its failure identity digest matched the previous
baseline at
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The raw JUnit SHA-256 was
`f2d022cabe96d04704481154b3792acd8d95d1d6e9889077a6ca0dca34280d1f`.
Markdown lint also passed on each edited review document after correcting
the blank-line findings in the preceding hosted tooling revision.

## Retained profile evidence and close quantities

A surviving feedback file can be the only indication that a profile had
closed trades. The learning readers and writer preserve its original bytes
when the matching ledger is unavailable. The CLI and shell statistics use
the same check before publishing a report. A profile without prior closes
can create an empty report. A current empty report must match the missing
ledger binding. A complete legacy empty report can be upgraded with that
binding. A zero-trade report tied to a lost ledger stays available for
original-source recovery. The open-position list uses its own projection.

The ledger rejects close quantities that are nonpositive, nonfinite,
Boolean, represented as text or outside the supported numeric range before
calculating a remainder. Native closes still compare exact quantities.
Paper closes retain their existing tolerance. A rejected close preserves
the existing open projection and adds zero closed records.

Explicit compute selection requires a readable JSON object when a runtime
file already exists. The local report keeps the invalid bytes and returns
exit status 2. A fresh profile can still save a CPU selection. Both the
installed launcher and the previous command route exercise this behavior.

The focused Python 3.13 scope passed 663 cases with two skips and covered all
46 changed executable lines. Locked Python 3.11 passed 161 cases. The
installed Python 3.14 base wheel passed 59 cases with module bytes checked
against the archive. The wheel SHA-256 was
`fbf7e622f1f4cb272d54cacd1fa707707dbb5076da768ca3e0db4e12d4eaa692`.
The source distribution SHA-256 was
`403341740a9abe0adfd05d27e85e370820bbe43c9547e3d081486af4a0fb232b`.

The full local suite recorded 11,679 passes, 91 skips, the same eight exact
original-input failures and zero errors. The raw JUnit SHA-256 was
`bf75f0600e3d8aa4d22509688fdf5e652deec68348430dbde3d5d478dc1b5c3f`.

## Bounded local recovery and model provider exchanges

The injected HTTP transport now charges admission time to the same response
window. It recomputes the connect, read, write and pool timeouts before
transmission. An exhausted window produces zero recorded transmissions.
Invalid native recovery durations produce the existing validation result
before the owned reader is started. Explicit Binance recovery still uses one
deadline for its exact order and trade-page reads.

Ordinary owned closes can finish updating the original intent after a
learning file write failure. The trade and its inventory were already
committed as a pair. The close reports a bounded cache warning and the reader
can rebuild learning feedback from the retained ledger. The explicit stopped
application keeps its existing digest-bound retry behavior. Paper closes
reject excess quantity outside their tolerance. Close mode must match for
positions or fills with a recorded exchange order identity.

Round 74 parent and worker provider requests use a direct loopback
connection and accept the response to the selected API operation.
Provenance and residency use the same path. A redirect or an incomplete
body fails before the response can qualify a model. Provider responses
retain the existing JSON and byte checks. Noncanonical worker durations
and waits the platform cannot represent fail before worker or provider
access. Integer durations retain their exact envelope digest.

The focused Python 3.13 scope passed 1,048 cases with three skips. The
direct residency fixture brought changed executable line coverage to
63 of 63. Locked Python 3.11 passed 130 cases. The installed Python 3.14
wheel passed 90 cases with byte parity against the reviewed source.
The wheel SHA-256 was
`8cf3a4dfe659dc5bf2cb088f0951df723e58912bafec434b3653dc6afee3d38a`.
The source distribution SHA-256 was
`f26b964dda3552470624b524e33a300f4735857f0753b3c71455f5b2431c86b5`.

The full local suite recorded 11,722 passes, 91 skips, the same eight exact
original-input failures and zero errors. Its raw JUnit SHA-256 was
`1bf151b8740c55b2b13abb1e0b53108ebb3fe9f283a018e463d9d85594f087a8`.
The direct fixture used for changed-line coverage also passed in the
rebuilt wheel after the full suite had started.

## Shared model deadlines and verified stop reporting

Model preload, unload and review each use one elapsed-time budget. The
remaining time limits provenance, generation, residency checks and polling.
A late response cannot satisfy a later phase. Simulated clocks verify the
remaining allowance and prove that generation and residency checks are
skipped when earlier work exhausts the operation budget.

Paper Stop saves its local authority before it checks the position pair.
The CLI distinguishes a durable Binance Stop from failure to write its
local state. A failed Pause or Resume marker is reported alongside any
committed durable change. Tests retain the original marker bytes and
verify the controller separately.

Close dispatch requires a readable position pair. A damaged closed
projection blocks native close preparation with the original opening
scope unchanged. A paper fill whose local projection fails remains in
the original journal. The worker reports reconciliation required and
retains a STOPPING state. A Stop retry checks existing paper inventory
before consulting the book again. Position integrity reports retain short
schema field names and bound unfamiliar diagnostic content.

Paper startup and terminal state checks also verify the closed projection.
An ownerless Stop preserves its STOPPING state when either side of the
position pair is unreadable. In the fixed malformed-record fixture, the
first diagnostic line decreased from 7,133 bytes to 202 bytes and retained
the original schema field indicators.

The focused Python 3.13 scope passed 710 cases with 2 skips. The
separate stale-position check exercised the remaining branch and brought
changed executable line coverage to 112 of 112. Locked Python 3.11 passed
164 cases. The installed Python 3.14 wheel passed 62 tests with
byte parity. The wheel SHA-256 was
`798388221acbcce46e06203e5505c63df9b6fa4421a9b84657736723483ec970`.
The source distribution SHA-256 was
`0e072d10eb1dcf3f6c1b9aba76aa764bb6204aded84bc312229c509d9cbd55a9`.

The full Linux source suite passed 11,748 tests, skipped 91 and reported
zero errors. Its eight failed case identities exactly matched the historical
original-input failures. The separately verified stale-position case was
added after the full run started. Raw JUnit SHA-256
`7347e9b2d8ab52c6b173e91da992a27d5b26b4c0ec4fcae1a74d07438ec5d2ca`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

## Read-only retained paper close recovery

The paired position writer now requires a paper close to carry the original
opening intent and a unique closing intent. The duplicate-child check and
the existing lot comparison run inside the same writer fence. A failure to
write the startup or terminal control marker still releases the journal so
the operator can reopen the original profile.

`positions --paper-recovery` opens the selected paper journal read-only and
keeps its verification queries in one transaction. One fenced position
snapshot supplies both the projected quantities and their exact digest.
Only a single retained child event whose quantity explains the discrepancy
qualifies for display. Two plausible fills leave the close unresolved. The
operator report supplies the event hash and filled quantity without making
book requests or recording a close.

Tests exercised missing and uninitialized journals, an existing writer,
an interrupted position transaction, conflicting book outcomes, two retained
fills and exact journal and position file preservation. The native command
contract adds one option to `positions` and retains all existing routes.
Its SHA-256 is
`bcdac9b203c0b49dacdfce5e72117f9904f43bd670df14328eba987c1bf32aab`.
[Operator command](../../../RUNTIME_CONTROL_STORAGE.md#inspect-a-retained-paper-close) · [DuckDB 2.0 source review](research.md#paper-journal-file-access-and-snapshots)

Before integrating the Stop and journal changes below, the full Linux suite
passed 11,761 tests, skipped 91 and reported zero errors. Its eight failed
case identities match the original-input baseline. Raw JUnit SHA-256
`085f6b0f01db753ee9fad4c3b73568d06b03d41f664f24764c4edcd5d0eb1be4`.
Six additional cases exercised the active writer, valid report, option
conflict and inconsistent positions separately. Locked Python 3.11 passed
117 cases, and the final pre-integration wheel passed 161 installed tests.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

## Paper journal integrity and terminal Stop

An empty position list can coexist with a retained paper intent or with
executed inventory that has yet to reach the position projection. An
ownerless paper Stop now verifies the original journal and position pair
before marking the profile stopped. The read-only DuckDB handle remains
open until that marker is saved. An unavailable journal, integrity errors,
remaining inventory or blocking intents keep the profile in `STOPPING`.
The worker applies the same blocking-intent check at shutdown.

The journal verifies its intent and event hashes before deriving inventory.
The integrity scan reads all intents, one ordered event result in batches
of 1,024 and all settlements. It reports events with missing intents and
derives settlement proofs from the verified latest event hashes. In a
24-intent fixture, the scan dropped from 26 database queries to 3. A
1,025-intent fixture exercised the next batch without increasing that
query count. Malformed retained quantities fail the integrity gate before
the cash and inventory calculation.
[Paper journal file access and snapshots](research.md#paper-journal-file-access-and-snapshots)

The integrated Linux source suite passed 11,776 tests, skipped 91 and reported
zero errors. Its eight failed case identities match the original-input
baseline. Raw JUnit SHA-256
`c1267e0b7950cfd54e2de042e8c35f103025304649046811bd70c2fd8ecfc814`.
The focused scope passed 613 cases, and five separately verified cases
exercised the extra sequence, settlement, startup and identity assertions.
The combined tests covered 268 of 274 changed executable lines.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

Locked Python 3.11 passed 133 checks. The final installed Python 3.14 wheel
passed 181 checks with module byte parity. Its SHA-256 was
`6eab6d0a416e9dee0f1025f7e7d37f274dc748e453376145aa9f491eaefa394a`.
The source distribution SHA-256 was
`e622c0eb6d7255f22aece3036c7aba20719e1f6020815b3915dea42549055e16`.

## Verify paper close accounting on retry

A source-only recovery receipt could match after a later paired update
changed the closed trade's prices, fees or result. New receipts bind the
reviewed source digest and a fixed set of owned lot and cash fields. A
retry compares those fields before returning `already_applied`.

Older receipts still use their original digest. The retry checks the
direct fill facts, original opening price, retained fee bounds and cash
arithmetic that the journal and ledger can establish. Binding the exact
original allocation of opening fees requires a version 2 receipt.

The synthetic cases reject changed fees, a consistent rewrite of fees
and PnL, a changed exit price, and legacy quantities or PnL that disagree
with a retained fill or the recorded cash arithmetic. A valid legacy
retry returns `already_applied`. These retries preserve the journal,
position pair and Stop marker and make no new book requests.
[Operator application](../../../RUNTIME_CONTROL_STORAGE.md#apply-a-reviewed-paper-close)

The Python 3.13 paper, close and paired-transaction scope passed 293
tests with one Windows-only skip. The focused paper scope passed 147
tests each on locked Python 3.11 and the installed Python 3.14 wheel.
Tests covered 28 of 30 changed executable lines. The unexercised path
handles a missing opening event during legacy receipt verification.
Both offline distributions matched the staged application sources,
and the generated Windows command metadata kept its prior bytes.

In a cross-version rehearsal, the previous installed candidate rejected
the new receipt and preserved all five retained files. Returning to the
new candidate verified the same receipt with all five file digests intact.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `paper_close_recovery.py` | `d31153325865c0b7cb63d95bea882b3fdecbaa75` |
| Offline wheel | `a66a4c7fe5a5395be152b2c2fbf8bb709bdf98d379affc594e4ce7dc9284f8a9` |
| Offline source archive | `d2780cfed773a9ed0ae9587e6e4a526c4138a3a208f550e376574b9ba25253c3` |

## Hold the paper Stop marker through close recovery

The paper close application captures the verified Stop marker before
reading the journal and position pair. The final writer reacquires the
same interlock used by participating marker writers, compares the marker
with the captured one and holds it through paired publication. It
releases the interlock before refreshing derived learning feedback.

The synthetic race cases change the marker after the review and before
the writer starts. Resume, a renewed Stop and a Resume followed by Stop
all preserve both position files and the original journals. An older
valid Stop marker without a revision can still admit recovery. The
interlock test checks access from a second thread during paired
publication and during feedback refresh.
[Operator application](../../../RUNTIME_CONTROL_STORAGE.md#apply-a-reviewed-paper-close)

The Python 3.13 paper, signed close and position transaction scope
passed 314 tests with one Windows-only skip. The focused scope passed
168 tests each on locked Python 3.11 and the installed Python 3.14
wheel. Coverage reached all 16 changed executable lines. A separate
process using the installed wheel found the marker interlock held
during paired publication and free before feedback refresh. Both offline
distributions matched the staged application sources. The generated
Windows command metadata kept the same bytes, and 74 portable bundle and
release validation tests passed.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `autonomous_control.py` | `cc45badcfade7b3ca9cb4acebec32cb0b66f5006` |
| `paper_close_recovery.py` | `2e705114694ef0602d97c711b488a03dff7f9b3d` |
| `positions.py` | `9c4271b6c4f08b24dfb6ccd298ab4ebc9d8f3e06` |
| Offline wheel | `f28df53ee3dd860e8e33f194af5abb0bb7158cbb43ccc47c1d57ab5970059ac2` |
| Offline source archive | `e26d11c776be1412b0708b50ff3c1127499581df381de83aaf1fd20324b2aad8` |

## Document the recovery and position API contracts

The function descriptions distinguish report reads from reads that can
publish a committed replacement. They also specify validation, owned
inventory and cash units, the result of a zero-fill retry, and how an
optional interlock error reaches a caller. An AST comparison confirmed
the same executable structure across the five revised modules while
checking the ordered arguments and return descriptions of 18 callables.
The revision passed 114 recovery, position and control tests. The
installed CLI parsed all nine standalone commands in the operator
guide, and the generated Windows command metadata reproduced its
prior bytes.
[Operator reports](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

## Explicit application of retained paper closes

The operator supplies the reviewed closing intent and both position and
event digests after stopping the original paper profile. The application
holds the original journal read-only, verifies the retained event and
rechecks the position digest and signed obligations inside the paired
writer. It uses the same fee allocation and realized P&L calculation as an
ordinary paper close. A retry of the same review returns the existing
record. Recovered closes record a receipt digest. Ordinary closes keep
their existing persisted shape.

Synthetic fixtures exercised full and partial closes, both P&L directions,
stale position pairs, competing writers, interruption between the two
projections, separate retained lots and pending signed obligations. The
journal bytes and the original number of book requests remained unchanged
through application. `recover-paper-close` adds one command route and
the native contract SHA-256 is
`98b0627faae8f85124d2e2821606762d44bd7e06304b419ee2bc69195c965773`.
[Operator application](../../../RUNTIME_CONTROL_STORAGE.md#apply-a-reviewed-paper-close)

The OHLCV record now lives with local market normalization. The legacy
`api.Candle` import still returns the same type. The retained paper report
can start in an isolated process with the Binance HTTP module and numerical
handlers unavailable.

The documentation pass replaced the main onboarding page, operator runbook
and documentation index, and added a uniform function contract example.
The baseline identified 4,924 public callables across 604 runtime modules,
of which 1,506 had a docstring. The new contracts document the paper,
paired-write and bounded HTTP boundaries in the existing Python format.
The relative-target scan checked 1,306 link occurrences across 365 tracked
Markdown files. All 88 missing targets came from six retained upstream
excerpts that use paths relative to their original publisher.
[Contribution standard](../../../../CONTRIBUTING.md#function-contract-example) · [Architecture work plan](../../../DEVELOPMENT_PLAN.md#function-contracts-and-documentation-review)

The full Linux source suite passed 11,785 tests, skipped 91 and reported
zero errors. It reproduced the eight original-input failures and identified
two missing README references. The feature-contract wording and the
code-discovery reference were restored, and both documentation checks
passed against the corrected README. Raw JUnit SHA-256 from the full run
`8dd294a10e4f9950577b458203fc1079d4e1597022c5cc6fa96c11d7082e80bf`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

The focused suite passed 595 cases with six skips. Ten additional cases
brought changed executable line coverage to 134 of 138. Locked Python
3.11 passed 137 cases with three skips. The corrected README matched the
wheel description and source archive. The installed Python 3.14 candidate
passed 201 tests with application module byte parity. Its wheel SHA-256 was
`2eb99c2ef0f2a8a9e2d3be0dcbcdf72c6edc121b9b6bae2e9042b8f7981f091c`.
The source distribution SHA-256 was
`02f64e5d3b38b17c7fb8cf5f4c93796434e366330b3450fe51b262329eedc0e1`.

## Local operator commands without venue clients

Polymarket argument discovery now loads the command contract independently
of its authenticated runtime. The root and Polymarket help were byte-for-byte
equal across both versions. All 112 routes retained the same native contract
digest. In a fresh Python process, parser discovery loaded 241 modules
instead of 461.

Polymarket status, control inspection, enrollment, Pause and Resume share
the local operator module. The absent-ledger status returned identical JSON
and left the selected ledger absent. That command loaded 243 modules instead
of 461. Controlled tests also made the HTTP clients and the authenticated
runtime unavailable while exercising local status and the native parser.
[Polymarket operator procedures](../../../POLYMARKET_LIVE_EXECUTION.md#operator-surface)

Binance paper Stop and startup now use compact obligation counts and selected
schema error codes. In a fixture with 64 long diagnostics, the Stop result
decreased from 70,764 bytes to 331 bytes. Both results preserved the failed
close and the owned position. The compact result withheld the fixture's
retained identifiers and preserved the original diagnostic counts. Exact
retained fills remain inspectable through the paper recovery command.
[Retained paper inspection](../../../RUNTIME_CONTROL_STORAGE.md#inspect-a-retained-paper-close)

The focused scope passed 567 tests. Eight supplementary invocations covered
local enrollment, inspection, diagnostic branches and installed dispatch,
bringing coverage to 117 of 121 changed executable lines. The locked Python
3.11 source scope passed 134 tests. The installed Python 3.14 wheel passed 152
tests after every installed Python module was compared to its archive entry.
The tested source and wheel agreed on packaging metadata and README bytes.
The wheel SHA-256 was
`07a48c9d29d650911e84181a96aa50a6c87060ade74867b8e0b6ccdbf5b987ae`.
The source archive SHA-256 was
`5bd67380fc04f9da16615ab94fcb552430453cd9915c50d0a441f1d46df56311`.

The full Python 3.13 run passed 11,795 tests with 91 skips and zero errors.
Eight failures matched the original-input digest
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
Two status tests still imported the former private helper. Both now exercise
the public CLI and passed in a 78-test rerun. Application source was identical
for the full run and the rerun. The full JUnit SHA-256 was
`d2fa251c702f65494215b0408614318c9e7a5558fc66ef64f65de677a1b9e36e`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `operator_status_cli.py` | Profile scope, controller state, heartbeat decoding and compact rendering | `0ec084dc5eb3b42fceaf5884e2b29ad35f1fc64e` |
| `cli.py` | Configuration report and shared compact status | `f3a5f349457f43548aef2faa6598404c8da833bc` |
| `entrypoint.py` | Shared deferred parsing and runtime command dispatch | `b5930cbe8f68c6288e04ce798f912468a540e856` |

## Signed recovery inspection and runtime-control contracts

The Binance opening and closing recovery commands share endpoint-selection
and error definitions with the HTTP client. Both commands inspect enrolled
receipts or list pending IDs with the HTTP client and strategy dependencies
unavailable. The isolated subprocess kept the execution journal unchanged.
In fresh Python processes, an absent-profile open inspection loaded 257
modules instead of 441, and a close listing loaded 258 instead of 442. Each
retained its original diagnostic bytes and left the selected directory absent.
[Local recovery procedures](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

USD-M inspection renders the order's venue-reported realized PnL less its
commission only when all fills identify the same margin asset and every
commission uses that asset. Synthetic long and short receipts, missing
margin evidence, mixed and different fee assets, and narrow and wide exact
amounts exercise the reporting boundary. Account cash, funding, native lot
basis and application still require their own admission evidence.
[USD-M source fields and qualification](../../2026-12-01/usdm-terminal-cash-evidence/review.md) · [Decimal and import research](research.md#signed-recovery-inspection-and-exact-arithmetic)

The shared runtime-control module now documents inputs, return values,
interlocks, expected failures and persistence effects across the maintained
entry points. All 20 inventoried public callables in that module now have
docstrings. The wider inventory counted 1,536 documented public callables
out of 4,935 across 608 runtime modules. Owned release, ownerless Stop and
stale-owner Stop share one durable stopped-state writer. A deterministic
comparison retained every stored field and digest across all three transitions. The
comparison SHA-256 was
`4a300042f8b91cb4f9d07d2352ad1d752d8482be10fb0eb94711ad446caeec64`.
[Enrollment and recovery](../../../RUNTIME_CONTROL_STORAGE.md#interrupted-enrollment) · [Function contract standard](../../../../CONTRIBUTING.md#function-contract-example)

The integrated focused scope passed 543 tests with three skips and covered
all 47 changed executable lines. This exercised live request validation
with synthetic transports, enrolled local opening and closing recovery,
ordered Stop and SQLite authority on both venues.

The full Python 3.13 run passed 11,804 tests with 91 skips and zero errors.
The eight failures matched the original-input identity digest
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The full JUnit SHA-256 was
`77da9010ef2fae9c3a28cb4fb9999d8958e5fd7c785e35e38a94115a975548e7`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

The locked Python 3.11 source scope passed 227 cases. An offline install of
the exact Python 3.14 wheel passed 238 cases with one skip. The wheel's
application files matched the installed files and the source archive
retained the revised recovery tests. Its wheel SHA-256 was
`6d07d5bc196d4ba3a52029975bdd968d9f086f495d645b0967086e149170e18f`.
The source archive SHA-256 was
`cb12d77eb76f26f2c2789d25c3caffc0c279ca329e34bc0092a2e40ce115837b`.
The seven maintained documents in this review contained 24 CLI examples that
passed parser validation and 223 local link targets that existed. Command
validation only parsed the examples. The native contract retained all 112
routes and the same digest.

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `binance_api_contract.py` | Shared environment and error contract without transport dependencies | `61667b865d44d3df99ad0d86540d0f8cf1412fc4` |
| `binance_close_application_cli.py` | Exact order economics in the inspected receipt | `d34b3a034ced7bfb54f93c9e48568f17e0f57dd3` |
| `binance_recovery_cli_support.py` | Deferred configuration, authority binding and read observations | `8fb0dcc5c249321aa43cd642836caf92fcd65a71` |
| `runtime_control.py` | Enrollment, leases and consistent Stop completion | `bdb9a167c3e1f10e2c1b150a2989c7740fb3410d` |

## Bounded shadow audit and recovery errors

The live shadow provider checks positive integer input and output telemetry,
the 128-token output cap and the 4,096-token combined context before a model
residency query. The original implementation queried residency for a complete
response with an excessive combined count or an empty count. Injected
responses exercised the exact context limit, one-token overflow, invalid
completion and exact wire digest. The same budget checker validates the
stored decision. [Ollama response fields](research.md#local-provider-token-measurement)

The audit reader bounds each text line before parsing JSON and verifies each
record in chain order. Startup keeps the validated case IDs and tip. Measured
token counts in current records require integers. A restarted reviewer reports an already
recorded case without another provider request or journal append. The synthetic
restart kept the original bytes, added one fresh case, and preserved a valid
chain. The legacy audit fixtures still validate.
[Shadow operation](../../../AI_MODEL_SELECTION.md#live-autonomous-ai-boundary) · [Text and timing sources](research.md#bounded-shadow-audit-inputs)

A synthetic 512-record audit occupied 1,369,384 bytes. Both implementations
verified the same file digest and chain tip. Traced Python allocations at
startup peaked at 5,644,528 bytes before the change and 165,632 bytes after it.
The retained allocation increased from 65,921 bytes to 115,523 bytes for the
case identities that prevent repeated provider calls.

A malformed enrollment value now reaches the normal unavailable outcome on
both venue controllers. Locked Python 3.11 reproduced decoder recursion on a
bounded but deeply nested record. A malformed state type failed on both
tested interpreters. The reader verifies schema and identity shape before
hashing the fixed record shape, and the original file remains available for
operator investigation. The child-exit tests explicitly load the selected
package for both sides of the enrollment commit.
[Enrollment recovery](../../../RUNTIME_CONTROL_STORAGE.md#interrupted-enrollment)

When a synthetic owned opening collector retained both selected responses and
then reported a local storage error, the CLI returned structured uncertainty.
It preserved the observed reads, retained the exact receipt and withheld the
raw storage error. A new local inspection confirmed the receipt while Stop and
inventory stayed in their original state.
[Opening operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#recover-a-pending-opening)

The exact terminal open and close interfaces now use the same function
documentation format. Their contracts name the original selection, asset
units, transaction and retry effects, deadlines and caller-visible errors.
[Function contract standard](../../../../CONTRIBUTING.md#function-contract-example)

The focused Python 3.13 scope passed 489 tests with one skip. Four targeted
Python 3.11 checks added coverage of blank audit records and bounded enrollment
decoding. The combined reports covered all 59 changed executable lines. The
locked Python 3.11 source scope passed 185 cases with one skip. The offline
installed Python 3.14 wheel passed 160 cases after verification against every
installed Python module. The source archive retained the revised tests and
the wheel description matched the README bytes.

The full Python 3.13 run passed 11,815 tests with 91 skips and zero errors.
The eight failing cases matched the original-input identity digest
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
The full JUnit SHA-256 was
`c0d55e9fedbfa69082c06f8af7ee81b7afb5a9a60a922df02988221fece1d042`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

The tested wheel SHA-256 was
`a66881c2061c7e68d80e9a2526a99221ace12a4ee57f564e24d3dcefe8629d17`.
The source archive SHA-256 was
`d7e894b25e22510f85d09f99612821ed887ae370cbfa61def9787848f18a1c18`.

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `live_ai_assist.py` | Token admission, audit, and restart without repeated generation | `8a3a920968258d2341d0cca4add5eef87ae85d9d` |
| `runtime_control_storage.py` | Bounded enrollment shape and original authority | `2244df40cd871a2ec3f366e674be2c0ac06724c1` |
| `binance_open_recovery_cli.py` | Observable state when local retention has an error | `f9e12d509c56a12d4f931e6912bfc447b2818532` |
| `binance_terminal_fills.py` | Exact order, fills, and native-unit interface descriptions | `a519aee3a66d5a6caad150e2874cf3e9c9a5f7f6` |

## Shadow review clock and durable decisions

The reviewer records wall-clock completion after a provider response using
an independently measured elapsed latency. A completion before its original
observation, or an invalid clock value, now produces `shadow_failure` before
the audit write. A subsequent reviewer can open the same valid chain and
admit a fresh completion after the clock recovers. Tests made both a backward
and a non-finite clock observable, retained the earlier bytes, and restarted
against the exact file.
[Clock behavior](research.md#bounded-shadow-audit-inputs)

Current audit decisions validate the stored field types before construction.
The reader checks the actual boolean, action, summary, reason codes, risk
multiplier and confidence values. Retained legacy fixtures still load through
their original validator. Synthetic rehashed records with an encoded string,
boolean number or structured summary failed current validation.

## Local console and report discovery

The installed menu verifies terminal and ANSI capabilities before loading the
console. Starting without a terminal preserves exit code 2 and its diagnostic.
The implicit invocation loaded 238 modules instead of 1,766, and explicit
`menu` loaded 242 instead of 1,768. The focused tests exercised both terminal
checks with the execution and TUI modules unavailable. A supported terminal
reached the existing console launcher in the synthetic routing test.

The plain shell uses the installed dispatcher. Its local interval, objective
and backtest listing commands worked with training, authenticated clients and
the execution runtime unavailable. Terminal metadata came from its existing
registry. A valid backtest report remained visible beside malformed JSON,
malformed metadata and an unreadable record. The original listing order and
report fields stayed the same for valid inputs. Shell startup and interval
help loaded 247 modules instead of 1,773 with identical process output. The
standalone `objectives` command loaded 241 instead of 1,768 with its original
output. The generated native contract retained all 112 routes.

The focused Python 3.13 scope passed 490 tests. Six terminal admission probes
supplemented it and all 95 changed executable lines were covered. The locked
Python 3.11 source scope passed 180 tests. The exact Python 3.14 wheel passed
183 installed tests after a byte comparison against every packaged module.
The source archive retained the revised tests and the wheel description
matched the README bytes.

The tested wheel SHA-256 was
`134c048982f2b1d7c44803a21b9c547992c59758ad15a420805032ecc2e21b9a`.
The source archive SHA-256 was
`23514afc2f4df9d71c87df5ac39c5f6ea4287795634ec056cf6b7f49f6cdcf1b`.

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `terminal_menu.py` | Terminal capability checks ahead of optional imports | `7459bf19e398eb9f9590c949897b69c7d4885c67` |
| `shell.py` | Local fallback commands and shared deferred dispatch | `037b14b8ffe31444c83ec017a1faa9ab3a6a3a41` |
| `backtest_catalog.py` | Local report discovery and malformed metadata handling | `2165d9eae91281dc9f099f4f0783e5ca70853d19` |
| `objective.py` | Metadata lookup and separately loaded numerical scoring | `532edbc120eb2bd6093c238c6f77a49ad69292a6` |
| `live_ai_assist.py` | Durable decision field types and completion clock validity | `73c74e5bc222735b74f586bf6c648bdfcc979e22` |

The full local suite passed 11,828 tests, skipped 91 and reported zero errors.
The eight missing-input failures matched the original failure identities.
The raw JUnit SHA-256 was
`3c7a5a02f8ff9fb58b60b8110ca9eaaf56ac5e04c118411612fb0605f4fbb694`.
Locked Python 3.11.18 compiled all 2,212 tracked Python files. The 610
runtime modules had zero unresolved top-level internal targets and no
cycle in that import graph. The public-callable census identified 1,556
with docstrings out of 4,939. The census counts syntactic declarations,
including public methods and generated research modules. A documentation
pass resolved 268 local links and parsed 26 installed command examples
across nine maintained guides.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md) · [Function contract migration](../../../DEVELOPMENT_PLAN.md#function-contracts-and-documentation-review)

## Plain shell profile and durable controls

The installed shell accepts an existing profile and carries that binding to
local positions and dispatched CLI controls. Native and shell selections
must agree with each other and with command arguments before dispatch.
The status frame shows the complete selected directory. A missing selected
profile returns an error before creating anything. The generated Windows
contract retained all 112 routes and their workflow grouping. Only `shell`
added an option. The new contract SHA-256 is
`f634f4eaa460831574483404e4145e38167fe962e6542b2c5489fee675eb6022`.

The slash controls now use the same local operator functions as their CLI
counterparts. A Stop on an enrolled profile preserved its lease identity,
latched the Stop epoch and returned the same epoch on retry. Another enrolled
profile stayed unchanged. Status checks the durable controller for either an
explicit or a default profile. A missing marker reports `UNAVAILABLE` and a
lost enrolled ledger reports a failed observation. Both checks preserve
existing evidence. A malformed slash command returns its parser status to the
input loop. `/auto start` now directs the operator to the validated start
command. It previously replaced a pending paper Stop with a running marker.

The Python 3.13 focused scope passed 214 tests and skipped 27 native preview
cases. One supplemental command-exit probe completed coverage of all 59
changed executable lines. The locked Python 3.11 source scope passed 187
tests. The exact Python 3.14 wheel passed 59 installed tests. A separate
installed console process verified the selected path with spaces and a
percent sign, rejected a conflicting path and preserved both profiles
byte-for-byte. The archived test and wheel description matched the source.

The documentation pass resolved 345 local links and parsed 28 installed
command examples across ten maintained guides. It aligned the contributor
coverage instructions with the 95% changed-line gate and added 12 public
callable docstrings. The current inventory has 1,568 documented public
callables out of 4,939. Each subsequent cohort still needs semantic review
of the inputs, result states and side effects.

| Reviewed source | Boundary and tested range | Git blob |
| --- | --- | --- |
| `entrypoint.py` | Installed and native profile dispatch, lines 119–175 | `774965439949f232619c7e5bd219bb0bbbd07b7b` |
| `shell.py` | Profile construction and command dispatch, lines 98–342. Controls and shell startup, lines 529–657. | `8286fd13bf8fadb34deb1d5fdc63e55741f22846` |
| `cli_parser.py` | Shell directory argument, lines 2630–2636 | `98514a63daa43a0d13ec1b892423d4b81147ab17` |
| `autonomous_operator_cli.py` | Existing profile admission and durable status, lines 54–100 and 303–324 | `07364b02f84380e6513a29f2b4fbb40509bfaa6d` |

The full local suite passed 11,834 tests and skipped 91. It reported zero
errors and the original eight missing-input failure identities. The raw
JUnit SHA-256 was
`7d0737fab23a225a607899bf3183b2e648293f074e3657c3371f0905a59c0b0c`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

The tested wheel SHA-256 was
`0b0302d8c5cfa495da839c3d6d37b803e21b6f96c2ef22fe7fb0efe3a786dc6b`.
The tested source archive SHA-256 was
`499f58387e07b332e902b209f6ec446b88070ecd6731c882af7e62079b267d1f`.
[Installed shell procedures](../../../RUNTIME_CONTROL_STORAGE.md#use-the-same-profile-in-the-plain-shell) · [Coverage workflow](../../../../.github/workflows/ci.yml)

## Local Stop ordering and position inspection

A paper Pause or Resume previously replaced an existing Stop marker. It also
overrode a Stop recorded by another process after the command's initial read.
Local state writers now reserve the same marker interlock through the state
check and atomic replacement. Pause, Resume and startup preserve an unresolved
Stop. The startup path checks for a known pending Stop before broker work and
closes a paper broker if a Stop arrives during preflight. A competing writer
receives a bounded failure while the interlock is held. A subsequent Stop can
retry against the original profile. The signed Binance controller retains its
separate enrolled authority and receipt.

A local position report previously could publish a pending paired replacement.
All seven exercised CLI and shell report or close-check paths now return
`Position recovery is pending` and retain the original SQLite journal and both
projections. A normal recovery-capable operation can still publish the exact
admitted pair. `positions --learning` keeps its existing derived feedback
behavior for a verified pair. It reserves the inspected journal generation
while saving feedback, and a competing writer cannot publish a newer pair in
that interval. A pending pair blocks the report before it can save feedback.

The Python 3.13 focused scope passed 487 tests. Its two supplemental controls
completed coverage of all 72 changed executable lines. The locked Python 3.11
scope passed 420 tests and the exact installed Python 3.14 wheel passed 71.
These checks include the original Model Lab recovery diagnostic. The internal
pending-recovery error keeps its existing text. CLI and shell inspection use
the shorter operator message.
The archived tests matched the source, the wheel description matched the README
and all 112 generated native command routes retained their prior contract.

Locked Python 3.11 compiled 2,213 tracked Python files. The top-level runtime
import graph resolved all internal targets across 610 modules and found no
cycle. The public-callable census identified 1,574 documented callables out of
4,939. The review resolved 349 local links and parsed 28 installed command
examples across ten guides.

The corrected full local suite passed 11,850 tests and skipped 91. It reported
zero errors and matched the original eight missing-input failure identities.
The raw JUnit SHA-256 was
`f4a74cf71fd39a3ab79598af8a11acce2f94846652741dc1ec2248ae28c19335`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

The tested wheel SHA-256 was
`3ac1e71746cfdb3976f1701d5963b87bd2ccae56915d9faeb1659b2bb3b4c9a6`.
The tested source archive SHA-256 was
`73170184982c9fc0e32c5bee4f6d168f6eafab8bcb01d5edc7d01604bc62237d`.

| Reviewed source | Boundary exercised | Git blob |
| --- | --- | --- |
| `autonomous_control.py` | Legacy state lock, atomic marker and pending Stop | `decd4952f40495d4b9d76c39d607df413cdcec46` |
| `autonomous_operator_cli.py` | Early and late operator checks and read-only reports | `57f4921076c28708f3858b3403a7d9d30dbfcf0f` |
| `autonomous.py` | Worker startup rejection and paper broker cleanup | `7dc28287896bc7b1cf32fc27657c5ef0693ea597` |
| `position_transactions.py` | Read-only snapshots, deferred publication and writer reservation | `eabe1682757cb089ac775c7a2b850dafca1f8e92` |
| `positions.py` | One pair for reports and qualified learning feedback | `9b43a75d68a824a5ac62582ca10619bca7a5e7fa` |
| `shell.py` | Pending-recovery diagnostics for local inspection | `df544187d6b73e038fd75b13259fbc9bbfdc1173` |

Repeat competing Pause, Resume, Start and Stop from installed processes on the
supported Windows host. Close the prior version's writer before switching the
profile to the new interlock. Independent supervision, final paper-entry
admission and physical storage qualification remain open.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#select-the-original-session-directory) · [Platform research](research.md#cross-process-ordering-for-local-stop)

## Binance paper admission and bounded local markers

The Binance autonomous paper worker captures the active marker revision before
inference and checks it before obtaining a book. A final interlock validates
the same revision after the book read and before the paper journal receives
an order intent. The protected region covers only local journal work. A
Pause and Resume at the same timestamp use distinct marker revisions.
Offline tests changed control during a synthetic book read and found zero
new journal intents or positions. A Pause and Resume during inference also
skipped the book request. An unqualified marker ends the paper worker with
`local-control-unavailable` and the installed command reports exit code 2.
The worker preserves the original marker observation and its position state.

The local marker reader checks an encoded 64 KiB limit before JSON parsing.
It accepts older supported fields and handles invalid notes or timestamps as
unavailable evidence. Writers validate encoded size before atomically
replacing the marker. Active requests preserve an unreadable original marker
under the same interlock. In a synthetic 8,388,649-byte fixture, peak traced
allocations fell from 16,783,454 to 71,315 bytes. A pending Stop also blocks
worker imports through the installed entry point. The matching failure
process imports fell from 1,774 modules to 247, with the same diagnostic and
exit code 2. These measurements cover the Linux CPU fixture and installed
route behavior still needs physical Windows qualification.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#select-the-original-session-directory) · [Bounded I/O research](research.md#bounded-shadow-audit-inputs)

### Shell completion scope

An interactive shell installs completion only for its session and restores
the previous process callback when the session exits. The failure test
verified that the old callback is restored and the shell instance can be
collected. A separate Linux pseudo-terminal run verified the active callback,
then quit and checked restoration through the real readline module. A
noninteractive shell never imports the optional completion module.
[Readline interface](research.md#terminal-completion-lifecycle)

### Candidate verification

Python 3.13 passed 521 focused tests. Supplemental preflight and marker probes
covered the remaining lines, for coverage of all 141 changed executable lines.
The locked Python 3.11 source scope passed 382 tests and the exact installed
Python 3.14 wheel passed 87. The Python archives retained the tested sources,
metadata and regression tests. All 112 generated native routes kept the same
contract. The documentation pass resolved 356 local links and parsed
28 installed command examples across 10 guides. The locked Python 3.11
compiler checked all 2,213 tracked Python files. The static application import
graph has 610 modules and 2,393 direct local edges, with all local imports
resolved and no cycle among those edges. Its edge digest is
`7dab0c52de306144f5f6dcb893fca0741fdde09f34e34c68371d2cddbb6bbd0a`.

The local full run stopped at 99 percent during the Cloud environment
transition and produced no JUnit result. The scoped, locked and installed
runs above completed on the exact candidate sources.

The tested wheel SHA-256 was
`2f89255f5abda4518f0e10b1d151facfa77c3eb4f535a98e2bbda3db1abcd65c`.
The tested source archive SHA-256 was
`8c715b9e61297b1fa025506d98d465791ed0ebac879d8699fa584606b567d07e`.

| Reviewed source | Boundary exercised | Git blob |
| --- | --- | --- |
| `autonomous.py` | Paper proposal revision, last admission and controlled exit | `e34c719c7dfe291e3a527e4f73312154e1dc518b` |
| `autonomous_control.py` | Bounded marker fields, legacy authority and local interlock | `dbc0a89f5869d581648032326d66f850b30b4961` |
| `autonomous_operator_cli.py` | Startup check ahead of general strategy imports | `3714d49d3006075bb0bea9e4a0f5df7ffa7c6055` |
| `binance_paper.py` | Local journal admission after the book read | `3ca73ec0f7974af48890ef62f3b3ce0761e6205f` |
| `cli.py` | Direct startup compatibility and unavailable exit reporting | `76aaf4ea8f245b65e76fe5ad05c4af87f0bd4352` |
| `shell.py` | TTY completion setup and callback restoration | `f68b099050c996a38c5cd1437c6c3733fce75f96` |

## Committed close receipts and bounded paper journal reads

The Spot close applier publishes the paired position transaction and verifies
its retained receipt before attempting derived feedback. That refresh runs
after the stopped recovery guard releases. A simulated feedback permission
failure returned the committed receipt and preserved the original feedback.
The next exact retry regenerated feedback with one close record and no new
order. The operator warning omitted the raw filesystem error.

Paper journal integrity checks read intents, current events and settlements in
batches of at most 1,024 rows. Reconciliation preserves query order and uses
three queries for the integrity scan and five for the full check. Scoped
reconciliation includes foreign closes and settlements referring to the selected
inventory. Both wrong-venue cases failed ownership checks despite consistent
record hashes. The closing intent could not settle the selected inventory, and
unrelated venue obligations stayed outside its blocker count. A synthetic
4,096-intent scoped scan kept the exact report digest. Peak Python allocations
fell from 5,732,153 to 2,627,863 bytes for integrity checks and from 5,012,270
to 4,040,389 bytes for scoped reconciliation.

Paper amount validation bounds the input and fixed-point width before
serialization. A tiny exponent string can no longer materialize an arbitrarily
wide receipt. Reconciliation carries its own Decimal precision for the stored
quantity bounds. In a synthetic caller context of six significant digits, the
verified residual remained exactly `1.111111101111`.

An exact paper settlement retry returns the committed receipt. A distinct
settlement or changed source evidence remains a conflict. An abrupt writer
exit immediately after commit followed by a fresh process returned the same
receipt digest, one settlement row and zero remaining quantity.
[Operator procedures](../../../RUNTIME_CONTROL_STORAGE.md#retained-closing-application) · [DuckDB client reference](research.md#duckdb-batched-paper-journal-reads)

### Exact paper depth and journal projection

The shared aggressive simulator now preserves exact base quantities in the
displayed depth, order remainder and fill result. Quote calculations use the
established 28-digit rounding. Unfilled FOK orders skip the fee callback.
A six-digit caller context previously admitted a book with insufficient depth
and rounded a passive fill. Regressions exercise both cases. The paper adapter
validates the book's venue, market and asset before creating any journal intent,
then passes the validated pair into the shared simulator. It records the first
execution's exact fill quantity, average price and fee directly. A mismatched
book leaves zero intents and the low-precision execution returns the same
metrics as its journal event.

### Windows shell path quoting

The shell now applies Windows' even- and odd-backslash rules when it checks
quoted paths. One regression runs without Windows by observing the native
argument parser call and cleanup. A separate Windows test passes a profile
path containing spaces and a trailing separator directly to the native parser.
[Windows command parsing reference](research.md#windows-command-line-quote-boundaries)

### Candidate verification

The Linux full suite passed 11,881 tests, skipped 92 and reported
zero errors. The eight failures match the retained original-input identities.
Raw JUnit SHA-256
`be583789dcb11ab912c24b710793e94732cc58789952a45c0e344cff89f84e13`.
The focused Linux suite passed 432 tests. Nine additional cases ran
separately on the same runtime source before joining the repository suite.
Together they cover all 127 changed executable lines.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

Locked Python 3.11 passed 248 focused checks across the source
and supplemental runs. The exact installed Python 3.14 wheel passed
210 checks. The scope includes synthetic Binance receipts, paper depth
and settlement and terminal quoting. The native Windows quote test remains
in the Windows CI suite. All 112 generated routes keep their previous
contract. Fourteen selected functions have consistent argument order, return
and exception sections. All 2,213 tracked Python files compiled under locked
Python 3.11 and the 610-module static app import graph had no missing local
imports or cycles.

| Python artifact | Tested SHA-256 |
| --- | --- |
| Offline wheel | `8f1fd207ba7039387d4ef792b9db18946986fd0c212aa6702826a2320c351e79` |
| Offline source archive | `8d6cdf354f6b20e4a6a23af46dcf04e998a941639c9b9501cd0df920b4b8a7ea` |

| Reviewed source | Boundary exercised | Git blob |
| --- | --- | --- |
| `binance_close_application.py` | Paired commit, authoritative receipt and post-commit feedback | `3973c5decf39320961ce831a27476a3989b20470` |
| `paper_execution.py` | Exact depth, bounded journal, owned settlement and replay | `c4a8b1e800775c4f7f5fd29faa6c2984c10a9109` |
| `shell.py` | Native quoting validation and parser cleanup | `26f4c47edc9e880b38c533dbe5a0df26e3a49575` |

## Read Polymarket paper status from one snapshot

The paper broker now verifies the journal, recorder evidence and order
context in one DuckDB transaction. The position list uses that same
reconciliation for every lot and reads its entry and context details from
the same snapshot. The operator command returns the report and positions
together. A borrowed transaction remains under its caller's control.
[DuckDB snapshot reference](research.md#duckdb-batched-paper-journal-reads)
· [Transaction isolation](https://duckdb.org/docs/current/sql/statements/transactions)
· [Python transaction API](https://duckdb.org/docs/current/clients/python/dbapi)

A second connection committed an intent after the paper inventory read.
The first report retained its original view. The next report showed the
new pending intent and its missing context. A second fixture settled an
open lot while the CLI was building status. The current response listed
the open lot coherently, and the next showed its settlement. The position
view ran one inventory reconciliation for all its rows. The tests also
verified that an unresolved report omits conflicting positions, settled
inventory is unavailable to the individual position reader, and a failed
read returns transaction ownership to the original caller or connection.

The Python 3.13 replay and execution scope passed 53 offline tests and
covered all 35 changed executable application lines. Six focused cases
passed on each of locked Python 3.11 and the offline-installed Python 3.14
wheel. The generated native command registry was byte-identical. The
application payload matched between the source distribution and wheel.

| Reviewed item | Identity |
| --- | --- |
| Paper broker Git blob | `dd795d5c07c0dfb7b91c38ec7fefb9a0c86112b6` |
| CLI Git blob | `a9f885a3e43682662a7b30a38bd6ebd50ede33fe` |
| Wheel SHA-256 | `aca40d797e45e857c04f89d62bdce912e4f391bd8f2976d64aeeeef9640ebd11` |
| Source distribution SHA-256 | `e1a57e21bc5f10a3b931037d61f7eaec5dc343717cf0a4c86041b0d214af346d` |

## Commit Polymarket paper orders with their context

One journal transaction now publishes the Polymarket paper intent,
submission, execution result and recorder context. A fault before commit
leaves the original inventory available to independent readers and the
same intent can be submitted again. The journal retains per-operation
transactions for standalone callers. A conflict at commit preserves the
original DuckDB error and the connection remains usable for the next write.

A second connection observed the same empty inventory before and after
context insertion while the order was staged. A synthetic exception rolled
back all four writes. An installed Python 3.14 process then exited directly
after inserting context. A successor found zero intent, event and context
rows. Retrying the same intent produced one intent, three lifecycle events,
one context and the expected five-unit position. An independent uniqueness
conflict left the winning intent and its event chain intact.
[DuckDB transaction management](https://duckdb.org/docs/current/sql/statements/transactions)

The Python 3.13 paper and shared-journal scope passed 129 tests, covering all
22 changed executable application lines. The installed Python 3.14 scope
passed 10 tests. The source distribution and wheel matched across 612
application modules, and both changed modules matched the installed bytes.

| Reviewed item | Identity |
| --- | --- |
| Paper journal Git blob | `759f83bb4991f6797bbad72d683daa1d4528e9db` |
| Paper broker Git blob | `fd0a1e067023515e160c39f3f09e35475ea178a3` |
| Wheel SHA-256 | `fe43c8a5062813914629a1d12a3ce0b807169b6085ac8e06a17dfc0e2e53a41f` |
| Source distribution SHA-256 | `2c2c095a6ec82ab5887f5adf86ad6f9cdc359dca12a1ea586e913446c8b10628` |

## Reject competing Polymarket paper writes

Open, close and settlement operations read one database-wide paper revision
before checking replay chronology or lot ownership. The journal transaction
advances that revision before publishing the operation. A second writer
competing for the same row receives a transaction conflict. A write prepared
against an earlier committed revision is rejected before it changes the
journal. Existing replay runs and their original position receipts retain
their identity.
[DuckDB write conflicts](https://duckdb.org/docs/current/connect/concurrency)

Two connections tried to open from one retained book, both while the first
write was in flight and after the second operation had already completed
its preparation. The tests retained one opening in each case and rejected
a fresh attempt to reuse the book. A close and an official settlement
competed for the same five-unit lot in both orders. Each case consumed the
lot once and retained a reconciled journal. A missing revision blocked a
write while leaving the reconciliation view available.

The installed replacement reopened a paper position from the previous
wheel. Its report and position matched exactly before any write. The
replacement rejected the consumed opening book, then closed all five
units from the later book and advanced the new revision once.
The Python 3.13 paper and shared-journal scope passed 134 tests, covering
all 18 changed executable application lines. Nine focused tests passed
on the installed Python 3.14 wheel. The source distribution and wheel
matched across all 612 Python application modules.

| Reviewed item | Identity |
| --- | --- |
| Paper broker Git blob | `48e16e1025c5b9f6cc913cb17ed2c8dcce4d0991` |
| Wheel SHA-256 | `04eae20a1b402ebfdaf5b4041a90d16b98b89e42856e4481c778f31ac903125a` |
| Source distribution SHA-256 | `f536e06dbfd9452c53fec59b98abadc7e3ed135e73611ad78bc1131769e5787a` |

## Return the committed Polymarket paper opening

The opening result now uses the position assembled inside the transaction
that records the fill and its replay context. A second connection settled
all five units between commit and the first caller's return. The caller
received its original opening and fill, and the subsequent status showed
the settlement and zero open inventory. A failure while assembling the
opening result rolled back the order and context, and the same intent
could then be submitted again.

The Python 3.13 paper scope passed 135 tests, covering all five changed
executable lines. Nine focused tests passed on the installed Python 3.14
wheel. The candidate matched the previous wheel in 611 Python modules.
The changed broker matched the staged source and installed file.

| Reviewed item | Identity |
| --- | --- |
| Paper broker Git blob | `f9839f029feed1bd428411503c9c5575a7bc0121` |
| Wheel SHA-256 | `1c90ed2d26ffc77cb14aa8a001d224242256259bf67aaee1c453f16dbe79cee8` |

## Hold paper opening authority through publication

Manual CLI openings and model paper plans use the operator marker observed
before preparing the simulated order. The broker stages the journal writes
before acquiring the shared marker lock. It verifies the original marker
and holds that lock through commit. A changed marker rolls back the intent,
events and replay context. Resume writes a new paper revision. Existing
mode-less running markers remain eligible when their complete contents
match the original observation.

A Stop published after context insertion left the journal flat and the
marker stopped. Pause and Pause followed by Resume each rejected the
prepared CLI opening. The paper plan returned its operator Pause or Stop
state without publishing an opening. A separate process acquired the marker
lock during context staging, was excluded during commit, and acquired it
again after the opening returned.

The Python 3.13 paper scope passed 141 tests and the shared marker and
recovery scope passed another 18. Seven focused tests passed on each of
Python 3.11 with locked dependencies and Python 3.14 with the candidate
source. The combined Python 3.13 run covered 29 of 30 changed executable
lines. The uncovered branch raises an admission failure when the marker
changes and remains in a running state during a model plan.

## Scope the Polymarket paper marker to paper execution

The paper coordinator uses an execution-scoped control marker, including
when an operator supplies a custom path. The shared interlock verifies
the stored mode before a write and preserves a marker owned by another
execution mode. A successful action can enroll a legacy mode-less marker
as paper. Scoped Stop preserves unreadable originals until the operator
can verify the selected file.

Pause, Resume and Stop each preserved an existing marker for another mode
byte-for-byte. Replacement during Resume review and during Stop reduction
also preserved the competing writer's marker. The combined Python 3.13
scope passed 146 paper tests and 19 shared control tests, covering all
20 changed executable application lines. Ten focused source tests passed
on each of Python 3.11 with locked dependencies and Python 3.14.

## Preserve newer Polymarket paper control revisions

Pause and Resume compare the full marker observed before their review
with the marker under the write interlock. Stop begins by publishing
its own marker and retains that exact value. The completion write
applies only while that same Stop remains current.

One operator completed Stop during another operator's Resume review.
The older Resume preserved the completed Stop. A newer Stop arriving
during reduction retained its own pending marker after the older
operation finished. The model runner also preserves a completed Stop
published during plan preparation and reports changed authority when
an operator pauses and resumes during order preparation. If another
request wins during model cleanup, the old cleanup reports the conflict
without issuing a second Stop.

The Python 3.13 scope passed 151 paper tests and 19 shared control tests,
covering all 30 changed executable application lines. Seventeen focused
tests passed on each of locked Python 3.11 and the offline-installed
Python 3.14 wheel. The source distribution and wheel contained identical
bytes for 612 application modules. The installed control, CLI, paper
broker and paper plan modules matched their staged source.

| Reviewed distribution | SHA-256 |
| --- | --- |
| Wheel | `1de683b2c2e688aab1d837bbab78369c87e4ee28158db5166b17438bfbdf8a9f` |
| Source distribution | `fac9fb57f3b762e256bfc59f7df50a75d41ec702a500851753f3bf20605f4c11` |

## Preserve competing legacy autonomous control

The legacy operator command compares the observed local marker before
recording Pause or Resume. Its two idle Stop completion paths compare
the marker written by that Stop. Each new marker has a unique revision,
including when the original profile leaves execution mode unset. The
command continues to report any durable Binance action separately from
its local result.

Concurrent tests completed a Stop during Pause and Resume review and
replaced an idle Stop in profiles with and without a paper journal.
The competing Stop used the same note and wall-clock time. Both paths
preserved its revision and returned an incomplete result. Fault tests
also distinguished an unavailable durable Stop from an unavailable
local completion write.

The Python 3.13 scope passed 257 tests, followed by two focused
storage-failure cases. All 20 changed executable application lines
were covered. Twenty-four control tests passed on each of locked
Python 3.11 and the offline-installed Python 3.14 wheel. The source
distribution and wheel matched across 612 application modules.

| Reviewed distribution | SHA-256 |
| --- | --- |
| Wheel | `9689f82159fd2184a417c8e2f8335263ad01a7ac8c902411ffc2593192c7ad68` |
| Source distribution | `8495533ca6781a6a0a014d0c2a7e502f4d110d8b5f38e51d7375b79c6a15152b` |

## Preserve Stop during autonomous worker startup

The autonomous entry point passes its original marker to the CLI and
worker. Each startup boundary checks the retained observation. The
worker compares it again under the write interlock when it publishes
`RUNNING`. Programmatic starts capture their own observation when no
earlier caller supplies one.

Completed Stops between dispatch and CLI preparation, during model
preparation, and during paper reconciliation all preserved the newer
marker. The reconciliation fixture also verified that the rejected
worker closed its journal and left no heartbeat. The operator tests
exercise the current marker publisher to retain fault coverage for
local write failures and separate durable controller outcomes.

The Python 3.13 autonomous, CLI and paper scope passed 298 tests and
covered all 14 changed executable application lines. Eleven focused
tests passed on locked Python 3.11 and 17 on the offline-installed
Python 3.14 wheel. The source distribution and wheel matched across
612 modules, and all four changed application modules matched their
staged and installed bytes.

| Reviewed distribution | SHA-256 |
| --- | --- |
| Wheel | `05ffd5f0b17001977b473508bea5afd73fec362ce13a8d4210a9f5c5db26b2e4` |
| Source distribution | `fadb8f394aa6205fdfaba119269f8377ba367409af005999f4c951a31b9fbbc9` |

## Preserve operator control during worker shutdown

A worker publishes its terminal state against the marker it observed
at the start of its last iteration. A newer Stop or Resume stays in
place while the worker closes its local resources. The worker leaves
an absent marker absent and preserves unreadable marker bytes. The
CLI reports changed or unavailable control with exit status 2.

During paper shutdown, synthetic operators replaced the marker with
a Stop or Resume, removed the file, or left it unreadable. Another test
removed it while the worker was processing a tick. These exits preserved
the resulting marker bytes or absence. Existing terminal reconciliation
still leaves unresolved exposure in the worker's termination report.

The Python 3.13 autonomous, CLI and paper scope passed 304 tests,
covering all 19 changed executable application lines. Ten focused
tests passed on each of locked Python 3.11 and the offline-installed
Python 3.14 wheel. The source distribution and wheel matched across
612 application modules, including the two changed modules verified
on the installed candidate.

| Reviewed distribution | SHA-256 |
| --- | --- |
| Wheel | `9178fa6089fd5a74fb12a91e8f0ff5223bf9e1765fcdca160c615dc437da59de` |
| Source distribution | `b264057a5b65e91b23ba6c3233ca2a6d4224305670280ebf31b43c1fd0bff6ed` |

## Inspect a retained Polymarket paper opening

Status can load an opening by the original position ID or the exact
journal intent ID from its recorder run. The result includes the
immutable simulator execution event and retained fill totals, the current
order state, remaining inventory and any settlement. The original event
ID and source digest must agree with the simulator stage and replay
context. This view reads existing evidence in the same database snapshot
as reconciliation and open positions.

Fixtures dropped the response after commit and inspected the original
result both before and after official settlement. Both lookup forms
returned the same result and preserved the committed journal revision.
Another fixture reconciled an original UNKNOWN execution to CANCELLED.
The receipt preserved the original UNKNOWN event and reported the current
CANCELLED event separately. A concurrent settlement appeared only in the
following status snapshot. A wrong replay run, closing intent, unresolved
integrity error or conflicting execution source blocked receipt admission.
[DuckDB transaction isolation](https://duckdb.org/docs/current/sql/statements/transactions)

The Python 3.13 paper and shared journal scope passed 156 tests and covered
all 63 changed executable application lines. Eight focused tests passed
on each of locked Python 3.11 and the offline-installed Python 3.14 wheel.
Both distributions matched across 612 application modules. The four
changed modules matched the staged and installed bytes. The generated
native command contract kept its original bytes.

| Reviewed distribution | SHA-256 |
| --- | --- |
| Wheel | `69ee4be3b3d4890263c940d81fc2c564c761118526070946919979c9bf01e0c8` |
| Source distribution | `36d3d03d6d1b5928b97ae0f9ad3b70ce1f679e444b962df96ec7089b4d0ddf0d` |

## Inspect the latest Polymarket paper close attempt

The opening receipt now includes the number of retained close attempts
and the latest attempt's order, replay context, execution event and
current lifecycle state. The lookup uses the same attempt ordinal that
the broker assigns when creating a close. The selected order must belong
to the opening, and its execution must agree with the retained replay.

A close committed before its response was dropped. Status using the
opening ID recovered the original close event and a zero remaining
balance with the same journal revision. Two unfilled attempts retained
their original chronology and selected the second attempt. An official
settlement after a partial close retained both results. Missing attempt
identity and mismatched ownership each blocked the lookup.

The Python 3.13 scope passed 158 paper and journal tests plus the
separate ordinal-selection regression. All 34 changed executable
application lines were covered. Seven focused tests passed on each of
locked Python 3.11 and the offline-installed Python 3.14 wheel. The
source distribution and wheel matched across 612 application modules,
and the two changed modules matched the installed candidate.

| Reviewed distribution | SHA-256 |
| --- | --- |
| Wheel | `9e6ece3babad2c85c9faad8641e9ac8e2d27e4b9e52aeaa8216594ca60d21945` |
| Source distribution | `3376add25244ce553b20bdc660630232951f9c243fe2ba00337c344b8ea11d68` |

## FIFO paper cash and Polymarket settlement retry

The journal loads related closing intents in stable order and streams their
event chains in batches within the original read transaction. FIFO preserves
the exact rational costs, cumulative fees and source heads. A 128-close
synthetic report kept SHA-256
`2045a2bfd859772bf0b1bf15388ceb03639dd92ddfe83027288ef8289dc75eea`
and used 11 DuckDB calls in place of 396. A second real connection committed
a close between the report's reconciliation and event read. The current
report retained its initial view, and the next report included the close.

The Polymarket paper broker accepts the original official resolution again
after settlement. It uses the retained quantity and verifies source identity
through the same journal application. The broker's quote-cash calculation
also preserves the same result under a low caller Decimal precision. The
reopened broker rejected modified resolution evidence. Decision and
execution tick checks use exact bounded input values. The position, close
and settlement reports share the simulator's quote rounding and retain
verified fees even under a two-digit caller precision.
[Decimal context reference](research.md#signed-recovery-inspection-and-exact-arithmetic)

A synthetic process exited immediately after committing the journal receipt
and before the broker returned it. A fresh process invoked the normal
`polymarket-paper` CLI twice and returned the original settlement on both
attempts. The journal contained one receipt, zero remaining quantity and
receipt SHA-256
`149e8553dedbcbcaf61417e01491d0a78a500dc659dde17feccc1be0ed7ed316`.
[Paper replay procedure](../../../POLYMARKET_LIVE_EXECUTION.md#resolve-retained-paper-inventory) · [DuckDB snapshot and cursor references](research.md#duckdb-batched-paper-journal-reads)

### Candidate verification

The full Linux run passed 11,892 tests, skipped 92 and reported
zero errors. Its eight failures match the protected original-input identities.
Raw JUnit SHA-256
`1e4adca76f135ac2140c4f37a952391241abfa362942cdbcd1b2b2b159968ec2`.
The 271 affected-domain tests and the empty-history probe cover all 54
changed executable lines. Locked Python 3.11 passed 104 checks, and the
exact installed Python 3.14 wheel passed 66 checks. The installed package
also returned the original Polymarket settlement twice after the writer
exited immediately after committing it. The installed
`compute --backend cpu` route selected the deterministic CPU reference.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

The selected API check verified 19 function signatures against their
documented inputs, outputs and errors. Ten maintained guides resolved
116 local anchor links and parsed 29 installed command examples.
All 112 generated native routes kept the preceding contract. Locked Python
3.11 compiled 2,213 Python files. All 2,393 direct local import edges
resolved across 610 runtime modules, with no cycles in those edges.

| Python artifact | Tested SHA-256 |
| --- | --- |
| Offline wheel | `d3b724e3070fd38c5fcfe67a131de528c68909a1c062bf4431b3721b2d02a5c8` |
| Offline source archive | `b48b7bdb6e2ba19347c4a1b6022807364efa217382822191fc39e11b17986c8a` |

| Reviewed source | Boundary exercised | Git blob |
| --- | --- | --- |
| `paper_execution.py` | Immutable retained orders and shared quote rounding | `f78cead83b5a750fd4366b3c70728c2303e55f42` |
| `paper_inventory_cash.py` | Bounded lifecycle reads, FIFO and snapshot consistency | `116ed95a9a7a616cc9b69a6954ba62189941a61c` |
| `polymarket_paper.py` | Exact price ticks, fees and official settlement idempotence | `a724a87f67c2d1d5c17d519ba3681708242f7661` |

## Learning feedback and a later prepared replacement

A synthetic interruption left a later position replacement prepared while
the earlier close was already committed. The learning-feedback path reserved
the journal and reported the pending replacement. The journal, both position
projections and the cached feedback retained their exact bytes. A later
ordinary recovery published the prepared pair and a feedback refresh
summarized both closes.

The public recovery and paper contracts now use the same input, return and
exception descriptions. The scope covers closing-order pagination, retained
evidence inspection and application, paper order normalization, book inputs,
journal integrity, cash totals and the feedback writer. A structural check
verified the existing argument order and compared the executable source
independently of the updated docstrings.
[Operator receipt and feedback](../../../RUNTIME_CONTROL_STORAGE.md#retained-closing-application) · [Contribution format](../../../../CONTRIBUTING.md#function-contract-example) · [SQLite transaction reference](research.md#consistent-status-reads-during-a-writer-commit)

### Candidate verification

The complete Linux collection ran in five sequential groups with retained
per-group checksums. It passed 11,894 tests, skipped 92 and reported
zero errors. Its eight failures match the protected original-input identities.
Combined JUnit SHA-256
`1bf8c4ea9617de7bb8e6232e86d8c8049aeba89b53d25a6e792e6bcef1cac6b6`.
[Missing original inputs](../historical-input-restoration/missing-original-inputs.md)

The position and recovery scope passed 200 tests on the project interpreter
and 200 on locked Python 3.11. The exact installed Python 3.14 wheel passed
203. Each scope skipped one case. The affected tests covered the changed
writer reservation. Structural verification checked 26 function contracts
against the existing signatures and confirmed the reservation as the sole
executable change in the reviewed source. Locked Python 3.11 compiled
all 2,213 tracked Python files. The offline package lock check resolved
151 entries.

| Python artifact | Tested SHA-256 |
| --- | --- |
| Offline wheel | `a82d55cbbf44701c1ae0dce0f1d8ece860c588a3af4dd494ee6ceebde133cece` |
| Offline source archive | `63afa7f4e3d60dbe76b8ecc22cfb186eed94655a51ed8511cf5c206c80dd937b` |

| Reviewed source | Boundary exercised | Git blob |
| --- | --- | --- |
| `positions.py` | Derived feedback writer reservation | `49613c904d5a7fd305fc8e51b1e22a021e19bd71` |
| `position_transactions.py` | Paired projection read, enrollment and publication contracts | `123e6073686f4537ed55b877e218215f972b2fd9` |
| `binance_close_application.py` | Retained inspection and close application contracts | `ada3377480a0ae067175663a5e4c739aed404c1f` |
| `paper_execution.py` | Paper order, book and journal contracts | `9d570a49c7b6a830d579d78c9ae6a9245a55af1c` |
| `paper_inventory_cash.py` | Recorded and realized FIFO cash totals | `32197bac69f60e0f8fbb29311d6cb7712bd89e97` |

## Opening and closing operator results after interruption

The recovery commands previously reused the intent state from before an
application even when a write may have committed. Closing recovery could
also report that its application receipt was absent. If an attempted
application returns an unknown outcome, both commands now return null
for the post-attempt intent state and receipt fields. A follow-up inspection
can identify a committed receipt while the paired position files still await
publication. Text output directs the operator to the same client order ID.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The opening collector now uses the selected client order ID to verify the
retained receipt after collection. An offline interleaving previously
returned exit 2 after another local action applied the exact collected
opening. The corrected command reports the retained receipt, the observed
committed application and both read outcomes. Those reads remain bound to
the original order. Collection reports application as `not_requested`.

The affected recovery and position-transaction suite passed 560 tests on
locked Python 3.11, Python 3.13 and the exact installed Python 3.14 wheel, with two
Windows-only process-counter skips per run. All seven changed executable
lines were covered. The native command contract regenerated byte for byte.
The artifacts verified against the staged application sources and
distribution metadata. The installed checks used synthetic responses.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_open_recovery_cli.py` | `f6833ca040123073d47e966d7ec97483010eeca7` |
| `binance_close_application_cli.py` | `b860bda66fed9a3cfbef6abdba6e8da2a4a202b9` |
| `binance_recovery_cli_support.py` | `4254ac35bc9d82477cdb04a9ed1fb2235ced4785` |
| Offline wheel | `0838237eadd59991d3db7db572e5b9d67eabb0cb5c574514ed221897b1ee48c3` |
| Offline source archive | `34ce303f65067b5a6085b4c2a35f3230da7a238cc7f33c3d3508c1c2133e5b79` |

## Cached collections after receipt loss

Opening and closing collectors now preserve the local-only decision made
when the initial operator inspection finds a retained receipt. If the
receipt disappears before the guarded check, the retained reader reports
the missing evidence and asks for another inspection. The credential
loader and owned reader remain unused. A failure publishes null for the
post-collection receipt, digest and terminal observation. The original
observation remains available in `retained_evidence_at_inspection`.

Synthetic tests removed the retained opening receipt between operator
inspection and guarded collection. They also removed a closing receipt
at that boundary and again during a separate already-cached read. Both
operator commands kept Stop and the original pending intent. Existing
fresh reads and verified cache reuse still pass.
[Operator collection procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The recovery suite passed 562 tests on locked Python 3.11, Python 3.13 and
the exact installed Python 3.14 wheel. Each run skipped two Windows-only
process-counter tests. All 11 changed executable lines were covered. The
offline distributions matched their frozen application sources and metadata.
The installed console script and module returned identical recovery help.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_open_recovery_cli.py` | `a4a5c73270c4ca740cefbf1cdecd761c29aa8566` |
| `binance_close_application_cli.py` | `7a7be41f234c8c9b441f5e3666f4e9b35ff18af7` |
| `binance_recovery_cli_support.py` | `cbeab675fcf66c956102a80da0539b88092f291b` |
| `binance_recovery_reads.py` | `0cb80c548eb9ab8c2e5c678aba3ec762dde37a61` |
| Offline wheel | `5c27b38f37dd8e291ffe22ebea8730fc21f269d3484b3f20ea5346bf466790a0` |
| Offline source archive | `47e6fde4fd10b2c1d7aafe64a255b3dc61dfa2c77b7e014184070976032780ba` |

## Collection receipt readback

The opening and closing commands now compare the terminal evidence returned
by the collector with the result of the final read on the original request.
Each inspection observes one committed SQLite snapshot. A different valid
receipt for the same request triggers an unknown outcome.
If an opening receipt arrived after the first inspection and disappears
after local reuse, the result also reports unknown retention with no account
read. The output preserves the initial retained flag and any observed order
or trade-read states so a subsequent inspection can establish what survived.
[Operator collection procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command) · [SQLite transaction snapshots](https://www.sqlite.org/lang_transaction.html)

Synthetic interleavings replaced a newly collected closing receipt and
removed or replaced an opening receipt that appeared after inspection.
They preserved the original pending intent and Stop. The opening paths
used no credentials or reader. The closing path observed its original
order response and trade page.

All three cases failed on the parent revision. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 484 tests and
skipped two Windows process-counter checks. The test scope covered all
three changed executable lines in the coverage gate. Wheel and source
distribution contents matched across all 613 application modules.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_open_recovery_cli.py` | `1d6716d3c7440851b698247163d42d790d216b18` |
| `binance_close_application_cli.py` | `21a42d38f2964062bf4bfb160d22eebb3a921e40` |
| Offline wheel | `9861e4f64f4c3b95f358f8e50e329af4375c7e0067230c7f9e5604c1bf2e802b` |
| Offline source archive | `6396a2563f200ee32207e54e0ffdcc9f83c9477980975f0e870acea76c11863e` |

The opening collector also records when its local retained lookup starts.
If the lookup is interrupted before reuse completes, the command can
report unknown retention while its order and trade read states remain
`not_started`. A synthetic case inserted the receipt after initial
inspection and removed it during the guarded lookup.

The affected scope passed 485 tests with two Windows process-counter skips
on each of the same three Python environments. All three executable lines
in the changed-line gate were covered. Wheel and source distribution matched
across 613 application modules.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_open_recovery_cli.py` | `edbcdaf9a9520999583810588d11acbd1ca4b332` |
| `binance_recovery_reads.py` | `9ea1bad6d144f2089d94ec690d773a94d4f69a2d` |
| Offline wheel | `b6a9afc2968d8ddc992b2b58ac295f83b5dd0223d32a7873c9b0bca28a84d7a0` |
| Offline source archive | `e02b82cac5994a8871da8e3ae9d09b629c948a99db39bab30d6e9fc9c2d5115e` |

Opening and closing now use the same progress predicate for failed
collections. A fresh request that fails before any cached lookup or venue
read keeps `collection_outcome=not_started` and its original inspection
fields. A collector that reports completion enters an unknown state until
the new local inspection corroborates the exact evidence. Cached evidence
seen at the first inspection still requires verification through the
guarded collection path.

The regression cases covered stale request or enrollment binding, invalid
private configuration, and an opening collector that completed without
verified evidence. None needed a real account read.

Five assertions reproduced the previous interface behavior. Source Python
3.13, locked Python 3.11 and installed Python 3.14 each passed 486 tests
with two Windows process-counter skips. All ten changed executable lines
were covered. Wheel and source distribution matched across 613 application
modules.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_open_recovery_cli.py` | `8afca98d0a3220b7d921ba6935a69fe7ae96ee4a` |
| `binance_close_application_cli.py` | `22bd38343ace7fa4ce578ef5c5f262b027269a15` |
| `binance_recovery_reads.py` | `039d70901cc644799e45fe24aba5159d5f828c51` |
| Offline wheel | `4016bfef6648048d770767bb2ee46171f67788ecd65611e4e51e5085c47fc4a0` |
| Offline source archive | `2e6879e9313cd37fc6912af6c787d7bfdc974d2edf52a7b2b6e68cb3e71b4c78` |

## Indexed continuation for pending closes

Continuation now uses a direct range on the existing binary client-ID
index. The previous optional-cursor expression scanned from the start
of the index, and the command counted unresolved rows before selecting
the page. The listing now checks the journal schema separately from the
count used in status and admission. A journal without a close table
returns an empty page. Unknown schemas and damaged page rows remain
unavailable. The first page starts at the beginning of the index.
[SQLite query planner](https://sqlite.org/optoverview.html#where_clause_analysis) · [Operator listing](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

A synthetic journal with 50,000 recorded closes and 100 pending closes
returned the same 36 IDs on the continuation page. The previous path
executed at least 401,100 SQLite virtual-machine instructions. The new
path used fewer than 400 on SQLite 3.46.1 and 3.53.1. The progress handler
sampled every 100 instructions. The plan reported an index range search.

The recovery suite passed 565 tests on Python 3.13 and skipped two
Windows-only process-counter cases. The focused closing suite passed
205 tests on locked Python 3.11 and 205 on the installed Python 3.14
wheel, with one Windows-only skip each. All 12 changed executable lines
were covered. The distributions matched the staged code and source metadata.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_close_application.py` | `6836b2503ae9478b01cbb9b52a02cd4ac87c6542` |
| `binance_close_intents.py` | `920478117ad8b262b9d6fbc4dae2ca7b15b3856e` |
| Offline wheel | `33d219bb7628ac84ce1cf55ac4473c16ba54de6d1f161e764b21a0a138638d16` |
| Offline source archive | `3f5b6fa3d93210f4449623ab5d7baf11e2e14defd9718efe20e6f7007b28fe80` |

## Exact close lookup from one journal snapshot

Close collection, inspection and application now share the selected-intent
reader. The reader validates the enrolled scope, journal schema, exact
client ID and canonical request. Inspection reads the selected intent and
terminal receipt once inside the same SQLite snapshot. The application path
still rechecks its verified source under the Stop writer guard.

With 50,000 earlier recorded closes, SQLite 3.53.1 previously executed at
least 300,000 virtual-machine instructions for an exact inspection. It now
executes fewer than 100. The selected request and retained evidence digests
matched, and the original journal bytes stayed identical on both revisions.
The regression test also checks that the digest readers skip the history count.

The recovery suite passed 567 tests on Python 3.13. The affected closing
scope passed 290 tests on locked Python 3.11 and 290 on the installed Python
3.14 wheel. Each run skipped two Windows process-counter cases. All 28
changed executable lines were covered. The offline distributions matched
the staged application source and project metadata.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_close_application.py` | `6f20677e8f12880b35cafbc532a1ee483c043c8f` |
| `binance_close_recovery.py` | `505faee40542d6880b59c07b5e99fa7c3479ad20` |
| Offline wheel | `d264658ef0941a88c85e54639729bbe843a37640d6ab7796c2c1df90a0d196d7` |
| Offline source archive | `680c2a68099e4968ec75d3ac5a2d4092bf455ccd365c228a58a6e9bb2511c442` |

## Coordinate shadow review audit writers

The autonomous CLI keeps each shadow audit in its selected profile.
Reviewers using the same journal share an exclusive nonblocking lock
from case admission through the completed audit append. The worker
verifies changes in order before submitting a case and requires the
previously verified tip to remain in the journal.
[Python file-locking source review](research.md#cross-process-ordering-for-local-stop)

1. Start two reviewers against an empty journal. Let the first finish a
   case while the second retains its initial state. Submit the same
   case to the second reviewer and check that its provider gets no call.
   Submit a fresh case and verify both records form one valid chain.
2. Hold the journal interlock in a separate process. Check the reviewer
   reports a busy journal without dispatching the case. Exercise a
   fresh case once the process releases the lock.
3. Remove a previously verified tip from a synthetic journal. Confirm
   the next case fails before provider dispatch and the changed file
   remains available for diagnosis.
4. Start the CLI with its default and explicit profile selections. Check
   that the shadow audit and position store use the same directory.

The stale and contended parent fixtures recorded two provider calls for
one case and wrote two records with the same zero predecessor. The
separate-process prototype dispatched zero cases while another process
held the interlock. One fresh case dispatched after release and its
single-record journal passed verification.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 272 tests. All 68 measured changed lines were covered. Wheel and
source distribution matched 615 application modules.

| Verified source or artifact | Git blob or SHA-256 |
| --- | --- |
| Independent-process proof SHA-256 | `73d74e67e29cb4122e5d36b805d2d45f845d82a864c2e675030d634000cf7890` |
| Shadow audit and reviewer blob | `2c1632019607b751328b6ec89c439f4ed231eb23` |
| Autonomous CLI blob | `015d1db0ccbc254f8122a5a915a0a8ada7b8e84a` |
| Offline wheel | `c6f18b950244017e232bcbbc7e592928863a4b1fd54d2a8e7a01a6bc8513e5f1` |
| Offline source archive | `bb571221a58dee39079f781cf4d55959ad77805339ac62f61342f10b20c02f67` |

## Run market health without numerical handlers

The installed `data-health` command loads a small SQLite reporting module
through the existing command registry. The original CLI interface uses
the same handler. Both render the same health verdict, archive counts,
timestamp format and exit status.

1. Block the general CLI and numerical libraries in a fresh process.
   Run `data-health --json` on a synthetic SQLite series and verify
   the returned coverage, linked archive rows and UTC time.
2. Verify text output for one healthy and one blocked symbol. Check the
   retained reasons and the warning for a superseded archive error.
3. Keep subsecond UTC precision for valid clocks. Verify that a clock
   outside the supported formatting range produces an empty UTC field.

The installed command failed the isolated-import test on the parent.
In seven paired cold-process measurements against the same local
database, the prototype returned identical JSON bytes. Median elapsed
time moved from 2,036.65 ms to 295.82 ms. Median peak memory moved from
212,880 KiB to 35,092 KiB, and the number of imported modules fell from
1,772 to 453.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 277 tests. All 60 measured changed lines were covered. Wheel and
source distribution matched 616 application modules.

| Verified source or artifact | Git blob or SHA-256 |
| --- | --- |
| Cold-process measurement SHA-256 | `764015688b863fa056635234c4454e0621c103f92dbce1f8138b16747479105d` |
| Identical JSON SHA-256 | `25bec28e0339dc768738d60bdeaf991246bb0e24547efc7b3c41b7fb58e2b683` |
| Market health handler blob | `52e98503a7b3f9d4fd2ec5d9e5a4c2e67bae0719` |
| Installed entrypoint blob | `cf8a1905a8b66a4445095c1750cc69faa304fd6c` |
| Offline wheel | `d1c15a19abeef7c7809486495e56349d3b68708883e7b8a0054c2f34b606550f` |
| Offline source archive | `872bcc75b4a7252e9adaeee9083ef28acb200be7cd9248b75094238d7f77818c` |

## Validate API budget cache policy

The CLI and live startup share exact cache-age calculation. A fractional
or future timestamp cannot qualify a cached observation as fresh.
`--cached-only` inspects the retained sample, and `--refresh` requires
a successful query for fresh public counters.

1. Use fractional, future and out-of-range cache clocks. Check that they
   require a fresh sample. Verify that an exact one-millisecond age
   survives at timestamps beyond binary float integer precision.
2. Read a missing cache path and verify it stays absent. Pass both
   cache-policy options and verify the parser and direct callable reject
   the conflict before opening a client.
3. Interrupt a synthetic refresh. Automatic refresh reports the cached
   sample with a warning. A requested refresh returns a failure and
   preserves the original sample.

The five baseline cases reproduced incorrect freshness, unwanted cache
creation and acceptance of conflicting options. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 218 tests. Diff
coverage covered all 20 measured changed lines. Wheel and source
distribution matched 616 application modules.

| Verified source or artifact | Git blob or SHA-256 |
| --- | --- |
| API budget command blob | `5e81e1efec0e48bfd5956da728f817da287c80b8` |
| CLI parser blob | `8ab9c15922c3db55fa1acf2d542855cde4dcb97b` |
| Offline wheel | `7d7f16c0a8419b4c7ea01abd4e7d590fe9fc20d3f27402d620321c5af02da20c` |
| Offline source archive | `3aae6302cb33e7a17e22f04954253b20c34148e20a76a7548b4c7e36931c7528` |

## Require an existing market database for health

The health handler opens the selected market database in SQLite's
existing-file mode. Existing schemas can receive the store's normal
compatibility migrations. The handler leaves a missing database and
its proposed parent absent. It reports an unavailable or unreadable
database with a blocked verdict and no series observations.
[SQLite URI modes](https://sqlite.org/uri.html)

1. Select an absent path and confirm status two, the
   `database_unavailable` reason, and an absent database and parent.
2. Select a damaged database. Confirm `database_read_failed` in JSON
   and compare the file bytes before and after the command.
3. Attempt to open an absent database through the store's existing-file
   option. Create that path through the regular writer and verify the
   same store can open it. Exercise spaces and a percent sign in the path.

The baseline created a missing database or raised a traceback for
damaged SQLite bytes. Source Python 3.13, locked Python 3.11 and
installed Python 3.14 each passed 295 tests with the correction. Diff
coverage covered all 25 measured changed lines. Wheel and source
distribution matched 616 application modules.

| Verified source or artifact | Git blob or SHA-256 |
| --- | --- |
| SQLite URI source capture SHA-256 | `669140aad5714d260485c2f77da6653c8d20ff45be2bca9e4e1836634aeb729c` |
| Market health handler blob | `e40a79013cd057b6840d6f7d8d56b95be8d87862` |
| Market data store blob | `0feee9e26f64a3cc4d37b044086dc726d2d32351` |
| Offline wheel | `524845e0fa18e0863af6bacf5289e10166e196f6c6680cabb214b3712ed0b255` |
| Offline source archive | `4f95c108249b06fbf962ac49070948445a6e5d591d80ff6f482054442676b603` |

## Read API budget snapshots through the base CLI

The installed API-budget command reads, qualifies and renders retained
samples through the base command registry. A required refresh loads the
existing public market client on demand. A corrupt cache is unavailable
as a source of counters, and a successful refresh can report the new
sample while preserving the original cache bytes.

1. Block the general CLI and numerical handlers in a fresh process.
   Read the exact cached JSON sample through `api-budget --cached-only`.
2. Select a missing cache and compare the text output with the established
   unknown-sample result. Confirm the cache path stays absent.
3. Use a damaged cache with an injected public refresh. Verify the
   response counters, exactly one refresh and identical original bytes.

The first and third cases failed on the parent. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 218 tests. Diff
coverage covered all 74 measured changed lines. Wheel and source
distribution matched 617 application modules.

| Verified source or artifact | Git blob or SHA-256 |
| --- | --- |
| API budget handler blob | `b2800d70b68b0f56cb0c29c543585afe19928c6e` |
| Installed entrypoint blob | `3fc6672dc7e23fd18315a369ef86ca5205ec76aa` |
| Offline wheel | `76c971e456154caa0f7e95c0cfc7562a61127368c92ff5495dc4d63e06b25865` |
| Offline source archive | `d0e7746f63872cfef24f286961d32f0ecf9e3e7bbebba0d6143d559d2a114521` |

## Check native metadata before CPU verification

The CPU run at `38069467` completed 12,521 cases with 12,430 passes,
80 skips, 11 failures and zero errors. Eight failing case identities
matched the prior original-input checkpoint. The three other failures
came from the generated Windows header retaining the previous API-budget
usage and parser digest.
[Original-input checkpoint](../historical-input-restoration/missing-original-inputs.md#local-cpu-integration-checkpoint)

Regeneration changed the parser digest and the API-budget usage line
for its mutually exclusive flags. The generator now has a `--check`
option. CI invokes it before the full Python suite.

1. Check the stale header before regenerating. Verify exit status one
   and identical header bytes. Check a missing header and verify its
   proposed directory stays absent.
2. Generate from the current parser. Verify exact matches on Python
   3.11, 3.13 and 3.14 and compile the header as C++20.
3. Rerun the original three native-contract failures with their
   operator and startup controls. The focused run passed 141 tests
   with zero failures, errors or skips.

| Verified source or artifact | SHA-256 |
| --- | --- |
| Integrated JUnit before regeneration | `568cefb5d0f7194416fd8a87146a7c6af31ea0937748ae7826bb6da36d9b96a6` |
| Focused JUnit after regeneration | `4f761aded90e8cf2bfecd92f93a774fd865f3bb9a669b64d5a81322d09a9ad2a` |
| Generated native header | `03a86d1f5692218f85e5a3c0629b91a2562f577efe501a72ddda558acf75539d` |
| Installed parser contract | `7f5c60565d74acc06e84eb0adde44f007a2e54e65bd3c9e29e27018d39dd8d18` |

## Read market diagnostics without schema upgrades

Market health and cached API-budget diagnostics use SQLite's read-only
URI mode. Health reads the columns present in the selected database and
preserves the meaning of older archive receipts. A current native ZIP
still contributes the linked candles in the report window.
[SQLite URI modes](https://sqlite.org/uri.html)

1. Read an older candles-only database, one with an original archive
   receipt, and one with legacy verified digests. Verify their report
   rows and digests, and compare the original SQLite bytes.
2. Read a cache-only budget where the earlier schema lacks the budget
   table. Verify the unknown sample and identical database bytes.
3. Hold a WAL writer on a legacy database with an uncommitted candle
   change. Check that the CLI reports the committed candle and leaves
   the writer's transaction open.
4. Attempt a schema write through the read-only store, then verify the
   database bytes. Replay verified native candle provenance through the
   current CLI.

The original route returned a database-read failure while the legacy
writer held its transaction. The new route returned the committed row.
In a separate legacy file probe, the prior handler issued 42 SQL
statements, including 33 schema and connection setup statements, and
changed the SQLite file. The read-only handler issued six statements,
preserved the database bytes and returned the same report fields apart
from the fixture path.

Each focused run passed 313 tests with zero failures, errors or skips
on Python 3.13 source, locked Python 3.11 and the installed Python 3.14
wheel. The changed application lines had 23 of 23 lines covered. All
617 application modules matched the staged source in the wheel.

| Verified source or artifact | Digest |
| --- | --- |
| Market store Git blob | `cf710c05b1a05b30b675b8980b1ed9834ecf53a5` |
| Market health CLI Git blob | `f9530f75701e47c412fbd5b73c0b322cc98b75a3` |
| API-budget CLI Git blob | `b93bda34285b2a03d039cb00b86148658383f738` |
| Wheel SHA-256 | `34eefaf52da185b8ba3d13c65b90e85321a8138a055f5b390efa45cce00d812d` |
| Sdist SHA-256 | `96d8b0cb067e337b7b5429ef78c70398e53fce2fc2b556f1c4f40fcdb5d4716d` |
| Synthetic SQL probe SHA-256 | `2db9064e00d8f329dc1f81f76f3728b570b100aad04ea91ccb274a416da10f97` |
| SQLite URI documentation receipt SHA-256 | `669140aad5714d260485c2f77da6653c8d20ff45be2bca9e4e1836634aeb729c` |

## Use one window for market health and archive receipts

`data-health` accepts either or both inclusive UTC millisecond bounds
for candle opens. The diagnostic and optimizer share one archive
overlap function. Current native ZIP evidence still requires linked
candles within the same SQL snapshot and candle window.

1. Retain one candle per day and two receipts, one verified and one with
   a checksum mismatch. Query each candle's exact UTC millisecond. The
   matching receipt alone contributes to the day's checksum counts.
2. Query with only an end bound and verify the text shows the selected
   window and one qualifying candle. Reverse the bounds and verify the
   command rejects the input before opening the database. Repeat for
   monthly bounds outside the supported Gregorian date range.
3. Check that the last millisecond of a leap-day archive is included,
   an invalid date has no overlap, and optimization keeps its existing
   bounded-window results. A calendar window starting after January's
   open and ending at March's open expects two slots, including the
   missing February candle.
4. Update the Windows command metadata, verify its digest against the
   Python parser and compile the generated header as C++20.

The final scope passed 396 tests on Python 3.13 source, locked Python
3.11 and the installed Python 3.14 wheel. Each run had zero failures,
errors or skips. All 46 measured application lines had coverage and all
617 wheel application modules matched the staged source. Three
separate native parser contract tests passed.

| Verified source or artifact | Digest |
| --- | --- |
| Market health CLI Git blob | `f61300bb21e003addaaf3b71b7a621186abe95d8` |
| Shared archive overlap Git blob | `8e7d4c64232f750e05d2b8b005c3edf8f6e6ccd5` |
| Optimization evidence Git blob | `dbd66724e6e9d509ef18a3fce99738aa76152c92` |
| Interval functions Git blob | `f4c7c42c8df8823dcea22ffe746a5a134637a13a` |
| Generated native header SHA-256 | `0e232f6e1b9c8fd61c45dd26cef99821dba5730d3aecc711b670c490b495fbcc` |
| Native contract JUnit SHA-256 | `88f8c6a86723adfd782fc37e10266a3b80eb65fa7509d307de810466e989bf82` |
| Source JUnit SHA-256 | `05c961bfe59d8d578443013995494b864fe555a255a953376e59619039a98ba8` |
| Wheel SHA-256 | `1b7389eb18094ef557a1e2102fac2032f2eb411e3db4ececb4ef945a3cf3adf3` |
| Sdist SHA-256 | `e7db5a229d0243fb76c22638326ed188fd8e9c975bc23e1a1550a8559137f9a0` |

## Preserve exact API rate counters

The publisher describes limits in `exchangeInfo`, usage in the
interval-qualified weight and order-count headers, and backoff in
`Retry-After` seconds. The retained official documentation gives the
window unit and multiplier used to match each header to its limit.
[Binance REST limits](https://github.com/binance/binance-spot-api-docs/blob/95ee7ad7cb206007aa11ff0326258ae2c2315cd8/rest-api.md#limits)

1. Combine counters larger than the exact binary64 integer range.
   Verify that used, limit and remaining counts keep their exact values.
2. Supply fractional counts and a zero-width window. Check that the
   invalid counts are unavailable and the zero-width window is omitted.
   A fractional generation timestamp fails validation.
3. Give the compact renderer two windows with fractions that round to
   the same float. Verify it selects the smaller exact fraction. Check
   that a startup count one unit below the threshold is allowed and the
   exact boundary blocks.
4. Read a cached mapping with unavailable fields and an older summary.
   Check that both text views derive their display from the current
   counters. The JSON path still returns the retained mapping.

The scope passed 227 tests each on Python 3.13 source, locked Python
3.11 and the installed Python 3.14 wheel, with zero failures, errors
or skips. All 27 measured application lines had coverage. All 617
application modules matched the staged source in the wheel.

| Verified source or artifact | Digest |
| --- | --- |
| API budget Git blob | `54922975b86c98a922232463dd86fe06d3ab6bcc` |
| Binance REST retained source SHA-256 | `69f5df0805b8377c4dd5d467e7560dd274684945c7fe02252cab9717667d5d0e` |
| Source JUnit SHA-256 | `c93664579f654b83696a2a401ec59407fef8364943aa2a10fee7ec475397bb81` |
| Wheel SHA-256 | `ba2394c3f37c28c9d110b58e9f9c376a52cd26b9d3cf28820fdbc67beef720ac` |
| Sdist SHA-256 | `2fdeafc2c79811c6695cc1283330f59246f7f1a3dfbff1f8aeb318ada0dbf78f` |

## Inspect optimization coverage without database writes

The optimization admission check opens the existing market store in
read-only mode and uses the same snapshot and archive overlap rules as
operator health. Missing storage blocks the coverage report before
provisioning a directory or database.

1. Select an absent profile with a three-slot inclusive window. Verify
   the report names the unavailable database, reports three missing
   slots and leaves the parent path absent. Repeat with zero minimum
   rows and coverage and permission for all three missing slots.
2. Read a legacy candles-only SQLite database. Compare its original
   bytes, verify one candle qualifies and check that archive counts
   remain empty.
3. Rerun current native archive provenance and concurrent snapshot
   checks to confirm both still use the selected candle window.

The original admission check created the absent database and changed
the legacy database bytes. The final scope passed 193 tests each on
Python 3.13 source, locked Python 3.11 and the installed Python 3.14
wheel, with zero failures, errors or skips. All 11 measured application
lines had coverage. All 617 wheel modules matched the staged source.

| Verified source or artifact | Digest |
| --- | --- |
| Market store Git blob | `ace5c356d5d8bd126aa8a887935f99135acd287e` |
| Optimization evidence Git blob | `b528ff431910eacc291d633670f49e43c01301fc` |
| Source JUnit SHA-256 | `572528bd6c7020ab65009fc160309c6dfb1c06c80f95412e04a779d153c836cf` |
| Wheel SHA-256 | `20329839f54386ee1b245117f882b691bb5f9c432b0a7bceff0fb566e7023a50` |
| Sdist SHA-256 | `b6aaa68f26bad00e8a48b0c874a8a64503addd65f82494a3fffbb7a5bcc52820` |

## Discover venue commands before loading execution handlers

The installed parser builds the Binance capital-policy and Polymarket
live command descriptions from registration code and shared defaults.
Dispatch loads the policy stores and activation implementation when
their handler needs them. Both commands keep their recorded arguments
and default paths.
[Python subcommand registration](https://docs.python.org/3/library/argparse.html#sub-commands)

1. Make policy, positions, runtime control and Polymarket activation
   modules unavailable in a fresh process. Verify parser discovery and
   each venue's default action and path. The earlier parser imported
   the Binance policy while building its command registry and failed.
2. Compare root and all 112 command help texts byte-for-byte. Check the
   generated Windows header against the installed parser fingerprint.
3. Exercise the normal capital-policy and Polymarket operator dispatch
   paths with synthetic profiles.

Seven interleaved cold process pairs produced the same help digest and
route count for both versions. Median setup and help rendering time
changed from 169.35 ms to 113.10 ms. Median peak RSS changed from
25,784 KiB to 22,068 KiB, and the imported module count fell from 243
to 185.

The focused scope passed 111 tests each on Python 3.13 source, locked
Python 3.11 and the installed Python 3.14 wheel. Each run had zero
failures, errors or skips. All 13 measured application lines had
coverage and all 617 wheel modules matched the staged source. A
separate installed Python 3.14 probe matched the native contract hash.
The C++20 compiler accepted the retained header.

| Verified source or artifact | Digest |
| --- | --- |
| Binance parser and handler Git blob | `fa8e6784552cb8ba5acaebe1e3b2198ad95763ca` |
| Polymarket parser Git blob | `49db4b8b46a7bb9f4a29a8550f50d493c55705e8` |
| Polymarket activation Git blob | `dd217e6bafaf0018e7e51d53b5da3e9abf7bf5ce` |
| Runtime defaults Git blob | `1cf9a0b66a0cc93f564af4475556a343675300fa` |
| Python argparse retained source SHA-256 | `899fb33f6a25e6add71dea389b4f226b79dc1d890fba7d13593630bfea94a071` |
| Native parser contract SHA-256 | `213f06d9844b1e8844bcb7f1daf383f53e64cc1704d8a04c79b315ea1fd98bac` |
| Combined help SHA-256 | `7d4634056d0b53ddb0def1115d81341c28f980b1d06f014b5f8d8cf7b4a328c9` |
| Cold process timing SHA-256 | `6d510c9e2a47d65e0007b9e8ad5e14c8944d059cc4fb28875c52f85719c407f8` |
| Source JUnit SHA-256 | `ebf21ef54a0ddf6d7abee6f60097f45346f35943df7fa1a5f7b0e4169206b05c` |
| Wheel SHA-256 | `8b6fd44a2b6e0d408e0572a3b11233f7e4ad4874d5a09af80c9ef7a192e06696` |
| Sdist SHA-256 | `b36e32bdc5a3e50efa8d63587c4af5ee0748508cff7deb4ed6853293e1b290b1` |

## Verify the venue import map and cache test capacity

The integrated CPU run found one import-map assertion after the
Polymarket parser began using the shared defaults. The exact local
graph now includes the neutral defaults with zero local dependencies.
It also checks the Polymarket argument adapter and its two deferred
handlers. The installed parser still discovers the venue routes when
execution handlers are unavailable.

The lexical-cache tests supply the capacity required by their synthetic
index fixtures. A separate case lowers the available capacity by one
byte and checks that the existing completed cache survives byte-for-byte.
The production free-space check also passed when rerun with actual
filesystem capacity during the integrated checkpoint.
[Real filesystem retry](../historical-input-restoration/missing-original-inputs.md#cpu-verification-after-the-market-data-refactor)

The focused scope passed 87 tests each on Python 3.13 source and locked
Python 3.11, with zero failures, errors or skips. It includes the
venue graph, Polymarket activation and dispatch, parser discovery and
18 lexical-cache tests. The native parser contract check also passed.

| Verification artifact | Digest |
| --- | --- |
| Venue graph test Git blob | `79822af8bba4503591208064d735cadb87c10813` |
| Cache capacity test Git blob | `3ee0e783561b57627fa683ed40b989daaae3cf4e` |
| Source Python 3.13 JUnit SHA-256 | `3488ad57495317c0ae480315fbce8daf00f1c461c746e9270965bd1aa0e3ea0c` |
| Locked Python 3.11 JUnit SHA-256 | `a23c2cbf5a6320c7e2d4c9f31bd5f23d321ddbd2644a021760a6a4b4e0f53856` |

## Keep UTC evidence windows exact

The optimization tool validates its bounds before creating a startup
record or importing its execution handlers. The shared clock logic
uses integer elapsed time for parsing and rendering. Market health
shows fractional seconds where present, and optimization evidence
retains its whole-second calendar fields and exact millisecond clocks.
[Primary timing reference](research.md#exact-utc-evidence-clocks)

1. Parse UTC and offset ISO datetimes from 2039 whose millisecond
   bounds previously shifted down by one. Test the final millisecond
   of December 31 in year 9999, signed integer clocks and a fractional
   time before the epoch.
2. Reject a boolean, a clock outside SQLite's signed storage range and
   a timezone offset beyond the supported calendar. With client and
   numerical imports unavailable, call the tool with malformed and
   reversed bounds. Both invocations return a bounded diagnostic and
   leave the startup directory absent.
3. Use the installed health command to render a candle close to the
   end of year 9999. Verify the original millisecond clock and exact
   fractional UTC text. Check that an unrenderable clock retains the
   numeric value and leaves its calendar field empty.

The baseline had eight parser failures, four rendering failures and
two tool preflight failures in the synthetic reproductions.

The application scope passed 133 tests each on Python 3.13 source,
locked Python 3.11 and the installed Python 3.14 wheel. All three
runs had zero failures, errors or skips. All 40 measured application
lines had coverage and all 617 wheel modules matched staged source.
Three tool tests passed separately on Python 3.13 and locked Python
3.11.

| Verification artifact | Digest |
| --- | --- |
| Shared evidence clocks Git blob | `d392a7a9cdd12774b4af2ed649c8f4196b97b163` |
| Market health CLI Git blob | `306d41a01766ea8f290e521519d530f1e26d5f4b` |
| Optimization evidence Git blob | `4dcc186ba4a32bb602950ce3c05ffbf396c114f0` |
| Optimization tool Git blob | `49eb5a83446d2a362c47b581e234e4009e1723ee` |
| Application source JUnit SHA-256 | `ab01af9c04ddb6c71355d158bf0967e262a3a177a479aabcafcf8f0225afb15d` |
| Tool source JUnit SHA-256 | `25f26e31426782bec592d70f69561c96a1a97faf28661674a132feea5f8b3988` |
| Tool locked Python 3.11 JUnit SHA-256 | `7469f2fcc4ad84819dd872455ff32e7cea86270d8b180b9ccfba16a420320176` |
| Wheel SHA-256 | `3224fe60407a713ba9dcb8217b5ad74cb08f0d614f176b5c09a8706db39cae99` |
| Sdist SHA-256 | `6e986486746b3b37895f06d99cc3bac2109292e3f3a2aeb536d934fbd0272814` |

## Read prefilled optimization inputs without initializing storage

Prefilled candle and tape readers open existing SQLite files in
read-only mode. The candle query projects present legacy fields and
supplies zero for optional columns the schema omits. A database with
no aggregate table has no prefilled trade rows or buckets.

1. Read a legacy candle with a stored quote volume and omitted
   trade-count and taker-buy columns. Verify the values, archive
   health and original database bytes. Repeat without prefilled
   storage and verify an absent directory stays absent.
2. Read a retained raw trade and its UTC-aligned bucket with writer
   setup unavailable. Verify the raw identity, taker notional and
   original database bytes. Repeat with an older schema that has
   no aggregate table.
3. Perform an allowed synthetic backfill. Commit a third candle from
   another connection after the first two are read. Check the first
   selection remains contiguous and the inserted candle is visible
   to a subsequent read.

Four candle-loading cases and three tape cases failed on the parent.
The final scope passed 293 tests each on Python 3.13 source, locked
Python 3.11 and the installed Python 3.14 wheel, with zero failures,
errors or skips. All 29 measured application lines had coverage and
all 617 application modules matched the staged source in the wheel.

| Verification artifact | Digest |
| --- | --- |
| Market store Git blob | `27eeca70bc1f999589088038a1d311e1cba84d31` |
| Optimization evidence Git blob | `405c92a968e18ae1cf6b52ab98bdf2cb0c0ab282` |
| Baseline candle failures JUnit SHA-256 | `dc7a4ea585624f796094da0ad196ced3be5a142cd4d66d959c818d793dc16a18` |
| Baseline tape failures JUnit SHA-256 | `ab73dec91c567b3263d61527d69b416e73e7308e3d0e74bde12dc7d64f610bfa` |
| Source JUnit SHA-256 | `8a9cbce02ef311af79e05b8faceb50f6b5f7b7f16247b1709eaed1ad1722d833` |
| Wheel SHA-256 | `485b073397b9434826bc985415fc13d299ab6f88b802740f71398865f61b8d80` |
| Sdist SHA-256 | `b733046fd27f0cd06b953df89c9ca03bb2e0f9c243453b67a3d448a7b98004fe` |

## Fit the candles qualified by optimization admission

The optimization round opens one read-only SQLite snapshot per prefilled
symbol. It qualifies the coverage and archive receipt links, then loads
the candles that fitting will receive. Fitting begins after the snapshot
closes. The shared store context releases the transactions it opens and
respects ownership of an enclosing transaction.
[SQLite isolation and WAL](https://sqlite.org/isolation.html)

1. Retain a synthetic candle with a linked completed native archive.
   Commit its replacement from a separate connection after health
   qualifies the archive and before the round loads the candles.
2. Verify that fitting receives the original candle. Compare the health
   result's linked row count with the original snapshot. A fresh
   evaluation sees the replacement with zero native archive links.
3. Rerun absent and legacy database inspections, a replacement during
   archive diagnostics, and the snapshot error cases for owned and
   borrowed transactions.

The parent reported an eligible archive while passing the replacement
candle to fitting. Python 3.13 source, locked Python 3.11 and the
installed Python 3.14 wheel each passed 294 tests with zero failures,
errors or skips. All 38 measured application lines had coverage and
all 617 application modules matched the staged source in the wheel.

| Verification artifact | Digest |
| --- | --- |
| Market store Git blob | `e3942a1e53961f497971ecd4b00ee99f8c420dac` |
| Optimization evidence Git blob | `8d3feacfe53f449e650b9ca1f4d93b04f674c47d` |
| Matched SQLite isolation source SHA-256 | `4a997aac662fce62b18af6e3fe0e3fb3159e7166faac2f71c4a07caf70fa22ed` |
| Baseline round JUnit SHA-256 | `25f90cf352a36a41325e8ba06ea003c72ddc9f73bd2609f20ac3e1cccb95ac67` |
| Source JUnit SHA-256 | `26ccf9a325ca9fe865685ca7908e3a87866a01d3856e4b99a73db18672fccb98` |
| Wheel SHA-256 | `af9075e6dacd712ebd264d744f2993f5c895d05f75b96e64e58a8475fd93a0ec` |
| Sdist SHA-256 | `0fee0c91b960e263b94c4edd0b06147ed013b9e993bcbfb966b865711d03b143` |

## Keep prefilled trade buckets in the candle snapshot

The one-second prefilled round loads aggregate trade buckets before
releasing the SQLite snapshot used for archive admission and candles.
The same loader reports the selected bucket window and discovers new
retained tape after an allowed backfill.

1. Replace both a candle and an aggregate trade from another writer
   after the archive check. Verify fitting receives the original
   candle and trade bucket. Query again after fitting begins and check
   that the replacement trade is visible.
2. Start a round with missing storage and allow a synthetic backfill.
   Verify that it receives the committed candle and its bucket, including
   the exact retained taker notional.

The parent used the replacement trade bucket with the original candle.
The final scope passed 222 tests each on Python 3.13 source, locked
Python 3.11 and the installed Python 3.14 wheel, with zero failures,
errors or skips. All 15 measured application lines had coverage and
all 617 application modules matched staged source in the wheel.

| Verification artifact | Digest |
| --- | --- |
| Optimization evidence Git blob | `c8b0cdd7bf25b008e248ace3c428951e90459266` |
| Baseline round JUnit SHA-256 | `c3e00749d6c5674e98e9b4530d673af4904d9c73d0dd0281dec116a4733a65bf` |
| Source JUnit SHA-256 | `2a0cccefa6cf70aaa26736a564f8b2570c894129d5352d3ea7b9eaffb67bb437` |
| Wheel SHA-256 | `b1a7f6588c8ac9feb3d102bbb795213d83f0b5e88a02b5f99d8ee32af27ea009` |
| Sdist SHA-256 | `1b5b770f4bd52aa3d314cbdd24096ecf796714f328ced7e1f3905ffd59f90747` |

## Read durable Stop in the default status profile

The compact status command checks retained Binance authority for the
default position directory. An explicitly selected live profile
requires durable authority. A default legacy profile displays its
retained execution marker when the durable control files are absent.

1. Prepare default and explicitly selected profiles with a stale
   running live marker and an ownerless durable Stop. Verify that
   both report stopping and show stopped after durable reconciliation.
2. Repeat with a running paper marker and confirm the ownerless
   live Stop leaves paper status visible. Compare the retained marker
   bytes and durable snapshot before and after the read.
3. Rerun the healthy legacy default profile and the unreadable
   authority diagnostics through the compact command.

The parent reported running for both stale live default cases.
The final scope passed 17 tests each on Python 3.13 source, locked
Python 3.11 and the installed Python 3.14 wheel, with zero failures,
errors or skips. All 17 measured application lines had coverage and
all 617 application modules matched staged source in the wheel.

| Verification artifact | Digest |
| --- | --- |
| Operator status Git blob | `0491e5dd489b280ad56282a738cad3ff81cec030` |
| Baseline default profile JUnit SHA-256 | `0651b1953a7ef12ee2396630faa16b357d0ad382f56ae1032b1bb18ec5e9af87` |
| Source JUnit SHA-256 | `6448197cea8088f01042d8ccb140384c5116c09839686ce71813e314e50a0fd1` |
| Wheel SHA-256 | `ea105be1f7b5b2c08389f8dfe5026ddedec9692517f41dd39552a55340b9ad4c` |
| Sdist SHA-256 | `814ea19a9c8f4ec0d92068dffccd39b181c66c1b870b937c1fef242b83041138` |

## Qualify the compact status heartbeat

Compact status distinguishes an empty default profile from a damaged
marker when there is no usable durable runtime state. An active live
worker retains its start clock through an owned Stop. Compact status
uses that clock and the local marker to qualify optional AI telemetry.

1. Read an empty default profile and verify the stopped projection.
   Replace its absent marker with malformed bytes and verify unknown.
   Confirm that the diagnostic preserves the original bytes.
2. Check retained AI heartbeats before and at the local marker, then
   check a future clock, null, a boolean and a clockless legacy record.
   Verify that an eligible heartbeat at the marker remains visible.
3. Enroll a synthetic live runtime without a local marker and test both
   running and stopping. Confirm that a heartbeat from before worker
   startup is gated and an exact startup timestamp remains visible.

The baseline misreported the damaged default profile and showed stale
or invalid clocks in the heartbeat tests. The final scope passed 25
tests each on source Python 3.13, locked Python 3.11 and installed
Python 3.14. All eight changed executable lines had coverage. The
wheel matched all 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Operator status Git blob | `42233ef5da4e4cb1623ac9b699c7b43bd4feb370` |
| Baseline damaged marker JUnit SHA-256 | `4d50cccff1579fa77f69a57edc2587d4ff05644458f5934629f9032517367c60` |
| Baseline local clock JUnit SHA-256 | `5f9295a81d4e8040c8837d5f82fb23ea1e0e4f2ec9a57ddb0d1f13b8016149ac` |
| Baseline owned Stop clock JUnit SHA-256 | `93dd6c0c6da3e66ce65f5a4242abce26556d55bcdf2364a80f0906ef25b1166b` |
| Source JUnit SHA-256 | `29d913239b13d59ea246cdf92edcc31b27db96239edcc671d83506a0a64a840a` |
| Wheel SHA-256 | `328926e3423d860aea845a24fbc0f6a29f3d9cfefc9848bd1b6597c9e0ae52eb` |
| Sdist SHA-256 | `e7c54507d6b8bf6215fe4032fb99338b3a7b991cb59cc3b1381e6e33800cd2d8` |

## Keep backfilled trade buckets in the candle snapshot

An allowed backfill completes before the optimization reader opens
its next SQLite view. The reader measures coverage from the returned
candles and keeps its snapshot open for the associated one-second
trade bucket query. Standalone candle loading uses the same reader.

1. Backfill a one-second candle and its aggregate trade in a synthetic
   store. After reading the candle, commit a replacement trade from
   a separate connection. Confirm that fitting receives the retained
   candle and the original trade bucket.
2. Repeat a candle-only read and verify the existing return contract.
   Check a successful sync with no database, no rows in the selected
   interval, and a retained gap. Each fails with its expected error.
3. Run the prefilled admission and snapshot tests against the same
   implementation.

The baseline paired the original candle with the later trade price.
Source Python 3.13, locked Python 3.11 and installed Python 3.14
each passed 200 cases with zero failures, errors or skips. All 23
changed executable lines had coverage. The wheel matched all 617
source modules.

| Verification artifact | Digest |
| --- | --- |
| Optimization evidence Git blob | `ec8f903555ed6fdad2965cedbac682e1151a55ca` |
| Baseline JUnit SHA-256 | `72708b14715f6c9e26f3979b6c1dd7fca2d77e016577112349d043a7a1e88a2f` |
| Source JUnit SHA-256 | `cd63f4930f49ed48dc5680123600a84ba0ab940e52bd0944d8a040df2ca813e9` |
| Wheel SHA-256 | `c8d497bbae34557b0aeb29d2a81594909e8c2a94a279108f1fb59b574cabb53a` |
| Sdist SHA-256 | `37b5c4f18a33ea05a682017c1e962c3f271397d2bb61c552c8affa1e7f4f4328` |

## Read the final candle's complete trade bucket

Optimization bounds select candles by open time. The one-second tape
then covers the first selected open through the last selected close.
Feature construction can use the trades observed through each
selected candle's recorded close.

1. Request a window whose start and end equal one candle's open.
2. Retain one aggregate trade halfway through the selected candle
   and another aggregate trade in the following second.
3. Run optimization admission with the concurrent writer fixture.
   Verify that fitting receives the admitted candle and its original
   intra-candle trade. Verify that the following second contributes no
   bucket and that the next independent read sees the replacement.

The baseline produced an empty tape because it used the final candle's
open as the trade cutoff. Source Python 3.13, locked Python 3.11 and
installed Python 3.14 each passed 18 cases. Both changed executable
lines had coverage. The wheel matched all 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Optimization evidence Git blob | `8aeed8f5e139299282ae89db5d7c2a3af48fe08a` |
| Baseline JUnit SHA-256 | `bda6cd3c632e1072a71446b51fa15326ed887c55eb39258fed07641b9f4cec3f` |
| Source JUnit SHA-256 | `ad03fd251fdf82cc16c7a4cd70cd4d617b698eb9eb8513aa4d9a6de28a22dd0f` |
| Wheel SHA-256 | `04424dbac041c8c860b6b6c059cdaaa881d05da3f484dc612b56911c9059f5a0` |
| Sdist SHA-256 | `f47f815735a1d1111d73772b21cc258940e1474b76ece16de6798e6b999b8b55` |

## Qualify Polymarket cash observation and order

Opening risk evaluation uses an exact positive epoch millisecond and
blocks when that clock precedes a verified settlement in the snapshot.
Cold reconstruction, cached approval and risk-state validation share
the same decimal arithmetic context. An equal-time cash group preserves
the largest feasible intra-group equity peak. Equal-time conditions
preserve the longest feasible trailing loss streak and trigger a
cooldown when the recorded times admit a loss cluster.

1. Reconstruct a SQLite ledger fixture with a confirmed synthetic buy and
   sell. Check the clock one millisecond before the sell and at its
   exact settlement time. Reject boolean, fractional, text and zero clocks.
2. Repeat a cold capture under a reduced caller decimal precision.
   Compare the drawdown, risk-state identity and approved owned cost basis
   with the default context.
3. Reorder equal-time positive and negative outcomes. Check that the
   settled equity, conservative peak, cooldown and admission results
   agree for both identifier orders.

The baseline accepted a backdated cash observation and coerced invalid
clocks. A reduced context changed drawdown and cost basis. Arbitrary
identifier order changed the risk decision for equal-time cash.
Source Python 3.13, locked Python 3.11 and installed Python 3.14
each passed 250 cases with zero failures, errors or skips. The live
fixture scope used the pinned optional SDK dependencies. All 31 changed
executable lines had coverage, and the wheel matched 617 source modules.
[Python decimal context](https://docs.python.org/3.14/library/decimal.html#context-objects)

| Verification artifact | Digest |
| --- | --- |
| Polymarket live risk Git blob | `3327b355235103ecafbee8826553081bddfca7e0` |
| Baseline clock JUnit SHA-256 | `f7eaed9a34c043040a35c696bfe29a6dd0195a5ace4996aef4f3c5562cb9903c` |
| Baseline decimal context JUnit SHA-256 | `5d0afc0dafd817c2e73ec9592063078a276cf3046a551e511d7590e5777e6c46` |
| Baseline equal-time cash JUnit SHA-256 | `91dd071b066ba849c19f96c5130f2f9754b7acc224e5d71da500c14c92a19616` |
| Source JUnit SHA-256 | `b9d51d0d4c62502e3e115e12498f9d78fae29ed2faf3ae3ea8516915b3ada3af` |
| Wheel SHA-256 | `85c811511bc4d7b1f52dc1b8745b67123c1ee51c09f86c0efd3597614f57111b` |
| Sdist SHA-256 | `2f0862dddd098a08bd96552c6f94aaec1b7ef35ad87f6749a534c761b7a602e6` |

## Read the Polymarket portfolio from one verified revision

Autonomous portfolio construction derives the condition's order identities,
owned lots, realized cash and risk from one verified SQLite read snapshot.
The risk service reuses the immutable accounting evidence only after
verifying the current audit revision. The supervisor publishes its
current risk state after constructing the corresponding portfolio.

1. Commit a confirmed synthetic opening immediately before portfolio
   accounting starts. Verify that the portfolio contains the same lot
   as the corresponding cash accounting.
2. Commit the opening after the snapshot fixes its read view. Verify
   that the first portfolio still shows the original inventory and
   risk revision. Confirm that the next portfolio sees the new lot.
3. Count audit verifications in both cases. Verify one per read and
   preserve blocking for active or unknown orders.

The baseline combined empty inventory from an earlier read with
the newly committed cash position and rejected the portfolio.
Source Python 3.13, locked Python 3.11 and installed Python 3.14
each passed 252 tests with zero failures, errors or skips. All 16
changed executable lines had coverage, and 617 source modules
matched the wheel.

| Verification artifact | Digest |
| --- | --- |
| Ledger Git blob | `fd64065b9854e93251e8650c2b579854267da4f6` |
| Risk service Git blob | `52842eafb06ec5708a33dc3be9be63da53662389` |
| Portfolio runtime Git blob | `c196de7a4176c0fa66a177fb8c9863fba67ec1dd` |
| Baseline concurrent read JUnit SHA-256 | `2a5a3c09197be6569923ba7a009c78fbd59fe0ba83eedf09e95c115af92b49ef` |
| Source JUnit SHA-256 | `e1d212de45013de1478e48940857844089de3b33254c249d1067d08a8bb9c397` |
| Wheel SHA-256 | `c1be2e393e0bf11673d364b8d08c800321e46297681d347e3f3aa1a415e30bab` |
| Sdist SHA-256 | `2906a3648a5af53d2a90adf1d75e3dd017238efea5a79d56f91e50cad438f153` |

## Qualify Polymarket wallet balance and funding units

The live adapter decodes unsigned integer balances and allowances in
six-place asset units without a context-dependent division. Startup
capital and order funding use the same fixed quote arithmetic as the
risk service.

1. Return a synthetic integer collateral balance of 1,234,567 base
   units under a reduced caller precision. Verify 1.234567 asset units.
   Check the output for a whole unit and an integer zero.
2. Start the supervisor with 9,999.99 collateral and 10,000 configured
   risk capital. Verify that supervision completes and opening stays
   gated with the original collateral amount visible.
3. Recheck a proposed opening against 999.48 available collateral and
   0.51 verified owned basis. Verify that 999.99 blocks the synthetic
   dispatch. Repeat at exactly 1,000 supported cash.

The baseline rounded the decoded balance and treated both below-limit
capital examples as qualified. Source Python 3.13, locked Python 3.11
and installed Python 3.14 each passed 309 cases with zero failures,
errors or skips. All 26 changed executable lines had coverage, and the
wheel matched 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Live coordinator Git blob | `9377776fe9e9d4b5ebd97a50d541b00a88b49bd4` |
| V2 adapter Git blob | `6b416f58e2faf18ddf6706bc8b4e3fa7a09c1f32` |
| Autonomous runtime Git blob | `db185cd9d07f4864205704fd5268975347f75134` |
| Baseline SDK and funding JUnit SHA-256 | `659fd7a1f8fc471f1141d5449ab55c32b342f7434963637aa37d3d39d3edc6e1` |
| Baseline startup JUnit SHA-256 | `88c04c89d4f9b06ef57eeb6116bee51e9668d02a2418fd1bf41f3d240e51d64c` |
| Source JUnit SHA-256 | `52db26c7994a1f635280a91d31718ed16e15988450ab0b59f443cb979cbd51c3` |
| Wheel SHA-256 | `e49e836b9b996cfb8ffbfbb584afa90173cc4433007b0110e32bc12d4d221db6` |
| Sdist SHA-256 | `26e6871cfc374879eacc68ddec816d15de929f7ff504b5991925d5ff15b6c697` |

## Apply only current Windows settings observations

The Windows settings controls reconcile a sample only when its saved
revision matches the current settings revision. An older sample requests
a fresh read. Repeated current samples preserve local edits on dirty fields.
Win32 posts completion messages to the window owner's queue asynchronously.
[Microsoft Win32 message reference](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-postmessagew)

1. Deliver settings revision two after revision three has committed,
   with local controls marked dirty. Verify the callback requests a
   fresh read and preserves the dirty controls.
2. Deliver revision three. Verify the settings reconcile once.
   Repeat revision three with local edits and confirm they remain visible.
3. Check the first current observation initializes the controls and a
   stale first observation waits for the current revision.

The extracted update function from the parent changed controls when
the stale message arrived. The revised function passed the portable
C++20 callback proof and the native presentation test executable.
The generated command metadata matched the CLI. Source Python 3.13
and locked Python 3.11 each passed 219 release and entry-point checks.
A physical Windows timing exercise remains part of native acceptance.

| Verification artifact | Digest |
| --- | --- |
| Native main Git blob | `d37bb6fd7da01cf64970a796ea76f8a0101cf9a7` |
| Native presentation header Git blob | `ed2bd913c1e7faca5fa2a7f0f7fe7234064f9657` |
| Extracted callback proof source SHA-256 | `603fb8ef46734c8b838bec79a16e994eee0071fdb26c7da164e7605e8508676e` |
| Portable callback executable SHA-256 | `225f1f7dc7640fd5348ffb2da7373f236a7a6cf60dacb362c1593242b1de0faf` |
| Native presentation executable SHA-256 | `54d6f75123a170870122de241240280be86a5067bb9e63acdf7e14d1d29e1f5f` |
| Source JUnit SHA-256 | `f8cae0946f1888781bf2e196c87f4e7fe4c561dd88b02337818f3638cc869c74` |
| Locked Python JUnit SHA-256 | `537060ae36e0fc462c39bca097522876861818ae49bb3da373997893fc05071a` |
| Win32 reference capture SHA-256 | `f970fa8eb693bed2bffc2c01c3e113a61c5ffc52ce7defe78b6a9549abf414b1` |

## Verify Polymarket order economics from exact wire units

The adapter checks requested quantities and prices against the base-unit
maker and taker amounts returned by the V2 SDK. The price comparison
uses an exact ratio and retains the existing half-tick tolerance for
a price improvement.

1. Prepare synthetic buy and sell orders at 0.51 and 0.936 with
   their respective market ticks. Verify the SDK quantities and prices.
2. Repeat each case with a one-base-unit deterioration and reduced caller
   decimal precision. Verify the adapter rejects the economics before
   returning a prepared order.

The baseline accepted all four deteriorated amounts because its
conversion and division rounded away the difference. Source Python
3.13, locked Python 3.11 and installed Python 3.14 each passed 311
cases with zero failures, errors or skips. All nine changed executable
lines had coverage, and 617 source modules matched the wheel.

| Verification artifact | Digest |
| --- | --- |
| V2 adapter Git blob | `2ef0921bcd1041f27a9cffac5922153795f4c00b` |
| Baseline JUnit SHA-256 | `86f8355edd374c847687e0fed23a78632e0ea3e4292c024ff8b86877a1f60969` |
| Source JUnit SHA-256 | `717c60a5cd5b5740cc7831fcc4e4b3bddf02085c83f50de275460d060c4bc38f` |
| Wheel SHA-256 | `f112103ccb30995f6a387d3c08e7d7c1c7a3c986abf4c331f8c66b6eb1491169` |
| Sdist SHA-256 | `6fe44386711bbc8f33b7ce06844282c2e13a2fbff9e3c7d31871fcda3ec06cfa` |

## Preserve Windows settings edits during a workflow

A current settings sample updates fields without pending edits. A pending
edit is acknowledged when a complete sample agrees with it and the
workflow has finished writing. The five editable controls keep differing
local values until the operator submits them or a later sample confirms them.

1. Edit profile and AI while a workflow is active. Deliver its current
   status with different persisted values. Verify both edits stay visible.
2. While the workflow can still write, return matching values. Repeat
   with an incomplete response backed by cached settings. Verify both
   samples preserve the draft.
3. Return a complete matching sample after completion. Verify the drafts
   are acknowledged and a later sample can update the controls.
4. Decline a reinvestment confirmation while the control holds a pending
   change. Check that the existing pending change survives.

The parent callback overwrote both differing edits and discarded the pending reinvestment change on
refusal. The revised exact
callback passed the portable C++20 proof for differing, in-flight,
incomplete and matching samples. The exact checkbox handler preserved
an existing draft after refusal and recorded an accepted change. The Python native entry-point test
checks that the real window refreshes a superseded sample before
updating controls. Source Python 3.13 and locked Python 3.11 each
passed 260 cases with zero failures, errors or skips. Physical Windows
testing covers queued completion
messages, focus, multiple monitors and assistive technology.

| Verification artifact | Digest |
| --- | --- |
| Native main Git blob | `68d903decc6bb63d9e2ec895676b1983f35c431f` |
| Exact callback proof source SHA-256 | `0be2f5ea28095a5203809f6f1ffe53211f211a18172fcce23e8fb062c1b96509` |
| Portable callback executable SHA-256 | `bb9757c3af8df055fb31d787a9142237db46a68b77c8d2c6ad895005507b57b8` |
| Exact reinvestment handler proof SHA-256 | `0abd6d979793ae2b75858a97c3dd4ccb649a50ed15feb0c0dd8f9ac722bd1d4a` |
| Source JUnit SHA-256 | `b5655d61674ee25527437bf38acc2259023f11a79f5b3227e58facc4d9231328` |
| Locked Python JUnit SHA-256 | `d5868056cc8b64506e7dc55a107f25927c1e5f2fb4e423a3241b7f065b9967b6` |

## Reconcile submitted Windows settings while retaining newer edits

A successful Overview workflow step acknowledges the revision of each
setting it submitted. Strategy acknowledges profile, leverage and
reinvestment. The AI step acknowledges the AI toggle. Start acknowledges
execution mode. A complete current backend sample can then display the
resulting values while a newer local edit stays visible.

1. Select the Regular profile, live testnet mode and different AI and
   reinvestment values in the dry-run UI. Start the workflow and change
   leverage to 20x while Start is delayed.
2. Complete the independent Pause and Stop controls. Verify the four
   submitted controls show the current backend values and the newer
   leverage edit remains at 20x.
3. Fail the AI step after strategy succeeds. Verify the AI and execution
   drafts remain pending and only strategy records an accepted write.
4. Deliver an incomplete sample or superseded revision. Verify the
   callback preserves pending edits until a complete current read.

The hosted Windows smoke at `7e1fbe7c` built the application and timed
out waiting for the controls to reconcile to backend state. The extracted
parent callback reproduced the outstanding submitted edits. The revised
exact callback, workflow and portable presentation tests passed. Source
Python 3.13 and locked Python 3.11 each passed 260 selected
cases with zero failures, errors or skips. The generated command header
matched the CLI. The hosted run at `3890098e` passed the revised UI smoke,
portable candidate build and terminal regression step.
[Earlier Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47377016276/job/145201813502) · [Revised Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47381160789/job/145223455594)

| Verification artifact | Digest |
| --- | --- |
| Native main Git blob | `e977926184d206a944ddc7b1d786ffba49e9112d` |
| Native presentation header Git blob | `4db48806b1b10661318324326617226e6aaf8f53` |
| Exact callback proof source SHA-256 | `4bb3801b3cea58e3d824937ba61d8dacb4bc293a3041765b9ce8c6edd70f23d1` |
| Exact workflow proof source SHA-256 | `f5dbb0d75a0a00846db41d7682e346bb38a56fa44806dcfb222bbb41648014fc` |
| Portable presentation executable SHA-256 | `8a4bc90950acd17588141271c83558d2d3bbfb7a1360e995cdc205f5309d2be1` |
| Source JUnit SHA-256 | `0d4fec906bf6b5e976c234f6a34960a50d8abb2ab8c678b394952999c68e3947` |
| Locked Python JUnit SHA-256 | `d45d0b1bff84fa322d3093fb3e1bc1a011018aa4a0e8c73b029d2056274c2926` |

## Reuse settled Polymarket risk within a verified revision

Each capture verifies the current ledger revision. The risk service
reuses settled equity, peak and loss cooldown when the verified revision
and cash policy agree. Daily realized cash still rolls over at UTC
midnight. Each observation checks its own cooldown clock.

1. Capture two settled losses just before midnight and observe the same
   revision again after midnight. Verify daily cash rolls to zero while
   lifetime cash and drawdown hold.
2. Observe the same revision at cooldown expiry. Verify entry can resume
   when other risk checks permit it. Change the configured capital and
   check that settled equity and drawdown are recalculated.
3. Observe a new ledger revision with a settlement after the supplied
   clock. Verify existing approval is invalidated and the risk service
   waits for a current observation.
4. Replay 64 captures over a synthetic population of 4,096 settlement
   events. Verify the captured state bodies and digests agree with the
   original service and each capture verifies the ledger.

The comparison recorded 256 settlement-history traversals on the parent
and two on the candidate. Both made 64 ledger verification calls and
returned identical state bodies and digests. Source Python 3.13, locked
Python 3.11 and installed Python 3.14 each passed 317 cases with no failures,
errors or skips. All 49 changed executable lines had coverage. The wheel
matched all 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Polymarket risk Git blob | `2edc035208e37258e88119939f7ae5af9e45dfbd` |
| Baseline JUnit SHA-256 | `c53191c98f30c1a88c1d9344f33e00aa8ed2a729dc190fff18b8ce9bf98e4a91` |
| Repeat-capture receipt SHA-256 | `be6a4ec6ebd53108653b1b6ae37d86697f9ba032358c91a59736177c32a4b5e3` |
| Captured state bodies and digests SHA-256 | `9c9932233ceeabc77950a07517a1704151f376d602fe4395cdeec1f27572ea03` |
| Source JUnit SHA-256 | `d7714c5245fe14ec05075bb1aac578bcaff6cba04cb868fa0b507c0dc419b0f7` |
| Wheel SHA-256 | `98398c068730c41a5e9cf73e96eaca7ce7e0d79f0323f1c3746fcf8d56af5a9c` |
| Source distribution SHA-256 | `a21055a9687f901c8322bf5673b0b4b04148929b40439a79733e460898a1e829` |

## Honor bounded autonomous runs during network outages

The autonomous worker counts failed market observations toward an
explicit iteration limit. At that limit it exits the polling loop and
runs the existing terminal checks. The command reports recovery pending
and returns two.
Python's default JSON encoder emits nonstandard NaN and infinity literals.
The heartbeat uses strict serialization and writes unavailable values as null.
[Python JSON encoding](https://docs.python.org/3.14/library/json.html#json.dump) · [Retained source receipt](research.md#independent-local-control-and-malformed-state)

1. Run a synthetic two-iteration outage with a third market observation
   available. Verify the worker reads the market twice, publishes the
   outage heartbeat and performs terminal checks.
2. Repeat with two individually representable ledger entries whose total
   exceeds the supported finite float range. Verify the heartbeat remains readable
   by a strict JSON consumer and marks realized cash as null.
3. Run the normal finite start command against the recovery-pending
   result. Verify the exit status reports the incomplete recovery.

The parent polled a third time and emitted a nonstandard infinity for
the overflowing total. Source Python 3.13, locked Python 3.11 and
installed Python 3.14 each passed 201 cases with zero failures,
errors or skips. All 10 changed executable lines had coverage.
The wheel matched 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Autonomous runtime Git blob | `69087c4177649b8c3a72cd4cc6bd36b172d5c1af` |
| CLI Git blob | `cdba40d1b2d46a3f1f5772fc9fb2bb43166a41c7` |
| Baseline JUnit SHA-256 | `a7bab727c1ad7a3358cb29fd00652e51ccab80d2b343678992341881d8e4bf7e` |
| Source JUnit SHA-256 | `f8f3d4df829db1551310bf3a2b4f94d16d9fa06f478fe69b96ec20bf5d92c436` |
| Wheel SHA-256 | `3fba1bb0c2f110f2c9ede900265fa38bf2192871f00adeaa1cf7c9535775115b` |
| Source distribution SHA-256 | `ed841fff33194d7605463fedc75613ae5c7eff741b7423000776b626a7d7ff5d` |

## Qualify the retained Binance paper opening basis

Ordinary paper close verifies the lot's entry price and remaining share
of the original entry fees against the verified opening fill before
reading the next book. Explicit recovery verifies the same amounts before
publishing the position pair. Partial reductions keep the proportional
entry fee on the remaining quantity.

1. Open a synthetic lot with a known price and fee. Change one amount in
   the local position with its identity and quantity intact. Verify the
   close reports the disagreement before reading another book or
   appending a close intent.
2. Keep a retained partial close. Select its exact event and fresh
   position-pair digest after changing either entry field. Under paper
   Stop, verify rejection preserves the position, journal and marker.
3. Repeat with a qualified lot. Confirm the partial close retains its
   correct remaining entry fee, the next close consumes that basis and a
   retry of an already applied recovery preserves the original receipt.

The parent accepted the altered local price or fee in all four cases.
Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 115 paper cases with zero failures, errors or skips. Ten more
autonomous caller cases passed on both source Python versions. All ten
changed executable lines had coverage and the wheel matched 617 source
modules.

| Verification artifact | Digest |
| --- | --- |
| Binance paper broker Git blob | `53df6061df0bd7cd49510f9b0534fc2898ffd468` |
| Paper recovery Git blob | `7376fc2f08ba4e2c56db8d63fcba2d0719fd60ec` |
| Baseline JUnit SHA-256 | `2b9acc99da22d09dffc542f2dec453b25838243aa0f89a749853cbeffbddec0a` |
| Source JUnit SHA-256 | `a04a533927fc122ee1aac31af8cbc95ca420d3e1b9310a46f67200be9f070c52` |
| Wheel SHA-256 | `ea98ce7959b8fe87dd6339c6a1dd521b19878b044627e7d445fe79b5749aadd0` |
| Source distribution SHA-256 | `626820036dc2cf986f3d91b6535b59fff6dfe667eedab6cb0c898abf3ccc1cc3` |

## Preserve whole-value operator settings

The profile loader uses the same integer parser for saved feature
windows and whole-value runtime and strategy fields. Fractional numbers
and boolean values use the field's declared fallback. Existing integer
text and integral numeric values keep their meaning, including an
explicit zero daily trade cap. Profile reads leave the original bytes
available for inspection.

1. Supply a fractional feature window, daily trade cap and cooldown,
   together with a boolean count. Verify the profile uses the default
   window pair and the corresponding count and duration defaults. The
   fractional daily cap previously truncated to zero.
2. Repeat with exact legacy integers supplied as numeric values and
   text. Verify the window widths, counts and durations are retained.
3. Construct a runtime profile with a fractional request count and
   boolean receive-window duration. Verify each returns to its declared
   default. Repeat with whole numeric and integer text inputs.

The parent failed two of three focused cases. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 43 selected
configuration, settings and strategy-override tests with zero failures,
errors and skips. All ten changed executable lines had coverage.
The archives agreed on 617 Python modules.

| Verification artifact | Digest |
| --- | --- |
| Configuration module Git blob | `bde8f9e6ce9fb33c439cd69b2018b2b77b6cf2b2` |
| Profile types Git blob | `f06355ce0bf82339dbaa8161e01eb066b866da45` |
| Baseline JUnit SHA-256 | `6025af91d90c9a78279530b715a479f33c045554feb4753cc086d40ee3672932` |
| Source JUnit SHA-256 | `96b1b6b8c628214ff9090752a25e2b441637cd9c9f90f397ab82a2bbed7feef2` |
| Locked Python JUnit SHA-256 | `f7d85c0ebb414ecf50536c0b8dd04a995bf2ce9498dd8f8342c1de25f40aba20` |
| Installed Python JUnit SHA-256 | `a7b45e50994126ee844b88e22965fc9ff3e6e3f8d931b2dfc473a0564c17e7da` |
| Wheel SHA-256 | `05c07ef28067e368ac8c6053a644b615c6081cf191b61df482e1e6dcef0b6d02` |
| Source distribution SHA-256 | `dbeed50d74288f539c8223a7b66d8c5d5012bc0fe0bf0d614f53e11a2e341494` |

## Preserve numeric amounts and rates in operator profiles

Runtime balances and strategy amounts use finite numeric values. A
boolean in a risk, position allocation, drawdown or fee field selects
the numeric fallback. Boolean feature flags retain their regular
behavior. Finite numeric text and numeric values remain readable.

1. Load a strategy profile with boolean risk, position size, drawdown,
   fee and slippage fields. Verify the app uses the numeric defaults,
   keeps the enabled feature flag and preserves the profile bytes.
   The preceding integer-settings candidate interpreted a true risk
   value as a risk fraction of one.
2. Construct a runtime profile with boolean managed balances. Verify
   both balances remain zero. Confirm finite numeric text and numeric
   amounts still select the requested balances.

The integer-settings candidate failed both focused baseline cases.
The final combined profile and candle-spacing candidate passed all 143
cases on source Python 3.13, locked Python 3.11 and installed Python
3.14. All runs had zero failures, errors and skips. All 21 changed
executable lines had coverage. The archives agreed on 617 modules.

| Verification artifact | Digest |
| --- | --- |
| Final profile types Git blob | `5aed574377c4e90be4efa381ae54427d23e3c5d9` |
| Boolean amount baseline JUnit SHA-256 | `4615b82cefd434c6ee851dd6e7773efb5217ae4a5a1238838708292f11789a85` |
| Final source JUnit SHA-256 | `9580b90b5c6e7f76e7875825a479720e892560086c40990f6aba85bdc7ab035b` |
| Final locked Python JUnit SHA-256 | `735c2c55063b9cce05aab78fbb0b5e7c24b70237a7ff9a40625111fa13c7966f` |
| Final installed Python JUnit SHA-256 | `7215ec916595b594ab1053ae7a55b5b5c17585a47212ce522b00c54c6fdacfaa` |
| Final wheel SHA-256 | `eec9f8bebc36b3644062e61dac86713e1bdfac43cad1d8c96d11ca3f03a95d97` |
| Final source distribution SHA-256 | `edcfb258613036b5879c89fcee2c499a5531e06d677e9455d85c4eaf46abb1d3` |

## Read recent report metadata in one observation

The recent-artifacts command uses one filesystem metadata observation
per JSON entry. It sorts observed files by modification time and skips
entries whose metadata is unavailable. A file that disappears after
observation receives the ordinary unreadable preview.

1. Remove a report immediately after a successful metadata observation.
   Verify the listing completes and the retained report remains readable.
2. Remove an entry before its metadata observation and include a folder
   named with the JSON suffix. Verify the list includes only observed
   regular files.
3. Save two timestamped reports at the same instant and verify the
   normal report directory contains both complete results.

The earlier CLI candidate failed the removal case. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed the four
focused listing and report cases. All 11 changed executable lines
had coverage. The archives agreed on 617 modules.

| Verification artifact | Digest |
| --- | --- |
| CLI module Git blob | `be197477ccc15b9c5431e768d2d8d96819e0120f` |
| Baseline JUnit SHA-256 | `e71998e460308243cc76333ee061ea5135d1b27f1e52ba4e9082b735e7e617f3` |
| Source JUnit SHA-256 | `b7187a30afd2a76120249e80da20a8f4c0760fbd92da75bba212662a9f9dd5d9` |
| Locked Python JUnit SHA-256 | `3a993ca2f4f4c2620c87bfad1769182daacdeff76c57df6042c2e889179033b0` |
| Installed Python JUnit SHA-256 | `7c06ffe05c7b4dbeb745307319fce78e2f36da81f5849eed98a0fc631f961aeb` |
| Wheel SHA-256 | `d75ef27950ca648f54ed5e19eb346f9a42183e76c1f324c28a87466f7a645b59` |
| Source distribution SHA-256 | `f8c2f32e3df5df37f1b20194460bc6b76fb436cb68781f7f19057834d1b4dd5d` |

## Normalize merged runtime profiles in one pass

The saved-profile loader applies recognized overrides before constructing
the runtime configuration. The constructor owns quote, primary symbol
and universe normalization. Direct construction and profile loading use
the same ordered filtering and defaults. The loader preserves the
saved file and the caller's override mapping.

1. Save a legacy USDT profile with a retained interval. Override its
   primary asset with `eth/usdt` and its universe with mixed separators,
   duplicates and a USDC symbol. Verify the primary symbol leads the
   resulting ETHUSDT and SOLUSDT universe and the interval survives.
2. Point the invalid-JSON rehearsal at the actual runtime profile path.
   Confirm the permissive load uses defaults. Check the strict operator
   diagnostic for unreadable or malformed files.
3. Compare serialized runtime profiles before and after the normalization
   change with missing fields, unsupported quotes, invalid types and
   explicit overrides.

All 1,692 saved-profile and override combinations matched. Instrumented
universe normalization dropped from 3,384 calls to 1,692. The median
in-memory replay time across five samples went from 47.82 ms to 30.89 ms.
The focused scope passed 31 cases on each of source Python 3.13,
locked Python 3.11 and installed Python 3.14. The changed executable
loader line had coverage. The archives agreed on 617 application modules.
[Python JSON decoding evidence](research.md#independent-local-control-and-malformed-state)

| Verification artifact | Digest |
| --- | --- |
| Configuration module Git blob | `de0b8a80a57b5507001dee39e685a5e88a646b10` |
| Profile types Git blob | `9877fb6771cae85eb4b4120ec126a12a4f760dfd` |
| Ordered profile parity SHA-256 | `11e2702f5bc246c15b6ba88e040a011c6cfc7dcf28aeb3cc8cb6d681d08f6f25` |
| Source JUnit SHA-256 | `bd41fa94ff011eb797d0088035edd6cc89ebbb99417666ed703c2e60a97a7bf9` |
| Locked Python JUnit SHA-256 | `e3b1f1cc6c38705d30b82937c815224b8e8e58a2a5d353a7b01d57a5c3f4c8b9` |
| Installed Python JUnit SHA-256 | `ed0dc6668a59920c46f67cc45fbf5c392aea5eec89011dd6eecc14adcbc68d2f` |
| Profile candidate wheel SHA-256 | `319648f2bc801f5002fdf1a834d54169662e543a3ba2825435cfe05a29c6381d` |
| Profile candidate source distribution SHA-256 | `9d678146e583ef70081792d567f9990a0c490f294f062a5b28c6300aab548491` |

## Profile, replay and packaging source ranges

The Git blob in each row binds the listed lines to the reviewed version.
The installed checks use those source files. The native removal probe
still requires the Windows candidate job.

| Tracked range | Git blob | Verified contract | Remaining acceptance |
| --- | --- | --- | --- |
| `src/simple_ai_trading/config.py` 1–265 | `de0b8a80a57b5507001dee39e685a5e88a646b10` | Saved fields are filtered before construction, explicit overrides take precedence, strict file errors become bounded operator diagnostics and prompting returns a new configuration. The focused tests exercise a saved override and malformed JSON at the real profile path. | Exercise the installed Windows profile under local read and write failures. |
| `src/simple_ai_trading/types.py` 33–203, 219–425, 437–450 | `9877fb6771cae85eb4b4120ec126a12a4f760dfd` | Amounts and counts preserve declared fallbacks, runtime symbols use one canonical pass, and serialization preserves profile shapes. Source tests cover exact integers, boolean amount rejection and ordered symbols. | Repeat profile replacement with the intended operator settings and original local files. |
| `src/simple_ai_trading/backtest.py` 152–429 | `c537653d37c8b24bb6914fe7ac951c262c7cb76e` | Scores, required floors and recorded veto exceptions preserve exact replay outcomes. The required-floor calculation reads observed timestamps when a daily target needs them. | Qualify calibration and after-cost evidence with independently admitted data. |
| `tools/smoke_windows_beta_bundle.py` 544–849 | `2ca233dff47cbd01e695433dca2cf320ce68d7f0` | The old install is inside owned scratch, and the probe rechecks the original state after switching versions. Scoped removals retry the observed Windows errors within a fixed budget. | Run the successful native job through teardown and repeat on a physical release host. |

[Profile replay](#normalize-merged-runtime-profiles-in-one-pass) · [Threshold-scoring verification](../../2026-12-04/market-coverage-evidence/review.md#score-threshold-candidates-using-the-known-evaluation-span) · [Candidate removal verification](../release-distribution-identity/source-parity.md#remove-candidate-installations-after-transient-windows-locks)

## Share the supported symbol registry

The default Spot universe and the USDC and USDT lookups use one
immutable registry constructed from the supported BTC, ETH and SOL
bases. Quote suffixes are ordered once. Public symbol helpers
document format, fallback, order and output units.

Compare normalized lookups across the supported quotes, unsupported
quotes, mixed separators and missing symbols. Preserve ordinary
runtime profile outputs and market-universe selection. The 187
ordered lookup cases matched. In five CPU samples of 72,000 lookups
and 72,000 suffix checks each, median CPU time went from 93.906 ms
to 42.992 ms.

| Verification artifact | Digest |
| --- | --- |
| Asset utility Git blob | `d016e4cd18eecfb219ee7c232e6d02f179c571d5` |
| Ordered symbol lookup parity SHA-256 | `60156e473f9c67028aa3a5235e3a9cfd04a16a849b4ec8ca7e615392493dbb55` |

## Report an unsupported Spot reconciliation scope

An unsupported configured quote previously removed all supported
pairs from the Spot balance projection. A valid supplied BTC balance
and empty local ledger could therefore show a successful flat
reconciliation. The exchange projection now requires a recognized
Spot quote. The reconciliation report records
`spot_reconciliation_quote_unsupported` and marks the comparison
unavailable. Account payload validity remains a separate diagnostic.
The report validates the supplied quantity population and builds its
symbol set once.

1. Set an unsupported quote in an isolated profile and supply a
   synthetic nonzero BTC balance. Verify the projection refuses the
   scope and the CLI returns a mismatch report with exit code 2.
2. Repeat with USDC and USDT, malformed balance rows and futures
   positions. Verify the recognized scopes retain their prior amounts,
   reasons and ownership diagnostics.
3. Compare the same report through the installed CLI. Keep the source
   snapshot and the local position files available for review.

The previous source failed all three added regressions. All 128
ordered Spot and futures reports for the comparison scopes matched.
In five CPU samples of 150 synthetic Spot snapshots with 251 balance
rows each, median CPU time went from 173.685 ms to 92.535 ms.
The combined symbol and reconciliation scope passed 60 tests each
on source Python 3.13, locked Python 3.11 and installed Python 3.14.
All 26 changed executable lines had coverage. The package archives
agreed on 617 application modules.

| Verification artifact | Digest |
| --- | --- |
| Reconciliation Git blob | `5993d2a4c7617fb95963a7afc031c27bc1bd576a` |
| Ordered account report parity SHA-256 | `8d875df978eac98acbd68a4e0900a5049cb583ec70abd311c7c38d2e3848e125` |
| Baseline regression JUnit SHA-256 | `2f6e0eb2fac87ae9eca9d8a4a936c74df56e22f3c160956e76865264e98e5145` |
| Combined source JUnit SHA-256 | `1cf37f6578be8d3ab9d7c08e92f8a29a59af455783f7e02d1f68e6781c591421` |
| Combined locked JUnit SHA-256 | `fa2a52e53a198b715dd0bb11b10bbff3d50de26b50aecdf02b126c9bd836943d` |
| Combined installed JUnit SHA-256 | `20c9aeee5c7cc72f2e0612843d7f5e5eff4d5b6bd212b5d7382eb0fa89aea413` |
| Combined wheel SHA-256 | `8da793579bd8a012fbb2fd7f7e1f57b37f6b5956cde86272221ce88134773831` |
| Combined source distribution SHA-256 | `367a7307ab7339218236e98a5c41eeb106f22da9715e4df16d644e57164760db` |

## Read only visible dashboard reports

The dashboard and its snapshot reader share the three-report display
limit. The menu reads the newest three report bodies when eight are
available. The dedicated artifact list retains its existing limit.
An artifact whose decoder raises a recursion error appears as unreadable.
The original file remains available for review.

1. Put eight reports in the local directory with distinct modification
   times. Open the normal menu dashboard and verify it reads the three
   displayed summaries in newest-first order.
2. Inject a decoder recursion error while reading a retained report.
   Confirm the dashboard stays available and the report bytes remain.
   Exercise the error handler on each installed Python version.
3. Use the dedicated recent-artifact list and verify that it retains its
   ordinary separate listing behavior.
   [Cross-version decoder evidence](research.md#json-decoder-behavior-across-supported-python-versions)

Both regressions failed on the previous source. The first installed
Python 3.14 rehearsal exposed a version-specific test assumption
about decoder depth. The revised regression injects the failure and
passes on Python 3.11, 3.13 and 3.14.

## Preserve an unreadable API budget snapshot

The local budget reader classifies an undecodable newest SQLite
snapshot as unavailable. It leaves both the damaged row and any older
valid rows in place. Cached-only reporting returns an empty JSON
object when no usable current snapshot exists. An explicit refresh
skips the cached read and uses its new response or returns its
ordinary refresh error.

1. Seed an older valid snapshot and a newer row with malformed or
   deeply nested JSON. Run cached-only reporting and verify it returns
   no current counts and performs no refresh.
2. Check that both stored payloads remain byte-identical.
3. Exercise explicit refresh with a synthetic provider response.
   Confirm it never reads the previous cache and reports the new
   budget. Keep the existing stale-cache fallback on automatic refresh.

All three new budget regressions failed on the previous source.
The combined profile, symbol, reconciliation, dashboard and budget
scope passed 155 tests each on source Python 3.13, locked Python
3.11 and installed Python 3.14. All 36 changed executable lines
had coverage. The wheel and source archives agreed on 617 application
modules.

| Verification artifact | Digest |
| --- | --- |
| Dashboard module Git blob | `6c158c2530c0e901fbb3fc4e2eafa88fcf27df17` |
| CLI module Git blob | `b460f27995cd9e0aae6efde22ad7c9089e07dc73` |
| Budget CLI Git blob | `06979029ad0d3d4d61cb73b3d9e14ce03318b449` |
| Market store Git blob | `d326ead2d871e369486083ea9098bc8ca3332d2a` |
| Combined source JUnit SHA-256 | `8cb563e39ac95a6e574bdf2265da3e5d9f9c924efb08624834dfc6d67798f350` |
| Combined locked JUnit SHA-256 | `48d88b1972162119ad6581d07f33585c90148cfe231fb88c3bccfb8d5afd9353` |
| Combined installed JUnit SHA-256 | `e6ced8ec591ae36643811d03d30e502e640c26cf4298e188d4a25a5d4dd556cf` |
| Combined wheel SHA-256 | `0527f1d1d13bfea9b89a303f12885ee9970a9c638a4f4a558d90c68e26607318` |
| Combined source distribution SHA-256 | `dc8dce754d6151e8218b4224b411603bfbceb4589177debcb1f5fdafd0ab6429` |

## Operator diagnostics source ranges

| Tracked range | Git blob | Verified contract |
| --- | --- | --- |
| `src/simple_ai_trading/assets.py` 1–222 | `d016e4cd18eecfb219ee7c232e6d02f179c571d5` | Normalization and immutable quote lookups preserve asset order and defaults. The comparison covers 187 symbol/quote combinations. |
| `src/simple_ai_trading/reconciliation.py` 166–400 | `5993d2a4c7617fb95963a7afc031c27bc1bd576a` | The quantity validator runs once per report. Unsupported Spot quotes block the exposure comparison with an explicit scope reason. The CLI regression exercises the normal report publication path. |
| `src/simple_ai_trading/dashboard.py` 82–129 | `6c158c2530c0e901fbb3fc4e2eafa88fcf27df17` | A local report receives a preview or a bounded unavailable label. The decoder-failure rehearsal checks the retained file bytes. |
| `src/simple_ai_trading/cli.py` 1353–1381 | `b460f27995cd9e0aae6efde22ad7c9089e07dc73` | The menu gathers only the displayed report summaries in newest-first order. |
| `src/simple_ai_trading/api_budget_cli.py` 21–164 | `06979029ad0d3d4d61cb73b3d9e14ce03318b449` | Cached-only reports stay local. Explicit refresh skips cache loading. Automatic refresh retains its prior fallback policy. |
| `src/simple_ai_trading/market_store.py` 2120–2152 | `d326ead2d871e369486083ea9098bc8ca3332d2a` | Unavailable or undecodable newest budget data returns no sample. The read-only regression retains the original SQLite payloads. |

[Symbol verification](#share-the-supported-symbol-registry) · [Scope verification](#report-an-unsupported-spot-reconciliation-scope) · [Dashboard verification](#read-only-visible-dashboard-reports) · [Budget verification](#preserve-an-unreadable-api-budget-snapshot)

## Normalize saved market spelling

Runtime construction trims surrounding whitespace before resolving the
saved market name. The case-insensitive Spot and futures values match
the ordinary operator controls. A blank value uses the existing Spot
default. An unrecognized nonempty value stays available for the
existing downstream admission checks.

Save mixed-case Spot and futures values with whitespace, a blank
value and an unrecognized value. Open each local profile and compare
its loaded market and original JSON bytes. The previous constructor
failed three of these four cases.
[Profile settings verification](#normalize-merged-runtime-profiles-in-one-pass)

## Read selected market series from one snapshot

The data-health command holds one read-only SQLite snapshot through
symbol discovery, candle coverage and associated archive checks.
Explicit symbols are deduplicated by normalized spelling while
preserving first occurrence order.

1. Seed BTCUSDC and ETHUSDC with one candle each in a synthetic
   WAL database. Start the health report and commit an ETHUSDC row
   from a separate writer after the BTCUSDC result is read.
2. Verify the report contains both original one-row results. Verify
   the writer's committed count is two after the report returns.
3. Repeat with explicit symbols containing a repeated case variant.
   Check the report contains each selected series once.

The previous command mixed the two SQLite views during implicit
discovery. An explicit list with a duplicate also reported the same
series twice. Both regression cases pass using the shared read view.
[SQLite snapshot evidence](research.md#consistent-status-reads-during-a-writer-commit)

## Track the position mode once per USD-M symbol

Account quantity validation tracks one-way or hedge mode once per
futures symbol. Spot validation counts unique asset rows and
checks free and locked quantities. Futures validation keeps LONG
and SHORT separate and rejects mixed one-way and hedge rows with
the existing reason code.

All 4,467 ordered Spot and futures observations returned the same
validation results. Across five CPU samples of 120 snapshots with
250 rows each, median Spot validation time went from 49.929 ms to
46.050 ms. Median futures time went from 52.863 ms to 51.245 ms.

The combined profile, market-health and account scope passed 148
cases each on source Python 3.13, locked Python 3.11 and installed
Python 3.14. All 16 changed executable lines had coverage. The wheel
and source distribution agreed on 617 application modules.

| Verification artifact | Digest |
| --- | --- |
| Runtime types Git blob | `07efd98f3dc1248f264d7109a197d8e9ead5cfb5` |
| Market health CLI Git blob | `8bb13dd6d3420b895e58918b3766f01d8f2e61c7` |
| Account quantity validation Git blob | `dd4c33faa5789f7f550142c69a2eb321c80491f2` |
| Market spelling baseline JUnit SHA-256 | `0a8fd7a74037e94a922728b7177dd85c42efcef25600ecfe7aebd05731cf9ffb` |
| Market snapshot baseline JUnit SHA-256 | `b36ca4b79dacd592f14c723bd9c07b7ee3fb8bda6084c35ecd735601e5b4fe28` |
| Ordered account parity SHA-256 | `3d698d718a328202ac9fcd3f79e8e9424a37f119600c4ae4ba9c8ab04948d49c` |
| Combined source JUnit SHA-256 | `963dc49cfde0399a97cd04fd299d1397ec031d6fe7627fc8866ca72cc1ac8430` |
| Combined locked JUnit SHA-256 | `4cd1f45b4104049b337136f66dfd432ce6fefe849e4eefbf6e4d72ffe9abb02f` |
| Combined installed JUnit SHA-256 | `9e5b6cd095a7ac7ffbb5fd98624dc7e3608268919ef307182032c0515739990c` |
| Combined wheel SHA-256 | `b0efabfbb33af0aca43f6d209449faee65e0167606b8559e2a31f968564fab7d` |
| Combined source distribution SHA-256 | `343a7caff13397f618efeb4127eb8590f5dec12054e59a5e26fc816ba76e6dfb` |

## Decode retained market observations at one boundary

Ordinary market snapshots and API budget snapshots use a shared
SQLite JSON decoder. Raw market responses retain mapping or list
payloads. Budget rows retain mapping payloads. An undecodable newest
row is unavailable and remains in the original database for review.

1. Insert two raw observations and damage the newest JSON value.
   Open the database in read-only mode and confirm the newest read is
   unavailable. Check both retained payloads.
2. Repeat through cached-only API budget reporting. Confirm the budget
   output remains empty while the old and damaged rows remain available.
3. Run the installed module's data-health and cached-only budget commands
   from an isolated directory. Check the reported distinct symbols and
   compare database bytes before and after both commands.

The previous raw snapshot reader raised a JSON decoding error on the
first case. The expanded scope passed 219 cases each on source Python
3.13, locked Python 3.11 and installed Python 3.14. All 25 changed
executable lines had coverage. The installed entry-point rehearsal
returned BTCUSDC and ETHUSDC once each with one candle per symbol,
returned an empty cached budget and retained the database digest.

| Verification artifact | Digest |
| --- | --- |
| Market store Git blob | `d1aa2f4d505167456bda0b8cf8282fe94393a5c6` |
| Raw snapshot baseline JUnit SHA-256 | `da7f9f0f7cf1977c0052f9e98e1d6e6b2de59850f09254309f5194068ffc9631` |
| Expanded source JUnit SHA-256 | `a74368b2d3bb01fddf83bde67c3cde8529097b8a906590ddbabaa30317c004d4` |
| Expanded locked JUnit SHA-256 | `18a4fbd1701b441bd2b7a095af107106e8a109e03b30db26114035113396330d` |
| Expanded installed JUnit SHA-256 | `166a29fc76400f48cc8057767964ba58bf7b99a3250e98fae3d9dfe60ff390a3` |
| Installed entry-point receipt SHA-256 | `fcb6df99448f40bb1a6d7d8fbd62f245cd60aa16d61559ca4039a86a6f59878c` |
| Expanded wheel SHA-256 | `311ac31ba99220067981842759d912b7d0b9d854aa15f24496bcadce1cb8fe88` |
| Expanded source distribution SHA-256 | `a0d78a1b9a1ac1d8b34d98d509746e479657fcc0a1eb9143cc9d736cf46aac2d` |

## Market observation source ranges

| Tracked range | Git blob | Verified contract |
| --- | --- | --- |
| `src/simple_ai_trading/types.py` line 158 | `07efd98f3dc1248f264d7109a197d8e9ead5cfb5` | Saved market spelling is normalized before operator selection. Valid and unrecognized values have distinct downstream outcomes. |
| `src/simple_ai_trading/market_health_cli.py` 1–210 | `8bb13dd6d3420b895e58918b3766f01d8f2e61c7` | Discovery, coverage and archive observations share a read snapshot. Two SQLite connections verify a concurrent writer can commit during reporting. |
| `src/simple_ai_trading/binance_account_validation.py` 1–118 | `dd4c33faa5789f7f550142c69a2eb321c80491f2` | Spot and futures validators retain the same reason codes and exposure boundaries. Futures one-way and hedge observations remain distinct. |
| `src/simple_ai_trading/market_store.py` 423–439, 2053–2080, 2136–2163 | `d1aa2f4d505167456bda0b8cf8282fe94393a5c6` | The newest undecodable raw or budget payload produces an unavailable result and retains the original SQLite row. |

[Single-snapshot health](#read-selected-market-series-from-one-snapshot) · [Account validation](#track-the-position-mode-once-per-usd-m-symbol) · [Retained decoding](#decode-retained-market-observations-at-one-boundary)

## Read local JSON exports with a UTF-8 byte order mark

The backtest catalogue, dashboard preview and shared candle reader accept
ordinary UTF-8 and a leading UTF-8 byte order mark. The readers leave the
original files intact and apply their existing report and candle checks.
[Python codec reference](research.md#read-utf-8-signatures-on-local-json-imports)

1. Write a valid report with a UTF-8 byte order mark. Confirm both the local
   catalogue and dashboard preview show its stored metadata.
2. Give the panel and CLI candle readers a marked fixture containing a valid
   OHLCV row and native trade fields. Verify the parsed record and its
   retained bytes. Repeat with malformed rows and check the original
   admission outcomes.

The previous readers rejected the three valid marked inputs.

## Preserve candle and model diagnostics when the decoder stops

The shared candle reader exposes a decoder recursion failure as a value
error, which the local replay commands can report through their ordinary
input handling. The saved model loader reports the same failure as a
`ModelLoadError`. Syntactically malformed model JSON continues to raise
`JSONDecodeError`. The backtest panel uses its neutral baseline and names
the model failure in the report warning.
[Supported decoder behavior](research.md#json-decoder-behavior-across-supported-python-versions)

Inject `RecursionError` at the candle and model decoder calls. Check the
expected exception and its cause. Drive the panel with the unreadable
model and verify the neutral model flag and the operator warning. Keep
the original files for diagnosis. The injected failure makes the test
independent of the supported interpreters' different nesting limits.

## Load feature configuration without feature construction

The strategy configuration and saved model schema share the ordered
feature names, version and selection rules through `feature_contract`.
Existing callers of `features` receive the same objects through its
public imports. Feature preparation keeps the existing index and reads
the same ordered registry.

Start an isolated interpreter that blocks imports of feature construction.
Create the default runtime profile and a strategy with two ordered
features. The previous package failed while importing the base types.
The updated source and installed wheel both passed. Nine fresh process
pairs confirm that configuration loads the feature contract without
loading feature construction or market data. The comparison verifies
the moved selection logic and legacy public import identities.

The combined scope passed 90 cases each on source Python 3.13, locked
Python 3.11 and installed Python 3.14. All 30 changed executable lines
had coverage. The wheel and source distribution agreed on 618 application
modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `7ca51f14ebd7bb7894afca503ab20860498ab452f4303ff6eda3cee403777f9a` |
| Locked JUnit | `04055b8fdfa7a5bd06fc2f956f55d1594b16303d85b9595f98db77838825ec04` |
| Installed JUnit | `0810083845cfc6136f65d0bb3050cc06f910f61241c3057c76e8838d5f72f3cb` |
| Previous configuration import JUnit | `a0cdead221a1c8f5863b6ad598f1383fba938f28b99649d04993016677651d42` |
| Isolated configuration import receipt | `c7f93975d5158753d1e613b53d37f49bfab485b543dba9383b75081f44e54e3f` |
| Wheel | `87965bc9d90a43c5ca8ca2c89107b383acbcb535ac69984947e0d061a306cf45` |
| Source distribution | `501c1a9a52f60e105c88d150795bab33cc9a4be634af1d12ec69734e14141fdc` |

## Local JSON and configuration source ranges

| Tracked range | Git blob | Verified contract |
| --- | --- | --- |
| `src/simple_ai_trading/backtest_catalog.py` 38–75 | `23b7694c2d8ad948ad04366288c7d18b176b4f2c` | Catalogue enumeration accepts marked UTF-8 and preserves report metadata. |
| `src/simple_ai_trading/dashboard.py` 105–129 | `60745f5d1458143ce33a7836fdc4696e8f831c76` | Marked reports receive the ordinary artifact preview. Unreadable inputs retain a bounded label. |
| `src/simple_ai_trading/market_data.py` 150–174 | `2b78268c0b1bb060fb72213f7ee5c8060f5eddc0` | Both candle readers accept marked UTF-8 and report decoder recursion as a value error. |
| `src/simple_ai_trading/model.py` 3942–3973 | `f703c043cd9a7f7233283597223a79d9fb64bf96` | Decoder recursion and invalid UTF-8 are typed model failures. Invalid syntax retains its parser exception. |
| `src/simple_ai_trading/feature_contract.py` 1–53 | `207d411a2045f9faf13c06827f2ab3cd3f12c471` | The ordered registry and version keep their existing values. Selection retains order, deduplication and invalid-input errors. |
| `src/simple_ai_trading/features.py` 17–23 | `93225bb098bef352521011be7cc10d619b7dd654` | Existing public feature registry imports reference the same objects. |
| `src/simple_ai_trading/config.py` line 18 | `d8ea7cf9c4a902452ea7c5364fc201ae328229b4` | Saved settings import the lightweight selection function. |
| `src/simple_ai_trading/types.py` line 26 | `30bd9df2b4f55351b73026d8cfff47da5f984744` | Runtime and strategy types use the lightweight feature registry. |

## Qualify displayed metadata before formatting retained reports

The dashboard formats scalar command, time, symbol and market fields.
A selected object or array receives an invalid metadata label. The
backtest catalogue skips a report with an object or array in its tag,
interval or market field and keeps the other listings accessible.

The previous implementation failed nine focused cases. On Python
3.14.10, a synthetic value nested 20,000 levels produced 40,049
characters in one preview and 40,004 in one catalogue tag. The
updated dashboard returned its 32-character diagnostic. The
catalogue retained the neighboring valid report. A separate report
with the same deeply nested value in an unrelated field remained
readable. All original bytes kept their digest.

## Preserve exact UTC milliseconds in the report catalogue

The catalogue adds the stored millisecond value to the UTC epoch.
Integer clocks retain their millisecond value at the limits of the
supported calendar. Legacy fractional values retain their supported
subsecond precision and the timestamp keeps its UTC offset notation.
[Python datetime evidence](research.md#exact-utc-evidence-clocks)

Verify epoch-adjacent clocks, a recent timestamp, a fractional
millisecond and bounded timestamps in years 1 and 9999. The previous
float-seconds conversion shifted both distant clocks. The original
report payloads remain available for review.

## Keep the panel available when an optional model cannot be read

The panel uses its neutral baseline after an operating-system read
failure for an explicitly selected optional model. It retains the
selected path and sets `model_loaded` to false. The command warns the
operator before displaying the report. Candle and report I/O still
follow the ordinary command failure path.

Point the installed command at a directory in place of a model.
Confirm the report is emitted, the warning names the requested path,
and the original directory and its files stay intact. The old panel
raised `IsADirectoryError` on this fixture. The installed command
published a neutral report using 38 feature rows.
[Decoder failure rehearsal](#preserve-candle-and-model-diagnostics-when-the-decoder-stops)

## Stream completed test cases into the CI summary

The CI summary consumes complete test case elements and discards
each processed subtree. Counts, failure groups and the digest of
exact case identities stay byte-identical. The failure digest
still sorts every failed identity before hashing.
[Python incremental XML evidence](research.md#read-complete-test-cases-incrementally)

Rehearse the summary on the retained 12,878-case CPU report.
On source Python 3.13, seven alternating samples measured median
peak traced allocations of 7,451,577 bytes before the change and
148,369 bytes afterward. Locked Python 3.11 and Python 3.14 emitted
the exact same console JSON and report file as the preceding tool.

## Require finite numbers in saved API budget samples

An API budget snapshot writer rejects nonfinite amounts before
opening the database. When the newest retained budget contains
nonfinite constants or a float outside the finite range, cached-only
reporting returns its empty result. The original row stays available
for reconciliation. Raw provider observations retain their existing
decoding policy.
[Python JSON number handling](https://docs.python.org/3.14/library/json.html#infinite-and-nan-number-values)

Write a usable prior budget. Insert the newest budget and substitute
a retained NaN, negative infinity, or `1e400` value at the SQLite
boundary. Verify the cached-only command returns an empty object and
both rows retain their original values. Attempt a new nonfinite
write on an unopened file and verify it raises before creating the
database. Follow with a finite sample and confirm it round-trips.

The combined scope passed 63 cases each on source Python 3.13 and
locked Python 3.11, and 61 application cases on installed Python
3.14. All 35 changed executable application and tool lines had
coverage. The source distribution and wheel agreed on 618 modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f9b459789116adefef294f12bea59cb820b26bf9c83a6e7f2c67ab760907e2f8` |
| Locked JUnit | `516bd6e1824027b4591e2cdd2fe3459ea6e0f045c380e0c4243365c9b5ba8c92` |
| Installed JUnit | `a2e57501805dda68898cbcecdb5bb862dc58df53d5a1bdc1b930e694fc28c52d` |
| Installed directory-as-model rehearsal | `35d0df390a215e2979ea9e0cf21a7670cf14fd46676303ad32fac96f038f435a` |
| Python 3.14 nested report rehearsal | `33514395f50c7a3445f86c0f94c308f1ae09f4ae0d836ed4dd4f00e0cd7e9d7f` |
| Streaming summary receipt | `dfe105036342d54e312181c11ada239e62d80198419b4fa84de5dd1ae051bbc8` |
| Byte-identical CI summary | `926088cea0c7785e31f47b86028a81b6d2cbb1327412435e62e7b0975cced454` |
| Previous API budget behavior JUnit | `003456205b4f4a547a685a67be448d32fecd14edb1ff035afe447eb3e33b96f2` |
| Installed cached-only budget rehearsal | `6c51ede4ba037ff748d47aa7d27920db6ebc1571db4516241df1bfc9857fc189` |
| Wheel | `8cc195f8bc504bdd4035aaa5622379e5cd25948f8d64fad541c318e6c333ab5c` |
| Source distribution | `5375ea8115995d8974a7298fda24f0bd8af7c436b6b4216853d1226d02cf5a0d` |

## Report metadata and budget source ranges

| Tracked range | Git blob | Verified contract |
| --- | --- | --- |
| `src/simple_ai_trading/dashboard.py` 105–134 | `ada0ead5e08ba2830b827919d0eb3c3a8efb87e7` | The preview labels invalid selected metadata before interpolating a display field. |
| `src/simple_ai_trading/backtest_catalog.py` 10–82 | `5d36bf159fd10b4e3e0a5884572736acb9274791` | Listings retain exact UTC milliseconds and skip invalid metadata independently per report. |
| `src/simple_ai_trading/backtest_panel.py` 236–284 | `4bac2d920a3376d4bc6fb744e78e2dbca9a4e7c9` | The optional model reader returns a neutral fallback after an I/O failure and retains the selected path. |
| `tools/summarize_pytest_results.py` 18–77 | `61cb976790c2784056ca5d73de66a0ee28634e09` | Complete cases contribute identical counts and digests while their XML subtrees are released. |
| `src/simple_ai_trading/market_store.py` 423–467, 2123–2192 | `9fca1e1da67311ed93bad785d56c1504167dedf8` | Budget admissions require finite JSON. The read-only diagnostic retains damaged original evidence. |

## Reuse serialized API budget counters

The budget export serializes each rate window once and uses those
measured fields for its compact summary. A typed retry response can
return its delay before serializing the counters for that summary.
The exact remaining-ratio comparison, original window order and
first equal-ratio match stay intact.

Compare typed and mapping-based summaries, text reports, JSON and
startup decisions. Include missing amounts, equal capacities, large
exact counters, retry delays and empty reports. The 504 synthetic cases
matched. A 12-window export reduced the serialization count from 24
to 12. A standalone retry summary reduced it from 12 to zero. Across
seven samples of 120 exports, median CPU time fell from 8.201 ms to
4.762 ms.

## Preserve canonical review prompts with one validation

Prompt construction validates the request while building its numeric
projection. The fixed anonymized feature digest is computed once.
Request and decision fingerprints use the validation performed during
canonical serialization.

The 30 synthetic non-market prompt pairs were byte-identical across
all three risk profiles. Validation and hash calls each went from
60 to 30. Seven samples of 60 prompt pairs measured median CPU time
of 41.310 ms before the change and 20.186 ms afterward. Ten request
and three decision fingerprints matched exactly. The fingerprint
probe reduced its validation calls from 26 to 13. Invalid inputs
retained their validation errors.
[Existing token and prompt admission](#base-runtime-for-fresh-round-74-review-and-token-evidence)

## Qualify native intervals before opening market health

The local health command validates the market and its native candle
interval before acquiring a SQLite read snapshot. A one-second Spot
series can qualify. A saved unknown market or a USD-M one-second
query reports the input error before examining the stored data.
[Existing interval contract](../../2026-12-04/market-coverage-evidence/review.md#estimate-backtest-candles-at-the-native-cadence)

Seed the same candle time in separate Spot and futures series using
`1s`. Confirm Spot produces a qualifying report, futures returns
status two with the interval error, and the database retains its
digest. Try an unrecognized saved market with a missing SQLite path.
The previous code qualified the synthetic futures entry and treated
the invalid saved market as an unavailable database.

## Read the model blueprint in the base installation

The installed command uses its metadata module directly. The legacy
CLI delegates through the same validation and reporting function.
JSON and text keep their existing selection rules and output.
The text command reads the typed records for its family and risk
sections without serializing the full blueprint.

Block the general CLI and numerical modules in a fresh interpreter.
Request implemented model metadata for the regular risk profile in
text and JSON, and check the exact output. The previous route stopped
during its import of the general CLI. A separate check preserves the
legacy handler's invalid selection diagnostic and the standalone
handler's invalid metadata diagnostic.

Compare text and JSON output for the three risk levels, aliases, an
open filter and an invalid filter. All 20 cases matched. The default
text render went from 60 record serializations to zero. Seven samples
of 90 renders measured median CPU time of 10.550 ms and 0.661 ms,
respectively.

The combined scope passed 73 cases each on source Python 3.13,
locked Python 3.11 and installed Python 3.14. All 40 changed
executable application lines had coverage. The wheel and source
distribution agreed on 618 application modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f349ff96065898f542edebd9134f685d974a7cd383e41bc70d887f7f120db36e` |
| Locked JUnit | `102cf26612044912756b9748c898c74322a06f9f40880aa18f205f877123d8f8` |
| Installed JUnit | `ff28d0367890f2bdf3a13d825008ae5f77c67e6bf55d2d468d2dfd25d36cd6e5` |
| Budget export parity receipt | `fb08dc7a484a8f52fc38db625e6268c9e706ef5b22b51ff040ddd21459a7b091` |
| Review prompt parity receipt | `1fd07b6cd6290561e34fb3191e45bf7fb097d5ed1a866da123cbe9d89f21dfbb` |
| Request and decision fingerprint receipt | `952ed21a9eb5a97cb7b242eb73ac47ae4626d5465541b724a22ea58b8ba25003` |
| Previous market health JUnit | `40f87c556ba40837272e13af42be8012a7e6e51d3d213e902f06ed79661d9d2b` |
| Previous blueprint dispatch JUnit | `c5b99fe4b2ae6b4d19946c9375997b528a62a5bb6e7b3a7f8a44059bd52ea913` |
| Blueprint rendering parity receipt | `1b253d9f92b77af3f45ff456281e9316a7a4b9396e31c73fc7357a60af1f6c88` |
| Wheel | `8b21da3e17f2064f1a6da78186b5b1c9d2555c756fe082a5b0491d7b0e31a968` |
| Source distribution | `86cba2cff2120a1d37f3292eba2883783786396d6ef71b1693195d9a40374ef2` |

## Budget prompt and diagnostic source ranges

| Tracked range | Git blob | Verified contract |
| --- | --- | --- |
| `src/simple_ai_trading/api_budget.py` 31–95, 266–335 | `ac77ecc99dfaf2df90a4bf33ccf99004cefd1582` | Compact rendering reuses the measured counters and keeps the established order and exact ratio. |
| `src/simple_ai_trading/impact_absorption_ai_protocol.py` 130–134, 472–493, 708–738, 928–950, 993–1062 | `01dd60a1a51e69754336944cd581060042c669fb` | Prompt bytes and canonical request and decision fingerprints remain identical across the synthetic support matrix. |
| `src/simple_ai_trading/market_health_cli.py` 24–78 | `84bdaea2a86e1e667c6b5faa69959652192ccb1d` | Native market and interval checks precede the SQLite read. |
| `src/simple_ai_trading/entrypoint.py` 37–49 | `c1c1db493e2feabe1e309ed121c121eebe014988` | Installed blueprint dispatch resolves the local metadata handler. |
| `src/simple_ai_trading/cli.py` 13845–13856 | `7002a8eb864ab7a14310e5ce1da1f33435f9740b` | Legacy callers retain their wrapper and receive the same command exit status. |
| `src/simple_ai_trading/model_blueprint.py` 982–1115, 1194–1218 | `cc39bf2249abdf3f2d8b76e0382e58a4a92bcbbc` | The selected text and JSON follow the same metadata contract with exact output parity. |

## Reject duplicate fields in cached API budgets

The saved budget reader requires unique field names in each JSON object.
A repeated observation clock or a repeated nested counter makes the
newest sample unavailable. Cached-only output remains empty, and the
database retains both the good prior sample and the damaged latest row.
[Python JSON object-name handling](https://docs.python.org/3.14/library/json.html#repeated-names-within-an-object)

Store a valid prior budget and replace the newest row with a document
containing two observation clocks. Repeat with two remaining counters
in one line. The previous decoder used the last value in each case.
The current command reports no cached sample and preserves both
retained SQLite payloads.
[Finite budget admission](#require-finite-numbers-in-saved-api-budget-samples)

## Accept the UTF-8 signature on saved model files

The saved-model loader accepts UTF-8 with an optional leading byte
order mark. It applies the existing version, dimension and signature
checks to the decoded payload. The original artifact and its bytes
stay intact.
[Python UTF-8 signature evidence](research.md#read-utf-8-signatures-on-local-json-imports)

Open the same legacy model with ordinary UTF-8 and a UTF-8 signature.
Confirm both paths retain the exact legacy defaults. Repeat with an
invalid UTF-8 file and invalid JSON syntax to check their distinct
exceptions. The previous decoder rejected a valid marked model.

## Inventory public function contracts by tracked path

The review inventory can count publicly named application functions and
direct methods of public top-level classes. It reports missing docstrings,
argument sections and annotated return or yield sections by module.
The opt-in TSV fields share the original parsed syntax tree and recorded
source identities. On `bef3e110`, all 611 per-module records matched the
previous release inventory. The default inventory continues to emit its
established fields.
[Function contract example](../../../../CONTRIBUTING.md#function-contract-example)

Produce a separate inventory for each reviewed revision. Compare its
path counts, then inspect the affected callers, argument units,
persistence, errors and results. Record the verified contracts and
their source ranges in the review.

## Retry a review inventory after an incomplete write

The inventory encodes the TSV and JSON summary before writing either
artifact. If creating or writing the second file fails, it removes the
files created by that attempt. An error during removal is included with
the original failure. Exclusive file creation preserves existing
evidence files.

Inject an output error while creating the summary. Confirm the partial
TSV is removed, then repeat the same command with writable storage.
Inject a cleanup error during a separate run and verify the error
retains both the original failure and the cleanup detail. The previous
command left the partial TSV in place after the write failure.

The combined scope passed 97 cases each on source Python 3.13 and locked
Python 3.11, and 88 application cases on installed Python 3.14. All 55
changed executable application and tool lines had coverage. The source
distribution and wheel agreed on 618 application modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a0d64364c8bd7f656e2e9f92291a4ff2b62f32d383b504c4ae51495657486ebb` |
| Locked JUnit | `7d3867b602c3625d379ac071c05f2996b675036f6c42d9882f69753ad417244e` |
| Installed JUnit | `d7835c6537d30dbe2a33cdefede2821f16fac2853542484848df03c6f7488561` |
| Per-module inventory parity | `bcfcee07c8bb1d41cb86c989d243d2a4344c87b21a4b2a3dfbba5b3344893928` |
| Previous receipt failure JUnit | `cdf8a8fa3247fc6ebe35233952a4ec8032e7a4bc79005e42552bf4a3f4092d06` |
| Previous duplicate budget fields JUnit | `50349a6b493339c9adb722803d4bb3ea739c93dd6312387454f706d741bd4a02` |
| Previous UTF-8 model signature JUnit | `c32de03dfe2d09ffc25599c1bbc453c4a8aa554b1cff38d744a63ab1701d94cc` |
| Wheel | `c4baae4b13134e6909dc27963efed29082a59c6a02042ba497764033c802cfb8` |
| Source distribution | `185a1bf70d34cf76c811cbd2f41c71990cf4aeddb5e4da8278a9bd18ac339894` |

## Saved JSON and source inventory ranges

| Tracked range | Git blob | Verified contract |
| --- | --- | --- |
| `src/simple_ai_trading/market_store.py` 423–483, 2185–2211 | `a4a91671fa7b157b239cc01b04674efa48ee7fe6` | Cached budgets require a finite object with unique field names. The original stored responses remain available. |
| `src/simple_ai_trading/model.py` 3942–3974 | `74f78a2172924756b26d41e28aeccb1597d2e19d` | UTF-8 model admission allows a leading byte order mark and preserves model checks. |
| `tools/inventory_review_surface.py` 27–267 | `36afb10ced7a1bb25fbdd8872532420ab2b0b484` | Optional function counts follow the previous scope. The writer preserves complete receipts and cleans up files created by a failed attempt. |

## Validate saved market settings before observation and sync

The standalone API budget command normalizes its requested or saved
market before reading the SQLite cache or refreshing public counters.
An unknown saved market returns status two and identifies the invalid
value. The pre-existing cached-only and refresh conflict is still
reported before loading runtime settings.

Data sync checks the selected market and native interval before building
a foreground client or spawning a detached worker. Its validated runtime
and series reach the same sync function in both modes. A detached
invocation keeps the same omitted and explicit command-line flags.

Exercise a saved unknown market and a USD-M one-second interval with a
temporary configuration. In both execution modes, verify exit status
two, the diagnostic, zero client or child calls and no change to the
existing marker file. Confirm a normal Spot invocation still delegates
with its existing window and path inputs.
[Native input contract](../../2026-12-04/market-coverage-evidence/review.md#estimate-backtest-candles-at-the-native-cadence)

## Require unique model fields before evaluating the artifact

Each JSON object in a saved model requires unique field names.
Repeated input dimensions, feature versions or nested settings could
otherwise silently select a later value. The model loader reports a
typed load failure and leaves the local artifact unchanged. A valid
leading UTF-8 signature, existing feature checks and the optional
model fallback remain part of the same decode boundary.

Save a model that contains a duplicate feature field and repeat with
a duplicate nested value. Verify the exact failure and the input
digest. The previous loader used the object member that appeared last.
The backtest panel falls back to its neutral baseline when this model
cannot be admitted.
[Python JSON object names](https://docs.python.org/3.14/library/json.html#repeated-names-within-an-object)

## Report reconciliation output failures without replacing data

The reconciliation command assembles the JSON response once when it
needs an artifact or JSON output. If the atomic report replacement
fails, the command reports the filesystem error and returns status
two. It leaves the previous report intact and emits no success
output. The underlying operation remains an observation and preserves
the retained position bytes through this failure path.

Provide a synthetic paper position and a read-only client result.
Inject a same-directory replacement failure after writing the new
temporary file. Verify exit status two, the stderr reason, empty
stdout, unchanged output and position files, and cleanup of the
temporary file.
[Same-directory publication contract](research.md#same-directory-file-publication)

## Standardize operator function contracts

The public wrappers for risk, autonomous execution, comparison and
candidate observation now describe parsed arguments, optional runtime
and client injection, and exit statuses. The model blueprint describes
its metadata selections, risk lookups and output fields. The terminal
form, menu, log and blocking callback interfaces document their
inputs and observable returns. Terminal callbacks preserve their
provided argument and return types through the blocking call.
[Function contract example](../../../../CONTRIBUTING.md#function-contract-example)

## Preserve terminal snapshot and command diagnostics

The preview tries the measured width first. If a legacy callback
cannot accept the width, it can still supply a zero-argument snapshot.
For a callback whose signature accepts the width, an internal
`TypeError` propagates from the original call. The ordinary width-aware
path avoids signature inspection.

The command activity log retains captured output before an exception.
A worker callback that prints to both streams and then raises now
displays those lines in order, followed by the failure. The console
keeps its existing failure status and refreshes the dashboard.

Use a width-aware preview that raises on its first call and would
succeed on a second call. Verify one invocation and the original
error. Run the legacy no-argument case separately. For command output,
raise inside a synthetic worker after writing both streams. Verify
their exact log order, the error status and the refreshed preview.
[Primary documentation](research.md#terminal-callback-arity-and-command-output)

## Keep downloader output separate from SQLite storage

A detached sync reserves distinct log and PID files before opening a
log or starting the child. It checks normalized paths, symlinks and
existing filesystem identities. The database's rollback journal, WAL
and shared-memory names are also reserved when those files do not
yet exist.

Exercise direct paths, a parent-directory alias, a symlink and a
hard link to the same SQLite fixture through both output arguments.
Verify exit status two, the path diagnostic, the original database
bytes and no child call. Repeat with all three companion names
before SQLite creates them. Confirm that ordinary launches still
publish the PID and preserve their child arguments.
[SQLite companion files](research.md#sqlite-path-identity-and-companion-files)

The combined scope passed 180 cases each on source Python 3.13,
locked Python 3.11 and installed Python 3.14. All 58 changed
executable application lines had coverage. The source distribution
and wheel agreed on all 618 application modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e7742baf2df5e59afd995ce5b9bb6753f39f2a335ece430eb62bf237e853786e` |
| Locked JUnit | `b50d43d2734292d747295b205bf02335b08bbcc83fff015b53a653ef5a53fb67` |
| Installed JUnit | `675041e5ffb1eb3c28237b2cf589904ec1b013e5706279d1dac66981de746f19` |
| Previous terminal snapshot failure JUnit | `89c71bcd3e591544607241b20e69a89e5af71dd4bf9919af28da52599719df49` |
| Previous terminal diagnostic failure JUnit | `c7a8738054eb2a7c16f8cf51d7223ed8f3e4704fe5e2a7aed8d9acba18f8ad3d` |
| Previous reconciliation publication failure JUnit | `54943987d6a8568988f3001fe76a9b44101b73b812caa0e541a6c5672a0b2981` |
| Previous database path failure JUnit | `d75aa4ec293bb8ffda8e37283dfce99f5f9626a64b34a2da0f4efa52408dabec` |
| Previous SQLite companion path failure JUnit | `dd06c6c53bf66711a165ebe81bee49ef3cff88a5a84a857d57a2f626a1e3c4d1` |
| Wheel | `a14d4fb40ba2b869db5cc88460e4f777e2706f2ab095f247239233fa3f838c49` |
| Source distribution | `8124e18cb425a7740f317cf25943cc5f68cab45a9724fca42b83ccaf460b5e26` |

## Runtime and terminal source ranges

| Tracked range | Git blob | Verified contract |
| --- | --- | --- |
| `src/simple_ai_trading/api_budget_cli.py` 100–131 | `0340339221ea90100c696cd6765cfbddbc792ebf` | Normalize the saved or requested market before reading or refreshing a sample. |
| `src/simple_ai_trading/autonomous_operator_cli.py` 472–484 | `ad6a52b615390690619a8430293385768c02f802` | Document the paper recovery inspection or application result. |
| `src/simple_ai_trading/cli.py` 4235–4336, 5356–5390, 13846–13869, 14984–15024 | `4a29b1a48ff6b221886f5b9f4cc481f38662ebe1` | Document legacy command wrappers and return a diagnostic on report publication failure. |
| `src/simple_ai_trading/data_workflows.py` 73–176, 259–298 | `dac5b57f3aff2d609e8ebbd71b6a7c1789ea7232` | Qualify the series and output paths before client construction or detached launch. |
| `src/simple_ai_trading/model.py` 3942–3991 | `bdf759629af98f581573d65c2062fc2eda10f131` | Reject repeated JSON fields while preserving typed decoding and model validation. |
| `src/simple_ai_trading/model_blueprint.py` 29–98, 1022–1051, 1147–1158 | `ccd4ed4fe6ae576745a2d835ca0ae0549c42b34a` | Describe typed metadata fields, selections and validation results. |
| `src/simple_ai_trading/risk_workflows.py` 21–37 | `6675e25d0e75f0c862f187044cef789695af00f2` | Describe the runtime and risk policy arguments and command status. |
| `src/simple_ai_trading/tui.py` 21–51, 536–627, 1105–1125, 1202–1235, 1413–1438 | `3c3c915db325c2ca0676e914a5c772e960538d49` | Keep compatible callback arity, error visibility and captured command diagnostics. |

## Stabilize the hosted transport deadline check

The Windows job at `d3f0449d` built the portable candidate and
passed terminal and owned-order recovery checks. A transport GET
test in the final regression step compared the remaining phase
budget against the full 1.25 seconds. The monotonic clock advanced
between starting the deadline and preparing the request, producing
a slightly smaller remaining budget.

The exact phase check now holds the test clock fixed. The existing
separate deadline test still verifies the caller's shorter deadline
and rejection of an expired request. All four cases passed on
source Python 3.13 and locked Python 3.11. The transport continues
to use the actual remaining time in application runs.
[Hosted Windows observation](https://github.com/strmt7/simple_ai_trading/actions/runs/47453076090/job/145463478447)

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `6d2c5a75b7faa981a061419770978821c5cb07ddd4b4022aa2cc3d33c452a11d` |
| Locked JUnit | `c8fd6fcdeb1465c1d6b9e7b34c3c9cf3793817b7e7f963de05ba624946259bdf` |

## Keep one owner for staging file descriptors

The atomic byte and JSON writers share the temporary file lifecycle.
The filesystem descriptor stays under the staging helper's ownership
through stream creation and writing. It is closed before changing
permissions or publishing the file. The original write error retains
an additional diagnostic when its temporary file cannot be removed.

Force stream creation to fail after allocating a temporary descriptor.
For both writers, verify the descriptor is closed, the previous
destination bytes remain and the temporary file is removed. Repeat
with an unlink failure and check that the original error and cleanup
detail both survive. The earlier writers leaked the descriptor when
stream creation failed. The byte writer still flushes and syncs data
before replacement.
[Python descriptor ownership](research.md#own-the-temporary-file-descriptor-through-stream-creation)

## Qualify reconciliation arguments before reading account data

The command compares report destinations against the selected profile's
position files, legacy state, paper journal, execution storage and
runtime control files. It detects an overlapping name, symlink or
hard link and returns status two before loading account configuration.
The data sync and reconciliation commands share the same filesystem
identity and SQLite companion path helpers.

The comparison threshold is finite and nonnegative in base-asset units.
The CLI rejects invalid input before requesting an account snapshot and
uses the same validator as the library. The comparison loop reuses the
normalized number. Invalid input leaves any earlier report intact.

Exercise direct destinations and hard links to each tested profile
input, including the SQLite companions. Check no account access,
unchanged contents and a reason on stderr. Repeat for negative,
NaN, infinite, Boolean and out-of-range thresholds. The earlier
CLI clamped some invalid inputs and could read the account before
detecting the remaining cases.
[Operator reconciliation guide](../../../LIVE_MARKET_SIMULATION.md)

## Preserve console state through action completion and shutdown

Console teardown cancels and awaits a suspended asynchronous action.
It releases the temporary output capture only while that capture still
owns the stream. This preserves the restored process streams when
Textual finishes its output handling before it dispatches Unmount.

Exercise the real Textual test context and headless app with an
action suspended on an event. Verify the task completes cancellation,
the application drops its task reference and both process streams are
restored. A separate empty-command rehearsal verifies a working
dashboard and refresh, even when there is no command to highlight
or launch.

## Keep one availability result per command refresh

A console refresh uses each action's single availability result for
its label, disabled flag, selection and details. The credential
predicate uses the same loaded profile for validation and environment
checks. Future refreshes and command dispatch can still read current
state.

Test an availability callback that changes on its second invocation.
Verify the first result controls every visible property and the
callback runs once. A separate profile fixture verifies one runtime
read for a validated action, followed by a new read when an action
checks an updated profile. Across 20 stable synthetic layouts, the
selection, prompts, disabled flags and details matched. Callback
invocations fell from 1,167 to 480. Seven samples of 150 refreshes
measured median CPU time of 2.139 ms before and 1.861 ms after.

The terminal module now documents its public methods, constructors
and classes with consistent argument and result sections where
applicable. Adding 74 class and function docstrings preserved the
executable syntax tree.
[Function contract standard](../../../../CONTRIBUTING.md#function-contract-example)

The combined scope passed 198 cases each on source Python 3.13,
locked Python 3.11 and installed Python 3.14. All 144 changed
executable application lines had coverage. The source distribution
and wheel agreed on 618 application modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `99920126fd80e574f8e5907759d3a464d60427ce523b1dfb129d57a4ae6b155e` |
| Locked JUnit | `8ba8470078972aed966572969aab6e15e44becb41609b2dd1622b92647ed3fc1` |
| Installed JUnit | `f3d23ae411f4047dd3a2e5884c22f6e098edd151e12da6df240c20e267172646` |
| Previous staging descriptor failure JUnit | `9922168c0b9679a9d51e8f187610653153a7d6a177290641b2a1a35bdf09d946` |
| Previous reconciliation overwrite JUnit | `2c65d0cf9aa3f9c3fa8c08a472c7039b1aa494a91416af570e33003924d932a6` |
| Previous terminal shutdown failures JUnit | `25fd6f2b4721d9e3a0d3a603f2007c66aa14f90da7965ec438267e4b2564cc52` |
| Previous tolerance failures JUnit | `043b6869362e509cebd11c46fc390435f25dc786ff281610c02b8403e4a66da5` |
| Previous empty command list failure JUnit | `a45ace427f12cc68a50c9d60b2bd258d815aa641c91952875976e8616fd59bee` |
| Previous refresh and profile read failures JUnit | `985ecabc2c4591cce09c97fc50ce9444c2907da1fff7c0ae93b01eaaab713cd6` |
| Terminal refresh parity and callback counts | `20f1efedc954bdbd4a8f277b7a49c66f155d2db9af1da3271ee151031da2deaa` |
| Terminal docstring parity receipt | `8183771941fbda6f46dc83bcc1b0706ef038b1ff57136f42052fa8acd316c00b` |
| Wheel | `0df7bd31155dcc6eee700a00a71d8238bc882e45868e5619695bfd4478450f95` |
| Source distribution | `e628447c8e977b1aecb6e53567d4e073e1c19162a6d238a697f06a1b1551716b` |

## Storage and console source ranges

| Tracked range | Git blob | Verified contract |
| --- | --- | --- |
| `src/simple_ai_trading/cli.py` 1982–2030, 4280–4354 | `b5d95e65ca19da56591276186c6ff03912c3ef6a` | Read one runtime per availability check and admit report paths and thresholds before requesting the account. |
| `src/simple_ai_trading/data_workflows.py` 23–33, 108–170 | `8d0437c00eeabdc1bb83104e76896884bc884fc1` | Reuse shared identity and database companion paths for detached sync. |
| `src/simple_ai_trading/reconciliation.py` 85–129, 277–323, 382–392 | `d6541414e24c7f35b7c2bfb454ac219f2dcbd958` | Reserve profile storage and apply one finite base quantity threshold to all comparisons. |
| `src/simple_ai_trading/storage.py` 17–55, 65–152 | `27a481ec4454d8667c630a2994e41a4e3d44a7b7` | Manage the destination identity, staging descriptor, replacement and failure cleanup. |
| `src/simple_ai_trading/tui.py` 27–768, 1099–1692 | `eab04e43c5b07ed622e0fa2ca82cb38bfa5c2695` | Describe and verify dialogs, availability and action lifetime in the terminal console. |

## Reject unusable futures leverage overrides

The risk command validates an explicit futures leverage before
building its local policy report. The override must be finite and
at least one. A malformed override returns status two and identifies
the invalid setting on stderr. The policy still applies its configured
limit when it evaluates a valid override.

Exercise zero, negative, NaN, infinite, Boolean and out-of-range
values. Verify the command exits before asking the policy builder
to run. Exercise a valid override and the separate paper or live
mode checks.

## Distinguish exact zero balances from numerical underflow

The account validator admits finite observations in representable
quantity units. When a decimal string converts to zero, it checks
the original value before accepting zero evidence. This rejects a
nonzero value that underflowed and a decimal exponent that cannot
be parsed. Exact zero remains available for signed-position and
wallet comparisons.

Supply both signs of an underflowed quantity and an invalid decimal
scale to the Spot balance, futures position and futures wallet
validators. Confirm each context reports its existing invalid
quantity reason. Verify signed zero and a zero with a small exponent
remain valid.
[Python decimal evidence](research.md#verify-the-numeric-origin-of-zero-quantities)

## Close the public client after an API budget refresh

Explicit and automatic refreshes acquire a public market client,
observe its counters and close the owned session. The session is
closed after either a successful observation or a request error.
The market downloader uses the same lifetime helper. The cached
route continues to enter through its lightweight handler.

Use a synthetic session that records its close call. Exercise a
successful request and a request that raises. Verify one observation
and one close in each case, with a report written only after a
successful observation.

## Give each hosted validation job its own queue

The CI workflow scopes concurrency to the Linux, Windows and locked
wheel jobs individually. Each group remains tied to its ref and
keeps the existing cancellation rule for pull requests. A pending
Windows or wheel job can therefore run independently of an older
Linux integration job.

The queued run at `bdd09e0e` had no jobs while Linux integration at
`d3f0449d` remained active. The structural regression test exercises
all three group names and cancellation expressions. A separate YAML
comparison verified that triggers, permissions and job steps agree
with the preceding workflow.
[Queued CI run](https://github.com/strmt7/simple_ai_trading/actions/runs/47455818559) · [Earlier Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47453076090/job/145463478625)

## Coalesce overlapping terminal connection checks

The console serializes periodic, startup and manual status checks.
A newer request replaces earlier waiting requests. If a new check
arrives during an active one, the earlier result yields to the
latest requested observation. The resulting status line and
availability refresh use that one observation.

Suspend the first check, then schedule one or two more checks.
Verify two provider calls in total, no overlapping calls and a
single update from the latest result. The previous console could
display the older result after displaying the newer one.

The application scope passed 196 cases each on source Python 3.13,
locked Python 3.11 and installed Python 3.14. All 52 changed
executable application lines had coverage. The locked and source
runs also passed four CI workflow contract cases each. Building
the wheel from the retained source distribution produced the
same 618 application modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e034623cfa59404282ff19a33a8ccb12f15454d404e8a11490a3dbc73009076a` |
| Locked JUnit | `c27e16d6b802a86f63b5d28121947e4c9ae2a5464737686611e98f95d3350708` |
| Installed JUnit | `5999f3f74d8b7eed73eeff7ee5759b9958cb52ab8b941b5e9ecd9b9a6bbec668` |
| Workflow source JUnit | `1fbd47fbfd8bb24a45d66de7aaa8a562975598ec5e20c70dc757bbecf4ad5c69` |
| Workflow locked JUnit | `42f54d117ac4065fe047ae8f77f346321ccea0c10383f50baae79a67ec2c9259` |
| Previous explicit leverage JUnit | `cdda1af09d21c187609d620ac14a825bd9e217882d8d3e15b57ffe26e548233c` |
| Previous quantity underflow JUnit | `8ea9b825c31ba57f69804db969f94d8f7bc4cb788e9d7dbe39972cb4ed1178f6` |
| Previous public session lifetime JUnit | `bc22aca98d1a0f518bd376c6633d4f688c7e455c146338016f669d2a0beb8d43` |
| Previous workflow queue JUnit | `39158b0423d94513bdba370a883fe8af8cefba3b1806e05b9e0ee402eb98a9e8` |
| Previous overlapping connection checks JUnit | `bf3860a6bcde7d35d0aadb25582825f4ea478a320acd88c67544da91a77fe9ae` |
| Wheel built from the source distribution | `8108bd47218de73dbee36d72c038345ad124eef8f43010e61842b3c0903f9219` |
| Source distribution | `21413177b7d1d43fe63a612cd3f3fc316eac969702cb499ec0415a52fce42dc4` |

## Numeric, observation and CI source ranges

| Tracked range | Git blob | Verified contract |
| --- | --- | --- |
| `src/simple_ai_trading/api.py` 15–19, 1595–1620 | `1e42c3cc5d90bf7d1676cab44e2853f0eeb86198` | Own and close public market-data sessions through success and failure. |
| `src/simple_ai_trading/api_budget_cli.py` 89–99 | `551cefdbcb0db156ed2475a0b4f8c446bceb612b` | Release the public client after observing the new budget. |
| `src/simple_ai_trading/binance_account_validation.py` 5–25 | `bfd1c4e1bc0ada51077703fb80d578505ecc983b` | Verify decimal zero before admitting zero quantities. |
| `src/simple_ai_trading/data_workflows.py` 10–34, 250–350 | `80d4d1bcc93c736f5470b23ffba396a80b990172` | Reuse the public client lifetime during download and optional backfill. |
| `src/simple_ai_trading/risk_workflows.py` 5–10, 54–75 | `0d59425da023a6446fd1e0079a387c8e2c200ad1` | Reject an unusable explicit futures leverage before building the risk report. |
| `src/simple_ai_trading/tui.py` 1110–1130, 1282–1306 | `c75ab13a959fd06a4cb269350a71f182f0f7d426` | Serialize connection observations and publish only the latest result. |
| `.github/workflows/ci.yml` 18–24, 110–117, 247–255 | `e6296c85f72404c31f7142af956630d50c125683` | Define independent queues for Linux integration, the locked wheel and native Windows. |

## Keep reconciliation diagnostics finite

A futures observation whose derived notional overflows reports
an invalid account payload. A local same-instrument quantity total
that overflows reports a position integrity error. Both paths
produce finite structured diagnostics and preserve the underlying
position data. The CLI's strict JSON writer provides a final
admission check before replacing the prior report or emitting JSON.

Supply finite operands with an unrepresentable product and two
retained positions with an unrepresentable total. Verify the
typed report distinguishes the account and local evidence errors.
Inject a nonfinite field into an otherwise complete report and
verify status two, empty stdout and preservation of the previous
report. The earlier command could publish Infinity.
[JSON number contract](https://www.rfc-editor.org/rfc/rfc8259.html#section-6)

## Preserve raw test evidence during summary publication

The test summary CLI rejects output paths that refer to its JUnit
input, including through an existing hard link. It writes a separate
temporary summary in the destination directory and publishes the
complete document atomically. If replacement fails, the previous
summary and original XML stay intact. An additional cleanup
diagnostic retains the initial exception.

Test identical paths and hard links to the report. Inject replacement
and cleanup failures against a retained summary. On the full
12,942-case checkpoint, the JSON artifact and compact console
result matched the earlier formatter byte for byte.

## Run basic reconciliation and sync without the full CLI module

The installed CLI dispatches account reconciliation and data sync
directly to their command modules. Reconciliation uses the shared
profile, credential and session contracts. Data sync uses the
same validated series and detached-worker behavior through its
standalone handler. Legacy wrappers delegate through their existing
configuration and client adapters.

In a fresh interpreter, block the general CLI and numerical imports.
Run reconciliation with a missing profile and data sync with an
unsupported futures interval. Verify their existing diagnostics and
exit statuses before any client or output file is created. Direct
legacy handler tests continue to exercise report and downloader
behavior using offline fixtures.

Five fresh CPU processes per route produced identical diagnostics
and exit statuses before and after isolating the handlers. The
reconciliation fixture loaded 1,768 then 429 modules and used
median CPU time of 1,526.961 ms then 131.138 ms. The data-sync
fixture loaded 1,768 then 390 modules and used median CPU time
of 1,374.995 ms then 124.002 ms.

## Verify independent CI queues on successive main revisions

The first hosted CI run with job-level concurrency started its
Windows job while Linux coverage for the preceding main revision
was still running. The new locked wheel job completed in the
same interval. The code and package checks therefore continue
to produce their own evidence during a longer integration run.
Both the new Windows and locked wheel jobs passed. The new Linux
run matched the original-input failure set and covered all 52
changed executable lines.
[Current Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47461709351/job/145488620838) · [Current wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47461709351/job/145488621125) · [Earlier Linux coverage](https://github.com/strmt7/simple_ai_trading/actions/runs/47458828790/job/145479473686)

## Reconciliation and data-sync candidate verification

Source Python 3.13, locked Python 3.11 and the installed Python
3.14 wheel each passed the same 104 selected application cases.
The summary tool passed six cases on source and locked Python.
Coverage reached all 87 changed executable application lines and
all 26 changed executable summary-tool lines. The wheel was built
from the candidate source distribution; all 619 application Python
modules matched between the two artifacts, and the seven selected
modules matched the exact candidate index and installed bytes. The
installed test runner bound imports to the installed package before
loading the candidate test files.

| Verification artifact | SHA-256 |
| --- | --- |
| Source application JUnit | `b47cfb31be087cdfbb244094581eb0343088ab6c340e72af629751319442bd89` |
| Locked application JUnit | `4022f982c2375a6487271ae41b1b5ebb16b32ef7413a138ec35eb75eff324e32` |
| Installed wheel JUnit | `0e1d36f74bb5d6e89d4e0415845527e9b4851d6d54bd6c46b4b0d7fac4a021d4` |
| Source tool JUnit | `020d7fe6b2d284014426504e8f553ee938ba250acb3a71c934665e0d57b353cb` |
| Locked tool JUnit | `7688e60f815df98e1d2dc333350bdd2c3b7793089edac0e07a1681036578b463` |
| Source distribution | `ec44ec075b3b7537844982de941b08d5df827da98a96966565dabfe95930c478` |
| Wheel from exact source distribution | `a13116ce3c71a815477b4e0936f3b7715fac1acc799278d362743b84a3ac9466` |

The installed checks exercised an offline account fixture through
reconciliation's actual command entry point and verified owned
client cleanup on success and failure. The cold command timings
measure local startup only; they do not establish financial,
provider or live-trading performance.

## Run candle fetch without the numerical CLI

The installed dispatch routes fetch directly to the data workflow.
Read the saved market, validate the selected product and symbol,
and validate its interval before creating a client. The legacy
wrapper retains its injectable configuration and client adapters.
The workflow closes its owned session before publishing the
closed-candle JSON. It uses strict JSON serialization and reports
configuration or download errors without replacing the prior file.

Block numerical modules and the general CLI in a fresh interpreter.
Repeat an unsupported symbol, an unknown saved market and a
futures-only invalid interval against an existing candle file.
Use an offline client to verify the requested series, one exact
closed candle, session cleanup on success and on failure, and
preservation of the previous output on failure.

## Keep derived market-data receipts finite

Direct data sync rejects an unsupported market before creating
SQLite storage. A generated sync receipt must encode as finite
JSON before opening the store, and an invalid rendered report
produces a failure without writing partial JSON to stdout.
Existing valid sync receipts remain unchanged.

Exercise nested NaN, positive infinity and negative infinity
against an absent database and a database with a valid receipt.
Inject a nonfinite result into the sync CLI and confirm it closes
the owned client and emits no JSON result.

[Python JSON encoder contract](https://docs.python.org/3/library/json.html#json.dump)

## Reject unrepresentable aggregate trade bucket totals

Individual retained trades can have finite quantities and quote
notionals while their sum exceeds the supported floating-point
range. SQLite can return infinity from its aggregate SUM function.
The retained bucket reader validates each projected numeric field
before exposing a bucket to downstream research and reports the
invalid column and bucket open. It does not rewrite or remove
the source tape.

In an offline database, store two individually valid trades in
one bucket and one valid trade in the next. Repeat for quantity
and quote-notional overflow. Verify the selected invalid bucket
raises, the original three trades remain readable, and a query
limited to the newest valid bucket succeeds.

[SQLite aggregate function contract](https://sqlite.org/lang_aggfunc.html#sum_unc)

## Validate derivatives observations at storage and read boundaries

Direct reference bars and funding observations now share exact
clock and finite numeric contracts between the SQLite writer and
reader. Reference OHLC bounds must be coherent; mark-price values
must be positive, while a premium index may be signed. Funding
retains its actual positive whole-hour cadence and signed rate
rather than substituting a default.

Supply a valid record followed by an invalid record in one write
batch. Exercise fractional, negative, Boolean and out-of-range
clocks, inconsistent prices, nonfinite values and invalid cadence.
Verify rejection before opening storage and test invalid explicit
ingestion clocks independently for both series.
Retain a signed premium and funding fixture with exact clocks
above the binary64 integer precision boundary. Check exact replay
does not change the original ingestion clock. Read a legacy
fixture with a fractional close time and an infinite rate; the
read raises while the original stored values remain unchanged.

The archive parser, source locators and historical economics
remain unchanged. Existing archive tests verify the selected
source distributions, row-stream digests and observed cadence.

## Describe market-data storage and sync contracts uniformly

The market data store, downloader and CLI workflow have
documented functions, methods and record types. Their argument
and value-return sections describe actual storage units, query
bounds, row counts, provenance, replay semantics, and owned
connection or client lifetimes. The documentation-only portions
preserve executable ASTs after removing docstring nodes.

The inventory checked all 75 store functions and methods,
nine downloader functions and 13 data workflow functions.
All have docstrings, argument sections where they accept inputs,
and return or yield sections where they annotate a value.

## Market observation candidate verification

The source Python 3.13, locked Python 3.11 and installed Python
3.14 lanes passed all 178 selected cases. The scope includes the
archive parser, direct storage, downloader, installed fetch and
optimization tape readers. All 42 changed executable application
lines had coverage. The wheel built from its source distribution
matched all 619 Python application modules and the four changed
modules matched their exact candidate and installed bytes.
The installed tests bound imports to the installed package before
loading the selected test files.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b8284320a720ebe994a7516736f30db86706049f124a7dd78d246f6adee9e0ea` |
| Locked JUnit | `3af1e30c2c864d2dc70e0d44637c91656a238fb9520b0dff108c41f03a1068fe` |
| Installed wheel JUnit | `4b190baae3900922a61d47c1e345410aaaa7f8ae036bff961a2001fe7166e032` |
| Source distribution | `7047b52e2efb34a0af09568cb36ecf772c20e5402a74b66438d6846734434514` |
| Wheel built from source distribution | `0665980ca0683c3c886f61e8e237ff365bc2a2b28c40a4c533c47a147518fec9` |

## Publish an immutable market capture catalog atomically

Prepare the finite capture manifest, exact nonnegative clocks,
unique symbol identities, nonnegative integer counters and
actual Boolean replay observations before opening SQLite.
A single typed projection supplies the header and symbol rows.
The capture-ID insertion and per-symbol publication occur in
one transaction. A competing exact replay returns zero;
a competing different manifest retains the winning revision
and reports its immutable identity.

Inject an independent writer immediately before the original
insert, with equal and different manifests. Verify one retained
capture and its two original symbol rows. Reject fractional,
invalid or nonfinite clocks and counters, duplicate symbols and
a text Boolean before creating storage.

## Read market captures against their original manifest

The selected catalog row is a derived index of the original
capture. Decode the retained manifest as finite JSON with unique
field names, reconstruct the same typed projection, and compare
the selected header and symbol fields to the stored index.
Return unavailable for damaged or disagreeing newest evidence;
do not substitute an earlier capture for it.

Store two valid captures, then independently damage the newest
manifest, a replay observation, a symbol membership, an indexed
count or a header clock. Inspect both passing-only and unrestricted
queries through a read-only connection. Verify neither query
qualifies the invalid latest capture and the original retained
bytes and columns are unchanged.

## Keep local data health independent of the market transport

The market store and archive module now import the shared candle
record from its defining data module, rather than through the
Binance transport. The standalone data-health command works with
the transport and Requests imports unavailable. Both the installed
and legacy handlers use the same bounded profile-loading error.

A five-process local CPU fixture per route retained identical
output from the same read-only database. The original route imported
407 modules with a median CPU time of 237.266 ms; the candidate
imported 220 modules with a median of 127.885 ms. Neither the
Binance transport module nor Requests was loaded by the candidate.
This measures local inspection, not provider latency.
The benchmark receipt SHA-256 is
`d519bd347bddf4ec9d37fbf3f315a6890c2315990d9e3d68fa4e7b23d44a80bb`.

## Reject an unrepresentable aggregate archive candle

The retained trade tape can contain individually admissible
amounts whose sum is not representable as a candle. The derived
one-second projection checks all candle fields before emitting it.
An invalid derived second fails the archive receipt instead of
silently dropping it and delegating a complete receipt to later
valid candles.

In a synthetic verified archive, retain a valid first second,
two individually finite trades in the next second, and another
later trade. Repeat for overflowing base and quote totals.
Verify the first candle and raw trades remain available, the
invalid second and later projected candles are not published,
and the archive receipt identifies the invalid UTC second.
An unrepresentable constituent trade count also fails projection.

## Document archive and local market-inspection contracts

All 76 market-store functions and methods, 50 archive functions
and methods, seven coverage functions and methods, four market
history health functions and the standalone data-health handler
have documentation with argument and value-result sections where
applicable. The documentation-only changes preserve executable
ASTs after removing docstring nodes. The frozen derivatives
archive producer and its original-source contracts remain intact.

## Rebind installed profile reconciliation fixtures

The hosted native job at `7a5e04a5` exposed a stale integration
fixture after the installed reconciliation handler was isolated.
The fixture patched the legacy CLI instead of the selected
handler and therefore did not provide its synthetic account.
The same case failed on `268e62ad`. Persist an isolated synthetic
runtime, bind the offline client to the standalone handler,
and verify positions and reconciliation share the original
profile path with spaces and a percent sign, the session closes,
and local-only close still refuses to erase the position.

The standalone and legacy reconciliation handlers also handle
profile-loading failures before a client opens or a prior report
is replaced.
[First hosted native failure](https://github.com/strmt7/simple_ai_trading/actions/runs/47492375494/job/145587800548)
· [Next hosted native failure](https://github.com/strmt7/simple_ai_trading/actions/runs/47492500565/job/145588191132)

## Separate functional recovery from hosted child startup timing

The native run at `268e62ad` also reported a bounded exact-order
read error in the Spot terminal-collection fixture. The failure
did not identify the underlying phase. The functional fixture
now verifies the production caller supplies its original
five-second-or-less startup budget, while allowing the synthetic
child up to 15 seconds to start within a 30-second aggregate
fixture budget. Production deadlines and failure handling are
unchanged. The actual stalled and expired-budget tests retain
their original budgets and real child teardown assertions.
Requalify both the functional and real deadline cases on the
next hosted native job.

## Capture, archive and operator candidate verification

Source Python 3.13, locked Python 3.11 and installed Python 3.14
each passed all 272 selected cases. Coverage reached all 111
changed executable application lines. The wheel built from the
source distribution matched all 619 application Python modules;
the seven selected changed modules matched the exact candidate
and installed bytes. The installed runner imported the actual
installed package before loading the candidate test files.
Seven additional functional and deadline fixture cases passed
on source and locked Python.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `8f56a341238e336c94f40f96eca901cfdfdbfe70bf09486dea82f7e2f3f61e0d` |
| Locked JUnit | `d85feac4c1603d725f87f6d3991b5a745bdafdc5b1fa8355a2706bedece07246` |
| Installed wheel JUnit | `5e83e0076fed96f3d34172d8b2dd11bae4f896b8ed5ea1d7ec718316b8b30fc8` |
| Source recovery fixture JUnit | `7958132c4a64080c446133fbfb6b283f9007c81b78408d2eeff9861391247f23` |
| Locked recovery fixture JUnit | `8ea15a6a5b494c87be56d84c232da31d22590ed7127a89b36c57b6c9f383c1c7` |
| Source distribution | `50d9fa5836740ef8865e013dfb62aa7a720453731d5702c92db4dbe2dea6a15a` |
| Wheel built from source distribution | `ac2b9f200bc036fb12c665847af5dd582f8ae8fba26118a843dd37a5131ef0ea` |

## Separate archive metadata from ingestion

The local market-history reader now imports the pure archive
series and UTC-period contract. Thirteen functions retain their
exact executable ASTs when moved, and the ingestion module
continues to export the same public functions. This leaves the
archive downloader and XML parser outside a local health read.
The frozen derivatives producer remains unchanged.

Block the ingestion module, Binance transport, Requests and
XML parser in a fresh interpreter. Read the same retained
data-health fixture. Verify the archive export identities and
the original date, series and selection behavior.

Five initial CPU samples per route loaded 220 then 196 modules.
The initial median CPU times were 97.458 and 137.339 ms.
A second, balanced twelve-process comparison per route used an
unused bytecode-cache prefix and alternated route order,
producing medians of 382.270 and 325.982 ms with the same module
counts and identical outputs. The import reduction is stable;
startup timing depends on the cache condition.

[Python import-cache behavior](https://docs.python.org/3/reference/import.html#the-module-cache)

## Isolate and validate public archive synchronization

The installed archive-sync command owns its profile, listing,
planning, public ranking, ingestion and progress interfaces.
The ranking selector and transport are loaded only when a
ranked request needs them; the legacy command delegates through
its existing adapters. The exact archive source and economic
selection rules remain unchanged.

The operator byte cap is finite and nonnegative. Explicit zero
disables it; a positive sub-byte limit retains a one-byte cap.
Validation occurs before listing or ranking. A progress file
cannot coincide with the database or its SQLite companions,
including existing hard links. Ranking closes the owned session
before archive listing proceeds. A storage failure stops
remaining ingestion and retains the plan and error report.
Progress publication and JSON reports use finite serialization.

Exercise invalid budgets, overlapping database paths, ranking
success and failure, stopped ingestion, progress publication
failure, and nonfinite generated reports. Block the general
CLI, numerical modules and market transport and run a synthetic
explicit archive plan. The plan lists the original selected
files and byte counts without downloading them.

Five fresh CPU processes per route produced identical rejection
diagnostics for conflicting checksum options. The before and
after median CPU times were 1,472.106 and 101.101 ms; the loaded
module counts were 1,768 and 221. The candidate loaded neither
the general CLI nor the Requests transport.

## Require complete archive size observations for a bounded download

The installed archive planner uses URL and size metadata from
one observed listing instead of consulting the compatibility
cache in a separate step. Reuse that same listing for a symbol
selected by the ranking stage. A repeated continuation marker
or truncated listing without a continuation marker fails
rather than publishing an incomplete plan.

A positive download cap requires a positive exact size for
every selected ZIP. The plan retains known bytes and counts
unknown selected sizes separately. Plan-only commands may
inspect an incomplete size observation; a download requires
complete size evidence or an explicit zero cap. Invalid sizes
are not replaced by invented zero-byte archives.

Test missing, zero, negative, fractional, Boolean and
out-of-range metadata against plan-only, bounded and explicitly
unlimited requests. Verify the known bytes, unknown count,
blocked bounded downloads and the explicit override. Keep a
fresh listing out of the legacy compatibility cache. Exercise
repeated markers and truncated pages with a local scripted
listing loader.

## Archive planning candidate verification

Source Python 3.13, locked Python 3.11 and installed Python 3.14
each passed 212 selected cases with no failures or skips. All
387 changed executable application lines had coverage,
including every measured line of the two new modules. The wheel
built from the exact source distribution matched all 621
application Python modules. The seven changed modules matched
the candidate index and actual installed bytes. The installed
runner bound imports before loading the candidate tests.

The preceding hosted native and locked-wheel jobs at
`c2dfd65c` passed, including the corrected profile and recovery
fixtures. The Ruff job identified one stale unused typing
import after the capture catalog refactor; remove it in this
candidate and run the full pinned Ruff check before publication.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47494425547/job/145594211775)
· [Locked wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47494425547/job/145594211904)
· [Ruff finding](https://github.com/strmt7/simple_ai_trading/actions/runs/47494425640/job/145594211564)

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `0e3eb019fa0210b4f98b1da617060ac43d3f82ab02bb45eb9b1d024fb8c0df01` |
| Locked JUnit | `ea9e1e8e77a5e0ac3426f2c1c27d4e4b32fa6ca43dbbb1f39d0bfac3c800622a` |
| Installed wheel JUnit | `08894bf4e8cc0e7f9260e75a1d2be398407afecb14cc180d5455f474114e0f9e` |
| Source distribution | `4385b1bb3506438c6c06d444201a47be6e3efe11aba7fcdfe350abb0b9011471` |
| Wheel built from source distribution | `1404de54f3f4d864c1d890d492672807086f9160349731b347ec7491091133a5` |
| Initial metadata startup comparison | `43f3495f02a00833e3c089f2c2c4e94bea778bfd3e44c07f51545001494445c2` |
| Balanced metadata startup comparison | `46d4b27f5d933cee6ecdf71cc5794fa8234570b7176b8a9bfaaa52f00326189f` |
| Final archive-sync cold comparison | `cdfca12c32c8bcd380948df35b93d09d6834cd68747d7b2ccd360ff38c5fd8c3` |

## Isolate tick archive planning and qualify warehouse outputs

The installed tick archive command no longer starts the general CLI or
numerical handlers. It validates finite timeout and GiB budget values,
normalizes duplicate selections, and rejects output aliases of the
warehouse and its companion files before provider access or opening
the database. A bounded compressed-byte budget uses exact integer
ZIP and checksum sizes from each fresh listing observation. The
existing full-history inventory and corpus certificate remain the
authority for native records; no historical economic population was
reopened.

DuckDB's [documented created files](https://duckdb.org/docs/current/operations_manual/footprint_of_duckdb/files_created_by_duckdb)
identify the recovery WAL and the temporary directory alongside
a persistent database. Treat the project's writer lock, database,
WAL and temporary directory as owned paths. Test direct aliases,
symlinks and hardlinks using disposable synthetic databases. Report
publication accepts only finite JSON and bounds operational errors.

Five fresh CPU processes per revision rejected a missing date
range with identical diagnostics and exit status. Median CPU
time declined from 1,292.034 to 93.948 ms; loaded modules from
1,769 to 219. The candidate did not import the general CLI,
DuckDB or Requests for this invalid request.

## Inspect the tick corpus through one read-only warehouse snapshot

The corpus command opens an existing warehouse read-only and
reads all selected symbols in one transaction. Missing storage
does not create a database. Exact UTC date arithmetic supplies
inclusive millisecond bounds without floating-point conversion.
Always release the read transaction, including when a certificate
fails to load. Keep the generated report and its strict JSON
publication separate from owned database files.

The original implementation failed 15 of the 19 audit regression
cases against isolated temporary fixtures. The new implementation
passes all of them, including unchanged database bytes, missing
storage, output aliases, invalid scope, read failure and output
failure. The audit uses the same certificate contract and
provider-side gap policy as before.

## Tick warehouse candidate verification

The complete selected archive and audit scope passed 272 cases
without skips or failures on source Python 3.13, locked Python
3.11, and the actual installed Python 3.14 wheel. Every one of
the 326 measured changed executable application lines had
coverage, including all 317 measured lines of the standalone
tick operator. The source distribution and its rebuilt wheel
matched all 622 application Python modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `efdbf4bd56d5571ab105246846787df38d04c78e97e9e58f604b6b7a000b8c66` |
| Locked JUnit | `766f212d614a5ff46e0eae34c4492666d41e49b1611d608e48e0c1ffd8f21f0c` |
| Installed wheel JUnit | `f7c1f9bcade51d5071723099d0296c87443e21d195e89bd9cf788ecc57beffcc` |
| Source distribution | `51acc55735c8430ce53bb5a0786ab8969eae0f27c7e37c9f152b20edafb639da` |
| Wheel built from source distribution | `9353fa7476e0291ef1f58442ae4a31e4ea3c30c8753c6d5ffd379bd1b32605d8` |
| Original audit JUnit | `2a6810283eb0dde10d0dc33a03337a1e89062e8dcae0ecc77b74bdfe7a9c4f26` |
| Tick archive cold comparison | `ad192302057bdda5eea9c244f772225e067f73841e4ed4b5152c61994b45bf71` |

## Use configured candle cadence and one full-history readiness calculation

The installed local audit validates saved configuration objects and its
candle input before importing the numerical audit. A malformed retained
runtime or strategy object is unavailable, rather than silently becoming
the default profile. Missing initial settings still use their defaults.
The legacy wrapper retains the operator adapters.

The report uses the selected native interval and common candle coverage
contract, including UTC calendar months. A population containing every
other one-minute candle therefore exposes its gaps, instead of inferring
a new two-minute cadence. Spacing below half the nominal fixed interval
blocks the report. The full feature rows are built once and reused for
an independent tail comparison. When no distinct comparable tail exists,
report unavailable stability rather than a measured zero. Non-finite
features or tail differences block readiness.

The earlier implementation failed 18 of 23 selected local audit,
configuration and compatibility cases. Five fresh processes per route
rejected an absent local file with identical diagnostics and exit status.
Median cold CPU time declined from 1,582.836 to 90.861 ms and loaded
modules from 1,770 to 187. A separate 2,500-candle synthetic calculation
returned identical row counts, gap count, readiness and feature delta;
median computation declined from 79.401 to 43.528 ms. No venue or model
training was used in the timing comparisons.

## Retain public capture failures and independently close owned resources

The public microstructure capture command now validates symbols, duration,
timeout and distinct output/catalog locations before loading transport or
conversion modules. The capture service applies the same input contract
before creating its owned capture directory.

The current [Binance stream connection documentation](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Connect),
last modified December 4, 2026, specifies separate public and market
routes and disconnects a connection at 24 hours. Keep the existing
23-hour segment maximum. The
[Python 3.11 timed wait contract](https://docs.python.org/3.11/library/threading.html#threading.TIMEOUT_MAX)
defines a platform-dependent upper timeout. Reserve one second for the
ready-wait overhead; reject an unrepresentable timeout before acquisition.
The original producer's routing, event identities, snapshot and numerical
normalization contracts remain unchanged.

When draining, closing an individual raw writer or closing the HTTP
session fails, record the error and continue closing the remaining owned
resources. A failure retains a failed capture manifest instead of
reporting success. Use the shared atomic JSON writer with strict finite
encoding, consistent with the
[Python JSON contract](https://docs.python.org/3.11/library/json.html#json.dump).
A failed SQLite catalog write reports the retained manifest location so
the operator can register or inspect the original evidence separately.

The previous implementation failed 28 of 30 selected regressions in
synthetic temporary paths and scripted transport adapters. All these cases
now pass. No public stream, signed account or historical population was
accessed.

## Local readiness and capture candidate verification

Source Python 3.13 passed all 490 selected cases. Locked Python 3.11
and the installed Python 3.14 wheel each passed 476 cases with the
same 14 optional HftBacktest skips and no failures or errors.
All 193 measured changed executable application lines had coverage.
The wheel from the exact source distribution matched all 624
application modules, including all eight changed modules. Match the
actual installed module bytes and the final regression inputs before
publication.

The preceding `a00bd5e8` source inventory compiled 2,226 tracked Python
files and 1,098,246 Python lines using locked Python 3.11.18. Its 622
application modules and 2,468 eager local dependency edges had no
unresolved local targets or cycles. The public contract inventory counted
5,028 candidates across 615 modules: 3,090 missing docstrings, 2,768
missing argument sections and 4,031 missing return or yield sections.
[Hosted Ruff run](https://github.com/strmt7/simple_ai_trading/actions/runs/47498295934)

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f46ef36274b0fe30599fb0704cb42aae02b7c019942996f9289e410da01ad91d` |
| Locked JUnit | `b24bbde69c5db04fd5f82f44b804be584cbacf87a7808357c902638f532b0fff` |
| Installed wheel JUnit | `b5a3315c8eec4dc743ab2a5ae8f2555c2898ca260d1df7b5fe1880569d7af1d6` |
| Source distribution | `3ac43366580f82fe767798ca39246d9ec93a27347ae277bb6f820934e3ee7d49` |
| Wheel built from source distribution | `c355a1977925d02f292a8148d360bfb137ea291940fd3c2c1e3cb67c5bba8d29` |
| Original audit JUnit | `794b70753831147010023c57dfec726b5b4d6dbf9958d30cc60203af690e10a5` |
| Original capture JUnit | `fc369e51d134b8eed022c7cb96bcb3e8e03588e9b220513353fb274856f14e7c` |
| Cold and retained-data audit comparison | `a2d58dad6d2e9eb3bb2a9480697f82269cc70645ac2ae63f3f32d4717140800d` |
| Ordered Python source manifest | `3c4389b33c790c20103725ae7c9e74a1a2192d203a3592989f2d8f28e1d96bec` |
| Ordered eager local import edges | `29776c24e110ace82143c2e64ff23f4927bb5545127e841149a80231ee8c6caf` |
| Public function and method documentation inventory | `58489ceb7be5a6a2e1e89bd00b7be54213179ef0543cd0a3533b33190bf668c3` |

## Reject silently dropped local candle rows in readiness commands

The common JSON candle reader retains the established permissive mode
for callers that explicitly accept usable rows from a mixed input.
Local audit and doctor instead request strict row retention. A malformed
record, duplicate JSON field, missing required volume or invalid market
amount fails the entire readiness input and reports the exact rejected
count. Keep the file byte-for-byte unchanged. The legacy CLI adapters
select the same strict boundary.

## Separate local doctor from numerical execution and verify compatible rows

The installed doctor command loads the selected configuration and local
paths independently of the general CLI. Standard and advanced saved
model signature resolution, artifact loading and row construction use
one shared compatibility module. The legacy CLI retains its existing
injectable model and row adapters. Only explicit online diagnostics load
the existing connection adapter.

A compatible model with insufficient feature history cannot pass by
omitting the drift check. Require finite quality, calibration and drift
metrics within their declared ranges. Unknown drift status, unavailable
model rows and failed feature construction produce a blocking diagnostic.
The actual standard artifact and its synthetic candle input can be
audited even when the general command handlers are unavailable.

Five fresh CPU processes per revision produced identical missing-file
reports and exit status. Median CPU time declined from 1,312.694 to
77.707 ms; loaded modules from 1,769 to 189. The candidate did not need
the general CLI or NumPy for this local preflight.

## Preserve native types in saved probability evidence

The saved model reader shares the typed finite evidence number contract.
Optional quality, Brier and expected calibration error values must be
numeric fractions between zero and one. Log loss must be finite and
nonnegative. A present calibration temperature must be finite and
strictly positive. Missing optional evidence remains absent; an omitted
temperature retains its legacy identity default of one.

Reject invalid present fields rather than converting Boolean or string
values into plausible floating-point observations. Return the field-specific
model load error and preserve the original artifact. The old implementation
failed 31 of the 32 selected strict-candle, doctor and saved-evidence
regressions against isolated original-revision fixtures.

## Rebind the existing capture conversion fixture to the operator boundary

The hosted locked wheel at `7d558379` identified two stale tests that
patched the general CLI's former import discovery adapter. Rebind them
to the standalone capture operator's dependency and interpreter adapters.
Test both conversion diagnostics without importing a provider or creating
a capture directory. The native Windows job passed at the same revision.
[Prior wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47498735118/job/145607684807)
· [Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47498735118/job/145607684493)

## Local doctor and stored evidence candidate verification

Source Python 3.13 passed 734 of 735 selected cases; the unavailable
DirectML test was skipped. Locked Python 3.11 and the installed Python
3.14 wheel each passed 733 cases with that skip and one unavailable
optional Torch test. No accelerator was qualified. All 189 measured
changed executable application lines had coverage. The selected scope
includes all 131 cases in the existing CLI new-command test module.
The wheel rebuilt from the exact source distribution matched all 626
application modules, and the seven changed application modules matched
the actual installed bytes.

Locked Python 3.11.18 compiled 2,228 tracked Python files and 1,099,354
lines at `7d558379`. The 624 application modules and 2,477 eager
local import edges had zero unresolved targets or cycles. The public
contract inventory counted 5,032 candidates across 617 modules:
3,084 missing docstrings, 2,759 missing argument sections and 4,021
missing return or yield sections.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `0b3c8ec880680db699d74b2bb6c652b706dab7a91b58368c99bef38c1571fcaa` |
| Locked JUnit | `a1d9914ae779cec3aafa21b493748e86d4046f1f96163bf41e8b4366190543e4` |
| Installed wheel JUnit | `2c28f01d16934d5213b04c268f7ab94f4b3eb5db671a7c1bdb12cda69fc68f8e` |
| Source distribution | `d934869cdcbeec07d500dfb68c906c3a7cf44d9a538f053a955820ea948853e8` |
| Wheel built from source distribution | `657eb1ba2979b53b10feb222f9faf2636f5b783332032375c944218937f694d8` |
| Original-revision regression JUnit | `a5a2bc0253f496d0b79b1ca49ac78cdcf9244ad0c72af86e63db7788017ca1b7` |
| Local doctor cold comparison | `20f1d793223edbf32c55f370be8258498294a4d0d65578760c31429a2a9f9c18` |
| Ordered Python source manifest | `78d10d223e3d098fca97d3126fe68de34b2aa249a0be516b17abea756a4fea7a` |
| Ordered eager local import edges | `a4b4bc73ab51b0c40b2f085534536746ff18ca8a3bda795c7d6b6da6a0d11dd4` |
| Public function and method documentation inventory | `3c09bccc62e13c183d17d436dc0270246d0c5556a230212c324046538a45e31b` |

## Render one local operator profile with bounded artifact previews

The installed report command can render its dashboard and missing-file
readiness section without the numerical or transport handlers. Read the
runtime and strategy settings once and pass those exact objects to both
sections. An unavailable saved configuration blocks the report instead
of rendering invented defaults. Explicit account and online options
retain their existing adapters; no account is read by the default local
route. Determine account-read availability from the account section's
own observations before wrapping its text, not from arbitrary text
elsewhere in the report.

Order equal modification times by stable filenames and read only the
three visible local artifact previews. The display budget admits at
most 4 MiB of UTF-8 JSON per preview, with an additional byte used only
to identify an oversized file. The
[Python buffered read contract](https://docs.python.org/3.11/library/io.html#io.BufferedIOBase.read)
specifies an upper byte count for each read. A larger report remains
listed with an explicit omitted-preview marker; its full original file
is neither modified nor treated as invalid. A preview is not a model or
economic acceptance decision.

Five fresh CPU processes per revision rendered identical local output
without doctor. Median CPU time declined from 1,299.524 to 93.572 ms,
and loaded modules from 1,769 to 193. The candidate did not import the
general CLI or NumPy.

## Cache only immutable advanced feature compatibility contracts

The saved model compatibility resolver now retains bounded pure results:
up to 32 ordered feature selections for the default objective contracts
and 128 exact saved-signature and feature-selection pairs. These values
contain frozen configurations, not model parameters, candles, account
observations or operator state. Preserve the earlier parsing contract
for custom and unsupported signatures. The
[Python LRU contract](https://docs.python.org/3.11/library/functools.html#functools.lru_cache)
defines bounded, coherent caching of hashable function arguments.

Verify default, custom, unknown and distinct-feature selections against
the uncached parser. Check the frozen result and eviction bound. Five
fresh CPU processes per revision repeatedly resolved the same three
synthetic signatures 1,000 times. Exact objective and canonical
signature results matched. Median lookup time declined from 110.002
to 0.784 ms for the 3,000 resolutions; this measures contract lookup,
not model inference or training.

## Keep market universe observations exact and separately available

The standalone universe command validates the explicit symbol selection,
quote scope and market before transport construction. It owns the
public client session and closes it on both successful and failed
observations. An empty exchange listing is one observed empty listing,
not permission to request a different snapshot per symbol.

The current [Binance Spot REST market documentation](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/market)
defines 24-hour quote volume in quote-asset units and trade count as an
integer in the 64-bit range. The shared native integer parser preserves
that count without a float round trip. Invalid present counts or quote
volumes fail eligibility even when configured numeric thresholds are zero.
An invalid observation is not a measured zero; strict JSON uses null
for unavailable metrics. Preserve an observed ticker when the separate
book observation fails. Validate ranking scan bounds so the requested
scope covers selected symbols. Reuse one typed amount observation in
the relative threshold and ranking passes.

The previous implementation failed all 26 selected dashboard and
universe regressions. Tests use disposable local reports, fake market
clients and fixed observations; no public provider or signed account
was accessed. The existing optimization evidence reader retains its
shared exact integer adapter and its existing source population.

## Local report and universe candidate verification

Source Python 3.13 passed 960 of 961 selected cases. Locked Python
3.11 and the installed Python 3.14 wheel each passed 959 cases;
the only skips were the unavailable DirectML and optional Torch
cases. No accelerator qualification was performed. All 225
measured changed executable application lines had coverage.
The rebuilt wheel matched all 629 source-distribution application
modules. Verify the eight changed application modules against
their actual installed bytes and the final selected test inputs.

Locked Python 3.11.18 compiled all 2,231 tracked Python files at
`52860a1e`, containing 1,100,403 lines. The 626 application modules
and 2,488 eager local import edges had zero unresolved targets and
zero cycles. The public contract inventory counted 5,041
functions and methods across 619 modules: 3,083 missing docstrings,
2,758 missing argument sections and 4,020 missing result sections.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `057e279edc28d63a62567edf457fa2c744566167b0291147251c948efc6c5e78` |
| Locked JUnit | `0391e28676c8c73ddab7ad55b429ad3e55093121f0865b7d6d93c47cf75ac247` |
| Installed wheel JUnit | `4bb4c491baa1f440b4d90b7f8ee8c2ba883a9f9608b65dae9faa7db04ee7f6d8` |
| Source distribution | `e96399675cc13c0829e6070f637f600a0ab9e243c6b2479304e5bd592f963bc9` |
| Wheel built from source distribution | `6eace4ee916b87c9106835b4a68ed6fc0823a79842b9b079687c14721a07287a` |
| Original-revision regression JUnit | `b4a9a6cb9977cfb812e36c6ef5377e51cf54d33be662edfa03cebb3a93b2c8db` |
| Local report and compatibility cache comparison | `9b1cc3f4d2cdef48263e69869de509ce5e80f79083f5b411202cf82778000578` |
| Ordered Python source manifest | `439414dc598adddc2fd3bffe6d273ced0a3e215b17bc3afd214fa3a67451677f` |
| Ordered eager local import edges | `97af7bbb50bf494083a59e66e33a855ad09fe12342bdce14895d82a83b104c03` |
| Public function and method documentation inventory | `4291019a935a9643f441586cd00231ece28d6bb9194fe69d0ee89f26510b473d` |

## Commit source grades as one qualified telemetry window

Read rollup counters and individual realized outcomes using the same
SQLite snapshot. A second connection committing an outcome between the
two queries must not change the selected population. The
[SQLite isolation contract](https://sqlite.org/isolation.html)
describes snapshot isolation for WAL readers. Validate exact nonnegative
ordered UTC milliseconds before opening storage. Merge legacy blank
horizons with medium, retain integer counters, and exclude nonfinite,
boolean, malformed or conflicting outcome values from realized results.
Do not delete their original observations.

Validate the complete immutable grade draft batch before opening a write
transaction. Check exact grade and sample counts, ordered timestamps,
distinct identities and finite JSON. The
[Python SQLite connection context manager](https://docs.python.org/3.11/library/sqlite3.html#how-to-use-the-connection-context-manager)
commits or rolls back an open transaction; it does not open or close the
connection itself. A late write failure must roll back earlier grades
from that batch. Do not commit a caller-owned transaction. Preserve
the existing same-window replacement identity and do not create storage
for an empty batch.

Read the latest grade per source and horizon using ranked row identities
before loading their JSON evidence. SQLite's
[window function contract](https://sqlite.org/windowfunctions.html)
defines the partitioned row-number ordering. Decode and verify only the
selected receipt. Fail an invalid selected receipt rather than silently
falling back to a stale grade, and reject invalid age or clock arguments.

The standalone source-grade command validates local strategy, observation
hours and timeout before storage or optional transport construction.
Explicit zero timeout remains zero. The local heuristic path imports
neither Requests nor external signal providers. Only fake transports,
temporary databases and synthetic observations were used. Existing
provider prompts and grading weights are unchanged.

Five fresh processes per revision returned identical heuristic grade
receipt digests. Median CPU time declined from 157.360 to 53.554 ms
and loaded modules from 405 to 177. For the latest-grade query, 2,000
synthetic receipts across 50 sources returned identical output digests.
Median CPU lookup time declined from 39.693 to 4.876 ms and median
traced Python peak allocation from 9,537,874 to 483,718 bytes.
These are local data-processing measurements, not economic outcomes.

## Telemetry and source-grade candidate verification

The original revision failed 30 of 33 selected regression cases.
The new source, locked Python 3.11 and installed Python 3.14 wheel
each passed 317 selected cases without skips. All 227 measured changed
executable application lines had coverage. The wheel rebuilt from the
source distribution matched 631 application modules; all six changed
application modules matched the actual installed bytes. The telemetry
store's formatting pass preserved the complete candidate AST and all
15 unrelated existing method ASTs.

Locked Python 3.11.18 compiled all 2,237 tracked Python files at
`5523acf4`, containing 1,101,731 lines. The 629 modules and 2,498
eager local import edges had zero unresolved targets or cycles. The
public contract inventory counted 5,048 functions and methods across
622 modules: 3,075 missing docstrings, 2,754 missing argument sections,
and 4,012 missing result sections.

| Verification artifact | SHA-256 |
| --- | --- |
| Source distribution | `74b8d35729142a7174c5106fe5c1bcdc8bfce37d9b5bee8ad73d1aa047b34546` |
| Wheel built from source distribution | `a98b2e440698a1a8eec666a0db873376c0654209b38a9c06e2791c40d31290fe` |
| Original-revision regression JUnit | `a8034e50f48fb0c44228c004fab1c980441c4d0c5a012f748d041ab2ce235424` |
| Synthetic grade and lookup comparison | `9d24dc644623f1f577d139659ffe841836f5efb7bd206cadf91195cdffd31ba4` |
| Ordered Python source manifest | `d16c6805947176e23de798cd75052c663a3ddc37700a5a065dea6301ea3c5503` |
| Ordered eager local import edges | `9a1c9ff62a83631b83140b010c354ef6c8cf10b362c92acafc215c4e32b24e96` |
| Public function and method documentation inventory | `0d6fd221bf0743f93418e118592d5d936d10cdb589b5ab8713ea35aaf22aa82a` |
| Source JUnit | `05a058cbbc9c7b9372cc00fb1a89f7372f5bd7ce67bc5712d66a8b299cb8580c` |
| Locked JUnit | `b09a29b64ac3b9d4cd0251507a9328fefea0af2f23aed5c36b7c1ae3ade015d7` |
| Installed wheel JUnit | `169fa3fd094724902c4fc01f223f58eb5a3da03ada14ce1c68fd26a0c4442542` |

Hosted Linux at `52860a1e` passed 13,232 cases with 99 skips, zero
errors and the identical eight original-input failures. The exact
failure-identity digest remained
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
All 189 measured changed executable application lines had coverage.
The retained coverage artifact was `15925668159` with SHA-256
`76e109f0c9f5d312fae6beed772885342539e9835816671449deea3b1f0d44d9`.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47500674658/job/145613767166)

The native Windows and locked Python 3.14 wheel jobs at `5523acf4`
both passed.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47502677146/job/145619988859)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47502677146/job/145619989066)

## Validate the complete strategy update before acquiring a client

The strategy command now owns a bounded local settings contract instead
of running through the general numerical CLI. Maintain one table of
explicit numeric options, destination fields and established inclusive
clamps; a parser-contract test enumerates every numeric argument. Reject
boolean and nonfinite amounts, fractional counts and conflicting profit
reinvestment flags before constructing any client. Python's
[finite-number contract](https://docs.python.org/3.11/library/math.html#math.isfinite)
distinguishes finite values from NaN and both infinities. Preserve the
original finite clamps, named profiles, ordered feature selection and
feature-window defaults.

Read the selected saved objects in strict mode. Resolve the full
candidate and strict JSON rendering before the optional explicit
futures leverage bracket. The
[Python JSON encoding contract](https://docs.python.org/3.11/library/json.html#json.dump)
specifies that disabling nonfinite numbers raises ValueError instead
of emitting nonstandard JSON. When an existing signed bracket adapter
is selected, own its lifetime and close its session on either outcome.
Reject malformed returned limits; retain the established configured
cap on the specific API-error fallback and make that fallback visible.
Do not infer account permission from a successful local update.
Publish through the existing atomic strategy writer only after validation.

The prior installed-style route accepted five nonfinite inputs and
persisted unrelated finite settings: NaN leverage became 20, NaN
maximum position became one, and infinity stop became 0.99. The
candidate returned two for each case, reported the responsible option
and preserved the original profile bytes without acquiring a client.

Five cold CPU processes each rendered and saved identical settings
through the installed-style entrypoint with synthetic profiles. Median
CPU time declined from 1,460.240 to 67.801 ms and loaded modules from
1,770 to 187. The candidate did not load NumPy or Requests on the
local settings path. No account or provider requests were made.

## Standalone strategy candidate verification

All 292 selected cases passed in source Python 3.13, locked Python
3.11 and the installed Python 3.14 wheel. All 110 measured changed
executable application lines had coverage. The source distribution
and rebuilt wheel matched 632 application modules, including exact
installed bytes for the three changed modules.

The existing keyboard-navigation test initially failed in both the
candidate and the unmodified prior source when the Compute submenu
waited for environment discovery. Three isolated prior-source
repetitions reproduced the same failure; two of three candidate
repetitions also failed. This test now supplies a deterministic local
backend-result fixture and verifies that navigation calls that adapter
exactly once. It still drives all four real submenu forms and the
keyboard save/return flow. No accelerator implementation, discovery
or qualification was changed.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e78d89e6b83f790d3b2fea0be4f23be4b4dd270e53c06ebbfcd7c80e345060e5` |
| Locked JUnit | `9c9480d650e938a2c0cac2338e79ee864e594f7b820f29748d513c0195d5980b` |
| Installed wheel JUnit | `b7d899f317cd36b29233c3c3588dd55139b19ff032a518c3114ad327bdd3e747` |
| Source distribution | `5f3b49c514a0dc3db3a4c9909bccccd3938f43bc97c61d872c4e84883ea9dbb1` |
| Wheel built from source distribution | `0d926ab146b543f1585f7d7a8c76616b4386fa6da2f02cd48771f75afb45b006` |
| Cold local settings comparison | `851c316e775a98b35fb4a44d5b997d48602a60282d827affe762e84c5655cc39` |
| First prior-source keyboard failure | `c00d566b90ef2eec3430cdb8e47b7fb75483db270fe121ddf5ee5128261cc51f` |
| Second prior-source keyboard failure | `091bd3fc3c9f78be0cc0379d4b346db1dbf672265fe2eecb52b5344481a4f622` |
| Third prior-source keyboard failure | `d4d4134407870655de50783ea1ec7449e058fce49f991d25294172ad6e725d37` |
| Prior and candidate nonfinite CLI comparison | `a87dfbcc4018d18a6cf6f2867c8522ac0761300b2218100e1ee5be8000244417` |

The locked Python 3.11.18 inventory at `3ae85b4d` compiled
2,240 tracked Python files and 1,102,890 lines.
Its 631 eager application modules and 2,506
local edges contained zero unresolved targets and no cycle.
The public contract inventory counted 5,052 functions and
methods across 624 modules: 3,069 missing docstrings,
2,748 missing argument sections and
4,005 missing result sections.

| Inventory artifact | SHA-256 |
| --- | --- |
| Ordered Python source manifest | `c83ffb4bd13355c8a1bf88261e95dc6d393406e754887204fd5e61dc6549e19a` |
| Ordered eager local import edges | `d227fd86d38defb2006a5d3040ab686b6d1df1e4175177d96cf2117d3fa0abd1` |
| Public function and method documentation inventory | `3faa50ed32a6b71fa996a7934d1a04346b3b00b79ad2d355d3a37cddff429880` |

## Validate external signal requests before starting provider collection

Separate the signal command from the general CLI. Read the selected
runtime and strategy once in strict mode, resolve its collection
configuration once, and reuse that configuration across each polling
iteration. Require exact integer counts and finite amounts before
provider imports, including the polling options. Retain the declared
minimums and maximums for valid values. An omitted news-provider
limit uses the configured default, whereas explicit zero requests no
RSS news providers. An explicit zero grade age still disables the
age cap. Zero iterations explicitly means polling until interrupted;
a negative iteration count is invalid, not permission for an
indefinite poll.

Reject nonfinite or unrepresentable combined timer bounds before
acquiring a provider. The
[Python threading timeout contract](https://docs.python.org/3.11/library/threading.html#threading.TIMEOUT_MAX)
defines the runtime's maximum blocking timeout. Use that bound as a
conservative upper limit for configured delays and separately report a
scheduler failure. Poll only between iterations, not after the final
collection. JSON rendering rejects nonfinite results; a missing
optional provider module is reported as unavailable.

Through injected fake adapters, the original command passed the saved
limit seven to the collector when the explicit news-provider limit
was zero. It also called the collector for NaN timeout and a negative
iteration count; the fixture interrupted that loop immediately.
The candidate passed zero in the first case and rejected the other
two without any collection. No real providers, model endpoints or
signed accounts were accessed.

## Standalone signal candidate verification

Source Python 3.13, locked Python 3.11 and the installed Python
3.14 wheel each passed 235 selected cases without skips. All 97
measured changed executable application lines had coverage.
The package rebuilt from the source distribution matched 633
application modules and the actual installed bytes of the three
changed modules. The scope included all the source-grade and
telemetry contract tests and the existing external signal adapters.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `8cb29bad7f9911a344017323e7de944220834a7a20cd2a88aa02be4a58fa441d` |
| Locked JUnit | `b49f9f9c1a1438877ea2ae8cc47d1aad5e26d66b49001a53c386dbfe1e8de384` |
| Installed wheel JUnit | `d89153a3fc2a3f04266cff0022452788aa0429e41f68e8d201b515390ac8fdac` |
| Source distribution | `e81e4bef4c5e7494bdaafe8de8253fb9cd5195ca44262168b2b3765faec72060` |
| Wheel built from source distribution | `09b962cc80a3ccf20741528d6cc981c26fcd42c5ffe1da278413d8a54c759fed` |
| Prior and candidate collection comparison | `334d37a488bcac3c82be78d27b004540988e314e13c4b5aabfd663bad036864d` |

## Reject ambiguous persisted JSON without replacing the original profile

Strict operator settings reads now share a JSON decoder that retains
exact integer values, rejects duplicate object keys and rejects nonfinite
numbers during decoding. The
[IETF JSON standard, RFC 8259 sections 4 and 6](https://www.rfc-editor.org/rfc/rfc8259.html#section-4)
recommends unique member names, excludes NaN and Infinity from its
numeric grammar and identifies exponent overflow as an interoperability
problem. In strict mode reject such documents even if the damaged
field is not a recognized configuration option. Missing configuration
still selects defaults. The explicit legacy compatibility mode retains
its existing permissive normalization of old files and fields.

Write runtime and strategy profiles with strict finite JSON through the
existing atomic writer. A mutated nonfinite setting must not replace the
original file or leave a temporary file. Use the same strict decoder for
selected telemetry grade evidence instead of decoding and serializing
the entire evidence object again. The legacy raw outcome parser keeps
its original field-level qualification and now shares the unique-key
decoder.

All 18 prior-source configuration regressions failed; the candidate
passed those cases. Installed-style report, strategy, signals and
source-grades commands also reject the selected duplicate-key profile
without importing providers or altering its bytes.

## Qualify current signal decisions from the original cache receipt

Retain the existing permissive report adapter for compatibility, but
admit persisted cache documents through the strict decoder. Check all
present numeric values, exact nonnegative native clocks and counts,
boolean flags, recognized component status and horizon, finite weights
and grade multipliers, and distinct provider/horizon identities.
Invalid component records invalidate the cache rather than silently
discarding part of a receipt. Validate aggregate weight representability
before regrading. Preserve the original cache bytes and compare age
using integer milliseconds.

A component's freshness must satisfy the original report-time upper
bound and its age at the current evaluation clock. Do not re-admit a
component that was beyond the original report's clock tolerance.
Count each stale component once, and recompute the current aggregate
using the selected adjustment and minimum-provider policy even when
telemetry is disabled. Preserve the original receipt clock on the
non-telemetry cache path. Regrading retains original component clocks
and raw source receipts. An unavailable cached collection returns fail
without fabricating successful observations or starting a second request.
Rebuild structural warnings from current counts and retain independent
warnings separately.

Remove duplicate recursive serialization of component lists and use
immutable dataclass replacement for cache and grade projections.
Five fresh CPU processes per revision rendered identical JSON for
200 serializations of a report containing 100 synthetic components.
Median CPU time declined from 110.705 to 55.887 ms, and median
traced peak allocation for one serialization from 90,744 to 43,704
bytes. No provider, account or model endpoint was accessed.

## Strict persisted JSON and signal cache candidate verification

The strict profile candidate passed 559 selected cases in source
Python 3.13, locked Python 3.11 and the installed Python 3.14 wheel.
All 23 measured changed executable application lines had coverage.
The same three interpreters each passed 316 cases in the combined
cache candidate with no skips. Its 99 measured changed executable
cache lines had coverage. The previous source failed 44 of 49
synthetic cache regressions. Both source-distribution wheel builds
matched 634 application modules; the combined package verified the
actual installed bytes of external signals, configuration, shared
JSON and telemetry storage.

The initial combined wheel rebuild exceeded the temporary filesystem's
capacity. The retry rebuilt from the same retained source distribution,
using 535 genuinely byte-identical linked installed modules and
extracting 110 other files. The resulting wheel and source
distribution were compared across their entire module population.

| Strict JSON verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ca947413f05d1e2e96c2b587e6e649a595da89bdbc58e7f87bbfb542bd4704a2` |
| Locked JUnit | `cad1569ac3b1dd615518fca9437d7b61681b41faae04616e91c82b38396addde` |
| Installed wheel JUnit | `3221f2f2deb6959ecea14422cc7543628d6cc074fb623e7bd4df037fd26871c9` |
| Source distribution | `3f23ccdb0cbe233f8b7f40d037535ee1fe0a5b30c29d1a7f79c7610126827219` |
| Wheel built from source distribution | `bf6ffee8727fddaa428b68eb97025fa61facffd873d581e1eb2daad954301462` |
| Prior-source regression JUnit | `254db0c2ec4751eee40446f70cfbd7541cd37440c32221e6c99b61c28fab3020` |

| Combined cache verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `cef4bfd954673d047e65eb409ca6618ad4c4e0597046d988b7e79c70c9ff25de` |
| Locked JUnit | `87ce4b0a54839296ea629b326faa6baf9deb446ba833fc5218e2c224333b3125` |
| Installed wheel JUnit | `57ecd6b1b607237c2340c8cd07b786ce9c9b7116f1c40808f61e2ebfc0fd25af` |
| Source distribution | `526b09230644ad6db21ba4f86a1682554983f00ef02fd181b02956369e1b91ce` |
| Wheel built from source distribution | `523338d275be0da5635aa15c29004be7d53efb9c46f9ca35aa3d530aef99c56c` |
| Prior-source regression JUnit | `04175526426edcb2817a1e84e2bb704965a48fe951ce52f097dbacf5903b7f3a` |
| Synthetic serialization comparison | `8cff19178487cef2329edc64d80acef4417103789505cfcc19e9f8702a4bff31` |

Locked Python 3.11.18 compiled 2,244 tracked Python files and
1,103,581 lines at `998d37f5`. Its 633 eager local modules and
2,515 edges had zero unresolved targets or cycles. The public
contract inventory counted 5,058 functions and methods across 626
modules, with 3,067 missing docstrings, 2,746 missing argument
sections and 4,003 missing result sections.

| Inventory artifact | SHA-256 |
| --- | --- |
| Ordered Python source manifest | `6aea18a5750d2dcc0f1ff72881977154334d2e0bdfcaa012cc09a74a940e8203` |
| Ordered eager local import edges | `c5644955ea9732e31ec332041e78e104dca0e04d0ae7549c0b63ccb70283e285` |
| Public function and method documentation inventory | `e2a33fb77579263121d6841e3c5e70dacc9891e9a4eeeb86510db99096fbff38` |

Hosted Linux at `5523acf4` passed 13,280 cases with 99 skips,
the exact eight original-input failures and zero errors.
All 225 measured changed executable application lines had coverage.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47502677146/job/145619988999)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47502677146/artifacts/15926294227)
(`ec43084f9b9c8e02c16fc8eb727a652c6d84c9febf90013afd3b189e1ad78a41`)

The hosted Linux job at `3ae85b4d` was superseded; both its native
Windows and locked wheel jobs passed. Both corresponding jobs at
`998d37f5` passed.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47505554977/job/145628899132)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47505554977/job/145628898857)

## Keep signal benchmark attempts separate from observed provider counts

The benchmark command shares the standalone signal admission boundary.
Resolve the full grid, exact counts, finite timeouts and provider jitter
before importing optional provider handlers. Preserve valid finite clamps
and the ordered provider/parallelism combinations. Bind the selected
strategy once. The shared runtime constant caps each invocation at 256
forced collection attempts; the parser and generated Windows metadata
display the same cap. A larger grid must be split deliberately rather
than implicitly issuing an unbounded number of requests.

Measure attempt durations with the monotonic clock and reject unusable
clock results. Qualify each forced-collection receipt's exact provider
and fresh counts, including fresh no greater than providers. A cache-hit
status is not a forced collection receipt. Keep the attempted status
and duration when observations are unavailable, and average provider
counts only across qualified receipts. Output null when no receipt
qualifies, together with the observed and unavailable iteration counts.
The command returns a nonzero status for any failed or unavailable trial.

Through fake transport adapters, the original benchmark reported an
average of 32.5 providers for one receipt of five providers and one
unavailable attempt under requested limit 60. It also diluted the
observed fresh count of two to one. The candidate reported five and
two, with one observed and one unavailable attempt. No real provider
or model endpoint was accessed.

## Bounded signal benchmark candidate verification

All 230 selected cases passed in source Python 3.13, locked
Python 3.11 and the installed Python 3.14 wheel. All 79 measured
changed executable application lines had coverage. The source
distribution and rebuilt wheel matched all 634 application
modules and actual installed bytes for the five changed modules.
The three independent native contract regression tests also passed
with the regenerated header. The existing benchmark fixture now
provides a physically valid observed fresh count and verifies the
actual provider count separately from the requested RSS limit.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `516855547a63e73ed4dfad023b96bf381a1f30e5eb3ceadb08bf8210a956e5cc` |
| Locked JUnit | `221d1710a778ec940327e5c3cde5c55b86125b138452b474a0b66610323b958c` |
| Installed wheel JUnit | `b7c5841fcfd9f4ea06a179a84f327a7611ffc0f086ce4f0be71a4f9e9c8369df` |
| Source distribution | `3213acccdc7d5335715944eafbf001b79a3c17756cb0a3c75f25ec43edb5b34b` |
| Wheel built from source distribution | `76b7b40817e200e6cc399f273dee05ba00962763d23c8c816f026006580a00a3` |
| Native metadata regression JUnit | `5763de6bbbca116dc31586a655cb2b2f332b36381d3834e73858bcbb2ac9f9f6` |
| Prior and candidate attempt comparison | `7f59e9d81c0cad084ad6059f346c5fc482b775587bbe2b991efe7e4d1135d44e` |
| Generated native command contract | `fdb80c408ebdbc666c40584d4aa3b334cd3e8589fbba3a16c143beb42b13eaae` |

## Qualify local configuration and connection observations before success

Configure and connect now dispatch independently of numerical command
handlers. Read the selected runtime profile in strict mode. Cancellation
or an unavailable prompt or atomic save stops before validation;
successful local publication remains on disk if subsequent validation
fails. Preserve the existing Connect testnet/demo validation scope on
the configure route as well. Local settings can be saved without
a provider or credential adapter. Do not treat that local save as a
qualified account observation.

The configuration prompt uses
[dataclasses.replace](https://docs.python.org/3.11/library/dataclasses.html#dataclasses.replace)
to retain every unprompted field while running the established
configuration normalization. The replacement constructor invokes the
dataclass initialization and post-initialization hooks. Preserve
the original runtime object and selected symbol universe.

The official
[Binance Spot REST time endpoint](https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md#check-server-time)
returns the current serverTime integer. The
[USD-M time endpoint](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Check-Server-Time)
declares serverTime as int64. Qualify this exact positive clock before
the account observation. Require a valid selected account object and
strict finite JSON before reporting a connected state. An unavailable
optional futures leverage bracket is reported separately; close the
owned session on every result. The previous synthetic route accepted a
boolean clock, requested the fake account and printed nonfinite account
JSON. The candidate closed the fake client without requesting the account
or printing success.

Five fresh local processes per revision returned the same
missing-credentials diagnostic. Median CPU time declined from
1,434.205 to 60.648 ms and loaded modules from 1,772 to 190.
No provider, signed account or model endpoint was accessed.

## Admit the complete preparation plan before resolving stages

Validate the selected runtime and strategy objects, market, preset,
exact counts, finite learning and evaluation amounts, boolean
overrides and distinct output file identities before resolving any
stage. Reject both the same path and two names for the same existing
file; do not overwrite the candle population with its model artifact.
Retain the existing finite batch limits, presets and explicit
overrides.

Resolve each stage only when reached. Preserve the established six
stage order and the exact valid argument namespaces. Return the first
nonzero stage result and stop before resolving later handlers. A
malformed stage result or unavailable handler returns a bounded
operator diagnostic. No training implementation or accelerator
qualification was changed. Tests use fake acquisition, training,
evaluation and backtest adapters.

The prior fake workflow admitted NaN learning rate and aliased output
paths, running all six fake stages for each. The candidate rejected
both with no stage calls. Five cold local processes per revision
returned the same invalid-limit diagnostic; median CPU time declined
from 1,266.391 to 64.069 ms and loaded modules from 1,772 to 188.

## Combined local connection and preparation candidate verification

The connection checkpoint passed 204 selected cases on source Python
3.13, locked Python 3.11 and the installed Python 3.14 wheel.
The preparation checkpoint passed 290 selected cases on each.
The final combined source tree and actual installed wheel each passed
the union of 401 selected cases, as did locked Python 3.11.
All 247 measured changed executable application lines had coverage
on the combined exact source tree. The combined source distribution
and rebuilt wheel matched 636 application modules; all five changed
application modules matched the actual installed bytes.

| Connection checkpoint artifact | SHA-256 |
| --- | --- |
| Source JUnit | `cbb8346701f0e34eaad9d877d6550456ca49243b359d62f9df759f6a67a93f4c` |
| Locked JUnit | `27246a9fea6126425c95ef1d67c128e3ef2454f832c2e63891975a5c99762d45` |
| Installed wheel JUnit | `40cf1dfa955dcd1040697783c70dc12ad1eab201569abfe6f1ef00c7fdb89030` |
| Source distribution | `5e21f36d98b200d31ddbe61b6c8aeeb4e3afc9ceb74be50204951343ea0f5442` |
| Wheel built from source distribution | `bd1cda3888578631e730ac10e1bc72ba21c1f55914f076b0d094b87e37090a3f` |
| Prior and candidate fake connection comparison | `2f951d766328734d4826e7a2286a353b76270678bcbd3c5895fb532f24cfa1f6` |
| Cold missing-credentials comparison | `e88f4e854f0664881db0e327d1e72a29711370ec0d652df8cd6c0277afbfc906` |

| Combined preparation artifact | SHA-256 |
| --- | --- |
| Combined source JUnit | `e0952d190e27c4115a4f47aee69522ec7a69bf971987c4be4c4d9ada23b1ae89` |
| Combined locked JUnit | `68bf2a06dec713bd70013247376d0c7f11050335e2746bd11e45c7bc3848e001` |
| Combined installed wheel JUnit | `d9fd24c3efc65558833d7e94f15198c3b98ac3bf9de4ca3b26cbc0c807b7f19b` |
| Source distribution | `f39bae620cd125c3979686ecaa5f40a86ab7a177b872910cb7ba8950527e8678` |
| Wheel built from source distribution | `ec6a83431322957ff4a79e612874e03deec4d9fdf668416c5a355332330d187b` |
| Prior and candidate fake stage comparison | `d8bbda6d6c7d7c1b599307f4c0b5e9dd453c8583975e9b1a67c7481157c7be70` |
| Cold invalid-plan comparison | `21f143891f75dc4794fd26968a0d9da4a7a882a1c9e591fe37b747e23677545c` |

Locked Python 3.11.18 compiled 2,248 tracked Python files at
`79f5dafb`, containing 1,104,618 lines. The 634 application
modules and 2,520 eager local edges had zero unresolved targets
or cycles. The public contract inventory counted 5,061 functions
and methods across 627 modules: 3,060 missing docstrings, 2,741
missing argument sections and 3,996 missing result sections.

| Inventory artifact | SHA-256 |
| --- | --- |
| Ordered Python source manifest | `fd06144b60ae610d5872bae609df8ea91a9a0e3295d73c8f58dad58dda64b6b8` |
| Ordered eager local import edges | `8eb7059ca4cf4c0f66a38bcd769000e318e3411138919d48ab831f23a4df3f6b` |
| Public function and method documentation inventory | `4180eb7c8e325304584f8ba4636382087a7b449ed1f7d2d5d110e93e9f6e0ae8` |

Hosted Linux at `998d37f5` passed 13,589 tests with 99 skips,
the exact eight original-input failures and zero errors. All 97
measured changed executable application lines had coverage.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47505554977/job/145628899010)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47505554977/artifacts/15927319970)
(`1573239fae9ab7d777ab544814bcf55b264769133946cf06264591489b66763b`)

Both hosted native Windows and locked Python 3.14 wheel jobs
passed at `79f5dafb`.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47507740575/job/145635770600)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47507740575/job/145635770855)

## Compare the same typed risk observations that the decision retains

The local entry gate now normalizes exact integer counts and finite
risk amounts once. Compare those admitted values, rather than comparing
unvalidated original inputs after constructing a different diagnostic
mapping. Require the established three direction values, nonnegative
counts, boolean state flags and nonnegative configured loss limits.
Zero retains the existing disabled-limit behavior. Preserve the
existing valid gate priority, cooldown and stop-sized exposure formulas.
Invalid severity bounds conservatively retain the cooldown decision.

The
[JSON numeric grammar](https://www.rfc-editor.org/rfc/rfc8259.html#section-6)
does not admit NaN or infinity. Retain unavailable numeric observations
as null in the decision receipt. The optional regime confidence remains
null when no valid observation exists; its absence is not an observed
zero. Preserve the established regime-score fallback and all valid
chronological and economic input scopes.

The original implementation failed each of 107 selected typed-input
regressions. The new cases cover boolean, fractional and nonfinite
counts, unsupported directions, invalid flags, negative limits,
numeric text comparisons, exact large native counts and strict JSON
receipt encoding. No real account, trades or accelerator were used.

## Typed entry-risk candidate verification

All 141 selected cases passed in source Python 3.13, locked Python
3.11 and installed Python 3.14. All 55 measured changed executable
application lines had coverage. The source distribution and rebuilt
wheel matched 636 application modules and the exact installed
risk-controls module. The scope includes existing fake live and
backtest risk gates. The public contract inventory for risk controls
now has all 13 publicly named functions and methods documented with
applicable argument and result sections, from eight missing docstrings,
seven missing argument sections and 13 missing result sections.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `daaa89b2085c6350c16954cdbde9176ae2fe4dce0ec59c3f3b522d2421ccc5fd` |
| Locked JUnit | `59237a50596742bb31c8ed115b46fdf872702b6778ebd5d0a9b41d9e21d3f416` |
| Installed wheel JUnit | `9eb7a2e2a7a980234adc3479ce39de4b04b3a9c0ff39b36602d2dec23e4646e4` |
| Source distribution | `1145807c2f5b65837c9a3f7a9809997a36d6a6b9d898dc077c6e8dc64a58f563` |
| Wheel built from source distribution | `d1e7038cfed3b7331ff689460958cb8dbf4310e59681d1f353305820aba3da40` |
| Prior-source regression JUnit | `d1371adda520d33502ae685ccbd0e70ad3567291230ce7f54f6930f48d480dc9` |

## Retain exact raw observation clocks and atomic retention bounds

Admit exact nonnegative signed 64-bit observation and report clocks before
any payload or SQLite write. Missing or zero report clocks use collection
arrival time. A valid positive source clock retains its exact integer
identity even above the binary64 exact-integer range; unavailable or
malformed source clocks use the admitted report clock without modifying
the original source payload. Optional malformed derived metrics are null.
Retain nonfinite raw numeric evidence for the existing downstream grade
qualification rather than converting it into an eligible sample.

Read and retention bounds reject booleans, fractional values and invalid
ranges. A zero read limit and retention with no bounds do not open or
create a store. Explicit zero retention still has its established meaning.
Use one transaction for the complete deletion set, without committing a
caller-owned transaction. The
[Python SQLite connection context manager](https://docs.python.org/3/library/sqlite3.html#how-to-use-the-connection-context-manager)
specifies commit on successful exit and rollback on exceptions; it does
not close the connection. A failed initial schema setup closes the owned
connection and clears its reference so that a later open can retry.

## Raw telemetry candidate verification

All 341 selected cases passed in source Python 3.13, locked Python 3.11
and installed Python 3.14. All 66 measured changed executable application
lines had coverage. The prior source failed 33 of 35 selected regression
cases. The source distribution and rebuilt wheel matched 636 application
modules, including exact installed telemetry code. All 14 publicly
named telemetry methods now have applicable argument and result sections,
from eight missing docstrings, five missing argument sections and eight
missing result sections. The rollback and clock tests used disposable
SQLite and synthetic reports only; no original population was pruned
and no live provider or model was called.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `35fdd265cb97bb5789984e5f9cb9575f43eae6b93b6e6a84c8cde03904d9ba35` |
| Locked JUnit | `f67da66a654665f045d68e046e410c4baa1608d69ce98c46660211ffb5ed53cf` |
| Installed wheel JUnit | `03c1e2f59fc0324f1866d85a9ea8cbf85417ea71db48d8f1edd9b1bdfc6d27c3` |
| Source distribution | `6166919e8fb9855b3bffa1dfc71ae2b0eaf3a8d9df7f3990c66c2bd2b625b857` |
| Wheel built from source distribution | `2c9836baee6649824274cf2ffbddcf1c632177e76fb9ebfbf8a5d872aaf67656` |
| Prior-source regression JUnit | `386c406e582498c9f2b029eff80667392a6273cb4f1bd62b57bf7668c03dfb86` |

## Qualify compact status and preserve plain terminal output

Both status entry points now use the strict selected profile loaders.
Malformed or ambiguous saved settings produce exit status two and no
success report, without replacing the original documents. The JSON
configuration report also rejects nonfinite values from an injected
loader before publishing any output. Valid public fields and credential
redactions retain their output shape.

Read at most 64 KiB plus one byte from the selected worker heartbeat.
The shared strict decoder rejects repeated fields, nonfinite numbers
and invalid JSON; the observation remains unchanged on disk.
[Python 3.14 JSON behavior](https://docs.python.org/3.14/library/json.html#standard-compliance-and-interoperability)
and
[RFC 8259](https://www.rfc-editor.org/rfc/rfc8259.html#section-4)
describe why a permissive decoder cannot qualify an ambiguous object.
A clocked heartbeat still needs an exact integer between the selected
control clock and the observation time. Legacy unclocked heartbeat
compatibility and the durable Stop and ledger projection remain intact.

Terminal frame headers and body rows now share one fitting routine.
Plain output strips SGR styling even when an input was already styled;
there is no gratuitous reset on a plain truncated row. Styled truncation
preserves complete SGR sequences and resets an unterminated style before
the padding and border. Wide/fullwidth code points occupy two estimated
cells; nonspacing marks and format characters occupy zero. Narrow
characters use one cell. This is a documented code-point estimate, not
a claim of exact emoji or terminal-specific grapheme layout.
[Unicode Standard Annex 11](https://www.unicode.org/reports/tr11/)
explicitly distinguishes East Asian Width from a complete terminal
layout solution. The [NO_COLOR convention](https://no-color.org/)
requires any nonempty value to disable automatic styling. Windows
descriptor lookup failure now declines VT support.

A local synthetic ASCII frame benchmark measured the median of nine
alternating 5,000-frame batches. Plain rendering changed from 9.296 to
6.531 microseconds per frame and output from 1,131 to 1,127 bytes.
Styled rendering changed from 10.506 to 7.205 microseconds with the
same 1,153 bytes. Both comparisons retained identical unstyled rows.
These are local CPU observations, not a physical terminal guarantee.

## Combined status and terminal candidate verification

The source Python 3.13, locked Python 3.11 and installed Python 3.14
scopes each passed 346 cases with one identical Win32-only skip and
zero failures or errors. All 101 measured changed executable application
lines had coverage. The exact source distribution and rebuilt wheel
matched 636 application modules. The test scope included selected
profile reconciliation, local status, shell and terminal capability
regressions. The prior status implementation failed 48 of 56 selected
cases; the prior style implementation failed each of nine new checks.
No actual account, model server or accelerator was needed.
All four operator status and 15 terminal styling functions now have
applicable argument and result sections.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined source JUnit | `69aa7f588b97ad44f0e6b1158f419f63c6e0ca69cac5b89a879d17122d21efeb` |
| Combined locked JUnit | `e4667ade2cd84182ccb0ff100bd0a096d9a431cca358d9a4e81b5404806c4a43` |
| Combined installed wheel JUnit | `742d1470e50e40c8df0ba7c9591476a685e4090b2999690b246ff59d1823fdd6` |
| Source distribution | `135f0b15f099d5845f629f170555008fc8739237cd6ab0d8862aaf8bf4f27e0b` |
| Wheel built from source distribution | `c0b4605b532b72ba18a91d3715ef9d3c8cffd2b62fc0015d07c50dccae625a1b` |
| Prior-source status JUnit | `5f34cd5a96d023b5080b14f799292025bd1a253843f6c250e19f5b19e9b5d891` |
| Prior-source style JUnit | `12b2680f964d4c66c6a6ff6db0ec73f6168b3634c7495169c01e160932566f0a` |
| Terminal frame comparison | `ab24cda8c21dc6fe1295b2d63dde2449c3fef2909c409d8b688ade5e1d471ef1` |

Locked Python 3.11.18 compiled all 2,252 tracked Python files at
`17b8d2c6`, containing 1,106,347 lines. The eager local import inventory
counted 636 application modules and 2,530 edges, with no unresolved
target or cycle. The public contract inventory counted 5,074 functions
and methods across 629 modules: 3,041 missing docstrings, 2,726 missing
argument sections and 3,972 missing result sections. All 14 telemetry
contracts have applicable argument and result sections.

| Inventory artifact | SHA-256 |
| --- | --- |
| Ordered Python source manifest | `beea163a4217c523a8a33fce93c5582d5ddb749c6f35887a01402f971c4d04cc` |
| Ordered eager local import edges | `50ad0912c051f15795eb4b08d3bce88ea012ed6552dbaad25df5114b1c9fc9ec` |
| Public function and method documentation inventory | `09f79c4ddd83c50c97fd9bc45f1699ee5baa98c7db3321e6c3ea41bdf2b7568c` |

Hosted Linux at `79f5dafb` completed with 13,700 passes, 99 skips,
the identical eight historical-input failures and zero errors.
The failure identity digest was
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.
All 79 measured changed executable application lines had coverage.
The job remains failed because the original inputs are not restored.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47507740575/job/145635770887)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47507740575/artifacts/15929357568)
(`86eea14da6dc5e4de6f625dd52215b3b5f1054ea4745ac8c10875e3bdaa896e1`)

Both hosted native Windows and locked Python 3.14 wheel jobs
passed at `17b8d2c6`.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47510627255/job/145644822618)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47510627255/job/145644822754)

## Rank candidates with one retained gate evaluation

The registered objective's acceptance is precisely the absence of
rejection reasons. Evaluate that gate once per candidate, reuse the
ordered reasons in the retained ranking row and preserve finite raw
scores for rejected candidates. Explicit custom objective implementations
retain their independently supplied acceptance and reason methods.

A nonfinite or unrepresentable raw score cannot qualify a candidate.
Retain null as the unavailable raw score and append
`objective_score_unavailable` to any existing rejection reasons. Keep
negative infinity only as the existing in-memory rejected-candidate
ordering sentinel. Accepted finite candidates sort descending with
stable ties; rejected candidates retain their source order. The
[Python sorting guarantee](https://docs.python.org/3/library/stdtypes.html#list.sort)
preserves the relative order of equal keys. The preset formulas and
economic criteria were not changed; the incorrect formula descriptions
were corrected to match their implementation.

Seven alternating local CPU batches ranked 100 synthetic, already
computed observations, half accepted and half rejected. The prior and
candidate ranking rows were identical for every finite score; the
median changed from 45.885 to 31.755 milliseconds. The measurement is
a local ranking overhead comparison, not a model or financial result.

## Objective ranking candidate verification

All 133 selected cases passed in source Python 3.13, locked Python
3.11 and installed Python 3.14. All 18 measured changed executable
application lines had coverage. The prior implementation failed eight
of ten selected regressions. The source distribution and rebuilt wheel
matched 636 modules, including exact installed objective code. All
nine publicly named objective functions and methods now have applicable
argument and result sections, from two missing docstrings, five
missing argument sections and seven missing result sections. The
training-suite tests used existing synthetic CPU fixtures; no original
economic population, actual model server or accelerator was used.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `093b04289396b75a3dc84e269814d71cc0679b62df012e6eb8965d1709edf462` |
| Locked JUnit | `f9a1ec33b8df1b8f6808c6ac53b325670dae802dcd614eba4450af7745c5d1ee` |
| Installed wheel JUnit | `93504cd53785700587413f4928237cb68143deb083d1b16a1991119b809138e3` |
| Source distribution | `2e02e056f9b8ec2c95fe5a224ab13ad99408e2f2126894efe14101192375892f` |
| Wheel built from source distribution | `6a1547acf9aeb3b4d5103e4b9b4ac3eeb2838a7fc7bdd060a21620f38c91b35e` |
| Prior-source regression JUnit | `402f5c9ebf7a6a9132176b0c0504e4d3760f7f1625f32fa31151d51e0e90a57f` |
| Finite ranking overhead comparison | `52914dcc24fffb54603a0dbf4871bc57a1d3cb380f7c0a6727b7436e1aed37d5` |

## Admit API budget scope and freshness before sampling

The local budget command validates exact nonnegative freshness counts,
boolean options, the selected database path and conflicting refresh
policy before loading the profile or reading the cache. It strictly
loads the saved configuration for both entry points. The established
automatic refresh range of 60 to 120 seconds is unchanged, including
the 90-second default for an absent or zero command-level setting.
The direct freshness predicate admits an exact nonnegative maximum
age, including zero, and returns false for invalid limits.

The latest retained budget payload must not contradict its selected
market. A legacy payload with no explicit market retains compatibility,
but a payload with a conflicting market is unavailable. Do not search
backward for a different sample or change the original database. The
generated report requires a nonnegative exact generation clock.
JSON rendering rejects nonfinite values rather than publishing an
unusable report. The existing distinction between explicit refresh
failure and automatic refresh fallback remains intact.

[Binance Spot limits](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/limits)
and
[USD-M Futures general information](https://developers.binance.com/docs/derivatives/usds-margined-futures/general-info)
describe the response counters. Retain the market identity and
observation clock with those counters instead of pooling unlike scopes.

## API budget candidate verification

All 76 selected cases passed in source Python 3.13, locked Python
3.11 and installed Python 3.14. All 50 measured changed executable
application lines had coverage. The prior implementation failed 31
of 39 selected regressions. The source distribution and rebuilt wheel
matched 636 application modules. Tests cover strict local settings,
malformed limits, exact freshness, cached-only compatibility, scope
mismatch, public-client ownership and the existing fallback policy,
using disposable SQLite files and fake observations only.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `617b1772ef0164a8cc908f403cd8ec30b0807499f85b596756871b77316ee5f2` |
| Locked JUnit | `34366d340c9ba941c9918a1ab0ad23779f27dd4953fbc684eb2fe722cf6b6498` |
| Installed wheel JUnit | `a99a004850cbc6bd0303d0e4685cd9813f7ac379e9a8ff85785698dce67a5968` |
| Source distribution | `05e8310ae4266e6dd19778c0f543cdd90b9d757c258697f0272b03e7c94b7917` |
| Wheel built from source distribution | `a52dbf6c4d4a58f4a67d5fdfd24d28e258051877846b1cb67ae18f5cd3695aeb` |
| Prior-source regression JUnit | `41d1e7de2975c7948045fc5845b91e4ba512fba1c993d70a62852771b920fb88` |

## Qualify exact execution observations before a simulated fill

The existing adverse fill model retains its valid basis-point formulas,
causal daily-volume preference and bar-volume fallback. Native trade
counts are admitted as exact nonnegative integers, without losing
identity above the binary64 exact-integer range.
[Binance Spot market-data documentation](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints#klinecandlestick-data)
identifies the reported trade count and both volume units. Unusable
optional volume or an unrepresentable derived quote notional retains
the existing unavailable-volume fallback, not an observed zero.
A large finite price range computes its midpoint without overflowing.

Validate the immutable execution assumptions once at construction:
finite nonnegative spread and component costs, exact nonnegative
latency and a liquidity haircut between zero and one. Admit an exact
buy or sell direction and finite quote notional. The magnitude retains
the existing signed-notional compatibility. If the daily executable
volume underflows, use the existing bar-volume fallback. A nonfinite
total cost is invalid; a nonpositive or unrepresentable fill price uses
the unavailable-price sentinel. An already-open replay position cannot
apply an unavailable exit price to cash. The buy/hold and label
comparators retain their existing treatment of an impossible fill.

Local synthetic comparisons used seven alternating 20,000-call
batches with identical finite result fields. The median row-assumption
calculation changed from 5.095 to 4.914 microseconds. A fill with
reused validated assumptions changed from 1.596 to 1.839 microseconds.
Validating the immutable record once avoided the much larger overhead
of re-parsing every cost component at every fill. These are local
calculation timings, not economic or market-execution claims.

## Execution observation candidate verification

The selected 332 cases passed with 322 passes and ten optional
capability skips in source Python 3.13, and 320 passes and 12 skips
each in locked Python 3.11 and installed Python 3.14. There were no
failures or errors. All 80 measured changed executable application
lines had coverage. The prior implementation failed 48 of 58 selected
execution contract checks. The source distribution and rebuilt wheel
matched 636 application modules. All 14 publicly named execution
simulation functions and methods now have applicable argument and
result sections, from six missing docstrings, 11 missing argument
sections and 14 missing result sections. No accelerator or original
economic population was used for this candidate.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f12e0fa85075614c65e05c8bf3319e72605399663d6af95e6848cfc440d13642` |
| Locked JUnit | `0c56346a246ebcf72d24be86d9bd75ba564143e96e7e06e7f72eab49d0b872f7` |
| Installed wheel JUnit | `dacd3874c341908e559c5df8822fd18daa2bf6a91007a9c4561360801ecd17ea` |
| Source distribution | `80dd41f6c54e2837042363f4d353e7bcabb84adde44315fc8212bc8a64a62b13` |
| Wheel built from source distribution | `771fbb35f36dec9b35726aa6bbe7ec7be6e2298efada4d10cb2c7e2dd26bd8d2` |
| Prior-source regression JUnit | `e9727caed65b513e129f46586f27a46d784e6cf48553b8446dc20f69baaf4810` |
| Finite fill and assumption comparison | `4e94443e48c41e0dcb51cc53a70c3a7d50fb95500e171cf9b8e4843b75d1329f` |

Locked Python 3.11.18 compiled all 2,254 tracked Python files at
`0a484738`, containing 1,107,122 lines. The 636 application modules
and 2,531 eager local import edges had no unresolved target or cycle.
The public contract inventory counted 5,074 functions and methods
across 629 modules: 3,031 missing docstrings, 2,704 missing argument
sections and 3,948 missing result sections.

| Inventory artifact | SHA-256 |
| --- | --- |
| Ordered Python source manifest | `e7cc14c025768ed54155b835288c7b59436a15b939bc5f815f4d08b12c7e72d7` |
| Ordered eager local import edges | `d9563fd053aea1f13f0229ecc88b7c3990cdf99f20d0a4b314a26771616f8877` |
| Public function and method documentation inventory | `afd25d0ac4f89b2aa74b083ff01649818c2e9dbe3c15fc8bcb71ecfcc5e23af8` |

Hosted Linux at `17b8d2c6` passed 13,939 tests with 99 skips,
the exact eight original-input failures and zero errors. All 66
measured changed executable application lines had coverage.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47510627255/job/145644822809)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47510627255/artifacts/15930327449)
(`e76a6b42bdb4711c345a13964b16eacf4a0e4bec16438b74452b0d9212a51190`)

Both hosted native Windows and locked Python 3.14 wheel jobs
passed at `0a484738`.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47512839201/job/145651792435)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47512839201/job/145651792530)

## Reuse causal rolling liquidity and matching-session windows

Replay now computes the existing liquidity and same-UTC-session
medians with a bounded rolling window. Keep one sorted trailing
volume list and one sorted list per observed UTC weekday/hour/minute
bucket. Evaluate the current row before inserting it into history;
evict the outgoing observation and its exact bucket membership.
Storage remains bounded by the selected lookback, including removal
of empty buckets. The direct single-row live and batch replay paths
share the same median and risk-adjustment formulas.

Read each used volume and optional UTC clock once. Disabled guards
and warmup-only sequences do not read observations; a disabled
session guard does not read clocks. Malformed explicit volume or
policy bounds are rejected instead of inventing an observed zero;
legacy absent volume retains its established zero fallback. Exact
millisecond clocks determine UTC bucket membership, and an invalid
clock cannot match a session. Active meta-label sizing cannot admit
a nonfinite, negative or oversized multiplier.

The [Python bisect performance notes](https://docs.python.org/3/library/bisect.html#performance-notes)
describe logarithmic location and linear list insertion. The
rolling design avoids sorting an entire trailing window and
re-decoding all its clocks for every row; it does not claim
logarithmic list shifts. A synthetic 10,000-row, 96-bar, 30-second
comparison produced identical risk flags, thresholds and multipliers
for every row. Across five alternating batches, median time changed
from 891.550 to 31.824 milliseconds, about 28 times faster.
This is a CPU calculation comparison, not a trading-performance claim.

## Rolling liquidity candidate verification

The 280 selected cases passed with 270 passes and ten optional
capability skips in source Python 3.13, and 268 passes and 12 skips
each in locked Python 3.11 and installed Python 3.14. There were
no failures or errors. All 125 measured changed executable
application lines had coverage. The previous implementation did
not pass any of the 25 selected numeric and observation-contract
checks. The source distribution and rebuilt wheel matched 636
modules. The new tests additionally compare 18 combinations of
lookback, session width and dynamic policy with an independent
direct causal reference and verify that no future row is read.
All five publicly named liquidity/session functions and methods
have applicable argument and result sections. No original market
population, venue, model server or accelerator was used.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `05c4591f153dfa7946c135d46f61a350321ab943380ada75815dd11e614ddf1f` |
| Locked JUnit | `7f425e77c14a171bc4d1e558a801fe5b7e11b43150f1528770f3da32b2ebe4bf` |
| Installed wheel JUnit | `11eef3a65e99452a832bba6b7111b8bc9571c858d62f0b15a646dcca56ed749e` |
| Source distribution | `1afe848b9783476fb02f8326df6ef883dea2505c65f85d8cd1211bd317f74a11` |
| Wheel built from source distribution | `1b36ab28a5ad04d36f72d181ed832107704f80dbc8ec9eb47d5b15127ba6a2a5` |
| Prior-source regression JUnit | `65722bd64b5961dd9485e59e7ae1dd54d09d4b8d9d0b70af1058b876111e9f23` |
| Exact rolling-window comparison | `33b4aac49fbc7e9025a86b6d378675bbb1eb2f3a029c0618907411da262c21f4` |

## Distinguish unavailable price observations from valid position exits

The shared position lifecycle now admits exact three-state directions,
nonnegative native holding and neutral-signal counts, and a boolean
neutral-exit flag before applying any exit condition. A neutral streak
cannot overflow the signed 64-bit count range. Return fractions and
price barriers retain their established ordering: take profit, stop
loss, reverse signal, time limit, then the enabled neutral-signal
exit. Zero remains the disabled price or time barrier.

Invalid price evidence does not become an observed zero or a price
barrier hit. The decision retains the ordered unavailable field names;
independent reverse, elapsed-time and neutral-signal conditions remain
eligible under their established policy. This preserves the legacy
compatibility of malformed price evidence while making its absence
explicit. The decision is a local observation, not an authorization
to dispatch or reconcile an order.

## Typed position-exit candidate verification

The selected 315 cases passed with 305 passes and ten optional
capability skips in source Python 3.13, and 303 passes and 12 skips
each in locked Python 3.11 and installed Python 3.14. There were no
failures or errors. All 41 measured changed executable application
lines had coverage. The prior implementation failed 52 of 58 selected
contract checks. The source distribution and rebuilt wheel matched
636 application modules. Tests cover the shared exit decision, paper
and fake signed close workflows, exact large counts, malformed
price evidence and the original exit priority. No actual venue,
account, original economic population or accelerator was used.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a49ea340bfe19695f858533cb8d89766f9fc6795911947516e47cd7e1a2fcb21` |
| Locked JUnit | `69ab344fe10cbf1e0c13579ba5314757121b28beefdc2cc129c1d188c32c24a3` |
| Installed wheel JUnit | `f8e1a8e7f117233c8f99ac3d34ec602cfa8ba7996846a6fbb0716fa4a3242004` |
| Source distribution | `c85a14c279808048fb3ddc1069638df0f151f41a6268ef9e3844ae728bc1edd8` |
| Wheel built from source distribution | `d492cd050d9050c084dc6a98c7e8894588c43089e9e4f81541a52b824b4eead7` |
| Prior-source regression JUnit | `2d8e950b7212f8037258bb799fcc3bbc64b95f36b988a8cb1c31f41352562b1f` |

## Admit exact saved feature signatures in the lightweight contract

Move standard signature construction to the ordered feature contract
module, retaining the existing import from the feature-building module.
Accept exact positive windows with the long window no shorter than
the short one, a finite nonnegative label threshold, and a nonempty
version identifier without signature delimiters. The ordered feature
selection requires actual known names; do not stringify an object or
accept an unordered mapping or set as a feature order. Preserve the
first occurrence of each valid name.

The original stable signature field order and numeric formatting
remain byte-identical for valid settings, including the established
equal-window and zero-threshold cases. Load the shared exact numeric
parser only when constructing a signature, so importing the
configuration module does not load additional handlers. The isolated
contract test verifies signature construction after package
initialization with feature-building and numerical modules unavailable.

Nine alternating cold local process comparisons yielded identical
selected signatures. Median import-and-render time changed from
61.306 to 52.782 milliseconds and loaded modules from 172 to 171.
The configuration import retained 172 modules, with medians 47.351
and 47.707 milliseconds. These are local import observations, not
a model inference or accelerator qualification.

## Standard feature signature candidate verification

Source Python 3.13 passed 580 of 584 selected cases with four
optional capability skips. Locked Python 3.11 and installed Python
3.14 each passed 579 with five skips. All runs had zero failures or
errors. All 27 measured changed executable application lines had
coverage. The prior implementation failed 20 of 26 selected contract
checks. The source distribution and rebuilt wheel matched 636
application modules. The scope includes retained standard and
advanced model compatibility, configuration, audit and readiness
tests using existing synthetic CPU fixtures only.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2d842e9161cfca85595fb5eb47c64fc0f3f0345390a3285329d3d6f29ef3e426` |
| Locked JUnit | `b95439f6a05649b0950ecd0758186639a8829fd0e7c1daa7d1f3f25092652755` |
| Installed wheel JUnit | `7d25c5d661bb56765172830d2e44398f94d3588bfea40cb3dae9c1cebd69055f` |
| Source distribution | `5be3a5df994d09daa113051a31aed3f2e7bef0352864de62918db23903d47dcf` |
| Wheel built from source distribution | `36293d834c80d52ea0021ac57e3b2f8f39fc0cee80606c63b5fff5447ca0f75c` |
| Prior-source regression JUnit | `45443906bcaf8298dc512c72c714b3821a091e09674b1a82cd206de4323407ee` |
| Cold signature/configuration comparison | `c0ea5e62e15d01463c6a71fe3d777ec06429e88e2019100e02d9197ea16e8205` |

Locked Python 3.11.18 compiled all 2,255 tracked Python files at
`6b36bf1c`, containing 1,108,241 lines. The 636 application modules
and 2,534 eager local import edges had no unresolved target or cycle.
The public contract inventory counted 5,075 functions and methods
across 629 modules: 3,023 missing docstrings, 2,689 missing argument
sections and 3,928 missing result sections.

| Inventory artifact | SHA-256 |
| --- | --- |
| Ordered Python source manifest | `8e2ea9c9bcb9cbf08fcd0dacfa25adef71f1d6c0e03f5833386ac40982cdfbc8` |
| Ordered eager local import edges | `ea7229e798e00457ede227d0e07ae0aa8f671d4242fb37fb917d2f6ebc7df27a` |
| Public function and method documentation inventory | `0970c3c228d12fab5a7daccb3ffcdbce3cd2f9dba5e6fe562e8cc8228322b88f` |

Hosted Linux at `0a484738` passed 14,055 tests with 99 skips,
the exact eight original-input failures and zero errors. All 50
measured changed executable application lines had coverage.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47512839201/job/145651792279)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47512839201/artifacts/15930718656)
(`9e0b530968219ea76d2c494cccc81ddb0a35b5a2b1897f9cc780d33a83afc842`)

Both hosted native Windows and locked Python 3.14 wheel jobs
passed at `6b36bf1c`.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47515103111/job/145658768752)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47515103111/job/145658768974)

## Admit exact interval scopes and Gregorian clock boundaries

A candle request requires a recognized Spot or USD-M futures market.
An unknown market cannot inherit futures intervals or the 1,500-row
cap; the predicate returns false and the explicit market lookup or
validation rejects the input. The native registry and its case-sensitive
minute/month distinction remain unchanged. Current primary documentation
describes the
[Spot kline endpoint](https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md#klinecandlestick-data)
and the
[USD-M futures market-data endpoint](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data),
including their distinct row caps and signed 64-bit request clocks.

Admit exact signed 64-bit timestamps before elapsed-window, fixed-edge
or UTC month calculations. Require a positive exact fixed cadence and
ordered observed edges, with genuine boolean open/close clock selection.
Preserve whole-period rounding, optional request bounds, nominal 30-day
monthly estimates and the existing no-slot monthly window semantics.
Use the Gregorian calendar for actual monthly openings and inclusive
closes, including leap years and years one through 9999.

## Interval scope candidate verification

All 418 selected cases passed in source Python 3.13, locked Python
3.11 and installed Python 3.14. All 51 measured changed executable
application lines had coverage. The previous implementation failed
37 of 65 selected interval contract checks. The source distribution
and rebuilt wheel matched 636 application modules. Tests cover
typed clocks, unsupported products, exact boundaries, retained
coverage, local data-health and fake public acquisition paths.
No real provider or original evidence population was used.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `36268e6e1dfe83a620c18522b86017cf22c8f9e58a9e0d01ddeec4a5aca93508` |
| Locked JUnit | `bf785625f3fa9d141924784877c706f932fad1bf3480d86eeabdd21bd2859595` |
| Installed wheel JUnit | `bc88d226d0808a623d2046f8b589ffe5dfa46995d6cf088d5b1398cf1ed5d1e3` |
| Source distribution | `e3dadc3c455c2697da2695f9dbcf9dffbded80ceeeb86b6b512a51ea1341a785` |
| Wheel built from source distribution | `02d21f42ac093ef8f295efaaef2ad31608daae22b9c8677ff9354ed376506794` |
| Prior-source regression JUnit | `b2b9b04dd591d3e7a99c9d971765c1ac6684d771b283cb4e4291ef9e0a120f4f` |

## Preserve normalized asset identities and deterministic universe order

A symbol must originate from text containing an ASCII alphanumeric
symbol, optionally separated by one slash or hyphen. Reject non-text
objects, non-ASCII transformations and malformed separators instead
of converting them into an apparently valid symbol. Existing valid
uppercase, lowercase and base/quote shorthand retain their exact
normalized identity. The
[Binance Spot glossary](https://github.com/binance/binance-spot-api-docs/blob/master/faqs/spot_glossary.md)
distinguishes the base and quote assets of a symbol; do not invent a
different quote when normalizing a fallback.

Preserve first-occurrence order for ordered inputs and use canonical
lexical order for unordered sets. Mappings and binary values are
not symbol collections. Normalize explicit fallback entries without
substituting a different default pair for each malformed member.
Equal-weight allocation consumes the normalized selected iterable
directly, including comma-separated text. The supported major-asset
and quote registries are unchanged; local identity normalization
does not qualify an actual exchange symbol or account.

## Asset identity candidate verification

All 486 selected cases passed in source Python 3.13, locked Python
3.11 and installed Python 3.14. All 23 measured changed executable
application lines had coverage. The prior implementation failed 13
of 21 selected contract checks. The source distribution and rebuilt
wheel matched 636 application modules. Tests cover valid major
symbols, malformed text, non-text inputs, deterministic order,
explicit fallback scope, allocation and fake archive/acquisition
paths without invoking a real account or provider.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `3233258034378d407692d6d36848cd551bd3e65137a0eefdfddc2ecf84d10d10` |
| Locked JUnit | `bd48453a7c9576e7bea57fff283cbd9c56fb63a38351ac17947121dc1aae5857` |
| Installed wheel JUnit | `51c65b2e230d52fa8ffd53996292b250ef053de8eeb68789bc0739e1fd81e54f` |
| Source distribution | `b46975c9445c72df8d4956a33d0af2acdc0720ed1ce6c55cae0856f81d24e85d` |
| Wheel built from source distribution | `d6c09fc914168d0f2b5f6a0893a54edfdfbcb45951fce7d64692a0f8a0822573` |
| Prior-source regression JUnit | `cc921e0198df6683e76f7c45462aff4d5b194c74d25c39412db80fe403ba60cd` |

## Admit one typed meta-label policy and retain its selected branch

A persisted enabled meta-label policy must retain exact signed
64-bit counts and chronological clocks. Boolean values cannot
satisfy numeric precision, threshold, return, cash or bootstrap
evidence. Require actual digest text and the established
chronological split, minimum action population, after-cost
expectancy, and bootstrap lower-bound conditions.

Normalize split, thresholds and each executable action once for
the current decision. Compare the normalized validation population
and action counts instead of converting an original field a second
time. The decision retains the same admitted numeric action fields.
Malformed explicit enabled flags and invalid probability, direction,
market or threshold observations skip the entry. Valid missing
or disabled policies retain primary-model compatibility. Valid
take, downsize and skip formulas, chronological population construction
and training criteria were not changed.

Seven alternating 10,000-call synthetic batches compared all three
valid decisions field for field. Median policy admission and
application time changed from 20.861 to 18.831 microseconds.
This measures local decision overhead, not model or financial
performance.

## Meta-label policy candidate verification

The selected 315 cases passed with 305 passes and ten optional
capability skips in source Python 3.13, and 303 passes and 12 skips
each in locked Python 3.11 and installed Python 3.14. There were
no failures or errors. All 108 measured changed executable
application lines had coverage. The prior implementation failed 33
of 35 selected typed-evidence regressions. The source distribution
and rebuilt wheel matched 636 application modules. All seven
publicly named meta-label functions and methods now have applicable
argument and result sections, from three missing docstrings, four
missing argument sections and seven missing result sections.
The tests used synthetic local policy and replay evidence only.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b608724afdd46c349f0f9d06f70b61c6b6add48426d36ee950a9ae0a87b46d6f` |
| Locked JUnit | `1468507ee89edadaa218b86febd9532754a6d9e797f23c4df85146e9f842385f` |
| Installed wheel JUnit | `e4c86bfaa51b44f8a9ba9820319beb5ad7157468ab0d1bf646a61a927fac764b` |
| Source distribution | `f5389bf47c6560c9e3e94de609386baacfc9206df3ec6c76600711474eaac331` |
| Wheel built from source distribution | `0a514d07d5ab8d454ce19d7fd82abd57aea61715b784153ad82bfad25c9e07b8` |
| Prior-source regression JUnit | `52cfd65a73dce3d3a115652aeef455d009de91f060353fca4c018f158fbfe9b5` |
| Exact policy decision comparison | `0877e334441914515f176e7ab335aaf83a58915e9947f3b60daaa382cbef5c6a` |

## Keep the agent entry points compact as the implementation plan grows

The full source verification at `bc04322e` detected one new
documentation regression in addition to the eight known original-input
failures. The compact entry points together were 17,078 bytes,
above their 16,384-byte budget. Consolidate the repeated reports
into subsystem routes to the existing detailed implementation guide
and retain every source-bound verification receipt. The complete
handoff module passed all 16 cases after the repair; the combined
entry points now occupy 11,116 bytes. The
[full checkpoint receipt](../historical-input-restoration/missing-original-inputs.md#cpu-verification-after-feature-interval-asset-and-meta-label-identity)
retains the failed result without rewriting it.

Locked Python 3.11.18 compiled all 2,256 tracked Python files at
`bc04322e`, containing 1,108,984 lines. The 636 application modules
and 2,536 eager local import edges had no unresolved target or cycle.
The public function and method inventory counted 5,075 contracts
across 629 modules, with 3,020 missing docstrings, 2,685 missing
argument sections and 3,921 missing result sections.

| Inventory artifact | SHA-256 |
| --- | --- |
| Ordered Python source manifest | `57a0ec06cb0d37b9cc5c45d2fe71c916068516c5858957974b9f1fbc01183e06` |
| Ordered eager local import edges | `b267ee55d2a40a472faaca0b8c1c83d481874ba1190c88e0eab0350c3d854d12` |
| Public function and method documentation inventory | `2e16e36a30922984352ae6deae37ed8ac9394bbd0069feb3f017545e0369c909` |

Hosted Linux at `6b36bf1c` passed 14,213 tests with 99 skips,
the exact eight historical failures and zero errors. All 41
measured changed executable application lines had coverage.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47515103111/job/145658769098)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47515103111/artifacts/15932212216)
(`2823f70017fcde6f7b1df53136d013cd7441eeb78ad1b7d857a21eab786146e0`).

At `bc04322e` the hosted native Windows and locked Python 3.14
wheel jobs passed. The Linux suite was not yet complete at this
documentation repair.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47517486498/job/145666159126)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47517486498/job/145666159187)

## Qualify the explicit USD-M stream product

The current Binance USD-M documentation distinguishes the
selected product on public depth, book ticker and market aggregate
trade events. Admit a present `st` field only when it is the native
integer one. Reject contradictory values, null, text and boolean
representations before advancing capture counters, clocks, synchronized
sequence or live quote state. Legacy omission preserves the existing
selected product and symbol contract. Capture retains the original raw
bytes; timed and legacy normalization reject contradictory product
evidence, and the live aggregator resets pending observations.

Native raw and aggregate trade identities in capture statistics require
exact positive integer fields. Neither a fractional identifier nor a
numeric string can establish a fill count. Preserve the existing
non-market trade handling and the valid aggregate count formula. The
[updated provider source review](research.md#review-the-migrated-binance-product-and-stream-documentation)
records the current primary references without changing frozen
research sources or accessing the venue.

The prior source failed 70 of 83 selected regression cases. The
candidate source suite passed all 286 cases; locked Python 3.11 and
the installed Python 3.14 wheel each passed 272 with 14 optional
skips and zero failures or errors. All 19 measured changed executable
application lines had coverage. The wheel was built from the source
distribution and all 636 application modules matched. No original
market capture, real transport, account or device was used.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d7112008d7a4928e57782490a82fb4fef8923db9806013dbd99c23bc54e26d50` |
| Locked JUnit | `8af649e6fa31d12d8e69ec0e8cba903d67432993db5554ca0f762bd88bc4d2e9` |
| Installed wheel JUnit | `8ce467665f120157688d28c88ee99368f3ca4d2e7bb9f16fa7dcf026cdc75ca3` |
| Source distribution | `6e7533ad77b53e6206168a24bfffebbf0cd03b0a62ab5bb75a2cadb2ce31c7d1` |
| Wheel built from source distribution | `d084a9b9ad635d6c659f77cc5c29160b628f8b950bd94ac2bbc38d9d1104b81f` |
| Prior-source regression JUnit | `cffd74e81a3f156b24d605e77203c58b4bfd57463d89c8dd1b4c7fe96030b5f8` |

## Bind meta-label sample extraction to the complete retained outcomes

A meta-label training report consumes the exact closed trade log
from its selected replay. Require the declared closed count to
equal the retained population. Each opening time binds one model
row by an exact nonnegative signed 64-bit clock; duplicates,
reversed boundaries and unmatched outcomes invalidate the report.
Spot requires the exact long side, futures admits the exact long
or short side, and an unknown market cannot inherit Spot semantics.
Finite after-cost return and cash evidence and a finite primary
probability in the unit interval must exist. Do not silently remove
a malformed loss, convert an unavailable result to zero, or replace
an invalid score with neutral probability.

The training suite already records an unavailable-policy warning
on a report validation failure. The candidate does not change
valid sample order, chronological splitting, threshold selection,
bootstrap calculations or the meaning of a zero return. On the
existing 90-row synthetic fixture both sample and complete report
digests matched the previous implementation exactly.

The prior implementation failed 52 of 53 selected regression cases.
Source passed 358 of 368 with ten optional skips. Locked Python
3.11 and installed Python 3.14 each passed 356 with 12 optional
skips; all had zero failures or errors. All 36 measured changed
executable application lines had coverage. All 636 wheel and source
distribution application modules matched. No historical study,
external scoring provider or GPU was used.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `21f841fdc7efd8c81d6e92934424d3880ff9e7310fb82c77221ced844293097f` |
| Locked JUnit | `fe1aff4963eb1de8192b3e9751ccefae018cd5c1c996bc6cf052c189f3290f30` |
| Installed wheel JUnit | `3bb72a593d7cab37868b62e5613aa16c1feee86229e635bc77b6c947d95f6276` |
| Source distribution | `8daa5333da5b3fd389d7cfa67a20db1f0ec27173431c98e8f232c727235b412c` |
| Wheel built from source distribution | `9e1d1f9d6c8469be2d586e2c0d126a92f86f072de0185f70a6c36dc3f2b1456e` |
| Prior-source regression JUnit | `c23ea4aef2c00e0a08de709502359f2aa41d8b58f5f052be25d847840b3510fa` |
| Exact synthetic sample and report parity receipt | `d4ade7805007d54c1ea02765dd9287129f52967bbd5813fad567cfa0cd7c76d5` |

## Admit exact native live observations and reuse the qualified quote

Native capture and replay clocks and identifiers are signed 64-bit
integers, retained without floating-point or string coercion.
Live aggregation requires the exact selected native symbol, an
explicit valid event clock, valid transaction clocks and identifiers,
and finite positive market amounts. A legacy omitted transaction
clock still uses the established event-clock fallback; an explicit
malformed one is not equivalent. An invalid or regressed exchange
clock invalidates pending observations and resets coordinator feature
history before further inference.

Each valid quote is parsed once and the same qualified numeric values
become the current executable observation. An exact duplicate retains
the prior quote. Allocate a second accumulator only when the first
event for that second arrives. Preserve existing fingerprint,
chronological and fee-independent aggregation behavior.

An exact comparison of 20,000 synthetic quote and aggregate trade
events produced identical 100-second output digests. Across nine
runs each, the local median fell from 136.878 ms to 111.601 ms; the
measurement is CPU-only and does not establish live latency.

The prior source failed 41 of 87 selected regression cases. The
candidate source passed all 373 cases; locked Python 3.11 and
installed Python 3.14 each passed 359 with 14 optional skips, zero
failures and zero errors. All 61 measured changed executable
application lines had coverage. All 636 application modules matched
between the source distribution and installed wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `6f0334e61570e3881e50ec9b09f1a646501283baa11b72b8da02ac2d134c9f64` |
| Locked JUnit | `58ea012d24805014a42a9d474697c707482892a78c33d99848f8da33c805e3c5` |
| Installed wheel JUnit | `40ba0e54da3fd7223e85ce8d6840bc506bf110ab96b1e031da2f6171186c3c29` |
| Source distribution | `a02e06cbbc472d800b7a6e616749dfe47e1483a12f9663e78e7ca6ccd3fd3a91` |
| Wheel built from source distribution | `6cda8d370914058f60e2a2e513633db7d24e51e7088d78b5ffb2e801af810903` |
| Prior-source regression JUnit | `11cfe4c51961fbb9143135abea3a03438c98880e295ad22b59fc1e0914a7025c` |
| Exact aggregation and timing comparison | `51085c0c70604bba625a4170e8732a1e87adb97818353fa27acbcf1399a4409f` |

## Preserve exact physical receipt clocks in shadow replay

The no-order replay validates its finite declared clock offset,
exact settlement delay, optional entry cutoff and snapshot receipt
before opening the source. Each raw line requires ASCII decimal
nanoseconds within the signed 64-bit range and a nonregressing
physical receipt, including ignored depth observations. Require
the selected symbol and the native USD-M event scope; reject a
contradictory combined envelope or an unsupported event instead
of silently discarding it.

Compute the exact floor of the binary floating-point clock-offset
estimate in nanoseconds once. Each corrected whole-millisecond
clock is then an integer addition and division, preserving the
documented snapshot availability interpretation and eliminating
per-line float rounding near a millisecond boundary. Independent
rational comparisons cover both sides of nanosecond and signed
64-bit boundaries. A fixed-clock synthetic replay retained the
exact same output digest, including 44 decisions, 13 virtual trades
and zero submitted orders.

The prior implementation failed 42 of 51 selected regression
cases. The source, locked Python 3.11 and installed Python 3.14
scopes each passed all 180 cases, with zero skips, failures and
errors. All 35 measured changed executable application lines had
coverage. All 636 application modules matched the source
distribution and wheel. This verifies local receipt handling, not
independent provider clock accuracy or economic performance.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `4c1f8733e7841bb789a3b364a9a0f2794260c1bec4e337d30ed78378daa13e6c` |
| Locked JUnit | `9be3169884301bc5e0eec8fb9b6d794f53923cdb8be0b15625d5957ec18094f3` |
| Installed wheel JUnit | `a6162ce998ef072126e1e6c3d82c8fc5dd26fa952420f6e96c18ee0f754ff645` |
| Source distribution | `a16fe642977cafbf2e211593917f7b66fa0b65d897aff35e3226340762a43dff` |
| Wheel built from source distribution | `18f7f75710f42cf7312af90b817a5f9762aefe9552d3548b5e56f6664d16d980` |
| Prior-source regression JUnit | `befa1fa66045de0c21e9f12618735e9df9a56543920399796a1b6852b450eab6` |
| Exact fixed-clock synthetic replay parity receipt | `1946f3d98242e72f374a644c1e36629303e7531ee22216b2214c8e75df5b62f2` |

## Bind public capture observations to their physical receiving route

The selected native symbol must exactly match a capture member. A
public depth or best-book event must arrive on the public route;
aggregate trades must arrive on the market route. If a combined
envelope names a stream, that name must match the selected native
symbol and subscription, not another product or event. Direct native
messages can still use their known receiving route. Do not reinterpret
a raw trade as the aggregate trade feed.

Retain raw bytes for a selected symbol with contradictory route
evidence, count the invalid event and leave the synchronized derivative
unavailable. Do not assign an unknown or nonnative symbol to a
selected receipt. The production synchronization call independently
checks the selected symbol and uses the exact original snapshot ID.

Four synthetic full-capture lifecycle cases compare valid, wrong-route,
wrong-stream and wrong-symbol observations using fake threads and
transport; no real provider is contacted. The prior source failed 14
of 15 selected regression cases. The candidate source passed all
439 cases; locked Python 3.11 and installed Python 3.14 each passed
425 with 14 optional skips and zero failures or errors. All 21
measured changed executable application lines had coverage. All 636
source distribution and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `7b1c02950778980807e00e0edc00521fd56d748974d02a3ae147e116ef6e2ae9` |
| Locked JUnit | `9ae2a80330b8ac0a043870dfd6862c6e4cda6e68baae1aa61bbf2d9f7e6d1b0c` |
| Installed wheel JUnit | `b040767681ad9afbf726d0cbf2a51f82ca8cb40b8b770b795e4734c124ab3c59` |
| Source distribution | `34ce50a3da80a38c6ec2d9b1fbfeffdc49aea3e78b351c0c5ee52aa3eb9af475` |
| Wheel built from source distribution | `1785ff5d80d25bd0491924146516a7d03f8f244e37bc9579ab694a0724fda1b0` |
| Prior-source regression JUnit | `9b7c24b012d78a59ad632d46dbb918e92746b710b70b49a285cd88e87e1627ef` |

## Qualify exact closed-second evidence before causal feature warmup

The streaming feature engine admits the exact selected native symbol,
a nonnegative signed 64-bit UTC-second boundary with room for its
next decision clock, exact positive quote counts and nonnegative trade
counts. Invalid symbol selection cannot fall back to a default asset.
The cadence must be an exact integer from one through sixty seconds.

Require finite actual numerical quote and tape values, including
positive trade-close prices. Do not treat boolean or string
representations as observations. Preserve valid NumPy numeric
economics, zero trade counts and the established gap-reset behavior.
Invalid observations do not advance causal warmup.

All six public feature-engine interfaces now describe their original
input, output and error behavior. The prior source failed 41 of 59
selected regression cases. Source, locked Python 3.11 and installed
Python 3.14 each passed all 245 cases, with no failures, skips or
errors. All 21 changed executable application lines had coverage.
The wheel and source distribution matched across 636 modules.

On a fixed 3,601-second synthetic population, all 107 feature values
had the exact same byte digest. Across nine 50,000-call timings,
median per-second admission changed from 2.431 to 2.850 microseconds,
a sub-microsecond cost for the additional type and range checks.
No actual capture or external model was used.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `733c8a279e71fb013a00e3ba8952fb6dd5100ab5732dc79babfdfaf7fbb53004` |
| Locked JUnit | `9d840c979396b942ccdaeddccca2498fe0a23b2323c6abe912e6f8b7eb987796` |
| Installed wheel JUnit | `3886797754245dac05903c99123d9d5404daa365bd8f0eb8554dd47e559d3cfd` |
| Source distribution | `bdca744f9c92a4885e0ee27fd3345c34edec0499d690cff586ad6e57c3efe04e` |
| Wheel built from source distribution | `5ec6af4f999b7a5e2ef402fb6145c0e738361b106125b75a291ca44f5e5666cf` |
| Prior-source regression JUnit | `64b9e0c771803136152e94f8edeba42ec05cacda2afcb53e398e4be017ef64bc` |
| Exact feature and admission timing comparison | `f2b4deaf216bac1c209e3dc841852c6ebe79d8c8960ae2440de393fef224a67f` |

Locked Python 3.11.18 compiled all 2,256 tracked Python files at
`9ea4514d`, containing 1,109,953 lines. The 636 application modules
and 2,539 eager local import edges had no unresolved target or cycle.
The publicly named function and method inventory counted 5,076
contracts across 629 modules, with 3,018 missing docstrings, 2,681
missing argument sections and 3,918 missing result sections.

| Inventory artifact | SHA-256 |
| --- | --- |
| Ordered Python source manifest | `4e53b89fc49c22be1911bc6b8746d8bd45302a00d9322dde2f7852d51489dfa2` |
| Ordered eager local import edges | `4de4198407a646314cd0f39d649af4b1984bc862077896c425b7cac0d3e7dbb4` |
| Public function and method documentation inventory | `a26cb8cdacd8ec13af72de7a1aa066dbf1a68a90804adf05057475c92a10599b` |

Hosted Linux at `bc04322e` independently passed 14,345, skipped
99 and failed the eight original-input cases and the same compact
handoff case, with zero errors. All 106 measured changed executable
application lines had coverage.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47517486498/job/145666158975)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47517486498/artifacts/15933851931)
(`4a2917c424af30bcc55ede196669a64b996e7a4c38ecdec30ce7d3b2d89d6773`).
The next exact local full verification at `9ea4514d` resolved the
handoff regression and retained only the eight historical failures.

Both native Windows and locked Python 3.14 wheel checks passed at
`9ea4514d`.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47520455842/job/145675429341)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47520455842/job/145675428940)

## Complete the public causal microstructure function contracts

Document actual argument semantics, units, results, unavailable states
and error behavior for the public capture, normalization, aggregation,
shadow replay and feature-dataset interfaces. This adds or completes
28 contracts in five modules. Together with the streaming engine and
shared validation contracts, the seven reviewed modules now contain
46 documented publicly named functions and methods.

A maintained AST test verifies each public function's actual argument
names and value-return section, including the installed source.
The prior source failed five of the seven module checks; the candidate
passes all seven. Independently remove docstrings from the prior and
candidate ASTs and compare the complete remaining trees across all
five changed application modules. They are identical; this is a
documentation-only change to application behavior.

The source scope passed all 505 cases. Locked Python 3.11 and the
installed Python 3.14 wheel each passed 491 with 14 optional skips;
all had zero failures or errors. All 636 application modules match
the wheel and source distribution. Continue per-path public contract
admission rather than blanket boilerplate or changing unrelated
implementation behavior merely to satisfy a documentation metric.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2d1db07b1ec5c6027028323abfa7b285b4c83144e9d5a5ee7a9787f06e1ad535` |
| Locked JUnit | `111c92f5af76de9d2bee041a45b7e2b539da29d4d4c96eca8378f44225a099fe` |
| Installed wheel JUnit | `aae0fbfe99b16f6ce1b277a001996327c0097d5961e88c86a9be84d63548be7b` |
| Source distribution | `91bad75e0872e5ccdfaee4a74a6d33103810c1372caca585a4838726675bd1cb` |
| Wheel built from source distribution | `a76d8af0ce8993aabe3f9d1e60353d1d6b6ce39ff89e4d84ee4f4d9cde0c2e0f` |
| Prior-source regression JUnit | `b678d6de401d74ca1e75b12facca407bd0388dcdcd839cc138409c09d1e5ad52` |
| Docstring-only AST equivalence receipt | `8ff68cd55cfd3af4846e0e2982905ba2eaeb579c0afb0e53aaa4de3d35c14b5b` |

## Validate dataset selection and lifecycle clocks without unsigned wrapping

Chronological row selection compares adjacent indexes directly instead
of subtracting them. A descending unsigned integer array therefore
cannot wrap into a positive difference and masquerade as chronological
selection. Preserve valid signed and unsigned selections and their
row-aligned metadata.

Dataset admission requires two-dimensional features and one-dimensional
aligned row evidence. Decision and exit clocks must contain exact
nonnegative integers representable as signed 64-bit clocks. Compare
the admitted chronological arrays directly, widen narrow valid clock
arrays for arithmetic without changing the original arrays, and reject
an unrepresentable lifecycle window before adding latency, horizon or
resolution. Require exact positive horizon and cadence counts and
nonnegative latency and resolution.

The prior source failed 21 of 52 selected regression cases. The
source scope passed 328 of 330 cases with two optional skips, including
the two research test modules requiring the optional Safetensors
package. The base locked Python 3.11 and installed Python 3.14
environments do not contain that optional package: the initial
collection failure is retained, and the exact supported 249-case
subset was verified separately. All 249 corresponding source cases
passed; each base environment passed 242 with seven optional skips,
zero failures and zero errors. The retained source and base identities
were compared exactly. All 28 changed executable application lines
had coverage. The wheel and source distribution matched 636 modules.
No historical research population or accelerator was reopened.

| Verification artifact | SHA-256 |
| --- | --- |
| Full source JUnit | `a6dbe52faf533efe5cc9c11ad94cef50856c94d76b87b9d995a1ef7ee83d1a28` |
| Locked base JUnit | `3a54b311197b79afa690096983a08ef3a12037fc8c75b65a87932d7833337b0b` |
| Installed base wheel JUnit | `65ca5d134ad436e9631566f71aa06b63e004ce446b179a4e70bc6f47f986b82c` |
| Initial optional-dependency collection JUnit | `a90a116f04d3221bf467269bd6927440e4fb8b9c4b87c897f2d6967640417b99` |
| Exact base subset identity receipt | `c606d9295f103e98291d3b42c5ec5528c9aea6f39ca4195c2079a74f7344e5d7` |
| Source distribution | `028c433f7eef2d56106ac8bdeb9b6649eac2139938106301b2f6b04100cdfa6e` |
| Wheel built from source distribution | `6a42c2d8cd264b0e332f85cb0e909868c17694043541601c3ee8a4de916398a4` |
| Prior-source regression JUnit | `f3399d6bd4cc5bae039a40db9764dd725021e734b9b66b77e60aa64a84e8dd45` |

## Admit shadow qualification clocks and population limits before artifact access

Shadow qualification requires an actual finite configured duration,
exact population counts and an exact bounded settlement delay and
capture age. Preserve the locked promotion configuration and its
existing minimums. A boolean or fractional count cannot satisfy a
persisted qualification threshold.

Before opening a model or capture artifact, validate the native
capture start and completion clocks, the exact sample count and
measurement clock within that capture, finite offset and round-trip
measurements, and the exact physical snapshot receipt. Require ordered
positive first and last exchange clocks and exact nonnegative integrity
counts. The same admitted terminal exchange clock determines the
existing entry cutoff; the validated offset is retained in the replay
and report. Keep the original shadow acceptance and cash formulas.

The prior source failed 43 of 55 selected regression cases. Source,
locked Python 3.11 and installed Python 3.14 each passed all 301
cases with no skips, failures or errors. All 37 measured changed
executable application lines had coverage. Source distribution and
wheel matched all 636 application modules. The fixtures replace
model loading and artifact reads when proving invalid timing rejection;
no provider, real account or economic study was reopened.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d068167383696b240eb6bbb534513a4cbcd54a2359dccf0341a725d28ebcbf98` |
| Locked JUnit | `2f4d421f2391ed5a123f400b21f8def754c16180045d1dbdc87568d02875a281` |
| Installed wheel JUnit | `3f847d5fc412d731ed08beb6c1628198fd04867b973a8e1546097517fb5ae7cc` |
| Source distribution | `d903b533bafb2cf8d2038f2a933260e40d87fdb85b56db0047a1d9f8f95483db` |
| Wheel built from source distribution | `dc5c3f3242bd7f40e61b0ee96c6b9b52bd0d1d76587b521a9df7b274ea6c04d1` |
| Prior-source regression JUnit | `da305af41b34da0efa0a3aee8d36235ca1182585f79e38cde8b0d434b9eef6f7` |

## Admit one canonical cache request and hash typed array buffers directly

Normalize the selected cache request once, requiring exact nonnegative
UTC bounds, supported feature and symbol scope, actual boolean
inventory and verification flags, actual digest text, bounded
manifest integer fields and finite adverse execution assumptions.
Neither string nor boolean economics can qualify an exact cache key.
Use the same admitted request for cache lookup, source receipt and
manifest comparison. Saving requires the selected native dataset
symbol and its decision clocks to agree with that request.

Fingerprint admission still validates the dataset. Save and load
reuse that validation rather than repeating it, and hash contiguous
typed array buffers directly instead of allocating a full temporary
byte string for each array. Empty-array identity is preserved.
All four public cache interfaces now have documented arguments and
results; the maintained contract check covers eight modules.

The previous source failed 63 of 75 selected regression cases.
Source, locked Python 3.11 and installed Python 3.14 each passed
all 150 cases, with no skips, failures or errors. All 52 changed
executable application lines had coverage. The source distribution
and wheel matched all 636 application modules.

The valid request key and the small, empty and 50,000-row synthetic
dataset fingerprints matched exactly. Across seven fingerprint
runs on 107 feature columns, local median time fell from 21.436 ms
to 19.768 ms. Python-traced peak temporary allocation fell from
21,400,305 bytes to 6,160,114 bytes. This measures local hashing,
not provider latency or an economic result.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `661c35bdf62874c4c337d0a8a6e6604a8134c8e36f7befe1e115066ef4edc03a` |
| Locked JUnit | `199964684c3c8d68b401c4fa6f52ed1ffc53fabffe01d7d7e05f5b48ddd85f6f` |
| Installed wheel JUnit | `d11a1872ccfde2853cf9ec20a00e6bda04baa2cbfb8ececd92565f8fe7e73281` |
| Source distribution | `10d4cc54326a74c775e79b7aee85016b0a807c5874c21f0ae86658dda7e1f202` |
| Wheel built from source distribution | `ef324222d6297fd2899437cb91bf7fb6f51ee91f77aa90151e1326cf1923b8e2` |
| Prior-source regression JUnit | `62f03bb60b677e390ded9a68c8d62e88a1abb776532c66faa9d6245aaadf49ab` |
| Exact fingerprint, timing and allocation comparison | `f25ac8603ea153cf73ab56ffc53defef0fac7e90d24604d00e009280391c031a` |

## Reverify cached row identity on an idempotent save

The existing-key path shares the complete manifest, ordered-row,
data-contract and fingerprint readback used by cache loading. Only
an identical reverified receipt can return success without writing.
A different valid dataset remains a collision; a corrupted or
incomplete retained receipt is rejected without replacement.

Three disposable warehouse cases alter a retained row, change the
manifest, or remove an expected row, then attempt to save the original
dataset again. The prior source accepted all three; the candidate
rejects each and preserves the retained evidence exactly. The source,
locked Python 3.11 and installed Python 3.14 scopes each passed all
153 cases with no skips, failures or errors. All ten changed
executable application lines had coverage, and all 636 application
modules matched between the wheel and source distribution.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `41971c114ef5092b731ec9b10b7d260ea15093e420353278cd6cbb5d25fb8158` |
| Locked JUnit | `78dffde225e800fbd7725578b6c39dd4db374cc2724b347647495cb7ba977c47` |
| Installed wheel JUnit | `e8098f320621bfd8f25991130003d02e9704892670c5824949463d4e97fbe862` |
| Source distribution | `b4131b462f1749d25c9cdbaea4af2fcce82e9e591b25fbcc9cf3d85897270482` |
| Wheel built from source distribution | `43fbdd23437fe374de37a0bd84e7b5f36dee12e0d8161825fccdf98b6f8515ca` |
| Prior-source regression JUnit | `4064930df29487ec681506fad866b4b0a2afcf4f7c78f467ec5ba148128d67ac` |

## Complete the warehouse and availability public contracts

Eighteen warehouse functions and the snapshot availability function now
describe every named argument, return value and meaningful failure
condition. Warehouse scope distinguishes archive periods, causal corpus
certification, disposable holdout reservations, completed outcomes and
the operator-visible readback. Snapshot availability documents physical
receipt rounding, not an assertion of independent clock accuracy.

The maintained static contract check now covers ten modules (69 public
functions and methods in the reviewed scope). The prior source failed
both new module checks; source, locked Python 3.11 and installed Python
3.14 each passed all 136 selected cases. The normalized application AST
with only docstrings removed is identical for both modules, and all 636
application modules matched between the source distribution and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `38a4b6e9372e0c7ef004072c4b1389a6257c6e36406dc5a13ee51f3e52203351` |
| Locked JUnit | `ac13afb6a7f1fd6e70155b02fbeb14e98cdb5f22d8aaf4d1037bbd1b8edee2f4` |
| Installed wheel JUnit | `ef1189879ead4703611a03afadbbf02aad20932fb471105ee7c8b0eaf006b8bf` |
| Prior-source regression JUnit | `3290610d1f5e06c0560b45a4ea9ea4602d40b433b0c1236d399c04b7f32ae74e` |
| Source distribution | `67068f57112c0c20fd6fa1bbd49e055fee6d3e206c3993858862813166a6aef8` |
| Wheel built from source distribution | `7c09f8c7f57cd6068d081a3b103e206fae54db7c8b1fa36029ab79fbb497781b` |
| Non-docstring AST equivalence | `39a3801a1aa5413b36d91e6d435c58006e6b557d5590342528b9ca6a68c52a11` |

The exact preceding `ca0b1946` static inventory covered 2,257
tracked Python files and 1,111,121 lines, with no compilation failure
on Python 3.11.18. Its 636 application modules contain 2,544 direct
local dependency edges with no unresolved local import or cycle.
Of 5,076 named public function candidates, 2,994 lack a docstring,
2,662 lack the argument section and 3,883 lack the annotated-result
section, before the current warehouse documentation change. This
inventory is a remaining-work measure, not a claim of completed
semantic review.

| Static inventory | SHA-256 |
| --- | --- |
| Syntax and source manifest receipt | `0378b50de75239088fcc9b6b5be0f592235f2b2021a1fd4d8115aa3b7be40534` |
| Named public function documentation inventory | `c0a67f8f5ad471378c7c2c46e280f8a4f38b40ae226eb122a578f8e78d200e2f` |

## Qualify exact terminal holdout identities before storage

Reservation requires an actual selected native symbol, nonnegative
signed 64-bit epoch-day integers whose millisecond boundaries are
representable, and actual SHA-256 text. Finalization requires the
original typed candidate and protocol identities, the completed or
failed status and a correctly typed error. Valid string aliases retain
their existing normalization and overlapping or consumed reservations
remain rejected.

Only disposable databases were used. The prior source failed 25 of 43
selected regression cases. Source, locked Python 3.11 and installed
Python 3.14 each passed all 182 cases without skips, failures or errors.
All 21 changed executable application lines had coverage and all 636
source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2fa7c5933f78c7710ddab7c7a544ac434de3a8f6f5f84b8ca12dc777fb279ef1` |
| Locked JUnit | `9e1bb69d3ad04991131523f8a3e7e93e3ace4ca12e63e1bc7e95e47537170b55` |
| Installed wheel JUnit | `331c3cc8448003aadeffd966389d62e2bc467cb34f9104a478cc26e6f017447f` |
| Prior-source regression JUnit | `803d7cd98344c6a8c5056377a0ad7a600bbb6518c7895a82d4d52a3fb4152135` |
| Source distribution | `978b48cfc84bcb1fbde0f97dbac28d18bde48b8635f12fc17dd58f17f16bd2b0` |
| Wheel built from source distribution | `8a395bb6eae81d62a77318a2cfd88a96f8332adf17552a5bb0112fc2e646f169` |

## Admit exact and bounded corpus calendar evidence

Corpus certification now requires actual ordered archive-type strings,
an explicit boolean verification flag, exact nonnegative millisecond
clock bounds and a supported selected symbol. UTC calendar identity is
derived using integer day ordinals, independent of platform timestamp
conversion and floating-point rounding. The inclusive calendar admits
at most 36,600 days and safely handles the final supported Gregorian
day. Archive period bounds require a canonical YYYY-MM-DD string and
use integer millisecond arithmetic.

The required archive-type set is constructed once, and period iterators
reuse the admitted day bounds. The prior source failed 24 of 28 selected
regressions. Source, locked Python 3.11 and installed Python 3.14 each
passed all 123 cases without skips, failures or errors. All 42 changed
executable application lines had coverage, and all 636 source
distribution and wheel modules matched. No historical population was
created or certified by these synthetic checks.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `dd66eecc58fa62a1238b6159830628e90a863f3a2bc842b083828c77b5777310` |
| Locked JUnit | `e415c9ad10277ee7d285259db5fdc20760df01242d2d04452b7a5a094909cee4` |
| Installed wheel JUnit | `1efdb493407c44d3124408c39345ae89019bd54ee675a3168c70b2fd0942ea23` |
| Prior-source regression JUnit | `895ed18832d33ef8561591cd11f56b013bf680e8312ea434ec056633f2ccff95` |
| Source distribution | `14e681ea5fffe331ac220563ff722734fb14de9086e9e213607dfb108dfe5b77` |
| Wheel built from source distribution | `b01cfc16ffafa80646e20341d774599b8156a398454c1c269c3b9f327ba963b6` |

## Complete the public model function contracts

Eleven model functions and methods now document the complete named
input and result contracts. The descriptions distinguish research-only
artifact loads from accepted inference, causal concatenation, selected
candidate identity, terminal evaluation, deployment refit and durable
artifact publication. The caller still owns terminal reservation and
qualification before evaluation.

The maintained AST contract suite covers eleven modules and 80 named
public functions and methods. The prior source failed the new model
module check. All 264 selected cases passed in source, locked Python
3.11 and installed Python 3.14, with no skips, failures or errors.
The non-docstring AST was identical and all 636 application modules
matched between the source distribution and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `9db40724c227f85e05776d371852cffec420a229446b9cc514db56530999f341` |
| Locked JUnit | `176476980d18f22d148f7bb8bcff8741643902199f4bd9d8b9ec0fbce082bf07` |
| Installed wheel JUnit | `3404b5e900ec8bcc749b01bde5eae04325c980daf1dd51401cf1231bfb3b2bc9` |
| Prior-source regression JUnit | `4d3a21bb75fd76ffd57b39451ce64adc9e2badb1b3f53afd13ecde0bbaf87de7` |
| Source distribution | `57d127d8e5ea0735750096506dd8bea27e37aa5269c2df21282d3c4f195ffd29` |
| Wheel built from source distribution | `93473c28562d6870c18df92dc32f9a553544bb9b4a9d6b33c11c8d2d620febc3` |
| Non-docstring AST equivalence | `7b43835501b74d89905b56cc094cf681691ae02b5d64a3eff099b3e89261268b` |

## Reject unrepresentable numerical inference evidence before scoring

A causal inference observation now requires actual numeric feature
values, exact native millisecond clocks, finite positive prices, size
and available liquidity, and finite positive computed participation.
The validated bid and ask are compared without implicit string or
boolean conversion. Malformed inputs cannot reach the estimators.

Each estimator must return exactly one real finite scalar. A probability
must be in the unit interval before applying calibration. Non-finite
win or loss magnitudes are rejected before clipping; the existing clip
of a valid negative finite regression value is unchanged.

The prior source failed 33 of 49 selected regression cases. Source,
locked Python 3.11 and installed Python 3.14 each passed all 313 cases
with zero skips, failures or errors. All 48 changed executable
application lines had coverage, and all 636 application modules matched
between source and wheel.

Five valid disposable prediction scenarios produced exactly equal
structured results. Across seven groups of 2,000 calls using synthetic
constant-output estimators, local median cost fell from 32.179 to
29.711 microseconds per call. This measures numerical admission and
application policy only; it is neither a GPU, provider nor economic
performance claim.

The final changed-range formatting was AST-equivalent and the exact
formatted package and selected test paths were requalified.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `970baa2ab49655e6d2efafdcb23d506393956e0742e2f8140195c888a8c4dc4e` |
| Locked JUnit | `90ed5a2c5501c0d63501ee852ef06d02c961547b877d1ffb96c660398c3315c3` |
| Installed wheel JUnit | `d54ecc91a3f6cbcd7a9d6ab52a9e7a7f919708256befb68b6b1f74cc1684d087` |
| Source distribution | `12bb05827fbb81cdc0f8dbedc3ecf965ec4ac33655c8607166effa198e2d7237` |
| Wheel built from source distribution | `ea53adf1f248bdd9f4f1d9f4d94c096140e445a87b6beb4634b6aa4fbc5bb6c0` |
| Prior-source regression JUnit | `51413e8c618694462585fc8a4ea06889a96ebac347a80b2a52bbd9afdb54f9ec` |
| Synthetic prediction and timing comparison | `6e11355a3c4ac2bb74c429276300b216c64e5953c2d02d8e4eef02e5d936bc53` |

## Require native numerical model artifact evidence

Runtime numerical evidence now uses exact nonnegative signed 64-bit
integer identities and finite real numbers, not text or boolean
coercion. The caller must supply an actual acceptance boolean and an
optional exact nonnegative as-of millisecond clock before any read.
Valid numeric artifact values retain their existing interpretation.

The prior source failed 19 of 24 selected regression cases. Source,
locked Python 3.11 and installed Python 3.14 each passed all 337 cases
without skips, failures or errors. All eight changed executable
application lines had coverage and the source distribution and wheel
matched all 636 application modules.

The final changed-range formatting was AST-equivalent and the exact
formatted package and selected test paths were requalified.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `9fdc34c5b80d5f839a41f66184e0589b0dbef661c06586e983d5d8cac1583f0a` |
| Locked JUnit | `e26db3a218a374c39f8ea41e99564ea8d031e8a9d05c8bd80f0adc8c0977869d` |
| Installed wheel JUnit | `9055dd10061020bb70c3af0cd264258ec5b208a9d2d5aeb95c74dd694277036a` |
| Source distribution | `fac6cd7e94ece68b593b1badf3a4d6732a2a0bd433263187ab8b0f87a56e071f` |
| Wheel built from source distribution | `8b7179195bf0add01b852b81b4692d312eec5008f0664e35a110993b2d647bcc` |
| Prior-source regression JUnit | `47defe506eb195df562d0a7081e83112a92861be407efda155148d7097216bb9` |

## Qualify one exact model artifact snapshot

Research and runtime artifact loaders now share one JSON decoder,
requiring unique object names and finite numerical values, including
floating point exponent overflow. A runtime scorer reads its selected
artifact once and validates terminal and shadow evidence against the
same parsed object used for the model strings and original byte digest.
The research reader retains its bounded unreadable-file diagnostic.

A disposable accepted artifact retains its exact digest and subsequent
prediction. The instrumented runtime load reads the selected file once
rather than reading it three times. The original bytes are unchanged
in all malformed JSON cases.

The prior source failed 13 of 20 selected regression cases. Source,
locked Python 3.11 and installed Python 3.14 each passed all 357 cases
with no skips, failures or errors. All 29 changed executable application
lines had coverage, and all 636 modules matched between source
distribution and wheel.

The final changed-range formatting was AST-equivalent and the exact
formatted package and selected test paths were requalified.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `16ad47aa121808c9b6dc0b77f073f87356820b5316d69f38fe545375a3fbf822` |
| Locked JUnit | `fbf956fdce50c79227d7b6b0ee7060f4ed273146de22b916fcfb301f5a0516ea` |
| Installed wheel JUnit | `d217c2be22573b82ca282f859b2d76d73798971556c78ebafd8bb49011b087fb` |
| Source distribution | `6177593cea2ca7c3e1c6bce0a5e8e35b138ea3ba27a08de7404fad6ba4b039a0` |
| Wheel built from source distribution | `3f8281cdf28c706c8f309dc88af3715026aedabd20ee7718a5f2063af10e0335` |
| Prior-source regression JUnit | `a29c7ed458c39aad6e6633ca65a47163889da909b631939f92da03f9b54b70b6` |

## Complete the public adaptive action policy function contracts

Ten public functions and methods across the action-value, factorized
selective-action and shared advantage policy modules now document
their named inputs, results and failure conditions. The descriptions
retain the research-only scope, exact source endpoints, adverse
scenario evidence and complete precommitted risk limits.

The maintained contract check covers 14 modules and 90 named public
functions and methods. The preceding source failed all three newly
included module checks. Source passed 54 selected cases, and locked
Python 3.11 and installed Python 3.14 base each passed all 24 supported
cases without failures, skips or errors. Two optional research test
modules require safetensors, which is not installed in the base lock;
the original collection errors are retained and the 30 additional
cases passed in the source environment.

The three non-docstring ASTs are identical before and after; all 636
application modules match between source distribution and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `eb86afc3ae008acfd02dfceca00566dfa758a2a6c12eb5ad888fca7c91090d9f` |
| Locked base JUnit | `2b75166293d75fb1a83026fa7d92884dc30fde812428c7e4ec92c4e449c4dc23` |
| Installed base wheel JUnit | `a5a692600c3a658d941617559b09dfd11c1bcd726a46c2d40b163b77f66b7f24` |
| Prior-source regression JUnit | `9a2ab8d49b90182ec305fd58b1dc4df1cac22a3b98442b8b612dd5366f6544ac` |
| Initial optional dependency collection receipt | `a55cce413c41af433d8bffd038c39af5bbfacdfb8b8367a7295efecf0ca3dcaf` |
| Non-docstring AST equivalence | `e7be38c980339452da048870a30e25b6799ad719d8f357ec8856448e019982c2` |
| Source distribution | `d14389aab1345e1c7d01af1be887859ac38250fbbc29d61607aa70f39f35dde4` |
| Wheel built from source distribution | `9d1d18a05c673bfb82c12b9324c473a3f409f52be594e72246a773e4bcfd7fae` |

## Admit exact numerical action ensemble and trace arrays

Research policy inputs now preserve exact increasing source row
identities before any cast. Numerical predictions require aligned
real finite arrays, nonnegative uncertainty, bounded probabilities
and agreement ratios, ordered interval bounds and actual false
research-authority flags. Signed sides and boolean eligibility are
validated without narrowing or implicit boolean conversion. Finite
adjusted strengths remain required after applying the penalty.

Valid narrow signed and unsigned integer arrays yield identical
source identities and counterfactual trace outcomes. No retained
historical outcome was reopened.

The preceding source failed 29 of 46 selected regression cases.
Source passed 127 of 127 selected cases without skips. Locked Python 3.11 and installed
Python 3.14 base each passed all 70 supported cases with zero
failures, errors or skips. The broader optional research modules were
checked on source, not claimed as base-package qualification.
All 24 changed executable application lines had coverage and all
636 application modules matched between source distribution and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `342b9759e558973a129b14da11346f7a2dfa8c9961e5d29055e76bce33c1c46b` |
| Locked base JUnit | `6e43687a68e8239a0f1e31d4177c8e63668024a8e38c43a029dd9ac8d43a6493` |
| Installed base wheel JUnit | `a8485caa8778cf421875d4dec8a6e1cb26f7b47bdc7cdabd0f79f5d86ccd2d1a` |
| Prior-source regression JUnit | `57eed802e2174fe60b8f4c34a36a6dfd347880f42ca8147c76293b25ffb6d883` |
| Source distribution | `a08eb2f2e4564c0f01fcb1442290d064afcdee231339d446f17b16a5fc18b258` |
| Wheel built from source distribution | `88ce6b5e4abe17fb61e64937836c6b20d246b0d0fd9539eb44dc19b6891c83b0` |

The preceding exact `5cf2a2a0` static inventory compiled all 2,257
tracked Python files (1,112,272 lines) on Python 3.11.18 without a
failure. The 636 application modules have 2,546 direct local edges,
no unresolved local import and no local dependency cycle.

Of 5,076 named public function candidates, 2,973 still lack a
docstring, 2,634 lack an argument section and 3,844 lack an annotated
result section. This is the remaining-work measure, not a claim of
complete semantic review.

| Static inventory | SHA-256 |
| --- | --- |
| Syntax and source manifest receipt | `7b4623a1e604802449c3f066c36472eb0075c177fa4263816ceb8bb162f791d6` |
| Named public function documentation inventory | `946f67099258254d76434aeaa4dcf0c21b7b7d5258f574bacf8be4be64c8c825` |

## Require typed action policy scalar and risk controls

Research policy specifications reject boolean and string values,
unrepresentable finite-number conversions and invalid profiles.
Thresholds, quantiles and adverse utility penalties require finite
real values; expected days and minimum trade counts require exact
nonnegative integers. The six gate fields are normalized once per
gate evaluation rather than repeatedly converted at each comparison.
Valid Python and NumPy numerical scalars and ordered one-dimensional
numeric sequences preserve the selected result.

The preceding source failed 32 of 48 selected regression cases.
Source passed 175 of 175 selected cases without skips. Locked Python 3.11 and installed
Python 3.14 base each passed all 118 supported cases with zero
failures, errors or skips. The broader optional research modules were
checked on source, not claimed as base-package qualification.
All 40 changed executable application lines had coverage and all
636 application modules matched between source distribution and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `6762cabda75536c81a487a09d70bdc9c82e017b231121c3b357b02af5ff4a32e` |
| Locked base JUnit | `4e57502756a0f3f61f123a242fcc3def9d64ebf69ef08a8c5cc5cfe7cc0f6ad3` |
| Installed base wheel JUnit | `0fc5636400f051c604595d5b28452a50238b4cb1bed5b38dbb6dd8e9e013591b` |
| Prior-source regression JUnit | `266e5df4b365e3de4e3dcd6cebc61f7a0cfee60fdbc2ea985433476e847cd625` |
| Source distribution | `43561529d7ebcbbf80072afa5420f4f65d98be53386f82dae8a7a3716acb656c` |
| Wheel built from source distribution | `68c431c713ae31bd3983e168733356c40e8afcfefe61de4d0e499770d5f1d83e` |

## Reuse prepared synthetic barrier traces across threshold selection

Threshold selection validates the source dataset and adaptive
targets once and prepares aligned common inputs and the two
scenario-specific arrays once. Individual candidates reuse those
arrays, unchanged simulation semantics and exact selected source
identity. Ordered timestamp search replaces an entire population
dictionary, and active strengths are selected once.

The prior four-quantile instrumented case repeated validation and
scenario construction ten times; the candidate records precisely
one validation and two scenario preparations. Sparse mixed-side
simulation retains exact ordered source identities, side-specific
exit clocks and empty traces.

The full structured output digest is identical for a disposable
2,500-row, nine-quantile selection. Across seven local repetitions,
median time fell from 54.231 to 36.773 ms and Python-traced peak
allocation from 1,451,122 to 1,383,874 bytes. This is a local
synthetic implementation measurement, not an economic result.

The preceding source failed 1 of 2 selected regression cases.
Source passed 177 of 177 selected cases without skips. Locked Python 3.11 and installed
Python 3.14 base each passed all 120 supported cases with zero
failures, errors or skips. The broader optional research modules were
checked on source, not claimed as base-package qualification.
All 50 changed executable application lines had coverage and all
636 application modules matched between source distribution and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `37a5ed549087246853da3ffcf7f4403c1957842b88f525e055bbc8639050b8aa` |
| Locked base JUnit | `188b991c734497869137fc981dd36f37f058feb96391c48fa67c474a81a24b07` |
| Installed base wheel JUnit | `fbb9f1b054f594ca685b1ed04da039734a9c067d03e71f6e785f50e61b956eee` |
| Prior-source regression JUnit | `ff74fbd93726c0c8ec6780fd50c0dc93ce626c2c8edf07f787ba8b9a50fdb274` |
| Source distribution | `2935d225f068b4face1d75e4ca527f5aa97c374c1ce55ecdef8bc93e1cdfc47a` |
| Wheel built from source distribution | `5b328f457ad56c74171e9236798772b5cced03ef9b03df37f99a74bf6cee44f9` |
| Exact synthetic selection and timing comparison | `47185029b4996d276d0f13def931bc3cc59a3d3f728b0b5650d352fbb1a39b98` |

## Validate exact adaptive barrier target arrays

Both source-index entry points require an actual ordered integer
array, bounded to the selected causal dataset. The outcome validator
uses the same exact index admission, boolean validity masks, aligned
real numerical values and exact integer clocks and outcome codes.
Invalid rows must retain the original NaN and minus-one sentinels.
Valid rows require finite outcomes, positive ordered barriers and
safe lifecycle clocks. The source horizon must match the typed
adaptive specification; all research-only authority flags are exact.

Disposable outcomes with valid narrow integer widths and explicit
invalid sentinels remain accepted without changing their identities.

The preceding source failed 16 of 35 selected regression cases.
Source passed 288 of 290 selected cases, with 2 DirectML
backend skips on this CPU host. Locked Python 3.11 and installed
Python 3.14 base each passed all 170 supported cases with zero
failures, errors or skips. The broader optional research modules were
checked on source, not claimed as base-package qualification.
All 33 changed executable application lines had coverage and all
636 application modules matched between source distribution and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `1690963f53a9e79e823b5578832121086dccc98ad4171112dc0d79e7ea60b6e9` |
| Locked base JUnit | `211ca6465d58d8500969bcce1386a147bd37642a03a9b207665904f35116f190` |
| Installed base wheel JUnit | `5c90c50307a327d577ca6b6462012004d0a9702f8881bfd5b080d8b40a483426` |
| Prior-source regression JUnit | `5a102a2517ed813e16f37d646296feabf29a9a316945f47d77c3ffbca7d48b57` |
| Source distribution | `ff40c7e0867a43411a0e0978a150c9f27045ed48689806d9b7535e0274e9b39a` |
| Wheel built from source distribution | `44cde46b30aaf6f40b3500b95bdd06d500fbe5656c5bf64a1a00349c17ef75fa` |

## Complete typed adaptive barrier specifications and public contracts

Adaptive barrier specifications require native integer horizon,
base and stress protection delays and 100 ms path resolution.
Volatility identity is actual text; adverse cost, barrier bounds and
multiples are finite real values rather than boolean or text
coercions. The existing UTC-day exit requirement remains exact.

Six public functions and methods now document their named inputs,
results and relevant failures. The maintained public contract check
covers 15 modules and 96 named functions and methods. Valid Python
and NumPy numerical economics produce exactly the same barriers.

The preceding source failed 19 of 38 selected regression cases.
Source passed 312 of 314 selected cases, with 2 DirectML
backend skips on this CPU host. Locked Python 3.11 and installed
Python 3.14 base each passed all 194 supported cases with zero
failures, errors or skips. The broader optional research modules were
checked on source, not claimed as base-package qualification.
All 12 changed executable application lines had coverage and all
636 application modules matched between source distribution and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `04d08d1f863ead9411d104ef564939f5972bf1a412c2c049cb08477c234bcbc1` |
| Locked base JUnit | `89d940ca08806193497fe4ce33ddcacf57c3cef3fa206b69d3b3faf94273bb80` |
| Installed base wheel JUnit | `bf258fb7e40b8873cbb4fd82f548844dff1f073d7d4740f3acc0615cbeef214d` |
| Prior-source regression JUnit | `6247735395451e1276f3e08451b312aaca7be108f5883c20dae2cefe7a588484` |
| Source distribution | `04a56e7050b00170ad7295f9862916e85e7426859627b91a5ff795904ddf8614` |
| Wheel built from source distribution | `704d5368768125688efa9417ff291a8ee8e87d6724c5ca60d01c09126a8bf69c` |

## Partition adaptive barrier source days once

The builder validates the causal source before reading any path,
reuses the admitted indices for volatility scaling and retains the
final target and dataset validation after external reads and
progress callbacks. Strictly ordered source clocks allow contiguous
day ranges to be derived once, rather than scanning the entire
selected population for every day. Cumulative progress uses the
newly admitted row count rather than repeatedly reducing a full mask.

A disposable sparse two-day source retains the exact invalid
boundary row, original clock and outcome sentinel, both expected
day reads and progress totals. The observed source validation count
falls from three to two; a missing specification receives a
bounded validation diagnostic.

The preceding source failed 2 of 2 selected regression cases.
Source passed 314 of 316 selected cases, with 2 DirectML
backend skips on this CPU host. Locked Python 3.11 and installed
Python 3.14 base each passed all 196 supported cases with zero
failures, errors or skips. The broader optional research modules were
checked on source, not claimed as base-package qualification.
All 15 changed executable application lines had coverage and all
636 application modules matched between source distribution and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `002b6442d772a04db87a1fe00de398c1ed290760ff1a999b4309eef96302c201` |
| Locked base JUnit | `fcc35306432dd0fb46686f0b1db000cc5383b8b288c0ec45a944944de56c3502` |
| Installed base wheel JUnit | `ac943782384d10c68270149cd66ae917c0a8a3dc6c77728b7e550a695a68224b` |
| Prior-source regression JUnit | `eac921a63f458b7544ae9c86e78ac5c777e15f269550fe5c2d6c158eb5c66acb` |
| Source distribution | `963c82a0084a3c48f35b41b12c58165dea3e10c13d797ab7d178620ac9091367` |
| Wheel built from source distribution | `f625e49c66ea13789933adc95bac2a79dc7137b50fdca9c2db813f58252cec28` |

## Qualify exact retained adaptive barrier path and clock evidence

The selected warehouse path now rejects missing masked values before
discarding any array mask. Its bucket clocks must be exact ordered
nonnegative integers on the 100 ms grid, with all six positive finite
real quote arrays matching the clock shape. The close must lie within
each retained side's extrema and bid must be below ask. Invalid path
evidence cannot reach the numerical path evaluator.

The remaining UTC-day window is compared in integer arithmetic without
constructing an overflowing next-day epoch value. The final signed
64-bit day is covered by disposable clock-range evidence.

The prior source failed 20 of 22 selected regressions. The initial
broader test run correctly rejected one artificial crossed closing
quote in the existing disposable database fixture. The repaired
fixture has a coherent bid/ask close and retains the original asserted
base take-profit and adverse protection-gap stop. No historical market
data was altered. The initial failing receipt is retained.

The final source selection passed 337 of 339 cases with two unavailable
DirectML backend skips, no failures or errors. Locked Python 3.11 and
installed Python 3.14 base each passed all 219 supported cases. All
16 changed executable application lines had coverage and all 636
application modules matched between wheel and source distribution.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `812197bc9425146b3d263ec9c7c86402bf3580ae95cfd63fff395e570bf1cca2` |
| Locked base JUnit | `aa5d37aea68986b2744ac841c1d0c68d5164d608fc129ace4b297562fda38c59` |
| Installed base wheel JUnit | `438606a07b184dfa2c3ecc322cf24da57eedcf86d22b009ba2e595514b9477ae` |
| Prior-source regression JUnit | `bbf2c6b93aeeee1746a7479c7f039824b77a545367caac29c8aab49b903921c9` |
| Initial contradictory fixture JUnit | `843311b1715c0311141ceb40af1de76dc55856df89661d7d35105a8394daccbf` |
| Source distribution | `10b83180f3ff5daef5add72a17b62bbd49fc12062d48be0d30234d09f7317e0b` |
| Wheel built from source distribution | `05cac269491365273eec3c361f8f3e6b31e92a56fa71f631979e51ef86f615fa` |

## Complete public gross and action value architecture contracts

Twenty named public functions and methods across the two architecture
modules now describe their complete arguments, return evidence and
relevant failures. Training and inference descriptions distinguish
source identities, endpoint populations, model and target contracts,
weights, bounded progress and non-authoritative research outputs.

The maintained public contract check covers 17 modules and 116 named
functions and methods. The preceding source failed the two new
module checks. Both non-docstring application ASTs are identical.

Source passed 222 of 224 cases with 2 unavailable DirectML backend
skips and no failures or errors. Locked Python 3.11 and installed
Python 3.14 base each passed all 127 supported cases without
failures, skips or errors. The broader optional architecture tests
remain source-environment evidence, not base-package qualification.
All 636 application modules matched between source distribution and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `db2797a7d331509e27513c57ff151731e9a8f3a1f0360b5fd8b413eb4b388e04` |
| Locked base JUnit | `047203321d054b4d4ed8984e4c9269800fc164459bf9113c3ed9dcb977744f57` |
| Installed base wheel JUnit | `2298b4714248cf67bf3e2607c451fecc607cf4b693cbce7f3fe5101c73da06c9` |
| Prior-source regression JUnit | `17d5aadf682b4ed32b6dc76777211b83518d9f98d3ca0f371e4d1f56e986338c` |
| Non-docstring AST equivalence | `3af676f15fd00e09df1c11127b7c8e4a13ce4fc441a6dfe72827308542a3d1b3` |
| Source distribution | `90643fcc986a339f9713eb6c8f0ffa79294b9bf6029964ba792afd733b090c90` |
| Wheel built from source distribution | `f78dcad763538a4902a1c7ea249d5cdbd6b1322e408cc42225630efcb188b5cb` |

## Admit exact causal sequence and label clock identities

Shared sequence and label uniqueness admission uses actual
one-dimensional signed or unsigned integer arrays with checked
bounds before conversion. Decision clocks and source indexes are
nonnegative and exactly ordered. Unselected missing label exits
retain the original minus-one sentinel; selected exits must follow
their decision. Sequence length and cadence require native bounded
positive integers. An overlong context returns an empty selection
without unrepresentable arithmetic.

The gross, action-value and outcome-mixture neural entry points no
longer cast requested role endpoints before the common validator.
Malformed gross training roles fail before backend resolution.
Valid narrow integer widths, empty selections and missing-label
sentinels retain the original selected rows and uniqueness weights.

The prior source failed 21 of 32 selected regressions. Source passed
262 of 264 cases with 2 unavailable DirectML backend skips, no failures
or errors. Locked Python 3.11 and installed Python 3.14 base each
passed all 159 supported cases. The optional research modules were
qualified on source; the base does not import the safetensors-based
outcome mixture module. All 21 changed executable lines had coverage
and all 636 application modules matched between source and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `bf902f8ec545bcdf3b9b7dd79f23a1d99e4f740b5efc5985975cc8f3cfec1431` |
| Locked base JUnit | `58a015a0aaf3014f494e2f65b45d8df567fd75a15bd35d15764a30d6cedfc4c7` |
| Installed base wheel JUnit | `c6ac0a1695e6fef6aca914fcc3c4953184aab1d098ccfeeb6b012f7990688d0a` |
| Prior-source regression JUnit | `1d81b931adf02eb84bdd602f4228a2062c7b9097dbb9b73c1baedd972867f48f` |
| Source distribution | `152edbd76451f95f2cf6c216df598ade416f0a48a40c969c227023f01964b6f5` |
| Wheel built from source distribution | `3d9784287f74f161571ed84ce091c827a8ae1bcaa8276579cc420a9e2739e2c2` |

## Qualify exact action-value ensemble member and router evidence

Every independently selected member must retain actual ordered
source indexes before conversion. Real finite arrays and exact
row alignment are established before stacking; router evidence
additionally retains paired normalized member arrays and consistent
router dimensions. The aggregate mean, uncertainty and interval
values must remain finite rather than allowing overflow to qualify
a derived population.

Valid mixed integer widths and normalized synthetic router members
retain exact endpoints, means, deviations and research-only flags.

The prior source failed 12 of 26 selected regressions. Source passed
288 of 290 cases with 2 unavailable DirectML backend skips, no failures
or errors. Locked Python 3.11 and installed Python 3.14 base each
passed all 185 supported cases. The optional research modules were
qualified on source; the base does not import the safetensors-based
outcome mixture module. All 33 changed executable lines had coverage
and all 636 application modules matched between source and wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `823527fb8620b23afd12a530ff9b3a3a38a1ed451c17d3ba4d9a8e777bda3c57` |
| Locked base JUnit | `b78fa764d297dca308494c8e81557081ca422e63a39a5d68be23e17ccd1f8061` |
| Installed base wheel JUnit | `de8f8deae178179f88b9872eb6e6617f8b888fd5c80461e0ad453bc637a60301` |
| Prior-source regression JUnit | `6083f3439df0fc3739d842c3eadb187a51e4692b1994477182c8e8292b63633b` |
| Source distribution | `86b7b38c2bcd62775b665e2ff35a6746008504860631ac7b9540a6932ae5a859` |
| Wheel built from source distribution | `254fcd367edcdc45197b2b433f71228ef571b6227af5d0d8535414ecabba68c7` |

## Qualify shared dataset numerical arrays and quote ages

The shared causal dataset validator requires real numerical arrays
before any finite-value or economic comparisons. Values beyond the
representable double-precision range cannot qualify downstream
numeric evidence. Entry and exit quote ages require exact
nonnegative integer clocks within the selected native maximum age.
Liquidity eligibility is an actual boolean array; notional,
participation and execution costs require finite real scalars.

Valid signed and unsigned narrow clock widths and finite NumPy real
scalar values preserve the original arrays rather than rewriting
the dataset. All broader source cases used the existing local
test population, not a new venue or historical research access.

The prior source failed 106 of 107 selected regression cases.
Source passed 1023 of 1025 selected cases, with 2 unavailable
DirectML backend skips. Locked Python 3.11 and installed Python 3.14
each passed all 842 selected supported cases without failures,
skips or errors.
The broader optional architecture modules are source-only evidence.
All 24 changed executable application lines had coverage.
All 636 source distribution and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ddc78db05123fd7a94cb1b5329299b4040a8338f51a8d9c438dad2eb48bc9037` |
| Locked JUnit | `877650cb22904e19e873c6104c52a1d4aa549dcd5b2bf4ebe801c4344bf1defa` |
| Installed wheel JUnit | `58e365c576fb23b1a51e3cb6fafc0e9313ea4c92a256085bb40a652a8a8d9b9b` |
| Prior-source regression JUnit | `cb4e01d99fd40cf30ff4b9de0a67f651ffb387010db820af73e565165fb47dca` |
| Source distribution | `ae6488a1fe3bf40f636767f97cd690fd852dc1d4ac083c07e3dcbc74688dade4` |
| Wheel built from source distribution | `75ea80ef0426b49b5d9d993ebe453c4e7a0ecc13f6f639ca8f21d5f9728efafd` |

The preceding exact `32192f67` static inventory compiled all 2,257
tracked Python files (1,113,795 lines) on Python 3.11.18 without a
failure. The 636 application modules have 2,546 direct local edges,
no unresolved local import and no local dependency cycle.

Of 5,076 named public function candidates, 2,959 still lack a
docstring, 2,617 lack an argument section and 3,819 lack an annotated
result section. This is the remaining-work measure, not a claim of
complete semantic review.

| Static inventory | SHA-256 |
| --- | --- |
| Syntax and source manifest receipt | `62d305885e61525365ba42c00d696b8490c613ce21124cb2599778a608752ecf` |
| Named public function documentation inventory | `2d82a74443ea756fda310713e413c6ed1d3a2c01275ea42dfd5ef609b5c4ecd7` |

## Preserve finite gross midpoint and causal event calculations

Gross midpoint targets reject crossed quote pairs and avoid integer
addition overflow. Ordinary floating-point return calculations
remain exactly equal. A nonrepresentable positive midpoint sum
uses two half-price terms; nonrepresentable ratio or logarithm
results use the difference of logs, widening only the unstable
low-precision result. Extreme synthetic prices retain finite
derived gross bps without changing the valid ordinary formula.

CUSUM settings require finite real scalar values and exact aligned
chronological clocks and numerical feature arrays. Negative
realized volatility and unrepresentable thresholds are rejected.
The initial changed-line coverage exposed two untested numerical
defenses. The final low-precision widening and helper rejection
cases cover the complete changed executable scope; the initial
partial receipt is retained.

The prior source failed 19 of 26 selected regression cases.
Source passed 335 of 337 selected cases, with 2 unavailable
DirectML backend skips. Locked Python 3.11 and installed Python 3.14
each passed all 182 selected supported cases without failures,
skips or errors.
The broader optional architecture modules are source-only evidence.
All 37 changed executable application lines had coverage.
All 636 source distribution and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `249cd0a95b522b378752fbf69dec1303e4744ef060c19431bd9d5539164cda1c` |
| Locked JUnit | `6cf9937d598d5b7a1bf71c3760cfdd08be154e06b5e6a3727b9203b8c7b6a210` |
| Installed wheel JUnit | `020279085d25a9d5f04e6e2bb1b261675654144f0334672fd8144935d58962b7` |
| Prior-source regression JUnit | `7698e653c6ab405b752456b0215e49ae55ccaee43f76b8859f5d06856dbdb25d` |
| Source distribution | `749111ee6edf4e66adf208ed0e1dfb771e306d528773ba0762669f4a3e3f1319` |
| Wheel built from source distribution | `6571e0e37599cbfa5ea9728514c28235b17f478fa689003ad836190d3090f8ba` |
| Initial partial changed-line coverage receipt | `e2f8c418e471f7b3b31d97fe12a86a0ae9308ad347813ea267259ec50f250792` |

## Admit common gross prediction and diagnostic arrays

Forecast evaluation, action score construction and action
diagnostics share exact ordered endpoint and real finite prediction
vector admission. Gross evaluation validates the selected source
dataset, actual labels and bounded positive requested row counts.
Diagnostic sides require integer arrays before narrowing; strength
units must match the registered ranking rule.

Valid crossed forecast intervals remain measured as crossings,
not silently changed into a different prediction. The existing
valid interval ordering for ranking and top-row diagnostics is
preserved. Valid narrow integer count arrays produce exactly
equal diagnostic records.

The prior source failed 23 of 29 selected regression cases.
Source passed 364 of 366 selected cases, with 2 unavailable
DirectML backend skips. Locked Python 3.11 and installed Python 3.14
each passed all 213 selected supported cases without failures,
skips or errors.
The broader optional architecture modules are source-only evidence.
All 51 changed executable application lines had coverage.
All 636 source distribution and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `59ddbc6617c74d05014a1017ae6720b93449c76c09eb50edb463295b0f534084` |
| Locked JUnit | `c681b0ea952d43325307dfd5600a0559eeae6ab1e950af2c7b1b2c22444cc8fc` |
| Installed wheel JUnit | `12979367e04b041474a68e2c95a7939a7513db155344d6ec5f8a05983839b8a2` |
| Prior-source regression JUnit | `aed4f33e150d0a4deff4b44eda68c6dc23c2fe300a8534f476b9eebbb32aa934` |
| Source distribution | `6a564882a578749bf1011811672addd05cb615ca1400140a0dcffe1c30cf898e` |
| Wheel built from source distribution | `1a32161cdab85b9c7a6fa70f383444b1f505498af1a9d8c0793f6d79d5316019` |

## Vectorize exact stable gross ranking and tie averages

The existing stable indirect sort is preserved. Vectorized group
boundaries and repeated average rank values replace the Python
loop over sorted positions. The no-ties path assigns the same
original rank positions directly. Empty, constant, repeated
and continuous vectors preserve exact ranks.

Both 100,000-row disposable rank populations produced exactly the
same byte digest. Across seven local repetitions, continuous
median time fell from 106.548 to 10.778 ms; mixed ties fell from
56.829 to 11.059 ms. Python-traced temporary peak increased from
1,600,576 to 4,000,784 bytes for the continuous case and to
3,995,360 bytes with ties. This is an explicit speed/memory
tradeoff, not a lower-memory claim or an economic result.

All 7 prior-source average-rank reference cases passed before
and after; the change is implementation efficiency, not a changed
ranking formula.
Source passed 371 of 373 selected cases, with 2 unavailable
DirectML backend skips. Locked Python 3.11 and installed Python 3.14
each passed all 220 selected supported cases without failures,
skips or errors.
The broader optional architecture modules are source-only evidence.
All 10 changed executable application lines had coverage.
All 636 source distribution and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2f65bd7d5db256c75b83589f9fcccd54396668de0ec8a8f4b1eab3bfb6bc8293` |
| Locked JUnit | `6dc475b8b7758790bf588ee583d0345156161e06c0687cf9daaacfb2ce9f4dd9` |
| Installed wheel JUnit | `747aea5fd7f9abdcabce1cbdc99999e3e4200fd24bef38e7f639fba79018928a` |
| Prior-source regression JUnit | `7bc842be00178a112b301dda68cc1656812647b615af53b6cb316f63dbf785bd` |
| Source distribution | `edb5239c6ffeecea66b5f69c46c7a4effb1f3cbee2204923b4a4c4fd67d137ab` |
| Wheel built from source distribution | `d914f638461ae1eaca442e0f82eeb62c81f557a369a1099dcd301d87c0df59e8` |
| Exact rank and cost comparison | `2c47e919b48fb65958f1babfb1cac63ecd36edde8c50e42da24702057a8a7bf1` |

## Keep gross summary arithmetic representable

Gross forecast and action diagnostics retain ordinary numerical
means and root-mean-square values. If an intermediate sum or
square is unrepresentable, scale the finite population before
reduction and restore its units. Tiny nonzero squared values
also retain representable RMS instead of silently underflowing.
Correlation preserves ordinary arithmetic, and uses power-of-two
scaling when the original variance or covariance is unrepresentable.
An individually unrepresentable signed forecast error is rejected.

Disposable extreme and tiny numerical source values retain finite
diagnostics and the original non-portfolio scope.

The prior source failed 2 of 2 selected regression cases.
Source passed 374 of 376 selected cases, with 2 unavailable
DirectML backend skips. Locked Python 3.11 and installed Python 3.14
each passed all 223 selected supported cases without failures,
skips or errors.
The broader optional architecture modules are source-only evidence.
All 33 changed executable application lines had coverage.
All 636 source distribution and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `24010643ed12345e9bf8048ad4b1e9378248f4ecee206d11e8a422e022d5aeac` |
| Locked JUnit | `abcc1ddf53ac62526ec9cd0087f437d6004311cd93525eb5eef1d26f4410ccac` |
| Installed wheel JUnit | `fc3283df1a720e219c1446876b39aabb078e12a019cab4a31b6e9341b72508a5` |
| Prior-source regression JUnit | `2e2a80fe7127be1a4915c658c69b055015a37c52d3dcca0871fa5a77d27d28ea` |
| Source distribution | `39b0d44a157936323c9a6f92c8a998d7f83b0097b8341c9d1cf970e21205312e` |
| Wheel built from source distribution | `a4aa1d0dcf72d6d6054459ef982bc6192a515c8d4c3cc35c0f2238b286bc2c55` |

## Complete public prequential and walk-forward function contracts

Eighteen named public functions and methods now describe their
arguments, return evidence and meaningful failures. The
prequential interfaces distinguish selected prior evaluation from
reserved terminal evaluation and retain the caller's reservation
responsibility. Walk-forward descriptions specify exact causal
roles, weights, gross and net trace evidence, calibration-only
selection and explicit abstention.

The maintained public contract test covers 19 modules and 134
named functions and methods. Both non-docstring application ASTs
are unchanged.

The prior source failed 2 of 19 selected regression cases.
Source passed 38 of 38 selected cases without skips. Locked Python 3.11 and installed Python 3.14
each passed all 38 selected supported cases without failures,
skips or errors.
All 636 source distribution and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `4333f3818b87ab7228f41df133ed59736d88c314b7e9885c1a969b89ebb9ab44` |
| Locked JUnit | `41462f9e357a9fab7614c3854c65dcf150d3a3dfdffcbe6064a3c8dc39ecc8f4` |
| Installed wheel JUnit | `a8a1a19a8a4e22e01204a602f9ec3e653e981ff006f678276a57d13a147fac85` |
| Prior-source regression JUnit | `b9fd8db0bfb8cc815bb53d3f50fb3ebaebcd3bb4f24276d3b8eb1c749da65976` |
| Source distribution | `71a5044161513950ae025d8264b1773d9d19de0ab6aff766db2df8d3fe394514` |
| Wheel built from source distribution | `6e475057ae2e5a448c16bc45d9edc21455932a7c60d12abb524ec44ec5e034d4` |
| Non-docstring AST equivalence | `48d787ff3a0fef21212a25de43f09dc9e4b147f51f2f7de0b73c972118b61db1` |

## Qualify native prequential fold configuration and clock bounds

Prequential configuration requires exact nonnegative native
integers. Calendar and fold scopes are bounded to 36,600 days;
minimum training, calibration, class and bootstrap support retain
their existing bounds. The selected candidate's estimator
iterations are actual positive integer counts.

The shared dataset validator runs before fold planning. Label
availability checks that the exact exit clock plus embargo is
representable before vector addition. Evaluation start, end and
cutoff require actual integer identities, and a limited-fold
request materializes only its exact requested prefix.

The prior-source regression scope intentionally excludes very
large interval execution against the earlier unbounded planner.
The final candidate rejects that scope before iteration. The
initial partial coverage and final empty-source/bootstrap
regressions are retained.

The prior source failed 55 of 62 selected regressions.
Source, locked Python 3.11 and installed Python 3.14 each passed
all 309 cases without failures, skips or errors. All 25 changed
executable application lines had coverage and the source
distribution and wheel matched all 636 application modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `eefb92de39bda452bdfc3c570f6147ffd42b78ed2f4c14716e7148f5cd93a181` |
| Locked JUnit | `993ddf7e66fed9cbe2acd41e6212535707779598b3726bf0c5eb000f5e60e9e5` |
| Installed wheel JUnit | `3fa9f3f7435ca39a253f72767a9eca8db2bc6b1488a2cc8969d3860b29b9dc79` |
| Prior-source regression JUnit | `a552b7aace5d4c9e8e93a7a7ff2be2724f3a25c101719f7fb8d433ff5c4f6530` |
| Source distribution | `3f35cf30a3b2e2fcdbb283d0ce0c46d0fa44946a33196955fae498bd18da4933` |
| Wheel built from source distribution | `bfa6484f84d1863a9a996a7dc622c6758106ba28bdab59c8e6143478dca8f3ee` |
| Initial partial changed-line coverage receipt | `6eb03d1469888df97692dbe917ce7e8fb0ac3b8dcb6dd578cd261b5b42070785` |

## Reuse ordered prequential role interval slices

Ordered decision clocks now locate each role's row interval by
binary search; the strict label-availability purge applies only
to the selected contiguous slice. Terminal evaluation without a
label cutoff materializes the exact selected interval directly.
No fold boundary, row, ordering or purge comparison changed.

Twenty disposable slice comparisons match the original full
masks, including empty intervals and optional cutoffs. The
instrumented prior-prefix case now reduces only the four selected
role slices rather than scanning all source rows.

Across seven local repetitions of a 22,400-row, 30-fold synthetic
plan, the complete exact source-row and boundary digest matched.
Median planning time fell from 7.781 to 1.976 ms and
Python-traced temporary peak from 4,511,564 to 4,489,340 bytes.
This is planning cost, not an economic outcome.

The prior source failed 1 of 1 selected regressions.
Source, locked Python 3.11 and installed Python 3.14 each passed
all 329 cases without failures, skips or errors. All 10 changed
executable application lines had coverage and the source
distribution and wheel matched all 636 application modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d47bc54e819c50839ca4efdddbd6131edd94b0a1b0f45b411ccea208b0df96d2` |
| Locked JUnit | `0bc23cefad3e52d3f283d49890c91c0c3a208ecfb9566d2b0108c102541799f7` |
| Installed wheel JUnit | `436564efe17cef59bcc999c5161c678d980a4ccbeb6fe64e766c269524b3fcb4` |
| Prior-source regression JUnit | `52eb0edf63abd3d926d48007358be0408a446829cf92a13c2957908c086a493d` |
| Source distribution | `3b820aa33ccf6bb00f96a7856ffcb1e8658a41c214fb311188c326ac4ab9ff2d` |
| Wheel built from source distribution | `c2f5b3cd2690b9dece55c3de5d82f4e3149302de5206cba6a8722a01bf3d801a` |
| Exact fold and local cost comparison | `4980afa8c361964ddfe23d9de894fc55f885cd3478a2059ba48951d7a6907474` |

## Qualify native walk forward day planning and role slices

Daily walk-forward specifications require actual native integer
window lengths and finite real recency settings. The selected UTC
day, corpus start and minimum row support are exact nonnegative
integer identities with a representable next-day boundary. The
event mask is an actual aligned boolean vector.

The planner searches the ordered source clocks once per role
and applies the exact lifecycle purge to that contiguous slice,
rather than scanning the full source mask. A sparse disposable
event population produces exactly the original four role masks
and boundary evidence.

The prior source failed 23 of 32 selected regression cases. Source
passed 204 of 204 selected cases; locked Python 3.11 and installed
Python 3.14 base passed all 61 supported cases, without failures,
skips or errors. All 24 changed executable application lines had
coverage and all 636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `04cc18230d0f4bf733bee49930e659f04d73720cd5158ea17e84a6bcb79e905a` |
| Locked base JUnit | `69aeff89a641e1413acddc4d7c9cedba667845902ee613044485b35a62a6daaf` |
| Installed base wheel JUnit | `863147f8f2b4a960e3cf8709cabdc00cd770f9d9499d1d6ea05f58d7c0b021d1` |
| Prior-source regression JUnit | `54dd66533f75c138f80ec4387246edbf86af3d9cd561ef229925d2f7e87beac0` |
| Source distribution | `569522023a46c25315f1b7003708feacccc7cc285f203584349b71779d6ec63d` |
| Wheel built from source distribution | `abac9b0aa7ed84618f80376b2b5d675eb586d1278123d05c5dba43b984e4eb1b` |

## Qualify exact walk forward recency weighting

The weighting boundary rejects lossy source row and clock conversion,
unordered or out-of-range identities, non-real or nonpositive weights,
and invalid half-life values. Decay and normalized float32 weights must
remain strictly positive and finite. Shared stable finite mean
normalization preserves ordinary results and supports extreme finite
baseline weights without overflowing an intermediate sum.

The prior source failed 13 of 19 selected regressions. Source passed
all 223 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 80 supported cases without failures, skips or errors.
All 19 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `67c26bcf4c8ae4c82da2808502b02af638a4f6e0a10b2431ff681f06326332bd` |
| Locked base JUnit | `8821d8970d8b1939176b3b60b768b32fc1541f543c42a8c775bc214c8ea0b1e1` |
| Installed base wheel JUnit | `7118718d0f39491018a155063f3989f011bc388be4e5a1d79f99f9f146f9fb11` |
| Prior-source regression JUnit | `8c0e8a927e991e07215906812a25e2d2885a08f6bf0024af570595bf3c6dbc7e` |
| Source distribution | `0551ad842d0892f65fe7ff81e6aa0da6b0f2f269f027848182ff5fa182622d1e` |
| Wheel built from source distribution | `785471d5b273d355a0b908759b5993ce7e489444c795118fddb121b8f8e199f1` |

## Admit shared exact gross score and walk forward policy contracts

Gross action diagnostics and walk-forward trace and threshold selection
share one exact score-array validator and method-to-units registry.
Source endpoints are nonempty, ordered and bounded; sides are actual
signed integers, strengths and labels are finite real vectors. Threshold
controls and unique interior quantiles are qualified before any inactive
score can produce abstention. Valid widths preserve the exact results.

The prior source failed 45 of 50 selected regressions. Source passed
all 273 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 130 supported cases without failures, skips or errors.
All 34 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ba31ed772b82f607ef9d730666c33a595f4606f0ba221fcef74e736dd8d14ebe` |
| Locked base JUnit | `792ca1bf2894a3cb9be88891133a05286af39f8cedf64adb908cb6a9a967f264` |
| Installed base wheel JUnit | `eb96383bc4f6c2f738476a0ed81b1f4c2ba623a933d3bb78795d22798eda25b8` |
| Prior-source regression JUnit | `79139b7b9ba73971703049a38fd7c1061f2b5d7ec3ac5729a5d95f45cb85328e` |
| Source distribution | `ef302da468d2175ec080360b7034a739728aae51de2bc2872d1dae8c0904c5be` |
| Wheel built from source distribution | `7361675726a0e4d945022a5aeff5e90ba6a665cd1d57c89dc69e83e29160b21f` |

## Reuse prepared walk forward action traces across calibration quantiles

The threshold search validates the source and prepares selected
clocks, outcomes, same-day eligibility and score arrays once. Each
quantile runs the same non-overlapping simulator over this preparation.
Retained trade indexes are recovered with ordered timestamp lookup
rather than constructing a full Python timestamp dictionary.

Across seven repetitions on 22,400 synthetic rows, 11,200 score
endpoints and nine quantiles, the complete selected result digest
matched. Median calibration time declined from 36.703 to 17.204 ms;
Python-traced temporary peak declined from 3,175,028 to 2,765,474
bytes. This measures computation, not investment performance.

The prior source failed 1 of 1 selected regressions. Source passed
all 274 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 131 supported cases without failures, skips or errors.
All 41 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `171d7df37d5e8bb3e984248c710895c4e044cb36cd177f9ed6a82939046c6f03` |
| Locked base JUnit | `f2c74c070e7ab8968bd1ebeb383f79c7b4b9795090f53e065aada0b7df4c15cd` |
| Installed base wheel JUnit | `efb112c96dbdca15d5d96eacba2fff724530a31917afff1b396e91d5ef910e85` |
| Prior-source regression JUnit | `50bc5617457cfffe44811d2ee9946304823dfeb03e2c5632329fc33a51771ab5` |
| Source distribution | `f87b31a09810da3dfcfc4e95d431aa0fad2a6452b53415145aec980f3db31730` |
| Wheel built from source distribution | `b5ce95cd8c9623456590b270b44e19f6712ab8e0d3d95bac069f00b275bf756a` |
| Exact trace and local cost comparison | `0b15e8f8e35f6cbb58b184ca9971ab85337147c069b33ab292f2f64b661ecbe9` |

## Qualify exact prequential report generation clocks

Report creation uses the integer nanosecond wall clock reduced to
milliseconds. Retained generation identities are positive native
integers. Training timestamps require an explicit UTC offset and a
post-epoch instant; integer timedelta arithmetic preserves millisecond
boundaries and the existing five-minute future tolerance. Exact UTC
display also avoids floating-point epoch conversion, including at
the end of the representable calendar.

The prior source failed 13 of 13 selected regressions. Source passed
all 443 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 443 supported cases without failures, skips or errors.
All 23 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `15efef1bdc23656211872ee316f824fa4e25d78b4c558ce9facbd5831cb0e591` |
| Locked base JUnit | `568f304eea7bec9241b0e2bcf096d74eb9b1a374a6e74c8b6182f0c2f38f7f22` |
| Installed base wheel JUnit | `fa6d8d120be0e32e1d1b1be6c2b1e109dc6601bae2a11858b5cb7c5073a290fe` |
| Prior-source regression JUnit | `4ca9c5b7345c18400a637479ca0f666f935590d8e833660764398778353e88b9` |
| Source distribution | `393ccc7b273f586f56c285b65823e6ee8b240d79e7fd499372a06030ef320826` |
| Wheel built from source distribution | `51519440f38bc3e57bea5382f000b7ed6b4ab516c02d5463f08045176465e3a6` |

## Qualify exact prequential retained report and fold identities

Retained locked configuration, fold boundaries, coverage counts and
recomputed record identities use one typed comparison boundary.
Missing keys and lossy, non-real or non-finite scalar representations
are rejected. Exact integer and boolean identities remain distinct;
genuine real financial metrics retain their existing tolerances.

The prior source failed 8 of 15 selected regressions. Source passed
all 457 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 457 supported cases without failures, skips or errors.
All 22 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `5c00f1d9d9446dc3bb60a662072b10c7658d2dfb41af90ff6f5efe84c5724086` |
| Locked base JUnit | `b6945c24388a0f957e80956c5c5c4686ca7d63ee56aaffa6805208fb620940e3` |
| Installed base wheel JUnit | `e8c6527a6bbc81e156eb21db69dd9829e283c96245a593679acbb631d2252b93` |
| Prior-source regression JUnit | `75b3784ac0bce2b56ced5768f0fb353eddf7f338b0de89e966ea54c349dbb800` |
| Source distribution | `86f17485319e96331766bb82564be44f8f568faa72370bf4b7d81b633ebce467` |
| Wheel built from source distribution | `a2dbf6e9e140834c5ccb9008601f425315649bca70e9f4bee98fa88d4512ca8d` |

## Share the exact prequential data contract across report and attachment

The report producer and attachment verifier use one source data
contract, including feature names, exact source identity, economic
settings, selection clocks and the sealed terminal reservation.
Real economics use exact numeric equality; native integer clocks,
boolean no-order flags and source identity cannot qualify through
coercion. The ordinary report fields remain unchanged.

The prior source failed 1 of 1 selected regressions. Source passed
all 457 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 457 supported cases without failures, skips or errors.
All 3 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `437a6da9c720389787d08650a5dc9e5f023de84703b1ea9de1ed4f88ae55a5f0` |
| Locked base JUnit | `737230c1f904d17423fc82d0dc774bfc72776eababe5a55689a05d233f99476e` |
| Installed base wheel JUnit | `1bdc3af806f85580c03b792b3fd39a80afd89b33c90effa9db1ade5a06a7fc97` |
| Prior-source regression JUnit | `1ec5e8e31932e5fd17efc0c3250413e7f56e8aed31f0d0d33032d5a708a6765a` |
| Source distribution | `7daa7a6a8d72cd6538aef4dffda4953368a4a365dc06eac8307799cfab5b7bf6` |
| Wheel built from source distribution | `ad1cc3a1976953d705b586f9cd303944b1e4ec2895309218b5e67515041f3669` |

## Qualify retained prequential aggregate gate and suppression evidence

Fold boundary suppression counts and completed aggregate gate
evidence share the typed record verifier. Missing or lossy count
identities and non-real metric representations are rejected; the
original absolute 1e-12 aggregate tolerance and financial qualification
conditions remain unchanged.

The prior source failed 1 of 1 selected regressions. Source passed
all 457 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 457 supported cases without failures, skips or errors.
All 2 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d3d77a9c698b9223fa156edb8b977de00289ad5a656be70bd2f166b0adb75660` |
| Locked base JUnit | `8edfbf3f72a4ceee601daa59d0c21834fd000355b7805c17cd90c73bf826c5d1` |
| Installed base wheel JUnit | `50e09e0ac6017ae76ef9b6741f271f10979dd516dc6e71b2d306b992b815c712` |
| Prior-source regression JUnit | `44e4d980c2483850841651e8d6a469732c04e35ce5dce747c4ba0a25620534fa` |
| Source distribution | `4547473b45acefbbd6d55a6740396c5ad0e3bd1e5a1e77ec5a1f45b85f19cd6b` |
| Wheel built from source distribution | `850b75ff1923f9a2b8d795a6d69b1dde4d24d92ea4c563261a39c056bcf03cd8` |

## Qualify and reuse retained prequential fold policy thresholds

The fold policy is admitted once as an actual JSON mapping with
finite real edge, probability and selection utility. Edge and probability
must remain within their declared bounds. The attachment verifier
reuses the already qualified threshold pair for each retained prediction
row, rather than converting the same report scalar values repeatedly.
The existing per-row policy equality and non-overlap checks remain.

The prior source failed 10 of 10 selected regressions. Source passed
all 466 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 466 supported cases without failures, skips or errors.
All 24 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `7bafeb92042a4b7749fd8646e8d885b8c08bfabaabf22038ced98c48c60730ad` |
| Locked base JUnit | `3751b5298533e6e7cc3aba1e923ff7e477801025fdb8fffb421510bed174202f` |
| Installed base wheel JUnit | `c0b0e5618c725457dc428fefb3c0dc8d805f37ad89abeb8967223694acf8d290` |
| Prior-source regression JUnit | `6f3cd05ee99d55421f419a6ae94455a05d2671e6383f3a21238c3c133e56f0c4` |
| Source distribution | `16daf647d8e2dd1f026accb112faeb619454eb6c172a9d62fb31f0cc4306615d` |
| Wheel built from source distribution | `943cb69bf8baabb018ce66bc1431f6c3bca4e58c4c70561196ab42d3adeb6367` |

## Complete public signal decay diagnostic contracts

All 16 named public functions and methods now identify their input,
output and relevant failure contracts. The fixed horizon and event
diagnostics distinguish quotes, consumed-data outcomes, placebo
statistics and executable trading claims. The maintained public
contract check now covers 150 interfaces in 20 modules. The
non-docstring AST is identical to the preceding source.

The prior source failed 1 of 1 selected regressions. Source passed
all 25 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 25 supported cases without failures, skips or errors.
No executable application lines changed in this documentation pass. All
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `791ae940b3ef1221178ad81cc1917eb008781f9294cb3c6b09f8187b3dd2b955` |
| Locked base JUnit | `fe91c42e1cdf42ac124fc2bfb59f4529986a84a280ddac3977f21a1a2309150b` |
| Installed base wheel JUnit | `b6c17832b32f16de373f52d691a6ed05f15492df895478d0de4b7997bd4a38b4` |
| Prior-source regression JUnit | `1f92e9950412fb27686a596bc82b3e525b608840b02e4f0e0013947454cb05ba` |
| Source distribution | `966d553310edc7b0501174ff1b01e34ea7034bc54715161d41d9e5a050087cdb` |
| Wheel built from source distribution | `fb6699b84efb93857bdf14245949e03eff4c45b5099842d13badf8ab6d7e791a` |

## Reuse shared exact stable ranks in signal decay diagnostics

Signal-decay average ranks and Spearman diagnostics share the
qualified finite real vector and vectorized stable rank implementation
with the gross architecture. Spearman admits each vector once and
then reuses the internal rank calculation without a redundant finite
scan. Empty, tied, distinct and constant populations preserve the
defined results and exact rank values.

The prior source failed 4 of 7 selected regressions. Source passed
all 32 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 32 supported cases without failures, skips or errors.
All 10 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `00bfdd75d58a4cc994345d5c61f931fd6bea133c583008a1e8feb3bffe081ac7` |
| Locked base JUnit | `c22e3aaa99ee92ca939a5f674216357e31bc26cd2124e7da67208f7d3c134d56` |
| Installed base wheel JUnit | `72210673b68d353f496a77767193692e27aadc107feb8ab59e9358d9a4906cc2` |
| Prior-source regression JUnit | `4994dbd65e261b7cc0ca66f003f986070ef0faed0f5d9b633885b56023dd142e` |
| Source distribution | `48eeda4cf490777b4f8e2bffc4c667332cbe6628e8f0bcc5f403647c9c9c0064` |
| Wheel built from source distribution | `fb97990637e29bddbad5d4ef23e1967f8e6ab7c5b97245721d6cb7f74d5387f1` |

## Qualify exact signal decay horizon and ASOF quote clocks

Exact horizon matching and BBO ASOF alignment reject lossy or
out-of-range clock identities, invalid source order and non-native
horizon and age settings. Signed integer bounds constrain the query
range; a quote transaction cannot be later than availability.
Label uniqueness uses the retained exact future decision clocks
plus validated execution latency, avoiding arithmetic on unused
source rows.

The prior source failed 19 of 28 selected regressions. Source passed
all 60 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 60 supported cases without failures, skips or errors.
All 16 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `8ae46e57039d3e135addf0449c9f4c20596e9e4228f0f59c45aafebb17c42c25` |
| Locked base JUnit | `be57859a774434d08627c0824b6862ffb6bc65160177c5c0ee9282562ceb4af5` |
| Installed base wheel JUnit | `d6236b08ef2a87a0bc81de91870719777a54eaf2130db6ff9dff29dbeecccf32` |
| Prior-source regression JUnit | `72c80e7259cf7e1121fd67bbd72b5dc0844589c4b2cd0fc08ee9c6daaaf765ec` |
| Source distribution | `0ef21fa67f7fb98e71cdd91938f139802ee3c18e1f3e1eba6bbe71bfac480262` |
| Wheel built from source distribution | `9d910a8418775c39003aa06c5924e4e88e678908a30bc3ba39e2aa30f2715ddb` |

## Preserve weighted signal decay AUC under extreme finite weights

Weighted direction AUC admits actual binary labels, finite real
scores and strictly positive weights before conversion. The ordinary
stable grouped pair-weight calculation is preserved. When its
intermediate product cannot be represented, each class is rescaled
independently; numerator and denominator share the same scaling
factor. The normalized fallback retains the mathematical bounds.
Synthetic tied and ordered cases remain exact at very small and
very large finite weights, including mixed class scales.

The prior source failed 11 of 17 selected regressions. Source passed
all 77 selected cases; locked Python 3.11 and installed Python 3.14
base passed all 77 supported cases without failures, skips or errors.
All 38 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `42f2d4a2e756a8f45bc3643fad9527815ba1cabe6a75815e428c47ea09930be1` |
| Locked base JUnit | `65dce64e79586087f3754ac6f7964c53dfac429ef60481175e7391cdd3afd9f4` |
| Installed base wheel JUnit | `f8ac84eb2a11f0f088f1df1d6cf1c177536beb697bdc927346e6dadb96a3c1ec` |
| Prior-source regression JUnit | `cdd37471e67629ca55304e0b943d28bc398d8c9adfd0bf4e9cb88e898e2e2f59` |
| Source distribution | `f154ee1d3615784557166ee39f71c6db73e864d4985383d58837bda3fe77e1b7` |
| Wheel built from source distribution | `e5ade3fdd2b12bba0b437d93c0d88a323e1d656c1e47c2e2eb109ee14be7ff9c` |

## Exact static source and interface inventory after signal decay admission

Locked Python 3.11.18 compiled 2,257 tracked Python files containing
1,115,923 lines on `65e276932535ef8145024a6cb5591d031fabf3c9`.
The application dependency inventory identified 636 modules and 2,549
direct local edges, no unresolved local import and no cycle. The
public interface inventory contains 5,076 named functions and direct
methods, with 2,945 missing docstrings, 2,594 missing Args sections and
3,785 missing annotated result sections. The maintained contract check
covers 150 functions or methods across 20 modules.

A synthetic 100-population comparison of ordinary weighted-AUC
results produced identical floating-point bytes on the preceding and
updated source, with digest
`b0485364ee2bc9c046aba0d0acccb52480dce8c0b78b7aa7ef0e81e22d5a07ef`.

| Verification artifact | SHA-256 |
| --- | --- |
| Syntax inventory | `4d0e68326d436924c4b983d7ab0009af876d8bceaa622646b639b3db424b8818` |
| Local import inventory | `7cf13609940d951b2f7d615b8105fbb7a27b8a75deef3d236b0494da585ff912` |
| Public API documentation inventory | `098a053fd5d00e0d7b83a8b6f8220fe871143d52c8a9b73cafe49a033bd76028` |

## Share exact linear cross spread cash return admission

Dataset creation and signal-decay diagnostics share one linear
cash-return implementation. It admits actual aligned finite real
price vectors, coherent bid and ask pairs and nonnegative finite
costs. All returned gross and net arrays must be representable.
The ordinary operation order and actual entry and exit notional
cost calculation are retained. Both old formula fixtures used a
crossed exit quote; their formula assertions now use a coherent
quote, and separate regressions reject malformed quote evidence.

The first installed attempt hit scratch storage exhaustion while
committing a disposable warehouse fixture. The failure receipt was
retained; the exact same package passed after verified archival of
completed generated fixtures.

The prior source failed 16 of 17 selected regressions. Source passed
1389 of 1391 selected cases, with two unavailable DirectML skips;
Locked Python 3.11 and installed Python 3.14
base passed all 919 supported cases without failures, skips or errors.
All 24 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `8b9b8a9797be3ef482067ee4ddc2f38235bca5e931581d07ec6215a50f68b380` |
| Locked base JUnit | `1a40c0c24bf7654d5ac64ecb1632540977c91c19ae58aed25eadca65a3b0d7f8` |
| Installed base wheel JUnit | `336f8aa8645ef9b05541428195f9cd003acdeb459811b5f4a868dd4366c918ec` |
| Prior-source regression JUnit | `f09fce6b3072698215674d83d31ed896287cbe0e44659a88e083d0154298c7ac` |
| Source distribution | `096057a108fe775d9113a0f13ce77aeacd54b789a558c75fb52f11984cc9347d` |
| Wheel built from source distribution | `cde768a3661861790a3fa1a4512b2cbcc4ef2955fe6222124849198cdc475cba` |
| Installed storage-exhaustion JUnit | `d46b7907336a1a563328e786e299feb6ce014c4a0710c990df4ad7b1eaa912ec` |

## Qualify historical zero latency quote support and validity

Historical zero-latency comparison rows require exact ordered
arrival, availability and transaction clocks, actual boolean
validity and aligned numerical quote vectors. Valid comparisons
must have causal clocks, exact bounded quote age and coherent
positive prices and quantities. Explicitly invalid quote rows
remain missing comparisons rather than manufactured outcomes.
The first package build exhausted scratch storage; the unchanged
candidate rebuilt and passed after verified fixture archival.

The prior source failed 14 of 15 selected regressions. Source passed
all 109 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 109 supported cases without failures, skips or errors.
All 24 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `441033e14da249e7e2cf60b555a2dfeca54dbef72c3feb0711fc5e4cd97d422d` |
| Locked base JUnit | `f8d0c6d63ad46736489481bcc9ffed247b1fe58a0ee104ec4df18b5828839d6c` |
| Installed base wheel JUnit | `0338ce8b0e2bda4d3fce2a6d5ddc734cd6bae92092af6ab38f9e98666a7c229b` |
| Prior-source regression JUnit | `ce9f54b3b474efc8c9fd150426500a5b714f7cd08130ed0a2f575140d7ebbe23` |
| Source distribution | `b054d82998d0e16aa038e9731e68ed0d13c5640ae6c88e889dc2f3aeffe5d59b` |
| Wheel built from source distribution | `b93d3b711cc16883f86e6a4d4c4ae8652e60bec1f04ace97a12b501688a0e50b` |

## Reuse stable signal decay midpoint calculation

Linear diagnostic midpoint returns reuse the common coherent
positive BBO midpoint helper. It preserves ordinary addition and
division order and handles a representable midpoint when the
intermediate sum of two positive quotes overflows. The linear
return definition is distinct from the gross log-return target.

The prior source failed 1 of 1 selected regressions. Source passed
all 110 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 110 supported cases without failures, skips or errors.
All 4 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `37abc103df26bf25607dae93beace883961ca549fa4599fc0267dc6ddd5079aa` |
| Locked base JUnit | `86b3b437d903c8096c6117dd4148f0163039a3afe5598f69d13d0bd844e625af` |
| Installed base wheel JUnit | `43bba4d1f2e8cbfcea31ffae8d91ff70257cae19a9b36440c61f69d5903e8571` |
| Prior-source regression JUnit | `ca2a7109a4ccba3b3e04f8bf1c6cc0b85bc3de42d6ece6e54f33ab42c7658b14` |
| Source distribution | `c11025c107d28f25ba37884ae69ebf6020c37866032a7af7ff4a6795afd2c5aa` |
| Wheel built from source distribution | `94594b731c76c7f7d10354bc2f545b1c528ffd5ac2f40a60b2032d76d7d85de7` |

## Share aligned signal vector and diagnostic mask admission

Directional, routed, ranked and placebo diagnostics share
actual aligned real signal-vector admission. Explicit non-finite
signals remain excluded; lossy narrowing of finite values cannot
silently change routing. Selected masks must be actual boolean
vectors. Requested ranked populations use the shared exact
positive integer count contract.

The prior source failed 15 of 18 selected regressions. Source passed
all 128 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 128 supported cases without failures, skips or errors.
All 25 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `df77ae3340f43dfd2a4b16fa8cfe5d606caa40a11f0bed2e7b7ed099076b00b1` |
| Locked base JUnit | `fe71452dca414c20336b14fa45eeedbb7308f3a0e6c4a37a36c5bef6b194dc12` |
| Installed base wheel JUnit | `e0a9435f764348f6fcf01a330391a608c9c418fed5024ff01317dc9c2d18d3a2` |
| Prior-source regression JUnit | `70760a9c2686b94078791586c947e08c4736ecb0425512bfc33fa617d42f2d10` |
| Source distribution | `a8da06792c98bb50dadeeb2a73db0948de48bc3bec7757107c9b02a8769cd8d3` |
| Wheel built from source distribution | `bd3994de397b1d6cb1fc88a567e5099112b8af1223a896e2058e9677e43d41b9` |

## Qualify bounded placebo controls and numerical evidence

The within-day placebo function requires exact native positive
replicate counts up to 100,000, a native nonnegative seed, and
aligned finite positive uniqueness weights. The descriptive summary
requires an actual finite statistic and a nonempty finite real
sample vector. The frozen research design remains unchanged.

The prior source failed 16 of 22 selected regressions. Source passed
all 150 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 150 supported cases without failures, skips or errors.
All 15 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e4ff1987a21f0a8a83abe52d58b43428a93abb81f14daf006ef7623b433bd984` |
| Locked base JUnit | `dbb99f740a725566291aa5e34ffd6c65058764a63fc81e0628291f6fc1e3dd9e` |
| Installed base wheel JUnit | `1c9a353c33b81618e9383d2c62d24334ef54bf0108e51dd3d363ff67920f408c` |
| Prior-source regression JUnit | `b55e2ebbcac21a4cef4f7531b1b0d526a7992ecc5513dfe5e6b303533789ff99` |
| Source distribution | `d313b2a8bf518b01caa3c6223901d85e07c56abb559a293d812be2e03953b35c` |
| Wheel built from source distribution | `3dc971d79eddef2337e94b8eb662a7e8eec8ed540e32652c92e880c38bbb1047` |

## Reuse stable weighted AUC arithmetic for placebo diagnostics

Weighted AUC and placebo AUC share the grouped tie arithmetic.
The placebo preserves its ordinary group-total reduction order,
and reuses class-normalized weights only if ordinary intermediates
cannot be represented. Descriptive samples and observed AUC remain
inside the mathematical interval from zero to one. The same fixed
seed gives exactly the ordinary normalized result under extremely
large or tiny finite weights.

The prior source failed 7 of 7 selected regressions. Source passed
all 157 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 157 supported cases without failures, skips or errors.
All 27 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `df8820c11aa6fcbb3912260942e630b38bb853e241a52f2fd76fb3eea6b14071` |
| Locked base JUnit | `8219d517beec43d0fbe35bb9db97863c9b7f7fb5e0cab6bfdadf737f72a81472` |
| Installed base wheel JUnit | `5cbefd28517ba3ba148f9b42a6b4899f3d27de1f404acc7eab688b67643fea6b` |
| Prior-source regression JUnit | `9a7a0b48ee2a9640b5ff3ef81349deb3e93ab49d90bf5f1fbe0d56572b3c6ce4` |
| Source distribution | `4eb65499692db7f4e34a952e5e59da54a3018dd58c15f240d0cc9a439b0575d4` |
| Wheel built from source distribution | `e86757b158d37b42236c6a58332903334cca2916b4b9d26ad653b914ed333105` |

## Reuse contiguous day partitions for signal direction metrics

Directional diagnostics qualify aligned source arrays once and
partition exact ordered decision clocks into represented UTC days.
Each day computes the same directional statistics over its
contiguous source slice rather than scanning the full population.

Across seven repetitions with 64,000 synthetic source rows, 63,900
retained rows and 100 UTC days, complete result digests matched.
Median time fell from 43.447 to 29.913 ms and Python-traced
temporary peak from 1,150,927 to 576,563 bytes. These are
computation measurements, not investment performance.

The prior source failed 1 of 1 selected regressions. Source passed
all 158 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 158 supported cases without failures, skips or errors.
All 29 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b8bf8a867599a4e832ea582398e10a3161eea19f2811e9947d020b31284fb6ee` |
| Locked base JUnit | `c679b9cf24c62323747e4979c030e664aa18d6a728c5441827a42217a5a9b7fc` |
| Installed base wheel JUnit | `eb4a6d611519dde4eee0678d8aade91eb90b04a419db51c09acb7371768f1daf` |
| Prior-source regression JUnit | `1cdc7994f8e70cf09c4654db034e13141bcc8ee1f9b04d9ec36602eb26fbb261` |
| Source distribution | `cf2bf9d06a9119415e07e00aba58b24a3586a7a06ad780c197222dba2f554100` |
| Wheel built from source distribution | `3139e0ad76ad4ee359b1a14bfc97de3f7a509685f2c350d252f3f29d96669156` |
| Exact result and local cost comparison | `15c7888bcfae71aaaaa7974429edc31081c94d884353d5bd4dc5e59ff554d89a` |

## Search exact chronological nonoverlap event boundaries

Non-overlap selection searches the next permitted event in each
exact ordered day slice and admits already separated slices as one
boolean interval, preserving the original first-event rule.
Native horizon and clock settings must qualify before selection.

The 100-day synthetic comparison preserves exact mask digests for
both horizons. At five seconds, median time changed from 17.876
to 0.626 ms, temporary peak from 1,214,955 to 576,443 bytes.
At 300 seconds, median time changed from 12.410 to 2.806 ms,
temporary peak from 1,102,855 to 523,343 bytes. These measure
only computation cost.

The prior source failed 1 of 7 selected regressions. Source passed
all 165 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 165 supported cases without failures, skips or errors.
All 15 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ba76251ca28416972c0713d7cfc7400c67e5fdcabab32f2cd3208710dbe66001` |
| Locked base JUnit | `efaa7efbbac1869fd37f8da5b44637ed4cbba6035fdac9e6e37e544d320b3668` |
| Installed base wheel JUnit | `f5dcb8aa2e44cfef0b6dc3336dc8062ffe9db98ade6b19beebd80b221e701b86` |
| Prior-source regression JUnit | `72fbd37b57cd21584e508ec25a0b68ad214c789767bd2cf98f73aa4769f1b306` |
| Source distribution | `41faad4f811b094f589f9fe85d0d24a58e4d190d7321f4a2d53dcf23042850e8` |
| Wheel built from source distribution | `96e78975393b4a9d6de14b37b7137f86e2a73de71ca9250b6e0cd4c33947b3e7` |
| Exact result and local cost comparison | `0603504d6915c4bd7d4bf24c6a2f38c161fac0a3c48a4a74e1ddbb5a39a69ed6` |

## Share stable linear liquidity participation arithmetic

Dataset construction and horizon diagnostics share the linear L1
participation formula. Ordinary float64 division order remains
unchanged. The scaled exponent fallback preserves a representable
final ratio when the intermediate order quantity underflows or
overflows. A tiny underflowed order cannot manufacture liquidity
eligibility at its declared positive participation limit.

The initial broader source scope passed 1,466 of 1,468 cases with
two unavailable DirectML skips; the subsequent exact focused
scope adds the actual offline warehouse builder and direct invalid
participation settings. A redundant broader rerun was interrupted
during a LightGBM fit while the independent full checkpoint was
running; its partial receipt is not a successful qualification.

The prior source failed 7 of 10 selected regressions. Source passed
all 403 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 403 supported cases without failures, skips or errors.
All 24 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `03e8ae7fb624646e469bafdba0fc7e898d71e70b8755e0e9c60af487a07a5257` |
| Locked base JUnit | `df23966c7ccbff7febdad5d8fc837266aca6dacd58f87712b366679dd1c90160` |
| Installed base wheel JUnit | `f8a5630fc145da6d96a051d2c53c4f3c8014ea002109eb0ae7424c3d3c629068` |
| Prior-source regression JUnit | `f40cd7373929045c24429cbb9832c71e6a0b401a1d6f8672605a9bcaddc23f66` |
| Source distribution | `5210920823a5e64543ecd9549b6b190406e913eee741c06f65945d1a755c0317` |
| Wheel built from source distribution | `1c687581d12c7ad03a8a68242693ce16939f75d0f34964c5f7715664800059b3` |
| Initial broader source JUnit | `b879ede2f6d83b5c06fb3351e84a3742011d831a74fcbe002afdfb22e178814e` |

## Keep routed signal and direction summary arithmetic finite

Weighted direction accuracy preserves ordinary sums and scales
them when otherwise finite weights overflow a reduction. Routed
cost means select eligible rows before calculating differences and
use the shared representable finite mean. An unrepresentable
individual difference is rejected rather than admitted as a
financial metric. Missing comparison populations stay null.

The prior source failed 2 of 2 selected regressions. Source passed
all 177 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 177 supported cases without failures, skips or errors.
All 22 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `0a601ebbd70afd2e1fdc0ebeecc6ea19a5277ece181fdbf846dd49d53cec0930` |
| Locked base JUnit | `d9f21815e02b764d8ab05c52eb5010b7bea2397e4161aebf50af5aa0c2e7a213` |
| Installed base wheel JUnit | `5452dc2d153fbc932f72cfda9a2bd43ab90db0fbff98c3d66e6f8a1ce3baa0a0` |
| Prior-source regression JUnit | `4d974a22afda0673edb143a182f7c4859e10c5647933172b58e2d24bfe6ac4b9` |
| Source distribution | `0e5dc8b8cdd94cb0f966b5b11bdcdec1666aace1265a04b7318a2492aa4ee251` |
| Wheel built from source distribution | `620857b77924b8dea81134fd2f8883581212e065ccad9b4629d2472335a0d6e1` |

## Keep ranked signal event mean and median representable

Ranked event summaries select and qualify each requested net
outcome population once. Means use the common finite reduction;
an unstable even median uses the representable mean of its two
central order statistics. Invalid selected outcomes are rejected
and unavailable populations preserve null metrics.

The prior source failed 1 of 1 selected regressions. Source passed
all 178 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 178 supported cases without failures, skips or errors.
All 9 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `bddf5a3b4972a3a03f4e2b62d757e1e03526acaad97c9f67e7bfbb6943b27fd9` |
| Locked base JUnit | `8d74da920c2568e650942c95782059032650b5f74e747bb82eaf59db90432de2` |
| Installed base wheel JUnit | `baf9d7fbd56a9c543c85dcce54f050c59823b3f57bcf44af0982ef974ae95690` |
| Prior-source regression JUnit | `b22fc6711e5b1d2e14a8b1b61bed7f17f082293795b1d031e569420082b8a399` |
| Source distribution | `c45361b66b92ed3a20dd727c6cf462ac49c4c6f5f5d99b96454b5720daca70dd` |
| Wheel built from source distribution | `6cf9c980aa3eb0d33a85c844249d5b33060baf220f768783a6146ff07cf371a8` |

## Complete public LightGBM and outcome mixture model contracts

The eight named training, prediction, save and load functions now
document every input, qualified result and relevant failure,
including prior roles, calibration, continuity, persistence and
the absence of trading authority. Both non-docstring ASTs match
the preceding source. The maintained check now covers 158
public interfaces across 22 causal modules.

The optional outcome-mixture module is included in package byte
verification and the installed documentation check without
requiring its optional safetensors runtime in the base wheel.
The additional source-only LightGBM spec cases do not train a model.

The prior source failed 2 of 2 selected regressions. Source passed
all 26 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 22 supported cases without failures, skips or errors.
No executable application lines changed in this documentation pass. All
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `6e91191c2e75da57a638877fe442e845a2b5f806f7bf5b9971c42c37e3134808` |
| Locked base JUnit | `e316afe8ed2e33d82cd5086e975a0c7c7e9cceb48f36ff5fdd4cd8f6ae433f82` |
| Installed base wheel JUnit | `a4bdf8f7906a375b6c2976ac7d09c783b7c6ace6a543f8d9241497a791e0a4d9` |
| Prior-source regression JUnit | `ea4138ef75863306c93b62968d6da98d82bb72797e3d634041b78af7c3c7cdbf` |
| Source distribution | `b8dbe9459a27a2a7959703d2e1569547fdff43ef07489ca97424dbfe067464b2` |
| Wheel built from source distribution | `7e18aff2073afc136d59dbae3bc92653869a56763144fb8c9da1210ff200d369` |

## Complete public shared action model and feature contracts

Eleven public functions and properties now describe source feature
identity, paired side semantics, endpoint and member agreement,
training roles, model persistence and exact outputs. Both
non-docstring ASTs match the preceding source. The maintained
function contract check now covers 169 interfaces in 24 modules.

The prior source failed 2 of 2 selected regressions. Source passed
all 27 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 27 supported cases without failures, skips or errors.
No executable application lines changed in this documentation pass. All
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `872d9870f7c04b6c5f7a04dabd300ef13ede0e4beb1946a0126e6176e75c69d4` |
| Locked base JUnit | `b96e150047d35c01371dc8edaf3aab1d8c97f1234ba0d6fe17ebb4f43d4a09b9` |
| Installed base wheel JUnit | `dc955ac7031161207c83526dbb7665ae944c8d8169286cbfa825180371177056` |
| Prior-source regression JUnit | `0eaa769faea31ed52e9eaee59500ac66bf9c23c10386e998058d9adc2e4b3e42` |
| Source distribution | `0d6c1ea433ee2cb52c9fff8adc0177f4781416a341d654695179cd710e5b5702` |
| Wheel built from source distribution | `782868d08def5acda0685b66ba726c1eecc3f5e7c21544b91e216e741eeeb86c` |

## Exact static source and interface inventory after shared model contracts

Locked Python 3.11.18 compiled 2,257 tracked Python files containing
1,116,998 lines on `5f9719992e6a5fea6a260d01d4fdd5a085cbea41`.
The application dependency inventory identified 636 modules and 2,549
direct local edges, no unresolved local targets and no cycle. The
public interface inventory contains 5,076 named functions and direct
methods: 2,940 missing docstrings, 2,579 missing Args sections and
3,769 missing annotated result sections. The maintained contract check
covers 169 named functions or methods across 24 modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Syntax inventory | `274753eaae1af168e65837fea3840b140c91b5aa16d6c500e0956a3e205fce5d` |
| Local import inventory | `32b38762b12a5cfcb45b75d5eb9b75499d8dfdb577c2967cdaa74cce5102b35d` |
| Public API documentation inventory | `f477f0925c11f1d264a9a45e17906913ca19facf41b4f5c71fe1bf963823c983` |

## Admit exact action feature matrices

Action-side feature construction admits actual unmasked finite real matrices
with ordered feature identities and representable float32 values. A reusable
immutable signed column index and shared mirror helper avoid repeated schema
work without changing the feature schema hash. On synthetic 32-row inputs
median runtime fell from 0.169 to 0.048 ms; the 10,000-row result was noisier
and slightly slower (6.843 to 7.420 ms), with similar peak memory.
Both output digests matched.

The prior source failed 7 of 11 selected regressions. Source passed
all 170 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 170 supported cases without failures, skips or errors.
All 20 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a00f876203b6520ecd3017958b65f0293aebdf3a0f4dfe3f366a19c65df545f2` |
| Locked base JUnit | `940c294020751a387ee4fb8a402eefe273882958674b4b2fcea91a342bb86e22` |
| Installed base wheel JUnit | `9bd3a1032d20c6830f92b9d5ff543d38965d1ff1a0456d3e042a90bdd23706a8` |
| Prior-source regression JUnit | `2adc85ca9717dd8dbb7ec64cb8b1f3a7493b524948ba51e7f5bcb8ede29debf1` |
| Source distribution | `ad9a5527b8514c2e3420c8b74c8ed77d5dd5beb5f198d71da6b28b7f9b4de92f` |
| Wheel built from source distribution | `172001f9f04bb2b4411cf9c817d348d7b512853e3bd0579d31810317053bf25e` |
| Exact result and local cost comparison | `d42ad0b4737daa053fc092c6624d6f8311acf36f0fdd46c188657fbeb984f763` |

## Bind exact shared action prediction evidence

Shared action predictions admit exact endpoint identity, finite real vectors,
probabilities in [0,1], ordered quantiles, integer sides and boolean consensus.
Recompute side agreement using comparisons rather than potentially overflowing
subtraction. Ensemble construction rechecks mutable member arrays. The source
qualification includes an actual CPU LightGBM predictor.

The prior source failed 16 of 23 selected regressions. Source passed
all 194 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 193 supported cases without failures, skips or errors.
All 23 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f90213ad53275835274bf51ea5624b5159a3d3da60b44c2248fb4ce795f1521f` |
| Locked base JUnit | `fd01064e57325c86abaa650e2dbc523b6f72615da4654e25406f89d8419070d4` |
| Installed base wheel JUnit | `d6a31a51d9222ee78f7dc93f3ca2f843346ff38b563e92bd8c2a3f118fa2f98b` |
| Prior-source regression JUnit | `d12b2ad8b39ebcb745f0a312b8f9fd37d96f7aa5d9876e25ef93eafbcc98c241` |
| Source distribution | `6d9b1b8fa55c4634fc064db68c3efa2b002720a5c43175e1d82e402635cf06e5` |
| Wheel built from source distribution | `34f140d06b9e21d45061dead41e0451dd2993fd5f7d30d5508231c1c4a73a28d` |

## Bind shared action ensemble authority and agreement

Shared action ensemble and consumer contracts bind member counts, endpoint
identity, explicitly false authority flags, typed bounded agreement ratios,
nonnegative standard deviations and consensus consistency. Consumer policy
revalidates evidence and rejects nonfinite advantage strength. Source-only
cases additionally exercise optional model runner dependencies.

The prior source failed 9 of 15 selected regressions. Source passed
all 213 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 208 supported cases without failures, skips or errors.
All 20 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `5565277b8c1f0614c230140a874174fce43be47316e11e5fd4f1576ff04e1fec` |
| Locked base JUnit | `c73f6ef9551038fc9ebfbf853548e282ccf48a24be14aabccbebe3ea27f15141` |
| Installed base wheel JUnit | `96c625f263c3af4512ad16ca035b4eca119541f70e6cf096936e8e1845061280` |
| Prior-source regression JUnit | `87f47bd6fe2811fd46aea9603139c85a50b92c0bd5f440c74511d660d02e6598` |
| Source distribution | `36e05d16b9d92bf7c00925600c785f4c8c86f274ad2639d3d1bef03d0ed17eb6` |
| Wheel built from source distribution | `15a50d6d860b0b5c886f4c5f2f723acec91f0f4aa3a6af0b12d5359ab483740a` |

## Broadcast signed action features without indexed copies

Use a frozen float32 multiplier vector and in-place broadcast to mirror
action features. Ordinary values, signed zero and subnormal outputs match
byte for byte. On synthetic 32-row inputs median runtime was 0.032 to 0.026 ms
with peak allocation rising from 51,912 to 69,632 bytes. On 10,000 rows median
runtime was 3.601 to 2.786 ms and peak allocation fell from 14,983,808 to
12,894,224 bytes. These are local synthetic measurements, not model results.

The preceding implementation also passed the selected exact parity regression. Source passed
all 209 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 209 supported cases without failures, skips or errors.
All 4 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `37b31d8a487480baa17b6c0f3602144ac3e0ffccfb37e7d00a7a9237c2def87c` |
| Locked base JUnit | `3f38072c7fd8d0af2d4db33cc041c4be474803869bc7e0fffcc3d8aa48df60ff` |
| Installed base wheel JUnit | `b8ca1ee2b7419b510ee4b0fcd44035aae2d84d438e167ed02e366729d20074fb` |
| Prior-source regression JUnit | `e148b1d6a24046af0915cc1acc070f9ab5b9760e0f75ccb76c88be00a8fb00ad` |
| Source distribution | `adc0d3082d3840aa5501c2577207cff60a171fdd3e2ba82382ec9d63a15bee8e` |
| Wheel built from source distribution | `eea4d56978446b921bf6ac87a5868d6aa26ccc34adf6b822f27bf0844cf98da3` |
| Exact result and local cost comparison | `753cb34842826e66d6285cdbbe014aabb2e4025b840de51ef67e319bd0edbf2d` |

## Preserve finite antisymmetric advantage arithmetic

Shared prediction advantage uses the original half-difference operation on
ordinary finite inputs and halves operands only when the intermediate would
overflow. This preserves representable extreme values, aligned typed evidence
and ordinary output parity. A source-only actual CPU predictor was exercised.

The prior source failed 5 of 5 selected regressions. Source passed
all 215 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 214 supported cases without failures, skips or errors.
All 13 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `451f0adad7136ad0e08c13849316e0fc1228b75cbaa6781c9c24b98ec26c8729` |
| Locked base JUnit | `860f5672e7354d72140f796fc6ff83633712c1adda4917541978af30c89702ac` |
| Installed base wheel JUnit | `779b8362fe4ae3112a056645c98b7bca02a0bec455e4628ae126ad5942d288d5` |
| Prior-source regression JUnit | `57913f3053dd23a09eb6e64eca525043706270997d13bf467c6127bd725f44c7` |
| Source distribution | `1aa4ee0ecf26a725c1506c434142b0336948df9a7e0f7eb5c91632cb3295fcf0` |
| Wheel built from source distribution | `4f803b18176972f9a32a275d384812b6f389d08acd5f5121ce0641d6149225b1` |

## Share stable finite ensemble reductions

Centralize finite member mean and standard deviation reductions. Use ordinary
column reductions when representable, and scaled arithmetic when overflow or
false zero variance would otherwise lose valid evidence. Shared advantage
aggregation now retains finite values near both 1e308 and 1e-300 scales.

The prior source failed 1 of 1 selected regressions. Source passed
all 215 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 215 supported cases without failures, skips or errors.
All 22 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `df679abd5c5e6ffe989cfd22885c06ff7626158ac3b2c040f5d5c7708e34230b` |
| Locked base JUnit | `e980c377edc68d83da6da9bebda62b1c82412d9e7b48cd68acb1d1834c1df552` |
| Installed base wheel JUnit | `68a3da61ccbd9208be7bf1d1b810a6559597eaad538f60cba775f6338db5c294` |
| Prior-source regression JUnit | `356a12d8f8ac2025c8e05762c59ce98d738c1bb9e0bf754ba9b8af033d6a71cc` |
| Source distribution | `265c9e735305bc92cb4c4cf0006660575285bcbfd7665d5956a4d31453c7eb39` |
| Wheel built from source distribution | `bbd7c4619b04b429752646057d3db2ffc1b6999fd167e901b3d6e11cc6a42c2e` |

## Preserve representable action value ensemble moments

Apply the common finite member mean and standard deviation helpers to generic
action-value mean and quantile outputs. Preserve finite representable aggregate
results for extreme members while retaining failures for genuinely invalid
evidence. The multiline constructor argument changes are directly exercised
by aggregate tests, although there are no separately instrumented diff lines.

The prior source failed 1 of 1 selected regressions. Source passed
all 215 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 215 supported cases without failures, skips or errors.
No separately instrumented diff lines were reported; direct result tests covered the changed constructor arguments. All
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `9c84a33a5ab6603a393331ea26b3c940a490ed5e2a58dc51c3c40a5ce05bbe2b` |
| Locked base JUnit | `53888c3732ef6126d0ab6c0896ea1bfc1e2398ee1616485077a192291252c701` |
| Installed base wheel JUnit | `c29a472de297d7b50902b878f2900937bbe26b41169ad68eecedcdd443b99d8e` |
| Prior-source regression JUnit | `47e3145093feed78460e03dd1de8212e1473f27178eebf553e5bd1d9db6736ed` |
| Source distribution | `fe576c38d9bc7d74afccbbeec4dc16354ee7a70c166573da43568ee191099d7e` |
| Wheel built from source distribution | `966bb44836c3c4d214feeaddf990336e3bafb2b92d9c26e8d7436c99c136fb91` |

## Release per side ensemble stacks after reduction

Aggregate each side independently, release temporary stacks between fields,
and reuse the common aggregate structure. Eight synthetic members and 20,000
rows yielded the same full output digest. Median runtime fell from 5.567 to
2.892 ms and traced peak allocation fell from 12,616,856 to 4,551,219 bytes.
This is a local synthetic calculation, not evidence of trading performance.

The preceding implementation also passed the selected exact parity regression. Source passed
all 216 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 216 supported cases without failures, skips or errors.
All 33 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d831b1039ec9f10dbf22a8694b86132af206e4a4d7fddfe5efb9352ee1ccc3e1` |
| Locked base JUnit | `337c9b66af1dc1809fe3df82ff00d31d27d6806cddc2a8e91a8a77d5970e48f9` |
| Installed base wheel JUnit | `217028c0278799a92d9576a63b037fe0ad74c21b81439d7063ac02d96ee67803` |
| Prior-source regression JUnit | `9bcb82e8f1bf904ddcbc382976d91830b2d2a6699f871f18b03511afc912af19` |
| Source distribution | `886943db87f0cf5873a6c268b2e03f3ca5271ca73d1d86b67745bddf5b3b2b94` |
| Wheel built from source distribution | `a5728bab065bef738d30bc43d874a79fdde459989178fbc70ba5a31b5972c4fe` |
| Exact result and local cost comparison | `a1f8dc840f689335acc8ef3301ff1368b3a5ba0b16e4cc0143095d4c5b37d0a0` |

## Admit typed ordered ensemble members and router mass

Generic and shared ensemble constructors require actual ordered typed member
containers. Router evidence must be real, unmasked, finite and individually
within [0,1] before normalization checks. Retain only one side stack at a time.

The prior source failed 1 of 1 selected regressions. Source passed
all 218 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 218 supported cases without failures, skips or errors.
All 18 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a5853ff6fb4936e56b8722e4b9cf328ff39adbb238c9aff42fb792a8234487d4` |
| Locked base JUnit | `810bfb19b562c3a9a1897e9e2e333b39546a1eda566ba3fa0d277345d4866dbf` |
| Installed base wheel JUnit | `71da96177feb664f2ee0849890d9f70c3f15b6854aac939c3ffc8fd0366c9c12` |
| Prior-source regression JUnit | `fb448045fce90ef294b6d5ca68460d5e0df6d3466042e6a4d16b93f2e7b75501` |
| Source distribution | `65751af9e3ad0ff6ad29c8b648e74a05f9d9b49c2e06d2d2673d0d7c8a696b39` |
| Wheel built from source distribution | `f4c59544c99988c4b528923234d2f091e8acbe6d3fb14472b1b8a3d583649b03` |

## Reject hidden masks at exact clock and vector boundaries

Shared architecture validation rejects hidden masks in exact decision clocks
and finite real vectors before conversion drops missing-cell evidence.
Unmasked ndarray subclasses remain admissible and produce ordinary contiguous
views. Source qualification includes optional model and research dependencies.

The prior source failed 1 of 1 selected regressions. Source passed
all 628 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 489 supported cases without failures, skips or errors.
All 3 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f4f6e1c7745b8409d92e6ebd183bd9fc1c0dc7ec8f52bfa5969865dfd0dc5ee9` |
| Locked base JUnit | `8b704f534892f2947890797d2f62a2a18a7d5d2c6ee6756921a8e59b4fa565c0` |
| Installed base wheel JUnit | `c4640a40256bb5f2dfe5bb62439263f5e24471fd28174cfb5f4290d98e06e625` |
| Prior-source regression JUnit | `0f60e48a04ba224a6056c905792ef3039446563f0be4e08e5e2446fd381d57cd` |
| Source distribution | `53ac3aff7df55d8337787dfa74925ac04652e1cebd9004206faa5c9de10e5745` |
| Wheel built from source distribution | `41616b04cec16a1e9ba1b3162f25be004938ece0912282c7816545704b97cfea` |

## Reject hidden masks in dataset and cash quote evidence

Centralize hidden-cell detection in the feature contract. Dataset creation
and row selection reject hidden masks in row identities, features, clocks,
numeric and liquidity evidence; selection requires an actual unmasked integer
array. The shared cash quote calculation rejects hidden masked price evidence.

The prior source failed 9 of 9 selected regressions. Source passed
all 750 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 750 supported cases without failures, skips or errors.
All 8 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `94ec21bbc4087f46094327fd2a8408c2a7df2a034a849f29745e849ba6ef62d1` |
| Locked base JUnit | `e1f2d317b23a56a0a6f17b9ad4415c11bcd8a29d8f3d88b5006adf3d7b767833` |
| Installed base wheel JUnit | `b44c00abc721b07f098d7dead459b1f1ada3df7bb76565f92d1071fd6c745e0e` |
| Prior-source regression JUnit | `9bd02194702f03b96372e53a0a086e954708958ac8aec3e667f781160eeebf8e` |
| Source distribution | `5a93ea0b62f1c8eb9744a53bd554df32dba39269455e1093db80a458897dd609` |
| Wheel built from source distribution | `f55b7c6313ff5e1719bf6bf034c1d1a3f7f56de5585db41de1cb4f2714acffef` |

## Reuse common hidden cell contract throughout action architecture

Gross and action architecture, signed feature construction and shared action
prediction reuse the common mask admission helper. Score sides and consensus
reject hidden cells before conversion. Unmasked ndarray subclasses retain
ordinary array admission. Explicit exclusions remain separate evidence.

The prior source failed 1 of 1 selected regressions. Source passed
all 751 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 751 supported cases without failures, skips or errors.
All 2 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `27be9073eefa6020bd153176a87b4d2f14e75810f43172236494a9bc01b1af64` |
| Locked base JUnit | `b2c837d81666f0e7d2ddcc8eab40d51be2d78552d84307ca25f4550c77776147` |
| Installed base wheel JUnit | `6cab0ab2d3a247e3220d88a19d010f4a260da336e9b319e597a64ae1365efcd5` |
| Prior-source regression JUnit | `7ce461a0c947443c13c1f47eb34d308178165b6aaf6cc5353f599be01e3d6c98` |
| Source distribution | `6ef0763fc03558538b85d313b89b9210937840d68e9fa9fa700302294427e3ac` |
| Wheel built from source distribution | `58cbca2ee411ffbcfd73c605afa58d096e63e7c8523ce4dee6dab3c9f1bc737c` |

## Reject hidden masks throughout signal decay evidence

Signal-decay diagnostics reject hidden masks in signals, row-selection masks,
labels, zero-latency quotes and validity flags, routed and ranked paths and
placebo outcome evidence before conversion or conditional selection could
discard the invalid-cell marker. Explicit exclusions remain supported.

The prior source failed 2 of 2 selected regressions. Source passed
all 753 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 753 supported cases without failures, skips or errors.
All 8 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c6cd3cf303b0e468ff0c9ec479be94e2c964cdaefccc34304d3099cd00cd0f1d` |
| Locked base JUnit | `c30d63d8bdbfe69de7ba7230cd3218ee08847abb4503b8af1603869c25b7e1c0` |
| Installed base wheel JUnit | `5c57f15257217fff4235dd1d56f9106e319e5d972e4ab78c45f1b092408cc95d` |
| Prior-source regression JUnit | `533c63dd7a98c3a4a2413613b8fb8f1c20cc11ad17825b64109d73d531d8308d` |
| Source distribution | `5e50285cc427f0e79315e796cdb2c24ac7551be95cd5a76da124df1505e9f091` |
| Wheel built from source distribution | `f7c743630424a77d136ec51c77974e72c2c7528c09d4714c20cef381213815a4` |

## Reuse exact chronological UTC day partitions

Ranked event and placebo calculations validate exact ordered decision clocks
through the daily direction contract. Placebo partitions use contiguous UTC
day slices rather than repeated full-population equality scans. The explicit
reference permutation preserves the same seed, order, exclusions, ties and
weighted AUC for multiple UTC days with differing class weights.

The prior source failed 1 of 2 selected regressions. Source passed
all 755 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 755 supported cases without failures, skips or errors.
All 15 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `1a6cd969d7f8eeacce909937430057aa2e44dc8f89e016f4fef4a736378d48e2` |
| Locked base JUnit | `1be5450659b1746c7d0868c22212182d08eacd2dcf6afb6ef34858dc1b082ab0` |
| Installed base wheel JUnit | `a1078812c4ba1698faf0d01d1c2589c5bb8e7f28df2c3739672ecfcbbaab70cf` |
| Prior-source regression JUnit | `3b48a7ff46976bad36c7fe96392eb074df57fb49574ba5a74ee56e7366c19300` |
| Source distribution | `0de5706bdd9a74604b3fc516d36734855348b9b730f608c4f77216cce95f8cf8` |
| Wheel built from source distribution | `333def79f0e45a7adfa9c0fb94f86e9964448bca278431db89803eebbe97b40f` |

## Admit actual aligned signal path eligibility

Reuse one boolean vector contract for explicit row masks and delayed or
zero-latency liquidity and validity evidence. Reject non-boolean values,
non-array containers and misaligned shapes before conditional selection.
Unmasked array subclasses retain identical diagnostic results.

The prior source failed 1 of 1 selected regressions. Source passed
all 756 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 756 supported cases without failures, skips or errors.
All 8 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `4a92e13c4e699cac8dfccee747ac608a70cc97fddd133e020072d3f6dc5b1c9b` |
| Locked base JUnit | `a8a2cdbdedf0464312737371b4498b4ce708fa686e562bfd7cb3be706292474b` |
| Installed base wheel JUnit | `c4a9613ec3552e5bcc2659391f902de21086ed3fde1d7f838c315edd9e72676c` |
| Prior-source regression JUnit | `4f5972d78e9d379f6f941116a088863d6087a16a84c6563d2f3f091dac94709e` |
| Source distribution | `5f8d72e8cdd4fbcdd0cc9f824578a050d31461c011ac01afd0a476a6118ea46a` |
| Wheel built from source distribution | `a30f86751e2a781d749b84dd86a1b135ba88229e727971f667565d85a08c48da` |

## Align real signal path evidence before routing

Share real vector alignment and float64 admission for signal, direction,
routed and ranked outcome and placebo inputs. Reject malformed types, shapes
and unrepresentable finite extended-range inputs before conditional selection.
Retain explicit nonfinite exclusions and convert unsigned midpoint evidence
before signed negation so unsigned wrap cannot reverse its interpretation.

The prior source failed 2 of 2 selected regressions. Source passed
all 758 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 758 supported cases without failures, skips or errors.
All 11 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `aa776183ecd5f964247a9a3103ab624145d18dea03b900d9ede8a55ab74e8ed3` |
| Locked base JUnit | `1f1a9b210e0b4acaa36b28406bb5b1f0bfaf8e6f2c1c28e506f9cb03fcb5974b` |
| Installed base wheel JUnit | `cf58523715de529792954c0cdc63052a742c86fb96312216ec76f26cd313135f` |
| Prior-source regression JUnit | `8a21e0f01f4e99e044f1d9742b6abaee3c05365b07a61eee0f0322b0f542894a` |
| Source distribution | `65a4c5572e865242bffe2abc64a4c5800218d61803556c062f616505d9f39069` |
| Wheel built from source distribution | `9d0990f1add184e78a38c068f1857e249f559f8b03f5d4faf06769a4edddb280` |

## Exact static source inventory after signal path admission

Locked Python 3.11.18 compiled all 2,258 tracked Python files containing
1,117,955 lines on `bf9744edc512ee9fd1c49ff63618923728fd06ad`.
The application dependency inventory identified 636 modules and 2,550
direct local edges, no unresolved local targets and no cycle. The named
public interface inventory includes 5,076 functions and direct methods:
2,940 missing docstrings, 2,579 missing Args sections and 3,769 missing
annotated result sections. These counts represent remaining documentation
debt, not completed API acceptance. The maintained contract check covers
169 functions or methods across 24 modules.

The preceding wave qualified each source change independently. Its final
source, locked Python 3.11 and installed Python 3.14 base cases each
passed all 758 tests without failures, skips or errors. The last full CPU
checkpoint is recorded separately; the next full run adds the shared-action
contract test module.

The detailed candidate paragraphs formerly in the implementation guide
are preserved in the companion release acceptance checkpoints. No
qualified contract or source reference was removed.

| Verification artifact | SHA-256 |
| --- | --- |
| Syntax inventory | `efa3332cac3acfec7217705b5ac400967f5fa9af0dcfbce2e4cc8ce1710aef1e` |
| Local import inventory | `44b9a20f6be7aa8cacea5a4bd14a1b478ec42ce11c33e2263e5fc9ae07dab848` |
| Public API documentation inventory | `29e35b95ab1603db9c6ed8e6931e4ef8a79c0656def2e579ce602699c8ce2e22` |
| Relocated candidate text, excluding trailing whitespace | `c248f80a20df330b60a6e0998dab55923339417981b500c5d6886bbbc89e6ee7` |

## Document the remaining causal microstructure model interfaces

Document the six direction-screen, eight selective-action and nine three-action
interfaces using named Args, Returns and applicable Raises sections. The maintained
contract covers 192 interfaces in 27 modules, including all publicly named module
functions and direct methods in this subsystem with the scoped naming convention.
The source edits preserve the executable AST after docstrings are removed.
Source qualification includes the actual synthetic CPU model and artifact tests.

The prior source failed 3 of 3 selected regressions. Source passed
all 55 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 27 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `27691cf01e5f1b978405eb023bb8081baebe2f14d19d98f5f1eb5089d759bc0b` |
| Locked base JUnit | `85200d0dc5408c8f5b31986ba9c0608ba614d7af8602bb7d0a85ce6c192dd709` |
| Installed base wheel JUnit | `e7a7b64d23693c0df9ffb8aa0666f4471623d0085c858c6cb740040e94f6fbbb` |
| Prior-source regression JUnit | `9cdda56e37b8b32323017a99963c3caa43f69cd8d60f07f26087ce732d8e5744` |
| Source distribution | `ea4269698b350771527bfcaed6abe25e39cdd8a11dda42ab302e404f523aeb97` |
| Wheel built from source distribution | `0f02e0330b928a343edec6182b0d846bc6bf64983b3d7cbee874b5a4e6bcb25b` |

## Bind exact direction screen prediction evidence

Direction-screen predictions require nonempty ordered exact endpoint identities,
actual finite real unmasked vectors and integer side evidence. The conditional
probability, signed score and selected side must match the two raw probabilities.
Authority and claim flags must be explicitly false. Aligned CPU predictions retain
the original probability calculation and mirrored orientation.

The prior source failed 13 of 16 selected regressions. Source passed
all 97 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 90 supported cases without failures, skips or errors.
All 9 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b60feef7f9e2cd2bd51596a889409458681ce65e2be30bf446354a387c1ab211` |
| Locked base JUnit | `343e7693d34bad1e1b3f4f46db51f43b96d8a944e365c77f2fa11e580f5fbd09` |
| Installed base wheel JUnit | `d6a7d0cc45cabc27aa332c07cb5acddf8fda0853099f93a89c6c1f55e1be75ba` |
| Prior-source regression JUnit | `9d48023b761265cbf6d633dd0193749b4fe18ec445707a017344a5c1905585e7` |
| Source distribution | `7fcf5ef23bea533c99db6e7ffb6d70bd1060c4b782a3b348fc459be52284fb49` |
| Wheel built from source distribution | `85c5e90adbc0672e2e148d97f021443acf1bf1c1aa6eefde852267dc992a1d4d` |

## Admit exact LightGBM role endpoints and sample weights

The shared LightGBM role boundary requires actual ordered unmasked integer indexes
in range and at least the declared support. Weights are aligned actual real unmasked
arrays and remain strictly positive and finite in float32. Omitted weights retain unit
values. The same contract serves the outcome, shared-action, selective-action,
three-action and direction-screen model entry points.

The prior source failed 14 of 26 selected regressions. Source passed
all 165 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 116 supported cases without failures, skips or errors.
All 12 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ec75f7ff1a9235b17aa1523ef06a34f2fdbe52ed57776990d5d3753f81c44f48` |
| Locked base JUnit | `8a0e17a29cbabaf0703e2b3326f61620aa541844015be6b788d0a1fdf46b8588` |
| Installed base wheel JUnit | `631bccfb79b141d9a80b031cde7fadc6dce4b1eef4189921676de0b4ed184a8d` |
| Prior-source regression JUnit | `a449c35f198f0dc42e8020a7a3c1845d611f88290dd38c3ab2f5bdd6d87079b4` |
| Source distribution | `b3f3e4f0dd2ae528e6a173ca235c24a1601562ae89336de0cf18ff6ab08229e5` |
| Wheel built from source distribution | `b5649e4f5177bf8a98da29361765034141f5c131b78f7acddbc9f937afcbb986` |

## Bind selective prediction evidence and shared side agreement

Factorized selective prediction admission preserves exact source endpoints,
finite real vectors, distinct probability identities and ordered quantiles.
A single preference validator checks actual integer sides and boolean consensus
against shared comparison arithmetic, avoiding intermediate subtraction overflow
for representable finite action values. Prediction uses the same side calculation.

The prior source failed 11 of 14 selected regressions. Source passed
all 151 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 130 supported cases without failures, skips or errors.
All 19 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `010e7f9f2bb07feaab9ed53148f377ddc2b6e5ec16a9e9fb24e1a59a1496a6c3` |
| Locked base JUnit | `657694ade7d5f0b83445a5dd8c7c984df3877b6e3fb79bc0b7703f80414e6ecd` |
| Installed base wheel JUnit | `a9ea7691fb6a023a0ae2a2826d2fe768a95672636d81ca34e0f7d6c60eff7ef4` |
| Prior-source regression JUnit | `ed82833e01e22742c8d0b3db4f9ee49296493a3b8ebdd5a06a25c12d27c79d61` |
| Source distribution | `df3a7ad1d5e3f96e86f824fe3f853a407ba8114798a74df63c37acd038d6f075` |
| Wheel built from source distribution | `51cdc56aca27ecae1ea1823a5c9c1e6e90985c253bb701082b2b78efaecb7238` |

## Bind three action prediction probability and side evidence

Three-action predictions reuse exact endpoint, real-vector and side-agreement
admission. Preserve separate side-profit and decision-class probabilities,
require positive opportunity mass for a defined conditional direction, and
check the probability identities. Prediction uses the same non-overflowing
mean comparison and bounded decision-side score.

The prior source failed 12 of 14 selected regressions. Source passed
all 165 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 144 supported cases without failures, skips or errors.
All 11 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `085b822f9f774b6b4e7762bdc1585220a3834867f2bf0b82889cb45cf03c2c9d` |
| Locked base JUnit | `61611313694b6393b1798f9535b0fd7f836dab223c45add5a8bf1f6e1c5117c5` |
| Installed base wheel JUnit | `275f81ec5661736e3a70b4f4b1c9c2045ab42a195f9e6f3af206f338e8c9c8d7` |
| Prior-source regression JUnit | `6c1895568cb2f9c3f7e1131ed6bf952b80f939e8feae1d7d589cd89482d3b5f8` |
| Source distribution | `c5952839e347b4d30c5d8f6bc7d52e526616055855b2f4af6c8feb980f06758f` |
| Wheel built from source distribution | `025a246de61f50dae465baa43aaadc6b59ce0e5542d9cac52d01478e5b1a9b57` |

## Revalidate typed ordered factorized ensemble members

A common ordered typed sequence helper validates every member again before
aggregation. Shared, selective and three-action ensembles reject mutable
member evidence that no longer meets its prediction contract, and reject
unordered or non-sequence containers and wrong member types. The shared
public list/tuple admission remains unchanged.

The prior source failed 2 of 2 selected regressions. Source passed
all 167 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 146 supported cases without failures, skips or errors.
All 19 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `0aebbe5279cf5eafb130f343f62bdc95c528b1c5a123a3b10a9b4a1def175d5d` |
| Locked base JUnit | `a1161cb66e1b01ff0c3655b6a5f034b2a67c50ceb17a7f4759e599cfb1288a74` |
| Installed base wheel JUnit | `6598700ee75cdbaac5ca0c9143ba23c0e129287578a01124ce05433acabd82df` |
| Prior-source regression JUnit | `95e09a49d44dce1416efaecc4fc39346de44cbef1910ef28dd70939805836233` |
| Source distribution | `4c3bfb9d24d42c347ccd97d595846a5a9c8042b500f6038b1ab990a4d1c92dac` |
| Wheel built from source distribution | `276b2e5add2619a46b9bfb7cc276d7ecca19f05a5788682c1d71b962721720ac` |

## Share exact action aggregate and trace evidence admission

Move generic action aggregate array admission into the action architecture
for reuse by model and policy boundaries. Require the typed aggregate, exact
ordered endpoints, finite real unmasked vectors, valid ranges and explicitly
false authority flags. Barrier traces also reject hidden masks in endpoint,
side, strength and eligibility arrays.

The prior source failed 1 of 1 selected regressions. Source passed
all 302 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 281 supported cases without failures, skips or errors.
All 19 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `80448d98c6fcc963645ac429d22ddfc15d42d840ffcb54dd7d94385a2ffbb3eb` |
| Locked base JUnit | `05cda09640a944f3ce28bffe9d4bb5eada6190defaec038f74e87cb724ed457f` |
| Installed base wheel JUnit | `82c055c3ebc2a7e7cad9e9874df660a254b639d2e9ee67ad3532fb5b106cff01` |
| Prior-source regression JUnit | `992f1eaecd3359de28b4643d6d49738383825533335849d966dfadaaf7f9f6ea` |
| Source distribution | `e98ac9849417feb0a0336593704bba31d470be0b263cb596b313896ee4a0585e` |
| Wheel built from source distribution | `0ef8a93d4cd09dcb3e74c0e9c94aa05770a080dc5d8f3b88500c9b4ef6bef1ae` |

## Bind selective aggregate and policy evidence

The selective aggregate and policy share admission of typed nested action
values, exact member counts, authority flags, finite real aligned vectors and
probability matrices. Recompute moments and direction-member ratios from
member evidence; consensus cannot exceed members with nonzero direction.
The consumer rechecks mutable inputs and rejects unrepresentable strengths.

The prior source failed 2 of 2 selected regressions. Source passed
all 308 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 283 supported cases without failures, skips or errors.
All 31 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `0942c1d9625b938a82ad5eaf61c3d1576dabd0909780e853b94dfed1c6e5cc1c` |
| Locked base JUnit | `eee84621c1adc9315959a675ee6ca45c5e22de0dd2c13f6311b1374f3604d453` |
| Installed base wheel JUnit | `b9ae5222b15f9f0a50f290c67d033694f35692f6670d78bf24c5a4ff7c5483ab` |
| Prior-source regression JUnit | `93e46e34369ca2c1e76d67cf575ca23a63ca5e558ddbb5bc9af159931244dcc8` |
| Source distribution | `147239f5acfe8a3545e8e6df2c21f7d681d48858827e502e779d1e030e85eff6` |
| Wheel built from source distribution | `5758c5155e31c0cba7766f1a703987238ac9dc2121f40910485c97f1c33a188b` |

## Bind three action ensemble and adapter evidence

Three-action ensembles reuse exact nested action-value admission and typed
probability matrices, keeping decision classes separate from side profit.
The aggregate binds both side masses and limits consensus to members with
nonzero decision preference. The selective-policy adapter revalidates the
entire mutable source ensemble before creating the separate policy view.

The prior source failed 1 of 1 selected regressions. Source passed
all 309 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 284 supported cases without failures, skips or errors.
All 17 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `85d67455be84d9417a59ff790fb970e0eefd866f0f4e8f34b96d3617c6bf7ec6` |
| Locked base JUnit | `1dd074d3261982d4ea3b7f9e434602015d408b7b3a63257da1ccf6275699d2ae` |
| Installed base wheel JUnit | `ee94b73670fbc252ce37e644c1db0718ba8f2932da1e864f3a0b1ed35de6c60f` |
| Prior-source regression JUnit | `edee25da23a5ef5031dd823a9824d7bf2aa549fa421ed69957c850236d2f7e8a` |
| Source distribution | `eff022a950a7ac84bff3893db8137a86516ed5a3923f019c194d5700f1f17de2` |
| Wheel built from source distribution | `d741f872941cd9f8d15f053b57b0c960eafdcbabc9461336fcf2c442f0cf9d21` |

## Reuse exact nested action evidence at the shared policy boundary

Shared-action aggregate construction and policy consumption use the common
exact nested action-value admission before signed advantage checks. The
consumer passes the already qualified action arrays to the common policy
calculation, avoiding a duplicate validation pass. The shared public APIs
retain identical ordinary research score semantics.

The prior source failed 1 of 1 selected regressions. Source passed
all 310 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 285 supported cases without failures, skips or errors.
All 10 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `391932d7c1e0ae4fd1d2341e67bb3175cf8cace6602248671a28d23bc68630dc` |
| Locked base JUnit | `7dc5ac989fdf52abe9937ba3c21836e295d323386691a4e85c9cc09c707d4281` |
| Installed base wheel JUnit | `fa3e091a2a673b47e0ea8b929b7afe5e1169029f1f0f5222e1b27062b0421999` |
| Prior-source regression JUnit | `5da10801b314f6f4f764b8c54d279f78bfda29a349568782f8efe6fd86b08a04` |
| Source distribution | `a92719f8f0e0274f87cda8af57a36ba6802d11de11ca56bbc10c42dc205c854e` |
| Wheel built from source distribution | `1af31472b92d272a9019a99086bf9d4b979cf19aed0e1282680daa10d5e544ae` |

## Share exact serializable LightGBM model specifications

Four hurdle family specifications share the identical frozen model bounds
and exact JSON-native numeric admission. Reject coerced counts, nonfinite
penalties, boolean numeric impostors and unrepresentable scalar values.
Direction-screen settings reuse the scalar admission while preserving their
distinct experiment bounds. Ordinary native settings and hashes are unchanged.

The prior source failed 1 of 1 selected regressions. Source passed
all 339 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 286 supported cases without failures, skips or errors.
All 16 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c1594ad76f9d39388206a387f180096c91c5a661da41076296a8afbcb2fdb00d` |
| Locked base JUnit | `dc07c2bd205340b6f683f49f750789c23762563f12777f524426dd05cac1dbb1` |
| Installed base wheel JUnit | `aadb13f4d130fb228158306f364c5435b4f6c4ea27c9fd6280b0f11e9cd61864` |
| Prior-source regression JUnit | `32d4808f3094d543dd66f04f554701520b5205a7dd833768ce3d28e96d1c0759` |
| Source distribution | `25fe42c786d3030e9e9ef4883bb0590acc70a563413655ed3bfb8311a1f94299` |
| Wheel built from source distribution | `fe29d5c39583469f3611f8b8b44c0bd42fd4a1cacb4406a07f688229b1568c89` |

## Preserve bounded direction utility weights at finite extremes

Direction utility vectors use actual aligned finite real evidence and a
positive native scale. Ordinary margin weights are unchanged. If subtraction
would overflow, scale opposite-sign operands before the bounded ratio so
representable clipped results remain valid at extreme magnitudes. Synthetic
regressions cover finite ordinary, near-maximum and tiny-scale inputs.

The prior source failed 2 of 2 selected regressions. Source passed
all 295 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 288 supported cases without failures, skips or errors.
All 18 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `100a3ede6ecd489c96c1f3862575b48b77eed03b9619d9dbd4d0b85bf2fbd539` |
| Locked base JUnit | `0849eaa2e49918cee3cdc1d968d64b889d20319154ba2c533e9e65a52929f8f1` |
| Installed base wheel JUnit | `bf18e402033ec4d6f8f2bef45a57ac57c9921106d4351fce5ab8ed2854579f47` |
| Prior-source regression JUnit | `9f5c718671dadd8b264c8de93e0d01a26917bafd8385d47bdac82f8d21938a37` |
| Source distribution | `efc20032ecb63b69b97b57763d5f64f50a7858d28ef1f2b3ce9952f217a7e4da` |
| Wheel built from source distribution | `ba8a4e06345e0d2da535491aab6b5ed5483518cb884b1af7d4ebde27ba07eef5` |

## Use bounded strict local model artifact decoding

Five LightGBM families share the bounded local JSON reader. Qualify regular
file identity and size on the opened descriptor before reading, verify the
retained byte count, and use the existing strict JSON decoder for unique
fields and finite numeric values. Canonical source artifacts retain exact
round trips. Source tests include a retained synthetic model artifact.

The prior source failed 1 of 1 selected regressions. Source passed
all 344 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 290 supported cases without failures, skips or errors.
All 34 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `92a9ebcd1949c1ee1bd839331feec0088434c9eb70dca158aafc55db0e2f8efe` |
| Locked base JUnit | `eadc086f3ce5b686bb35c50c160ed9637a40aa93f00eb334502a54dd5f963e9b` |
| Installed base wheel JUnit | `d59e1fd8585c3d5662a8d6aed937d832c82cf85e31abb6c44fe02b9e889ac5a2` |
| Prior-source regression JUnit | `46dcfb48fde8b0ab9c45aa94a23ba16adcf87bb7f2c000d3ef0ec1a6162573ed` |
| Source distribution | `3d5ff0ff9afe3b047a847abc0b1f0b7a5a966c36921a23aafff930a7cd27a824` |
| Wheel built from source distribution | `c131bb2252df68deb24242b866f52e376b86953a0d1f15c15a01cd5d3a89d990` |

## Bind exact native direction model metadata

Direction-screen model admission binds the complete native field set,
exact scalar types, explicit false authority, canonical feature identities
and consistent original role and class support. The loader preserves typed
metadata rather than coercing it before recomputing its digest. The source
fixture verifies valid model round trips and rejected malformed metadata.

The prior source failed 2 of 2 selected regressions. Source passed
all 300 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 291 supported cases without failures, skips or errors.
All 25 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `fe52ec517b244255071ead9fd1b594702971b9dc857943f15ad9b01596cd8c70` |
| Locked base JUnit | `806783670fdf1a3ce31ac956cfbb15a66b9d75381beb9c880e8942fc06c5d1f2` |
| Installed base wheel JUnit | `78333ab1ab5c277bee66decba104981ccf40bfe4c6145b3318c12b15c0cde07f` |
| Prior-source regression JUnit | `9e9e95abc4ce7dfd25118b14ecc5598ccb14c734157055d15825af0c0de5a9dd` |
| Source distribution | `9d43e6cbada86a219c0786ec8ad1192a77a147b6091ea0c29de9a0db4272b899` |
| Wheel built from source distribution | `d7bdd5efe340e1e3e67fa8ad04fa9942a286fa40a6c426272c6355abc34c323a` |

## Exact static source inventory after factorized action model admission

Locked Python 3.11.18 compiled all 2,258 tracked Python files containing
1,118,902 lines on `b1fe758a050198d1655a5e5337c52b765c582aff`.
The application dependency inventory identified 636 modules and
2,556 direct local edges, no unresolved targets and no cycle.
The public interface inventory contains 5,076 named functions and
direct methods: 2,933 missing docstrings, 2,563 missing Args
sections and 3,749 missing annotated result sections. The maintained
test covers 192 interfaces in all 27 microstructure modules with scoped
public functions or methods; the overall inventory still identifies
substantial documentation debt outside this subsystem.

The latest factorized model candidate passed 300 source cases,
291 locked Python 3.11 base cases and 291 installed Python 3.14 base
cases without failures, skips or errors. The broader CPU checkpoint
has its own exact source revision and is not attributed to this newer
source. Repeat the complete CPU run on the next published checkpoint.

| Verification artifact | SHA-256 |
| --- | --- |
| Syntax inventory | `efe68ccc6075eeb204d24bf3777a6b5e0f57fe5e1c990e20cf7d9439f0b96f17` |
| Local import inventory | `0415baf888e4aec83abc1575840aa512ef9ff9774e3e31b67931536beb38861a` |
| Public API documentation inventory | `2bbd09cf15b14431fc986655101c6e61568cb52782f7384873611eef42de5ba3` |

## Bind native retained model fields without coercion

All five LightGBM artifact loaders compare the decoded JSON tree to the
reconstructed model recursively, preserving exact scalar types and signed zero,
ordered arrays, nested fields and dataclass identity. Valid canonical artifacts
round trip unchanged. Four synthetic fitted-family regressions distinguish the
prior permissive native-field conversion from the retained exact contract.

The prior source failed 4 of 4 selected regressions. Source passed
all 351 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 292 supported cases without failures, skips or errors.
All 20 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `066af385207c02e5e105bcf2f4d2f4988b21a3cf86b0a7c65bd415b5ff86811b` |
| Locked base JUnit | `fb93339ab41e00e183b52c067c505f609a8d801d6ee5d6b46e26bb1ccb374fc8` |
| Installed base wheel JUnit | `f7d1ee4c1c402ff65d25eb2af059e92ff3340e4ff3cde69bc6bc34140a5cbe49` |
| Prior-source regression JUnit | `3cbe421e9475892de6002726154cce03f4b84f46e97de386f437d8db26341f8c` |
| Source distribution | `3f62631b12ddaa196d85f1449f23e9ed41d23c3f01b321cf820d50cbf4094b2a` |
| Wheel built from source distribution | `5d850a2d8efe24a164f1e7d6c00730b39a0cd00d6890e18922085799760bf257` |

## Stream canonical model digests with bounded temporaries

The five model families share an incremental canonical JSON digest. The
complete canonical hash remains exact. For six synthetic 16 KiB text heads,
median runtime was 0.301 to 0.373 ms and traced peak allocation fell from
198,652 to 37,264 bytes. For six synthetic 2 MiB text heads, median runtime
fell from 40.342 to 29.636 ms and peak allocation fell from 25,473,284 to
4,249,648 bytes. These are local synthetic serialization measurements only.

The preceding implementation also passed the selected exact parity regression. Source passed
all 352 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 293 supported cases without failures, skips or errors.
All 11 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `bd980f040035c31320b056384f745b9d6d9651f929a8c9ae2981d26cca4376c1` |
| Locked base JUnit | `b09b03e3c1069d2b1ac8fa1f757f6e92960740e0ca17f468b68122d9f4cd5378` |
| Installed base wheel JUnit | `1bcf0991366d1959c1d1c9133314692832d3d0f77b7c9a25cae54125b39e37a8` |
| Prior-source regression JUnit | `7d5ff006e07635f101b00ff59932d015635bbdad036e001719318b4aca0c7d48` |
| Source distribution | `ebebc413c7821562a6c1782d02f8bef0afdd16a8fac9a22121ad1070f8ef3b69` |
| Wheel built from source distribution | `ce3a22d13f758c80fd2e9279f6b695bf3ba07523ef87848863b09519cded8930` |
| Exact result and local cost comparison | `3034c9e5ce6aaa391c92b17979b4934f6cf19d31dc0735bce030e08e7ce4e7b7` |

## Share the canonical adaptive target specification digest

Four LightGBM model families reuse one canonical adaptive target digest
for training and artifact validation. Remove repeated JSON settings and
sha256 construction without changing the bound target schema, mode or
parameter identity. The original canonical JSON reference and both source
implementations produce the same digest.

The preceding implementation also passed the selected exact parity regression. Source passed
all 353 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 294 supported cases without failures, skips or errors.
All 7 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2bd1ce245e6cff82034d08a23300073d1410697dc446b5a1960f28faa9fcb82a` |
| Locked base JUnit | `6e02258d565e07ed5b353365a3fe4c8590bb593d4dfe5ebf14a307eb4c239d96` |
| Installed base wheel JUnit | `105b7448d3935aaf9dee0346958ebf160c58172644895160029c7d3f1b16cbd1` |
| Prior-source regression JUnit | `6dd5938820a8a4ce04b037a4ed81fe5a9d178fe3bcfabc586e2dab1e4200c277` |
| Source distribution | `6f0f9b48e0b3455464408ece142f43af914340b7bca3248f234ed9ab57cf8dca` |
| Wheel built from source distribution | `6fcd38e6817567017b53e544e80e6fa7b99b2aaeb7350cbb7ba1ae8789f310c8` |

## Reconcile the three-action diagnostic fixture with member consensus

The full CPU run on `ec8f03f5f54fca191da95bf99d0485bfc860031c`
completed 16,085 cases across 1,031 paths and ten groups:
15,988 passed, 80 skipped, 17 failed and zero errors. Eight failures
are the original historical-input identities. Nine additional failures
all used the same synthetic three-action diagnostic fixture, which
declared unanimous directional consensus even where all three members
had identical long and short action-class probabilities.

Derive consensus from those exact member probabilities in the fixture.
All 157 selected source tests passed, including the nine diagnostics
and the separate three-action and shared-action model contracts, with
no failures, skips or errors. No application or package input changed;
no diagnostic assertion, frozen research design or gate was weakened.
A new complete CPU run is required on the subsequent published
checkpoint; do not describe the earlier full run as passing.

| Verification artifact | SHA-256 |
| --- | --- |
| Earlier full combined JUnit (17 failures) | `f068009ed66a4e456184f29036aa08eede44e9c024280b534690a4e4372da7dc` |
| Corrected focused source JUnit | `bfe8d14f91a124809d5a4816d82c7ce294cf329f87fed8039b96374accbc2fc1` |

## Document shared model backend and probability calibration interfaces

Document seven additional public backend and calibration interfaces using named input and output contracts; preserve the executable AST. The maintained contract now covers 199 interfaces in 29 modules.

The prior source failed 2 of 2 selected regressions. Source passed
all 47 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 47 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `9578627b31f6049206dc71ab5ebfed276db83216d936be089a997dff3cce69a4` |
| Locked base JUnit | `13b4e2d886c88e72a6f4f9a43d3b042e61f559253c36c4179cac4eacba83d4ad` |
| Installed base wheel JUnit | `ef8e68192f518f5eccde7647737a77fd94acfcc5be4053e6801cbf55c6ac18ea` |
| Prior-source regression JUnit | `61de8da7b960daa3ae73e1dcc91feb0616e7f7260f70c972b34518263c36f72f` |
| Source distribution | `ff6a094dabc5d5eaf23da4eb06570c1b5ff24070e6a2bdd98ced7df82486b620` |
| Wheel built from source distribution | `db359113c5d5ba4c4806ba0d94db5eba7bfec95c1ea9106cc59ac619acbd24ee` |

## Require exact probability calibration input evidence

Require actual finite unmasked real probability arrays in the unit interval before clipping, aligned binary labels, strictly positive finite weights and exact bounded native coefficient tuples. Preserve ordinary calibration shape, clipping and operation order.

The prior source failed 25 of 31 selected regressions. Source passed
all 138 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 76 supported cases without failures, skips or errors.
All 32 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ca62b33b8f603e575025dd4f99e46f852eb1751f1e0b7cf961d7da7cfb9be26f` |
| Locked base JUnit | `94f040306ca90760e167b254214065e1482be252d2fbb8e88b9c1b03aaa15456` |
| Installed base wheel JUnit | `02ff81e1b2cd0f21f5b966ec666f16772e45d0f4929bdce2455d21d9838ef068` |
| Prior-source regression JUnit | `63bc76d5802cc07b85078db20a72854d6b5bb9b15ed7b8239c4975a9f9864c17` |
| Source distribution | `a768c917d86cf287e37c894cf3b7c67fee2c3c98e9a7f25531e0541723c18257` |
| Wheel built from source distribution | `89f5642eea7addaae20d132077f0dbac7d624130b4f55d1be52c8ee15aaec43f` |

## Normalize calibration weights safely at finite extremes

Preserve ordinary weight normalization and fall back to scaling when the direct sum overflows or the direct mean loses relative support. Equal extreme finite positive weights retain the uniform result; unrepresentable relative support is rejected without mutating caller arrays.

The prior source failed 4 of 4 selected regressions. Source passed
all 143 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 81 supported cases without failures, skips or errors.
All 16 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `eab17a0f393adcdd022dfa3fa3446e0e281acdbcabc8cdf26864702ce4f68431` |
| Locked base JUnit | `fb7673db8d2b75c9294834202a9a827468a21b8a3f5fc9291ed306b4572155ef` |
| Installed base wheel JUnit | `2460332916feede1a3cfc220a08cb1683f3460e499ac81acdba58f79daaa7eea` |
| Prior-source regression JUnit | `b6bae34c8acaed8b8c72de2a355a2610f8475f5439c274fd50ad84ae71cb0d6f` |
| Source distribution | `6b71cf57f3973524a3fc0ac4f859bb24b0f08911da846ecfa584ac1fcd54c186` |
| Wheel built from source distribution | `0acd59a8139a658c687e3afae69f9938a1e525bca5ee218a2ccc44c3f830228b` |

## Share the deterministic unweighted Platt calibration solver

Replace the duplicated private microstructure model calibration functions with the shared implementations. The unweighted path avoids unit-weight allocation and preserves the original operation order. Across 28 synthetic populations the original and new outputs had the exact same digest afc910accdc388d81d1343d006c7546d152c3c2099b4487a074c605dee1735ab. At 10,000 elements, traced peak allocation fell from 962,607 to 882,549 bytes and median runtime from 9.440 to 8.925 ms; at 64 elements allocation fell from 8,730 to 8,061 bytes and median from 2.684 to 1.421 ms. Separate-process timings are directional, not an interleaved benchmark.

The prior source failed 1 of 2 selected regressions. Source passed
all 391 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 329 supported cases without failures, skips or errors.
All 12 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `11da6ef7b6d8ed25e773af63fe48860ba3eedd96e9ce453f15796507a8c65ed7` |
| Locked base JUnit | `e3a6e759017e33e4770f54257360cc673eac4961838806426087b1c7fe4371f5` |
| Installed base wheel JUnit | `70cffd8fafcc52448337751e22be232b95922e4af4298ea3953b8c0f2b57f994` |
| Prior-source regression JUnit | `8f82ba26531f260220060aca3b06b99972fddb80e5f130ebc61161eeddc23610` |
| Source distribution | `049f6051fbc0d61c56efdea2af8729db8c6a2d605ffc74c3074ae54fbc3c4503` |
| Wheel built from source distribution | `6078b28f4268d40f7988a9e3cb3fbb5360fd1ce863e9e621210975c002295291` |
| Exact result and local cost comparison | `f3927bda09273e1b601354497c6b31f920c2ab271253a8a1f325709f18b001b6` |

## Bind exact model backend request and device identity

Require a normalized actual backend request, integral seed and representable signed 32-bit derived seeds, and exact agreement between the requested backend and supplied backend evidence. Validate actual supported backend kind and device identity before parameter construction. OpenCL IDs must be exact nonnegative signed 32-bit integers before enumeration or explicit override. GPU discovery is mocked; native CPU tests are included.

The prior source failed 13 of 15 selected regressions. Source passed
all 408 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 344 supported cases without failures, skips or errors.
All 14 changed executable application lines had coverage, and all
636 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `02bc536dd797b8f81714b7bd230108dccadd9e457c627e7269d8a885e80e9696` |
| Locked base JUnit | `484f2ebc5a89b935c8c62a35f60b4ce3ed7994a215231b0432059597dfe46b74` |
| Installed base wheel JUnit | `34b27a4fd282f9207b037beef2376fedc45cf0b437d0ec801b0da1c2e80ffe7a` |
| Prior-source regression JUnit | `e4885e38173fc39c73b837a20b6ba2a8d818a957708ba22ca9bfb8e91e12d06f` |
| Source distribution | `79d1695a81d76d1b7cf20e3c6c2917873c9afc8837809283e8fc9f93549709b2` |
| Wheel built from source distribution | `4443c3db1c881cb71353933d0d682f131ea0b7cd191b70f0be908cd7075a7a9c` |

## Document the fixed action hurdle analysis interfaces

Document six additional public analysis interfaces using named Args, Returns and applicable Raises sections; preserve the executable AST. The maintained contract covers 205 interfaces in 30 modules.

The prior source failed 1 of 1 selected regressions. Source passed
all 33 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 30 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
636 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `9683c81da8b2c8ec7f2f125c2eca4ea12c58dd1711c8fb36934e288e10d0d21e` |
| Locked base JUnit | `d161d98d9ce53cf2c5c2238a826c86be73092d63b77d860606272c69099e8cff` |
| Installed base wheel JUnit | `6f1d0854e84ae108d86965a49e7221086d49b28815ac9e9a97360c7fb7b7cf72` |
| Prior-source regression JUnit | `1e9e6235522d06a0d2218f72cd4f9c9c44e42aa568258c0c6b8a45e066b60ffd` |
| Source distribution | `9c8b71ade3762b0cf78e8654e142efef374059320348b9f6a58bbb91cc73a697` |
| Wheel built from source distribution | `1f4e8e17402f8a98f375c7213c1030f450a759b31ef3b7f88f9d22a6a293a76f` |

## Document the action hurdle temporal model interfaces

Document 26 additional public temporal action model interfaces using named Args, Returns and applicable Raises sections; preserve the executable AST. The maintained contract covers 231 interfaces in 31 modules.

The prior source failed 1 of 1 selected regressions. Source passed
all 42 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 31 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
636 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `5c6ffdd0115399f2dee93e518b4f4585522e3f6aa7447333dfc9854cd616c02b` |
| Locked base JUnit | `b0e62e79d1dcc60f57a3263a210f66490f4a8df7ac04d69d47522a821e9a6f0b` |
| Installed base wheel JUnit | `baad1d7b7ac0fadf1ed93db76edf3ed5e62be10434d55ffe8fc313eb3b39016d` |
| Prior-source regression JUnit | `76746a1fc00406420cbb4fe538c6c7926a82df00dd08b7a619810f6a9df749dc` |
| Source distribution | `7da5cb2f8ecc45cf49349e446d8a3b87c3f67eeb903884987cb7b4f0b025d377` |
| Wheel built from source distribution | `42e3d31719fd4284924c113d1edef4f632053234b3fbbaec05cb65fe0f4b5165` |

## Bind temporal action hurdle calibration evidence

Require exact native bounded calibration scalars and nonworsening finite log loss, actual aligned original logits and binary labels, and actual binary severity masks with positive finite outcome support. Calibrated probabilities, magnitudes and scores must remain finite. Preserve ordinary input dtype, frozen formulas, and operation order. Source qualification includes synthetic CPU temporal model tests.

The prior source failed 2 of 2 selected regressions. Source passed
all 85 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 69 supported cases without failures, skips or errors.
All 48 changed executable application lines had coverage, and all
636 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e37c8eb8e1775691101db14b62a9d4e8ae0007d34988c1f8a6cf8334793ce4e4` |
| Locked base JUnit | `eac1960e0df7f42312780553650ee00f808e1ea2c5ff0d91ab8fe8345889a078` |
| Installed base wheel JUnit | `24039b2adc35a4e4471f969872263b8a7e293af09c568188c3b6996c865fe44f` |
| Prior-source regression JUnit | `d101d17e41437e539025d17241b3c8cb9daa0a5fdb08eb715eaacc2ab76e3513` |
| Source distribution | `39dcd1e8c4352baef24cb07be736f8458d4962d48982d97bd89d0fa317940476` |
| Wheel built from source distribution | `41c169af23d1954f0c67fb0d402101e3a525343a5a95d182f5167abbf13a61a2` |

## Validate fixed temporal replay events before booking

Snapshot ordered typed hypothetical event records and verify native integer identity, ownership, source target, finite cost and per-symbol overlap before booking the simulated timeline. Derive the booked time from the qualified source outcome. Empty base scenarios retain the frozen cost identity. Ordinary base and stress outcomes retain their prior algorithm.

The prior source failed 12 of 13 selected regressions. Source passed
all 47 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 31 supported cases without failures, skips or errors.
All 21 changed executable application lines had coverage, and all
636 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `5dceb8d2dd557ba9f0d1e2b19c34ee1505ab27c27a0d17bd89ae3b9ee3c23512` |
| Locked base JUnit | `a7c2815baa2ab23b789ec12121e450baf3895dc573184b2bb0af16e419670102` |
| Installed base wheel JUnit | `95517e999ecf4778729c04e3e1b03a120d512000e06e6f73efc5f76f48bf1bc7` |
| Prior-source regression JUnit | `e837cce91f5647a573767ddf270957891b9304b46c56807063f1d2a2e383a30d` |
| Source distribution | `ffd7b5c571aa2176b352d6f7a13193312c8114616a5ef7a3fc45f908e07ffc30` |
| Wheel built from source distribution | `abc7536aaf06acdaf607c543e23aed15aed92133e2ff739361778d2e0a690bcf` |

## Exact static source inventory after temporal replay admission

Locked Python 3.11.18 compiled all 2,258 tracked Python files containing
1,119,988 lines on `392f90ffb87be81861ecfb465cdc501e131691c5`.
The application dependency inventory identified 636 modules and
2,558 direct local edges, no unresolved targets and no cycle.
The public interface inventory contains 5,076 named functions and
direct methods: 2,899 missing docstrings, 2,532 missing Args
sections and 3,710 missing annotated result sections. The maintained
test covers 231 interfaces across 31 causal model and dependency modules with scoped
public functions or methods; the overall inventory still identifies
substantial documentation debt outside this subsystem.

The exact same revision completed 16,155 local CPU cases: 16,067 passed,
80 skipped, eight original-input failures and zero errors. Its hosted
static and native Windows jobs passed. The eight historical cases remain
blocked by original data absence; no missing input was substituted.
Repeat the complete CPU run on the next published checkpoint.

| Verification artifact | SHA-256 |
| --- | --- |
| Syntax inventory | `3fd78e1df1756ec12497935e4a348639d745648204a944f52dc256a7f5c0ecbb` |
| Local import inventory | `403787408fd9fc40614dfeee1b214aea8e0cd85856415892504424baa6624b4d` |
| Public API documentation inventory | `16b33de0512b8cd37225027579d9e19aa17c39cf2fb78c454de76a0b12caaaab` |

## Document the minute logistic mixture model interfaces

Document thirty additional temporal mixture public interfaces with named inputs, axis order, units, outputs and applicable errors. The maintained contract now covers 261 interfaces in 32 modules. The application executable AST is unchanged; source tests exercise the existing synthetic CPU probability and loss routines.

The prior source failed 1 of 1 selected regressions. Source passed
all 38 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 32 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
636 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `0d8f91f2309d3a620af551d1077ed86a9085d7823d8ac25e4bb5ce65c0fe1175` |
| Locked base JUnit | `a0135f52b3451ec63c8dcba37a83f244a6424e4845e666cd54b7a50b75d1dbec` |
| Installed base wheel JUnit | `9bc9ea6121b633aec90c9ca6f211e05aef24f9792f7b690a70302e2cc676c879` |
| Prior-source regression JUnit | `e9db860178e827615ae0409aeffcdc6b0e7fd2ca7eca8c27a7edf04bd03907e9` |
| Source distribution | `b1caf2108e7cbbe316b15b6d6e30eb1992d19f941c4612e65f0166f1a99e32b5` |
| Wheel built from source distribution | `78794b8d6ff1c95a52f3d567d4a51f2faebe4a6cd2cb68f060ec204d972c17d3` |

## Qualify temporal scalers at the training and prediction boundaries

Require actual real unmasked temporal arrays, exact dimensions, finite positive fitted scaling vectors, actual aligned nonempty boolean training masks, and finite representable float32 outputs. Preserve ordinary arithmetic and clipping, and keep training fit restricted to training rows. The bounded finite scan of a synthetic 32768-by-3-by-71 float32 feature grid reduced traced peak temporary allocation from 6,988,754 to 67,234 bytes; interleaved median runtime increased from 1.553 to 1.806 ms. This isolates the scan, not end-to-end training.

The prior source failed 3 of 4 selected regressions. Source passed
all 59 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 32 supported cases without failures, skips or errors.
All 84 changed executable application lines had coverage, and all
636 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b122019a079bc97697694b8f00689dbd71341f8dae396dc4d94e7d23a7f1ff2d` |
| Locked base JUnit | `9c77c5962758a41e0d79c6a030bffd41660a8728849772b4ca0d753e420ba524` |
| Installed base wheel JUnit | `03add69035627cf01c5887380a771d612644fe7fa80634d3bdae54e920d30c48` |
| Prior-source regression JUnit | `d5a9d0d1b17e6df9f07fbf9e6245f8a30cdd35a92d48992912335805d9aa6cc9` |
| Source distribution | `4f4f3eaee73b3dc2021ca0a2ead76e4e8d033e764f43c962e8db46704ccb937f` |
| Wheel built from source distribution | `b1e7d520db5103132e6651e8a1ee5341f8a0ac99839380b2f490eaef8646596c` |
| Bounded scan cost comparison | `6a9f56c5747505544552502c9af72e6c3ae06e19808d94b50b07692541f26bb1` |

## Document the minute mixture research analysis interfaces

Document six additional temporal mixture analysis interfaces with named inputs, source identities, outputs and applicable errors; the executable AST is unchanged. The maintained contract now covers 267 interfaces in 33 modules.

The prior source failed 1 of 1 selected regressions. Source passed
all 43 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 33 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
636 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c0a64f40b5c043a91caaad09eeb9afea60a17946a92346c2cf69f958fe4f34bd` |
| Locked base JUnit | `8cc719ffd8c7cb72ba519c195dad9cb286810f64afc1b0759a798f8c098f4eca` |
| Installed base wheel JUnit | `d499a27d7b177e95356591a8343054e7fe5c93561b0f06dd42dd4ab0001ad248` |
| Prior-source regression JUnit | `dfc06ea8f16d1973812e4ebde82b3b727cddd05a521a28edcad84f629a488919` |
| Source distribution | `1e4660257fa92129f214d1a6bd4dffd0afc0bccb8856d8dd758d2c279744bf2d` |
| Wheel built from source distribution | `81651b5b1533da8a58cde033ec2b37f48d724f4c4ea039b0bb5f75ff0c4abfbf` |

## Share exact fixed temporal replay source admission

Extract one typed source admission boundary shared by the fixed action hurdle and minute mixture replays. Preserve each family horizon mapping and research calculation; validate candidates, scenarios, exact ordered event identities and finite source outcomes before timeline booking. Both families check exact booking-grid alignment. All twelve synthetic base and stress result records matched byte for byte with digest efa28e046be2d822a53e1f10c142095bfb3183b4dfdccc752a32b65d9b7add63.

The prior source failed 2 of 3 selected regressions. Source passed
all 62 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 33 supported cases without failures, skips or errors.
All 66 changed executable application lines had coverage, and all
637 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `0beb2f3df16becd4461241fc31d9f536edbdf04772f0b29ab0557e048edebcd9` |
| Locked base JUnit | `5336455d3a4c80a560e8eca3d65810740c1eedf48904b6c5d44515778804a510` |
| Installed base wheel JUnit | `8e673e9bc43603e2abe89bc1f38cca7bcb109f32386ec7a9b049eac67760c007` |
| Prior-source regression JUnit | `27bc7e6509d401e9522e19029a44c9ea1450ac2f6bce43d3727c879d9256dbf9` |
| Source distribution | `b507abbbd92423d851942e31e682f512df8abcb0e4702cd1b9f94c478ef48be2` |
| Wheel built from source distribution | `35fa72f106aff23a46ad2153becebf22876f91115d268263de5729adeaa02a4e` |
| Exact synthetic replay result parity | `efa28e046be2d822a53e1f10c142095bfb3183b4dfdccc752a32b65d9b7add63` |

## Document the barrier competing risk model and analysis interfaces

Document 21 additional model and analysis interfaces with named arguments, tensor axes, source units, return values and applicable errors. Both modules preserve the executable AST. The maintained contract now covers 288 interfaces in 35 modules.

The prior source failed 2 of 2 selected regressions. Source passed
all 39 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 35 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
637 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c163c040034c698cbcddd97d53046d3ad2ac00e28069a22690105f966757f271` |
| Locked base JUnit | `3e726d1f61955795b5ba2dcf9266e742e5d5014dfdebe12d60a42353e9357943` |
| Installed base wheel JUnit | `ecf95423fa67ba964c213020bd28f144a29135a1ddc4ddd0efb0f1fea9822843` |
| Prior-source regression JUnit | `f5300033a9ae7ab26d14eaecd269815eb3ca4a57c06b67f073c6405736771090` |
| Source distribution | `aa331175cd6b5dcd9878d9acfbf5d0180c7bdde68d2a7a18158e74f90d26211c` |
| Wheel built from source distribution | `89712957e5e4194772b5585e9e5b9a30e92e9bf8d00bab93fdb2158021ab4474` |

## Share the training-only temporal feature scaler

The minute mixture and barrier temporal model reuse one exact training-only feature fit formula. Apply the actual aligned nonempty training-mask contract to the barrier family, preserve the frozen quartile arithmetic and reject unrepresentable fitted scaling ranges. The source tests compare the prior ordinary formula exactly.

The prior source failed 1 of 3 selected regressions. Source passed
all 68 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 35 supported cases without failures, skips or errors.
All 10 changed executable application lines had coverage, and all
637 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `3bc7cc90158eeb7dbf8aac198cd09e6f0b6391679cebfcaf0a09370a321a525c` |
| Locked base JUnit | `eb711c628dda9677fce24ace08bb392e2f58a9e24cf9e79ec0f3b3b82c3d36be` |
| Installed base wheel JUnit | `94d67e475ff2b7c5327b0277d9abe010d16be3d6119e498c590c93ad5b49920d` |
| Prior-source regression JUnit | `b45b3b92cde141db55c111a73e1e31139a9cd1a41270293c409b444f33601f54` |
| Source distribution | `8ec2616b0b46f246f46a6828e6909c26225bf906edd90548c8bd286ff71a345f` |
| Wheel built from source distribution | `4a7346b1e0c9c2d4c80dbc770b7d78fa7f2d838a3fc431fbbb87da67b1a76455` |

## Bind exact barrier event and risk-unit target evidence

Require actual aligned unmasked integer event codes and minute clocks, validate the original values before conversion, and avoid the unnecessary full int64 clock copy. Require finite positive stop distances and aligned real payoff arrays; derived risk targets must remain finite in float32. Preserve the exact ordinary class and risk-unit outputs.

The prior source failed 2 of 2 selected regressions. Source passed
all 44 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 35 supported cases without failures, skips or errors.
All 16 changed executable application lines had coverage, and all
637 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `3d28f30012dd839220cc54e8a4b41b54d1b8d535c75091ed6a3c9eae29b816fe` |
| Locked base JUnit | `75dcfff20a204a69bfec49c2008e26b8583f853cd898d5fe3a0133bbe9c3e242` |
| Installed base wheel JUnit | `2e917a49b2a58fee15cf0c2f674624546aee03ef61ba518c1ce9c963dc77fb41` |
| Prior-source regression JUnit | `18ad9eca3e6596371bbb758c260cdfd4d33fc3b3348131aafbf310a5bc40c03f` |
| Source distribution | `2f4cb358f6d8e72084df036d088c3148ccca3f697d3f1c1eb93cb7245ff30e7e` |
| Wheel built from source distribution | `c512f4a3d95dc8db4c70797c39f1eba5b044518c72ceccd7cc4d6e0cb4903735` |

## Qualify bounded multiclass event temperature calibration

Require actual aligned finite real logits and exact integer labels with the complete frozen class axis. Bind native bounded temperature and nonworsening finite log-loss evidence and qualify the optimizer result. Center before scaling only if the scaled row maximum overflows, retaining the ordinary dtype and operation order. All sixteen ordinary synthetic calibration populations shared digest 9598f071694ce0a5756fcd84fd367cb68917a5b9f5cdd22faeca7971e9f3c806.

The prior source failed 3 of 3 selected regressions. Source passed
all 47 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 35 supported cases without failures, skips or errors.
All 23 changed executable application lines had coverage, and all
637 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `cf657dce2efeb1f1d35b948813ecae9d88fa9b23ff2b94f52c191eaa7caff855` |
| Locked base JUnit | `8c7dad6f5b3312ce53bce806021ff1d4ad04b6e10bae8e390172ab4414020700` |
| Installed base wheel JUnit | `712975e455c6c286fa02d2f2f563f51d33fae9c3ca9acced2404e1705e5423ad` |
| Prior-source regression JUnit | `84fb4814545c6669c01add52588b1232775b6f90ad3dad713ac5686935791689` |
| Source distribution | `e9d9f68c2e48168ce504545c81323e508d468e52149693fdf5a59de5c410fe95` |
| Wheel built from source distribution | `dbdbca50130fa8457f278fbd52068de82e4ee1cef512d771fcd24bfabd9c9552` |
| Exact ordinary synthetic calibration parity | `9598f071694ce0a5756fcd84fd367cb68917a5b9f5cdd22faeca7971e9f3c806` |

## Bind fixed barrier replay to the retained source outcome

Revalidate the ordered event mapping against the exact source clock, role, candidate, event code, side, holding time, stop, take and base/stress payoff before calculating daily hypothetical returns. Include a validated exit after the last viability date rather than dropping it or failing. Three ordinary synthetic replay populations matched the prior output exactly with digest 9c5c91c08c8c13cc05b951d9b0f6662262ad731b36ef074ebf3f672154b75cc0.

The prior source failed 3 of 3 selected regressions. Source passed
all 50 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 35 supported cases without failures, skips or errors.
All 62 changed executable application lines had coverage, and all
637 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `1afd5a8d0c08b2c7ddad1b04d5ec20d29106b62bb81dc767d309cc96a49f4a7c` |
| Locked base JUnit | `8bfbf0915d6711d1c8a165ec49babf4db666cb723bb01a0dd1caef6f1c31ca44` |
| Installed base wheel JUnit | `f39020970671eaacb68ce2c54bc684ae4bdee51fde2cbeae656ae3823030f38f` |
| Prior-source regression JUnit | `204894d4a5bfda059a8bc98f78faa21dbe864ca64b897cbf6d750d4b4fac1702` |
| Source distribution | `33e16992154ba156fc1d916047e06f298a370b22d863e909d4db2ed88881e07b` |
| Wheel built from source distribution | `7d541a3f32c6d491f64a96c70009ed21fd64c7e5cd48cda8bfe0bb8c18f1c865` |
| Exact ordinary synthetic barrier replay parity | `9c5c91c08c8c13cc05b951d9b0f6662262ad731b36ef074ebf3f672154b75cc0` |

## Exact static source inventory after barrier replay admission

Locked Python 3.11.18 compiled all 2,259 tracked Python files containing
1,121,575 lines on `b98b5dd24826096c1c080dd0f701ad8efab066ab`.
The application dependency inventory identified 637 modules and
2,561 direct local edges, no unresolved targets and no cycle.
The public interface inventory contains 5,076 named functions and
direct methods: 2,843 missing docstrings, 2,487 missing Args
sections and 3,653 missing annotated result sections. The maintained
test covers 288 interfaces across 35 causal model and dependency modules with scoped
public functions or methods; the overall inventory still identifies
substantial documentation debt outside this subsystem.

The exact same revision completed 16,177 local CPU cases: 16,089 passed,
80 skipped, eight original-input failures and zero errors. Its hosted
static and native Windows jobs passed. The eight historical cases remain
blocked by original data absence; no missing input was substituted.
Repeat the complete CPU run on the next published checkpoint.

| Verification artifact | SHA-256 |
| --- | --- |
| Syntax inventory | `8f91358126fc80d5b86dd44b9d7c101b752a0c72c8853e4f10a2f31e7b86be94` |
| Local import inventory | `2e621406006be331e72f9975308d0d244d3a1b19d644d51de34649a65eb54d80` |
| Public API documentation inventory | `57372cb629dc7540f6c3622654d6cb14fcd2782dc12afd0eddf9681120c41c59` |

## Share exact canonical JSON for temporal model source evidence

Five temporal model and payoff data modules reuse one compact, sorted, finite canonical ASCII JSON digest. The shared text and digest preserve native reference bytes, Unicode escaping, exact counts, signed zero and nested order. The maintained documentation contract now covers 292 interfaces in 36 modules.

The prior source failed 13 of 13 selected regressions. Source passed
all 99 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 73 supported cases without failures, skips or errors.
All 10 changed executable application lines had coverage, and all
637 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `7a4157539817029c928f8cc0d95c0f17bf99ba2d3d1ac956ec29bc64944cab76` |
| Locked base JUnit | `526e8c7e2557ec701713ecb5d0c9cedf8ca38e34d296837409eff3a95263298c` |
| Installed base wheel JUnit | `43c2ad3325d219addcbece096c862d1eaf3afbdc32eacb8e1497068983cc0056` |
| Prior-source regression JUnit | `8d77395a15676ae1576e2c296f59ded9806b2ab59bb9baa46fa5da523140bcb1` |
| Source distribution | `c9a75d458a70ce6a6c08550d35caa8bc05b4dd0b02998b5f495f60535e9fb3c3` |
| Wheel built from source distribution | `f8bf558a1433421abb50c92388bc35504e28f6c2077a8a2abfe76e094579e4c6` |

## Stream retained numerical array identities in bounded chunks

The barrier, stop-time and minute temporal families share bounded C-order numerical array hashing while retaining their distinct original label separators, dtype, shape and bit patterns. On one synthetic 32768-by-3-by-71 transposed float32 grid, the exact digest was 7ebc54446411c8ddc9427f6ae63761f92bea5057036b307f389b6ece3907b5f1. Traced peak temporary allocation fell from 55,836,971 to 8,390,154 bytes and interleaved median runtime from 40.639 to 21.102 ms. The new array contract adds one public named interface, for 293 across 37 modules.

The prior source failed 9 of 9 selected regressions. Source passed
all 66 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 52 supported cases without failures, skips or errors.
All 31 changed executable application lines had coverage, and all
638 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `dd64d62ef8e30e8531b722ebbb49f457dc6e17709fafd68028df02be231a3150` |
| Locked base JUnit | `cabfc6c2e6fad8d08cf7538b9cb9c18ec23ea03835da82c7e908889f0855a3c5` |
| Installed base wheel JUnit | `7fe3f1e96542892e5e847a08f89891d86e5f5e66b04da1a0d2b2443d233590bf` |
| Prior-source regression JUnit | `17ddd26a2cb2af7aefb1f33f4f2c47a88bc42f3a9a81b0af857948ffd40f135b` |
| Source distribution | `8bab0d1714fd31f792cc847d676e603173d7f9a306f1527e1bbc7799cdfa8d7e` |
| Wheel built from source distribution | `40e740099308137638bd6469845eb23b39be05d26c5f422e36085278d9988c8c` |
| Exact digest and local cost comparison | `d998098eea4fbe731565ab84e1bc99a07f3ba68a0080cc4d866a9b5752fa8065` |

## Share canonical JSON across operator and paper evidence modules

Eight runtime control, paper execution and Polymarket evidence modules reuse the common canonical JSON text and digest rather than retaining duplicate encoders. Preserve exact canonical text and digest semantics across the synthetic operator and ledger tests. The first partial scratch overlay lacked the full manifest source set; qualify the complete exact package source overlay before preparing release evidence. All operations in these tests are local synthetic fixtures, not account or venue execution.

The prior source failed 8 of 8 selected regressions. Source passed
all 460 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 460 supported cases without failures, skips or errors.
All 15 changed executable application lines had coverage, and all
638 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `82b1120d5587feaa0c9cd6822b105773d36a6de0e4c859565db7bb544f95d0e2` |
| Locked base JUnit | `a243ebcda432204e9d31b8a075cf1ff6129d493f15b164891b9abb6525d176c9` |
| Installed base wheel JUnit | `3b3a2a6393b14937e56b7fdcfbc831fc18d24ce444d236bb8a982f4f565a5666` |
| Prior-source regression JUnit | `2930a819bc048fe580381510df4525cc0e361f5be0d429122ddda2f07b8dac34` |
| Source distribution | `3396650f393b17eff2cc099e0d8f076b75771d77100ae6cea8cc5e8e06dc7a35` |
| Wheel built from source distribution | `5d01b70aef72f1b9ef48ff6051c5dbeee5ed46a5ecfac95316379a16891d8877` |
| Initial incomplete scratch overlay JUnit | `e2c10045a586c1a059d237f62bc20f23828bf58f3769998a00d40ef6700b4fd5` |

## Document the payoff and funding source data interfaces

Document 25 additional payoff, derivatives and funding data interfaces with named inputs, clock units, coverage, outputs and applicable errors, preserving all executable ASTs. The maintained contract covers 318 named interfaces in 41 modules.

The prior source failed 4 of 4 selected regressions. Source passed
all 107 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 107 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
638 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `57bbd8ae1be54b021a82c2e264152572c9fd4a0d51a48fa7a7c97cee6aee47a9` |
| Locked base JUnit | `f4cc29b9befd89c71689039782e24348446a4b6b22d9c4fc9a53f7bce24d05b9` |
| Installed base wheel JUnit | `f9ac71364fed4c37095207949057a2a97175f793a245e125cc9aea533a7857c8` |
| Prior-source regression JUnit | `9bee5ca452d148daf49b94e62be08c61678417ca29da52d175f699128b040609` |
| Source distribution | `5c62d94362bd8363fe4ea97c25120681e6265b52bd5b7e694434848974e7b06e` |
| Wheel built from source distribution | `b192d8026cbcce8ab9cab7a13bc31522b691d3934ab1bf085f412a3c5d137f0b` |

## Share exact representable path payoff specifications

The barrier and stop-time specification validators share exact native numeric admission, positive signed-int16 horizon storage, finite widths and cost bounds, and positive representable float32 stop widths. The barrier additionally qualifies its finite take/stop ratio and representable take width. Ordinary specification data and frozen economic settings are unchanged.

The prior source failed 3 of 3 selected regressions. Source passed
all 125 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 106 supported cases without failures, skips or errors.
All 28 changed executable application lines had coverage, and all
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f2ce636cc840806685e5dd9d49465cae8d5ac4fbb58a319ba763160c9e31460b` |
| Locked base JUnit | `78b234eb754c8ce1b78adfdc3f08fd447db7e9bd257488ceb587ca9af9108196` |
| Installed base wheel JUnit | `a909bb2d354f84e370b2dd7bf4cde65b2cb30484c07e545813f20461e5cf71eb` |
| Prior-source regression JUnit | `2dddd4cbdde80eceb115b7410442f18ff0b4f7f6479111e428c139f0487049f8` |
| Source distribution | `88b4bb8ea196c32f404ab88967e659fb2a2f3a6755f859bee9d163513da4833d` |
| Wheel built from source distribution | `25167ba8d5eff262675f379d95eb48f698bf58f909398882ea505323677cebf0` |

## Share exact path payoff clocks and volatility admission

Both payoff builders share actual ordered nonnegative integer decision-clock admission, exact lowercase source digest and finite nonnegative aligned real volatility evidence. Reuse the original stop-width arithmetic and preserve canonical int64 clocks; the barrier also requires actual aligned boolean predecessor role masks. Four synthetic legacy and supplied-funding result populations matched exact array bytes and metadata digest 43f0638454cc549c1115cc4a8ce2cdacd74f9bb84141bf3e3f4de7123e060410.

The prior source failed 2 of 2 selected regressions. Source passed
all 108 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 108 supported cases without failures, skips or errors.
All 35 changed executable application lines had coverage, and all
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e90ae9bdbb98e0f31f90b78d357c79d2daaec27ea3a7dbe8c89a9b6a7d1fff04` |
| Locked base JUnit | `15b14086083391f12635be13d679e38911bd1402a0407d3fdfc5f8499a4f4220` |
| Installed base wheel JUnit | `d2e214fee07df7a3cfa30645979592194e1debfde7cadb44ee6396c93038c9ee` |
| Prior-source regression JUnit | `38cc0c58359aa40160c5852ad485fb591ea265a009f43077cb2a53524b63e04f` |
| Source distribution | `a91ade18acb9fc84bec8a3ff022ad588a9b58e2ec967ccadca9c92e900c43c34` |
| Wheel built from source distribution | `8498bd8218486ac6704c93c44d5b4c4bb649b1a01167d0ed09ecef0d5202e973` |
| Exact ordinary synthetic payoff parity | `43f0638454cc549c1115cc4a8ce2cdacd74f9bb84141bf3e3f4de7123e060410` |

## Bind the minute temporal source grid and exact role evidence

Share exact millisecond clock admission between the payoff and minute temporal families. Require nonempty symbol-major source rows, actual aligned integer clocks and symbols, unique feature names, actual finite features and targets, exact nonoverlapping boolean roles and a native source certificate digest. Preserve the time-major feature view and ordinary stream identities; the synthetic prior and candidate digest record matched 463ea806dcaf6d1f880643bd3a1ead73689b455786f7878058e9bad41b7fdc79.

The prior source failed 2 of 3 selected regressions. Source passed
all 127 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 110 supported cases without failures, skips or errors.
All 34 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `84d078c2267d6129ad1840727cf91157529de80f516bc671543b17d77418e6a2` |
| Locked base JUnit | `dc2d33abb3879dce2191d0df3537522d7c42d5a9c17d879adf575e2f2b0edd5d` |
| Installed base wheel JUnit | `f9d3e84f93a953b793aed04983d2b1a072815f0b5bdc28856780ef82957379ac` |
| Prior-source regression JUnit | `f2bc9aeb5804bdb9bdbac279c79a95649a80a41fbb1b09d1e60c9b198fe640c9` |
| Source distribution | `36d00e48ecddd8fad4f87e372bfe824a4e6f3271897b7d3f36fa35cf49ac2c6f` |
| Wheel built from source distribution | `dc02b383425ddb1d7e48850628c45b6e829cb0142186ff6448d5f028b701956d` |
| Exact ordinary synthetic source identity parity | `463ea806dcaf6d1f880643bd3a1ead73689b455786f7878058e9bad41b7fdc79` |

## Bind barrier predecessors to the exact temporal source grid

The minute and barrier consumers share exact symbol-major clock and symbol-block admission. Bind the barrier predecessor grid and source certificate evidence to the temporal grid before deriving outcomes. Synthetic predecessor fixtures now supply the same exact source clock and evidence as the actual typed contract. Four ordinary legacy and supplied-funding result populations again matched digest 43f0638454cc549c1115cc4a8ce2cdacd74f9bb84141bf3e3f4de7123e060410.

The prior source failed 1 of 1 selected regressions. Source passed
all 122 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 105 supported cases without failures, skips or errors.
All 26 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `73ddc5b2982a829e8fd0b97d3f7933e97a5261e663541e704298dafb4a50e1a6` |
| Locked base JUnit | `073aa3287c9aff814138c8741253a8c70ddf2a3818374dd7d55246083d42e8d7` |
| Installed base wheel JUnit | `fcd654d286d96f4c435b93f0d34c1567ba8ad4782be01fbceef8dcb166fdee7d` |
| Prior-source regression JUnit | `bd9ae1edbc62fd3b4ef5da9f0207e4f16a20f5527e62683413a50beb3aab2f6e` |
| Source distribution | `9058dc4a1564d5dfa61682a6aaea491ae90fbd0b3e69a9696fc856ad0ed9a7e5` |
| Wheel built from source distribution | `f315fc1dcce744177fa8d2623e5964d6e8c64e3ff1844d60fc035c11b396bea3` |
| Exact ordinary synthetic predecessor parity | `43f0638454cc549c1115cc4a8ce2cdacd74f9bb84141bf3e3f4de7123e060410` |

## Preserve outward funding cash bounds at native numeric extremes

Require actual unmasked real bounds and a native boolean direction. Compare original floating values without narrowing, and compare exceptional wide integer bounds exactly before selecting the next outward float32 value. Reject unrepresentable outward bounds and preserve the original arrays. Ten ordinary synthetic numeric populations retain exact lower and upper byte outputs with digest d04f4692c58f5c3acd11937ed3db393d9167d96a0cfb4ec55ed973b3ae36bb54.

The prior source failed 2 of 2 selected regressions. Source passed
all 113 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 113 supported cases without failures, skips or errors.
All 16 changed executable application lines had coverage, and all
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `cf531c82812cf9884bbf3d9eec0471653bd1980407b6d99ea9fd61bd7d713649` |
| Locked base JUnit | `a2115afb36497dea7c6d8654631daf10a382a15a282dab0d27443aa9e386b91d` |
| Installed base wheel JUnit | `31ed9de10d0f3f8f2b74314a7b23432ee9386d57fe1215c9346eaebcdac9f03f` |
| Prior-source regression JUnit | `d0a0f2e3a2f7030ad9328df7a0b1368da2a58577548e342f83095db163c8637a` |
| Source distribution | `958c75c2850279222019f91772ee6dd8da6fa9cb0cb4641d41c328e485ddfaf2` |
| Wheel built from source distribution | `ea2ec49f11f5c0c78a5d313699d1201038a8e4aead8d77043b73991115bc3bb2` |
| Exact ordinary synthetic bound parity | `d04f4692c58f5c3acd11937ed3db393d9167d96a0cfb4ec55ed973b3ae36bb54` |

## Exact static source inventory after canonical source admission

Locked Python 3.11.18 compiled all 2,262 tracked Python files containing
1,122,463 lines on `b6fbcebc22085cdb227302bda1a38d826bfa4c62`.
The application dependency inventory identifies 639 modules and
2,579 direct local edges, no unresolved targets and no cycle.
The public interface inventory contains 5,079 named functions and
direct methods: 2,828 missing docstrings, 2,476 missing Args
sections and 3,631 missing annotated result sections. The maintained
test covers 318 interfaces across 41 scoped modules; the overall
inventory still records substantial documentation debt.

The same revision completed 16,223 local CPU cases, with 16,133
passing, 80 skipped, the eight original-input failures, two new
architecture guard failures and zero errors. Correct only the
explicit reviewed helper edges and verify the unchanged isolation
requirements before continuing. No missing historical input was
substituted.

| Verification artifact | SHA-256 |
| --- | --- |
| Syntax inventory | `cf33f6830190b22608fbad2c69d3b63d20b051ddf24c963d905c3da0f8c3a8a8` |
| Local import inventory | `4e2336a17ac1fbede4d7dc67b111a717aa1ad4724d36dd631e0a9f57508b86b4` |
| Public API documentation inventory | `6e0753c772f6a4bf4dc2ea92cfe06a3a9980af3d0baf1a2060647e47dd4f47bc` |

## Preserve exact funding label clocks and price vectors

Shared exact millisecond and float64 vector admission rejects masked, nonnative and lossily representable inputs before constructing label state. Native integer clocks and finite real prices retain their exact supplied values; provenance remains canonical.

The prior source failed 2 of 2 selected regressions. Source passed
all 178 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 178 supported cases without failures, skips or errors.
All 41 changed executable application lines had coverage, and all
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `93bd5ceda9d32855597b9a9bdf4e344b60e78015f865fc654eab4e1bd6549158` |
| Locked base JUnit | `ddf4142ad82a2c57619cc2900b75721b8ca96a84844234460de49c6a15a72ed1` |
| Installed base wheel JUnit | `d4244c67633aa6298a85ea8dd0b0b84c1c2c48a26d43b65c40b2aa72d323445e` |
| Prior-source regression JUnit | `1eeeca240c175569271e98efc7ca48ded0bf34144044474f22e9b968e5a53c83` |
| Source distribution | `07761b3dec5dbaf49a60aa07af95eec7da3e2deab1057d51aeec810dd6e1958c` |
| Wheel built from source distribution | `38442e78188adc2d856c6c6b2d57f299b2c0ef7293e777393881f72bcb66b401` |

## Reuse immutable exact funding payment prefixes

A lazy per-series, per-side payment and event-count prefix eliminates duplicate reconstruction while keeping returned arrays independent. Replacement series get independent caches. Interleaved synthetic software-only timing comparison of 512 supplied events and 2048 holding rows per side: exact digest bcc89e2bb2c77939459f0df5bd32b76d75de11bc5d763076d2eaa2a0c4a96f19; prior median 10.155 ms and peak 254,840 bytes, warm 0.769 ms and 169,488 bytes, cold including series construction 10.451 ms and 214,438 bytes. Retained prefixes occupy 36,928 bytes per side. The cold measurement includes construction and is not a like-for-like prior cold comparison.

The prior source failed 1 of 1 selected regressions. Source passed
all 179 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 179 supported cases without failures, skips or errors.
All 32 changed executable application lines had coverage, and all
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `45e38b0c5ea89b66c5d740df0a7735e24bee9e15e74fd41ae1dbc60dc098b20b` |
| Locked base JUnit | `e82b5abb6f874271125bc6d0476431b56d7c5ffa4baa912b012b621615c0bdac` |
| Installed base wheel JUnit | `8c7f9caf9358d59c9eced647f7d5aa6ede2fb240a2e40ff10d2183f62b5df509` |
| Prior-source regression JUnit | `49493d79f979af40464c87da0376ca7178140e5cd6090213d2c4c2c4b04e561b` |
| Source distribution | `eb909d1ef1a80b77675a9fe3fc163b291f58c8db323dd96fe3778464858ba83b` |
| Wheel built from source distribution | `d065a586d12b7e975909792352eeaf4274bc11c8cef5706d61f58f53d15dd7e0` |
| Exact prefix reuse and local cost comparison | `d6fb7986d8646ef857737394bfe5a893b79428df67d7c771501b3a2ae9622438` |

## Document exact cash and second-level source interfaces

Document eleven named public interfaces in funding settlement, stateful cash labels and second flow evidence without executable AST changes. The maintained contract covers 329 interfaces in 44 modules.

The prior source failed 3 of 4 selected regressions. Source passed
all 163 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 163 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `54f990f88acc6c658d772d85a928c30fc08f4c7549ccb14633d7c2dc62bb7400` |
| Locked base JUnit | `15403a369f2dfbbd4068ac371f3c866a2340ca594b67795429ddcf583ad0ad32` |
| Installed base wheel JUnit | `b23300305ae1d16fa911ee8fcc81d7342356b1d38140d04301ba72f1a45744a1` |
| Prior-source regression JUnit | `b97e028b7b6387af9ba9a0e157c230d4f25e84a23ae4f57ae50b021094e2a174` |
| Source distribution | `a1e41b347e57666759ec5a83d1b445c4a18ecb6754a6059b15126d8685e8387b` |
| Wheel built from source distribution | `682037d8c14316741697e3cc726e0123dea1cbbeb71708f3d474d235c147d746` |

## Require exact native funding event source evidence

Validate native raw bytes, hashes, registered symbols and exact fractional values; bound clocks by signed int64 and snapshot ordered actual sequences before exact population reconciliation. Reuse strict JSON decoding and preserve the original event cash law.

The prior source failed 2 of 2 selected regressions. Source passed
all 226 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 226 supported cases without failures, skips or errors.
All 13 changed executable application lines had coverage, and all
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `7079fa1bf368703b73824412e54c022c6bf2b477c59723677eeabf0a5faa1c0c` |
| Locked base JUnit | `1b0e36dbd95908d14d5db3731da303a4b9f1e8d3d54a67850a27c8fa076fe2b6` |
| Installed base wheel JUnit | `9714d55167792ba472c71f0c552294e1cfcdfc67b3be70fe078aa35190156347` |
| Prior-source regression JUnit | `753a584cf9246e30609f94531492c65e54e3a97957c739c0800fe2e95da0ea26` |
| Source distribution | `f866ca4b76aff3ff039b63c329e0e2f357169e47e59627071d256cc0c255f79e` |
| Wheel built from source distribution | `5d7fc94d5c9fa12bd71cb6e58f5abf87ddf40125e75f3e7e1caa017cabd4a284` |

## Bind stateful cash labels to exact native source grids

Share bounded finite array admission and require actual ordered clocks, unmasked native symbols and unique feature names, finite real features and exact source-bound identities. Preserve source clock dtype in the feature digest and canonical JSON semantics.

The prior source failed 1 of 1 selected regressions. Source passed
all 186 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 156 supported cases without failures, skips or errors.
All 24 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d174ae6ca5cb509bba5e0e04da63ed1004ea7436f03d171298787a69db5156b9` |
| Locked base JUnit | `98f3153a7662f8f97a87a58f3dd496003f303a28e91a156a0b1496991b8708be` |
| Installed base wheel JUnit | `e102089767467e66bca153fd70767dcd3290de1e20d770429ab6e2a77c3c6eb7` |
| Prior-source regression JUnit | `b35a1600881ddbb109983e9f8029247883ef7840cb6af3e6de55f4030988571d` |
| Source distribution | `e63b6e285fbf6fa40b136f86ac454e3c151d9e6daaaad2a032bdd2cd7bccfadf` |
| Wheel built from source distribution | `97c90d2c850d2fc022b7f57e58290a898e72afdb99d87ecca98a7b941d0bb603` |

## Require exact stateful inventory replay source evidence

Validate actual clocks and symbols and exactly float64-representable selected forecast and boundary prices before replay. Preserve the frozen decision and cash laws and use canonical JSON identities. Document one additional named public interface, bringing the maintained contract to 330 interfaces across 45 modules.

The prior source failed 2 of 2 selected regressions. Source passed
all 161 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 161 supported cases without failures, skips or errors.
All 21 changed executable application lines had coverage, and all
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a20d5d5e886a8dc93dd723e2f3fcb67e84a9956a03908b9cf4fd014baaa78633` |
| Locked base JUnit | `06f21bcab0fd6ce6a6855881f0ebfd5a9c1be05d812ea4b331a4b843d6d301fa` |
| Installed base wheel JUnit | `f1fbf9420c6e645ada9c82a7dd08fcc318543fc208c515395204926703bed8f0` |
| Prior-source regression JUnit | `128d4da5134dce689aa8d32e6ff0b29ccb3ca7f76920a4eb7b23f9f223b207aa` |
| Source distribution | `26c301ccb3ae0989bb69cc2cfb1d411d565c441cb985b65db861379355cdc46d` |
| Wheel built from source distribution | `b8d6ddfaf36f90e20f00111c1c7f110602f9f9e59e3e6d90f565402d28a786aa` |

## Share bounded identity streaming for numerical array collections

Retain the original names-NUL, dtype, shape and exact C-order payload identity across the stateful and distributional model families. A synthetic array collection matched digest 13a79ebc1a3cb9d1558cb8d3cde5b070ea0cbd931a34a670db8dcc39a98bccb4; traced peak allocation fell from 55,836,931 to 8,390,252 bytes and interleaved median runtime from 41.346 to 20.804 ms.

The prior source failed 1 of 1 selected regressions. Source passed
all 144 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 132 supported cases without failures, skips or errors.
All 22 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2f3de63d19263ef1382640b58fbc0384d3592fa41cc0e0c35fc5c7b7e32eddbf` |
| Locked base JUnit | `f87be512233a35c7751bc51d1fe06f712a6f254e6a34f392e345620601993d53` |
| Installed base wheel JUnit | `e8cd6e9b35744c2997198def4c29e562b486b798b44fae921e933f52b0154381` |
| Prior-source regression JUnit | `1a42c733a6a75256f21800f9cd3b6797a50aa4e6916cb56b5b16720122b34449` |
| Source distribution | `4954c135057669465c74ff0fced9d94b0870149cbf39c17c1af0375bb1780eb5` |
| Wheel built from source distribution | `82d3b107bf59b4a989cd88968e7b04830edfe02f57e18641078401237016cd4d` |
| Exact digest and local cost comparison | `f596488e0cb98ebda17592519d0c09a9a8fa0b355a57d267bc19526191f378af` |

## Document stateful scheduling and inventory replay interfaces

Document seventeen additional named scheduling, feature, training, legacy replay, gate and exact fixed-base inventory interfaces. Preserve executable ASTs and conditional economic limitations. The maintained contract covers 347 interfaces across 48 modules.

The prior source failed 3 of 3 selected regressions. Source passed
all 170 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 170 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d2c5d5be5a3257f31a91a27a6a4f0b6ec331b1f138a9d4ef44ffcdebe3ee849b` |
| Locked base JUnit | `ff733215ad3dc9a2c3050538fc2363acd3794fadcf3ee45ed39977ec359205c6` |
| Installed base wheel JUnit | `7d3cc4c840214c394aa5da10b272288f76393b227374772ecc9d3f12a1da50c9` |
| Prior-source regression JUnit | `aa6439810461717459dc729b8f3469c22d6632a1b2997ca709e5267d58da2eac` |
| Source distribution | `1a55979996f4f34777cbe7f66cc337dab5cbe7973bd64b8d601f64760909a4c6` |
| Wheel built from source distribution | `c4418e1ff26d9953bd7d478c9c4d9575d949adf7abc894d0cee9a11a83a12c67` |

## Retain explicit venue isolation with neutral JSON dependencies

The two exact source architecture assertions now admit only the reviewed JSON helper edges and continue to forbid local venue, account and model imports inside the neutral helper. The helper is constrained to its three standard-library imports; the explicit Polymarket graph requires its empty local dependency set. Source-only CLI/native manifest evidence passed in source. The first installed attempt included that source-only test and failed because the native and project files are intentionally absent from the wheel. The supported locked and wheel selections exclude only that one source-only case, not either guard. The package source projection is identical to the preceding qualified candidate, so reuse its exact archived distribution after verifying every projected blob.

The prior source failed 2 of 2 selected regressions. Source passed
all 90 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 89 supported cases without failures, skips or errors.
Only architecture tests changed; no application executable lines changed. All
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `9c805a24cea43f3e9c1c66b0af53ae043048ed865bcd50d6990334df5dcaf61c` |
| Locked base JUnit | `120adf8fc17e9c10db908ae29c53bb2771f4f1a08f858592b7deac4fc8fda7ed` |
| Installed base wheel JUnit | `b715aaeaa93009df7c9a4e892b7c03feccb847785baf574fa5d89e42543c9778` |
| Prior-source regression JUnit | `35e542aa3c382bca4aff69f71c32f84acd5541eeb356ce8a6da32ee1e7386e48` |
| Source distribution | `1a55979996f4f34777cbe7f66cc337dab5cbe7973bd64b8d601f64760909a4c6` |
| Wheel built from source distribution | `c4418e1ff26d9953bd7d478c9c4d9575d949adf7abc894d0cee9a11a83a12c67` |
| Initial installed source-only test JUnit | `8631fc8ef6b8de98ce6c2c8613c7718a1df6573a3cc1ef84ac0de2cec3afaab1` |
| Exact package source projection | `4163db6e40d18835be91debed2557d0a598d9b1cc887dd19db0895d135a0aa66` |

## Exact static source inventory after stateful funding admission

Locked Python 3.11.18 compiled all 2,262 tracked Python files containing
1,123,175 lines on `41ec067a5a4d4aee5d7ffad4c76455261b0fb9bd`.
The application dependency inventory identifies 639 modules and
2,588 direct local edges, no unresolved targets and no cycle.
The public interface inventory contains 5,079 named functions and
direct methods: 2,809 missing docstrings, 2,453 missing Args
sections and 3,603 missing annotated result sections. The maintained
test covers 347 interfaces across 48 scoped modules; the overall
inventory still records substantial documentation debt.

The exact same revision completed 16,240 local CPU cases with
16,151 passing, 80 skipped, the eight historical failures,
one documentation provenance wording regression and zero errors.
Both neutral JSON isolation assertions now pass, and the hosted
native Windows and wheel smoke passed. Retain the earlier evidence;
correct the wording and repeat the release checkpoint.
No missing historical input was substituted.

| Verification artifact | SHA-256 |
| --- | --- |
| Syntax inventory | `1cacdf1c495ef9dcb06694480905b544220ceee910e693b606025d9f5cfd538f` |
| Local import inventory | `cc0588accb4aa3795ba62645be1676db1a8605087ddcef2154e504b81a716c65` |
| Public API documentation inventory | `937747f4739d3837aebcacbd3fa307498b3d45098e6dba3a05628ce37eb0717e` |

## Preserve strict provenance wording for software timing comparisons

The preceding complete CPU run exposed four repository-facing
descriptions that used reserved generated-evidence wording. The
measurements were isolated synthetic software timing comparisons,
not financial evidence. Correct those descriptions without changing
any test, historical population, timing value, digest or provenance
rule. The whole-repository provenance audit is now part of each
candidate publication preflight.

## Document distributional forecasting and model interfaces

Document 28 named public distributional model, chronological dataset, scaler, training, optimizer, diagnostic and fixed-ledger interfaces without changing executable ASTs. The maintained contract covers 375 interfaces across 49 modules.

The prior source failed 1 of 1 selected regressions. Source passed
all 78 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 66 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `fbd0c5ac991acae659c05ed1bee2dbbfe5a035f95bfe434d8cf879bc0f80a743` |
| Locked base JUnit | `6e737489b4f2a0c2edf3f5a6a3a726f4eb030a8585a6993aaf73df20dce88f38` |
| Installed base wheel JUnit | `a0bd1c9a2178277104d182141f29386b1cfa1242518526f264d36a3630b51945` |
| Prior-source regression JUnit | `7320d397d75c9df23c6a44516abe06057bffef174e40e59ae768f2a342be0fb7` |
| Source distribution | `b3f3c8b5a9b20069e84da40c9f7874f359933e91a0384e5c80723e13a9d979fd` |
| Wheel built from source distribution | `f7079ef4bdc3b1a9b7c36a097cba53b8688e2da44c09b737c64854444bf7772c` |

## Require exact native stateful position policy inputs

Admit actual unmasked real forecast grids with exactly representable float64 values and finite native costs, modes and holding parameters. Reject nonpositive underflowed or overflowing transition hurdles before decisions. Twelve ordinary synthetic policy populations preserve exact schedule arrays, reasons and durations with digest 9828312b98015f695bdf5b1fef860d83b0fb654198681e1ecf4965a621e5536d.

The prior source failed 11 of 19 selected regressions. Source passed
all 194 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 194 supported cases without failures, skips or errors.
All 6 changed executable application lines had coverage, and all
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a57dbf94c8c118ebd0d929ab33d274d540c5b7b23cfc42b6f8db7755030f12eb` |
| Locked base JUnit | `a85e24440c520125b0823e9dae8a1e72dfd8c8324749698e45ccb9ee95356ece` |
| Installed base wheel JUnit | `44d1cc0664b7bd8224dd9828b9dfe210261eb8364bc5167b4b8525a961f4b82a` |
| Prior-source regression JUnit | `c47612963ba06b9aee6807534d0f8a24dfe3cd35b5fad7c97b21037b1bdaa00e` |
| Source distribution | `2f7d897854dc65e672b2eddea346d045623da76c5f3a11f11427bce2387eea8f` |
| Wheel built from source distribution | `741c8f871d46b87005e54f7980c639537aed861c0d47f3ceaf12c430369fda00` |
| Exact ordinary synthetic schedule parity | `b3ee9ba97628eac8795649fa6fae3811cf8d603553f763af3b32a952e2c28f51` |

## Share exact chronological source grids across stateful models

Share time-major integer clock, registered symbol and exact cadence admission across inventory and distributional source consumers; validate actual feature and target axes and unique native names. Preserve the original distributional clock dtype in its digest and correct time-major terminology in the legacy hourly source docs. Three synthetic clock-dtype dataset digests and one exact fixed-base replay digest match the predecessor.

The prior source failed 2 of 2 selected regressions. Source passed
all 208 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 195 supported cases without failures, skips or errors.
All 26 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f8466d843a7832c1c90dc1182e83efe673272e790d6dfb1091403b578fe4a2cd` |
| Locked base JUnit | `a3eb77108e3c44ce940a84188c3aae5e9484f6e9d530f3d5d5c7228956ca1fb1` |
| Installed base wheel JUnit | `55642d0f2a8853646bb8f1096a4184a11c116f974f21af114722ed96708c14cc` |
| Prior-source regression JUnit | `e0f38456d129504fbd40dc533f5da49472c9f00cdb5771bc42f73229d6dfc7f9` |
| Source distribution | `901c1fcc09497d29084107fe3baf2fad3930b4d45db7e97e83fb8c4fa3a63bbe` |
| Wheel built from source distribution | `99ad2b74364cb06a114076927adf1b9bc9df09d70007fd2b0cf9336725109156` |
| Exact ordinary source and inventory parity | `038bd12ac73f41697b0fde26ad90de1a47b1d451812671ee33c1682af1c62078` |

## Require finite distributional targets and exact chronological roles

Admit exact actual return arrays, native positive horizon sequences and finite float32 forward-target storage while retaining the frozen compounding law and NaN incomplete tails. Bound integer target-end arithmetic and require exact chronological role clocks and target axes. Six synthetic compounding and role populations match digest 2958780c998ad59094e58c652d59f3c10bfe7c6267523d1d2f28e7446807836f.

The prior source failed 2 of 2 selected regressions. Source passed
all 241 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 195 supported cases without failures, skips or errors.
All 31 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `53017f825b34ea12da397b035e7b4fb2c7a66c18b0c86908d8cf96dbc8729192` |
| Locked base JUnit | `2d69d5c311546b9d1f2467cd8bbcb27ef6160a1247b5fd277df4016c1f373932` |
| Installed base wheel JUnit | `b2e22ced0a841d5abeb50ea8b0c7f1ed37e72e23191d4c931cbf0fe487578211` |
| Prior-source regression JUnit | `54dae4faeabb572afa62cc6ebb1580faad1db5a41c723617479bb9753607df78` |
| Source distribution | `5a93b983d205524fc8f9b4f4c137fe30a0edc5bcb5b6654f74e097566c4a5865` |
| Wheel built from source distribution | `6b3781fc0d426de5a7ac0cf0f627997c8a168a235daf9966628bada5cd01feaa` |
| Exact ordinary forward target and role parity | `44673e1711023becc0a9e5d24ad7a3ea3d7f8ced6bd8902af60a2432e3937c71` |

## Validate distributional scalers and fitting role evidence

Validate actual boolean fitting masks, aligned selected rows, finite statistics and positive scales. Reject nonfinite feature intermediates before clipping and infinite target or forecast storage while preserving incomplete-target NaNs. Seven ordinary synthetic scaler statistics and output arrays match digest 43eac2b8711baf480cb7308bdc30b539fb2154a8013084bbdd2b4f2fd15ba65c.

The prior source failed 2 of 2 selected regressions. Source passed
all 243 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 195 supported cases without failures, skips or errors.
All 74 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `179285a44214f504ea1d357df7dc7466e976534c8252908c9c097482237d485f` |
| Locked base JUnit | `9cdb8a8a7c79fb19b0ed258caa73e70566d4bbf961436541b0a525a32bd31e8b` |
| Installed base wheel JUnit | `b3862d42ab2ec6b95b0a8992f1e34185440719e8d9ac2d9e8b9137d5e78b29a6` |
| Prior-source regression JUnit | `d7fe0fdb8106f1c3ac3261c6bf8b14cf1fa88e23629ffa98e3dd7faab129c80c` |
| Source distribution | `4cb531d004a15a322b58223ed96d66283739eab4225a6b5de9cda3aa4266e6c3` |
| Wheel built from source distribution | `cf053e7fa722c92f12bcc54f4f78f92980ecea590f24ea7283127a25ab216fda` |
| Exact ordinary scaler output parity | `4bbbef662fef5237ac2095cdc4b843d2da19866fd919fc26423ac0009e4f7ee1` |

## Bind distributional fixed ledgers to exact source decisions

Require contiguous evaluation spans, actual exactly representable selected forecasts and hourly source values, native finite cost and repricing inputs, and every retained trade identity bound to its clock, registered symbol, side, horizon and original base-cost relationship. Reject overlaps and nonfinite conditional trade cash without changing the selection or accounting laws. An ordinary synthetic 291-trade ledger and base/stress outputs match digest 0c259be2ed87034f258ad05852af65754b57791f3d91b86bfa246bedf2d0e9fa.

The prior source failed 2 of 2 selected regressions. Source passed
all 245 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 195 supported cases without failures, skips or errors.
All 39 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `939c40038777c8b39114897112b052bf61719e89a24a0bef9d9b3ec766fbc041` |
| Locked base JUnit | `b3392d55919af37a4bca147170b2f8a7e4bada833c020b84e3060a3fd55dd83e` |
| Installed base wheel JUnit | `ed0303566b9c3268b1948f0525895d0ff6498f89f1d5f1743d3f117496bc6070` |
| Prior-source regression JUnit | `25446ea08946ddcedd0127e390bb459a9ee03c191052f66ab3ce9d2a6994cd09` |
| Source distribution | `f3dc311638c9902fb1ffb2e6b0c725e2291336641366553cde2d2c38c7c6c9ac` |
| Wheel built from source distribution | `e79630faa53608f386d285c4587c9a9a69a16a194e67f77a28f1905973bb532f` |
| Exact ordinary fixed-ledger parity | `140ba8e08a5f9e78f48a0b2937f8b0ecaa72d46e4736bbaba7643b2f8bf2a300` |

## Document stable and joint distributional model interfaces

Document 27 more named stability and joint model methods, optimizer steps, training, preflight, diagnostics, fixed-ledger and conditional gate inputs and results without executable AST changes. The maintained contract covers 402 interfaces across 51 modules.

The prior source failed 2 of 2 selected regressions. Source passed
all 247 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 197 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `6635e160d5e482989d238b3de2e2c065d0fc608c39e12441e4051877e436da63` |
| Locked base JUnit | `3b496e1d968e83a5d7eeb02333705893b51ca39a54a807e5cf74387fe96d3203` |
| Installed base wheel JUnit | `65b1d0094a8f0dd1790f469fffad72050b0c76c1623d1697fe0534ff298dce2c` |
| Prior-source regression JUnit | `4bb0b5601f5a6b104c3cfe90a5dc62080de4f36f22d010795450beb69ec2fd2f` |
| Source distribution | `ad181ed3ab5deea8fed1cb0d66008ebe7155fdd258ef83ac69be0b5167687498` |
| Wheel built from source distribution | `c7b17e5aa5340b9fc30aefb0121e318f5252d30c2e3f2bad692e4a6ce551e882` |

## Share exact causal residual and quantile loss kernels

Reuse the base causal residual architecture under the original joint class name and a single quantile-loss value kernel across base, stable and flattened joint models. Enforce tensor-axis and floating dtype contracts before any broadcast without additional device synchronization. Original reductions, checkpoint parameter names, nonzero loss and gradient outputs are preserved. Two synthetic CPU model state, forecast, loss and gradient populations match digest b02564e90d6595a8bc815da67e7d510b65aecb0f16e5a3240efa1f3b4bd8997f. The inherited joint forward contract is documented at its shared implementation, leaving 401 directly named interfaces in 51 modules.

The prior source failed 3 of 3 selected regressions. Source passed
all 250 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 197 supported cases without failures, skips or errors.
All 12 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `77e3c2987a797ad95eddec52a7afc90690bf15fb3e682911765071da4bbc536d` |
| Locked base JUnit | `f8440148ac074db1be1acc1f2d6d1bc6f69655b7de8cc31e16616154bc400af6` |
| Installed base wheel JUnit | `0cf0e6cb4e95af819ec30913e6cf4f5c510d375d315e6fee710510c00e47ad8a` |
| Prior-source regression JUnit | `110f6293dc506383268614f5b47e7fea9f31bafce73016618b885e327583db9f` |
| Source distribution | `bf63bf444af6e9b88ccb2e6cc5514c705bc1b33a0fec0f77c969d6f036d792fc` |
| Wheel built from source distribution | `a128af93119cfaf4ca467710a2c4d04a6937f9d5afe71fc92f6cbfa824c2a4e6` |
| Exact ordinary CPU model kernel parity | `61948916552e3679c0e9c6dcacb0ffe8fba2c24a2acb4957e4490baf80a94543` |

## Share source-bound consensus replay and precompute seed extrema

Share source decision identity, base-cost value checks, actual replay input admission and conditional trade cash across the base and joint families. Validate native candidate identity and exact selected seed medians while retaining future candidate IDs with explicit bootstrap seeds. Precompute the same seed minima and maxima once. An ordinary synthetic 291-trade ledger and base/stress outputs match digest 8d64cbfb59d26ce6e6547b894f7cc5761341015d2364c78d07d9e721e7421949. On a separate synthetic software-only timing comparison of 1,024 supplied hours and 3,003 retained selections, the exact ledger digest is 3883a0104d048f618342559221cbd3e2c0d5b0922fb7ad38a271ad7355be71ca; interleaved median runtime fell from 68.697 to 14.734 ms, with traced peak allocation increasing from 1,353,043 to 1,832,963 bytes. The memory tradeoff and isolated timing do not qualify model or financial performance.

The prior source failed 2 of 2 selected regressions. Source passed
all 252 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 197 supported cases without failures, skips or errors.
All 54 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f452854e5a67f1398fc720d36955c7aa31936a2bd07ba252a744075f693ccbc2` |
| Locked base JUnit | `4b5ee7fd5e70dd6dc5baee8b6326cbf6186e13e67fd809d40079ff57bc174d2a` |
| Installed base wheel JUnit | `26a6d41e3ad5328a0e35afb6e7fd7573d4d3c100039e867a0f5f3f72639b9a6d` |
| Prior-source regression JUnit | `561eb1f28a9688caaa889eb4bef1aec4792031bdc3a75bb91d15e1bf50575bb8` |
| Source distribution | `ed23a5df061d3fda7f2f7f02d763c596eb6614be2c6090659b014fefdd2cb7f1` |
| Wheel built from source distribution | `b1c9d381bacf7cdf4c86b60e4268f6653c232c49e37ea572710f67be86ec3d6b` |
| Exact ordinary consensus replay parity | `8d9fbbb96401a344b9df1caba9e6bdb61ded1d857ed6d49471366422a6ca5648` |
| Exact software-only selection timing comparison | `225f3714068c75a4b274ae1906290f2a86b64e5355dc6be353ecfd1a1b590552` |

## Document cost-aware utility model interfaces

Document 19 more named utility scaler, model, loss, calibration, training, diagnostics and frozen conditional ledger interfaces without executable AST changes. The maintained contract covers 420 directly named interfaces across 52 modules.

The prior source failed 1 of 1 selected regressions. Source passed
all 253 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 198 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `01f06e8211b8468c295bcd8ee164090dc0f0a86bdf0d45cbdc25bad0fb86a04d` |
| Locked base JUnit | `66c530dce5f1de31dd0bcac28cb2f8646c978e6dfd58a748e05eb1338c1f7022` |
| Installed base wheel JUnit | `1fe74767e5788e11f646fc7f78508d8b5df94bf746f57cd8c36a97c970f24e06` |
| Prior-source regression JUnit | `92f814146a801601324f930e8663cfe15b54325a4705727c542d80ced76e63f1` |
| Source distribution | `f63942a554cf57fdb5a9843b8a800d5e0c83c859885b0897e86dfc87c4d9d352` |
| Wheel built from source distribution | `30b45268cd78877f58e2dbac27bb35be44c42e7539abef357ec3c51fb324b63a` |

## Share exact utility target and scaler admission

Reuse the shared selected-row and scaler parameter admission for additive utility targets and normalization. Require actual finite return inputs and native aligned role masks, reject nonfinite float32 storage and preserve incomplete-target NaNs and their false action labels. Six ordinary synthetic utility target, scaler, normalized and label arrays match digest c1ded090195e5dbd1906a5c114847a43fe4848006c64ce971649b0755ea143e2.

The prior source failed 2 of 2 selected regressions. Source passed
all 255 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 198 supported cases without failures, skips or errors.
All 54 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `1f37b0245c3b78979401a4803419e2a26b7c7eedb4f634d2d1936f09a04f7d1a` |
| Locked base JUnit | `ce1de774b1c9593959b9939a15e04d16b33b57c6fcf5e4957f0c5fad289ff86f` |
| Installed base wheel JUnit | `4a695b5bdc5b0353e8d386a1f1c268732f4141d9bd67f26a93895626216b97bf` |
| Prior-source regression JUnit | `dba221c8bc2c3ce373d1bcdbba8b51338b571332010b994a5ecc2b4791eaca11` |
| Source distribution | `387dcd82e947428e80c0aa31866a9d007bf10597716b8604d4df5d8a486302d4` |
| Wheel built from source distribution | `f4dfeb21593f2bd1c5936be72d9a798261bf23a2e0537ca713d9782a528abba3` |
| Exact ordinary utility target and scaler parity | `d62c3fefce6edb62837b17e8c904e6af1fdaeb23e79c094877bd56ca537f701f` |

## Document sequential distributional action-value interfaces

Document 15 more named sequential model, reward, quantile loss, Bellman target, training, scoring and conditional replay interfaces without executable AST changes. The maintained contract covers 435 named interfaces across 53 modules.

The prior source failed 1 of 1 selected regressions. Source passed
all 256 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 199 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `5cace011219615d63e868a779d3ece7bc0f444e1605f3b3e320e2ab47b87945c` |
| Locked base JUnit | `041b2ea6fcc7ba6512222297b2e865a166be851fdc96bef42255ce3e1cedcce4` |
| Installed base wheel JUnit | `430092dd3bd3e82b7f91d089d79a7f843ecf1e1b67c4368c0dbe543693f431de` |
| Prior-source regression JUnit | `a40674de3145a6144d76351e4e8a11a6d43d9c16be2694ffd63bba7615d0f0ad` |
| Source distribution | `9f410829d8040e42ef9ad69a6de656e47b7d1e738d7ec02f90e483c4c3110ee3` |
| Wheel built from source distribution | `cb65607ac1492f4a1239801d93816ec0e24f8841cbbd8a27df5e3f82a2f76d08` |

## Exact static source inventory after distributional model admission

Locked Python 3.11.18 compiled all 2,262 tracked Python files containing
1,125,253 lines on `5376c468c425af000537f4bfb10eedb9061e82bb`.
The application dependency inventory identifies 639 modules and
2,591 direct local edges, no unresolved targets and no cycle.
The public interface inventory contains 5,078 named functions and
direct methods: 2,740 missing docstrings, 2,389 missing Args
sections and 3,518 missing annotated result sections. The maintained
test covers 435 interfaces across 53 scoped modules; the overall
inventory still identifies substantial documentation debt.

The same exact revision completed 16,273 local CPU cases:
16,185 passed, 80 skipped, eight original-input failures and zero
errors. The hosted static, Windows and locked wheel jobs passed.
No missing historical input or current hardware qualification was
substituted.

| Verification artifact | SHA-256 |
| --- | --- |
| Syntax inventory | `828fdc203a1e12de957c92422471c08a60598d996acf0f75ebd41f6c2022bea4` |
| Local import inventory | `25e7fda47e7eb120fbbdeea72cbc891ecf2505786939f02ac8037901c4877d3a` |
| Public API documentation inventory | `e3cbb76c5a9664b54d5bd4b8f32fbc96f2dfdcdffe52e2ce57b9450439a5fa5e` |

## Bind the historical DirectML receipt to its exact source revision

The retained Round 74 version 136 DirectML receipt binds four source
modules from `cfb54173f1a3b91d2312b9c5f0b2bda7bd620fd8`.
Resolve the exact original Git blobs without fetching and compare the
receipt's canonical source-byte digests. Retain the original artifact,
self-hash, model design and frozen/current probe checks, including the
original production-view results. A later source change cannot qualify
the current model through this historical receipt.

The prior test failed one of two cases against current modified
source. Both corrected static cases passed source Python 3.13 and
locked Python 3.11. The test requires a Git source checkout and is
not a wheel-supported case. No GPU operation, service access, data
capture or training occurred. Include this path in the next complete
local CPU suite; rerun the actual target-free hardware probe only on
the intended GPU host before qualifying the modified code.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `19686322939f12a3d30529597cd3f7a90303ae56808a36f8043b21ad22429ba9` |
| Locked JUnit | `5f542b263180df34e2915e5c95f86268d3f541ac74c3a388ddb04a389fe499d0` |
| Preceding-source JUnit | `658076fd1f0b8af176cc6edde6115d412f1b2bc6bae6da4a1b6ebd6aab3637e0` |

## Admit exact sequential scores and fixed action ledgers

Share actual nonempty boolean role masks and preserve integer position values before any int8 conversion. Require exact finite Q scores, actual role and chronological source grids, native costs and bootstrap evidence; reject invalid conditional equity. Two ordinary synthetic policies with fixed base and stress replays match digest ddc34764ecb3c11096e4032f7ff67738c4dcda629bc47732585e73dabe3ba37b.

The prior source failed 3 of 3 selected regressions. Source passed
all 259 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 200 supported cases without failures, skips or errors.
All 55 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `212849e4888f8c3fad00ea09d714adc0cceaac97b82c8d9e7635e5e7aba6b501` |
| Locked base JUnit | `2a05cf03a91a3656f2aba473c803076accfbb180e2129680df7a74e85e7c5a54` |
| Installed base wheel JUnit | `28f830d0799caff76c17849bd63a3b9718938928d2639cfdd40bc92a1cf0b52a` |
| Prior-source regression JUnit | `f201f8084af330fb02a38c720fbc9336381897b2957b5a9cd5478955e417c2e8` |
| Source distribution | `fb3a20a7cc6c7748c9f58a592e788cdc8ae628d0b4c889818bc7b890edbefeef` |
| Wheel built from source distribution | `b519be282ebce105561a4e345627c16fca1323a51c739e27a24e41e168e56aee` |
| Exact ordinary sequential policy and replay parity | `d054dee39d38189db17cfd2e9398e99d1b82dac08590cac348de6625caee21d9` |

## Validate sequential specifications and exact reward source values

Require native model geometry, training and optimizer parameters, distinct seeds and finite bootstrap/cost specification. Reuse actual selected role admission, reject lossy reward inputs and nonfinite transition outputs. Nine ordinary synthetic reward arrays, scale and frozen specification match digest 78b8498ab09f7a0119517cf11a4ef504ee56284c8f1d1562448b128330b0cb76.

The prior source failed 2 of 2 selected regressions. Source passed
all 261 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 200 supported cases without failures, skips or errors.
All 42 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `321c27bef2c9447ba84a27f0395f726a90d67f5e050b7d574b345d44e8da628d` |
| Locked base JUnit | `86aa1391c3b0c3fcc33aa277af7c51d8c02a9207c6b6b2067db6d91aa2eb9a74` |
| Installed base wheel JUnit | `291cc491227018a12aa6888db517409f1baf4317d0164a52ffd76f27919ef0a5` |
| Prior-source regression JUnit | `b93876a6725a25db9ebed69be2d7ee639711ee324b5606e5be65efd7d56d85b1` |
| Source distribution | `b4a20eb29e71f3daed3ccaba32e1d94b1ca1d7db5e500a7958b797a95f539532` |
| Wheel built from source distribution | `52bb13cee8be35b40fcfaba6cefd8a77cb7266e291637feba87ec297d1293b19` |
| Exact ordinary reward and specification parity | `3c036b3a2457d86dc75d5d3bfb741b1fee3334ff8fa9022b2683f0a96f7f5566` |

## Validate sequential Bellman and quantile tensor axes

Validate actual floating Torch tensor ranks, exact position and quantile axes, aligned devices, nonempty dimensions, finite native discount and cost, and representable normal-positive Huber threshold before arithmetic. No new device transfer or numerical kernel is required. Six ordinary CPU loss, gradient and Bellman tensors match digest fff30faa655cc572610d437b474abce5c75c188cd08bdbdf37fa267ffa42aa62.

The prior source failed 1 of 1 selected regressions. Source passed
all 262 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 200 supported cases without failures, skips or errors.
All 8 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2d53ae71a43d93d0ecdf7782eb90d147737ce9681e5e98c398375579b654afaa` |
| Locked base JUnit | `2f2e12440d542b419da51fcae6d7146bb8cce49b7054c10f3874dde70a82d5cd` |
| Installed base wheel JUnit | `87670161c2706eda19112db169b6b77a31c959982de525313818160877844dea` |
| Prior-source regression JUnit | `f1c7d6f97068320ddcbbeff8ce23c9523cf5cd5c5da8e807a8392edb54732af6` |
| Source distribution | `6d3cbe11c7e8938668761176bab74c11ebbb3ef38c25278600f94b5dc5944d70` |
| Wheel built from source distribution | `35f954857d495da0c7d30d9479e4a69dde73b1a06fea0d33567f260a55899359` |
| Exact ordinary CPU Bellman and loss parity | `f4f1936f0668813bc21f3277d078f6d6ae9965e65903bae02c7aee79beb1d0ee` |

## Bind utility ledger forecasts and precompute exact seed evidence

Require contiguous evaluation, actual source targets and hourly inputs, native candidate identity, exact finite selected seed utilities and probabilities between zero and one. Preserve the frozen accounting assertion, selection law and identity while computing per-seed extrema and medians once. Exact synthetic 3,003-selection ledger digest 37218b00934d78c753f3635e35a32427eb959cfce168ede3493b85f7757f37a7 and mixed 21-selection digest 2ab3f0396e7bdfae5caedc7e7e6842a9eae985398b5be3109adf3deb95776269. On 1,024 supplied synthetic hours, interleaved median software timing fell from 284.951 to 28.178 ms; traced peak temporary allocation increased from 1,457,575 to 2,914,979 bytes. This is an isolated timing/memory tradeoff, not economic evidence.

The prior source failed 1 of 1 selected regressions. Source passed
all 263 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 200 supported cases without failures, skips or errors.
All 26 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ee66e296655b9cbd3c0e47ba8e56713ec880e74cfbc4dc49341a447d9b08354a` |
| Locked base JUnit | `58b29ccd2ad448981ef293db156aab1ec0bd45ff2c3051b1ff02c2d069f58978` |
| Installed base wheel JUnit | `c78be9f591e5ee43e9237eab349372a5a2647c87e609f23787956a0316f724b9` |
| Prior-source regression JUnit | `b778fdd64b39b124798ba2049e156576ecee3a6dca41551aeb74e16338e93f84` |
| Source distribution | `126c158c855bbc42940dd15ff1b55b1e647603c84c85c943fb0e767f3648a646` |
| Wheel built from source distribution | `3eea205c063767a7be1876765086c031988171f5a4818b7defccfc05303c8708` |
| Exact software-only utility selection timing comparison | `8ba68ca0b7d5f5f6fd7b5a69b98adc0102fc674e8ff184d5f88b0ce9b60dfd36` |

## Share the monotone five-quantile model head

Use one ordered softplus-width quantile construction across base, joint, utility and sequential model families without changing registered shapes or quantile levels. Four ordinary synthetic CPU model state, output and gradient populations match exact digest b936f1a7c704c8f514d06603d96be13b15670427ee31dff418060ac26aadc934. The added regression verifies the shared construction and exact gradients.

The prior source failed 1 of 1 selected regressions. Source passed
all 264 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 200 supported cases without failures, skips or errors.
All 14 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `69414ec1bd9bd9723d9a9e4cc2d14fd45d3d3a3c3f544182e9d64cc89b1eba47` |
| Locked base JUnit | `0191a04a59e882b88d4f847044126f819c3a2b4c43eb457e1799996a04ecc381` |
| Installed base wheel JUnit | `6c019a766659ff55d5584c65ccfae2bd0dcf3d402c5b7548a8b45dfb29a69553` |
| Prior-source regression JUnit | `e6f63f54e4943d0e5945a63982bd7878f002f3ff99ef0e207268fb7f5e23fa10` |
| Source distribution | `298ef054ec51289518f3a3e7120cc077298714b8e3948d40590a57ad0c5d1a44` |
| Wheel built from source distribution | `2e056dce7dfa7a61ec3744201cd90d3c69a1f130cbe2dbee1e4c22e1134159fe` |
| Exact ordinary CPU quantile-head parity | `9c4e70220e3c692b47404cd756a8228c4d4557798188dd3614adb9fdf3796b1c` |

## Share exact peer consistency and validate EMA updates

Use one standardized peer consistency calculation across stable and utility families, enforce actual aligned floating tensor metadata and finite native epsilon, and validate every distinct EMA parameter pair before mutation. Preserve the successful update law and reject malformed WaveBound epsilon. Ordinary CPU peer components, gradients, bounded losses and EMA state match digest c05fc55354edd70b4435cec7defcdca8d1d1b9236ec623e7f5915638ff612834.

The prior source failed 2 of 2 selected regressions. Source passed
all 266 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 200 supported cases without failures, skips or errors.
All 43 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `5f907e46dc0433424aefa02f9cdcfe1098b3309e5b1488b69bd977e797c8fd6e` |
| Locked base JUnit | `64b5a13667ff76678475508037b1000f1fb803f011a4b65e93833af3ce163b99` |
| Installed base wheel JUnit | `8ee717a032037853660c8d1b8a58aa91044e4e2977f3a431333baec08971f685` |
| Prior-source regression JUnit | `79e17ef860ca4b298eaf1d73d7f9c7b1d89f14062f32c686ffb6a9956e89126a` |
| Source distribution | `f6f30a8160622ab644d0d480d1fcd4aae58228fda921a57407190de46d597278` |
| Wheel built from source distribution | `5972c1537df4be0a311b73021f06bbd7f015c862f86d2d5f6b7b4af01a9bd281` |
| Exact ordinary CPU peer and EMA parity | `af008e086183b0dd9eefab793da6ce3567f0b32ccc87c50b5a8919aa5d50dd61` |

## Require aligned floating tensors before utility loss arithmetic

Validate actual nonempty aligned floating utility, logistic, ranking, quantile and action-label tensors and their devices before implicit broadcasting; require the native registered rank weight and offset. Keep the original losses, reductions and gradients without new device synchronization. Ordinary CPU control and ranked objective, component and gradient outputs match digest aa5d0b32ab4fd251a495fb080408d4d1fd6be5afc58551e326b9ab85572ef534.

The prior source failed 2 of 2 selected regressions. Source passed
all 267 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 200 supported cases without failures, skips or errors.
All 12 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d77f87edf92dd31327a18ab780c8820930345cdc0fff138488e38ecd9b8b2b53` |
| Locked base JUnit | `441de41790390661cb979bd5d15bc1f1ad6362059b20dffaffcba8a06cfce50f` |
| Installed base wheel JUnit | `12f60a48363261f7130819e18e17d41f8748814bc1464908d44120f008077f89` |
| Prior-source regression JUnit | `193e1aa558221f51d3ef1b3276223c9bf9580033c7dab6eff8b1b994bb524bd4` |
| Source distribution | `5db293bb20a8e0498ae75076b2d97718fd79d8b0dbfe09fae3eb10cf81c0e437` |
| Wheel built from source distribution | `15f2f96fc70bcc0576fe39280752c6cc6a1f9fb0eb127ba1114270081cbb35e4` |
| Exact ordinary CPU objective parity | `77b0ef0d0b0dc4f7a170f08a7e294b5613df2314e5790e5631dd14de93cb8112` |

## Restore exact joint optimizer parameters after failed perturbation

Reject nonfinite first and second joint optimizer losses before update. Retain pre-perturbation parameter copies until the SAM second pass and clipping succeed; restore exact copies and clear gradients on failure without advancing optimizer state. Preserve the frozen successful subtraction and update law. Ordinary CPU SAM and AdamW loss, state and moment outputs match digest 1405f7507170dd7d1da018cafe8df729999442763953c2ed7d9c4cf354685dd2. The isolated four-feature-per-symbol model needs 415,216 nominal extra snapshot bytes; target GPU memory and runtime remain unqualified.

The prior source failed 4 of 4 selected regressions. Source passed
all 271 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 200 supported cases without failures, skips or errors.
All 32 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The optional Torch module was verified in the installed base wheel by static module location and exact bytes, not imported or executed in that base environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ebc02a22433aa1ccb9ddc282d3affd7deba4926cb552687d0cbedc3fc78b2369` |
| Locked base JUnit | `0137d054915e340b92a5d8701b1058ad2f5858fe73013a0c02108e88bd8273aa` |
| Installed base wheel JUnit | `bae3fa68036dd538dd4e21ec8c5d871b5e749b1fe7eaf2e79c66b7bf1ef60280` |
| Prior-source regression JUnit | `3797fe16a1f556d340314a74dcde3fb6a701f3f4ac1d344c8f8d59edcdd6d951` |
| Source distribution | `af3b35fd755e6ab921306eb3f63b2f83f68a542a23dac5aa37066371a9e7cf29` |
| Wheel built from source distribution | `7c8ce9e3af5d8649990ca9c03afa1a0f8ad9abb4f5d30a2cc988d2b7beba1849` |
| Exact ordinary CPU optimizer parity | `d54a57ca0a9760b0970d27aeeb0965e6c074f285f71502d004a78fe3bf3e0cd4` |

## Bound exact float64 admission and vectorize wide integer round trips

Check finite values and exact extended-float or wide-integer round trips in bounded aligned chunks. Explicitly reject a stored float rounded to the exclusive integer upper bound before casting back. The predecessor also passes the new native-extreme parity cases. In interleaved synthetic software timing, one million exactly representable wide int64 values retain digest 8abc8ca33c4fb06d3b561bf811be06ddca7fc8e34a1317ecdb556400a2a1bfc7; median 202.449 to 2.564 ms, traced peak 17,001,064 to 8,592,674 bytes. Four million ordinary int64 values retain digest e4367c30a41011cad33cd8cd0b6ee89c2ef03b0cd8f20b78c027d55ac371caec; median 14.231 to 14.624 ms and peak 40,000,744 to 32,592,674 bytes. The ordinary-path timing tradeoff and reduced temporary memory are retained explicitly.

The preceding implementation also passed the selected exact parity regression. Source passed
all 272 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 201 supported cases without failures, skips or errors.
All 9 changed executable application lines had coverage, and all
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2373dc010fa2e307f337f549d961bfff4456fc6b11bcacc6afb20520e1af13f1` |
| Locked base JUnit | `7652b59de19a086dded79d4da3a0e7410bdedf76622bb0cf314d713f73b79fe7` |
| Installed base wheel JUnit | `fe56e45b51d848db4a204e294e8d0fc49d7b70a01a9c1c3fd4d19cbd471c9333` |
| Prior-source regression JUnit | `18b1ba66b15fdff9795a3493df5036b92e16e9c33cee42d6a51e03409f9608b3` |
| Source distribution | `b4459eade01cf99b65f22bdfa7ddf1abaea8f54f12a262cc36d117521bf6b787` |
| Wheel built from source distribution | `84d203434ab3b8bc7e2eaf9d4a7940bf6d29043c46fe8cf594420dd62696dec4` |
| Exact native cast timing and memory comparison | `cc9f135f25ad2ce6ded9189675b94ec6e3a6a4d4c3c0a8a4f1e0123dbfd06584` |

## Document shared private numeric and payoff contracts

Document 17 private array, digest-writer, clock, mask, exact-conversion and payoff specification interfaces with named inputs, units, outputs and applicable errors. Preserve executable ASTs. A dedicated static test covers all 18 private and public functions in the two modules; the separate maintained public interface count remains 435 across 53 modules.

The prior source failed 2 of 2 selected regressions. Source passed
all 191 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 191 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b8bbc8ab9c5b196e95f0da988bdd7ab85c97d6e08aa1bb23ba7eec4939f79e17` |
| Locked base JUnit | `20554ddc87a9ce117c1bff21c38d4c52edd0e8deae962ca71006107ff932c2de` |
| Installed base wheel JUnit | `f2fafa1a6872f8c789d3ed1e12e0c969cf718f26cfab96c1dd9705d04a82480a` |
| Prior-source regression JUnit | `a9dfb14de06e959520995b43e45269d9911bb8cdf3aa4fcaf0740174bf8a5dc4` |
| Source distribution | `dda04ca3dec874dd6d762b031d92c018bb0185a796663d33a41a62ecc84662c7` |
| Wheel built from source distribution | `a24dd58ff74e202ab49d85813d6903c65435173a09b65946ff49930da7f332a7` |

## Exact static and CPU inventory after historical receipt correction

Locked Python 3.11.18 compiled all 2,262 tracked Python files containing
1,126,608 lines on `d9c0cd725835599b480c3fe0d40833580c37572e`.
The application import inventory identifies 639 modules and
2,592 direct local edges, no unresolved targets
and no cycle. The public interface inventory contains 5,078 named
functions and direct methods: 2,740 missing docstrings,
2,389 missing Args sections and
3,518 missing annotated result sections.
The scoped static tests cover 435 public interfaces across 53 modules
and 18 private or public functions across two further boundary modules.

The exact revision completed 16,293 CPU cases:
16,205 passed, 80 skipped, eight original-input failures and zero
errors. The historical receipt now passes locally; the hosted static,
native Windows and locked wheel jobs passed. Hosted Linux passed 16,236
with 99 skips, exactly the eight original-input failures and zero errors.
Current hardware,
historical data restoration and physical desktop qualification remain
separate gates.

| Verification artifact | SHA-256 |
| --- | --- |
| Syntax inventory | `b2eab6822b1eca62a8e9b9611e8b308a1f3a370fd8fd8434d32044d518ae0624` |
| Local import inventory | `d682ab782d54ca05c2f97115451effc7385bb4c9b0cd3f0b2acf835bb4713c92` |
| Public API documentation inventory | `9fe57e5871e077650034dfdb39b4c872af639c88af77eb0eb32e6f604ae6cd97` |

## Document causal event model and pretraining interfaces

Document 24 public model and pretraining interfaces with exact tensor axes, causal population roles, units, hash evidence, outputs and applicable errors. Preserve executable ASTs. The maintained public contract check now covers 459 interfaces across 55 scoped modules.

The prior source failed 2 of 2 selected regressions. Source passed
all 111 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 76 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e459dc1384477c8534770324245efb78dcb5bbff2128c5b0476d1bc55db3c32a` |
| Locked base JUnit | `340626301645a193593913e7f06ae329cb25df9abf4c4a54056a7ef50b64c7b0` |
| Installed base wheel JUnit | `16fa870a973cd5ba7bddef47f05d3fc2fda53dae54063114b800e56525f8eb94` |
| Prior-source regression JUnit | `9ccc7eed9c2dbc6dc1c59a3700c0aea8aa0bc447a75fe801c9ec294b4962d321` |
| Source distribution | `b0547bc6a1ec728a9a7d8de29831677437f5e6222b2c144b43bd85e099eb3da9` |
| Wheel built from source distribution | `04281bd52a83c234db1392baf488a75a49b2ec67ee2da83a9990f873b85ea557` |

## Enforce exact native causal pretraining policy admission

Reject boolean, coercive, nonfinite or nonrepresentable optimizer and split settings before use. Reconstruct native policy fields without coercion and compare canonical serialized bytes, rather than Python numeric equality; preserve the exact native scalar identity. Reuse the shared canonical JSON digest. The ordinary default and nondefault serialized policy panel retains digest f54852fe1ad5da65bb6838e9dedf2465d1c2f063507af772e024e9d72d5c0490.

The prior source failed 12 of 15 selected regressions. Source passed
all 161 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 76 supported cases without failures, skips or errors.
All 9 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `eb4cd0f8dfb4acfe3b7534bf36a1cdbf466f6cc534a9fdfe5dd2cf2e586d1015` |
| Locked base JUnit | `222a2ee6eadbd9c16b8f2f03221a5fafff98a435cffa68fc20f24c6abaf45307` |
| Installed base wheel JUnit | `79bdb0b62a4cb14e29a4639a4e75cd9a79dbdf2555e6c9166155eda89009b724` |
| Prior-source regression JUnit | `cacb466152d26ffaef68a3814e66945181cb6f28c0d46d8f2e6d7435b8a8f97b` |
| Source distribution | `0fbefb968a96f1c9021d50febefa3f2da69c9740e73fce35887ce5aa397e12b7` |
| Wheel built from source distribution | `4741794a70dc4c790168ec533f07d2b62d8d1c886cce3472e2c9a7b27ae63ba5` |
| Exact ordinary policy digest comparison | `be0e60e20d0330461ecc46c741920765cbce3e7baec257bd1381b952577459e8` |

## Document event training and immutable policy interfaces

Document 18 public supervised training, selection protocol, scale, ensemble and immutable policy interfaces with population boundaries, named arguments, units, return values and applicable errors. Preserve executable ASTs. The maintained public contract check covers 477 interfaces across 56 modules.

The prior source failed 1 of 1 selected regressions. Source passed
all 162 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 77 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ce956d9f6422fd51595019a283602212f095fec0a0dc62deec52584bda990b72` |
| Locked base JUnit | `438d6657712a9511c784e3c6615d472fa3eca14ab6882f67d5543bcc25d397a3` |
| Installed base wheel JUnit | `051496aa22d1f1275232665b1c5a41e304abb0ba2e2588a1f336f97b73beebf8` |
| Prior-source regression JUnit | `9002ed9e531e1a0b7c26da0e190d7b44604c594cbd4acd73de5df5d74b93dbf3` |
| Source distribution | `ba567a1c30b0d6b43a2f60f2ecf46ad511b4ecdf75c96dc4a6b4cc414c4de169` |
| Wheel built from source distribution | `87e25bf6dbf67dc1e2b0fa3d1076485240c0bfbde9d24f99dd3a1f001f8727b0` |

## Enforce native supervised training and exact policy reconstruction

Validate native tuple, seed, count, mode, grouping and optimizer scalar fields without coercion, within the supported unsigned PyTorch seed range. Centralize reconstruction in a documented configuration classmethod and bind complete canonical serialized fields. Ordinary default and target-free benchmark grouping policy panel retains digest fa3480f1f792de5652b69bb83d3fc3ce9cccbb1c00f16f552165842741f7dca7. The maintained public contract check covers 478 interfaces across 56 modules.

The prior source failed 23 of 31 selected regressions. Source passed
all 193 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 77 supported cases without failures, skips or errors.
All 26 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `302cb5e4f356aef19f4d1090246cba08ae4f22ab3a9123285cb7ce1848ac6646` |
| Locked base JUnit | `bfaba8b0a5c49d09d9f05fd66d8d5b1840944825b400504b5b735bb3fec2d46c` |
| Installed base wheel JUnit | `ed67f2d659aca09a7dbd29d87087b024b44ac3a8a14c13832d8510be90f718a8` |
| Prior-source regression JUnit | `c09be9f13f0f6cc6defb3a956fe7cd827cf382081244cad01589bb2a4a6aae66` |
| Source distribution | `a271aa72d52f236850e49529facf136c0ab1b71e6bfa942cd357ed2790fc0639` |
| Wheel built from source distribution | `11c6b03e7fec542bbdc2cbebca334594d3220576b173ee43ba2ee0a9d030bd4d` |
| Exact supervised policy digest comparison | `42dd35f1f67a8c809436009af1cbb0be653ca2b7ec1c8ab58869693dd657045d` |

## Reject noncanonical persisted event target-loss scale values

Preserve exact serialized array scalar types and canonical payload identity on scale reload, rather than accepting booleans and integral floats as native counts or numeric values. Normalize malformed nonmapping, digest and overflow errors to contract failures. Ordinary fitted scale artifacts and the synthetic end-to-end pretest reload tests remain valid.

The prior source failed 7 of 8 selected regressions. Source passed
all 201 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 77 supported cases without failures, skips or errors.
All 10 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `793113f017751447e21ff983941d41035488b15c8d29b43547e5f126c4b2fd7c` |
| Locked base JUnit | `f5c28bea4c8f5d01387f53d623dc303cb00b8850cb2bfacbcfbaeddc63bc1f27` |
| Installed base wheel JUnit | `c3fc33a684a8deafa10fa2808b2330cc9adeb12301c3d672021216a10074ba2d` |
| Prior-source regression JUnit | `7130fd2da26dc97aeea85ee05ff3ae0c3a109cb28f4980aabf1f3c7bc2f2b70c` |
| Source distribution | `b3acc19fd8f7cd9b2cb4ebf9424d66daa08054d4d465d10a39f85c5a1b548bb9` |
| Wheel built from source distribution | `84df5ba56d64e4c4e79d1e2f091ec675363f2547e177f294b9e40d011fdc766d` |

## Document paired action model and calibration interfaces

Document 29 public paired-action model, fold, target calibration, local persistence and forecast decision interfaces, including causal population boundaries, axis order, basis-point units, return values and errors. Preserve executable ASTs. The maintained public contract check covers 507 interfaces across 57 modules.

The prior source failed 1 of 1 selected regressions. Source passed
all 83 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 78 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `761c4a873d432c67291d5bc5fdd5841dac92f136f0d2250f39a26851a61f6b45` |
| Locked base JUnit | `c8380f3b1c9c8249d58f95094775c8dd8495c095103f002a9d57f9576fad6ff6` |
| Installed base wheel JUnit | `7cce476af9e10df5b1f1847251f8cd3d51098bb313f214467ea9947828393561` |
| Prior-source regression JUnit | `e02adb716281cf22bb970e46d9dea28796fc29fa4fb8207061cbfd168d2b6922` |
| Source distribution | `b93cd61502d79296ade436565677e048d82c2cd71ffe51b17ddee66a1cd6ca4d` |
| Wheel built from source distribution | `52d0cbdf56d063441feb5fc7fadb51a077cf23efa181e883e928596b8c2804a9` |

## Enforce native paired action boosting specification and seed admission

Reject fractional and coercive structural boosting fields, nonnative or nonfinite real settings and coerced LightGBM seeds. Pass the unchanged seed to the shared backend contract before execution, and reuse shared canonical JSON identity for existing model and calibration artifacts. Ordinary synthetic CPU model, OOF and calibration parity retains digest 73b34c0d8a71e068a4a0886dadd7b9e6031b25d4cf773eeb25c643dae53f2cf0.

The prior source failed 11 of 12 selected regressions. Source passed
all 95 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 78 supported cases without failures, skips or errors.
All 6 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f6e98198cc56f02d1df1c67f263204eab970db6a30831f869de18490756ee4a3` |
| Locked base JUnit | `cc1d58927de651b3d35e2418d597a17d1239969f24ddf032bd3bfb17877be682` |
| Installed base wheel JUnit | `17bbe40022e37c5249826e202195f32b9cc83ba8ac024d590e07659d9c701da5` |
| Prior-source regression JUnit | `50177424bde20bb3b3374cfbfec9416ca8e1933f7e93e5e2c920928d31f912ec` |
| Source distribution | `a37985004c2982b769315b21abb271e5bb93a19be220b8462c5a342a46b00955` |
| Wheel built from source distribution | `5921bf841a8673a0e6420aca83ad8056ce314739a0988b33e33d77f6b3a8f5df` |
| Synthetic CPU model, OOF and calibration parity | `8f200c8d106e5598db5c552901a8292a362392e880b5ce4afb9fc13ca5f0a658` |

## Admit paired action clocks source arrays and row masks exactly

Validate real unmasked source arrays and native integer decision and exit clocks before narrowing, reject nonnative feature names and truthy-coerced fold masks, and use the shared chronology and mask contracts. The ordinary synthetic CPU model, OOF and calibration panel retains digest 73b34c0d8a71e068a4a0886dadd7b9e6031b25d4cf773eeb25c643dae53f2cf0.

The prior source failed 12 of 14 selected regressions. Source passed
all 109 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 78 supported cases without failures, skips or errors.
All 17 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `8d0174f80a45bc5c1eb4934756e721b22991d9608167663be05a5e6c40e3e662` |
| Locked base JUnit | `405edad6c7df4c90746ee093e60917b391e95937ac2dc01b1eeb189ecceb2f3a` |
| Installed base wheel JUnit | `8e0033e52ef63867d249273e81d0b89911d374514628205cb0ace1733c7fac2a` |
| Prior-source regression JUnit | `efb31a8b341596b639679709cd882463ecdce56d1390506c5a25db86b093f5c0` |
| Source distribution | `a5982c63ad814de5f22deddbe0a31a12f02b3aadb6d0932c318018a18d43d7e5` |
| Wheel built from source distribution | `0d77e7af2f78a862dc62ceff40a72936dfc2833e871a92c99e60b0ea50f9e6de` |
| Synthetic CPU panel, model and calibration parity | `8f200c8d106e5598db5c552901a8292a362392e880b5ce4afb9fc13ca5f0a658` |

## Bound paired action calibration to admitted native rows and finite peers

Use exact native clocks, boolean fit masks and real numerical tensors, and validate every admitted peer before taking a median. Convert and aggregate only fit-role rows while preserving unselected missing predictions. Ordinary synthetic CPU model, OOF and calibration parity retains digest 73b34c0d8a71e068a4a0886dadd7b9e6031b25d4cf773eeb25c643dae53f2cf0. In six interleaved synthetic software-only samples on 50,000 generated timestamps with 2,000 selected fit timestamps, calibration digest 918575cdb854f3885983240a1753dbacb95f1bbceb3994e41ba3ae75f76a7b94 is unchanged; traced allocation peak falls from 48,620,015 to 2,040,197 bytes and median wall time from 234.523 to 47.665 ms. The timings were measured under concurrent CPU test load and are not isolated host benchmarks.

The prior source failed 9 of 14 selected regressions. Source passed
all 123 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 78 supported cases without failures, skips or errors.
All 22 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c12bd0bbb9e5e9bbf136453ea0a217767a2b9883ccbe926e1b9a3e9a24c913d8` |
| Locked base JUnit | `0c327b6bd2d568885317d2a2208bd90a9eeca04c4faab5a9b14703257b9b0869` |
| Installed base wheel JUnit | `dc8640c34b7203a54645ffafc54977c0b6f425ef987452be19ddbd31eeaa57c8` |
| Prior-source regression JUnit | `c54a9bdb8eb38bf141d2aa7a1f04b35aeeaace1b332080bf60fe7e788e9b5913` |
| Source distribution | `7506c192c0f6863e7aa0ff0d580f58316fcd6fdb7730a43a1c80707e6f258803` |
| Wheel built from source distribution | `cb9ddb469e5bf9a4eaa1e231aa8c5ba618435c34c15afb31f38f015a39117f2f` |
| Synthetic CPU panel, model and calibration parity | `8f200c8d106e5598db5c552901a8292a362392e880b5ce4afb9fc13ca5f0a658` |
| Synthetic role-bounded calibration timing and memory comparison | `3662777da37f1034896c27ed9056099008d4826548cfdb07a707169be57adfc4` |

## Unify paired action calibration admission and local artifact reload

Unify standalone and paired isotonic and quantile validation, enforcing native fit counts, finite ordered blocks, exact chronological bounds and explicit non-authority fields. Strict JSON decoding and exact artifact field admission reject malformed local evidence before the calibration is usable. The ordinary CPU model, OOF and calibration panel retains digest 73b34c0d8a71e068a4a0886dadd7b9e6031b25d4cf773eeb25c643dae53f2cf0.

The prior source failed 17 of 18 selected regressions. Source passed
all 141 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 78 supported cases without failures, skips or errors.
All 33 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `334483e925b658e2ea7e3372242c283f287451146ee8500e20eeccbf571d43b5` |
| Locked base JUnit | `fa8b5a6542dd9f6e796f1fa1a531c708605a33d90c58a14f718f556983a5eebd` |
| Installed base wheel JUnit | `3899dd3589d30cad85c85533eb634a75e859268ad2618e960c89762cd6d3d0cb` |
| Prior-source regression JUnit | `760ba6a7ce4ecfebcc070aa306285a29289cf44a9db860e7bcd924f783f265ef` |
| Source distribution | `522ef19e205e49340e0c252e9fd2ea8e964854a1e21e27248a1556a22fa71c0e` |
| Wheel built from source distribution | `f4fc6bca6684638945da4c58af2d56504aaf21008dd203b2f5b83577d03e14b5` |
| Synthetic CPU calibration validation parity | `8f200c8d106e5598db5c552901a8292a362392e880b5ce4afb9fc13ca5f0a658` |

## Validate complete native paired action model metadata before loading

Validate native registered model metadata before any booster reload, including exact seed and count bounds, finite ordered factor bounds, feature names, provenance digests and explicitly false authority fields. Use shared strict JSON decoding and exact nested specification fields. Ordinary synthetic CPU model, OOF and calibration identity retains digest 73b34c0d8a71e068a4a0886dadd7b9e6031b25d4cf773eeb25c643dae53f2cf0.

The prior source failed 18 of 20 selected regressions. Source passed
all 161 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 78 supported cases without failures, skips or errors.
All 24 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `3f34bf8a107ede140b12203b8931c2a34e9dd14cb697aa06d4cd9e399b799842` |
| Locked base JUnit | `5015205401032295b3092a33abe6335588015e6eea344ee62b40c3a8428ff1b5` |
| Installed base wheel JUnit | `e0b786ec1cb80f1a0977f9ece59093b0b620868e56e4a01d62d0c63b89dde88b` |
| Prior-source regression JUnit | `8db274912de741fdf489bb80a10a4b72cd5a316ae98999ef609785a11fcb5f4f` |
| Source distribution | `6000e8c14a6d18812b4040668eab5c5a46827d63c32082dd1d61870a83c9f6a4` |
| Wheel built from source distribution | `0b0bcbec22a668729d633c817a04ec539f3f472e053e7c08449a1a73c8d24425` |
| Synthetic CPU model artifact validation parity | `8f200c8d106e5598db5c552901a8292a362392e880b5ce4afb9fc13ca5f0a658` |

## Respect allocated CPU threads in LightGBM training

Bound explicit and automatic-fallback CPU tree training to available process CPUs, a visible Linux cgroup v2 bandwidth limit, the existing 16-thread ceiling and a valid explicit outer OpenMP thread request. Keep accelerator parameters unchanged. On this CPU-only host with five available logical CPUs and a visible four-core quota, four interleaved synthetic software-only fits on 100,000 generated rows and 80 trees retained tree/prediction digest df11810649ac797a7dc8f61b7135a52766f18e02d701f2f50b9cfb13f1bfbfcd, with configured threads 5 to 4 and median fit time 308.646 to 226.708 ms. Explicit OMP_NUM_THREADS=1 on 10,000 synthetic rows and 40 trees retained tree/prediction digest 799a8159ca4089bf66bb1d9bdd09e838dce91307519a997579139196a9ce319a, with threads 5 to 1 and median fit time 24.080 to 46.121 ms; an explicit resource cap trades individual fit latency for allocation adherence. Native model text digests differ as expected because the serialized thread parameter differs. No historical artifact was regenerated and no hardware qualification is inferred.

The prior source failed 12 of 12 selected regressions. Source passed
all 286 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 115 supported cases without failures, skips or errors.
All 41 changed executable application lines had coverage, and all
639 source and wheel application modules matched. The backend module was imported from the installed wheel; its CPU model callers were exercised in the source environment.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `26c1c9c48140e4045e43f8563afda3c749a0576c781d9d32299771484cc54446` |
| Locked base JUnit | `96b92584723bccd9ffa85f3b9b7ebd31b1a177c0fd7d937361d10ef795b28217` |
| Installed base wheel JUnit | `e1c6cecf2ab2ef64feeff4900d18d1b363200edd33bd7a635c3d3f8c3e2998fa` |
| Prior-source regression JUnit | `8f39198a6d75ad557b554c99e4e6d0cfb5aaf33013d434cc3958c74959217cd6` |
| Source distribution | `8513b72e98ac1e99e066572117a33ed3f1196fd44f5cac8fec9598580c83b668` |
| Wheel built from source distribution | `5c7be90c56155b0ebabd0632f64b30f834f703b4adfb1da09267bd3634d97ce8` |
| Synthetic explicit OpenMP thread comparison | `0b0ac7b6a6a9e1e3bb186aad60a226b05f6e923849d0310e64811cc87a6212d5` |
| Synthetic visible quota thread comparison | `a44010a2d12f20441d8db2fb019d5f4f17b26589051d9ba84fa4d0efee7a713e` |

## Exact static and CPU inventory after paired action and CPU allocation admission

Locked Python 3.11.18 compiled all 2,262 tracked Python files containing
1,128,321 lines on `6fa5553db23426d6fdc8a612b33ef71a3e9fd8fd`.
The application import inventory identifies 639 modules and
2,596 direct local edges, no unresolved targets
and no cycle. The public interface inventory contains 5,079 named
functions and direct methods: 2,694 missing docstrings,
2,338 missing Args sections and
3,456 missing annotated result sections.
The scoped static tests cover 507 public interfaces across 57 modules
and 18 private or public functions across two further boundary modules.

The exact revision completed 16,441 CPU cases:
16,352 passed, 80 skipped, eight original-input failures, one
historical preregistration source assertion and zero errors. Hosted static, native Windows and locked wheel jobs passed;
the current Linux job remained active at the recorded checkpoint.
Current hardware,
historical data restoration and physical desktop qualification remain
separate gates.

| Verification artifact | SHA-256 |
| --- | --- |
| Syntax inventory | `e97004f48ca3ed217051e5bed008c498f081b8e0135a6ce33ec3f0cf36b4d0d3` |
| Local import inventory | `baf7cd02732e76b7cda2e2284bd8ec636487bc3de1e5d442782c1192b6936d64` |
| Public API documentation inventory | `97efec7d713eefaa687510376d2122f8857bc3bf0eac5461adfc576c2a704a44` |

## Bind the frozen Round 76 preregistration to its original source

The target-blind preregistration originally recorded five source files
from `663b7e47f936481624326fdda40bbd1e56535706`. All five canonical
LF-byte hashes exactly match those original Git blobs. Its static test
previously compared the frozen source receipt with subsequently edited
pretraining and training modules. Resolve the original commit blobs
without lazy fetching and retain the complete preregistration self-hash,
design, capture, chronology and explicit non-authority checks. No
preregistration artifact was regenerated. The current source is not
qualified by that old receipt.

The prior static test failed one of four cases. The corrected source
and locked Python 3.11 scopes each passed all four cases.

| Verification artifact | SHA-256 |
| --- | --- |
| Prior JUnit | `77a71853a1960165b8faf64819b465bf5394ff65808f206466e3f87295a93459` |
| Corrected source JUnit | `d7368498f985d5f991d10d9c16e4402cd7b47e98161789a1a28c49f87839348d` |
| Corrected locked JUnit | `3dc152a1e0a3b01668fd24624557087472ce8ef0a75df2041dea1eae4ce9e6d7` |

## Isolate durable pause epoch verification from test scheduling

The exact source CPU checkpoint first observed a transient failure in
the completed-decision phase of the fake-venue durable pause epoch
fixture under concurrent cloud load. The prior fixture passed all
five phases on isolated retry. The fixture's generic 100 millisecond
provider scheduling deadline was unrelated to the tested pause
epoch transitions. Set a bounded two-second deadline only for this
fake-venue test and expose its recorded fault on failure. The separate
provider deadline, forced-exit and control-revocation tests retain their
existing settings and all production runtime deadlines remain unchanged.
The complete synthetic runtime test module passed 71 cases in each
CPU environment, without actual venue or credential activity.

| Verification artifact | SHA-256 |
| --- | --- |
| Prior isolated five-phase JUnit | `754eb4736074c921f4df2eafd2401f96d6387826827cc5af25cc7fef76ad1151` |
| Corrected source JUnit | `b7b31b19c9c27cd6d05df722bebd69e46e7a1ae6c134f8c0e4c5c6bc9601ee08` |
| Corrected locked JUnit | `113a15b47faaceabe5085f6c5e6286883c2455c97b007b4142ce26de150b0c58` |

## Document tape depth forecast and cross asset model interfaces

Document 21 public tape/depth forecasting, source-bound evaluation, fixed candidate, calibration and research replay interfaces with named inputs, output axes and units. Preserve executable ASTs. Enforce uniqueness of the maintained module inventory, now covering 528 distinct public interfaces across 59 modules.

The prior source failed 2 of 2 selected regressions. Source passed
all 125 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 118 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a5ce34a1ac9c55e6cd9964ee3b5a9fbf6f5741dd820bd1e74b8caf87f09df971` |
| Locked base JUnit | `b09fe96d675589f9e555cdd68087d5082ebc12c3421cf11d1f631dd6e144f6aa` |
| Installed base wheel JUnit | `54c16d06e8f47d501c2f9981e4b8e5bb3dcd76896868d5e92e95ca2eb4a88a0b` |
| Prior-source regression JUnit | `7ae9d597c9270b56a310aa8e533a824f5e1bc22422fcc045177c15b61bef88e9` |
| Source distribution | `8af64ef547da0517ecc6008670aa4849e43bc4a5d96eeaa43689373e04e9ea9d` |
| Wheel built from source distribution | `37fceb2291ee77e70f7c9a5e9a5d8180f5f0cd3e8a74cfea321b46f165f52bf4` |

## Reuse tape depth replay predictions and stream evaluation fingerprints

Reuse the admitted calibration direction prediction instead of executing it twice; select only the retained row and feature axes, and serialize the replayed signal policy once. Stream contiguous evaluation fingerprint bytes without a full payload copy. The synthetic replay digest f3a159e5a479f9be446516570c9a30ae6d663662518e7c5803494d7d9e007f47 is unchanged. On one million generated rows, exact fingerprint f61c6902cdcfa7ee78f2636defbf7c718092fa87e7212dcd2e3cc2b186e5e4ae retains six interleaved software-only samples: median 42.089 to 41.032 ms, traced peak 8,000,993 to 3,359 bytes. The test verifies one calibration and one evaluation direction inference.

The prior source failed 1 of 4 selected regressions. Source passed
all 125 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 118 supported cases without failures, skips or errors.
All 7 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d04298f86a09f9484a7db492ff9e0e1ef555cd515d3e51c9aba7e062c8f48661` |
| Locked base JUnit | `03d4e2f4bd998a27c5b46ca9f3e2de94317552aacf0c7a41cd96e67d6a6b4eac` |
| Installed base wheel JUnit | `6acdb1d2df48d17806192fc56bc3b3654699996030c67de58e9700ef997fa637` |
| Prior-source regression JUnit | `97f0ee83874938edd1fac43c6f05f46889727c40515f3831f253b62b496b9912` |
| Source distribution | `232502a77d5bc6b4cb837d1d546212d471530c3440963d28609ef748dca04b32` |
| Wheel built from source distribution | `369e4140cde3003e9061b3efa39c681e39106cfafc16aa4da8a87661dd98a4aa` |
| Synthetic replay and exact evaluation digest timing | `cfa130d38f5812f068cd45838e0c39d7c112be8f71ae4f540bf29abeb7496f25` |

## Vectorize exact cross asset ranks and admit aligned prediction metrics

Admit aligned native real prediction and observed vectors and exact finite float64 conversion, retaining explicit nonfinite prediction counts. Replace per-row Python ranking with stable zero-based average tie ranks. The ordinary synthetic metric digest cbcb9c8ed72379cf5abe7c5727250e575bdf7f1fbc620e63dbab4cc31b578526 is unchanged. Six interleaved synthetic software-only samples on 500,000 values retain exact unique ranks ba641f4a6cfd2184185ec5431467bc1a324cfab56faa60e405b05e02622aa763 (median 2713.811 to 67.856 ms; peak 12,001,112 to 16,501,255 bytes) and tied ranks 71b0cb4593894ab8b25bf996f0b63a607a9c231182666dea60fd343dd7cb5631 (median 934.457 to 59.544 ms; peak 12,001,096 to 16,533,943 bytes). The temporary-memory tradeoff is explicit.

The prior source failed 5 of 10 selected regressions. Source passed
all 131 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 118 supported cases without failures, skips or errors.
All 22 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `5971372eca026d1ed5b89ee4df23535ca99534748bf5038627c3775d0ec53436` |
| Locked base JUnit | `16fc38cab310bdc1cfdbefc59ee6a21efa94eb240c5a8e476fd0cd3d5e609c97` |
| Installed base wheel JUnit | `39db90cc35b137f4332d38c9e72bf0a2ed19f2b4eb99bdfd72603816a756c2e9` |
| Prior-source regression JUnit | `b0ade5e0fb68c62f26846883e30ce52a97e0dd4bd31b98641bb872ccdf5ac748` |
| Source distribution | `bc28188b242e75caf9aa5c0c629f4b25f34a6f81b3b8de5cfeaee9ac0487594e` |
| Wheel built from source distribution | `e6aa5a472597839852d168119c9aec53ff6bf5ab7a0ed9f0e2033d09018abfe4` |
| Synthetic rank and metric parity timing and memory | `86982d29d8add915fe327a7952c01a8a1eed8e941e80142c7986afef42f93ea0` |

## Admit cross asset calibration and replay populations exactly

Validate exact native role masks, aligned real prediction and observed target arrays, native symbol indexes, threshold and bootstrap controls. Cache finite fit-role rows and selected prediction arrays before identical per-symbol dot products. An ordinary synthetic replay retains digest 8b223ba652e13978a23c6f3a0d135fadd1d07be06ddeb91f8c21d7a253c3710e. On 900,000 generated rows, exact amplitude digest 3c541cb4c305e009a308cfc17477e8e4781322ffff2cd982827003f077f47844 retains six interleaved software-only samples: median 18.515 to 8.801 ms, traced peak 7,802,908 to 9,663,100 bytes. Preserve the empty-role result and original bootstrap arithmetic.

The prior source failed 13 of 14 selected regressions. Source passed
all 145 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 118 supported cases without failures, skips or errors.
All 36 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `990bccad82a22bb57daf35222c46911881f6c3d2dd45942bc2eda40a57be9077` |
| Locked base JUnit | `9203a230e4945cda46ce5b0f470a8d64896c2710bdb6e60e3fd7028aa92d4636` |
| Installed base wheel JUnit | `7a38532628d494376d81f32a19827cfcd222ab97ade63be47cb53ea48c32fdd4` |
| Prior-source regression JUnit | `1815102c2ec5ec0c608802e0c536255cbf7a4eeae69a09817bf9d60e83bf2002` |
| Source distribution | `db83064550d215d89fa5d51fd20ecd68ac5a5e9d243f408632e787facbbd9088` |
| Wheel built from source distribution | `a40b2a4c9824e2fb1d6ad03a525bb344cd4a12742474809422b15e1e7222bf07` |
| Synthetic calibration and replay parity timing and memory | `3222a04c09bf8c95cadbba0cdde66273534dfefe79a48d918d2a620b1630e5d8` |

## Document certified source and tape depth feature interfaces

Document 19 public source readers, source evidence, UTC role boundaries, causal dataset and slice interfaces, with precise clock units, output evidence and applicable errors. Preserve executable ASTs. The maintained static check now covers 547 distinct public interfaces across 61 modules.

The prior source failed 2 of 2 selected regressions. Source passed
all 149 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 120 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c815be9279ab63738bd9500cc5997140c355c2df11d71fe98020383ea76e8be8` |
| Locked base JUnit | `3e9a2ac3ec958ad2ee24a3167f9838035dcc09852ab79389d59ddc2076566c87` |
| Installed base wheel JUnit | `0042c0a8e142aef2efe39a035ac0e094e8a43d03cee698bd0c9a9f7c2e306a27` |
| Prior-source regression JUnit | `d67058fa8532add3bfd5206dc288ac97394983b5790d86b71be865747a0d6f30` |
| Source distribution | `c1b6d66c5e042ef839420acbb8b3b47ac2f2cac32f7d5d77267c2116e1e861d5` |
| Wheel built from source distribution | `ac2ccb1f1e0eaa1eb6b0a84e22a1948dbf3a98c923d590b27039a60f223ff584` |

## Admit exact native tape depth source and dataset controls

Reject coercive clock, symbol, depth policy and dataset sizing inputs before local warehouse access. Validate peer context interval before reading target evidence. Calculate source dates from exact UTC day arithmetic and require explicitly verified slice evidence. The normal synthetic warehouse, cache and feature-slice tests remain valid.

The prior source failed 16 of 17 selected regressions. Source passed
all 148 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 120 supported cases without failures, skips or errors.
All 43 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `cb06ce19b96d7b8815f633785a460fe89d695edc8934fd7d36fcf6e57393dc2c` |
| Locked base JUnit | `3a3470d04c6fd9467be7dff8531df77b38295ee65c7f447a5ddb0407714de0e3` |
| Installed base wheel JUnit | `0fd1069b1d7732f0ca958b441cfbe7e60f898a9b60a411922906b3a1196963c5` |
| Prior-source regression JUnit | `a430f84f3feaf3879f028158b04ddc58cbea09aebdc07853aae455c1acdae407` |
| Source distribution | `9599bddbc1ddd3612f4442d2084345b3254bacc56cae2f0c9561c5c0cc8cfe7f` |
| Wheel built from source distribution | `4104b9873b069b149b5d758fc902ee26bce31aace7b0dd8ea65665efebcfcd0d` |

## Stream canonical tape depth array evidence in bounded chunks

Share the fixed little-endian named-array payload writer between tape datasets and evaluation batches, retaining the original shape header, C-order values and canonical NaN bit policy. A dedicated parity test covers contiguous, noncontiguous, mixed-endian, empty and NaN-bearing arrays across chunk boundaries. The predecessor passed the five public parity assertions. On 500,000 generated rows and 20 features, fingerprint 697ba965a643a914445130eb8bef8bbb9a8370b15b830c823c436922f1a7e4f9 is unchanged; six interleaved software-only samples reduce median time 79.023 to 43.681 ms and traced allocation peak 80,002,921 to 1,314,840 bytes. The scoped private contract check now covers 19 functions in two numeric boundary modules.

The preceding implementation also passed the selected exact parity regression. Source passed
all 128 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 122 supported cases without failures, skips or errors.
All 26 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `0fd0d5d0490891cad0b2a0cd2214d8fdad3e1ff47f3766e276511f1866d5011d` |
| Locked base JUnit | `cc157c3775a475309973043841bb4628c6455eda13c8200308cb74acc8553d19` |
| Installed base wheel JUnit | `9aa48412c892f1cd1404058899dafa3cf734931668da9d9795e894d6ac68bf37` |
| Prior-source regression JUnit | `1d3cc0c5904a5a0d953f0746f326025fe91be0be214eee4402a9632a668f878d` |
| Source distribution | `78db6932017250160f5482e309eeb5ebd18f31a8112b09b1d17eb840c6ead6c5` |
| Wheel built from source distribution | `1f75ec6479b66cf4f3ef702cd64a8cf63e78b99a161b097157abe23e01d5c9c1` |
| Synthetic bounded canonical stream timing and memory | `0d18a1c7a837046fddbfdc73ff510adcedf3af981cebf4e8e17f6fe857039550` |

## Validate native tape depth training profiles and purged clocks

Reject coercive profile, seed, segment and split controls before model fitting; admit exact ordered decision times and aligned native label-exit clocks, and require explicitly verified source evidence. Ordinary synthetic held-forward replay and split evidence retain digest a64ee66a78ff7b1d9971cfd3178d71aab0151ee6bec8f2a5a9f4cd136579ee9e.

The prior source failed 14 of 14 selected regressions. Source passed
all 138 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 122 supported cases without failures, skips or errors.
All 20 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c7c61c1b2a29e562fbef71248a77c8f1b0412ba1ab3e8bd783d9f1105a5bc2be` |
| Locked base JUnit | `e3cf11f714c94847c986cc6fc210c5f763f1cc3c9e22fc5d8f49f2aa6ef842ca` |
| Installed base wheel JUnit | `b09381b61b09fe8c43ab3041aa8a8f308b947acdaf07c48b6e6d0774aaeeca6c` |
| Prior-source regression JUnit | `8e6a799b8fc93d676ec879c8c67baf6ca46bf8e81314b551c688a6109631be37` |
| Source distribution | `e3439bdc4ae265d677f4640c30a32c82f70f3052b242881a398e45067d8abdd6` |
| Wheel built from source distribution | `e4d4124583931ff318fa57063d02ec542a83dbbb69b8b8a1d0e4fb0bcc521cb6` |
| Synthetic tape training split and replay parity | `79b8e8c66309f55caa08310026b7293ee69de57a113f74ee0260a2a1484aa6e9` |

## Admit native tape depth artifact policy and metadata

Use strict JSON decoding and native scalar admission for persisted tape depth signal policies and their metadata. Reject bool, coercive numeric text, nonfinite/overflowing scalars and malformed structures before model reconstruction; require explicitly false execution authority. An unchanged generated artifact and held-forward replay retain exact digest 0104ca574990925219386f5fd8a208b4ba7c2757f1189d2f6284330d1730c274. Private numeric boundary coverage now includes 20 functions in two shared modules.

The prior source failed 7 of 7 selected regressions. Source passed
all 143 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 133 supported cases without failures, skips or errors.
All 43 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `bd52433557d2a08f3dd28ae4f5bc51c74f46679b7b90a3a54f3abfa6fa253743` |
| Locked base JUnit | `cdd88b4f1d8df5e3ce2e503a022d9e3803dd492dcc9f19cdebe2e60f09d612a9` |
| Installed base wheel JUnit | `49aa4d10c7f22a2ffa01ecc731cd3100452c1864b0a6be24808fdb9a1c7eb5d4` |
| Prior-source regression JUnit | `9626c7317d11a7cf6b5783f3f0bad7cdc183a9fa9267b49331fc0809651885e4` |
| Source distribution | `9548b296b074bec9c7f36a6255db8b022ffddcedab35f08550070134ab1f7f42` |
| Wheel built from source distribution | `411526eb5434b489b4ab0fb7c4c12d8863e3f0dbacd91397074cc23966e278b2` |
| Synthetic artifact and held-forward replay parity | `ee24eedc20d37ff4b1432c65e08d3b372b21d36658e8a06b0ef88755b55941de` |

## Consolidate native finite binary64 scalar admission

Consolidate identical native scalar admission across payoff specifications, impact-absorption pretraining and training, paired LightGBM and cross-asset calibration. Retain the payoff private import alias while removing duplicate implementations; use the shared tape-depth boundary helper. Static source and installed-wheel tests require one implementation. Generated CPU paired-model/calibration output retains digest 141d4f95e98347707ba98ce5d916a655744e4d50278fdcd22b3e609db4226965 and the cross-asset replay retains 8b223ba652e13978a23c6f3a0d135fadd1d07be06ddeb91f8c21d7a253c3710e. The maintained private contract inventory covers 19 functions after removing the redundant payoff definition.

The prior source failed 1 of 1 selected regressions. Source passed
all 353 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 145 supported cases without failures, skips or errors.
All 4 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `56098a1e8e97aba5a97c09bedd8c99a3f7055bf8b3f0a593cd5b6ead1ec832f0` |
| Locked base JUnit | `17e66f0480d3371e04c6aac38d5dde78fbd7b1a6a4116dbcd778529dc81f21a3` |
| Installed base wheel JUnit | `aec2d71e5d4e7a29fe648cbff0bf7919995912adab3ac8bfc2470dfc06e87747` |
| Prior-source regression JUnit | `dd3892c048df76a9462f102d263547c66a7476a66a4cbf0703e09545de0b4692` |
| Source distribution | `0b4d2c1a0cd0605c335987e601391637c8e57420b25fb7030102f22dac6f19a5` |
| Wheel built from source distribution | `4bc2e10e8b2b201b46d74f040067044cde568aafc5dfa8d11418ab40220024a1` |
| Synthetic paired-model and calibration parity | `38873530555be9363440c4c4cd5fd95a2beb29542fec80c9e141c8512bcae6c4` |
| Synthetic cross-asset replay parity | `ff76639a12c7fabb4c9bbdd12e2458c7a45bd1ee2bdb0b35c24674896c0d5137` |

## Align cross asset evaluation documentation with financial terminology

The exact CPU checkpoint exposed one authored docstring phrase that
violated the existing terminology audit. Replace that phrase with
threshold-selection simulations, without changing the executable AST,
validation or retained financial calculations. The exact source,
locked Python 3.11 and installed Python 3.14 base each passed all
91 selected shared contract tests. Check the entire authored
terminology surface as a publication preflight, not only Markdown.
The package comparison verified 639 application modules.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ddbc2c3f5ad6eb338b8e26639de4a9e9fe4d10f07f85371eaf1e169ddcc84588` |
| Locked base JUnit | `9acc043dd939a50819e52bef51a2293a3027e5da83e63e484df07f565794a503` |
| Installed base wheel JUnit | `bae2110186114491dbe2e527325b9ac3e6ae1e27593a6ed6dce4296113e1003c` |
| Source distribution | `2fdb16ec039037f7435dfdc14165d7d8ae13aa11c48e2d060b49706448df69e3` |
| Wheel built from source distribution | `1e53ba4e7201a5701afa2da961d757033611a9d7a5709291f6f1de3d4dbf302b` |

## Admit nested tape depth model and evaluation evidence before reconstruction

Require exact native research artifact training metadata, ensemble keys and iteration counts, strictly purged role clocks, consistent evaluation counts and finite native metrics before saving, loading or reconstructing a tape/depth forecast. Do not coerce native model text. Validate malformed evidence before any model reconstruction. The same generated artifact and held-forward replay retain exact digest 5c504168f5470eed8884057261387157fa5a64f312eb32a852c65071e1ee328a.

The prior source failed 1 of 1 selected regressions. Source passed
all 173 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 168 supported cases without failures, skips or errors.
All 20 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d99a9e1d16fc10d883eac32ac66c01c4998336ba92f64b0d067f34506770544f` |
| Locked base JUnit | `78d9fdb57e544d7fd85043100332f11e1d4588f277a36d7f5f9046786c8006aa` |
| Installed base wheel JUnit | `6921b02b36f324199b93b2bb2fa5cd0c1196dbc74f2a75a87e0013b1638cf5ec` |
| Prior-source regression JUnit | `08497e836c66305f67dd0786c7bd7bba1be966776eb7c127080b4fa2745d6b74` |
| Source distribution | `b8a4fb785259dd81ba93b8b4925b40abb782d974519a00065d9651e3c2904096` |
| Wheel built from source distribution | `fbf359b3b9fb28445c4c7d7adfe508d92bff7bd2759e69ec229c4684aab71b4c` |
| Synthetic software-only parity receipt | `62869a0a23481ea5b4239742332de52db589ab40b34679d48bbb8535aad5381b` |

## Consolidate stable average ranks across six model evaluators

Use one vectorized stable average-rank implementation across tape/depth, cross-asset, gross architecture, price discovery, epistemic and make/take evaluations. Preserve each schema's prior comparison dtype and zero- or one-based convention, including signed zero, ties and separate NaN positions. The maintained shared numeric boundary inventory covers 20 public and private functions. All six synthetic evaluation rank arrays retain digest 288de6ca03d9e426ff637cd3fdc28f570d7a2d5e4cce80528efaf45e81e19e1e. Three software-only samples per implementation on 500,000 generated tape rows: unique median 3752.670 to 71.024 ms, traced peak 8,001,000 to 16,501,255 bytes; tied median 1976.178 to 45.691 ms, traced peak 8,001,000 to 16,533,943 bytes. The temporary-memory tradeoff is explicit.

The prior source failed 16 of 16 selected regressions. Source passed
all 360 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 184 supported cases without failures, skips or errors.
All 30 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `489409a49b830be281d98e437b07c49c81083268e259628de9063846ceffef02` |
| Locked base JUnit | `abcb3f46d1e1ef4aa9931a90fa823dcd8582416a48e6b387f7ef5a93414ed8a0` |
| Installed base wheel JUnit | `d7c5f447c3d4bbe408141dd6f240950629a7b22a4d8fe9fe1a34ad8ca8c478a4` |
| Prior-source regression JUnit | `867ba18cb46f8659af1c1c0794b2e163ccc9227e52959db4e57d97e0f99a2f44` |
| Source distribution | `3613413e266d7970c0f0d35f66e71ca5ebfd406c65351a1f5c5dfb55246e3914` |
| Wheel built from source distribution | `5ebb14d5bd3450dd91e27099a82eaf1b59aba78067eac7c47a22bb6442bf37bd` |
| Synthetic software-only parity receipt | `8c60c1ee55a840667adcd7eaf0e0c0f2143b0405e786acda3708a0ff7a845a38` |

## Document depth stress price discovery evaluation and tape cache interfaces

Document 24 distinct public classifier, proper-score evaluation, resampling, probability, cache identity and transactional reuse interfaces with named arguments, output dimensions and units, and applicable errors. Preserve all executable ASTs. The maintained public contract inventory covers 571 distinct interfaces across 64 modules.

The prior source failed 3 of 3 selected regressions. Source passed
all 187 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 187 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed model modules were checked by exact installed bytes and location in the base wheel; the source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e82fd3565d34650a2ae3a8ba434bd7e31ba2de02fe8c53120383b7517ba3d2c4` |
| Locked base JUnit | `8144298e1a309262d25da1eec5faca705944f167564197dfb8f4809b159770e6` |
| Installed base wheel JUnit | `94cd42c1eba6bf94db2b29ff25928ba7fe235b40a22b672d480a85601073d9d4` |
| Prior-source regression JUnit | `521fbcea0e24442553ceb5350b0be3279d9dada0c8023eea78e54e41bc3e31f9` |
| Source distribution | `efc7703362ca26ddbb78205fda5cfb17013cb52e84b398541410f280e8e2c96f` |
| Wheel built from source distribution | `f87c366945f35bafb2ece00e5ad30b145851bbd13f3fee206b7926a4a9857972` |

## Admit exact source bound tape depth cache requests before storage

Share the registered native horizon, latency, cadence and snapshot age controls between feature builds and cache requests. Require exact verified source fingerprints, supported symbol and UTC clock bounds before warehouse access. Validate normalized dataset symbol and aligned native decision and label clocks before cache writes. Preserve ordinary transactional reconstruction and exact generated cache identity. A generated source-bound request retains exact cache key d1d02964e87d4d6bc00f961e80047129d061c689828d452efc02d41ed7ab1db2.

The prior source failed 2 of 2 selected regressions. Source passed
all 241 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 187 supported cases without failures, skips or errors.
All 35 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `14a6b89e609aa4dd0740c7bc0a041af16106ee5537b8a17712003e01aa126998` |
| Locked base JUnit | `c93e6ef999c29be8dd55ebf6567f7a1883a91bb6df1a089a584a9291923fefb1` |
| Installed base wheel JUnit | `60fc265c1acf3b3b5e6917c1a8adcfb62e630c5d21b244e476389975e75e6141` |
| Prior-source regression JUnit | `77514f91d8431626f46430ea7317c06a250c07a5eddc1e1f5f4d3a7bda0702f5` |
| Source distribution | `6d0d955f89b5c97b86a353ee8d515ff158ed10cd7876123ec94c9ff2a67bc3f7` |
| Wheel built from source distribution | `103b3469153d09cb17dc2b6d405d411d4f9c2bba182845db3163a0d099eab7fe` |
| Synthetic software-only parity receipt | `5033143cd38c831f1ada6ce963f33d34db7d54bfc35375a4e4b98765ce67cc91` |

## Admit depth stress states and row indexes before narrowing

Validate native integer sequences and arrays before casting state codes or row indexes. Reject fractional, masked, boolean and overflowing values; preserve original integer array dtype until its admitted storage conversion. Admit native real normalized probability matrices, finite positive smoothing and explicit conditional policy. Shared numeric boundary inventory now covers 21 public and private functions. The generated threshold, state transitions, proper scores, complete CPU model and prediction evidence retain exact digest 9330f7f9518e6eae8454858ff21456f79924e5838c5c8758993c06d227d0c247.

The prior source failed 18 of 22 selected regressions. Source passed
all 224 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 187 supported cases without failures, skips or errors.
All 18 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `7842b2ca05baba1ca3365050ba9ebdcb3188bf858748e71c2a972ac045e2b3d3` |
| Locked base JUnit | `176843a738469ffad3a57704d8013caef1e3b73974ff0ba3139364b6c65fbc0b` |
| Installed base wheel JUnit | `85367a0599c5d355e1fd3f2987796f0607d66bc8f0a75cd032b48030ddef56ca` |
| Prior-source regression JUnit | `84d6c248ed94457686aac60e46a2d524f645ffece4ab7357844a9485f24e10f1` |
| Source distribution | `8cfc7db05513f760f66b9c8ea6e008fb312e47ef84637608b5d6020f8acf7737` |
| Wheel built from source distribution | `8b805430cc53d772a753e3aa533dc173d1a70713ae0ea30fe89979dddb8d3792` |
| Synthetic software-only parity receipt | `b5196fd81a1854721c3ae86865ee44bc8eae9041e3f49bef3723c721497c246b` |

## Validate native depth stress training and serialized classifier evidence

Admit exact threshold and model evidence, lowercase digest, feature matrix and names, signed seed and iteration controls before training or reconstruction. Reject coercive fields, masked or invalid model arrays and malformed metadata without reaching native backend operations. Preserve ordinary research-only CPU classifier predictions and serialized-model identity. The generated threshold, state transitions, proper scores, complete CPU model and prediction evidence retain exact digest 9330f7f9518e6eae8454858ff21456f79924e5838c5c8758993c06d227d0c247.

The prior source failed 3 of 3 selected regressions. Source passed
all 227 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 187 supported cases without failures, skips or errors.
All 17 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `9ef8d293b001eb0eb310e90f92424dac3819668124bf60316e1874100a76df0c` |
| Locked base JUnit | `b4e357189db2331d7878bd1d4137bb61bc73db8c594b5f48423d499bd5552cbc` |
| Installed base wheel JUnit | `be10f1057a4d36626e0fb9f03c9e21d6be98aaf23cf9a1652012402e093ddad0` |
| Prior-source regression JUnit | `fae75c970e12977a965d3262c1c63039dcd8426af6b69dd8b5a6a37df709ac1a` |
| Source distribution | `2d9ed830512d773908984843695a8a35fa247592bf5a828981b0214669d2cac0` |
| Wheel built from source distribution | `0fb550c3ed2c5136726f1b3efb924e05d9501697863ec1fd588db93f2a2251a4` |
| Synthetic software-only parity receipt | `b5196fd81a1854721c3ae86865ee44bc8eae9041e3f49bef3723c721497c246b` |

## Share exact native lowercase digest admission across evidence modules

Consolidate identical lowercase native SHA-256 validation across tape/depth model and cache, depth stress, paired LightGBM and exact funding evidence. Retain private compatibility aliases and use a compiled full-string ASCII predicate. Extend the maintained shared boundary documentation check to strict JSON; it covers 28 public and private functions across three modules, including overlap with the public inventory. Do not change legacy normalization contracts. All 101,004 generated digest-admission outcomes retain exact identity 54b4fb256d19f24f29b643f1fdb6bafbcd19beca0f15f432dc0d92c86865e7de. Three software-only samples per implementation: cache median 242.139 to 100.497 ms, traced peak 110,090 to 110,896 bytes; depth median 234.885 to 101.949 ms, traced peak 110,090 to 110,896 bytes; paired median 242.272 to 106.199 ms, traced peak 110,090 to 110,896 bytes; funding median 150.623 to 100.252 ms, traced peak 110,960 to 110,896 bytes.

The prior source failed 11 of 11 selected regressions. Source passed
all 420 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 267 supported cases without failures, skips or errors.
All 9 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `9526ae0a1040df31bc07dc926b5a59ceb6d5b5d4bd72548a148c56ccea8394e5` |
| Locked base JUnit | `ed4b3808caade54d80a722b86441a678c139a6d95d52f48927674e9039b1a356` |
| Installed base wheel JUnit | `9d3557aaaca8e2868a7b92f289d4797fe6d19f6c75a3e019a237bd304b2416f7` |
| Prior-source regression JUnit | `5eb809e30f4ec12e640937fcda5c3aa189ea5ad116abad4ac587dcea37ed2f97` |
| Source distribution | `e38c519825a2c9607ed5d19bbd3daf085fc203284213ba4e244a3ff8ebed13a1` |
| Wheel built from source distribution | `e94ca1344f01840f058bf9e395bb5a590f6f50e6b162a285c11ab27024ca0b37` |
| Synthetic software-only parity receipt | `bb6fe192c4d4429ec6b4e92aafde8f8037a56e47eb9ad861a405027fb1d5b390` |

## Admit aligned tape depth forecast vectors before calibration and metrics

Require aligned native finite real forecast and observation vectors before calibration, classification and signal evaluation. Use exact float64 quantile-bound arithmetic for both actions and metrics, fixing inconsistent float32 boundary decisions. Reject mismatched decision-row populations and nonfinite derived metrics. Reuse admitted ordered bounds for the metric action masks rather than sorting and validating them twice. Preserve synthetic ordinary artifact replay. The same generated artifact and held-forward replay retain exact digest 322c68544ecc3b9b9f7526e7aec6984479b77185b032e6d568db57582dba98c9.

The prior source failed 12 of 12 selected regressions. Source passed
all 308 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 267 supported cases without failures, skips or errors.
All 27 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `979ab3a79d317b6548427bba6714e7717afa437ff4cdcfe1daf961c58380d839` |
| Locked base JUnit | `235b6976c431f0b4eaf2dfbd97598690c0d54a95d2833af8d1df29df6f7bf356` |
| Installed base wheel JUnit | `61f9bd7e7867aafa34859ee7e909e7722a9949db552f6067c4c87a43f0420a87` |
| Prior-source regression JUnit | `b260bdedbb226d0e214e502d22c40fadf43d610ad63ce8c883a0431ec0863e2e` |
| Source distribution | `7c570bd953fb9b6d339f6dbca2ddea043d8c04c81650c39d8633a83df23d4fb3` |
| Wheel built from source distribution | `bc8cf79dd4c0e7d9cd167ef4f52e5c812237153d5146d86c243539b6324b2193` |
| Synthetic software-only parity receipt | `876bd277f3cc9af3bdb5ccadde6424acd5d0f351088ee094ab58d6850a035ae9` |

## Consolidate canonical JSON evidence across ten model modules

Replace 14 duplicate canonical JSON text or digest implementations across ten active model, cache and evaluation modules with the common strict repository serialization. Retain historical private names and keyword signatures through explicit aliases or small documented forwarding functions. Check exact canonical payloads, Unicode, wide integers, negative zero and nonfinite rejection in source and enforce the shared implementation statically in the installed base wheel. Do not alter any retained artifact schema or original economic input. Generated canonical text and digest evidence across all ten modules retains exact identity 78ee7001d1fc031fb74dac8cdc4d973d900f8dc12dcdd769d51bc8e5ace313a9.

The prior source failed 10 of 10 selected regressions. Source passed
604 of 606 selected cases, with two unavailable DirectML skips;
Locked Python 3.11 and installed Python 3.14
base passed all 277 supported cases without failures, skips or errors.
All 18 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `1f0fb8111fd54932355f36b13aef8b4eaff7d142a7de785b75424b02644ac564` |
| Locked base JUnit | `ed87ec3efb0d617ad79a552b0924377e44654fe6fdd64c81da8a3a63d19ff8b7` |
| Installed base wheel JUnit | `fce8559c558a5786043a6695811d53ff159576b6fe927f7089af13df5d40c493` |
| Prior-source regression JUnit | `9e51b897f23173e8299a907752f84358f5e6aeb60b7986bc8d16d4ec3a8a958a` |
| Source distribution | `ea2cd982e23c9b2c6b7f76c5302203244f3c7a7ceaf175980b02c7d3efae4035` |
| Wheel built from source distribution | `47749becc5573ba51ccf4214ee1ba6102a0b7ee78c4d266c5a46e1eb59f40210` |
| Synthetic software-only parity receipt | `f597e4979ee94c41bfe2e75ef056a43ce41912b0622105b5e4b8e2453a5daf57` |

## Document price discovery data model and frozen specification interfaces

Document 23 distinct public price-discovery dataset, layer, split, calibration, model and frozen implementation interfaces with precise inputs, output units, population order and errors. Preserve executable ASTs and exact historical source identity. The maintained public contract inventory covers 594 distinct interfaces across 67 modules.

The prior source failed 3 of 3 selected regressions. Source passed
all 280 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 280 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed model modules were checked by exact installed bytes and location in the base wheel; the source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `68e36e75b84a84753c46aab2f781a2b77e18dadb9a87c1740c5ae8adf7c526ca` |
| Locked base JUnit | `3fb493fcd4d3ab0392335614c74f014061b10e96bcebf82be2bda5205371b986` |
| Installed base wheel JUnit | `687aad06bcd69ae1aa68873f5a365203cde73c0f1c7b20d4d51748ef06ff3570` |
| Prior-source regression JUnit | `54d318512263c645ca51f6e1429c3f171d9a747e67e7db711fb6b7cde6633c2c` |
| Source distribution | `9cfd6fd689e1b1a6d1e40c88b0e780f01b6f52d45228febb7535fa9f1a322b33` |
| Wheel built from source distribution | `9920098f0907083aeb44eb3a992fcdd8adbf627cd7fd975e679c8a1534cd9b28` |

## Share native price discovery binary forecast admission and proper scores

Admit aligned finite native binary outcomes and positive-class probabilities in [0,1] before clipping or calibration. Retain legitimate boolean outcome arrays and reject coercive or invalid probability arrays. Validate the fixed tuning population once before scalar temperature optimization, and compute per-row proper scores without a redundant aggregate log loss. Preserve exact generated ordinary calibration and metric outputs. Generated calibration, metrics and loss rows retain exact digest 8732637063b718c0cc84660499ee5ac033f931aa9be9dc395fc6f8aa46b5c56d. Three software-only samples per implementation on 100,000 generated rows: temperature median 66.379 to 67.543 ms, traced peak 4,808,072 to 4,808,192 bytes; metrics median 1032.058 to 1001.782 ms, traced peak 5,102,591 to 5,102,647 bytes.
The temperature samples do not establish a runtime speedup; the structural validation reuse and exact results are the qualification. Initial scratch-only failures were isolated to the absent read-only implementation artifact path; rerun with the exact retained file available. The final source receipt covers all selected cases.

The prior source failed 8 of 13 selected regressions. Source passed
all 302 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 280 supported cases without failures, skips or errors.
All 21 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `fd1efb0e4583005070a18d952b6f11e01199d331bc12248cb9b05e2d271901bb` |
| Locked base JUnit | `4bf799c8887019fcbe6a8c81a6af52f7223c88a9dcc01bcb9b7247bbeec677f6` |
| Installed base wheel JUnit | `ea539a96447341ecdcfe0937b09548f6d748ed8284eaf574d24ed13c5d631c66` |
| Prior-source regression JUnit | `b3b7b43158c316027760e2a0bff4c439bc31a46b71d044a7a278bccf09de380a` |
| Source distribution | `7455fe8f02389bb7ca348a1dbdf5107d8f0eb22bdee1ae1e23d26d424788735a` |
| Wheel built from source distribution | `ff5998324fe54ad923c79b83157488e5dcfe07c75b8df3d9b117cf9438f68bd7` |
| Synthetic software-only parity receipt | `7581f6404dd4b1bf1d986fd0f31e793cb81731a85b7a52c7ccb02dfb4a062452` |
| Initial incomplete scratch fixture JUnit | `d8ecb9695ee81c56011f6887bb8f847d548adecc1c3082418cc16c72ee49ff9a` |

## Retain the neutral standard library dependency boundary

The exact CPU suite identified one static allowlist assertion after the
shared JSON contract introduced the compiled lowercase SHA-256 predicate.
Python's standard-library `re` module supplies that fixed-format matcher.
Admit precisely `re` alongside the existing `hashlib`, `json`, and
`math` imports in the neutral dependency test. No local package dependency,
venue, account, model or native order adapter is admitted. Keep all other
neutral and authority import rules unchanged, and run the focused authority
architecture assertion during future publication preflights.

Only the static test and documentation changed; the prior qualified package
source inputs and its installed-wheel evidence are identical. Source and
locked Python 3.11 each passed all 56 selected strict JSON and authority
architecture cases.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a809437b38f87617b5c6356d9fc9382e78742f0054b03a94f5066a7cdbf0ea96` |
| Locked Python 3.11 JUnit | `9f4f4ae81a4914e2bc3c651ff3e2f2b6a92d2e55cbe79cb44e7e1d5e5498bd5a` |

## Admit native continuous price discovery forecasts and finite derived losses

Share exact aligned native real forecast admission between calibration, proper scores and rank association. Reject invalid or lossy vectors before arithmetic, preserve the one-row loss contract and constant-rank undefined result, reject nonfinite derived losses or model metrics. Avoid repeated admission in aggregate metrics and retain ordinary generated calibration and score identity. Generated continuous forecast calibration and metric evidence retains exact digest f775139467fa51876c7d6e33935e3d7fd53d99c310a33f8280f82dae2ed51f95. Three software-only samples per implementation on 100,000 generated rows: calibration median 0.736 to 0.815 ms, traced peak 1,601,461 to 1,602,192 bytes; metrics median 21.907 to 23.302 ms, traced peak 5,702,051 to 5,702,563 bytes.
The additional finite-arithmetic checks retain a modest measured cost; these samples do not establish a speedup.

The prior source failed 8 of 13 selected regressions. Source passed
all 315 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 280 supported cases without failures, skips or errors.
All 34 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `45bee539408c0bf0098b3938d61ab0d32c3d4e2541b31d30e7ce431f74f60c58` |
| Locked base JUnit | `7ee63f6301f94ee3cf06db73db838a143754d41365a4c2f4e32a121a08cdff54` |
| Installed base wheel JUnit | `1f8375dd93821bd6cc53999ba831b5a01df05d0fb2e0760fc8a83968588a23c1` |
| Prior-source regression JUnit | `3f66880131d9d9a8045897604828c101b9994f6affe0406a8706116ea0b5bfb5` |
| Source distribution | `108684eab898c3731bb551610eb7c689164da79d251c7c0c51b3152352d7768c` |
| Wheel built from source distribution | `233d85a38225e0ce5ebbff38d46f54e89bfeba1111612bbf0a2a4f3d031de21d` |
| Synthetic software-only parity receipt | `3ce9ec427b639fc8c6abab5209c32caebbc48194cfca781e4d0e85da5a276285` |

## Group exact UTC day metric populations in one ordered traversal

Admit native integer day identifiers and the correct binary or continuous forecast population before aggregation. Reuse contiguous chronological day slices without full-population masks; stably group unsorted days once and preserve within-day order. Omit undefined single-observation rank days and require native finite bootstrap values, exact draw counts and nonnegative seeds. Generated UTC-day grouped metric evidence retains exact digest 47d44b491787278156494c061b88a6af4d2886fca29a140d8b0cbe6d9ad188c8. Three software-only samples per implementation on 500,000 generated rows: shuffled_balanced median 108.950 to 40.702 ms, traced peak 5,001,367 to 8,503,055 bytes; shuffled_spearman median 265.072 to 154.019 ms, traced peak 5,001,367 to 8,503,055 bytes; sorted_balanced median 60.678 to 7.804 ms, traced peak 5,002,887 to 1,002,624 bytes; sorted_spearman median 195.680 to 120.567 ms, traced peak 5,001,367 to 502,743 bytes.
The stable unsorted path trades temporary sort storage for fewer full-population passes; the chronological path avoids that sort.

The prior source failed 14 of 16 selected regressions. Source passed
all 331 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 280 supported cases without failures, skips or errors.
All 29 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `47a1114114fc78427157cab20560d8c75327c59362fc0681297fceadea7346ad` |
| Locked base JUnit | `63ec5651fcc88da0e714e298b79e360658bb13e846495e361ded386e5b011b28` |
| Installed base wheel JUnit | `a838d906a1f28f1eb575414d72074bf2cc84af4d30a0639a89aa1b533bd486ee` |
| Prior-source regression JUnit | `d1b09855066e76f8b5b8f129e255a3464450b402c14d1aaf1d6e35dae60bd06a` |
| Source distribution | `e640097924a02f67ff3dbced0603ca503de158308760ae0c4762fc2195c22f91` |
| Wheel built from source distribution | `e64a7b467a1a63b5e25e5e35a4e831f33975aa798560a6292e76fd24584d48ea` |
| Synthetic software-only parity receipt | `e891ff1ef622db13bf2ffc588215100069b39c4659c21cefe14826c92556d721` |

## Document tape depth rolling screening and historical quote study interfaces

Document 26 distinct public fold-planning, prediction-table, screening/confirmation, local quote reconstruction and research-study interfaces with named arguments, exact units, output identities and error behavior. Preserve all executable ASTs and original evidence. The maintained public contract inventory covers 620 distinct interfaces across 72 modules.

The prior source failed 5 of 5 selected regressions. Source passed
all 285 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 285 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed model modules were checked by exact installed bytes and location in the base wheel; the source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `039704e8fd462f308d22a67258e1d1dc14593dafc2d8c2b6775ab893664f76b7` |
| Locked base JUnit | `d69a84fc1d729fe7595625a0bbcf5d7f594383509e78a3a95d846413821b82f6` |
| Installed base wheel JUnit | `5cbfaa63722e5a90af35de14bdb415ed7e483a2ac82689d05e7bc0feb40ab457` |
| Prior-source regression JUnit | `5f8a879bb5f37866456f6de0fff7ce1165e3b1225962c36cd3e8cef22a06af67` |
| Source distribution | `3dd045dc3f77dc9262d4a32c10be6cbe073229e58cdf1ed4ac71b4d251347c58` |
| Wheel built from source distribution | `5e3c876e474795a4db7c100a5b7847270e2363d57c35e27a0708e81330cb82a1` |

## Validate native tape depth calendar plans and complete warehouse requests

Share native target horizon, latency and cadence controls with feature building and caching. Admit exact UTC whole-second source clocks, calendar and fold budgets, supported native symbol sequences and their complete controls before warehouse access. Preserve original ordinary plan and coverage identities; enforce matching helper and public default controls. The ordinary generated symbol plan and coverage evidence retains exact identity f475923b994131cb4db9be4bad2305ca0fc9500a61a8871b1382de91199a9148.

The prior source failed 18 of 18 selected regressions. Source passed
all 359 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 285 supported cases without failures, skips or errors.
All 33 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f17eafc657e67f10beab74bcc5917f4ab6c9dc4613c70be771175716e17cce3a` |
| Locked base JUnit | `8e22f7c1256e0c23e19283a02c9baa0c4b488d88118d5bfec437e4393c20a95c` |
| Installed base wheel JUnit | `4b88ec831646c4fa81ffcb0f80ad9fda144fd10ab2737ed9a0866a5ee7aa2d9c` |
| Prior-source regression JUnit | `db1f73b464b279ffd9589533d8c5b4f43f43d7ff7bc74088671a4ca4c43a7d53` |
| Source distribution | `91d382448d95a1d02c004fd692b4b84e14d8dabca385d2241118d32141eb130d` |
| Wheel built from source distribution | `2dcfbd78f22ba634818cd1516540be2688533a1dabf7f90a1136faddf2306e65` |
| Synthetic software-only parity receipt | `c78227c3c311fd62ab6a3c934904d21672f49d2a8dec3e1e9c8eeb1763346421` |

## Admit tape depth run controls and protect prior output evidence before planning

Share registered model-profile admission between training and rolling planning. Validate native run switches, counts, timing, backend and locked winner fields before warehouse work or directory creation. Check prior local output evidence before planning and again before publication to retain competing evidence. Preserve ordinary generated plan configuration and identity. The ordinary generated plan-only run and persisted file evidence retains exact identity 4978dd5c4bfb865ea37818886073d98f32ee2b30f9260c0bf4554fda2d39d32f.

The prior source failed 24 of 26 selected regressions. Source passed
all 363 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 285 supported cases without failures, skips or errors.
All 61 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `bfaf45ae4ddf14a9b3dbc6c6a96296545c83862742a1a1cee19b942a2a6d8048` |
| Locked base JUnit | `6d3caa082e6c29ce037a472268dff40554e4436d82de28adc8742d3c7a37b944` |
| Installed base wheel JUnit | `c9220e65bb42a0996258af07ab7478cce0792f993241a02e4bfb1de0766924c3` |
| Prior-source regression JUnit | `546e8bc0736bc923b4c07123fbd262c06cea0e161ce4c659282e2d008806bf48` |
| Source distribution | `a7099ee08ab37925eea47d20283dd7a456041b5c03e15a6e86f33da63b3aca5a` |
| Wheel built from source distribution | `b502e8b6bd225cd3af43d811cf147b4d19df54dc2d1d9c4ac9cb6488c7522186` |
| Synthetic software-only parity receipt | `1b814c35d5de5c07a67b28cd80496818559a8e2ac7233c8e5e63d36935daf6ce` |

## Stream exact tape depth prediction tables with compact numeric columns

Validate native aligned clocks, observations, probabilities and fixed policy before creating output. Reuse constant policy text, retain exact deterministic gzip CSV bytes and use a unique same-directory temporary file. Read exact-width rows into compact typed numeric columns and compare policy fields as they arrive. Preserve the original file on failed local replacement. Generated deterministic compressed prediction table evidence retains exact digest f895436ad92e60d0d2d0d704a04f90c68039e917120e3baa109fc47d128975a4. Three software-only samples per implementation on 100,000 generated rows: read median 3105.611 to 2477.422 ms, traced peak 63,347,394 to 6,885,966 bytes; write median 8089.157 to 3561.790 ms, traced peak 2,271,727 to 2,275,281 bytes.

The prior source failed 12 of 13 selected regressions. Source passed
all 374 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 285 supported cases without failures, skips or errors.
All 43 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `8c205614fee1b3ad73db88fad26fbf77a9db6c526e334453d56a73bb3c4b8ae6` |
| Locked base JUnit | `cdb44485308a9bd2606098a4669d0e7c6dc3ebfd469719a26435bcd027359111` |
| Installed base wheel JUnit | `d0e4208b7cd8f2c1a6413b2b9d8d9e312d0a8b8f209cb7fa80e95c05ac4455eb` |
| Prior-source regression JUnit | `13bc508a7631258856db70c6d8bc9b7ce68e2e43d1d6790e9e2d082fd0465cd2` |
| Source distribution | `215f38d0856c9683bdfedcf4ee3508d511cb459e7def9a3f53f31fac76768b55` |
| Wheel built from source distribution | `b108463acf27fe72227366e45861f12f4773dda9139f910308c86f27dfc4dc1d` |
| Synthetic software-only parity receipt | `3608dc82a1798271d932c54cb3839abd51ac71f0293dcfa2890c268277d0a9eb` |

## Share strict local tape depth report decoding and canonical fingerprints

Use the common strict JSON parser for plan, resume, screening, study, execution-design and confirmation evidence. Reject duplicate and nonfinite numeric fields without changing retained file identities or size-limit diagnostics. Reuse canonical report digests and strict native lowercase digest validation while retaining original normal evidence schemas. The canonical generated report and original static design evidence retains exact identity cc809a98b7a84bb6715576a468f3849322206a6fdaf2c5b1bb2826d077cc55b8.

The prior source failed 6 of 6 selected regressions. Source passed
all 431 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 285 supported cases without failures, skips or errors.
All 43 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `5faa38227c31a243198e908a7af72ce702ecccd66272049f6489500e113480ce` |
| Locked base JUnit | `293270bb2823bb2f8de70e4620e2d970528e627ac00398e7d6af6b9db42ad782` |
| Installed base wheel JUnit | `8e3a927aa9c94ae143584aaa5276e9a85e09dd4632782481f2a8d0e6f328e934` |
| Prior-source regression JUnit | `c6cc10624a8bcac6c85a3121dbdff3c3f9bcdd09aa572a7a0949fcdb4ee73a11` |
| Source distribution | `1a718e49c296711bf1dc0f03bac0cc9c195e07095dcb844211b3478bf0cbf7a6` |
| Wheel built from source distribution | `46d34ab6a8cac41b3113416c2340e563796b0ff4714d5606ee309b33b7c5c4df` |
| Synthetic software-only parity receipt | `9023013d5a04889e3acba42da6391be2198b473af2e0080e3a1faf223957cedf` |

## Admit complete tape depth screening studies before output

Share supported symbol and compute request admission with the rolling evaluator. Validate exact study switches, calendar/count limits and every design candidate's registered native parameters before creating a destination. Do not silently coerce an unsupported design field. Compare resume configuration by canonical JSON identity, enforce native completed/total fold counts, and normalize compute requests consistently. Preserve ordinary offline plan identity. The ordinary generated screening study plan evidence retains exact identity fc40519d6b5586cb11b68455bca1721774110d9b81d116c839d79c4f8a1e061f.

The prior source failed 30 of 31 selected regressions. Source passed
all 470 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 285 supported cases without failures, skips or errors.
All 65 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d28ab4fd061e14c4536f114eea2ef7898712d038d29d0cde079c437dd8192ce2` |
| Locked base JUnit | `69af8aab027e5d38a62b8e579b99e466bb032b994dd51c5ef53f9d281fc428b5` |
| Installed base wheel JUnit | `9847f63e16eb032a692ee6b895bd379b1abb516a24da8ad69ca38962078016e1` |
| Prior-source regression JUnit | `e1b918754e2f037c3dc8069c8af0f988389be3cca359645165b439deb1dd8063` |
| Source distribution | `a19f346395164a0f94c9976749990114d64136285a51c83239da80f63fcce7bd` |
| Wheel built from source distribution | `206aa0a99c8c40be208439dff1edb32516ab3550fa9eef1894b9a1172a4cfe7a` |
| Synthetic software-only parity receipt | `ed06acd4accf47396797ff0ec331acf06681ed2ed1f0c2111deedd8e35ded7ec` |

## Validate exact tape depth fold populations before data or model access

Admit direct fold clock, profile, backend and bounded native row controls before build or prefetched-source access. Verify the complete native fold plan chronology, relative cadence, exact estimated dataset/evaluation counts and per-fold row budget. Validate the prefetched dataset's native control metadata before source verification. Preserve ordinary generated CPU fold artifacts and held-forward predictions with the training timestamp fixed in the synthetic parity harness. The ordinary generated CPU fold artifacts and predictions evidence retains exact identity 1053906e03c791105f7af6ffabe554e89dfc5c1240c7bade7b9420759db68cc5.

The prior source failed 29 of 32 selected regressions. Source passed
all 502 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 285 supported cases without failures, skips or errors.
All 26 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `cad4c764886a95069a1c11c9f1c929d9fb4d5425056c9c7c13879fcf37fc86ca` |
| Locked base JUnit | `1a010f6d7107c6b7808d454a4c1748f55e0e0a3af0c48116e13414c4e905ca87` |
| Installed base wheel JUnit | `18dea844ec2a8b66a16d00887fe36186f0c3975d5d57d44a4599a35b2fae07b2` |
| Prior-source regression JUnit | `ded07d5a8891e19d6b80a182d9ce476f0df9a3e300641837065feeb90d5671de` |
| Source distribution | `a39990bb8e7ea7d35fe8044532f9a140bd69a6ea5e1d59a249322105be605615` |
| Wheel built from source distribution | `310d448814489d22956a7233d228bb7f63c88397ec31304bb1417cc95dd15e92` |
| Synthetic software-only parity receipt | `c8978a0b492f1660b4c669132abc76ec5e92ea4dee86c4a1b466bfbfb19ed0a1` |

## Share exact tape depth build and slice causal source intervals

Share the exact integer entry-delay ceiling and causal warehouse prior-reference query between planning, feature builds and prefetched slices. Admit UTC coverage and derived interval bounds before querying a prior reference; require exact whole-second native warehouse source clocks and a retained reference within the requested historical bound. Preserve ordinary source and plan fingerprints. The ordinary generated causal source bounds and fold plan evidence retains exact identity ba0272e779db1a9a97646f7b558d0dab08241bbbe89d114b79956b57ec502038.

The prior source failed 13 of 13 selected regressions. Source passed
all 551 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 285 supported cases without failures, skips or errors.
All 31 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `5d542ae8d47ec8b79d9ba1f633ac0e20a8a4567faf046ace11291acbb21fc528` |
| Locked base JUnit | `579343f82fd9548db7cbbbb1ab083aaeddfa35d0fe7d5f1e8ad9c8f989a675fa` |
| Installed base wheel JUnit | `1858d36c6f988efd44c093fff7eb30bf511dd5a02abd9ef5e7f61ad378652c2c` |
| Prior-source regression JUnit | `3de54b10f495c5b0e97ecabb8e74cbed5f8f0ae1d373d33a6138176010c48da9` |
| Source distribution | `0ab6abeac18484e737e0dd2d70cef108fca61a335c2575bbc53ab4f6a83fe59e` |
| Wheel built from source distribution | `495981e8b89be09a51f37b696447082778f89adac32ea7ebc284a28f782e763f` |
| Synthetic software-only parity receipt | `26e7138743c8d6a893da0f4698b3bb0197eefe51e25c2cbbdbc2fff0cb040bc3` |

## Select exact experiment calendar windows with linear candidate indexing

Use the endpoint difference of a sorted unique date sequence to identify complete contiguous windows without repeated date-range scans. Select each non-overlapping candidate by its original space-filling key and deterministic hash tie-break using one minimum traversal, eliminating repeated linear index searches and full sorting. Handle calendar-end bounds without constructing an out-of-range date and reuse canonical JSON fingerprints. Preserve exact ordinary generated design and window identities. Generated deterministic experiment calendar window evidence retains exact digest 805253c470be232856d1412ad88d947c8f3d4e879c59c23ecb9a55133d475c01. Three software-only samples per implementation on 3,500 generated rows: calendar median 1417.903 to 500.444 ms, traced peak 1,431,099 to 822,192 bytes.

The prior source failed 2 of 2 selected regressions. Source passed
all 555 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 297 supported cases without failures, skips or errors.
All 8 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2988691a01aaa34a377175a8a587d4487e64bc98a927ede7f990b6260b405bc2` |
| Locked base JUnit | `d6852afeed206846c8f201dd26a3bed9fa2b4708982f9b7067fbf2c398cc708a` |
| Installed base wheel JUnit | `f9809e2a94689c063008af0570cc48bdb6ca577e9aa80aaf5a6b8175b08dec7f` |
| Prior-source regression JUnit | `6b7e423dd1bc269c709ebfac00c2c82fb503e11d4aee701a3ed13924d5ca7d56` |
| Source distribution | `9a9985be23fabbd339451990421896a57da591300c996932f6cb50d4345a0854` |
| Wheel built from source distribution | `1402c0e8c21df2489dc7b6df070b85f761628e72c0cbd8363a0bae4de3592416` |
| Synthetic software-only parity receipt | `ddc2d5b81a0e26854256e80a503d660975b56243463898264f680fcd5adcac76` |

## Document deterministic experiment design and stage interfaces

Document 19 distinct public experimental domain, candidate, calendar-window, historical metric, stage-decision and design verification interfaces with specific arguments, units, results and applicable errors. Preserve all executable ASTs. The maintained public contract inventory covers 639 distinct interfaces across 73 modules.

The prior source failed 1 of 1 selected regressions. Source passed
all 556 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 298 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed model modules were checked by exact installed bytes and location in the base wheel; the source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c6611f6f029d605c0145ed4385237942ac28a41378cb9bde4d59768a30744985` |
| Locked base JUnit | `8c6532b1b2c4bc4b45a4d74fae1b17a21547fb7c38b485f21af6ee5bb691d896` |
| Installed base wheel JUnit | `d7a730eaa051864049269fbb57e543a4f3574d9d44eabe0cc17bfb6dd07c318c` |
| Prior-source regression JUnit | `096b891155342759f1bdc39e5046a90699eef4769b640da9cb22db631276cd7c` |
| Source distribution | `08164c8abd1866236d9092d019492f98dcec4195da866af46b83c897cedda5a0` |
| Wheel built from source distribution | `5004899250edcbe0dc599c4bf4d8c05697bd2163b22b00db83d994f98cb7ecae` |

## Require native experiment design fields and domain identity

Validate native domain names, scales, bounds and scalar choices before sampling. Keep categorical native types distinct rather than relying on Python cross-type numeric equality. Require exact native sampling controls, calendar counts, serialized candidate indexes, domain shapes, trial counts and verified fingerprint fields before accepting experiment evidence. Preserve exact ordinary generated and serialized designs. The ordinary generated native experiment design evidence retains exact identity 9d9772cc3203764cbd051effa49aef1d15fcd272ec322f1f89a94d64e9f08390.

The prior source failed 39 of 41 selected regressions. Source passed
all 597 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 339 supported cases without failures, skips or errors.
All 56 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `35eb51fc771cd2b3ca9f67d723d5a0ebb5cf42ca99e0d7f825c1521514be8909` |
| Locked base JUnit | `e982e3f9ce314dafecc319531984beb59b1d358cb7478400de9a0f8eadbb6799` |
| Installed base wheel JUnit | `6aec6adb0cf0486f262f0a473d19056c6dd6c401ee4d72079f6079d2a7962e10` |
| Prior-source regression JUnit | `3230250d37e91480b134ee0952097c5e632931d907f892bb69aeeb6ca367cc82` |
| Source distribution | `4992c3679a8595593e7ff7244ca97100d98d083f05805ed4db80517c46c6607b` |
| Wheel built from source distribution | `09d5d8141027229822762631efb29feefca9d6543f1a8dee12c14e79e51980c2` |
| Synthetic software-only parity receipt | `059f164de4debd69199ad441b83ca6cfbbc379e09f5cbbd0cea88f59f519da19` |

## Admit finite native experiment stage gates and window metrics

Require registered non-terminal stage and window records, native verification fields, finite metrics, bounded native counts, exact candidate digest and nonnegative cumulative trial burden. Reject nonfinite aggregate or derived metrics before deterministic ranking; retain the deliberate no-loss factor sentinel. Use a set for survivor membership without changing order or ranking identity. The ordinary generated research stage decision evidence retains exact identity d4d1b8a838ffdcb293346c18d8291b8993c089f927a84ade92a185fcc3ba6688.

The prior source failed 26 of 36 selected regressions. Source passed
all 633 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 375 supported cases without failures, skips or errors.
All 40 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `869cc3e128b5beeeb60f925630cd32767f7d6a18c52e3b90551d95121fb087e1` |
| Locked base JUnit | `1cfe3dc76e15bc5402a1db95feb17fada72b712f33dc2627ab4c137466159fad` |
| Installed base wheel JUnit | `8d6914c22804d9300ade9d3c1c1ae26e86d8a7e1007b99e3e8490e04be907791` |
| Prior-source regression JUnit | `40bf272b6e2d8dd12123008cebec78ed7a6a4ac2ae032385a3a1d736293634f4` |
| Source distribution | `e5f698718489e9a35f6f906b20995ecc2b4284eb38ae1ab7f54c8eb3484001c0` |
| Wheel built from source distribution | `68b88fd9715fc31194198a01dd5f5e35d5be613629177981e42bee73db5c983e` |
| Synthetic software-only parity receipt | `35afebcbec94d90e3fe4e430b1ad12782df83b154c5ad904be5896647b0ca2dd` |

## Decode native experiment sample coordinates without overflow

Validate finite native sample coordinates before deterministic clamping. Preserve ordinary linear and logarithmic interpolation while using bounded endpoint weighting for extreme finite float ranges, separate logarithmic endpoint differences for overflowing ratios, and exact integer ratios for otherwise unrepresentable integer grids. Reject domains with no representable floating sample. Preserve ordinary generated design identity. The ordinary generated experiment sampling evidence retains exact identity 9d9772cc3203764cbd051effa49aef1d15fcd272ec322f1f89a94d64e9f08390.

The prior source failed 8 of 8 selected regressions. Source passed
all 642 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 384 supported cases without failures, skips or errors.
All 38 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `613b81f952347ecf6c3fd1a1be27e2080fa5b07017c1bf88564a196a250f3329` |
| Locked base JUnit | `c699bab4a7e2a1d34bbbd60943bdd95f6457995a0e8ff78452db09e1898aed1c` |
| Installed base wheel JUnit | `669db438c3601aa7efbe3a0b0a8ef0b66f6c393134a4751c9b5a4d15681b02b5` |
| Prior-source regression JUnit | `4efd58d13d8cc4e4b56bc9bb17c77170234fe431f0623b38134dba8c28163a39` |
| Source distribution | `dfe351a3ab4e609e45ed17a6a775b55075a7c9dbeed3209e838c91cc7aa4ac3a` |
| Wheel built from source distribution | `fa6b18ea04a6e0a3a5577447c87c913834be90a01c7a62bcf92787bd4898f71c` |
| Synthetic software-only parity receipt | `059f164de4debd69199ad441b83ca6cfbbc379e09f5cbbd0cea88f59f519da19` |

## Preserve prior tape depth study evidence during resume qualification

Reject occupied local study destinations before a fresh plan or run. On resume, verify every existing candidate report and its exact configuration before publishing a new status. Keep only compact status and file-digest receipts, then recheck the original file identity at reuse. Reject competing evidence without replacing it and preserve ordinary plan and completed-resume behavior. The ordinary generated screening study plan evidence retains exact identity 85bff80591f9b88208c2ebc1a6c6ece21eaf0b00ce37b86fedb402a7a44818df.

The prior source failed 3 of 3 selected regressions. Source passed
all 644 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 384 supported cases without failures, skips or errors.
All 35 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `9ec0411a15ce449eeea42225fbfc1d88e2d397a461a5c9c4e245fcabc209a643` |
| Locked base JUnit | `28b465e36511f8b3e99e40b0036c9c023e8f0106521b6371eee050842690cfc4` |
| Installed base wheel JUnit | `1a591d856be89ba1eb49385b7b9e5e053658398817e21c2ffe1723a278452eca` |
| Prior-source regression JUnit | `435187ebbdf74d83da29208c1c6f8963c6de0d66167daaaa5262e53d24a411e6` |
| Source distribution | `d288dc7614ff660ac39a9f7044fc4f86b539abfa88d810f4c827655031332a3c` |
| Wheel built from source distribution | `dbe3c2eb1769856f14118e235d98d802e25af813536e781eba9d60ecd8df637b` |
| Synthetic software-only parity receipt | `c8f53b0ad61f8e1037c058db66c9bd31a9da8fe9233de4618561b0bc031ca360` |

## Admit exact native price discovery dataset and calendar evidence

Verify every native array dtype and shape before numeric comparison or fingerprinting, including boolean label masks, finite feature values, exact UTC clocks, ordered daily/monthly identities, development-only month bounds and native population counts. Require exact native bundle identities and explicit false authority flags. Reject rehashed inconsistent inputs and retain ordinary generated dataset and bundle digests. The ordinary generated source-bound symbol and bundle evidence retains exact identity 01a041a4e0653cadee9e1119327e232ba69264a342aa9427f4da1fe86e953a13.

The prior source failed 24 of 26 selected regressions. Source passed
all 488 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 388 supported cases without failures, skips or errors.
All 15 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `4e648123c63c9ddcdcec347c31d0ff3a1cf7c00df4e1889db4e293c88db489ad` |
| Locked base JUnit | `4b78848a398d3bf7d7e1cb491a0fb13fd1cce7c26573c4b997448ccde23c6e70` |
| Installed base wheel JUnit | `fcf0cd87e01d662dec6dab216d84521a14b4ddf358ee8be92d8c1ff35e8c84a8` |
| Prior-source regression JUnit | `359192d7547302eddd03ad936fc1263733a9ff7a61cad5f6bc7c601cc4f91659` |
| Source distribution | `2bb2de985df62cf67838c6c6bb4cc43f81334c917512f67873215c51612d1df7` |
| Wheel built from source distribution | `ff68ca74749c85348730beb52d8dfc1e6b90cfee7690d0a0344af99f5bc70521` |
| Synthetic software-only parity receipt | `0f198dc7bc22f37259c95bbcc8fc8811679477543ae992c34098bbcbbfe617aa` |

## Admit complete native price discovery day inputs before feature work

Require a canonical native UTC-day identifier and all six registered native flow stream populations before calculating any feature matrix. Validate the exact full-day shapes and uint32 or float64 field dtypes, rejecting masked or coercive arrays. Share registered field dtypes with the corpus loader and preserve ordinary generated feature and label bytes. The ordinary generated causal day features and targets evidence retains exact identity b3e2b71fb06c3163eb462498788d25ae1d6fd6c3bc4f92f233e005cf58cb3a5c.

The prior source failed 10 of 12 selected regressions. Source passed
all 501 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 388 supported cases without failures, skips or errors.
All 15 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `cf8b58dded9dcff6385147786c9103414df462944e75e43c0195d2658d75ebe0` |
| Locked base JUnit | `d5aa93110f0c5cefcbee5abc09c74d425a64dac544a99b6938dc75669a39bb56` |
| Installed base wheel JUnit | `ff47a081af95d294b711c9f07843c8101e4db2a1efa638e6fe4e17a3a250db3e` |
| Prior-source regression JUnit | `e4b4c4964222fe4a664c69fefd45e31f7cb90082ad1f680ca65809c94d25e855` |
| Source distribution | `617d48eb4e61f3c7043eefc0109a5dfb240ed0b52f6d244a28725a10e7bda74b` |
| Wheel built from source distribution | `d358c726d3ef7177170502ca1d8e62c72dbcc9911c5d35e9d759c8d58b0188f5` |
| Synthetic software-only parity receipt | `b9fc2ce20ad427b73fbef0118f65578678ef47dca03fc52bf314a39456c90343` |

## Read exact ordered price discovery corpus columns without coercion

Require the entire returned corpus column set, native row shapes and exact symbol order, complete UTC-day clocks and registered field dtypes. Preserve nullable OHLC values as NaN while rejecting missing required counts, clocks or volumes. Reuse ordered native slices rather than repeatedly allocating a boolean-selection copy, preserving ordinary generated source values. The ordinary generated full-day corpus columns evidence retains exact identity ec10c3ba3b0e19cfcb79af3586dcbb29acbbe008f91e7c6f31b284ff77357fd1.

The prior source failed 10 of 10 selected regressions. Source passed
all 511 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 388 supported cases without failures, skips or errors.
All 22 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `789c2a70465732edb6a423ece3f2353933311ae63e1a418d97c3cfe69b9d0561` |
| Locked base JUnit | `122e2b15af2cc36c3dacc0c7753d7ab7d95bdfd3ab561021cc084ffc4db090ac` |
| Installed base wheel JUnit | `fa745eb73fa7c78aa3f8dda0bfecbe0cbb8e3de60e07887916d9916334a1a70b` |
| Prior-source regression JUnit | `1cfa5933de379698f8f294fa3400481515a0a7eff2c7b95975154a5056774045` |
| Source distribution | `c8d9e0654b58fff89ad859fae7fce636a1878280b6e026c0750baf774b35a245` |
| Wheel built from source distribution | `d5beb6f22f6779c9714c468b0e0adcc9118c3213c1fc84952a6227808202602d` |
| Synthetic software-only parity receipt | `861a5ba89b6779e83f761c32b3b0ca4d472a79732d2228609102dd1dde0ac605` |

## Stream canonical flow and price discovery array identities in bounded chunks

Consolidate the frozen little-endian dtype-and-size header and canonical NaN normalization across flow and dataset identities. Reuse the existing bounded little-endian payload traversal with its alternate named-shape header unchanged. Verify C-order, endian, scalar, empty, signed-zero and NaN bit identities; the shared boundary documentation inventory now covers 30 public and private functions. Generated canonical flow and dataset array stream evidence retains exact digest 004fcd070b56dde058b05c708c2a86a09404dcbbfe9b8aed631b52b43b8cd6f1. Three software-only samples per implementation on 4,000,000 generated rows: dataset median 18.961 to 11.505 ms, traced peak 20,000,748 to 1,312,541 bytes; flow median 12.583 to 10.725 ms, traced peak 20,000,732 to 1,312,432 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 512 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 389 supported cases without failures, skips or errors.
All 10 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `810f40451c2807cb500560b5488aed170c53ea8a6419cb6e86ef6a30a32afffe` |
| Locked base JUnit | `238bbf02228a4382c4e422a9eedd49548d9fdb2df8d659155c8905bf77ec0633` |
| Installed base wheel JUnit | `4bf98584d79bc9cb74ed9b6407304943e621ebd44faac00d3044051d6d8dca5a` |
| Prior-source regression JUnit | `c01cacbe30dc38d04bf0f2ddd251f7731fc8c01e004591a937f567a8727e5625` |
| Source distribution | `6d96b47f14e911f6626e2bd2a85ef9981723231a17a8ed050175b5375545ffe3` |
| Wheel built from source distribution | `380357d78d6feb305867952da3cfa5cca078f14311e555de2e0d2d664a1a755d` |
| Synthetic software-only parity receipt | `777144a10292a07cc60e54b0410f32a730b61db7c02ce242ca2ff165b629c7fa` |

## Bound development panel assembly and release consumed feature fragments

Admit exact native month and period identities and the complete ordered 66-month development calendar before source reads; do not consume holdout partitions. Enforce the registered feature memory budget during accumulation, release daily fragments after each symbol is assembled and validate each completed symbol once through the final bundle. Preserve ordinary generated panel identities. Generated synthetic development-only dataset panel evidence retains exact digest 66fd817ff01a82f9b7f8bb4152860b07258565b7c75ca792c9ed2efdee7bbee9. Three software-only samples per implementation on 19,800 generated rows: bundle median 110.958 to 196.357 ms, traced peak 59,825,496 to 38,534,544 bytes.

The prior source failed 13 of 13 selected regressions. Source passed
all 525 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 389 supported cases without failures, skips or errors.
All 35 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `8ee626a9dc51d46bad47a12d641dd0d181568449c9e35277e5256195c5809a07` |
| Locked base JUnit | `d8f5d7e363fbb3514770a7789e738bb983f7434c2f99b014535ed7f92a253f90` |
| Installed base wheel JUnit | `38a635c7e4b7f87580d2fe6d6466c1a4cc41dce8049fdf4db056ecb3e66c0827` |
| Prior-source regression JUnit | `900dafb8a5f91f34c804e032c3c131e79c198b6abd90adff1cd52e479953f0f1` |
| Source distribution | `c39d4d3880bbd79242f471c2f00f9803562314e993c636523faed4768e3332b5` |
| Wheel built from source distribution | `4d56d7d261cec89b17ce2699889e370c6111931dba14c312cfef3b1b5d99def3` |
| Synthetic software-only parity receipt | `c107ee4f8009bf6760e51ec2a39435be50f27ee872dd6191834aeef8d53a6d3d` |

## Require exact frozen price discovery implementation evidence and cached layer names

Admit native digest and UTC freeze fields, strict JSON and the exact canonical serialized identity instead of permissive numeric equality. Reuse immutable registered feature-name tuples after native layer admission; maintain the original static implementation, all names and nested layer widths byte-for-byte. Generated frozen feature layer names and implementation evidence retains exact digest 87cbb0fe1c83688498e91a0cdbd8ac7ad746b5e77196aef5cff17a8b6bd10bf8. Three software-only samples per implementation on 4,000 generated rows: layer_names median 1128.663 to 3.373 ms, traced peak 91,942 to 159 bytes.

The prior source failed 2 of 2 selected regressions. Source passed
all 527 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 391 supported cases without failures, skips or errors.
All 25 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `bb713c2e09d85d2953804441bfd76733de398d9d92fab4ecf6efd20a4b8d5f5d` |
| Locked base JUnit | `9edcdcdb0968e491c344f6dfe1d3904ca51b710508a291a2d3eb6bc7ce24053d` |
| Installed base wheel JUnit | `abca3baf81c07fb28a9fd3908685e156aaede3e2960cceb4d6dde38ae99e97b5` |
| Prior-source regression JUnit | `37e3cff563c79a54cd6b59585329b93fb11294831004fb50068843965329bd9b` |
| Source distribution | `fc5c33564dcdad8abafceeb5d22c4371786295472a186da10344b5c6959a02c6` |
| Wheel built from source distribution | `c1100acacb1ab6161cd4d1fc69260e977f7ff8a9d8081d4068cb56ea64f6c730` |
| Synthetic software-only parity receipt | `35717b006d3eaf5aab0591f54a3dab52a098f33ad385e0400aaa2da6f7a22a8e` |

## Admit exact native price discovery fold and chronological role indexes

Share the canonical month parser between dataset and model contracts. Admit native fold fields, frozen horizon, complete source record type and immutable ordered role arrays. Validate both primary and stress separation from tuning; reject coercive or overlapping inputs before expensive dataset scans. Preserve exact ordinary chronological role indexes. The ordinary generated chronological role populations evidence retains exact identity 1f879e2e09a6a51fd0be8decc9dff8921e807d0e53a786dd9110c2111878da39.

The prior source failed 10 of 14 selected regressions. Source passed
all 541 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 391 supported cases without failures, skips or errors.
All 16 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b4368e3548965d474184fd5b0f6f9a5fbb55a72830a1d490442d78bf9ebebb6a` |
| Locked base JUnit | `f570f65d6d7454cc0a28a1055c65925e0010e2747a3f3333730cf942c0bf4456` |
| Installed base wheel JUnit | `29805fd046fa1160635edb4677fb8534df220371cf60663dd00a0e3e3527d309` |
| Prior-source regression JUnit | `c54032cf6c1891aecadcc5ecc5eca13ee6eaa16b005a8713522398289ba60f20` |
| Source distribution | `1417b72f6b88eb65781665fa52ea84825949336208335792766c2ff5fcda1349` |
| Wheel built from source distribution | `035e2bebce6ee5e670d88177b4580ca4912c0f3f9d5e8af614b457783ec99043` |
| Synthetic software-only parity receipt | `8a5c798cb2c889e1abd2a33a541b412baf1b0f8bf2631a25766c40d94d00b434` |

## Require native price discovery prediction metadata and exact calibration evidence

Admit exact native count, metric, backend, digest and authority fields before prediction fingerprints. Verify immutable native vectors, UTC alignment, prevalence consistency and the retained calibration improvement or genuine identity calibration. Admit complete ordered prediction-run populations with unique registered layers before block traversal. Preserve ordinary generated prediction identities. The ordinary generated prediction runs and blocks evidence retains exact identity b6f25782117415d1b46104eef43d65f688e7c9166802e1cb86688f891dff8226.

The prior source failed 28 of 28 selected regressions. Source passed
all 569 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 391 supported cases without failures, skips or errors.
All 11 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `315af966e253bbd537ac1f8569758c44c711883bc32e066799dd20d10be42aef` |
| Locked base JUnit | `b065648afc7eaa7c789348a456cdd80f4cb065530f51cafa8512aa41ead74548` |
| Installed base wheel JUnit | `d37360c3496941a7d0466de1f1c27454b535f4f792e9baa043a6b2c6d2972c82` |
| Prior-source regression JUnit | `45eac4a8ee082d490f77b32f0ef677a74acfa8738606a055bf6b73efc8889884` |
| Source distribution | `64279610529324c4bf9cdbe1dee35cf1d9b1446d5b43a5e4878038b051c3b78a` |
| Wheel built from source distribution | `5075efd20f1adf9467786aa5bbb5e0ea58183987a0fe94641c9b599d22ac74ef` |
| Synthetic software-only parity receipt | `139a54ff55429f55877afdd07350c60d4ab1505a170503cdb8ac8de1b968de8a` |

## Share frozen price discovery model parameters and admit fit controls before backend work

Use one registered native parameter identity and seed across implementation generation and CPU/accelerator fitting. Admit exact feature layers, heads, backend evidence and model parameters before role hashing or native model work; preflight full run controls before bundle validation or backend resolution. Reuse the admitted training target and positive mask rather than gathering the same population twice. Preserve ordinary generated CPU model and prediction identities. The ordinary generated CPU model and prediction blocks evidence retains exact identity 9dd0bc20324bfcc9fe314e0dd81f527e0ed6dc772bc359fc889d554d68b42f12.

The prior source failed 18 of 18 selected regressions. Source passed
all 589 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 391 supported cases without failures, skips or errors.
All 46 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `6b58a55642c970e507e5b2a361b6cf5df2dcb175bc2095bd8cf8173b0f36ae14` |
| Locked base JUnit | `dfe5c0b07dbf3def5193465805939ae68e8bdda68a25ed3896591ba7fdafd1e7` |
| Installed base wheel JUnit | `f7acaaec433be56809cfc3dfe2ff4b104727c3854bae915f1b2492027fdf1b51` |
| Prior-source regression JUnit | `92e8ffea21ad817c19be8ebb0a7c19047c733aeba080883c7242a104cc273698` |
| Source distribution | `c6d6f90bc8da5e0b3dd63c1d829f9df0addc66313836a7c5a431e65d64abd7f5` |
| Wheel built from source distribution | `45b6375506a02e1527f5e139045deb97caa1b372ba2a2cf9352c6e3d4633d8f6` |
| Synthetic software-only parity receipt | `e996b1db2a1ffc4e90808fd20e214db701fe629fd6c922ed6b9cfabf4c3fe593` |

## Reuse admitted price discovery loss populations for pooled and fold reports

Reuse admitted binary and continuous primary loss vectors across pooled metrics and exact chronological fold slices without changing baseline or stress populations. Generated pooled and fold report evidence retains exact digest 1ea0667893346d1b918d4a2ba2d47caf3f47563fa8bcc9000805356aab551b4e. Three software-only samples per implementation on 8,640 generated rows: report median 451.357 to 377.154 ms, traced peak 1,209,994 to 1,210,270 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 584 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 391 supported cases without failures, skips or errors.
All 17 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c838a67f895fcfe81dc07d323f4617b899b1ea04c4470ac8c43978fe5da63715` |
| Locked base JUnit | `345c7abfb50911506a1043e5018315dc27df7aef7e565e80d6a24e166f230357` |
| Installed base wheel JUnit | `9e95c6e3919127b71b8b718e194c3f16151475c6f94a42eb377a8b8c2508123f` |
| Prior-source regression JUnit | `073e6421492bc6e0efc7b7dc2c32cd30d7f0412bc3c0e5e88625a7cde3f4df51` |
| Source distribution | `1178f50465f910e770a5e5fd85e6fd21db6878dd173c87f48b0994a41521c4b2` |
| Wheel built from source distribution | `f1e60e8689e85640e90f617852058b1755d06f85d25811a922b1414deef58adb` |
| Synthetic software-only parity receipt | `93506b5dc28e2e9e35154507c963b9b41751989872170478b2335e632ac335d2` |

## Share binary UTC-day confusion populations in one traversal

Derive exact binary confusion counts from one intersection and native population counts. Reuse chronological day segments across balanced accuracy and Matthews reports while preserving separate undefined populations. Generated binary UTC-day metric evidence retains exact digest 7464f4f68e1fab10cf3393900ee71ad41d24d675b2ec3abfdc718ea818a40c5f. Three software-only samples per implementation on 500,000 generated rows: day_pair median 73.915 to 33.698 ms, traced peak 6,506,431 to 6,502,527 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 585 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 391 supported cases without failures, skips or errors.
All 46 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d3865c15e00ead906c8926bef5f7bfbf175bd0e6a61818a671ca2c889ca83af3` |
| Locked base JUnit | `a4a0212448a59d9722e6cd40849185dd6524f955655cd054f94d25286fba5fed` |
| Installed base wheel JUnit | `2b4b1e9d5b400c9772ee7ca9d791d5e4530e6a7cabd05dce3e0e6bb6ea8d8c0f` |
| Prior-source regression JUnit | `8d964a936a88f73f8aacc66e748965a9b6ec24ad74ac2007640851313c70f27a` |
| Source distribution | `6b04441e97f05661337eda2528aa8a870af59841caa1f70f80209150348511da` |
| Wheel built from source distribution | `4c40775147fde58edfaba52c9127b94d6d58125475ecdd727551abc6035105be` |
| Synthetic software-only parity receipt | `afdd9465e624eac9c63dff70fd4d4e0fb4c49e38cb899e5583001305568fef34` |

## Compute tied average precision using exact sequential group accumulation

Use stable descending tie groups, local reductions and sequential precision accumulation to preserve the original ordered floating-point arithmetic and exact ordinary average precision. Generated exact tied average precision evidence retains exact digest b154acd3fe11a54c6949d7570219e137704eaeb4fde63d550904cca399a14353. Three software-only samples per implementation on 100,000 generated rows: unique median 900.688 to 13.857 ms, traced peak 2,400,909 to 8,001,991 bytes; tied median 236.957 to 6.262 ms, traced peak 3,202,202 to 3,301,947 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 586 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 391 supported cases without failures, skips or errors.
All 7 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `7f70a4fa3f574ed3d8633d337ab5dcb79995c23964ba75f3557c6f4a1ab64cf9` |
| Locked base JUnit | `62d131b5f8c7e1d4041ffc0d7e92f9a53b585813001b5e299aa1f9dd613dd9f5` |
| Installed base wheel JUnit | `cc9af455b00f53366cdce9dafe685bf60909ecb0af396ee604b323553be1b8b0` |
| Prior-source regression JUnit | `1b14124b15aa95ca13e7312858125486538b8bdd0b696a633cdf9c9c39fb6993` |
| Source distribution | `728f1c0e9ad340f57625a985d28c89ec67b5bef49c0d9ff98860ad3c964d0900` |
| Wheel built from source distribution | `005803a2b8ac83998381fbd18c35d4a0db96b4088e978dce6b2ed79b34763159` |
| Synthetic software-only parity receipt | `b45473db2917297d9cd00f6b5800a72fd4070e2f7889e45bd08f80379a6c4187` |

## Admit exact native price discovery corpus and evaluation controls

Require exact native certificate counts, frozen date and digest identities, and registered evaluation controls before prediction hashing. Reject malformed canonical metadata without reading any original source data. The generated evaluation and corpus admission evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

The prior source failed 14 of 19 selected regressions. Source passed
all 605 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 391 supported cases without failures, skips or errors.
All 19 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `aacfed7323bbc9e232326d08f44e498511288aac2161f6e7fe226dca6172f331` |
| Locked base JUnit | `cd851de90260e660493954ccf7eb19f625766622a8728da2693404e90eb94159` |
| Installed base wheel JUnit | `5401a25f430e0b655108341bde2ca0b6f9ec65255d4ca28a31cd748ec072cf7f` |
| Prior-source regression JUnit | `c646cbd413cea655f4691aa6c44cb4cab78c30de3d342e2b2442626747ea9dae` |
| Source distribution | `e91db9774ac9b8d3b4320a307b285814f3f256595efeca6dcb799c3db73f64ad` |
| Wheel built from source distribution | `333f8232ed910062c4ab201553eeed4293d9106ea62dda6582b55e1d4bf910b4` |
| Synthetic software-only parity receipt | `8df700cf41a5fa538b4bc9cca720ca056326943fe1195a78fff701c0c7c66f35` |

## Recompute price discovery report consistency and frozen gate identities

Validate native report metadata, ordered model, layer, component and comparison populations, cross-bound counts, retained calibration evidence, adjusted probabilities and the frozen gate decision. This verifies internal consistency, not independent reconstruction of raw prediction populations. The complete generated evaluation report and gate evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

The prior source failed 19 of 22 selected regressions. Source passed
all 628 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 391 supported cases without failures, skips or errors.
All 130 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a1a4b010b2e884578c84e610231f592f89b3bfa8253ada895c2549d3b3096eff` |
| Locked base JUnit | `e8b37fe8af21ba4ce8b2e06a10f70aa0758520e34999965ebb6c225147d53a90` |
| Installed base wheel JUnit | `e76f8209e26177ad74a9a54980fc93841100fe65e3fe78d9a6378c1170cb2e99` |
| Prior-source regression JUnit | `421cfb14862c95b024de0a1c8ee0d2a5e362925bd8b745a9132e593a6664aa4b` |
| Source distribution | `44ccb93457fc71e71a65cf7af25c120a444512ef0836392b3002526edb3897e9` |
| Wheel built from source distribution | `388a301037b4f006c452fdfafb3a8e3b13d03e928f39860c97ed6162bc3dacbb` |
| Synthetic software-only parity receipt | `8df700cf41a5fa538b4bc9cca720ca056326943fe1195a78fff701c0c7c66f35` |

## Admit native resampling populations and reject nonfinite derived statistics

Share native nonnegative integer and finite float64 population admission. Verify paired loss, block sums, permutation and bootstrap arithmetic before accepting derived statistics. Preserve ordinary random draws and exact output identities. The generated paired loss, bootstrap and report evidence retains exact identity bd1c7ab29b95a54c43e26f2945c8eb43529385f17cce12415f12657652b4a98f.

The prior source failed 17 of 22 selected regressions. Source passed
all 703 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 392 supported cases without failures, skips or errors.
All 52 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `18723fdf984b2a38479e3d8f50105788e54fa198709fa2d201f6b1444f857f08` |
| Locked base JUnit | `71b885a71763c72801a1d6e5c441a848cd39812273e613d2e5912cf3b553650c` |
| Installed base wheel JUnit | `eae7d670b4c41784c1c92b80211f0b165b443df13c75371f5addbe87483dbd39` |
| Prior-source regression JUnit | `1f3d7085def26d324bcbf261e80304c5b225de09716934a9b392797a25eba5cc` |
| Source distribution | `ce575382f2c4c625cb5a2b4b0fec8a70b7c030ce1a8b74c01ee269f8db63507a` |
| Wheel built from source distribution | `1ad15dd67e6dce33ef3cfbc519a3ae99a38716ded9a3e7c1078811799365db2c` |
| Synthetic software-only parity receipt | `a0a9ffcc02a59bec876f986c70b225a0b6f644e218dd7ce3c88f35e5161e5bab` |

## Document depth stress example and statistical screen interfaces

Standardize seven distinct depth stress public interfaces including the two revised statistical boundaries, five newly documented in this documentation-only batch. The maintained public contract inventory covers 646 distinct interfaces across 74 modules. Preserve executable ASTs.

The prior source failed 1 of 1 selected regressions. Source passed
all 704 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 393 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed model modules were checked by exact installed bytes and location in the base wheel; the source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `79492eb0be580123805124285422a74f9cce93f4d04bd7f484fd227bcbeb035d` |
| Locked base JUnit | `01bd1df98039e912da3ef7dac93d1ffc96458a710f3b1c14c2a927b557f7c1fd` |
| Installed base wheel JUnit | `bb7d7154fe275a3f2111715f3831f5488adefa64bcd0d834b4048a39b5e015fc` |
| Prior-source regression JUnit | `92a0645f0cb5ee3c1feeb580c5645b89701a3ee3a2f09d78c2f741b766ac6d1d` |
| Source distribution | `2612745fbe07594e747871da6445285780b6796648cc68f2ea96231481609541` |
| Wheel built from source distribution | `2ac636a0042a788656378bdaf61e6454b87b122d6d796e9c34147c5e10539a50` |

## Admit exact native depth stress panel examples and state selections

Admit exact native source digest, clock, descriptor and example arrays before narrowing, require UTC day and month alignment, and reject coercive states and row indexes. Reuse the full matrix population without unnecessary advanced indexing while retaining exact selected order. The generated depth panel and examples evidence retains exact identity 8240e020ac0946899ba3767763b37d4589f2c47f26165cfaad90a81995dfc993.

The prior source failed 33 of 39 selected regressions. Source passed
all 745 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 393 supported cases without failures, skips or errors.
All 38 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `478284665532de32eab9050cf3eb0d3eab8ddd61ed0b0a84013e6ab26633e7c9` |
| Locked base JUnit | `c57043f7a3a33efc4f06ccd19254e9b733872429be9ea8bb9f5668f039e8bb5b` |
| Installed base wheel JUnit | `166a4f6cb547acaab27d44b6d5cefe7f5ebbe689987a25380a16ce1f0e1fd26e` |
| Prior-source regression JUnit | `fd82737f7ec6f25e8b3ecb7c4ba9e7fece5f7fbb4d3904ae8c1c2b99c31d2449` |
| Source distribution | `4eb05f360ec1ec134abeb9e8f3095d376eaf3f7611d320caffea09122dbdcdd4` |
| Wheel built from source distribution | `771cc1c079afd56f266baca230861d051607f8421cf18ebde09b31f00ab76a62` |
| Synthetic software-only parity receipt | `dcd69b9d2287e5acffba062d8e19b17d06c62b144f840a0b4a813e6761e8f4bc` |

## Share bounded depth stress array streams and canonical metadata

Reuse canonical JSON serialization and bounded named-shape array payload traversal. Preserve retained registered array headers, storage bytes and ordinary generated panel and example identities. Generated named-shape depth stream evidence retains exact digest c8862f8004e3a90bbd2ea12c469763053d4ad5b3c4d869a97fff8fc88320e7bb. Three software-only samples per implementation on 300,000 generated rows: named_stream median 4.222 to 3.229 ms, traced peak 3,602,801 to 1,050,164 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 746 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 393 supported cases without failures, skips or errors.
All 4 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `45afa495cde01c226df2bc7497451628ccd35849c29f8514db46d2ab9448f430` |
| Locked base JUnit | `44f6d9f1169eeeb96bf3d3419546c0e26e66c4277df4f4c7dab1860f5815a5b4` |
| Installed base wheel JUnit | `9a548c3ac425cec4df11aab151902b54d3c2d93b61eb5e5e9244dcc26dc04f4a` |
| Prior-source regression JUnit | `e21cd97b6c8835656d9104997381ccb53a7d54011f04a5a790a4324c9543baf2` |
| Source distribution | `1d28eff31c4026a29a19ebd387811d77be75eaf13880e8e091480b9b439bb517` |
| Wheel built from source distribution | `310baf00353c4810886aa151f9b453721587f94584904c797cfeffda96f0b23e` |
| Synthetic software-only parity receipt | `9f63c67dc1f69bf7fb6187bd29b17df046228ec8f4ccbdbc2d972e1d0d22fa6a` |

## Bind paired price discovery feature layers to exact primary and stress fold populations

Verify exact primary and stress anchor and target populations by chronological fold before report metrics or resampling. Retain separately admitted prediction arrays and ordinary reports. The complete generated paired evaluation reports evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

The prior source failed 3 of 3 selected regressions. Source passed
all 749 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 393 supported cases without failures, skips or errors.
All 14 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `38840881fb6822d62813d27a9133b7bf1f94ff630e35eadd4c0c6835a5c92b3c` |
| Locked base JUnit | `0c57be6edc96bd64143ebe165b82046e0d192a608a9f8f8e83d0d548bd8bea4b` |
| Installed base wheel JUnit | `64f6c2ec99ef4ac28955d123459926da2f1ad1923c92730aa063fb7f32704f8b` |
| Prior-source regression JUnit | `312a1a983a9617fd02db7fa23286e12fbe6d9fc6ce92a87557420e8fdd5466bc` |
| Source distribution | `12704cc8b4885f59e3e5a60a42e80c54cd2271bc27ed1f16ab9fb4ac0d501fe0` |
| Wheel built from source distribution | `7ae98be81c3cc3fef68ed54b3e7ca80bf4cea99010a65142fa9b338035fb3810` |
| Synthetic software-only parity receipt | `8df700cf41a5fa538b4bc9cca720ca056326943fe1195a78fff701c0c7c66f35` |

## Bind persisted price discovery evaluation to its ordered prediction run identity

Share registered prediction-run fingerprint serialization with report validation. Cross-bind retained ordered prediction block identities, source, backend, implementation and authority declarations to the run fingerprint. This verifies report consistency, not raw prediction contents. The complete generated model run and evaluation reports evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

The prior source failed 5 of 5 selected regressions. Source passed
all 754 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 393 supported cases without failures, skips or errors.
All 6 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d053da9d2dc222b0eaa39c2761e2db4ec8836af065c17005e46920c0e8936b76` |
| Locked base JUnit | `7ca4acc4161ea1420ba3f8a375a6285b3487ca3e75b19e37f9a8e1bb343f8c07` |
| Installed base wheel JUnit | `a274171e5ad63ffe2bf6be122bd2a7633a145376fcd30942a2de86d66e9e3da3` |
| Prior-source regression JUnit | `c0cc15e52496f5025d1872750bd215c4b5ed2768dbd225e6c6deee5ac0965507` |
| Source distribution | `827ebfc91574a345eb23272893f670f342c7ea77781ac537495e23e531ea974e` |
| Wheel built from source distribution | `24969f1eb1c8d37270ccc53a587d7894f6390aef154bb4a46b1b2f32540b5dbd` |
| Synthetic software-only parity receipt | `8df700cf41a5fa538b4bc9cca720ca056326943fe1195a78fff701c0c7c66f35` |

## Admit exact depth descriptor sources and reject nonfinite aggregate bands

Require exact finite native real numerical vectors and reject coercive or lossy scalar populations before descriptor orientation. Admit aggregate cumulative depth and notional arithmetic before ratios and logarithms, preserving ordinary generated values. The generated descriptor orientation, CPU model and gate evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

The prior source failed 6 of 6 selected regressions. Source passed
all 760 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 393 supported cases without failures, skips or errors.
All 8 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `1aa2f5a67c76cede4f2c7ccff3d40b2b78cec1473ee23e164562dffe96c9e29d` |
| Locked base JUnit | `598de1c55f37dcb14e1b4ded87673b266a8c0508e850a0108af8f47684a2ece8` |
| Installed base wheel JUnit | `56dd8df00e3e84d7e192de46b2e446f37b68d7dc1d06cbfddc7eb476d11f3262` |
| Prior-source regression JUnit | `ef142b26dbd8f7a85c72b5c6aa5c36730d87383d0fde74058f7ddbada32160b8` |
| Source distribution | `4f6cfce525a76d9fe96b67f6f34265b445d39f90d15055abf3a2c7b7a9d9c960` |
| Wheel built from source distribution | `b2181d5d8e47dff3638bedd14b50263ee0885d374f88891887ee492a5f81477b` |
| Synthetic software-only parity receipt | `be940e75ab842d2be0b2e19090daa1f1a4ec568b38db6f3b0c0f927eb1d34f73` |

## Admit native depth threshold matrices while preserving explicit nonfinite state policy

Share exact native descriptor matrix admission for threshold fitting and state assignment. Reject masked, coercive and inexact values before narrowing; preserve deliberate fail-closed classification of nonfinite rows and reject unregistered thresholds. The generated threshold fit and state encoder, CPU model and gate evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

The prior source failed 5 of 6 selected regressions. Source passed
all 766 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 393 supported cases without failures, skips or errors.
All 19 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `21be275070e0b6e7e3c9d0d01e66bd533a2f10caa7231d2540eeab39fecdef32` |
| Locked base JUnit | `50aed1d9a00e0cd319a5896a821104e25ea441dc9c59651b4db91cf1ba0fb167` |
| Installed base wheel JUnit | `f257381c3f32196a05af1c1fd056fcc449265f9bbf679c7efd73685677b4f8dd` |
| Prior-source regression JUnit | `4253987916af546d2fee8a7ac4a8433f92dda6ee8dc4a107139f4d7574ff44fd` |
| Source distribution | `5dcb7d8cfc22b2e43b116cad9530d4795701871446a0a55a4a151680ec1165e7` |
| Wheel built from source distribution | `45f46930ae2dc7d2a7065e5d9151ad12d7b0b85306edfbee56900a5e5bcff87d` |
| Synthetic software-only parity receipt | `be940e75ab842d2be0b2e19090daa1f1a4ec568b38db6f3b0c0f927eb1d34f73` |

## Admit native rolling depth evaluation and model controls before source work

Share native backend, iteration and seed admission between rolling evaluation and direct model training. Require exact contiguous native eligible months and registered panel/example records before computing source evidence. Reuse admitted panel clocks and digest within evaluation. The generated rolling monthly CPU evaluation evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

The prior source failed 10 of 10 selected regressions. Source passed
all 776 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 393 supported cases without failures, skips or errors.
All 26 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b86fad7053b9a707ae7bc3978754a5dd21cb8e218de827c96b1617ea93e68f49` |
| Locked base JUnit | `a99ffcb302afe3f724b04aece73d140e00a7e881b16812d34bf9b0045253d1f3` |
| Installed base wheel JUnit | `6e006d34c49c0a96fab6230d8c1e2a40fec4e1ec3f39289b909e758d761b52ff` |
| Prior-source regression JUnit | `f667ef2f18916cf0e8626f20652d803d185200f334cd87b2cbaf2c83e8633100` |
| Source distribution | `a143cf97a2452f049c8eb969c3301ad9de3621ae62356440adf8b7ac87382ae0` |
| Wheel built from source distribution | `e0ef7a50abf9fcd888f3dd96a1cae6b65ff936cb2bf3b541648813f681898522` |
| Synthetic software-only parity receipt | `be940e75ab842d2be0b2e19090daa1f1a4ec568b38db6f3b0c0f927eb1d34f73` |

## Require exact ordered depth stress comparison family and native gate controls

Admit exact thresholds, native symbol identities and complete ordered horizon, baseline and metric populations. Reject duplicate, cross-symbol, coercive or nonfinite comparison evidence before FDR adjustment. The generated exact ordered full comparison family evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

The prior source failed 13 of 13 selected regressions. Source passed
all 790 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 393 supported cases without failures, skips or errors.
All 18 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `743eaaea63028811be37455d212a81d12c3e52ca4316a03d9ae69381d5f1ef38` |
| Locked base JUnit | `529b4a91439b20ebefcf1d3a8844da362782ad67d9d75bdfd43b10a9eb278b31` |
| Installed base wheel JUnit | `a4d55656ae226becf9de6ab567ccd90722ffd5e983d1b67828211df80225d1fa` |
| Prior-source regression JUnit | `ee486f2b65e6ef309252d4765142a25ede9a945eeed3f50479c59fa99ffdaa67` |
| Source distribution | `15f092f9ef9f4eae887808578d7095ea4682d15bea683d0ed1b787bcecdbd3ec` |
| Wheel built from source distribution | `73da10eb914657e33f79b3754fdd1abf57bbd5caff3ab712330cb1babc81649a` |
| Synthetic software-only parity receipt | `be940e75ab842d2be0b2e19090daa1f1a4ec568b38db6f3b0c0f927eb1d34f73` |

## Recompute retained depth stress comparison arithmetic and population consistency

Require native row/block counts, resampling controls and exact paired mean, difference, relative improvement and permutation p-value grid. Cross-bind horizon populations and challenger metrics across baselines. This is summary consistency, not raw historical reconstruction. The generated paired statistical gate arithmetic evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

The prior source failed 13 of 13 selected regressions. Source passed
all 803 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 393 supported cases without failures, skips or errors.
All 20 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `0471522037e611531e789c57931bba3b9dd0b57a3a488c5d788fccb1bc6123d5` |
| Locked base JUnit | `cd5ec6051aa9283c3cf73eea514d383ba0affc653d72bb4ef01f750b5c278c99` |
| Installed base wheel JUnit | `5d3239b50c6962df8db5999322c70d8589cbe419ca236f1ebab2f8ab8d46ded4` |
| Prior-source regression JUnit | `3d01ee7f9a473c96a03223a3ecb7d62ac3325a8ca064dc7846b098060ff3c453` |
| Source distribution | `b0c80fb4916bba6e8402e536ad9cac1a2365a13bce420948cdd937254ad13c78` |
| Wheel built from source distribution | `c1168435e9b9a55e24018403152bab7a206b7a5cc1ef75631861d4d47bfd9038` |
| Synthetic software-only parity receipt | `be940e75ab842d2be0b2e19090daa1f1a4ec568b38db6f3b0c0f927eb1d34f73` |

## Document rolling depth stress evaluation and gate public interfaces

Standardize two distinct public interface contracts with explicit inputs, outputs, units, callbacks, native controls and validation errors. Preserve executable ASTs. Maintained public inventory covers 648 distinct interfaces across 75 modules.

The prior source failed 1 of 1 selected regressions. Source passed
all 804 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed model modules were checked by exact installed bytes and location in the base wheel; the source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b827cdc50519fff564327f56eecf7ea6561167806b1b97ced0fb8fc9bbf6fd62` |
| Locked base JUnit | `db523f6fc767d335a6211358f81527fefd7879439a86029ec11b131d1d2c6fd3` |
| Installed base wheel JUnit | `c7b695f3708a77bd28f1f47c8efd446d4a24c11e1e929f1d5208516cb0e6e354` |
| Prior-source regression JUnit | `82bd9ee6d638705bc2906af858a9197b0692f3d70f99bb91f5f4fdbe4910e567` |
| Source distribution | `5aa30cf012d493d03a3819b995057ffdb9774dde0dbb63b41da663ce45f67903` |
| Wheel built from source distribution | `989f903d990e871ee7ab7bc8f9fd6667f7e4fd9740facb12379ea63bace29f4e` |

## Reuse admitted multiclass depth loss populations for metrics and comparisons

Compute paired loss vectors and pooled metrics from one admitted observed and predicted population; reuse the exact losses in rolling report comparisons. Preserve original calibration and score arithmetic and complete generated CPU report evidence. Generated generated multiclass model, metrics and paired losses evidence retains exact digest 216826fff8030f8fa6823ef87316ee5b2a35531f3c8b2a4eafb413c2f549f025. Three software-only samples per implementation on 200,000 generated rows: pooled_metrics_and_losses median 46.483 to 23.361 ms, traced peak 16,067,948 to 16,067,184 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 805 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 9 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2ee487c9b08cb6398b2a62ebc5978bb07878de4f788e7d4347076672358bc2ac` |
| Locked base JUnit | `e0f206a5cbf7c80593d49514412613a289222d0b6a4755f5b38e38378169df9c` |
| Installed base wheel JUnit | `af2622c16fe6812134306c1ac017894738f7c71e3b6e9aab6a910219a52fbf92` |
| Prior-source regression JUnit | `721eaf9c035be3dddf5b26bbc1522a5f2031fa3d60dcc0998f98de45c6f78748` |
| Source distribution | `be0dd6ca585c6ed99001e0ac0600c565e80463dc1d96201d3a5fa4717832a0f4` |
| Wheel built from source distribution | `39cfa495e268479f11a27fcb275f57e1445fdbf9894ca82b4a7c412ff124d135` |
| Synthetic software-only parity receipt | `08d7e138f3d13f9788608c062489a5d62075d41497f0b40fdd2828a5c20f11dd` |

## Bind depth stress causal example indexes to exact retained source clocks

Share chronological segment identity calculation. Independently check each retained causal pre/post and lag index, snapshot age and month/gap-bound segment before training. Reuse one local panel fingerprint in example construction. Preserve ordinary generated example and report evidence. The generated source-bound causal clocks and CPU report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

The prior source failed 1 of 1 selected regressions. Source passed
all 807 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 23 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d845a19f1818ce8878c0a66dc6d014ed1efb2c58958b5ad979bd783e7c342583` |
| Locked base JUnit | `5979c9783e8834149c7fb469e411746f841110e523b9dc24c4839457a15d7a89` |
| Installed base wheel JUnit | `b6d05fe2173eaf4192de18ed45f4b34f228f97682e3630122ea64488c2b6a939` |
| Prior-source regression JUnit | `dfabf4044959a0229ddb3b77ab1e25e52523017ce5097b0e496a27ac3a97fad3` |
| Source distribution | `136ced7ffbd080e393cb9556c981176f83eb4f73f3fc36da552f6d19793cd888` |
| Wheel built from source distribution | `1989bd5365beefb6bffdc3d1c0b5c6262a2876e425035401e5e417c063214682` |
| Synthetic software-only parity receipt | `be940e75ab842d2be0b2e19090daa1f1a4ec568b38db6f3b0c0f927eb1d34f73` |

## Verify retained depth stress features against bounded causal source reconstruction

Share the original causal descriptor and clock feature arithmetic between building and evaluation. Verify retained feature storage bits in bounded chunks and reject nonfinite derived float32 values before fingerprinting. Validate retained rows without claiming complete historical corpus reconstruction. The generated causal features and CPU report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

The prior source failed 2 of 2 selected regressions. Source passed
all 809 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 17 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `db4c506a542348ee7a712c8723273fdb0612de678a52d719472c2b45d43237e2` |
| Locked base JUnit | `59021c6606d6859cc7f42f1484168f0465cb52b9d45b59e1aaf26933afe7ba96` |
| Installed base wheel JUnit | `189d8242571c84d93692b0fc470f738da245ec71e5a512b06f8181dbcca51e66` |
| Prior-source regression JUnit | `5748145b45e9c243a710aa89dfc8ca3aa7e1b5d5c3a35955029589b9a3a95108` |
| Source distribution | `c926c61d54138a86c8541d239002e742bcbfec32b28842cb6b4284e73c6793f4` |
| Wheel built from source distribution | `1b4de899938b4ba6680f3debc1fffdf6f439a17da983b91927c9897fa604b00d` |
| Synthetic software-only parity receipt | `be940e75ab842d2be0b2e19090daa1f1a4ec568b38db6f3b0c0f927eb1d34f73` |

## Use exact binary-search spans for chronological depth stress monthly folds

Use ordered source and eligible month bounds to generate exactly the retained training, tuning and test row indexes without repeatedly scanning complete panel masks. Preserve ordinary CPU model, report and comparison evidence. Generated generated chronological month row index and CPU report evidence retains exact digest dd24a8282e99b7a3533a77d5ce6584313dbb36771c730ab9aff96e0b5babe32e. Three software-only samples per implementation on 1,200,000 generated rows: ordered_spans median 20.329 to 3.835 ms, traced peak 31,202,264 to 20,161,928 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 810 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 5 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `673f7c785e85e5b0f4d317b19208ba3cb01ff80759d232c6af996513f1372d81` |
| Locked base JUnit | `327e9b9879595d6ede9cc7bdcf256dcc6f37b39a9695c7472b98473e0a7c4bcb` |
| Installed base wheel JUnit | `9200925c02cd1a80e9e87717ae6c93bb6ec1d6d92697b625fbcaefba96dd2b69` |
| Prior-source regression JUnit | `47bf82309f85c6eeff3905529c0a249b20d481f8b8f12acdba696f3c14471324` |
| Source distribution | `b57f9e229487efa2125ab382d1dfa4ff43b9d3d1285966bc4f81f65d818b963d` |
| Wheel built from source distribution | `fb75f3983dbd88942e8f3bfceea8daad21431c6000ef8e5921f06b0cced4fec7` |
| Synthetic software-only parity receipt | `7028573690514321dc03f526f86ecc7660e2660000ad891731d90df563864218` |

## Stream exact depth stress threshold fit evidence and admit finite derived quantiles

Reuse bounded little-endian payload writing for the original shape-prefixed threshold fingerprint and admit finite quantiles before digesting. Preserve exact training-only generated threshold and model identities. The generated threshold fitting and CPU report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

The prior source failed 2 of 2 selected regressions. Source passed
all 812 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 6 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d663f72eb60d61f31c5eb9a9117fc103e81560f5eebd9973b264d1cf02dd3092` |
| Locked base JUnit | `5649eaa691cf0504e00a896ef706954d75f587862750dba45a13c0424af2364e` |
| Installed base wheel JUnit | `affebae76eaba6657cc0d1bf73f87f5993218bc0d691d217d4cb3ef08c7848ae` |
| Prior-source regression JUnit | `7b00e9d9452c98662e9df5b527120513ab763434b308eebe792487c7affe9d28` |
| Source distribution | `db3da3c67dadb834b4084bbbc8caea8428878e835b4682e5dc03f6122e3effdf` |
| Wheel built from source distribution | `0e06f62040b1c90356cab2a0a6d34aa765fad3649b8b9e003c3b0a2f61fb9af1` |
| Synthetic software-only parity receipt | `be940e75ab842d2be0b2e19090daa1f1a4ec568b38db6f3b0c0f927eb1d34f73` |

## Admit exact native multiclass probabilities and finite transition totals

Check matrix shape before exact float64 admission, reject lossy extended precision and nonfinite aggregate transition sums before normalization. Preserve original ordinary native probability and generated CPU report identities. The generated native probabilities and CPU report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

The prior source failed 2 of 2 selected regressions. Source passed
all 815 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 11 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `705ceb8b49caf8004844b9fa5656fe5af28b02c5ab0023326f200b1bbf9982b2` |
| Locked base JUnit | `0830b3a36776030ba943ccb57d02d548f3ef92300eabdfc63d904d8a4af5d950` |
| Installed base wheel JUnit | `9b5646b65c9606d304d9dab2a14fd323b2356e3bb1f5df0c949ee02cffdfdebe` |
| Prior-source regression JUnit | `a600214a09156f219eea28a98c44be7a862b2cd4f923afd26264c822a35a30bf` |
| Source distribution | `a69274e5745adc8f86db9396233b3ed5a0c57e91d5138e2c0bf68a7113cf9464` |
| Wheel built from source distribution | `ebf8286076f8ab3c2df76902a258ce585b8ecdc8bf914400325f853ceac4d113` |
| Synthetic software-only parity receipt | `be940e75ab842d2be0b2e19090daa1f1a4ec568b38db6f3b0c0f927eb1d34f73` |

## Count common depth stress transition populations with exact native histogram arithmetic

Avoid complete row indexes when all states are selected. Count default integer-smoothed transitions in one native histogram when integer arithmetic is exact within float64, retaining ordered unit additions for fractional or very large smoothing. Preserve ordinary generated score and report identities. Generated generated native transition counts and CPU report evidence retains exact digest 6a29e1bc2a1af71702c253a5e5fd756ad73c914990af371b9c49fd98ed16556c. Three software-only samples per implementation on 1,000,000 generated rows: marginal median 4.903 to 2.599 ms, traced peak 9,071,272 to 8,000,560 bytes; conditional median 12.538 to 1.567 ms, traced peak 10,137,008 to 9,000,584 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 824 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 14 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `0b038799969c8377534057b4581543737694f08bea1cd2cbbac4c968c372f16b` |
| Locked base JUnit | `50ae03ddf5fd1874e77c591c2f6c6c7562fc2cd9806b4f715c5fb6ef309a2334` |
| Installed base wheel JUnit | `def326dfb5c9b98bb7eff1ebd91da8b22a3ed082fafe08d64528a1eb629e43d5` |
| Prior-source regression JUnit | `65b6fac28ec695679daed491006facbc8bfa2e4bf06ba9a009cab541be765848` |
| Source distribution | `b3bad2b0dd8b4145bed963c7ec2e8bbe28865d853942d04541a79ccedc7bda22` |
| Wheel built from source distribution | `f1487f390dbcd749ad8aa4f7b812c2fed2d71063f455593651bb793c47c80a26` |
| Synthetic software-only parity receipt | `b2e9fa0e3358cf973b060ace36256be5952aa86ebbeee59cf26e99a3c22fad86` |

## Reuse ordered depth stress fit indexes and sort unordered selections once

Admit native row indexes and retain the original chronological order without another sort or allocation when the population is already strictly increasing. Sort unordered populations once and reject adjacent duplicates. Preserve generated threshold, transition and CPU model identities. Generated generated native row indexes and CPU report evidence retains exact digest 719fb838cb7570a95880b8d3be49af64a2082f8b23707f85862ab98e5d9bc604. Three software-only samples per implementation on 1,000,000 generated rows: ordered median 112.517 to 1.568 ms, traced peak 17,000,744 to 1,001,062 bytes; shuffled median 113.180 to 57.560 ms, traced peak 17,000,728 to 9,001,117 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 827 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 9 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `17dcb82393586eaa0e35dcdf6bfedbca9706613809ff44bcd9efb12685acc4be` |
| Locked base JUnit | `3dceef953a6b17b3e8b892eb55226c263f859d5187305c1f5d504de914c9a038` |
| Installed base wheel JUnit | `5716b7cb8159bcb1a06aa21e7ccdb915d0c06d4392bedfc5bdeb9a8c575b4a4a` |
| Prior-source regression JUnit | `fb27d629f6e5e83fec15edc1c54249fae5fcbe8ba425d062a56c546ece8540de` |
| Source distribution | `b4f5e8e3e5c5c5cec238f1b5381ec1a3dc603b55e4aa72149a8530e9397ae469` |
| Wheel built from source distribution | `f533b9d16847aa9ef9cba9cbb459fe20b14be9a67eb300475cb21197ec9d230e` |
| Synthetic software-only parity receipt | `3ef7acae5cb4315359b09205c91f9a9dc69e9833bfbf076565514f96963416c2` |

## Assemble one chronological depth stress fit feature population per fold

Assemble the exact adjacent training and tuning month rows in one feature matrix instead of two separately admitted matrices and a third concatenated copy. Retain disjoint local role indexes, release consumed fit and test feature arrays and preserve complete generated CPU model and report identities. The generated chronological fit populations and CPU model report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

The prior source failed 1 of 1 selected regressions. Source passed
all 828 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 5 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `780aa7acdf40b4278e9bb0b388131ecbb6ae49fa266dabc2ba0d4d50c8de221e` |
| Locked base JUnit | `71db319ed5b538c6ff28259d1adfe565413f78a4371f3f1b7c5d31993fe3c104` |
| Installed base wheel JUnit | `dc429a8471c7362e346c225d724947146577f5ccda9bb6c75b316e7f9471c8b6` |
| Prior-source regression JUnit | `305b944183c7b65375935f470cfacb53aa8958287d151e4150b5a60ca4c1a12e` |
| Source distribution | `e6ab0cc2ea025594f2c3afa16721d15c79ecae515a6416a58d76c9d7f867521e` |
| Wheel built from source distribution | `b63f72341a9a9f7680659e1446bf844f353ba5fff9f900764e9a780950de8394` |
| Synthetic software-only parity receipt | `be940e75ab842d2be0b2e19090daa1f1a4ec568b38db6f3b0c0f927eb1d34f73` |

## Bind depth stress evaluation to complete source-selected causal example populations

Share the exact frozen anchor, pre/post and causal reference selection between the builder and verifier. Recompute the complete eligible example population from the already supplied panel, not a separate historical corpus, and reject omitted or extra rows even when retained row digests are internally consistent. Preserve complete ordinary generated model and report evidence. The generated complete causal population and CPU report evidence retains exact identity 8c3b08d70769405c4e54ec272714c9163278e21cf3c6174327d4f3098f010630.

The prior source failed 1 of 1 selected regressions. Source passed
all 831 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 23 changed executable application lines had coverage, and all
639 source and wheel application modules matched. Changed optional model modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by the source tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e7a79a0e1499c191c9253a3ab6efc0569cc65331d4470985315952b216f43c7b` |
| Locked base JUnit | `e95217448284a5f8786dc367e13fdedcef5401349ff857c0baf1b30e964ad7ba` |
| Installed base wheel JUnit | `1404cbaae554fb763ebdc14e397ae34333821fac3e7de04cc6bc10d6208fd035` |
| Prior-source regression JUnit | `cfb741c636263a30f4d0dd8e84eb82eab736d495b9944ccf33d25ea5986e3e9c` |
| Source distribution | `55666fdcb0fe3186df2e2259878e7836ace4afb0a638a4e0543fe8152e4520a3` |
| Wheel built from source distribution | `a1db77f091b9c8b7b6b49acd0a6752648bdcb97243446541c0313a36080e2f13` |
| Synthetic software-only parity receipt | `be940e75ab842d2be0b2e19090daa1f1a4ec568b38db6f3b0c0f927eb1d34f73` |

## Bound price discovery evaluation to one component loss population at a time

Compare each exact symbol/horizon component immediately after its four registered layer and head reports while preserving original report and family order, deterministic seeds and progress identities. Retain only comparison loss/day arrays and release completed components before the next. Generated complete bounded component report evidence retains exact digest 6d9a54226fcb91f6538006b02009892b1b3389b9c8c9cd917a75da808f627d83. Three software-only samples per implementation on 221,184 generated rows: component_report median 588.735 to 478.257 ms, traced peak 8,918,371 to 1,642,579 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 833 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 18 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `eee42631643a8c26dfa823ddabd00958e20e281825acb5af1942cdd4a4bb3628` |
| Locked base JUnit | `f3d571d3d621aa7c53fc5808b961caefed7f888165b6e77545656da8dd8b9f5d` |
| Installed base wheel JUnit | `803b1be9b525f81c5fc94cda90fbd6f989d383ad1fb8594b395bb57d8f1766ea` |
| Prior-source regression JUnit | `5ade8bb73eb21a39db7ee188d1dc616b587e94b44a73242af58cc39d9a361c9e` |
| Source distribution | `6439f42188e2128d005341f15136bca034a2d697da2c32d082449e326df96f26` |
| Wheel built from source distribution | `cbc2e5c7c842ba4fe40d4d38be16f6faf0b6cf0d2312729bf2523ce369c7c876` |
| Synthetic software-only parity receipt | `b158ed435f59ae6f5e8e510e9dbd5999d3f669ad123fbc2c9fd9953f09dce3b5` |

## Recompute native binary layer loss arithmetic and retained fold consistency

Admit native binary diagnostics and undefined-class identities, exact prevalence majority, baseline and stress skill arithmetic, fold-loss relative improvement and positive fold counts. Compare aggregate loss against retained weighted fold means with explicit floating reduction tolerance. This verifies retained summaries, not underlying prediction vectors. The generated binary layer report and paired gate evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

The prior source failed 14 of 14 selected regressions. Source passed
all 848 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 62 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `0949794f256f2de9551fae246defa226a4ee06a9742d025e96e4f4253ec3ce07` |
| Locked base JUnit | `8bd35eec3c73d550d0c109b550b98c857b9a23691489cfa5e484f6a2a4a82864` |
| Installed base wheel JUnit | `1ef1769bf1cd2fa9a2105f80ca44044d44da6d3c2a753fe780e9871f4c90f2fa` |
| Prior-source regression JUnit | `c49f758357ee7931e4b823e174d4d910f02a245c8dc543412ef9f6e41f854a78` |
| Source distribution | `5f92947e33b22e595e95dca50b7b72e1f32168d198587de33f9aa96de69e3dd0` |
| Wheel built from source distribution | `b444e8fdd9c29d33a785e089001bbea8cacfc5bf7c11e92cc933100f86d62999` |
| Synthetic software-only parity receipt | `8df700cf41a5fa538b4bc9cca720ca056326943fe1195a78fff701c0c7c66f35` |

## Validate continuous price discovery control and fold metric summaries

Require finite native continuous error, rank and mean diagnostics, exact zero-return and training-mean control skill, explicit undefined values for zero baselines and weighted fold loss consistency. Preserve ordinary generated report and gate identities. The generated continuous layer report and paired gate evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

The prior source failed 10 of 11 selected regressions. Source passed
all 860 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 28 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b129d30356de2ce2f775d662c337c7d3f9ce6067b78edee2fb891134851567d4` |
| Locked base JUnit | `c4c7d58570d3c60b7476886501e472ef32659ad1545fbc943e0ec515825c6970` |
| Installed base wheel JUnit | `556f4b1cb68048fe4e3d0335d7b8bb562cfe3ab0c3229e55b42f0bc328011cbc` |
| Prior-source regression JUnit | `bcbcbd02473ce4660c73558e2d82e7cfc7f866d7173a117a58c55cafe0d8fcd1` |
| Source distribution | `39207e9af375d051f4b77584eeff7a354ea83fc659e26428ef47f566aa181448` |
| Wheel built from source distribution | `016010c84e4b138a034f98b68c736147c5e3b80b162da419c450e495f5d58099` |
| Synthetic software-only parity receipt | `8df700cf41a5fa538b4bc9cca720ca056326943fe1195a78fff701c0c7c66f35` |

## Bind price discovery day bootstrap and permutation evidence to registered controls

Verify exact native day counts, metric ranges, defined/undefined bootstrap populations, original seed and draw identities and the discrete conservative paired permutation p-value grid. Preserve ordinary full generated report identities. The generated resampling report and paired gate evidence retains exact identity 84a8fb765d2eab797034d8360e6b879889580f6fc19c8ccf72908e2ff499a00c.

The prior source failed 10 of 10 selected regressions. Source passed
all 870 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 22 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `3c90de1c86d10c4b602779f410c7bb747700436f93f89a273099d0e41a2341b3` |
| Locked base JUnit | `6019349e8235689321f261b954065af082ccce368b8ccb22889090f3de4ab5c5` |
| Installed base wheel JUnit | `5ae072b4254b8476171fdc0bc811074e14b0f8d3d198af96b4d080192af6b6fd` |
| Prior-source regression JUnit | `dc0677b52889a6b08a433f6c6551e0a1844515d2e7a666154872f8752f34b135` |
| Source distribution | `26a7d6baf96d44f2bdac852723dbe7255e226d91c549b56d091a93d524a0d197` |
| Wheel built from source distribution | `cf5d746302059163e2c8371aaf48cad6bf7a5fd22cdfb4890e3ca26e703cf823` |
| Synthetic software-only parity receipt | `8df700cf41a5fa538b4bc9cca720ca056326943fe1195a78fff701c0c7c66f35` |

## Expand frozen fold baselines without separate full row allocations

Use one native repeated baseline population from exact registered fitted fold values and their primary or stress counts. Avoid full temporary fold arrays and preserve exact ordinary paired score and report identities. Generated fold baseline expansion and complete report evidence retains exact digest 0e89b2dfedba86afb31ca6249c1085345b5fef4aa30a3c8e7f6c4eeb3e293097. Three software-only samples per implementation on 600,000 generated rows: baseline median 4.568 to 6.509 ms, traced peak 9,600,928 to 9,600,433 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 871 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 5 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `cc0f72738bafa449a582eac2404f321fa0398c6b805a30402e97766e81279cc1` |
| Locked base JUnit | `db9ede65f11e65d9213839a656aa915aa906c092f77d5d4c7c8c06313d4543e8` |
| Installed base wheel JUnit | `363c6c95fb359d73d67eadfa51465a3e712c16b34cf4799e848f2f8c9299cabc` |
| Prior-source regression JUnit | `d64cd7005e31f8b81533515d2a522734311f2546f58b31953c5fd5b7b21709c9` |
| Source distribution | `56d7a05579507d7ed0d4947d758cb1a0b5865088e23c7dd6554fb6272b381980` |
| Wheel built from source distribution | `9b040f7546030f6dce38977e4f138250c0592a1cf0947d450bbc6102d1f5174b` |
| Synthetic software-only parity receipt | `f8722a8127f0b3d3e78a7163f67e32191d4b6a020044e60b26a26096f3ab40e6` |

## Bound day bootstrap sampled entries while preserving sequential random draws

Bound the nominal sampled-index and gathered-value batch size rather than only the number of draw rows, retaining at least one draw and the original sequential native generator stream. Verify exact generated quantiles, counts and complete report identity. Generated bounded day bootstrap and complete report evidence retains exact digest 10f19c18a4b67565dc0e9a381aa0abb49e6d8849a9fde17e3d1b7d73d37836bf. Three software-only samples per implementation on 5,003 generated rows: bootstrap median 25.335 to 18.249 ms, traced peak 80,372,184 to 16,807,720 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 872 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 2 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a16755991632e759390fae87fedd2d2cadf2c335ebb17a7073ffadd935c2cc69` |
| Locked base JUnit | `662c4f4f385f0cbd0ea76386e2f9b09dbf1a2927e21e687de8f27dddf713d788` |
| Installed base wheel JUnit | `7a979224741633c04bae14b9322698324daafacf5c6bec87842cc530d31a8e8a` |
| Prior-source regression JUnit | `e9f423b855610399bf2a1d6145cb03e6d8959f4d35c0bf2c314e2e5be0375b23` |
| Source distribution | `a0fb8ec03fa93a958464b029296425734b2675440af0f4be41ad81379be467f1` |
| Wheel built from source distribution | `3bbf022beb87182aed9f85fd0f28d41769a75635b25531d10237dca8c2bfc08f` |
| Synthetic software-only parity receipt | `c09c5ffb23cfc6d631370f83a4af0eade32c988859cc66872ff971fe9617acad` |

## Share stable score groups across binary ROC and average precision

Reuse a single stable ascending score order and tie groups for ROC and average precision. Preserve the original one-based rank calculation, original-row-order rank reduction, descending tied precision terms and sequential cumulative arithmetic. Retain separate undefined class populations. Generated shared ranked binary metrics and complete report evidence retains exact digest 972e20a322184aca817cdc47246a4be07285e2a2bb657502bcc72a4d355608f2. Three software-only samples per implementation on 200,000 generated rows: unique median 64.704 to 43.797 ms, traced peak 19,402,855 to 16,202,631 bytes; tied median 40.487 to 29.675 ms, traced peak 10,205,371 to 8,405,148 bytes.

The prior source failed 2 of 2 selected regressions. Source passed
all 875 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 17 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c6a69757a8bcb1279f8325a0da3f9ce35ad508deacb2da3bdca54972a6179b72` |
| Locked base JUnit | `e01fca84a0cfaa7990dfaf2fef61a0c298ec0a0497a2ed43202d30acc01d4fa6` |
| Installed base wheel JUnit | `8a398400df3ec20e01a50b51c14581b0ceaf1aa811cd6e40c070b2fce5120cff` |
| Prior-source regression JUnit | `a639863e7cb13889faa0db30276a8b744178532d62cc33f891a881dc8084c92c` |
| Source distribution | `d74f7fae7d3550606b3ce6f18502472fff649bd400142cdf744ba66e6d9cce14` |
| Wheel built from source distribution | `bec812252602a9410174bd22a31ac7b3258329ca40dc3bafba31c402fabb2893` |
| Synthetic software-only parity receipt | `399783aad676a598a5ed5bcb62bb3bbbbe2171584417f413219a0e65e2cb42dd` |

## Share bounded raw price prediction array identities without changing stored bytes

Reuse the registered little-endian dtype-and-size header and bounded payload writer for raw prediction identities. Keep canonical NaN normalization for its existing dataset and flow callers, while preserving raw prediction NaN bit patterns in the private stream. Verify exact generated CPU model, prediction and report identities. Generated prediction array stream and CPU artifacts evidence retains exact digest d0f5c7e3c32491371cd337f1f9d8048ca50a75732b918d482640a5b084de7834. Three software-only samples per implementation on 2,000,000 generated rows: prediction_stream median 12.411 to 10.789 ms, traced peak 16,000,848 to 2,098,464 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 876 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 4 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f0cbe366f4845e98d27d71b59088875b520b3b8f42e44681fdc40e07341e2a7c` |
| Locked base JUnit | `f657870108d07285234a74f16464d7ea2aa40d98758652900e8196fc59fa7818` |
| Installed base wheel JUnit | `1d4a2c7c26afdd3c0ae4572a3c3d35ef3da2d3f5dfcd99c46b5f6780618725c6` |
| Prior-source regression JUnit | `2117492c68f9603a6246c269c008207c139126239566727d1d097e0d0adaf61f` |
| Source distribution | `4f29ce2ca4bb687e0631df3ccd915eec4f2623e2e6f131aea27768b8c13d7b7c` |
| Wheel built from source distribution | `7bc36699f05224bad6f6c7de552c4c29f6a372ea6677e2d61053386ebcbdafcf` |
| Synthetic software-only parity receipt | `b33e30d4de79be37d85267d44c96eb4487fe7795e04beb1b6726d9835716b64b` |

## Protect Round 72 original input paths from failed progress publication

Resolve all input and output roles, including the warehouse companion WAL, and reject aliases by existing filesystem identity as well as normalized name. Recheck distinct paths before writing failure progress. Verify synthetic original and hard-linked input bytes remain unchanged. The generated distinct path and retained runner artifacts evidence retains exact identity 076361aba729a702a586331f2b4fdc5476aafcd96b3739cd3227fe4c30b05301.

The prior source failed 3 of 3 selected regressions. Source passed
all 880 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 13 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d3a150cabcf46e05c405760b45654be4d69629934d603f04740d7264dfbe5197` |
| Locked base JUnit | `0dfe88275cd447ff1a54c2c4cb63a1545d49c132ef32497b27e123f937588d42` |
| Installed base wheel JUnit | `65d8cbf81db43adc4d83244ef95283b9f1cf408fa2e31224ef2bf72ab8034ff5` |
| Prior-source regression JUnit | `512b7ae247437cb924f715ad61dcd8a78053cb105ee5ce26ab04fcb311dca328` |
| Source distribution | `65261e4df6e3b53d6373fb834e215d59147b2a64914439b81882f49a443b38dc` |
| Wheel built from source distribution | `688cdde0078a35817492f7c13287b91fab38de621f79bb728b24750450301580` |
| Synthetic software-only parity receipt | `5744820f8468f55b7f1314563c90cc3a88fa66402440bebced8dbe51fdd2cea8` |

## Admit strict bounded Round 72 corpus completion evidence before warehouse access

Read a bounded local corpus report, use strict duplicate/nonfinite-rejecting JSON and shared canonical SHA-256, validate exact native counts and source identities, and reuse the complete frozen certificate validator before opening the warehouse. The generated strict native corpus admission evidence retains exact identity 5362c08c0a5f3a1c6d222e6daf53e17834c93fd33c332efe7a70bd9a2e5b46b1.

The prior source failed 12 of 14 selected regressions. Source passed
all 894 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 19 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `266ad8d79be0a6c0f3810bd0e9308d4a6aeaf9073ce3b69db7bce4e78091057a` |
| Locked base JUnit | `6ca6e74c0640f61b76d4c548dee856823f76d239ed7a30d19699ab5ac46deaec` |
| Installed base wheel JUnit | `edcdc95f4e38738ce260644458d1a5f8a8acda0173daae81a3f7c3ecac947b20` |
| Prior-source regression JUnit | `dbf45c93658332b38930835b80c17f818c5cd10fb771ebcc09e3a442015b199d` |
| Source distribution | `b6aa7f8e6ada9dc8635239ac6198e46e8484a9cac94933ff00f0ec8d878d8ead` |
| Wheel built from source distribution | `ab290a27d2b53c17b9b16c575120ecfd4b95a1e552398c5d5a647c693e07ce90` |
| Synthetic software-only parity receipt | `2fb67c6412842c5b5cdb0f3de0da7271d5de09951cbf5cb8b1018bf7b578fed6` |

## Admit native Round 72 runner controls and preserve occupied evidence destinations

Normalize only registered native backend and memory controls, bound native thread and heartbeat values, and refuse occupied final report or metrics names before source loading. Retain prior progress when final evidence already exists. Exercise a fully stubbed local flow without any warehouse or backend execution. The generated native runtime controls and retained artifacts evidence retains exact identity 742e073ae092c225cf857abdc7d57d3c1ab5fb9d3ce712730a8b9815d44160be.

The prior source failed 9 of 11 selected regressions. Source passed
all 906 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 394 supported cases without failures, skips or errors.
All 13 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d592ac95c6491668fcdda8b2b2f5ee3053457b59af772df67bb4ce3d9ac8433b` |
| Locked base JUnit | `c60418e553d65f17c00b74955645787ef36f0d693fd2355c1364fd3a8c8bf3bf` |
| Installed base wheel JUnit | `d2bd52aef44b0533ccc33b2303ce3520bf7a27f6eee7232a449a7537373edfd5` |
| Prior-source regression JUnit | `a009cd17178b751dadcffd9a4f6078ba6de053a49ed9dfc47f5c92bd49796762` |
| Source distribution | `25c627921ef8d80daabeb0e28b0c88104acdd5cd180791cb355b199236b07688` |
| Wheel built from source distribution | `e90edbd4bbdd70175424a434870cd8acfe07b52719445f4f76d460a9c7f0d3a9` |
| Synthetic software-only parity receipt | `b5a13ca6b8579c59e4688998ac3c18df03df127b057f321ff5009f46a69a9fd1` |

## Support atomic no-clobber publication in shared JSON and byte storage

Add an explicit native replacement policy while preserving the existing replacement default. Use a same-directory hard link to publish a completed file only to an unused name; fail closed when unsupported or occupied and retain precise cleanup diagnostics when publication has already succeeded. Verify exact ordinary bytes and competing synthetic evidence. The generated ordinary atomic storage and runner artifacts evidence retains exact identity 64532dbedf629aa27474a19fce37b30b536c5e76b1f00c32a7c627c95f40c807. The first scratch overlay isolated the standalone tools namespace too narrowly; the source-only tool test could not import its unchanged sibling. Restore the verified namespace fallback and rerun the complete affected scope.

The prior source failed 10 of 10 selected regressions. Source passed
all 935 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 417 supported cases without failures, skips or errors.
All 16 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2f72c6492c2ee75a01418c7b0cb0295a64083b93378900bcbb6863ad5293e38f` |
| Locked base JUnit | `1fe6348caa218a27979bc941d1283f4c36a4efd2a88a3233d3b81986a2df9eff` |
| Installed base wheel JUnit | `be1b254fd8332f5a92ce78f7e5915ac29232b339bf52237f73ab1fde42bd39e7` |
| Prior-source regression JUnit | `5b29c7aa70b126cd8a8ad2682739984d9c7f509fe8ce6bc17a6bb0cbae859ff2` |
| Source distribution | `3aef1c346579c7874d50a82d08bee2e0427cecaf5e10e0d2d5f9184081af71c4` |
| Wheel built from source distribution | `caa524ac1e041225044a90a9bef8c9705a243d4ab9419dc1f2d2508bf621bc65` |
| Synthetic software-only parity receipt | `9026860b7fcd757033924b1ec36d42e0e97c9cb8e459d55f3144a08c315021ef` |
| Initial scratch-only overlay import receipt | `bf9ecaf0c1d89d9adf100db877f1a219d6f38476d4dc1467c2efb8546b4f718e` |

## Publish Round 72 metrics and final report without replacing retained evidence

Reuse the shared exact byte writer for ordered UTF-8 metrics CSV and strict JSON no-clobber publication. Publish metrics first and the complete evaluation report as the final evidence marker; never remove retained or competing files on partial publication. Verify exact generated local bytes. The generated exact local metrics and report output evidence retains exact identity b93b747381f73302870d122ef8ba0ed2ae58288b7137472aa6a25c7d9d4c04d9.

The prior source failed 3 of 4 selected regressions. Source passed
all 939 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 417 supported cases without failures, skips or errors.
All 13 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `4840225a8df4ca0b284fb7f27de6bb55a8af14aa83d22e0feecc3c1af401e847` |
| Locked base JUnit | `709a223274526dfd52177973ea263a28399f4cfad62ace032985941300082e7c` |
| Installed base wheel JUnit | `dc7bb26d30894cc34877d5ce5fc896e66bdc6892da660009337e6be3f293b264` |
| Prior-source regression JUnit | `00877973573f4eebbdc48f59e6221b2be809f54f004663892101410a6ad197af` |
| Source distribution | `5b9e05b87bc574b9c310f8de74e581d8686315dfcc2bb82350c3cd2f24467c4a` |
| Wheel built from source distribution | `0dca790d742481d4807db8be680a59830a88010960b73650330d2bac2d9c4717` |
| Synthetic software-only parity receipt | `924267497f6e11d714302d81d7f14c90093de9384471e8d72b75ac5a193549e0` |

## Document Round 72 standalone runner progress and CLI interfaces

Standardize the standalone runner, parser, progress constructor/call and CLI exit-code contracts with named arguments, output semantics and applicable errors. Preserve executable ASTs and enforce documented signatures in source tests.

The prior source failed 1 of 1 selected regressions. Source passed
all 940 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 417 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel. The source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f8aa6f7e6b50a0417676ab5776b74b3ae1c1b0fbda9ac1c0b93013442c9af5b9` |
| Locked base JUnit | `1aad6badbe7318925dd3c9014364724560b41561bbbcad47c53b075261e9adec` |
| Installed base wheel JUnit | `c9b2dd5691fa36740de2d80560f1cf4ff7b4298301eab821c67033f00652b261` |
| Prior-source regression JUnit | `912ae34fdedb032f20ed70c6806d6635a4e9a6bd65edda419676a0ee011850c0` |
| Source distribution | `362fd09de10759056e64b29e8b765e243d0f00b7fc15a221dc8c92421edde3cd` |
| Wheel built from source distribution | `1ad74941f19f069098be3bfbc3b0d72effefa69b2242250135fcf726310f1812` |

## Validate Round 72 progress payload before atomic publication and sequence advancement

Require native nonempty event names and strict canonical JSON diagnostics before any write. Advance the local sequence only when the atomic document is published; retain the previous valid receipt on invalid details or failed writes. Preserve ordinary progress file and stderr bytes. The generated ordinary progress and final report artifacts evidence retains exact identity be87f14925bb3a0d20e76ca96429713b04550b9df68a291e968c66f602b39cec.

The prior source failed 2 of 2 selected regressions. Source passed
all 942 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 417 supported cases without failures, skips or errors.
All 7 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `aa65016e7f78b8af5fd5615b8f5fcfd6368f860a329e43256816498b26b5f1f3` |
| Locked base JUnit | `89182006a383b1b84b6b1fdeea1e55054b0525201fb29d552fc1353793b58f91` |
| Installed base wheel JUnit | `596db78e0e9508a94fdfe330dfda793b33c8f9c41e6b28c665345c6e82cdf109` |
| Prior-source regression JUnit | `cae915ce0cb003ed06021baac00352e8662d235dcd39e0ccd18801faaab018fa` |
| Source distribution | `c3235210055e32064424c1b41eab7071f480253abed738097619522eba2af6bd` |
| Wheel built from source distribution | `48072dac8f71e2a7686d9e61a74d19d078d346d2be212af5e14ca223f7e6331a` |
| Synthetic software-only parity receipt | `023870ae4a3f8e95fb27d0dff0c5f7bb2de5dcdbd9788b945b0b80ccbe0b6783` |

## Fill one exact allocated price discovery fold baseline vector

Replace per-element repeats with contiguous native scalar slice fills on one allocated baseline vector. Compare generated allocation-only timing separately from the exact byte digest and retain complete ordinary report identity. Generated single allocated fold baseline and complete report evidence retains exact digest 72209bae44737605b5d4bf7144c0cd3d2456f5c29bb4644bc4b1cae1d43b5c1b. Three software-only samples per implementation on 600,000 generated rows: allocation_only median 2.246 to 0.559 ms, traced peak 4,800,944 to 4,800,784 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 943 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 417 supported cases without failures, skips or errors.
All 9 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `7dc68183e9ab90fc7c42f5e561a89eea480dc070468ffbf82b96e596d4d4d7ab` |
| Locked base JUnit | `d83e01a053d2c6cadb14e88ede09447f15fcb7c95accd1a339a08e3d2aefe57f` |
| Installed base wheel JUnit | `468b30bc0498cec1cf3c932fc54775ea99db0d8273f0ae69935a2f4e71c1f61a` |
| Prior-source regression JUnit | `14bbd3fcaf16a61aa312bd39f37d40aeb7234f54a263f2aa14d9ad352ce797b0` |
| Source distribution | `07c09a4a89028ae9119674296740c77303a7786aa0027ea42b05dfa94be57adb` |
| Wheel built from source distribution | `6d4992df8bbb8b547e3144bf2c8d28d085255803eb035e2fff6d0a6a505d1960` |
| Synthetic software-only parity receipt | `02c07416ec6c9ade92db52a24a0cae3dbda18c4e971835bb5c565d1ed724d0be` |

## Protect Round 72 corpus ingestion file and warehouse companion identities

Admit all source, warehouse, cache, final and progress paths with normalized and existing file identities. On terminal failures publish only independently safe evidence names, preserving the warehouse, hard-linked original inputs, companion WAL and cache directory. The generated fully stubbed ingestion and static contract evidence retains exact identity 93d5e9e9672f68927d2b42ce042533665ac2e0bb8906ff80ffff121831cdcce1.

The prior source failed 4 of 4 selected regressions. Source passed
all 950 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 417 supported cases without failures, skips or errors.
All 16 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ff6a44a2d154e903d6552a8e480106a176d19118138d596e2f523cf269c25961` |
| Locked base JUnit | `079eebb8277de0d985f2afbe16bd6573016eed9062030910e8b3219e01ceed0c` |
| Installed base wheel JUnit | `3197d3eac10e14a84aac956ab363002ee6870979e3d3e8b86e0eae7c0a596132` |
| Prior-source regression JUnit | `b045436dcdba1b0e982483eda45240dec35c19950500c440eefd3d16c96b7de3` |
| Source distribution | `6a22fcc250686ebe4a9fca62a2edea2201ceca979ca25051837651526376a272` |
| Wheel built from source distribution | `0cd7f62347869c416338419eefa1e39f0eb120583f84192fca909038eb852b38` |
| Synthetic software-only parity receipt | `384dc991cd6d55e345d8f899f12de09dfb88ef8d679389feb0557b48fada702d` |

## Preserve occupied Round 72 ingestion evidence and primary terminal failures

Refuse occupied final output before source access, publish completed and terminal reports with strict atomic no-clobber semantics, and retain previous completion progress. Preserve the originating failure or interruption even when secondary receipt publication fails. The generated fully stubbed ingestion and static contract evidence retains exact identity eff7d4287773ca648ca9074894e41163b7b2a8f78a310af3c41f6aff6643a278.

The prior source failed 2 of 2 selected regressions. Source passed
all 953 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 417 supported cases without failures, skips or errors.
All 18 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `2d32976dcf918f1fd20a28b4a38ca52622b3fd21b7770b238e8503b38f543756` |
| Locked base JUnit | `9ddf5b257a7b84e2913e70c057c0718c42e52d1147b8226e05c945b3194588c7` |
| Installed base wheel JUnit | `743eafbc80aad3a6a11858edd61fcc71ae2080916042146821f2056dcc08ab67` |
| Prior-source regression JUnit | `ee517d7ad19015d0ca7423d2f97d87e9184a56a34ef2b425440d5e9c39a0153c` |
| Source distribution | `cc72b7c01f20043ecd2a47b163073bfe989ab82bbe2b3aefa80c7eb20588c86d` |
| Wheel built from source distribution | `57dc67fb5f835332f8b9ce2b7b4d9cd8559fc5428fcd62e6afedfc9fc0600092` |
| Synthetic software-only parity receipt | `0b26722da6eb91fb3c79abe575e4b20ae991b4789893c2636ced1de7d6594c92` |

## Admit exact native Round 72 ingestion backend resource and retry controls

Validate native memory, thread, retry, heartbeat, timeout and uncompressed-size controls before source loading; reuse normalized values throughout. Exercise retry and final publication only with fully stubbed local source operations. The generated fully stubbed ingestion and static contract evidence retains exact identity 18b2e7de4526ab673ef2b7a025e24c6f25e015db6696ed14d8bf7db48b4a6ec3.

The prior source failed 7 of 9 selected regressions. Source passed
all 963 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 417 supported cases without failures, skips or errors.
All 9 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c1a4f6a569446cab1e9feb62f364c654f023b86231bc079eb5d276ce73ea2f4d` |
| Locked base JUnit | `ce6db70cfe5c94206747c7c106f7f22a75b4c5b9099f9645deb9a0d67947ae7a` |
| Installed base wheel JUnit | `4802334eed0cd9f6b7add3c41683cfca36b0ee36e5c8873cfe4e3ad953f7a6d7` |
| Prior-source regression JUnit | `bfe1152b2b00887c3de13dc58b8b2471943197479ce13c1b6b9348d7f2e8cc0a` |
| Source distribution | `10ca0184165bba4db1eba659b0468b301a57fdd51bd81e21daf5014d8a1c0dbe` |
| Wheel built from source distribution | `816e8f652a5d05483e9fec03a587e5a8d38a6377f5b5f2d0b182721b5ef31ca5` |
| Synthetic software-only parity receipt | `330bcf0e113097c865c55493592f1ab4bf4e8fb1f37ca47693153b297fbc342b` |

## Centralize frozen Round 72 certificate admission and correct the actual selected endpoint

Move the shared source certificate validator to the corpus contract and retain the evaluation compatibility alias. Correct the final selected day from June 1 to June 22 using the original static inventory; update synthetic fixtures and compare unchanged numerical report populations separately from the intentional certificate metadata correction. Corrected the selected ending day from 2026-06-01 to 2026-06-22 against the static original inventory. The complete generated report excluding only the intentionally corrected certificate and its two enclosing fingerprints retains exact identity 8b7b3615b9664780c0fa6f02e40a1ca43052a063e0d52912d508ed55aad24ec5. No original economic population was read.

The prior source failed 2 of 2 selected regressions. Source passed
all 971 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 417 supported cases without failures, skips or errors.
All 14 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `29a4847ed3db0ed62185e5683c9673e4ecc91a8d4815bc043c880388db454a06` |
| Locked base JUnit | `1cbd3ec98c1c5238990a0c65053edf9507f570d775a875d405e7dbe1950d6751` |
| Installed base wheel JUnit | `2d478248a13e8b38618001d68bef3cd2a44f77f1eb5ff42fd98fa576973aa149` |
| Prior-source regression JUnit | `a3d0a412f7a976344bcc32947dcd48f2adc9408487ccea89c15734031001450e` |
| Source distribution | `a418450c51f4e2aa24a8335725e040528af4ca22810cc647ebeadc4a31d29ead` |
| Wheel built from source distribution | `2258d3d480664c08d0f9995509f3523fb18673dff8424a8771b6ffe509aced49` |
| Synthetic software-only parity receipt | `966ce241ae473bbc77198d52a979beb98fbb46a00665d7c4beb765414bf58a3f` |

## Bind Round 72 ingestion certification to exact native source and aggregate totals

Use the shared complete frozen certificate validator before checkpoint or final publication. Cross-bind native certified days, sources, bytes and rows to the selected contract and accumulated ingestion counts. Exercise generated full-count stubs only, without opening a corpus or contacting a venue. The generated fully stubbed ingestion and static contract evidence retains exact identity b5b97cdc77e9ff1f3c50ec83038d8fba0191be50bcf5177ed501bac90f34a5ce.

The prior source failed 3 of 5 selected regressions. Source passed
all 974 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 417 supported cases without failures, skips or errors.
All 1 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `11b67a25c783df862765e5360387aeb6f156d430514a34606db910e97e81b927` |
| Locked base JUnit | `e83cb729b436c0ca0c87bba769b6c60874e6d9deebfc339bbbbafc2df639b323` |
| Installed base wheel JUnit | `b8fedb66e094fbe513025a522da4c4a1421b85e7f9b9bfc719519b9a5ffd44d9` |
| Prior-source regression JUnit | `64d249171ffadb54da5b868213454e52ff9210da0b98e8be491d3e97ed1f8002` |
| Source distribution | `4e5e2bd0afd9c573a5ef4bb3c2c9f23f4e0c7d74c183446171cbcc5337e529a8` |
| Wheel built from source distribution | `7fc449612197aa7a276b7556462138976582be2be678f5a93d96d12b4101f098` |
| Synthetic software-only parity receipt | `6319d7738c076abcdcc348c717307227934a32affaea5c746ae90fc8c82987cf` |

## Admit exact completed and reused Round 72 source-day result identities

Require registered native source-day result type, lowercase exact selected-day digest, period, completion or reuse status, stream counts, one-second row count, expected bytes and flow identity before aggregation. Preserve ordinary fully stubbed report evidence. The generated fully stubbed ingestion and static contract evidence retains exact identity 6563287dd53f27f94cea21f124de8a51de551ce2360d9bc0dab74acbd8ecc153.

The prior source failed 8 of 8 selected regressions. Source passed
all 982 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 417 supported cases without failures, skips or errors.
All 9 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d5e3c4f65492ed8bee99712916a46a26db6c40f7153e7646d6eae5510cba24ee` |
| Locked base JUnit | `9f09fe4957b2c60437826aa7b37212151038ac9db938ac38da7490f3f858b463` |
| Installed base wheel JUnit | `771ec62f8dddb8e1c8dcacb29c0170f7b5d7ea7b9a714697e58865d5e15c72a2` |
| Prior-source regression JUnit | `9fff4d9ffa28c40c4390fded1ec673b0e3be66d30d06c69637c289a48c7c6a65` |
| Source distribution | `f5964058317a0c6806ccef47689673b889c8d5a0cea7d26489c21384e32bcc2e` |
| Wheel built from source distribution | `c4bff36c68b30253cbabf0696e8a9402da5d69c7c5360498dc456b0535b631d8` |
| Synthetic software-only parity receipt | `3c49816319ae584adf484be10320ecc1d28fe137235a9241916e7af1c5f1e0f6` |

## Admit native heartbeat controls and retain bounded teardown diagnostics

Reject coercive intervals and non-string diagnostics before thread creation, respect the platform timeout bound, and preserve primary body exceptions while reporting secondary heartbeat or bounded teardown failures. Test synthetic stalled and failing callbacks without retaining any helper. The generated fully stubbed ingestion and static contract evidence retains exact identity 75c7ec272943a60c22ebfc8a69fd7e91010c3893108b1fa70aa6c92dea2a0cf4.

The prior source failed 8 of 9 selected regressions. Source passed
all 998 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 433 supported cases without failures, skips or errors.
All 18 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `409cfee888cbc38cf73fb6c370fcc38db686a456d7058840ef621b956d7b8692` |
| Locked base JUnit | `41934420a8f827fa8e0455afcaba5655323a07c35bd576886f8400b3cbc055eb` |
| Installed base wheel JUnit | `30e63b3b6465c389d518104a5e9d6cc45d16b3165e89a321139f7be2e268cbd6` |
| Prior-source regression JUnit | `4cd4b36a90bfb5fec2fadf89a7f7361b8c5aaecdf37fbd9902505b06ac51ca0b` |
| Source distribution | `b2507e52d8be3379bbfe1a131c728e39bb677bd58666d443dc0aaf2996eabdc2` |
| Wheel built from source distribution | `91b09038bd954fc6f61a1fc88b75e78e88f1e3187295fce74d1c510c31658316` |
| Synthetic software-only parity receipt | `6c69e91d2b4664c143947f1c39b0efe120ac7f97943e17ae43e6ebce0e770515` |

## Provide one strict atomic local progress writer with ordered sequence admission

Add a shared stdlib-only serialized progress writer with native schema, round, clock and event contracts. Validate UTC and monotonic elapsed fields and canonical JSON before publication; advance the sequence only after the write and preserve published evidence even if the line sink later fails. The generated fully stubbed ingestion and static contract evidence retains exact identity c21ef001ef026b3edbcdf38c339403e0062c7033a821e27268c36046c96f6852.

The prior source failed 13 of 13 selected regressions. Source passed
all 1011 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 446 supported cases without failures, skips or errors.
All 50 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d01d0a70ba55f982130d3601c03c94aefd9c0082eb0fd7c54820abd298180bbb` |
| Locked base JUnit | `f2c53505f11b0bf088a7e4a6141dc3787b12453e6a961dc039c5d144826856a7` |
| Installed base wheel JUnit | `a60ed2384f73785a5dc9f77c1be75ec54cd0e4749e15079d37e74e8c4704665c` |
| Prior-source regression JUnit | `89d8e013f43a0a1b5ffb00e97ed74996d5abd73184ea522456fdd6909ca547e2` |
| Source distribution | `c8969fc50a2796c778cda3635af6e701b2d0be0933ec5748de9e9f65075852eb` |
| Wheel built from source distribution | `6ff6989176958f16e872c4752671bddfe449d566d6e7a948b8772d25edd007c9` |
| Synthetic software-only parity receipt | `db60da07e66b072035c39b40b25e91ca592b5d7c32b7ab6bacdf0b329e5b107f` |

## Reuse shared atomic progress publication in the Round 72 screen runner

Delegate the existing standalone screen progress class to the shared atomic writer, retaining its schema, constructor, clock and output hooks and exact ordinary progress bytes. The generated ordinary screen progress and report artifacts evidence retains exact identity 388b4e8d91b4e45c07dfce88f9720078738008f57a4e3744ad30beb7f4bee65c.

The prior source failed 1 of 1 selected regressions. Source passed
all 1012 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 446 supported cases without failures, skips or errors.
All 3 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f64bcf56ff4253faadc17a95b1cf4163a5642e390b5afe4320407a64f8866cc0` |
| Locked base JUnit | `13257fd4c8d0a3fd720420da5b322c4adc882b2ef4bd1aacf920af06f1adb01a` |
| Installed base wheel JUnit | `5843323bdb0d84dd7644bf771c77d7f7e8cc518e536863faf34dc5a1753da7e3` |
| Prior-source regression JUnit | `143bddb959970e76a763b5879a43a4a39f77c88eedff33eaeb312d22ca943493` |
| Source distribution | `f34e6f4512587f4fbeb739935db40f2f746a22c1e89422cfdd255ab73ed02571` |
| Wheel built from source distribution | `d1e7ea304fe62e547182d1d6e80e58f20c076cb95d699d34590e8f3ef10e6e2a` |
| Synthetic software-only parity receipt | `1faca29fc8680745091fabf3e725889639cd0341e2bfe23d68ffe21fed242f2e` |

## Reuse shared strict atomic progress and canonical hashes in Round 72 ingestion

Delegate ingestion progress publication to the common native strict writer and use canonical source JSON hashing. Retain existing schema, local clock and sink hooks; reject malformed diagnostics before replacing the preceding valid progress receipt. The generated fully stubbed ingestion and static contract evidence retains exact identity fa916b367e78baa20bcc3635478753425c56bb115ffe6ea1a964c52578149340.

The prior source failed 1 of 1 selected regressions. Source passed
all 1013 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 446 supported cases without failures, skips or errors.
All 4 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `392570fd7c15f3313eb1ff0f3a1a649d5fe86e871c4bae5e5166a57135e510b4` |
| Locked base JUnit | `5ca789b52b8e401bb1c4272e2e516a16a12d5c6939cc684a74313cbb55ab3165` |
| Installed base wheel JUnit | `7fcf7ec5c2c2b9922892b0b8b82a902abafd430869391e4474e073c948f35ca7` |
| Prior-source regression JUnit | `56c5faf4149285418593fd060cb426459b798248bd7bf081f0cbfc3c81a19ad4` |
| Source distribution | `14dc5d8c0289f5b4cb928cdff2b337718d8d8ccbdb0b0a71a3628d8a6406bb33` |
| Wheel built from source distribution | `9e8c31b2ffe6d7888a3d3b10f4a9a246f9c0d374b6ccb8bf3d65b314877188bf` |
| Synthetic software-only parity receipt | `1ca47835faf50b5d870568603f5b90d7257c444981ffe77ca364969109fd90eb` |

## Admit native source progress populations and preserve first and completed events

Validate source-day and phase identities, native bounded counts and throttle interval. Always emit the first and completed events, skip intermediate events only within the admitted interval and advance throttle state only after successful publication. The generated fully stubbed ingestion and static contract evidence retains exact identity d897fc7982d631245a7d3dc97f7246e5bf590aac1ec4f0ed0a66c9254014ad99.

The prior source failed 13 of 13 selected regressions. Source passed
all 1026 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 446 supported cases without failures, skips or errors.
All 14 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `7dc1483f77bf081449e5cc93b682ba33b79797caf576201ac519c74d0845781b` |
| Locked base JUnit | `ed61c3581e0bd67aeb0f889677c2613a02c17ec3b5257cae19bfc82c9211ca4a` |
| Installed base wheel JUnit | `7ce246c0b2f6e0387feb2e1af0f0f681d59562c52f92665018cb207880dc0d8f` |
| Prior-source regression JUnit | `8c8fecb196319a74cf5f68256b2a59afdb8069fc738c7fd3bf2f977ebe49ca95` |
| Source distribution | `f12b9c9c2133e84b541c58d5842f5dfc35b75674d85f2c764b75d35e06a989b1` |
| Wheel built from source distribution | `de8007ab5c6e46ae8791d42ffbdda1cb0026cfb563ea9a8b8cc3c00d22999205` |
| Synthetic software-only parity receipt | `a25ad8a660f65d298ac87f3796edd409b33da18e154118cb35ab25fe7a600ee3` |

## Document Round 72 ingestion progress and standalone CLI interfaces

Standardize the ingestion runner, parser, terminal report, retained progress and CLI exit/error contracts. Preserve executable ASTs and enforce documented public signatures with source tests.

The prior source failed 1 of 1 selected regressions. Source passed
all 1027 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 446 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel. The source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d675582844824b4c647c5734198371fe8bf2df41935c1a91ff05e718bb1d4a9d` |
| Locked base JUnit | `47bd375d6dafc259d343a19d61211638e0a97f23774d4031427d0c6a72169027` |
| Installed base wheel JUnit | `aca8f70144dca62df2272937dd131e5e85e745e2b99d9c971728417b1f3812d0` |
| Prior-source regression JUnit | `42b9477234856c9f00054e0b5b118ab45e8e849980a217ca26eb83ec19642a1d` |
| Source distribution | `08341fdcac6d8c431bffde8ce214bfde049e31c447e3554b3d2a905777302030` |
| Wheel built from source distribution | `56af91d24fdb6465ca1e31116942fd5f84a03c8255f8d4ce53f9a06ce23edeba` |

## Decode each frozen Round 72 contract once with bounded strict canonical JSON

Read each static design or inventory into one bounded byte snapshot, reject duplicate or nonfinite JSON, and bind inventory file identity to those exact parsed bytes. Reuse canonical SHA-256 serialization and preserve the original static contract identity. The generated fully stubbed ingestion and static contract evidence retains exact identity a170977c798f3de420ee98c5f5a11c0e903e58ea52f921bfdcd79b012309d25f.

The prior source failed 4 of 7 selected regressions. Source passed
all 1034 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 446 supported cases without failures, skips or errors.
All 12 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d3d474604286014a4c835f72306491aeb5db8b4d43a91e44efe9b259f0028699` |
| Locked base JUnit | `dbafe255a745e47900145dc6da3b1a5bcc7b7a093fca141fda081ccd3f22b44f` |
| Installed base wheel JUnit | `95c617276e92a7fbf59572dfbb8615c0175d134f4cd4b6eb9f325d912c1f5ce0` |
| Prior-source regression JUnit | `b8b6f657e543f0703347a901a003ff14d2916797b46d4bf8442175377723be45` |
| Source distribution | `4b7b260cf89309e3b49c4eca121b0ab79216d5ce575766a3f3eb037453768ac5` |
| Wheel built from source distribution | `55ce34429880e83c22a490e01d42fb7dd3f16739a406c4b653e8dbc802222dcf` |
| Synthetic software-only parity receipt | `9f5e78e346c23c7d3c009e250a8435ecd2e49617f30e0b24155caf8c78384372` |

## Admit native frozen archive metadata sizes and lowercase source digests

Require exact native text fields and positive integer archive/checksum object sizes before constructing official archive contracts. Reject coercive or oversized sidecars and noncanonical digests while retaining native provider ETag and UTC normalization behavior. The generated fully stubbed ingestion and static contract evidence retains exact identity e00aa40ab7b236521940381b49ccd2f0e4996b0d93ed3f65e8e1a117b9c5e57e.

The prior source failed 11 of 13 selected regressions. Source passed
all 1047 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 446 supported cases without failures, skips or errors.
All 19 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `909c1ec59ac8e4274764168afea6f34f6042c9f430a7ce106c507f584e75d4ae` |
| Locked base JUnit | `efa64538c320f9ad36b1538395810b65fbf2ea396a9d54c239a54814606b9c2b` |
| Installed base wheel JUnit | `4c126a45c7569b61f80367c90640c2fb9217c74c0406a0fc273b073453c3d240` |
| Prior-source regression JUnit | `68a56c245e8155f21e073d8e9feda006ef2bafa4bc06b76151f5dcc36d55b8d4` |
| Source distribution | `67b8b5feeb1de4d5a20735e368e6b9e7e0a4625a1b563d882523c792c2a52a27` |
| Wheel built from source distribution | `f4e9136b5dbdb7e25ad18d508f6c68aaa0eb533b6c3b2a04aa3037d600540ef9` |
| Synthetic software-only parity receipt | `8a5de1d7d54104d181612a8d573a8b4994d7f92b0765d90acb34d53b0075b98d` |

## Admit native frozen Round 72 calendar and source selection population fields

Require native round, registered market/symbol lists, original calendar bounds, ASCII selection seed, lowercase selected-day digest, native compressed bytes and exact complete source counts before returning the frozen contract. Reject rehashed coercive static metadata. The generated fully stubbed ingestion and static contract evidence retains exact identity 32a5a72835ff2292bad92fc890e7e119da372bf634ccc9fd9203653b62f820c6.

The prior source failed 6 of 8 selected regressions. Source passed
all 1055 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 446 supported cases without failures, skips or errors.
All 13 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `f3d6ba3895ec0bbd294bbadeda7d593c42b22f94f1a5e1196a300fc93c78c8c6` |
| Locked base JUnit | `777892ae11f7c38ca93ddececb8ee83e6464e63677c1552dcb689bb27385106e` |
| Installed base wheel JUnit | `7e89ee23ab8ea6e0db32210da880e2c60652dc126f65f47216018590d974cfa5` |
| Prior-source regression JUnit | `45edfa7963dfe5c1ecce23732a3cb664a906ba933329da57b840a3ebb8f02ac6` |
| Source distribution | `6f13b7233438228f740733ef37dd757d9663f78c72b3d9f1397c19422eb27bb9` |
| Wheel built from source distribution | `97cb7897c6e0499cc00a881188367928a84e00a2688a78952f4c9c608a7d284c` |
| Synthetic software-only parity receipt | `5c530bf7245504fef10fec7332f379c3007bad97f02f73ed8beb9dbdd60e8ad9` |

## Bind Round 72 source admission to original frozen design and inventory identities

Require the exact original static design and inventory canonical identities after full native structural validation. Bind the shared corpus certificate to the same registered inventory. Reject structurally valid but rehashed alternate metadata without opening historical market data. The generated fully stubbed ingestion and static contract evidence retains exact identity 400199ff9caa3ec40ab3f2c4e689089aac687488eb58822ad82e1b061cede749.

The prior source failed 2 of 2 selected regressions. Source passed
all 1057 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 446 supported cases without failures, skips or errors.
All 5 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e83fdd5b734ca0b310cb6c48bfb8946dae90c91ed13ca62a1a3dbed0e05c27bb` |
| Locked base JUnit | `7a2f2ad1d4ad086b2c2e7f96f7d028d35b1ee35d8593767167b8d356b70f8720` |
| Installed base wheel JUnit | `50c7c3ae5b6d5f08a3fc7a353445e61cead365b42f47c09f96c204b6bf91d9f8` |
| Prior-source regression JUnit | `12a0ee4fd700ae6674ffb542cf69c6332fa3fdee23071dd33f72b43991ae687e` |
| Source distribution | `e0b943186db28cada55e0a8c7178ea4e93731bfbcfa33fcebcd3b330477046f9` |
| Wheel built from source distribution | `36fb5784c6577b6f65b4af9b3a72287d5536b5cc5d3725ee1f8e14ed55910642` |
| Synthetic software-only parity receipt | `a6af043f70ac7f4d46635694daa00bcad084869f6fb9a5953e9b3afd4f9def61` |

## Document frozen corpus store and shared heartbeat public interface contracts

Standardize the archive, selected-day, frozen source, verified store and certification input/output/error contracts. Add the documented corpus and heartbeat modules to the static public interface inventory: 665 distinct interfaces across 77 modules, plus the existing shared private/public numeric boundaries. Preserve executable ASTs.

The prior source failed 1 of 2 selected regressions. Source passed
all 1059 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 448 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed model modules were checked by exact installed bytes and location in the base wheel; the source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `32edfd87a109172e29d0605af849ef3e0e76ab9c93fc6be19fd5d86f0a84c809` |
| Locked base JUnit | `6b930ea289f258d74b2712e38384acde9d77e3f83ceef8a76defcaf41c01b654` |
| Installed base wheel JUnit | `e687e75e6c01591980d18a4d594d6bb6de5a9bc95e361bc247a05f1daa0e67e0` |
| Prior-source regression JUnit | `1cadaeb7fc51a311283a6041f2fbd8448458b37ec616c0b74d96f5e455de11f0` |
| Source distribution | `2b7a6f5abac4dae8602722174045234c359e88d0d3e9af90bdf7f139648c0466` |
| Wheel built from source distribution | `7d5dad2d7b1bf974e45420519d4e6931aa0834a89078afecd762a72a94f11c5a` |

## Admit native generic flow contracts and bounded corpus store controls

Validate native hashes, sorted unique native symbols, exact chronological day and archive populations, compressed totals and native store resource controls without changing generic BTC-only support. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

The prior source failed 17 of 26 selected regressions. Source passed
all 1105 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 448 supported cases without failures, skips or errors.
All 41 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `d56a89c72963704cd439937e56d2e8c117858ba2921172228bad5ad164f82c09` |
| Locked base JUnit | `82f711aff3ced80ff4d9946d787b0719a6da377b0afe90571ed9b4d7e748a0f4` |
| Installed base wheel JUnit | `400d854a4792f68a97389320f085f909d7f690d99a27f60f796cddb9964bbd3f` |
| Prior-source regression JUnit | `97dd1c3b1404caa9a9e53211fcd1ad2b90a2b448abbfcfcb6a2ff7df7194a9fe` |
| Source distribution | `4ce2737573cf11d66e1844d7442367934dd43082bb986cd339fd1cdb27406e8f` |
| Wheel built from source distribution | `f630a332283fe99846c4ff9dedc304c0e7755e41ac904dcee5035eed2b056dde` |
| Synthetic software-only parity receipt | `b1283a78103748eeec8fd8ae734541d7970c04807ea49861f7580c5a29ee6178` |

## Admit complete corpus day and native ingestion controls before request or mutation

Reject read-only mutation, nonnative bounds and invalid day identities before source operations; retain caller-owned falsey request sessions, native verified records and exact UTC clocks. All request paths are stubbed. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

The prior source failed 10 of 12 selected regressions. Source passed
all 1117 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 448 supported cases without failures, skips or errors.
All 24 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e47bce6c99960b29431e4128f14770b5724ba7cf34e0d9b05a509c55caa57a61` |
| Locked base JUnit | `90a8f7d10031f4a5709fbe14a44de8382b87e496d924195f289e393bd850e4ec` |
| Installed base wheel JUnit | `20665ed9ec2450cf37334394c7eb0e879932422aa883f866511a8d4c9d470b8f` |
| Prior-source regression JUnit | `a9941f2bb474dcb5169777717b3850f9bd81951af3badb2229b3d1d8374f506c` |
| Source distribution | `95e36600844b0b9376adda05bf5cd50807bf27353d5c5e7c202e71e34cfa59e0` |
| Wheel built from source distribution | `df8091e7672d84c2124d1ca2a97dd9d4121b60cbc97a835ce492794ed3f37e0b` |
| Synthetic software-only parity receipt | `b1283a78103748eeec8fd8ae734541d7970c04807ea49861f7580c5a29ee6178` |

## Bind retained corpus certificates to complete source manifest and aggregate identities

Share the source admission boundary between both certificates, recompute the original ordered combined flow fingerprint, reconcile native source audit totals and verify manifest clocks. Generated local transactions test invalid evidence. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

The prior source failed 1 of 1 selected regressions. Source passed
all 1118 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 448 supported cases without failures, skips or errors.
All 26 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `37b40428c8b02133e65018e896dfb192117f7481e56a37f85fb8174c9b142c62` |
| Locked base JUnit | `f95bd40ee00d2a705353610be92c71f26a9d224528d7526bf31c12ff1245c324` |
| Installed base wheel JUnit | `8afbfd0994c90e0aec4a7a60caaa82010ccc255b7cfb25e35754452b1df959b0` |
| Prior-source regression JUnit | `07d6a1781d37c83d60cf60a012d023defc075d74f1100a549edfa3faa3d11a88` |
| Source distribution | `774ea5cf98dc39f6a414334beab65493a0b0182b83ca24df1e69e7b88ba00ebd` |
| Wheel built from source distribution | `24c028da9799ec73fad06b976f8fa375e5a2393a41401d6b4d7898761abe1c4a` |
| Synthetic software-only parity receipt | `b1283a78103748eeec8fd8ae734541d7970c04807ea49861f7580c5a29ee6178` |

## Share exact physical flow invariants and grouped source totals across corpus certificates

Share finite and nonnegative flow, trade counts, OHLC and age constraints; compare partition counts with source audit metadata and use one grouped fact scan rather than two day fact scans. DuckDB 2.0 numeric isfinite semantics are documented by the upstream reference. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

The prior source failed 1 of 1 selected regressions. Source passed
all 1119 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 448 supported cases without failures, skips or errors.
All 17 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `65e0fa7178501039fbe4004b77bdce845e575dd54c7f1bf23d46408d18d529c8` |
| Locked base JUnit | `df531fa81c8ab2a32b4eb1fb4e212c629f8263e7c8432478915f08f9036b3781` |
| Installed base wheel JUnit | `323e6551cf8d3b259a8a3647e068d257ff72c3cd01d67bcfd908ac23f3898998` |
| Prior-source regression JUnit | `c17c06cd908d90ef0fe814c76194227b6e98e10b6572a5b797aaef487866aca5` |
| Source distribution | `9b8b620a7496f41818aac6ca4e3145fc7d7c9fd3524e8886985a06ffa11178dd` |
| Wheel built from source distribution | `4303d7d8993dc92793d57d334f1cc4ff56cd064fed55ba0fe0ebb5563f19842d` |
| Synthetic software-only parity receipt | `b1283a78103748eeec8fd8ae734541d7970c04807ea49861f7580c5a29ee6178` |

## Reconstruct exact retained stream fingerprints in bounded corpus partitions

Reconstruct original source audit and physical array digest in one native symbol partition at a time. Require exact fingerprint replay before retained-day reuse and support explicit full corpus fingerprint verification without changing the ordinary certificate schema or opening real economic populations. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

The prior source failed 2 of 2 selected regressions. Source passed
all 1121 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 448 supported cases without failures, skips or errors.
All 30 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c32f26fc07592f952971e0f1836b9590c7eebfa307e071c94495b0690cfab37a` |
| Locked base JUnit | `dd6e84fa83dbdd4b4c63b56637f9a0b441f7310bcbbad3eacc033b6d238daa63` |
| Installed base wheel JUnit | `d5855c5b46e064876dc7673f55a2775c50ddb570189517b9a147d4ab1174877a` |
| Prior-source regression JUnit | `fae8255a936c0656cf55d7262aeaf87b79817fae33a88f5cba7db3dccab53884` |
| Source distribution | `8f673768f0e1151ce6d3e2afd4a7629480ffd00f661312633178852be264ad7e` |
| Wheel built from source distribution | `aa8cb010bd5a03e655df74202e80ac56c5be52ab8bd4b5159d81f8e5d9505f1e` |
| Synthetic software-only parity receipt | `b1283a78103748eeec8fd8ae734541d7970c04807ea49861f7580c5a29ee6178` |

## Require exact retained fact verification before Round 72 completion publication

The standalone corpus completion runner now explicitly requires the bounded full source-bound physical fingerprint audit before checkpointing and completion publication; the generated orchestration retains the same report and progress identity. No historical inputs were opened. The generated fully stubbed exact completion audit orchestration evidence retains exact identity 4d629efd810881cb3e5abdd5a9a0962d683ee9ecf11a45501a189907b6b59616.

The prior source failed 4 of 5 selected regressions. Source passed
all 1121 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 448 supported cases without failures, skips or errors.
All 1 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `fdcc20b0fc2e3dd27bbe2e3d62031acc2d412552e45e6cc936204cb855f0df9f` |
| Locked base JUnit | `4e981df5b5bd778c0af251cf604bea0f9d689dc543880251bd6d17a4f570c829` |
| Installed base wheel JUnit | `69dac8b47fcfca2a01fc9f2a98d25b299338f0e6e7f6e26ed421d7c7e44e2dd7` |
| Prior-source regression JUnit | `78461a47e52e8132735cd99bcc2e160fce5b79ecc44ecf5652ca66ddc7ae9b61` |
| Source distribution | `bed8b092906395bbc1bcc480fce71979b0b3fb041ec8146e6d0cd249f351d351` |
| Wheel built from source distribution | `42f807c6c7a9c0146095d84a1e2654e29a00d463f12826fcd2c306b46497ab4d` |
| Synthetic software-only parity receipt | `018dba2befd49ba3dfd9cb5e4b79d168f5e18e0808c9e1a1dc5c4cec6f0e9c46` |

## Admit native source flow clocks arrays audit totals and parser limits

Require native integer, unsigned-count and floating array dtypes, exact UTC grid, native resource controls, zero untraded flow and reconciled audit counts, source identities and clock bounds. No source archives or market records were read; all tests generate local CSV rows. The generated committed day and corpus certificate with exact static contract evidence retains exact identity e3623bb2f9b93aa91d1adaabdc73bed34c866fde7e407950a15e401364b8e7c6.

The prior source failed 7 of 10 selected regressions. Source passed
all 1131 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 465 supported cases without failures, skips or errors.
All 31 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b1e912eb2398709ff3587834b16ad8a76ecbb1fb8b9d1f987c633f801cdacaf3` |
| Locked base JUnit | `df18d7dfd0cd0791b129e13ae16727f1d1ab75ff0a6b94426bffc269a99b0770` |
| Installed base wheel JUnit | `6ad7225f9fbbaa42b05a63a60fdb6983d80fc7504aae115769f9fdcb424a4c7e` |
| Prior-source regression JUnit | `8c95102710778d94cd659435bf326d8b4e1e54d7d2017f6fc818d67b65cf6435` |
| Source distribution | `6f0fc600048e8fb6f4936fc00b9c6760eef9850ca44e17a82c0d4ae75029c024` |
| Wheel built from source distribution | `eb29c061964dfe45e5dccb4334f3295023d4810cc86eff6dff8b5fb2f4c29ed2` |
| Synthetic software-only parity receipt | `b1283a78103748eeec8fd8ae734541d7970c04807ea49861f7580c5a29ee6178` |

## Vectorize causal flow price carry and validate the complete retained population

Replace the per-second Python carry loop with a bounded native prefix maximum over observed trade indexes; share exact causal price and age validation, including leading missing positions. NumPy 2.2 ufunc.accumulate is the primary reference. The complete generated 86,400-second flow fingerprint retains exact identity 5ab7f229300f387bdc019487e3c64a00605a556d87b3a88bc35fb835306f3fb8. Three software-only timing samples per implementation: median 99.653 to 18.458 ms; separate traced peak 10,824,081 to 12,985,205 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 1132 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 466 supported cases without failures, skips or errors.
All 19 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `71d059d6a3bfac9eca291ed8d90b426b7d826fa87090ddd8a2ef47491cca5185` |
| Locked base JUnit | `d769a26aeb0b13d2af12a6a49d9572aa06c2ea59e6dcac54bb55b271963fedc1` |
| Installed base wheel JUnit | `223f1e45b5a4f8aefe15839b0cbcc8a736e5d67702a74cdf4de8aff74f05594d` |
| Prior-source regression JUnit | `aacd425f7e9e9de0457e8c70300cdbe30df5f0469b09791ed100be89f1621c23` |
| Source distribution | `8053456dbdd4c898d36d1c516dd152730e200585e6c3f6dc187a5e62d5e743e5` |
| Wheel built from source distribution | `3e75e3e6f60bb6bc6ed70f8c539eda6e189591b10ff045de712ec780b9454bdb` |
| Synthetic software-only parity receipt | `e9733bbb4da1b0b1536330a408749226c7c9477c1474d6aba97db7d0f528a2ba` |

## Compute each newly validated causal flow fingerprint once

Separate the structural and causal population validation from independent digest replay. Newly aggregated data is admitted before calculating its fingerprint once, while externally supplied records retain exact independent replay. The complete generated 86,400-second flow fingerprint retains exact identity 5ab7f229300f387bdc019487e3c64a00605a556d87b3a88bc35fb835306f3fb8. Three software-only timing samples per implementation: median 26.752 to 14.812 ms; separate traced peak 12,985,211 to 12,984,679 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 1133 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 467 supported cases without failures, skips or errors.
All 7 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a34f22da680491a98c4b6d225194db02847c4d8cc736b3c12376973a2f65204a` |
| Locked base JUnit | `e41522e185eec8ac59cd9f2df9268f5ed031423ea5602be34eaa37044c711b92` |
| Installed base wheel JUnit | `3d736a38aae53ca9c676c453a933b6c31e626db11da91b683b4d026cdfa4800b` |
| Prior-source regression JUnit | `109d24447cf50d47d85269a135e6370affff48df4565948ec24808a0e53e07b3` |
| Source distribution | `802c757438e5d2ea06584cc183b541ea62df16396380aadfab91aa19de596421` |
| Wheel built from source distribution | `f8d8d008fba0d34f3fed0b4dae801f49e0e18af8274e9f702c407ada7405f16c` |
| Synthetic software-only parity receipt | `026ee437a165f92aecb84466f19c311982ea4b958b06adafedc6df7a26d9d284` |

## Document causal flow ingestion and retained public population interfaces

Extend the maintained public interface check to all four flow entry points, with complete Args, Returns and Raises contracts. Runtime executable AST remains identical.

The prior source failed 1 of 1 selected regressions. Source passed
all 1134 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 468 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed model modules were checked by exact installed bytes and location in the base wheel; the source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `7dfd9f74b6ea3b09f65346e9dab3e330cd9b25c56786e2b4ff08e99536e74a2a` |
| Locked base JUnit | `1540b595f2f55472bc41c90dc621891c4210cb75fba3e0701dff4c12665e471c` |
| Installed base wheel JUnit | `ba3b552da3145acc30c180c485a9b3173598c60d62a2211a5bb7a8484f458baa` |
| Prior-source regression JUnit | `afcf32538d59256a5a8a9cbfa3e2a72daccc4e511d547b2944deb380cfd25d69` |
| Source distribution | `0c83c10e23259d9285e9f0b802c97c6c1745c6042fd8eeda9ba0ca04318c62af` |
| Wheel built from source distribution | `dea0c7551a13a9c91078662c74e8f6d80ed09d54c4a829e23284194ea962309e` |

## Replay exact source fingerprints from already loaded development model inputs

Share complete retained day source metadata admission and source audit replay. The development reader verifies exactly the native slices it will use, without another fact-table read or a terminal holdout read. Generated local corruption checks verify fail-closed behavior. The generated retained development input arrays and corpus certificates evidence retains exact identity 15ef50477ad48d81f1d1fbd110f3c4e4375707ca01234bc38523e05f81c4c994.

The prior source failed 1 of 1 selected regressions. Source passed
all 1135 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 468 supported cases without failures, skips or errors.
All 26 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `3a51313d01a347768dab13604944514390929f77a832cad37e69535a54130d2b` |
| Locked base JUnit | `3d83c7e14144eb560d3b1bac82b2b9f77f35dc12abdbe6a72a2527035558e333` |
| Installed base wheel JUnit | `8c6c4ea9512c6772576dbc6425d191d0f6f5d48512ce3bcc26b0369301f15fd6` |
| Prior-source regression JUnit | `5cdcbfbd9944c64cbd92bd254d9a31423df553d6c6d9eb218d977bf3cac46339` |
| Source distribution | `2f74a8770c86c72f0255595b270ba474bb3f908e8b9a52b5db0661cd8d277d5f` |
| Wheel built from source distribution | `87d349d384d07464348f323961d4b33cfc5fede0e19fda72baac4bafb0cbee45` |
| Synthetic software-only parity receipt | `7a02430d77062a0bd3e67f038933588cf17380602fdc960a787c8d7b347f0f15` |

## Reuse exact admitted per-second flow count and notional scalars

Hoist the fixed uint32 bound and reuse each per-row integer count and squared notional rather than repeated scalar extraction or dtype lookup. Keep sequential arithmetic and complete generated flow identity. The complete generated 86,400-second flow fingerprint retains exact identity 27e8c470d8a51e238ca742c2a6421ca7d068282e57d839eea530c78e3f0a4b7e. Three software-only timing samples per implementation: median 532.743 to 444.822 ms; separate traced peak 11,979,812 to 11,979,812 bytes.

The prior source failed 1 of 1 selected regressions. Source passed
all 1136 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 469 supported cases without failures, skips or errors.
All 12 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ab8a85dd347957643f84816b491eea2745da4fc10f3d4c6def830d853ac8a5aa` |
| Locked base JUnit | `ebc16318a247ffb01c4028bb514e67a30af537ed78166a90491c9af8d03525cd` |
| Installed base wheel JUnit | `81929653ecac6d30a546e73a3ad29f7632f50e5f4197222640fada47114b1379` |
| Prior-source regression JUnit | `caf624c25736d8f9890eec83566ca249ebc97c92fafa4c36452f0dcd5ef2868a` |
| Source distribution | `a80c9f028421e243e41900a6aeab075fcf1c6f7b3a634593773f454c5222c92c` |
| Wheel built from source distribution | `9bf09ca169534731b3f2ef60f7ec73a93c89f66032249d24d576d9cea9c73ab7` |
| Synthetic software-only parity receipt | `b18dcdcddc012658276661b15515fafe055c571951f2ea6875ec20d677c54204` |

## Read and bind one bounded strict BTC history inventory snapshot

Use shared strict finite JSON and canonical hashing with exact native lowercase inventory identity; bind the parsed payload and file fingerprint to the same bounded read. Compare generated inventory and original static metadata only. The generated BTC inventory and exact original static source metadata evidence retains exact identity 3ba7992a43a3d59d9ac7c65d6657f9cb3196754639c0b60c9bf8055952d3554a.

The prior source failed 2 of 7 selected regressions. Source passed
all 1143 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 557 supported cases without failures, skips or errors.
All 10 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `3884604a589ef43dfb74f7c47c25979ad93fdc084ef2a1c060c9b6f91852fea6` |
| Locked base JUnit | `19c10d70c52658e67096b7d791e0fe228b146a186e9725c941758f8c27035794` |
| Installed base wheel JUnit | `be32fb14ed2cd371a75017e90d94d206803c33fbad254765d77d0ff2fbc00f7d` |
| Prior-source regression JUnit | `dd05d93cbb9c24e5dad98402ce67ef748ecd1ab005107a77257ff9898823c9c5` |
| Source distribution | `20f0129b4a6861e0fe331fb35645fcc790b2936ac44658d1f4cc0bd33cc28617` |
| Wheel built from source distribution | `90f1cf4a97298931764e3ce104249d9100c107158f79e252f84f9770a53c5e9b` |
| Synthetic software-only parity receipt | `681d7d7385a6f700b37f43b0176169344c4f2673b65a59e18c4d62d5f33bb3f1` |

## Admit native complete BTC history selection policy and source-day population

Require exact native frozen schema, range, storage and non-authoritative boundaries; recompute target-blind complete-day selection fingerprints, ordered archive identities and native byte totals. Bound the interval before materializing dates. The generated BTC inventory and exact original static source metadata evidence retains exact identity 3ba7992a43a3d59d9ac7c65d6657f9cb3196754639c0b60c9bf8055952d3554a.

The prior source failed 13 of 14 selected regressions. Source passed
all 1157 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 571 supported cases without failures, skips or errors.
All 20 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `ef282642c0e9a43aa37500a5adee9902286d4549d2d43cea0f745d272ac23469` |
| Locked base JUnit | `c75adb190301174c74aaecd61b23b60f680fea3f3011ecbb43381e55f2b2175a` |
| Installed base wheel JUnit | `99ff1be1617b02ebc9b26eb53c1d4665a2f6020dd490010865ca9cfae7368c66` |
| Prior-source regression JUnit | `c25890ccbf4a573a468ff2f69bb77351bc6e4604720a67ec66cb63e9bf4f3249` |
| Source distribution | `08d197f1c6768eb814ff4cf2761dcdbbd747a5bf248cc12f6c4876fee44cd309` |
| Wheel built from source distribution | `df9eb2c8ac4f05e82a0485bd44fb3acb24fb5dbf0d17f5381f70f4d02ae3d838` |
| Synthetic software-only parity receipt | `681d7d7385a6f700b37f43b0176169344c4f2673b65a59e18c4d62d5f33bb3f1` |

## Admit native provider listing metadata and select BTC history days in one traversal

Reject nonnative provider records and bytes before inventory construction; normalize native metadata once and select chronological days with a single traversal and explicit duplicate detection. The generated BTC inventory and exact original static source metadata evidence retains exact identity 3ba7992a43a3d59d9ac7c65d6657f9cb3196754639c0b60c9bf8055952d3554a.

The prior source failed 5 of 7 selected regressions. Source passed
all 1164 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 578 supported cases without failures, skips or errors.
All 26 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a2214e126ea228f2a87d07e60e62b59295b3abf25936568464bf2a13537e1f1e` |
| Locked base JUnit | `6279318719cbe826b57d5366bae38967e71c191f4ab23d38f6c2085d7f12c896` |
| Installed base wheel JUnit | `007f98c382c436e238c6c9ff08a856b1036feaf8566cd55af61855eb85b3e755` |
| Prior-source regression JUnit | `ae393c7bc4ce2638ffebb4207d645e8ba5e38a3234b3775e5a177d93a47d13bd` |
| Source distribution | `1d2c8fd0e3757bdee29b094e152c9793732c3145714c6f2d29e4e87c9d366ca2` |
| Wheel built from source distribution | `72c2dddd769b156c386b7e58d864306033dd9b3e513602fbbd35b9fca2046314` |
| Synthetic software-only parity receipt | `681d7d7385a6f700b37f43b0176169344c4f2673b65a59e18c4d62d5f33bb3f1` |

## Protect BTC history source paths and publish synchronized status bytes atomically

Protect inventory, database, cache, status destinations and warehouse WAL/writer lock identities including hardlinks and cache descendants. Bind the canonical original inventory identity and reuse shared synchronized atomic bytes while preserving ordinary status formatting. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

The prior source failed 8 of 8 selected regressions. Source passed
all 1174 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 578 supported cases without failures, skips or errors.
All 27 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `1725e54ef38388ef74483efbe5927b87b5194f1305c5e5b634ebd6fceb5b6707` |
| Locked base JUnit | `00a2ac65e937bbb6e36395c82c87cc6639ac8e4274e4ff553efc97c332318ce9` |
| Installed base wheel JUnit | `c11c790d9b49e3cb54e219ac736d46c8a867b9f6b528b4e0dcce1bf10fd878f8` |
| Prior-source regression JUnit | `30e11a6012fe8979e51f60ce97da813b9b7e5f970791d5d1699acdddcdbe1e5a` |
| Source distribution | `1386588a36d42430d78c0d8ce00d7aa00990b505e75077490ceec68523bf2847` |
| Wheel built from source distribution | `7c223774c41479aa4283fb8958f2cb9d98ebbf7835b9ced2b9a41901d16363e1` |
| Synthetic software-only parity receipt | `55168fd625b15409bfa46d09e90cfd3f9049a3e11cf03a6540222526c86c4ae7` |

## Admit native BTC history status timestamps counts and latest receipt arithmetic

Reject coercive or inconsistent status and latest batch populations, exact native dates and timestamps, inventory and flow fingerprints, and compressed-byte arithmetic. Reject retained archives without scanning the remaining cache after the first retained file. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

The prior source failed 1 of 1 selected regressions. Source passed
all 1175 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 578 supported cases without failures, skips or errors.
All 58 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `8bc8d64ce8b1e1b54b1acf07afcc10b96fa4e5de5a1a7630961010830a8e24ef` |
| Locked base JUnit | `425a23fb7a874766f79a8f2645002418c4cf720fc53db6cd4229b932fdc94108` |
| Installed base wheel JUnit | `d0103bf2e9cd86392cbe794398bca40b4a2d103054de6f57f407107770b7089e` |
| Prior-source regression JUnit | `361bb58fc84b8f5cff7a81af5f8de93933362fd2f8da954f9ca228c39aaf42bb` |
| Source distribution | `20b3ed73633b82be8c4ecfe91020ba4d024c423cd7dcaff5c381a01db9243afb` |
| Wheel built from source distribution | `7bac313c41c597f9797f41607d80e0720ccdd9adc7777e0672d72a42ae410ef1` |
| Synthetic software-only parity receipt | `55168fd625b15409bfa46d09e90cfd3f9049a3e11cf03a6540222526c86c4ae7` |

## Derive resumable BTC history status from one verified retained subset

Unify completed periods, aggregate status and latest receipts with exact retained manifest and grouped physical certification. Require exact fingerprint verification before status inspection or final publication; initial run selection uses the bounded structural admission. No original warehouse was opened. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

The prior source failed 4 of 4 selected regressions. Source passed
all 1179 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 578 supported cases without failures, skips or errors.
All 25 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `4426e2f9dfd14a48436e04c0a541f25b55230a6e5280891ed2cce3e95a5cd5c4` |
| Locked base JUnit | `4939c00d76ea6aac320a995c63f2774c01ab4ed56670b2b3745bc8b73ac153df` |
| Installed base wheel JUnit | `226908cb9e5789776fe182d6d5c7c31ac060c0af3e52b188ed7b599b22b9c0e2` |
| Prior-source regression JUnit | `f119205bb2d526b2fd62a6f942ba27195a75f8d82bac1223d3f6e6c6920507d2` |
| Source distribution | `cc08a586ecde076ffc3d6c1088f00a98e70b29227e9ffd33eef01396fac6a245` |
| Wheel built from source distribution | `6e23ec8c111e9baa819a202c6327562321067ff9189623b7f72f119f6a5848a7` |
| Synthetic software-only parity receipt | `55168fd625b15409bfa46d09e90cfd3f9049a3e11cf03a6540222526c86c4ae7` |

## Admit BTC history runtime and day receipts with native bounded source progress

Admit native batch and runtime controls before source work, retain first and completed progress events and retry behavior, verify the completed day result and reuse indexed chronology instead of repeated linear scans. Source operations are fully stubbed. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

The prior source failed 3 of 3 selected regressions. Source passed
all 1183 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 578 supported cases without failures, skips or errors.
All 52 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `a73d7480216247e8e088363772bdf0ef4afc7789e0d0c582e317ce73c26352ed` |
| Locked base JUnit | `e6e2d49f88ca8f11b5708bab6dceeb2c7511646d741b29d34229276db96bc6e9` |
| Installed base wheel JUnit | `04221a06e980296cf48bf9fe4be376945423fdab5388b6b117978e94bfe25945` |
| Prior-source regression JUnit | `5a44bc1603e8ce56440f585e0e6944e11f8c4f90140c9b725cc94dc20b37bb4f` |
| Source distribution | `2bef6c983096b153c1463ab56f5b51e849316616b5cf623d979e9771ce208e52` |
| Wheel built from source distribution | `92834ecbfe8cfd72e207f2e4b2ff3a8db79aa6cfc2b91f83ec908643e47b36ba` |
| Synthetic software-only parity receipt | `55168fd625b15409bfa46d09e90cfd3f9049a3e11cf03a6540222526c86c4ae7` |

## Document BTC history inventory public input and output contracts

Extend the maintained public interface inventory to both BTC history inventory functions. The runtime executable AST is unchanged.

The prior source failed 1 of 1 selected regressions. Source passed
all 1184 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 579 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Changed model modules were checked by exact installed bytes and location in the base wheel; the source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e2797df51dc77ddf8190cbc2d11511a5bd043c0d16456f2c71c9a8244dacfeca` |
| Locked base JUnit | `84d790d58eb5189d1444c19acd83349775ac07a16d0ecd7717acff4c54246682` |
| Installed base wheel JUnit | `651d90ab921c741235f6cc0482370c9c756aaadb976026d299ff81ee27d41c21` |
| Prior-source regression JUnit | `8165aef337b13767a9ab91dcbc87d51e94fc6d73ac1d318d41740b1c5ea895a5` |
| Source distribution | `b2e350d3b706fcedc0edeb661c7679bab71ee9336854914a4e9ff8ebd3361fbe` |
| Wheel built from source distribution | `0736762bab9cf027f2319c8be907392a11529ffb16f63af060c7b25cf9ca99ce` |

## Document all standalone BTC history runner input output and error contracts

Standardize named Args, Returns and Raises documentation for 17 standalone runner, status, admission and progress interfaces. The runtime executable AST is unchanged.

The prior source failed 1 of 1 selected regressions. Source passed
all 1185 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 579 supported cases without failures, skips or errors.
Only documentation and its static test changed; no application executable lines changed. All
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel. The source AST comparison verifies this documentation-only change.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `57b4bddd097fe689c00e30f03b413831cd69ea42df0c70f5cc367994a2afb776` |
| Locked base JUnit | `89a9a2908175ecc7cb283e6e220a07bacc70989acf3c5effddc815624f01f36d` |
| Installed base wheel JUnit | `08111a57adb629d521673b2ee881b3ecc68cf631bee1b163667b515548f3a016` |
| Prior-source regression JUnit | `92c3a45b288d426ce1bd6262acc77069cdf5815975672e01824438964275a4cb` |
| Source distribution | `f01327f5ebf05761264050b4985c1fa8dba5c7dad19f9aa2c1d5991d98749390` |
| Wheel built from source distribution | `3aee8eaf1a25e556e0e7bcdcc54350aa5ae874ae5c3bf1b8dd539449b8d16d98` |

## Protect the original BTC history inventory and atomically publish only new destinations

Validate date range and native request timeout before listing. Refuse the canonical frozen inventory destination, symlinks and occupied paths; publish strict finite JSON only to unused names with atomic no-clobber semantics. Generated provider stubs test normal and competing destinations. The generated new inventory publication bytes and listing progress evidence retains exact identity 37e234585007700d160103b1bd5b0d6b9d7d49252c5c642ce12f1a86b2a7d120.

The prior source failed 2 of 3 selected regressions. Source passed
all 1188 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 579 supported cases without failures, skips or errors.
All 11 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `03e28cc0ff99bb2815078f08d65dfb59229d2e35eb0648eb9399a1a66432e3f2` |
| Locked base JUnit | `4376eec1efa5dcfed3ecdea8d802ec9d22ad6c6d4331d41bfc111cf23de74460` |
| Installed base wheel JUnit | `c9a1bcdd3c3efbb403d662ce48c824018107f19deac09faed2384a3b46315dd8` |
| Prior-source regression JUnit | `a6655a38787ba68ee9bb261ae4b88998526581f54927749f048e0a76727e0aae` |
| Source distribution | `52b5d86145be8a876d8bd6a9082dc0ae9ff7a8e7d276ac4b6a62c941cfc477c1` |
| Wheel built from source distribution | `f89651b9fff60b8fd9c629225cb37046d782f3a9a26a8c695b1e33f5031a5f91` |
| Synthetic software-only parity receipt | `9b557873be1ed8b6fd80380a6ee009dc458fd4f37430da22cb5ecd0344765964` |

## Keep exact BTC history certification observable with the shared bounded heartbeat

Reuse the shared bounded synchronous progress heartbeat during potentially long exact source and fact certification without altering completed status evidence or ordinary fast-path events. Test only synthetic status and owned context stubs. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

The prior source failed 1 of 1 selected regressions. Source passed
all 1189 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 579 supported cases without failures, skips or errors.
All 6 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `1e752b1873aff18d5310542bc03e5c1317a3c39c91cc660d60433539be8632f0` |
| Locked base JUnit | `31baa83abacd0ba64e575ac3cef3c70e960634543686bc573449d86d55f390c6` |
| Installed base wheel JUnit | `c9426ede427da4d8442eb247c2f092677f4d67a4d1e038400ac869fdd79bbe45` |
| Prior-source regression JUnit | `e47bcb3f1dc72fd6a9f1419b04b642270fbc56526aa045699e683b7f73239936` |
| Source distribution | `598e6c9821fff50469c21d5c223124fd850596ca2c8303ddfb8b1e7f7a44cf86` |
| Wheel built from source distribution | `db7bb5b8f42f16aa121bdc0caa1ece8ac1a09efcfc27a373b046e6515c481adc` |
| Synthetic software-only parity receipt | `55168fd625b15409bfa46d09e90cfd3f9049a3e11cf03a6540222526c86c4ae7` |

## Centralize native warehouse resource and read-mode controls

Reject coercive or out-of-range memory, thread and read-mode controls before opening storage. Share this native boundary with the spot/perpetual corpus store instead of duplicating resource admission. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 1843b43131808def581a95ec6f8076c35d13445b3c63a45aa40cf53f22d5faab.

The prior source failed 8 of 11 selected regressions. Source passed
all 1290 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 680 supported cases without failures, skips or errors.
All 9 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `15cd49e156a4f555bc9c7d2b9d2b24e3e51c693f70fe27bd841b99ed871e873c` |
| Locked base JUnit | `70ebc748444a14f8017ed52e03ff157156288dcee62fb606cc20aeffcdc27a75` |
| Installed base wheel JUnit | `7863a133347e37e8508759884c5c0105093279c59bc5f97a24a762008cada60a` |
| Prior-source regression JUnit | `a54761f5ed8fd21702ec647a570978c871c7eb38d3163119cf6e01997b4ab281` |
| Source distribution | `136adc6ec961b7d7007d878e62f8a812828314adaa97d9144131e9dcbddcc3de` |
| Wheel built from source distribution | `f65896edf516c36e143f94d2f540f662a6fc249c7625fa44f02c7c57d356808b` |
| Synthetic software-only parity receipt | `1ed7c51cc109122c0bb0f8a580511a1507945e259b0d0d90a15ad6a25d023f81` |

## Preserve owned warehouse connection lifecycle through failed setup and teardown

Detach failed connection or schema admission and reset reconciliation state before reopening. Preserve primary diagnostics with explicit close-failure notes; generated connections verify lifecycle behavior. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity a49b8f8486942900016fd8fabbfe4ba92094bf245482e5111c50020b4ac6bd56.

The prior source failed 3 of 3 selected regressions. Source passed
all 1295 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 685 supported cases without failures, skips or errors.
All 37 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `1c64e9fb09273ed488cbeeaeb73104a2290b3c1ef08f8db64e3a80a5080985a3` |
| Locked base JUnit | `0ad4f8f2168533f76b93a79607b8a6aa849b0f269b36f58029b1455598616364` |
| Installed base wheel JUnit | `f4a14a285488890131e40730e1f309d77cc8f819d73e8a277bae92e0e8c07d81` |
| Prior-source regression JUnit | `90330756410e715c75a392dc56c4bf547551515fc69698eaea60146aaa074577` |
| Source distribution | `8937677f5cee0169c802eed5b7191ef6ff4bbb196a00d9c7fdb724f8c1f11bbf` |
| Wheel built from source distribution | `b8900715aff7453ad70c61fbe9d3630d2c0ad85892f8c7c0c1ecc53d000c50ca` |
| Synthetic software-only parity receipt | `baccf41e9e2ed921fec780f8ef84135b71b99bee9ed864acdd15c99a0807e711` |

## Admit native bounded archive transfer and preserve unowned cache evidence

Validate native timeout, size, hash and callback controls before filesystem or source work. Reject invalid retained archive sizes or checksums without moving or deleting prior evidence, and do not claim cleanup ownership before successful verification. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 929c043d999b6218fb47dd5ccd237177d99e1ebb1c114d863b5db041a7c72dc7.

The prior source failed 3 of 3 selected regressions. Source passed
all 1299 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 689 supported cases without failures, skips or errors.
All 34 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `11fe2370981b405567be1938d95a7b2b0c50eaf98f3c3ef0a9385eccf0918b6d` |
| Locked base JUnit | `0c909045cc2e29138def03c8a7153954ca1c586a28af5d2d7dfd8c745a14c21b` |
| Installed base wheel JUnit | `7195d5af140c82f5a5bdae94d7e5df9b40d869474ed67e9a18f5a615353203a6` |
| Prior-source regression JUnit | `7220dfda68147a97b39d141004bf1c09ed798e215a736189b06ab205b936ed30` |
| Source distribution | `a9af4924541efd88c93156b2d1f12becf7823a495c8e87f8b37e14645cc27b5e` |
| Wheel built from source distribution | `581d7a5a0a4ffd8fa1a0179181fa7ffb61a77080363857610e63fb618476a27b` |
| Synthetic software-only parity receipt | `187ed9976919d2b7646c70056d2f256d97904185f49e5c1cca0969bad1d9a6d7` |

## Bind archive response declared lengths to exact streamed source populations

Validate native HTTP Content-Length, observed body sizes and exact expected inventory bounds; reject invalid native chunks and reconcile every declared length before publication. All HTTP responses are generated local stubs. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 30a6eb3d495c4e0acc6d605003945179957c7d42da59ccb4b53557c0f2a00446.

The prior source failed 10 of 10 selected regressions. Source passed
all 1309 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 699 supported cases without failures, skips or errors.
All 18 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `136ad07a67ed6ecd7267c1a67557f9941d075decd9c2281819112b5dea9dcbf0` |
| Locked base JUnit | `b7f27b0b1e2d806f26c71d3bb2e309e84ab13fa5de6da4c396f9a3be92512cec` |
| Installed base wheel JUnit | `c6924748740d1b95f9d15f1105abf6a7413f73dc59af0b5763acb9282665c9b4` |
| Prior-source regression JUnit | `11bd09081793dde635381fc93732a18a363c90111bfc2feeb3672db3132291aa` |
| Source distribution | `3064eba7a49b85f3d8d50439a699486ecf6ee8e7cc0c6d2bcd9760da61045d6d` |
| Wheel built from source distribution | `31ca15bf0910c578fed8944f9a4d731750158d2712315f3c6ee7fdcb93e94450` |
| Synthetic software-only parity receipt | `f522a32bab2a7767b9766aa53a05f35639c4a8442afee887d5e4c4c78b36a45b` |

## Publish verified archive bytes through owned atomic unused-name storage

Reuse same-directory atomic no-clobber descriptors for streamed archives. Preserve unrelated partial files and competing destinations, and clean only the owned temporary evidence after interruption or failed verification. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 046e0b8c522c0a65117aeb1d63d0ea90ae3a4380002a4a8c0ec2ed7df043dc52.

The prior source failed 3 of 3 selected regressions. Source passed
all 1312 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 702 supported cases without failures, skips or errors.
All 5 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `b41ca35783b822b6e1310999450045517cd3a6040313d06208ab7bd8c96f1e33` |
| Locked base JUnit | `da170c86b7bf90e8ba5649bb1a1731c3a4e40f9109a148a56ef14f816c6a1661` |
| Installed base wheel JUnit | `18557f71435e0e2e212a4f45aec88aa19c9c1388616f99da8fee61ffcc580386` |
| Prior-source regression JUnit | `d85a9a4a72e42635606215cb737aaa070f4a6cea03b45f008d764df3e73a5349` |
| Source distribution | `add2cdddb07db2d9c1fb171f1957879360c1f9d78fcf6c6801ed13db25b35e74` |
| Wheel built from source distribution | `90b4fb9a074aadaf15940a79358fb54711e70af8e67eb8611f0eaec8404c2acb` |
| Synthetic software-only parity receipt | `27fcfbb2d810ecd74bf4b0aa3afd12aeaf9f5d61be22f7111fc2a1cc9ebe2956` |

## Share bounded checksummed sidecar admission and exact frozen response version

Stream only the bounded checksum sidecar, reconcile declared and frozen byte identity, admit ASCII filename-bound digest and exact normalized ETag/Last-Modified metadata. Share the decoder across generic and spot/perpetual corpus paths. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 8d56753f9ee084e350d4684b281432cdde0a8101a860459c0412b57ce21d56c8.

The prior source failed 2 of 2 selected regressions. Source passed
all 1314 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 704 supported cases without failures, skips or errors.
All 45 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `1100e810bf3d1979cedd2b65679beec058b0c633c3ce5b2a5d003743c47a4416` |
| Locked base JUnit | `4c5443edf186b92854bf00cdc807323e9ca061577e24561393ea39144d91a253` |
| Installed base wheel JUnit | `fb81651b7b2d5037f9ce789594496d2472b38e2655bd7864bbda238d752fcd44` |
| Prior-source regression JUnit | `4530951db1c514686e4ae16a94e0b8f7775ece19ab0106fa7eab8b474ae494ab` |
| Source distribution | `45d9ac52977c31404b68d3438428098ff3c25eb0eaeff91ffa90150c5513976e` |
| Wheel built from source distribution | `0c4d626ed580f41d01006d101ab5a3940b4f8b632a710c6fec2aeefaa4644fbf` |
| Synthetic software-only parity receipt | `35d0e5e22070ca763ddcb2ee30f88a9fbf37f616892c5f4daebf0fe57b5557b1` |

## Admit native tick archive ingestion controls and metadata before source work

Reject read-only mutation and coercive native resource, source, retention and object metadata controls. Preserve falsey caller-owned sessions and callbacks and exact frozen source values. Tests use local generated archives and checksum stubs. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 0d2232e90142978eaffa805bfbb750b9a6d31b3dbdfe23b867b234283d320aa6.

The prior source failed 2 of 2 selected regressions. Source passed
all 1316 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 706 supported cases without failures, skips or errors.
All 17 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `8450664b1292e4ab018141d65eff6714e3029115bf5525e88b3077ced9ba426e` |
| Locked base JUnit | `5aa6969e3898844815f0813010c0d8ca0f3c7a07210b0d3bb7a4205c3ad78bd3` |
| Installed base wheel JUnit | `07c4b1bebe547a714dcd80d5e070ba62cb1d2849f77372ff8432faacab4f609a` |
| Prior-source regression JUnit | `5858d0d50a797797c1040c9215eff554caf43b7be078f9ea12ff78f8322634c6` |
| Source distribution | `24d2b2b054bfec2b8d2f7739b2622f136122bdecc653d4d273496d29decafd1f` |
| Wheel built from source distribution | `e15c11097cde238f7e8ec8be19d9d4e7b92d7773a3f4c846cb6e949478f40772` |
| Synthetic software-only parity receipt | `1aae90a5aff8d39f0c652a4fefe762ea5a13eef5900d59c89a39066fc3918147` |

## Bind archive transfer bytes to the retained object-version headers

Verify the exact registered archive ETag and Last-Modified headers on downloaded source objects, while verified retained cache identity remains source-hash and size bound. Both standalone corpus paths pass their original object metadata. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 931c51853c4aac533b4f8be2cc03a0eceb145afff7fc03ff054e31f697b14f98.

The prior source failed 1 of 1 selected regressions. Source passed
all 1317 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 707 supported cases without failures, skips or errors.
All 3 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `9a7053fff399ac785bf4d59c608457b9b3c25e32c6fa703256fc345992d0fb87` |
| Locked base JUnit | `8fc06f3dff4587ded95bc280a9d826b9e4b7a9db87538e2f0e672239ec3af390` |
| Installed base wheel JUnit | `1455eb612f984952931bae4dedffcb26666fb265ad815ba60ebac1279878bcfe` |
| Prior-source regression JUnit | `4e84e540501aef9e74adc07cfa34b62f9ec4a1b0887fc20a92b0f5a3cc12bd9c` |
| Source distribution | `165be2a8b40db92f249e5c541774da101aa53481948dfc7117feff9e2537f610` |
| Wheel built from source distribution | `78f9aa21639d254a0965671f850dc42d14dda68516cbdfba23738e053d1c38e8` |
| Synthetic software-only parity receipt | `e8b0db535a54c1ba89393c5173681701ca50e0db98213cd4275ab03234a1b77d` |

## Preserve native owned writer-lock and serialized stale-recovery identities

Admit bounded strict native local writer receipts; preserve active, changed or unverified lock evidence. Serialize verified same-host stale recovery and release only an owned local name, keeping primary failures and cleanup diagnostics. Generated local lock states exercise all paths. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity af7f1909eddeb00f4602e2fac1572e3a992c990394c5fc3e8330ecd9e4f5347d.

The prior source failed 9 of 9 selected regressions. Source passed
all 1326 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 716 supported cases without failures, skips or errors.
All 74 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `24a568dd7628de48d6b164941e389870fd0a8cbf1b62f05de23045addfb8ea13` |
| Locked base JUnit | `561ec198ae58758e3357f2fa32247e2b2e9f30cc0d921ec55ec68f057e7e3679` |
| Installed base wheel JUnit | `33bbceceead09adf60bd706e474e4353aaf239a8e7afa2252160cf40fc64fd27` |
| Prior-source regression JUnit | `89b908fda4ab7bb3c3076c3c668ad25ee44e4353f401feafc4db507023bbd78d` |
| Source distribution | `e8236bc8e4bce3cdbc297cbf0182e229fadd577a382e11f4a30a0ea25378f3d7` |
| Wheel built from source distribution | `30f7353113614232d7afb5bfc4d0da3b310fcbe8764228d526e8f01afa1f9d9d` |
| Synthetic software-only parity receipt | `fc552f10a65b6a344a6d4f68846c8f84f428f6baed9369a10787d484d6a33421` |

## Share all requested and resolved DuckDB storage companion roles

Protect database aliases, WAL, writer lock, stale-recovery guard and spill-directory descendants through one common path boundary. Apply it to both tick operator reports and direct storage checks. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 644247e1e8d7808dbf1040e78ffb4c51e76cb2f8458aaebf8e79d631bb6d45ac.

The prior source failed 1 of 1 selected regressions. Source passed
all 1338 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 716 supported cases without failures, skips or errors.
All 10 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `812c2171dadbb293a2381b5985611b44ef6a04906d1c2dcb73fdcdb484c055a0` |
| Locked base JUnit | `c2e9ea47525c325767162588e746b3bf1be2ea9e9102cf521e3adacb7e414db0` |
| Installed base wheel JUnit | `eaff388c48b3ae345f8a6a960dfcdb19186bbe03b022270bed3db6758e5acf0b` |
| Prior-source regression JUnit | `4f6ebe45e776f8602be25ff967831c83b262559f36a0d02f4ff243adf0f58354` |
| Source distribution | `3ddd85f0399bc6b912743a0728aaa5c5bfd32811b2129e28bcca117a8f9d46be` |
| Wheel built from source distribution | `25b99e7bd28c618cde29ccb1ca22e4205d2022b89f8750e336b197f82c80da26` |
| Synthetic software-only parity receipt | `d8635a5126c900a2a384dae35773f392b7324b243255b99024e6a730cb582219` |

## Reject certified warehouse merge aliases and document the full merge contract

Apply common storage identity protection bidirectionally before either warehouse is opened, including hardlinks and companion paths. Document the complete public transactional merge interface. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 59f7de08d51658ba6f5ae85a4a4b69344939145f42f743546c367c2dbd55777f.

The prior source failed 4 of 4 selected regressions. Source passed
all 1344 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 722 supported cases without failures, skips or errors.
All 6 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `e9963463eb3b6e2e5dbdec914a22a935f2ca2a6a38fa0dfcdd24e5ffdb3bb61a` |
| Locked base JUnit | `88664ad0277d519952fadab298ae57e8190eaad493155d761e4c59878f716921` |
| Installed base wheel JUnit | `fbe6e3da891a2b04c9db60468ad413ef90eeed47a595fbe8d285f984c5561e95` |
| Prior-source regression JUnit | `eac9cc448b80daef3dff81825a6d0bfad52ed1f547a321cea0272dbdcd649d08` |
| Source distribution | `66a12dc36733489339869cac6831a3b2cdb7f4f074d64377393e23e3cf50b9f9` |
| Wheel built from source distribution | `38401ddda28715d31d9f3339cfd69d31a7c7b1b677fbd510a3a1fc47b8843e31` |
| Synthetic software-only parity receipt | `02ff59df44adde4ee737b60a999be10bb39af080cb3b4dada4a327143495a207` |

## Protect all owned DuckDB companion roles before Round 72 screen output

Use the common requested and resolved warehouse storage boundary across all screen path roles, including terminal failure progress. Preserve generated owned lock, recovery and spill evidence. The generated ordinary Round 72 screen report and progress evidence retains exact identity 6507164cd0f538cd4b4bf9fd94cdca0ec725d3d18abcef046c7c86a3170d30bc.

The prior source failed 3 of 3 selected regressions. Source passed
all 1347 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 722 supported cases without failures, skips or errors.
The standalone path admission behavior changed. The modified multiline
condition did not contribute a separately mapped diff-cover executable
line. The source coverage XML at `fcab0be6` recorded both branches
(2/2) of its owning decision on line 274; the targeted prior/current
regression and ordinary artifact comparison separately verified behavior. All
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Repository-relative source coverage XML | `92e63ce469166d5057af5a11cd56f8003146c7f53d5ec4de81aa01be8ec29ff0` |
| Source JUnit | `4486b0c1112279c7dd51835dcc8075514efde81af3f8ea11da0f5a029443c5e1` |
| Locked base JUnit | `5f00d0de4cdd2484d10782e323aebf032e0098f37e07a8181f959bbd2932cad9` |
| Installed base wheel JUnit | `ecdcb3154b274126cb2bfa4c7086027e52a112d9422ba4f24e6c87e3fcc95344` |
| Prior-source regression JUnit | `ff7dc98e18da9bc06f188af3467d0a4189851be2a523912ba1adc64425355626` |
| Source distribution | `e1a7a1ca737a71ad797ec831d75b3001313fdb7e48f8756dd4b6dba5d1eeb354` |
| Wheel built from source distribution | `7cde79630d3b85fcdf1114b3ac1b7ea1ef6c2d827835d136a90076dba24992ee` |
| Synthetic software-only parity receipt | `0b16c5374c4b5f7ed1000856f90b055a93f43b7705dee11fa7bf038ec8ff8084` |

## Protect all Round 72 ingestion warehouse companions and cache descendants

Use the shared warehouse path boundary; disallow overlapping archive cache descendants and preserve safe independent terminal destinations. Source operations and protected file evidence are fully generated. The generated fully stubbed Round 72 ingestion and static contract evidence retains exact identity 61a8a2d05a7e227d93ef5580b92b9bfc67133b3e444ea39b0a66921b22862414.

The prior source failed 4 of 4 selected regressions. Source passed
all 1351 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 722 supported cases without failures, skips or errors.
All 7 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `81ff5f56469f27d7fcfd8ef5f0d4e35352a097f16ed8b6075b0831687315266d` |
| Locked base JUnit | `0471073addb15d591dafe9daf20603072c6231bb3d089b60fc58b851eaa25766` |
| Installed base wheel JUnit | `ce37bbf51adffc6e7bc32da3581f32e50990350d13e2ea530b29263cf3e4cf2c` |
| Prior-source regression JUnit | `e3a30e5616a5b4383f73f5fd32d1d49a13faaf8e749b98d2f3038de65e0c2474` |
| Source distribution | `4513ab9cfd1acc0b476e47921421a7eeae7f4e6c8d9411191d2ff6de560e5049` |
| Wheel built from source distribution | `febea1923931f215dc609157955be5f9dca9ff0a728e32555b1389ffc3c5ef99` |
| Synthetic software-only parity receipt | `788557078bdc7650133d0f5569db18327c0db218efa8b72ebf212b005e326470` |

## Reuse the common owned warehouse storage boundary for BTC ingestion status

Replace duplicated companion path construction with the shared requested and resolved WAL, lock, recovery and temporary directory boundary. Generated terminal status evidence remains exact. The generated retained BTC day status and exact local publication bytes evidence retains exact identity a3a9de944193f77643164dc7c7cd7c804799f3d07bd12cd8671682bf7ec27fa2.

The prior source failed 2 of 2 selected regressions. Source passed
all 1353 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 722 supported cases without failures, skips or errors.
The standalone path admission behavior changed. The modified multiline
condition did not contribute a separately mapped diff-cover executable
line. The source coverage XML at `77edfe2a` recorded both branches
(2/2) of its owning decision on line 744; the targeted prior/current
regression and ordinary artifact comparison separately verified behavior. All
639 source and wheel application modules matched. Standalone tool source was checked by source execution and exact staged-byte parity; it is not part of the base wheel.

| Verification artifact | SHA-256 |
| --- | --- |
| Repository-relative source coverage XML | `fbfe6725ecb381a069fa437dc40ea44695ce020212d5c75a201e775c9761b8cc` |
| Source JUnit | `a657b51ff441c1c6eb05ffd218610da12479d8d967a950667ed90a51fc769401` |
| Locked base JUnit | `0785b1211e644776cbc5ab59461c657ca08cccb4bcac2ebf5ab10a3212a856cd` |
| Installed base wheel JUnit | `e55e0f0ad3c52923563e14b160e8ebb84d2c0410e0e65ad41d88a30708c1f8dc` |
| Prior-source regression JUnit | `67adf63552a3d3c5718accca8801b96721612e78dc9516b261b5d391e2134dd3` |
| Source distribution | `78c37a0ee45e92fb37560090010ac48e57b63046a31663184aa55a2b05c07d94` |
| Wheel built from source distribution | `3932dc99a5c0426a85a138a614963314ecf3183924c819053494e6b980b80cb5` |
| Synthetic software-only parity receipt | `55168fd625b15409bfa46d09e90cfd3f9049a3e11cf03a6540222526c86c4ae7` |

## Admit all native tick listing metadata before warehouse work

Share complete native listing admission across inventory recording and reusable archive selection. Reject coercive sizes, invalid canonical URLs or dates, malformed timestamps, duplicate days and nonnative scope before retained warehouse work. Preserve exact ordinary listing identity. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 13f655a3ff68963c89722d248e3ff797bb5d205fe78d0bee915e03ab7a56ef12.

The prior source failed 1 of 2 selected regressions. Source passed
all 1355 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 724 supported cases without failures, skips or errors.
All 58 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `34c2190735f6dd48f7b7e309b57bcae85b7bf24d28d560906934caafbfe5a736` |
| Locked base JUnit | `88b813422841d31a86f50fc41f0d495024cb18c7b411c86a57b422ade61cc965` |
| Installed base wheel JUnit | `630f5ae4595371535baf5470cfdb5681ae0acfb7a3d92b59699d44e12214c27b` |
| Prior-source regression JUnit | `ec710017a601fae4ed32c213c0be70ce2f21c9e80b21b9cee8193a8e7de65a7e` |
| Source distribution | `05179f5172ee964d820bc0160d0863f2c3e8f65a2bfbe773160e036b78c24c60` |
| Wheel built from source distribution | `d94419d79f5db61c9b8d7b35f4a6a7f9d44290051901e8937241a54e27eb3eb9` |
| Synthetic software-only parity receipt | `0796deb9216523eb5e501e6a42c64e949730a8fdcbfef65370ed4e0c85ab849a` |

## Require exact immutable version metadata for read-only tick archive reuse

Reuse only native exact persisted checksum and ZIP object-version fields, canonical lowercase source hashes and a unique current manifest. Remove implicit legacy metadata promotion and all writes from the reuse path. Preserve the retained database on read-only reuse or failed qualification. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity daffd71060aad7a6585a38f953bfb6ff54f054120c3572a9a4d1404ea0dfc729.

The prior source failed 2 of 2 selected regressions. Source passed
all 1357 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 726 supported cases without failures, skips or errors.
All 9 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `580fccec6a99fa0ea83723daf9a63d32373736d800b770b098b7335354c23096` |
| Locked base JUnit | `9b6f696eef4cb2e329f1064c928eaa6af7c0b01806c6fd97ba956919c9dfca40` |
| Installed base wheel JUnit | `d6a74c473e747c4a75dbea4491cbd100564f015900224615c37cba26fd0cbda1` |
| Prior-source regression JUnit | `65f7b3062e41b59ec97ffba68c6718bcbff27ddb7c4505be21125b055745410e` |
| Source distribution | `d5d9bfba0f295c14d32af45abd4f362e6df2f0fd6e10788641f95a3fef1e0d2c` |
| Wheel built from source distribution | `6715c017731229212132a3a1568b2be1beed37f659685e11e7b9467ca1cb718a` |
| Synthetic software-only parity receipt | `976a136bee7f380e78790cf579706215b267acbdd8139cbc6d0f3b4cdeef2dbb` |

## Batch tick archive manifest admission and scope physical verification precisely

Select current manifests for the exact requested native period population in one parameterized query; reject ambiguous current rows before physical verification. Perform grouped physical verification once for the exact admitted archive identities, not one query per archive or a whole-stream scan. Preserve listing order and ordinary evidence identity. Exact generated receipts for 21 of 30 retained archives have parity identity b09e518c76ace2278b2e750213b8127b3e05f8aff645ce193af9cf68e2ce0349. Three single-threaded CPU samples per implementation: median 90.712 to 15.286 ms.

The prior source failed 1 of 1 selected regressions. Source passed
all 1358 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 727 supported cases without failures, skips or errors.
All 28 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `855ec4ab8d83386d7058837276186b03d9604cd08bed36f25891319ee5799183` |
| Locked base JUnit | `168b7f51e7bfc186d45caca8eeaea75e5863fa51047d89512c5416f4e572f472` |
| Installed base wheel JUnit | `5e8bc7ef7974983e320872062ed986627eb8fec81a70fe00f7f82d3470ce07e2` |
| Prior-source regression JUnit | `252ae63830bd2d92d56ff438d708c6b494f8f92556f8eacea6ed9d4d96cf5628` |
| Source distribution | `923d97717fb693c135bf287e6bde64084bfe2000a9fb745402588cdf9fbbf865` |
| Wheel built from source distribution | `6c7b10e8341637ac67827ae5795a5d9747fda04fa04271d90f8fdf1fc061ce62` |
| Synthetic software-only parity receipt | `76bb14b3d5f6d231265538f157fb99c6b9bdd974c3e328371a74d311ecfaaae5` |

## Require complete retained tick inventory and manifest source identities

Admit retained provider, market, stream, canonical object version, official URL and bounded calendar identities before interpreting retained dates or querying physical facts. Return failed certificates rather than calendar exceptions on malformed persisted inventory. Reject noncanonical source digests and retained manifest versions without changing ordinary certified evidence. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity c53f055ec33f4dd0d7dcf826312447aee459b1aad75fd5b0c0f719f8c99d786a.

The prior source failed 17 of 17 selected regressions. Source passed
all 1375 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 744 supported cases without failures, skips or errors.
All 28 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `8b8db9fc6476fb3546433725c894dd48c4a4971fceabae43bb46e294b02a8674` |
| Locked base JUnit | `3831201eef6cadc09af43f68b9901d970298c74c35e6b7527f38fe37f1bd27c3` |
| Installed base wheel JUnit | `bb3733ffe5881570f6f51008f2b3905b3dec65e436200764e2f244ef775208c9` |
| Prior-source regression JUnit | `ea8fa04ce14584c40293c93db62c1e0e120332eebdbcd1fd3f9b8d37d85a8446` |
| Source distribution | `f98b44440b64320b49da5808b3ee50c75918ff2ccea797ba0d9630c5b67e8bf1` |
| Wheel built from source distribution | `5b9bae15d71aa35de7ffe47df0ec4714a7fe39d49956ffebc00242510a6bc863` |
| Synthetic software-only parity receipt | `5228e5188a6fae15f1400bce5fe84937b8f6aaeb19469d7ddfe3e5173c0daff5` |

## Admit native bounded certificate selectors before retained source access

Reject coercive symbol and product selection objects and oversized product lists before connecting. Preserve first-occurrence ordering and existing native string deduplication. Document the compatibility contract. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 5e0ae0463ac1700be79752532624b4ae89e02008be9e9435508d585146dbbcfa.

The prior source failed 1 of 1 selected regressions. Source passed
all 1376 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 745 supported cases without failures, skips or errors.
All 2 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `989f599ba1f7734be59cf2e19262b5eb9dba758e1a99b4052af9c05601c55232` |
| Locked base JUnit | `02db4788e39a72106646839896a635fc90e87447030499919c8c7f78366a7280` |
| Installed base wheel JUnit | `718a127a85362e6e07e6066cb630679f036c5c90ed4d7e0d7e613456b91a6b60` |
| Prior-source regression JUnit | `3a41fcaafd7866dc1a86fa325cde1740f2af0f239ad0d2c751fea75224e4397b` |
| Source distribution | `85db18113dcb6c165aa66e1dfb3cf5b1af2ed9f6c483e3d022753783e4890ea4` |
| Wheel built from source distribution | `f767629012474b0adceba2cd6c665e6123b3f52120cb615e18f8bdf84e16fb73` |
| Synthetic software-only parity receipt | `c74fa6e5f509796dd30ccaeb3f38806f00a78360d7335cf82917a9df1ab47ecb` |

## Admit exact native physical archive scopes and row evidence

Require explicit native archive identifiers with no whitespace or duplicates before grouped database work. Use one typed list parameter rather than variable-width SQL placeholders. Require complete nonnegative native counters and clocks, positive raw and derived rows and ordered clock bounds before accepting reuse. The generated streamed tick and spot corpus, certified merge and exact progress evidence retains exact identity 0fbc9890cfabd1494233790d168a20757df24af494846f2673473a2c4942675e.

The prior source failed 9 of 11 selected regressions. Source passed
all 1387 selected cases;
Locked Python 3.11 and installed Python 3.14
base passed all 756 supported cases without failures, skips or errors.
All 26 changed executable source lines had coverage, and all
639 source and wheel application modules matched. Changed application modules were checked by exact installed bytes and location in the base wheel; CPU execution is evidenced by source and supported installed tests.

| Verification artifact | SHA-256 |
| --- | --- |
| Source JUnit | `c7660c71b976f9f9bbc90ac2a8e19e4f76033814cebc18bb560cdb8a162ae673` |
| Locked base JUnit | `86b42577e116893997ad2013d24373e758b5fdea7730d022bac691ecdc2f9f97` |
| Installed base wheel JUnit | `6321ef0f5f470a8538cfdd43b3b33a2c520bc21efaa18410f17443dfe4a6eb62` |
| Prior-source regression JUnit | `b6d4dfa703954d8eb59d5a842e59e486c48452488bb31158d3a67325a9b442d0` |
| Source distribution | `7f9c29febac8c0e1c6be3ae45a97e5986693625a8d88242729f518694da935b6` |
| Wheel built from source distribution | `d2544e9a958eca601280950eee7054f7191e8ac6951c437442c7014a4e3d8726` |
| Synthetic software-only parity receipt | `4584e4f7f816e92423160a585487a6e04cb5912fbb24b1f7e41b3127a7ec99c4` |
