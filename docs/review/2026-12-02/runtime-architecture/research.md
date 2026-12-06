# Primary-source research for runtime architecture

The December 2 documentation pass used the isolated Crawl4AI provider
`0.9.5+flitzzip.portable2` from FlitzZip revision
`faec51ccacfba6fbe65bcc037a8767de1cb39cf7` with the reviewed lock
`6a42b0ff5ff6c63c843c6329ce823b819fd4f6f068e68d1836ab6dbec96e8f2f`.
Captures used one navigation and robots checking. The initial page timeout
was 45 seconds. Follow-up captures used their recorded timeouts. The
provider's native results remain in ignored storage. The initial
Chromium installation ran out of disk space. Installation and diagnostics passed
after completed fixture directories were removed. The ledger covers 68
distinct attempted pages, with 57 admitted. [Provider setup](https://github.com/strmt7/FlitzZip/blob/faec51ccacfba6fbe65bcc037a8767de1cb39cf7/docs/crawl4ai.md)

The additional Spot status and commission documents returned HTTP 200 on
December 2. Their retained result SHA-256 digests are
`c94c9f6a8cec347c5725a477b14c1dfaf62232599e647e358d4eac43d77cfc46` and
`ed5c3350e03ca3e11b636453ab9145b01e692c4087a9d1d934dae157bb17e124`.
The original REST reference was read again from its verified retained bytes.
[Receipt findings and publisher references](../paired-spot-cash/review.md#recovery-across-cumulative-observations)

## Accepted sources and implementation consequences

- The December 1 Python 3.13 subprocess documentation describes POSIX file
  descriptor inheritance and session creation. It also distinguishes a timed
  out `Popen` communication from terminating the process. Preserve the actual
  socket and process ownership handles across timeout and explicitly close and
  reap them. The Linux installed proof and native Windows tests exercise the
  operating system paths separately. [Python subprocess documentation](https://docs.python.org/3.13/library/subprocess.html) · [Installed and hosted worker evidence](../binance-owned-cpu-scoring/evidence.json)
- SQLite's March 13 release notes identify 3.51.3 as fixing a WAL-reset
  corruption defect. The April 9 notes also identify the fix in 3.53.0. The
  local system Python 3.13.5 links SQLite 3.46.1. The managed Python 3.13.17
  and locked Python 3.11.18 link 3.53.1. The runtime control store requests WAL
  and automatic checkpoints. Record the actual linked SQLite in each installed
  profile. Review the store's writer, reader and checkpoint ownership before
  deciding which releases or storage modes qualify. Add a held-reader and
  concurrent-write acceptance case to the enrolled profile. [SQLite release history](https://sqlite.org/changes.html#version_3_51_3) · [Runtime control implementation](../../../../src/simple_ai_trading/runtime_control.py#L538)

| Source | Native status | Retained result SHA-256 | Disposition |
| --- | --- | --- | --- |
| Python 3.13 subprocess | 200 | `d3deb4bfb9d6aac72f8606257c9cba21b310c3d60346f935fc96a7f94f0a682d` | Accepted, 101,109 extracted characters and all required terms. |
| SQLite release history | 200 | `1628027a0b9ef25699efee84c69c33230ea8287355a4f351ad5a77fac33fe328` | Accepted, 444,476 extracted characters and both release entries retained. |
| Binance Spot market-data documentation | 200 | `407b6fe57a41a52db5a4ce769bf9777d784c94f1e7ad91535078da6ab3f8a214` | Exact requested endpoint and weight terms were missing from the extraction. A separate official publication succeeded below. |

## Follow-up verification

- SQLite describes the affected conditions as overlapping writes or
  checkpoints on separate connections to one WAL database. The stable fix is
  3.51.3 and the named backports are 3.44.6 and 3.50.7. The candidate smoke now
  records the actual engine and source ID, selects known fixed releases and
  exercises a held read snapshot during Stop from another process. A fresh
  reader observes the new Stop epoch and existing lease. The supported runtime
  must preserve ordinary Stop and reconciliation even when activation is
  unavailable. [WAL documentation](https://sqlite.org/wal.html#the_wal_reset_bug) · [Installed acceptance](../sqlite-candidate-acceptance/evidence.json)
- The pinned Binance publisher reference documents a Spot candle limit of
  1,000 and weight 2. A single-symbol price ticker also has weight 2. Preserve
  exact market type, symbol and interval and apply the correct cap before
  dispatch. Keep attempt pacing and response interpretation in the existing
  parent client. Use the original endpoint and request budget metadata in tests.
  [Binance Spot reference](https://github.com/binance/binance-spot-api-docs/blob/0c86c5173627c9ef3ee50d352605608d1a5c7453/rest-api.md#klinecandlestick-data)
- Requests documents the connect and inter-byte read timeouts separately.
  They can exceed an operation's wall-clock budget. Read a bounded response
  body through `iter_content`, close the response after partial or completed
  reads, and make the parent observe an independent monotonic deadline. Carry
  status and required headers into the existing parsing and retry logic.
  [Requests streaming and timeouts](https://requests.readthedocs.io/en/stable/user/advanced/#timeouts)

| Follow-up source | Native status | Retained result SHA-256 |
| --- | --- | --- |
| SQLite WAL | 200 | `020f4b62b96f0914ad7bd9f28c5b67035becd5ee2588e3bc2ea1026a93e3a1de` |
| Binance Spot publisher commit | 200 | `26962370844fe6493f6001d6916dafa713dd9ea8a8c2c671f307082fccbef9fc` |
| Requests advanced documentation | 200 | `878a537a935c47cc29fb3b2fd917125f1db59fbbda86c28d55c3c2acf1703906` |

## Native interface and comparison

- Microsoft's Win32 guidance calls for reusing layout code when DPI changes,
  refreshing DPI-dependent resources and applying the suggested window
  rectangle. The candidate uses the requested window frame DPI at startup
  and applies the suggested rectangle on `WM_DPICHANGED`. It routes Tab
  through the Win32 dialog manager for this control tree and skips a second
  dispatch when the dialog manager consumes the message. The dry-run probe
  checks the resulting window bounds, Tab and Shift+Tab separately from
  command activation.
  [Microsoft high-DPI guidance](https://learn.microsoft.com/en-us/windows/win32/hidpi/high-dpi-desktop-application-development-on-windows) · [DPI message](https://learn.microsoft.com/en-us/windows/win32/hidpi/wm-dpichanged) · [Keyboard message routing](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-isdialogmessagew)
- Microsoft documents the visible, enabled `WS_TABSTOP` traversal order and
  the control-level `WM_GETDLGCODE` response. The keyboard probe compares
  actual focus with the native next-tab control. Frame calculation uses the
  same DPI-dependent Win32 operation at startup and for the minimum window.
  [Tab order](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getnextdlgtabitem) · [Control key handling](https://learn.microsoft.com/en-us/windows/win32/dlgbox/wm-getdlgcode) · [DPI-qualified frame](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-adjustwindowrectexfordpi)
- Freqtrade 2026.7 documents a baseline backtest followed by sliced signal
  backtests to detect data-dependent changes in indicators, entries and exits.
  This project's source-clock holdout can use a corresponding replay check
  for candidate selection. Bind each result to the original input interval
  and compare the admitted observations when evaluation-only data changes.
  [Freqtrade lookahead analysis](https://www.freqtrade.io/en/2026.7/lookahead-analysis/) · [Source window proof](../../2026-12-01/terminal-source-window/evidence.json)
- Hummingbot V2 controllers consume market data and emit actions that create
  or stop executors. The proposed product distinction here is an operator-owned
  record that explains which observation, model and durable authorization led
  to a native order and how its result can be recovered. Preserve the separate
  venue contracts and prove that the explanations can be replayed after an
  upgrade or interruption. [Hummingbot controllers](https://hummingbot.org/strategies/v2-strategies/controllers/) · [Architecture ledger](review.md)
- Scikit-learn's `TimeSeriesSplit` supports a gap measured in samples before
  each test set. For irregular exchange observations and forward labels, use
  actual input and label timestamps as additional acceptance fields. This
  also keeps the independent terminal source window explicit for replay.
  [Chronological split reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)

| Source | Native status | Retained result SHA-256 | Disposition |
| --- | --- | --- | --- |
| Microsoft Win32 DPI | 200 | `c41be55aeed7a9cf8a03dd18c6243b3550b09ecd2332708182f51a9f585ebde1` | Accepted for window sizing and display changes. |
| Microsoft `WM_DPICHANGED` | 200 | `e52947da2d26e51a2bd0c5dfb3619cee6fcc2e6d2fe41ef8b599cf67a4e2ae64` | Accepted for the suggested rectangle and in-process layout handling. |
| Microsoft `IsDialogMessageW` | 200 | `80b0eb193d67f10bfccdd47d2c5ec12b34e8cfc3a25848c80a395b091c67406b` | Accepted for keyboard navigation and message dispatch ownership. |
| Microsoft `GetNextDlgTabItem` | 200 | `f7e08042b9b08edb7c38f6a98dbe73810517c969f85ec6ccdc31ca9cf86df53b` | Accepted for focus order and visible, enabled controls. |
| Microsoft `WM_GETDLGCODE` | 200 | `fee014686c0fef06ce9ab6264c38e44c8a14bba2ac760cf87412eca43d6b158d` | Accepted for control requests to retain keyboard messages. |
| Microsoft `AdjustWindowRectExForDpi` | 200 | `2e1a21e987dd202f9babd91d377c2ff2dcf7ef304b4e5b0e371b9038192c50e4` | Accepted for mapping client bounds to the native frame. |
| Freqtrade 2026.7 | 200 | `7914820c0ffef94cfda5ab82835c033e3240b8a2f76181043e568e21bf9d6028` | Accepted for lookahead workflow comparison. |
| Hummingbot controllers | 200 | `d89536a0bd05855c11d9f2d37e4f792afa23302f81ebbee22e67d07d23feb050` | Accepted for controller and executor comparison. |
| Scikit-learn TimeSeriesSplit | 200 | `8770f1d63ffab638259b2268f1f449b3947f7f66de06ebf56a5a18e47c100c84` | Accepted for chronological splitting and gap semantics. |
| Binance USD-M candles | 302, then 200 | `586ce17ca24ff910df678c836057c98d0a8e7262fb5379a4866b9b602330307c` | Redirected and omitted required endpoint language. |
| Polymarket create order | 308, then 200 | `8ed0e983bbe9229a3483dd59d1ef8abc32e672fba668d1b71d50c9be846817b0` | Redirect exceeded the frozen exact-document scope. |
| Polymarket user channel | 308, then 200 | `c60b8e44348b63c0dfe0210594b31fff764ad10e13b929cb3d3d68e18234ec24` | Redirect exceeded the frozen exact-document scope. |

Continue physical native keyboard and accessibility acceptance on the
intended installed build. [Architecture review](review.md)

## Historical source reconstruction

Git documents how `ls-tree` reports object identifiers, modes, sizes and
verbatim paths. Git also documents archive attributes that can omit paths or
substitute content. The restore compares all archived inputs with the original
tree before publishing any missing file. An isolated reconstruction verified
the independent SHA-256 for each path. [Git tree entries](https://git-scm.com/docs/git-ls-tree) · [Git archive](https://git-scm.com/docs/git-archive) · [Restoration](../historical-input-restoration/review.md)

| Source | Native status | Retained result SHA-256 |
| --- | --- | --- |
| `git ls-tree` | 200 | `6296bb4222a81ff15fb331901740761b16a69403e874c2409ecb6029b0c4cd40` |
| `git archive` | 200 | `666150a2f46f1235a0e84d137cd79d4c81bc6f4d62f38cb79e1f26defa3e2c5b` |

## Native venue publishers

- The December Binance CLI publisher documents the USD-M `GET /fapi/v1/klines`
  and both price ticker versions. Keep the existing single-symbol
  `GET /fapi/v1/ticker/price` call with its established parser and accounting.
  The older connector describes a smaller candle limit, and the current
  generated-client capture did not establish the numeric maximum. The worker
  reuses this application's existing product-specific interval and limit
  contract. Validate the applicable native limit on a qualified venue profile.
  [Current Binance CLI publisher](https://github.com/binance/binance-cli/blob/f7c7e4ee5e36f27e7712cfa28c91b1bc2597ae87/examples/derivatives-trading-usds-futures.md) · [Earlier connector](https://github.com/binance/binance-futures-connector-python/blob/a6bfbbf10fe2c1b4eb76fc24ffb82eb94bf9df89/binance/um_futures/market.py)
- The Binance SDK publisher binds native USD-M order and account trade reads
  to distinct routes. Keep signed recovery and order ownership separately
  bound when qualifying filled USD-M application. Verify the exact margin
  asset, lot basis and attributable cash before applying inventory.
  [Binance SDK trade client](https://github.com/binance/binance-connector-python/blob/da0538e188d5d367cbe947dc49aa23aa5781fef5/clients/derivatives_trading_usds_futures/src/binance_sdk_derivatives_trading_usds_futures/rest_api/api/trade_api.py)
- The installed Polymarket connector pin is `v1.2.1` at
  `1796826db2546e14f63e30626c8ce09d8d68cf29`. It exposes an exact order lookup
  and a separate one-page trade method. Its general trade method follows
  cursors until the venue terminates the list. A caller-owned fill budget can
  use the one-page method and require terminal completion before applying
  reconciliation. Verify duplicates, missing rows and completion status.
  [Pinned client](https://github.com/Polymarket/py-clob-client-v2/blob/1796826db2546e14f63e30626c8ce09d8d68cf29/py_clob_client_v2/client.py) · [Pinned endpoints](https://github.com/Polymarket/py-clob-client-v2/blob/1796826db2546e14f63e30626c8ce09d8d68cf29/py_clob_client_v2/endpoints.py)

| Source | Native status | Retained result SHA-256 | Disposition |
| --- | --- | --- | --- |
| Current Binance generated market client | 200 | `b2b413576d83537bd60156cca608faed54ea9ab8d530fbb4639b6d84c0d0a76e` | Frozen numeric maximum term was absent. |
| Current Binance generated trade client | 200 | `888c404b59cc74b2735a18b173590d112d84fb557cb787208ca179200eb01073` | Accepted for endpoint and order binding. |
| Binance CLI USD-M examples | 200 | `cdae8d649b383b595f9abb5a6c5b8c571d6422e21ff02e0e58030d1e80eae16b` | Accepted for both price routes and the candle route. |
| Earlier Binance futures connector | 200 | `3e15517fb8a323cdb8c4e4fd9c61ee0c6db50cfdabcaa6287db1bcd78d1f1be1` | Accepted as the earlier connector contract. |
| Pinned Polymarket client | 200 | `825a29c2313ee42fdce6965424c493895d405305a5dc88ce62e20eecb25c0bac` | Accepted for per-order and paginated trade semantics. |
| Pinned Polymarket endpoints | 200 | `55ac61298cc32e5cf4bedbd331ec14c60e9bfed2269c2ff320b62f8bf3782541` | Accepted for distinct read and write endpoints. |

## Replay and test storage

- Azure's current architecture guidance describes immutable event streams,
  versioning and replayable projections. The operator replay should bind the
  original observation, model and admission receipt to each owned order. A
  later projection can interpret the earlier version with explicit rules.
  Keep scoped decisions and native order receipts available across upgrades.
  [Azure event sourcing](https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing)
- AWS describes caller-supplied request identifiers and atomic recording of
  intent with its effects. Apply that contract to the owned order journal.
  Replay should explain a consumed identity and its retained outcome. A repeat
  with different parameters belongs in reconciliation. Test that replay of a
  completed profile does not submit an order or contact a venue.
  [AWS retry guidance](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)
- Pytest clears an explicit `--basetemp` before a run. Allocate a directory
  owned by one verification and retain JUnit and test logs separately. The
  implicit test directories and completed fixture files are distinct from
  committed or retained source evidence. Cleanup can then reclaim space
  without affecting a live test or its evidence.
  [Pytest temporary storage](https://docs.pytest.org/en/stable/how-to/tmp_path.html)

| Source | Native status | Retained result SHA-256 |
| --- | --- | --- |
| Azure event sourcing | 200 | `0e7561da2a6da147095fd8de7a8a7060b5440398e466eeac16cbfb550074e3e7` |
| AWS idempotent request retries | 200 | `b0a525f21368a4b8cc1c6ea5997083e07242d89697eb89fa7395e1600e2f663e` |
| Pytest temporary storage | 200 | `bc41df19f54935b1207c0203089c269ddb13e77c9d5a12347c32e4fe26c53698` |

## Command registration and exact cancellation

- The current Python argument parser reference documents creating ordered
  subcommands through `add_subparsers` and binding each handler through
  `set_defaults`. Keep the existing registration sequence and callbacks during
  extraction. Compare evaluated help and the generated native contract from an
  installed base profile. [Python `argparse`](https://docs.python.org/3/library/argparse.html)
- Polymarket documents the explicit order-ID vector for `DELETE /orders` and
  distinct response fields for canceled and unresolved IDs. Use those IDs and
  proof of transmission when qualifying Stop. Test deadline expiry before
  transport separately from an already dispatched cancellation whose response
  arrives late. [Polymarket multiple-order cancellation](https://docs.polymarket.com/api-reference/trade/cancel-multiple-orders)

| Source | Native status | Retained result SHA-256 |
| --- | --- | --- |
| Python `argparse` | 200 | `899fb33f6a25e6add71dea389b4f226b79dc1d890fba7d13593630bfea94a071` |
| Polymarket multiple-order cancellation | 200 | `38a85ec21e2dac5e6c46f540940aa419dc097b7c0ed60c78af69dcb17ef70f4a` |

## Decision waiting and worker lifetime

- Python's task API can wait for the first of a decision and an operator
  event. `asyncio.wait` leaves unfinished tasks available after a timeout.
  Use the existing pending-decision slot to observe their completion and
  discard any result the operator has revoked.
  [Python task waiting](https://docs.python.org/3/library/asyncio-task.html#waiting-primitives)
- Python executor futures lose cancellation ability once their call is
  running. Keep the separately owned numerical child's bounded shutdown and
  reap proof. Distinguish an abandoned wait for a read-only decision from the
  lifetime of its thread or worker. Wait for any admitted writer to finish
  before taking over owned recovery.
  [Python future cancellation](https://docs.python.org/3/library/concurrent.futures.html#future-objects)

| Source | Native status | Retained result SHA-256 |
| --- | --- | --- |
| Python asyncio tasks | 200 | `58809b5f8b3a5585a5fc3545566b70b659f3a04d6202c573d3942175b3e98020` |
| Python concurrent futures | 200 | `bf29cec7b1d5477dc52d94dcbb9aec8323a3c57ad4c12e76fa2dcc0fb8534d56` |

## Numerical runtime dependencies

The current HftBacktest package is 2.4.4 and its published dependency metadata
requires NumPy below 2.3. NumPy 2.2.6 could not satisfy a binary-only install
on CPython 3.14.10. NumPy 2.5.5 published an exact wheel for that runtime and
the pinned Numba and SciPy accept that version. The installed qualification
covers CPU execution and the original HftBacktest profile on Python 3.12.
[HftBacktest 2.4.4](https://pypi.org/project/hftbacktest/2.4.4/) · [NumPy 2.5.5](https://pypi.org/project/numpy/2.5.5/#files) · [Installed verification](../python-runtime-compatibility/review.md)

The retained HftBacktest documentation result returned HTTP 200 with
SHA-256 `d7f36326984d2e1890553c5dd24df796bfaff5768c3a140c62ebacc1e68dfebf`.
The two selected NumPy release-note routes returned HTTP 404. The package
decision uses the published wheel metadata and actual isolated installations.

## Module loading for command metadata

Python 3.14 specifies that a module-level `__getattr__` resolves missing
attributes during ordinary attribute access. Direct access to the module's
global dictionary follows the established lookup. The entry point preserves
access to its CLI module through that hook and uses the explicit loader on
its normal execution path. The exact document returned HTTP 200. Its
retained result SHA-256 was
`bfa7226763a7f866048469480cd0f1d1f19df1a9c15fcfd10d476fa6f052f83e`.
[Python data model](https://docs.python.org/3.14/reference/datamodel.html#customizing-module-attribute-access)

The Python 3.14 `importlib` documentation specifies that a relative module
name resolves against its supplied package anchor. The deferred callbacks
use the original handler names and the installed package as their anchor.
The exact document returned HTTP 200. Its retained result SHA-256 was
`b872791bb887bf62ea0646097de6a09e7ad90fad220d51ea46f7587c5e5d8a70`.
[Python importlib documentation](https://docs.python.org/3.14/library/importlib.html#importlib.import_module)

## Local provider token measurement

Ollama's chat response documents `prompt_eval_count` as the prompt token
count and `eval_count` as the generated token count. It separately describes
`prompt_eval_cached_count` as the prompt tokens read from cache. Retain the
input and output counts separately and record cache telemetry when the
qualified provider returns it. The exact page returned HTTP 200. Its
retained result SHA-256 was
`c838fbf27437bb7fd95876ab98d2265f3ed6fe3254d659ea1055f289a7ae9656`.
[Ollama chat response](https://docs.ollama.com/api/chat#response-prompt-eval-count)

The generate response documents the same counters for input and output.
These are provider response measurements. Measure the approved model's
actual serialized request under its bound template and record the
returned counters, completion status and latency for matched cases. Keep
transport byte bounds and configured context limits as their own recorded
inputs. The exact page returned HTTP 200. Its retained result SHA-256 was
`4442ea413889f4db9bebde15f36097191423079efa3a477d8cc5fdc8188aaeb6`.
[Ollama generate response](https://docs.ollama.com/api/generate#response-prompt-eval-count) · [Source and synthetic verification](review.md#local-model-token-budgets)

## Owned worker socket deadlines

Python 3.14 documents a shared timeout across the full `sendall` call and
`socketpair` on Windows and POSIX. The Round 74 parent sets timeouts from one
monotonic exchange deadline, checks the frame length before reading its body
and uses the owned process cleanup when an exchange fails. The December 3
capture returned HTTP 200 with all required terms and 137,286 extracted
characters. Its retained result SHA-256 was
`bb1963b6d0f100e0f62c26b4d99f288cf3d0b5ca4b1287ca7ae371fe66bfba9f`.
[Python socket documentation](https://docs.python.org/3.14/library/socket.html#socket.socket.sendall)

## Hosted validation continuity

GitHub Actions permits job-level concurrency with a conditional
`cancel-in-progress` setting. By default, each group has one running
and one pending job. A new pending job replaces the previous pending
job in its group. CI applies this separately to Linux coverage,
the locked wheel and native Windows on `main`. Each group cancels
superseded in-progress pull request jobs. The December 3
capture returned HTTP 200 with all required terms and 40,702 extracted
characters. Its retained result SHA-256 was
`b14dd614fcbc2be60d05e4e7e3940dea934639f51888c51594b37573bc8f76b3`.
[GitHub Actions concurrency](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency)

## Configured HTTP connections

HTTPX documents the parent client's proxy environment and certificate path
settings. Its client can disable environment loading with `trust_env=False`.
The repository's owned worker starts with a restricted environment. In a
loopback rehearsal with HTTPX `0.28.1`, the parent client used its configured
proxy and the owned child reached the original origin. The exact
environment document returned HTTP 200. Its result SHA-256 was
`c932cd7a41bd13ea38214ade1bf8fc2044eaf85b9fc4a91147fc352f35d5b6f6`.
The timeouts page returned HTTP 200 and failed the selected text checks.
The acceptance conclusions here use the admitted environment document and
the observed application source and loopback behavior.
[HTTPX environment variables](https://www.python-httpx.org/environment_variables/) · [Owned transport review](review.md#owned-transport-configuration)

## Building a wheel from its source archive

The Python Packaging Authority documents the default two-stage build. It
creates a source distribution and builds the wheel from that archive.
Wheel-only mode can build directly from the checkout. Setuptools documents
that cached build products and egg metadata may survive a source layout
change. A local wheel-only build retained an obsolete module in this
checkout. The normal two-stage build omitted it. The candidate builder now
verifies both artifacts against the selected checkout. [PyPA build guide](https://build.pypa.io/en/stable/how-to/basic-usage.html) · [Setuptools file selection and caches](https://setuptools.pypa.io/en/stable/userguide/miscellaneous.html) · [Packaging reproduction](../release-distribution-identity/source-parity.md)

| Source | Native status on December 2 | Retained result SHA-256 |
| --- | ---: | --- |
| PyPA build guide | 200 | `c3b203bdae46d797a0a3c9a12256bb64dc8214158db04398b96ba640a34fe22c` |
| Setuptools file selection | 200 | `2358572e8f8a6814bc9dd3f2bc51116d8e41e55fe2dbdcc64ae475278cef43e5` |
| Pytest collection conventions | 200 | `be73efdfa5d61740b5e7c8605a105107c25489b1876bf486ff403740cfddafca` |
| PyPA source distribution format | 200 | `24970351bec250cd3ec627365d49d8bd6cc818c9494690097ed4347ae96a22d5` |

Pytest documents that an argument-free run starts from configured
`testpaths`. Explicit arguments select their requested paths. The current
source distribution specification names a single package-version root and
requires `pyproject.toml` and `PKG-INFO`. The shipped archive and independently
rebuilt wheel retain their package metadata. [Pytest discovery](https://docs.pytest.org/en/stable/explanation/goodpractices.html) · [PyPA source distribution format](https://packaging.python.org/en/latest/specifications/source-distribution-format/)

## Embedded package metadata and Python ABI

On December 3 the same bounded documentation workflow admitted three
additional primary sources. The PyPA core metadata and wheel specifications
place installer metadata in source archive `PKG-INFO` and wheel
`.dist-info/METADATA`. Name and Version are required and cannot be dynamic.
A wheel built directly from the source archive retains fixed dependency
fields. Metadata 2.6 added an append-only rule for dynamic multi-value
fields already declared in the archive. The current setuptools candidate
emits 2.4. CPython documents its Stable ABI as a separately selected subset
for extensions that support multiple Python minor releases. The pinned
semantic provider includes a version-specific `msgspec` extension.
[Core metadata](https://packaging.python.org/en/latest/specifications/core-metadata/) · [Wheel format](https://packaging.python.org/en/latest/specifications/binary-distribution-format/) · [CPython Stable ABI](https://docs.python.org/3/c-api/stable.html)

| Primary document | Native HTTP status | Retained result SHA-256 |
| --- | ---: | --- |
| PyPA core metadata | 200 | `65ca2c07250be9aaf1f4d89e9652501987d2b2ee3d1f6d4743d4d2df5a9a425a` |
| PyPA wheel format | 200 | `e1f3752da2184cc94fbdfcfa71aed93e4e096392e51a315355a9f1654d2eb3e4` |
| CPython Stable ABI | 200 | `52e4d5d187320ac41c803fc103ed9c312d7f88c3b9dee43c2b0403a277cc5fec` |

## Independent local control and malformed state

The December 3 CPython documentation confirms that the module loader asks
meta path finders before loading an absent module. A testing finder can
therefore make numerical modules unavailable in a fresh operator process.
The JSON documentation distinguishes invalid JSON from invalid Unicode
encoding. Both failures belong to the legacy local state read boundary.
[Import system](https://docs.python.org/3.14/reference/import.html#the-meta-path) · [JSON decoder](https://docs.python.org/3.14/library/json.html#json.loads)

| Primary document | Native HTTP status | Retained result SHA-256 |
| --- | ---: | --- |
| Python import system | 200 | `5d5dbf1f1b5d8fe8c8c3d8ccf3fdb8a04af5c283ed9c27b04396df6d340f1cf1` |
| Python JSON decoder | 200 | `28cbf996cd9bfe24a3b88598b0bdec4f9b06fff3441c3609d8afa93fba44e062` |

## Consistent status reads during a writer commit

The December 3 SQLite documentation describes snapshot isolation in WAL mode.
A read transaction keeps the first read's database view after a writer commits
on another connection. Hold the read transaction from the ledger integrity
check through ownership and accounting queries. Closing the connection ends
the snapshot so subsequent status calls can observe new commits.
[SQLite isolation](https://sqlite.org/isolation.html) · [Transaction semantics](https://sqlite.org/lang_transaction.html)

| Primary document | Native HTTP status | Retained result SHA-256 |
| --- | ---: | --- |
| SQLite isolation | 200 | `4a997aac662fce62b18af6e3fe0e3fb3159e7166faac2f71c4a07caf70fa22ed` |
| SQLite transactions | 200 | `bac434979547112da3fe9ff2f9346382a309a5c72970b7d85484016b693bb165` |

Python 3.14 documents that `isolation_level=None` suppresses implicit
transactions under legacy transaction control. The risk reader keeps the
existing explicit `BEGIN`, reconstructs accounting and captures the audit
tip inside the same read transaction, and releases it after producing
evidence. The opening path checks that tip again before admitting a write.
[Python SQLite transaction control](https://docs.python.org/3.14/library/sqlite3.html#sqlite3-transaction-control-isolation-level)

| Follow-up source | Native HTTP status | Retained result SHA-256 | Disposition |
| --- | ---: | --- | --- |
| Python 3.14 SQLite API | 200 | `23562563237954ba066c4aee64a10411c159a98ecfbbb2682d0da146f351becd` | Admitted with all required terms. |
| SQLite PRAGMA reference | 200 | `6c64e4c15968fc52872a110e349db7f0e7351610d93758c07578838c6a53d5d1` | The extraction omitted the required phrase `different connections`. |

## Paper journal file access and snapshots

The December 3 DuckDB 2.0 documentation matches the locked `duckdb==2.0.0`.
Its local file supports one writable process or multiple read-only processes.
Connections to the same file within one Python process must agree on their
configuration. The paper recovery command therefore reports an unavailable
journal if the original writer holds the file. The journal's explicit read
transaction keeps the evidence queries in the same snapshot. DuckDB's
`fetchmany` reads successive bounded portions of one result until it is
exhausted, which supports verification without a query for each intent.
[Concurrency](https://duckdb.org/docs/2.0/connect/concurrency) · [Transactions](https://duckdb.org/docs/2.0/sql/statements/transactions) · [Python DB API](https://duckdb.org/docs/2.0/clients/python/dbapi)

| Source | Native HTTP status | Retained result SHA-256 | Disposition |
| --- | ---: | --- | --- |
| Stable concurrency route | 308 to 200 | `2e523c7bd44101d2752eca08e95b54cbcf90addf4b0062e927fab5a114f745db` | Versioned redirect outside the declared targets. |
| Stable transactions route | 308 to 200 | `c9088c48f9d6a40cd99222aed14e10b63c25243500c1b8f7b8df65d631a5ceb5` | Versioned redirect outside the declared targets. |
| Stable Python reference route | 404 | `f212fe2ee957892211aede8b332392b5592b033e1f168f9b2a4d84f4f4bb14ad` | No documentation admitted. |
| DuckDB 2.0 concurrency | 200 | `917c72068ed27be5c5195f170b071f6ca630976b8629775091131b9ce96377c3` | Admitted. |
| DuckDB 2.0 transactions | 200 | `e68cbaadff000b90afe93e504b901f32324700da75eb3697c212d04242c0cc3d` | Admitted. |
| DuckDB 2.0 Python DB API | 200 | `70c248d94237eb2d7ce29c7a6706fc6e8df4082170675b7425852e9e32f0709f` | Admitted. |

## Python function documentation

The December 3 Python 3.14 tutorial calls for a concise first-line summary
and a blank line before a longer description. Google's current Python style
guide documents callable behavior, argument use, meaningful output and
caller-visible exceptions. The contribution standard applies that structure
to the runtime and recovery interfaces and uses existing type annotations
for types. [Python tutorial](https://docs.python.org/3.14/tutorial/controlflow.html#documentation-strings) · [Google Python style guide](https://google.github.io/styleguide/pyguide.html#383-functions-and-methods)

| Source | Native HTTP status | Retained result SHA-256 |
| --- | ---: | --- |
| Python 3.14 documentation strings | 200 | `fe5397578ce00ad7202e99806c4457c590d556a1817d7f7bb61f908a36bd3961` |
| Google Python functions and methods | 200 | `5c12424c6a86f6416c009a36098986f7479f8cb06165f3922a9a9e1b2ad4fdbc` |

## Local provider request limits

Ollama documents `num_ctx` as the context window and `num_predict` as the
maximum generated token count. The current Round 74 worker sends the
configured limits. Its CPU tests use the documented prompt and generation
counters to qualify each fresh response in both the worker and parent.
[Ollama model parameters](https://docs.ollama.com/modelfile)

| Primary document | Native HTTP status | Retained result SHA-256 |
| --- | ---: | --- |
| Ollama model parameters | 200 | `8e2031c118ce629b28cfc74f6435f1432c5101a7989d947756e35ad3bed5b038` |

## Portable release verification

The pinned CPython 3.14.10 implementation reads the declared COLUMNS
environment value before using its original standard-output handle to infer
terminal width. The launcher verifier sets the child width from the parent's
terminal and compares the same parser's root help after normalizing styling
and whitespace. [CPython terminal sizing](https://github.com/python/cpython/blob/v3.14.10/Lib/shutil.py)

Python's ZIP interface supports an explicit entry time, file size and
streaming write mode. The bundle builder uses stable member metadata with
bounded copying. Microsoft documents case-insensitive Windows file lookup
and the ordinary shell's treatment of names ending in spaces or periods.
The Windows smoke checks the complete member map before extraction.
[Python ZIP interface](https://docs.python.org/3.14/library/zipfile.html) · [Windows naming](https://learn.microsoft.com/en-us/windows/win32/fileio/naming-a-file)

PyPA specifies a UTF-8 entry point file with case-sensitive names and
separate console and GUI groups. The wheel verifier compares both launcher
groups against the checked-out project before accepting the archive.
[PyPA entry points](https://packaging.python.org/en/latest/specifications/entry-points/)

| Primary document | Native HTTP status | Retained result SHA-256 | Disposition |
| --- | ---: | --- | --- |
| Python 3.14 terminal size documentation | 200 | `aa6135b74be5c43c95f899de6cfa77399649612bd5276f2a7a27a061f204bdc8` | Required standard-output wording absent from the capture. |
| CPython 3.14.10 `shutil` | 200 | `4bb0b33f4dbcbdd2e174674597259ec188070bb6edee6ede1b6bd28352a8cd6d` | Admitted with the exact terminal-width lookup. |
| Python 3.14 ZIP interface | 200 | `d7a8a7252df93eddb9f2a461a19cc9a318d69296017ddda1cd2111a525b24d1b` | Admitted with the timestamp and streaming-entry terms. |
| Reproducible Builds archive guidance | 200 | `9423ad7b861c7c4e0c48655504cd4d8b7f28eb063181dc667827429d81a2dbde` | Required ZIP wording absent from the capture. |
| Microsoft Windows file naming | 200 | `a9f5a56b9f478f6de33aed6e92046b199dcdcbc04c70f3ed5307d547c66ac9db` | Admitted with the Windows name normalization terms. |
| PyPA entry point specification | 200 | `cd787ef4f2f020b6412fdea41845bfa5a789aff1e11998a4c89a90735d3a38d8` | Admitted with the installed script groups and case rules. |

## Same-directory file publication

Python documents same-filesystem replacement and the Windows read-only mode
setting. Microsoft documents replacement through `MoveFileExW` and the
separate treatment of permissions in a cross-volume move. The application
sets optional attributes on the temporary file in the same directory before
publishing it. The tests exercise permissions and file bytes at that boundary.
[Python file replacement](https://docs.python.org/3.14/library/os.html#os.replace) · [Win32 file moves](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-movefileexw)

| Primary document | Native HTTP status | Retained result SHA-256 |
| --- | ---: | --- |
| Python 3.14 operating system interfaces | 200 | `dd471275611cfc9950337367ef408259266d397e99953c70b867d5effb640121` |
| Microsoft `MoveFileExW` | 200 | `ed49986bdee6ca304c2b47507d6909e6ac9131c9ec5730d997616324b6457a86` |

## Signed recovery inspection and exact arithmetic

The December 3 Python 3.14 documentation distinguishes exact string
construction of `Decimal` from arithmetic governed by the active context.
The USD-M order summary subtracts two verified decimal strings in a local
100-digit context, which covers the maximum retained order aggregate.
The source receipt and its canonical digest remain the original evidence.
[Decimal construction and context](https://docs.python.org/3.14/library/decimal.html)

Python's `-I` ignores `PYTHONPATH` and omits the script directory and user
site-packages from normal discovery. The recovery test adds the package
path verified by the parent and blocks the HTTP clients before dispatching
the real command. CPython's documented `sys.modules` lookup supports the
explicitly unavailable-module fixtures.
[Isolated invocation](https://docs.python.org/3.14/using/cmdline.html#cmdoption-I) · [Import cache](https://docs.python.org/3.14/reference/import.html#the-module-cache)

| Primary document | Native HTTP status | Retained result SHA-256 |
| --- | ---: | --- |
| Python 3.14 Decimal arithmetic | 200 | `1e4e3f1dcf7f23261b6de9edb64401d75ca4f91254d5439a63016179b5270623` |
| Python 3.14 command line options | 200 | `6ede37b69e9cb9bec6ae04d8aae484f5b813c2ba7a66f931a92faacbf0553273` |

## Bounded shadow audit inputs

Python 3.14 documents the text stream line limit in characters. The shadow
audit reads a bounded line, checks its UTF-8 byte budget and parses JSON after
those checks. This retains normal text newline handling across hosts.
[Text stream reading](https://docs.python.org/3.14/library/io.html#io.TextIOBase.readline)

The Python time reference distinguishes wall-clock timestamps, which can move
backward after a system adjustment, from a monotonic elapsed measurement.
Shadow decisions retain both their observation and completion times. The
verified replay rejects a completion that precedes its observation.
[Wall clock](https://docs.python.org/3.14/library/time.html#time.time) · [Monotonic clock](https://docs.python.org/3.14/library/time.html#time.monotonic)

| Primary document | Native HTTP status | Retained result SHA-256 |
| --- | ---: | --- |
| Python 3.14 text I/O | 200 | `511f26edeb3f8359982877daa5fef0c6f2a083de0a0b281243a7b5010cf12ab0` |
| Python 3.14 time functions | 200 | `a1f37e6fa51e5d27211e6a4f20114765263fdb6ce11f190ea3ea73b31d9cffd2` |

## Cross-process ordering for local Stop

The Python 3.14 Unix manual defines `fcntl.flock` over an open file descriptor
and reports `OSError` on failure. On Windows, `msvcrt.locking` applies from the
current offset for the requested byte count. `LK_NBLCK` reports immediate
contention and `LK_UNLCK` releases the region. The existing bounded interlock
uses both platform interfaces and releases the handle on failure. Reusing its
same-path lock ties the legacy state read and atomic replacement together for
cooperating writers. Qualification still needs a physical Windows process
exit and upgrade rehearsal. [Python `fcntl`](https://docs.python.org/3.14/library/fcntl.html#fcntl.flock) · [Python `msvcrt`](https://docs.python.org/3.14/library/msvcrt.html#msvcrt.locking)

| Primary source captured December 3 | HTTP | Retained response SHA-256 |
| --- | --- | --- |
| Python 3.14 Unix file locking | 200 | `499f814cd919023aad59b51ed3c96e55f7e40e9541d282281baff987398d3498` |
| Python 3.14 Windows byte-range locking | 200 | `de798a17ac08f9d55d99d91beaf9020a687fb7ba8122f32d18d748650b43ce44` |

Read-only reporting uses the existing SQLite snapshot mode and rejects the
journal's committed `PREPARED` generation without publication. A normal writer
can still recover the pair under its existing checks. When a learning report
refreshes derived feedback, it reserves the existing journal generation
through the sidecar write. SQLite serializes that update against competing
ledger writers without applying a pending pair.
[SQLite isolation and transaction semantics](#consistent-status-reads-during-a-writer-commit)

## Terminal completion lifecycle

Python 3.14 documents readline as an optional Unix module. Its getter and
setter expose the current completion callback. The plain shell saves that
callback before installing its own and restores the original on exit or
failure. The terminal input still works on platforms without readline.
[Python readline completion](https://docs.python.org/3.14/library/readline.html#readline.get_completer)

| Primary source captured December 3 | HTTP | Retained response SHA-256 |
| --- | --- | --- |
| Python 3.14 terminal completion | 200 | `c06d3b62659bf73bdda4952f8945601fdea0799011d44cf7d6ca059720322b0f` |

## DuckDB batched paper journal reads

The DuckDB 2.0 Python reference defines `fetchmany(size)` for retrieving the
next rows from a current connection result. The integrity and projection
paths consume each result fully before issuing another query on the same
connection. The client batch bounds Python row materialization. Query-engine
working memory and permitted retained inventory remain separate limits.
[DuckDB Python reference](https://duckdb.org/docs/2.0/clients/python/reference/#duckdb.DuckDBPyConnection.fetchmany)

| Primary source captured December 3 | Initial and final HTTP | Retained response SHA-256 |
| --- | --- | --- |
| DuckDB 2.0 Python connection reference | 308 to 200 | `ff28456690d8cb322fe51074703ae0da83facd9f077e09385451f48539284b87` |

## Windows command line quote boundaries

Microsoft's Win32 reference specifies that an even number of backslashes
before a quote yields one backslash per pair and changes quote mode. An odd
number yields a literal quote after one backslash per pair. The terminal
checks quote balance using those rules and hands decoding and memory
ownership to the Win32 parser and `LocalFree`.
[CommandLineToArgvW reference](https://learn.microsoft.com/en-us/windows/win32/api/shellapi/nf-shellapi-commandlinetoargvw)

| Primary source captured December 3 | HTTP | Retained response SHA-256 |
| --- | --- | --- |
| Microsoft Win32 command parsing reference | 200 | `cb96b462d1ad1195db31eb1f841cdcc116cbdf98d30fffbedc971980786614e2` |

## Exact UTC evidence clocks

The Python 3.14 reference documents exact normalization for integer
`timedelta` inputs. Floor division by an elapsed time unit returns an
integer. The evidence parser uses that arithmetic to retain its
millisecond bounds. The UTC renderer adds the exact duration to the
epoch and uses a calendar string only when Python can represent it.
[Python datetime reference](https://docs.python.org/3.14/library/datetime.html#timedelta-objects)

| Primary source captured December 4 | HTTP | Retained response SHA-256 |
| --- | --- | --- |
| Python 3.14 datetime and timedelta reference | 200 | `7eb615c0eedb0d2c6648dc9864e30a098e782c3ba14075442cc2c0e8be731a62` |

## JSON decoder behavior across supported Python versions

CPython 3.14 release notes record the removal of the undocumented C
recursion-limit identifiers introduced in Python 3.13. The application
handles a decoder recursion error as an unreadable local observation.
The regression injects that error so it exercises the same boundary
on each supported interpreter through the application's public preview.
[CPython 3.14 C API changes](https://docs.python.org/3.14/whatsnew/3.14.html#c-api-changes)

A local object containing 20,000 levels of nested arrays raised
`RecursionError` on Python 3.11.18 and 3.13.5. Python 3.14.10
decoded the object in the same probe. These observations establish
the decoder behavior of those tested builds.
[Python JSON decoder reference](https://docs.python.org/3.14/library/json.html#json.loads)

| Verification artifact | Value |
| --- | --- |
| Capture date and native HTTP result | December 4, 2026, HTTP 200 |
| Crawl4AI provider | `0.9.5+flitzzip.portable2` at `faec51ccacfba6fbe65bcc037a8767de1cb39cf7` |
| Native result SHA-256 | `abd517855648bc8c483169eedda8c2defaeceb0b7992df2278a516ada278f769` |
| Capture receipt SHA-256 | `f7b888ab5a15c614493ecf8f30cd5bc1537d1ec2dfdf435e206edd0f0eaa5a23` |
| Extracted Markdown SHA-256 | `a830bd99bfc4f7c37403a9122ff43cdbf8a39ace57086fa116d197fb949d02f3` |
| Local decoder observations SHA-256 | `739d0a53adf613e6f14de1201d7dd258dc9c2ca57ac0bd451d877124f4ac0d23` |

## Read UTF-8 signatures on local JSON imports

The Python 3.14 codec reference describes `utf-8-sig` decoding as
UTF-8 with an optional leading byte order mark removed. The JSON
decoder receives the resulting text. The local catalogue, dashboard
preview and candle loader use that decoding policy when opening
operator files.
[Python codec reference](https://docs.python.org/3.14/library/codecs.html#module-encodings.utf_8_sig)

| Primary source captured December 4 | HTTP | Retained response SHA-256 |
| --- | --- | --- |
| Python 3.14 codecs reference | 200 | `ad0480909f7736a234803944414cf54b2faea9434883d486915f9b323a8ab78f` |

## Read complete test cases incrementally

The Python 3.14 ElementTree reference says incremental parsing can
report a start event before the children of an element are populated.
A complete JUnit case is available on its end event. The CI summary
counts that completed case and removes its element from the parent.
This retains all outcome fields while releasing the parsed subtree.
[Python ElementTree reference](https://docs.python.org/3.14/library/xml.etree.elementtree.html#xml.etree.ElementTree.iterparse)

| Primary source captured December 4 | HTTP | Retained response SHA-256 |
| --- | --- | --- |
| Python 3.14 ElementTree reference | 200 | `7dc59f99e63f4e5f0ea406e09500d4268356f345166a8aa7a6444eb6df328874` |

## Terminal callback arity and command output

Python 3.14.10 documents that `Signature.bind` can test argument
compatibility independently of invoking a callback. A successful
binding verifies that the callback accepts the width. An error from the
callback body can then surface without an additional invocation. Some
callables may have no introspectable signature, so the terminal keeps
the legacy fallback for those cases.
[Python callback signatures](https://docs.python.org/3.14/library/inspect.html#inspect.signature) · [Python signature binding](https://docs.python.org/3.14/library/inspect.html#inspect.Signature.bind)

Python documents that standard output redirection changes the process
stream and that `asyncio.to_thread` carries the active context into its
worker. The terminal migration should first give built-in commands an
explicit text sink, then compare CLI and terminal output before removing
that redirection for those actions. A test with two overlapping
coroutines should verify that a modal action's sink contains only its
own output and that a concurrent connection refresh keeps its output
in its original destination.
[Python stream redirection](https://docs.python.org/3.14/library/contextlib.html#contextlib.redirect_stdout) · [Python thread context propagation](https://docs.python.org/3.14/library/asyncio-task.html#asyncio.to_thread)

## SQLite path identity and companion files

SQLite can store committed pages in the write-ahead log until they
are checkpointed. The rollback journal and shared-memory companion
also have database-derived names. The downloader's log and PID
paths must be distinct from the database and all three companion
paths before any file is opened for output.
[SQLite write-ahead log](https://www.sqlite.org/wal.html#the_wal_file) · [SQLite temporary file roles](https://www.sqlite.org/tempfiles.html#rollback_journals)

Python's `Path.samefile` compares file identities, so it detects
existing hard links that a resolved path comparison alone misses.
The preflight compares the names first because a companion file may
be created only after the database opens.
[Python filesystem identity](https://docs.python.org/3.14/library/pathlib.html#pathlib.Path.samefile)

## Own the temporary file descriptor through stream creation

Python's temporary-file API returns an operating system descriptor
with its path. Wrapping the descriptor with `closefd=False` leaves its
lifetime under caller control. The staging helper can therefore close
the descriptor before attempting the final permission and replacement
steps, including when stream creation raises. Python exception notes
attach cleanup detail to the original write error.
[Temporary descriptors](https://docs.python.org/3.14/library/tempfile.html#tempfile.mkstemp) · [Stream ownership](https://docs.python.org/3.14/builtins/functions.html#open) · [Exception notes](https://docs.python.org/3.14/library/exceptions.html#BaseException.add_note)

## Verify the numeric origin of zero quantities

The Python decimal constructor can represent the original decimal
string before conversion to binary floating-point. Its `is_zero`
predicate identifies exact zero even with a signed zero or a small
exponent. Checking that predicate only after float conversion yields
zero keeps ordinary nonzero quantity validation on its existing
fast path.
[Python Decimal construction](https://docs.python.org/3.14/library/decimal.html#decimal.Decimal) · [Python exact zero predicate](https://docs.python.org/3.14/library/decimal.html#decimal.Decimal.is_zero)

## Review the migrated Binance product and stream documentation

On 5 December 2026 the current official USD-M public and market
stream references described a product field, `st`, for depth, individual
book ticker and aggregate trade events. Native integer one denotes
USD-M; two denotes COIN-M. The application admits the selected USD-M
scope and rejects explicit contradictory or malformed evidence. Older
captures without that field retain their original provenance and
independent symbol and route constraints. Do not infer a symbol from
the underlying pair field.
[Public schema](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/ws-streams/public)
· [Market schema](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/ws-streams/market)

The connection and local order-book pages were updated on 4 December
2026. The migration notice identifies the separate public and market
routes, and the staged capture already subscribes to both. The local
book guide retains the snapshot bridge and preceding update identity
requirements. The provider's API documentation, not a live endpoint,
was consulted.
[Connection guide](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Connect)
· [Migration notice](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Important-WebSocket-Change-Notice)
· [Local book guide](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/How-to-manage-a-local-order-book-correctly)

Maintained guides now reference the current official USD-M catalog
for market-data, account and trade endpoints and the official Spot
documentation repository for market limits and streams. Link
maintenance does not alter a historical research contract or authorize
another capture. In particular, a legacy Polymarket research feed
requires its own prospective transport contract before qualification;
do not substitute aggregate trade events into the frozen raw-trade
population.
[USD-M market data](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data)
· [USD-M account](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/account)
· [USD-M trade](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/trade)
· [Spot documentation](https://github.com/binance/binance-spot-api-docs)

## Numeric and calendar contracts, reviewed 2026-12-05

The current NumPy documentation confirms that differences of unsigned
arrays can wrap. For chronological row positions use direct ordered
comparison, and for signed UTC clock arithmetic establish bounds first.
[NumPy difference contract](https://numpy.org/doc/stable/reference/generated/numpy.diff.html)

The Python 3.14 datetime documentation identifies the platform C time
conversion limits; integer Gregorian ordinals support the full
representable calendar without that dependency. The application derives
the selected UTC date from the exact epoch-day integer, then bounds the
inclusive scope before walking archive periods.
[Python timestamp conversion](https://docs.python.org/3.14/library/datetime.html#datetime.datetime.fromtimestamp)
· [Gregorian ordinal contract](https://docs.python.org/3.14/library/datetime.html#datetime.date.fromordinal)

The Python 3.14 hashing documentation supports bytes-like input directly.
A contiguous typed buffer therefore need not be copied to a temporary
byte string before digest updates. The application retained its exact
fingerprints across the change.
[Hash update contract](https://docs.python.org/3.14/library/hashlib.html#hash.update)

## Model admission and immutable snapshot, reviewed 2026-12-05

LightGBM documents the estimator result contract as an array of
predictions for standard inference. The application uses one row and
one scalar for each of its six binary or regression estimators. Check
the result type, shape and numerical domain before calibration or
magnitude clipping; preserve the existing formula for admitted values.
[LightGBM Booster prediction](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.Booster.html#lightgbm.Booster.predict)

Python's standard JSON decoder normally accepts repeated object names
and special non-finite constants. The documented hooks can enforce a
unique set of members and finite numerical values instead. The current
artifact writer already disallows non-finite numbers; load uses the
same numeric intent and one byte read for digest and qualification.
[Python JSON interoperability](https://docs.python.org/3.14/library/json.html#standard-compliance-and-interoperability)

## Gross numerical and ranking contracts, reviewed 2026-12-05

The current NumPy documentation describes stable indirect sorting as
preserving the original order of equal values. Keep the supported
stable sort option and assign equal average ranks using exact sorted
group boundaries and repetition. This changes implementation cost,
not the ranking definition.
[Stable indirect sorting](https://numpy.org/doc/stable/reference/generated/numpy.argsort.html)
· [Array repetition](https://numpy.org/doc/stable/reference/generated/numpy.repeat.html)

The logarithm is defined on positive real input. A ratio that cannot
be represented in its original numeric type can still have a finite
log-return equal to the difference of the two positive logarithms.
The application retains ordinary calculations and widens only an
unstable result. NumPy's mean documentation also identifies the
accumulator precision as a numerical consideration. Scale finite
extreme reductions only when the original intermediate arithmetic
cannot be represented.
[NumPy logarithm](https://numpy.org/doc/stable/reference/generated/numpy.log.html)
· [Reduction precision](https://numpy.org/doc/stable/reference/generated/numpy.mean.html)

## Exact retained UTC clocks, reviewed 2026-12-05

The contemporary Python 3.14 datetime reference distinguishes aware
timestamps from naive local-time interpretations and identifies the
floating-point result of timestamp conversion. Use an explicit
offset and integer timedelta division to preserve exact millisecond
identities. Python 3.11 and 3.14 time versions recommend the integer
nanosecond wall clock to avoid float precision loss. The report
retains the original millisecond precision and clock tolerance.
[Datetime reference](https://docs.python.org/3.14/library/datetime.html#datetime.datetime.timestamp)
· [Python 3.11 clock reference](https://docs.python.org/3.11/library/time.html#time.time_ns)
· [Python 3.14 clock reference](https://docs.python.org/3.14/library/time.html#time.time_ns)

## Exact quote alignment and weighted direction diagnostics, reviewed 2026-12-05

The current DuckDB reference describes ASOF joins as matching a
single right-side row with an inequality on ordered data. The
left join preserves requested identities when there is no match.
Continue to bind the actual source availability clock, preserve
request ordering and keep stale or causally inconsistent matches
explicitly invalid.
[DuckDB FROM and JOIN reference](https://duckdb.org/docs/stable/sql/query_syntax/from)
· [ASOF join guide](https://duckdb.org/docs/stable/guides/sql_features/asof_join)

The current scikit-learn weighted ROC AUC reference identifies
binary labels, prediction scores and sample weights as distinct
inputs. Preserve actual finite label, score and weight identity
and the half credit for tied ordering. Independent class-weight
scaling changes both numerator and denominator by the same
factor, so the fallback retains the mathematical AUC.
[Weighted ROC AUC reference](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)

## NumPy array temporaries, reviewed 2026-12-05

The current official NumPy broadcasting guide explains that broadcasting can
avoid replicated inputs, but high-dimensional intermediate arrays may still
increase memory cost. Prefer measured exact-output transformations and retain
only the necessary intermediate state.
[NumPy broadcasting guide](https://numpy.org/doc/stable/user/basics.broadcasting.html)

## NumPy missing cell semantics, reviewed 2026-12-05

NumPy masked arrays couple values with validity metadata; the ordinary
underlying array can expose numeric payloads of missing cells. Detect actual
masked entries before converting to ordinary arrays, and distinguish explicit
row eligibility evidence from missing numeric evidence.
[NumPy masked array guide](https://numpy.org/doc/stable/reference/maskedarray.generic.html)

## LightGBM role and calibration boundaries, reviewed 2026-12-05

The current LightGBM Dataset API describes labels and sample weights as
separate aligned evidence. This project's stricter event contract admits
only positive finite weights that remain positive and representable at
the actual float32 training boundary. The current scikit-learn
calibration documentation also distinguishes the classifier's fitting
population from its calibration population. Preserve the chronological
training, purged early-stop and calibration roles in the existing
frozen model contracts; these admission checks are not a claim about
economic or GPU performance.

[LightGBM Dataset API](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.Dataset.html)
· [scikit-learn calibration](https://scikit-learn.org/stable/modules/calibration.html)

## Local model artifact decoding, reviewed 2026-12-05

The current Python JSON documentation distinguishes original ordered
object pairs and decoder hooks from the default dictionary conversion.
Use the existing strict decoder to preserve unique field identity and
reject nonfinite numeric values. The current operating-system reference
describes descriptor-based metadata through fstat; bound the retained
file read using that opened file's regular-file metadata and exact byte
count, separately from model schema and digest validation.

[Python JSON decoder](https://docs.python.org/3.14/library/json.html)
· [Python file descriptor metadata](https://docs.python.org/3.14/library/os.html#os.fstat)

## LightGBM backend parameter evidence, reviewed 2026-12-05

The current LightGBM parameter reference distinguishes CPU, OpenCL GPU
and CUDA devices, the main seed and explicit subordinate integer seeds,
and CPU-only deterministic settings. Keep the selected backend identity
consistent with the requested backend; the signed 32-bit seed admission
bound is a project contract for the three derived native seed values.
Mocked device discovery is not hardware qualification.

[LightGBM parameters](https://lightgbm.readthedocs.io/en/latest/Parameters.html)

## Bounded numerical array validation, reviewed 2026-12-05

The NumPy 2.4 iterator reference describes buffered external loops and
an explicit buffer size. Use bounded boolean temporaries for complete
temporal feature-grid finite checks while preserving the frozen
scaling arithmetic. The isolated synthetic scan comparison was run on
the installed NumPy 2.2.6 and is not a training throughput claim.

[NumPy iterator reference](https://numpy.org/doc/2.4/reference/generated/numpy.nditer.html)

## Multiclass event calibration, reviewed 2026-12-05

The current scikit-learn calibration reference describes temperature
scaling as a single-parameter transformation of multiclass logits
followed by softmax. The current SciPy bounded optimization reference
distinguishes the optimizer success flag from the returned solution.
Preserve the project's frozen calibration objective, actual class axis
and bounds; independently qualify the returned temperature and
nonworsening log loss. This does not qualify a trained trading model.

[scikit-learn probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
· [SciPy bounded optimization](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize_scalar.html)

## Bounded byte streaming for array identities, reviewed 2026-12-05

The current Python buffer documentation describes memoryview access to
binary buffers, and the NumPy 2.4 iterator reference documents ordered,
buffered external loops. Preserve each original byte-stream header
and C-order content; use views for contiguous arrays and bounded
contiguous chunks for noncontiguous arrays. The isolated synthetic
digest measurement used NumPy 2.2.6 and does not qualify training.

[Python memory views](https://docs.python.org/3.14/library/stdtypes.html#memory-views)
· [NumPy iterator reference](https://numpy.org/doc/2.4/reference/generated/numpy.nditer.html)

## Outward numerical bound storage, reviewed 2026-12-05

The NumPy nextafter reference defines the next representable floating
value toward a chosen direction. Determine whether an actual bound
rounded inward relative to the original numeric value before taking
that step. Compare wide integer values without first narrowing them
to float64, and reject a bound that cannot remain finite in the stored
float32 representation. This preserves the supplied label law, not
exchange funding entitlement or total-profit acceptance.

[NumPy nextafter](https://numpy.org/doc/stable/reference/generated/numpy.nextafter.html)

## Per-instance exact funding prefix reuse, reviewed 2026-12-05

Python 3.14 documents cached properties as instance-lifetime attributes,
with concurrent first reads potentially repeating the getter in 3.12
and later. Store idempotent read-only prefixes on each immutable source
series, not in a global cache. Measure retained memory and both cold
and warm execution separately; this is a synthetic software benchmark.

[Python cached property](https://docs.python.org/3.14/library/functools.html#functools.cached_property)

## Exact iterative collection hashing, reviewed 2026-12-05

Python 3.14 hashlib specifies the digest over the concatenated supplied
bytes. Preserve the original array-name separators and per-array
headers as well as each C-order payload when changing the update
boundaries. The isolated synthetic software-only timing comparison verifies equal SHA-256
identities and reduces temporary allocation, not model qualification.

[Python hash update](https://docs.python.org/3.14/library/hashlib.html#hashlib.hash.update)

## Finite scaler and target arithmetic, reviewed 2026-12-05

NumPy 2.4 distinguishes finite-value checks from infinity-only checks
and documents scoped floating error handling. Require finite selected
fitting values and feature transformations before clipping; retain the
existing incomplete-target NaN sentinel while rejecting infinite
normalized or denormalized results. Use local error scopes and explicit
output checks rather than changing global floating-point error behavior.

[NumPy errstate](https://numpy.org/doc/2.4/reference/generated/numpy.errstate.html)
· [NumPy isfinite](https://numpy.org/doc/2.4/reference/generated/numpy.isfinite.html)
· [NumPy isinf](https://numpy.org/doc/2.4/reference/generated/numpy.isinf.html)

## Explicit tensor axes and representable scalar parameters, reviewed 2026-12-05

The PyTorch 2.15 documentation describes automatic broadcasting of
singleton dimensions and the type-specific numerical limits exposed
by finfo. Admit exact positional and quantile axes, floating dtype and
device metadata before the existing loss arithmetic. For the Huber
threshold, require a positive normal representable scalar; for the
transition cost, allow a finite two-unit charge within the return dtype.
Do not add device data synchronization to these metadata checks.
The current CPU comparisons do not qualify DirectML support or memory.

[PyTorch broadcasting semantics](https://docs.pytorch.org/docs/2.15/notes/broadcasting.html)
· [PyTorch type information](https://docs.pytorch.org/docs/2.15/type_info.html#torch-finfo)

## Native training seed range and canonical policy reconstruction, reviewed 2026-12-05

The upstream PyTorch source documents an inclusive seed range from
negative signed 64-bit minimum through unsigned 64-bit maximum. The
existing nonnegative training-seed policy therefore rejects native
integers above the supported upper bound before model or backend
initialization. Reject coercive counts, group sizes and scalar
settings, and compare exact canonical JSON for persisted policies.
The supervised default and target-free configuration bytes are
unchanged. No device performance or hardware qualification is inferred.

[PyTorch manual seed source and contract](https://github.com/pytorch/pytorch/blob/ac43e3116025336271712217a594db96d6e1b33e/torch/random.py)

## Process CPU allocation and LightGBM thread limits, reviewed 2026-12-05

The upstream LightGBM parameter reference, updated 2026-12-02,
recommends limiting training threads to actual CPU cores and avoiding
oversubscription on small datasets. It documents deterministic CPU
results across thread counts under the same data and other parameters,
with a fixed column-wise or row-wise implementation. Python
process_cpu_count reports CPUs usable by the calling thread; Linux
cgroup v2 cpu.max expresses bandwidth as quota and period, or max for
unlimited. Enforce these observable bounds when selecting the CPU
backend, including an explicit outer OpenMP setting. The cgroup
receipt is a best-effort visible bound, not a claim that every
ancestor or scheduler constraint can be discovered. Do not alter
accelerator thread configuration, qualify GPU behavior, or rewrite
existing source-bound model receipts. The native LightGBM model text
records the actual thread count, so its hash legitimately changes
even when tree and prediction identities are unchanged.

[LightGBM parameter reference](https://github.com/lightgbm-org/LightGBM/blob/439e6e9a1cdd034eb3fe07ad1c9730e648725e5b/docs/Parameters.rst)
· [Python process CPU count](https://docs.python.org/3/library/os.html#os.process_cpu_count)
· [Linux cgroup v2 CPU interface](https://docs.kernel.org/admin-guide/cgroup-v2.html#cpu-interface-files)

## Stable average ranks and explicit real vectors, reviewed 2026-12-05

NumPy documents stable argsort as preserving the original order of equal
values. The retained association metric uses zero-based average ranks,
not ordinal ranks or a change to the selected population. Group equal
sorted values and scatter their exact midpoint rank back to source
order. Admit aligned native finite values without lossy float64
conversion, while retaining the previous explicit nonfinite prediction
count. The synthetic timing records the temporary-memory tradeoff.

[NumPy argsort](https://numpy.org/doc/stable/reference/generated/numpy.argsort.html)

## Bounded canonical array payload streaming, reviewed 2026-12-05

NumPy nditer supports buffered external loops, explicit operand
dtypes, C-order traversal and a bounded buffer size. Preserve the
retained field-name and little-endian shape header, convert only the
current bounded chunk, and canonicalize NaNs only for the dataset
schema that originally did so. The evaluation fingerprint retains
its original floating bit policy. Check exact output parity across
contiguous, strided, endian-swapped, empty and NaN-bearing synthetic
arrays rather than changing the identity schema.

[NumPy nditer](https://numpy.org/doc/stable/reference/generated/numpy.nditer.html)

## Native persisted dataclass field admission, reviewed 2026-12-05

Python's dataclass generator derives fields from annotations but does
not ordinarily validate their annotated types. An apparently well-typed
deserialized object therefore still requires explicit checks before
native model reconstruction. Admit structural split and ensemble evidence,
aligned counts and finite native metric fields at persistence and replay
boundaries; preserve ordinary generated artifacts and exact replay.

[Python 3.11 dataclasses](https://docs.python.org/3.11/library/dataclasses.html)

## Integer state admission before numerical narrowing, reviewed 2026-12-05

NumPy's astype conversion defaults to its unrestricted casting mode.
A narrow destination dtype is not evidence that the source values
represented the registered states or integer indexes. Check native
dtype, mask, rank and value bounds first, then retain the existing
state storage dtype without an additional copy when possible.

[NumPy 2.2 astype](https://numpy.org/doc/2.2/reference/generated/numpy.ndarray.astype.html)

## Exact lowercase digest predicates, reviewed 2026-12-05

Python's compiled regular-expression fullmatch checks the whole
string. One fixed ASCII hexadecimal pattern and native-string type
check can replace identical strict digest predicates without adopting
the normalization behavior of other historical callers. Compare exact
admission outcomes and synthetic timing before publication.

[Python 3.11 re fullmatch](https://docs.python.org/3.11/library/re.html#re.Pattern.fullmatch)

## Fixed tuning population scalar optimization, reviewed 2026-12-05

SciPy's bounded scalar optimizer takes a one-variable scalar objective
and finite fixed bounds. The retained temperature objective can close
over the previously admitted tuning outcome and probability vectors.
Validate their native values and shape once before optimizing, retain
the registered bounds, tolerance, clipping and loss arithmetic, and
compare ordinary generated calibration and score identities.

[SciPy minimize_scalar](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize_scalar.html)

## Compact prediction-table columns and independent temporary files, reviewed 2026-12-05

Python's typed array container stores constrained numeric values and
exposes the buffer interface. Read the eight numerical columns into
native signed integer and double arrays, retain one policy tuple,
and verify the reconstructed NumPy vectors against the exact table
contract. The documented tempfile interface supports unique names
in a caller-selected directory; close the independent temporary file
before replacing the existing local destination. Keep the fixed gzip
header, compression and numeric text unchanged.

[Python 3.11 array](https://docs.python.org/3.11/library/array.html) ·
[Python 3.11 tempfile](https://docs.python.org/3.11/library/tempfile.html)

## Strict local report JSON decoding, reviewed 2026-12-05

The standard Python JSON decoder accepts extensions including nonfinite
numbers and repeated object names by default. Use the repository's
already qualified strict decoder consistently at persisted report and
resume boundaries, while preserving explicit file-size errors and
the original canonical report and design digest formats.

[Python 3.11 JSON interoperability](https://docs.python.org/3.11/library/json.html#standard-compliance-and-interoperability)

## Native candidate configuration contracts, reviewed 2026-12-06

The Python typing documentation distinguishes TypedDict key and value
annotations from runtime validation. A report's canonical JSON identity
retains scalar distinctions that ordinary Python equality can erase.
Admit the entire registered native screening request before creating
output and compare the persisted exact configuration.

[Python 3.14 typing](https://docs.python.org/3.14/library/typing.html#typing.TypedDict) ·
[Python 3.14 built-in types](https://docs.python.org/3.14/library/stdtypes.html#mapping-types-dict)

## Exact contiguous calendar windows and deterministic minimum selection, reviewed 2026-12-06

Python date subtraction yields an exact timedelta without constructing
a destination date beyond the representable calendar. For sorted unique
dates, a fixed endpoint distance proves that all intervening dates are
present. The documented minimum operation chooses the first occurrence
of an equal key, matching the earlier first sorted result. Preserve the
original space-filling score, hash tie-break and output order in synthetic
parity and software-only timing comparisons.

[Python 3.14 date arithmetic](https://docs.python.org/3.14/library/datetime.html#date-objects) ·
[Python 3.14 min](https://docs.python.org/3.14/library/functions.html#min)

## Scalar identity in deterministic design evidence, reviewed 2026-12-06

Python's native numeric equality permits distinct numeric types to
compare equal, and the mapping documentation explicitly notes that
equal numeric keys can address the same entry. The experiment digest,
however, identifies the canonical serialized scalar type and value.
Admit registered native choice types, bounds, source indices and counts
without applying string or integer coercions to persisted identity.

[Python 3.14 numeric and mapping types](https://docs.python.org/3.14/library/stdtypes.html#mapping-types-dict) ·
[Python 3.14 typing](https://docs.python.org/3.14/library/typing.html)

## Native DuckDB column populations and ordered views, reviewed 2026-12-06

DuckDB documents fetching columnar NumPy arrays, including masks for SQL
NULL values. A nullable price mask is distinct from a missing required
clock or count. Admit the registered dtype and population first and use
ordered contiguous NumPy slices for each symbol, retaining the original
values without the repeated advanced-indexing copy.

[DuckDB Python conversion](https://duckdb.org/docs/2.0/clients/python/conversion.html) ·
[NumPy copies and views](https://numpy.org/doc/stable/user/basics.copies.html)

## Bounded canonical array traversal, reviewed 2026-12-06

NumPy documents buffered external-loop iteration in a caller-selected
order. Preserve the already registered little-endian dtype-and-size and
named-shape headers separately, but reuse their bounded C-order payload
traversal and canonical NaN replacement. Verify byte identities before
reporting allocation or timing changes.

[NumPy nditer](https://numpy.org/doc/stable/reference/generated/numpy.nditer.html)

## Immutable feature identities and bounded cache cardinality, reviewed 2026-12-06

Python's functools cache memoizes hashable arguments and reuses the
result. Admit the registered native string first; only the three fixed
canonical layer names can reach the cache. Their returned tuples are
immutable and preserve exact ordering. Compare canonical JSON identity
instead of permissive Python scalar equality for the retained freeze.

[Python 3.14 functools cache](https://docs.python.org/3.14/library/functools.html#functools.cache)

## Exact descending tie-group average precision, reviewed 2026-12-06

NumPy 2.2 documents local slice reduction via reduceat and notes that
the final cumulative sum can differ from a pairwise sum. Preserve the
original left-to-right arithmetic by accumulating precision contributions
in stable descending score-group order. Compare exact tied and unique
generated results and measure allocation as well as runtime.

[NumPy 2.2 reduceat](https://numpy.org/doc/2.2/reference/generated/numpy.ufunc.reduceat.html) ·
[NumPy 2.2 cumsum](https://numpy.org/doc/2.2/reference/generated/numpy.cumsum.html)

## Exact randomized comparison p-value identities, reviewed 2026-12-06

SciPy's permutation-test documentation explains the conservative randomized
p-value convention that adds one to the numerator and denominator. Retain
the original blocked sign-permutation algorithm and verify the reported
native p-value agrees with that discrete draw-count grid. The report
validation verifies retained arithmetic and aligned populations, not
whether the underlying exchange records were independently reconstructed.

[SciPy permutation test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)

## Ordered native UTC-month row spans, reviewed 2026-12-06

NumPy 2.2 documents binary search for insertion points in sorted arrays.
After native source and contiguous eligible month admission, exact left
and right calendar bounds identify the original chronological role
rows without scanning the complete population for each fold. Preserve
row order, empty-span behavior, model artifacts and report identities.

[NumPy 2.2 searchsorted](https://numpy.org/doc/2.2/reference/generated/numpy.searchsorted.html)

## Atomic unused-name publication, reviewed 2026-12-06

POSIX.1-2024 specifies that link creates a hard link atomically and fails
with EEXIST when the destination already has a directory entry. Python
3.14 exposes the operation through os.link on supported Unix and Windows
platforms. Publish only a completed same-directory temporary file;
unsupported filesystems fail closed rather than falling back to a
replacement. Distinguish an established final name from a subsequent
temporary-alias cleanup failure.

[POSIX.1-2024 link](https://pubs.opengroup.org/onlinepubs/9799919799/functions/link.html) ·
[Python 3.14 os.link](https://docs.python.org/3.14/library/os.html#os.link)

## Retained physical flow finite-value admission, reviewed 2026-12-06

DuckDB 2.0 documents isfinite(x) as true only for finite floating-point values. Use it alongside explicit null and nonnegative checks in a shared grouped fact predicate. Source audit counts and exact day clocks are reconciled independently.

[DuckDB 2.0 numeric functions](https://duckdb.org/docs/2.0/sql/functions/numeric.html#isfinitex)

## Causal forward carry with native prefix accumulation, reviewed 2026-12-06

NumPy 2.2 ufunc.accumulate implements a prefix accumulation. A maximum over observed trade positions selects only the most recent prior or same-second observation, never a future position. Preserve missing leading values and the registered age sentinel and reproduce the complete original flow fingerprint.

[NumPy 2.2 ufunc.accumulate](https://numpy.org/doc/2.2/reference/generated/numpy.ufunc.accumulate.html)

## Bounded source inventory reads, reviewed 2026-12-06

Python 3.14 documents that buffered read(size) returns at most the
requested number of bytes. Admit the registered maximum plus one byte
before strict JSON decoding. Hash the retained decoded source bytes
rather than reopening a mutable path for an independent digest.

[Python 3.14 buffered I/O](https://docs.python.org/3.14/library/io.html#io.BufferedIOBase.read)

## Owned embedded warehouse connection lifecycle, reviewed 2026-12-06

DuckDB 2.0's Python DB-API documents connection-local read-only mode
and configuration. Treat admission as one connection lifecycle; release
a failed setup and never reuse a partially configured connection.

[DuckDB 2.0 Python DB-API](https://duckdb.org/docs/2.0/clients/python/dbapi.html)

## HTTP declared representation length, reviewed 2026-12-06

RFC 9110 section 8.6 defines Content-Length as a nonnegative decimal
octet count, with grammar 1*DIGIT. The archive contract also requires
a nonempty bounded representation, exact frozen length when registered
and agreement with the observed streamed bytes before publication.

[RFC 9110 section 8.6](https://www.rfc-editor.org/rfc/rfc9110.html#section-8.6)

## Frozen HTTP representation validator and modification clock, reviewed 2026-12-06

RFC 9110 sections 8.8.2 and 8.8.3 define the Last-Modified timestamp
and opaque entity-tag representation validator. Compare the retained
contract's normalized provider version and exact timestamp against
native response headers. Keep the independently checksummed filename
and byte population as separate evidence.

[RFC 9110 section 8.8.2](https://www.rfc-editor.org/rfc/rfc9110.html#section-8.8.2)
· [RFC 9110 section 8.8.3](https://www.rfc-editor.org/rfc/rfc9110.html#section-8.8.3)

## Exact native warehouse selection in bounded grouped queries, reviewed 2026-12-06

DuckDB's Python client documents prepared-statement parameter conversion,
native list conversion, and unnesting list values in a subquery. A typed
list parameter expresses the exact period or archive identity population
without expanding SQL text per item. A window count over the selected
current records rejects ambiguous periods before source version matching.
Group physical fact checks only over admitted archive identities; preserve
the original input order when assembling the public receipts.

[DuckDB Python DB-API](https://duckdb.org/docs/current/clients/python/dbapi)
· [Python conversion](https://duckdb.org/docs/current/clients/python/conversion)
· [Unnesting](https://duckdb.org/docs/current/sql/query_syntax/unnest)
· [Window functions](https://duckdb.org/docs/current/sql/functions/window_functions)
