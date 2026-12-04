# Market coverage evidence

## Signed model readiness

The saved candle and L2 replay reports use integers for counts and finite
numbers for measured fractions and durations. SQLite candle coverage must
stay between the configured minimum and one. Gaps must stay between zero
and the configured maximum. An L2 report must record integer zero for
sequence gaps, crossed books and invalid events. Malformed integrity
warnings produce a blocking check that names the field.

1. Start with a retained model that passes the applicable candle and replay
   checks. Confirm readiness reports the same symbol, counts and duration
   when loaded through the installed command.
2. Replace a count with a fraction, text, or a boolean. Check that the gate
   names that field and blocks startup. Repeat with negative candle gaps,
   candle coverage above one, and timing metrics encoded as text.
3. Exercise an empty JSON array, an in-memory tuple, a hard warning, a
   scalar, and a list containing a nontext warning. An omitted or null list
   remains readable for older artifacts.

All 24 malformed cases failed on the parent revision. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed all 424 tests, with
all 34 changed executable lines covered. The built wheel matched 614
application modules from the source distribution. The test scope included
the candle producer, model promotion, financial checks and three installed
CLI paths. Live causal utility, capture provenance and physical Windows
acceptance are tracked in the corresponding release gates.
[Release implementation guide](../../../RELEASE_IMPLEMENTATION_GUIDE.md#5-qualify-evidence-and-models)

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `03b646e8b6b2674529210d31165f9f584d6d7f4c3e57ce3372c1d98c85b5a414` |
| Source distribution SHA-256 | `07264b8b60912414f507e05be65ad887bbd7d5c9fa7ea008ad0892c14536a155` |
| Model readiness blob | `e761b29041bf3c4708b9d7b1a000311b9452ce3d` |

## Model Lab and AI review

Accepted Model Lab outcomes need a text source scope, integer candle and
model-row counts, a finite numeric coverage fraction and integer zero gaps.
The financial check preserves the recorded integer count in its result.
AI review reports invalid coverage fields through its deterministic
precheck before contacting the provider.

1. Replace the source scope with a list, either count with a fraction or
   text, the coverage fraction with a boolean or text, or the gap count
   with `false` or text. Check that the corresponding financial field blocks.
2. Record `9007199254740993` as a synthetic test count. Verify the financial
   check carries that exact integer through its metric.
3. Use a malformed count, ratio or gap value in a saved Model Lab report.
   Verify AI review stops before provider preflight and records the field
   path. Repeat with the approved fixture and compare the prompt and report
   fingerprints with the parent revision.

All 13 regression cases reproduced a failure on the parent revision. The
accepted compact review prompt retained SHA-256
`6e35a79e71cea206a5e02913443df85da853a8ad46ac0c8aa8f9c3d56c219981`.
The complete financial report fingerprint fixtures matched.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each passed
all 437 tests, covering all eight changed executable lines. The built wheel
matched 614 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `0537c49fbeebc66f121b0e2d1c225b590cc44a4c5b91eee232e72c94f65b6969` |
| Source distribution SHA-256 | `a27b93f1ca909ad9b1a4dbcbd940a118ac9815aaeccd4dba3ba1da978dc7245c` |
| Financial sanity blob | `7bc065c44338c2e08d43ef6f5d7649aa8d1e1f6b` |

## Bounded candle windows

A fixed-cadence coverage report measures whole missing steps between each
requested bound and the earliest or latest observation. Backtest panel
windows select candle closes. Optimization history selects candle opens.
The report records the selected clock and retains the observed close times
as the evaluated span. Its gap count includes each missing edge as one gap.
The fraction counts distinct closes against the expected slots.

1. Retain three consecutive closed candles from a requested seven-slot
   window. Check for two gaps and a fraction of `3 / 7`.
2. Select by open time with close times one millisecond before the next
   open. Check that the open-filtered request detects both missing edges
   and still reports its observed close span.
3. Use a single repeated close beside an incomplete edge and one whole
   missing step. Verify the fraction is `0.5`. Verify an empty window
   reports zero coverage and failed integrity.

Three regressions failed on the parent revision. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed all 342 tests, with
all 42 changed executable lines covered. The built wheel matched 614
application modules from the source distribution. Monthly windows retain
the previous nominal-cadence calculation at this checkpoint.

On 250,000 synthetic ordered one-second candles, the full-history report
matched the parent field for field. On this host, median runtime across
five calls fell from 111.16 ms to 54.54 ms. Peak traced Python allocations
fell from 14,055,688 to 2,055,944 bytes in separate calls. The measurement
describes coverage reporting on that input.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `d52ef7c456ce6b74cc93cdf03d160327665df25ec19b910f82e9fa787b0f0925` |
| Source distribution SHA-256 | `5d9fe73a448cad6ace0c749953cc765d85a862fd8c15aaa9bc8c4f353f4745f8` |
| Coverage report blob | `9fac862d54c1c09cafd9ca0216d8dec55c6b0c53` |
| Optimization evidence blob | `c532f8c289458cd4d8d32add58d307a320d67d7d` |
| Allocation and runtime receipt | `4e12c3dbf734f96e6fe417057ab957fc8c1dc66c3e08db2a7be454f7b17bee51` |

## UTC monthly candles

Binance's dated Spot reference lists `1M` separately and distinguishes the
candle start and close in its UTC stream. Its example uses an inclusive
last-millisecond close. The report counts UTC months from the recorded
opens, then applies bounds on the clock used to select the window. It also
accepts local files whose retained close timestamps consistently equal the
next month's open. The nominal 30-day duration remains a planning value.
[Binance Spot stream reference](https://github.com/binance/binance-spot-api-docs/blob/95ee7ad7cb206007aa11ff0326258ae2c2315cd8/web-socket-streams.md#klinecandlestick-streams-for-utc)

1. Retain January and March 2023. Verify that February contributes one
   gap and the fraction is `2 / 3` despite the 59-day close-to-close change.
2. Retain March 2024 inside a window covering the February through April
   closes. Verify two missing slots and a fraction of `1 / 3`. Bound the
   request to March and verify full coverage.
3. Use a start on February 2 with open-time selection. Verify the February
   open falls outside the request. Repeat with an exclusive-close file
   and confirm the original close timestamp remains in the report.

Four cases failed on the parent revision. Source Python 3.13, locked
Python 3.11 and installed Python 3.14 each passed all 364 tests. All 55
changed executable lines were covered. The built wheel matched 614
application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `e3eeb7f1866f1d476edd26ff99d568fc8bf8452a581d711a36e7c2c2f6acb4f3` |
| Source distribution SHA-256 | `523bebde966d250169bade528d2923e7180c56b6d995b39466df3427865c401a` |
| Coverage report blob | `535d60d35e0c69ac146b9e3f528ab5a7d17bf1e0` |
| Interval helpers blob | `cf95b5729f917ca193bd7b9431e4fecd68b66b40` |
| Official reference receipt | `57e09bad262091ab934f2d80778bc6868285c3a1c72cee95af2c9a7777c1e69a` |

## SQLite history health

SQLite computes fixed-cadence edge counts from the observed open-time
phase. Its expected count includes whole missing edge slots. Monthly
history uses UTC month opens, including windows with an eligible slot
and no rows. The pre-training health report consumes these calculations.

1. Retain one-minute opens at 120,000 and 180,000 ms. Request the inclusive
   range from 90,000 to 210,000 ms. Verify two expected opens, zero missing
   slots and full coverage.
2. Retain January and March 2023 monthly opens. Verify three expected
   months and one missing month. Repeat across February 2024 and confirm
   the missing leap-month slot is counted.
3. Request an empty February window from the first to February 29 and
   confirm one missing open. Move the start to February 2 and verify the
   expected slot count is zero.

Three regressions failed on the parent revision. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed all 287 tests.
All 27 changed executable lines were covered. The built wheel matched
614 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `4988c379e41fc0da1b7aa71a9de4a1ec37177a05d049c985cbd5182ea7fa176a` |
| Source distribution SHA-256 | `ccf204226465e4156570c99766bd63fe5cea195f3b1eb4bb8d43db8bf16639e5` |
| SQLite market store blob | `58271f0ad9d4b7bdb3a442dc166cd04c714dbfc2` |
| Coverage report blob | `df43a3c9057268275fcc3b97177d968cf74c2801` |
| Interval helpers blob | `84525f40062d9e78354ffd3a2ba2f2fb73e7923a` |

## Read coverage from one SQLite snapshot

SQLite history health derives the number of candles, observed span and gap
details from the same ordered cursor. Its monthly branch counts distinct
UTC months from that cursor. The reader streams timestamps and releases
the cursor after consumption.

1. Retain two candle opens with a missing slot. Commit the missing row on
   a second connection just before the coverage cursor opens. The report
   must show three rows, zero gaps and full coverage.
2. Commit the missing row after the coverage cursor opens. Check that the
   current report consistently shows two rows and one gap. The next report
   must show the commit.
3. Use an ordinary read with 150,000 retained synthetic one-second candles
   and one missing slot. Compare the returned report with the preceding
   implementation and count SQL statements.

The before-cursor case reproduced a mixed report on the parent revision.
The 150,000-row report matched the parent field for field. On this host,
the SQLite statement count fell from two to one and the median of five
reads fell from 103.32 ms to 87.54 ms.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each passed
all 289 tests. All 23 changed executable lines were covered. The built
wheel matched 614 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `ce49c8077d01e5e327ed0d6ef3525895e07d5786e710ea24ffe6940ea745308a` |
| Source distribution SHA-256 | `88d54a38c6d61f8a75d19a547e712b12e32278b368267028e47e5e901e6d2682` |
| SQLite market store blob | `c521881d67094cf679753a7eec19db0a66a86edd` |
| SQLite statement and latency receipt | `17dd3e25e83f32ce7f1c5664507e8b436e44bb72a7c1410f0f3911acb9d221f9` |

The first broad collection found one test still importing the retired gap
helper. Its replacement exercises the SQLite schema and public coverage
method. A null open timestamp is rejected, and the original two rows
still report one missing slot. The database integrity scope passed all
32 tests on source Python 3.13, locked Python 3.11 and installed Python
3.14.

## Read coverage and archive receipts together

The operator health command and optimization read candle coverage and
archive receipts within one SQLite transaction. A second connection can
finish an import during that read. The new rows and archive receipt become
visible to the next health report. SQLite's WAL documentation describes
the retained snapshot semantics used here.
[Retained SQLite references](../../2026-12-02/runtime-architecture/research.md#consistent-status-reads-during-a-writer-commit)

1. Retain two candle opens and no verified archive. Require a verified
   checksum in pre-training health. Publish a third candle and its archive
   receipt on another connection after the first coverage read.
2. Verify the current report shows two rows and blocks. Verify the next
   report shows three rows and the committed checksum receipt.
3. Interrupt the archive read. Verify a transaction started by the report
   is released. Repeat inside an existing caller transaction and verify
   the caller retains ownership.

On the parent revision the writer interleaving produced a passing result
that combined the old two-row coverage and the new checksum receipt.
Source Python 3.13, locked Python 3.11 and installed Python 3.14 each passed
all 303 tests, with all 14 changed executable lines covered. The built
wheel matched 614 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `0e435043945cfd25b1c0ef5f320f721eee11df01538327453765adea97b4bb02` |
| Source distribution SHA-256 | `6c7524ae2ac12cf43542d40649575c219028076426a1682d43c301fe0a6d9137` |
| SQLite market store blob | `632c79b3262c800fe9c61e5a6cf1e64972b182c6` |
| Optimization evidence blob | `9d0b9c77c4e19fb0d8c1355ad224f8399c1aee7f` |
| CLI blob | `1eddcb72b48529e9873589bdd3b65c8545438d95` |

## Require a completed verified archive

Binance documents per-ZIP SHA-256 sidecars and records replaced archives.
The operator command and optimizer share a health assessment that checks
completion as well as ZIP verification. It counts only completed verified
receipts that supplied candles. The raw checksum breakdown still shows
verification outcomes recorded during failed or restarted ingestion.
[Binance Public Data reference](https://github.com/binance/binance-public-data/blob/d571690eb66760763b0bd6e27e8cd35603c7e244/README.md#checksum)

1. Retain contiguous candles and record a verified ZIP whose import failed,
   restarted, or inserted zero candles. Confirm required-checksum health
   blocks and reports zero completed verified archives.
2. Complete another verified archive with candle rows. Verify the report
   counts it and retains any superseded error as a warning when the coverage
   policy passes.
3. Pass promotion fresh evidence with zero, a boolean or text in the count
   field. Verify every malformed count blocks even when the raw checksum
   count is positive. Repeat with a valid current report and the older
   integer checksum summary.

Five archive failures reproduced incorrect acceptance on the parent
revision. Python 3.13 source, locked Python 3.11 and installed Python
3.14 each passed all 314 tests, covering every one of the 67 changed
executable lines. The built wheel matched 615 application modules from
the source distribution. The official archive reference receipt has
SHA-256 `f8203ebe91881c2903ed9470b983194d8a73618db687c5a3c2b8621fe47a410c`.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `6539c760e724e2b9e2b1293ac0478c8c45c7a6f077f273fd4c793f9ec195e621` |
| Source distribution SHA-256 | `d7fa99892929325ad86648bd386a21c7f4e5eb41f243585e06c48a10619f9039` |
| Shared health assessment blob | `f7e6e5c0476e0c74b2d5a1af4e4cb047a2216e0d` |
| Optimization evidence blob | `3ba4d769cdebec4b75cb6acf1259f4671ccc96c3` |
| CLI blob | `0e64bea48f38d6b50d504eae9d6f288fbc65cc24` |

## Reuse a verified archive receipt

Strict archive ingestion reuses a completed receipt when its stored archive
SHA-256 matches the stored sidecar SHA-256. A weak or inconsistent receipt
triggers a new download and sidecar check. Archive scope belongs to the
original symbol, market, interval and known period. A conflicting request
returns an error and preserves the retained receipt.

1. Retry a completed unverified archive and one whose stored checksums
   disagree. Verify each downloads again and compares the supplied sidecar.
2. Retry a completed, matched receipt. Confirm the result carries its
   existing SHA-256 values and the downloader receives no calls.
3. Combine `--require-checksum` with `--no-verify-checksum`. Confirm the
   CLI rejects the combination before listing and the ingestion function
   rejects it before opening a receipt. Request a conflicting symbol with
   and without `--force` and verify the original receipt.

Seven cases failed on the parent revision. Source Python 3.13, locked
Python 3.11 and installed Python 3.14 each passed all 58 tests, covering
all 18 changed executable lines. The built wheel matched 615 application
modules from the source distribution. All archive responses were local
fixtures.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `2a053ead0baeb52a2173cb91c7029162ed09a2664605bd815c6871a3e479cc62` |
| Source distribution SHA-256 | `5cbb35313d448d41679c59bd9a6c71abc91a239b681a767289ebcd255e71ec17` |
| Archive ingestion blob | `440b2d3e130ae778f910eb754f0d14f417880073` |
| SQLite market store blob | `a2b72850878e9f9bce7161b1d296f94952129ee2` |
| CLI blob | `c0a8ab5fb511625684dfc46b8158171b0d94f58d` |

## Preserve exact trade IDs and counts

Binance's public archive reference documents microsecond timestamps for
Spot data beginning January 1, 2025. Candle and aggregate trade parsers
normalize timestamps to milliseconds. The same integer reader preserves
trade counts and aggregate, first and last trade IDs within SQLite's signed
64-bit range. Aggregate trade prices and quantities must be positive finite
numbers. Integral decimal text remains readable.
[Binance Public Data reference](https://github.com/binance/binance-public-data/blob/d571690eb66760763b0bd6e27e8cd35603c7e244/README.md)

1. Parse an aggregate trade with ID `9007199254740993` and a microsecond
   timestamp. Check the original ID and the normalized millisecond timestamp.
2. Replace an ID or candle count with a fraction, a negative count or an
   integer beyond the storage range. Exercise a nonfinite trade price and
   quantity. Each malformed row is rejected.
3. Repeat with representative decimal integral text and valid historical
   timestamps. Verify the Spot and derivatives callers still load their
   accepted archive fixtures.

Twelve regression cases failed on the parent revision. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed all 82 tests and
covered all 26 changed executable lines. The built wheel matched 615
application modules from the source distribution.

On 100,000 synthetic valid aggregate trade rows, both parsers produced the
same record digest. Median runtime across five parses on this host fell
from 405.84 ms to 308.22 ms.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `d885e55508088ce865737e1faa9f8216d41ddc8d34bda80e160ae422bdc0de0e` |
| Source distribution SHA-256 | `c62d72021053e1822e8728df578d3d14c98daa0791d2babf5528ff32cba45be0` |
| Archive parser blob | `b5c2e0305419b45e5ab5f9198e2d227854f1e264` |
| Parser identity and latency receipt | `2d1488710333975f5d23108d47220868bbdefe2d0d94fad076980e64dbece9bc` |

## Read the latest open through the series index

Incremental candle sync reads the latest open with a one-row query on the
existing symbol, market and interval index. Check a database containing
later candles in another market, interval and symbol. The lookup must
return the requested series' latest open. An empty series returns `None`.

The bounded-query regression failed on the parent revision. On 120,000
synthetic one-second candles, both implementations returned the same
timestamp. SQLite used the existing covering index. Median latency across
seven calls on this host fell from 13.8487 ms to 0.0035 ms.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each passed
all 83 tests. Both changed executable lines were covered. The built wheel
matched 615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `e81da0cf79999e413fd689a78d26e77bf996db24956a9f5992030c6603c3afa3` |
| Source distribution SHA-256 | `70aea1fbd27bf1fe77c68e6588bb155fbf20cffcd3c96c1677fb7b07fafa82b9` |
| SQLite market store blob | `57d2c8286dbe729ab11ab13140a0c238f86bee2e` |
| Latest-open performance receipt | `2fa2cabd5afe2a6fc6b735de5391de0a18576c82be73c8cf26afe293f5fd8cee` |

## Bind archive rows to their UTC period

During ingestion, candle opens and raw aggregate trade timestamps must
fall inside the known UTC archive period. Verification runs before the
row enters a candle batch or the raw trade writer. The final millisecond
of the period remains eligible. A mismatch produces an error receipt and
records any earlier valid chunks already written.

1. Import a verified ZIP with its first row just outside the requested
   day. Repeat for klines and aggregate trades with carry-forward disabled.
   Verify there are zero stored rows and an error receipt.
2. Import an aggregate trade at the final millisecond of the requested day.
   Verify its raw timestamp and the last one-second candle open both persist.
3. Commit one valid kline chunk, then process an out-of-period row. Verify
   the original valid candle remains, the conflicting row is absent and
   the error receipt reports the exact committed count.

Three out-of-period cases were accepted on the parent revision. Source
Python 3.13, locked Python 3.11 and installed Python 3.14 each passed all
88 tests. All 10 changed executable lines were covered. The built wheel
matched 615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `3b2a443e80fcbe754c63a7462d46ca37483f0e4ce242371ce94b1e950e667b57` |
| Source distribution SHA-256 | `db87278fb50977cee747242e6ebe258ccc07c98ca9d933498b2ef8869f579a4c` |
| Archive ingestion blob | `8af93932f9b6e4fcc13fe5f26a22b28a732d9636` |

## Retain the period from a dated archive

Ingestion derives the evidence period from a dated archive filename. The
operator and optimizer can use that receipt for bounded health checks.
When a legacy receipt has a blank period and verification is required,
ingestion reads the ZIP and sidecar again before completing the receipt.

1. Import a dated archive with the period argument omitted. Confirm the
   result, SQLite receipt and bounded health check all use the same period.
2. Repeat against a legacy completed receipt whose period is empty and
   whose stored ZIP and sidecar SHA-256 values match. Verify ingestion
   rechecks the ZIP and completes the dated receipt.
3. Supply a period that conflicts with the filename. Confirm the error
   occurs before the archive downloader runs or a receipt is created.

All three cases failed on the parent revision. Source Python 3.13, locked
Python 3.11 and installed Python 3.14 each passed all 91 tests. All eight
changed executable lines were covered. The built wheel matched 615
application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `d2a931d02c92d22da073ce2f64d9720dd16eed2eb9cb244b7d9fc454017e0562` |
| Source distribution SHA-256 | `688c2f6044b9a3289fbced17076f987eebb31b4ed2a769d643eabe226203d69c` |
| Archive ingestion blob | `2198d18f7a1b27d6ecab69ac694faf22cbca51b0` |
| SQLite market store blob | `62495f7377aa95f879d1462bfc0ff8507cfe282a` |

## Read exact REST candle and snapshot clocks

The Binance Spot REST reference identifies each kline by its open time.
Its JSON example reports open and close timestamps and a trade count as
integers. REST klines, ZIP archives and snapshot capture share an exact
integer reader. Klines report malformed required fields as API errors.
Snapshot capture keeps the original fallback for an invalid preferred
exchange clock.
[Binance REST kline reference](https://github.com/binance/binance-spot-api-docs/blob/95ee7ad7cb206007aa11ff0326258ae2c2315cd8/rest-api.md#klinecandlestick-data)

1. Return a fixture trade count of `9007199254740993` via Spot and Futures
   `get_klines`. Verify exact identity in the public candle object.
2. Replace a kline clock or count with a boolean, a fraction or an out-of-range
   integer. Confirm the API error identifies the field.
3. Use a valid large snapshot clock, then try a fraction, a boolean, infinity,
   a negative clock and an integer outside SQLite bounds. Confirm malformed
   clock values use the local fallback and preserve the clock priority.

Eleven cases reproduced incorrect acceptance or precision loss on the
parent revision. Python 3.13 source, locked Python 3.11 and installed
Python 3.14 each passed all 105 tests, covering all 34 changed executable
lines. The built wheel matched 615 application modules from the source
distribution. The verified REST section has SHA-256
`463b2f8b0f1243b51b6a1434b59c516ee6f7d37537a6b703fb5b510e33e94241`.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `df1834d3f545b2096384df7cc22c928101c50357add7ce0b8f46152dbbdf1bce` |
| Source distribution SHA-256 | `1a7b84a0447a39b9784531b3b9454536420ab4c90b94a26bcb7366968284bd87` |
| Shared market-data parser blob | `5be0a8b2bee432df43f036b1ebc387db0eddd629` |
| Archive parser blob | `ebbdeacb5ccbe872d6cd62c515fd90fc7d95c03c` |
| Snapshot downloader blob | `e20f13883fe9a83896283845db6bfd56951ccbf6` |
| REST adapter blob | `420558428ba2066937d17e18e13eeca1daa6a1a4` |

## Validate native candle fields before storage

Candle normalization checks the open and close clocks, trade count, prices
and all native volume fields before retaining a row. It preserves valid
zero-volume candles and keeps the last valid row for a duplicate open time.

1. Retain one valid candle and try to replace it with a fractional clock or
   trade count, a nonfinite quote volume, or a negative taker volume.
2. Verify malformed rows are excluded and the valid duplicate remains.
3. Rerun the same input through candle ingestion, the backtest panel and the
   model preparation tests to verify their accepted fixtures retain coverage.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each passed
all 277 tests. All 14 changed executable lines were covered. The built
wheel matched 615 application modules from the source distribution.

On 150,000 synthetic valid candles, normalized records matched field for
field. Median runtime across five calls on this host was 120.14 ms before
the additional checks and 155.30 ms with all checks enabled.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `d7cab9ae25f5145d6adeac269d87e620d2ae78eeff71bab240d62bed969b22e2` |
| Source distribution SHA-256 | `a27de0123655179d34d34de424252e20c67f3fab8b9583e0c3d4180527a25255` |
| Market-data normalization blob | `9089d803815c800c4113a2c5c0997b73c32f9fe4` |
| Candle validation performance receipt | `867b44cf9a905cb3a5548852ccedb3af41d02e7ebbca21a0c33d136bbeb0fcbb` |

## Market-data API documentation

The downloader documents its client, sync configuration, coverage counters
and terminal output. The SQLite store documents candle writes, ordered
queries, coverage, archive attempt metadata and checksum completion.
[Downloader](../../../../src/simple_ai_trading/data_downloader.py) · [SQLite market store](../../../../src/simple_ai_trading/market_store.py)

The executable syntax of both modules matched the parent revision after
excluding nine updated docstrings. Source Python 3.13, locked Python 3.11
and installed Python 3.14 each passed all 96 tests. The built wheel matched
615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `455e9b341626678c5d091e1272d6d89f6b5e154a5ecd16e29b6a84b34d8cdb6f` |
| Source distribution SHA-256 | `f2d1bc0d0ef34846e974a2deed57e0e40cfd1c89d5a50f42bbafb3bc0a73b82e` |
| SQLite market store blob | `1a9d0d64b773b260c62aab0fbb2551c99a3168dc` |
| Downloader blob | `a2b34c7c10271da12ee9a6cdb378f84ae30e0f76` |
| AST comparison receipt | `a520612a2664319345441589fa61623769c6fbd94e0440515c29a2b704480b3e` |

## Decode local candle files consistently

The desktop backtest panel, CLI backtests and model evaluation, and
`train-suite` share a JSON candle decoder. It retains integer clocks and
trade counts and preserves quote and taker-buy volume when present.
The desktop panel and `train-suite` default omitted base volume to zero.
CLI backtest and evaluation files require base volume.

1. Read an existing seven-field candle file and confirm the optional volume
   fields and trade count default to zero.
2. Read a full record whose trade count is `9007199254740993` through the
   panel, CLI loader and training suite. Compare the retained fields.
3. Include fractional clocks and boolean or nonfinite amounts. Verify the
   affected rows are skipped and the retained candle order is preserved.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 296 tests. All 26 changed executable lines were covered. The built
wheel matched 615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `c18b2c33b81a3562f3a6cf6eeac90faa7affbe21580827c0b2e3aeb9493ef04a` |
| Source distribution SHA-256 | `6d9e8481f8eeca661679ca0e7d606507f2008cfeb0897ab298710825ad860589` |
| Market-data decoder blob | `883cf43f11f1a79bf14f52061b8de98667f43c45` |
| Desktop backtest panel blob | `728904c942467bcb6668395560387f3fc8c602d7` |
| CLI reads and training route blob | `d1ceedfb266f52bb1f9299d68a825a12c0507f0f` |

## Export closed candles with native fields

`fetch` exports the full candle record in chronological order. Each page
is normalized using the same closed-candle cutoff. Invalid duplicates
leave earlier valid observations available. Only valid closed candles
count toward the requested limit, and the next request must move its
upper time bound backward.

1. Return a valid candle followed by an invalid duplicate with the same
   open time. Read the export in the backtest panel and compare all native
   fields, including a trade count above the exact JavaScript number range.
2. Return a full page containing an invalid candle and an open interval.
   Verify the next request keeps its row budget and uses the prior page's
   earliest open minus one millisecond.
3. Confirm empty, short and repeated pages end pagination. Verify a
   multi-page export remains ordered and honors the requested limit.

Two regressions reproduced on the parent. Source Python 3.13, locked
Python 3.11 and installed Python 3.14 each passed 108 tests. All 11 changed
executable lines were covered. The built wheel matched 615 application
modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `8c4c191e7ab7aeabaf14a75245ba45bfe6b6a9514165c444b1a5eec850e7bf71` |
| Source distribution SHA-256 | `a6b52a10427cb22def8d3b9272589dcf3144856120149ff9e34a453b981268ac` |
| Fetch workflow blob | `a2ee6acc048450f0b9b568ec75bc226408241a26` |

## Require finite REST candle amounts

The REST kline decoder and local candle reader share finite numeric
conversion. A present native volume field must carry a valid amount.
Omitted fields in legacy seven-field responses still default to zero.
Required ticker prices and commission rates use the same conversion.
[Binance REST kline reference](https://github.com/binance/binance-spot-api-docs/blob/95ee7ad7cb206007aa11ff0326258ae2c2315cd8/rest-api.md#klinecandlestick-data)

1. Replay full and legacy candle responses through `get_klines` and compare
   the decoded price, base and quote volumes, count and taker-buy fields.
2. Replace individual fields with a boolean, a null, a nonfinite value, a
   list or an integer outside the float range. The API error identifies the
   invalid field.
3. Replay boolean ticker price and commission fields. Confirm neither can
   enter the application as a numeric price or rate.

Seven cases reproduced incorrect acceptance or an uncaught overflow on
the parent. Source Python 3.13, locked Python 3.11 and installed Python
3.14 each passed 133 tests, covering all 10 changed executable lines.
The built wheel matched 615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `988157aab8476a6fc9d1c9e31a50801cc47bd570cccd8c95a772d24fd06736b8` |
| Source distribution SHA-256 | `b39e43d047fb8d59c41875c8e5ce04e486b6bc657b7832696b7f403c764c957b` |
| REST adapter blob | `fb3fed5a5d0f9706652fca73f7b2d62a31cdebbc` |
| Shared numeric conversion blob | `159d0ccfe4d219ee8281bf303429b827f0b96e87` |

## Measure the SQLite training selection

The database training loader computes coverage from its candle selection.
The inventory and training paths share fixed-cadence and UTC-month coverage
logic. SQLite WAL snapshots apply to each read transaction. Once the candle
query finishes, training uses the returned rows to calculate coverage.
[Verified SQLite isolation and transaction references](../../2026-12-02/runtime-architecture/research.md#consistent-status-reads-during-a-writer-commit)

1. Select two candles separated by one missing interval.
2. Commit the missing row on a second SQLite connection immediately after
   the candle query returns. The first training load still returns two
   candles and reports one missing interval with 66.7% coverage.
3. Repeat the load. It returns all three rows and emits no gap warning.

The first load lost its warning on the parent revision. On a synthetic
150,000-row series, the two routes returned equal candle and coverage
records. The SQLite statement count fell from two to one and median load
time over five calls on this host fell from 767.95 ms to 623.69 ms.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 188 tests, covering all 31 changed executable lines. The built
wheel matched 615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `f4604c665de300d101e4267e25e78a0552fa93df93a40521486266499b0311bd` |
| Source distribution SHA-256 | `3a85014b2891e5c1c3d100383e55df5083fc6543016983217db7bb2d38d12775` |
| SQLite market store blob | `b9de5ba5aa17144f0cbde3469e7999998159d2cc` |
| Training data workflow blob | `4e1abea4b821c1c40f8e2fed742163e81088271e` |
| CLI route blob | `183f362a452d6b9a666a46d6a529dbf3bab835cd` |
| Training selection benchmark receipt | `e05c6eed3f240fe9513464147b130cee16624e79908b52c8717dbc6a16ea1ae8` |

## Share closed-candle pagination with Model Lab

The CLI exporter and Model Lab's full-history route share backward paging,
the closed-candle cutoff and valid duplicate handling. Model Lab retains
the exchange page-size cap and records coverage from the resulting series.

1. Return two valid recent candles, followed by an older candle and an
   invalid duplicate of a previously retained open.
2. Verify Model Lab requests the third page, keeps the original valid
   candle and reports coverage for all four closed intervals.
3. Rehearse the same collector with bounded CLI export, including empty,
   short, repeated and open-candle pages.

The overlapping Model Lab fixture reported three candles on the parent
revision. Source Python 3.13, locked Python 3.11 and installed Python 3.14
each passed 111 tests. All 32 changed executable lines were covered. The
built wheel matched 615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `96bb9be047b7fec44cd30e58076a2857c43f02ecd7c3474ef63ee2c7bf6340da` |
| Source distribution SHA-256 | `5089b6cb46d2e5476efe5b0dc9216be9e4e1ee6bee3012dccbd03bcfa22b2081` |
| Market-data collector blob | `058c152f4580130a6a5cec3ed3205deab94a4655` |
| Fetch workflow blob | `1c8269f4eb934a6fa0a5562e19414812ea7a35dd` |
| Model Lab blob | `55a2ef0824f78964a3177b8daac92d1673429106` |

## Advance monthly sync to the next UTC open

Incremental `1M` sync starts at the next UTC calendar-month boundary.
Fixed intervals still advance by their configured cadence. The previous
30-day cursor skipped the March open after either length of February and
started a day before the next open after a 31-day month.
[Binance UTC candle and REST clock references](#utc-monthly-candles)

1. Seed a monthly series through February 2023 or February 2024. The next
   request starts at the March 1 UTC open and stores the March candle.
2. Repeat across December into January and January into February.
3. Confirm each run issues one incremental candle request, retains both
   monthly candles and reports zero missing slots.

All four cases reproduced incorrect request bounds on the parent. Source
Python 3.13, locked Python 3.11 and installed Python 3.14 each passed 113
tests, covering all four changed executable lines. The built wheel matched
615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `42f9d6a96428b0a86a072394e431d39bc434a65239b6bd6881c775a2cfb608f8` |
| Source distribution SHA-256 | `5c17c98c932eeb446a25f640140202f10b32d2beb8b2b6215e89b88dc74154f3` |
| Market downloader blob | `7ab38ccfb80eec0999db531835dbec446110f1b6` |

## Bound SQLite backfill pages to their requests

SQLite backfill counts every received row in request diagnostics. Only
candles at or before the requested upper bound can enter storage or count
toward the target. A page entirely outside its bound ends the backfill
with a warning when the database already contains candles.

1. Return a full recent page and then a mixed page with one older
   candle and one changed duplicate outside the request bound.
2. Verify the recent candle stays intact and the remaining row budget
   prompts one more request. Check the final four rows and the raw row count.
3. Return a page entirely newer than its requested bound in full-history
   sync. Confirm the valid first page remains available and the run warns.

Both cases reproduced incorrect retention or completion on the parent.
Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 115 tests. All eight changed executable lines were covered. The built
wheel matched 615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `7853f738823b97c82c130e6170bbe8848e7c591526b111047e657398ce870a1c` |
| Source distribution SHA-256 | `e5ce2b151d837d733126b2c8140ff66980b8ac7e60664717d725a118294e8bf6` |
| Market downloader blob | `4229bb410db0a8aefa840316f0a185760da55276` |

## Match archive checksums at admission

The operator health check, optimization and archive reuse share the same
receipt evidence. A verified receipt carries a 64-digit hexadecimal ZIP
digest that matches its sidecar. Health retains the saved status counts
and reports an inconsistent completed receipt as a checksum mismatch.
[Binance Public Data checksum reference](https://github.com/binance/binance-public-data/blob/d571690eb66760763b0bd6e27e8cd35603c7e244/README.md#checksum)

1. Retain a completed archive with candle rows and agreeing digests in
   different letter cases. Verify strict health admits the receipt.
2. Record a different sidecar digest and retain the prior verified status.
   Verify both health routes reject the receipt and report the mismatch.
3. Use a malformed digest in both fields. Verify the same rejection.
   Retry strict archive ingestion with a valid matching sidecar.

Three cases reproduced incorrect admission on the parent. Source Python
3.13, locked Python 3.11 and installed Python 3.14 each passed 115 tests.
All 13 changed executable lines were covered. The built wheel matched 615
application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `25406efddb785e3a339085aad9a6c6279e852705246ccd30436b0a319b7b8b01` |
| Source distribution SHA-256 | `8eb9b62cc0f633d76610b7ca78140f69e34aa68557d09fb3d65669797080a82b` |
| Archive ingestion blob | `108db7f22b644714c09d48e53429629a40f55ddd` |
| Market history assessment blob | `b1ed4d519eaa2c84c8f8205a81823b83dce1c2a4` |
| SQLite market store blob | `b3c05fe4160111bf171e6c6d18fcdc34d3d8e30f` |

## Reject malformed aggregate trades before gap filling

The aggregate trade reader accepts blank rows, a recognized header and
the UTF-8 byte-order marker. An invalid data row stops ingestion before
the gap filler can represent that interval as a zero-trade second. The
receipt identifies the CSV member and row while retaining the ZIP
checksum result and previously committed valid rows.
[Binance Public Data aggregate trade columns](https://github.com/binance/binance-public-data/blob/d571690eb66760763b0bd6e27e8cd35603c7e244/README.md#aggtrades)

1. Import a checksum-matched ZIP with two valid aggregate trades, an
   invalid quantity and a later valid record. Repeat with and without a header.
2. Verify the receipt records the malformed row, the first two raw
   trades remain and the previously completed candle is retained.
3. Check that the invalid interval produces no carry-forward candle.
   Repeat with a valid archive containing a genuine idle interval and verify
   its zero-trade candle is retained.

On the parent, the invalid row yielded a zero-trade candle and strict
health reported no gaps for the three observed slots. Both import
regressions reproduced the erroneous completion. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 99 tests. All
12 changed executable lines were covered. The built wheel matched 615
application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `af51f1c43a4b23715f6a542253d123d4d3ad0fc8d8b5e466ef57237b66c94632` |
| Source distribution SHA-256 | `c0a52fff9454a6ad63c0c80f82cf228c1d9b82dce3aba538da6c86446a907725` |
| Archive ingestion blob | `556b3a87d59e0458fa409b7719100ada9a504b50` |
| Prior gap-reproduction receipt | `b7b52d1643283d834aced77c9d0dcff9fee7b263e6c1da97d3c4da31c59965b7` |

## Bind archive scope at the SQLite write

The archive start statement checks the retained symbol, market, interval
and known period at the point of mutation. A competing enrollment in
another scope preserves the stored receipt and causes an ingestion error
before the download. An old blank period can still be filled in the
same series.

1. Inspect an archive URL with no receipt. Enroll a completed receipt
   for that URL and another symbol on a second SQLite connection.
2. Verify the stale ingestion attempt records a scope conflict, makes
   no download request, and retains the original receipt and candle data.
3. Repeat with the same symbol and incompatible known periods. Recheck
   the legacy blank-period retry and same-scope checksum reuse.

Both stale-reader cases reproduced incorrect admission on the parent.
Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 106 tests. All nine changed executable lines were covered. The built
wheel matched 615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `0bd7cf992ad85417db5c31f0bd3ef41b4472df45f7bfcdc1706dad4d52f880cf` |
| Source distribution SHA-256 | `ae0ffb448d753bb584529920d9de787ec9128260482229636d86aa87e2e0f4c5` |
| Archive ingestion blob | `468bf7baf91bd30b186cc5362d47baa5d8713fec` |
| SQLite market store blob | `c9a306ac790aa36e31ebd916efd96ce74d71d0b4` |
| Prior concurrent enrollment receipt | `f0ffb4f73924966b16d9f859adfea2af4dff12729bd07ec2f88f64e79c44bc89` |

## Preserve validated evidence on archive replay

Archive receipts record validated candle rows separately from inserts and
updates. An identical verified replay can validate the original rows while
changing zero records. Health uses the validated count when present and
the recorded write count for legacy receipts. A strict retry can fill in
missing evidence from a legacy receipt that recorded zero writes.

1. Import a verified ZIP, then recheck its identical bytes with `--force`.
   Verify zero rows change and strict health continues to qualify the receipt.
2. Repeat with a ZIP containing a candle that fails normalization. Verify
   the completed receipt records zero validated rows and cannot by itself
   qualify existing candle coverage.
3. Open an older database before and after the checksum columns were
   introduced. Verify migration preserves old receipt counts and digests.
   Interrupt initialization and confirm the same store can retry.

On the parent, the identical replay lost strict health qualification.
Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 135 tests, covering all 32 changed executable lines. The built
wheel matched 615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `d01d38808ce90f62cc9560e8beb284526a287439a1b355130e100cb014cd10a7` |
| Source distribution SHA-256 | `2eb562a10224fcb0089a3d643095989f6512662a4ea24d500225c7fc5a004148` |
| Archive ingestion blob | `b691cf0bbd7c1a1d1b3514bc9bd463a3a87ff6a3` |
| Market history assessment blob | `738d928359e1454c5ad3ae40b4b22439ae9cb008` |
| SQLite market store blob | `b5c733c2b84b9642646fd15ec94bee89f33e91bf` |

## Prepare closed candles for recent Model Lab runs

Both public data modes collect closed candles before Model Lab starts
training. In recent mode, `--limit` counts retained candles. In
full-history mode, it chooses the requested page size. Requests respect
the Spot and Futures caps. The CLI and native command descriptions use
the same meanings.

1. Return a full recent page containing one closed and one open candle.
   Verify the next request retrieves an older closed candle and the
   training input and coverage both contain two closed intervals.
2. Request 2,000 candles. Verify the first request caps the page at 1,000
   on Spot and 1,500 on Futures.
3. Replay full-history overlap, then compare the generated native command
   contract with Python's parser. The regenerated header also passed a
   C++20 syntax check.

Three regression cases failed on the parent. Source Python 3.13, locked
Python 3.11 and installed Python 3.14 each passed 128 tests. All four
changed executable lines were covered. A separate generated-contract test
passed on the source tree. The built wheel matched 615 application
modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `6ac815d4a0a05ca564f7863aa4ba577bb2a8978985d25cc1167000167a3d72e8` |
| Source distribution SHA-256 | `138663a65cd31d88ea4d59a21cb91781741b8614a4332443d8f7441fb2aaa565` |
| Model Lab blob | `94350318c12823bfcc1511a1d84989584d337f53` |
| CLI parser blob | `1408ec35162a03c3d4da508364ff52788c0a346b` |
| Generated native contract blob | `e50794e9db31121665cde2202b28e88b5655ec9b` |

## Document the research entry points

The Model Lab and training-suite interfaces document source order,
cash units, candidate limits, artifact ownership and terminal reservations.
The operator guide links the candle export, SQLite coverage and research
input commands.
[Operator examples](../../../../README.md#prepare-market-data-for-research) · [Evaluation procedure](../../../MODEL_AND_SIGNAL_VALIDATION.md#source-selection-and-terminal-reservations)

The checkout parser accepted all three documented research examples.
Eight docstrings changed across the two modules. Their executable syntax
trees matched the parent after excluding docstrings. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 118 tests. The
built wheel matched 615 application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `1ef652cb8ba946316b6443890fe29ee2ab93ef96d4300ec130ed1f2d73745e91` |
| Source distribution SHA-256 | `c4fd37121dedcaba6fdf1e0449d4fdce514d1fb4fb5397777697ff6ae88f7b2a` |
| Model Lab blob | `ef1c2ca12fd02a75b6f8f4ef3fd4faff4bee564d` |
| Training suite blob | `acdf31fe5688415dbfdfd1bc1dda8aee8630ceed` |
| AST comparison receipt | `dc6cc8b8f0120e80e150280fc816455ff4898288e2af35d779b8a1eae047d987` |

## Bind archive batches to the current import attempt

Each import reserves a distinct attempt identity for its URL. The
ownership check and each candle or aggregate-trade batch write share
one SQLite reservation. Completion also checks the attempt identity.
A replaced importer reports the interruption while the newer import
owns subsequent writes and the final receipt.

1. Start a same-scope import on a second SQLite connection during the
   first download. Verify the replacement's candles, raw trades and
   checksum survive the first import's return.
2. Repeat immediately before the first importer publishes completion.
   Verify only the replacement can finish the receipt.
3. Try to complete a managed import without its current identity.
   Verify the original attempt keeps ownership until its owner finishes.

All four same-scope races reproduced incorrect storage or receipt
publication on the parent. Source Python 3.13, locked Python 3.11 and
installed Python 3.14 each passed 117 tests. All 49 changed executable
lines were covered. The built wheel matched 615 application modules
from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `a3e35d49825e42abc8cc4d0a40662691645548e603c6c53ac23cb0805d45f809` |
| Source distribution SHA-256 | `1d1ba4bb4882a5bd47daefc481a9d2c4149e9b409ccd09534c186286942db231` |
| Archive ingestion blob | `6bdaacd8eb1c8843ababba912d7a87e22f7c593f` |
| SQLite market store blob | `6c4cf5d9f2b6827d510dc17a84bdce11954ec4fd` |

## Honor explicit market coverage thresholds

The operator and optimization readers use the same finite coverage
threshold conversion. `data-health` applies a floor of zero when the
operator explicitly requests it. Gap, row count and checksum checks
continue to apply independently.

1. Retain two out of three expected slots and allow one missing slot.
   Request a zero coverage floor and verify the report passes with the
   measured two-thirds ratio and an explicit zero threshold.
2. Provide nonfinite thresholds through the CLI and optimizer input.
   Verify each reader returns a validation error before opening the database.
3. Use a valid strict floor with incomplete coverage. Verify the
   coverage rejection and other applicable reasons remain present.

Seven new cases failed on the parent. Source Python 3.13, locked
Python 3.11 and installed Python 3.14 each passed 78 tests, covering
all 12 changed executable lines. The built wheel matched 615
application modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `f2084364db4e9d1a92900b5409e565e26fd2f4eddbb4731654ccf1a65f46e157` |
| Source distribution SHA-256 | `9cdf84fbde206936b08f7a192f00b4ea102c995c6208d4c0bc72477bbe17922b` |
| Market history assessment blob | `e5d81c0062ca453a230f663052d0daf3496970f9` |
| CLI route blob | `70920f0aeecb14e77521293aa65328676757023c` |
| Optimization route blob | `4ba40abfc12f85d0c7bee34626f003a4d0af56a7` |

## Decode aggregate trade flags explicitly

The archive parser accepts documented boolean flags and preserves legacy
numeric, text and blank-field conventions. An unrecognized buyer-maker
or best-match value fails row validation before either field can affect
retained trades or derived volume.
[Binance Public Data aggregate trade columns](https://github.com/binance/binance-public-data/blob/d571690eb66760763b0bd6e27e8cd35603c7e244/README.md#aggtrades)

1. Replace the buyer-maker value in a middle row with unrecognized text.
   Verify the import records the malformed row and preserves earlier
   valid chunks, with and without a header.
2. Replace the optional best-match flag with unrecognized text, then
   replay accepted values and legacy blank fields.

Three new cases failed on the parent. Source Python 3.13, locked Python
3.11 and installed Python 3.14 each passed 114 tests. All nine changed
executable lines were covered. The built wheel matched 615 application
modules from the source distribution.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `ed2a4d5541b66b602f8941dfb5d3cb0efcb4a902c7c1de40a608427f50b5b8f7` |
| Source distribution SHA-256 | `cf5a529865611cc16ef6db4aa2f4df35feb3fc370d508eccf7b6bebcec4622a6` |
| Archive ingestion blob | `e3fdc8689bce5aa75224e478080e3737ae858dfb` |

## Validate canonical archive paths

A first import of a canonical Binance ZIP checks its market, symbol,
product, interval and calendar period against the request before
enrolling a receipt or downloading bytes. A published monthly kline
uses `1mo` in its archive directory and filename while retaining the
exchange interval `1M` in the store.
[Binance Public Data kline naming](https://github.com/binance/binance-public-data/blob/d571690eb66760763b0bd6e27e8cd35603c7e244/README.md#klines)

1. Use a fresh store and request the same verified ZIP with a different
   symbol, market, interval or product. Confirm no download, receipt or
   candle reaches the store.
2. Verify that a missing date and an impossible calendar date are both
   rejected before download.
3. Use a local bucket listing and matching monthly ZIP to verify the
   `1mo` listing prefix, filename and checksum. Inspect the retained
   `1M` series and archived calendar month.

All seven cases failed on the parent. Source Python 3.13, locked Python
3.11 and installed Python 3.14 each passed 165 tests. All 19 changed
executable lines were covered. Wheel and source distribution matched
615 application modules.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Binance documentation capture SHA-256 | `f8203ebe91881c2903ed9470b983194d8a73618db687c5a3c2b8621fe47a410c` |
| Wheel SHA-256 | `22140a3359a556326d45c056228dd6a69aa694380bea686391c4d7c6a8557044` |
| Source distribution SHA-256 | `c98b1b4ec5fa1df02f82efaac3eb28bc27649833f524c1be192d5175cc0c2c04` |
| Archive ingestion blob | `166a4590c484939013806492401cc3ecec9c3012` |

## Verify current native archive candles

A verified native kline ZIP supplies a row-level origin tied to its URL
and exact SHA-256. The receipt and origin complete in the same SQLite
transaction. The health query counts linked candles in the same snapshot
as coverage and receipts. Candle stores created on the older schema open
with their existing rows intact.
[SQLite isolation](https://sqlite.org/isolation.html)

1. Import a verified ZIP with three candles. Replay its exact bytes and
   verify three linked rows and zero physical candle writes.
2. Replace two candles through the regular writer and a direct SQL update
   that keeps the archive source label. Check the bounded window blocks
   while the one remaining native row qualifies elsewhere.
3. Change the remaining row's series through SQL and verify its origin
   clears. Check `data-health --json` and the optimization report for
   `no_current_native_archive_rows` when their window has no linked rows.
4. Fail a verified archive after one committed batch. Verify the retained
   candle is visible and the incomplete origin contributes zero rows.
5. Reopen the previous schema and verify the original candle. Exercise
   invalid and disagreeing SHA-256 values before allocating an origin.

A separate 100,000-row SQLite prototype measured a 21.07 ms median for
grouping linked rows. It counted zero rows before completion, 100,000
after completion and 99,999 after one legacy update. A two-row window
with the updated row contained one linked candle.

The retained-value regression reproduced a verified health result after
the current candle values had changed. The new cases exercise that
failure and preserve compatibility with the earlier schema and receipts.
Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 370 tests. Diff coverage reported all 45 measured changed lines
covered. Wheel and source distribution matched 615 application modules.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| SQLite isolation capture SHA-256 | `4a997aac662fce62b18af6e3fe0e3fb3159e7166faac2f71c4a07caf70fa22ed` |
| SQLite prototype result SHA-256 | `c2160d2c5b5f02cba7091836989c205c46ff5e421670b8a6d6eda3137bd8f8a1` |
| Wheel SHA-256 | `b31a8cb52e70156e814fba2b2a64a4e781a8c7896e1dd59b0cc64c59ef548d90` |
| Source distribution SHA-256 | `5ecc1e2e0e60cf5c99c3f89a9cc55cdb0b413fdf8c42c84b0e1e4cd5ef45f490` |
| Market store blob | `b8287ef693f7fc92032a859c2ec152bcfd87ae46` |
| Market health assessment blob | `5e3852bbce0d43dd9a5e77d7496ffea8f966bb8f` |
| Archive ingestion blob | `168a4a59910d00fd02325b8a5a654f5a86362aec` |

## Recheck retained canonical receipts

The shared health assessment compares completed canonical receipts with
the same archive path rules used at import. A receipt with matching
digests and conflicting series evidence triggers
`archive_scope_mismatches`. The ZIP verification status remains visible
for diagnosis.

1. Seed older receipts whose canonical paths disagree with their stored
   symbol, market, interval, date or product. Verify strict health blocks
   for each, and a health check with optional verification shows a warning.
2. Verify matching native kline, compatible aggregate trade and custom
   ZIP receipts remain eligible under their respective receipt checks.
3. Use a single bounded window to verify the verdict and raw checksum
   status both describe the retained receipt.

The five conflicting receipts passed strict health on the parent. Source
Python 3.13, locked Python 3.11 and installed Python 3.14 each passed 378
tests with the correction. Diff coverage covered all 14 measured changed
lines. Wheel and source distribution matched 615 application modules.
Six public Binance archive entry points also gained standardized argument,
result and validation descriptions where applicable.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `9c78cacfb07f5a4dd04c731d454eb2a81c2b3e37df3260f34fc1e5633b37a84c` |
| Source distribution SHA-256 | `8c1c21f6bb0947dba8c047fdcd1f08aa2e9a3ec94d38c97644bf76f743a49d08` |
| Archive ingestion blob | `cb0b6dee24868e7e5367e83b03ccf38c7ab2eccb` |
| Market health assessment blob | `ed2cdbe78a0c9b01dc464c83ab581b2e16475675` |

## Validate aggregate trades before storage

The direct SQLite writer and the CSV importer share the amount and flag
readers. The store validates exact IDs, timestamps, trade amounts and
flags before writing a batch. Both routes require an individually
representable positive finite quote notional.
[Binance Public Data aggregate trade columns](https://github.com/binance/binance-public-data/blob/d571690eb66760763b0bd6e27e8cd35603c7e244/README.md#aggtrades)

1. Submit a batch whose second trade has a fractional ID or clock,
   negative ID, infinite price, overflowing notional or ambiguous flag.
   Verify that neither row reaches the store.
2. Read text false flags with an exact ID beyond the binary float integer
   precision limit. Replay the row and verify zero physical changes and
   the original taker totals.
3. Give the CSV parser finite operands with an overflowing product.
   Verify it rejects the row before raw storage or candle derivation.

All nine new cases failed on the parent. Source Python 3.13, locked
Python 3.11 and installed Python 3.14 each passed 272 tests. Diff coverage
covered all 29 measured changed lines. Wheel and source distribution
matched 615 application modules. The aggregate writer and three read
methods now document arguments, window order and returned data.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Synthetic reproduction SHA-256 | `d5037f545b497b91084bb283332930e56c4816868b3cc046207bb04558f08938` |
| Wheel SHA-256 | `6fbff546d02e6f099528c54d8c86072943f2cab7b58e9b247eef0c856461de00` |
| Source distribution SHA-256 | `ff4f622f7f4b41fb4fe3b85add74261ee034042e0d7380af188cd68a93793825` |
| Market data primitives blob | `5af3779421db2e58426dd3cded803e4c1a712b83` |
| Market store blob | `25629f3ebee0da7f0a79fcb305244d1fd59195bd` |
| Archive ingestion blob | `850661204b6a016f115c92899b54fb8417750df2` |

## Validate snapshot clocks at storage

The raw, normalized and rate-limit snapshot writers now validate the
exact storage clock. The normalized book writer shares finite numeric
validation for prices and quantities. It retains the existing checks
for crossed books and representable depth.

1. Provide boolean and fractional capture clocks to the raw, normalized
   and rate-limit writers. Verify each raises a validation error before
   creating a row.
2. Provide the same malformed clock as the normalized book's ingestion
   time and verify the row stays absent.
3. Use a boolean bid price or size, then omit the ask size. Verify each
   normalized write fails. Exercise existing valid numeric strings,
   replay counts and extreme finite depth controls.

Four new cases failed on the parent. Source Python 3.13, locked Python
3.11 and installed Python 3.14 each passed 183 tests. Diff coverage
covered all nine measured changed lines. Wheel and source distribution
matched 615 application modules. Eight snapshot and sync methods now
document their input, result and persistence behavior.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Synthetic reproduction SHA-256 | `06362984f787f257ccce777d8275f03eca8710a21cb1f09fbbe65a61cb83f007` |
| Wheel SHA-256 | `2b8e56b5ca2dee8a4fa46373732d65eedfbf5ee83192689cbdc8c49149b55b18` |
| Source distribution SHA-256 | `b2e485a0b3a85fb5de8b0b40f906d8d9b68fa2a20696bfd153351fd0f7ada792` |
| Market store blob | `76c6b6ee01d1b01af99358ccd21b05b28ea4333f` |

## Reject malformed native kline records before completion

The native kline stream applies the same field validation as market-data
normalization. A recognized first header and the UTF-8 byte-order marker
are accepted. A malformed data row records its ZIP member and CSV line
and stops the import. The failed receipt retains the matching ZIP
checksum and the count of earlier committed rows.
[Binance Public Data kline columns](https://github.com/binance/binance-public-data/blob/d571690eb66760763b0bd6e27e8cd35603c7e244/README.md#klines)

1. Insert a fractional trade count, a nonfinite high price or negative
   volume after a valid candle in checksum-matched ZIP fixtures.
2. Verify the initial valid chunk remains, the following valid row stays
   absent, and the failed receipt contributes zero strict archive evidence.
3. Replay an otherwise valid ZIP with a byte-order marker and two valid
   versions of one open time. Verify the last version survives, replay
   writes zero changed rows, and three current candle links qualify.

All three malformed cases completed on the parent. The current native
stream validates each row once and shares sorted deduplication with the
ordinary candle cleaner. Five synthetic 15,000-row imports per version
preserved the same output counts. The median wall times were 204 ms on
the parent and 190 ms with the current stream, with overlapping samples.

The final scope passed 168 tests on Python 3.13 source, locked Python
3.11 and the installed Python 3.14 wheel. Each run had zero failures,
errors or skips. All 21 measured application lines had coverage and all
617 wheel application modules matched the staged source.

| Verified source or artifact | Digest |
| --- | --- |
| Archive ingestion Git blob | `81c2a5802821c23706f5c082640178303dcc1ff5` |
| Candle normalization Git blob | `c26b2b400ea7ee65fa95fff3c5cf1394bae71a26` |
| Binance Public Data retained source SHA-256 | `f8203ebe91881c2903ed9470b983194d8a73618db687c5a3c2b8621fe47a410c` |
| Synthetic timing SHA-256 | `13ab27b0988be60d278ebde61c88d3e87eb494235f4649372c4e16168e96b851` |
| Source JUnit SHA-256 | `30d1477cd5fe682e20e0207368f2238e3d0dce894bff5c1570a6a60d66ccde99` |
| Wheel SHA-256 | `d2fcaf2d357f8acf7523f2150927a43520a705131ab4020e6fb4bc6a0759703f` |
| Sdist SHA-256 | `e33ef808a6986889bebdd077119e70b210bc78f63fbef2de8064fe1a7e15c4be` |

## Validate and commit candle batches atomically

The SQLite candle writer validates its incoming rows before issuing
SQL. The batch and any native archive links commit in the same
transaction. The shared validator checks ordered candle clocks,
coherent finite prices, nonnegative volumes and exact trade counts.
An explicit ingestion timestamp uses the same integer storage bounds
as archived clocks.
[Python SQLite transaction control](https://docs.python.org/3.14/library/sqlite3.html#how-to-use-the-connection-context-manager)

1. Place an invalid candle after a valid candle. Repeat with a
   fractional open, a reversed close, a boolean trade count and
   negative quote volume. Verify rejection before either row is stored.
2. Supply a fractional ingestion time and verify it is rejected
   before the candle is stored.
3. Have SQLite reject the second insert after accepting the first.
   Verify that the transaction is closed after the error. Write a new
   valid candle through the same connection and check that only the
   new candle is retained.

The parent accepted the malformed fields and kept the failed insert's
prefix pending on the connection. Five 15,000-row archive imports per
version preserved the same stored counts. Median wall times were
209 ms on the parent and 201 ms with batch validation, with overlapping
samples.

The final scope passed 268 tests each on Python 3.13 source, locked
Python 3.11 and the installed Python 3.14 wheel. Each run had zero
failures, errors or skips. All 11 measured application lines had
coverage. All 617 wheel modules matched the staged source.

| Verified source or artifact | Digest |
| --- | --- |
| SQLite market store Git blob | `22ecf51dee16a9271202ab55523f3c80eb1f4ce0` |
| Python SQLite retained source SHA-256 | `bac434979547112da3fe9ff2f9346382a309a5c72970b7d85484016b693bb165` |
| Synthetic timing SHA-256 | `8a10938d093cd56563bc2ec24872130611e858330daede5024f6b3e0c195fb80` |
| Source JUnit SHA-256 | `1e8c4486b8e5c0340dbad8973cb5e27e8969c5b4c69fb5df892b7ce0a36bf013` |
| Wheel SHA-256 | `433bff4154e777abfcc6376725847b256db2cad7a83af4d3431fa453bbdaa33f` |
| Sdist SHA-256 | `e51f4558c60373f1997379bb786d0221ae38de1d90672031b79079e186f5f354` |

## Require observed candles for market health

A healthy window needs at least one retained candle. Independent row,
coverage and gap thresholds still apply. A failed archive is superseded
only when the retained window qualifies.

1. Retain one candle outside the selected window. Request a window that
   expects one candle with zero minimum rows, zero minimum coverage
   and one permitted gap. Verify the optimization and CLI reports
   block with zero rows, one expected slot and one gap.
2. Repeat with a failed archive in the selected UTC period. Confirm
   that the report retains the archive failure as a reason to block.
3. Keep the existing positive controls for a sparse populated selection
   and a failed archive superseded by qualifying retained candles.

The parent reported an empty window as healthy in both test cases.
The final scope passed 134 tests each on Python 3.13 source, locked
Python 3.11 and the installed Python 3.14 wheel. Each run had zero
failures, errors or skips. Both measured application lines had
coverage. All 617 wheel modules matched the staged source.

| Verified source or artifact | Digest |
| --- | --- |
| Market history assessment Git blob | `ca7181e18af2ce55caf57caf840d1191c1f7162a` |
| Baseline failed JUnit SHA-256 | `bac4a7a40773e84dfb791a169f0c936a19e9d8514a6afb52811d3f875a7e898a` |
| Source JUnit SHA-256 | `468f0fe69d49ccfeca6736df9ae18ec21fc319d3cd21ba17305fab75cd343c75` |
| Wheel SHA-256 | `df8440f438ff29ef88729a6b812330463faf6202ad037b1da0293a35e04c7552` |
| Sdist SHA-256 | `f8ecf4738198bd2a9653df74263626efb6fdf8d87a41ea3ff0f1d8d7a1a8b36d` |

## Classify retained archive errors after admission

The market-history assessment records an archive failure as a superseded
warning only after the current snapshot passes every admission gate.
The decision uses the final reasons for the snapshot, including the
minimum retained span.

1. Store a complete verified archive with current native candle evidence
   and a separate failed archive receipt in the same scope.
2. Run optimization health with thresholds satisfied by the retained
   rows. Confirm the archive error remains visible as a warning.
3. Require a longer span from the same rows. Confirm that both the span
   and archive error appear in the blocking reasons.

The parent classified the failed receipt as superseded in the third case.
Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 40 focused cases with zero failures, errors or skips. Both changed
executable lines had coverage. The wheel matched all 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Market-history policy Git blob | `26841057385619009b624c2382eda4c0c11bbe85` |
| Baseline JUnit SHA-256 | `6dcdf7d8f9acd397a536ae11b654441929775e48773f22b8dc084d357326a7a3` |
| Source JUnit SHA-256 | `5e41fac9560ca42912994f61b9685cd02a7ff63de12ea2e5c0e0eddf20d1b0dd` |
| Wheel SHA-256 | `3d93a90aff7134aca8318ea1bd8642d9b6b62f5936ea9887b9bc99d6b38c5d79` |
| Sdist SHA-256 | `7fbdecea60cab790c7ce388a040fb6d293115c690e991cdfd808cbd150423605` |

## Qualify best bid and ask before selection

Automatic universe ranking and optimization selection share the same
public listing, turnover and book-ticker loader. A positive bid and an
ask at or above that bid define the midpoint spread. Crossed or invalid
prices fail the strict spread gate.

The pinned Binance Spot reference documents the endpoint and identifies
`bidPrice` and `askPrice` as the best prices in its response. The separate
USD-M documentation request redirected outside its predeclared URL and
was excluded from this source claim.
[Binance Spot order book ticker](https://github.com/binance/binance-spot-api-docs/blob/95ee7ad7cb206007aa11ff0326258ae2c2315cd8/rest-api.md#symbol-order-book-ticker)

1. Supply a liquid symbol with its best ask below the best bid.
   Verify rejection through the direct liquidity check, automatic
   universe ranking and both strict and named optimization selection.
2. Use equal positive prices and verify the zero spread. Use boolean
   prices and verify rejection through the same amount parser used for
   retained market data.
3. Verify other qualifying symbols retain their ranks and quote units.

The baseline accepted crossed and boolean quotes as zero spread. The
final source Python 3.13, locked Python 3.11 and installed Python 3.14
scopes each passed 29 cases with zero failures, errors or skips.
All 18 changed executable lines had coverage. The wheel matched all
617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Market universe Git blob | `e11887a492d553dbef80642b5fd75ef3e0dd17c8` |
| Optimization evidence Git blob | `8c24a5371adbbd8b3937cb87f1558c5794c39477` |
| Pinned Spot subsection receipt SHA-256 | `a1b7e6ff7d9fd9ae6964aa5946bef8813960003f33e595c7d47d12d5b632948a` |
| Excluded USD-M source output SHA-256 | `350c2ee4755601097b2068a1954892add12c399e53ba5890ebf984ae46ef5710` |
| Baseline crossed quote JUnit SHA-256 | `2c5e484e19beeac34260d43dc29a2874ca50688cf53438d91b278dfb3e6161f7` |
| Baseline boolean quote JUnit SHA-256 | `f8d5918573c399400506ea2aef375cc093c100c864bdbad10ad6e6e0e000b16d` |
| Source JUnit SHA-256 | `8687f0b517df01978f79ff282fe50b8f2d28a09532e1c87a42d8ede1be666a3c` |
| Wheel SHA-256 | `df33d528245603db4b409bc72d54906705123c31100680c7395e844e36817d17` |
| Sdist SHA-256 | `fef911b70b827a3c9817d82de371b6338e5e9a125ee7400ea5ec80417dad78d3` |

## Advance candle pages with valid open clocks

The JSON exporter, Model Lab and SQLite backfill use exact nonnegative
open times within the signed 64-bit storage range. A valid open can move
the cursor even when its candle has invalid quantities or is still
forming. The Binance Spot kline endpoint identifies each candle by its
open time and accepts an inclusive upper timestamp.
[Binance Spot kline reference](https://github.com/binance/binance-spot-api-docs/blob/95ee7ad7cb206007aa11ff0326258ae2c2315cd8/rest-api.md#klinecandlestick-data)

1. Replay a full Spot response with a negative open, a closed candle
   beginning at 120,000 ms and a still-forming candle. Verify the export
   asks for older candles through 119,999 ms and returns three valid rows.
2. Repeat through SQLite backfill. Verify both closed candles persist
   and the received-row counter still counts the malformed row.
3. Return only malformed clocks to SQLite. Verify the report names the
   unusable page and reads zero candles from the database.
4. Check zero, the largest signed 64-bit open, a fractional value, a
   boolean, an overflow value and a non-candle record.

The parent export stopped after one valid row. Its SQLite backfill
stopped after the first page and gave no usable-clock diagnostic for
an entirely malformed page. Source Python 3.13, locked Python 3.11
and installed Python 3.14 each passed 107 cases with zero failures,
errors or skips. All 18 changed executable lines had coverage.
The wheel matched 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Market-data Git blob | `fe6b757e4ccba2230ff7fbe5a17aed27da2cf7dd` |
| SQLite downloader Git blob | `ecba02d1d6b85721e90ce045c1f7cd2580c659dc` |
| Baseline exporter JUnit SHA-256 | `1570a2925330ca84c2a2e7ad9712dea1c6a6cc0a7c9db37d583049efb879756e` |
| Baseline backfill JUnit SHA-256 | `99518efcef4d8ac4be2fdf6388c542606ef098dfaa431ebddcf955ec8bc2ac55` |
| Source JUnit SHA-256 | `074a5e25165d60a0643171bf57e61e1f3dc7657e311838f727240e85618156c7` |
| Wheel SHA-256 | `4be581519d4456b2b9d16c53f591ee6bd784171896a5f66b870defbc7eb727c7` |
| Source distribution SHA-256 | `40dcf1c2b65d60e730ba421bc333fb31d5482f97feca1765c5257a11bc941268` |

## Publish the background data-sync PID or reap the child

Background data sync publishes the child PID through an atomic local file
write. If the launch or write fails, the CLI returns two with a diagnostic.
When the PID cannot be published, the launcher stops and waits for the
child it just created. A termination timeout triggers a bounded forced
exit. If exit cannot be confirmed, the diagnostic includes the child PID.
[Python process API](https://docs.python.org/3.13/library/subprocess.html#popen-objects)

1. Launch a synthetic child with its output directed to the selected log
   file. Verify the PID receipt contains the new process ID and a newline.
2. Reject a launch before a child exists. Verify any prior PID receipt
   stays readable and the launch error reaches the terminal.
3. Make the receipt destination unwritable after a synthetic child starts.
   Verify the CLI reaps the child, including the forced exit after a
   timeout. Verify a cleanup failure includes the PID and error.
4. Request training data in automatic mode with an absent local file.
   Verify the database supplies the selected series. Provide a malformed
   local file and verify its parse error remains visible.

The baseline raised an unhandled error in all four launch and publication
failure cases. An inert real POSIX subprocess exited and was reaped when
PID publication failed. Source Python 3.13, locked Python 3.11 and
installed Python 3.14 each passed 105 cases with zero failures,
errors or skips. All 28 changed executable lines had coverage.
The wheel matched 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Data workflows Git blob | `79eac48883e65541c49f319ed3a1775610c2d973` |
| CLI Git blob | `1733c38963de97496f270f97ce81522360f8aaee` |
| Baseline JUnit SHA-256 | `79454d2832e50952c5431b4626de796c5b1e7e2e11e97dcdf3255ea14a129745` |
| Source JUnit SHA-256 | `6fa6ec66e445313943c57aaabedf091ad2f0bce3cb9638bdf67ab5ef5887068e` |
| Wheel SHA-256 | `985f03a73a351e71b5e6d77ce1b7242fdb1d3729716be0d8c7fecc22f2d515f0` |
| Source distribution SHA-256 | `95feb010ba0ff089cad267a5b61ab92247c0753b658130c96da80235bfc7bcbf` |

## Preserve prior candles and separate background output paths

An incremental sync starts at the next UTC candle open. Returned
candles earlier than the requested start leave previously retained
history intact. The received-row count includes the full response.
Background sync requires separate destinations for its PID and log.

1. Insert three closed candles. During incremental refresh, return a
   revised older candle and a new candle at the requested start. Verify
   only the new record is written and the old evidence remains.
2. Return an incremental page containing only unusable or earlier
   opens. Verify the stored candles remain readable and the report
   names the requested start bound.
3. Give the background launcher equivalent paths for its PID and log
   using a parent-directory segment. Verify the original log remains
   readable and the launcher reports the conflict before creating a child.

The parent rewrote the retained candle and accepted a shared output
destination. Source Python 3.13, locked Python 3.11 and installed Python
3.14 each passed 86 cases with zero failures, errors or skips. All
9 changed executable lines had coverage. The wheel matched
617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Data downloader Git blob | `67b52b54c20d39e0b7170c81c4ed5f7418ec257d` |
| Data workflows Git blob | `76188d41f9d574a4813c90be4947de501541977b` |
| Baseline incremental JUnit SHA-256 | `4347c5a424f1b5c77ef092ef9c2d6a05b98de55ec58a67940787de113a6e6d22` |
| Baseline output alias JUnit SHA-256 | `852b3b95c072d6d8198828066a5de47813bd5c3f55fc912fd86ed50c6f488bd5` |
| Source JUnit SHA-256 | `0b15d1380ee5a7f964e391df6807cfceb1de75ca427178f9d23850f0ebe412c6` |
| Wheel SHA-256 | `6a7084b297acf86bbbc63e93d4cf91eb9939374f7400ce8934fdcee7e9867153` |
| Source distribution SHA-256 | `f042489f209a92190f0c13a5cf3836f5639276b53c6beb1832b0ada6f0fef2e3` |

## Estimate backtest candles at the native cadence

Binance Spot supports `1s` candles. The backtest panel uses one ordered
millisecond registry for product intervals and counts complete periods in
the elapsed span. A monthly planning estimate uses 30 days. The coverage
report uses actual UTC month boundaries.
[Binance Spot kline intervals](https://github.com/binance/binance-spot-api-docs/blob/95ee7ad7cb206007aa11ff0326258ae2c2315cd8/rest-api.md#klinecandlestick-data)

1. Estimate a 3.999-second Spot `1s` window through the shared helper and
   a 5.750-second window through the backtest panel. Verify the results
   are three and five complete periods, respectively.
2. Verify an open bound or a reversed window returns zero. Verify the
   USD-M request rejects `1s` and the exported native interval lists
   retain their established order.

The parent returned zero for both bounded one-second examples. Source
Python 3.13, locked Python 3.11 and installed Python 3.14 each passed
148 cases with zero failures, errors or skips. All eight changed
executable lines had coverage. The wheel matched 617 source modules and
the generated native command contract matched the current parser.

| Verification artifact | Digest |
| --- | --- |
| Interval registry Git blob | `4a3264a03893edc8646a73bfbc6fbd235fad6948` |
| Backtest panel Git blob | `aea9525f272fd91abcaf4924b15a08d2722e0012` |
| Baseline JUnit SHA-256 | `739c36bf1d00d7dc9e887b73d29ff35074bfafc08b214bc8ab6f6a06c5fb6576` |
| Source JUnit SHA-256 | `a20b49c1d088d8a931afed1648a4f022d79abf457dbe1f4b3bd9c47b426d89b6` |
| Wheel SHA-256 | `16c1d95b08cd7ce292572be4d868497d677cc24a4201727993d9bd37b0fcd50e` |
| Source distribution SHA-256 | `9cc61b0bee8879809a5994a811638f73d93d2d87dee82ab4bcdabadcc9fe2599` |

## Qualify backtest windows and publish each report

The panel uses the shared UTC evidence clock for inclusive candle-close
bounds. A date-only upper bound includes the final millisecond of that
day. An explicit timezone offset selects the same instant as its UTC
equivalent. Each run publishes a JSON report with its own filename through
the same-directory file writer. The catalog reads both filename forms.
[Exact UTC clock reference](../../2026-12-02/runtime-architecture/research.md#exact-utc-evidence-clocks) · [File publication reference](../../2026-12-02/runtime-architecture/research.md#same-directory-file-publication)

1. Select the same calendar day at both bounds and provide a candle at
   its final millisecond plus a candle in the next day. Verify the panel
   includes the first and records its exact close clock.
2. Repeat a fractional UTC bound with an equivalent explicit offset.
   Reverse two bounds and verify the data loader stays idle and the
   report directory is absent.
3. Run two reports with identical tags, market, interval and finish clocks.
   Verify the catalog lists both files and the first report bytes remain
   intact. Fail publication and verify the writer removes its temporary
   file. Invoke the CLI with a missing candle file and verify exit status
   two and an actionable path diagnostic.

The parent failed all seven window, filename and local file operation
cases. Source Python 3.13, locked Python 3.11 and installed Python 3.14
each passed 71 cases with zero failures, errors or skips. All 18 changed
executable lines had coverage. The rebuilt wheel matched 617 source
modules. Both date options expose their bounds in the generated native
command metadata.

| Verification artifact | Digest |
| --- | --- |
| Backtest panel Git blob | `f88dbb0e70637b13fe1d0716d00e5b8571929432` |
| CLI handler Git blob | `189e5126172bf99103aaf5aa04d4556cb41eabab` |
| CLI parser Git blob | `36228d310ac4cae040683dbbb3b2093b53896b6d` |
| Native command header Git blob | `1752d76ff56efa5287435ebbeeae922fa0b54e55` |
| Baseline JUnit SHA-256 | `b73615e49e884441e4881aa048acf69dac7c1d094b8af060c8c2f2c94e6dcec2` |
| Source JUnit SHA-256 | `6b646cb651191a38b22d6c1179d924263bcd0a47e0630224a916a2bc8c8f99e3` |
| Wheel SHA-256 | `b60f71c38a98300e3d0602c433e8a6c470c0b2e2c5d3a51488c5849ece404205` |
| Source distribution SHA-256 | `3db7f3770fba8d775c0546a8cd7b8b0c672754c6b6419ff487dd65b39b5a3aaa` |

## Read execution profiles at the observation time

The selected book supplies execution stress assumptions for the backtest.
Both the capture and ingestion clocks must be at or before the observation
time. The reader opens the existing database in read-only mode. An older
database with no book table reports unavailable book evidence. A book table
with an unreadable schema reports a database error.
[Python SQLite URI modes](https://docs.python.org/3.14/library/sqlite3.html#how-to-work-with-sqlite-uris)

1. Supply one available book, one newer book ingested after the cutoff
   and one future capture. Verify the oldest eligible book supplies both
   the reported depth and the age. Query before all three are available
   and verify the evidence reports no qualifying snapshot.
2. Read a legacy database with a valid archived book and an omitted candle
   table. Verify the file's bytes are identical after the read. Repeat
   with an absent or unreadable book table and verify both diagnostics.
3. Repeat with an older eligible book and confirm its staleness warning.
   Qualify candle-time execution separately with the applicable replay data.

The parent selected the future book and modified the legacy database.
Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 154 cases with zero failures, errors or skips. All 14 changed
executable lines had coverage. The wheel matched 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Execution profile Git blob | `6975498f16086a13702e42c3c40d506c72290a84` |
| Market storage Git blob | `b3c85e0de51e58ccbbf31e92e501f7a2810613c4` |
| Baseline JUnit SHA-256 | `006be7bb5e61fa60a229f0ce6e5cb991cb8059714146a820dc0b3ea2b180f92e` |
| Source JUnit SHA-256 | `66a8d0e8236b0fd4ee4088a3b5464e303eab0ae54b0c2f0b1242b0c286121d0c` |
| Wheel SHA-256 | `ae8e30d8bba00440795d78d1ba82256cce5f39e6f0c1a6b993b5de4f47717690` |
| Source distribution SHA-256 | `87ef4a870f65b7d36713f73f684d3197045cdbe1900ec00b76f00cc6fc674854` |

## Read training and Model Lab inputs without migrating storage

The training loader and Model Lab open existing candle databases read-only.
Training reports missing history and requests a download if the command
allows it. Declining a download leaves an absent database and its parent
directory absent. Legacy candle columns continue to supply the available
native values. A missing optional field uses the existing zero default.
[Python SQLite URI modes](https://docs.python.org/3.14/library/sqlite3.html#how-to-work-with-sqlite-uris)

1. Request an absent training series and decline download. Verify the prompt
   reports zero available rows and the filesystem stays empty.
2. Select a legacy database with candles and missing optional native fields.
   Repeat with a database that has no candle table. Verify the selected rows
   or missing-series status and the original file bytes.
3. Give training and Model Lab an unreadable database. Verify the CLI
   reports a bounded failure and Model Lab keeps the source error with the
   symbol outcome. Repeat the Model Lab reader against an absent path
   and a valid second-level series.
4. Accept a synthetic download and verify the resulting database is read
   through the existing training path.

The parent changed valid files, created missing storage and raised an
unhandled SQLite error in these cases. Source Python 3.13, locked Python
3.11 and installed Python 3.14 each passed 50 cases with zero failures,
errors or skips. All 25 changed executable lines had coverage. The wheel
matched 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Market storage Git blob | `c8bbea77426a51c5ee2302a3f0ff82e8910659a9` |
| Data workflows Git blob | `e92f98eb04201a7298c27271576590e5799acd01` |
| Model Lab Git blob | `b192d695a37814dae2a7cda27a4e2263354341fb` |
| CLI Git blob | `690f38f3984c14ab82d68339e82ebc62ab907e25` |
| Baseline JUnit SHA-256 | `9f2ec01c5f5d086a60d5caf7a3a96809bb1eaf2aed968b3e4c1328d2f0a6a6a3` |
| Source JUnit SHA-256 | `b2a9a678bf3a2d344f220209bb66f35df8789018d3fcf1e46a0f05050b29764c` |
| Wheel SHA-256 | `be4bbd211c292bab16646c1323000fd3429b1f69bc2ccc0f5d837f29f827ba7a` |
| Source distribution SHA-256 | `78e63ba80dc37649691a81ba5ed18800d93322a47aacfad274ad6cbfe08d4557` |

## Require finite values in backtest reports

The backtest panel qualifies starting cash against the finite numeric
range before reading market data. It serializes generated reports as
strict JSON before publishing the file. The CLI reports a data error
when a computed amount cannot be represented.
[Python JSON encoding](https://docs.python.org/3.14/library/json.html#json.dump)

1. Supply NaN, either infinity, and an integer outside the supported
   float range as starting cash. Verify the input reader stays idle.
2. Provide finite starting cash and simulate a result containing an
   infinite realized amount. Verify serialization rejects the report
   and leaves the output directory absent.
3. Run a qualified backtest and read its completed report using the
   ordinary report catalog.

The parent read inputs for all four invalid balances and published the
nonfinite result. Source Python 3.13, locked Python 3.11 and installed
Python 3.14 each passed 72 cases with zero failures, errors or skips.
All six changed executable lines had coverage. The wheel matched 617
source modules.

| Verification artifact | Digest |
| --- | --- |
| Backtest panel Git blob | `aae76c2b45ac54a1eeb74a74a3d5f6c95cc087d8` |
| Baseline JUnit SHA-256 | `70899c94c1dbe2d625d60fbe038a6b9ad9f44ae676cbadd82f6fcd66dfeba29a` |
| Source JUnit SHA-256 | `e7dc09ba5865314ec4df7f455a7c52f1f964c4bd66c68eefc7e7f8d741090a82` |
| Wheel SHA-256 | `d133e8dffdbaf22c56e320e4cc5921d3e661bc88cb52f5092174b96d32b5f3b6` |
| Source distribution SHA-256 | `68ed5067105fcfd5ff06325541d25443a0b597a9d918604ba103568684f7c7c4` |

## Read exact SQLite candle clocks and trade counts

SQLite's ordinary `INTEGER` column affinity can retain a real number.
Candle readers qualify the returned timestamps and trade counts as exact
nonnegative integers. The health reader verifies each selected candle-open
clock before calculating cadence. The count and earliest/latest API
qualifies its reported boundaries.
[SQLite storage classes and affinity](https://www.sqlite.org/datatype3.html#type_affinity)

1. Write a fractional value or a negative integer into each retained
   clock or trade-count field using a synthetic legacy SQLite writer.
   Confirm the candle reader rejects the value. Confirm the open-clock
   metadata readers also reject invalid bounds.
2. Place the fractional open inside otherwise exact window bounds.
   Verify `data-health` reports a database read error and exits two.
3. Read a valid legacy text trade count of `9007199254740993` and check
   the value without floating-point rounding. Compare the database bytes
   before and after the read.

The parent returned rounded clocks and trade counts and reported full
coverage for the fractional open. Source Python 3.13, locked Python 3.11
and installed Python 3.14 each passed 135 cases with zero failures, errors
or skips. All 14 measured changed application lines had coverage and the
wheel matched 617 source modules.

A synthetic series of 50,000 rows returned identical decoded candles
and coverage. Across five reads per version, median process CPU time
was approximately 264 to 296 ms for candle reading and 25 to 27 ms for
coverage scanning. The normal integer path and direct cursor return
bounded the validation cost on this run.

| Verification artifact | Digest |
| --- | --- |
| Market storage Git blob | `d85d56f62d4489635cb2a66c28cf4e7ecc1141e3` |
| SQLite primary source capture SHA-256 | `8b816579431de449c7eb2cfc9cc9a12e130fbb23a5d3b586efb4c983f13b91ab` |
| Baseline JUnit SHA-256 | `a71fedc5cb4c3cd3b104dd7fe2e917639c41a3d595634913e0c8a68b1aa58cd0` |
| Source JUnit SHA-256 | `29e3fd521ae74b573ad0cd09b16f920e21ace92fe8d25a982c2ec80d1805ca4a` |
| Identical decoded rows SHA-256 | `5bb8911ded6adeb6372448fc699c3c8ce40782bd039957944c06c1344c292552` |
| Candidate timing receipt SHA-256 | `c716b8a65db11ea808bce2561fdaa2b182e49a06089cdedb72c002df252ae824` |
| Wheel SHA-256 | `21d07145799f8291536859a97a772c1e443a11c18888097214adf4ea7b8e63d8` |
| Source distribution SHA-256 | `05d8c960f99d6bf883e9326761d10baf997716ff6b7ed6f8a37882d4856eaa6e` |

## Release public market-data sessions after each command

Foreground data sync owns the selected market's session and any separate
USD-M metrics session. Both are reused across iterations and closed on exit. Candle export
validates the interval and uses the product row cap before opening a
session. It releases that session before writing the JSON file.
[Requests session reuse and teardown](https://requests.readthedocs.io/en/stable/user/advanced/#session-objects)

1. Run two sync iterations and verify both use the same owned sessions.
   Stop the command during sync and verify both sessions close.
2. Fail the second client's construction and verify the first closes.
   Repeat with a SQLite failure after both clients are open and check
   the command exits two with the underlying diagnostic.
3. Ask the export command for an unsupported interval. Verify the
   transport factory stays idle. Fail output publication after a valid
   fetch and confirm the session has already closed and the command
   returns two.

In a ten-iteration rehearsal with real Requests sessions, both cached
pools were released at command exit. The parent retained both pools.
The rehearsal opened no network connections. Source Python 3.13, locked
Python 3.11 and installed Python 3.14 each passed 41 cases with zero
failures, errors or skips. All 44 changed application lines had coverage
and the wheel matched 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Data workflows Git blob | `8086263372f72bfa727f58cec37257ad0de623d4` |
| Baseline JUnit SHA-256 | `6ef257e9b00df45ada3be4b5cfd7c9ccf7986992c1f13dfec6351e86206b2fa9` |
| Source JUnit SHA-256 | `11a2473e9cf6bcf23c557b2173ccb6f486070faab258d5ae1843a6ec041a817f` |
| Candidate Requests pool receipt SHA-256 | `378e72f532785d5d9fea893fc3d7aa95395ce5d797a8daac8b83fcb824560bdf` |
| Wheel SHA-256 | `cf9b7fd49000b4bd103325751e89010486897f3532c313ff5942d9e3733eafe3` |
| Source distribution SHA-256 | `9120a72452abb4a7934018fff5bcb7c3ac17414ea15622180affc7ea1c57c386` |

## Qualify retained book clocks and execution amounts

A retained execution profile requires exact capture and ingestion clocks,
finite nonnegative spread and finite positive depth. A selected row
with invalid evidence produces a diagnostic and supplies no execution
profile. The local database remains read-only.

1. Supply a retained book with a negative or overflowing spread,
   zero or overflowing depth, or a fractional capture or ingestion clock.
   Confirm the invalid field prevents use of the execution profile.
2. Use a valid book and verify the reported price stress inputs and
   millisecond age. Repeat with the existing book older than the
   staleness threshold.
3. Retain the protected SQLite source bytes through each observation.

The parent produced a profile in all six invalid cases. Source Python
3.13, locked Python 3.11 and installed Python 3.14 each passed 172 cases
with zero failures, errors or skips. All seven measured changed
executable lines had coverage. The wheel matched 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Execution profile Git blob | `2f73edc2263d2004d1b3752819bf882381858e84` |
| Market storage Git blob | `eb28958c02147bb4479672ace0e0896839c2de63` |
| Baseline JUnit SHA-256 | `08d8f8eb241805ec22ca945b99e971bde564c5a2f42e096840807b3be72ba9e3` |
| Source JUnit SHA-256 | `92d1ebc0bb081e45413470af2eb54aed81c1e799354963917bf78b05e45ae673` |
| Wheel SHA-256 | `6e4856920b48f31be6eb5d1fe5d91bfd6f53ef85000f99a0fd36a14457c68dd3` |
| Source distribution SHA-256 | `b3ff2295c7010c916181df25383de4cbf0440e54612095d645e7bf7c822674a1` |

## Keep market health results for unaffected symbols

Market health discovers retained symbol names before decoding candle clocks.
An invalid retained value blocks its own series and leaves other series in
the report. The blocked series includes the field diagnostic and unavailable
row and coverage metrics. The aggregate command exits two. File-wide
SQLite errors keep the database-level diagnostic.

1. Retain one Spot series with an exact candle clock and one with a
   fractional clock. Run market health with automatic discovery and
   again with both symbols selected explicitly.
2. Verify JSON and terminal reports retain the healthy result and name
   the blocked series. Check that the database bytes stay identical.
3. Keep the existing missing-file, legacy database, WAL and archive
   coverage checks in the installed command suite.

The parent discarded both symbol results for either selection route.
Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 60 cases with zero failures, errors or skips. All 16 changed
executable lines had coverage. The wheel matched 617 source modules.

| Verification artifact | Digest |
| --- | --- |
| Market health CLI Git blob | `9455b201a3d74d08adb347ee1768046f1542a40e` |
| Market storage Git blob | `deb20740c9d82b604c1d0a4030495ecbef44802a` |
| Baseline JUnit SHA-256 | `096ba0b36b37284e7be051f5a9ffadcf9389c09437c406b72ecf5564e40d0610` |
| Source JUnit SHA-256 | `95e79f1278a80a6e9fdd378f90769e6b6c37ee32de798a7cf830963d4d489d7f` |
| Wheel SHA-256 | `5dbd595604847d3c9721abdf257e28590eddcacd79af25043a00d3cd21979cf2` |
| Source distribution SHA-256 | `9726949f8e87574e66a88a9c77d6851e9cf23c44130cf502b49e0d5cef47877a` |

## Identify the neutral backtest fallback in the CLI

The backtest command identifies a requested model that falls back to the
neutral baseline. The report retains the requested model path and records
`model_loaded` as false. The root guide includes a complete CPU backtest
command, supported date units and report discovery.
[Backtest quick start](../../../../README.md#run-a-bounded-backtest)

1. Select a missing model file and repeat with a JSON model missing the
   required feature metadata. Verify the command reports the path and
   neutral fallback, then prints the completed report filename.
2. Read the report for the same model path and the false load flag.
   Run the README command on matching synthetic candles and verify its
   bounded report opens in the catalog.
3. Check both package archives against the README bytes, description
   media type, embedded identity and declared launcher metadata.

The parent used the neutral model in both cases without the CLI warning.
Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 78 cases with zero failures, errors or skips. Both changed
executable lines had coverage. The wheel matched 617 source modules and
both archives matched the revised README. The README command saved a
local report from 40 synthetic candles.

| Verification artifact | Digest |
| --- | --- |
| README Git blob | `595a8969aa81080347630ac134e02a437bb33e04` |
| CLI Git blob | `1c085e8b6084a7ec609ecbddeb427314929f54fe` |
| Baseline JUnit SHA-256 | `4420a928dbc2f527936ffd71f59a3b022e2afc43580b9617c198ee20f718cd3a` |
| Source JUnit SHA-256 | `1c84fc935224a09ab506aef1a654854ea6d92cd9459ace17b1ffa499fdd09dd9` |
| Wheel SHA-256 | `ce031bc63388a03e6bd58c87ea95412cba95029fbe84205d1effdd3f8027ace9` |
| Source distribution SHA-256 | `6d08ecd05c72b964215d72b16add73cdb6f0d1790cb9e72017ecb26a57f5876a` |

## Validate the model artifact header

The loader checks that decoded JSON is an object and that its feature
dimension is an exact positive integer. An invalid artifact reaches the
backtest command's existing model-error path, which identifies the neutral
fallback. Expected feature version, signature and dimension are still checked.
CPython documents how the decoder maps top-level objects, arrays and scalars
to different Python types. [Python JSON decoder](https://docs.python.org/3.14/library/json.html#json.JSONDecoder) · [Retained source receipt](../../2026-12-02/runtime-architecture/research.md#independent-local-control-and-malformed-state)

1. Load a JSON array, null, string and numeric scalar. Confirm each yields
   the model-specific object diagnostic. Pass an array through the registered
   backtest command and inspect its stderr and persisted false model flag.
2. Load an otherwise usable model with a missing, null, fractional, boolean,
   zero, negative, nonfinite or container feature dimension. Confirm the
   diagnostic identifies the dimension. Repeat with an integer, integer
   string and integral float, then verify the exact dimension of the model.
3. Use the same tests with the original code, source, the locked CPU
   environment and the installed candidate. Recheck feature mismatches,
   backtest behavior and the model readiness callers.

The parent failed 14 of the 19 focused cases. All 335 cases passed on source
Python 3.13. Locked Python 3.11 and installed Python 3.14 each passed 334,
with one existing Torch test skipped because the optional package was absent.
The 11 changed executable lines had coverage, and 617 Python modules agreed
across the package archives.

| Verification artifact | Digest |
| --- | --- |
| Model module Git blob | `671e6e731ac92dce560b562fa50f0621e6c7f969` |
| Baseline JUnit SHA-256 | `0476b38d5de8333b14589aa1c4068c6c24a191ae85ed841633174abc37201497` |
| Source JUnit SHA-256 | `8341576c33417937c927d7e57577e8b72f811f2b816545155694154541d7d31f` |
| Locked Python JUnit SHA-256 | `77c821d63e6cce17ef072a05220ba77c772ce411c188a832c02ef5aa9eaf6848` |
| Installed Python JUnit SHA-256 | `628d543b2b9221f17cf793f7a610e2fd9f78d669a3a0ce670f2dbd85e69adec7` |
| Wheel SHA-256 | `fc1a32d1c74c2a3832aa0790e17d5c6067010bb0a7289c61d47aafd01787d35f` |
| Source distribution SHA-256 | `fb7f654161658e52b5d520d5fe0c61623ebf27d085f27bed2c508aea42b84b84` |

## Validate the saved linear model parameters

The loader requires finite weights, bias, feature means and standard
deviations in standalone models and ensemble members. A member must have
three coefficient arrays of the declared dimension. Finite legacy integer
and decimal strings remain readable. The Python JSON decoder can return
nonfinite float values for malformed numerical input, so valid artifact
shape alone cannot qualify the parameters.
[Python JSON number handling](https://docs.python.org/3.14/library/json.html#infinite-and-nan-number-values) · [Retained source receipt](../../2026-12-02/runtime-architecture/research.md#independent-local-control-and-malformed-state)

1. Load a synthetic standalone and ensemble model containing a NaN weight.
   The previous scorer returned `1.0` for both. Verify each now reports the
   invalid parameter before producing a score.
2. Repeat with missing bias, infinite and unrepresentable numbers, a
   boolean weight, an object entry and a string in place of each member
   vector. Verify the diagnostics identify the affected model field.
3. Load equivalent finite values encoded as numeric strings. Use a legacy
   zero normalization scale and verify the standalone and ensemble
   probabilities agree with the original finite calculation.

The parent failed 19 of 21 focused cases. All 356 cases passed on source
Python 3.13. Locked Python 3.11 and installed Python 3.14 each passed 355,
with one existing Torch test skipped because its optional package was absent.
The 19 changed executable lines had coverage, and 617 Python modules agreed
across the package archives.

| Verification artifact | Digest |
| --- | --- |
| Model module Git blob | `c7184fc99c94cc7e727cbdf0f20773fc03d4ebf4` |
| Baseline JUnit SHA-256 | `132af58bd03f3ffbf4d45cb93f5d1959aa296be16a1d733f0fea66c3143aaee6` |
| Source JUnit SHA-256 | `65e021ba01f4981c8652a3373aaebd900522695e798b4e1a7021845cb608b706` |
| Locked Python JUnit SHA-256 | `8017d46b562f808c9709df22b0b427a4b3fe41f5a7e8fda46e1e6144b56fc487` |
| Installed Python JUnit SHA-256 | `4720f269fc0934804efb3b3a59e4a5b25fa54df179803ccab851d0c23c901dfa` |
| Wheel SHA-256 | `a4dcd1abcd9e58abf23914eb791f6024b2f543042a7543cb6c76df862b8a4c34` |
| Source distribution SHA-256 | `2e6051368d92a5a77b4e0235ac7dc1855635639b8a9a49da74b0713517786a6f` |

## Bind backtest rows to saved model features

The standard panel checks a saved signature against the selected strategy.
An advanced objective run rebuilds the supported configuration in the
model's signature, including the candidate's label horizon. The candle
panel requires an artifact whose features can be generated from candles.
Legacy artifacts without a signature use the panel defaults and the
existing dimension check. [Saved model feature contract](../../../MODEL_AND_SIGNAL_VALIDATION.md#saved-model-feature-contract)

1. Select two saved standard models with equal feature dimensions. Change
   the short window in one model's signature. Confirm the matching model
   produces rows and the mismatched model produces a feature diagnostic
   before a report is written. Repeat through the registered CLI.
2. Save an advanced candidate with a label horizon of 19. Select the
   `default` objective alias and compare the panel row count with the
   candidate's training configuration. Check that the selected horizon
   changes the count relative to the conservative defaults.
3. Use an unrecognized advanced signature and a model that requires
   aggregate trade data. Confirm both produce the relevant diagnostic and
   leave the report directory absent.

The parent failed four of five focused panel cases and the registered
CLI case. Source Python 3.13, locked Python 3.11 and installed Python
3.14 each passed 166 cases with zero failures, errors or skips. All 23
changed executable lines had coverage. The packages contained matching
copies of all 617 application modules.

| Verification artifact | Digest |
| --- | --- |
| Panel module Git blob | `2dc0ed891df50ef226751a06e9ca45d923fc3789` |
| Panel baseline JUnit SHA-256 | `7dc904b2332cc11ddf32b4405a664e5bac7616fa7e34d43ec9b4e354c8662fd4` |
| CLI baseline JUnit SHA-256 | `891a98530a2a559fe9f5f62567bdcaa8571277b23c1e9f442a3f0a5a8ed6b0a4` |
| Source JUnit SHA-256 | `21fc7cb1da8245c04fd87654a44ca0799a4fd8428d6cb33985bbe33623dc9432` |
| Locked Python JUnit SHA-256 | `fea19353c5ae5f5fdf01331c7e81c25e1a4789dfd33ad4f8302416aca64bb8d9` |
| Installed Python JUnit SHA-256 | `ca6acccc4a2fce9757ca309ead02e100417ffe6122c63745ce076115c743594b` |
| Wheel SHA-256 | `7606290384714e338c40298804d3f2326a7be5e747ab6718ec1d170492b0be90` |
| Source distribution SHA-256 | `0b44de008bc125fb4707cdd5c00cf9e291eaba3580f5cf4480fe4421df46f8e2` |

## Reject nonfinite computed CPU scores

Finite model coefficients can overflow when the CPU scorer applies the
weighted features. The score check runs before saturation and probability
conversion in standalone and ensemble models.

1. Load a model with finite weights and use input values of two in both
   features. Exercise positive overflow and cancellation of opposite
   infinities. Repeat with the same coefficients in an ensemble member.
2. Select a saved model with finite feature statistics that produces an
   overflowing score on ordinary synthetic candles. Verify the panel
   reports the score failure before saving any output.
3. Use a valid 13-feature vector with an ordinary model and a three-member
   ensemble. Compare the parent and candidate probabilities. Both gave
   `0.4925005624493796` in the local CPU rehearsal. Across five samples,
   standalone median timings were 3.79 and 3.47 microseconds per score.
   Ensemble medians were 8.82 and 8.60 microseconds.

The parent failed all five regression cases. Source Python 3.13 passed all
152 selected cases. Locked Python 3.11 and installed Python 3.14 each
passed 151, with the existing Torch test skipped because its optional
package was absent. All six changed executable lines had coverage, and 617
Python modules agreed across the package archives.

| Verification artifact | Digest |
| --- | --- |
| Model module Git blob | `79d326f1ce1a1631953acd364d84bff0e1ec05fd` |
| Scoring baseline JUnit SHA-256 | `3a89a9b425db3807bc870a0c0f1fd66ecebaaa4bf82799da4ce815f0181f086a` |
| Panel baseline JUnit SHA-256 | `d931ccb0bcffb21a89f87c2644ba0f67a749fcb93438cf6eeea0969adcbabf25` |
| Source JUnit SHA-256 | `a27edd25d98d57be2265f40d11715d8b44f872cbb228653788e04d5297ae2579` |
| Locked Python JUnit SHA-256 | `7f9210cb3c93216551411974ed56123fbac4c984b71cd2f8d79e6793d8d8cfb0` |
| Installed Python JUnit SHA-256 | `947494bd1f0380b35e96ecb201ca0090e8cae120dba328684d7c30d0b85ca0d2` |
| Score rehearsal SHA-256 | `352f57a7f145d99a9c9bee0b096d8de13b2b86f8ca506b042c57c77e9ee1364f` |
| Wheel SHA-256 | `68bb9bd3e85fc61b9dfe767341ac1940e467bae77018b9e0defada3fc8c63c24` |
| Source distribution SHA-256 | `b9708e39df1889c43fdfe065162ec3670dc3468f3df2488e0f9df565cc453703` |

## Require finite hybrid weights and blends

The loader checks the saved base and expert mixture weights as finite
numeric values. CPU prediction validates the accumulated weight and blend
before producing the probability. Legacy defaults and finite numeric
strings remain readable. A negative stored weight continues to inactivate
that expert.

1. Replace the base or expert weight with a nonfinite number, boolean,
   unparseable string or an integer outside the float range. Verify the
   loader reports the corresponding field.
2. Load two finite weights large enough to overflow when added. Exercise
   both an overflowing denominator alone and a blend with overflow in the
   weighted sum. Confirm each yields a scoring diagnostic.
3. Use a valid mixture with one known expert and a neutral base. Verify the
   predicted probability from finite string weights and the legacy default
   values, including an inactive expert.

The parent failed 14 of 18 focused cases. Source Python 3.13 passed all
170 selected cases. Locked Python 3.11 and installed Python 3.14 each
passed 169, with the existing Torch test skipped because its optional
package was absent. All six changed executable lines had coverage, and 617
Python modules agreed across the package archives.

| Verification artifact | Digest |
| --- | --- |
| Model module Git blob | `0c1b531c7c2a5631de8d000a05b6420f13697943` |
| Baseline JUnit SHA-256 | `259812cf4cc706af651c3929a7456147cb1b4d7a8bb52852017e74ea894b5d10` |
| Source JUnit SHA-256 | `eef5d53cb6d72d29e18bc6a59e03fe8e13400e3dbf7c6f11beb7aefbce9efb51` |
| Locked Python JUnit SHA-256 | `97f15a76e8195032b22bc832b8a093c70c8f0b7912d746fd018842545aa3af6f` |
| Installed Python JUnit SHA-256 | `09eec807be0b37119611e84e9d30e4373da1253d9f292cbf72d6d62f85c40208` |
| Wheel SHA-256 | `9ef6ccc697adc51044ad9e10582986b6193008c1821c5732beb693b54c3659ab` |
| Source distribution SHA-256 | `e122ac8319f1d69b29f3087348015ff01cbb4e9a2773cacb850a75b5bda6257f` |

## Keep configured settings when saved numbers are invalid

The override contract requires whole values for position and trade limits,
cooldown minutes and hold or exit-grace bars. Rates must fit the
simulator's finite numeric range. Both checks apply when capturing
settings from an evaluated strategy.

1. Supply `0.9` for each of the six count and duration fields. Verify it
   leaves the existing limit in effect and cannot enter saved overrides.
2. Select a model with a fractional daily limit for a panel configured
   to allow four trades per day. The parent truncated the limit to zero,
   which disables the cap. The candidate passed the configured value of
   four to the simulator while applying the other supported overrides.
3. Use an integer outside the float range for risk per trade, the
   drawdown limit and taker fees. The parent replaced 0.1% risk per
   trade with its 0.3% default. Verify each invalid value preserves
   the corresponding base strategy setting.
4. Use explicit zero, an integer and an integral float. Verify the
   intended daily limit, integer fee and fractional risk rate reach
   the strategy.

The parent failed ten of thirteen focused cases. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 72 cases
with zero failures, errors or skips. All 18 changed executable lines
had coverage. The wheel matched all 617 source distribution application
modules.

| Verification artifact | Digest |
| --- | --- |
| Strategy override module Git blob | `756d761ea9c5629f554431125b9a7b3b107da96a` |
| Baseline JUnit SHA-256 | `9a3f1561a23e7eccdd6915a7c62bd60696b735dceb631d872b5acb6a35192b84` |
| Source JUnit SHA-256 | `1146a8f256d0ffe35695a2d432774db3a9ca2162f32fe9d9c7929b8bd3d3e67e` |
| Locked Python JUnit SHA-256 | `af4189360dfda81386ea12e1c23a87be5b227fffa27c60feafbd85863560d5ff` |
| Installed Python JUnit SHA-256 | `487821e136e4752c11bbcbf2ee0ff6cfa5174260e29e97ac0e9cbf26a3e76b79` |
| Wheel SHA-256 | `9039994d8adc9209cc8dfc15b15e6f5012ea2cabff4d169a1ab8bbac2d65c9e6` |
| Source distribution SHA-256 | `eb4b44662201679ebef5c320da567c0e9f45765c288c206718c6dfbbe868c1a3` |

## Exclude inconsistent local candles from coverage

The local JSON reader checks price bounds, clock order and volume signs
after decoding numeric fields. The same consistency checks apply to
candles admitted from exchange pages. The panel counts only the retained
candles and reports the gap created by an invalid interior row.

1. Read a mixed candle file through both CLI and panel loaders. Include
   fractional clocks, reversed clocks, a close beyond its high and
   negative primary or native volume. Verify the usable record retains
   its original native fields, including its exact trade count.
2. Put one candle with a negative quote volume in a 120-bar series.
   The parent counted all 120. Verify the panel counts 119 candles,
   one gap and failed integrity.
3. Decode 25,000 valid records and compare each field before and after the
   change. The fields matched. Median decode times across five local runs
   were 83.9 and 91.0 milliseconds. Direct validation medians were 20.0
   and 22.1 milliseconds.

Both focused cases failed on the parent. Source Python 3.13, locked
Python 3.11 and installed Python 3.14 each passed 148 cases with zero
failures, errors or skips. All six changed executable lines had coverage.
The package archives agreed on 617 application modules.

| Verification artifact | Digest |
| --- | --- |
| Market data module Git blob | `dd323acded970a362f919ec60889ce8f08cfdc5a` |
| Baseline JUnit SHA-256 | `4ad0d39c75f5090150cae19eadf6f45188af576ab16218f4970b24919d9f32a8` |
| Source JUnit SHA-256 | `9164b145c64ea56614ea69f4a21d0be30456101c8a034dae4684167b5469a512` |
| Locked Python JUnit SHA-256 | `536a7296e3eb40ad71d9dde3605620258ed4d5ab37cc8c0cccf16f6aaa4a23ac` |
| Installed Python JUnit SHA-256 | `9127d11964597a0a7eec57d0d7f93dd90d7549b84ab03afb011066e9538b050c` |
| Parse rehearsal SHA-256 | `7be41bff324a219fd9089073f9c2639eb5d4400f06247414e7dc06a57369c66f` |
| Wheel SHA-256 | `145f95a2b84082dfb98fb5a57af5484a19192c8b1ecfa01505f002c8faf769ab` |
| Source distribution SHA-256 | `43e197c53e94e8e1ae5ff9f6dd09cd391756dfb28f19cc2fda5f9e6dd9e0c139` |

## Qualify tuning windows before the leverage lookup

The tuning command applies inclusive bounds to candle opens with the
shared UTC parser. It validates local data, bounds, compute settings and
row count before an optional futures leverage lookup. The generated
Windows command contract describes the same date formats and clock.

1. Select the same candle open using an offset datetime and an integer
   epoch millisecond boundary. Confirm its later close stays in the
   selected dataset. Verify the last day of year 9999 parses as a
   date-only upper bound.
2. Provide an invalid file, invalid window, invalid compute name and too
   few rows. Confirm each exit occurs before the mocked leverage lookup.
   The parent performed the lookup in all four cases.
3. Tune a valid synthetic series with a mocked venue cap. Confirm the
   cap reaches the candidate strategy. Repeat with a failed lookup and
   confirm the requested leverage remains subject to the local cap.

The parent failed all five focused regression cases. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 17 selected cases
with zero failures, errors or skips. All 21 changed executable lines had
coverage. The package archives agreed on 617 application modules. The
regenerated Windows header passed a C++17 syntax check.

| Verification artifact | Digest |
| --- | --- |
| CLI module Git blob | `926e3ed601ed6b2d4e6e467473784bfffd3434e6` |
| CLI parser Git blob | `6a289673c40b39f4ff389612150fe61bb1903ce9` |
| Native command header Git blob | `1992ebc4c79c8c0804856c00e69b19dd399f12b3` |
| Baseline JUnit SHA-256 | `f7b2fc98a5607c4c519783fb268c90e474800c3c3bca3ec3d8a1c07956446ffe` |
| Source JUnit SHA-256 | `7e164d705ae0d5e4b66b6b4d5974e8271b800777ab2b855484bd85e74475d552` |
| Locked Python JUnit SHA-256 | `d5c7fddd25fedcf3635449a3dfbb3640cdc83bb2d362245440376d1cf26835fa` |
| Installed Python JUnit SHA-256 | `4de2b73dc06b31ba9f9b75338d3914f09a9b0c6e996012df3391b2e2bfc6d13c` |
| Wheel SHA-256 | `299e8d16193a7fce21a7ade638eacd5411d28605a7d1e42fcf645f9838767855` |
| Source distribution SHA-256 | `2947523e551671de41d555314168d9379ec1a89eb53ee938b1c35e9f5b43453d` |

## Reuse the fitted model across the tuning grid

The tuning command fits one model on the common chronological training
split. The grid changes execution settings for each evaluation replay.
An empty grid exits before fitting.

1. Tune a two-step grid across risk, leverage, threshold, take profit and
   stop loss. Verify one fit and 32 replays with the same model.
2. Tune an empty grid and verify zero fits and zero replays.
3. Replay the parent and candidate on the same 200 synthetic candles.
   The digests of all candidate configurations, complete backtest
   results, selected settings and command output matched in five
   CPU samples. Median command time fell from 0.557 to 0.058 seconds
   as the fit count fell from 32 to one.

The parent failed the one-fit case. Source Python 3.13, locked Python
3.11 and installed Python 3.14 each passed 19 selected cases with zero
failures, errors or skips. All four changed executable lines had coverage.
The package archives agreed on 617 application modules.

| Verification artifact | Digest |
| --- | --- |
| CLI module Git blob | `8e99efef934df05a0503e2a909af69352d539c13` |
| Baseline JUnit SHA-256 | `03f401e23bcce4e46470979cce90b6a338c3098396575a30ca10f2bfa699faef` |
| Source JUnit SHA-256 | `417f276a177ae86eea58cf935441d8450229162c44f098f701340cc756713493` |
| Locked Python JUnit SHA-256 | `0dc9c0263c5490bd55721f45c80ffb7c06c9c5e02ac4947f9db035719622d7c0` |
| Installed Python JUnit SHA-256 | `11d4b3ac4eaa76d179d17167c9af7872a959b25bb7ca3792783ff598aa19d598` |
| CPU rehearsal SHA-256 | `060047bd87f668fe5160312cb9484e7a1be3dffbb0c8acb5f1b7f791b1259fe7` |
| Exact replay result SHA-256 | `c20a81553cbdf698546c1365d9a50dd9c8b8310c8a44074be892513f1bee4e57` |
| Wheel SHA-256 | `9c0f6ae58e13599403c511b15fb6b17d6f5c7f3c340e3a7faa5f257befb812b8` |
| Source distribution SHA-256 | `da78422e8e297f702fa3c63ce0515e75b41e6c669409e71f2f94dea989b9b665` |

## Reuse prepared inputs across tuning replays

The tuning command scores its evaluation rows once and reuses the regime
and threshold-neutral liquidity data across the execution grid. Each
candidate still runs its own backtest with its selected execution settings.

1. Count scored rows in a two-step grid and verify every candidate
   receives the same probabilities, regime scores and liquidity
   adjustments. Verify the replay carries the selected scoring backend.
2. Compare the parent and candidate on the same 200 synthetic candles.
   Both performed one fit and 32 replays with identical result digests.
   Probability evaluations fell from 1,536 to 48. Median CPU command
   time was 0.061 seconds for the parent and 0.050 seconds for the
   candidate across five samples.

The parent failed the shared-scoring case. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 19 cases
with zero failures, errors or skips. All three changed executable
lines had coverage. The package archives agreed on 617 Python modules.

| Verification artifact | Digest |
| --- | --- |
| CLI module Git blob | `18507e0a37650681a139aa030045d44e9eb50923` |
| Baseline JUnit SHA-256 | `0361cd2bc72d9da23165647893b8efd0b168ac415c2e13edcfd30a5e1ab03aeb` |
| Source JUnit SHA-256 | `010a43cc3eee8e675f92dc0367d9a3947d080d372fe265020369f7acaa09007d` |
| Locked Python JUnit SHA-256 | `e606fc7b482ffd2f0f86cbc8d7844c55d49ec3482d136ad5bba650aed7b6979e` |
| Installed Python JUnit SHA-256 | `8fb5835e2cd7bf9529fcb3e3e9f2e01c1b585fb8b6e74feb95509a5c13a8a69c` |
| CPU rehearsal SHA-256 | `6a71ed5341761f26262a33e9dbdabd501eefe48ae6db411377d1c90b3f5f417e` |
| Exact replay result SHA-256 | `c20a81553cbdf698546c1365d9a50dd9c8b8310c8a44074be892513f1bee4e57` |
| Wheel SHA-256 | `1aac0522793a6974beacd5684b0657e68d306a6948d5147a9ea1d9cde1e5c882` |
| Source distribution SHA-256 | `52a4d6e1d57364e498a52bfb58e4fd762b6640a12ea49fc203c8b95a61b834ea` |

## Validate and enumerate the tuning grid

The tuning command generates the five ordered parameter axes once and
iterates their Cartesian product. Candidate configuration replaces just the
five tuned fields. Grid values must be finite before any optional futures
leverage lookup or model fit.

1. Supply NaN risk, infinite leverage and finite take-profit bounds
   whose subtraction overflows. Verify each request identifies the
   affected parameter and exits before any lookup, fit or replay.
2. Run an ordered two-step grid and verify its candidate order, tie
   handling and selected settings. Five CPU samples per version with
   200 synthetic candles produced identical digests for all 32 replay
   configurations and results, selected settings and command output.

The parent failed all three malformed-grid cases. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 22 selected cases
with zero failures, errors or skips. All 27 changed executable lines had
coverage. The package archives agreed on 617 Python modules.

| Verification artifact | Digest |
| --- | --- |
| CLI module Git blob | `c25ec0357c48a756726f625ad2e29c68bd96d92d` |
| Baseline JUnit SHA-256 | `f1895f7c1c15fcd961d651895f0f275daf997cf2e8cbac27e5a79e335a4b3957` |
| Source JUnit SHA-256 | `64fa2674cebcec70782cbb94dac5d97c52198db92e45b92c0d8c4593cfc2c8ae` |
| Locked Python JUnit SHA-256 | `97b705f59e63139ee2070665426e1261dd80f1e8cff2047dbdde39fd508acd42` |
| Installed Python JUnit SHA-256 | `dc324c3fb80e88bdcd7dcb6fe5f3a31edae5751cd5c447ed2691821ddfebe68c` |
| CPU rehearsal SHA-256 | `c4f8991727a5ab85f473142b6f1ef6fb2254aefe1ff5f7519460cf1f37032e35` |
| Exact replay result SHA-256 | `c20a81553cbdf698546c1365d9a50dd9c8b8310c8a44074be892513f1bee4e57` |
| Wheel SHA-256 | `61d1fe091c59a7155999c41765c4967ea18d4d99d7af49e7487e8fd442d89de7` |
| Source distribution SHA-256 | `cdef6663377ff16b3edd89b6f92a4fb4a5df6e24d41173c1467d2bcfa14d68a5` |

## Qualify JSON candle fields before retaining the record

Training and backtests share one UTF-8 candle reader. A repeated field
in the candle object makes that row ambiguous. The reader skips the row
and retains usable neighbors. It also checks nonnegative clocks and trade
counts at the same consistency boundary as price bounds and volume signs.
The panel keeps its zero-volume default for older files without a primary
volume field. The standard CLI reader still requires primary volume.

The December 3 CPython 3.14 documentation states that the default
decoder uses the final occurrence of a repeated name. The ordered
object-pairs hook makes both occurrences available to the candle reader.
[Duplicate JSON names](https://docs.python.org/3.14/library/json.html#repeated-names-within-an-object)
[Retained source receipt](../../2026-12-02/runtime-architecture/research.md#independent-local-control-and-malformed-state)

1. Read a valid candle, a candle with a repeated open clock, close price
   or trade count, and a second valid candle. Verify both loaders retain
   only the first and last records. A duplicate inside unused metadata
   leaves the surrounding candle usable.
2. Repeat with a negative open clock, negative close clock and negative
   trade count. Verify both loaders skip the invalid record.
3. Put a repeated close field or a negative trade count at an interior
   position in a 120-bar series. Verify the backtest reports 119 usable
   candles, one gap and failed integrity.
4. Read 25,000 valid records per run. All decoded fields matched across
   five runs per version. Median elapsed time was 523 ms for the parent
   and 558 ms for the candidate in the local rehearsal.

The parent failed eight of nine focused cases. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 160 selected
cases with zero failures, errors or skips. All 14 changed executable
lines had coverage. The package archives agreed on 617 Python modules.

| Verification artifact | Digest |
| --- | --- |
| Market data module Git blob | `7dae41055156ec69d2754e61d5b4f34bab823329` |
| CLI module Git blob | `22cf7335ec56ad8f7232850b09cffb81ddf093f5` |
| Backtest panel module Git blob | `59cdb37a6e872590efb8bfe7c77a97a138ab637e` |
| Baseline JUnit SHA-256 | `809a4e31df334564245826403c62463b9c68f5a09423004c00cfc77a8d772b3d` |
| Source JUnit SHA-256 | `5153c95b8af22d85b81c0f34f7927308368a3ac4cfea2194058936f545a98017` |
| Locked Python JUnit SHA-256 | `709e8e98de07758cb937264f269c6aff544e10fb51a243cb92c35aa3ecc3c629` |
| Installed Python JUnit SHA-256 | `be5eae2fd6983b4a7a82a1097087b3d6983646d195f1f0fc0940594dae007b82` |
| CPU rehearsal SHA-256 | `58352e92a56a1129e57cba599ddd5af1e56cbd631ac5c97188a854bd2fc21e7b` |
| Exact valid output SHA-256 | `90541bac86408a53573ed804228d776d46c5addab32de95ea4636a32f64c1ae0` |
| Wheel SHA-256 | `fde62692d80486519282ec9e014f4d92fd6c81951c30697f2944637f7e5d193c` |
| Source distribution SHA-256 | `ed2642c70609a62b3451002163ce91cafd0496985a456b76515ed1adca0bdd80` |

## Report the closed candle population used for replay

The CLI backtest, its equity chart and the panel qualify the closed
candle population before calculating features and evidence. A repeated
open time retains the last valid closed record. The panel selects its
inclusive close window after normalizing the series. A candle closing at
the run's start is eligible. Binance's retained UTC stream reference
distinguishes candle start, close and finalization.
[Binance source receipt](#utc-monthly-candles)

1. Replay a 120-bar series in the panel. Compare its metrics, input row
   counts and coverage with a reversed copy containing an older duplicate
   and a bar that closes one interval after the request starts. The
   candidate produced identical simulation and coverage results.
2. Run the CLI backtest and chart with 220 usable bars, a repeated open
   and a still-forming bar. The JSON reader alone still reported
   222 available candles and the future close. Verify the JSON report and chart summary stop at the
   last closed bar, report 220 candles and show a continuous window.

The JSON-reader candidate failed all three focused cases before the
coverage change. Source Python 3.13, locked Python 3.11 and installed
Python 3.14 each passed 162 selected
cases with zero failures, errors or skips. All seven changed executable
lines had coverage. The package archives agreed on 617 Python modules.

| Verification artifact | Digest |
| --- | --- |
| CLI module Git blob | `507f954a5f660e1b44c208c8ab661b4decd7fdf6` |
| Backtest panel module Git blob | `ccf730bc097613b8a2fd8e2a9472938f1d825fdd` |
| Baseline JUnit SHA-256 | `048872e21526c09db21561599312b3f74e79a278a321b9c4eb403456030f686b` |
| Source JUnit SHA-256 | `a0acd5b4e038432c0f1ebc50950c8039605709745deacbd48da66f1214adb219` |
| Locked Python JUnit SHA-256 | `1e1ff4435a3f2efc2597227267336cf2b169366e3847551399b503a086c96c1d` |
| Installed Python JUnit SHA-256 | `0c879b6b791628e27b823320c54106cae40f59de8d57c00d9b3092eaa0415b59` |
| Wheel SHA-256 | `1d4aabb79554d916dc74703ccb4cc92e3a202e9facc0061ab0813c4eb6ad6b32` |
| Source distribution SHA-256 | `1fea139018bb5a59be563e03ac5c306b6aa78cbf52bd962658d440ffcf715122` |

## Reuse candle admission during feature preparation

The standard CLI feature builder delegates candle cleaning to the feature
cache. The cache uses the common market-data validation and no longer
rechecks the same price and volume bounds on retained candles. The model
feature functions describe their inputs, return values and error conditions.
The compatibility helper produces the full standard feature list.

1. Append malformed copies of a valid candle. Include invalid price
   bounds, a nonfinite price, negative volume and a reversed clock.
   Confirm feature rows equal those from the clean series.
2. Compare CPU preparation on 12,002 records, including a valid correction
   and a malformed duplicate. All 11,958 labeled rows matched in five
   samples per version. The preceding replay candidate performed two
   normalization passes and inspected 24,002 candles. The final candidate
   performed one pass and inspected 12,002. Median CPU time was 269 ms
   before the change and 225 ms after.

The combined candle-reader, replay-coverage and feature-preparation
candidate passed 189 focused cases on source Python 3.13, locked
Python 3.11 and installed Python 3.14. All runs had zero failures,
errors and skips. All 21 changed executable lines in the combined
candidate had coverage. The archives agreed on 617 Python modules.

| Verification artifact | Digest |
| --- | --- |
| Final CLI module Git blob | `59d2de4499731fe2a02ded5587b54305eb68e78a` |
| Feature module Git blob | `4b12a6e3cbdfa69687e22425e0c8f9425f71859d` |
| CPU rehearsal SHA-256 | `c95272fda310cf5e7a95af1746f94745d55588ea49269fdb344826b5432c6f4e` |
| Exact feature rows SHA-256 | `4d477245144fa25dda55e7c84c1a1bd11d553566e60f3aa54f0764d3d44d351c` |
| Final source JUnit SHA-256 | `fff66c6cc8b95d903a2388639c3346246bee4cbe3d79311780cae237c9a31daf` |
| Final locked Python JUnit SHA-256 | `5bf184d9b3bd647959beaf2b2bb77402c2c985129d37371442208a90e628ebe8` |
| Final installed Python JUnit SHA-256 | `a173d4bf6779436a158be8795452ca4c06b833ad8e7e74678368e8cafee45959` |
| Final wheel SHA-256 | `c7b72609d9d62fef50735dbf710301d5b6fbd388569c4ba987a7237f99617164` |
| Final source distribution SHA-256 | `e4f7f984560f9ff99f90c61f0448e3c441d40a27865394324cd16e4607f9753b` |

## Validate and publish backtest reports

The replay engine, panel, CLI backtest and equity chart share a finite
starting-balance parser. The commands validate the balance before reading
candles. The CLI writes strict JSON and the chart checks its plotted
values before rendering. If replacing a chart fails, the previous
completed file remains available and the writer removes its temporary
file. The chart keeps finite coordinates even when the difference between
two finite equity values overflows the native floating-point range.

The December 3 CPython 3.14 documentation describes the default JSON
support for nonstandard NaN and infinity values and the serializer option
that rejects them. The CLI opts into strict serialization for its backtest.
[CPython JSON conformance](https://docs.python.org/3.14/library/json.html#infinite-and-nan-number-values)
[Retained source receipt](../../2026-12-02/runtime-architecture/research.md#independent-local-control-and-malformed-state)

1. Pass NaN and both infinity signs to each CLI replay command and to the
   engine. Confirm the commands read no candles and the direct engine
   resolves no scoring backend.
2. Inject nonfinite simulated output. Verify the CLI returns an error
   without writing a JSON report or equity chart.
3. Render a chart with equity changing from `-1.7e308` to `1.7e308`.
   Confirm both vertical coordinates are finite and correctly ordered.
4. Force a replacement failure while saving over an existing SVG.
   Verify the original bytes remain and no temporary file is left.

The starting-balance baseline failed nine focused cases. The chart and
report baseline failed six of eight. Each final runtime collected 151
cases with zero failures and errors. Source Python 3.13 passed 141 with
ten existing optional backend skips. Locked Python 3.11 and installed
Python 3.14 each passed 139 with twelve optional backend skips. All 43
changed executable lines had coverage. The archives agreed on 617 modules.

| Verification artifact | Digest |
| --- | --- |
| Replay engine Git blob | `72ba400c5d361ea953ba561f685062ed429a32ce` |
| CLI module Git blob | `856f46f78ee361399957952b01c3316e2521102f` |
| Chart module Git blob | `a192e553cb8a442403668879719828dcebd889bd` |
| Panel module Git blob | `01489af51cb57ad1824bbefefb3f6e2a6ab6dafb` |
| Balance baseline JUnit SHA-256 | `f7d25ac3bce6f8e88b6ff3bbe4d7f2f1404bcdc726d1dba06e31fe482a46ff06` |
| Output baseline JUnit SHA-256 | `71f5b64bed517e411230d061a518137d36cfafe340ab2df8bb1d450d38c1a10d` |
| Final source JUnit SHA-256 | `b3d300ff5c22eb957bf7b777ce9acb20f4978d8d87ce306bc4c92981d63fbeeb` |
| Final locked Python JUnit SHA-256 | `105a54bf3dae10f17d7dfc1865f7ac30e2397052be3ebca64772e02e00bbba49` |
| Final installed Python JUnit SHA-256 | `cdacfb474b6d8444391faa3e6f24e719fcae90e2d6a66101fe0c9bee608b9fb0` |
| Final wheel SHA-256 | `a4df53f7d89d17306a98aa80e03d63c19bb3b3b844a2197e1a0b55762a91ad07` |
| Final source distribution SHA-256 | `31076485f33593f4efccd84a28202e68c610f4b16dfa21acd70c7e7475b922b1` |

## Tune closed history and distinct execution settings

A rolling tuning window derives its start from the latest retained
closed candle. A forming record cannot move the window forward. The
command computes each finite parameter axis before any optional leverage
lookup. Once the execution limits are known, it keeps the first occurrence
of each effective axis value and replays the resulting settings in their
original priority order. Identical scores keep the first eligible setting.

1. Append a candle whose close is two days after the evaluation clock.
   Confirm a one-day lookback still selects the two retained closed bars.
2. Submit three steps per axis with risk, leverage, threshold and
   stop-loss values that collapse at their execution limits. Verify the
   three take-profit candidates each run once and the first wins a tie.
3. Replay the same 200 synthetic candles five times per version.
   Both versions fit once and scored 48 rows. Complete results for
   each distinct configuration, the selected settings and command
   output matched exactly. Replays fell from 243 to three. Median
   CPU command time fell from 213 to 22 ms in this fixture.

The preceding output-validation candidate failed both focused cases.
Source Python 3.13, locked Python 3.11 and installed Python 3.14
each passed 23 selected cases with zero failures, errors or skips.
All seven changed executable lines had coverage. The archives agreed
on 617 Python modules.

| Verification artifact | Digest |
| --- | --- |
| CLI module Git blob | `6a7683d64be45c7ee6d277344c4a52e781023dc5` |
| Baseline JUnit SHA-256 | `99067c142e83f70b00f0f2bf2baee6fe7de0c82e3e5a097530105e5c83583042` |
| Source JUnit SHA-256 | `12d29cff6c7b24a2b3a44968668fe78a002d5d6aaef17c1830001c0223654f60` |
| Locked Python JUnit SHA-256 | `7deeb5da88737b244b9edfd82c6044ec99b09bd306bb3ca2fed80bbcb5a7eded` |
| Installed Python JUnit SHA-256 | `75365edb8b183bd71442ff689e14bd6e6e7b17a86572d4ee6bbb3101d64476e0` |
| CPU rehearsal SHA-256 | `ac63ae76baec482d14722edf4e930f8364daced0a92239ea782b39b743166ed2` |
| Exact distinct replay result SHA-256 | `3840b2b8691f35325a7b7fb564a88f21959926a4e5b934f2dae3c188fb3342f9` |
| Wheel SHA-256 | `7b86c6167d0866242e94c09e3d2fd5c3c04a7f958a6c830a72f18a2bafb1c766` |
| Source distribution SHA-256 | `e424aea69cb2ef6ee84d43fce31bdbf741878b7f9904e26805a87f2f00d3ea92` |

## Handle corrupt model files through ordinary replay

Invalid UTF-8 now reaches the saved model's documented load-error path.
Direct callers still receive a JSON decoding error for invalid JSON
syntax. The panel handles both as an unavailable model, publishes a
neutral result and identifies the fallback. The CLI backtest, chart and
evaluation stop with a model diagnostic. All cases retain the artifact
bytes so a separate recovery can inspect the original file.
[CPython JSON decoding contract](https://docs.python.org/3.14/library/json.html#json.loads)
[Retained source receipt](../../2026-12-02/runtime-architecture/research.md#independent-local-control-and-malformed-state)

1. Read an invalid UTF-8 model through the saved model loader and the
   three model-dependent CLI commands. Verify the error identifies
   UTF-8 and the commands write no result.
2. Run the panel with invalid UTF-8 bytes and truncated JSON. Verify
   both runs publish a neutral report with `model_loaded` false and
   preserve the selected artifact. The registered panel command also
   emitted its neutral-baseline notice in a CPU rehearsal.
3. Read truncated UTF-8 JSON directly. Verify the direct loader keeps
   its syntax-error contract.

The preceding tuning candidate failed all six focused cases. Source
Python 3.13 passed all 172 selected cases. Locked Python 3.11 and
installed Python 3.14 each passed 171 cases with one existing optional
Torch skip. All runs had zero failures and errors. All six changed
executable lines had coverage. The archives agreed on 617 modules.

| Verification artifact | Digest |
| --- | --- |
| Model module Git blob | `25c6b4eb7f1cc3cf34826bd2eba4527cf1f044ee` |
| Panel module Git blob | `c49cd05938ec98d022b9cd046a83abfb106d4620` |
| Baseline JUnit SHA-256 | `f70aa1442f87f1fb99c8af41fb3a65c706de8311e264818c96be30104af283e9` |
| Source JUnit SHA-256 | `61f40746a646a2f8b99d7be015b4633651af501ea158b3d165fad158ffd3a842` |
| Locked Python JUnit SHA-256 | `a4c7a35e169dca76c7ed47799d72ba84332c4951480d102799fb5cd393b8a85e` |
| Installed Python JUnit SHA-256 | `341f3ee45a54a48af0e0e9a9ccab5c040f3a43ec0177195a14bbfa06479e0056` |
| CLI panel rehearsal SHA-256 | `5abd1578d75d08413345016b65fa41ebadfc7145ec2c41b0608d7017ab94d545` |
| Wheel SHA-256 | `c9da349a31dea36d433c6cdc164c5ab1c91d9e263b82d2af0cc46ab20e53d301` |
| Source distribution SHA-256 | `a727e5c14d4f4586bc868d0ff789ce7d6c631c9e35706f0e86524bac8f65b717` |

### Combined tuning and model input verification

The final candidate collected 195 cases on each runtime. Source Python
3.13 passed all 195. Locked Python 3.11 and installed Python 3.14 passed
194 with one existing optional Torch skip. The same 617-module wheel was
reused for the combined run. All 13 changed executable lines in the
combined patch had coverage.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined source JUnit | `b5b81756c7741729962cac14bfce348b5d14874b3d8d2a5457e7117085d491a4` |
| Combined locked Python JUnit | `67c5652be766d91da10fc1e9d2b06255d4c1a1fbde1fece1e4a87b85693fb8aa` |
| Combined installed Python JUnit | `32f53e89d45ce55e7239894637d60ddc66e38c7ec9a37aa8c4166b13f25de681` |

## Share CLI replay preparation and retain each report

The JSON backtest and equity chart commands share model loading,
effective strategy settings, closed-candle selection, feature rows and
coverage. Preparation returns only the rows and evidence needed for
replay. The timestamped CLI report writer adds a unique run identifier,
so another result written during the same clock tick keeps its own path.
Existing report discovery accepts both filename forms.

1. Rehearse each CLI command with ordinary candles, an empty series,
   invalid candle JSON, a corrupt model, a missing model and nonfinite
   cash. Prior and candidate returned identical statuses, messages,
   JSON report fields and SVG content in all 12 cases. The parity
   comparison omits the JSON publication timestamp.
2. Supply an unsupported backend setting. Verify the JSON and chart
   commands retain their respective diagnostic labels.
3. Publish two JSON reports under the same command and frozen clock.
   Confirm the ordinary report glob finds both original payloads.
   The timestamp-only writer overwrote the first result.

Each runtime collected 162 focused cases. Source Python 3.13 passed
152 with ten existing optional backend skips. Locked Python 3.11 and
installed Python 3.14 passed 150 with twelve optional backend skips.
All runs had zero failures and errors, and all 42 changed executable
lines had coverage. The archives agreed on 617 modules.

| Verification artifact | Digest |
| --- | --- |
| CLI module Git blob | `057a2288c6924f9728bb3a8bf9c8b0473078525e` |
| Same-instant baseline JUnit SHA-256 | `cf8b1f0fddc30c3a67d22873ffe7fe5ad613d0e7bbe36a129b16408706f72fb2` |
| Operator parity receipt SHA-256 | `888db6b7f93942a151332aa2027ba9ce25b57670071ac6bcccaab17939ebc95b` |
| Exact replay parity SHA-256 | `dd0805aad27505c8344b18a89d1cfd194065ca12dbaceb7661c67426f01ff66d` |
| Source JUnit SHA-256 | `f6a62b0fecd4cebdd7d5c6ef37d29130038d141c7f66116a5a4689d002356bdf` |
| Locked Python JUnit SHA-256 | `ac532986785b572428fe030a97752cb7e17741875c4491fbc16623a76fae6789` |
| Installed Python JUnit SHA-256 | `3d9b0f8179196946596b27c6a0b1c5029124bfcf5c07aa6493a96344ec010690` |
| Wheel SHA-256 | `18f9a9d37abdfb4ca629bcb81251b4954c944c4822ddaacaff4157a2ef899f47` |
| Source distribution SHA-256 | `4718cc0058a84a88d20c66d15e2fdd8b564db9960dbf4bedb14d98df9e436d1a` |

## Report candle spacing below the interval tolerance

A full-looking fixed-cadence coverage ratio can occur when the input
spacing is much shorter than the declared interval. The report now adds
a warning when a positive close spacing is below half a period. The
existing unique-close count, coverage fraction and missing-period
calculations remain the same. Monthly coverage uses its UTC calendar
rules.
[Binance source receipt](#utc-monthly-candles)

1. Select one-minute candles with a fifteen-minute interval. Verify the
   result carries a spacing warning even when the ratio is one and no
   missing-period gaps are recorded.
2. Check exact cadence, half-period spacing and a spacing one millisecond
   below half a period. Verify only the last case adds the warning.
   Repeated identical clocks retain their existing unique-close treatment.
3. Compare 25,000 regularly spaced candles across seven runs per version.
   The complete report fields matched. Median CPU time was 5.4 ms before
   the change and 6.1 ms after.

The parent failed two of five focused cases. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed 98 cases
with zero failures, errors or skips. All nine changed executable lines
had coverage. The archives agreed on 617 modules.

| Verification artifact | Digest |
| --- | --- |
| Coverage module Git blob | `962036f18dc923aa94a7ab1a4d8c32d36b687667` |
| Baseline JUnit SHA-256 | `506cfbefa6b845226eb3ab60982b22ebc2f46b48cc8d995c45d37796c062b06f` |
| Source JUnit SHA-256 | `7febb69e80ae18f2089a4218e81767abb2915761bf27da98f58370ade96bbabd` |
| Locked Python JUnit SHA-256 | `bb4bde8a96dbd987c54039144362f561b3466e73b56f02f2009e345649462525` |
| Installed Python JUnit SHA-256 | `5a1c4846bfc6308b2bb91ef19efac11618b1ff0134f41589bf7266920512e956` |
| Cadence rehearsal SHA-256 | `099e547cb40dbf205116c030b332dc9d89334718c47da2413576bf9f00ff5b6d` |
| Regular coverage report SHA-256 | `03bbba6cd9efb4329b8b417a4be22ff0a83fa33d40e2d19c83474c6ca3c87916` |
| Wheel SHA-256 | `78c67474e069ed5e9404dbd211921a30232eeeaae1e9f981eb687a29ce373a03` |
| Source distribution SHA-256 | `d544005cea5cf423a43b488d5ae0fbd4d93e01984286827c7b17d857557379f0` |

## Reuse native market fields in CPU feature rows

Training and inference use the same CPU row constructor for timestamps,
prices, native volumes and trade counts, and trailing activity. Training
still assigns the forward-return label. Inference rows use the existing
zero label and can include the final closed candle.

1. Generate both row populations from the same 12,000 closed candles.
   Verify all 11,958 labeled rows and 11,960 inference rows match the
   previous implementation field for field.
2. Repeat each preparation five times per version. Median CPU time fell
   from 251 to 237 ms for labeled rows and from 221 to 212 ms for inference
   in this synthetic rehearsal.

The combined report-listing and CPU-row candidate passed all 27 focused
cases on source Python 3.13, locked Python 3.11 and installed Python
3.14. All runs had zero failures, errors and skips. All 16 changed
executable lines had coverage. The archives agreed on 617 modules.

| Verification artifact | Digest |
| --- | --- |
| Features module Git blob | `df87385e8b9abf6702ecd517589d821694040564` |
| CPU rehearsal SHA-256 | `0fd3917e13776ae8b9facca9c5c9494008e26b2dc2b435f585ea651173aa6059` |
| Labeled row SHA-256 | `b260dbff24aef029ac2e2795a16249dfb822fd66184317df29b3720a04a25200` |
| Inference row SHA-256 | `36a308a270871ad1d62e568db66672fd822788d2671a4831040eb82a45039b60` |
| Final source JUnit SHA-256 | `0e0ebf11d845383ce4ae42075318d573ca0668b51d3a7c9004f2b8ed68a516b5` |
| Final locked Python JUnit SHA-256 | `9b56a58029095f192c073753d61cdcdab6b236c4c693b00af7b546182a205109` |
| Final installed Python JUnit SHA-256 | `0a555a1ebebe4668bd2d72acb94a8859790796bf2a50a594c3f60f97eba9e52f` |
| Final wheel SHA-256 | `1491df022836e87f58dba31b00f486cedb875a4d97151cf3d5fbcaa041c00754` |
| Final source distribution SHA-256 | `7cab19f6c83ee58b9563266abc86683326e088b5c8ce42d771fe83a0dd89c5a2` |

## Score threshold candidates using the known evaluation span

Threshold calibration measures the model-row span once and passes it to
every candidate. Score and risk-gate activity checks now use that
span directly. A count-only target skips timestamp inspection. A daily
target with an absent or invalid span reads result timestamps once.
The activity floor, veto threshold and score penalties retain their
previous values.

1. Compare candidate scores and admission using explicit, missing,
   short, negative and nonfinite spans. Cover both ordinary activity
   floors and risk-gated shortfalls.
2. Score a synthetic result containing 8,192 equity points using an
   explicit 30-day evaluation span. Verify the score matches the
   previous implementation and result timestamp reads drop to zero.
3. Run calibration and ordinary replay on the source and installed
   base profiles. Keep optional backend skips in the receipts.

All 1,568 ordered score, activity and risk-gate tuples matched.
The 120-score CPU microbenchmark dropped from 240 timestamp scans
to zero. Median CPU time per 24 scores went from 191.247 ms to
0.162 ms. This measures candidate scoring with a supplied span.
All four new regression cases failed on the previous source.
The 90-case backtest scope passed 80 cases with 10 optional skips
on source Python 3.13 and 78 with 12 optional skips on locked
Python 3.11. All 16 changed executable lines had coverage.
The installed Python 3.14 wheel passed 109 cases with 12 optional
skips across the combined backtest and profile scope. The package
archives agreed on 617 application modules.

| Verification artifact | Digest |
| --- | --- |
| Backtest Git blob | `c537653d37c8b24bb6914fe7ac951c262c7cb76e` |
| Ordered score and activity parity SHA-256 | `e462f85724ae13f468b0205cfe622c03b52c33a1f80ace66d39c7cbfafb19041` |
| Baseline regression JUnit SHA-256 | `71c9b49f1f7d0b7fdb32a0fcbfa352bbf0e1ad2ff006f6d4f5cc5ca621731dc4` |
| Source JUnit SHA-256 | `dc2763425daf5c57b7923a26a9cdc544361507227ebed3acc3f35110b97caec0` |
| Locked Python JUnit SHA-256 | `af05f7a582f1d207d53a126d7f689cc58dfe3c4e740d3ee4b7c4352187b9eb77` |
| Combined installed JUnit SHA-256 | `bb3d850c5ff18e3a0d64c80b3eae5f0ee29fa00bfda16b1194b7382ef70ec870` |
| Combined candidate wheel SHA-256 | `f64782e4ed10176e1d4ea813f2f49ef2652061ddedc41050cdd0168059d0921e` |
| Combined candidate source distribution SHA-256 | `db350e9d954a5f0e93570ed9ec8a0251f4ba7b00ae91283fb4e7f38a213f8b53` |
